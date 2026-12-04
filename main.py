"""Roblox Breakout Radar.

Reads one snapshot of Roblox games from /input/<id>.in and writes a ranked
shortlist of the games most likely to pass 100,000 total visits within the
30 days after the snapshot to /output/<id>.out.

Method: a gradient-boosted tree model (300 shallow trees, fitted offline on
the kit's 12 practice snapshots and shipped as model.json) scores every
eligible game (under 25,000 visits) from its 14-day visit history. The
features are log-growth slopes over 14/7/3 days and over the first 7 days,
the fit quality of those log-growth fits, consistency of the daily counts,
favorites share, session length, age, level-vs-need ratios, a spike ratio,
and a week-drift feature (the median log-growth slope of the established
games with >= 25,000 visits). The week drift also sets how many picks to
emit: viral weeks get 10, normal weeks 5, quiet weeks 3, and weeks where
the platform drifts down hard get none (any pick scores 0 there).

Pure Python 3 standard library, deterministic, no network.
"""

import bisect
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "model.json")
INPUT_DIR = os.environ.get("RADAR_INPUT_DIR", "/input")
OUTPUT_DIR = os.environ.get("RADAR_OUTPUT_DIR", "/output")

ELIGIBLE_MAX = 25000
TARGET = 100000

# Week-drift cutoffs for the pick count. Practice weeks cluster at about
# +0.026 (viral), 0.000 (normal), -0.003..-0.012 (quiet) and -0.022..-0.025
# (no-breakout), so each cutoff sits in the middle of a gap.
WEEK_VIRAL = 0.015
WEEK_NORMAL = -0.0015
WEEK_QUIET = -0.017

FEATURES = [
    "slope", "slope7", "slope3", "slopeF", "accel", "r2", "r2l", "cons",
    "fav", "sess", "age", "logage", "last", "last7avg", "last3mean",
    "need", "last_need", "last7_need", "spike", "r3", "last_ratio", "nz",
    "visits", "week", "argmax", "vol", "recency", "sum14", "last_gt_prev7",
]


def ols_slope(values):
    """Ordinary-least-squares slope of values against 0..n-1."""
    n = len(values)
    if n < 2:
        return 0.0
    mean_x = (n - 1) / 2.0
    mean_y = sum(values) / n
    denom = sum((i - mean_x) ** 2 for i in range(n))
    if denom == 0.0:
        return 0.0
    return sum((i - mean_x) * (v - mean_y) for i, v in enumerate(values)) / denom


def ols_r2(values):
    """R^2 of the linear fit of values against 0..n-1."""
    n = len(values)
    if n < 2:
        return 0.0
    mean_x = (n - 1) / 2.0
    mean_y = sum(values) / n
    denom = sum((i - mean_x) ** 2 for i in range(n))
    if denom == 0.0:
        return 0.0
    slope = sum((i - mean_x) * (v - mean_y) for i, v in enumerate(values)) / denom
    intercept = mean_y - slope * mean_x
    ss_tot = sum((v - mean_y) ** 2 for v in values)
    if ss_tot == 0.0:
        return 0.0
    ss_res = sum((v - (intercept + slope * i)) ** 2 for i, v in enumerate(values))
    return 1.0 - ss_res / ss_tot


def mean(values):
    return sum(values) / len(values) if values else 0.0


def pstdev(values):
    if not values:
        return 0.0
    m = mean(values)
    return math.sqrt(sum((v - m) ** 2 for v in values) / len(values))


def median(values):
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def game_features(game, week):
    """The 29 model features for one game, in FEATURES order."""
    daily = game["daily_visits"]
    n = len(daily)
    visits = game["visits"]
    log_daily = [math.log1p(v) for v in daily]
    last7 = daily[-7:]
    last3 = daily[-3:]
    first7 = daily[:7]
    prev3 = daily[-6:-3] if n >= 6 else daily[:-3]

    slope = ols_slope(log_daily)
    slope7 = ols_slope([math.log1p(v) for v in last7])
    slope3 = ols_slope([math.log1p(v) for v in last3])
    slope_f = ols_slope([math.log1p(v) for v in first7])
    accel = slope7 - slope_f
    r2 = ols_r2(log_daily)
    r2l = ols_r2([math.log1p(v) for v in last7])
    cons = sum(1 for v in last7 if v > 0) / len(last7) if last7 else 0.0
    fav = game["favorites"] / visits if visits else 0.0
    sess = game["avg_session_min"]
    age = game["days_since_release"]
    logage = math.log(age) if age > 0 else 0.0
    last = daily[-1] if daily else 0
    last7avg = mean(last7)
    last3mean = mean(last3)
    need = (TARGET - visits) / 30.0
    last_need = last / need if need else 0.0
    last7_need = last7avg / need if need else 0.0
    total = sum(daily)
    avg = total / n if n else 0.0
    spike = max(daily) / avg if avg else 0.0
    if prev3:
        geo_last3 = mean([math.log1p(v) for v in last3])
        geo_prev3 = mean([math.log1p(v) for v in prev3])
        r3 = math.exp(geo_last3 - geo_prev3)
    else:
        r3 = 1.0
    last_ratio = last / last7avg if last7avg else 0.0
    nz = sum(1 for v in daily if v > 0)
    argmax = max(range(n), key=lambda i: daily[i]) if n else 0
    vol = pstdev(log_daily)
    recency = total / visits if visits else 0.0
    prev7 = daily[max(0, n - 8):n - 1] if n > 1 else []
    last_gt_prev7 = 1.0 if prev7 and last > mean(prev7) else 0.0

    return [
        slope, slope7, slope3, slope_f, accel, r2, r2l, cons,
        fav, sess, age, logage, last, last7avg, last3mean,
        need, last_need, last7_need, spike, r3, last_ratio, nz,
        visits, week, argmax, vol, recency, total, last_gt_prev7,
    ]


def week_drift(games):
    """Median log-growth slope of the established games (>= 25k visits)."""
    slopes = []
    for game in games:
        if game["visits"] >= ELIGIBLE_MAX:
            daily = game["daily_visits"]
            slopes.append(ols_slope([math.log1p(v) for v in daily]))
    return median(slopes)


def predict(model, feature_values):
    """Score one game: baseline + leaf values, squashed to a probability."""
    thresholds = model["bin_thresholds"]
    bins = [bisect.bisect_right(thresholds[i], v)
            for i, v in enumerate(feature_values)]
    total = model["baseline"]
    for tree in model["trees"]:
        node = 0
        while not tree["leaf"][node]:
            feat = tree["feature"][node]
            if bins[feat] <= tree["bin_thr"][node]:
                node = tree["left"][node]
            else:
                node = tree["right"][node]
        total += tree["value"][node]
    if total >= 0.0:
        return 1.0 / (1.0 + math.exp(-total))
    exp_total = math.exp(total)
    return exp_total / (1.0 + exp_total)


def pick_count(week):
    """How many games to list, from the platform's week drift."""
    if week >= WEEK_VIRAL:
        return 10
    if week >= WEEK_NORMAL:
        return 5
    if week >= WEEK_QUIET:
        return 3
    return 0


def rank_snapshot(snapshot, model):
    games = snapshot["games"]
    week = week_drift(games)
    count = pick_count(week)
    if count == 0:
        return []
    scored = []
    for game in games:
        if game["visits"] >= ELIGIBLE_MAX:
            continue
        feats = game_features(game, week)
        scored.append((predict(model, feats), game["id"]))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [game_id for _, game_id in scored[:count]]


def main():
    with open(MODEL_PATH, "r", encoding="utf-8") as handle:
        model = json.load(handle)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for name in sorted(os.listdir(INPUT_DIR)):
        if not name.endswith(".in"):
            continue
        case_id = name[:-3]
        with open(os.path.join(INPUT_DIR, name), "r", encoding="utf-8") as handle:
            snapshot = json.load(handle)
        ranked = rank_snapshot(snapshot, model)
        out_path = os.path.join(OUTPUT_DIR, case_id + ".out")
        with open(out_path, "w", encoding="utf-8") as handle:
            handle.write(json.dumps({"ranked": ranked}, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
