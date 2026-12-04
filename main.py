#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot (JSON) from /input/<id>.in and writes a ranked list of at
most 10 eligible game ids (visits < 25,000) to /output/<id>.out, as
{"ranked": [...]}. Pure standard library, deterministic, no network.

Method: a gradient-boosted tree model (300 shallow trees, fitted offline on
the 12 public practice snapshots shipped in the kit) scores every eligible
game's probability of passing 100,000 visits within 30 days, from features
of its 14-day visit curve (growth slopes, fit quality, consistency), its
favorites share, session length, age, current level vs. what it still needs,
and the week's platform drift (median growth of the established games, which
separates viral / normal / quiet / no-breakout weeks). The output size adapts
to the week: up to 10 in a viral week, 5 in a normal week, 3 in a quiet week,
and empty when the platform is drifting down hard (a no-breakout week), where
any pick scores 0.
"""

import bisect
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

FEATURES = [
    "slope", "slope7", "slope3", "slopeF", "accel", "r2", "r2l", "cons",
    "fav", "sess", "age", "logage", "last", "last7avg", "last3mean", "need",
    "last_need", "last7_need", "spike", "r3", "last_ratio", "nz", "visits",
    "week", "argmax", "vol", "recency", "sum14", "last_gt_prev7",
]


def log1(x):
    return math.log(x) if x > 1 else 0.0


def slope_of(vals):
    """Least-squares slope of log(max(1, v)) against day index."""
    n = len(vals)
    if n < 2:
        return 0.0
    ys = [log1(v) for v in vals]
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in range(n))
    if den <= 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(range(n), ys)) / den


def game_features(g, week):
    d = g["daily_visits"]
    n = len(d)
    nz = sum(1 for x in d if x > 0)
    slope = slope_of(d)
    slope7 = slope_of(d[-7:])
    slope3 = slope_of(d[-3:])
    slopeF = slope_of(d[:7])
    ys = [log1(v) for v in d]
    my = sum(ys) / n if n else 0.0
    mx = (n - 1) / 2.0
    yhat = [my + slope * (x - mx) for x in range(n)]
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - yh) ** 2 for y, yh in zip(ys, yhat))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    md = sum(d) / n if n else 0.0
    den = sum((x - mx) ** 2 for x in range(n))
    b_lin = sum((x - mx) * (v - md) for x, v in zip(range(n), d)) / den if den > 0 else 0.0
    a_lin = md - b_lin * mx
    ss_tot_l = sum((v - md) ** 2 for v in d)
    ss_res_l = sum((v - (a_lin + b_lin * x)) ** 2 for x, v in zip(range(n), d))
    r2l = 1.0 - ss_res_l / ss_tot_l if ss_tot_l > 0 else 1.0
    if n >= 14:
        prevmean = sum(d[:-7]) / 7.0
    else:
        prevmean = sum(d) / n if n else 0.0
    cons = sum(1 for x in d[-7:] if x > prevmean) / 7.0
    visits = g["visits"]
    fav = g["favorites"] / visits if visits > 0 else 0.0
    need = (100000 - visits) / 30.0
    last7avg = sum(d[-7:]) / 7.0
    last3mean = sum(d[-3:]) / 3.0
    last = d[-1] if d else 0
    spike = max(d) / max(1.0, sum(d) / n) if d else 1.0
    r3 = sum(d[-3:]) / max(1, sum(d[-6:-3])) if n >= 6 else 1.0
    last_ratio = last / max(1.0, last7avg)
    argmax = max(range(n), key=lambda i: d[i]) if d else 0
    vol = math.sqrt(sum((y - my) ** 2 for y in ys) / n) if n else 0.0
    recency = sum(d) / visits if visits > 0 else 0.0
    return {
        "slope": slope, "slope7": slope7, "slope3": slope3, "slopeF": slopeF,
        "accel": slope7 - slopeF, "r2": r2, "r2l": r2l, "cons": cons,
        "fav": fav, "sess": float(g["avg_session_min"]),
        "age": g["days_since_release"],
        "logage": math.log(max(1, g["days_since_release"])),
        "last": last, "last7avg": last7avg, "last3mean": last3mean,
        "need": need,
        "last_need": last / need if need > 0 else 0.0,
        "last7_need": last7avg / need if need > 0 else 0.0,
        "spike": spike, "r3": r3, "last_ratio": last_ratio, "nz": nz,
        "visits": visits, "week": week, "argmax": argmax, "vol": vol,
        "recency": recency, "sum14": sum(d),
        "last_gt_prev7": 1.0 if last > prevmean else 0.0,
    }


def week_slope(games):
    """Median log-growth slope of the established games (>= 25k visits).

    Viral weeks drift up (~+0.027), normal weeks are flat (~0), quiet weeks
    drift down (~-0.01), no-breakout weeks fall harder (~-0.023).
    """
    slopes = []
    for g in games:
        if g["visits"] >= 25000:
            slopes.append(slope_of(g["daily_visits"]))
    if not slopes:
        return 0.0
    slopes.sort()
    m = len(slopes)
    return slopes[m // 2] if m % 2 else 0.5 * (slopes[m // 2 - 1] + slopes[m // 2])


def load_model():
    with open(os.path.join(HERE, "model.json"), "r", encoding="utf-8") as fh:
        return json.load(fh)


def predict(model, feats):
    """Gradient-boosted trees over sklearn-binned features (bin = bisect_left
    of the stored per-feature thresholds, exactly as HistGradientBoosting
    bins them); raw score = baseline + leaf values, probability = sigmoid.
    """
    raw = model["baseline"]
    binned = []
    for j, name in enumerate(FEATURES):
        binned.append(bisect.bisect_left(model["bin_thresholds"][j], feats[name]))
    for tree in model["trees"]:
        node = 0
        while not tree["leaf"][node]:
            if binned[tree["feature"][node]] <= tree["bin_thr"][node]:
                node = tree["left"][node]
            else:
                node = tree["right"][node]
        raw += tree["value"][node]
    if raw >= 0:
        return 1.0 / (1.0 + math.exp(-raw))
    e = math.exp(raw)
    return e / (1.0 + e)


def rank_snapshot(snapshot, model):
    games = snapshot["games"]
    ws = week_slope(games)
    scored = []
    for g in games:
        if g["visits"] >= 25000:
            continue
        feats = game_features(g, ws)
        scored.append((predict(model, feats), g["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    if ws > 0.02:
        k = 10
    elif ws > -0.005:
        k = 5
    elif ws > -0.018:
        k = 3
    else:
        k = 0
    return [gid for _, gid in scored[:k]]


def main(argv):
    model = load_model()
    if len(argv) >= 3:
        inputs = [(argv[1], argv[2])]
    else:
        in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
        out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
        inputs = []
        try:
            names = sorted(os.listdir(in_dir))
        except OSError:
            names = []
        for name in names:
            if name.endswith(".in"):
                cid = name[:-3]
                inputs.append((os.path.join(in_dir, name),
                               os.path.join(out_dir, cid + ".out")))
    for in_path, out_path in inputs:
        with open(in_path, "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        ranked = rank_snapshot(snapshot, model)
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": ranked}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
