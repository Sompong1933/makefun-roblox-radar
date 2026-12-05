#!/usr/bin/env python3
"""Roblox Breakout Radar — rank the next Roblox breakout.

Reads a snapshot of Roblox games (each with 14 days of daily visits)
and ranks the undervisited games (visits < 25000) most likely to reach
100,000 visits within 30 days.

Method: a gradient-boosted-tree model (300 shallow trees, fitted offline
on the kit's 12 practice snapshots) shipped as plain fitted weights in
model.json next to this file. This script only loads those weights and
walks the trees — no network, no randomness, pure Python 3 stdlib.

Usage:
    python3 main.py <input.json> <output.json>     # one snapshot
    python3 main.py                                # every /input/*.in
                                                   # -> /output/<id>.out

Output: {"ranked": [<game id>, ...]} — at most 10 ids, each an
undervisited game id from the snapshot. The number of picks adapts to
the week: the platform drift (median growth slope of the established
games) decides viral (10 picks) / normal (5) / quiet (3) / no-breakout
(0 picks — any pick scores 0 in a no-breakout week).
"""

import json
import math
import os
import sys

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "model.json")

ELIGIBLE_VISITS = 25000
BREAKOUT_VISITS = 100000
BREAKOUT_DAYS = 30


def _lin_slope(ys):
    """Least-squares slope of ys against x = 0..n-1."""
    n = len(ys)
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in range(n))
    return (sum((x - mx) * (y - my) for x, y in zip(range(n), ys))
            / max(1e-9, den))


def _median(values):
    s = sorted(values)
    n = len(s)
    mid = n // 2
    if n % 2:
        return s[mid]
    return (s[mid - 1] + s[mid]) / 2.0


def week_slope(snap):
    """Median log-linear growth slope of the established games.

    Games with >= 25000 visits reveal the platform-wide drift for the
    week, which separates viral / normal / quiet / no-breakout weeks.
    """
    slopes = []
    for g in snap["games"]:
        if g["visits"] < ELIGIBLE_VISITS:
            continue
        d = g["daily_visits"]
        ys = [math.log(max(1, x)) for x in d]
        slopes.append(_lin_slope(ys))
    if not slopes:
        return 0.0
    return _median(slopes)


def rich_feats(g, ws):
    """The 29 model features for one game.

    d is the 14-day daily-visits series; the features are log-linear
    growth slopes over several windows, fit quality, consistency,
    favorites share, session length, age, level-vs-need, plus the week
    drift. All logs use log(max(1, x)); divisions are guarded.
    """
    d = g["daily_visits"]
    n = len(d)
    nz = sum(1 for x in d if x > 0)
    ys = [math.log(max(1, x)) for x in d]
    slope = _lin_slope(ys)

    ys7 = [math.log(max(1, x)) for x in d[-7:]]
    slope7 = _lin_slope(ys7)
    ys3 = [math.log(max(1, x)) for x in d[-3:]]
    slope3 = _lin_slope(ys3)
    ysF = [math.log(max(1, x)) for x in d[:7]]
    slopeF = _lin_slope(ysF)

    # Log-linear fit quality (R^2).
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    yhat = [my + slope * (x - mx) for x in range(n)]
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - yh) ** 2 for y, yh in zip(ys, yhat))
    r2 = 1.0 - ss_res / max(1e-9, ss_tot)

    # Linear (raw-visits) fit quality (R^2).
    md = sum(d) / n
    den = sum((x - mx) ** 2 for x in range(n))
    b_lin = (sum((x - mx) * (v - md) for x, v in zip(range(n), d))
             / max(1e-9, den))
    a_lin = md - b_lin * mx
    ss_tot_l = sum((v - md) ** 2 for v in d)
    ss_res_l = sum((v - (a_lin + b_lin * x)) ** 2 for x, v in zip(range(n), d))
    r2l = 1.0 - ss_res_l / max(1e-9, ss_tot_l)

    prevmean = sum(d[:-7]) / 7 if n >= 14 else sum(d) / max(1, n)
    cons = sum(1 for x in d[-7:] if x > prevmean) / 7
    need = (BREAKOUT_VISITS - g["visits"]) / float(BREAKOUT_DAYS)
    last7avg = sum(d[-7:]) / 7
    spike = max(d) / max(1, sum(d) / n)
    r3 = sum(d[-3:]) / max(1, sum(d[-6:-3])) if n >= 6 else 1.0
    last_ratio = d[-1] / max(1, last7avg)
    argmax = 0
    for i in range(1, n):
        if d[i] > d[argmax]:
            argmax = i
    mean_y = sum(ys) / n
    vol = math.sqrt(sum((y - mean_y) ** 2 for y in ys) / n) if n > 1 else 0.0
    recency = sum(d) / max(1, g["visits"])
    last3mean = sum(d[-3:]) / 3

    return {
        "slope": slope, "slope7": slope7, "slope3": slope3,
        "slopeF": slopeF, "accel": slope7 - slopeF,
        "r2": r2, "r2l": r2l, "cons": cons,
        "fav": g["favorites"] / max(1, g["visits"]),
        "sess": g["avg_session_min"],
        "age": g["days_since_release"],
        "logage": math.log(max(1, g["days_since_release"])),
        "last": d[-1], "last7avg": last7avg, "last3mean": last3mean,
        "need": need,
        "last_need": d[-1] / need, "last7_need": last7avg / need,
        "spike": spike, "r3": r3, "last_ratio": last_ratio,
        "nz": nz, "visits": g["visits"], "week": ws,
        "argmax": argmax, "vol": vol, "recency": recency,
        "sum14": sum(d),
        "last_gt_prev7": 1.0 if d[-1] > prevmean else 0.0,
    }


def _bisect_left(sorted_vals, x):
    """Index of the first value >= x (numpy searchsorted, side='left')."""
    lo, hi = 0, len(sorted_vals)
    while lo < hi:
        mid = (lo + hi) // 2
        if sorted_vals[mid] < x:
            lo = mid + 1
        else:
            hi = mid
    return lo


def load_model():
    with open(MODEL_PATH, "r") as f:
        return json.load(f)


def predict_proba(model, feat_values):
    """Sigmoid of baseline + summed tree leaf values.

    Features are binned with the model's bin_thresholds (searchsorted,
    side='left', matching sklearn HistGradientBoosting binning). Each
    tree is walked from node 0: go left when the binned feature is
    <= the node's bin threshold, else right, until a leaf.
    """
    features = model["features"]
    thresholds = model["bin_thresholds"]
    binned = [_bisect_left(thresholds[j], feat_values[j])
              for j in range(len(features))]
    raw = model["baseline"]
    for tree in model["trees"]:
        feat = tree["feature"]
        thr = tree["bin_thr"]
        left = tree["left"]
        right = tree["right"]
        value = tree["value"]
        leaf = tree["leaf"]
        node = 0
        while not leaf[node]:
            if binned[feat[node]] <= thr[node]:
                node = left[node]
            else:
                node = right[node]
        raw += value[node]
    return 1.0 / (1.0 + math.exp(-raw))


def k_for(ws):
    """How many games to pick, from the week's platform drift."""
    if ws > 0.02:
        return 10      # viral week
    if ws > -0.005:
        return 5       # normal week
    if ws > -0.018:
        return 3       # quiet week
    return 0           # no-breakout week: any pick scores 0


def rank_snapshot(snap, model):
    """Return the ranked list of undervisited game ids for one snapshot."""
    ws = week_slope(snap)
    features = model["features"]
    scored = []
    for g in snap["games"]:
        if g["visits"] >= ELIGIBLE_VISITS:
            continue
        feats = rich_feats(g, ws)
        vec = [feats[k] for k in features]
        p = predict_proba(model, vec)
        scored.append((p, g["id"]))
    # Highest probability first; ties broken by game id (deterministic).
    scored.sort(key=lambda t: (-t[0], t[1]))
    k = k_for(ws)
    return [gid for _, gid in scored[:k]]


def run_one(model, in_path, out_path):
    with open(in_path, "r") as f:
        snap = json.load(f)
    ranked = rank_snapshot(snap, model)
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"ranked": ranked}, f)
        f.write("\n")


def main(argv):
    model = load_model()
    if len(argv) >= 3:
        run_one(model, argv[1], argv[2])
        return 0
    in_dir = "/input"
    out_dir = "/output"
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        run_one(model, os.path.join(in_dir, name),
                os.path.join(out_dir, stem + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
