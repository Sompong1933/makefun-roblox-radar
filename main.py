#!/usr/bin/env python3
"""Roblox Breakout Radar — rank the next Roblox breakout.

Reads one snapshot of Roblox game records from /input/<id>.in and writes
{"ranked": [...]} to /output/<id>.out.

Pure Python 3 standard library, deterministic, no network. Every eligible
game (under 25,000 total visits) is scored by a gradient-boosted tree
model: 300 shallow trees, fitted offline on the kit's 12 practice
snapshots and shipped as model.json (plain fitted weights, no code read
from anywhere else).

Features per game: 14/7/3-day log-growth slopes, first-week slope and
acceleration, fit quality (R^2 of the log-linear and linear fits),
consistency (share of the last 7 days above the previous week's mean),
favorites share, session length, age, level vs. the daily rate still
needed to reach 100,000 visits, spike/recency shape, and the week's
drift — the median growth slope of the established games (>= 25k visits),
which separates viral / normal / quiet / no-breakout weeks.

The output size adapts to the week: up to 10 picks in a viral week, 5 in
a normal week, 3 in a quiet week, and an empty list when the platform is
drifting down hard (on a no-breakout week any pick scores 0, so staying
silent is the winning move).
"""

import bisect
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "model.json")

FEATURES = [
    "slope", "slope7", "slope3", "slopeF", "accel", "r2", "r2l", "cons",
    "fav", "sess", "age", "logage", "last", "last7avg", "last3mean",
    "need", "last_need", "last7_need", "spike", "r3", "last_ratio",
    "nz", "visits", "week", "argmax", "vol", "recency", "sum14",
    "last_gt_prev7",
]


def week_slope(snapshot):
    """Median log-linear growth slope of the established (>= 25k) games."""
    slopes = []
    for g in snapshot["games"]:
        if g["visits"] < 25000:
            continue
        d = g["daily_visits"]
        n = len(d)
        ys = [math.log(max(1, x)) for x in d]
        mx = (n - 1) / 2
        my = sum(ys) / n
        den = sum((x - mx) ** 2 for x in range(n))
        slopes.append(
            sum((x - mx) * (y - my) for x, y in zip(range(n), ys)) / den
        )
    slopes.sort()
    m = len(slopes)
    if m == 0:
        return 0.0
    if m % 2:
        return float(slopes[m // 2])
    return float((slopes[m // 2 - 1] + slopes[m // 2]) / 2.0)


def game_features(g, ws):
    """The 29 model features for one game, exactly as fitted offline."""
    d = g["daily_visits"]
    n = len(d)
    nz = sum(1 for x in d if x > 0)
    ys = [math.log(max(1, x)) for x in d]
    mx = (n - 1) / 2
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in range(n))
    slope = sum((x - mx) * (y - my) for x, y in zip(range(n), ys)) / max(1e-9, den)

    ys7 = [math.log(max(1, x)) for x in d[-7:]]
    my7 = sum(ys7) / 7
    slope7 = sum((x - 3) * (y - my7) for x, y in zip(range(7), ys7)) / 28.0

    ys3 = [math.log(max(1, x)) for x in d[-3:]]
    my3 = sum(ys3) / 3
    slope3 = sum((x - 1) * (y - my3) for x, y in zip(range(3), ys3)) / 2.0

    ysF = [math.log(max(1, x)) for x in d[:7]]
    myF = sum(ysF) / 7
    slopeF = sum((x - 3) * (y - myF) for x, y in zip(range(7), ysF)) / 28.0

    yhat = [my + slope * (x - mx) for x in range(n)]
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - yh) ** 2 for y, yh in zip(ys, yhat))
    r2 = 1 - ss_res / max(1e-9, ss_tot)

    md = sum(d) / n
    b_lin = sum((x - mx) * (v - md) for x, v in zip(range(n), d)) / max(1e-9, den)
    a_lin = md - b_lin * mx
    ss_tot_l = sum((v - md) ** 2 for v in d)
    ss_res_l = sum((v - (a_lin + b_lin * x)) ** 2 for x, v in zip(range(n), d))
    r2l = 1 - ss_res_l / max(1e-9, ss_tot_l)

    prevmean = sum(d[:-7]) / 7 if n >= 14 else sum(d) / max(1, n)
    cons = sum(1 for x in d[-7:] if x > prevmean) / 7
    need = (100000 - g["visits"]) / 30.0
    last7avg = sum(d[-7:]) / 7
    spike = max(d) / max(1, sum(d) / n)
    r3 = sum(d[-3:]) / max(1, sum(d[-6:-3])) if n >= 6 else 1.0
    last_ratio = d[-1] / max(1, last7avg)
    # Day of the peak visit count; ties go to the earliest day, matching
    # numpy argmax (first occurrence) used when the model was fitted.
    argmax = max(range(n), key=lambda i: (d[i], -i))
    vol = math.sqrt(sum((y - my) ** 2 for y in ys) / n) if n > 1 else 0.0
    recency = sum(d) / max(1, g["visits"])
    last3mean = sum(d[-3:]) / 3

    return {
        "slope": slope,
        "slope7": slope7,
        "slope3": slope3,
        "slopeF": slopeF,
        "accel": slope7 - slopeF,
        "r2": r2,
        "r2l": r2l,
        "cons": cons,
        "fav": g["favorites"] / max(1, g["visits"]),
        "sess": g["avg_session_min"],
        "age": g["days_since_release"],
        "logage": math.log(max(1, g["days_since_release"])),
        "last": d[-1],
        "last7avg": last7avg,
        "last3mean": last3mean,
        "need": need,
        "last_need": d[-1] / need,
        "last7_need": last7avg / need,
        "spike": spike,
        "r3": r3,
        "last_ratio": last_ratio,
        "nz": nz,
        "visits": g["visits"],
        "week": ws,
        "argmax": argmax,
        "vol": vol,
        "recency": recency,
        "sum14": sum(d),
        "last_gt_prev7": 1.0 if d[-1] > prevmean else 0.0,
    }


def k_for(ws):
    """How many games to rank, from the week's drift."""
    if ws > 0.02:
        return 10
    if ws > -0.005:
        return 5
    if ws > -0.018:
        return 3
    return 0


class Model:
    def __init__(self, path):
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        self.features = data["features"]
        self.baseline = float(data["baseline"])
        self.thresholds = data["bin_thresholds"]
        self.trees = data["trees"]

    def predict(self, feats):
        # Bin each feature the way the offline fitter did: the count of
        # thresholds strictly below the value (searchsorted, side='left').
        binned = [
            bisect.bisect_left(self.thresholds[j], feats[k])
            for j, k in enumerate(self.features)
        ]
        raw = self.baseline
        for tree in self.trees:
            node = 0
            feat = tree["feature"]
            thr = tree["bin_thr"]
            left = tree["left"]
            right = tree["right"]
            value = tree["value"]
            leaf = tree["leaf"]
            while not leaf[node]:
                if binned[feat[node]] <= thr[node]:
                    node = left[node]
                else:
                    node = right[node]
            raw += value[node]
        if raw >= 0:
            return 1.0 / (1.0 + math.exp(-raw))
        e = math.exp(raw)
        return e / (1.0 + e)


def rank_snapshot(snapshot, model):
    ws = week_slope(snapshot)
    scored = []
    for g in snapshot["games"]:
        if g["visits"] >= 25000:
            continue
        feats = game_features(g, ws)
        scored.append((model.predict(feats), g["id"]))
    scored.sort(key=lambda t: -t[0])
    k = k_for(ws)
    return [gid for _, gid in scored[:k]]


def run_one(input_path, output_path, model):
    with open(input_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    ranked = rank_snapshot(snapshot, model)
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump({"ranked": ranked}, fh)
        fh.write("\n")


def main(argv):
    model = Model(MODEL_PATH)
    if len(argv) == 3:
        run_one(argv[1], argv[2], model)
        return 0
    input_dir = "/input"
    output_dir = "/output"
    if not os.path.isdir(input_dir):
        input_dir = os.path.join(os.getcwd(), "input")
        output_dir = os.path.join(os.getcwd(), "output")
    os.makedirs(output_dir, exist_ok=True)
    for name in sorted(os.listdir(input_dir)):
        if not name.endswith(".in"):
            continue
        case_id = name[:-3]
        run_one(
            os.path.join(input_dir, name),
            os.path.join(output_dir, case_id + ".out"),
            model,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
