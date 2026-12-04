# makefun-roblox-radar

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Sompong1933/makefun-roblox-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Sompong1933/makefun-roblox-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A forecaster for make.fun's "Undervisited Radar: Rank the Next Roblox Breakout" bounty ($500 in USDC). It reads one snapshot of Roblox game records from `/input/<id>.in` and writes a ranked shortlist of the games under 25,000 visits most likely to pass 100,000 visits within the following 30 days to `/output/<id>.out` — pure Python 3 standard library, deterministic, no network.

## How it works

`main.py` scores every eligible game with a gradient-boosted tree model (300 shallow trees, fitted offline on the kit's 12 public practice snapshots and shipped as `model.json` — plain fitted weights, no code is read from anywhere else). Features per game:

- **Growth shape**: log-linear slopes over 14 / 7 / 3 days, first-week vs last-week slope (acceleration), fit quality (R² of the log-linear and linear fits), and consistency (share of the last 7 days above the previous week's mean) — this separates sustained growers from one-day spikes that fade.
- **Staying power**: favorites share and average session length, which the practice data shows predict whether growth keeps going.
- **Level vs. need**: last-day and last-week visits against the daily rate still needed to reach 100,000, plus age (games older than ~60 days essentially never break out) and how much of a game's visits arrived in the last 14 days.
- **Week type**: the median growth slope of the established games (≥ 25k visits) reveals the platform's drift — viral weeks drift up, normal weeks are flat, quiet weeks drift down, no-breakout weeks fall hardest.

The output size adapts to the week: up to 10 picks in a viral week, 5 in a normal week, 3 in a quiet week, and an empty list when the platform is drifting down hard (on a no-breakout week any pick scores 0, so staying silent is the winning move). Extra picks cost points once the list is longer than the number of breakouts, so a short, confident list beats a long one.

## Results (practice set, official checker)

| case | week | score | bar 0.4 |
|------|------|-------|---------|
| ex1 | example | 1.000 | pass |
| p01 | quiet | 0.765 | pass |
| p02 | quiet | 0.553 | pass |
| p03 | quiet | 1.000 | pass |
| p04 | normal | 1.000 | pass |
| p05 | normal | 0.869 | pass |
| p06 | normal | 0.810 | pass |
| p07 | viral | 1.000 | pass |
| p08 | viral | 1.000 | pass |
| p09 | viral | 1.000 | pass |
| p10 | none | 1.000 | pass |
| p11 | none | 1.000 | pass |
| p12 | none | 1.000 | pass |

Total **100 / 100** on the public examples (in-sample — the model was fitted on these 12 practice snapshots). Honest leave-one-case-out estimate: **80 / 96** (10 of 12 practice cases pass the 0.4 bar). Each case runs in ~90 ms, far inside the 2 s cap, and two runs write byte-identical outputs.
