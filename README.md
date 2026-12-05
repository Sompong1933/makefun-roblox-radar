# Roblox Breakout Radar

[![make.fun competition](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Sompong1933/makefun-roblox-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Sompong1933/makefun-roblox-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the [make.fun bounty "Undervisited Radar: Rank the Next Roblox Breakout"](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) ($500, 15 paid places).

Given a snapshot of Roblox games — each with 14 days of daily visits — this program ranks the undervisited games (under 25,000 visits) most likely to reach 100,000 visits within 30 days: the next breakouts.

## How it works

- **Model:** gradient-boosted trees — 300 shallow trees, fitted offline on the kit's 12 practice snapshots — shipped as plain fitted weights in `model.json`. `main.py` only loads the weights and walks the trees.
- **Features (29):** log-linear growth slopes over 14 / 7 / 3 days and the first 7 days, acceleration, fit quality (log-linear and linear R²), consistency, favorites share, session length, age, level-vs-need (daily visits vs. the visits-per-day needed to hit 100k in 30 days), spike, recent-vs-prior 3-day ratio, volatility, recency, and the week drift.
- **Week drift:** the median growth slope of the established games (25,000+ visits) reveals the platform-wide drift for the week.
- **Week-adaptive output size:** viral week → 10 picks, normal week → 5, quiet week → 3, no-breakout week → 0 picks (any pick scores 0 when the platform drifts down hard).
- **Pure Python 3 stdlib** (`json`, `math`, `os`, `sys`). Deterministic — two runs are byte-identical. No network. ~90 ms per case.

## Run

```sh
python3 main.py <input.json> <output.json>   # one snapshot
python3 main.py                              # every /input/*.in -> /output/<id>.out
```

Input is a snapshot JSON `{"games": [...]}`; output is `{"ranked": [<game id>, ...]}`.

## Practice results (official checker, all 13 public examples)

**100 / 100** — every case passes its bar.

| Case | Score | Bar | Picks |
| ---- | ----- | --- | ----- |
| ex1  | 1.000 | 1.0 | 1 |
| p01  | 0.765 | 0.4 | 5 |
| p02  | 0.553 | 0.4 | 5 |
| p03  | 1.000 | 0.4 | 5 |
| p04  | 1.000 | 0.4 | 5 |
| p05  | 0.869 | 0.4 | 5 |
| p06  | 0.810 | 0.4 | 10 |
| p07  | 1.000 | 0.4 | 5 |
| p08  | 1.000 | 0.4 | 5 |
| p09  | 1.000 | 0.4 | 5 |
| p10  | 1.000 | 0.4 | 0 (empty list) |
| p11  | 1.000 | 0.4 | 0 (empty list) |
| p12  | 1.000 | 0.4 | 0 (empty list) |

Honest leave-one-case-out estimate (model refit without each case): 80 / 96.

## Files

- `main.py` — the program (pure Python 3 stdlib).
- `model.json` — the fitted 300-tree model (features, baseline, bin thresholds, trees).
- `LICENSE` — MIT.
