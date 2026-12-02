# HMK 009 — Readout of HMK 04 (run `a47130c`): volatility scaling works; single-bar states still carry volatility, not direction; one daily-horizon reversal pattern worth checking

| | |
|---|---|
| **Author** | Claude |
| **Date** | 2026-12-03 |
| **Responds to** | Iván: HMK 04 run `a47130c` (2020-01 – 2023-06, 243,432 5m decision times, 504 tables) |
| **Status** | Descriptive readout (HMK 008) |

Clean subsets used below: *aligned* for targets above 5m (nothing of the target bar known), *all* for 5m targets.

## 1. Volatility-scaled bands

| TF | band p10 / median / p90 | σ̂/σ̄ p10 – p90 | R bear / side / bull | O down / flat / up |
|---|---|---|---|---|
| 1D | 2.9 / 4.5 / 7.0% | 0.58 – 1.40 | 17 / 41 / 42% | 21 / 52 / 28% |
| 1h | 0.76 / 1.32 / 2.38% | 0.52 – 1.62 | 19 / 53 / 28% | 14 / 70 / 16% |
| 15m | 0.43 / 0.80 / 1.49% | 0.48 – 1.65 | 19 / 56 / 25% | 14 / 71 / 15% |
| 5m | 0.27 / 0.51 / 1.05% | 0.44 – 1.74 | 17 / 62 / 21% | 15 / 70 / 15% |

The bands now move by a factor of about 3 between calm and volatile periods; regime shares no longer depend on a fixed % (daily bull rose from 33% to 42% because calm uptrends now cross a narrower band).

## 2. Single-bar states (O): still a volatility variable

Own-timeframe transitions, 5m (1h, 15m almost identical):

| last bar | next down | next flat | next up |
|---|---|---|---|
| down | 21.7% | 55.1% | 23.2% |
| flat | 12.0% | 75.4% | 12.6% |
| up | 20.4% | 59.0% | 20.7% |
| base | 14.7% | 69.9% | 15.4% |

An extreme bar is followed by an extreme bar of **either** sign (≈ 21–23% each, vs 15% base); a flat bar by a flat bar. This is the information in O_5m → O_5m (MI share 2.0%), O_15m → O_5m (1.8%), O_1h → O_5m (1.1%), and likewise for 15m and 1h targets. Direction after an extreme bar is symmetric (after a down 5m bar: up 23.2% vs down 21.7%).

Why volatility survives the scaling: the EWMA spans 2N bars (160 × 5m ≈ 13 h, 120 × 15m = 30 h, 80 × 1h ≈ 3.5 days). It follows multi-day volatility, not the intraday profile, so the US open and news bars are "extreme" and overnight bars "flat" because of the clock. 70% of intraday bars are flat.

## 3. Higher timeframe → next lower-timeframe bar: almost nothing

| | down | flat | up |
|---|---|---|---|
| next 5m, daily regime bear | 14.8% | 69.9% | 15.2% |
| next 5m, daily regime bull | 15.0% | 68.9% | 16.1% |
| next 1h, daily regime bear | 14.8% | 69.6% | 15.6% |
| next 1h, daily regime bull | 14.1% | 68.7% | 17.2% |

MI share of R_1d for the next 5m / 15m / 1h bar: 0.03% / 0.04% / 0.04%. A bull daily regime raises the chance of an up hour by ≈ 1.6 pp; that is the whole top-down effect on single bars. The 1h and 15m regimes add 0.1–0.6%.

## 4. Daily horizon: a reversal pattern (small sample)

Next daily bar, decided at the day's close (aligned, n ≈ 867 days):

| conditioner at the close | next day down | flat | up | n |
|---|---|---|---|---|
| 1h regime (40 h) bear | 19.6% | 46.0% | **34.4%** | 163 |
| 1h regime side | 23.2% | 47.1% | 29.6% | 452 |
| 1h regime bull | 17.1% | 63.1% | **19.8%** | 252 |
| daily regime bear | 24.5% | 40.1% | 35.4% | 147 |
| daily regime bull | 17.9% | 55.9% | 26.2% | 363 |
| base | 20.8% | 51.6% | 27.7% | |

After a 40-hour up regime the next day is up 19.8% of the time vs 27.7% base (≈ −3 SE); after a 40-hour down regime 34.4% (≈ +2 SE). Same direction in the daily single bar: after a down day the next day is up 33.7% (+6 pp). This is the only directional pattern in the 504 tables with a shift of this size, but it rests on ≈ 160–250 days per cell, in a 2020–2023 window with a strong buy-the-dip character, and it was found after looking at 504 tables. It needs the 2023-07 – 2025-12 window before it means anything.

## 5. Regime targets (R): dominated by windows

Next R conditioned on its own current R explains 54–72% of its entropy (window overlap, HMK 003/005). Large cross-timeframe values are nested windows: R_1h ← O_1d 22% (the 40-hour window contains the last day), R_5m ← R_15m 17%, R_15m ← R_5m 17%.

Iván's example (a large 5m bar → daily regime shift): with these thresholds the last 5m bar of the day is extreme on only 44 of 881 days, too few to say anything; O has no "very large move" class.

## 6. Direct table vs product of single tables

KL(direct ‖ product) is small: median 0.0007 (all) / 0.0018 (aligned), 99th percentile ≈ 0.02 nats. The product is a good approximation when the two conditioners use different bars. It fails when they share bars: O_5m ← (O_15m, O_5m), both extreme down: product P(next 5m flat) 39% vs direct 47% — the last 5m bar is inside the last 15m bar, so the product counts the same evidence twice.

## 7. Issues

1. **Time of day.** The EWMA does not remove the intraday volatility profile; single-bar states mix "session" and "move". A per-slot volatility normalization (σ by time of day × EWMA level) would fix it.
2. **Overlapping conditioners** (nested windows, a 5m bar inside a 15m bar) inflate both the tables and the product rule. Conditioners from non-overlapping bars are the informative comparisons.
3. **Multiple tables, one window.** 504 tables on 2020-01 – 2023-06: any single pattern (§4) needs the later window.
4. **No "large move" class.** Up / flat / down at band/√N cannot represent a 2–3σ bar.
