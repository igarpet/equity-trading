# HMK 013 — Readout of HMK 05 (run `831c4b0`, engine 0.1.2): checks pass; the hierarchy carries volatility and small reversals, not top-down direction

| | |
|---|---|
| **Author** | Claude |
| **Date** | 2026-12-03 |
| **Responds to** | Iván: HMK 05 rerun `831c4b0` |
| **Status** | Descriptive readout, 2020-01 – 2023-06. Supersedes the partial HMK 012 §3 (numbers there unchanged for O, R_1d, R_1h) |

## 1. Checks

- **Coverage:** R defined on 99.96–100% of intraday bars in every year; 1D 92.6% in 2020 (warm-up), 100% after. O defined on 98.2–99.5% (empty bars excluded).
- **Time of day:** var(z) ≈ 1 overnight, in Europe and in the US session (0.95–1.13, one cell 1.25). Above 1 only in the two event windows (07:30 CT releases 2021–22, up to 1.73; 15:00–16:00 CT, 1.2–3.2): heavy-tailed bars that the scaling classes as big moves (HMK 012 §1).

## 2. Single bar → next single bar (same timeframe)

Unchanged from HMK 012 §3: volatility clustering (extreme follows extreme, either sign; big_down → big_down 6.9% vs 1.3% on 5m) and a small reversal (after down: up 23.4% vs down 20.0%; after big_down: up 27.4%; after big_up: down 24.0% vs up 20.9%). MI share of the last bar on the next: 0.35–0.47% on 5m, 15m, 1h.

## 3. Regime → next single bar

| conditioner → target | bear regime: next down / up | bull regime: next down / up | base down / up |
|---|---|---|---|
| R_5m → O_5m | 21.0 / 23.5% | 18.9 / 19.6% | 18.9 / 20.3% |
| R_15m → O_5m | 20.4 / 22.1% | 18.9 / 20.2% | 18.9 / 20.3% |
| R_1h → O_15m (aligned) | 20.4 / 21.9% | 18.4 / 21.1% | 18.4 / 20.4% |
| R_15m → O_1h (aligned) | 19.6 / 24.0% | 16.1 / 19.6% | 17.5 / 20.8% |
| R_1d → O_1h (aligned) | 17.5 / 20.0% | 18.3 / 22.4% | 17.9 / 21.2% |

- A **bear** regime (any timeframe) is followed by more extreme bars of both signs, tilted **up** (reversal), and fewer flat bars. Big moves too: R_5m bear → next big_down 2.1%, big_up 1.3% (base 1.3 / 1.0%).
- A **bull** regime is followed by calmer bars with no up tilt beyond the base rate.
- After the scaling, regime states still carry volatility: bear regimes are where volatility is rising faster than the EWMA follows (leverage effect).
- MI shares: 0.04–0.36%. The daily regime adds almost nothing to any intraday bar (0.04–0.09%).

## 4. Daily horizon (aligned, ≈ 860 days)

After a 40-hour bear regime the next day is up 33.5% (base 27.0%); after a 40-hour bull regime 21.7%, flat 60.2%. After a down day, up 31.4%. Same reversal as HMK 009 §4, on a few hundred days per cell.

## 5. Regime targets

Own current regime explains 52–71% of the next (window overlap). Cross-timeframe values are nested windows (R_1h ← O_1d 22%: the 40-hour window contains the last day; R_15m ← R_5m 17%). Disjoint pairs that include R_1d are empty by construction (any conditioner at a daily close lies inside the 20-day window).

## 6. Pairs: direct vs product

KL(direct ‖ product): median 0.0006 (disjoint) / 0.0007 (all) / 0.0018 (aligned) nats, 99th percentile ≈ 0.022. With disjoint conditioners the Bayes product of the single tables reproduces the joint table closely; pairs carry little beyond the stronger single conditioner (example: R_1h & O_5m → O_5m: the regime shifts each row by ≤ 3 pp; after a big down the next 5m bar is up 27–29% in every 1h regime).

## 7. Reading

With volatility, time of day and overlap handled, the hierarchy across 1D → 1h → 15m → 5m carries:
1. volatility (regime and last-bar extremes predict more extremes of both signs), and
2. small short-term **reversals** (after down / big down bars, after bear regimes, after 40-hour declines at the daily horizon).

It does not carry top-down trend continuation: a bull regime on any timeframe does not raise the probability that the next lower-timeframe bar is up beyond its base rate.
