# HMK 012 — HMK 05 rerun `7c766f5` (engine 0.1.1): time-of-day check mostly passes; a second bug voids R_15m / R_5m; fix 0.1.2

| | |
|---|---|
| **Author** | Claude |
| **Date** | 2026-12-03 |
| **Responds to** | Iván: HMK 05 run `7c766f5` |
| **Status** | Partial readout. Tables using R_15m or R_5m are not read (bug below); O variables, R_1h and R_1d are read with the caveats in §1 |

## 1. Time-of-day check (`05_var_z_check.csv`)

var(z) by session block × year (1 = correct scaling):

| block (CT) | 1h 2020–23 | 15m 2020–23 | 5m 2020–23 |
|---|---|---|---|
| overnight 17:00–02:00 | 0.99–1.09 | 1.02–1.10 | 1.02–1.08 |
| Europe 02:00–07:30 | 0.96–1.25 | 0.95–1.02 | 0.99–1.05 |
| US session 08:30–15:00 | 1.02–1.13 | 1.03–1.06 | 1.00–1.02 |
| US data 07:30–08:30 | 0.89–0.99 | 0.98–**1.73** | 0.99–**1.41** |
| close 15:00–16:00 | **1.34–3.15** | **1.23–2.43** | **1.23–2.88** |

The bulk is fixed (overnight, Europe, US session ≈ 1). Two event slots remain above 1: the 07:30 CT data releases in 2021–2022 and the hour after the cash close, rising to ≈ 3 in 2023. Their returns are heavy-tailed (CPI days, after-hours mega-cap earnings at 15:00 CT; before June 2021 also the reopening after the 15:15–15:30 CT halt): a mean-|r| factor scales the typical bar correctly, so these bars show up as big moves. Most big_up / big_down bars will come from these two windows.

## 2. Bug: R_15m and R_5m undefined on a large share of bars

Aligned tables show R_15m / R_5m defined on only 469 of 867 daily closes (54%) and on 70% of hourly closes. Cause: until June 2021 CME halted equity futures 15:15–15:30 CT every day, so those slots are always empty; their slot factor was undefined, and the N-bar variance sum (rolling over the N bar variances) became undefined for the following 60 × 15m / 80 × 5m bars. A systematic, time-of-day-dependent loss — the rows that survive are not a random sample.

Fix (0.1.2): empty bars add zero variance to the N-bar sum (they add zero return to it); a slot without history uses factor 1. Unit test: a slot that never trades leaves R defined on 100% of bars. Notebook 05 now prints R / O coverage by timeframe and year (`05_coverage.csv`); R should be ≈ 100% after warm-up.

## 3. What can be read now (O variables, R_1d, R_1h)

**Single bars after time-of-day scaling** (5m; 1h and 15m alike):

| last bar | next down | flat | up | big_down | big_up |
|---|---|---|---|---|---|
| down | 20.0% | 53.7% | **23.4%** | 1.9% | 1.1% |
| flat | 17.8% | 61.2% | 19.1% | 1.0% | 0.8% |
| up | **20.9%** | 56.5% | 20.1% | 1.2% | 1.3% |
| big_down | 20.6% | 42.2% | **27.4%** | 6.9% | 2.9% |
| big_up | **24.0%** | 49.7% | 20.9% | 2.3% | 3.2% |
| base | 19.0% | 58.5% | 20.3% | 1.3% | 1.0% |

- Flat → flat dropped from 75% to 61% (base 58.5%): most of the HMK 04 "flat clustering" was time of day.
- What remains: (i) after an extreme bar, more extremes of either sign (volatility clustering, strongest after big moves: big_down → big_down 6.9% vs 1.3%); (ii) a small **reversal**: after a down bar the next is up 23.4% vs down 20.0%; after an up bar down 20.9% vs up 20.1%; after a big down, up 27.4%. MI share of O_5m → next O_5m fell from 2.0% to 0.40%.

**Daily regime → next intraday bar:** still ≈ nothing in probability terms. Next 1h up 22.4% in a daily bull regime vs 20.0% in a bear regime (base 21.2%); next 5m up 22.1% vs 19.4%. MI share 0.04–0.08%.

**Daily horizon (aligned, n = 178 / 435 / 254 days):** after a 40-hour bear regime the next day is up 33.7% (base 27.0%); after a 40-hour bull regime 21.7% and flat 60.2%. Same direction as HMK 009 §4, slightly weaker; still a 2020–2023 pattern on a few hundred days.

**Last bar at the close → next daily regime:** last 1h bar up/big up → next daily regime bull 55.6–56.0% (base 40.1%), n = 153 / 25; last 5m bar big down n = 5, big up n = 16 — too few. Part of this is mechanical: the last hour is inside the next day's 20-day window.

## 4. Next

Rerun 05 with 0.1.2 (same command). Then read: coverage table (R ≈ 100%), var(z) check, then all tables including R_15m / R_5m.
