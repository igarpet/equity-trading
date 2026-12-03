# HMK 016 — readout of HMK 06 (k bars ahead, quiet runs)

Run: `92a302f`, outputs `notebooks/MNQ_Hierarchical_Markov/06/`. Window 2020-01 – 2023-06, HMK 0.1.2. Descriptive only.

## 1. Single bar O, k = 1–12

- Counted k-step tables ≈ Markov P1^k ≈ time-of-day base. KL(direct ‖ Markov) intraday 0.001–0.003 at k = 6–12. Beyond time of day and one-step, a single bar carries almost nothing forward.
- Exception — volatility clustering after big bars, decaying much slower than Markov implies:

| tf | from | P(big at k=1) | k=3 | k=6 | k=12 | Markov k=3/6/12 |
|---|---|---|---|---|---|---|
| 5m | big_down | 9.8% | 6.9% | 6.0% | 3.7% | 2.4 / 2.3 / 2.3% |
| 5m | big_up | 5.5% | 3.8% | 3.7% | 2.8% | 2.3% |
| 15m | big_down | 9.4% | 7.3% | 3.6% | 3.5% | 2.5 / 2.4 / 2.4% |
| 15m | big_up | 6.2% | 3.8% | 2.5% | 2.5% | 2.4% |
| 1h | big_down | 10.1% | 3.1% | 2.5% | 2.5% | 2.6% |

  Asymmetric: big_down clusters ~2× as strongly as big_up (leverage effect). n(big_down) 5m 3,121, 15m 1,176, 1h 327.
- Direction tilt beyond time of day: reversal. 5m after big_up −3.3 / −4.2 pp up-share at k = 1/2, after big_down +1.8 / +2.7, after down +1.6, after up −1.7; 15m after big_down +3.0 / +4.6. Same sign as HMK 05.
- After a flat bar, big next bar less likely (5m 1.8% vs 2.3%).
- Daily: n(big) 17 / 6 — unusable.

## 2. Regime R, k-step

KL(direct ‖ Markov) grows with k (5m 0.055 at k=6, 0.108 at k=12). This is the overlap mechanism (R at t and t+k share N−k bars), reproduced on random walk in HMK 01. Not evidence of structure.

## 3. Quiet runs → big bar (Iván's hypothesis: many flat bars, then a big one)

Result is the opposite on every intraday timeframe. Lift = P(big at k | run) / P(big at k | time of day).

- 5m, k=1: run 0 → 1.30, 1 → 0.93, 2 → 0.79, 3 → 0.72, 6–8 → 0.56, 9–12 → 0.52, 13–20 → 0.55, 21+ → 0.88.
- P(non-flat next) 5m falls from 45% to ~10% with run length (time of day 41.6%).
- Frozen σ (no EWMA shrinkage during the run) gives even lower lifts (e.g. 0.44), so the effect is not the vol estimate collapsing; quiet persists.
- 15m and 1h: same pattern.
- Only exception: runs 21+ at k = 3–6, lift 1.11–1.30 on 5m/15m (n ~2,100 / 650). Probability of a big bar returns to slightly above base a few bars after a very long quiet stretch. Small, single window.
- Cross-timeframe (16 pairs): quiet lower-tf runs → next bars on other timeframes lift 0.5–0.8. Consecutive flat days 13–20 → next 5m/15m big lift 1.56–1.77 (n 276 / 92); 1h 5.04 with n 23 (noise). Daily targets too thin.

## 4. Caveats

- Time-of-day base is a 60-day slot average; event slots (CPI, FOMC, open) are not separated, so some "quiet → big" or "big → big" residue may be calendar, not state.
- Big bars are |z| ≥ 2.5 under vol scaling; definition of "flat" depends on the band. Different thresholds untested.
- Single window; no confirmation run. Overlapping k-horizons from the same run are not independent; quoted n overstates effective sample.
- No multiple-testing control across 4 tf × 12 k × bins × pairs.

## 5. Conclusion

Persistent information in these state variables is volatility, not direction: big bars (especially down) predict more big bars for ~1–3 h, quiet predicts quiet. The only directional residue is small short-term reversal. The breakout-after-compression idea does not hold at the bar scale tested; the faint 21+ run / k=3–6 lift is the only candidate and needs the later window before being taken seriously.
