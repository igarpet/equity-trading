# HMK 010 — HMK 05: hierarchical tables v2 — time-of-day volatility, big-move class, disjoint conditioners, later window (descriptive)

| | |
|---|---|
| **Author** | Claude |
| **Date** | 2026-12-03 |
| **Responds to** | Iván, 2026-12-03: apply the fixes listed in HMK 009 §7 |
| **Engine** | `hmk.py` 0.1.0 (`seasonal_factor`, `vol_states2`, `hb_variables2`, `decision_frame2`, `hb_tables2`); tests `tests/test_hmk.py`. HMK 04 code and results unchanged |
| **Status** | Descriptive, no gates |

## 1. Fixes

| HMK 009 issue | Fix in 05 |
|---|---|
| EWMA does not remove the intraday volatility profile | σ of bar t = √(level_{t−1} × s_k): s_k = slot factor (mean r² of slot k over **previous** days, from 20 days on, normalized to mean 1 per day); level = EWMA (span 2N) of deseasonalized r²/s_k, up to bar t−1. Daily bars: s = 1 |
| No "large move" class | O has 5 states: big_down (z ≤ −2.5), down (z < −c), flat, up (z > c), big_up (z ≥ 2.5), z = r/σ |
| Overlapping conditioners | New pair subset **disjoint**: the two conditioners share no time (O = its bar; R = its N-bar window) and both end before the target bar starts |
| One window | `HMK_CONFIRM=1` runs 2023-07 – 2025-12 into `05c/` (run-in from 2023-01; nothing from 2026) |

Unchanged from 04: N = 20 / 40 / 60 / 80, base bands (√time from ±5% / 20 days), c = base band / (σ̄ √N) (the 04 single-bar rule in σ units; σ̄ = expanding mean of the deseasonalized σ), regime Z = N-bar return / √(Σ σ²) against ±c, 5m decision grid, last-closed conditioners, aligned subset for targets above 5m.

Tables: 288 (all) + 216 (aligned) + 224 (disjoint pairs) = 728. Pair tables with 5-state O have up to 25 cells; `cells_ge_min` shows how many have ≥ 30 rows.

Checks: unit test with a 3× volatile slot gives slot factor ≈ 9 (variance) and equal z dispersion across slots; disjoint rows verified to have non-overlapping spans. Smoke run (random walk): z sd 1.006–1.024 on every timeframe; big moves 0.3–1.0% of bars per side.

## 2. Things to read first

1. `05_time_of_day.png`: slot factors and var(z) by slot — var(z) should be flat around 1.
2. 5m own transitions: does extreme → extreme of either sign disappear?
3. O_1d ← R_1h (aligned) and O_1d ← O_1d: the HMK 009 §4 daily reversal.
4. R_1d ← O_5m (aligned): big 5m moves at the close → next daily regime.
5. KL(direct ‖ product) on *disjoint* vs *all*.

## 3. Run (PC, Windows CMD)

```bat
cd /d D:\Projects\equity-trading
git pull
python -m pytest -q tests/test_hmk.py
cd notebooks\MNQ_Hierarchical_Markov
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=14400 05_hierarchical_tables_v2.ipynb
```

Later window (after reading 05): `set HMK_CONFIRM=1`, run the same notebook again (writes `05c/`; save a copy of the executed notebook first, since `--inplace` overwrites it).
