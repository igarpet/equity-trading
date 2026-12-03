# HMK 015 — HMK 06: k bars ahead (k = 1–12) and quiet runs → breakouts, all timeframes (descriptive)

| | |
|---|---|
| **Author** | Claude |
| **Date** | 2026-12-03 |
| **Responds to** | Iván, 2026-12-03: what happens 2 or more bars after; there may be many flat bars and then a very big one. k up to 12, all timeframes, all bar types, same window |
| **Engine** | `hmk.py` 0.1.2 (`kstep_tables`, `kstep_divergence`, `flat_runs`, `same_tf_flatrun`, `cross_flatrun`); states exactly as HMK 05 |
| **Status** | Descriptive, no gates. Window 2020-01 – 2023-06 |

## 1. What is measured

1. **k bars ahead, counted directly:** P(state_{t+k} \| state_t) for k = 1–12 on 1D, 1h, 15m, 5m, for the 5-state single bar O and the 3-state regime R. Next to it: the **Markov** prediction P1^k (what a memoryless chain implies) and the **time-of-day** expectation (the slot base rates of bar t+k, averaged over the same rows). KL(direct ‖ Markov) per k measures memory beyond one bar; KL(direct ‖ time of day) measures anything beyond the clock.
2. **Quiet runs, same timeframe:** run = number of consecutive quiet bars ending at bar t (quiet = flat, or empty = no trade); bins 0, 1, 2, 3, 4, 5, 6–8, 9–12, 13–20, 21+. State of bar t+k (k = 1–12) per run bin, in three versions: as classified; time-of-day expectation; re-classified with σ **frozen** at its level before the run began (for run 0: σ as of bar t).
3. **Quiet runs across timeframes:** quiet run on A at its last closed bar → next k bars of B, decided at the close of a B bar; all 16 (A, B) pairs; lift = direct / time-of-day expectation.

## 2. Confounds handled in the design

- **Time of day:** long quiet runs are mostly overnight and often end at 07:30 CT or 08:30 CT. Every probability is shown next to the time-of-day expectation for the same target bars.
- **Shrinking EWMA:** during a quiet run σ̂ falls, so the next bar is classed "big" more easily. The frozen-σ version removes that effect; the gap between direct and frozen is how much of a breakout is the scale adapting.
- **Overlap (R only):** regime k-step tables carry the window overlap (a 20–80-bar window shared over k < N steps); on a random walk the smoke run already shows KL(direct ‖ Markov) rising with k for R and ≈ 0 for O.
- **Sample size:** the daily rows (≈ 880 days) split into 10 run bins × 5 states are thin; the notebook prints n per cell.

## 3. Run (PC, Windows CMD)

```bat
cd /d D:\Projects\equity-trading
git pull
python -m pytest -q tests/test_hmk.py
cd notebooks\MNQ_Hierarchical_Markov
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=14400 06_kstep_flatruns.ipynb
```

Outputs in `06/`: `06_kstep.csv`, `06_kstep_divergence.csv`, `06_kstep.png`, `06_flatrun_same_tf.csv`, `06_flatrun_same_tf.png`, `06_flatrun_cross.csv`, `06_run.json`.
