# HMK 011 — HMK 05 run `9e0a7be`: the time-of-day check failed; cause and fix (engine 0.1.1)

| | |
|---|---|
| **Author** | Claude |
| **Date** | 2026-12-03 |
| **Responds to** | Iván: HMK 05 run `9e0a7be` |
| **Status** | The 05 tables are **not read**: the scaling they rest on failed its own check (HMK 010 §2.1). Fixed; 05 to be rerun |

## 1. What failed

`05_time_of_day.png`: var(z) by slot is not flat. 1 h: ≈ 0.5–0.9 overnight, 1.6–1.8 in the US session; 15 m / 5 m: < 1 overnight, up to ≈ 3 around 07:30 CT (US data releases) and > 1 through the US session. `z_sd` is NaN for 15 m and 5 m: some z are infinite.

## 2. Causes (both mine)

1. **Empty bars counted as zero returns.** `session_bars` carries the close forward through bars with no trades, so their return is 0. These zeros entered the slot profile and the EWMA. In thin 2019 overnight slots the slot mean was ≈ 0, giving s_k ≈ 0 and infinite z.
2. **Slot profile from the expanding mean of r².** A squared, never-forgetting mean is dominated by its largest values: the March 2020 overnight moves inflate the overnight slots for the whole window (→ overnight var(z) < 1), and the 2022 CPI/data-release volatility at 07:30 CT is under-weighted by the calm 2019–2021 history (→ var(z) ≈ 3 there).

## 3. Fix (engine 0.1.1)

- Empty bars (no traded minute) are NaN, not 0: excluded from the slot profile, the EWMA and the states (O = undefined for them; they add 0 to the N-bar sum).
- Slot factor = (mean |r| of the slot over the **last 60 days**, from 20 days on)², normalized to mean 1 per day, floored at 0.05. Absolute returns are far less outlier-driven than r², and 60 days lets the profile follow regime changes. Still previous days only.
- Unit test: early crash-sized moves in a quiet slot are forgotten after 60 days (factor back to ≈ 1), a 3× slot gives ≈ 9, empty bars are undefined.
- Notebook 05 now prints the check numerically: var(z) by slot (min / median / max) and by session block (overnight, Europe, US data, US session, close) × year, saved as `05_var_z_check.csv`. Read it first: every cell should be close to 1.

HMK 04 code (`vol_states`) also counted empty bars as zero returns; its daily-to-intraday conclusions are not affected in direction, but its single-bar flat share is slightly inflated.

## 4. Rerun

```bat
cd /d D:\Projects\equity-trading
git pull
python -m pytest -q tests/test_hmk.py
cd notebooks\MNQ_Hierarchical_Markov
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=14400 05_hierarchical_tables_v2.ipynb
```
