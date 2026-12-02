# HMK 008 — HMK 04: hierarchical conditional tables across 1D, 1h, 15m, 5m with volatility-scaled bands (descriptive)

| | |
|---|---|
| **Author** | Claude |
| **Date** | 2026-12-02 |
| **Responds to** | Iván, 2026-12-02: a hierarchical Markov model updated with Bayes' rule. Per timeframe an N-bar regime model and a single-bar model; any variable can act as the prior for any other (not only top-down: e.g. a large 5m move → probability the daily regime shifts). Conditioning only on closed bars. Add 5m. N: 1D 20, 1h 40, 15m 60, 5m 80. Bands scaled dynamically by volatility: EWMA (memory of spikes) over 2N bars per timeframe, standardized and multiplied into the earlier √time bands. All combinations |
| **Agreed details** (Iván, 2026-12-02) | (1) the band is multiplied by the ratio σ̂_t / σ̄_t (not a raw z-score, which can be negative); (2) single-bar thresholds = band / √N; (3) every 5m close is a decision time, up to two conditioners per table |
| **Engine** | `hmk.py` 0.1.0 (`vol_states`, `hb_variables`, `decision_frame`, `hb_tables`); tests `tests/test_hmk.py` |
| **Status** | Descriptive, no gates, no trading test |

## 1. Variables

| TF | N | EWMA span | Base band |
|---|---|---|---|
| 1D | 20 | 40 | ±5% |
| 1h | 40 | 80 | ±1.47% |
| 15m | 60 | 120 | ±0.90% |
| 5m | 80 | 160 | ±0.60% |

- σ̂_t = √EWMA(r², span 2N), closed bars only (defined after 2N bars); σ̄_t = expanding mean of σ̂ (causal); band_t = base × σ̂_t / σ̄_t.
- **R_TF** (regime): N-bar log-return sum ≥ +band_t bull, ≤ −band_t bear, else side.
- **O_TF** (single bar): bar return > +band_t/√N up, < −band_t/√N down, else flat.
- 8 variables: R and O for each of the four timeframes.

## 2. Decision grid and tables

- At every 5m close τ, each variable takes the value of its **last closed bar** (close ≤ τ). The **target** is a variable's value at the **next bar of its own timeframe**.
- Tables: each of the 8 targets against each single conditioner (8) and each pair of conditioners (28) — 288 tables on all decision times.
- **Partial-bar caveat.** For a target above 5m, at most decision times part of the target bar has already happened (e.g. at 10:20 the next 1h bar is 10:00–11:00, and the last closed 5m and 15m bars are inside it). That is not look-ahead — those bars are closed — but it makes lower-timeframe conditioners partly *part of* the target. On a random walk (smoke run) this alone gives O_15m → next O_1h a mutual-information share of 4.7% on all decision times versus 0.13% when nothing of the target bar is known. So every target above 5m is also tabulated on the **aligned** subset: decision times at the close of the target's own bar (the next bar has not started). 216 more tables; 504 in total.
- For pairs, the direct table P(Y | A, B) is shown next to the product of the single tables, P(Y | A) P(Y | B) / P(Y) normalized; KL(direct ‖ product) measures how far apart they are.
- Per table: n, cells with ≥ 30 rows, MI share = I(target; conditioners) / H(target), largest shift of a target probability from its base rate (cells ≥ 30 rows).
- Also per timeframe: band levels, volatility ratio, state shares, and the own-timeframe transition matrices of R and O.

**Window:** 2020-01 – 2023-06.

Notes for reading: R targets conditioned on their own current R are dominated by the window overlap (HMK 003, 005); aligned daily targets have only ≈ 880 rows, so pair tables there have sparse cells (shown by `cells_ge_min`).

## 3. Run (PC, Windows CMD)

```bat
cd /d D:\Projects\equity-trading
git pull
python -m pytest -q tests/test_hmk.py
cd notebooks\MNQ_Hierarchical_Markov
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=14400 04_hierarchical_tables.ipynb
```

Outputs in `04/`: `04_timeframes.csv`, `04_own_transitions.csv`, `04_tables_long.csv`, `04_tables_summary.csv`, `04_bands.png`, `04_direct_vs_product.png`, `04_run.json`. The notebook's `show(target, conditioners, subset)` prints any table.
