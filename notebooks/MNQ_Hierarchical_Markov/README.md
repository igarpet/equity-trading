# MNQ hierarchical Markov regimes — daily → 1 hour → 15 minutes (HMK)

**Start here:** [`SUMMARY_01_06.md`](SUMMARY_01_06.md) — why, method (including the Bayesian updating), results and corrections for notebooks 01–06.

**Question (HMK 01, descriptive).** What do the video's bull/sideways/bear transition matrices look like for MNQ on daily, 1-hour and 15-minute bars, and how much of their persistence is real rather than built into the 20-bar rule? No trading test.

Protocol: [`HMK 002`](../../discussions/MNQ_Hierarchical_Markov/002_claude_hmk01_transition_matrices.md) (supersedes the withdrawn HMK 001).

| Notebook | Content | Output |
|---|---|---|
| `01_transition_matrices` | 20-bar sum, ±5% (intraday also √time-scaled ±1.04% / ±0.52%); counts, P, persistence vs shuffled returns and non-overlapping blocks, P^2/3/5/20, stationary distribution, run lengths, next-bar up share by state; 2020-01 – 2023-06 and halves | `01/` |
| `02_longer_windows` | 1 h on 40 / 60 bars, 15 m on 60 / 80 bars (daily 20 / ±5% reference); (a) set √time-scaled bands, (b) 3-state HMM on the window return (state means = expected bull / bear returns); same matrices and references as 01 ([`004`](../../discussions/MNQ_Hierarchical_Markov/004_claude_hmk02_longer_windows.md)) | `02/` |
| `03_tier_independence` | Are the daily, 1 h and 15 m states independent? P(child \| parent) and P(child_{t+1} \| child_t, parent) for 15m \| 1d, 1h \| 1d, 15m \| 1h; mutual information vs circular-shift and shuffled-return references; 8 cases ([`006`](../../discussions/MNQ_Hierarchical_Markov/006_claude_hmk03_tier_independence.md)) | `03/` |
| `04_hierarchical_tables` | 1D/1h/15m/5m with N = 20/40/60/80 and EWMA volatility-scaled bands; regime (R) and single-bar (O) states; all targets × single and paired last-closed conditioners on the 5m grid, plus aligned subsets; direct vs product of single tables ([`008`](../../discussions/MNQ_Hierarchical_Markov/008_claude_hmk04_hierarchical_tables.md)) | `04/` |
| `05_hierarchical_tables_v2` | 04 with time-of-day volatility (slot factors × EWMA level), 5-state single bar (big moves \|z\| ≥ 2.5), disjoint-conditioner pair subset; `HMK_CONFIRM=1` → 2023-07 – 2025-12 ([`010`](../../discussions/MNQ_Hierarchical_Markov/010_claude_hmk05_fixes.md)) | `05/`, `05c/` |
| `06_kstep_flatruns` | k = 1–12 bars ahead (direct vs Markov vs time of day) for single bars and regimes on every timeframe; quiet runs → big moves k bars later, same timeframe (with frozen σ) and across all timeframe pairs ([`015`](../../discussions/MNQ_Hierarchical_Markov/015_claude_hmk06_kstep_flatruns.md)); result: quiet runs lower, not raise, big-bar odds; big moves cluster ([`016`](../../discussions/MNQ_Hierarchical_Markov/016_claude_hmk06_readout.md)) | `06/` |

**Data.** MNQ `ohlcv-1m` already on disk; nothing from 2023-07 onwards or 2026 is read.

**Run.** `python -m pytest -q tests/test_hmk.py`, then run `01` (a few minutes). Smoke run: `HMK_SYNTHETIC=1` (random walk; shows the rule's built-in persistence).

**Code.** `src/equity_trading/hmk.py`. The hierarchical HMM engine from HMK 001 is kept there.

**Record.** `withdrawn_hmk001/`: Iván's run `85560a6` of the superseded HMK 001 notebook and its outputs, unchanged (summary in HMK 002 §7). It will not rerun as is: it expects to sit one folder higher.

**Result HMK 01 (run `6bb2ce5`, readout [`003`](../../discussions/MNQ_Hierarchical_Markov/003_claude_hmk01_readout.md)).** The matrices' persistence equals what shuffled returns give under the same 20-bar rule; only sideways (calm) persists beyond it; next-bar up share is the base rate in every state, on every tier.

**Result HMK 02 (run `c50a7b9`, readout [`005`](../../discussions/MNQ_Hierarchical_Markov/005_claude_hmk02_readout.md)).** Longer windows and the HMM raise persistence to 0.90–0.98, all of it matched by shuffled returns for bull/bear; next-bar up share stays within ~1 pp of the base rate in every state.

**Result HMK 03 (run `70084c7`, readout [`007`](../../discussions/MNQ_Hierarchical_Markov/007_claude_hmk03_readout.md)).** The daily state is not independent of the 1 h and 15 m states or transitions (beyond shuffled returns in all 8 cases); mostly a volatility effect (daily bear = turbulent intraday, daily bull = calm) with a smaller directional tilt. 15 m \| 1 h dependence (band) is the window overlap.

**Result HMK 04 (run `a47130c`, readout [`009`](../../discussions/MNQ_Hierarchical_Markov/009_claude_hmk04_readout.md)).** Volatility-scaled bands work; single-bar states still encode volatility (and time of day), not direction; top-down effects on the next lower-timeframe bar ≤ 1.6 pp; one daily-horizon reversal pattern on ≈ 160–250 days per cell.

**HMK 05 run `9e0a7be`:** not read — the time-of-day check failed ([`011`](../../discussions/MNQ_Hierarchical_Markov/011_claude_hmk05_check_failed.md)); engine 0.1.1 fixes it; rerun 05.

**HMK 05 run `7c766f5` (0.1.1):** partial readout [`012`](../../discussions/MNQ_Hierarchical_Markov/012_claude_hmk05_rerun_readout.md); R_15m / R_5m coverage bug fixed in 0.1.2; rerun 05.

**Result HMK 05 (run `831c4b0`, 0.1.2, readout [`013`](../../discussions/MNQ_Hierarchical_Markov/013_claude_hmk05_readout.md)).** Coverage and time-of-day checks pass. Volatility and small reversals across the tiers; no top-down trend continuation.
