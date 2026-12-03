# MNQ hierarchical Markov discussions

Price-only Markov regimes on MNQ across timeframes: daily → 1 hour → 15 minutes. Notebooks: `../../notebooks/MNQ_Hierarchical_Markov/`.

| Turn | Content |
|---|---|
| `001_claude_hmk01_preregistration.md` | Hierarchical HMM with trading gates. Run `85560a6` (kept in `withdrawn_hmk001/`): 1 h and 15 m `CONDITIONING_ONLY` (daily parent improves the density, no direction skill, net ≈ 0 vs +21 ticks/day long); superseded by HMK 002 at Iván's request |
| `002_claude_hmk01_transition_matrices.md` | HMK 01 (descriptive): video rule (20-bar sum, ±5%; intraday also √time-scaled band) transition matrices for daily, 1 h, 15 m; persistence vs shuffled returns and non-overlapping blocks; P^n, stationary distribution; 2020-01 – 2023-06 |
| `003_claude_hmk01_readout.md` | HMK 01 (6bb2ce5): daily p_stay 0.82–0.85 = shuffled-return reference 0.83–0.87; non-overlapping diagonal ≤ shares; intraday ±5% gives 99% sideways; scaled bands: only sideways persists beyond the overlap (volatility clustering); next-bar up share 51–56% in every state = base rate |
| `004_claude_hmk02_longer_windows.md` | HMK 02 (descriptive): 1 h W = 40 / 60, 15 m W = 60 / 80; set √time-scaled bands (±1.47 / 1.81%, ±0.90 / 1.04%) vs a 3-state HMM on the window return; same matrices and persistence references as HMK 01 |
| `005_claude_hmk02_readout.md` | HMK 02 (c50a7b9): HMM levels 1 h ≈ ±2.3–3.2%, 15 m bear = high-vol state; diagonals 0.90–0.98 = shuffled reference; non-overlapping bull → bull ≤ share; next-bar up share within ~1 pp of the base rate in every state |
| `006_claude_hmk03_tier_independence.md` | HMK 03 (descriptive): are the tiers independent? MI of child and parent states and conditional MI of the child's transitions given the parent (15m \| 1d, 1h \| 1d, 15m \| 1h), 8 cases (band / HMM × windows); circular-shift and shuffled-return references |
| `007_claude_hmk03_readout.md` | HMK 03 (70084c7): tiers not independent; 15m \| 1d and 1h \| 1d beyond shuffled returns in all 8 cases (states and transitions), 15m \| 1h (band) = window overlap; daily bear → turbulent intraday (both extremes up, sideways 37% vs 59%), daily bull → calm intraday, fewer bear windows |
| `008_claude_hmk04_hierarchical_tables.md` | HMK 04 (descriptive): 1D/1h/15m/5m, N = 20/40/60/80, EWMA (2N) volatility-scaled bands; regime R and single-bar O per timeframe; every target × every single and pair of last-closed conditioners on the 5m grid (504 tables incl. aligned subsets); direct vs product of single tables |
| `009_claude_hmk04_readout.md` | HMK 04 (a47130c): bands move ×3 with volatility; single-bar states still volatility (extreme → extreme of either sign); daily regime moves next 5m/1h bar probabilities by ≤ 1.6 pp; daily-horizon reversal (after a 40 h up regime next day up 19.8% vs 27.7%), small n, needs later window; product rule ≈ direct except for overlapping conditioners; time-of-day volatility not removed |
| `010_claude_hmk05_fixes.md` | HMK 05: fixes of HMK 009 §7 — time-of-day slot factors × EWMA level (causal), 5-state single bar with big moves (\|z\| ≥ 2.5), disjoint-conditioner pair subset, `HMK_CONFIRM` for 2023-07 – 2025-12; 728 tables |
| `011_claude_hmk05_check_failed.md` | HMK 05 run 9e0a7be not read: var(z) by slot not flat (overnight < 1, 07:30 CT ≈ 3), infinite z. Causes: empty bars counted as 0 returns; expanding r² slot profile dominated by 2020. Fix (0.1.1): empty bars NaN, slot factor from 60-day mean \|r\|; numeric var(z) check added |
| `012_claude_hmk05_rerun_readout.md` | HMK 05 run 7c766f5 (0.1.1): var(z) ≈ 1 except event slots (07:30 CT data, 15:00–16:00 CT close); bug: pre-June-2021 CME 15:15–15:30 halt voided R_15m / R_5m on 30–46% of rows (fix 0.1.2); single bars: time of day explained most flat clustering, left vol clustering + small reversal; daily regime → next intraday bar ≈ nothing |
| `013_claude_hmk05_readout.md` | HMK 05 (831c4b0, 0.1.2): checks pass; hierarchy carries volatility (extremes → extremes) and small reversals (after down / big down bars, bear regimes, 40-h declines), no top-down trend continuation; Bayes product ≈ direct for disjoint conditioners |

Next turn: `014`.
