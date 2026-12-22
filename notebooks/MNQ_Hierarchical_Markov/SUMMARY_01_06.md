# Hierarchical Markov models on MNQ: summary of notebooks 01–06

| | |
|---|---|
| **Instrument** | MNQ front contract, 1-minute Databento bars, CME day 17:00–16:00 Chicago |
| **Window** | 2020-01-01 to 2023-06-30 (882 days). 2023-07 onwards has not been used in these notebooks |
| **Timeframes** | 1D, 1h, 15m (01–03); 1D, 1h, 15m, 5m (04–06) |
| **Type of study** | Descriptive. No trading rule, no costs, no P&L |
| **Code** | [`src/equity_trading/hmk.py`](../../src/equity_trading/hmk.py), version 0.1.2 |
| **Written** | 2026-12-22 |

## 1. Conclusions

1. **The states carry information about volatility, very little about direction.** Big moves are followed by more big moves, and quiet bars by quiet bars.
2. **The high persistence of the bull and bear regimes comes from the rolling window.** Shuffled returns, which have no memory, give the same 0.82–0.98 diagonal.
3. **The timeframes are not independent.** The daily state changes the intraday probabilities, but mainly by changing how turbulent the session is. Once volatility is removed, the daily regime explains less than 0.1% of the uncertainty in the next intraday bar.
4. **Bayesian updating works as arithmetic.** When two pieces of evidence do not share bars, multiplying their updates reproduces the directly counted table. The limit is the evidence, not the method: each update is small.
5. **The only directional effect is a small short-term reversal**, for example 27.4% up against 20.6% down after a big down 5m bar. It has not been tested on later data or against costs.
6. **Quiet stretches do not announce a big move.** On 5m they lower the chance of one.

Two statements in the 06 readout ([`016`](../../discussions/MNQ_Hierarchical_Markov/016_claude_hmk06_readout.md)) need correcting; see §8.

## 2. Why we did this

The starting point was a video that labels each day bull, bear or sideways from its last 20 days, builds a transition matrix, and reads a high "bull → bull" probability as a tradable edge. The extension proposed here was hierarchical:

- a higher timeframe gives a **prior** (what kind of day is it?);
- lower timeframes give **evidence** that updates it;
- if the updated probability of a direction is reliably above 50%, it can be exploited over many trades.

That requires four things to be true, and the notebooks test them in order:

| Requirement | Notebook |
|---|---|
| The states persist for a real reason, not because of how they are built | 01, 02 |
| One timeframe says something about another | 03 |
| Combining timeframes with Bayes' rule gives correct probabilities | 04, 05 |
| The information lasts, or appears, more than one bar ahead | 06 |

An earlier attempt, a hierarchical hidden Markov model with a trading test, was withdrawn because it was not the study requested. It is kept in [`withdrawn_hmk001/`](withdrawn_hmk001/).

"Hierarchical" here means conditional probability tables across timeframes. From 04 on it is not a single model fitted jointly to all timeframes.

## 3. Method

### 3.1 Two kinds of state

- **Regime R**: the sum of the last N bar returns compared with a band. Values: bear, side, bull.
- **Single bar O**: the last closed bar's own return. Values: down, flat, up; from 05 on also big_down and big_up.

| Timeframe | N (04–06) | Base band on the N-bar return |
|---|---|---|
| 1D | 20 | ±5% |
| 1h | 40 | ±1.47% |
| 15m | 60 | ±0.90% |
| 5m | 80 | ±0.60% |

The intraday bands are the daily ±5% scaled by the square root of time.

### 3.2 Transition matrix

$$P_{ij} = P(S_{t+1}=j \mid S_t=i) = \frac{\text{count}(i \to j)}{\text{count}(i \to \cdot)}$$

If the chain is truly Markov (only the current state matters), the k-step matrix is $P^k$ and the expected time in a state is $1/(1-P_{ii})$.

Two different questions are easy to confuse:

- $(P^{20})_{ii}$ is the chance of **being** in state i 20 bars later, allowing exits and returns.
- $(P_{ii})^{20}$ is the chance of **never leaving** it for 20 bars. With $P_{ii}=0.82$ that is about 2%.

### 3.3 Why the regime matrix looks so persistent

Two consecutive 20-day sums share 19 of their 20 days. "Bull tomorrow with probability 0.82" therefore mostly restates what is already known; it does not say tomorrow will be an up day. Two references measure how much is built in:

- **Shuffled returns**: same returns in random order, same rule. Whatever persistence remains is produced by the overlap.
- **Non-overlapping blocks**: compare one 20-bar block with the next, with no shared bars.

### 3.4 Bayesian updating

Let $Y$ be the next bar's state, and $A$ and $B$ two pieces of evidence, for example the last closed 1h bar and the last closed 5m bar.

**One piece of evidence.** Bayes' rule is

$$P(Y \mid A) = P(Y)\,\frac{P(A \mid Y)}{P(A)}$$

The prior $P(Y)$ is multiplied by an update factor. That factor also equals $P(Y \mid A)/P(Y)$, so it can be read straight from a counted table. A factor of 1 means the evidence says nothing.

**Two pieces of evidence.** If $A$ and $B$ are independent once $Y$ is known,

$$P(Y \mid A,B) \;\propto\; P(Y)\cdot\frac{P(Y \mid A)}{P(Y)}\cdot\frac{P(Y \mid B)}{P(Y)} \;=\; \frac{P(Y \mid A)\,P(Y \mid B)}{P(Y)}$$

and the result is rescaled so that the states add to 1. This is the **product** table. The **direct** table simply counts $P(Y \mid A,B)$ on the rows where both occurred. Comparing the two tests the independence assumption.

Three rules follow:

- **Multiplying the raw probabilities is not an update.** P(daily bull) × P(15m bull) is the chance of both at once if they were independent. It is always smaller than either and does not give the chance of an up move.
- **Any timeframe can be the prior.** The formula is symmetric in $A$ and $B$, which is why all combinations were tabulated, both top-down and bottom-up.
- **Shared bars break it.** The last 5m bar can lie inside the last 15m bar. Multiplying both counts the same move twice.

**Worked example (notebook 05).** Next 5m bar, given that the last 1h bar was down and the last 5m bar was down, using rows where the two share no time (219,645 rows, 8,030 in this cell):

| Next 5m bar | big_down | down | flat | up | big_up |
|---|---|---|---|---|---|
| Prior | 1.3% | 18.9% | 58.5% | 20.3% | 1.0% |
| Factor from 1h down | ×1.45 | ×1.09 | ×0.91 | ×1.14 | ×1.16 |
| Factor from 5m down | ×1.46 | ×1.06 | ×0.91 | ×1.15 | ×1.11 |
| **Posterior (product)** | 2.7% | 21.6% | 48.0% | 26.3% | 1.3% |
| **Direct count** | 2.8% | 21.3% | 47.4% | 26.8% | 1.6% |

The product matches the direct count to within 0.6 percentage points. It also shows the main finding of the project: the evidence raises **both** down and up and lowers flat. That is a volatility update. The directional part is the difference between 28.4% up and 24.2% down (direct count, big moves included).

### 3.5 Causality and scaling

- **Only closed bars are used as evidence.** The forming higher-timeframe bar is never read.
- **Aligned rows.** At 10:20 part of the 10:00–11:00 bar has already happened. For targets above 5m, results use only decisions taken exactly when the target bar starts.
- **Volatility scaling (04).** Bands move with an EWMA of volatility with span 2N.
- **Time-of-day scaling (05).** Each bar is measured as $z = r/\sigma$, where σ combines the volatility level up to the previous bar with a typical-size factor for that time of day, taken from the previous 60 days. A big move is $|z| \ge 2.5$.

### 3.6 How dependence is measured

- **Mutual information (MI)**: how much knowing one state reduces uncertainty about another. It is reported as a share of the target's total uncertainty; 0% means no information.
- **KL divergence**: the distance between two probability tables, used for direct against product and direct against Markov. Zero means identical.

## 4. Notebooks 01 and 02: is the persistence real?

**01** applied the video's rule on a 20-bar window. **02** used longer intraday windows and compared fixed bands with a 3-state hidden Markov model (HMM) that chooses its own levels.

| Case | P(stay) bear / side / bull | Same rule on shuffled returns | Non-overlapping blocks |
|---|---|---|---|
| 1D, 20 bars, ±5% | 0.85 / 0.83 / 0.82 | 0.83 / 0.85 / 0.87 | 0.29 / 0.44 / 0.21 |
| 1h, 40 bars, band | 0.90 / 0.93 / 0.90 | 0.90 / 0.91 / 0.91 | 0.22 / 0.61 / 0.19 |
| 1h, 60 bars, HMM | 0.98 / 0.96 / 0.97 | 0.97 / 0.95 / 0.97 | 0.45 / 0.56 / 0.18 |
| 15m, 80 bars, band | 0.93 / 0.95 / 0.93 | 0.93 / 0.94 / 0.94 | 0.23 / 0.66 / 0.21 |
| 15m, 80 bars, HMM | 0.97 / 0.97 / 0.97 | 0.98 / 0.96 / 0.98 | 0.37 / 0.42 / 0.34 |

![Transition matrices, overlapping (top) and non-overlapping (bottom)](02/02_matrices.png)

- **Bull and bear persistence is essentially the overlap.** Longer windows raise the diagonal, and the shuffled reference rises with it.
- **Sideways intraday persists slightly more than chance.** Calm periods cluster, which is a volatility effect.
- **A literal ±5% does not work intraday:** about 99% of bars or more are sideways.
- **The next bar's direction does not depend on the regime.** On 1h and 15m, the share of up bars stays within about 1 point of its average (52.3% and 51.6%) in every usable state. On 1D it is 52–56% by state against 54.2%, within sampling error.

## 5. Notebook 03: are the timeframes independent?

No. Eight combinations of window and method were tested against returns shuffled across days within each time of day.

| Link | Result against shuffled returns |
|---|---|
| 15m given 1D | Dependent in all 8 cases (p = 0.005) |
| 1h given 1D | Dependent in all 8 cases (p = 0.010–0.025) |
| 15m given 1h, bands | No excess; explained by shared bars |
| 15m given 1h, HMM | Dependent (p = 0.005) |

P(15m state) by the previous day's state (15m window of 80 bars, bands):

| Daily state | 15m bear | 15m side | 15m bull |
|---|---|---|---|
| bear | 34.3% | 36.9% | 28.9% |
| side | 17.6% | 62.4% | 20.1% |
| bull | 12.4% | 66.5% | 21.1% |
| all days | 18.8% | 59.2% | 22.0% |

A daily bear state makes **both** intraday extremes more likely. A daily bull state makes the session calmer, not more bullish. The dependence is mostly volatility, so the next step was to remove volatility and see what was left.

## 6. Notebooks 04 and 05: Bayesian tables across four timeframes

**04** built 504 tables: every state of every timeframe against every single piece of evidence and every pair. It showed that the EWMA alone leaves the daily volatility cycle in place, so "flat" often just meant "overnight". **05** fixed this, added the big-move class and added pairs that share no bars. It gave 728 tables and replaces 04 for single-bar results.

**Does the Bayes product hold?** Yes, when the evidence does not overlap. The median KL between the direct and product tables is 0.0006 for the pairs that share no bars. The largest gaps among those pairs (up to 0.044) are for the next 1h regime, whose 40-hour window contains the evidence itself.

**Last 5m bar → next 5m bar:**

| Last bar | big_down | down | flat | up | big_up |
|---|---|---|---|---|---|
| big_down | 6.9% | 20.6% | 42.2% | 27.4% | 2.9% |
| down | 1.9% | 20.0% | 53.7% | 23.4% | 1.1% |
| flat | 1.0% | 17.8% | 61.2% | 19.1% | 0.8% |
| up | 1.2% | 20.9% | 56.5% | 20.1% | 1.3% |
| big_up | 2.3% | 24.0% | 49.7% | 20.8% | 3.2% |
| all bars | 1.3% | 19.0% | 58.5% | 20.3% | 1.0% |

**How much each source explains** (share of the target's uncertainty):

| Evidence → target | MI share |
|---|---|
| Last bar → next bar, same timeframe (5m, 15m, 1h) | 0.35–0.47% |
| Daily regime → next 5m, 15m or 1h bar | 0.04–0.09% |
| Regime → its own next value | 52–71% (window overlap) |

- **Top-down.** With a daily bull regime the next hour is up 22.4% of the time, against 20.0% with a bear regime and 21.2% on average. A bull regime does not produce trend continuation of useful size.
- **Bottom-up.** The same picture: volatility and reversal. After a big down 15m bar the next hour is up 29.1% against 20.8% on average, but on only 275 cases.
- **Daily target.** After a 40-hour bear regime the next day is up 33.5%, after a bull regime 21.7%, against 27.0% on average. Each is about two standard errors from the average, found among hundreds of tables, so it is a hypothesis for later data and not a result.

## 7. Notebook 06: up to 12 bars ahead, and quiet stretches

**Several bars ahead.** For single bars, the directly counted k-step tables stay close to $P^k$ (KL about 0.001–0.003 intraday). The exception is big moves, whose effect fades much more slowly than a Markov chain allows:

| Chance of a big move after a big down bar | k=1 | k=3 | k=6 | k=12 | Markov, k≥3 |
|---|---|---|---|---|---|
| 5m | 9.8% | 6.9% | 6.0% | 3.7% | 2.3–2.4% |
| 15m | 9.4% | 7.3% | 3.6% | 3.5% | 2.4–2.5% |
| 1h | 10.1% | 3.1% | 2.5% | 2.5% | 2.6% |

Down moves cluster more than up moves: after a big up 5m bar the k=1 figure is 5.5%.

**Quiet stretches.** The idea tested was that many flat bars precede a very large one. Lift is the chance of a big move divided by its normal chance at that time of day (5m, next bar):

| Quiet bars so far | 0 | 1 | 2 | 3 | 5 | 6–8 | 9–12 | 13–20 | 21+ |
|---|---|---|---|---|---|---|---|---|---|
| Lift | 1.30 | 0.93 | 0.79 | 0.72 | 0.68 | 0.56 | 0.52 | 0.55 | 0.88 |
| Lift, volatility frozen at the start of the stretch | 1.30 | 0.91 | 0.76 | 0.67 | 0.64 | 0.51 | 0.44 | 0.44 | 0.68 |

![Chance of a big move by quiet run length](06/06_flatrun_same_tf.png)

- On 5m the relation is clear. On 15m and 1h it points the same way but is noisier, because there are few big moves in each group.
- On 1D there are only 17 big down days and 6 big up days, so nothing can be concluded.
- Across timeframes the picture is mixed. Quiet 5m or 15m stretches mostly lower the odds on each other. After 9 or more quiet 1h bars, however, the next 5m bar shows no reduction, and after 13 or more its lift is about 1.4. That rests on roughly 290 separate hours and is untested.

## 8. Corrections to the 06 readout (`016`)

1. **The "21+ quiet bars" pickup is withdrawn.** `016` called a lift of 1.11–1.30 at 3–6 bars ahead the one candidate for the breakout idea. It does not hold up:
   - On 5m at k=3 it is 56 big moves observed against 51 expected; at k=6, 61 against 53. Both are within chance.
   - With volatility frozen, the lift at k=3–6 is 0.87–1.04, so there is no excess.
   - The larger lifts at k=11–12 are probably contaminated. Bars without trades count as quiet, so holiday closures create long "quiet" stretches whose only valid targets are the first bars after reopening.
2. **The reversal figures were mislabelled.** The "pp" figures in `016` §1 (for example −3.3 after a big up 5m bar) are changes in P(up) − P(down) relative to the time of day, not changes in the share of up bars.
3. **The cross-timeframe statement was too general.** `016` gave a lift of 0.5–0.8 for all pairs; §7 above has the accurate version.

## 9. Known limitations

**Affecting 05 and 06, not yet fixed:**

- **Bars after a gap in trading.** The first bar after empty bars carries several bars of return but is judged against one bar's volatility, so it is called "big" too often. This affects the 15:15–15:30 CT halt before June 2021 and holiday reopenings.
- **Session opens.** The first bar of each session includes the daily break or the weekend. Quiet stretches and k-step pairs also run across sessions.
- **The flat threshold drifts.** It depends on average volatility since the start of the data, while the big-move threshold is fixed at 2.5σ.
- **News times.** Scheduled releases at 07:30 CT and the hour after the cash close still have more big moves than the scaling expects.

**Affecting how results are read:**

- **One window.** Everything comes from 2020-01 to 2023-06. The later-window run of 05 (`HMK_CONFIRM=1`) has not been done.
- **Many tables.** Hundreds were examined with no correction for multiple testing.
- **The shuffle in 03 also removes volatility clustering**, so part of the dependence it detects is that clustering.
- **HMM parameters in 02 and 03 use the whole window.** Only the state assignment is free of look-ahead.
- **Costs were not considered.** A shift of a few percentage points in a probability is not evidence of a profitable trade.

## 10. Where this leaves the question

| Original hope | Finding |
|---|---|
| A persistent bull state gives a directional edge | No. The persistence is the window |
| Higher timeframes give a directional prior | Barely. They give a volatility prior |
| Bayes' rule can combine timeframes | Yes, if the evidence does not share bars |
| Many small updates add up to a strong probability | Not here. Pairs add little to the stronger single source |
| A quiet market precedes a big move | No on 5m, where it is measured best |

What could justify further work: the volatility information, for sizing, stop distance or deciding when not to trade; and the short-term reversal, provided it survives the fixes in §9, the 2023-07 to 2025-12 window and then costs.

## 11. Notebooks and readouts

| Notebook | Readout |
|---|---|
| [`01_transition_matrices`](01_transition_matrices.ipynb) | [`003`](../../discussions/MNQ_Hierarchical_Markov/003_claude_hmk01_readout.md) |
| [`02_longer_windows`](02_longer_windows.ipynb) | [`005`](../../discussions/MNQ_Hierarchical_Markov/005_claude_hmk02_readout.md) |
| [`03_tier_independence`](03_tier_independence.ipynb) | [`007`](../../discussions/MNQ_Hierarchical_Markov/007_claude_hmk03_readout.md) |
| [`04_hierarchical_tables`](04_hierarchical_tables.ipynb) | [`009`](../../discussions/MNQ_Hierarchical_Markov/009_claude_hmk04_readout.md) |
| [`05_hierarchical_tables_v2`](05_hierarchical_tables_v2.ipynb) | [`013`](../../discussions/MNQ_Hierarchical_Markov/013_claude_hmk05_readout.md), bottom-up in [`014`](../../discussions/MNQ_Hierarchical_Markov/014_claude_hmk05_bottom_up.md) |
| [`06_kstep_flatruns`](06_kstep_flatruns.ipynb) | [`016`](../../discussions/MNQ_Hierarchical_Markov/016_claude_hmk06_readout.md), with the corrections in §8 |
