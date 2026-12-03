# HMK 014 — HMK 05 bottom-up: lower-timeframe bars and regimes → the next higher-timeframe bar / regime

| | |
|---|---|
| **Author** | Claude |
| **Date** | 2026-12-03 |
| **Responds to** | Iván: "what about the opposite, from bottom to top" |
| **Status** | Readout of the bottom-up tables already in HMK 05 run `831c4b0` (aligned subset: decided at the close of the target's own bar, so nothing of the target bar is known). No new run |

## 1. Lower-timeframe last bar → next higher-timeframe bar

| conditioner (last bar at the close) | next 1h down / up | next 15m down / up |
|---|---|---|
| last 15m down | 17.9 / **24.1%** | — |
| last 15m big_down (n 275) | 18.5 / **29.1%** (big_down 7.3%) | — |
| last 15m big_up (n 197) | 17.8 / 25.9% | — |
| last 5m down | 18.6 / 23.4% | 19.2 / 23.4% |
| last 5m big_down | 16.2 / 27.9% | 19.5 / 25.5% |
| last 5m big_up (n 217 / 843) | 15.7 / 24.0% | 21.2 / 22.3% |
| base | 17.5 / 20.8% | 18.4 / 20.4% |

Same structure as within a timeframe: volatility (big moves predict big moves) and a **reversal after down / big-down bars** (the next hour is up 24–29%). After a big up bar the next hour also leans up (24–26%, n ≈ 200: continuation, or simply the up drift plus higher volatility). MI shares 0.2–0.3% (1 h target), 0.3% (15 m).

Lower regime → next higher bar: 15 m bear regime → next hour up 24.0% vs down 19.6%; bull → calmer (flat 62.5%). Again volatility plus reversal.

## 2. Into the daily bar (≈ 840 days)

- Last 1h bar of the day down → next day up 34.0% (n 103); big down 40% (n 20). Last 5m bar up → next day up 31.7% (n 164), down → 22.7% (n 163): the opposite direction of the 1h pattern.
- 15 m regime at the close: bear → next day up 31.9%, bull → 22.2% (same reversal as the 40 h regime, HMK 013 §4).
- **Small-sample bias:** with ≈ 840 rows, the expected MI of an unrelated 5-state conditioner is ≈ (5−1)(5−1)/(2·840) ≈ 0.0095 nats ≈ 0.8% of the target's entropy — the size of every single-conditioner MI into the daily bar (0.5–0.9%). For pairs (25 cells) the bias is ≈ 4.7%, the size of the largest pair values (3–4.6%), and the large direct-vs-product gaps for daily targets (KL 0.016–0.033) are the same effect. Bottom-up information into the next daily bar is not distinguishable from noise on this window, except possibly the regime-reversal pattern that appears consistently across 15 m, 1 h and 1 D regimes.

## 3. Lower → next higher regime

R_1h ← last 15m big_down: bear 34.8% vs 20.8%; R_1d ← last 1h up / big_up: bull 55.6 / 60.0% vs 40.4% (n 153 / 25). Largely mechanical: the conditioning bar is inside the next regime's window (R_1h ← R_15m 13%, R_15m ← R_5m 17% are nested windows).

## 4. Reading

Bottom-up shows what top-down showed: volatility and short-term reversal, now carried from the last lower-timeframe bar into the next higher-timeframe bar. Into the daily bar the sample is too small for anything except the regime-reversal pattern, which needs the 2023-07 – 2025-12 window.
