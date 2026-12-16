# TradingYote • BTC and ETH re-entry

**15 December 2026 · Local paper research only.** New positions work again in the four repaired simulations. No tested rule has demonstrated consistent outperformance after fees with less than 25% drawdown. The strongest historical base return with the additional trend filter came from the forest. It earned 153.75% while holding gained 753.82%.

[View the latest study on this Mac](http://127.0.0.1:3210/forward.html#compare). The downloadable HTML is a fixed snapshot.

## What stopped trading

A 2% minimum change intended to reduce small rebalances also vetoed entries from cash. After losses, the simulated risk budget fell below the filter. Cash could no longer benefit from a recovery. I verified the four original portfolios ended with no units, then counted the dates after each portfolio's last balance change on which at least one proposed order reached 5 USDT but neither reached 2% of equity. These are inferred opportunities, not a count of independent profitable trades.

| Original model | Last balance change | Affordable signals blocked | Days with no signal | Reserve replay last trade | Reserve DD, base / stress |
| --- | --- | ---: | ---: | --- | ---: |
| Ensemble | 26 May 2022 | 1,602 | 61 | 13 Dec 2026 | 24.18% / 24.21% |
| Trend | 15 Sep 2022 | 1,413 | 138 | 10 Dec 2026 | 24.18% / 24.14% |
| Rotation | 26 May 2022 | 1,034 | 629 | 9 May 2026 | 23.90% / 23.96% |
| Forest | 13 Jun 2022 | 1,426 | 219 | 13 Dec 2026 | 24.25% / 24.30% |

In a separate replay, changing only how the 2% filter treats entries restored trading in all four models. A second constraint still mattered. When very little loss budget remained, even the smallest order could be unaffordable. Forcing a purchase at that point could violate the requested drawdown limit.

## What runs each night

The worker retains the earlier versions as controls. After 00:10 UTC it reruns the chronological training and backtests when a new complete day is available. The original machine learning forest and a new logistic model each refit every 28 days on data available at their own cutoffs. The logistic model uses 28-day after-cost labels and skips the latest two closes at each fit. A separate price rule enters on a 20-day closing high and exits on a 10-day closing low. The participation portfolio averages the original three-model ensemble, the breakout and logistic votes.

Each of the seven signals has three historical comparisons. Every comparison retains the whole equity path and charges buys and sells. Both price paths use their own drawdown budgets. The three bull-market variants can increase their exposure when both assets close above their own trailing 200-day averages. The original 28% annualised volatility target doubles in that state, with gross exposure capped at 100%.

1. **Re-entry** lets fresh, affordable orders bypass the 2% filter. It limits positions to four times the distance above 75% of peak equity. A drop of 8% in a held asset since its regular rebalance open triggers a delayed attempt to sell. The historical combined participation portfolio reached 25.06% drawdown at base costs and 25.05% under stress, failing both cases. A 25% breach disqualifies the account and blocks subsequent risk taking.
2. **Reserve** restores the original 76% sizing floor. When the normal allocation gets too small, a positive signal can use a 5.44 USDT order. At entry the remaining cash alone must exceed 75% of the lifetime peak after allowing for buy costs. The amount is sized to clear the simulated 5 USDT minimum after an 8% decline. Slippage and gaps can leave residual holdings. All four original models had zero unaffordable signals in this replay. The logistic model still had 1,199 risk holds in the base case. Small unsellable positions consumed part of its cash reserve.
3. **200-day filter** also requires each coin to close above its own 200-day average before allocating to it. Cash periods remain possible by design. Rotation's last filtered trade was in November 2025. A valid trade signal is never invented to keep an account busy.

The worker reports all branches. The reserve and moving-average comparisons were developed after viewing prior results. They cannot win the independent forward review or alter committed decisions.

## How much of the rise was captured

Continuous spot accounts from 1 January 2020 through 14 December 2026. The benchmark buys BTC and ETH equally once. Each account starts with 641.25 USDT. Base costs assume 10 basis points in fees and 2 in slippage per side. Stress uses 15 and 5, with an additional four-minute delay. Results include estimated liquidation costs. Peak-to-trough losses use a conservative one-minute high-to-low bound.

| 200-day filter | Base return | Base DD | Stress return | Stress DD | Upside capture | Quarters ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ensemble | +129.84% | 23.32% | +121.89% | 23.35% | 20.4% | 10 / 27 |
| Trend | +114.98% | 23.57% | +101.19% | 23.57% | 20.1% | 9 / 27 |
| Rotation | +85.54% | 22.79% | +81.42% | 23.35% | 16.9% | 10 / 27 |
| Forest | +153.75% | 22.05% | +143.57% | 22.20% | 21.6% | 12 / 27 |
| Breakout | +141.33% | 21.69% | +160.42% | 20.84% | 13.3% | 11 / 27 |
| Logistic | −4.62% | 24.26% | −8.85% | 24.06% | 3.0% | 11 / 27 |
| Participation | +94.03% | 24.03% | +98.94% | 24.12% | 11.1% | 12 / 27 |
| Buy and hold | +753.82% | 80.37% | +751.69% | 80.37% | 100% | — |

Upside capture divides the strategy’s geometric average monthly return by the benchmark's across the 48 complete months with positive benchmark performance. Higher exposure can also increase losses. The forest captured 11.9% in the reserve version and 21.6% with the extra filter. Its full-period average exposure remained low. The historical tape contains 2,541 minutes lacking a usable candle for one or both coins. The replay carries forward the last price for marking and skips missing stop executions until data resumes. The regular execution minutes were available throughout.

## Forward evidence and controls

The original test keeps its sealed code, forecasts and journal. A second, separately dated participation portfolio was committed at 19:36:33 UTC on 15 December 2026 before the new historical results were calculated. Its first simulated buys use the 19:38 and 19:42 opens. It consumes the same closed public candles as the original recorder. Its own forecast chain, entry timing and matching benchmark are separate. The two portfolios share market conditions and are statistically dependent.

The second study uses the same annual tests with half the original bootstrap tail probability. The first scheduled review is **16 December 2027**. Each cost case must be profitable, beat holding, win at least 75% of the quarter blocks, keep drawdown strictly below 25%, achieve at least 95% decision coverage and pass the paired block bootstrap check. There is no live promotion. Shared market history, design choices and regime change still leave overfitting risk.

Use `./swarm status`, `./swarm verify`, `./swarm test` and `./swarm lab` from TradingYote. The Mac needs connectivity and awake time. Opening the app in paper mode after reboot resumes an enabled run. `./swarm stop` and `./swarm start` control the worker independently of the app. The local trial folder contains both original and recovery logs. Preserve the original journal and avoid running a second copy of the snapshot.
