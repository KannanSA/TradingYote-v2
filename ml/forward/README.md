# TradingYote • Local forward test

[Open the four-hour bull market lab](http://127.0.0.1:3210/bull.html) or [read its results and testing protocol](BULL.md). The new comparisons remain paper only.

[Read the follow-up on re-entry, the additional forward account and expanded nightly comparisons](REENTRY.md). This page describes the original account, which remains the control.

**No verified winner as of 15 December 2026.** The three-model portfolio failed on previously examined prices. Four experiments with faster exits controlled historical losses more closely but fell far short of buying and holding. None can send orders. The forward experiment is measuring a hypothesis, with no claim of profitability.

[Open the local dashboard](http://127.0.0.1:3210/forward.html) while the app is running, or choose **Backtest → Forward test**. The downloaded HTML is a dated snapshot.

## What is running

The local worker records BTCUSDT and ETHUSDT minute bars from [Binance public market data](https://developers.binance.com/docs/binance-spot-api-docs/rest-api/market-data-endpoints). It runs without private API keys, remote inference, cloud resources or access to the app’s order path. The separate Qwen filter and paper trading engine do not drive this research.

The three models vote each UTC day. The forest refits every 28 days. A separate low-priority job replays four experimental variants after 00:10 UTC each day using the latest complete days. It recomputes prior fits chronologically for both the full span and the trailing 365 days. The daily experiments never change the primary trial, reset its high-water mark or count as additional attempts to pass. No continuous hyperparameter search uses the incoming results.

On this Mac the worker runs under the current user’s launchd session. It can restart after a process failure. Sleep and loss of connectivity interrupt observation. Opening TradingYote in paper mode after logout or reboot resumes an enabled trial. A deliberate stop persists. Keeping the Mac awake and connected improves coverage. No sleep or power settings were changed.

Run these commands from the TradingYote folder.

| Command | Effect |
| --- | --- |
| `./swarm status` | Read the latest recorded progress and process ID |
| `./swarm verify` | Reconstruct signals and portfolio values, check the journal and independently value the benchmark |
| `./swarm stop` | Pause research and disable app-triggered resume |
| `./swarm start` | Resume the same journal and high-water marks |
| `./swarm test` | Run synthetic checks without using market endpoints |
| `./swarm replay` | Rebuild the initial locked-rule diagnostic from local minute files |
| `./swarm lab` | Recompute the separate exit experiments through yesterday, including the rolling window |

The app’s `./yote stop` stops the trading dashboard and its paper engine. Research has a separate stop command. The daily lab may finish an in-progress replay before it shuts down.

## What counts as unseen

The initial training set contains 3,407 UTC days from 17 August 2017 through 14 December 2026. Earlier searches already examined this history, including the later years. The 43,312 combinations from earlier rounds make the best-looking chart unreliable as a selection test. Repeatedly selecting on a holdout can undermine its independence. See [Bailey and colleagues on backtest overfitting](https://scholarworks.wmich.edu/math_pubs/42/).

At 19:24:40 UTC on 15 December the local worker sealed the input hashes, versions and one prospective rule. The first signal was committed before the simulated 19:26 and 19:30 UTC entries. Only subsequent observation counts. The first partial day counts toward lifetime drawdown and total performance. The first formal review becomes due **16 December 2027 at 00:00 UTC**, after 365 complete UTC days.

- Equal votes come from multi-horizon trend, 12-month rotation excluding the latest 30 days and a 32-tree Extra Trees model. The forest estimates 14-day log returns using daily momentum, relative returns and acceleration. It drops the last two daily closes at each fit and trains only on matured targets.
- A volatility cap uses the higher of trailing 21- and 63-day volatility. Exposure is also limited to four times the remaining cushion above 76% of peak value. The tighter of the two simulated cost accounts determines the cap for both. This can leave the portfolio in cash. Neither limit prevents an overnight gap or guarantees the requested drawdown.
- Each account starts with 641.25 USDT. The benchmark buys BTC and ETH equally once and lets the weights drift. Both use fractional spot quantities, a simulated 5 USDT minimum, cash with zero interest and no leverage. The portfolio normally ignores changes below two percentage points. This is a research balance, independent of live sizing.
- Simulated fills normally use the 00:05 UTC open and 00:09 under stress. Late signals wait until at least the second minute boundary after commitment. The base case charges 10 basis points of fees and 2 of slippage per side. Stress uses 15 and 5. Slippage and fees compound. Equity includes estimated exit costs. The costs column counts executed fills only. Actual account fees may differ.
- Worst drawdown uses a conservative bound from one-minute highs and lows. Both assets may be marked at their highs together and then at their lows together. This can overstate the realised path. Simulated fill prices do not model order queues or exact exchange lot increments.
- At each annual checkpoint, both cost cases must finish positive and ahead of holding with and without the launch stub. At least three of every four quarter blocks in aggregate must win, with each 365-day period split into 91, 91, 91 and 92 days. At least 95% of full-day decisions must be committed. A drawdown of **25% or more** in either simulated strategy permanently disqualifies this trial.
- The annual review also requires a positive lower estimate for mean daily paired log excess using 20,000 circular 28-day block bootstrap draws. The nominal one-sided tail per arm and review number `k` is `0.05 / (2 k (k + 1))`. This reduces the risk of repeated checking. Regime changes can invalidate the statistical assumptions. The implementation refuses to pass when the tail is too small to resolve, beginning at review 22.
- The worker stops after a formal pass. If the trial fails the permanent drawdown rule, it keeps reporting and running the separate diagnostics. No replacement strategy can inherit this test’s observation period.

## What the historical tests found

Continuous accounts from 1 January 2020 through 14 December 2026. Returns include entry, turnover and estimated liquidation. Drawdown is shown as a loss magnitude.

| Simulation | Net | Drawdown | Stress net | Stress drawdown |
| --- | ---: | ---: | ---: | ---: |
| Buy and hold | +753.82% | 80.37% | +751.69% | 80.37% |
| Locked rules | −5.17% | 27.35% | −5.84% | 27.35% |
| Faster exit, combined | +121.74% | 22.38% | +128.41% | 23.66% |
| Faster exit, trend | +111.03% | 22.29% | +114.88% | 23.67% |
| Faster exit, rotation | +95.39% | 21.99% | +94.92% | 23.77% |
| Faster exit, forest | +105.84% | 22.71% | +113.79% | 23.84% |

The locked portfolio breached the drawdown limit on 12 March 2020 and stayed in cash after the next rebalance. The faster exit experiments were developed after seeing this failure. If a held asset closes a minute at least 8% below the regular rebalance open, the strategy attempts to sell the portfolio after one further full minute, or five under stress. A later scheduled rebalance can supersede an unfilled stop. Different execution times explain why the more expensive path can occasionally do better.

**Each faster-exit account won only three of seven calendar periods in both scenarios.** Their base balances stopped changing between May and September 2022 as the remaining exposure budget became too small to trade. Holding cash in falling markets accounts for some wins. A recent replay starting fresh on 15 December 2025 gave the combined model −19.09% versus −51.66% for holding through 14 December 2026. Rotation gained 6.72% in that one window. Overlapping windows provide descriptive evidence only.

The initial diagnostic used 91 distinct chronological forest fits. The historical tape retains 2,541 minutes where at least one instrument lacked a usable candle in the evaluation span. Historical marks use the most recent known close through those gaps. All scheduled execution opens were available. Historical gaps can conceal adverse moves.

## Integrity and recovery

The work folder `work/forward-test` contains `seed.json`, `lock.json`, an append-only SQLite journal, a checkpoint and the current status. The hash chain helps detect changes, with no independent external timestamp authority. The worker checks the code and training input fingerprints and recomputes forecasts on restart. A missed full-day signal becomes a hold. Closed minutes can be downloaded later for an already committed position. No missed trade can be inserted retroactively. A persistent missing or invalid minute stalls forward scoring and surfaces an error. Check the dashboard heartbeat and `work/forward-test/service.log` if coverage stops.

The supplied archive is a snapshot. Keep the original running journal intact and avoid starting a second copy. The matching environment uses Python 3.12.16, the project's `ml/requirements.txt` and additional pinned packages from `ml/spot/requirements.txt` under `work/spot-deps`. The archive excludes private keys, local launch settings and the two large raw minute files. To reproduce historical results in a separate checkout, the accompanying BTCUSDT and ETHUSDT minute Parquets go in `data/1m` as `BTCUSDT.parquet` and `ETHUSDT.parquet`. The journal replay itself does not need those Parquets.
