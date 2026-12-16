# BTC and ETH bull market lab

**Local paper research · 15 December 2026**

The strongest upside capture below 25% drawdown under both cost assumptions rose from 21.6% in the earlier daily study to **26.7%** in this four-hour replay. The strategy rotated between BTC, ETH and cash, with exposure limited by both trailing volatility and past drawdown. It still missed most of the gains from holding. **None of the 24 profiles met the objective.** The entire replay period had been examined previously.

[Open the local lab](http://127.0.0.1:3210/bull.html) or open Bull-lab.html for a fixed snapshot. Bull-results.csv covers the 24 profiles at both cost levels and two matching hold records. Bull-monthly.csv gives the underlying complete month returns.

## What changed

From 1 January 2020 through 14 December 2026, each portfolio started with 641.25 USDT and carried its high-water mark forward. Positive returns in the table include fees, turnover, slippage and estimated liquidation costs. Drawdown is a loss magnitude. The last two columns use higher fees, higher slippage and four additional minutes before fills.

| Profile | Base return | Drawdown | Upside capture | Quarters ahead | Stress return | Stress drawdown |
|---|---:|---:|---:|---:|---:|---:|
| Buy and hold | +753.82% | 80.37% | 100.0% | — | +751.69% | 80.37% |
| Rotation at full size | +1,472.36% | 75.63% | 73.5% | 16/27 | +1,072.40% | 78.94% |
| Rotation with volatility alone | +361.37% | 29.12% | 32.8% | 12/27 | +313.65% | 29.94% |
| Rotation with peak limit and volatility | +147.25% | 23.43% | 18.9% | 12/27 | +137.78% | 23.73% |
| Rotation with annual sizing and volatility | +258.63% | 24.16% | 26.7% | 12/27 | +222.65% | 24.79% |
| Trend with annual sizing and volatility | +177.67% | 19.45% | 22.4% | 12/27 | +146.77% | 21.50% |

Twelve of the 24 profiles kept drawdown strictly below 25% under both assumptions. The most aggressive rotation model beat holding over the full period, with a 75.63% drawdown. The largest capture of any profile was 80.9% for the full-size ridge model, which lost 79.73% from peak to trough. The trailing-stop rotation profile failed in stress at slightly more than 25%, even though its rounded result reads 25.00%.

**Why participation is still low.** Rotation with annual sizing and volatility invested 23.4% of equity on average and held no position at 899 of 2,540 daily closes. Its longest cash stretch was 100 days. In 2020 it earned 86.30% while holding gained 386.05%. In 2021 it earned 25.44% against 258.88%. It also lost much less in 2022, down 15.02% against 66.86%. The higher-cost drawdown had just 0.21 percentage points of room. Small changes in execution or market conditions could wipe that out. Some other rules spent years in cash when the loss budget became too small for the minimum trade. Bypassing those limits could exceed the risk target.

## The experiment

- **Data and timing.** Public Binance BTCUSDT and ETHUSDT minute OHLC, beginning in August 2017 for training and warm-up. Four-hour forecasts use completed UTC closes. Trading begins at the next eligible open, ordinarily five minutes after the boundary. The 15,240 decision windows span 2,540 days. In 2,541 minutes coverage of the pair was incomplete. Last observations carry forward for marking. Orders at missing paired prices are skipped, including 13 scheduled opens per cost case.
- **Execution.** A static portfolio buys equal USDT amounts of BTC and ETH once and lets weights drift. Fees and slippage compound per side at 10 and 2 basis points in base, 15 and 5 in stress. Cash earns zero. Fractional quantities, 5 USDT minimum orders and a two percentage point band for small position changes apply. First entries from cash can clear the minimum without clearing the resizing band. No leverage or shorts. Minute highs followed by lows provide a conservative drawdown estimate, as the two assets may reach extrema at different times. Real fills, gaps, taxes, lot rounding and queue position can differ.
- **Models.** Trend uses 20- and 50-bar exponential averages. Rotation selects a positive 30/90-day momentum leader and uses a 5% relative switching margin. Ridge fits a regularised direction model on 3-, 14- and 56-day momentum and matured 14-day targets, with a one-day embargo. It refits every 28 days on up to three years. Consensus averages the active models when at least two vote to invest. Consensus depends on the other votes.
- **Sizing.** All four signals run at full exposure, with a 200-day filter and trailing stop, with a 25% annual volatility target alone, with that volatility target plus a portfolio peak limit, with an annual risk allocation, and with that annual allocation applied to volatility-sized signals. Volatility estimates use 30 days of four-hour returns. The peak limit uses four times the remaining cushion above 76% of peak. The stop profile uses an assumed 16% shock, an 8% trailing exit and 24 hours of rest after a stop.
- **Annual adjustment.** For each January, find the largest drawdown D since January 2018 under either cost assumption on the corresponding reference strategy through December. Use a multiplier of one up to 25% historical drawdown, otherwise log(0.75) / log(1 − D). Apply it for the next year. This heuristic reduces size without shrinking every time the account loses. It does not impose a hard drawdown ceiling. A breach fails the risk check, even if the account recovers.
- **Measurement.** Upside capture divides the strategy’s geometric mean return by the holding portfolio’s geometric mean return in the 48 positive benchmark months out of 83 completed months. It is neither total return nor time invested. The historical quarter count excludes the unfinished quarter. Replay profits were never used to adjust a running paper account.

## Hedge fund context

The [Barclay Hedge Fund Index](https://portal.barclayhedge.com/cgi-bin/indices/displayHfIndex.cgi?indexCat=Barclay-Hedge-Fund-Indices&indexName=Barclay-Hedge-Fund-Index&xcode=X304TBH6) is a broad average of reporting hedge funds. Its published calendar returns for 2022 through 2025 compound to 23.84%. Portfolio values use year-end [Bitstamp USDT/USD closing prices](https://www.bitstamp.net/api/v2/ohlc/usdtusd/?step=86400&limit=1&start=1767139200) for 2021 through 2025. Source URLs, observations and the index page fingerprint are in `work/forward-test/fast/industry.json`.

| USD return | 2022 | 2023 | 2024 | 2025 | Cumulative |
|---|---:|---:|---:|---:|---:|
| Annual + volatility rotation | −15.06% | +35.41% | +26.79% | +20.45% | +75.66% |
| Same strategy under stress | −15.81% | +32.09% | +24.32% | +20.14% | +66.09% |
| BTC/ETH hold | −66.88% | +103.73% | +64.67% | −9.37% | +0.70% |
| Barclay index | −8.22% | +9.27% | +9.68% | +12.59% | +23.84% |

The four-year comparison excludes the large 2020 and 2021 rallies and the incomplete 2026 year. This is a secondary comparison over matched calendar years. Risk exposures differ, bot operating costs are excluded, and repeating research on the same history creates selection bias. It cannot establish an edge over hedge funds. The first possible forward index comparison covers calendar 2027, once all twelve months and matching FX observations are available.

## What continues locally

On 15 December 2026 the worker locked four trailing-stop portfolios at 19:49:50 UTC and four volatility-guarded portfolios at 19:52:31 UTC. Both groups reuse a verified price journal and record decisions in a hash chain before simulated fills. The controls retain their original identities. The simulation processes newly closed minutes and makes decisions every four hours. The nightly job reruns the fixed historical comparisons after 00:10 UTC. Repeated runs of the same price history supply no extra independent evidence.

**Eight formal paper tests.** The first scheduled review is 16 December 2027 at 00:00 UTC, after 365 full days. A portfolio must beat zero and holding including and excluding its partial launch day, in both cost cases. It must win at least 75% of 91/91/91/92-day blocks overall and record at least 95% of scheduled decisions. Any drawdown at or above 25% permanently disqualifies the profile. A paired 28-day block bootstrap with 20,000 draws must also have a positive lower bound for daily log outperformance. The published four-hour reports use a one-sided tail of 0.05 / (2 × 10 × k × (k + 1)) at review k, including the two earlier daily trials in that count. Their original separate reviews remain unchanged. This check cannot remove regime risk, selection bias or all statistical uncertainty.

**Four descriptive watch portfolios.** After seeing the replay I fixed all four annual-plus-volatility multipliers at 20:01:39 UTC. The multipliers are 63.02% for trend, 80.84% for rotation, 46.49% for ridge and 57.42% for consensus. They scale the current volatility-sized target. They remain fixed across January, unlike the historical recalibration. This watchlist uses its own future starting prices and keeps its own loss records. It can never earn a formal pass or trigger a deployment. The 20:00 signals were all cash before any risk filter. An empty position is expected when no model has an entry signal.

**Controls.** In TradingYote run `./swarm status`, `./swarm verify`, `./swarm test` or `./swarm lab`. The Mac needs to be awake and connected for on-time decisions. `./swarm stop` pauses the local service. `./swarm start` resumes the same records. After logout or reboot, `./yote start` resumes an enabled worker. An original primary trial pass stops the shared recorder. No automated order routing or cloud resources are enabled by this study.
