# TradingYote • BTC and ETH spot research

**15 December 2026 · Local simulation only.** The annual selection test missed the drawdown target. The highest retrospective returns are sensitive to which years were used to choose the settings. Neither study establishes a reliable future edge. The running paper strategy, sizing limits and model remain unchanged.

## What would we have picked at the time?

Every January from 2022 to 2026, `walk.py` reranked the original 23,848 combinations using only results from 2020 through the preceding 31 December. It rebuilt the committee members and applied the original ranking and minute drawdown checks at each cutoff. All five picks qualified on their earlier data. The forecasts used rolling quarterly fits. The 2025 pick exactly matches the original 2020–24 lock. The strategy families were designed on familiar dates, so this is still a retrospective diagnostic.

| January 2022 through 14 December 2026 | Total after costs | Max drawdown | Total under stress | Max drawdown under stress |
|---|---:|---:|---:|---:|
| Prior-year selections | +79.96% | 37.63% | +53.43% | 38.85% |
| Rule chosen in hindsight | +325.66% | 23.00% | +267.84% | 23.57% |
| Buy and hold | −31.79% | 70.09% | −32.01% | 70.09% |

The rows above carry a single account across years. Separate one-year comparisons with fresh balances beat buy and hold in three of five periods for the prior picks. The prior picks lost 9.83% in 2022, trailed holding in 2023 and 2024, and beat it in 2025 and partial 2026. In four of five periods the prior picks breached 25% drawdown even within the year. The gap to the chart rule includes the effect of later design changes. It is not an estimate of pure statistical bias.

The separate capped nine-forest study tests the 1,215 settings of its final family the same way, applying the original 80% positive-year condition and eight trades per year. The choices matched the original lock in January 2025. On a fresh 2025 balance, that choice lost 15.26% while the later choice made 19.27%. Mean returns over five separate annual tests were 5.71% and 14.92%. The last period ends on 14 December. See `work/spot/walk.csv`.

## How the chart rule was chosen

The first seven searches covered 4,000 trend rules, 3,888 learned forecasts, 4,000 rotation rules, 3,993 rebound rules, 2,972 protective rules, 1,620 combinations and 3,375 committees. None of 170 original finalists passed all checks. The original committee lost 8.13% on a new 2025–26 account and drew down 43.81% over the full period.

We then examined 5,400 market filters, 4,992 drawdown rules and 9,072 ways to deploy idle cash. That makes 43,312 configurations, excluding repeat evaluations, preliminary approximations and later diagnostic reruns. Many trade identically or share signals. Eight variants passed after looking at the later returns. The chart shows the highest-ranked survivor, `82875f6fa76942`. This adaptive search creates substantial overfitting risk.

I used a 25% drawdown threshold, a minimum of 5 wins in 7 calendar periods, and at least 60% wins over one-year horizons starting monthly. Both execution scenarios must beat holding and finish profitable on 2020–24, 2025 onward and the full period. These research thresholds do not act as stop orders. Initial screening used four-hour marks and approximate rolling ratios. Final checks use fresh accounts with entry and exit costs for every 365-day window and minute-close drawdown for each study period.

## What the chart measures

| January 2020 through 14 December 2026 | Annualised | Maximum drawdown | Ending USDT |
|---|---:|---:|---:|
| Retrospective rule | +73.93% | 23.69% | 30,102.80 |
| Buy and hold | +36.14% | 80.28% | 5,480.97 |
| Retrospective rule under stress | +68.15% | 24.10% | 23,800.44 |

Each account starts with 641.25 USDT, an illustrative £500 conversion. Both accounts can invest the whole balance and compound. The simulation omits the running bot’s absolute size caps. The benchmark buys equal monetary amounts of BTC and ETH once and lets the weights drift. Both close out five minutes before the period ends. Neither uses leverage, shorts or derivatives. Idle cash earns zero.

The inputs are 9,695,383 usable one-minute observations from [Binance public spot archives](https://github.com/binance/binance-public-data) starting 17 August 2017. Invalid and zero-volume minutes are excluded. Signals use completed four-hour periods. Orders execute at observed opens on allocation changes, selling first and limiting purchases to available cash. Base fills incur 0.10% fees and 0.02% adverse slippage after one minute. Stress uses 0.15%, 0.05% and five minutes. The base case has 1,292 fills, 3,973.19 USDT of fees and 794.64 USDT of slippage, all included in returns. These assumptions are independent of account-specific [fees](https://www.binance.com/en/fee/trading) and [order filters](https://developers.binance.com/en/docs/products/spot/filters). The test excludes taxes, conversion, stablecoin risk, partial fills, additional market impact and loss of access. Intraminute losses can be larger.

The 66 features include prices, order flow, volume and relative movements. A 96-tree Extra Trees regressor estimates normalised returns and adverse moves at 1, 3, 7 and 14 days. Training excludes incomplete future labels and adds a one-day gap. The verification script checked 34,202 forecast vectors, 32 quarterly fits and a final refit for future research. The last refit generated no historical predictions. The committee also uses the prior nine-forest forecasts. The ML fits respect the time boundary. The choice of models, settings and risk rules used repeated evaluations of the same dates.

Five rebound and rotation rules receive 75% of the initial weight. Five blends of trend and learned forecasts receive 25%. Targets are rounded in quarter steps and normalised. A separate unscaled reference account triggers a defensive state beyond 20% loss from peak until the loss shrinks below 11%. When that state coincides with weak long-term market conditions, the rule goes to cash. In a rising, low-volatility market the rule adds exposure to assets above their 90-day average log price. See `candidate.json` and `candidate.py` for the full thresholds.

## Where it breaks

- The rule beat holding in 46 of 72 monthly starts and 44 under stress. The overlapping periods share many trades. Of 2,176 daily starts, 1,406 won at base costs and 1,305 under stress. The worst year returned −19.85% or −21.68% under stress.
- It lagged in 2020 and 2023 and lost 8.35% during 2022. Including 2019 raised peak-to-trough loss to 30.50%. A 15-minute delay at stressed costs with lot rounding produced 26.28%. Raising the volatility cutoff from 2.50% to 2.75% produced 34.95% under stress.
- Scaling target positions to 70% dropped base drawdown to 18.17% while lowering annualised return to 49.48% and wins to 36 of 72. Buy-and-hold CAGR was 30.48% for BTC alone and 40.68% for ETH alone in the main period.
- The 2025–26 reset gained 40.05% against −54.84% for holding. Applying the same signals to USDC prices with size rounding yielded +40.08% against −54.73%. Both quote markets share dates and assets. The test estimates sensitivity to execution prices.
- Independent Python accounting reproduced the C++ minute equity path, fees and slippage. This checks implementation. A credible forward result requires recording the frozen choices on new data without changing them after observing outcomes.

## Reproduce locally

Open `dashboard/public/swarm.html` directly or choose **Backtest → Swarm vs hold**. The project archive includes source, prior prediction files, USDC archives and saved model weights. The two large USDT downloads are separate. In a fresh Apple Silicon checkout follow the main README, run `./setup.sh`, and place them at `data/1m/BTCUSDT.parquet` and `data/1m/ETHUSDT.parquet`. Keep the supplied coverage manifest. Dependency installation needs network access.

Run `ml/swarm/reproduce.sh` from the repository root. It prints a fresh research directory, rebuilds missing features and market arrays, trains and replays the models and refreshes the HTML. The prior forest predictions supplied by the earlier study can be rebuilt separately via `ml/spot/reproduce.sh`. The saved evidence is under `work/swarm`. The original rankings, yearly choices, model weights, replay targets, trades, daily equity, drawdown sensitivity, sizing and rolling starts are included. Returns and drawdowns in the CSV files use fractions. A separate rebuild from the minute files and the bundled earlier forecasts matched 93 research files byte for byte on this Mac. The local dashboard tests live in `dashboard/swarm-test.mjs` and `dashboard/session-test.mjs`.
 
## Paper engine replay

The dashboard session uses a different strategy. Run `.venv/bin/python ml/swarm/paper_replay.py` from the project root with the compiled backtester to regenerate `work/swarm-paper/comparisons.csv`. The two short BTC and ETH order book recordings from 15 December have contemporaneous Qwen reports. The second recording was made separately without affecting the running session. The research archive contains only the numeric decision fields needed for that replay. Models are alpha, hybrid and agreement. Default execution uses 1 basis point maker, 3 taker and 0.2 slippage. The higher-cost test uses 10, 10 and 2. Each row starts independently. The pnl column marks open inventory at the end, while realized reports the booked component. Fees are included. A no-trade result provides no evidence of profitability. No current news score was projected onto the historical minute candles.
