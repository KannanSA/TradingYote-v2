# TradingYote · BTC and ETH spot study

**15 December 2026 · Local simulations only**

One combination met the historical return and consistency targets after a search across 12,135 configurations. It combines nine differently seeded forests. The strategy was selected after inspecting the later dates, so its performance is exploratory. None of the 14 original finalists cleared all requirements. The existing paper engine still uses its prior strategy.

## Annual selection check

The displayed result is at high risk of overfitting. Ranking the 1,215 nine-forest variants each January from 2022 through 2026 on earlier years only yielded a mean of +5.71% per annual test, compared with +14.92% for the retrospective choice. Each test started with the same 641.25 USDT. These arithmetic means include partial 2026. In 2025 the choice based on 2020–24 lost 15.26% while the retrospective choice gained 19.27%. The ranking used the same neighbour score, a minimum of eight trades per year and at least 80% positive calendar years in each expanding selection period. The search design already reflects knowledge of these dates. See `work/spot/walk.csv` and `walk.py`.

## Results after fees and slippage

| Account period in UTC | Total | Annualised | Maximum drawdown | Higher costs and delay, total | Closed trades |
|---|---:|---:|---:|---:|---:|
| January 2020 through 14 December 2026 | +104.64% | +10.85% | 7.27% | +82.48% | 216 |
| January 2025 through 14 December 2026, starting afresh | +36.55% | +17.30% | 7.99% | +29.32% | 63 |
| July 2018 through December 2019, added after selection | −0.33% | −0.22% | 1.28% | −0.47% | 12 |
| July 2018 through 14 December 2026, continuous | +104.31% | +8.82% | 7.28% | +82.01% | 228 |

Each row begins with 641.25 USDT. This illustrates the earlier £500 assumption at 1.2825 USD per pound, treating USDT as USD. There were no deposits, leverage, short positions, derivatives or staking rewards. Taxes, conversion costs, stablecoin risks, interest on idle cash and exchange failures were excluded. Annualisation uses 365.25 days. Maximum drawdown uses minute closes, so intraminute losses could be larger.

The continuous 2020 account ended at 1,312.28 USDT. BTC contributed 261.52 and ETH 409.50 after estimated fees of 96.65 and slippage of 19.33 combined. It gained in 23 of 28 quarters, including the last partial quarter, and 45 of 84 months. It held an asset 30.8% of the time. A 50/50 fully invested buy-and-hold benchmark returned 754.73% over the same span with 77.81% drawdown at daily closes. Its exposure and risk were substantially higher.

| Calendar year | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 through 14 Dec |
|---|---:|---:|---:|---:|---:|---:|---:|
| Continuing from 2020 | +3.28% | +22.55% | +10.24% | +6.93% | +12.66% | +11.46% | +9.22% |

From January 2025, carrying the same account forward earned **21.74%**. Restarting with the original balance earned **36.55%**. Position caps mean that the same trade can represent a smaller percentage of a larger account. The reset earned 19.27% in 2025 and 14.48% in 2026 through 14 December. It closed 63 trades and gained in seven of eight quarters.

## How the candidate was found

- The source was 9,695,383 usable one-minute BTCUSDT and ETHUSDT candles from [Binance spot archives](https://github.com/binance/binance-public-data), beginning 17 August 2017. The pipeline verifies both source hashes. It excludes empty or malformed minutes and leaves gaps untradable. The training and selection used no news, account credentials, derivatives data or cloud services.
- Training used 66 features from completed hourly candles at four-hour intervals. Inputs cover price movements, relative performance, buying pressure, volatility, volume and calendar cycles. Each quarterly fit used only preceding labels with a one-day embargo. Linear regression, extremely randomised trees, neural networks and an ensemble learned four horizons from eight hours to seven days. A second training run used simulated trade payoffs with stop and profit exits. There are 28 evaluation quarters for each training objective. The post-study model was fitted separately.
- The working goal was at least 10% annualised after costs in the 2020–24, 2025–26 and continuous windows. Checks also covered per-asset gains, trade counts, positive years and quarters, drawdown below 25%, higher costs and a positive lower bound in the later 30-day block resampling test. See `plan.json` for thresholds.
- Of 10,920 initial settings, 229 passed the development screen. There were 2,430 sensitivity replays before selecting 14 representatives. The primary neural model gained 5.37% total in the later period but lost 4.18% in 2026. The original finalists all missed at least one condition. Earlier TradingYote research had also examined these calendar dates.
- Retrospective exploration identified a forest with +30.83% in the later reset window. Eight independent seed changes all gained in that period, with results ranging from +7.08% to +28.26%. Some settings lost money. This led to an additional 1,215 combinations using the median across all nine seeds. Of 150 early qualifiers, one passed the numerical screens after inspecting the later window. The parameter set chosen on earlier data alone lost 6.98% in the later period.
- Frozen candidate `144ce6e741d5` uses 72 trees per seed, 648 trees total. Each forest averages standardised 72-hour and 168-hour predictions. The median across seeds determines the score. Every four hours, the simulator takes the highest eligible score above 0.8. It exits below −0.05, on a 4.5% stop, on a 17% profit trigger, or after 120 hours. Re-entry waits 36 hours. The entry size is capped at half the balance, 300 USDT, and 0.005 BTC or 0.15 ETH. The simulator holds one spot position at a time or stays in cash.
- The base case charges 0.10% per fill and moves the execution price adversely by 0.02%, with a one-minute delay. The stress case uses 0.15%, 0.05% and five minutes. These are assumptions, independent of any particular [Binance account fee tier](https://www.binance.com/en/fee/trading). Fills use observed opens. A trigger is only known after its candle closes. Gaps, lag, rounding and price limits can affect results. Stops do not guarantee an exit price.

## Reliability

The later 30-day block bootstrap on the selected reset path gave a 95% interval of +2.40% to +90.12%. This interval conditions on one chosen rule. A separate centred block bootstrap across the 379 earlier qualifiers gave an approximate multiple-testing p-value of **0.37**. That test does not cover all adaptive choices. The search could plausibly have found this result by chance.

The 2025–26 reset still gained 16.67% after subtracting its three largest winning trades, keeping later trades unchanged. Replaying the same USDT signals at actual USDC candle prices gave +31.71% under base costs and +24.56% under stress. The two markets share the same dates and are closely related. Raising the entry threshold by 15% under stress produced a **1.45% loss**. Eleven of twelve one-at-a-time perturbations remained positive.

After freezing the rule, six earlier quarter-by-quarter fits covered July 2018 to December 2019. July 2018 was the first quarter with at least 1,000 usable prior training examples. Those dates were absent from strategy ranking but were part of the training history for later fits. Both earlier calendar periods were slightly negative. The independent accounting check reproduced all 228 completed trades and three rejected entries in the extended run. Only fresh forward observation can evaluate these frozen settings on an unseen market period.

## Use the files

Open `dashboard/public/spot.html` or choose **Backtest → Spot research** in the local dashboard. The report includes the earlier dates, continuous and reset accounts, a buy-and-hold overlay, trade filters and stress tests.

- `work/spot/initial.csv`, `checks.csv`, `lock.json`, `finalists.csv`, `exploratory.csv` and `consensus.csv` record the selection process. `consensus.json`, `extension.json` and `stress.json` contain detailed results.
- `work/spot/ledgers/144ce6e741d5-full-trades.csv` is the continuous 2020 ledger. The `late` files start with a fresh balance. The `extended` files span July 2018 through the cutoff.
- `work/spot/spot-forest.npz` contains the nine forests refitted on 35,056 labelled examples. Its last target ended 13 December 2026 at 20:01 UTC because of the embargo and four-hour grid. It has no forward performance record. Evaluation used the quarterly models. The live order book model uses different inputs.
- The standalone model archive includes a NumPy loader. Inside its folder, run `python check_model.py` to verify the checksum and test vectors. Supply `--features path.npy` for complete rows of 66 features ordered as in `features.json`. The output contains research scores. The full project provides the feature construction in `ml/spot/features.py`.
- To reproduce the research in the original checkout, run `ml/spot/reproduce.sh` from the project root. It writes a fresh study directory, rebuilds the research features, refreshes the HTML and runs the tests. The original locks and trading state remain separate. The script uses the existing Python environment and installs pinned local research dependencies when needed. Public USDC archive files are cached and verified.
- For a fresh Apple Silicon checkout, follow the main README and run `./setup.sh`. Copy the separate spot downloads into `data/1m/BTCUSDT.parquet` and `data/1m/ETHUSDT.parquet`. Keep the bundled coverage manifest. Run the reproduction command from the project root. The comparison uses the December 2026 snapshot, so later source revisions or a different numerical environment can change results.
