# TradingYote · Historical BTC and ETH study

**As of 15 December 2026 · Offline simulation**  
The selected spot rule lost money after fees on later data. The simple funding hedge beat the filtered hedge. Funding payments explain the gains. Neither the neural networks nor the funding filter demonstrated a reliable advantage. The running paper strategy is unchanged.

## What happened after selection

The following totals cover 1 January 2025 through 14 December 2026 UTC. Each simulation started with 641.25 USDT, an illustrative conversion of £500 at 1.2825 USD per pound with USDT at parity. No deposits or idle cash yield were included. Figures are cumulative unless a year is shown.

| Strategy | 2025 | 2026 to 14 Dec | Total | Higher costs | Net USDT | Completed trades |
|---|---:|---:|---:|---:|---:|---:|
| Simple spot and perpetual hedge | +1.37% | +0.88% | +2.26% | +1.75% | +14.47 | 9 |
| Funding filter | +1.31% | +0.40% | +1.72% | +1.37% | +11.04 | 6 |
| Spot trend and buying pressure | +1.60% | −6.83% | −5.35% | −7.60% | −34.28 | 34 |

The filtered hedge earned 13.71 USDT of net funding and paid 2.11 in fees and 0.56 in slippage. BTC contributed 6.52 and ETH 4.52 after costs. Seven quarters gained and one was flat. Removing funding payments from those same trades gives a loss of 2.67 USDT. The simple hedge earned 18.39 in funding and would have lost 3.92 without it. A new period of weak or negative funding can reverse the result.

A separate continuous replay kept positions and capital across the date boundary. From January 2021 through 14 December 2026 the filtered hedge gained 31.54% and the simple hedge gained 31.68%. Each gained in five full years and the partial sixth year. The filtered hedge gained 18.26% in 2021 alone. With positions carried over, its return from January 2025 fell to 1.54%, versus 2.09% for the simple hedge.

## Historical model training

[Binance spot archives](https://github.com/binance/binance-public-data) start on 17 August 2017. Preparation verified the two Parquet hashes and timestamps. Of 9,796,655 input candles, 4,851,743 BTC and 4,843,640 ETH minutes passed checks for completed days, regular intervals, nonzero volume and trades. The replay leaves gaps untradable. Latest news and Qwen sentiment were excluded because no aligned historical sentiment archive was available.

| Setup | Observations | Decision interval | Prediction horizon | Final labelled examples |
|---|---|---:|---:|---:|
| minute | 8 closed minute bars | 15 min | 5 min | 633,700 |
| hour | 8 closed hourly bars | 1 h | 24 h | 152,845 |
| swing | 8 closed hourly bars | 1 h | 72 h | 149,655 |

For each setup, Alpha is a recurrent network, Hybrid combines LSTM and GRU, and Agreement combines their forecasts using validation loss. The label compares open prices beginning one minute after the decision. Missing observations invalidate the label. Inputs use the native candle features in `engine/backtest/minutes.hpp` or the hourly features in `ml/study/prepare.py`. Historical candles cannot reconstruct queue position or full live depth.

Each year from 2020 to 2024 used forecasts from earlier training data. The last 120 days before the training cutoff were reserved for validation. The split drops labels crossing cutoffs and leaves a day before testing. The 2025 weights stayed fixed through December 2026. Across the 18 asset, model and horizon combinations, later directional accuracy ranged from 48.26% to 52.60%. Forecasts overlap. Accuracy alone says little about trading costs or profit. The six original-engine runs with pre-2020 minute weights produced no fills under its entry conditions.

The 54 evaluation exports and their scores are under `work/study/{setup}-{year}`. The nine separate exports under `work/study/refit` include data through 14 December 2026 and have no fresh evaluation. Each ONNX model takes float32 `features` of shape [1, 8, 8] and returns `prob` of shape [1, 1]. The metadata gives hashes and the earlier frozen model metrics. These weights require matching candle features. Keep them separate from live order book models.

## Selection and execution

- **Spot.** Across two development rounds, 681 of 1,371 strategies made money in 2020–24. Of 84 passing the initial rules, 51 survived a total of 1,008 sensitivity checks. The chosen rule required average hourly taker imbalance over 24 hours above 4%, with price above the 10-day mean and that mean above the 60-day mean. It held one asset, used a 7% stop and 18% target, and exited after at most a week under normal conditions. It gained 48.38% across five positive development years. A multiple-testing check offered little evidence for the result. The rule then failed the later test with two positive quarters out of eight. No replacement was selected using that later performance.
- **Hedges.** In a subsequent experiment, 57 of 90 combinations passed the 2021–24 tests. The highest minimum annual return under higher costs selected the filtered hedge. It required a 60-day mean of at least 0.5 basis points per settlement to enter and exited below −0.25 or at 180 days. The simple comparison used the same 180-day limit with no funding threshold. Orders were scheduled at 02:00 UTC using settlements through midnight. Renewal and risk exits can leave gaps. Later funding data was set aside until selection, but the calendar dates overlap the spot study. This makes the evidence exploratory.
- **Capital.** Each asset started with half the balance. Matching long spot and short perpetual quantities targeted 40% of each asset’s cash per leg, subject to caps and rounding. Separate cash backed the short. The model schedules an early exit below a 35% margin ratio and rejects a run with a ratio at or below 2%, using the highest hourly mark for the short. Neither strategy registered a breach. Those tests approximate margin risk. They cannot reproduce exchange liquidation or guarantee an exit.
- **Costs.** Each fill assumes [spot fees](https://www.binance.com/en/fee/trading) of 0.10% or [perpetual fees](https://www.binance.com/en/support/faq/detail/360033544231) of 0.05%, plus 0.02% adverse slippage. Higher costs are 0.15%, 0.10% and 0.05% respectively. These are scenario inputs. Individual account fees, historical fee changes, taxes, currency conversion, stablecoin risk, forced deleveraging, venue failures and partial fills remain unmodelled.
- **Audit.** The two public Binance USD-M histories each contained 6,798 [funding settlements](https://www.binance.com/en/support/faq/detail/360033525031) from October 2020. An opening mark substituted for missing settlement marks in early records. Entry and exit required actual opens. The independent cash-flow check matched 50 completed hedges across the two separate periods using minute execution prices. Delaying either leg by one or five minutes gave 10.70 to 11.41 USDT for the filtered hedge in the later period and 13.22 to 15.75 for the simple hedge. This delay test keeps the original sizes and decisions fixed.
- **Uncertainty.** Ten thousand resamples of 30-day blocks gave a 95% range of +1.11% to +2.36% for the filtered hedge on the later path. Six trades and shared market conditions limit its usefulness. It cannot estimate the chance of future profit. Evaluating unchanged rules on new paper data would provide stronger evidence than selecting again on these dates.

If you are a UK retail customer, the [FCA ban](https://www.fca.org.uk/news/press-releases/fca-bans-sale-crypto-derivatives-retail-consumers) covers firms selling crypto derivatives such as the perpetual leg. This project simulates the hedges locally. It places no orders.

## Reproduce the study

Open `dashboard/public/study.html` offline. The full project includes the rules in `ml/study`, the archives and coverage manifests in `data/1m`, and the ledger, selection records, results, forecasts and public derivatives responses in `work/study`. The two large spot files are separate. Place them in `data/1m` as `BTCUSDT.parquet` and `ETHUSDT.parquet`. Keep the bundled `coverage.json` for hash verification.

Use the project root and its Apple Silicon setup from the main README. Run `./setup.sh` once in a fresh checkout. The following commands preserve the study directory by rebuilding in a fresh location. The final publishing step regenerates the local report. Fresh numerical environments can give different fitted weights.

```sh
set -e
source .venv/bin/activate
export YOTE_STUDY="$(mktemp -d "$PWD/work/replay.XXXXXX")"
cp -R work/study/derivatives "$YOTE_STUDY/"
cmake --build build --target sample backtest
ml/study/compile.sh
python ml/study/prepare.py
python ml/study/train_folds.py develop
python ml/study/native.py
python ml/study/search.py
python ml/study/select_candidate.py
python ml/study/train_folds.py confirm
python ml/study/test_study.py -v
python ml/study/confirm.py
python ml/study/futures.py
python ml/study/carry.py develop
python ml/study/carry.py confirm
python ml/study/audit.py
python ml/study/test_carry.py -v
for setup in minute hour swing
do
  python ml/study/refit.py "$setup"
done
python ml/study/publish.py
(cd dashboard && node study-test.mjs)
```

The public data reader uses the cached responses when present. The two derivatives manifests identify their URLs and SHA-256 hashes. The selection records preserve parameter choices. The study requires neither account keys nor a cloud deployment.
