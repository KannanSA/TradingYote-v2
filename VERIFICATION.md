# TradingYote local research · 15 December 2026

**Spot benchmark and selection risk.** The [swarm dashboard](dashboard/public/swarm.html) and [research notes](ml/swarm/README.md) compare earlier selections with later choices. Choosing every January from prior years yielded 37.63% drawdown from 2022, above the 25% target. The chart winner came from an adaptive search. The running paper strategy remains separate. See the [home server guide](infra/HOME.md) for the optional Docker configuration.

**Earlier capped spot study.** Open [the interactive BTC and ETH study](dashboard/public/spot.html) or read [the methods and results](ml/spot/README.md). One retrospective candidate gained 10.85% annualised from 2020 through 14 December 2026, falling to 8.82% with the earlier history included. All preselected finalists missed at least one condition. The paper engine remains unchanged.

**Later study.** [Real candle training and strategy search](ml/study/README.md) included new models, a separate cost model and simulated derivatives. Open [the comparison](dashboard/public/study.html) for those results. The sections below describe the original paper baseline.

**All six original historical replays lost money.** Across these independent simulations, the strategy lost between 92.6% and 94.6% of starting capital. Keep paper trading. The earlier strategy tests also lost money on a short recorded order book. No exchange orders were sent.

## Local Qwen comparison

I classified public news with Qwen3.6-35B-A3B-4bit on the Mac before collecting 15,213 new BTC/USDT and ETH/USDT events between 17:44:11 and 17:46:14 UTC. The same ticks and execution assumptions were used in each replay. The frozen report covered 19 items from four publishers and three additional page reads. No timely X item was available for this sample.

| Strategy | Fills | Round trips | Fees in USDT | Net PnL in USDT |
|---|---:|---:|---:|---:|
| Recurrent baseline | 15 | 7 | 0.18368 | −0.08622 |
| With Qwen entry filter | 0 | 0 | 0 | 0 |

The baseline retained open exposure at the end. The filter declined all 6,499 positive tick signals. Consecutive ticks can reflect the same opportunity. This result is identical to holding cash. The sample is far too short to establish any edge.

During verification I corrected publisher weighting and recomputed both scores using the original per-item votes. The decisions remained unchanged. BTC scored −0.709 with no positive publisher and ETH scored +0.482 with only one. Both were ineligible. The corrected playback input is included as `work/signal.jsonl`. The system rejected a replay pairing this decision with an older, disjoint tick recording. A later paper session with ETH eligible produced a simulated fill while BTC remained blocked.

The six minute-history runs below exclude Qwen. Historical articles, model outputs and first-observed timestamps covering those years were unavailable. Applying a current score to old prices would create look-ahead bias.

## Full one-minute history

Binance Spot · 17 August 2017 at 04:00 UTC through 15 December 2026 at 17:27 UTC, inclusive. Both instruments are quoted in USDT. Each test begins independently with 641.25 USDT, using an illustrative conversion of £500 at 1.2825 USD/GBP and assuming one USDT equals one USD. No top-up or recurring contribution was applied. The six balances are separate scenarios.

| Pair | Model | Closed trades | Fees | Net PnL | Ending balance | Return | Max drawdown |
|---|---|---:|---:|---:|---:|---:|---:|
| BTCUSDT | Recurrent | 67,628 | 574.34 | -601.54 | 39.71 | -93.81% | 601.96 |
| BTCUSDT | LSTM + GRU | 47,662 | 562.31 | -593.89 | 47.36 | -92.61% | 593.94 |
| BTCUSDT | Ensemble | 52,956 | 568.11 | -595.58 | 45.67 | -92.88% | 595.65 |
| ETHUSDT | Recurrent | 64,087 | 652.73 | -606.46 | 34.79 | -94.57% | 606.62 |
| ETHUSDT | LSTM + GRU | 44,404 | 581.29 | -598.87 | 42.38 | -93.39% | 599.07 |
| ETHUSDT | Ensemble | 48,776 | 588.59 | -598.50 | 42.75 | -93.33% | 598.75 |

Amounts are in USDT. Ending balances mark any remaining inventory to the final close. Fixed trade sizes were 0.001 BTC and 0.03 ETH. Available funds constrain buys, so a flat tail can reflect insufficient buying power. Fees alone came to more than 560 USDT in every run.

### Interpretation

These runs test the existing networks under a different data distribution. The networks were trained on simulated ticks. A bar has no historical resting depth, queue or spread. The minute adapter substitutes signed taker flow across 1, 5 and 10 bars, sets microprice offset and spread to zero, and derives volatility and flow features from completed bars. The resulting predictions are exploratory.

Long-only orders are evaluated at the next available contiguous opening trade, subject to the price collar. Unfilled orders expire across gaps or on empty bars. Each taker fill pays 3 bps with 0.2 bps slippage. Exits use a 0.30% stop, a 0.60% profit target and a five-minute timeout. Minute tests evaluate exits on closes only. The intraminute path is unknown. Actual fills and commissions can differ materially.

### Data integrity

252 [Binance public data](https://github.com/binance/binance-public-data) ZIP files passed SHA-256 verification. The downloader queried the [public kline endpoint](https://developers.binance.com/docs/binance-spot-api-docs/rest-api/market-data-endpoints) for missing periods and the partial final day. No missing price was forward filled. The report counts minutes with no candle open in that UTC minute.

| Pair | Rows | Archive | REST | Missing minutes | Off-grid opens | Zero volume |
|---|---:|---:|---:|---:|---:|---:|
| BTCUSDT | 4,898,328 | 4,897,279 | 1,049 | 8,561 | 21,602 | 24,004 |
| ETHUSDT | 4,898,327 | 4,897,278 | 1,049 | 8,562 | 21,602 | 32,238 |

Both series have one UTC minute with two distinct opening timestamps and 19 nonstandard close timestamps. The Parquet files preserve them. The replay resets rolling bar features after an irregular step and uses the nominal minute duration. The archive manifest and coverage file contain source URLs, file hashes and individual gaps.

## Recorded order-book replay

13,500 public BTC and ETH events captured locally on 15 December 2026 from 17:18:09 to 17:20:20 UTC. Fees were 1 bp maker and 3 bps taker. The baseline model was frozen before recording. The two alternatives were developed after this sample had been inspected.

| Model | Closed trades | Gross including slippage | Fees | Net PnL | Max drawdown |
|---|---:|---:|---:|---:|---:|
| Recurrent | 9 | 0.0062 | 0.2419 | -0.2357 | 0.2357 |
| LSTM + GRU | 7 | 0.0344 | 0.1766 | -0.1422 | 0.1573 |
| Ensemble | 7 | 0.0151 | 0.1766 | -0.1615 | 0.1672 |

## Synthetic BTC verification

20,000 BTCUSDT events, seed 73, single-position recurrent strategy with stop and profit exits. This is a deterministic software test.

| Statistic | Result |
|---|---:|
| Pnl | -15.16148 |
| Fees | 10.47882 |
| Fills | 572 |
| Maker fills | 271 |
| Round trips | 285 |
| Sharpe | -0.03177 |
| Sortino | -0.04264 |
| Win rate | 0.33684 |
| Profit factor | 0.72172 |
| Max drawdown | 15.84679 |
| Avg holding s | 1.82942 |
| Stops | 157 |
| Take profits | 62 |

| Local processing time in µs | p50 | p95 | p99 | p99.9 |
|---|---:|---:|---:|---:|
| Decision through submission | 1.0 | 1.2 | 1.3 | 1.7 |
| Fixed-size inference | 0.8 | 1.0 | 1.1 | 1.3 |

These timings exclude transport and exchange acknowledgements. Sharpe and Sortino use unannualized event returns. Win rate is a fraction.

## Goal arithmetic

A ten-year target of US$1 million from £500 with zero recurring deposits needs roughly 108.6% annual compounded growth at a fixed illustrative rate of 1.2825 USD per GBP. A separate scenario with £10,000 contributed one month later needs 54.4% a year. Both calculations exclude taxes and conversion costs. They do not predict returns or set leverage.

## Checks

The native and Docker builds passed 17 GoogleTests and an allocation audit. The default tick loop made zero measured ordinary C++ new calls. Native and Python feature and score checks passed. Chrome tested replay, paper controls, stop-loss and take-profit settings, goal arithmetic and confirmed emergency shutdown on a synthetic engine. Terraform validated and the Kubernetes template rendered locally. Cloud and authenticated exchange operations were not tested.

Seven Python research checks passed, including invalid output, time alignment, score bounds, arbitrary link rejection and social weighting. The X API test used a simulated response. A real HTTPS tunnel test paired one browser, received a ping reply, rejected credential reuse and kept an unpaired browser on the login screen. The dashboard was checked at seven screen widths.

The local YOTE demo passed price, balance, expiry, stale quote, failed job, concurrency, duplicate request and persistence tests. All three service ZIPs passed integrity checks. Chrome downloaded a bundle containing the recurrent model. No blockchain writes or payments were performed.
