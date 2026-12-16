# TradingYote v2

**Low-latency C++20 order-book & replay engine, strictly causal 4-hour multi-sleeve portfolio bot, real-time Next.js operations cockpit, and GCP Terraform infrastructure.**

`C++20` · `ONNX Runtime` · `Python / NumPy` · `Next.js 16 / TypeScript` · `WebSockets` · `Docker & Kubernetes` · `Terraform (GCP)`

> **Paper & research only.** This repository contains no API keys, exchange credentials, or private keys. Local supervisors default to paper/synthetic modes and explicitly strip exchange credential environment variables (`BINANCE_KEY`, `BINANCE_SECRET`, `YOTE_ALLOW_LIVE`). Live execution and cloud deployment remain unverified and disconnected.

---

## Architecture

```mermaid
flowchart LR
    subgraph Feeds["Market & News Inputs (Public / Synthetic)"]
        BIN["Binance Public WS & REST<br/>(L2 Depth, Trades, 4h Klines)"]
        SYN["Deterministic Synthetic Generator"]
        RSS["Allowlisted HTTPS News RSS"]
    end

    subgraph Core["Trading & Research Runtime"]
        ENG["C++20 Engine (engine/)<br/>SPSC Queue · Fixed L2 Book<br/>0-Alloc ONNX Kernel · Risk & Matching"]
        BOT["4h Multi-Sleeve Portfolio Bot<br/>(ml/portfolio/)<br/>Trend · Rotation · Rebound · Carry · DD Brake"]
        AGT["Isolated News Veto Worker<br/>(ml/agent.py)<br/>Loopback oMLX/Qwen · 3s Atomic Lease"]
    end

    subgraph UI["Control Plane & Observability"]
        GW["Node.js WebSocket Gateway<br/>(dashboard/gateway.mjs)<br/>Origin/CSRF Checks · Bounded Replay"]
        WEB["Next.js 16 Cockpit<br/>(dashboard/app/)"]
        CLI["Interactive CLI<br/>(dashboard/terminal.mjs)"]
    end

    BIN --> ENG
    SYN --> ENG
    BIN --> BOT
    RSS --> AGT
    AGT -- "atomic research.json" --> ENG
    AGT -- "buy-side risk throttle" --> BOT
    ENG <-- "loopback UDP" --> GW
    BOT <-- "atomic JSON state" --> GW
    GW <--> WEB
    GW <--> CLI
```

---

## Engineering Highlights

### 1. Zero-Allocation C++20 Core (`engine/`)
- **Hot-path allocation audit:** Instrumented `operator new` test (`Allocations.FixedKernel`) verifies **zero heap allocations** on the default tick processing loop. Network TLS, JSON parsing, snapshot reconciliation, and logging run off the strategy thread behind a bounded single-producer queue.
- **Measured sub-2 µs local decision latency** on deterministic 20,000-event replay (excluding network/exchange round-trip; see [VERIFICATION.md](VERIFICATION.md)):

| Local Processing Stage | p50 | p95 | p99 | p99.9 |
|---|---:|---:|---:|---:|
| Decision through submission (`Core::tick`) | 1.0 µs | 1.2 µs | 1.3 µs | 1.7 µs |
| Fixed-size neural network inference | 0.8 µs | 1.0 µs | 1.1 µs | 1.3 µs |

- **Dual ONNX inference backend:** Default fixed-shape C++ kernel reads weights directly from ONNX metadata and validates parity against **64 ONNX Runtime probes at load time**; direct ONNX Runtime execution is selectable via `YOTE_INFERENCE=ort`.
- **Execution & risk controls:** Fixed-capacity sorted L2 book with gap/cross resynchronization, queue-position passive fill simulation, collared IOC orders, token-bucket rate limiter, intraday peak-drawdown circuit breaker, and two-step confirmed kill/flatten latch.

### 2. Strictly Causal 4-Hour Multi-Sleeve Portfolio Bot (`ml/portfolio/`)
- **Multi-sleeve signal architecture:** Pure NumPy 4-hour BTC/ETH allocation combining trend, rotation, and rebound sleeves, optional delta-neutral funding carry (`ml/portfolio/carry.py`), volatility targeting, and named risk profiles (`conservative`, `balanced`, etc.).
- **Anti-lookahead invariants:** Unit-tested for **bit-exact causality** (`test_zero_lookahead_future_corruption_bit_identical`, `test_zero_lookahead_truncation_invariance`) and strict 1-bar replay alignment.
- **Portfolio risk overlay (`ml/portfolio/risk.py`):** Hard zero-leverage cap (`spot + carry <= 1.0`), per-asset exposure limits, rebalance deadbands to cut fee churn, and a smooth drawdown brake with hysteretic recovery.

### 3. Empirical Rigor & Honest Negative Results (`VERIFICATION.md`)
- **Full multi-year verification:** Tested against **~4.9 million SHA-256-verified 1-minute Binance Spot candles per pair** (Aug 2017 – Dec 2026) with zero forward-filling of missing bars.
- **Transparent failure analysis:** Documented that all three baseline synthetic-trained tick models lost **92.6%–94.6%** across the 9-year minute history due to fee drag and distribution shift — driving the transition to lower-turnover 4-hour multi-sleeve strategies and walk-forward studies in [ml/forward/](ml/forward/README.md), [ml/swarm/](ml/swarm/README.md), [ml/spot/](ml/spot/README.md), and [ml/study/](ml/study/README.md).

### 4. Prompt-Injection-Isolated LLM Filter (`ml/agent.py`)
- Runs in a separate Python process against a local loopback [oMLX](https://github.com/jundot/omlx) server (`127.0.0.1:8000`); credentials are read only from local user settings at request time and never committed.
- Fetches only allowlisted HTTPS RSS feeds (`robots.txt`-checked, bounded payloads, no redirects), constrains LLM output to strict integer votes (`-1`, `0`, `+1`), applies 4-hour half-life publisher weighting, and exposes a **buy-only veto** to the C++ engine via an atomic file with a 3-second lease.

### 5. Real-Time Cockpit & Hardened Cloud Infrastructure (`dashboard/`, `infra/`)
- **Operations cockpit:** Next.js 16 / React 19 / TypeScript static export served by a Node.js WebSocket gateway with strict origin/CSRF checks, live telemetry charts, interactive backtest/portfolio labs, and Playwright browser tests across desktop and mobile viewports.
- **GCP Terraform IaC ([infra/terraform/](infra/terraform/main.tf)):** Isolated VPC, Tokyo `c3-highcpu-4` VM configured with kernel CPU isolation (`isolcpus=2 nohz_full=2 rcu_nocbs=2`), Cloud Run behind Identity-Aware Proxy (IAP), Secret Manager, versioned GCS buckets, BigQuery event sink, and Managed Prometheus alert policies.
- **Hardened containers:** Rootless, read-only root filesystem, `cap_drop: [ALL]`, loopback-bound Docker Compose ([infra/compose.yaml](infra/compose.yaml)) and Kubernetes ([infra/k8s/paper.yaml](infra/k8s/paper.yaml)) manifests.

---

## Repository Structure

| Path | Description |
|---|---|
| [engine/](engine/) | C++20 trading/replay engine, L2 order book, ONNX fixed kernel, Binance adapter, 17 GoogleTests + allocation audit |
| [ml/portfolio/](ml/portfolio/) | Strictly causal 4-hour multi-sleeve spot + carry portfolio engine, paper broker, risk overlay, and walk-forward backtester |
| [ml/agent.py](ml/agent.py) | Isolated local LLM news sentiment veto worker (RSS + optional one-shot [ml/x_recent.py](ml/x_recent.py)) |
| [ml/forward/](ml/forward/), [ml/swarm/](ml/swarm/), [ml/spot/](ml/spot/), [ml/study/](ml/study/) | Walk-forward, selection-risk, capped-spot, and funding-hedge empirical studies |
| [dashboard/](dashboard/) | Next.js 16 / TypeScript UI, Node.js WebSocket/portfolio API gateway, CLI terminal, QR phone tunnel, Playwright E2E suite |
| [infra/](infra/) | Multi-stage Dockerfile, Docker Compose (dev + home host), Kubernetes manifests, and GCP Terraform configuration |
| [DESIGN.md](DESIGN.md) | Execution model, latency measurement, risk limits, and sentiment-filter architecture |
| [VERIFICATION.md](VERIFICATION.md) | Measured latencies, full 1m historical replay results, data integrity report, and test inventory |

---

## Quick Start

### Option 1: Docker Compose (Linux / macOS)

Runs the C++ engine and Next.js dashboard in hardened, loopback-only containers (defaults to offline synthetic feed):

```sh
docker compose -f infra/compose.yaml up --build -d
# Open http://127.0.0.1:3210
node dashboard/terminal.mjs ping
docker compose -f infra/compose.yaml down
```

Set `YOTE_MODE=paper` for public Binance Spot data (simulated execution, no exchange keys required). See [infra/HOME.md](infra/HOME.md) for the always-on home server override and [infra/README.md](infra/README.md) for the GCP Terraform workflow.

### Option 2: Native Build (Apple Silicon macOS)

Requires Xcode Command Line Tools, Homebrew `openssl@3`, `uv`, Python 3.12, and Node 24+:

```sh
./setup.sh                         # Install deps, build C++20 engine, run ctest, build Next.js export
./yote start                       # Public Binance paper feed + simulated execution (http://127.0.0.1:3210)
./yote start --mode synthetic      # Fully offline synthetic feed
./yote start --no-agent            # Paper mode without local oMLX/Qwen news worker
./yote terminal                    # Interactive monitor (quit leaves services running)
./yote status                      # JSON snapshot
./yote ping                        # Engine UDP round-trip check
./yote stop                        # Stop all supervised services
```

---

## Verification & Test Suite

All core subsystems have deterministic automated tests:

```sh
# 1. C++20 unit tests (17 GoogleTests) + zero-allocation hot-path audit
.venv/bin/ctest --test-dir build --output-on-failure

# 2. Deterministic C++ replay & latency benchmark
build/generate 20000 73 BTCUSDT > work/btc.csv
build/backtest --csv work/btc.csv > work/btc.json
jq 'del(.curve,.inference_us.bins_us,.tick_to_trade_us.bins_us)' work/btc.json

# 3. Python tests: news agent (8 tests) & portfolio causality/risk/accounting (17 tests)
.venv/bin/python ml/test_agent.py -v
.venv/bin/python -m unittest ml/portfolio/test_portfolio.py -v

# 4. Dashboard Playwright E2E, CSRF/origin checks & local service lab tests (stop ./yote first)
(cd dashboard && npm test && node lab-test.mjs)

# 5. Infrastructure static validation
terraform -chdir=infra/terraform init -backend=false && terraform -chdir=infra/terraform validate
docker compose -f infra/compose.yaml config -q
kubectl kustomize infra/k8s > /dev/null
```

---

## Research & Technical Docs

- **Architecture & Execution:** [DESIGN.md](DESIGN.md)
- **Measured Benchmarks & Audit Results:** [VERIFICATION.md](VERIFICATION.md)
- **4-Hour Bull Market & Re-entry Studies:** [ml/forward/BULL.md](ml/forward/BULL.md) · [ml/forward/REENTRY.md](ml/forward/REENTRY.md) · [ml/forward/README.md](ml/forward/README.md)
- **Spot & Selection-Risk Studies:** [ml/swarm/README.md](ml/swarm/README.md) · [ml/spot/README.md](ml/spot/README.md) · [ml/study/README.md](ml/study/README.md)
- **Cloud & Home Deployment:** [infra/README.md](infra/README.md) · [infra/HOME.md](infra/HOME.md)
