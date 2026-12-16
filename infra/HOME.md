# TradingYote at home

**Use one always-on machine for paper trading.** A low-power PC with Linux and current Docker Engine is my first choice. A MacBook that still supports a current operating system and Docker Desktop is a reasonable alternative. Both x86-64 and ARM64 Linux containers have build targets. Check [Docker for Mac](https://docs.docker.com/desktop/setup/install/mac-install/), [Docker for Windows](https://docs.docker.com/desktop/setup/install/windows-install/) or [Docker Engine on Ubuntu](https://docs.docker.com/engine/install/ubuntu/) for requirements. On Windows use Linux containers. Allow at least 8 GB system RAM for build headroom. This is a planning estimate.

The optional home configuration runs the existing paper engine and a local dashboard. It does not include Qwen, a phone tunnel, the full training environment or an automatically activated strategy from the research pages. The online controller is disabled. Because this setup omits the Qwen entry filter, it can place different simulated orders from the main Mac. No exchange keys are required. The machine must be awake and connected, including when a laptop lid is closed.

## Start a separate paper instance

On the chosen home computer, extract the project and run the following in its top-level TradingYote directory with a recent Docker Compose release.

```sh
docker compose -p tradingyote-home -f infra/compose.yaml -f infra/compose.home.yaml up -d --build --wait
docker compose -p tradingyote-home -f infra/compose.yaml -f infra/compose.home.yaml ps
```

Open [the dashboard](http://127.0.0.1:3210/) on that computer. The gateway health check tests HTTP. Verify the market connection separately in the dashboard. **Keep port 3210 private.** The dashboard listens through a [loopback-only Docker port](https://docs.docker.com/engine/network/port-publishing/). Use a current Docker release. Do not forward the port through the router. To check from another computer with an existing trusted SSH connection, forward a different local port. Replace `user@home-server` with the host you control.

```sh
ssh -N -L 127.0.0.1:3211:127.0.0.1:3210 user@home-server
```

While that connection is open, use [the forwarded dashboard](http://127.0.0.1:3211/). Closing the SSH connection leaves the paper instance running.

## Restart and stop

The optional override sets [unless-stopped](https://docs.docker.com/engine/containers/start-containers-automatically/) and bounds the log files. Docker must start after boot. Docker Desktop may require a user login. A process restart starts fresh simulated positions and profit history. Data on the research pages remains available. The Overview retains at most 600 recent samples and 24 hours of minute observations in the dashboard process. The display shows time gaps and the actual interval covered.

```sh
docker compose -p tradingyote-home -f infra/compose.yaml -f infra/compose.home.yaml down
```

I tested an isolated instance on the current Mac. The engine received paper-market updates, the two research pages matched their local files and the session chart tests passed. One short reading was about 28 MiB for the engine and 62 MiB for the dashboard, excluding Docker, the OS, the build and training. This was a smoke test on ARM64. Neither of the proposed older computers was accessed.

## Cost comparison

A 15 W average machine at an assumed £0.25 per kWh costs about £2.74 for 730 hours. At 60 W the example is £10.95. Measure actual wall power and use your own tariff.

The configured Google Cloud installation is a Tokyo C3 high-CPU VM with four vCPUs, 50 GiB of balanced disk, an external IPv4 address and a Cloud Run dashboard. Planning estimates in USD at 730 hours, without discounts, credits or tax, follow.

| Item | Calculation | Monthly |
|---|---|---:|
| [Tokyo VM](https://instances.usage.ai/gcp/compute/region/asia-northeast1) | $0.2184 per hour × 730 | $159.43 |
| [Balanced disk](https://gcloud-compute.com/pd-balanced.html) | 50 × $0.13 | $6.50 |
| [External IPv4](https://cloud.google.com/vpc/network-pricing) | $0.005 per hour × 730 | $3.65 |
| Fixed subtotal | Before variable services | $169.58 |

An illustrative £0.78 per dollar gives about £132 per month for these three items. Google bills in the billing account currency using its own SKU rates. [Compute pricing](https://cloud.google.com/products/compute/pricing/general-purpose) and [disk pricing](https://cloud.google.com/compute/disks-image-pricing) vary by region. Budget additional amounts for the dashboard, logs, data transfer, storage, metrics and builds. An open [WebSocket keeps Cloud Run active](https://docs.cloud.google.com/run/docs/triggering/websockets). At 1 vCPU and 0.5 GiB, a continuously active instance adds roughly $50–66 per month at example [Cloud Run rates](https://cloud.google.com/run/pricing), before free allowances. The configuration runs the paper engine. GPU inference, Qwen hosting and research training machines would be separate.

The [free Compute Engine tier](https://cloud.google.com/free/docs/free-cloud-features) covers eligible US e2-micro usage. The Tokyo C3 is outside that allowance. The $300 trial is for eligible new customers and is time-limited. Verify active remaining balances, service restrictions and expiry on the [Cloud Billing Credits page](https://console.cloud.google.com/billing) before relying on promotional funds. No Google Cloud resources were deployed.
