# Agent-Serving-Bench: Prefix-KV Cache & Chunked-Prefill Multi-Turn LLM Serving Profiler

[![Agent-Serving-Bench SLA Uptime](https://healthchecks.io/b/2/2ebdb2d9-d571-4b73-afdd-cfe5beaf01d7.svg)](https://healthchecks.io/b/2/2ebdb2d9-d571-4b73-afdd-cfe5beaf01d7.json)

Reproducible benchmark engine and simulator evaluating TTFT (Time To First Token), TPOT (Time Per Output Token), P95/P99 latency jitter, KV-cache memory fragmentation, and prefix hit ratios across multi-turn agentic workloads.

## External Uptime & SLA Monitoring (Healthchecks.io)
- **Live Status Badge (SVG):** `https://healthchecks.io/b/2/2ebdb2d9-d571-4b73-afdd-cfe5beaf01d7.svg`
- **Machine-Readable Status (JSON):** `https://healthchecks.io/b/2/2ebdb2d9-d571-4b73-afdd-cfe5beaf01d7.json`
- **Probe Script:** Run `HC_PING_URL=<ping_url> node scripts/healthcheck-ping.mjs` to verify the live Worker (`/`, `/llms.txt`) and report pass/fail to Healthchecks.io.
