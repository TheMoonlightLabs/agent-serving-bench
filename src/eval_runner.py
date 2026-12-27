"""
Statistical aggregation, P50/P90/P99 latency calculations, and benchmark runner.
"""

import json
import math
from typing import List, Dict, Any
from src.simulator import HardwareSpec, ModelSpec, ServingSimulator, TurnMetric
from src.trace_generator import generate_react_agent_session


def percentile(data: List[float], p: float) -> float:
    if not data:
        return 0.0
    k = (len(data) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return data[int(k)]
    d0 = data[int(f)] * (c - k)
    d1 = data[int(c)] * (k - f)
    return d0 + d1


def summarize_metrics(metrics: List[TurnMetric]) -> Dict[str, Any]:
    if not metrics:
        return {}

    ttfts = sorted([m.ttft_s * 1000 for m in metrics])  # ms
    tpots = sorted([m.tpot_s * 1000 for m in metrics])  # ms
    latencies = sorted([m.total_latency_s * 1000 for m in metrics])  # ms
    total_prompt_tokens = sum(m.prompt_len for m in metrics)
    total_cached_tokens = sum(m.cached_prefix_tokens for m in metrics)
    prefix_hit_rate = (total_cached_tokens / total_prompt_tokens) if total_prompt_tokens > 0 else 0.0

    mean_ttft = sum(ttfts) / len(ttfts)
    mean_tpot = sum(tpots) / len(tpots)
    mean_lat = sum(latencies) / len(latencies)

    return {
        "num_turns": len(metrics),
        "total_prompt_tokens": total_prompt_tokens,
        "total_cached_tokens": total_cached_tokens,
        "prefix_hit_rate_pct": round(prefix_hit_rate * 100, 2),
        "ttft_ms": {
            "p50": round(percentile(ttfts, 50), 2),
            "p95": round(percentile(ttfts, 95), 2),
            "p99": round(percentile(ttfts, 99), 2),
            "mean": round(mean_ttft, 2),
        },
        "tpot_ms": {
            "p50": round(percentile(tpots, 50), 2),
            "p95": round(percentile(tpots, 95), 2),
            "p99": round(percentile(tpots, 99), 2),
            "mean": round(mean_tpot, 2),
        },
        "total_latency_ms": {
            "p50": round(percentile(latencies, 50), 2),
            "p95": round(percentile(latencies, 95), 2),
            "p99": round(percentile(latencies, 99), 2),
            "mean": round(mean_lat, 2),
        }
    }


def run_comparative_experiment():
    hw = HardwareSpec()
    model = ModelSpec()

    # Create 5 parallel agent sessions with 6 turns each
    sessions = [
        generate_react_agent_session(f"agent-{i}", num_turns=6)
        for i in range(5)
    ]

    # Experiment 1: Baseline (No Prefix Caching, Chunk size = 512)
    sim_baseline = ServingSimulator(hw, model, chunk_size=512, enable_prefix_caching=False)
    metrics_baseline = sim_baseline.run_benchmark(sessions)
    summary_baseline = summarize_metrics(metrics_baseline)

    # Experiment 2: Prefix Caching Enabled (Radix Tree, Chunk size = 512)
    sim_prefix = ServingSimulator(hw, model, chunk_size=512, enable_prefix_caching=True)
    metrics_prefix = sim_prefix.run_benchmark(sessions)
    summary_prefix = summarize_metrics(metrics_prefix)

    # Experiment 3: Prefix Caching + Aggressive Chunked Prefill (Chunk size = 256)
    sim_chunked = ServingSimulator(hw, model, chunk_size=256, enable_prefix_caching=True)
    metrics_chunked = sim_chunked.run_benchmark(sessions)
    summary_chunked = summarize_metrics(metrics_chunked)

    results = {
        "hardware": hw.name,
        "model": model.name,
        "configurations": {
            "baseline_no_prefix": summary_baseline,
            "prefix_caching_chunk512": summary_prefix,
            "prefix_caching_chunk256": summary_chunked,
        }
    }
    return results


if __name__ == "__main__":
    res = run_comparative_experiment()
    print(json.dumps(res, indent=2))
