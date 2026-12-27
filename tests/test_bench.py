"""
Unit tests for Prefix Cache Manager, Radix Tree prefix matching,
and chunked prefill latency calculation.
"""

import unittest
from src.simulator import (
    HardwareSpec,
    ModelSpec,
    PrefixCacheManager,
    ServingSimulator,
)
from src.trace_generator import generate_react_agent_session
from src.eval_runner import percentile, summarize_metrics


class TestAgentServingBench(unittest.TestCase):
    def setUp(self):
        self.hw = HardwareSpec()
        self.model = ModelSpec()
        self.mgr = PrefixCacheManager(total_blocks=100, block_size=16)

    def test_prefix_matching_and_insertion(self):
        # 32 tokens = exactly 2 blocks
        tokens = list(range(100, 132))
        
        # Initial lookup: should match 0 tokens
        matched = self.mgr.match_prefix(tokens, current_time_s=1.0)
        self.assertEqual(matched, 0)

        # Insert 32 tokens
        allocated = self.mgr.insert_prefix(tokens, current_time_s=1.0)
        self.assertEqual(allocated, 2)
        self.assertEqual(self.mgr.free_blocks, 98)

        # Lookup again: should match 32 tokens
        matched = self.mgr.match_prefix(tokens, current_time_s=2.0)
        self.assertEqual(matched, 32)

        # Partial block test: 35 tokens -> matches 32 tokens (block boundary of 16)
        extended_tokens = tokens + [999, 998, 997]
        matched_ext = self.mgr.match_prefix(extended_tokens, current_time_s=2.5)
        self.assertEqual(matched_ext, 32)

    def test_percentile_math(self):
        data = [10.0, 20.0, 30.0, 40.0, 50.0]
        self.assertEqual(percentile(data, 50), 30.0)
        self.assertEqual(percentile(data, 0), 10.0)
        self.assertEqual(percentile(data, 100), 50.0)

    def test_simulator_prefix_speedup(self):
        session = generate_react_agent_session("test-session", num_turns=3)
        sim_no_cache = ServingSimulator(self.hw, self.model, enable_prefix_caching=False)
        metrics_no_cache = sim_no_cache.run_benchmark([session])

        sim_cache = ServingSimulator(self.hw, self.model, enable_prefix_caching=True)
        metrics_cache = sim_cache.run_benchmark([session])

        summary_no_cache = summarize_metrics(metrics_no_cache)
        summary_cache = summarize_metrics(metrics_cache)

        # Turn 1 and 2 should have cached prefix and significantly lower TTFT
        self.assertGreater(summary_cache["prefix_hit_rate_pct"], 50.0)
        self.assertLess(summary_cache["ttft_ms"]["p50"], summary_no_cache["ttft_ms"]["p50"])


if __name__ == "__main__":
    unittest.main()
