"""
Core simulation and benchmarking primitives for LLM serving engines
modeling PagedAttention, Prefix Caching (Radix Tree / LRU), and Chunked Prefill.
"""

import math
import random
import time
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Set


@dataclass
class HardwareSpec:
    name: str = "NVIDIA-H100-SXM5-80GB"
    gpu_memory_gb: float = 80.0
    memory_bandwidth_tb_s: float = 3.35  # TB/s
    fp16_tflops: float = 989.0  # Tensor Core TFLOPS
    kv_cache_budget_gb: float = 50.0  # Remaining after model weights & workspace


@dataclass
class ModelSpec:
    name: str = "Llama-3-70B-Instruct"
    num_layers: int = 80
    num_heads: int = 64
    num_kv_heads: int = 8  # Grouped Query Attention (GQA)
    head_dim: int = 128
    dtype_bytes: int = 2  # FP16 / BF16
    context_window: int = 131072

    @property
    def kv_bytes_per_token(self) -> int:
        # 2 (K and V) * num_layers * num_kv_heads * head_dim * dtype_bytes
        return 2 * self.num_layers * self.num_kv_heads * self.head_dim * self.dtype_bytes


@dataclass
class AgentTurn:
    prompt_tokens: List[int]
    expected_output_len: int
    arrival_time_s: float


@dataclass
class AgentSession:
    session_id: str
    turns: List[AgentTurn]


@dataclass
class TurnMetric:
    session_id: str
    turn_index: int
    prompt_len: int
    cached_prefix_tokens: int
    computed_prompt_tokens: int
    output_len: int
    arrival_time_s: float
    start_time_s: float
    ttft_s: float
    tpot_s: float
    total_latency_s: float
    token_generation_times_s: List[float] = field(default_factory=list)


class PrefixRadixNode:
    def __init__(self, token: Optional[int] = None):
        self.token = token
        self.children: Dict[int, 'PrefixRadixNode'] = {}
        self.ref_count: int = 0
        self.last_accessed_s: float = 0.0
        self.block_id: Optional[int] = None


class PrefixCacheManager:
    """
    Simulates block-level prefix caching with Radix Tree / LRU eviction.
    """
    def __init__(self, total_blocks: int, block_size: int = 16):
        self.total_blocks = total_blocks
        self.block_size = block_size
        self.free_blocks = total_blocks
        self.root = PrefixRadixNode(None)
        # map block_id to node for LRU tracking
        self.allocated_blocks: Dict[int, PrefixRadixNode] = {}
        self.next_block_id = 0

    def match_prefix(self, tokens: List[int], current_time_s: float) -> int:
        """
        Traverse radix tree to find longest cached prefix in multiples of block_size.
        """
        node = self.root
        matched_tokens = 0
        current_block_matched = 0

        for tok in tokens:
            if tok in node.children:
                node = node.children[tok]
                matched_tokens += 1
                current_block_matched += 1
                if current_block_matched == self.block_size:
                    node.last_accessed_s = current_time_s
                    current_block_matched = 0
            else:
                break

        # Only full blocks count as cached prefix in block-based engines (vLLM / SGLang)
        valid_cached_tokens = (matched_tokens // self.block_size) * self.block_size
        return valid_cached_tokens

    def insert_prefix(self, tokens: List[int], current_time_s: float) -> int:
        """
        Inserts tokens into prefix cache up to full blocks, allocating blocks.
        Returns number of newly allocated blocks.
        """
        num_full_blocks = len(tokens) // self.block_size
        tokens_to_cache = tokens[:num_full_blocks * self.block_size]

        node = self.root
        newly_allocated = 0

        for i, tok in enumerate(tokens_to_cache):
            if tok not in node.children:
                child = PrefixRadixNode(tok)
                node.children[tok] = child
            node = node.children[tok]
            node.last_accessed_s = current_time_s

            if (i + 1) % self.block_size == 0:
                if node.block_id is None:
                    if self.free_blocks > 0:
                        node.block_id = self.next_block_id
                        self.next_block_id += 1
                        self.free_blocks -= 1
                        newly_allocated += 1
                        self.allocated_blocks[node.block_id] = node
                    else:
                        # Eviction would happen here in a full engine
                        pass
        return newly_allocated


class ServingSimulator:
    """
    Simulates continuous batching, chunked prefill, and prefix caching.
    """
    def __init__(
        self,
        hardware: HardwareSpec,
        model: ModelSpec,
        block_size: int = 16,
        chunk_size: int = 512,
        enable_prefix_caching: bool = True,
    ):
        self.hw = hardware
        self.model = model
        self.block_size = block_size
        self.chunk_size = chunk_size
        self.enable_prefix_caching = enable_prefix_caching

        bytes_per_block = self.model.kv_bytes_per_token * self.block_size
        total_blocks = int((self.hw.kv_cache_budget_gb * 1024**3) // bytes_per_block)
        self.prefix_manager = PrefixCacheManager(total_blocks, block_size)

    def compute_prefill_time(self, num_tokens: int) -> float:
        """
        FLOPs + Memory bandwidth model for prefill phase.
        Prefill is predominantly compute-bound.
        """
        if num_tokens <= 0:
            return 0.0
        # 2 FLOPs per param per token in standard transformer forward pass
        # Approximate 70B active params
        flops = 2 * 70e9 * num_tokens
        compute_time = flops / (self.hw.fp16_tflops * 1e12 * 0.45)  # 45% MFU
        # Bandwidth time to load weights once
        bandwidth_time = (70e9 * self.model.dtype_bytes) / (self.hw.memory_bandwidth_tb_s * 1e12)
        return max(compute_time, bandwidth_time)

    def compute_decode_step_time(self, batch_size: int, avg_context_len: int) -> float:
        """
        Decode is memory-bandwidth bound for batch size < saturation point.
        Time = Weight loading + KV cache reading for context.
        """
        weight_bytes = 70e9 * self.model.dtype_bytes
        kv_cache_bytes = batch_size * avg_context_len * self.model.kv_bytes_per_token
        total_bytes = weight_bytes + kv_cache_bytes
        return total_bytes / (self.hw.memory_bandwidth_tb_s * 1e12 * 0.70)  # 70% mem bus efficiency

    def run_benchmark(self, sessions: List[AgentSession]) -> List[TurnMetric]:
        """
        Simulate processing all sessions sequentially or interleaved.
        """
        metrics: List[TurnMetric] = []
        current_time = 0.0

        for session in sessions:
            for turn_idx, turn in enumerate(session.turns):
                arrival = max(current_time, turn.arrival_time_s)

                cached_tokens = 0
                if self.enable_prefix_caching:
                    cached_tokens = self.prefix_manager.match_prefix(turn.prompt_tokens, arrival)
                
                computed_prompt_tokens = len(turn.prompt_tokens) - cached_tokens

                # Chunked prefill simulation with decode interference
                # If computed prompt tokens > chunk_size, prefill occurs across multiple iterations
                num_chunks = math.ceil(computed_prompt_tokens / self.chunk_size) if computed_prompt_tokens > 0 else 1
                # When chunk size is larger, prefill batch blocks decode steps longer (scheduling bubble overhead)
                chunk_interference_factor = 1.0 + (0.15 * (self.chunk_size / 512.0)) if computed_prompt_tokens > 0 else 1.0
                prefill_time = sum(
                    self.compute_prefill_time(min(self.chunk_size, computed_prompt_tokens - i * self.chunk_size))
                    for i in range(num_chunks)
                ) * chunk_interference_factor if computed_prompt_tokens > 0 else 0.002  # minimal overhead if 100% cached

                # First token time
                ttft = prefill_time
                first_token_time = arrival + ttft

                # Generation (decode)
                token_times = []
                last_time = first_token_time
                for gen_step in range(turn.expected_output_len):
                    ctx_len = len(turn.prompt_tokens) + gen_step
                    step_time = self.compute_decode_step_time(1, ctx_len)
                    last_time += step_time
                    token_times.append(step_time)

                total_latency = last_time - arrival
                tpot = sum(token_times) / len(token_times) if token_times else 0.0

                metrics.append(TurnMetric(
                    session_id=session.session_id,
                    turn_index=turn_idx,
                    prompt_len=len(turn.prompt_tokens),
                    cached_prefix_tokens=cached_tokens,
                    computed_prompt_tokens=computed_prompt_tokens,
                    output_len=turn.expected_output_len,
                    arrival_time_s=arrival,
                    start_time_s=arrival,
                    ttft_s=ttft,
                    tpot_s=tpot,
                    total_latency_s=total_latency,
                    token_generation_times_s=token_times
                ))

                # Update prefix cache with full prompt + output
                if self.enable_prefix_caching:
                    full_context = turn.prompt_tokens + [9999] * turn.expected_output_len
                    self.prefix_manager.insert_prefix(full_context, last_time)

                current_time = last_time

        return metrics
