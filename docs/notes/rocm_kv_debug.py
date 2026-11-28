#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""vLLM v0.30.0 KV Cache 单步调试与轨迹观察脚本（面向 RX 9070 XT gfx1201 + Qwen3-0.6B）。

四大教学调试场景（--scenario）：
  1. prefill-decode : 1 条 20-token 请求跑 1 次 Prefill + 16 次 Decode（观察填满老块打 Hash、跨块边界新分块、slot_mappings 变化）
  2. prefix-cache   : 第 1 轮填缓存释放后，第 2 轮发送同前缀请求（观察 BlockPool 惰性驱逐与 O(1) touch 零拷贝命中）
  3. preempt        : 限制物理块总数 num_gpu_blocks_override=12，并发 3 条长生成请求（观察 v0.30 无同步 swap 的抢占与恢复）
  4. offload        : 开启 kv_offloading_size=0.5 GiB（观察 OffloadingConnector 异步 D2H 备份与 H2D swap_blocks_batch 换入）
"""

from __future__ import annotations

import argparse
import functools
import os
import threading


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--scenario",
        choices=("prefill-decode", "prefix-cache", "preempt", "offload"),
        default="prefill-decode",
        help="要复现和单步跟踪的 KV Cache 场景",
    )
    parser.add_argument(
        "--model",
        default="Qwen/Qwen3-0.6B",
        help="本地 HF 缓存模型名或目录（默认复用 ~/work/ai/hf-cache 中的 Qwen/Qwen3-0.6B）",
    )
    parser.add_argument(
        "--dtype",
        default="float16",
        choices=("auto", "float16", "bfloat16"),
    )
    parser.add_argument(
        "--attention-backend",
        default="TRITON_ATTN",
        choices=("auto", "TRITON_ATTN", "ROCM_ATTN"),
        help="默认 TRITON_ATTN（与 NVGPU FlashAttention 共享相同的 LBNHC 物理布局，且兼容 offload）",
    )
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--num-gpu-blocks", type=int, default=None)
    parser.add_argument(
        "--multiproc",
        action="store_true",
        help="开启真实多进程 ZMQ EngineCore（默认关闭，即 VLLM_ENABLE_V1_MULTIPROCESSING=0 单进程直通调试）",
    )
    parser.add_argument(
        "--trace-kv",
        action="store_true",
        help="打印每一步 KV Cache 分块、前缀命中、抢占、slot_mapping 与 CPU Offload 轨迹日志",
    )
    parser.add_argument(
        "--debug-port",
        type=int,
        default=int(os.environ.get("VLLM_DEBUG_PORT_BASE", "5678")),
        help="debugpy 监听端口（默认 5678，对应 Neovim 中的 F2）",
    )
    parser.add_argument(
        "--debug-wait",
        action="store_true",
        help="启动 debugpy 并等待 Neovim 按 F2 连接后再继续执行",
    )
    parser.add_argument(
        "--break-at",
        choices=(
            "entry",
            "init_kv",
            "schedule",
            "allocate_slots",
            "execute_model",
            "attn_forward",
            "preempt",
            "offload",
        ),
        default="entry",
        help="首次自动触发 debugpy.breakpoint() 的锚点位置",
    )
    return parser.parse_args()


def configure_env_before_import(args: argparse.Namespace) -> None:
    """必须在 import vllm 之前设置环境变量，确保 vllm.envs 读取生效。"""
    os.environ.setdefault("HIP_VISIBLE_DEVICES", "0")
    hf_cache = os.path.expanduser("~/work/ai/hf-cache")
    if os.path.isdir(hf_cache):
        os.environ.setdefault("HF_HOME", hf_cache)
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "1" if args.multiproc else "0"
    os.environ.setdefault("VLLM_ENGINE_ITERATION_TIMEOUT_S", "86400")
    os.environ.setdefault("VLLM_RPC_TIMEOUT", "86400000")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def resolve_target(break_at: str):
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
        OffloadingConnector,
    )
    from vllm.model_executor.layers.attention.attention import Attention
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.engine.core import EngineCore
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    mapping = {
        "init_kv": (EngineCore, "_initialize_kv_caches"),
        "schedule": (Scheduler, "schedule"),
        "allocate_slots": (KVCacheManager, "allocate_slots"),
        "execute_model": (GPUModelRunner, "execute_model"),
        "attn_forward": (Attention, "forward"),
        "preempt": (Scheduler, "_preempt_request"),
        "offload": (OffloadingConnector, "start_load_kv"),
    }
    return mapping[break_at]


def setup_debugpy(args: argparse.Namespace) -> None:
    if not args.debug_wait:
        return

    import debugpy

    debugpy.listen(("127.0.0.1", args.debug_port))
    print(
        f"[DEBUGPY] pid={os.getpid()} thread={threading.current_thread().name} "
        f"listening=127.0.0.1:{args.debug_port} break_at={args.break_at}",
        flush=True,
    )
    print("[DEBUGPY] waiting for Neovim attach (press F2 in Neovim)...", flush=True)
    debugpy.wait_for_client()
    print("[DEBUGPY] client attached!", flush=True)

    if args.break_at == "entry":
        debugpy.breakpoint()
        return

    cls, method_name = resolve_target(args.break_at)
    original = getattr(cls, method_name)
    fired = False

    @functools.wraps(original)
    def wrapped(*f_args, **f_kwargs):
        nonlocal fired
        if not fired:
            fired = True
            debugpy.breakpoint()
        return original(*f_args, **f_kwargs)

    setattr(cls, method_name, wrapped)


def install_kv_trace() -> None:
    """在关键控制面与数据面方法上挂载轻量日志，直观打印每步块号与槽位变化。"""
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
        OffloadingConnector,
    )
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.worker.gpu.block_table import BlockTables

    orig_get_computed = KVCacheManager.get_computed_blocks
    orig_alloc = KVCacheManager.allocate_slots
    orig_free = KVCacheManager.free
    orig_preempt = Scheduler._preempt_request
    orig_slot_map = BlockTables.compute_slot_mappings
    orig_ext_match = OffloadingConnector.get_num_new_matched_tokens

    @functools.wraps(orig_get_computed)
    def traced_get_computed(self, request):
        blocks, num_hits, boundary = orig_get_computed(self, request)
        if num_hits > 0:
            print(
                f"[KV-TRACE][GPU-APC-HIT] req={request.request_id} "
                f"hit_tokens={num_hits} hit_blocks={blocks.get_block_ids()}",
                flush=True,
            )
        return blocks, num_hits, boundary

    @functools.wraps(orig_alloc)
    def traced_alloc(self, request, num_new_tokens, *args, **kwargs):
        res = orig_alloc(self, request, num_new_tokens, *args, **kwargs)
        new_ids = res.get_block_ids() if res is not None else "OOM(None)"
        free_left = self.block_pool.get_num_free_blocks()
        print(
            f"[KV-TRACE][ALLOC] req={request.request_id} "
            f"computed={request.num_computed_tokens} new_toks={num_new_tokens} "
            f"new_blocks={new_ids} free_blocks_left={free_left}",
            flush=True,
        )
        return res

    @functools.wraps(orig_free)
    def traced_free(self, request):
        orig_free(self, request)
        print(
            f"[KV-TRACE][FREE] req={request.request_id} "
            f"free_blocks_now={self.block_pool.get_num_free_blocks()} "
            f"cached_hashes={len(self.block_pool.cached_block_hash_to_block)}",
            flush=True,
        )

    @functools.wraps(orig_preempt)
    def traced_preempt(self, request, *args, **kwargs):
        print(
            f"[KV-TRACE][PREEMPT] req={request.request_id} "
            f"computed_before={request.num_computed_tokens} "
            f"preempt_count={request.num_preemptions + 1}",
            flush=True,
        )
        return orig_preempt(self, request, *args, **kwargs)

    @functools.wraps(orig_slot_map)
    def traced_slot_map(
        self, idx_mapping, query_start_loc, positions, num_tokens_padded, out=None
    ):
        slots = orig_slot_map(
            self, idx_mapping, query_start_loc, positions, num_tokens_padded, out=out
        )
        n_actual = int(positions.shape[0])
        # Only print real forward steps (skip large dummy warmup runs if any).
        if n_actual <= 64:
            valid_slots = [s for s in slots[0, :n_actual].tolist() if s >= 0]
            if valid_slots:
                print(
                    f"[KV-TRACE][SLOTS] actual_toks={len(valid_slots)} "
                    f"positions={positions[: len(valid_slots)].tolist()} "
                    f"slot_mappings={valid_slots}",
                    flush=True,
                )
        return slots

    @functools.wraps(orig_ext_match)
    def traced_ext_match(self, request, num_computed_tokens):
        ext_tokens, async_load = orig_ext_match(self, request, num_computed_tokens)
        if ext_tokens:
            print(
                f"[KV-TRACE][CPU-OFFLOAD-HIT] req={request.request_id} "
                f"local_hit={num_computed_tokens} cpu_hit_tokens={ext_tokens} "
                f"async_load={async_load}",
                flush=True,
            )
        return ext_tokens, async_load

    KVCacheManager.get_computed_blocks = traced_get_computed
    KVCacheManager.allocate_slots = traced_alloc
    KVCacheManager.free = traced_free
    Scheduler._preempt_request = traced_preempt
    BlockTables.compute_slot_mappings = traced_slot_map
    OffloadingConnector.get_num_new_matched_tokens = traced_ext_match


def run_scenario(args: argparse.Namespace) -> None:
    from vllm import LLM, SamplingParams, TokensPrompt

    scenario_blocks = {
        "prefill-decode": 32,
        "prefix-cache": 32,
        "preempt": 12,
        "offload": 16,
    }
    num_blocks = args.num_gpu_blocks or scenario_blocks[args.scenario]

    llm_kwargs: dict[str, object] = {
        "model": args.model,
        "dtype": args.dtype,
        "enforce_eager": True,
        "block_size": args.block_size,
        "num_gpu_blocks_override": num_blocks,
        "max_model_len": 256,
        "max_num_seqs": 4,
        "max_num_batched_tokens": 128,
        "enable_prefix_caching": True,
        "gpu_memory_utilization": 0.5,
    }
    if args.attention_backend != "auto":
        llm_kwargs["attention_backend"] = args.attention_backend
    if args.scenario == "offload":
        llm_kwargs["kv_offloading_size"] = 0.5
        llm_kwargs["kv_offloading_backend"] = "native"
        if args.attention_backend == "ROCM_ATTN":
            print(
                "[WARN] ROCM_ATTN 暂不支持 KVConnector，自动切换为 TRITON_ATTN",
                flush=True,
            )
            llm_kwargs["attention_backend"] = "TRITON_ATTN"

    print(f"==> Initializing LLM with kwargs: {llm_kwargs}", flush=True)
    llm = LLM(**llm_kwargs)

    if args.scenario == "prefill-decode":
        # 20 个 prompt tokens (占满 1 块 16 词 + 第 2 块 4 词)，生成 16 个 tokens (填满第 2 块并跨入第 3 块)
        prompt = TokensPrompt(prompt_token_ids=[100 + i for i in range(20)])
        params = SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True)
        out = llm.generate([prompt], params, use_tqdm=False)[0]
        print(f"==> Done! output_token_ids={list(out.outputs[0].token_ids)}", flush=True)

    elif args.scenario == "prefix-cache":
        shared_prefix = [200 + i for i in range(32)]  # 恰好 2 个满块 (2 * 16 = 32)
        p1 = TokensPrompt(prompt_token_ids=shared_prefix + [501, 502, 503, 504])
        p2 = TokensPrompt(prompt_token_ids=shared_prefix + [601, 602, 603, 604])
        params = SamplingParams(temperature=0.0, max_tokens=4, ignore_eos=True)
        print("==> Round 1: cold prefill (populating BlockPool prefix cache)", flush=True)
        llm.generate([p1], params, use_tqdm=False)
        print("==> Round 2: warm prefill (expecting 32-token GPU APC hit!)", flush=True)
        out2 = llm.generate([p2], params, use_tqdm=False)[0]
        print(f"==> Done! round2 output={list(out2.outputs[0].token_ids)}", flush=True)

    elif args.scenario == "preempt":
        # 12 个总块 (扣除 Block 0 null_block 剩 11 个可用块)；3 条并发请求各占 2 块并生成 40 词 -> 必然触发抢占
        prompts = [
            TokensPrompt(prompt_token_ids=[300 + r * 100 + i for i in range(20)])
            for r in range(3)
        ]
        params = SamplingParams(temperature=0.0, max_tokens=40, ignore_eos=True)
        outs = llm.generate(prompts, params, use_tqdm=False)
        for idx, o in enumerate(outs):
            print(f"==> req[{idx}] generated {len(o.outputs[0].token_ids)} tokens", flush=True)

    elif args.scenario == "offload":
        # 16 个 GPU 块 (可用 15 块) + 0.5 GiB CPU Offload：
        # Step 1: 写入 48-token 前缀并异步备份到 CPU；
        # Step 2: 发送几条无关请求把 GPU 15 个小块冲刷覆写掉；
        # Step 3: 重发相同 48-token 前缀，触发从 CPU OffloadingConnector 异步换入 GPU！
        target_prefix = [700 + i for i in range(48)]
        p_store = TokensPrompt(prompt_token_ids=target_prefix + [901, 902, 903, 904])
        params_short = SamplingParams(temperature=0.0, max_tokens=4, ignore_eos=True)
        print("==> Step 1: populate GPU & offload to CPU memory", flush=True)
        llm.generate([p_store], params_short, use_tqdm=False)

        print("==> Step 2: flush small GPU BlockPool with unrelated tokens", flush=True)
        flush_prompts = [
            TokensPrompt(prompt_token_ids=[1000 + r * 200 + i for i in range(64)])
            for r in range(4)
        ]
        llm.generate(flush_prompts, params_short, use_tqdm=False)

        print("==> Step 3: re-send target_prefix (expecting CPU-OFFLOAD-HIT!)", flush=True)
        p_reload = TokensPrompt(prompt_token_ids=target_prefix + [991, 992, 993, 994])
        out = llm.generate([p_reload], params_short, use_tqdm=False)[0]
        print(f"==> Done! reloaded output={list(out.outputs[0].token_ids)}", flush=True)


def main() -> None:
    args = parse_args()
    configure_env_before_import(args)
    if args.trace_kv:
        install_kv_trace()
    setup_debugpy(args)
    run_scenario(args)


if __name__ == "__main__":
    main()
