#!/usr/bin/env python3
import argparse
import asyncio
import functools
import os
import pdb
import sys
import threading
from typing import Iterable, Set

from vllm import SamplingParams, TokensPrompt
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.engine.async_llm_engine import AsyncLLMEngine
from vllm.worker.worker import Worker


def parse_ranks(value: str) -> Set[int]:
    if not value:
        return set()
    try:
        return {int(rank) for rank in value.split(",")}
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "ranks must be a comma-separated integer list, for example 0,1"
        ) from exc


def parse_args():
    parser = argparse.ArgumentParser(
        description="Debug vLLM TP/PP workers, KV-cache swapping, and beam search COW."
    )
    parser.add_argument("--mode", choices=("tp", "pp"), required=True)
    parser.add_argument(
        "--scenario",
        choices=("smoke", "swap", "beam"),
        default="smoke",
        help=(
            "swap creates GPU<->CPU KV-cache traffic; "
            "beam runs beam search to trigger sequence fork and KV-block COW"
        ),
    )
    parser.add_argument(
        "--best-of",
        type=int,
        default=3,
        help="beam width when --scenario beam is selected (default: 3)",
    )
    parser.add_argument(
        "--model",
        default="/data/paul/work/p40-ai/models/Qwen2.5-0.5B-Instruct",
    )
    parser.add_argument("--break-main", action="store_true")
    parser.add_argument(
        "--debug-ranks",
        type=parse_ranks,
        default=set(),
        metavar="RANKS",
        help="ranks that open debugpy listeners, for example 0,1",
    )
    parser.add_argument(
        "--debug-port-base",
        type=int,
        default=5678,
        help="rank N listens on DEBUG_PORT_BASE + N",
    )
    parser.add_argument(
        "--debug-wait",
        action="store_true",
        help="wait for a debugpy client before entering the selected method",
    )
    parser.add_argument(
        "--trace-kv",
        action="store_true",
        help="print non-empty KV swap/copy mappings on every worker",
    )
    # Keep the original TTY PDB path for quick one-rank debugging.
    parser.add_argument("--debug-rank", type=int, default=-1)
    parser.add_argument(
        "--break-at",
        choices=(
            "init_device",
            "load_model",
            "determine_num_available_blocks",
            "initialize_cache",
            "execute_model",
            "execute_worker",
        ),
        default="execute_model",
    )
    return parser.parse_args()


def install_worker_breakpoint(rank: int, method_name: str) -> None:
    """在指定 worker rank 中打开一次使用 /dev/tty 的嵌入式 PDB。"""
    original = getattr(Worker, method_name)
    marker = f"_pdb_stopped_{method_name}"

    @functools.wraps(original)
    def wrapped(self, *args, **kwargs):
        if self.rank == rank and not getattr(self, marker, False):
            setattr(self, marker, True)
            tty_in = open("/dev/tty", "r")
            tty_out = open("/dev/tty", "w", buffering=1)
            self._pdb_tty = (tty_in, tty_out)
            print(
                f"\n[PDB] rank={self.rank} pid={os.getpid()} "
                f"method={method_name}",
                file=tty_out,
            )
            pdb.Pdb(stdin=tty_in, stdout=tty_out).set_trace(
                sys._getframe()
            )
        return original(self, *args, **kwargs)

    setattr(Worker, method_name, wrapped)


def install_worker_debugpy(
    ranks: Iterable[int],
    method_name: str,
    port_base: int,
    wait_for_client: bool,
) -> None:
    """Give every selected rank an independent debugpy server.

    This monkey patch is installed before the MP executor forks. The real
    listener is deliberately created inside the selected worker method, after
    each child process exists, so ranks never share a debug adapter socket.
    """
    selected_ranks = set(ranks)
    original = getattr(Worker, method_name)
    marker = f"_debugpy_started_{method_name}"

    @functools.wraps(original)
    def wrapped(self, *args, **kwargs):
        if self.rank in selected_ranks and not getattr(self, marker, False):
            setattr(self, marker, True)
            # Import in the final worker process, not in the pre-fork parent.
            import debugpy

            port = port_base + self.rank
            debugpy.listen(("127.0.0.1", port))
            print(
                f"[DEBUGPY] rank={self.rank} pid={os.getpid()} "
                f"thread={threading.current_thread().name} "
                f"listening=127.0.0.1:{port} method={method_name}",
                flush=True,
            )
            if wait_for_client:
                print(
                    f"[DEBUGPY] rank={self.rank} waiting for attach",
                    flush=True,
                )
                debugpy.wait_for_client()
                debugpy.breakpoint()
        return original(self, *args, **kwargs)

    setattr(Worker, method_name, wrapped)


def install_kv_trace() -> None:
    """Print mappings that are handed to the real CacheEngine operations."""
    original = Worker.execute_worker

    def mapping(tensor):
        if tensor is None or tensor.numel() == 0:
            return []
        return tensor.detach().cpu().tolist()

    @functools.wraps(original)
    def wrapped(self, worker_input):
        swap_in = mapping(worker_input.blocks_to_swap_in)
        swap_out = mapping(worker_input.blocks_to_swap_out)
        copy = mapping(worker_input.blocks_to_copy)
        if swap_in or swap_out or copy:
            print(
                f"[KV-TRACE] rank={self.rank} pid={os.getpid()} "
                f"swap_in={swap_in} swap_out={swap_out} copy={copy}",
                flush=True,
            )
        return original(self, worker_input)

    Worker.execute_worker = wrapped


async def consume_request(
    engine: AsyncLLMEngine,
    inputs,
    params: SamplingParams,
    request_id: str,
):
    final_output = None
    async for output in engine.generate(
        inputs,
        params,
        request_id=request_id,
    ):
        final_output = output
    assert final_output is not None
    generated = final_output.outputs[0]
    print(
        f"request={request_id} finished={final_output.finished} "
        f"num_tokens={len(generated.token_ids)} text={generated.text!r}",
        flush=True,
    )
    return final_output


async def run_smoke(engine: AsyncLLMEngine, mode: str) -> None:
    params = SamplingParams(temperature=0.0, max_tokens=2)
    await consume_request(
        engine,
        "Explain paged attention.",
        params,
        request_id=f"debug-{mode}",
    )


async def run_beam_search(
    engine: AsyncLLMEngine,
    mode: str,
    best_of: int,
) -> None:
    """Run beam search with a partially filled tail block to trigger COW.

    With block_size=16, an 18-token prompt occupies one full shared block
    (16 tokens) plus one partially filled tail block (2 tokens). After prefill
    forks into `best_of` beams, the first decode step appends to the shared tail
    block and produces `best_of - 1` GPU block copies (`blocks_to_copy`).
    """
    tokenizer = await engine.get_tokenizer()
    seed_ids = tokenizer.encode(
        " Explain paged attention and copy on write.",
        add_special_tokens=False,
    )
    if not seed_ids:
        raise RuntimeError("tokenizer produced no token for the beam prompt")
    prompt_token_count = 18
    prompt_ids = (
        seed_ids
        * ((prompt_token_count + len(seed_ids) - 1) // len(seed_ids))
    )[:prompt_token_count]
    params = SamplingParams(
        n=best_of,
        best_of=best_of,
        use_beam_search=True,
        temperature=0.0,
        max_tokens=6,
        ignore_eos=True,
    )
    final_output = await consume_request(
        engine,
        TokensPrompt(prompt_token_ids=list(prompt_ids)),
        params,
        request_id=f"beam-{mode}",
    )
    for out in final_output.outputs:
        cum_logprob = (
            f"{out.cumulative_logprob:.4f}"
            if out.cumulative_logprob is not None
            else "None"
        )
        print(
            f"  [beam {out.index}] cum_logprob={cum_logprob} "
            f"finish_reason={out.finish_reason} "
            f"token_ids={list(out.token_ids)} text={out.text!r}",
            flush=True,
        )


async def run_swap_pressure(engine: AsyncLLMEngine) -> None:
    """Fill eight GPU blocks, then force real swap-out and swap-in.

    Four 17-token prompts initially consume two 16-token blocks each. All eight
    configured GPU blocks are therefore occupied. As decode crosses the next
    block boundary, the scheduler must preempt in SWAP mode. ignore_eos keeps
    requests alive long enough for swapped requests to be restored later.
    """
    tokenizer = await engine.get_tokenizer()
    seed_ids = tokenizer.encode(" hello", add_special_tokens=False)
    if not seed_ids:
        raise RuntimeError("tokenizer produced no token for the swap prompt")
    prompt_token_count = 17
    prompt_ids = (
        seed_ids
        * ((prompt_token_count + len(seed_ids) - 1) // len(seed_ids))
    )[:prompt_token_count]
    params = SamplingParams(
        temperature=0.0,
        max_tokens=48,
        ignore_eos=True,
    )
    await asyncio.gather(
        *(
            consume_request(
                engine,
                TokensPrompt(prompt_token_ids=list(prompt_ids)),
                params,
                request_id=f"swap-{request_index}",
            )
            for request_index in range(4)
        )
    )


async def shutdown_engine(engine: AsyncLLMEngine) -> None:
    """Let the remote TP loop finish before terminating worker processes."""
    executor = engine.engine.model_executor
    loop = asyncio.get_running_loop()
    deadline = loop.time() + 5.0

    # After the final RequestOutput, run_engine_loop needs one more iteration
    # to observe that no request remains and stop the follower's long-running
    # start_worker_execution_loop task.
    while (
        getattr(executor, "parallel_worker_tasks", None) is not None
        and loop.time() < deadline
    ):
        await asyncio.sleep(0.05)

    background_task = engine._background_loop_unshielded
    engine.shutdown_background_loop()
    if background_task is not None:
        try:
            await background_task
        except asyncio.CancelledError:
            pass

    # This is only a timeout fallback. Normally run_engine_loop has already
    # stopped the remote loop and set parallel_worker_tasks back to None.
    if getattr(executor, "parallel_worker_tasks", None) is not None:
        await engine.engine.stop_remote_worker_execution_loop_async()

    executor.shutdown()


async def run(args):
    tp_size = 2 if args.mode == "tp" else 1
    pp_size = 2 if args.mode == "pp" else 1
    if args.scenario == "swap" and args.mode != "tp":
        raise ValueError("the deterministic swap scenario requires --mode tp")
    if args.scenario == "beam" and args.best_of < 2:
        raise ValueError("--scenario beam requires --best-of >= 2")
    if args.debug_ranks and args.debug_rank >= 0:
        raise ValueError(
            "--debug-ranks (debugpy) and --debug-rank (PDB) are alternatives"
        )
    if args.debug_ranks:
        invalid_ranks = [
            rank
            for rank in args.debug_ranks
            if rank < 0 or rank >= tp_size * pp_size
        ]
        if invalid_ranks:
            raise ValueError(f"invalid debug ranks: {invalid_ranks}")
        install_worker_debugpy(
            args.debug_ranks,
            args.break_at,
            args.debug_port_base,
            args.debug_wait,
        )
    if args.debug_rank >= 0:
        install_worker_breakpoint(args.debug_rank, args.break_at)
    if args.trace_kv:
        install_kv_trace()
    if args.break_main:
        breakpoint()

    swap_scenario = args.scenario == "swap"
    beam_scenario = args.scenario == "beam"
    if swap_scenario:
        max_num_seqs = 4
        num_gpu_blocks_override = 8
    elif beam_scenario:
        max_num_seqs = max(4, args.best_of)
        num_gpu_blocks_override = max(16, args.best_of * 4)
    else:
        max_num_seqs = 1
        num_gpu_blocks_override = None

    engine_args = AsyncEngineArgs(
        model=args.model,
        tokenizer=args.model,
        dtype="half",
        device="cuda",
        tensor_parallel_size=tp_size,
        pipeline_parallel_size=pp_size,
        distributed_executor_backend="mp",
        enforce_eager=True,
        disable_custom_all_reduce=(tp_size > 1),
        guided_decoding_backend="lm-format-enforcer",
        max_model_len=128,
        block_size=16,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=128,
        gpu_memory_utilization=0.50,
        swap_space=1 if swap_scenario else 0,
        num_gpu_blocks_override=num_gpu_blocks_override,
        preemption_mode="swap" if swap_scenario else None,
        disable_log_stats=True,
        disable_log_requests=True,
    )
    print(
        f"mode={args.mode} scenario={args.scenario} "
        f"TP={tp_size} PP={pp_size} "
        f"best_of={args.best_of if beam_scenario else 1} "
        f"CUDA_VISIBLE_DEVICES={os.getenv('CUDA_VISIBLE_DEVICES')}"
    )
    engine = None
    try:
        engine = AsyncLLMEngine.from_engine_args(engine_args)
        if swap_scenario:
            await run_swap_pressure(engine)
        elif beam_scenario:
            await run_beam_search(engine, args.mode, args.best_of)
        else:
            await run_smoke(engine, args.mode)
    finally:
        if engine is not None:
            await shutdown_engine(engine)


def main():
    args = parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()