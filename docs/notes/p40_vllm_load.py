#!/usr/bin/env python3
"""启动单卡、Tensor Parallel 或多副本 vLLM，并模拟在线业务负载。

使用 P40 的 vLLM 虚拟环境运行。``--deployment tp/pp`` 让多张卡协作一个服务；
``--deployment replicas`` 在每张卡启动一个独立服务，并按轮询分配总 QPS。
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging
import math
import os
import random
import signal
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

try:
    import aiohttp
    from transformers import AutoConfig, AutoTokenizer
except ImportError as exc:
    raise SystemExit(
        "请使用 vLLM 虚拟环境运行：\n"
        "/data/paul/work/p40-ai/envs/vllm-p40/bin/python "
        "p40_vllm_load.py --gpu-id 0"
    ) from exc


MODEL = Path("/data/paul/work/p40-ai/models/TinyLlama-1.1B-Chat-v1.0")
RESULT_DIR = Path("/data/paul/work/p40-ai/results/simple-load")

# 服务端使用已经在 P40 上验证过的固定配置。
MAX_MODEL_LEN = 2048
""" vLLM同时active的序列最多8条。inflight=34时，
大致可以理解为最多8条正在调度/执行，其余请求主要在vLLM内部等待，具体数量会因prefill和调度状态变化。 """
MAX_NUM_SEQS = 8
MAX_NUM_BATCHED_TOKENS = 2048
GPU_MEMORY_UTILIZATION = 0.80


@dataclass(frozen=True)
class PromptBucket:
    weight: float
    input_range: tuple[int, int]
    output_range: tuple[int, int]


# 调整业务长短分布时只需修改这里。
PROMPT_MIX = (
    PromptBucket(0.50, (32, 128), (16, 64)),
    PromptBucket(0.35, (128, 512), (32, 128)),
    PromptBucket(0.15, (512, 1536), (64, 256)),
)

INSTRUCTIONS = (
    "Summarize the following information and list the important conclusions.",
    "Analyze the following service issue and propose practical next steps.",
    "Extract the key facts, constraints, and risks from the following text.",
    "Answer the question using the supplied context and explain your reasoning.",
    "Rewrite the following notes as a concise technical report.",
)

CORPUS = (
    "The service handles requests with different latency requirements. Each "
    "request passes through validation, scheduling, model execution, and a "
    "streaming response.",
    "During peak traffic the queue grows temporarily, while short and long "
    "requests are processed together. Operators care about successful requests "
    "and predictable tail latency.",
    "Recent conversation history is kept in the prompt. Older messages are "
    "summarized so the context stays within the model limit without losing "
    "important constraints.",
    "A production incident can involve configuration changes, resource pressure, "
    "timeouts, retries, and partial failures. Observed facts must be separated "
    "from assumptions.",
    "Engineers record input and output token counts together with time to first "
    "token, time per output token, and end-to-end latency.",
)


@dataclass
class Result:
    status: str
    input_tokens: int = 0
    output_tokens: int = 0
    ttft_ms: float | None = None
    tpot_ms: float | None = None
    e2e_ms: float | None = None


@dataclass
class ServerProcess:
    label: str
    gpu_ids: tuple[int, ...]
    port: int
    process: subprocess.Popen[Any]
    log_file: Any
    log_path: Path

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1/completions"


class Metrics:
    """保存当前打印窗口和整个运行期的指标。"""

    def __init__(self) -> None:
        self.window_offered = 0
        self.window_submitted = 0
        self.window_results: list[Result] = []
        self.total_offered = 0
        self.total_submitted = 0
        self.total_results: list[Result] = []

    def offered(self) -> None:
        self.window_offered += 1
        self.total_offered += 1

    def submitted(self) -> None:
        self.window_submitted += 1
        self.total_submitted += 1

    def add(self, result: Result) -> None:
        self.window_results.append(result)
        self.total_results.append(result)

    def take_window(self) -> tuple[int, int, list[Result]]:
        values = (
            self.window_offered,
            self.window_submitted,
            self.window_results,
        )
        self.window_offered = 0
        self.window_submitted = 0
        self.window_results = []
        return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--deployment",
        choices=("single", "tp", "pp", "replicas"),
        default="single",
        help="单卡、TP/PP 单服务或每卡独立副本",
    )
    parser.add_argument(
        "--gpu-id",
        type=int,
        default=0,
        help="single 兼容参数；指定 --gpu-ids 时被覆盖",
    )
    parser.add_argument(
        "--gpu-ids",
        help="逗号分隔的物理 GPU，例如 0,1",
    )
    parser.add_argument(
        "--port",
        type=int,
        help="single/tp 的服务端口或 replicas 的起始端口",
    )
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument(
        "--served-model-name",
        help="API 中使用的模型名；默认取 --model 目录名",
    )
    parser.add_argument("--duration", type=float, default=300, help="正式压测秒数")
    parser.add_argument("--warmup", type=float, default=30, help="预热秒数")
    parser.add_argument("--interval", type=float, default=10, help="指标窗口秒数")
    parser.add_argument("--qps", type=float, default=0.5, help="平均请求到达率")
    parser.add_argument("--max-inflight", type=int, default=16)
    parser.add_argument("--max-model-len", type=int, default=MAX_MODEL_LEN)
    parser.add_argument("--max-num-seqs", type=int, default=MAX_NUM_SEQS)
    parser.add_argument(
        "--max-num-batched-tokens",
        type=int,
        default=MAX_NUM_BATCHED_TOKENS,
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=GPU_MEMORY_UTILIZATION,
    )
    parser.add_argument(
        "--disable-custom-all-reduce",
        action="store_true",
        help="TP 模式禁用 vLLM custom all-reduce，回退到 NCCL",
    )
    parser.add_argument("--timeout", type=float, default=120, help="单请求超时秒数")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--ignore-eos",
        action="store_true",
        help="强制生成到 max_tokens；默认允许正常 EOS",
    )
    parser.add_argument(
        "--prompt-file",
        type=Path,
        help="本地语料文件，每个非空行作为一段语料",
    )
    args = parser.parse_args()

    try:
        gpu_ids = (
            tuple(int(value.strip()) for value in args.gpu_ids.split(","))
            if args.gpu_ids
            else (args.gpu_id, )
        )
    except ValueError:
        parser.error("--gpu-ids 必须是逗号分隔的整数")
    if not gpu_ids or any(gpu_id < 0 for gpu_id in gpu_ids):
        parser.error("GPU 编号必须是非负整数")
    if len(set(gpu_ids)) != len(gpu_ids):
        parser.error("--gpu-ids 不能包含重复编号")
    if args.deployment == "single" and len(gpu_ids) != 1:
        parser.error("single 模式只能指定一张 GPU")
    if args.deployment in ("tp", "pp", "replicas") and len(gpu_ids) < 2:
        parser.error(f"{args.deployment} 模式至少需要两张 GPU")

    args.gpu_ids = gpu_ids
    args.gpu_id = gpu_ids[0]
    args.port = args.port or 8000 + gpu_ids[0]

    if args.warmup < 0:
        parser.error("--warmup 不能为负数")
    for name in (
        "duration",
        "interval",
        "qps",
        "max_inflight",
        "max_model_len",
        "max_num_seqs",
        "max_num_batched_tokens",
        "timeout",
    ):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} 必须大于 0")
    if not 0 < args.gpu_memory_utilization <= 1:
        parser.error("--gpu-memory-utilization 必须在 (0, 1] 范围内")
    if not args.model.is_dir():
        parser.error(f"模型目录不存在：{args.model}")
    if args.prompt_file and not args.prompt_file.is_file():
        parser.error(f"语料文件不存在：{args.prompt_file}")
    if args.disable_custom_all_reduce and args.deployment != "tp":
        parser.error("--disable-custom-all-reduce 只适用于 tp 模式")
    if args.deployment in ("tp", "pp"):
        config = AutoConfig.from_pretrained(args.model, local_files_only=True)
    if args.deployment == "tp":
        num_heads = getattr(config, "num_attention_heads", 0)
        if not num_heads or num_heads % len(gpu_ids):
            parser.error(
                f"模型 attention heads={num_heads} 不能被 "
                f"TP size={len(gpu_ids)} 整除"
            )
    if args.deployment == "pp":
        num_layers = getattr(config, "num_hidden_layers", 0)
        if not num_layers or num_layers < len(gpu_ids):
            parser.error(
                f"模型 layers={num_layers} 少于 PP size={len(gpu_ids)}"
            )
    args.served_model_name = args.served_model_name or args.model.name
    return args


def percentile(values: list[float], percent: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    position = (len(values) - 1) * percent / 100
    lower, upper = math.floor(position), math.ceil(position)
    if lower == upper:
        return values[lower]
    return values[lower] + (values[upper] - values[lower]) * (position - lower)


def summarize(
    offered: int,
    submitted: int,
    results: list[Result],
    seconds: float,
    inflight: int,
) -> dict[str, Any]:
    counts = {name: 0 for name in ("success", "timeout", "error", "dropped")}
    for result in results:
        counts[result.status] += 1

    successful = [item for item in results if item.status == "success"]
    processed = [item for item in results if item.status != "dropped"]

    def latency(name: str) -> str:
        values = [
            value
            for item in successful
            if (value := getattr(item, name)) is not None
        ]
        parts = [percentile(values, p) for p in (50, 95, 99)]
        return "/".join("-" if value is None else f"{value:.1f}" for value in parts)

    terminal = len(results)
    input_tokens = sum(item.input_tokens for item in processed)
    output_tokens = sum(item.output_tokens for item in processed)
    return {
        "offered": offered,
        "submitted": submitted,
        **counts,
        "success_rate": counts["success"] / terminal if terminal else None,
        "inflight": inflight,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "input_tps": input_tokens / seconds,
        "output_tps": output_tokens / seconds,
        "ttft": latency("ttft_ms"),
        "tpot": latency("tpot_ms"),
        "e2e": latency("e2e_ms"),
    }


def print_metrics(kind: str, seconds: float, summary: dict[str, Any]) -> None:
    rate = summary["success_rate"]
    rate_text = "-" if rate is None else f"{rate * 100:.1f}%"
    logging.info(
        "%s=%.1fs offered=%d submitted=%d ok=%d success=%s "
        "timeout=%d error=%d dropped=%d inflight=%d "
        "tokens(in/out)=%d/%d tok/s(in/out)=%.1f/%.1f "
        "ttft(p50/p95/p99)=%sms tpot=%sms e2e=%sms",
        kind,
        seconds,
        summary["offered"],
        summary["submitted"],
        summary["success"],
        rate_text,
        summary["timeout"],
        summary["error"],
        summary["dropped"],
        summary["inflight"],
        summary["input_tokens"],
        summary["output_tokens"],
        summary["input_tps"],
        summary["output_tps"],
        summary["ttft"],
        summary["tpot"],
        summary["e2e"],
    )


class LoadGenerator:
    def __init__(
        self,
        args: argparse.Namespace,
        tokenizer: Any,
        corpus: tuple[str, ...],
        metrics: Metrics,
        urls: tuple[str, ...],
    ) -> None:
        self.args = args
        self.tokenizer = tokenizer
        self.corpus = corpus
        self.metrics = metrics
        self.urls = urls
        self.random = random.Random(args.seed)
        self.inflight: set[asyncio.Task[None]] = set()
        self.request_id = 0
        self.next_url = 0

    def make_prompt(self) -> tuple[str, int, int]:
        bucket = self.random.choices(
            PROMPT_MIX,
            weights=[item.weight for item in PROMPT_MIX],
        )[0]
        target_input = self.random.randint(*bucket.input_range)
        max_output = self.random.randint(*bucket.output_range)
        parts = [
            f"Request {self.request_id}. {self.random.choice(INSTRUCTIONS)}"
        ]
        while True:
            parts.append(self.random.choice(self.corpus))
            token_ids = self.tokenizer.encode(
                "\n".join(parts),
                add_special_tokens=False,
            )
            if len(token_ids) >= target_input:
                prompt = self.tokenizer.decode(
                    token_ids[:target_input],
                    skip_special_tokens=True,
                )
                input_tokens = len(
                    self.tokenizer.encode(prompt, add_special_tokens=True)
                )
                return prompt, input_tokens, max_output

    async def request(
        self,
        session: aiohttp.ClientSession,
        request_id: int,
        prompt: str,
        input_tokens: int,
        max_output: int,
        collect: bool,
        url: str,
    ) -> None:
        payload = {
            "model": self.args.served_model_name,
            "prompt": prompt,
            "max_tokens": max_output,
            "temperature": 0.7,
            "top_p": 0.9,
            "seed": self.args.seed + request_id,
            "ignore_eos": self.args.ignore_eos,
            "stream": True,
        }
        started = time.perf_counter()
        first_token_at: float | None = None
        generated_text = ""
        status = "success"

        try:
            async with asyncio.timeout(self.args.timeout):
                async with session.post(url, json=payload) as response:
                    if response.status != 200:
                        body = await response.text()
                        raise RuntimeError(f"HTTP {response.status}: {body[:200]}")
                    """ 不是“返回一句话就喂一个prompt”
每个请求调用的是流式completion接口：POST /v1/completions
stream=true
服务端会返回许多SSE文本片段。片段不等于句子，也不等于一个完整token。脚本不断拼接 """
                    async for raw_line in response.content:
                        line = raw_line.decode("utf-8").strip()
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        """ 收到[DONE]才算整个请求结束。 """
                        if data == "[DONE]":
                            break
                        text = json.loads(data)["choices"][0]["text"]
                        if text:
                            first_token_at = first_token_at or time.perf_counter()
                            generated_text += text
        except TimeoutError:
            status = "timeout"
        except Exception as exc:
            status = "error"
            logging.debug("request %d failed: %s", request_id, exc)

        if not collect:
            return
        finished = time.perf_counter()
        output_tokens = len(
            self.tokenizer.encode(generated_text, add_special_tokens=False)
        )
        ttft_ms = (
            (first_token_at - started) * 1000 if first_token_at is not None else None
        )
        tpot_ms = (
            (finished - first_token_at) * 1000 / (output_tokens - 1)
            if first_token_at is not None and output_tokens > 1
            else None
        )
        self.metrics.add(
            Result(
                status=status,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                ttft_ms=ttft_ms,
                tpot_ms=tpot_ms,
                e2e_ms=(finished - started) * 1000,
            )
        )

    async def run(
        self,
        session: aiohttp.ClientSession,
        seconds: float,
        collect: bool,
        stop: asyncio.Event,
        servers: tuple[ServerProcess, ...],
    ) -> None:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline and not stop.is_set():
            for server in servers:
                if server.process.poll() is not None:
                    raise RuntimeError(
                        f"{server.label} vLLM 异常退出，"
                        f"退出码 {server.process.returncode}；"
                        f"日志：{server.log_path}"
                    )

            self.request_id += 1
            request_id = self.request_id
            prompt, input_tokens, max_output = self.make_prompt()
            if collect:
                self.metrics.offered()

            if len(self.inflight) >= self.args.max_inflight:
                if collect:
                    self.metrics.add(Result("dropped"))
            else:
                if collect:
                    self.metrics.submitted()
                url = self.urls[self.next_url % len(self.urls)]
                self.next_url += 1
                task = asyncio.create_task(
                    self.request(
                        session,
                        request_id,
                        prompt,
                        input_tokens,
                        max_output,
                        collect,
                        url,
                    )
                )
                self.inflight.add(task)
                task.add_done_callback(self.inflight.discard)

            delay = self.random.expovariate(self.args.qps)
            delay = min(delay, max(0.0, deadline - time.monotonic()))
            if delay:
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(stop.wait(), timeout=delay)

        if self.inflight:
            await asyncio.gather(*tuple(self.inflight), return_exceptions=True)


def load_corpus(path: Path | None) -> tuple[str, ...]:
    if path is None:
        return CORPUS
    lines = tuple(
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )
    if not lines:
        raise ValueError(f"语料文件没有非空内容：{path}")
    return lines


def start_server(
    args: argparse.Namespace,
    label: str,
    gpu_ids: tuple[int, ...],
    port: int,
    server_log: Path,
) -> ServerProcess:
    with socket.socket() as sock:
        if sock.connect_ex(("127.0.0.1", port)) == 0:
            raise RuntimeError(f"端口 {port} 已被占用")

    env = os.environ.copy()
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": ",".join(map(str, gpu_ids)),
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "VLLM_ATTENTION_BACKEND": "XFORMERS",
            "PYTHONNOUSERSITE": "1",
        }
    )
    command = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        str(args.model),
        "--served-model-name",
        args.served_model_name,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--dtype",
        "half",
        "--enforce-eager",
        "--guided-decoding-backend",
        "lm-format-enforcer",
        "--max-model-len",
        str(args.max_model_len),
        "--max-num-seqs",
        str(args.max_num_seqs),
        "--max-num-batched-tokens",
        str(args.max_num_batched_tokens),
        "--gpu-memory-utilization",
        str(args.gpu_memory_utilization),
        "--swap-space",
        "0",
        "--disable-log-requests",
    ]
    if args.deployment in ("tp", "pp"):
        parallel_option = (
            "--tensor-parallel-size"
            if args.deployment == "tp"
            else "--pipeline-parallel-size"
        )
        command.extend([
            parallel_option,
            str(len(gpu_ids)),
            "--distributed-executor-backend",
            "mp",
        ])
        if args.disable_custom_all_reduce:
            command.append("--disable-custom-all-reduce")

    log_file = server_log.open("w", encoding="utf-8")
    try:
        process = subprocess.Popen(
            command,
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    except BaseException:
        log_file.close()
        raise
    return ServerProcess(
        label=label,
        gpu_ids=gpu_ids,
        port=port,
        process=process,
        log_file=log_file,
        log_path=server_log,
    )


async def wait_until_ready(
    server: ServerProcess,
    timeout: float = 300,
) -> None:
    deadline = time.monotonic() + timeout
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=2)
    ) as session:
        while time.monotonic() < deadline:
            if server.process.poll() is not None:
                raise RuntimeError(
                    f"{server.label} vLLM 启动失败，请检查 {server.log_path}"
                )
            try:
                async with session.get(
                    f"http://127.0.0.1:{server.port}/health"
                ) as response:
                    if response.status == 200:
                        return
            except (aiohttp.ClientError, TimeoutError):
                pass
            await asyncio.sleep(1)
    raise TimeoutError(f"{server.label} vLLM 在 {timeout:.0f} 秒内未就绪")


async def stop_server(server: ServerProcess) -> None:
    if server.process.poll() is not None:
        return
    with contextlib.suppress(ProcessLookupError):
        os.killpg(server.process.pid, signal.SIGINT)
    for _ in range(100):
        if server.process.poll() is not None:
            return
        await asyncio.sleep(0.1)
    with contextlib.suppress(ProcessLookupError):
        os.killpg(server.process.pid, signal.SIGKILL)


async def report_windows(
    interval: float,
    metrics: Metrics,
    generator: LoadGenerator,
    done: asyncio.Event,
) -> None:
    window_started = time.monotonic()
    while True:
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(done.wait(), timeout=interval)
        now = time.monotonic()
        offered, submitted, results = metrics.take_window()
        if offered or results:
            summary = summarize(
                offered,
                submitted,
                results,
                now - window_started,
                len(generator.inflight),
            )
            print_metrics("window", now - window_started, summary)
        window_started = now
        if done.is_set():
            return


def setup_logging(
    deployment: str,
    gpu_ids: tuple[int, ...],
    model_name: str,
) -> tuple[Path, str]:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    safe_model_name = "".join(
        char if char.isalnum() or char in "-_." else "_"
        for char in model_name
    )
    gpu_text = "-".join(map(str, gpu_ids))
    run_name = (
        f"{datetime.now():%Y%m%d-%H%M%S}-"
        f"{safe_model_name}-{deployment}-gpu{gpu_text}"
    )
    client_log = RESULT_DIR / f"{run_name}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(client_log, encoding="utf-8"),
        ],
    )
    return client_log, run_name


async def async_main(args: argparse.Namespace) -> None:
    client_log, run_name = setup_logging(
        args.deployment,
        args.gpu_ids,
        args.served_model_name,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    metrics = Metrics()
    stop = asyncio.Event()
    report_done = asyncio.Event()
    loop = asyncio.get_running_loop()
    for signum in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(signum, stop.set)

    servers: list[ServerProcess] = []
    try:
        if args.deployment == "replicas":
            server_specs = [
                (
                    f"replica-{index}-gpu-{gpu_id}",
                    (gpu_id, ),
                    args.port + index,
                )
                for index, gpu_id in enumerate(args.gpu_ids)
            ]
        else:
            server_specs = [
                (
                    f"{args.deployment}-gpu-"
                    + "-".join(map(str, args.gpu_ids)),
                    args.gpu_ids,
                    args.port,
                )
            ]

        for label, gpu_ids, port in server_specs:
            server_log = RESULT_DIR / f"{run_name}.{label}.server.log"
            servers.append(
                start_server(args, label, gpu_ids, port, server_log)
            )

        server_tuple = tuple(servers)
        generator = LoadGenerator(
            args,
            tokenizer,
            load_corpus(args.prompt_file),
            metrics,
            tuple(server.url for server in server_tuple),
        )
        logging.info(
            "启动模型 %s，deployment=%s，GPU=%s，endpoints=%s；"
            "client_log=%s",
            args.served_model_name,
            args.deployment,
            ",".join(map(str, args.gpu_ids)),
            ",".join(server.url for server in server_tuple),
            client_log,
        )
        for server in server_tuple:
            logging.info(
                "%s：CUDA_VISIBLE_DEVICES=%s port=%d server_log=%s",
                server.label,
                ",".join(map(str, server.gpu_ids)),
                server.port,
                server.log_path,
            )
        await asyncio.gather(
            *(wait_until_ready(server) for server in server_tuple)
        )
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=None)
        ) as session:
            if args.warmup:
                logging.info("预热 %.0fs（不计入指标）", args.warmup)
                await generator.run(
                    session,
                    args.warmup,
                    False,
                    stop,
                    server_tuple,
                )
            if stop.is_set():
                return

            logging.info(
                "开始压测 duration=%.0fs total_qps=%.2f "
                "max_inflight=%d max_model_len=%d max_num_seqs=%d "
                "gpu_memory_utilization=%.2f",
                args.duration,
                args.qps,
                args.max_inflight,
                args.max_model_len,
                args.max_num_seqs,
                args.gpu_memory_utilization,
            )
            measured_started = time.monotonic()
            reporter = asyncio.create_task(
                report_windows(args.interval, metrics, generator, report_done)
            )
            try:
                await generator.run(
                    session,
                    args.duration,
                    True,
                    stop,
                    server_tuple,
                )
            finally:
                report_done.set()
                await reporter

            measured_seconds = time.monotonic() - measured_started
            total = summarize(
                metrics.total_offered,
                metrics.total_submitted,
                metrics.total_results,
                measured_seconds,
                len(generator.inflight),
            )
            print_metrics("total", measured_seconds, total)
    finally:
        if servers:
            await asyncio.gather(
                *(stop_server(server) for server in servers)
            )
        for server in servers:
            server.log_file.close()
        logging.info(
            "deployment=%s GPU=%s 压测结束",
            args.deployment,
            ",".join(map(str, args.gpu_ids)),
        )


def main() -> None:
    args = parse_args()
    try:
        asyncio.run(async_main(args))
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        raise SystemExit(f"错误：{exc}") from exc


if __name__ == "__main__":
    main()
