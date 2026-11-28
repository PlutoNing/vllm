#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""vLLM v0.30.0 CPU 推理冒烟与单步调试入口脚本。

支持一键切换常用小型调试模型（零拷贝复用本机已有模型目录或 ~/.cache/huggingface 全局缓存）：
  - tiny-llama : hmellor/tiny-random-LlamaForCausalLM（随机权重极小模型，秒级跑通全链路）
  - qwen2      : 优先复用 /data/paul/work/p40-ai/models/Qwen2.5-0.5B-Instruct，不存在则回退 HF ID
  - gpt2       : 优先复用 /data/paul/work/p40-ai/models/gpt2，不存在则回退 openai-community/gpt2
  - tinyllama-1.1b / opt-125m : 优先复用 /data/paul/work/p40-ai/models/ 下的同名目录

调试提示：
  - v0.30 (V1 架构) 默认开启多进程 EngineCore (VLLM_ENABLE_V1_MULTIPROCESSING=1)。
  - 单步跟踪 Scheduler / KVCacheManager / CPUModelRunner 时，建议设置
    VLLM_ENABLE_V1_MULTIPROCESSING=0（本脚本支持 --inproc 参数自动设置），
    使前端与 EngineCore 运行在同一进程内，断点可直通全部核心模块。
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--preset",
        choices=("tiny-llama", "qwen2", "gpt2", "tinyllama-1.1b", "opt-125m"),
        default="tiny-llama",
        help="内置调试模型预设（若同时指定 --model 则以 --model 为准）",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="自定义本地模型目录路径或 HuggingFace 模型 ID",
    )
    parser.add_argument(
        "--revision",
        default=None,
        help="HuggingFace 模型 revision（仅远端缓存模型需要）",
    )
    parser.add_argument(
        "--model-root",
        type=Path,
        default=Path(os.environ.get("VLLM_LOCAL_MODEL_ROOT", "/data/paul/work/p40-ai/models")),
        help="本机公共模型存放根目录，用于零拷贝直接引用已有模型",
    )
    parser.add_argument(
        "--dtype",
        default="float32",
        choices=("auto", "float32", "bfloat16", "float16"),
        help="CPU 推理数据类型（无 AVX512-BF16 的 AVX2 机器推荐 float32）",
    )
    parser.add_argument("--max-model-len", type=int, default=128)
    parser.add_argument("--num-requests", type=int, default=2)
    parser.add_argument("--max-num-seqs", type=int, default=2)
    parser.add_argument("--max-num-batched-tokens", type=int, default=128)
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--prompt-repeat", type=int, default=1)
    parser.add_argument(
        "--enable-prefix-caching",
        action="store_true",
        help="显式开启 Prefix Caching（便于观察 BlockPool 命中）",
    )
    parser.add_argument(
        "--inproc",
        action="store_true",
        help="设置 VLLM_ENABLE_V1_MULTIPROCESSING=0，使 EngineCore 在同一进程内运行以便单步断点调试",
    )
    return parser


def resolve_model(args: argparse.Namespace) -> tuple[str, str | None]:
    """返回 (model_path_or_id, revision)，优先零拷贝引用本机已有目录。"""
    if args.model:
        return args.model, args.revision

    root = args.model_root
    presets: dict[str, tuple[Path, str, str | None]] = {
        "tiny-llama": (
            root / "tiny-random-LlamaForCausalLM",
            "hmellor/tiny-random-LlamaForCausalLM",
            "9408c553e5c189a7dcdc5a5dbd2feb476b061759",
        ),
        "qwen2": (
            root / "Qwen2.5-0.5B-Instruct",
            "Qwen/Qwen2.5-0.5B-Instruct",
            None,
        ),
        "gpt2": (
            root / "gpt2",
            "openai-community/gpt2",
            None,
        ),
        "tinyllama-1.1b": (
            root / "TinyLlama-1.1B-Chat-v1.0",
            "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
            None,
        ),
        "opt-125m": (
            root / "opt-125m",
            "facebook/opt-125m",
            None,
        ),
    }

    local_dir, hf_id, default_rev = presets[args.preset]
    if local_dir.is_dir():
        return str(local_dir), None
    return hf_id, (args.revision or default_rev)


def main() -> None:
    # 必须在 import vllm 之前解析参数并设置环境变量，确保 vllm.envs 读取生效
    args = build_parser().parse_args()

    os.environ.setdefault("VLLM_TARGET_DEVICE", "cpu")
    os.environ.setdefault("VLLM_CPU_KVCACHE_SPACE", "1")
    os.environ.setdefault("VLLM_CPU_OMP_THREADS_BIND", "0-7")
    if args.inproc:
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

    from vllm import LLM, SamplingParams
    from vllm.platforms import current_platform
    from vllm.version import __version__

    model_target, revision = resolve_model(args)

    llm_kwargs: dict[str, object] = {
        "model": model_target,
        "dtype": args.dtype,
        "enforce_eager": True,
        "max_model_len": args.max_model_len,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "max_num_seqs": args.max_num_seqs,
        "enable_prefix_caching": args.enable_prefix_caching,
    }
    if revision is not None:
        llm_kwargs["revision"] = revision
        llm_kwargs["tokenizer_revision"] = revision

    mp_mode = os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING", "1")
    print(
        f"pid={os.getpid()} vLLM={__version__} platform={current_platform.device_type} "
        f"VLLM_ENABLE_V1_MULTIPROCESSING={mp_mode}"
    )
    print(f"preset={args.preset} model={model_target}" + (f"@{revision}" if revision else ""))
    print(
        f"dtype={args.dtype} requests={args.num_requests} max_num_seqs={args.max_num_seqs} "
        f"max_num_batched_tokens={args.max_num_batched_tokens} max_tokens={args.max_tokens}"
    )

    llm = LLM(**llm_kwargs)
    params = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)

    prompt_templates = [
        "The Linux scheduler handles runnable tasks because",
        "Paged virtual memory maps virtual addresses to",
        "Continuous batching combines inference requests by",
        "The KV cache stores attention keys and values so that",
    ]
    prompts = [
        f"Request {i}: "
        + " ".join([prompt_templates[i % len(prompt_templates)]] * args.prompt_repeat)
        for i in range(args.num_requests)
    ]

    for output in llm.generate(prompts, params, use_tqdm=False):
        generated = output.outputs[0]
        print(
            f"prompt={output.prompt!r} "
            f"token_ids={list(generated.token_ids)} text={generated.text!r}"
        )


if __name__ == "__main__":
    main()
