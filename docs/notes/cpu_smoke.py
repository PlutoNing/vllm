# SPDX-License-Identifier: Apache-2.0
"""Minimal vLLM v0.6.1 CPU inference smoke test."""

import argparse
import os

# vLLM reads these variables while its modules are imported.
os.environ.setdefault("VLLM_TARGET_DEVICE", "cpu")
os.environ.setdefault("VLLM_CPU_KVCACHE_SPACE", "1")
os.environ.setdefault("VLLM_CPU_OMP_THREADS_BIND", "0-7")

from vllm import LLM, SamplingParams
from vllm.version import __version__

MODEL = "hmellor/tiny-random-LlamaForCausalLM"
MODEL_REVISION = "9408c553e5c189a7dcdc5a5dbd2feb476b061759"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-requests", type=int, default=2)
    parser.add_argument("--max-num-seqs", type=int, default=2)
    parser.add_argument("--max-num-batched-tokens", type=int, default=128)
    parser.add_argument("--max-tokens", type=int, default=8)
    parser.add_argument("--prompt-repeat", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    llm = LLM(
        model=MODEL,
        revision=MODEL_REVISION,
        tokenizer_revision=MODEL_REVISION,
        device="cpu",
        dtype="float32",
        enforce_eager=True,
        max_model_len=128,
        max_num_batched_tokens=args.max_num_batched_tokens,
        max_num_seqs=args.max_num_seqs,
    )
    params = SamplingParams(temperature=0, max_tokens=args.max_tokens)
    prompt_templates = [
        "The Linux scheduler handles runnable tasks.",
        "Paged virtual memory maps virtual addresses.",
        "Continuous batching combines inference requests.",
        "The KV cache stores attention keys and values.",
    ]
    prompts = [
        f"Request {i}: "
        + " ".join([prompt_templates[i % len(prompt_templates)]]
                   * args.prompt_repeat)
        for i in range(args.num_requests)
    ]

    print(f"pid={os.getpid()} vLLM={__version__}")
    print(f"model={MODEL}@{MODEL_REVISION}")
    print(
        f"requests={args.num_requests} max_num_seqs={args.max_num_seqs} "
        f"max_num_batched_tokens={args.max_num_batched_tokens} "
        f"max_tokens={args.max_tokens}"
    )
    for output in llm.generate(prompts, params, use_tqdm=False):
        generated = output.outputs[0]
        print(
            f"prompt={output.prompt!r} "
            f"token_ids={generated.token_ids} text={generated.text!r}"
        )


if __name__ == "__main__":
    main()
