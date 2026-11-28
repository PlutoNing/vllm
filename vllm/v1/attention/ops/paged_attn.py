# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


import torch

from vllm.platforms import current_platform

if current_platform.is_cuda_alike():
    from vllm import _custom_ops as ops
elif current_platform.is_xpu():
    from vllm._xpu_ops import xpu_ops as ops  # type: ignore[no-redef]


class PagedAttention:
    """【vLLM 经典 V0/ROCm 手写 C++/HIP PagedAttention 的 KV Cache 特殊内存排布工具】
    对比 `FLASH_ATTN` / `TRITON_ATTN` 的标准 4D `(num_blocks, block_size, num_kv_heads, head_size)` 布局，
    这里的 `split_kv_cache` 揭示了 `ROCM_ATTN` 最与众不同的**非对称 5D K + 转置 4D V 硬件内存布局**：
      - `x = 16 // element_size`: 凑满 16 字节（128-bit 硬件向量加载指令 `dwordx4` / `float4`）的元素个数（FP16/BF16 时 `x=8`，FP8 时 `x=16`）。
      - `key_cache`  : `[num_blocks, num_kv_heads, head_size // x, block_size, x]`
                       把每个 head_size 切成 `x` 宽的小条，内层跨过 `block_size` 个 token，使 GPU Warp 在算 `Q @ K^T` 点积时合并访存（Coalesced Memory Access）！
      - `value_cache`: `[num_blocks, num_kv_heads, head_size, block_size]`
                       注意最后两维与常规相反——`block_size` 在最内层连续维！这样在算 `Softmax(QK^T) @ V` 沿序列方向加权累加时，同一特征维度的不同 token 在显存中紧挨着！
    """
    @staticmethod
    def split_kv_cache(
        kv_cache: torch.Tensor,
        num_kv_heads: int,
        head_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = 16 // kv_cache.element_size()
        num_blocks = kv_cache.shape[1]

        key_cache = kv_cache[0]
        key_cache = key_cache.view(num_blocks, num_kv_heads, head_size // x, -1, x)
        value_cache = kv_cache[1]
        value_cache = value_cache.view(num_blocks, num_kv_heads, head_size, -1)
        return key_cache, value_cache

    @staticmethod
    def write_to_paged_cache(
        key: torch.Tensor,
        value: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
        kv_cache_dtype: str,
        k_scale: torch.Tensor,
        v_scale: torch.Tensor,
    ) -> None:
        ops.reshape_and_cache(
            key,
            value,
            key_cache,
            value_cache,
            slot_mapping.flatten(),
            kv_cache_dtype,
            k_scale,
            v_scale,
        )
