# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM-owned wrapper over AITER's ``CustomAllreduce``.

vLLM's ``CudaCommunicator`` stores one of these as ``aiter_ar_comm`` (when
``VLLM_ROCM_USE_AITER_CUSTOM_AR`` is set) so the plain allreduce and
the fused allreduce+RMSNorm path share a single AITER instance with its IPC buffers.

"""

import torch
from torch.distributed import ProcessGroup

from vllm.logger import init_logger

logger = init_logger(__name__)


# AMD ROCm 平台对外部 AITER 库 CustomAllreduce 实现的生命周期与能力查询适配器。
# 上游有两个挂载场景（均在 CudaCommunicator.__init__ 中创建并持有为 self.aiter_ar_comm）：
#   1. "tp:*" 张量并行组（当开启 VLLM_ROCM_USE_AITER_CUSTOM_AR 时）：供 CudaCommunicator.all_reduce 第 5 关以及编译器
#      RocmAiterAllReduceFusionPass（AR + RMSNorm [+ Quant] 融合算子）共享同一份预注册 HIP IPC 缓冲区；
#   2. "dp:*" 数据并行组：专供 DP-Attention 在均匀批次 FULL HIP Graph 下加速 all_gatherv 与 reduce_scatterv。
class AiterCustomAllreduce:
    # Default IPC buffer size for AITER's CustomAllreduce.
    # 默认分配 128 MiB（8192 * 1024 * 8 * 2 字节）的静态跨卡 HIP IPC 共享缓冲区。
    MAX_SIZE: int = 8192 * 1024 * 8 * 2

    @classmethod
    def effective_max_size(cls) -> int:
        """
        Max input byte size eligible for AITER custom allreduce.
        """
        # 底层 AITER IPC 缓冲区采用乒乓双缓冲设计（奇偶次调用交替写入前后半区以消除尾栅栏等待），因此单次调用最大可接受的输入字节数为总缓冲区的一半（64 MiB）。
        return cls.MAX_SIZE // 2

    def __init__(
        self,
        group: ProcessGroup,
        device: int | str | torch.device,
        max_size: int | None = None,
    ):
        # 延迟导入外部 aiter 库并实例化底层 _AiterCustomAllreduce（完成同机 XGMI 校验与 HIP IPC 内存句柄交换）。
        from aiter.dist.device_communicators.custom_all_reduce import (
            CustomAllreduce as _AiterCustomAllreduce,
        )

        if max_size is None:
            max_size = self.MAX_SIZE

        self._impl = _AiterCustomAllreduce(group, device, max_size=max_size)

    @property
    def aiter_ca(self):
        return self._impl

    @property
    def disabled(self) -> bool:
        return self._impl.disabled

    def should_custom_ar(self, inp: torch.Tensor) -> bool:
        # 委托底层 AITER 实例检查张量是否满足自定义 AllReduce 的对齐、精度与尺寸上限。
        return self._impl.should_custom_ar(inp)

    def custom_all_reduce(self, inp: torch.Tensor) -> torch.Tensor | None:
        # 执行非原地跨卡自定义 AllReduce 并返回新张量。
        return self._impl.custom_all_reduce(inp)

    def should_custom_ag(self, inp: torch.Tensor) -> bool:
        # 检查张量是否满足 AITER 自定义 AllGather 的准入条件（供 CudaCommunicator.all_gatherv 调用）。
        return self._impl.should_custom_ag(inp)

    def should_custom_rs(self, inp: torch.Tensor, dim: int) -> bool:
        # 检查张量是否满足 AITER 自定义 ReduceScatter 的准入条件（供 CudaCommunicator.reduce_scatterv 调用）。
        return self._impl.should_custom_rs(inp, dim)

    def custom_all_gather(self, inp: torch.Tensor, dim: int = 0) -> torch.Tensor | None:
        # 执行自定义跨卡 AllGather 并返回拼接后的输出张量。
        return self._impl.custom_all_gather(inp, dim=dim)

    def custom_reduce_scatter(
        self, inp: torch.Tensor, out: torch.Tensor, dim: int = 0
    ) -> torch.Tensor | None:
        # 执行自定义跨卡 ReduceScatter 并将当前卡的分片结果写入预分配的 out 张量。
        return self._impl.custom_reduce_scatter(inp, out, dim=dim)

    def use_1stage_fused_ar_rms(self, inp: torch.Tensor) -> bool:
        """Whether AITER's fused allreduce+RMSNorm runs as its one-stage kernel.

        Mirrors the launcher contract of aiter's ``fused_allreduce_rmsnorm``
        (csrc/include/custom_all_reduce.cuh): rows of 16-byte packs, at most
        1024 packs per row, at most 80 tokens, and the byte cap of the
        one-stage custom allreduce for this TP size and topology. Outside it
        the fused op runs the two-stage variant (cross-device reduce-scatter
        + local norm), which is slower than an explicit ``all_reduce`` + norm,
        so callers that can fall back should require this. Capture-static:
        depends only on shape, dtype, TP size and topology.
        """
        # 供 ROCm 融合算子分派器判定当前张量是否能命中 AITER 的高速单阶段（1-Stage）融合 AR+RMSNorm 核函数。
        # 背景原因：超出此边界时 AITER 内部会回退到两阶段融合变体，实测反而慢于分开执行独立的 all_reduce + rmsnorm，故需提前识别拦截。
        hidden_dim = inp.shape[-1]
        # Token cap first: prefill-sized inputs leave here with one comparison.
        # 门槛 1：总 token 行数不超过 80（一行比较即可快速过滤掉所有大 Prefill 批次），且精度为 FP16 或 BF16。
        if inp.numel() // hidden_dim > 80:
            return False
        if inp.dtype not in (torch.bfloat16, torch.float16):
            return False
        # 门槛 2：核函数按 16 字节为一个向量包（FP16/BF16 下 pack_size = 8 个元素），单线程块最多负责一行即 1024 个线程/包（对应最大 hidden_dim = 8192）。
        pack_size = 16 // inp.element_size()
        if hidden_dim % pack_size != 0 or hidden_dim // pack_size > 1024:
            return False
        # 门槛 3：拓扑与单阶段字节上限——TP=2 全放行；TP=4（需 XGMI 全互联）要求总字节 < 256 KiB；TP=8 要求总字节 < 128 KiB。
        ca = self._impl
        world_size = ca.world_size
        if world_size == 2:
            return True
        if not ca.fully_connected:
            return False
        total_bytes = inp.numel() * inp.element_size()
        if world_size <= 4:
            return total_bytes < 256 * 1024
        if world_size <= 8:
            return total_bytes < 128 * 1024
        return False

    def capture(self):
        # 返回底层 AITER 实例的 HIP Graph 捕图上下文管理器（由 GroupCoordinator.graph_capture() 包裹调用，在录图结束时交换动态图地址句柄）。
        return self._impl.capture()

    def close(self) -> None:
        # 关闭并释放底层 AITER 实例持有的 HIP IPC 缓冲区资源（由 CudaCommunicator.destroy 调用）。
        self._impl.close()

    @property
    def supports_dynamic_hidden_dim(self) -> bool:
        """Aiter's fused_allreduce_rmsnorm kernel dispatches on hidden_dim.
        Before aiter v0.1.12 the launcher was template-specialized on HIDDEN_DIM
        and silently no-op'd for sizes outside {512, 1024, 2048, 4096}. From v0.1.12
        hidden_dim is a runtime argument. Older builds are detected via
        AiterCustomAllreduce.supports_dynamic_hidden_dim; This function is used to
        skip fusion for unsupported sizes on them.
        Ref (old kernel): https://github.com/ROCm/aiter/blob/6a0e7b26ccf33164785531212cc2ec2cde0b9243/csrc/include/custom_all_reduce.cuh#L2590
        """
        # 通过探测底层对象是否包含 v0.1.12 引入的 _pool 属性，判断当前安装的 AITER 是否已支持任意运行时 hidden_dim（旧版在非 2 幂维度上会静默空操作算错）。
        return hasattr(self._impl, "_pool")

    @staticmethod
    def build_supports_per_group_quant() -> bool:
        """True if the running AITER build exposes the per-group AR+RMS+quant
        kernel (added in ROCm/aiter PR #2823).

        The pattern registration in ``RocmAiterAllReduceFusionPass`` keys off
        this so vLLM degrades to the AR+RMS-only fusion when run against an
        older aiter that lacks the per-group launcher.
        """
        # 探测当前 AITER 版本是否导出了分组量化融合入口 fused_ar_rms_per_group_quant，供编译期融合 Pass 决定是否注册三合一模式。
        from aiter.dist.device_communicators.custom_all_reduce import (
            CustomAllreduce as _AiterCustomAllreduce,
        )

        return hasattr(_AiterCustomAllreduce, "fused_ar_rms_per_group_quant")

    # TODO(frida-andersson): drop once vLLM pins AITER >= 0.1.14 (ROCm/aiter#2823).
    @property
    def supports_per_group_quant(self) -> bool:
        return self.build_supports_per_group_quant()
