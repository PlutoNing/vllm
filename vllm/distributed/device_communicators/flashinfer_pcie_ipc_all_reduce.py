# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlashInfer PCIe CUDA-IPC all-reduce integration.

This backend targets small tensor-parallel all-reduces on a single PCIe-only
node.  Its workspace has a stricter lifetime and stream contract than the
existing FlashInfer MNNVL/TRT-LLM all-reduce implementation, so it intentionally
lives behind a separate wrapper and an opt-in environment variable.
"""

from collections.abc import Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from vllm.distributed.parallel_state import in_the_same_node_as
from vllm.logger import init_logger
from vllm.platforms import current_platform

if TYPE_CHECKING:
    from vllm.v1.worker.gpu_worker import Worker

logger = init_logger(__name__)

_SUPPORTED_WORLD_SIZES = (2, 4, 8)
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)

try:
    import flashinfer.comm as flashinfer_comm

    _pcie_ipc_available = hasattr(flashinfer_comm, "PcieIpcAllReduceWorkspace")
except ImportError:
    flashinfer_comm = None  # type: ignore[assignment]
    _pcie_ipc_available = False


# 面向无 NVLink 的单机 2/4/8 卡纯 PCIe CUDA 服务器的低延迟小批次 AllReduce 包装器（需设置 VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1）。
# 存在背景：vLLM 内置 CustomAllreduce 在单机超过 2 卡（如 TP=4/8）且无 NVLink 全互联时会直接禁用；本类填补了纯 PCIe 多卡 Decode 小张量的加速空白。
# 两阶段生命周期：
#   1. CudaCommunicator.__init__ 阶段仅完成拓扑静态检查，self.workspace 保持为 None（模型加载与 KV Cache 探测期自动落回 PyNCCL）；
#   2. GPUWorker 在录制 CUDA Graph 前夕调用文件底部的 warmup_flashinfer_pcie_ipc_allreduce -> setup()，按精确捕图批次列表完成显存分配与实测调优后正式启用。
class FlashInferPcieIpcAllReduce:
    """vLLM lifecycle wrapper for FlashInfer's PCIe IPC all-reduce."""

    def __init__(
        self,
        group: ProcessGroup,
        tune_group: ProcessGroup,
        device: int | str | torch.device,
    ) -> None:
        # 校验 FlashInfer 版本支持、CUDA 平台、组大小（2/4/8）以及全组成员同机条件。
        # 参数中 group 为 NCCL 数据面组，tune_group 为 Gloo CPU 控制面组（供后续 setup 阶段交换 autotune 耗时结果）。
        self.disabled = True
        self.group = group
        self.tune_group = tune_group
        self.device = torch.device(device)
        self.world_size = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.workspace: Any | None = None
        self.hidden_dim = 0
        self.dtype: torch.dtype | None = None

        if not _pcie_ipc_available:
            logger.warning_once(
                "FlashInfer PCIe IPC all-reduce was requested but this "
                "FlashInfer build does not provide PcieIpcAllReduceWorkspace; "
                "falling back to another all-reduce backend."
            )
            return
        if not current_platform.is_cuda():
            logger.warning_once(
                "FlashInfer PCIe IPC all-reduce requires the CUDA platform."
            )
            return
        if self.world_size not in _SUPPORTED_WORLD_SIZES:
            logger.warning_once(
                "FlashInfer PCIe IPC all-reduce does not support world_size=%d; "
                "supported sizes are %s.",
                self.world_size,
                _SUPPORTED_WORLD_SIZES,
            )
            return
        if not all(in_the_same_node_as(tune_group, source_rank=0)):
            logger.warning_once(
                "FlashInfer PCIe IPC all-reduce requires every rank in the TP "
                "group to be on one node."
            )
            return

        # Setup is deferred until kernel_warmup, where the model hidden size and
        # exact CUDA Graph buckets are known. Until then dispatch falls through.
        self.disabled = False

    @property
    def initialized(self) -> bool:
        return not self.disabled and self.workspace is not None

    def setup(
        self,
        *,
        hidden_dim: int,
        dtype: torch.dtype,
        capture_sizes: Sequence[int],
        tune_cache: Path,
    ) -> None:
        """Allocate, tune, and prepare the exact graph-capture shapes."""
        # 由 warmup_flashinfer_pcie_ipc_allreduce 在进入 CUDA Graph 捕图前调用：
        # 按最大捕图 batch * hidden_dim 分配跨卡 PCIe IPC 工作区，对未命中磁盘缓存的形状执行实测搜索调优，并预生成全部捕图形状的执行计划。
        if self.disabled or self.workspace is not None:
            return
        if dtype not in _SUPPORTED_DTYPES:
            logger.warning_once(
                "FlashInfer PCIe IPC all-reduce does not support dtype=%s; "
                "falling back to another all-reduce backend.",
                dtype,
            )
            self.disabled = True
            return

        batches = tuple(sorted({int(size) for size in capture_sizes if size > 0}))
        if not batches:
            logger.warning_once(
                "FlashInfer PCIe IPC all-reduce has no CUDA Graph capture sizes "
                "to prepare; falling back to another all-reduce backend."
            )
            self.disabled = True
            return

        self.hidden_dim = int(hidden_dim)
        self.dtype = dtype
        max_numel = batches[-1] * self.hidden_dim
        workspace = flashinfer_comm.PcieIpcAllReduceWorkspace(
            group=self.group,
            max_numel=max_numel,
            dtype=dtype,
            tune_batches=batches,
            tune_cache=str(tune_cache),
        )
        self.workspace = workspace

        # tune() reuses a complete persisted cache and profiles only cache
        # misses. It is deliberately mandatory: FlashInfer's seed policy was
        # substantially slower than NCCL for the target TP4 decode workload.
        # PcieIpcAllReduceWorkspace 内部实施严格的单 CUDA Stream 访问守卫（防止多流并发写坏同一块静态 IPC 缓冲区），
        # 因此调优前后均需同步设备并调用 rebind_stream 将守卫绑定到当前活跃流上。
        torch.accelerator.synchronize(self.device)
        workspace.rebind_stream()
        workspace.tune(
            [self.hidden_dim],
            dtype=dtype,
            tune_group=self.tune_group,
        )
        workspace.prepare([(batch, self.hidden_dim) for batch in batches], dtype=dtype)
        torch.accelerator.synchronize(self.device)
        workspace.rebind_stream()
        logger.info_once(
            "Initialized FlashInfer PCIe IPC all-reduce for TP%d, hidden_dim=%d, "
            "dtype=%s, max_tokens=%d.",
            self.world_size,
            self.hidden_dim,
            dtype,
            batches[-1],
        )

    def should_use(self, inp: torch.Tensor) -> bool:
        # CudaCommunicator.all_reduce 第 3 关准入检查：要求已完成 setup 初始化、连续二维 CUDA 张量、列数等于 hidden_dim 且形状已被 workspace 支持。
        workspace = self.workspace
        return bool(
            not self.disabled
            and workspace is not None
            and inp.is_cuda
            and inp.is_contiguous()
            and inp.dim() == 2
            and inp.shape[1] == self.hidden_dim
            and inp.dtype == self.dtype
            and workspace.supports(inp)
        )

    def all_reduce(self, inp: torch.Tensor) -> torch.Tensor:
        # 调用底层 PCIe IPC 工作区执行跨卡归约并返回新张量。
        assert self.workspace is not None
        return self.workspace.all_reduce(inp)

    @contextmanager
    def capture(self):
        """Move the single-stream workspace to and from the capture stream."""
        # 由 GroupCoordinator.graph_capture() 包裹调用：
        # 录制 CUDA Graph 时会切换到一个专用的新建 capture stream，进入时同步旧流并将 workspace 的单流守卫重绑到该捕图流（供捕图前的 warmup 使用），
        # 退出捕图流切回常规计算流时在 finally 中再次同步并重绑回主计算流。
        workspace = self.workspace
        if workspace is None:
            yield
            return

        # The caller orders graph capture against normal execution. A device
        # sync makes that assertion explicit before relaxing FlashInfer's
        # single-stream guard. Captured launches themselves are exempt from the
        # guard, while capture warmups execute and bind to the capture stream.
        torch.accelerator.synchronize(self.device)
        workspace.rebind_stream()
        try:
            yield
        finally:
            torch.accelerator.synchronize(self.device)
            workspace.rebind_stream()

    def destroy(self) -> None:
        # 销毁底层 PCIe IPC 工作区并释放跨卡映射显存（由 CudaCommunicator.destroy 调用）。
        workspace = self.workspace
        if workspace is not None:
            workspace.destroy()
            self.workspace = None


def warmup_flashinfer_pcie_ipc_allreduce(worker: "Worker") -> None:
    """Initialize the TP PCIe IPC backend immediately before graph capture."""
    # 由 GPUWorker 在模型加载完毕、准备进入编译与 CUDA Graph 捕图前调用的顶层预热钩子。
    from vllm.distributed.device_communicators.cuda_communicator import (
        CudaCommunicator,
    )
    from vllm.distributed.parallel_state import get_tp_group
    from vllm.model_executor.warmup.flashinfer_autotune_cache import (
        resolve_flashinfer_autotune_file,
    )

    tp_group = get_tp_group()
    communicator = tp_group.device_communicator
    if not isinstance(communicator, CudaCommunicator):
        return
    pcie_comm = communicator.fi_pcie_ipc_ar_comm
    if pcie_comm is None or pcie_comm.disabled:
        return
    # 若开启了双微批并发（DBO / multi-ubatch），两个微批会在不同 CUDA Stream 上并发执行，违反本工作区的单流独占约束，因此主动禁用降级。
    if worker.vllm_config.parallel_config.use_ubatching:
        logger.warning_once(
            "FlashInfer PCIe IPC all-reduce does not yet support DBO or "
            "multi-ubatch execution; falling back to another backend."
        )
        pcie_comm.disabled = True
        return

    capture_sizes = worker.vllm_config.compilation_config.cudagraph_capture_sizes
    if not capture_sizes:
        return

    # 按当前 TP 组成员编号拼装专属的 autotune 缓存 JSON 路径（不同物理 PCIe 槽位组合的最优策略可能不同），触发 setup 完成分配与调优。
    base_cache = resolve_flashinfer_autotune_file(worker.model_runner)
    ranks = "-".join(str(rank) for rank in tp_group.ranks)
    tune_cache = base_cache.with_name(f"pcie_ipc_allreduce_tp_{ranks}.json")
    pcie_comm.setup(
        hidden_dim=worker.model_config.get_hidden_size(),
        dtype=worker.model_config.dtype,
        capture_sizes=capture_sizes,
        tune_cache=tune_cache,
    )
