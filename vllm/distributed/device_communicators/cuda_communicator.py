# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


import torch
from torch.distributed import ProcessGroup

import vllm.envs as envs
from vllm._aiter_ops import rocm_aiter_ops
from vllm.distributed.device_communicators.all_reduce_utils import (
    NCCL_SYMM_MEM_ALL_REDUCE_CONFIG,
    should_nccl_symm_mem_ag_rs,
    should_nccl_symm_mem_allreduce,
)
from vllm.distributed.device_communicators.pynccl import register_nccl_symmetric_ops
from vllm.distributed.device_communicators.pynccl_allocator import (
    is_symmetric_memory_enabled,
)
from vllm.logger import init_logger
from vllm.platforms import current_platform

from ..utils import StatelessProcessGroup
from .aiter_custom_all_reduce import AiterCustomAllreduce
from .base_device_communicator import DeviceCommunicatorBase

logger = init_logger(__name__)


class CudaCommunicator(DeviceCommunicatorBase):
    # [CUDA-COMM-DEEPDIVE: STEP06-CUDA-COMM-INIT-GATEKEEPERS]
    # 明确结论：`CudaCommunicator` 是 vLLM 在 NVIDIA CUDA 与 AMD ROCm 双平台上的核心 GPU 数据面通信总调度器！
    # 调用上下文：仅当并行组 `world_size > 1` 且 `use_device_communicator=True` 时，由 `GroupCoordinator.__init__`（见 `STEP02`）
    # 或 `StatelessGroupCoordinator.__init__`（见 `STEP03`）通过平台反射一对一创建并持有。
    # 继承与接口全景账单（对比父类 `DeviceCommunicatorBase` 见 `STEP05`）：
    #   - 唯一直接继承未重写的基类接口：`gather`（1 个，直接走 `torch.distributed.gather`）；
    #   - 重写的基类接口（共 16 个）：`__init__`、`all_reduce`（注意由基类 in-place 改为 out-of-place！）、`all_gather`、`all_gatherv`、
    #     `reduce_scatter`、`reduce_scatterv`、`send`、`recv`、`broadcast`、`destroy`、`suspend`、`resume`、
    #     `checkpoint_prepare`、`checkpoint_restore`、`dispatch_router_logits`、`dispatch`、`combine`、`batch_isend_irecv`；
    #   - 自身全新扩展的公开接口（共 2 个，基类与兄弟类均无）：`custom_all_gather`、`custom_reduce_scatter`（供 Sequence Parallelism 直调 IPC/MNNVL 核函数）；
    #   - 自身新增的内部支撑方法（共 5 个）：`_log_all_reduce_backend_selection`、`_get_symm_scratch`、`_reduce_scatter_symm_mem`、
    #     `_all_gather_symm_mem`、`_all_gather_batched_symm_mem`、`_can_use_aiter_ag_rs`。
    def __init__(
        self,
        cpu_group: ProcessGroup,
        device: torch.device | None = None,
        device_group: ProcessGroup | None = None,
        unique_name: str = "",
        global_ranks: list[int] | None = None,
        global_world_size: int | None = None,
        tcp_store_group: StatelessProcessGroup | None = None,
        use_all2all: bool = False,
    ):
        # 第一步：先调父类 `DeviceCommunicatorBase.__init__` 解析组内/全局 Rank 映射，并计算 `self.use_all2all = (prefix == "ep" and use_all2all)`。
        super().__init__(
            cpu_group,
            device,
            device_group,
            unique_name,
            global_ranks,
            global_world_size,
            use_all2all=use_all2all,
        )
        # Match the group name exactly so ETP does not enable TP-only backends.
        # 【门禁关卡 1：精确组名前缀隔离 `unique_name.split(":")[0] != "tp"`】
        # 明确结论：所有自定义低延迟 AllReduce 后端（`CustomAllreduce`、`SymmMem`、`FlashInfer AR`、`AITER AR`）**只能给标准 `"tp:X"` 组开启**！
        # 为什么这里必须用 `split(":")[0] != "tp"` 精确匹配，而不能用 `"tp" in unique_name`？
        #   1) 防止误伤 `"etp:0"`（Engram Tensor Parallel）：`etp` 包含子串 `"tp"`，但它可能跨 DP 副本且与 `tp` 组并发或共享显存，一旦误开会抢占全局单例 workspace（如 `_fi_ar_workspace`）或耗尽 IPC BAR1 空间；
        #   2) 隔离 `"pp:0"`、`"dp:0"`、`"ep:0"`、`"pcp:0"`、`"dcp:0"`：这些组要么只跑 P2P `send/recv`，要么跑 MoE `all2all` / `ag/rs`，根本不需要每实例预分配几十 MB 的 Custom AllReduce IPC 静态显存池！
        if unique_name.split(":")[0] != "tp":
            # custom allreduce or torch symm mem can be used only by tp
            use_custom_allreduce = False
            use_torch_symm_mem = False
            use_flashinfer_allreduce = False
            use_flashinfer_pcie_ipc_allreduce = False
            use_aiter_allreduce = False
        else:
            # 【门禁关卡 2：进入 `"tp"` 组，逐一核定 5 类加速开关】
            from vllm.distributed.parallel_state import _ENABLE_CUSTOM_ALL_REDUCE

            # `_ENABLE_CUSTOM_ALL_REDUCE` 默认在 CUDA 与 ROCm MI300/MI350 上为 `True`（若传 `--disable-custom-all-reduce` 则被 Worker 置 `False`）。
            use_custom_allreduce = _ENABLE_CUSTOM_ALL_REDUCE
            # PyTorch 原生对称显存开关（默认由 `VLLM_ALLREDUCE_USE_SYMM_MEM` 环境变量控制）。
            use_torch_symm_mem = envs.VLLM_ALLREDUCE_USE_SYMM_MEM
            # FlashInfer all-reduce does not provide a fixed reduction order.
            # 注意 `not envs.VLLM_BATCH_INVARIANT` 互斥锁：因为 IEEE-754 浮点数加法不满足结合律 `(a+b)+c != a+(b+c)`，
            # FlashInfer 的原子/多播归约顺序随 GPU Warp 到达先后而波动，一旦开启严格逐位确定性 `VLLM_BATCH_INVARIANT=1` 必须当场禁用！
            use_flashinfer_allreduce = (
                envs.VLLM_ALLREDUCE_USE_FLASHINFER and not envs.VLLM_BATCH_INVARIANT
            )
            use_flashinfer_pcie_ipc_allreduce = (
                envs.VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC
                and not envs.VLLM_BATCH_INVARIANT
            )
            # ROCm AITER 自定义 AllReduce：必须同时满足 `use_custom_allreduce` 与 `VLLM_ROCM_USE_AITER_CUSTOM_AR` 激活。
            use_aiter_allreduce = use_custom_allreduce and bool(
                rocm_aiter_ops.is_custom_all_reduce_enabled()
            )

        self.use_custom_allreduce = use_custom_allreduce
        self.use_torch_symm_mem = use_torch_symm_mem
        self.use_flashinfer_allreduce = use_flashinfer_allreduce
        self.use_flashinfer_pcie_ipc_allreduce = use_flashinfer_pcie_ipc_allreduce
        self.use_aiter_allreduce = use_aiter_allreduce

        # lazy import to avoid documentation build error
        from vllm.distributed.device_communicators.custom_all_reduce import (
            CustomAllreduce,
        )
        from vllm.distributed.device_communicators.flashinfer_all_reduce import (
            FlashInferAllReduce,
        )
        from vllm.distributed.device_communicators.flashinfer_pcie_ipc_all_reduce import (  # noqa: E501
            FlashInferPcieIpcAllReduce,
        )
        from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
        from vllm.distributed.device_communicators.quick_all_reduce import (
            QuickAllReduce,
        )
        from vllm.distributed.device_communicators.symm_mem import SymmMemCommunicator

        # [CUDA-COMM-DEEPDIVE: STEP07-CUDA-COMM-SUBENGINES-HANDSHAKE]
        # 明确结论：下面按固定拓扑依赖顺序依次建立 1 个通用底盘（`pynccl_comm`）+ 最多 6 个专用加速插件！
        # 共存与回退总原则：专用加速插件都可能因为硬件不支持（如无 NVSwitch、P2P 探测失败）在各自 `__init__` 内部静默把 `.disabled = True`；
        # 只要底盘 `self.pynccl_comm` 存活，任何插件失效或遇到超阈值大张量都能在运行时无缝跌落给 `pynccl_comm` 兜底！
        self.pynccl_comm: PyNcclCommunicator | None = None
        # [ROCM-TP2-QWEN2: STEP10-ROCM-TP2-COMM-ALLREDUCE-ALLGATHER]
        # 【ROCm TP=2 设备通信器 `CudaCommunicator` 构造：RCCL 底盘 + MI300X 专属 P2P 加速插件】
        # 别被类名 `CudaCommunicator` 和 `PyNcclCommunicator` 迷惑 —— 在 ROCm 上 `RocmPlatform.get_device_communicator_cls()`
        # 返回的就是这个类！底层 `NCCLLibrary` 动态加载的是 AMD `/opt/rocm/lib/librccl.so`（RCCL 导出与 NCCL 完全同名的 C ABI 符号）：
        #   1) `self.pynccl_comm`（所有 ROCm 双卡 100% 启用）：TP0 调 `ncclGetUniqueId()` 生成 128 字节通信令牌，经 CPU `Gloo` 
        # 组广播给 TP1，
        #      随后双卡调 `ncclCommInitRank(world_size=2, unique_id, rank)` 建立双卡硬件通信环（MI300X 走 XGMI Infinity Fabric，
        # RX 9070 XT 走 PCIe P2P 或 Host Pinned SHM）；
        #   2) 下方 `self.aiter_ar_comm` / `self.ca_comm` / `self.qr_comm`（仅限 `gfx94`/`gfx95` 如 MI300X `use_custom_allreduce 
        # == True` 时创建！）：
        #      利用 `hipIpcGetMemHandle` 导出物理显存 IPC 句柄并通过 `hipIpcOpenMemHandle` 把对方卡的通信缓冲区直接映射到本卡 GPU 
        # 页表（BAR1/XGMI Aperture），
        #      实现小 batch Decode 时绕过 RCCL 协议栈、单核函数直接跨卡 Load 求和；而在 `gfx1201`（RX 9070 XT）上 `use_custom_allreduce 
        # == False`，这三者全保持 `None`！
        if self.world_size > 1:
            # 1) 构造全组通用底盘 `PyNcclCommunicator`（见 `STEP09`）：
            #    注意 `group` 参数的选择：普通模式下传 Gloo `self.cpu_group`；Elastic EP 无状态模式下传 `tcp_store_group` 交换 128B `ncclUniqueId`。
            self.pynccl_comm = PyNcclCommunicator(
                group=self.cpu_group if tcp_store_group is None else tcp_store_group,
                device=self.device,
            )
            # 若开启 `VLLM_USE_NCCL_SYMM_MEM=1`，向 PyTorch Custom Op 注册表注册一次 `torch.ops.vllm.all_reduce_symmetric_with_copy`（见 `STEP09`/`STEP10`）。
            if is_symmetric_memory_enabled():
                register_nccl_symmetric_ops(self.pynccl_comm)

        self.ca_comm: CustomAllreduce | None = None
        self.qr_comm: QuickAllReduce | None = None
        self.symm_mem_comm: SymmMemCommunicator | None = None
        self.fi_ar_comm: FlashInferAllReduce | None = None
        self.fi_pcie_ipc_ar_comm: FlashInferPcieIpcAllReduce | None = None
        self.aiter_ar_comm: AiterCustomAllreduce | None = None
        self.use_aiter_ag_rs: bool = False

        # 2) 先于 `CustomAllreduce` 初始化 `SymmMemCommunicator`（见 `STEP12`）：
        #    为什么它必须排在 `CustomAllreduce` 前面？看下方 `CustomAllreduce(...)` 的 `symm_mem_enabled` 入参！
        #    如果 `SymmMemCommunicator` 成功启用了 NVSwitch 硬件多播（`.disabled == False`），`CustomAllreduce` 会主动收窄自己的 `max_size`
        #    （例如在 SM90 8 卡上从 8MB 缩减到 256KB），把中大张量让给带宽更高的 NVSwitch `multimem` 硬件归约！
        if use_torch_symm_mem and current_platform.is_cuda():
            self.symm_mem_comm = SymmMemCommunicator(
                group=self.cpu_group,
                device=self.device,
            )

        # 3) 初始化 FlashInfer MNNVL / TRT-LLM AllReduce 包装器（见 `STEP12`）：此处仅校验能力与计算预算，真正的 Workspace 延迟到首次调用或 Pass 融合时创建。
        if self.use_flashinfer_allreduce and self.world_size > 1:
            self.fi_ar_comm = FlashInferAllReduce(
                group=self.cpu_group,
                device=self.device,
            )

        # 4) 初始化 FlashInfer 单机 PCIe IPC AllReduce 包装器（见 `STEP12`）：注意它同时需要 NCCL `self.device_group` 与 Gloo `self.cpu_group`，
        #    且此时 `workspace` 仍为 `None`，必须等 Worker `warmup_flashinfer_pcie_ipc_allreduce` 拿到精确 CUDA Graph 尺寸后才分配和调优。
        if (
            self.use_flashinfer_pcie_ipc_allreduce
            and self.world_size > 1
            and self.device_group is not None
        ):
            self.fi_pcie_ipc_ar_comm = FlashInferPcieIpcAllReduce(
                group=self.device_group,
                tune_group=self.cpu_group,
                device=self.device,
            )

        # 5) ROCm 专属：若启用了 AITER 自定义 AllReduce，创建 `AiterCustomAllreduce`（分配 128MB IPC 缓冲区）。
        if self.use_aiter_allreduce and self.world_size > 1:
            self.aiter_ar_comm = AiterCustomAllreduce(
                group=self.cpu_group,
                device=self.device,
            )

        # 6) 初始化 vLLM 自研 `CustomAllreduce`（见 `STEP11`）：
        #    注意互斥条件 `self.aiter_ar_comm is None`——在 ROCm 上若已创建 AITER，就不再重复创建 vLLM 原生 `CustomAllreduce`，避免双倍 IPC 显存浪费；
        #    在 CUDA 上 `self.aiter_ar_comm` 恒为 `None`，只要 `use_custom_allreduce=True` 必然进入此处执行 NVLink/P2P 探测与 IPC 握手。
        if use_custom_allreduce and self.aiter_ar_comm is None and self.world_size > 1:
            # Initialize a custom fast all-reduce implementation.
            self.ca_comm = CustomAllreduce(
                group=self.cpu_group,
                device=self.device,
                symm_mem_enabled=(
                    self.symm_mem_comm is not None and not self.symm_mem_comm.disabled
                ),
            )

        # AITER custom all-gather/reduce-scatter DP-attention dispatch/combine
        # 7) ROCm DP-Attention 特例后门：前面关卡 1 虽然拦住了非 `"tp"` 组的 AllReduce 插件，但对于名字含 `"dp"`（如 `"dp:0"`）
        #    且卡数为 2/4/8 的 ROCm 组，单独破例实例化 `AiterCustomAllreduce`，仅置 `self.use_aiter_ag_rs = True` 用于加速 `all_gatherv`/`reduce_scatterv`！
        if (
            "dp" in unique_name
            and self.world_size in (2, 4, 8)
            and current_platform.is_rocm()
            and rocm_aiter_ops.is_custom_all_reduce_enabled()
        ):
            self.aiter_ar_comm = AiterCustomAllreduce(
                group=self.cpu_group,
                device=self.device,
            )
            if self.aiter_ar_comm.disabled:
                self.aiter_ar_comm = None
            else:
                self.use_aiter_ag_rs = True

        # 8) ROCm MI300/MI350 专属补充插件 `QuickAllReduce`（低比特 INT8/INT6/INT4/INT3 量化归约）：
        #    与 `ca_comm` 或 `aiter_ar_comm` 共存互补——小张量走无损 Custom AR，达到 MB 级中大张量走 QuickReduce 压缩跨卡流量。
        if use_custom_allreduce and self.world_size > 1 and current_platform.is_rocm():
            # Initialize a custom quick all-reduce implementation for AMD.
            # Quick reduce is designed as a complement to custom allreduce
            # (vLLM's or AITER's), so it is initialized for either backend.
            # Based on quickreduce (https://github.com/mk1-project/quickreduce).
            # On ROCm, 'use_custom_allreduce==True' means it must currently be
            # an MI300 series.
            self.qr_comm = QuickAllReduce(group=self.cpu_group, device=self.device)

        if self.world_size > 1:
            self._log_all_reduce_backend_selection()

        # [CUDA-COMM-DEEPDIVE: STEP08-CUDA-COMM-ALL2ALL-DISPATCHER-INIT]
        # 明确结论：仅当本实例属于 `"ep:X"` 专家并行组且 `parallel_config.use_all2all=True` 时，才进入下方 8 选 1 工厂分支创建 `self.all2all_manager`！
        # 各后端硬件机制与适用场景速查（底层实现详见 `all2all.py` `STEP22`）：
        #   - `"naive"` / `"allgather_reducescatter"` -> `AgRsAll2AllManager`：无需特殊网卡驱动，复用 DP/EP 组的 `all_gatherv` + `reduce_scatterv`；
        #   - `"deepep_high_throughput"` -> `DeepEPHTAll2AllManager`：Prefill 高吞吐模式，占用约 20 个 GPU SM 协同驱动 NVLink P2P 与 IBGDA RDMA Queue Pairs；
        #   - `"deepep_low_latency"` -> `DeepEPLLAll2AllManager`：Decode 极低延迟模式，基于 NVSHMEM/IBGDA 纯 RDMA 原子收发（`max_sms_used() == 0`，零 SM 占用，可与计算重叠）；
        #   - `"mori_high_throughput"` / `"mori_low_latency"` -> `MoriAll2AllManager`：AMD ROCm MI300 (`gfx942`) / MI350 (`gfx950`) 专属 SHMEM 跨卡/跨机核函数；
        #   - `"deepep_v2"` -> `DeepEPV2All2AllManager`：基于 NCCL >= 2.30.4 GIN (GPU-Initiated Networking) 的新一代统一 `ElasticBuffer`；
        #   - `"nixl_ep"` -> `NixlEPAll2AllManager`：支持 Elastic EP 在线动态建连/断连（`stage_ep_size` / `commit_ep_size`）与故障节点掩码隔离的纯 RDMA 引擎；
        #   - `"flashinfer_nvlink_two_sided"` (兼容旧名 `"flashinfer_all2allv"`) -> `FlashInferNVLinkTwoSidedManager`：TRT-LLM 双边 MNNVL NVLink 交换；
        #   - `"flashinfer_nvlink_one_sided"` -> `FlashInferNVLinkOneSidedManager`：TRT-LLM 更新更快的单边 MNNVL NVLink 直接写入核函数。
        if self.use_all2all:
            if self.all2all_backend in ("naive", "allgather_reducescatter"):
                from .all2all import AgRsAll2AllManager

                self.all2all_manager = AgRsAll2AllManager(
                    self.cpu_group, tcp_store_group
                )
            elif self.all2all_backend == "deepep_high_throughput":
                from .all2all import DeepEPHTAll2AllManager

                self.all2all_manager = DeepEPHTAll2AllManager(
                    self.cpu_group, tcp_store_group
                )
            elif self.all2all_backend == "deepep_low_latency":
                from .all2all import DeepEPLLAll2AllManager

                self.all2all_manager = DeepEPLLAll2AllManager(
                    self.cpu_group, tcp_store_group
                )
            elif self.all2all_backend in (
                "mori_high_throughput",
                "mori_low_latency",
            ):
                from .all2all import MoriAll2AllManager

                self.all2all_manager = MoriAll2AllManager(
                    self.cpu_group, self.all2all_backend
                )
            elif self.all2all_backend == "deepep_v2":
                from .all2all import DeepEPV2All2AllManager

                self.all2all_manager = DeepEPV2All2AllManager(
                    self.cpu_group,
                    tcp_store_group,
                    device_group=self.device_group,
                )
            elif self.all2all_backend == "nixl_ep":
                from .all2all import NixlEPAll2AllManager

                self.all2all_manager = NixlEPAll2AllManager(
                    self.cpu_group, tcp_store_group
                )
            elif (
                self.all2all_backend == "flashinfer_all2allv"
                or self.all2all_backend == "flashinfer_nvlink_two_sided"
            ):
                if self.all2all_backend == "flashinfer_all2allv":
                    logger.warning_once(
                        "'flashinfer_all2allv' is deprecated and has been renamed to"
                        "'flashinfer_nvlink_two_sided'. It will be removed in a future"
                        "release."
                    )
                from .all2all import FlashInferNVLinkTwoSidedManager

                self.all2all_manager = FlashInferNVLinkTwoSidedManager(
                    self.cpu_group, tcp_store_group
                )
            elif self.all2all_backend == "flashinfer_nvlink_one_sided":
                from .all2all import FlashInferNVLinkOneSidedManager

                self.all2all_manager = FlashInferNVLinkOneSidedManager(self.cpu_group)
            else:
                raise ValueError(f"Unknown all2all backend: {self.all2all_backend}")

            logger.info_once(
                "Using %s all2all manager.",
                self.all2all_manager.__class__.__name__,
                scope="global",
            )

    def _log_all_reduce_backend_selection(self) -> None:
        """Log the all-reduce backends that are active for this group.

        The dispatch chain in ``all_reduce`` tries backends in this order and
        falls through to the next one if the current backend rejects the
        input (size/dtype gates) or is disabled. The list of "enabled"
        backends below is the subset of potential backends that may be
        chosen at dispatch time for this group; the actual per-call choice
        depends on the input tensor.
        """
        # ⚠️ 【真实代码 vs 原有注释出入当场挑明！】
        # 上方英文 docstring 与下方 `all_potential_ar_backends` 声称 `all_reduce` 的尝试顺序是：
        # `FLASHINFER_PCIE_IPC -> FLASHINFER -> NCCL_SYMM_MEM -> QUICK_REDUCE -> ...`
        # **但紧接着下方 `def all_reduce(self, input_):` 的真实 `if` 执行顺序实际上是**：
        #   0) 预计算 `use_fi_ar = fi_ar_comm.should_use_fi_ar(input_)`（若它为 `True`，仅封堵第 1 关 `NCCL_SYMM_MEM`，并不会封堵第 2、3 关！）；
        #   1) `NCCL_SYMM_MEM`（要求 `not use_fi_ar`） ->
        #   2) `QUICK_REDUCE`（仅 ROCm，与 CUDA 上的 FlashInfer 物理互斥） ->
        #   3) `FLASHINFER_PCIE_IPC` ->
        #   4) `FLASHINFER` (`if use_fi_ar:`) ->
        #   5) `AITER_CUSTOM` -> 6) `CUSTOM` -> 7) `SYMM_MEM` -> 8) `PYNCCL` -> 9) `torch.distributed.all_reduce`。
        # 因此：若用户同时开启了 `FLASHINFER_PCIE_IPC` 与 `NCCL_SYMM_MEM`（且未开 `FLASHINFER`），在 4/8 卡上反而是 `NCCL_SYMM_MEM` 排在前面先拦截！
        # 阅读时一切以下方 `all_reduce()` 的真实 `if` 代码为准（详见 `STEP15`）。
        all_potential_ar_backends = [
            "FLASHINFER_PCIE_IPC",
            "FLASHINFER",
            "NCCL_SYMM_MEM",
            "QUICK_REDUCE",
            "AITER_CUSTOM",
            "CUSTOM",
            "SYMM_MEM",
            "PYNCCL",
        ]
        enabled_ar_backends: list[str] = []
        if (
            self.fi_pcie_ipc_ar_comm is not None
            and not self.fi_pcie_ipc_ar_comm.disabled
        ):
            enabled_ar_backends.append("FLASHINFER_PCIE_IPC")
        if self.fi_ar_comm is not None and not self.fi_ar_comm.disabled:
            enabled_ar_backends.append("FLASHINFER")
        # Mirror the static preconditions of `should_nccl_symm_mem_allreduce`:
        # VLLM_BATCH_INVARIANT off, NCCL symm mem enabled, world_size meets
        # min_world_size, and world_size either has a tuned entry in
        # `custom_ar_preferred_ranges` or is greater than
        # `always_use_above_world_size`. World sizes that fail the latter (e.g.
        # 5/6/7 with the default config) never dispatch NCCL symm mem
        # regardless of input. The per-tensor-size check inside the function
        # stays as a runtime decision.
        nccl_symm_ws_ok = self.world_size >= NCCL_SYMM_MEM_ALL_REDUCE_CONFIG[
            "min_world_size"
        ] and (
            self.world_size
            in NCCL_SYMM_MEM_ALL_REDUCE_CONFIG["custom_ar_preferred_ranges"]
            or self.world_size
            > NCCL_SYMM_MEM_ALL_REDUCE_CONFIG["always_use_above_world_size"]
        )
        if (
            self.pynccl_comm is not None
            and not self.pynccl_comm.disabled
            and is_symmetric_memory_enabled()
            and not envs.VLLM_BATCH_INVARIANT
            and nccl_symm_ws_ok
        ):
            enabled_ar_backends.append("NCCL_SYMM_MEM")
        if self.qr_comm is not None and not self.qr_comm.disabled:
            enabled_ar_backends.append("QUICK_REDUCE")
        if (
            self.use_aiter_allreduce
            and self.aiter_ar_comm is not None
            and not self.aiter_ar_comm.disabled
        ):
            enabled_ar_backends.append("AITER_CUSTOM")
        if self.ca_comm is not None and not self.ca_comm.disabled:
            enabled_ar_backends.append("CUSTOM")
        if self.symm_mem_comm is not None and not self.symm_mem_comm.disabled:
            enabled_ar_backends.append("SYMM_MEM")
        if self.pynccl_comm is not None and not self.pynccl_comm.disabled:
            enabled_ar_backends.append("PYNCCL")

        logger.info_once(
            "Using %s all-reduce backends (in dispatch order) for group "
            "'%s' out of potential backends: %s.",
            "[" + ", ".join(f"'{b}'" for b in enabled_ar_backends) + "]",
            self.unique_name or "<unnamed>",
            "[" + ", ".join(f"'{b}'" for b in all_potential_ar_backends) + "]",
            scope="global",
        )

    def all_reduce(self, input_):
        # [CUDA-COMM-DEEPDIVE: STEP15-RUNTIME-ALL-REDUCE-9-STAGE-WATERFALL]
        # 明确结论：这是全框架调用频率最高的热点函数！每次均以 **out-of-place（非原地修改 `input_`，返回全新 `out` 张量）** 语义执行，
        # 按 9 级瀑布流逐关过滤，谁先满足硬件拓扑与张量字节阈值就由谁发射 GPU Kernel 并立即返回！
        # 调用上下文：由模型层 `RowParallelLinear`/`VocabParallelEmbedding` -> `tensor_model_parallel_all_reduce` ->
        # `torch.ops.vllm.all_reduce` -> `GroupCoordinator._all_reduce_out_place` 在当前计算流（或 CUDA Graph Capture 流）上触发。
        # 代入 8×H100 (SM90, NVSwitch, TP=8, BF16, `hidden=4096`) 开启 `VLLM_USE_NCCL_SYMM_MEM=1` 时的 4 个真实请求尺寸算清分流账：
        #   - 场景 A：Decode 单 token `[1, 4096]` BF16 (`8 KiB <= 16 KiB`) -> 命中【第 1 关 `NCCL_SYMM_MEM`】（NVLS 多播延迟比 Custom AR 更低 1.4x）；
        #   - 场景 B：小微批 `[8, 4096]` BF16 (`64 KiB`，落在 `(16 KiB, 128 KiB)` 区间) -> 第 1 关主动让路 -> 命中【第 6 关 `CUSTOM`】（1-stage IPC 直读归约最快）；
        #   - 场景 C：中批 Prefill `[64, 4096]` BF16 (`512 KiB >= 128 KiB`) -> 再次命中【第 1 关 `NCCL_SYMM_MEM`】（若未开 NCCL SymmMem，则若开 Torch SymmMem 走【第 7 关】，否则超 256KB 走【第 8 关 `PYNCCL`】）；
        #   - 场景 D：超大非对称/未对齐张量（如字节数非 16 倍数或 `float64`） -> 前 7 关全被过滤，稳稳落入【第 8 关 `PYNCCL`】标准 `ncclAllReduce`！
        # [ROCM-TP2-QWEN2: STEP10-ROCM-TP2-COMM-ALLREDUCE-ALLGATHER]（续 1：Qwen2 每步 57 次 TP=2 `all_reduce` 的真实闯关路径）
        # 调用上下文：由 `VocabParallelEmbedding`（1次）+ 28 层 ×（`o_proj` 1次 + `down_proj` 1次）共 57 次触发！
        # 逐关对比两种典型 AMD 显卡在 Prefill（如 `[20, 3584]` FP16 约 `140 KiB`）与 Decode（`[1, 3584]` FP16 仅 `7 KiB`）下的去向：
        #   - 在 RX 9070 XT (`gfx1201`) 上：前面 `fi_ar_comm` / `symm_mem` / `qr_comm` / `aiter_ar_comm` / `ca_comm` 全为 `None` 或 `False`，
        #     一路畅通直达最下方 `out = pynccl_comm.all_reduce(input_)`（发射 RCCL `ncclAllReduce(..., ncclSum, stream)`，并支持录进 HIP `FULL` Graph！）；
        #   - 在 MI300X (`gfx942`) 上：若张量字节数满足阈值且对齐，优先命中 `qr_comm`（QuickReduce 量化压缩跨卡归约）或 `aiter_ar_comm` / `ca_comm`（IPC 直读对端显存归约），
        #     超阈值大 Prefill 张量则自动回退到底部的 `pynccl_comm.all_reduce(input_)` 跑满 XGMI 带宽！
        # 【预判步】：提前计算 `use_fi_ar`（要求 2D 连续 CUDA 张量、FP16/BF16/FP32、且放得下 FlashInfer 3-slot Lamport 缓冲区），
        # 若 `use_fi_ar == True`，用于封堵紧接着的第 1 关 `NCCL_SYMM_MEM`，确保显式开启 `VLLM_ALLREDUCE_USE_FLASHINFER=1` 时优先走第 4 关 FlashInfer。
        fi_ar_comm = self.fi_ar_comm
        use_fi_ar = (
            fi_ar_comm is not None
            and not fi_ar_comm.disabled
            and fi_ar_comm.should_use_fi_ar(input_)
        )

        # since currently we perform copy input -> symm_input -> out-of-place AR
        # return symm_output, we don't need to check if input is symmetric
        # 【第 1 关：NCCL 对称显存 AllReduce (`NCCL_SYMM_MEM`)】
        # 准入条件：`pynccl_comm` 存在 + 未命中 FlashInfer + 开启 `VLLM_USE_NCCL_SYMM_MEM` + 未开 `VLLM_BATCH_INVARIANT` +
        # `world_size >= 4` 且张量字节数不在 `custom_ar_preferred_ranges` 中段避让窗口内（见 `all_reduce_utils.py` `STEP11`）。
        # 执行动作：在 `nccl_symm_mem_context` 内存池中分配已 `ncclCommWindowRegister` 注册的 `symm_input`/`symm_output`，
        # 拷入 `input_` 后调 `ncclAllReduce` 触发 NVSwitch Sharp (NVLS) 硬件多播归约。
        if (
            self.pynccl_comm is not None
            and not use_fi_ar
            and should_nccl_symm_mem_allreduce(self.pynccl_comm.world_size, input_)
        ):
            out = torch.ops.vllm.all_reduce_symmetric_with_copy(input_)
            if out is not None:
                return out
        # 【第 2 关：ROCm MI300/MI350 低比特量化归约 (`QUICK_REDUCE`)】
        # 划界：能走到这里说明未走第 1 关。仅在 AMD `gfx94`/`gfx95`、单机 `world_size in (2,4,8)`、FP16/BF16、16B 对齐且字节数落在 `[min_size, qr_max_size]`（通常 >=1MB）时命中，
        # 将 FP16/BF16 块在线压缩为 INT8/INT6/INT4/INT3 跨 XGMI 归约后再反量化输出（见 `STEP17`）。
        qr_comm = self.qr_comm
        if (
            qr_comm is not None
            and not qr_comm.disabled
            and qr_comm.should_quick_allreduce(input_)
        ):
            out = qr_comm.quick_all_reduce(input_)
            assert out is not None
            return out
        # 【第 3 关：FlashInfer 单机 PCIe IPC AllReduce (`FLASHINFER_PCIE_IPC`)】
        # 划界：专门服务无 NVLink 的单机 2/4/8 卡纯 PCIe CUDA 拓扑，要求已在 `warmup_flashinfer_pcie_ipc_allreduce` 完成 autotune 且 `shape == (B, hidden_dim)`。
        fi_pcie_ipc_ar_comm = self.fi_pcie_ipc_ar_comm
        if fi_pcie_ipc_ar_comm is not None and fi_pcie_ipc_ar_comm.should_use(input_):
            return fi_pcie_ipc_ar_comm.all_reduce(input_)
        # 【第 4 关：FlashInfer MNNVL / TRT-LLM AllReduce (`FLASHINFER`)】
        # 发射带 CUDA 12 PDL (`launch_with_pdl=True`) 的 `flashinfer_comm.allreduce_fusion(kAllReduce)`。
        if use_fi_ar:
            assert fi_ar_comm is not None
            out = fi_ar_comm.all_reduce(input_)
            assert out is not None
            return out
        # 【第 5 关：ROCm AITER 自定义 IPC AllReduce (`AITER_CUSTOM`)】
        # 在 ROCm 上与下一关 `ca_comm` 严格二选一（构造时互斥），直接跨 XGMI BAR1 映射读对端 IPC 显存求和。
        aiter_ar_comm = self.aiter_ar_comm
        if (
            self.use_aiter_allreduce
            and aiter_ar_comm is not None
            and not aiter_ar_comm.disabled
            and aiter_ar_comm.should_custom_ar(input_)
        ):
            out = aiter_ar_comm.custom_all_reduce(input_)
            assert out is not None
            return out
        # 【第 6 关：vLLM 自研 CUDA/ROCm IPC 自定义 AllReduce (`CUSTOM`)】
        # 准入条件：`world_size in (2,4,6,8)`（>2 卡要求 NVLink/XGMI 全互联）、FP32/FP16/BF16、字节数为 16 的整数倍、`weak_contiguous` 且 `< max_size`。
        # 底层分两条路：CUDA Graph 捕图重放期零拷贝直读已注册对端地址（`registered=True`）；Eager 模式先 `cudaMemcpyAsync` 进预注册 `buffer_ptrs` 再发射 1-stage/2-stage PTX 核函数（详见 `STEP16`）。
        ca_comm = self.ca_comm
        if (
            ca_comm is not None
            and not ca_comm.disabled
            and ca_comm.should_custom_ar(input_)
        ):
            out = ca_comm.custom_all_reduce(input_)
            assert out is not None
            return out
        # 【第 7 关：PyTorch 原生对称显存 AllReduce (`SYMM_MEM`)】
        # 划界：前面 `ca_comm` 因超过 `CUSTOM_ALL_REDUCE_MAX_SIZES`（如 SM90 8 卡 >256KB）放行下来的 BF16 中大张量（<=64MB），
        # 若开启了 `VLLM_ALLREDUCE_USE_SYMM_MEM=1`，在此处拷入 `torch_symm_mem` 多播缓冲区发射 `multimem_all_reduce_` 或 `two_shot_all_reduce_`（见 `STEP17`）。
        symm_mem_comm = self.symm_mem_comm
        if symm_mem_comm is not None and symm_mem_comm.should_use_symm_mem(input_):
            out = symm_mem_comm.all_reduce(input_)
            assert out is not None
            return out
        # 【第 8 & 9 关：通用主力底盘 `PYNCCL` 与终极兜底 `torch.distributed.all_reduce`】
        # 划界：所有超阈值大 Prefill 张量、跨机无 MNNVL 拓扑、非 16B 对齐张量、或非 TP 组（如 `etp`/`dp`）的 `all_reduce` 全部汇集于此！
        #   - 正常路径（第 8 关）：`pynccl_comm.all_reduce(input_)` 内部 `torch.empty_like(input_)` 分配 `out` 并向当前 CUDA Stream 提交 `ncclAllReduce`；
        #   - 兜底路径（第 9 关，仅当 `VLLM_DISABLE_PYNCCL=1` 或测试环境无 `libnccl.so` 时触发）：
        #     注意必须先 `out = input_.clone()` 再调 in-place 的 `torch.distributed.all_reduce(out, group=self.device_group)`，严格兑现 out-of-place 契约！
        pynccl_comm = self.pynccl_comm
        if pynccl_comm is None or pynccl_comm.disabled:
            out = input_.clone()
            torch.distributed.all_reduce(out, group=self.device_group)
            return out
        assert pynccl_comm is not None
        out = pynccl_comm.all_reduce(input_)
        if out is None:
            # fall back to the default all-reduce using PyTorch.
            # this usually happens during testing.
            # when we run the model, allreduce only happens for the TP
            # group, where we always have either custom allreduce or pynccl.
            out = input_.clone()
            torch.distributed.all_reduce(out, group=self.device_group)
        return out

    # [CUDA-COMM-DEEPDIVE: STEP18-CUSTOM-AG-RS-EXTENSION-AND-LAMPORT-MULTIMEM]（`CudaCommunicator` 独有扩展接口定义）
    # 明确结论：`custom_all_gather` 与 `custom_reduce_scatter` 在父类 `DeviceCommunicatorBase` 中**并不存在**，是 `CudaCommunicator` 专门为
    # Sequence Parallelism (`vllm/models/common/ops/sequence_parallel.py -> sp_all_gather / sp_reduce_scatter`) 扩展的两个零协议栈直通接口！
    # 返回值契约：若 `self.ca_comm` 未启用、非 CUDA 平台、或输入张量未通过 `should_custom_all_gather`/`should_custom_reduce_scatter`（16B 对齐与字节上限门禁），
    # 直接返回 `None` 通知上游 Caller 回退到下方的标准 `all_gather(x, 0)` / `reduce_scatter(x, 0)`；
    # 若通过门禁：单机 NVLink 走 `ops.custom_all_gather` / `ops.custom_reduce_scatter` IPC 直读核函数，跨机 Blackwell MNNVL 走无栅栏 3-stage Lamport `multimem.st` 核函数！
    def custom_all_gather(self, input_: torch.Tensor) -> torch.Tensor | None:
        ca_comm = self.ca_comm
        if ca_comm is None:
            return None
        return ca_comm.custom_all_gather(input_.contiguous())

    def custom_reduce_scatter(self, input_: torch.Tensor) -> torch.Tensor | None:
        ca_comm = self.ca_comm
        if ca_comm is None:
            return None
        return ca_comm.custom_reduce_scatter(input_.contiguous())

    def all_gather(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
        # [CUDA-COMM-DEEPDIVE: STEP19-RUNTIME-ALL-GATHER-AND-ALL-GATHERV]
        # 明确结论：重写父类 `all_gather`，按 4 条硬件分支路由任意维度 `dim` 的全组等长张量收集（等长即每个 Rank 的 `input_.shape` 完全一致）！
        # Route uniform dim-0 all-gathers through NVLS symmetric memory when
        # enabled (mirrors reduce_scatter); otherwise fall back to the
        # PyNccl/base-class all-gather. Sequence parallelism's
        # gather-before-GEMM uses dim=0 with tp-aligned (uniform) shards.
        if dim < 0:
            dim += input_.dim()
        # 分支 1（CUDA NVLS 对称显存快路径）：当沿 `dim == 0` 拼接（典型如 Sequence Parallelism 在进 Linear 前拼回全量 token）且开启 `VLLM_USE_NCCL_SYMM_MEM=1` 时，
        # 走 `_all_gather_symm_mem` 复用预注册在 NVSwitch 多播窗口的持久化输出缓冲区 `ag_out`，省去每次内存分配与窗口注册开销，且无需任何 `movedim` 重排！
        if dim == 0 and should_nccl_symm_mem_ag_rs():
            return self._all_gather_symm_mem(input_.contiguous())

        # 分支 2（PyNCCL 不可用兜底）：退回父类 `DeviceCommunicatorBase.all_gather`（调 `dist.all_gather_into_tensor`）。
        pynccl_comm = self.pynccl_comm
        if pynccl_comm is None or pynccl_comm.disabled:
            return super().all_gather(input_, dim)

        # On ROCm, the base-class all_gather (all_gather_into_tensor) is faster
        # than the manual pynccl + torch.empty + movedim + reshape path below,
        # which adds a per-call output allocation and (for dim != 0) an extra
        # copy on every step. This is on the hot path for TP forward passes, so
        # keep ROCm on the base-class collective to avoid a decode regression.
        # [ROCM-TP2-QWEN2: STEP10-ROCM-TP2-COMM-ALLREDUCE-ALLGATHER]（续 2：ROCm 专属 `all_gather` 快路径）
        # 明确结论：最后一步 `LogitsProcessor` 拼全词表 Logits（`dim=-1`，把 TP0 的 `[1, 76032]` 和 TP1 的 `[1, 76032]` 拼成 `[1, 152064]`）时，
        # 在 ROCm 上命中下方 `if current_platform.is_rocm():` 走基类 `torch.distributed.all_gather_into_tensor`，省去下方 CUDA 分支额外的 `movedim` 内存重排拷贝！
        # 分支 3（ROCm 专属防退化分支）：ROCm 上直接走基类 C++ `ProcessGroupRCCL::allgather_base` 比下方 Python 侧手动拆拼更快。
        if current_platform.is_rocm():
            return super().all_gather(input_, dim)

        # 分支 4（CUDA 标准 PyNCCL 路径）：
        # 因为底层 `ncclAllGather` 只能把各 Rank 的连续内存块按 Rank 顺序首尾相接平铺到 `output_tensor`（等价于拼在第 0 维），
        # 所以先分配 `(world_size * d0, d1, ...)` 发射 `pynccl_comm.all_gather`，再通过 `.reshape((world_size, d0, d1, ...)).movedim(0, dim).reshape(...)`
        # 将 `world_size` 这一维搬移并融合进目标 `dim` 维（当 `dim == 0` 时全程零拷贝改视图；当 `dim != 0` 时末尾 `reshape` 自动触发一次 D2D 连续化重排）。
        input_size = input_.size()
        output_size = (input_size[0] * self.world_size,) + input_size[1:]
        output_tensor = torch.empty(
            output_size, dtype=input_.dtype, device=input_.device
        )
        pynccl_comm.all_gather(output_tensor, input_.contiguous())
        output_tensor = output_tensor.reshape((self.world_size,) + input_size)
        output_tensor = output_tensor.movedim(0, dim)
        return output_tensor.reshape(
            input_size[:dim]
            + (self.world_size * input_size[dim],)
            + input_size[dim + 1 :]
        )

    def reduce_scatter(self, input_: torch.Tensor, dim: int = -1):
        # [CUDA-COMM-DEEPDIVE: STEP20-RUNTIME-REDUCE-SCATTER-AND-REDUCE-SCATTERV]
        # 明确结论：重写父类 `reduce_scatter`，将沿 `dim` 维切分的输入张量在全组跨卡求和后，每个 Rank 只拿走属于自己的第 `rank_in_group` 份切片！
        world_size = self.world_size
        pynccl_comm = self.pynccl_comm
        assert pynccl_comm is not None
        if dim < 0:
            # Convert negative dim to positive.
            dim += input_.dim()

        # Note: This will produce an incorrect answer if we don't make
        # the input_tensor contiguous. Possible bug in reduce_scatter_tensor?
        # 为什么这里**必须**先 `movedim(0, dim).contiguous()` 把目标切分维度搬到第 0 维并强制物理连续？
        # 因为底层 `ncclReduceScatter(sendbuff, recvbuff, recvcount, ...)` 只接收裸指针 `data_ptr()`，完全不知道 PyTorch 张量的 stride！
        # 硬件默认把 `sendbuff` 按物理地址均分成 `world_size` 段连续大块：第 0 段归约给 Rank 0，第 1 段归约给 Rank 1……
        # 如果 `dim != 0` 时不做物理重排，Rank 0 拿到的就会是前 `1/world_size` 行而非前 `1/world_size` 列，算出来的数值彻底错乱！
        input_tensor = input_.movedim(0, dim).contiguous()

        assert input_tensor.shape[0] % world_size == 0
        chunk_size = input_tensor.shape[0] // world_size
        output_shape = (chunk_size,) + input_tensor.shape[1:]

        # 若开启 `VLLM_USE_NCCL_SYMM_MEM=1`，走下方 `_reduce_scatter_symm_mem` 触发 NVSwitch `multimem.ld_reduce` (LDMC) 硬件内归约；
        # 否则走常规 `pynccl_comm.reduce_scatter` (Ring / PAT 算法)。最后再 `movedim(0, dim).contiguous()` 把第 0 维还原回原 `dim` 位置。
        if should_nccl_symm_mem_ag_rs():
            output = self._reduce_scatter_symm_mem(input_tensor)
        else:
            output = torch.empty(
                output_shape, dtype=input_tensor.dtype, device=input_tensor.device
            )
            pynccl_comm.reduce_scatter(output, input_tensor)

        # Reshape before returning
        return output.movedim(0, dim).contiguous()

    def reduce_scatterv(
        self, input_: torch.Tensor, dim: int = -1, sizes: list[int] | None = None
    ):
        # [CUDA-COMM-DEEPDIVE: STEP20-RUNTIME-REDUCE-SCATTER-AND-REDUCE-SCATTERV]（续：变长 `reduce_scatterv` 四分支调度）
        # 明确结论：父类对此方法直接抛 `NotImplementedError`；`CudaCommunicator` 完整实现了支持各 Rank 分片长度不等（`sizes` 列表，如 `[13, 29, 7, 15]`）的变长归约切分！
        # 典型 Caller：`AgRsAll2AllManager.combine()` 在 DP Attention + MoE 下将专家输出按各 DP Rank 真实 token 数归约发回。
        world_size = self.world_size
        pynccl_comm = self.pynccl_comm
        assert pynccl_comm is not None
        if dim < 0:
            # Convert negative dim to positive.
            dim += input_.dim()

        # 'sizes' is not needed if all inputs in the same group have the same
        # shape
        # 归一化优化：若传入的 `sizes` 所有元素全相等（例如全是 `[64, 64, 64, 64]`），当场把 `sizes` 置为 `None`，
        # 从而自动解锁下方更高效的 AITER 硬件快路径、NVLS 对称显存快路径或单次原生 `ncclReduceScatter`！
        if sizes is not None and all(s == sizes[0] for s in sizes):
            sizes = None

        # Note: This will produce an incorrect answer if we don't make
        # the input_tensor contiguous. Possible bug in reduce_scatter_tensor?
        input_tensor = input_.movedim(0, dim).contiguous()

        if sizes is not None:
            assert len(sizes) == world_size, f"{len(sizes)} == {world_size}"
            assert input_tensor.shape[0] == sum(sizes)
            chunk_size = sizes[self.rank_in_group]
        else:
            assert input_tensor.shape[0] % world_size == 0
            chunk_size = input_tensor.shape[0] // world_size
        output_shape = (chunk_size,) + input_tensor.shape[1:]

        # 分支 1（ROCm DP-Attention AITER 专属快路径）：要求 `sizes is None` 等长、处于 `FULL` CUDA Graph 模式且 `batch_descriptor.uniform == True`。
        if self._can_use_aiter_ag_rs(sizes):
            aiter_comm = self.aiter_ar_comm
            assert aiter_comm is not None
            if aiter_comm.should_custom_rs(input_tensor, dim=0):
                output = torch.empty(
                    output_shape, dtype=input_tensor.dtype, device=input_tensor.device
                )
                aiter_comm.custom_reduce_scatter(input_tensor, output, dim=0)
                return output.movedim(0, dim).contiguous()

        # Symmetric memory is only used when all ranks have uniform sizes.
        # ncclCommWindowRegister is collective: asymmetric pool allocations
        # from variable per-rank sizes cause deadlocks.
        # 分支 2（CUDA NVLS 对称显存快路径，⚠️ 死锁防线解析！）：
        # 为什么这里**严禁**在 `sizes is not None`（各卡输出形状不同）时启用对称显存？
        # 因为 `_get_symm_scratch` 首次遇到新形状会进 `nccl_symm_mem_context` 触发内存池扩容并调 `ncclCommWindowRegister`；
        # 而 `ncclCommWindowRegister` 是**全组集体同步调用（Collective Call）**！若 Rank 0 命中缓存不扩容，而 Rank 1 因 `sizes[1]` 是新尺寸触发扩容调了 `ncclCommWindowRegister`，
        # Rank 1 会在内核/NCCL 侧无限期阻塞等待 Rank 0 一起注册窗口，整个集群当场死锁！因此必须严格锁死 `sizes is None`！
        use_symm_mem = sizes is None and should_nccl_symm_mem_ag_rs()
        if use_symm_mem:
            output = self._reduce_scatter_symm_mem(input_tensor)
        else:
            output = torch.empty(
                output_shape, dtype=input_tensor.dtype, device=input_tensor.device
            )
            use_deterministic_rs = envs.VLLM_BATCH_INVARIANT and world_size > 2
            if use_deterministic_rs:
                # 分支 3（`VLLM_BATCH_INVARIANT` 严格确定性分支）：当 `world_size > 2` 时，Ring ReduceScatter 在不同 batch 切分下累加树顺序可能变化，
                # 故改用两步法：先 `pynccl_comm.reduce(..., root=0)` 固定向 Rank 0 树形归约，再由 Rank 0 `pynccl_comm.scatter` 按 `sizes` 分发给各卡。
                # Reduce to a fixed root (0) for determinism
                reduced = torch.empty_like(input_tensor)
                sizes = sizes if sizes else [chunk_size] * world_size
                pynccl_comm.reduce(reduced, input_tensor, root=0)
                pynccl_comm.scatter(output, reduced, sizes, root=0)
            elif sizes is not None and sizes.count(sizes[0]) != len(sizes):
                # 分支 4a（真正变长路径）：NCCL 原生没有 `ncclReduceScatterv` C 函数，`pynccl_comm.reduce_scatterv` 内部通过
                # `ncclGroupStart()` + 循环 `world_size` 次 `ncclReduce(..., root=i)` + `ncclGroupEnd()` 合并为单次硬件发射！
                pynccl_comm.reduce_scatterv(output, input_tensor, sizes=sizes)
            else:
                # 分支 4b（等长常规路径）：单次原生 `ncclReduceScatter`。
                pynccl_comm.reduce_scatter(output, input_tensor)

        # Reshape before returning
        return output.movedim(0, dim).contiguous()

    def _get_symm_scratch(
        self,
        role: str,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        """Persistent, pre-registered NCCL symmetric-memory scratch buffer.

        Allocating a fresh symm tensor per collective pays the
        ``nccl_symm_mem_context`` snapshot + window-registration scan on every
        call (~0.5 ms/RS+AG pair, dwarfing the NVLS transfer itself). Instead we
        allocate once per ``(role, shape, dtype)``, register once, and reuse.

        Safe for serial (eager) sequence parallelism: each collective's result
        is consumed on the same stream before the next same-role collective
        reuses the buffer. Distinct roles (e.g. ``rs_in`` vs ``ag_out``, both
        full-size) get distinct buffers so a reduce-scatter input copy never
        clobbers a still-live all-gather output.
        """
        # [CUDA-COMM-DEEPDIVE: STEP19-RUNTIME-ALL-GATHER-AND-ALL-GATHERV]（对称显存持久化缓存池算账）
        # 明确结论：直接缓存并返回以 `(role, shape, dtype)` 为键的持久化对称显存张量，把每次 ~500us 的 `snapshot() + ncclCommWindowRegister` 开销降为 0！
        # 为什么这里用 `self.__dict__.setdefault("_symm_scratch_bufs", {})` 而不是在 `__init__` 里写 `self._symm_scratch_bufs = {}`？
        # 因为部分单元测试（如 `tests/distributed/test_comm_ops.py`）会用 `CudaCommunicator.__new__(CudaCommunicator)` 跳过 `__init__` 构造裸对象，
        # 用 `setdefault` 即使跳过 `__init__` 也绝不会抛 `AttributeError`！
        # 为什么要按 `role`（`"rs_in"`, `"rs_out"`, `"ag_out"`）区分键？
        # 因为 `"rs_in"` 和 `"ag_out"` 往往具有完全相同的全量形状 `[N, H]` 和 `dtype`；若不按 `role` 隔离，前一个 `all_gather` 返回给下游算子还没算完的 `ag_out` 视图，
        # 紧接着被下一个 `reduce_scatter` 的 `symm_input.copy_(input_tensor)` 原地覆写，就会引发隐蔽的 GPU 数据竞争静默算错！
        from vllm.distributed.device_communicators.pynccl_allocator import (
            nccl_symm_mem_context,
        )

        pynccl_comm = self.pynccl_comm
        assert pynccl_comm is not None
        cache = self.__dict__.setdefault("_symm_scratch_bufs", {})
        key = (role, tuple(shape), dtype)
        buf = cache.get(key)
        if buf is None:
            with nccl_symm_mem_context(pynccl_comm):
                buf = torch.empty(shape, dtype=dtype, device=device)
            cache[key] = buf
        return buf

    def _reduce_scatter_symm_mem(
        self,
        input_tensor: torch.Tensor,
    ) -> torch.Tensor:
        """ReduceScatter using NCCL symmetric memory (NVLS).

        Only called for uniform-size reduce_scatter (variable sizes are
        guarded out by the caller to avoid asymmetric ncclCommWindowRegister).
        Uses persistent pre-registered scratch (see _get_symm_scratch).
        """
        # [CUDA-COMM-DEEPDIVE: STEP20-RUNTIME-REDUCE-SCATTER-AND-REDUCE-SCATTERV]（NVLS 对称显存 ReduceScatter 硬件不对称要求拆解）
        # 对比 `_all_gather_symm_mem`（只要求输出在对称显存）与本函数 `_reduce_scatter_symm_mem`（要求输入和输出**同时**在对称显存）：
        # 硬件根源在于 NVSwitch NVLS 算法使用的 PTX 指令不同：
        #   - NVLS AllGather：各卡 GPU SM 从本地普通显存读 `input_`，执行 `multimem.st` 往对称多播地址 `symm_output` 广播写（因此 `input_` 无需注册多播窗口）；
        #   - NVLS ReduceScatter：各卡负责自己那 `1/world_size` 分片的 GPU SM 执行 `multimem.ld_reduce` (LDMC) 指令，由 NVSwitch 硬件直接从全组所有卡的
        #     **输入缓冲区**拉取数据在交换机芯片内完成浮点加法归约！因此 `symm_input` 必须同样位于已注册了多播窗口的对称显存中（若不是则先 `copy_` 到 `"rs_in"`）！
        from vllm.distributed.device_communicators.pynccl_allocator import (
            is_symmetric_memory_tensor,
        )

        pynccl_comm = self.pynccl_comm
        assert pynccl_comm is not None

        chunk = input_tensor.shape[0] // self.world_size
        output_shape = (chunk,) + tuple(input_tensor.shape[1:])

        symm_output = self._get_symm_scratch(
            "rs_out", output_shape, input_tensor.dtype, input_tensor.device
        )
        # NVLS reduce-scatter (LDMC) requires the input in symmetric memory.
        if is_symmetric_memory_tensor(input_tensor):
            symm_input = input_tensor
        else:
            symm_input = self._get_symm_scratch(
                "rs_in",
                tuple(input_tensor.shape),
                input_tensor.dtype,
                input_tensor.device,
            )
            symm_input.copy_(input_tensor)

        pynccl_comm.reduce_scatter(symm_output, symm_input)
        return symm_output

    def send(self, tensor: torch.Tensor, dst: int | None = None) -> None:
        """Sends a tensor to the destination rank in a blocking way"""
        """NOTE: `dst` is the local rank of the destination rank."""
        # [CUDA-COMM-DEEPDIVE: STEP21-RUNTIME-P2P-SEND-RECV-BROADCAST-BATCH]
        # ⚠️ 【真实代码 vs 原有注释出入当场挑明！】
        # 上方 docstring 写着 "in a blocking way"（以阻塞方式发送），**但从 CPU Python 线程视角它绝不是同步阻塞（不会调 `cudaStreamSynchronize`）**！
        # 真实底层动作：在正常开启 `pynccl_comm` 时，`pynccl_comm.send(tensor, dst)` 调用 `ncclSend(..., stream)` 把 P2P 发送 Kernel
        # 异步压入当前 CUDA Stream 的硬件命令队列（Command Ring Buffer）并写 GPU Doorbell 寄存器后**立即返回 CPU**，让 Python 主线程继续往下跑！
        # 所谓“blocking”仅指在同一个 CUDA Stream 上排在它后面的 GPU 算子必须等这次发送读取完 `tensor` 后才能执行（Stream 内保序）。
        # 默认目标计算：若未指定 `dst`，默认发给环上下游邻居 `(rank_in_group + 1) % world_size`（典型如 PP 流水线并行 Stage k -> Stage k+1）。
        if dst is None:
            dst = (self.rank_in_group + 1) % self.world_size

        # ⚠️ 注意快慢两路的 `dst` 坐标系转换陷阱（呼应 `STEP05`）：
        #   - 快路径 `pynccl_comm.send(tensor, dst)`：传的是**组内局部序号** `dst`（0 .. world_size-1）；
        #   - 兜底慢路径 `torch.distributed.send(..., self.ranks[dst], self.device_group)`：C10d 强制要求传**全局 WORLD 序号** `self.ranks[dst]`！
        pynccl_comm = self.pynccl_comm
        if pynccl_comm is not None and not pynccl_comm.disabled:
            pynccl_comm.send(tensor, dst)
        else:
            torch.distributed.send(tensor, self.ranks[dst], self.device_group)

    def recv(
        self, size: torch.Size, dtype: torch.dtype, src: int | None = None
    ) -> torch.Tensor:
        """Receives a tensor from the source rank."""
        """NOTE: `src` is the local rank of the source rank."""
        # 默认源节点：若未指定 `src`，默认从环上游邻居 `(rank_in_group - 1) % world_size` 接收（PP 流水线并行接收上一 Stage 传来的 `hidden_states`）。
        if src is None:
            src = (self.rank_in_group - 1) % self.world_size

        # 由本接收方直接在 `self.device` 的 PyTorch Caching Allocator 中分配 `torch.empty` 显存，随后把裸指针交给 `ncclRecv` 异步填入数据。
        tensor = torch.empty(size, dtype=dtype, device=self.device)
        pynccl_comm = self.pynccl_comm
        if pynccl_comm is not None and not pynccl_comm.disabled:
            pynccl_comm.recv(tensor, src)
        else:
            torch.distributed.recv(tensor, self.ranks[src], self.device_group)
        return tensor

    def broadcast(self, tensor: torch.Tensor, src: int = 0) -> torch.Tensor:
        """Broadcast a tensor from source rank to all ranks."""
        # 典型 Caller：`StatelessGroupCoordinator.broadcast` / `broadcast_tensor_dict` 在弹性扩缩容或权重同步时将 `src`（组内局部序号）的 GPU 张量广播给全组。
        if self.world_size == 1:
            return tensor

        # 注意与 `send`/`recv` 的兜底差异：这里若 `pynccl_comm` 被禁用，**不会**回退到 `torch.distributed.broadcast`，而是直接抛 `ValueError`！
        # 因为 `StatelessGroupCoordinator` 无状态组不依赖全局 PyTorch WORLD 组，强制要求 `PyNcclCommunicator` 存活。
        pynccl_comm = self.pynccl_comm
        if pynccl_comm is not None and not pynccl_comm.disabled:
            pynccl_comm.broadcast(tensor, src)
            return tensor
        else:
            raise ValueError("No PyNCCL communicator found")

    def destroy(self):
        # [CUDA-COMM-DEEPDIVE: STEP23-LIFECYCLE-SUSPEND-RESUME-CHECKPOINT-DESTROY]
        # 明确结论：在引擎关闭或 Elastic EP 重建组时由 `GroupCoordinator.destroy()` 调用，且**必须赶在销毁 `device_group`/`cpu_group` 之前执行**！
        # 逐个盘点各子通信器的析构方式与底层副作用：
        #   1) `pynccl_comm.destroy()`：启动后台 `daemon` 线程执行非集体 `ncclCommAbort(comm)`（最多等 5 秒），防止主线程还未释放捕获了该 `comm` 的 CUDA Graph 导致死锁（见 `STEP23` `pynccl.py`）；
        #   2) `self.ca_comm = None`：注意这里没有显式调 `self.ca_comm.close()`，而是靠置 `None` 扣减 Python 引用计数触发 `CustomAllreduce.__del__ -> close()`，
        #      进而调 C++ `ops.dispose(_ptr)` 关闭全部 `cudaIpcCloseMemHandle` 并 `cudaFree` 本地 IPC 缓冲区；
        #   3) `aiter_ar_comm.close()` / `fi_ar_comm.destroy()` / `fi_pcie_ipc_ar_comm.destroy()` / `all2all_manager.destroy()`：
        #      显式释放各自的 IPC / MNNVL Fabric / DeepEP IBGDA RDMA Queue Pair 与对称显存窗口（其中 `fi_pcie_ipc` 析构内部可能还需借用存活的 `group` 同步）；
        #   4) 补充细节：`self.qr_comm`、`self.symm_mem_comm` 与 `self._symm_scratch_bufs` 未在此处显式置 `None`，它们随外层 `CudaCommunicator` 对象被 GC 回收时一并释放。
        if self.pynccl_comm is not None:
            self.pynccl_comm.destroy()
            self.pynccl_comm = None
        if self.ca_comm is not None:
            self.ca_comm = None
        if self.aiter_ar_comm is not None:
            self.aiter_ar_comm.close()
            self.aiter_ar_comm = None
        if self.fi_ar_comm is not None:
            self.fi_ar_comm.destroy()
            self.fi_ar_comm = None
        if self.fi_pcie_ipc_ar_comm is not None:
            self.fi_pcie_ipc_ar_comm.destroy()
            self.fi_pcie_ipc_ar_comm = None
        if self.all2all_manager is not None:
            self.all2all_manager.destroy()
            self.all2all_manager = None  # type: ignore[assignment]

    def _can_use_aiter_ag_rs(self, sizes: list[int] | None) -> bool:
        """Whether the AITER custom AG/RS fast path may run for this collective.

        Requires:
        - uniform batches
        - FULL CUDAgraphs
        """
        # ROCm DP-Attention 下 AITER 自定义 AG/RS 的四重动态运行期门禁：
        # 1) 构造期已判定 `"dp" in unique_name` 且成功初始化了 `aiter_ar_comm` (`self.use_aiter_ag_rs == True`)；
        # 2) 各 DP Rank 本步 token 数必须完全相等（`sizes is None`，已在 `all_gatherv`/`reduce_scatterv` 头部将等长列表归一化为 `None`）；
        # 3) 当前必须处于 `ForwardContext` 上下文中，且当前步正在录制或重放 `CUDAGraphMode.FULL` 完整图；
        # 4) `batch_descriptor.uniform == True`（纯均匀 Decode 批次，排除混杂不等长 Prefill 的批次）。
        if (
            not self.use_aiter_ag_rs
            or self.aiter_ar_comm is None
            or self.aiter_ar_comm.disabled
        ):
            return False
        if sizes is not None:
            return False

        from vllm.config.compilation import CUDAGraphMode
        from vllm.forward_context import get_forward_context

        try:
            ctx = get_forward_context()
        except AssertionError:
            return False
        if ctx.cudagraph_runtime_mode != CUDAGraphMode.FULL:
            return False
        bd = ctx.batch_descriptor
        return bd is not None and bd.uniform

    def suspend(self) -> None:
        # [CUDA-COMM-DEEPDIVE: STEP23-LIFECYCLE-SUSPEND-RESUME-CHECKPOINT-DESTROY]（Sleep Mode 休眠与唤醒）
        # 明确结论：由 `GPUWorker.sleep() -> suspend_device_comms()` 调用，需 NCCL >= 2.29.7 导出 `ncclCommSuspend` 符号才能生效（否则打印一次 warning 跳过）。
        # 生效时集体释放 NCCL 内部每个 Ring/Tree Channel 的协议 FIFO 显存池，但完整保留 `ncclComm_t` 的网络拓扑连接，唤醒时毫秒级恢复，无需重跑 `ncclCommInitRank`。
        if self.pynccl_comm is not None:
            self.pynccl_comm.suspend()

    def resume(self) -> None:
        if self.pynccl_comm is not None:
            self.pynccl_comm.resume()

    def checkpoint_prepare(self) -> None:
        # [CUDA-COMM-DEEPDIVE: STEP23-LIFECYCLE-SUSPEND-RESUME-CHECKPOINT-DESTROY]（进程级快照 CRIU / cuda-checkpoint 准备与恢复）
        # 明确结论：在对 GPU 进程做快照转储前，跨卡映射的 MNNVL Fabric 句柄与 CUDA IPC 外部物理页映射无法被驱动直接冻结进本地镜像，
        # 因此必须先调用 `checkpoint_prepare` 解除跨进程显存绑定，待进程恢复后再调下方 `checkpoint_restore` 通过 `cpu_group` 重新握手映射（当前仅支持 FlashInfer AR 与 One-sided All2All）。
        # Only FlashInfer all-reduce and FlashInfer all2all are supported for now.
        from .flashinfer_all_reduce import checkpoint_prepare_fi_ar_workspaces

        checkpoint_prepare_fi_ar_workspaces(self.cpu_group)
        if self.all2all_manager is not None:
            self.all2all_manager.checkpoint_prepare()

    def checkpoint_restore(self) -> None:
        # Only FlashInfer all-reduce and FlashInfer all2all are supported for now.
        from .flashinfer_all_reduce import checkpoint_restore_fi_ar_workspaces

        checkpoint_restore_fi_ar_workspaces(self.cpu_group)
        if self.all2all_manager is not None:
            self.all2all_manager.checkpoint_restore()

    def all_gatherv(
        self,
        input_: torch.Tensor | list[torch.Tensor],
        dim: int = 0,
        sizes: list[int] | None = None,
    ):
        # [CUDA-COMM-DEEPDIVE: STEP19-RUNTIME-ALL-GATHER-AND-ALL-GATHERV]（续：支持变长分片与多张量组批的 `all_gatherv`）
        # 明确结论：父类对此接口直接抛 `NotImplementedError`；`CudaCommunicator` 不仅支持各 Rank 第 0 维长度不等（`sizes`），
        # 还支持一次性传入 `list[torch.Tensor]`（典型如 `AgRsAll2AllManager.dispatch` 同时传入 `[hidden_states, topk_weights, topk_ids]`），
        # 用一对 `ncclGroupStart() / ncclGroupEnd()` 将多个张量的通信合并成**单次 GPU Kernel 发射**，大幅砍掉多次 Launch 与跨卡握手延迟！
        if dim != 0:
            raise NotImplementedError("only dim 0 all-gatherv is supported")
        world_size = self.world_size

        # 'sizes' is not needed if all inputs in the same group have the same
        # shape
        # 若所有 Rank 的长度相等，将 `sizes` 置 `None`，使下方得以命中 AITER 或 NVLS 对称显存快路径。
        if sizes is not None and all(s == sizes[0] for s in sizes):
            sizes = None

        # 快路径 1：ROCm DP-Attention 下等长 + FULL CUDA Graph 命中 AITER 自定义 IPC AllGather。
        if self._can_use_aiter_ag_rs(sizes):
            aiter_comm = self.aiter_ar_comm
            assert aiter_comm is not None
            if isinstance(input_, torch.Tensor):
                if aiter_comm.should_custom_ag(input_):
                    out = aiter_comm.custom_all_gather(input_, dim=0)
                    if out is not None:
                        return out
            elif all(aiter_comm.should_custom_ag(inp) for inp in input_):
                outs = [aiter_comm.custom_all_gather(inp, dim=0) for inp in input_]
                if all(o is not None for o in outs):
                    return outs

        pynccl_comm = self.pynccl_comm
        assert pynccl_comm is not None and not pynccl_comm.disabled

        # Symmetric memory is only used when all ranks have uniform sizes.
        # ncclCommWindowRegister is collective: asymmetric pool allocations
        # from variable per-rank sizes cause deadlocks.
        # 快路径 2：CUDA 等长（`sizes is None`）且开启 `VLLM_USE_NCCL_SYMM_MEM=1` 时走 NVLS 对称显存（单张量复用持久化 scratch，列表走 `group_start/end` 批量发射）。
        if sizes is None and should_nccl_symm_mem_ag_rs():
            if isinstance(input_, torch.Tensor):
                return self._all_gather_symm_mem(input_)
            return self._all_gather_batched_symm_mem(input_)

        # 通用路径：定义单张量收集闭包 `_all_gather_single`：
        #   - 当 `sizes is None`（等长）时：直接发 1 条 `ncclAllGather`；
        #   - 当 `sizes is not None`（变长，例如 DP0 有 10 个 token，DP1 有 25 个 token，总输出 35 行）时：
        #     因为 NCCL 原生没有 `ncclAllGatherv` 接口，`pynccl_comm.all_gatherv` 巧妙地将 `output_tensor` 切分为 `[0:10]` 和 `[10:35]` 两段视图，
        #     在 `ncclGroupStart() / ncclGroupEnd()` 内部循环发射 `world_size` 条 `ncclBroadcast(root=0..world_size-1)` 并融合进同一个 NCCL Kernel 执行！
        def _all_gather_single(input_: torch.Tensor, sizes: list[int] | None = None):
            input_size = input_.size()
            if sizes is not None:
                assert len(sizes) == world_size
                assert input_.shape[dim] == sizes[self.rank_in_group], (
                    f"{input_.shape[dim]} != {sizes[self.rank_in_group]}"
                )
                output_size = (sum(sizes),) + input_size[1:]
            else:
                output_size = (input_size[0] * world_size,) + input_size[1:]
            # Allocate output tensor.
            output_tensor = torch.empty(
                output_size, dtype=input_.dtype, device=input_.device
            )
            if sizes is not None:
                pynccl_comm.all_gatherv(output_tensor, input_, sizes=sizes)
            else:
                pynccl_comm.all_gather(output_tensor, input_)
            return output_tensor

        if isinstance(input_, torch.Tensor):
            return _all_gather_single(input_, sizes)

        # 当传入 `list[torch.Tensor]` 时：外层再套一层 `group_start() / group_end()`（NCCL Group 支持引用计数嵌套！只有最外层 `group_end` 才真正聚合下发硬件 Kernel！）。
        output_list = []
        pynccl_comm.group_start()
        for inp in input_:
            output_list.append(_all_gather_single(inp, sizes=sizes))
        pynccl_comm.group_end()

        return output_list

    def _all_gather_symm_mem(self, input_: torch.Tensor) -> torch.Tensor:
        """AllGather a single tensor using NCCL symmetric memory (NVLS).

        Only the output needs to be in symmetric memory; NCCL does not
        require the AG input to be symmetrically allocated.
        """
        # NVLS 单张量 AllGather：只需 `symm_output` 位于对称显存多播窗口中，省去了把 `input_` 拷入对称显存的一次 D2D 拷贝！
        pynccl_comm = self.pynccl_comm
        assert pynccl_comm is not None

        out_size = (input_.size(0) * self.world_size,) + tuple(input_.size()[1:])
        # Persistent pre-registered scratch avoids the per-call symm-mem context
        # snapshot/registration overhead (see _get_symm_scratch).
        symm_output = self._get_symm_scratch(
            "ag_out", out_size, input_.dtype, input_.device
        )
        pynccl_comm.all_gather(symm_output, input_)
        return symm_output

    def _all_gather_batched_symm_mem(
        self, inputs: list[torch.Tensor]
    ) -> list[torch.Tensor]:
        """AllGather a list of tensors using NCCL symmetric memory (NVLS).

        Uses group_start/group_end to batch the collectives.
        Only the output needs to be in symmetric memory (see
        _all_gather_symm_mem).
        """
        # 批量对称显存 AllGather：注意这里没有调单个 `"ag_out"` scratch（因为 `inputs` 列表中可能有多个同形状张量，复用同一个 `"ag_out"` 会互相踩踏覆盖！），
        # 而是把整个 `for inp in inputs` 循环包在一个 `with nccl_symm_mem_context(pynccl_comm):` 内一次性分配所有输出张量，退出 `with` 时仅做 1 次内存池快照扫描，
        # 随后用 `group_start() / group_end()` 将全部 NVLS AllGather 聚合发射。
        from vllm.distributed.device_communicators.pynccl_allocator import (
            nccl_symm_mem_context,
        )

        pynccl_comm = self.pynccl_comm
        assert pynccl_comm is not None
        world_size = self.world_size

        symm_outputs = []
        with nccl_symm_mem_context(pynccl_comm):
            for inp in inputs:
                out_size = (inp.size(0) * world_size,) + inp.size()[1:]
                symm_outputs.append(
                    torch.empty(out_size, dtype=inp.dtype, device=inp.device)
                )

        pynccl_comm.group_start()
        for symm_out, inp in zip(symm_outputs, inputs):
            pynccl_comm.all_gather(symm_out, inp)
        pynccl_comm.group_end()

        return symm_outputs

    def dispatch_router_logits(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        is_sequence_parallel: bool = False,
        extra_tensors: list[torch.Tensor] | None = None,
    ) -> (
        tuple[torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]
    ):
        """
        Dispatch the hidden states and router logits to the appropriate device.
        This is a no-op in the base class.
        """

        # [CUDA-COMM-DEEPDIVE: STEP22-RUNTIME-MOE-EP-DISPATCH-AND-COMBINE]
        # ⚠️ 【真实代码行为挑明】：上方 docstring 的 "This is a no-op in the base class" 是从基类复制过来的提示，
        # 在 `CudaCommunicator` 这里这三个方法（`dispatch_router_logits`、`dispatch`、`combine`）**绝不是 no-op**！
        # 一旦在非 `"ep:X"` 组或 `use_all2all=False` 的实例上调用它们，下方 `assert self.all2all_manager is not None` 会立即抛异常熔断！
        # 调用链：MoE 层（如 `FusedMoE`） -> `get_ep_group().dispatch(...)` -> `CudaCommunicator.dispatch(...)` -> `self.all2all_manager.dispatch(...)`。
        assert self.all2all_manager is not None
        return self.all2all_manager.dispatch_router_logits(
            hidden_states,
            router_logits,
            is_sequence_parallel,
            extra_tensors,
        )

    def dispatch(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        is_sequence_parallel: bool = False,
        extra_tensors: list[torch.Tensor] | None = None,
    ) -> (
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[torch.Tensor]]
    ):
        """
        Dispatch the hidden states and topk weights/ids to the appropriate device.
        This is a no-op in the base class.
        """
        assert self.all2all_manager is not None
        return self.all2all_manager.dispatch(
            hidden_states,
            topk_weights,
            topk_ids,
            is_sequence_parallel,
            extra_tensors=extra_tensors,
        )

    def combine(
        self, hidden_states: torch.Tensor, is_sequence_parallel: bool = False
    ) -> torch.Tensor:
        """
        Combine the hidden states and router logits from the appropriate device.
        This is a no-op in the base class.
        """
        assert self.all2all_manager is not None
        return self.all2all_manager.combine(
            hidden_states,
            is_sequence_parallel,
        )

    def batch_isend_irecv(self, p2p_ops: list):
        # [CUDA-COMM-DEEPDIVE: STEP21-RUNTIME-P2P-SEND-RECV-BROADCAST-BATCH]（续：防死锁批量双向 P2P 收发）
        # 明确结论：父类对此方法直接抛 `NotImplementedError`；`CudaCommunicator` 委托 `pynccl_comm.batch_isend_irecv(p2p_ops)` 实现。
        # 典型 Caller：`elastic_execute.py -> batch_transfer_weights`（在线扩缩容迁移非专家模型权重）与 `eplb_communicator.py`（MoE 动态专家负载均衡热迁移专家权重）。
        # 为什么一收一发或全互联交换权重**必须**走 `batch_isend_irecv` 而不能循环单调 `send`/`recv`？
        # 因为如果 Rank 0 先调 `ncclSend(to=1)` 再调 `ncclRecv(from=1)`，同时 Rank 1 也先调 `ncclSend(to=0)` 再调 `ncclRecv(from=0)`，
        # 当大权重超过 NCCL 协议缓冲区阈值时，两个 `ncclSend` 的 GPU Kernel 都会死等对端 `ncclRecv` 就绪，而 `ncclRecv` 被排在 Stream 后面永远上不了 SM，瞬间形成硬件环路死锁！
        # `pynccl_comm.batch_isend_irecv` 用 `ncclGroupStart() / ncclGroupEnd()` 将所有 `isend` 与 `irecv` 融合成**单次复合 Kernel** 并发推进，彻底根除 P2P 环路死锁！
        pynccl_comm = self.pynccl_comm
        if pynccl_comm is not None and not pynccl_comm.disabled:
            pynccl_comm.batch_isend_irecv(p2p_ops)
        else:
            raise ValueError("No PyNCCL communicator found")
