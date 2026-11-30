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


# NVIDIA CUDA 与 AMD ROCm 双平台共用的核心 GPU 数据面通信总调度器。
# 注意：在 ROCm 平台上 RocmPlatform.get_device_communicator_cls() 同样返回本类，底层通过 ctypes 加载 librccl.so 导出与 NCCL 兼容的符号。
# 上游调用方：当并行组 world_size > 1 且 use_device_communicator=True 时，由 GroupCoordinator.__init__ 或 StatelessGroupCoordinator.__init__
# 一对一创建并挂在 coordinator.device_communicator 上。
# 核心设计职责：
#   1. 维护 1 个全尺寸通用通信底盘（PyNcclCommunicator）+ 最多 6 个针对特定拓扑与尺寸区间的低延迟加速插件（CustomAllreduce、
#      SymmMemCommunicator、FlashInferAllReduce、FlashInferPcieIpcAllReduce、AiterCustomAllreduce、QuickAllReduce）；
#   2. 在 all_reduce / all_gather / all_gatherv / reduce_scatter / reduce_scatterv 运行时按张量形状、精度、对齐度动态瀑布分流，
#      并在任何插件不可用或尺寸超限时无缝回退至 PyNCCL / torch.distributed；
#   3. 对 "ep:*" 专家并行组托管 All2AllManagerBase 的 8 种具体通信管理器之一，并统一协调休眠唤醒（suspend/resume）、快照与销毁生命周期。
class CudaCommunicator(DeviceCommunicatorBase):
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
        # 初始化 GPU 通信总调度器：核定组类型专属开关，按依赖顺序初始化通用 NCCL 底盘、各类低延迟 AllReduce 插件及 MoE All2All 管理器。
        # 参数中 cpu_group 用于控制面交换 NCCL UniqueId 与 CUDA IPC 句柄（无状态组下改走 tcp_store_group），device_group 为 PyTorch 原生 NCCL 组兜底。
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
        # 第一道组名门禁：只有组名前缀精确等于 "tp"（例如 "tp:0"）时，才允许开启各类自定义 AllReduce 加速后端。
        # 这里使用 split(":")[0] != "tp" 而非 "tp" in unique_name，是为了：
        #   1. 排除 "etp:0"（Engram Tensor Parallel）：etp 虽然包含子串 "tp"，但会与主 tp 组并存，若同时开启会争抢模块级全局单例工作区（如 _fi_ar_workspace）；
        #   2. 排除 "pp:0"、"dp:0"、"ep:0"、"pcp:0" 等非张量并行组，避免为根本不跑 TP AllReduce 的组白白分配数十 MB 的静态 CUDA IPC 缓冲区。
        if unique_name.split(":")[0] != "tp":
            # custom allreduce or torch symm mem can be used only by tp
            use_custom_allreduce = False
            use_torch_symm_mem = False
            use_flashinfer_allreduce = False
            use_flashinfer_pcie_ipc_allreduce = False
            use_aiter_allreduce = False
        else:
            # 进入标准 "tp" 组后，根据全局配置与环境变量逐一判定 5 个可选 AllReduce 插件开关。
            from vllm.distributed.parallel_state import _ENABLE_CUSTOM_ALL_REDUCE

            # 默认在 CUDA 与 ROCm MI300/MI350 上为 True（可通过启动参数 --disable-custom-all-reduce 显式关闭）。
            use_custom_allreduce = _ENABLE_CUSTOM_ALL_REDUCE
            # PyTorch 原生对称显存开关（由环境变量 VLLM_ALLREDUCE_USE_SYMM_MEM 控制）。
            use_torch_symm_mem = envs.VLLM_ALLREDUCE_USE_SYMM_MEM
            # FlashInfer all-reduce does not provide a fixed reduction order.
            # FlashInfer 多播/原子归约的跨卡累加先后顺序取决于各 GPU Warp 实际到达时机，而浮点数加法不满足结合律；
            # 因此一旦用户开启了严格批次无关逐位确定性模式（VLLM_BATCH_INVARIANT=1），必须禁用 FlashInfer 两种归约后端。
            use_flashinfer_allreduce = (
                envs.VLLM_ALLREDUCE_USE_FLASHINFER and not envs.VLLM_BATCH_INVARIANT
            )
            use_flashinfer_pcie_ipc_allreduce = (
                envs.VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC
                and not envs.VLLM_BATCH_INVARIANT
            )
            # ROCm 平台专属的 AITER 自定义 AllReduce，要求同时允许自定义归约且开启了 AITER AR 环境变量。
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

        self.pynccl_comm: PyNcclCommunicator | None = None
        # 步骤 1：只要组内设备数 > 1，首先建立全组通用的 PyNcclCommunicator 底盘（CUDA 加载 libnccl.so.2，ROCm 加载 librccl.so）。
        # 普通有状态组通过 Gloo self.cpu_group 广播 128B ncclUniqueId；弹性 EP 等无状态组通过 tcp_store_group 广播。
        if self.world_size > 1:
            self.pynccl_comm = PyNcclCommunicator(
                group=self.cpu_group if tcp_store_group is None else tcp_store_group,
                device=self.device,
            )
            # 若开启了 NCCL 对称显存（VLLM_USE_NCCL_SYMM_MEM=1），向 PyTorch 注册一次支持编译捕图的自定义算子 all_reduce_symmetric_with_copy。
            if is_symmetric_memory_enabled():
                register_nccl_symmetric_ops(self.pynccl_comm)

        self.ca_comm: CustomAllreduce | None = None
        self.qr_comm: QuickAllReduce | None = None
        self.symm_mem_comm: SymmMemCommunicator | None = None
        self.fi_ar_comm: FlashInferAllReduce | None = None
        self.fi_pcie_ipc_ar_comm: FlashInferPcieIpcAllReduce | None = None
        self.aiter_ar_comm: AiterCustomAllreduce | None = None
        self.use_aiter_ag_rs: bool = False

        # 步骤 2：先于 CustomAllreduce 初始化 PyTorch 对称显存通信器 SymmMemCommunicator。
        # 顺序依赖原因：若本机支持 NVSwitch 多播使得 symm_mem_comm 成功启用（disabled == False），下方步骤 6 构造 CustomAllreduce 时
        # 会据此调低其 max_size 上限（例如在 SM90 8 卡上从 8MB 收窄至 256KB），将中大张量让给带宽更高的 NVSwitch 硬件多播归约。
        if use_torch_symm_mem and current_platform.is_cuda():
            self.symm_mem_comm = SymmMemCommunicator(
                group=self.cpu_group,
                device=self.device,
            )

        # 步骤 3：初始化 FlashInfer MNNVL / TRT-LLM AllReduce 包装器（此处仅校验静态能力与预算，底层共享显存延迟到首次匹配形状时分配）。
        if self.use_flashinfer_allreduce and self.world_size > 1:
            self.fi_ar_comm = FlashInferAllReduce(
                group=self.cpu_group,
                device=self.device,
            )

        # 步骤 4：初始化面向单机纯 PCIe 拓扑的 FlashInfer PCIe IPC AllReduce 包装器。
        # 它同时接收 NCCL 数据面组 self.device_group（用于底层句柄构造）与 Gloo 控制面组 self.cpu_group（用于离线 autotune 协商），
        # 真正的 workspace 分配与调优推迟到 GPUWorker 捕图前调用 warmup_flashinfer_pcie_ipc_allreduce 时完成。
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

        # 步骤 5：ROCm 平台若启用了 AITER 自定义 AllReduce，构造 AiterCustomAllreduce 实例。
        if self.use_aiter_allreduce and self.world_size > 1:
            self.aiter_ar_comm = AiterCustomAllreduce(
                group=self.cpu_group,
                device=self.device,
            )

        # 步骤 6：初始化 vLLM 内置的 CustomAllreduce（单机 CUDA/HIP IPC P2P 直读 + 跨机 Blackwell MNNVL Lamport 多播）。
        # 注意互斥条件 self.aiter_ar_comm is None：在 ROCm 上若已启用 AITER，则跳过内置 CustomAllreduce 以免重复分配双份 IPC 显存池。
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
        # 步骤 7：ROCm DP-Attention 专用特例。前面第一道组名门禁拦住了非 "tp" 组的 AllReduce 插件，
        # 但对于名字含 "dp"（如 "dp:0"）且卡数为 2/4/8 的 ROCm 组，单独实例化 AiterCustomAllreduce 并置 use_aiter_ag_rs=True，
        # 专门用于在 FULL CUDA Graph 均匀批次下加速 all_gatherv 与 reduce_scatterv（注意 self.use_aiter_allreduce 仍为 False，不影响 all_reduce）。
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

        # 步骤 8：ROCm MI300/MI350 系列专属补充插件 QuickAllReduce（在线低比特量化压缩归约）。
        # 它与 ca_comm 或 aiter_ar_comm 互补共存：小张量走无损 IPC 直读，达到 MB 级阈值的大张量走 QuickReduce 压缩跨 XGMI 流量。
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

        # 步骤 9：若当前实例属于专家并行组（"ep:*"）且开启了 MoE All2All，按配置名称从 8 种后端实现中实例化对应的管理器。
        # 其中 AgRsAll2AllManager 直接实现张量收发方法，其余 7 种后端主要托管底层 NVSHMEM / IBGDA / MNNVL / GIN 通信缓冲区句柄。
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
        # 汇总并打印一次当前通信组所有静态处于启用状态的 AllReduce 候选后端列表，供启动日志排查使用。
        # 注意源码原有注释与真实代码的细微出入：此处日志列表把 FLASHINFER_PCIE_IPC 和 FLASHINFER 排在 NCCL_SYMM_MEM 之前，
        # 但在下方真实的 all_reduce() 分支顺序中，NCCL_SYMM_MEM 分支写在最前面（仅用 not use_fi_ar 避让了 FLASHINFER，并未避让 FLASHINFER_PCIE_IPC），
        # 紧接着依次是 QUICK_REDUCE -> FLASHINFER_PCIE_IPC -> FLASHINFER -> AITER_CUSTOM -> CUSTOM -> SYMM_MEM -> PYNCCL。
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
        # 复刻 should_nccl_symm_mem_allreduce 的静态组大小准入条件：要求 world_size >= 4，且为 4、8 或 >8（5/6/7 卡不会命中该后端）。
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
        # 执行非原地（out-of-place）跨卡求和归约：不修改调用方传入的 input_，始终分配并返回全新的归约结果张量。
        # 上游调用链：RowParallelLinear / VocabParallelEmbedding -> tensor_model_parallel_all_reduce ->
        # GroupCoordinator.all_reduce -> torch.ops.vllm.all_reduce -> GroupCoordinator._all_reduce_out_place -> 本方法。
        # 内部按硬件拓扑与输入张量大小逐关瀑布过滤，首个满足准入条件的后端向当前 CUDA Stream 异步发射核函数并立即返回。

        # 预判定 FlashInfer MNNVL / TRT-LLM AllReduce 是否可接管当前张量（要求 2D 连续 CUDA 张量、FP16/BF16/FP32 且满足 3-slot 缓冲区容量）；
        # 提前算出 use_fi_ar 的目的是在紧接着的第 1 关屏蔽 NCCL_SYMM_MEM，确保用户显式开启 FlashInfer AR 时优先走第 4 关。
        fi_ar_comm = self.fi_ar_comm
        use_fi_ar = (
            fi_ar_comm is not None
            and not fi_ar_comm.disabled
            and fi_ar_comm.should_use_fi_ar(input_)
        )

        # since currently we perform copy input -> symm_input -> out-of-place AR
        # return symm_output, we don't need to check if input is symmetric
        # 第 1 关：NCCL 对称显存归约（VLLM_USE_NCCL_SYMM_MEM=1，world_size >= 4）。
        # 以 8 卡 H100 为例，<=16KiB 极小张量与 >=128KiB 大张量命中本分支（调用自定义算子拷入已注册 NVLS 窗口的对称显存做硬件多播归约），
        # 而中间 (16KiB, 128KiB) 区间的张量由 should_nccl_symm_mem_allreduce 返回 False 主动放行给下方零拷贝的 CustomAllreduce。
        if (
            self.pynccl_comm is not None
            and not use_fi_ar
            and should_nccl_symm_mem_allreduce(self.pynccl_comm.world_size, input_)
        ):
            out = torch.ops.vllm.all_reduce_symmetric_with_copy(input_)
            if out is not None:
                return out
        # 第 2 关：ROCm MI300/MI350 低比特量化归约（QuickAllReduce）。
        # 仅在单机 2/4/8 卡 FP16/BF16、16 字节对齐且字节数达到最小量化收益阈值（通常 >=1MB）时命中，在线压缩为 INT8/6/4/3 跨 XGMI 归约。
        qr_comm = self.qr_comm
        if (
            qr_comm is not None
            and not qr_comm.disabled
            and qr_comm.should_quick_allreduce(input_)
        ):
            out = qr_comm.quick_all_reduce(input_)
            assert out is not None
            return out
        # 第 3 关：FlashInfer 单机纯 PCIe IPC 归约（要求已完成捕图前 setup 调优，且二维输入宽度等于模型 hidden_dim）。
        fi_pcie_ipc_ar_comm = self.fi_pcie_ipc_ar_comm
        if fi_pcie_ipc_ar_comm is not None and fi_pcie_ipc_ar_comm.should_use(input_):
            return fi_pcie_ipc_ar_comm.all_reduce(input_)
        # 第 4 关：FlashInfer MNNVL / TRT-LLM 归约（启用 CUDA 12 PDL 依赖预启动以掩盖下游算子发射延迟）。
        if use_fi_ar:
            assert fi_ar_comm is not None
            out = fi_ar_comm.all_reduce(input_)
            assert out is not None
            return out
        # 第 5 关：ROCm AITER 自定义 IPC 归约（在 ROCm 上与下一关 ca_comm 构造期互斥）。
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
        # 第 6 关：vLLM 内置 CustomAllreduce（单机 2 卡 PCIe 或 2/4/6/8 卡 NVLink/XGMI 全互联，16B 对齐且小于 max_size）。
        # CUDA Graph 重放期通过预交换的 IPC 指针零拷贝直读对端显存；Eager 期先异步拷入静态 IPC 缓冲再启动 1-stage 或 2-stage 核函数。
        ca_comm = self.ca_comm
        if (
            ca_comm is not None
            and not ca_comm.disabled
            and ca_comm.should_custom_ar(input_)
        ):
            out = ca_comm.custom_all_reduce(input_)
            assert out is not None
            return out
        # 第 7 关：PyTorch 原生对称显存归约（VLLM_ALLREDUCE_USE_SYMM_MEM=1，仅限 BF16 且 <= max_size 的中大张量），
        # 承接上方 ca_comm 因超过收窄阈值而放行下来的张量，发射 multimem_all_reduce_ 或 two_shot_all_reduce_。
        symm_mem_comm = self.symm_mem_comm
        if symm_mem_comm is not None and symm_mem_comm.should_use_symm_mem(input_):
            out = symm_mem_comm.all_reduce(input_)
            assert out is not None
            return out
        # 第 8 & 9 关：通用主力底盘 PyNcclCommunicator 与终极兜底 torch.distributed.all_reduce。
        # 所有超大 Prefill 张量、跨机常规拓扑、非 16B 对齐张量或非 TP 组均落入此处：
        #   - 正常启用 PyNCCL 时：pynccl_comm.all_reduce 内部 empty_like 分配新张量并向当前流提交 ncclAllReduce；
        #   - 若显式禁用 PyNCCL 或测试环境无 libnccl.so：必须先 input_.clone() 复制一份副本再执行原地 dist.all_reduce，严格保持非原地语义。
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

    def custom_all_gather(self, input_: torch.Tensor) -> torch.Tensor | None:
        # CudaCommunicator 独有的扩展接口（基类无此方法），专供序列并行（sequence_parallel.py -> sp_all_gather）尝试低延迟第 0 维全收集。
        # 若 CustomAllreduce 未启用或输入不满足 16B 对齐与字节上限，返回 None 通知上游回退到常规 all_gather(x, dim=0)；
        # 否则在单机 NVLink 上走 IPC 直读核函数，在跨机 Blackwell MNNVL 上走无栅栏 Lamport multimem.st 多播核函数。
        ca_comm = self.ca_comm
        if ca_comm is None:
            return None
        return ca_comm.custom_all_gather(input_.contiguous())

    def custom_reduce_scatter(self, input_: torch.Tensor) -> torch.Tensor | None:
        # CudaCommunicator 独有的扩展接口，专供序列并行（sp_reduce_scatter）尝试低延迟第 0 维归约切分。
        # 返回值契约同上：不满足门禁时返回 None 交由上游回退常规 reduce_scatter；满足时执行单机 IPC 或跨机 MNNVL Lamport 核函数。
        ca_comm = self.ca_comm
        if ca_comm is None:
            return None
        return ca_comm.custom_reduce_scatter(input_.contiguous())

    def all_gather(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
        # 重写基类等长全收集接口，支持沿任意维度 dim 收集本组所有 GPU 的同形状张量。
        # Route uniform dim-0 all-gathers through NVLS symmetric memory when
        # enabled (mirrors reduce_scatter); otherwise fall back to the
        # PyNccl/base-class all-gather. Sequence parallelism's
        # gather-before-GEMM uses dim=0 with tp-aligned (uniform) shards.
        if dim < 0:
            dim += input_.dim()
        # 分支 1：沿第 0 维拼接（典型如序列并行进入矩阵乘前拼齐 token）且启用了 NCCL 对称显存时，
        # 走 _all_gather_symm_mem 复用预注册在 NVSwitch 窗口中的持久化输出缓冲区，触发 NVLS 多播写并省去后续维度搬移。
        if dim == 0 and should_nccl_symm_mem_ag_rs():
            return self._all_gather_symm_mem(input_.contiguous())

        # 分支 2：PyNCCL 未启用时回退父类基于 dist.all_gather_into_tensor 的实现。
        pynccl_comm = self.pynccl_comm
        if pynccl_comm is None or pynccl_comm.disabled:
            return super().all_gather(input_, dim)

        # On ROCm, the base-class all_gather (all_gather_into_tensor) is faster
        # than the manual pynccl + torch.empty + movedim + reshape path below,
        # which adds a per-call output allocation and (for dim != 0) an extra
        # copy on every step. This is on the hot path for TP forward passes, so
        # keep ROCm on the base-class collective to avoid a decode regression.
        # 分支 3：在 ROCm 平台上（例如 LogitsProcessor 末尾沿 dim=-1 拼词表 logits），直接调用基类 c10d all_gather_into_tensor 实测延迟更低。
        if current_platform.is_rocm():
            return super().all_gather(input_, dim)

        # 分支 4：CUDA 标准 PyNCCL 路径。底层 ncclAllGather 固定按 rank 顺序平铺在第 0 维，
        # 因此先分配 (world_size * d0, ...) 连续显存收集，再通过 reshape + movedim(0, dim) + reshape 变换到目标拼接维度 dim。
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
        # 重写基类等长归约切分接口：跨组对 input_ 求和，并沿维度 dim 均分返回属于当前 rank 的切片新张量。
        world_size = self.world_size
        pynccl_comm = self.pynccl_comm
        assert pynccl_comm is not None
        if dim < 0:
            # Convert negative dim to positive.
            dim += input_.dim()

        # Note: This will produce an incorrect answer if we don't make
        # the input_tensor contiguous. Possible bug in reduce_scatter_tensor?
        # 必须先将切分维 dim 移到第 0 维并调用 .contiguous() 做物理重排：
        # 底层 ncclReduceScatter 只接收平坦裸指针，固定将连续内存均分为 world_size 段分别归约发往 rank 0 .. world_size-1，
        # 若 dim != 0 时不做物理连续化，硬件会按原始第 0 维错误切分数据。
        input_tensor = input_.movedim(0, dim).contiguous()

        assert input_tensor.shape[0] % world_size == 0
        chunk_size = input_tensor.shape[0] // world_size
        output_shape = (chunk_size,) + input_tensor.shape[1:]

        # 开启 NCCL 对称显存时走 _reduce_scatter_symm_mem 触发 NVSwitch 硬件内拉取归约（LDMC）；否则走常规 ncclReduceScatter。
        if should_nccl_symm_mem_ag_rs():
            output = self._reduce_scatter_symm_mem(input_tensor)
        else:
            output = torch.empty(
                output_shape, dtype=input_tensor.dtype, device=input_tensor.device
            )
            pynccl_comm.reduce_scatter(output, input_tensor)

        # Reshape before returning
        # 将位于第 0 维的分片维还原回原始维度 dim 并转为连续张量返回。
        return output.movedim(0, dim).contiguous()

    def reduce_scatterv(
        self, input_: torch.Tensor, dim: int = -1, sizes: list[int] | None = None
    ):
        # 实现支持各 rank 分片长度不等（sizes 列表）的变长归约切分接口（基类抛 NotImplementedError）。
        # 典型调用方是 AgRsAll2AllManager.combine 在 DP + MoE 场景下按各 DP 节点真实 token 数将专家计算结果归约切回原节点。
        world_size = self.world_size
        pynccl_comm = self.pynccl_comm
        assert pynccl_comm is not None
        if dim < 0:
            # Convert negative dim to positive.
            dim += input_.dim()

        # 'sizes' is not needed if all inputs in the same group have the same
        # shape
        # 等长归一化：若调用方传入了 sizes 但全组各 rank 长度实际相等，当场置 sizes = None，
        # 以便解锁下方要求等长的 AITER 快路径、NCCL 对称显存快路径或单次原生 ncclReduceScatter。
        if sizes is not None and all(s == sizes[0] for s in sizes):
            sizes = None

        # Note: This will produce an incorrect answer if we don't make
        # the input_tensor contiguous. Possible bug in reduce_scatter_tensor?
        input_tensor = input_.movedim(0, dim).contiguous()

        # 计算本 rank 最终应拿到的第 0 维切片长度 chunk_size：变长时取 sizes[rank_in_group]，等长时直接整除 world_size。
        if sizes is not None:
            assert len(sizes) == world_size, f"{len(sizes)} == {world_size}"
            assert input_tensor.shape[0] == sum(sizes)
            chunk_size = sizes[self.rank_in_group]
        else:
            assert input_tensor.shape[0] % world_size == 0
            chunk_size = input_tensor.shape[0] // world_size
        output_shape = (chunk_size,) + input_tensor.shape[1:]

        # 分支 1：ROCm DP-Attention 下若处于 FULL CUDA Graph 均匀批次且满足 AITER 尺寸条件，走 AITER IPC 自定义 ReduceScatter。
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
        # 分支 2：NCCL 对称显存快路径。注意这里强制要求 sizes is None（全组输出形状严格一致）：
        # 因为 _get_symm_scratch 在首次遇到新形状分配缓存时可能触发底层内存池扩容并执行集体同步调用 ncclCommWindowRegister；
        # 一旦各卡 sizes 不同，部分卡命中旧缓存跳过注册、部分卡触发新分配阻塞在 ncclCommWindowRegister，会导致全组永久死锁。
        use_symm_mem = sizes is None and should_nccl_symm_mem_ag_rs()
        if use_symm_mem:
            output = self._reduce_scatter_symm_mem(input_tensor)
        else:
            output = torch.empty(
                output_shape, dtype=input_tensor.dtype, device=input_tensor.device
            )
            use_deterministic_rs = envs.VLLM_BATCH_INVARIANT and world_size > 2
            if use_deterministic_rs:
                # 分支 3：开启 VLLM_BATCH_INVARIANT 且超过 2 卡时，常规 Ring ReduceScatter 的跨卡累加顺序随分片变化，
                # 故改用固定向 root=0 树形归约（reduce）再由 root=0 按 sizes 分发（scatter）的两步法保证浮点累加顺序固定。
                # Reduce to a fixed root (0) for determinism
                reduced = torch.empty_like(input_tensor)
                sizes = sizes if sizes else [chunk_size] * world_size
                pynccl_comm.reduce(reduced, input_tensor, root=0)
                pynccl_comm.scatter(output, reduced, sizes, root=0)
            elif sizes is not None and sizes.count(sizes[0]) != len(sizes):
                # 分支 4a：真正的变长场景。NCCL 没有原生 ncclReduceScatterv 接口，pynccl_comm.reduce_scatterv 内部用
                # ncclGroupStart/End 将针对每个分片的 world_size 次 ncclReduce(root=i) 打包为单次复合核函数发射。
                pynccl_comm.reduce_scatterv(output, input_tensor, sizes=sizes)
            else:
                # 分支 4b：等长常规场景，调用单次原生 ncclReduceScatter。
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
        # 按 (role, shape, dtype) 缓存并复用已注册了 NVLS 多播窗口的持久化对称显存中转张量。
        # 若每次通信都在 nccl_symm_mem_context 中重新分配，每次退出上下文都要执行内存池 snapshot() 扫描（耗时约 0.5ms，远超通信本身）。
        from vllm.distributed.device_communicators.pynccl_allocator import (
            nccl_symm_mem_context,
        )

        pynccl_comm = self.pynccl_comm
        assert pynccl_comm is not None
        # 使用 __dict__.setdefault 懒初始化字典：兼容单元测试中通过 __new__ 跳过 __init__ 直接构造的裸实例。
        cache = self.__dict__.setdefault("_symm_scratch_bufs", {})
        # 缓存键必须包含 role（如 "rs_in", "rs_out", "ag_out"）：因为 "rs_in" 与 "ag_out" 具有相同的全量形状 [N, H]，
        # 若共用同一块缓冲区，紧跟在 all_gather 后面的 reduce_scatter 执行 symm_input.copy_ 时会覆盖下游算子尚未消费完的 ag_out 数据。
        key = (role, tuple(shape), dtype)
        buf = cache.get(key)
        if buf is None:
            # 首次见到该规格时，切入对称显存池分配（由 ncclMemAlloc 分配并在退出 with 时集体调用 ncclCommWindowRegister 注册窗口）。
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
        # 基于 NCCL 对称显存（NVSwitch NVLS 协议）执行等长第 0 维 ReduceScatter。
        # 注意与下方 _all_gather_symm_mem 的硬件要求差异：NVLS ReduceScatter 使用多播加载归约指令（LDMC / multimem.ld_reduce），
        # 交换机硬件必须直接从全组所有卡的输入地址拉取数据求和，因此不仅输出缓冲区 symm_output 必须在对称显存中，
        # 输入缓冲区 symm_input 也必须位于已注册多播窗口的对称显存中（若传入的是普通显存张量，需先拷贝至 "rs_in" 对称缓冲区）。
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
        # 向本组局部目标序号 dst 发送 GPU 张量（典型用于 PP 流水线并行将当前 Stage 输出激活发往下一 Stage）。
        # 说明源码 docstring 与实际行为的细节：docstring 沿用了基类的 "in a blocking way" 表述，但实际上在启用 PyNCCL 时，
        # pynccl_comm.send 只是将 ncclSend 核函数异步排入当前 CUDA Stream 即刻返回 Python 线程（仅在 GPU Stream 内部对后续算子保序，不阻塞 CPU）。
        if dst is None:
            dst = (self.rank_in_group + 1) % self.world_size

        # 注意两条路径的 dst 坐标系差异：pynccl_comm.send 接收组内局部序号 dst，而兜底的 torch.distributed.send 要求传全局序号 self.ranks[dst]。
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
        # 在本 GPU 上按指定形状和精度分配空张量，并向当前 CUDA Stream 异步投递从组内局部源节点 src 接收数据的请求后返回该张量。
        if src is None:
            src = (self.rank_in_group - 1) % self.world_size

        tensor = torch.empty(size, dtype=dtype, device=self.device)
        pynccl_comm = self.pynccl_comm
        if pynccl_comm is not None and not pynccl_comm.disabled:
            pynccl_comm.recv(tensor, src)
        else:
            torch.distributed.recv(tensor, self.ranks[src], self.device_group)
        return tensor

    def broadcast(self, tensor: torch.Tensor, src: int = 0) -> torch.Tensor:
        """Broadcast a tensor from source rank to all ranks."""
        # 将本组局部源节点 src 的张量广播覆盖到组内所有节点（主要由 StatelessGroupCoordinator 在无状态权重同步或弹性扩缩容时调用）。
        if self.world_size == 1:
            return tensor

        # 与 send/recv 不同，无状态组没有注册在 c10d 中的 device_group 可供兜底，因此若 PyNCCL 不可用则直接抛出 ValueError。
        pynccl_comm = self.pynccl_comm
        if pynccl_comm is not None and not pynccl_comm.disabled:
            pynccl_comm.broadcast(tensor, src)
            return tensor
        else:
            raise ValueError("No PyNCCL communicator found")

    def destroy(self):
        # 销毁当前通信器管理的所有底层 GPU 通信句柄与跨卡映射显存，由 GroupCoordinator.destroy 在拆组前调用。
        # 各组件回收机制：
        #   - pynccl_comm.destroy()：在后台守护线程调用非集体的 ncclCommAbort，防止被尚未释放的 CUDA Graph 锁住主线程；
        #   - ca_comm 置 None：解除引用计数触发 CustomAllreduce.__del__ -> close()，关闭对端 IPC 句柄并释放本地 IPC 显存；
        #   - aiter / fi_ar / fi_pcie_ipc / all2all_manager：显式调用各自的 close/destroy 释放 MNNVL Fabric、RDMA QP 及对称内存资源。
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
        # 判定当前这次 all_gatherv / reduce_scatterv 调用是否满足 ROCm AITER DP-Attention 快路径的四项动态条件：
        # 1. 构造期已成功为该 DP 组初始化了 AiterCustomAllreduce；
        # 2. 本步各 DP Rank 的 token 数完全相等（sizes 已被调用方归一化为 None）；
        # 3. 当前处于模型前向计算上下文（ForwardContext）中，且正在录制或重放 FULL 模式的完整 CUDA Graph；
        # 4. 当前批次描述符标记为均匀批次（bd.uniform 为 True）。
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
        # 引擎进入睡眠模式（Sleep Mode）时由 Worker -> suspend_device_comms 调用：
        # 委托 pynccl_comm.suspend 调用 ncclCommSuspend（需 NCCL >= 2.29.7），释放 NCCL 通道显存但保留网络拓扑连接。
        if self.pynccl_comm is not None:
            self.pynccl_comm.suspend()

    def resume(self) -> None:
        # 引擎从睡眠模式唤醒时由 Worker -> resume_device_comms 调用：委托 pynccl_comm.resume 重新分配恢复 NCCL 通道显存。
        if self.pynccl_comm is not None:
            self.pynccl_comm.resume()

    def checkpoint_prepare(self) -> None:
        # 在对 GPU 进程做快照（CRIU / cuda-checkpoint）前调用：解绑无法被本地快照直接保存的跨进程 MNNVL / IPC 显存映射句柄。
        # Only FlashInfer all-reduce and FlashInfer all2all are supported for now.
        from .flashinfer_all_reduce import checkpoint_prepare_fi_ar_workspaces

        checkpoint_prepare_fi_ar_workspaces(self.cpu_group)
        if self.all2all_manager is not None:
            self.all2all_manager.checkpoint_prepare()

    def checkpoint_restore(self) -> None:
        # 从进程快照恢复后调用：利用控制面 self.cpu_group 重新交换跨进程共享句柄并重建 MNNVL 工作区映射。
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
        # 实现支持第 0 维各 rank 长度不等（sizes）以及多张量列表组批传输的全收集接口（基类抛 NotImplementedError）。
        # 典型调用方是 AgRsAll2AllManager.dispatch / dispatch_router_logits 同时打包传入 [hidden_states, topk_weights, topk_ids] 列表。
        if dim != 0:
            raise NotImplementedError("only dim 0 all-gatherv is supported")
        world_size = self.world_size

        # 'sizes' is not needed if all inputs in the same group have the same
        # shape
        # 若全组各 rank 长度相等，将 sizes 置为 None 以允许走下方等长加速分支。
        if sizes is not None and all(s == sizes[0] for s in sizes):
            sizes = None

        # 快路径 1：ROCm DP-Attention 等长 FULL CUDA Graph 场景走 AITER IPC AllGather（支持单张量或张量列表逐个处理）。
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
        # 快路径 2：CUDA 等长（sizes is None）且启用了 NCCL 对称显存时走 NVLS 多播收集（同样因集体窗口注册限制严禁用于变长 sizes）。
        if sizes is None and should_nccl_symm_mem_ag_rs():
            if isinstance(input_, torch.Tensor):
                return self._all_gather_symm_mem(input_)
            return self._all_gather_batched_symm_mem(input_)

        # 通用 PyNCCL 路径内部辅助函数：完成单个张量的输出分配与收集发射。
        #   - 等长（sizes is None）：输出第 0 维为 d0 * world_size，发射单条 ncclAllGather；
        #   - 变长（sizes 非空）：输出第 0 维为 sum(sizes)，调用 pynccl_comm.all_gatherv（内部用 ncclGroupStart/End 组合 world_size 次 ncclBroadcast）。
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

        # 当传入张量列表时，在外层套一对 group_start / group_end（NCCL Group 支持嵌套引用计数，仅最外层 group_end 才真正下发聚合后的 GPU Kernel），
        # 将多个张量的跨卡收集融合成单次核函数发射以摊薄启动延迟。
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
        # 基于 NCCL 对称显存（NVLS）执行单张量第 0 维全收集。
        # NVLS AllGather 由各卡直接读取本地普通显存中的 input_ 并通过 multimem.st 向对称输出地址多播写出，
        # 因此只需输出缓冲区 symm_output 位于对称显存中即可，省去了输入侧拷贝。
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
        # 基于 NCCL 对称显存批量收集一组张量列表。
        # 注意此处不能复用单一的 "ag_out" 持久化缓冲区（列表中若存在两个同形状张量会共享同一块内存导致后写覆盖前写），
        # 因此在一个统一的 nccl_symm_mem_context 块内为列表中每个张量分配独立对称输出（退出块时仅做一次窗口扫描），再通过 group_start/end 合并发射。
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
        # 重写基类空实现：强制要求当前实例属于已初始化了 all2all_manager 的 EP 组（否则断言失败，防止误在非 EP 组上静默跳过通信），
        # 将整体式 MoE 层的路由前张量分发委托给 self.all2all_manager。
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
        # 重写基类空实现：将模块化 MoE 层的 Top-K 路由后张量分发委托给 self.all2all_manager.dispatch。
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
        # 重写基类空实现：将 MoE 专家前向计算后的结果跨卡归约合并委托给 self.all2all_manager.combine。
        assert self.all2all_manager is not None
        return self.all2all_manager.combine(
            hidden_states,
            is_sequence_parallel,
        )

    def batch_isend_irecv(self, p2p_ops: list):
        # 批量并发提交一组双向点对点收发操作（由弹性 EP 权重在线迁移 elastic_execute 与专家动态负载均衡 eplb_communicator 调用）。
        # 必须使用批量接口而非逐个调用 send/recv 的原因：当两个 rank 互相向对方发送超过 NCCL 协议缓冲区阈值的大权重张量时，
        # 串行先调 send 再调 recv 会导致双端 GPU 上的 send 核函数同时死等对端 recv 上核而形成环路死锁；
        # pynccl_comm.batch_isend_irecv 使用 ncclGroupStart/End 将全部收发融合成单次复合核函数并发执行，消除环路死锁。
        pynccl_comm = self.pynccl_comm
        if pynccl_comm is not None and not pynccl_comm.disabled:
            pynccl_comm.batch_isend_irecv(p2p_ops)
        else:
            raise ValueError("No PyNCCL communicator found")
