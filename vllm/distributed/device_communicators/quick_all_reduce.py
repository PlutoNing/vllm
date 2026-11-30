# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from enum import Enum

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

import vllm.envs as envs
from vllm import _custom_ops as ops
from vllm.config import get_current_vllm_config_or_none
from vllm.distributed.parallel_state import in_the_same_node_as
from vllm.logger import init_logger
from vllm.platforms import current_platform

logger = init_logger(__name__)

# 模块导入期探测 ROCm QuickReduce C++ 算子（csrc/rocm/quick_reduce）是否已编译进当前扩展；在 CUDA 和 CPU 平台上恒为 False。
try:
    ops.qr_max_size()
    quick_ar = True
except Exception:
    # For CPUs and CUDA
    quick_ar = False


from vllm.distributed.utils import is_weak_contiguous  # noqa: E402, F401


# 与 C++ 头文件 csrc/quickreduce/quick_reduce.h 严格对齐的归约量化档位枚举：
# FP(0) 为无损半精度两阶段归约，INT8/INT6/INT4/INT3 为在线块级有损压缩归约，NONE(5) 表示禁用。
class QuickReduceRegime(Enum):
    # Keep integer ids aligned with csrc/quickreduce/quick_reduce.h
    FP = 0
    INT8 = 1
    INT6 = 2
    INT4 = 3
    INT3 = 4
    NONE = 5


KB = 1024
MB = 1024 * KB


# AMD ROCm MI300 / MI350 系列（gfx94 / gfx95）专属的在线低比特量化跨卡 AllReduce 加速器。
# 上游由 CudaCommunicator.__init__ 在 ROCm 平台构造并持有为 self.qr_comm，在 CudaCommunicator.all_reduce 瀑布流中排在第 2 关。
# 它与无损的 CustomAllreduce / AiterCustomAllreduce 形成大小互补：小批次 Decode 张量不满足下方 _QR_MIN_SIZE 最小阈值而放行给无损 Custom AR；
# 当 Prefill 或大批次激活达到数 MB 以上、跨卡 XGMI 带宽成为瓶颈时，由本类将 FP16/BF16 块在线压缩为 INT8/6/4/3 跨卡归约后再反量化输出。
class QuickAllReduce:
    _SUPPORTED_WORLD_SIZES = [2, 4, 8]
    _SUPPORTED_DTYPES = [torch.float16, torch.bfloat16]
    # The following data is based on kernel tests.
    # In this order [FP, INT8, INT6, INT4, INT3].
    # 实测标定的各 (精度, TP卡数) 组合在 [FP, INT8, INT6, INT4, INT3] 五种档位下跑赢常规 RCCL/CustomAR 的最小张量字节阈值表。
    # 注意例如 (bfloat16, 8) 在未开启转 FP16 核函数时，INT8~INT3 阈值设为 2048 MB 实际上相当于在大卡数纯 BF16 下默认屏蔽低比特档位。
    _QR_MIN_SIZE = {
        (torch.float16, 2): [1 * MB, 2 * MB, 2 * MB, 1 * MB, 1 * MB],
        (torch.float16, 4): [1 * MB, 16 * MB, 4 * MB, 2 * MB, 2 * MB],
        (torch.float16, 8): [16 * MB, 4 * MB, 4 * MB, 2 * MB, 2 * MB],
        (torch.bfloat16, 2): [2 * MB, 8 * MB, 8 * MB, 8 * MB, 8 * MB],
        (torch.bfloat16, 4): [8 * MB, 64 * MB, 64 * MB, 16 * MB, 16 * MB],
        (torch.bfloat16, 8): [
            16 * MB,
            2048 * MB,
            2048 * MB,
            2048 * MB,
            2048 * MB,
        ],
    }

    def __init__(self, group: ProcessGroup, device: int | str | torch.device) -> None:
        """
        Custom allreduce provides non-destructive acceleration and is
        available for CUDA and ROCm MI300 series.

        Custom quick allreduce leverages quantization for further
        acceleration on ROCm. It currently supports Q8, Q6, Q4, and Q3
        quantization formats and FP(float16, bfloat16). Q3 (INT3) is
        restricted to TP2 (world_size == 2) due to poor performance on
        larger world sizes.

        Quick allreduce is designed as a complement to custom allreduce.
        Its initialization requires even stricter conditions.

        Only the ROCm MI300 series is supported for quick allreduce at
        this time.

        Args:
            group: the process group to work on. If None, it will use the
                default process group.
            device: the device to bind the CustomAllreduce to. If None,
                it will be bound to f"cuda:{local_rank}".
        It is the caller's responsibility to make sure each communicator
        is bind to a unique device, and all communicators in this group
        are in the same node.
        """
        # 依次校验 AMD CDNA3/CDNA4 架构、C++ 算子可用性、单节点同机、2/4/8 卡规模以及 >2 卡时的 XGMI 全互联拓扑，全部通过后进入缓冲区初始化。
        self.disabled = True
        if not self._rocm_arch_available():
            logger.debug(
                "Custom quick allreduce is only supported on ROCm MI300 series."
            )
            return

        if not quick_ar:
            # disable because of missing quick reduce library
            # e.g. in a cuda environment
            logger.info(
                "Custom quick allreduce is disabled because "
                "of missing custom quick allreduce library"
            )
            return

        self.group = group
        assert dist.get_backend(group) != dist.Backend.NCCL, (
            "Custom quick allreduce should be attached to a non-NCCL group."
        )
        if not all(in_the_same_node_as(group, source_rank=0)):
            # No need to initialize custom quick allreduce for
            # multi-node case.
            logger.warning(
                "Custom quick allreduce is disabled because this "
                "process group spans across nodes."
            )
            return
        rank = dist.get_rank(group=self.group)
        world_size = dist.get_world_size(group=self.group)
        self.rank = rank
        self.world_size = world_size
        if world_size == 1:
            # No need to initialize QuickReduce for single GPU case.
            return

        if world_size not in QuickAllReduce._SUPPORTED_WORLD_SIZES:
            logger.warning(
                "Custom quick allreduce is disabled due to an "
                "unsupported world size: %d. Supported world sizes: %s.",
                world_size,
                str(QuickAllReduce._SUPPORTED_WORLD_SIZES),
            )
            return

        if isinstance(device, int):
            device = torch.device(f"cuda:{device}")
        elif isinstance(device, str):
            device = torch.device(device)
        assert isinstance(device, torch.device)
        self.device = device

        # device.index is a visible ordinal, not a logical local ID.
        physical_device_id = current_platform.visible_device_id_to_physical_device_id(
            device.index
        )
        tensor = torch.tensor([physical_device_id], dtype=torch.int, device="cpu")
        gather_list = [
            torch.tensor([0], dtype=torch.int, device="cpu")
            for _ in range(self.world_size)
        ]
        dist.all_gather(gather_list, tensor, group=self.group)
        physical_device_ids = [t.item() for t in gather_list]

        # test nvlink first, this will filter out most of the cases
        # where custom quick allreduce is not supported
        # this checks hardware and driver support for NVLink
        assert current_platform.is_cuda_alike()
        self.fully_connected = current_platform.is_fully_connected(physical_device_ids)
        if self.world_size > 2 and not self.fully_connected:
            logger.debug(
                "Custom quick allreduce is disabled because it's not supported "
                "on more than two PCIe-only GPUs. "
            )
            return

        self.init_quick_all_reduce()

    def init_quick_all_reduce(self):
        # 解析量化档位环境变量（VLLM_ROCM_QUICK_REDUCE_QUANTIZATION）与上下界尺寸覆盖配置，分配静态 HIP IPC 缓冲区并激活通信器。
        # On RocM, bfloat16 kernels are slower than fp16
        # due to slower match operations
        # If environment variable is set to 1, we convert input to fp16
        self.use_fp16_kernels = envs.VLLM_ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16
        regime_str = envs.VLLM_ROCM_QUICK_REDUCE_QUANTIZATION
        if regime_str not in QuickReduceRegime.__members__:
            logger.warning(
                "Custom quick allreduce:",
                f"Invalid quantization level: {regime_str}. "
                "Supported levels: "
                f"{list(QuickReduceRegime.__members__.keys())}",
            )
            return

        if regime_str == "NONE":
            logger.debug(
                "Custom quick allreduce is disabled based "
                "on env variable "
                "VLLM_ROCM_QUICK_REDUCE_QUANTIZATION='NONE'"
            )
            return
        self.qr_quant_level = QuickReduceRegime[regime_str]

        # INT3 is only enabled for TP2 (world_size == 2).
        # Kernel benchmarks show INT3 all-reduce on TP4/TP8 has poor
        # performance (the extra ranks make the 3-bit codec's pack/unpack
        # overhead outweigh the reduced communication volume), so INT3 is
        # restricted to 2-GPU tensor parallelism. For TP4/TP8 use a wider
        # codec (e.g. INT4) or NONE instead.
        # 3-bit 非字节对齐位打包/解包在 4/8 卡多路累加时的 ALU 指令开销大于节省的总线传输时间，故严格限制仅 TP=2 可用。
        if self.qr_quant_level == QuickReduceRegime.INT3 and self.world_size != 2:
            logger.warning(
                "Custom quick allreduce is disabled: INT3 quantization is "
                "only supported for TP2 (world_size == 2), but world_size "
                "is %d. INT3 on TP4/TP8 is disabled due to poor kernel "
                "performance. Use INT4/NONE for this world size.",
                self.world_size,
            )
            return

        self.qr_quantization_min_size = self._get_qr_quantization_min_size()
        vllm_config = get_current_vllm_config_or_none()
        if (
            vllm_config is not None
            and hasattr(vllm_config, "model_config")
            and hasattr(vllm_config.model_config, "dtype")
        ):
            dtype = vllm_config.model_config.dtype
            if dtype not in [torch.float16, torch.bfloat16]:
                logger.debug(
                    "Custom quick allreduce disabled: only supports "
                    "float16 and float16, but get %s.",
                    dtype,
                )
                return

            if dtype == torch.bfloat16 and self.use_fp16_kernels:
                logger.info(
                    "Custom quick allreduce: BF16 inputs will be converted "
                    "to FP16 to improve performance. set "
                    "envs.VLLM_ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16=0 "
                    "to turn off."
                )

        # VLLM_ROCM_QUICK_REDUCE_MAX_SIZE_BYTES_MB is specified in MB
        qr_max_size = envs.VLLM_ROCM_QUICK_REDUCE_MAX_SIZE_BYTES_MB
        if qr_max_size is not None:
            if qr_max_size < 1:
                logger.info(
                    "You should not set a max_size smaller than 1MB, which can "
                    "lead to error or degradation to custom allreduce or rccl."
                )
            qr_max_size = qr_max_size * MB
        effective_qr_max_size = (
            qr_max_size if qr_max_size is not None else ops.qr_max_size()
        )
        qr_min_size = self._get_qr_min_size(effective_qr_max_size)
        # 创建底层 C++ QuickReduce 上下文并分配本地 IPC 缓冲区，随后调用 create_shared_buffer 与全组交换并打开对端句柄。
        self._ptr = ops.init_custom_qr(self.rank, self.world_size, qr_max_size)
        self.qr_max_size = effective_qr_max_size
        self.qr_min_size = qr_min_size
        if qr_min_size is not None:
            logger.info(
                "Custom quick allreduce: min size override = %d MB",
                qr_min_size // MB,
            )
        if self.qr_quantization_min_size is not None:
            logger.info(
                "Custom quick allreduce: quantization codec threshold = %d KB",
                self.qr_quantization_min_size // KB,
            )
        self.create_shared_buffer()
        self.disabled = False

    @staticmethod
    def _get_qr_min_size(qr_max_size: int | None) -> int | None:
        # 解析可选的自定义最小触发字节阈值（单位 MB 转为字节），并校验不超过最大缓冲区容量。
        qr_min_size = envs.VLLM_ROCM_QUICK_REDUCE_MIN_SIZE_BYTES_MB
        if qr_min_size is None:
            return None
        if qr_min_size < 0:
            raise ValueError(
                "VLLM_ROCM_QUICK_REDUCE_MIN_SIZE_BYTES_MB must be non-negative, "
                f"got {qr_min_size}"
            )
        qr_min_size *= MB
        if qr_max_size is not None and qr_min_size > qr_max_size:
            raise ValueError(
                "VLLM_ROCM_QUICK_REDUCE_MIN_SIZE_BYTES_MB must be less than or "
                "equal to the effective QuickReduce max size"
            )
        return qr_min_size

    @staticmethod
    def _get_qr_quantization_min_size() -> int | None:
        # 解析开启有损低比特编解码器的最小字节阈值（小于该值但进了 QuickReduce 的张量将在 _get_qr_quant_level 中自动退回无损 FP 档位）。
        quantization_min_size = envs.VLLM_ROCM_QUICK_REDUCE_QUANTIZATION_MIN_SIZE_KB
        if quantization_min_size is None:
            return None
        if quantization_min_size < 0:
            raise ValueError(
                "VLLM_ROCM_QUICK_REDUCE_QUANTIZATION_MIN_SIZE_KB must be "
                f"non-negative, got {quantization_min_size}"
            )
        return quantization_min_size * KB

    def _rocm_arch_available(self):
        # 检查当前 GPU 是否为 AMD ROCm 平台下的 gfx94*（MI300 系列）或 gfx95*（MI350 系列）架构。
        if not current_platform.is_rocm():
            return False
        try:
            props = torch.cuda.get_device_properties(0)
            gcn_arch = getattr(props, "gcnArchName", "")
            supported_archs = ["gfx94", "gfx95"]
            return any(gfx in gcn_arch for gfx in supported_archs)
        except Exception as e:
            logger.warning("Failed to determine ROCm for quick allreduce: %s", e)
            return False

    def create_shared_buffer(self):
        """
        Creates a shared buffer for quickreduce.
        Has to be called after init_custom_qr
        """
        # 导出本卡静态缓冲区的 HIP IPC 句柄，经 CPU Gloo 组收集全组句柄后调用 ops.qr_open_handles 将所有对端缓冲区映射到本卡地址空间。
        handle = ops.qr_get_handle(self._ptr)
        world_size = dist.get_world_size(group=self.group)
        handles = [None] * world_size
        dist.all_gather_object(handles, handle, group=self.group)
        ops.qr_open_handles(self._ptr, handles)

    def should_quick_allreduce(self, inp: torch.Tensor):
        """
        Check if quickreduce is available
        """
        # CudaCommunicator.all_reduce 第 2 关准入判定：要求 FP16/BF16、16 字节对齐、弱连续，且张量字节数落在 [min_size, qr_max_size] 闭区间内。
        if self.disabled:
            return False
        if inp.dtype not in self._SUPPORTED_DTYPES:
            return False
        inp_size = inp.numel() * inp.element_size()
        # custom quick allreduce requires input byte size to be
        # multiples of 16
        if inp_size % 16 != 0:
            return False
        if not is_weak_contiguous(inp):
            return False
        dtype = inp.dtype
        # 若开启了 BF16 转 FP16 计算开关，按更激进的 float16 实测基准表查询最小收益阈值。
        if self.use_fp16_kernels:
            dtype = torch.float16
        min_size = self.qr_min_size
        if min_size is None:
            min_size = self._QR_MIN_SIZE[(dtype, self.world_size)][
                self.qr_quant_level.value
            ]
        return inp_size <= self.qr_max_size and inp_size >= min_size

    def quick_all_reduce(self, inp: torch.Tensor, *, out: torch.Tensor = None):
        """Performs an out-of-place custom quick all reduce."""
        # 执行非原地量化归约并写入新张量 out。
        # 注意 QuickAllReduce 无需像 CustomAllreduce 那样在 CUDA Graph 录制后额外交换激活张量地址，
        # 因为其底层核函数始终在构造期已映射固定的静态 IPC 缓冲区中完成分块量化、ReduceScatter 与 AllGather，天然兼容 HIP Graph 捕获。
        # quick allreduce doesn't require a separate graph mode,
        # as QR uses static IPC buffer.
        if out is None:
            out = torch.empty_like(inp)
        ops.qr_all_reduce(
            self._ptr, inp, out, self._get_qr_quant_level(inp), self.use_fp16_kernels
        )
        return out

    def _get_qr_quant_level(self, inp: torch.Tensor) -> int:
        # 决定单次调用实际传入 C++ 核函数的量化档位整数编码：若低于可选的量化最小阈值则回退为无损 FP(0)，否则使用构造期选定的量化档位。
        quantization_min_size = self.qr_quantization_min_size
        if (
            quantization_min_size is not None
            and inp.numel() * inp.element_size() < quantization_min_size
        ):
            return QuickReduceRegime.FP.value
        return self.qr_quant_level.value

    def close(self):
        # 释放底层 C++ QuickReduce 实例及打开的 HIP IPC 内存映射句柄。
        if not self.disabled and getattr(self, "_ptr", None):
            if ops is not None:
                ops.qr_destroy(self._ptr)
            self._ptr = 0
            self.disabled = True

    def __del__(self):
        self.close()
