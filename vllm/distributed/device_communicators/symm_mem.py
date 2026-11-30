# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

import vllm.envs as envs
from vllm.distributed.device_communicators.all_reduce_utils import (
    SYMM_MEM_ALL_REDUCE_MAX_SIZES,
)
from vllm.logger import init_logger
from vllm.platforms import current_platform

try:
    import torch.distributed._symmetric_memory as torch_symm_mem

    symm_mem_available = True
except ImportError:
    symm_mem_available = False

logger = init_logger(__name__)


# 基于 PyTorch 原生 torch.distributed._symmetric_memory 模块的 NVSwitch 多播归约通信器。
# 上游由 CudaCommunicator.__init__ 在开启 VLLM_ALLREDUCE_USE_SYMM_MEM=1 时构造并挂在 self.symm_mem_comm 上，
# 在 CudaCommunicator.all_reduce 瀑布流中排在第 7 关（位于 CustomAllreduce 之后、PyNcclCommunicator 之前），
# 专门承接超过 CustomAllreduce 收窄阈值（如 SM90 8 卡 >256KB）且不超过 SYMM_MEM_ALL_REDUCE_MAX_SIZES（如 64MB）的中大型 BF16 张量。
class SymmMemCommunicator:
    # 各 GPU 架构下启用单跳硬件多播归约（multimem_all_reduce_）的组大小白名单；
    # 未在此列表但位于 SYMM_MEM_ALL_REDUCE_MAX_SIZES 中的卡数（如 TP=2，或 SM100+ 的 TP=4）则走两阶段对读归约（two_shot_all_reduce_）。
    _WORLD_SIZES_MULTIMEM = {
        "9.0": [4, 6, 8],
        "10.0": [6, 8],
        "10.3": [6, 8],
        "10.7": [6, 8],  # sm_107 (Rubin): reuse 10.3 thresholds
    }

    def __init__(
        self,
        group: ProcessGroup,
        device: int | str | torch.device,
        # add options for testing
        force_multimem: bool | None = None,
        max_size_override: int | None = None,
    ):
        # 校验硬件架构（SM90/100/103/107）与组大小，预分配对称显存缓冲区并执行全组 cuMem 多播虚拟地址集体握手（rendezvous）。
        self.disabled = True

        if not symm_mem_available:
            return

        if not current_platform.is_cuda():
            logger.warning("SymmMemCommunicator: symmetric memory is not available.")
            return
        if isinstance(device, int):
            device = torch.device(f"cuda:{device}")
        elif isinstance(device, str):
            device = torch.device(device)
        torch.accelerator.set_device_index(device)
        # 当前底层算子配置固定仅支持 bfloat16 精度（FP16/FP32 张量会在 should_use_symm_mem 中直接跳过）。
        self.dtype = torch.bfloat16
        self.device = device
        self.group = group
        self.world_size = dist.get_world_size(self.group)
        capability = current_platform.get_device_capability()
        if capability is None:
            logger.warning(
                "SymmMemCommunicator: device capability is unknown, "
                "communicator is not available."
            )
            return
        self.device_capability = capability.as_version_str()
        if self.device_capability not in SYMM_MEM_ALL_REDUCE_MAX_SIZES:
            logger.warning(
                "SymmMemCommunicator: Device capability %s not supported, "
                "communicator is not available.",
                self.device_capability,
            )
            return
        if self.world_size not in SYMM_MEM_ALL_REDUCE_MAX_SIZES[self.device_capability]:
            logger.warning(
                "SymmMemCommunicator: World size %d not supported, "
                "communicator is not available.",
                self.world_size,
            )
            return
        # Use override max_size if provided, otherwise use default
        if max_size_override is not None:
            self.max_size = max_size_override
            logger.info(
                "SymmMemCommunicator: Using override max_size: %s bytes",
                self.max_size,
            )
        else:
            self.max_size = SYMM_MEM_ALL_REDUCE_MAX_SIZES[self.device_capability][
                self.world_size
            ]
        # 通过 torch_symm_mem.empty 分配支持共享导出的 VMM 物理显存，再调用 rendezvous 完成跨进程句柄交换与 NVSwitch 多播地址绑定。
        try:
            self.buffer = torch_symm_mem.empty(
                self.max_size // self.dtype.itemsize,
                device=self.device,
                dtype=self.dtype,
            )
            handle = torch_symm_mem.rendezvous(self.buffer, self.group.group_name)
        except RuntimeError as e:
            logger.warning_once(
                "SymmMemCommunicator: symmetric memory initialization failed: %s "
                "Communicator is not available. To suppress this warning set "
                "VLLM_ALLREDUCE_USE_SYMM_MEM=0",
                str(e),
            )
            return
        # 若底层拓扑不存在 NVSwitch 硬件多播支持（multicast_ptr 为 0），保持 disabled=True 退出。
        if handle.multicast_ptr == 0:
            logger.warning(
                "SymmMemCommunicator: symmetric memory "
                "multicast operations are not supported."
            )
            return
        self.force_multimem = force_multimem
        self.disabled = False
        # 开启严格批次无关确定性模式时禁用硬件多播归约。
        if envs.VLLM_BATCH_INVARIANT:
            self.disabled = True

    def should_use_symm_mem(self, inp: torch.Tensor):
        # 动态检查输入张量是否可使用本通信器：要求已启用、精度为 bfloat16、总字节数 4 字节对齐（至少偶数个 BF16 元素以支持向量化读写）且 <= max_size。
        if self.disabled:
            return False
        if inp.dtype != self.dtype:
            return False
        inp_size = inp.numel() * inp.element_size()
        if inp_size % 4 != 0:
            return False
        return inp_size <= self.max_size

    def all_reduce(
        self, inp: torch.Tensor, *, out: torch.Tensor | None = None
    ) -> torch.Tensor | None:
        # 执行非原地对称显存归约：将输入展平拷入预绑定的对称缓冲区 self.buffer 前段，发射归约算子后再拷回新分配的 out 张量。
        if not self.should_use_symm_mem(inp):
            return None
        if out is None:
            out = torch.empty_like(inp)
        self.buffer[: inp.numel()].copy_(inp.view(-1))

        # Determine which algorithm to use
        use_multimem = False
        if self.force_multimem is not None:
            # Test override: use forced setting
            use_multimem = self.force_multimem
        else:
            # Normal logic: use multimem for supported world sizes
            use_multimem = (
                self.world_size in self._WORLD_SIZES_MULTIMEM[self.device_capability]
            )

        # 按卡数分派底层 C++ 对称显存算子：
        #   - multimem_all_reduce_：使用 PTX multimem.ld_reduce 指令由 NVSwitch 芯片在交换机内拉取全组数据求和，再用 multimem.st 多播写回各卡；
        #   - two_shot_all_reduce_：不经多播交换机内归约，由各卡对读完成两阶段归约写回。
        if use_multimem:
            torch.ops.symm_mem.multimem_all_reduce_(
                self.buffer[: inp.numel()], "sum", self.group.group_name
            )
        else:
            torch.ops.symm_mem.two_shot_all_reduce_(
                self.buffer[: inp.numel()], "sum", self.group.group_name
            )
        out.copy_(self.buffer[: inp.numel()].view(out.shape))
        return out
