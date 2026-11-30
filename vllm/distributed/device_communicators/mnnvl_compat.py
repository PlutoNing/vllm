# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import Any

import torch.distributed as dist
from flashinfer.comm.mnnvl import CommBackend as CommBackend

from vllm.utils.flashinfer import has_flashinfer_nvlink_two_sided

assert has_flashinfer_nvlink_two_sided(), "Flashinfer alltoallv module cannot be found"


# 将 PyTorch CPU Gloo ProcessGroup 桥接适配为 FlashInfer MNNVL 模块所需的仿 MPI 控制面接口（CommBackend 子类）。
# 上游调用方为 all2all.py 中的 FlashInferNVLinkTwoSidedManager 与 FlashInferNVLinkOneSidedManager：
# FlashInfer 的 MNNVL 分配器原本默认使用 mpi4py 交换跨节点 cuMem Fabric 显存句柄，通过注入本适配器即可直接复用 vLLM EP 组的 cpu_group 完成握手，消除外部 MPI 运行时依赖。
class CustomCommunicator(CommBackend):
    def __init__(self, group):
        # 持有当前专家并行（EP）组的 Gloo 控制面 ProcessGroup。
        self._group = group

    def Get_rank(self) -> int:
        # 返回当前进程在绑定的子组（self._group）内的局部序号 0..size-1。
        return self._group.rank()

    def Get_size(self) -> int:
        # 返回绑定子组的总进程数。
        return self._group.size()

    def allgather(self, data: int):
        # 通过 Gloo all_gather_object 收集组内所有进程的 Python 元数据对象（如物理设备号或可序列化句柄），返回长度为组大小的列表。
        gathered = [None] * self.Get_size()
        dist.all_gather_object(gathered, data, group=self._group)
        return gathered

    def bcast(self, data: Any, root: int) -> Any:
        # 将源节点 root 的任意可序列化对象广播给全组所有成员并返回广播后的对象。
        obj_list = [data]
        # broadcast_object_list mutates obj_list in-place
        dist.broadcast_object_list(obj_list, src=root, group=self._group)
        return obj_list[0]

    def barrier(self) -> None:
        # 在绑定的子组内执行跨进程同步屏障。
        dist.barrier(group=self._group)

    def Split(self, color: int, key: int) -> "CustomCommunicator":
        # 兼容 MPI Comm.Split 签名：vLLM 传入的 self._group 本身已经是切分好的精确 EP 子组，因此直接返回自身。
        return self
