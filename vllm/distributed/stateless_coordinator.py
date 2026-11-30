# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import socket
import struct
from typing import Any, Optional

import torch
from torch.distributed import Backend, ProcessGroup, Store

from vllm.distributed.device_communicators.cuda_communicator import CudaCommunicator
from vllm.distributed.parallel_state import (
    GroupCoordinator,
    TensorMetadata,
    _get_unique_name,
    _register_group,
    _split_tensor_dict,
)
from vllm.distributed.utils import (
    StatelessProcessGroup,
    stateless_destroy_torch_distributed_process_group,
    stateless_init_torch_distributed_process_group,
)
from vllm.logger import init_logger
from vllm.utils.import_utils import resolve_obj_by_qualname

logger = init_logger(__name__)

_PORTS_FMT = "!3I"


def _allocate_group_ports(
    key: str,
    host: str,
    coord_store: Store,
) -> tuple[list[int], list[socket.socket]]:
    """Bind 3 sockets and publish the ports to *coord_store*.

    Called by rank 0 only.  Returns ``(ports, sockets)`` with the
    sockets still open.
    """
    socks: list[socket.socket] = []
    ports: list[int] = []
    for _ in range(3):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.bind((host, 0))
        s.listen()
        socks.append(s)
        ports.append(s.getsockname()[1])
    coord_store.set(key, struct.pack(_PORTS_FMT, *ports))
    return ports, socks


def _fetch_group_ports(key: str, coord_store: Store) -> list[int]:
    """Read 3 ports published by rank 0 from *coord_store*.

    Blocks until the key is available.
    """
    return list(struct.unpack(_PORTS_FMT, coord_store.get(key)))


""" 这里的“无状态”，不是指这个类自己内部没有状态（它内部照样持有 Socket、TCPStore 和 NCCL 通信器句柄），
而是指它“不触碰、不依赖、也不污染 PyTorch torch.distributed 的模块级全局单例状态（即默认的 WORLD 组和
全局注册表 _world.pg_map）”。

要理解为什么要做这个东西，对比一下标准 PyTorch 分布式的设计局限就一目了然了：

1. 标准 GroupCoordinator（有全局状态）卡在哪里？
PyTorch 原生的 torch.distributed 是一个强依赖进程级全局单例的设计：

一个进程通常只能调用一次 torch.distributed.init_process_group()，一旦调完，全局 WORLD 组里有哪几张卡（比如 
GPU 0~7 共 8 个进程）就彻底焊死在 PyTorch 内部的 _world 全局变量里了。
后续无论是调 new_group 还是 split_group 创建子组，新组的成员都只能是全局 WORLD 组的子集，而且建组时全局所有
进程都必须同步参与。
这在动态场景下会直接卡死：
在线弹性扩缩容 / 容错恢复（Elastic EP）：8 张卡正在跑推理，流量激增想动态新加 8 张卡进来组成 16 卡的 EP 组；
或者某台机器故障想摘除重连。按标准 PyTorch 的机制，必须把原来正在跑的 8 张卡的全局 WORLD 组彻底销毁重建——一销毁，
连原本单机内好端端的 TP/PP 组也跟着一起陪葬，推理服务直接中断。
跨集群临时组网（如 RLHF 训推分离传权重）：训练进程池有自己的 WORLD 组，vLLM 推理进程池也有自己的 WORLD 组。两边
各自都已经调过 init_process_group 了，想把训练侧的某张卡和推理侧的几张卡临时拉进同一个通信组同步权重，标准 
PyTorch API 根本做不到。 """
class StatelessGroupCoordinator(GroupCoordinator):
    """
    A stateless version of the GroupCoordinator class in parallel_state,
    It will create CPU, device and TCPStore based communication groups
    that are independent of PyTorch's WORLD group. Hence,
    communication groups with a different set of participants GPUs
    can be created without destroying the existing ones.
    """

    def __init__(
        self,
        group_ranks: list[list[int]],
        local_rank: int,
        torch_distributed_backend: str | Backend,
        use_device_communicator: bool,
        coord_store: Store,
        use_message_queue_broadcaster: bool = False,
        group_name: str | None = None,
        host: str = "127.0.0.1",
        global_rank: int = 0,
        global_world_size: int = 1,
        use_all2all: bool = False,
    ):
        group_name = group_name or "anonymous"
        self.unique_name = _get_unique_name(group_name)
        _register_group(self)

        self.rank = global_rank
        self.local_rank = local_rank
        from vllm.distributed.parallel_state import _WORLD

        if _WORLD is not None:
            self.device_index = _WORLD.device_index
        else:
            assert local_rank >= 0, (
                "local_rank must be provided when creating the world group"
            )
            self.device_index = local_rank

        self_device_group = None
        self_cpu_group = None
        self_tcp_store_group = None

        """完全不调 torch.distributed.init_process_group 和 new_group，而是：
自己做端口协调  """
        from vllm.platforms import current_platform

        backend = str(torch_distributed_backend)
        self.backend = backend
        for idx, ranks in enumerate(group_ranks):
            if self.rank in ranks:
                self.ranks = ranks
                self.world_size = len(ranks)
                self.rank_in_group = ranks.index(self.rank)

                key = f"{group_name}_{idx}"
                if self.rank_in_group == 0:
                    ports, socks = _allocate_group_ports(
                        key,
                        host,
                        coord_store,
                    )
                else:
                    ports = _fetch_group_ports(key, coord_store)
                    socks = []
                device_port, cpu_port, tcp_store_port = ports

                """ 直接构造 C++ 底层通信对象：stateless_init_torch_distributed_process_group
                直接实例化 C++ 层的 TCPStore + ProcessGroupNCCL / ProcessGroupGloo，不往 PyTorch 的 
                _world.pg_map 全局字典里写任何东西。 """
                device_group = stateless_init_torch_distributed_process_group(
                    host=host,
                    port=device_port,
                    rank=self.rank_in_group,
                    world_size=self.world_size,
                    backend=backend,
                    group_name=f"{self.unique_name}_device",
                    listen_socket=socks[0] if socks else None,
                )
                cpu_group = stateless_init_torch_distributed_process_group(
                    host=host,
                    port=cpu_port,
                    rank=self.rank_in_group,
                    world_size=self.world_size,
                    backend="gloo",
                    group_name=f"{self.unique_name}_cpu",
                    listen_socket=socks[1] if socks else None,
                )
                """ 自带 tcp_store_group 替代高层 torch.distributed.* 调用：因为绕开了 _world.pg_map，PyTorch 很多高层函数
                （如 dist.broadcast、dist.get_process_group_ranks）内部查不到全局注册表会直接报错（你在 base_device_communicator.py 
                里看到的 is_stateless = _world.pg_map.get(cpu_group, None) is None 分支就是为此而设）。所以它额外建了一个基于纯 
                TCPStore 键值读写的 StatelessProcessGroup，把元数据广播、对象收发、barrier 全改走 tcp_store_group，而 GPU 张量
                直接走不依赖 PyTorch 全局状态的 CudaCommunicator（PyNcclCommunicator） """
                tcp_store_group = StatelessProcessGroup.create(
                    host=host,
                    port=tcp_store_port,
                    rank=self.rank_in_group,
                    world_size=self.world_size,
                    listen_socket=socks[2] if socks else None,
                )

                self_device_group = device_group
                self_cpu_group = cpu_group
                self_tcp_store_group = tcp_store_group

        assert self_cpu_group is not None
        assert self_device_group is not None
        assert self_tcp_store_group is not None

        self.cpu_group = self_cpu_group
        self.device_group = self_device_group
        self.tcp_store_group = self_tcp_store_group

        if current_platform.is_cuda_alike():
            visible_device_index = (
                current_platform.logical_device_id_to_visible_device_id(
                    self.device_index
                )
            )
            self.device = torch.device(f"cuda:{visible_device_index}")
        elif current_platform.is_xpu():
            self.device = torch.device(f"xpu:{self.device_index}")
        elif current_platform.is_out_of_tree():
            self.device = torch.device(
                f"{current_platform.device_name}:{self.device_index}"
            )
        else:
            self.device = torch.device("cpu")

        # [CUDA-COMM-DEEPDIVE: STEP03-STATELESS-COORDINATOR-INIT]
        # 明确结论：这是 `CudaCommunicator` 的第二个上游构造入口——专为 Elastic EP（弹性专家并行在线扩缩容）设计的无状态协调器！
        # 调用上下文：当开启 `enable_elastic_ep=True` 时，`initialize_model_parallel` 或在线扩缩容引擎通过 `_init_stateless_group`
        # 创建 `_DP`、`_EP`、`_EPLB` 组。为什么不用普通 `GroupCoordinator`？因为 PyTorch 默认全局 `WORLD` 组一旦初始化就焊死了参与进程集合，
        # 无法在不销毁整个集群的情况下动态增删 GPU 节点；而 `StatelessGroupCoordinator` 独立绑定了 3 个临时 TCP 监听端口，分别构建：
        #   1) `self.device_group`：无状态 `ProcessGroupNCCL`；
        #   2) `self.cpu_group`：无状态 `ProcessGroupGloo`；
        #   3) `self.tcp_store_group`：纯 Python `TCPStore` 封装的 `StatelessProcessGroup`。
        # 注意下方调用 `CudaCommunicator` 时比普通 `GroupCoordinator` 多传了三个关键参数：
        #   - `global_ranks=self.ranks` 与 `global_world_size=global_world_size`：因为无状态 `cpu_group` 不在 PyTorch 全局 `_world.pg_map` 注册表中，
        #     父类 `DeviceCommunicatorBase.__init__` 无法调 `dist.get_process_group_ranks()` 反查全局 rank，必须显式传入（见 `STEP05`）；
        #   - `tcp_store_group=self.tcp_store_group`：传给 `PyNcclCommunicator` 和 `All2AllManager` 替代 Gloo 做轻量级 TCP 元数据与 `ncclUniqueId` 交换！
        self.use_device_communicator = use_device_communicator
        self.device_communicator = None
        if use_device_communicator and self.world_size > 1:
            device_comm_cls = resolve_obj_by_qualname(
                current_platform.get_device_communicator_cls()
            )
            assert device_comm_cls == CudaCommunicator
            self.device_communicator = CudaCommunicator(
                cpu_group=self.cpu_group,
                device=self.device,
                device_group=self.device_group,
                unique_name=self.unique_name,
                global_ranks=self.ranks,
                global_world_size=global_world_size,
                tcp_store_group=self.tcp_store_group,
                use_all2all=use_all2all,
            )

        self.mq_broadcaster = None

        self.use_custom_op_call = (
            current_platform.is_cuda_alike() or current_platform.is_tpu()
        )
        self.use_cpu_custom_send_recv = False

    def destroy(self):
        if self.device_communicator:
            self.device_communicator.destroy()
        if self.device_group:
            stateless_destroy_torch_distributed_process_group(self.device_group)
        if self.cpu_group:
            stateless_destroy_torch_distributed_process_group(self.cpu_group)

    def size(self) -> int:
        """Return the world size of this group."""
        return self.world_size

    def broadcast(self, input_: torch.Tensor, src: int = 0):
        if self.world_size == 1:
            return input_

        if self.device_communicator and input_.is_cuda:
            return self.device_communicator.broadcast(input_, src)
        else:
            return self.tcp_store_group.broadcast(input_, src)

    def broadcast_object(self, obj=None, src: int = 0):
        if self.world_size == 1:
            return obj
        return self.tcp_store_group.broadcast_obj(obj, src)

    def broadcast_object_list(
        self, obj_list: list[Any], src: int = 0, group: ProcessGroup | None = None
    ):
        assert src < self.world_size

        if self.world_size == 1:
            return obj_list

        if self.rank_in_group == src:
            for obj in obj_list:
                self.tcp_store_group.broadcast_obj(obj, src)
        else:
            for i in range(len(obj_list)):
                obj_list[i] = self.tcp_store_group.broadcast_obj(None, src)

        return obj_list

    def broadcast_tensor_dict(
        self,
        tensor_dict: dict[str, torch.Tensor | Any] | None = None,
        src: int = 0,
        group: ProcessGroup | None = None,
        metadata_group: ProcessGroup | None = None,
    ) -> dict[str, torch.Tensor | Any] | None:
        # 无状态进程组下的混合字典广播实现，用于在弹性扩缩容等不依赖全局 WORLD 组的场景下同步元数据与张量。
        # 整体同样复用 _split_tensor_dict 拆分结构，但控制面改走独立 TCPStore（tcp_store_group），CUDA 张量改走 PyNCCL（device_communicator.broadcast）。
        if self.world_size == 1:
            return tensor_dict

        if self.rank_in_group == src:
            assert isinstance(tensor_dict, dict), (
                f"Expecting a dictionary, got {type(tensor_dict)}"
            )
            metadata_list, tensor_list = _split_tensor_dict(tensor_dict)
        else:
            metadata_list = None
            tensor_list = []

        # 通过 TCPStore 向组内所有成员广播拆出的元数据列表，非源进程据此预分配空张量并记录到 tensor_list 中。
        recv_metadata_list: list[tuple[str, Any]] = self.tcp_store_group.broadcast_obj(
            metadata_list, src
        )

        if self.rank_in_group != src:
            tensor_dict = {}
            for key, value in recv_metadata_list:
                if isinstance(value, TensorMetadata):
                    tensor = torch.empty(
                        value.size, dtype=value.dtype, device=value.device
                    )
                    tensor_list.append(tensor)
                    tensor_dict[key] = tensor
                else:
                    tensor_dict[key] = value

        # 按与 metadata_list 一致的顺序逐个广播非空张量：CUDA 张量直接走 PyNCCL 设备流广播，CPU 张量走 TCPStore 广播。
        for tensor in tensor_list:
            if tensor.numel() == 0:
                continue
            if self.device_communicator and tensor.is_cuda:
                tensor.copy_(self.device_communicator.broadcast(tensor, src))
            else:
                tensor.copy_(self.tcp_store_group.broadcast(tensor, src))

        return tensor_dict

    def send_object(self, obj, dst: int) -> None:
        assert dst < self.world_size
        assert dst != self.rank_in_group
        self.tcp_store_group.send_obj(obj, dst)

    def recv_object(self, src: int):
        assert src < self.world_size
        assert src != self.rank_in_group
        return self.tcp_store_group.recv_obj(src)

    def send_tensor_dict(
        self,
        tensor_dict: dict[str, torch.Tensor | Any],
        dst: int | None = None,
        all_gather_group: Optional["GroupCoordinator"] = None,
        all_gather_tensors: dict[str, bool] | None = None,
    ) -> dict[str, torch.Tensor | Any] | None:
        # 无状态进程组下的点对点字典发送：调用 _split_tensor_dict 拆分后，元数据经 TCPStore 发送，CUDA 张量经 PyNCCL 点对点发送。
        if self.world_size == 1:
            return tensor_dict

        if dst is None:
            dst = (self.rank_in_group + 1) % self.world_size
        assert dst < self.world_size

        metadata_list, tensor_list = _split_tensor_dict(tensor_dict)
        self.tcp_store_group.send_obj(metadata_list, dst)

        for tensor in tensor_list:
            if tensor.numel() == 0:
                continue
            if self.device_communicator and tensor.is_cuda:
                self.device_communicator.send(tensor, dst)
            else:
                self.tcp_store_group.send(tensor, dst)

        return None

    def recv_tensor_dict(
        self,
        src: int | None = None,
        all_gather_group: Optional["GroupCoordinator"] = None,
        all_gather_tensors: dict[str, bool] | None = None,
    ) -> dict[str, torch.Tensor | Any] | None:
        # 无状态进程组下的点对点字典接收：先从 TCPStore 接收 metadata_list，再按 TensorMetadata 分配并接收各非空张量。
        if self.world_size == 1:
            return None

        if src is None:
            src = (self.rank_in_group - 1) % self.world_size
        assert src < self.world_size

        recv_metadata_list = self.tcp_store_group.recv_obj(src)
        tensor_dict = {}
        for key, value in recv_metadata_list:
            if isinstance(value, TensorMetadata):
                tensor = torch.empty(value.size, dtype=value.dtype, device=value.device)
                if tensor.numel() > 0:
                    if self.device_communicator and tensor.is_cuda:
                        tensor = self.device_communicator.recv(
                            tensor.size(), tensor.dtype, src
                        )
                    else:
                        tensor = self.tcp_store_group.recv(tensor, src)
                tensor_dict[key] = tensor
            else:
                tensor_dict[key] = value
        return tensor_dict

    def barrier(self):
        self.tcp_store_group.barrier()

    def gather(
        self, input_: torch.Tensor, dst: int = 0, dim: int = -1
    ) -> torch.Tensor | None:
        if self.world_size == 1:
            return input_

        if self.device_communicator is None:
            raise ValueError("No device communicator found")

        if self.rank_in_group == dst:
            gathered_list = [torch.empty_like(input_) for _ in range(self.world_size)]
            gathered_list[self.rank_in_group] = input_
            for src_rank in range(self.world_size):
                if src_rank != self.rank_in_group:
                    gathered_list[src_rank] = self.device_communicator.recv(
                        input_.size(), input_.dtype, src_rank
                    )
            return torch.cat(gathered_list, dim=dim)
        else:
            self.device_communicator.send(input_, dst)
            return None
