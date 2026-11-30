# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# KV Cache 跨实例传输与分层卸载（kv_transfer）子系统顶层入口。
# 主要覆盖三大核心场景：
#   1. PD 分离（Prefill-Decode Disaggregation）：Prefill 实例算完提示词后，通过 RDMA / NVLink（如 NIXL、Mooncake、MoRIIO）将 KV Cache 异步传给 Decode 实例；
#   2. KV Cache 分层卸载（Offloading）：将 GPU 显存中暂不活跃或即将淘汰的 KV 块异步换出到主机锁页内存（Pinned CPU Memory）、本地 NVMe 磁盘或远端存储（如 SimpleCPUOffloadConnector、OffloadingConnector）；
#   3. 跨实例前缀共享：多个独立推理实例通过共享二级缓存池复用已计算的公共前缀 KV，避免重复 Prefill 计算。
# 注意：本包导出的全局状态函数（get_kv_transfer_group 等）仅供 Worker 进程内部使用；Scheduler 进程不走此全局单例，而是由 Scheduler 自身直接持有 role=SCHEDULER 的连接器实例。

from vllm.distributed.kv_transfer.kv_transfer_state import (
    KVConnectorBaseType,
    ensure_kv_transfer_initialized,
    ensure_kv_transfer_shutdown,
    get_kv_transfer_group,
    has_kv_transfer_group,
    is_v1_kv_transfer_group,
)

__all__ = [
    "get_kv_transfer_group",
    "has_kv_transfer_group",
    "is_v1_kv_transfer_group",
    "ensure_kv_transfer_initialized",
    "ensure_kv_transfer_shutdown",
    "KVConnectorBaseType",
]
