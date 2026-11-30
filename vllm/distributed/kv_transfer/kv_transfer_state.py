# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import TYPE_CHECKING

from vllm.distributed.kv_transfer.kv_connector.base import KVConnectorBaseType
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1 import (
    KVConnectorBase_V1,
    KVConnectorRole,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig

# Worker 进程内的模块级全局 KVConnector 单例（role=KVConnectorRole.WORKER）。
# 之所以做成模块级全局变量而非层构造函数参数，是为了让深埋在模型结构内部的各注意力层（maybe_transfer_kv_layer）
# 和模型执行器（KVConnectorModelRunnerMixin）无需逐层透传对象引用即可直接获取本卡连接器。
_KV_CONNECTOR_AGENT: KVConnectorBaseType | None = None


def get_kv_transfer_group() -> KVConnectorBaseType:
    # 获取当前 Worker 进程已初始化的 KVConnector 实例；若未开启 KV 传输或尚未初始化则触发断言失败。
    # 上游调用方包括 GPUWorker、KVConnectorModelRunnerMixin 以及注意力层装饰器 maybe_transfer_kv_layer。
    assert _KV_CONNECTOR_AGENT is not None, (
        "disaggregated KV cache transfer parallel group is not initialized"
    )
    return _KV_CONNECTOR_AGENT


def has_kv_transfer_group() -> bool:
    # 检查当前 Worker 进程是否启用了 KVConnector（未开启 KV 传输时普通单机/多卡推理在热路径上凭此布尔判断零开销跳过）。
    return _KV_CONNECTOR_AGENT is not None


def is_v1_kv_transfer_group(connector: KVConnectorBaseType | None = None) -> bool:
    """Check if the KV connector is the v1 connector.
    If the argument is None, it will check the global KV connector

    Args:
        connector: The KV connector to check. If None, it will check the
            global KV connector.

    Note:
        This function will no-longer be needed after the v1 KV connector
        becomes the default.
    """
    # 判断指定连接器（默认取全局 Worker 单例）是否为 V1 架构连接器 KVConnectorBase_V1。
    if connector is None:
        connector = _KV_CONNECTOR_AGENT

    if connector is None:
        return False

    return isinstance(connector, KVConnectorBase_V1)


def _sync_engine_id_across_tp(vllm_config: "VllmConfig") -> None:
    """Broadcast engine_id from TP rank 0 so all workers in a
    multi-node TP group share the same value.

    When PP is enabled, also broadcast across PP ranks so all workers in
    the same model-parallel engine share the same value.
    """
    # 在多卡/多机模型并行（TP / PP）启动 Worker 连接器前，将全局 0 号卡生成的随机 engine_id UUID 广播给同一引擎实例内的所有 Worker。
    # 动机：多机启动时不同节点进程解析配置如果各自独立生成了随机 UUID，PD 分离对端路由和握手注册表会把同一个多机实例的不同分片误认为多个独立引擎；
    # 先沿 TP 组从 src=0 广播，再在 PP > 1 时沿 PP 组从 src=0 广播，可覆盖完整的 TP x PP 二维网格，保证全组 engine_id 严格一致。
    from vllm.distributed.parallel_state import (
        get_pp_group,
        get_tp_group,
    )

    assert vllm_config.kv_transfer_config is not None
    synced_id = get_tp_group().broadcast_object(
        vllm_config.kv_transfer_config.engine_id, src=0
    )
    if vllm_config.parallel_config.pipeline_parallel_size > 1:
        synced_id = get_pp_group().broadcast_object(synced_id, src=0)
    vllm_config.kv_transfer_config.engine_id = synced_id


def ensure_kv_transfer_initialized(
    vllm_config: "VllmConfig", kv_cache_config: "KVCacheConfig"
) -> None:
    """
    Initialize KV cache transfer parallel group.
    """
    # 由 GPUWorker.initialize_from_config 在确定好本卡 KVCacheConfig（物理块数量与各层分组布局）后、正式分配注册显存张量前调用，
    # 幂等创建当前 Worker 进程的 KVConnector 实例（role=KVConnectorRole.WORKER）。
    global _KV_CONNECTOR_AGENT

    if _KV_CONNECTOR_AGENT is not None:
        return

    kv_transfer_config = vllm_config.kv_transfer_config
    if kv_transfer_config is not None and kv_transfer_config.is_kv_transfer_instance:
        # NIXL P/D requires an interleave_size equal to block_size.
        # 若开启了 Decode Context Parallel (DCP) 且配合 NIXL PD 分离，先将跨卡 token 交错粒度对齐到物理块大小，以便按整块连续 RDMA 搬运。
        vllm_config.adjust_dcp_kv_cache_interleave_size(kv_cache_config)
        # 同步全引擎统一的 engine_id 后，通过工厂构造 WORKER 角色连接器。
        _sync_engine_id_across_tp(vllm_config)

        _KV_CONNECTOR_AGENT = KVConnectorFactory.create_connector(
            config=vllm_config,
            role=KVConnectorRole.WORKER,
            kv_cache_config=kv_cache_config,
        )


def ensure_kv_transfer_shutdown() -> None:
    # 由 GPUWorker.shutdown 在进程退出阶段调用，排空在途异步 DMA / RDMA 传输并释放全局连接器资源。
    global _KV_CONNECTOR_AGENT
    if _KV_CONNECTOR_AGENT is not None:
        _KV_CONNECTOR_AGENT.shutdown()
        _KV_CONNECTOR_AGENT = None
