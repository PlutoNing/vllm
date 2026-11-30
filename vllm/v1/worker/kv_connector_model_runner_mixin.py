# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Define KV connector functionality mixin for model runners.
"""

# GPU / TPU 模型执行器（ModelRunner）对接 Worker 侧 KVConnector 的生命周期编排混入类。
# 负责在每步 execute_model 中严格按顺序串联：
#   bind_connector_metadata -> (同步模式下) start_load_kv -> 模型前向 (内部注意力层触发 wait_for_layer_load / save_kv_layer)
#   -> (异步模式下) start_load_kv -> wait_for_save -> get_transfer_results / build_connector_worker_meta -> clear_connector_metadata。

from collections.abc import Generator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from typing import TYPE_CHECKING

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer import get_kv_transfer_group, has_kv_transfer_group
from vllm.distributed.kv_transfer.kv_connector.base import KVConnectorBase
from vllm.forward_context import get_forward_context, set_forward_context
from vllm.v1.outputs import (
    KVConnectorOutput,
    ModelRunnerOutput,
)

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput


# Defined as a kv connector functionality mixin for ModelRunner (GPU, TPU)
class KVConnectorModelRunnerMixin:
    @staticmethod
    def kv_connector_no_forward(
        scheduler_output: "SchedulerOutput", vllm_config: VllmConfig
    ) -> ModelRunnerOutput:
        # 当本步没有需要上 GPU 计算的活跃请求（total_num_scheduled_tokens == 0），但仍有在途异步 KV 收发或推送任务需要推进和轮询完成状态时，
        # 由 GPUModelRunner.execute_model 调用的空前向路径：绑定元数据、触发异步加载提交并收集完成结果返回给 Scheduler（跳过 wait_for_save）。
        # KV send/recv even if no work to do.
        with (
            set_forward_context(None, vllm_config),
            KVConnectorModelRunnerMixin._get_kv_connector_output(
                scheduler_output, wait_for_save=False
            ) as kv_connector_output,
        ):
            pass

        return ModelRunnerOutput.with_kv_conn_output_only(kv_connector_output)

    @staticmethod
    def maybe_get_kv_connector_output(
        scheduler_output: "SchedulerOutput",
        defer_finalize: bool = False,
    ) -> AbstractContextManager[KVConnectorOutput | None]:
        # 模型执行器进入主前向计算时包裹的上下文入口：未启用 KVConnector 时返回零开销 nullcontext()；
        # 当开启投机解码（如 EAGLE/MTP）需要在主模型跑完后继续跑草稿模型并一并写出草稿层 KV 时，传入 defer_finalize=True 推迟 wait_for_save 与清理。
        return (
            KVConnectorModelRunnerMixin._get_kv_connector_output(
                scheduler_output, defer_finalize=defer_finalize
            )
            if has_kv_transfer_group()
            else nullcontext()
        )

    @staticmethod
    def finalize_kv_connector() -> None:
        """Finalize the KV connector: wait_for_save and clear metadata.

        Call after draft model forward when defer_finalize=True was used.
        """
        # 配合上方 defer_finalize=True 使用：在草稿模型（Draft Model）前向也执行完毕后，统一触发 wait_for_save 并清理本步连接器元数据。
        if has_kv_transfer_group():
            kv_connector = get_kv_transfer_group()
            kv_connector.wait_for_save()
            kv_connector.clear_connector_metadata()

    # This context manager must be used within an active forward context.
    # It encapsulates the entire KV connector lifecycle within execute_model
    @staticmethod
    @contextmanager
    def _get_kv_connector_output(
        scheduler_output: "SchedulerOutput",
        wait_for_save: bool = True,
        defer_finalize: bool = False,
    ) -> Generator[KVConnectorOutput, None, None]:
        # 核心单步执行上下文：管理 Worker 连接器在单次模型前向计算前后的完整状态流转与结果打包。
        output = KVConnectorOutput()

        # Update KVConnector with the KVConnector metadata forward().
        kv_connector = get_kv_transfer_group()
        assert isinstance(kv_connector, KVConnectorBase)
        assert scheduler_output.kv_connector_metadata is not None
        kv_connector.bind_connector_metadata(scheduler_output.kv_connector_metadata)

        # Start this step's KV loads, ordered after any in-flight KV block
        # zeroing. Sync loads feed this step's forward so must precede it;
        # otherwise start (async) loads after the forward launch, keeping
        # their host-side submission cost off the critical path.
        # 同步加载 vs 异步加载的提交时机编排：
        #   - 若本步存在同步加载请求（has_sync_kv_loads 为真，如 ExampleConnector 返回 is_async=False）：本步前向马上要读这批块，必须在 yield 前先调用 start_load_kv；
        #   - 若全部为跨步异步加载（如 PD 分离 Decode 端或 CPU 卸载返回 is_async=True，请求当前处于挂起态不参与本步前向）：
        #     将 start_load_kv 推迟到 finally 块（即主模型全部 CUDA Kernel 已经异步压入计算流之后）再调用，让 GPU 边跑前向计算、CPU 边组装并提交异步 DMA/RDMA 拷贝。
        start_after_forward = not scheduler_output.has_sync_kv_loads
        if not start_after_forward:
            kv_connector.start_load_kv(get_forward_context())
        try:
            yield output
        finally:
            if start_after_forward:
                kv_connector.start_load_kv(get_forward_context())
            if wait_for_save and not defer_finalize:
                kv_connector.wait_for_save()

            # 非阻塞轮询本步已完成的异步发送/接收请求 ID、错误块号、统计指标、KV 事件及自定义 Worker 元数据，装入 KVConnectorOutput 随结果返回。
            transfer_results = kv_connector.get_transfer_results(
                scheduler_output.finished_req_ids
            )
            output.finished_sending = transfer_results.finished_sending
            output.finished_recving = transfer_results.finished_recving
            output.failed_recving = transfer_results.failed_recving
            output.invalid_block_ids = kv_connector.get_block_ids_with_load_errors()

            output.kv_connector_stats = kv_connector.get_kv_connector_stats()
            output.kv_cache_events = kv_connector.get_kv_connector_kv_cache_events()
            output.kv_connector_worker_meta = kv_connector.build_connector_worker_meta()

            if not defer_finalize:
                kv_connector.clear_connector_metadata()
