# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import inspect
from collections.abc import Callable
from functools import wraps

from vllm.distributed.kv_transfer import (
    get_kv_transfer_group,
    has_kv_transfer_group,
    is_v1_kv_transfer_group,
)
from vllm.utils.torch_utils import _resolve_layer_name


def maybe_transfer_kv_layer(func: Callable) -> Callable:
    """Decorator that handles KV layer transfer prior and after execution of
    an attention layer, if enabled. Otherwise, the wrapper is a no-op.

    On entry: waits for the KV layer from the connector.
    On exit: saves the KV layer to the connector.
    """
    # 包裹底层注意力自定义算子（如 unified_attention / mla_forward）的逐层 KV 传输拦截装饰器。
    # 在装饰器定义期一次性反射解析被装饰函数的参数列表，定位 layer_name 所在的位置参数下标，避免运行期每层反射开销。
    # Import at runtime to avoid circular dependency
    from vllm.model_executor.layers.attention.attention import get_attention_context

    # Inspect the signature ONCE when the decorator is applied.
    sig = inspect.signature(func)
    param_names = list(sig.parameters.keys())

    # Find the index of 'layer_name' parameter.
    try:
        layer_name_index = param_names.index("layer_name")
    except ValueError as e:
        raise TypeError(
            f"Function {func.__name__} must have a 'layer_name' parameter"
        ) from e

    @wraps(func)
    def wrapper(*args, **kwargs):
        # 未启用 V1 KVConnector 时直接透传执行原注意力核函数。
        if not has_kv_transfer_group() or not is_v1_kv_transfer_group():
            return func(*args, **kwargs)

        layer_name = _resolve_layer_name(args[layer_name_index])

        # Extract attention context (metadata, layer, kv_cache, layer_slot_mapping)
        # 从全局前向注意力上下文提取本层的 AttentionMetadata 与 Paged KV Cache 张量；若处于编译预热等无元数据阶段则直接执行原算子。
        attn_metadata, _, kv_cache, _ = get_attention_context(layer_name)
        connector = get_kv_transfer_group()
        if attn_metadata is None or not connector.has_connector_metadata():
            return func(*args, **kwargs)

        # Wait for KV layer on entry
        # 1. 进入注意力计算前：等待当前层的外部/远端 KV 加载就绪（支持逐层流水线加载的连接器在此插入 CUDA Stream 事件等待）。
        connector.wait_for_layer_load(layer_name)

        # Execute the function
        # 2. 执行当前层的 KV 写入（reshape_and_cache）与注意力前向计算。
        result = func(*args, **kwargs)

        # Save KV cache layer on exit
        # 3. 当前层新 KV 已写入 kv_cache 后：立即触发本层 KV 异步保存/流式推送（使本层 RDMA/DMA 传输可与下一层模型计算重叠）。
        connector.save_kv_layer(layer_name, kv_cache, attn_metadata)

        return result

    return wrapper
