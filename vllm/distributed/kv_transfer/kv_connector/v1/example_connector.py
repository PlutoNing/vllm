# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# KVConnectorBase_V1 的最小完整参考实现（基于本地/共享文件系统 safetensors 同步读写 KV Cache）。
# 阅读价值：剥离了复杂的异步 CUDA Stream、RDMA 队列与引用计数细节，最直观地展示了 V1 连接器的一整套端到端闭环：
#   1. Scheduler 侧：get_num_new_matched_tokens 查盘报告命中数（同步模式 is_async=False） -> update_state_after_alloc 登记需加载请求 ->
#      build_connector_meta 将逻辑 token 与物理 block_ids 换算成逐 token 物理槽位索引 slot_mapping 装入元数据下发给 Worker；
#   2. Worker 侧：forward 前在 start_load_kv 中按 slot_mapping 将 safetensors 文件注入各注意力层 Paged KV 显存（区分 MLA 与标准 MHA/GQA 索引方式）；
#      forward 途中每层跑完后由装饰器回调 save_kv_layer 按 slot_mapping 从 Paged KV 显存抽出本请求的 KV 保存为 safetensors 文件。

import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import safetensors
import torch

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.attention.mla_attention import MLACommonMetadata
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.utils.hashing import safe_hash
from vllm.v1.attention.backend import AttentionMetadata
from vllm.v1.core.sched.output import SchedulerOutput

if TYPE_CHECKING:
    from vllm.forward_context import ForwardContext
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

logger = init_logger(__name__)


# 单个请求从 Scheduler 传递给 Worker 的加载/保存描述条目。
@dataclass
class ReqMeta:
    # Request tokens
    token_ids: torch.Tensor
    # Slot mappings, should have the same length as token_ids
    slot_mapping: torch.Tensor
    # Is store or load
    is_store: bool
    mm_hashes: list[str]

    @staticmethod
    def make_meta(
        token_ids: list[int],
        block_ids: list[int],
        block_size: int,
        is_store: bool,
        mm_hashes: list[str],
    ) -> "ReqMeta":
        # 将请求的离散物理块号列表 block_ids 展开为一维的全局物理 token 槽位映射向量 slot_mapping。
        # 边界对齐算账（以 len(token_ids)=35, block_size=16, block_ids=[5, 12, 3] 为例）：
        #   1. 调用 align_to_block_size(35, 16) = (35 - 1) // 16 * 16 = 32（严格留出至少最后 1 个完整块边界后的尾部 token 交给模型算出首个采样 logits）；
        #   2. 二维广播计算每个块内各位置的全局槽位号：[[0..15]] + [[5*16], [12*16], [3*16]] -> 展平后截取前 32 个槽位 [80..95, 192..207]，
        #      后续 Worker 即可直接用 slot_mapping // 16 还原物理块号、用 slot_mapping % 16 还原块内偏移。
        valid_num_tokens = align_to_block_size(len(token_ids), block_size)
        token_ids_tensor = torch.tensor(token_ids)[:valid_num_tokens]
        block_ids_tensor = torch.tensor(block_ids)
        num_blocks = block_ids_tensor.shape[0]
        block_offsets = torch.arange(0, block_size)
        slot_mapping = (
            block_offsets.reshape((1, block_size))
            + block_ids_tensor.reshape((num_blocks, 1)) * block_size
        )
        slot_mapping = slot_mapping.flatten()[:valid_num_tokens]
        return ReqMeta(
            token_ids=token_ids_tensor,
            slot_mapping=slot_mapping,
            is_store=is_store,
            mm_hashes=mm_hashes,
        )


# Scheduler -> Worker 单步批量传输指令包。
@dataclass
class ExampleConnectorMetadata(KVConnectorMetadata):
    requests: list[ReqMeta] = field(default_factory=list)

    def add_request(
        self,
        token_ids: list[int],
        block_ids: list[int],
        block_size: int,
        is_store: bool,
        mm_hashes: list[str],
    ) -> None:
        self.requests.append(
            ReqMeta.make_meta(token_ids, block_ids, block_size, is_store, mm_hashes)
        )


class ExampleConnector(KVConnectorBase_V1):
    # NOTE: This is Simple debug implementation of the KV connector.
    # It save / load the KV cache to / from the disk.
    # It does extra work which will overwrite the existing prefix-cache in GPU
    # - to remove the overhead, need to add some "mask" in the ReqMeta class

    def __init__(
        self,
        vllm_config: "VllmConfig",
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig",
    ):
        # 同时服务 SCHEDULER 与 WORKER 两种角色：记录物理块大小与磁盘共享目录路径（默认 "/tmp"，多卡/PD 分离实验可通过 shared_storage_path 指定共享挂载目录）。
        super().__init__(
            vllm_config=vllm_config,
            role=role,
            kv_cache_config=kv_cache_config,
        )
        self._block_size = vllm_config.cache_config.block_size
        self._requests_need_load: dict[str, Request] = {}
        self._storage_path = self._kv_transfer_config.get_from_extra_config(
            "shared_storage_path", "/tmp"
        )
        logger.info(self._kv_transfer_config)
        logger.info("Shared storage path is %s", self._storage_path)

    def start_load_kv(self, forward_context: "ForwardContext", **kwargs: Any) -> None:
        """Start loading the KV cache from the connector buffer to vLLM's
        paged KV buffer.

        Args:
            forward_context (ForwardContext): the forward context.
            **kwargs: additional arguments for the load operation

        Note:
            The number of elements in kv_caches and layer_names should be
            the same.
        """
        # Worker 侧同步加载入口：由于 get_num_new_matched_tokens 返回了 is_async=False（令 SchedulerOutput.has_sync_kv_loads=True），
        # 本方法会在本步模型 forward() 启动之前由 KVConnectorModelRunnerMixin 调用，一次性将所有命中请求的全部注意力层 KV 从磁盘读入并写进 Paged KV 显存。

        def inject_kv_into_layer(
            dst_kv_cache_layer: torch.Tensor,
            src_kv_cache: torch.Tensor,
            slot_mapping: torch.Tensor,
            attn_metadata: AttentionMetadata,
        ) -> None:
            """Inject the KV cache into the layer.

            Args:
                dst_kv_cache_layer (torch.Tensor): the destination KV cache layer,
                    a standardized [B, H, N, C] per-layer view (H == 1 for MLA).
                src_kv_cache (torch.Tensor): the source KV cache.
                slot_mapping (torch.Tensor): the slot mapping. In shape
                    [num_tokens].
            """
            # 将连续排列的源张量 src_kv_cache 按 slot_mapping 散列写回当前层的标准化 Paged KV 视图 [num_blocks, H_or_2, block_size, D]：
            #   - DeepSeek MLA 架构（H == 1）：将前三维展平为 [num_blocks * block_size, C] 后直接用一维全局槽位 slot_mapping 索引写入；
            #   - 标准 MHA/GQA 架构：通过整除与取模拆出物理块下标 block_idxs 与块内位置 offsets，用高级索引写入所有 KV 头（第 1 维 :）。
            # Deliberate bulk transfers in this reference connector.
            with gpu_sync_allowed():
                slot_mapping = slot_mapping.to(
                    dst_kv_cache_layer.device, non_blocking=True
                )
            if isinstance(attn_metadata, MLACommonMetadata):
                # [B, 1, N, C] -> [B * N, C]; slot_mapping indexes B * N slots.
                dst_kv_cache_layer = dst_kv_cache_layer.reshape(
                    -1, dst_kv_cache_layer.shape[-1]
                )
                dst_kv_cache_layer[slot_mapping, ...] = src_kv_cache
            else:
                block_idxs = slot_mapping // self._block_size
                offsets = slot_mapping % self._block_size
                dst_kv_cache_layer[block_idxs, :, offsets] = src_kv_cache

        # Get the metadata
        metadata: KVConnectorMetadata = self._get_connector_metadata()
        assert isinstance(metadata, ExampleConnectorMetadata)

        attn_metadata = forward_context.attn_metadata
        if attn_metadata is None:
            logger.warning("In connector.start_load_kv, but the attn_metadata is None")
            return

        # Load the KV for each request each layer
        # 遍历本步所有需要加载的请求（跳过 is_store=True 的保存请求），扫描 forward_context.no_compile_layers 中持有 kv_cache 的注意力层逐层加载注入。
        for request in metadata.requests:
            if request.is_store:
                continue
            logger.info(
                "Inject KV cache of %d tokens to the paged memory",
                len(request.slot_mapping),
            )
            for layer_name in forward_context.no_compile_layers:
                layer = forward_context.no_compile_layers[layer_name]

                # Only process layers that have kv_cache
                # attribute (attention layers) Skip non-attention
                # layers like FusedMoEFactory/MLP etc.
                kv_cache_layer = getattr(layer, "kv_cache", None)
                if kv_cache_layer is None:
                    continue

                filename = self._generate_filename_debug(
                    layer_name, request.token_ids, request.mm_hashes
                )
                # Deliberate bulk load in this reference connector.
                with gpu_sync_allowed():
                    kv_cache_cpu = safetensors.torch.load_file(filename)["kv_cache"]
                    kv_cache = kv_cache_cpu.to(kv_cache_layer.device, non_blocking=True)
                if isinstance(attn_metadata, dict):
                    inject_kv_into_layer(
                        kv_cache_layer,
                        kv_cache,
                        request.slot_mapping,
                        attn_metadata[layer_name],
                    )

    def wait_for_layer_load(self, layer_name: str) -> None:
        """Blocking until the KV for a specific layer is loaded into vLLM's
        paged buffer.

        This interface will be useful for layer-by-layer pipelining.

        Args:
            layer_name: the name of that layer
        """
        # 因为上方 start_load_kv 已在同一个默认 CUDA Stream 上同步提交了全部层的拷贝，进入单层时自然保序就绪，无需额外等待。
        return

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: AttentionMetadata,
        **kwargs: Any,
    ) -> None:
        """Start saving the KV cache of the layer from vLLM's paged buffer
        to the connector.

        Args:
            layer_name (str): the name of the layer.
            kv_layer (torch.Tensor): the paged KV buffer of the current
                layer in vLLM.
            attn_metadata (AttentionMetadata): the attention metadata.
            **kwargs: additional arguments for the save operation.
        """
        # Worker 侧逐层保存入口：由注意力层装饰器 maybe_transfer_kv_layer 在第 layer_name 层前向刚算完后调用，
        # 对所有标记了 is_store=True 的请求按 slot_mapping 聚集提取刚写入的 KV 切片并同步落盘为 safetensors 文件。

        def extract_kv_from_layer(
            layer: torch.Tensor,
            slot_mapping: torch.Tensor,
        ) -> torch.Tensor:
            """Extract the KV cache from the layer.

            The layer is a standardized [B, H, N, C] per-layer view (H == 1 for MLA).
            """
            # 与上方 inject_kv_into_layer 完全对称的逆向提取逻辑。
            # Deliberate bulk transfer in this reference connector.
            with gpu_sync_allowed():
                slot_mapping = slot_mapping.to(layer.device, non_blocking=True)
            if isinstance(attn_metadata, MLACommonMetadata):
                # [B, 1, N, C] -> [B * N, C]; slot_mapping indexes B * N slots.
                return layer.reshape(-1, layer.shape[-1])[slot_mapping, ...]
            block_idxs = slot_mapping // self._block_size
            offsets = slot_mapping % self._block_size
            return layer[block_idxs, :, offsets]

        connector_metadata = self._get_connector_metadata()
        assert isinstance(connector_metadata, ExampleConnectorMetadata)
        for request in connector_metadata.requests:
            if request.is_store:
                filename = self._generate_filename_debug(
                    layer_name, request.token_ids, request.mm_hashes
                )
                kv_cache = extract_kv_from_layer(kv_layer, request.slot_mapping)
                with gpu_sync_allowed():
                    tensors = {"kv_cache": kv_cache.detach().cpu()}
                safetensors.torch.save_file(tensors, filename)

    def wait_for_save(self):
        return

    def get_num_new_matched_tokens(
        self,
        request: "Request",
        num_computed_tokens: int,
    ) -> tuple[int | None, bool]:
        """
        Get number of new tokens that can be loaded from the
        external KV cache beyond the num_computed_tokens.

        Args:
            request (Request): the request object.
            num_computed_tokens (int): the number of locally
                computed tokens for this request

        Returns:
            the number of tokens that can be loaded from the
            external KV cache beyond what is already computed.
        """
        # Scheduler 侧命中探测：检查去除末尾至少 1 个待计算 token 并向下对齐到物理块整数倍后的前缀哈希目录是否存在于磁盘；
        # 命中时返回 (磁盘总命中数 - 本地 GPU 已命中数, False)，其中第二个返回值 False 表示采用本步前向内同步加载模式。
        # NOTE: in this debug implementation, we assume that the prompt is
        # cached_prompt + newly_generated_single_token
        # Therefore, we use prompt_token_ids[:-1] to determine the folder name

        # NOTE: in current v1 scheduler, the num_computed_tokens is aligned
        # with the block granularity. And it expects the returned blocks and
        # num_computed_tokens to also be aligned with the block granularity.
        if not self._found_match_for_request(request):
            return 0, False

        logger.info("External Cache Hit!")

        # Now, first num_tokens_to_check tokens are hit, we need to prepare
        # the metadata for the worker connector to correctly load the KV
        token_ids = request.prompt_token_ids or []
        num_tokens_to_check = align_to_block_size(len(token_ids) - 1, self._block_size)

        return num_tokens_to_check - num_computed_tokens, False

    def update_state_after_alloc(
        self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
    ):
        """
        Update KVConnector state after block allocation.

        If blocks were allocated, add to _requests_need_load,
        such that we load the KVs in the next forward pass.
        """
        # Scheduler 为外部命中的 token 分配好 GPU 物理块后，将该请求记入 _requests_need_load 待稍后 build_connector_meta 打包。
        if num_external_tokens > 0:
            self._requests_need_load[request.request_id] = request

    def build_connector_meta(
        self,
        scheduler_output: SchedulerOutput,
    ) -> KVConnectorMetadata:
        """Build the connector metadata for this step.

        This function should NOT modify any fields in the scheduler_output.
        Also, calling this function will reset the state of the connector.

        Args:
            scheduler_output (SchedulerOutput): the scheduler output object.
        """
        # Scheduler 步末打包元数据，覆盖两类调度对象：
        #   1. 首次调度的全新请求（scheduled_new_reqs）：若在 _requests_need_load 中则生成 is_store=False 加载指令；若未命中外部缓存则生成 is_store=True 保存指令；
        #   2. 曾遭抢占后在本步重新恢复的已缓存请求（resumed_req_ids）：其先前 GPU 块已被清空重分配，若再次命中磁盘缓存同样生成 is_store=False 恢复加载指令。
        meta = ExampleConnectorMetadata()

        total_need_load = 0
        for new_req in scheduler_output.scheduled_new_reqs:
            token_ids = new_req.prompt_token_ids or []
            mm_hashes = [f.identifier for f in new_req.mm_features]
            if new_req.req_id in self._requests_need_load:
                meta.add_request(
                    token_ids=token_ids,
                    block_ids=new_req.block_ids[0],
                    block_size=self._block_size,
                    is_store=False,
                    mm_hashes=mm_hashes,
                )
                total_need_load += 1
            else:
                # NOTE: here, we set the store and load being exclusive,
                # but a single request can have both store and load.
                # NOTE(rob): for this debug implementation, we only cache
                # the original prompt tokens.
                if not self._found_match_for_prompt(token_ids, mm_hashes):
                    meta.add_request(
                        token_ids=token_ids,
                        block_ids=new_req.block_ids[0],
                        block_size=self._block_size,
                        is_store=True,
                        mm_hashes=mm_hashes,
                    )

        cached_reqs = scheduler_output.scheduled_cached_reqs
        for i, req_id in enumerate(cached_reqs.req_ids):
            resumed_from_preemption = req_id in cached_reqs.resumed_req_ids
            if not resumed_from_preemption or req_id not in self._requests_need_load:
                continue

            num_computed_tokens = cached_reqs.num_computed_tokens[i]
            num_new_tokens = scheduler_output.num_scheduled_tokens[req_id]
            new_block_ids = cached_reqs.new_block_ids[i]

            # NOTE(rob): cached_req_data does not have the full
            # list of token ids (only new tokens). So we look it
            # up in the actual request object.
            request = self._requests_need_load[req_id]
            total_tokens = num_computed_tokens + num_new_tokens
            token_ids = request.all_token_ids[:total_tokens]

            # NOTE(rob): For resumed req, new_block_ids is all
            # of the block_ids for the request.
            assert new_block_ids is not None
            block_ids = new_block_ids[0]

            meta.add_request(
                token_ids=token_ids,
                block_ids=block_ids,
                block_size=self._block_size,
                is_store=False,
                mm_hashes=[f.identifier for f in request.mm_features],
            )
            total_need_load += 1

        assert total_need_load == len(self._requests_need_load)
        self._requests_need_load.clear()
        return meta

    # ==============================
    # Helper functions
    # ==============================

    def _found_match_for_request(
        self,
        request: "Request",
    ) -> bool:
        """Check if the cache is hit for the request."""
        return self._found_match_for_prompt(
            list(request.prompt_token_ids or []),
            [f.identifier for f in request.mm_features],
        )

    def _found_match_for_prompt(
        self,
        prompt_token_ids: list[int],
        mm_hashes: list[str],
    ) -> bool:
        num_tokens_to_check = align_to_block_size(
            len(prompt_token_ids) - 1, self._block_size
        )
        foldername = self._generate_foldername_debug(
            torch.tensor(prompt_token_ids)[:num_tokens_to_check],
            mm_hashes,
            create_folder=False,
        )
        return os.path.exists(foldername)

    def _generate_foldername_debug(
        self,
        token_ids: torch.Tensor,
        mm_hashes: list[str],
        create_folder=False,
    ) -> str:
        """Generate a folder name based on the hash of the bytes of the input
        ids.
        """
        # 对前缀 token 字节流（及多模态输入内容哈希，防止不同图片配相同文本提示词发生缓存误碰撞）计算安全哈希生成目录名。
        token_bytes = token_ids.numpy().tobytes()
        # Add mm_hashes to the bytes being hashed to avoid path traversal and
        # to create a canonical key.
        if mm_hashes:
            mm_str = "-".join(mm_hashes)
            token_bytes += mm_str.encode("utf-8")
        input_ids_hash = safe_hash(token_bytes, usedforsecurity=False).hexdigest()

        foldername = os.path.join(self._storage_path, input_ids_hash)
        if create_folder:
            os.makedirs(foldername, exist_ok=True)
        return foldername

    def _generate_filename_debug(
        self,
        layer_name: str,
        token_ids: torch.Tensor,
        mm_hashes: list[str],
    ) -> str:
        """Generate a file name based on the layer name and the hash
        of the bytes of the input ids.
        """
        foldername = self._generate_foldername_debug(
            token_ids, mm_hashes=mm_hashes, create_folder=True
        )
        return os.path.join(foldername, f"{layer_name}.safetensors")


def align_to_block_size(num_tokens: int, block_size) -> int:
    """Align the number of tokens to the block size."""
    # 将给定长度严格向下裁剪到小于 num_tokens 的最大 block_size 整数倍（例如 num_tokens=32, block_size=16 返回 16，确保至少留出末尾 1 个 token 重算）。
    return (num_tokens - 1) // block_size * block_size
