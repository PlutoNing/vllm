# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.logger import init_logger
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import Request, RequestStatus

logger = init_logger(__name__)


class AsyncScheduler(Scheduler):
    """允许 CPU 调度领先 GPU 输出回传的 Scheduler 变体。

    它用 output placeholder 表示“已安排但尚未知真实 token ID”的生成位置，
    因而可以流水安排下一次 decode。KV 页可提前预留，但 prefix hash 必须等
    真实 token 返回后才能补登记，避免把未知占位内容发布给其他请求。
    """

    def __init__(self, *args, **kwargs) -> None:
        """初始化父调度器，并准备可复用的 speculative placeholder 列表。"""
        super().__init__(*args, **kwargs)
        # reusable read-only placeholder list for speculative decoding.
        self._spec_token_placeholders: list[int] = [-1] * self.num_spec_tokens
        self.pp_size = self.parallel_config.pipeline_parallel_size

    def _update_after_schedule(self, scheduler_output: SchedulerOutput) -> None:
        """调度提交后预支未来输出，使下一拍无需等待 GPU 即可继续追赶。

        父类先乐观推进 num_computed_tokens；对已结束 prefill 的请求，本方法
        再增加本步将产生的采样/草稿占位数。占位只参与调度算术，不加入
        all_token_ids，也不会生成 block hash。
        """
        super()._update_after_schedule(scheduler_output)
        spec_decode_tokens = scheduler_output.scheduled_spec_decode_tokens
        # Use the latest num of scheduled draft tokens in next step as placeholder.
        self._spec_token_placeholders = [
            -1
        ] * scheduler_output.num_spec_tokens_to_schedule
        for req_id in scheduler_output.num_scheduled_tokens:
            request = self.requests[req_id]
            if request.is_prefill_chunk:
                continue

            scheduler_output.pending_structured_output_tokens |= (
                request.use_structured_output and request.num_output_placeholders > 0
            )
            # The request will generate num_sampled_tokens_per_step new tokens
            # plus num_spec_tokens in this scheduling step. Diffusion has no AR
            # bonus token (num_sampled_tokens_per_step == 0) — only the canvas
            # (spec) tokens.
            # 例如 20-token prefill 已把 num_computed_tokens 推到 20，而真实
            # 首个输出尚未回传。加一个 placeholder 后，下一拍追赶公式得到
            # 20 + 1 - 20 = 1，可立即调度第一个 decode token。
            cur_num_spec_tokens = len(spec_decode_tokens.get(req_id, ()))
            request.num_output_placeholders += (
                self.num_sampled_tokens_per_step + cur_num_spec_tokens
            )
            # Add placeholders for the new draft/spec tokens.
            # We will update the actual spec token ids in the worker process.
            request.spec_token_ids = self._spec_token_placeholders

            if self.use_v2_model_runner:
                # Set the next step index in which this request is eligible to be
                # scheduled for decode (for PP microbatching).
                request.next_decode_eligible_step = self.current_step + self.pp_size

    def _update_request_with_output(
        self, request: Request, new_token_ids: list[int], is_stale: bool = False
    ) -> tuple[list[int], bool]:
        """核销真实输出占位，并发布新达到的完整 KV 前缀边界。

        父类先把真实 token 加入 all_token_ids、生成可能的新 block hash 并
        检查停止条件。非 stale 结果随后扣减 placeholder；最后仅当请求在
        更新前仍为 RUNNING 时缓存到“已调度进度减未知占位”的确认长度。
        被抢占请求跳过发布，防止用已释放页表登记 hash。
        """
        status_before_update = request.status
        new_token_ids, stopped = super()._update_request_with_output(
            request, new_token_ids
        )

        # Placeholders were zeroed at preemption; a stale delivery must not
        # decrement them (it would underflow).
        if not is_stale:
            request.num_output_placeholders -= len(new_token_ids)
            assert request.num_output_placeholders >= 0

        # 只有 CPU 已拿到真实 token ID，Request 才能生成正确链式 hash。
        # 例如 block_size=16 时，确认长度从 31 跨到 32 才会发布第二个完整页；
        # 页号由请求实际页表决定，不应假定是某个固定 ID。
        if status_before_update == RequestStatus.RUNNING:
            self.kv_cache_manager.cache_blocks(
                request, request.num_computed_tokens - request.num_output_placeholders
            )
        return new_token_ids, stopped
