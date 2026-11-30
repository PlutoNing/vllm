# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.logger import init_logger
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import Request, RequestStatus

logger = init_logger(__name__)


class AsyncScheduler(Scheduler):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # reusable read-only placeholder list for speculative decoding.
        self._spec_token_placeholders: list[int] = [-1] * self.num_spec_tokens
        self.pp_size = self.parallel_config.pipeline_parallel_size

    def _update_after_schedule(self, scheduler_output: SchedulerOutput) -> None:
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
            # [ROCM-TP2-QWEN2: STEP21-ASYNC-SCHEDULER-PLACEHOLDER-ADVANCE]
            # 【异步流水线核心记账法：`num_output_placeholders` 预支未来 1 个词】
            # 父类 `super()._update_after_schedule` 刚刚把 `req_0.num_computed_tokens` 从 `0` 推进到了 `20`（等于 Prompt 总长 `20`，因此 `is_prefill_chunk == False`）；
            # 若不加占位符，下一拍调度器会看到 `num_tokens_with_spec(20) - num_computed_tokens(20) == 0`，误以为没活干而干等 GPU！
            # 下方把 `request.num_output_placeholders += 1`（预支 Prefill 即将产出的 `tok_20`），让下一拍无需等 GPU 回传就能立刻算出 `20 + 1 - 20 = 1` 排入 Decode 第 1 步！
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
        status_before_update = request.status
        new_token_ids, stopped = super()._update_request_with_output(
            request, new_token_ids
        )

        # Placeholders were zeroed at preemption; a stale delivery must not
        # decrement them (it would underflow).
        if not is_stale:
            request.num_output_placeholders -= len(new_token_ids)
            assert request.num_output_placeholders >= 0

        # Cache the new tokens. Preempted requests should be skipped.
        # [ROCM-TP2-QWEN2: STEP40-DECODE-CROSS-BLOCK-BOUNDARY-AND-HASH]
        # 【为什么异步调度必须在收到真实采样词后才给 Decode 填满的块打前缀 Hash？】
        # 因为在 `allocate_slots` 调度时刻，占位符代表的生成词还在 GPU 路上没算出来，CPU 不知道第 32 个词具体 Token ID 是多少，算不出块哈希！
        # 只有走到这里（真实 `new_token_ids` 已送回 CPU 追加进 `request._all_token_ids`，且上方刚扣减完 `num_output_placeholders`），
        # `request.num_computed_tokens - request.num_output_placeholders` 才精确等于“CPU 已握有真实 Token ID 的已确认词数”；
        # 一旦该值跨过 16 的整数倍（如 32、48...），`cache_blocks` 立即为刚填满的 `Block 2`、`Block 3` 补算 `BlockHash` 注册进 `BlockPool`！
        if status_before_update == RequestStatus.RUNNING:
            self.kv_cache_manager.cache_blocks(
                request, request.num_computed_tokens - request.num_output_placeholders
            )
        return new_token_ids, stopped
