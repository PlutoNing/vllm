#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""P40 (4x Tesla P40) vLLM v0.10.2 / v0.11.0 全路径调用追踪器与单卡/多卡实验套件。

核心定位：
  无需在远端 GPU 机器上长时间挂载交互式调试器（debugpy/gdb），按 Case 一键运行一轮推理，
  像 Linux `strace` + `ftrace function_graph` 一样离线录制完整 Python 执行路径：
    - 运行时真实具体子类、实例编号（如 `FullAttentionManager#1(SingleTypeKVCacheManager)`）、`nn.Module` 层名；
    - 零 GPU 同步的核心领域对象摘要（`Request`、`KVCacheBlock`、`SchedulerOutput`、`Tensor` 形状/设备）；
    - 自动折叠重复的中间 Transformer 层（保留第 0 层与末层完整展开，日志精简 90%）；
    - 多卡 TP=2 / PP=2 或 `--multiproc` 模式下，通过 `spawn` 子进程钩子自动为每个 `WorkerProc` /
      `EngineCoreProc` 并行生成独立的 `worker_rankN_trace.log` 与 `engine_core_trace.log`；
    - 行尾输出相对路径 `@ vllm/.../xxx.py:行号`，拷回本地工作机检出 `v0.10.2` 分支即可 1:1 点击跳转。
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import datetime as dt
import enum
import functools
import importlib.metadata as importlib_metadata
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from collections import Counter
from pathlib import Path
from types import CodeType, FrameType
from typing import Any

ALL_P40_CASES: tuple[str, ...] = (
    "prefill-decode",
    "block32",
    "chunked-prefill",
    "prefix-cache",
    "preempt",
    "shared-storage-connector",
    "tp2",
    "pp2",
)

FOCUS_PATH_PREFIXES: tuple[str, ...] = (
    "vllm/entrypoints/",
    "vllm/config",
    "vllm/inputs/",
    "vllm/multimodal/",
    "vllm/transformers_utils/tokenizer",
    "vllm/engine/",
    "vllm/v1/engine/",
    "vllm/v1/core/",
    "vllm/v1/executor/",
    "vllm/executor/",
    "vllm/v1/worker/",
    "vllm/worker/",
    "vllm/v1/attention/",
    "vllm/attention/",
    "vllm/v1/sample/",
    "vllm/v1/kv_cache_interface.py",
    "vllm/v1/request.py",
    "vllm/distributed/",
    "vllm/model_executor/",
    "vllm/utils",
)

NOISY_FUNC_NAMES: frozenset[str] = frozenset(
    {
        "<listcomp>",
        "<dictcomp>",
        "<setcomp>",
        "<genexpr>",
        "<lambda>",
        "__repr__",
        "__str__",
        "__hash__",
        "__eq__",
        "__ne__",
        "__lt__",
        "__le__",
        "__gt__",
        "__ge__",
        "__bool__",
        "__len__",
        "__iter__",
        "__next__",
        "__getitem__",
        "__setitem__",
        "__contains__",
        "__enter__",
        "__exit__",
        "__torch_function__",
        "init_logger",
        "_maybe_add_hidden_state",
        # 过滤多进程共享内存环形队列等待 GPU 返回时的忙等自旋噪音
        "get_metadata",
        "spin",
        "sched_yield",
        # 过滤高频无状态分布式组查询、配置上下文读取与整除/前缀拼接琐碎工具函数
        "get_tp_group",
        "get_pp_group",
        "get_dp_group",
        "get_dcp_group",
        "get_ep_group",
        "get_world_group",
        "get_tensor_model_parallel_world_size",
        "get_tensor_model_parallel_rank",
        "get_pipeline_model_parallel_world_size",
        "get_pipeline_model_parallel_rank",
        "get_dcp_model_parallel_world_size",
        "get_dcp_model_parallel_rank",
        "has_kv_transfer_group",
        "get_current_vllm_config",
        "get_cached_compilation_config",
        "divide",
        "ensure_divisibility",
        "maybe_prefix",
        "adjust_bitblas_shard",
        "is_pp_missing_parameter",
        "get_pp_missing_layer_names",
    }
)

DUMMY_WARMUP_METHODS: frozenset[str] = frozenset(
    {
        "determine_available_memory",
        "compile_or_warm_up_model",
        "_dummy_run",
        "_dummy_sampler_run",
    }
)

LAYER_INDEX_RE = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")
SUBPROC_CFG_ENV = "P40_VLLM_TRACE_SUBPROC_CFG"
_GLOBAL_MODULE_NAMES: dict[int, str] = {}


EXAMPLES_EPILOG = """\
常用示例命令 (Examples):
  # 先定义环境变量（P40 远端环境路径示例；本地调试直接用 python3 即可）
  PY=/data/paul/work/p40-ai/envs/vllm-0102/bin/python
  TRACER=/data/paul/work/p40-ai/src/bench/p40_v0102_case_tracer.py

  1) 从 LLM.__init__ 起全流程、全模块无遗漏录制（查模型初始化/权重加载/完整调用栈首选）:
     $PY $TRACER --case prefill-decode --trace-phase all --tag full_init

  2) 默认推荐模式（完整追踪 vllm/ 全目录，但仅录制 KV 初始化 + 正式推理，跳过权重加载）:
     $PY $TRACER --case prefill-decode
     $PY $TRACER --case prefix-cache
     $PY $TRACER --case chunked-prefill
     $PY $TRACER --case preempt

  3) 一键跑完内置全部 8 个单卡/多卡 Case 并自动打包 .tar.gz:
     $PY $TRACER --case suite
     $PY $TRACER --case suite --trace-phase all

  4) 多卡分布式 (TP=2 / PP=2) 与单卡强制多进程 ZMQ 前后端拆解:
     $PY $TRACER --case tp2 --trace-phase all
     $PY $TRACER --case pp2
     $PY $TRACER --case prefill-decode --multiproc --tag zmq_mp

  5) 展开 Warmup 假跑细节 / 记录底层 C++/PyTorch 算子 (c_call) / 不折叠中间 Transformer 层:
     $PY $TRACER --case prefill-decode --trace-phase all --include-warmup
     $PY $TRACER --case prefill-decode --trace-phase generate --include-c-calls
     $PY $TRACER --case prefill-decode --trace-phase generate --no-collapse-layers

  6) 自定义只盯某几个特定源码文件（产出几百行极精炼专题调用树）:
     $PY $TRACER --case prefix-cache --scope custom \\
       --include-paths "scheduler.py,kv_cache_manager.py,block_pool.py" --tag kv_only

  7) 拉回开发机后转换为交互式 HTML 并启动源码点击跳转服务:
     python3 docs/notes/p40_trace_to_html.py <trace_dir_or_suite_dir> --serve
"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=EXAMPLES_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--case",
        choices=(*ALL_P40_CASES, "suite"),
        default="prefill-decode",
        help="预设测试 Case（传 suite 可依次在独立子进程跑完全部 Case 并自动打包 .tar.gz）",
    )
    parser.add_argument(
        "--p40-root",
        type=Path,
        default=Path(os.environ.get("P40_ROOT", "/data/paul/work/p40-ai")),
        help="P40 工作根目录（默认 /data/paul/work/p40-ai）",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="本地模型路径（默认 <p40-root>/models/Qwen2.5-0.5B-Instruct）",
    )
    parser.add_argument(
        "--gpu-ids",
        default=None,
        help="物理 GPU 编号（单卡默认 '0'，tp2/pp2 默认 '0,1'）",
    )
    parser.add_argument(
        "--dtype",
        choices=("half", "float16", "float32"),
        default="half",
        help="模型与 KV Cache 数据类型（P40 固定默认 half）",
    )
    parser.add_argument(
        "--attention-backend",
        default=None,
        help="覆盖注意力后端环境变量（默认按版本自动选 TRITON_ATTN_VLLM_V1 或 TRITON_ATTN）",
    )
    parser.add_argument("--block-size", type=int, default=None, help="覆盖物理块大小")
    parser.add_argument(
        "--num-gpu-blocks", type=int, default=None, help="覆盖物理块总数"
    )
    parser.add_argument(
        "--max-num-batched-tokens",
        type=int,
        default=None,
        help="覆盖单步最大调度 token 预算",
    )
    parser.add_argument(
        "--scope",
        choices=("vllm_all", "all", "kv_focus", "custom"),
        default="vllm_all",
        help=(
            "函数追踪范围：默认 vllm_all/all(无路径白名单，完整追踪整个 vllm/ 源码树)，"
            "kv_focus(核心子系统前缀过滤)，custom(配合 --include-paths 自定义子串)"
        ),
    )
    parser.add_argument(
        "--include-paths",
        default="",
        help="逗号分隔的路径子串过滤（如 'scheduler,kv_cache_manager,block_pool,multiproc_executor'）",
    )
    parser.add_argument(
        "--trace-phase",
        choices=("kv_init+generate", "generate", "all"),
        default="kv_init+generate",
        help=(
            "录制时间窗：kv_init+generate(推荐，录制 KV 初始化握手 + 正式推理，跳过权重加载与假跑热身)，"
            "generate(仅录制正式推理步)，all(从 LLM 构造起全程录制)"
        ),
    )
    parser.add_argument(
        "--no-collapse-layers",
        action="store_true",
        help="关闭重复 Transformer 层折叠（默认仅完整展开第 0 层与末层，折叠中间层）",
    )
    parser.add_argument(
        "--include-warmup",
        action="store_true",
        help="连同 determine_available_memory / compile_or_warm_up_model 内部假跑一并展开录制",
    )
    parser.add_argument(
        "--include-c-calls",
        action="store_true",
        help="同时记录 vllm 函数内部直接发起的底层 C/C++/PyTorch 算子调用事件 (c_call)",
    )
    parser.add_argument("--max-depth", type=int, default=64, help="最大调用栈追踪深度")
    parser.add_argument(
        "--max-events", type=int, default=1_000_000, help="单文件最大记录事件行数上限"
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Trace 输出根目录（默认 <p40-root>/results/v0102-traces）",
    )
    parser.add_argument("--tag", default="", help="输出子目录附加标签")
    parser.add_argument(
        "--multiproc",
        action="store_true",
        help="单卡也强制启用多进程 EngineCore (SyncMPClient + ZMQ)，观察前后端跨进程通信",
    )
    return parser


def detect_installed_vllm_version() -> str:
    for dist_name in ("vllm", "vllm-pascal"):
        with contextlib.suppress(importlib_metadata.PackageNotFoundError):
            return importlib_metadata.version(dist_name)
    return "unknown"


def resolve_default_attn_backend(vllm_ver: str) -> str:
    if vllm_ver.startswith(("0.9.", "0.10.")):
        return "TRITON_ATTN_VLLM_V1"
    return "TRITON_ATTN"


def summarize_value(val: Any, max_len: int = 96, _depth: int = 0) -> str:
    """零副作用、零 GPU 流同步地将 Python / PyTorch / vLLM 对象压缩为单行可读摘要。"""
    if val is None or isinstance(val, (bool, int)):
        return repr(val)
    if isinstance(val, float):
        return f"{val:.4g}"
    if isinstance(val, bytes):
        hex_head = val[:4].hex()
        return f"b'{hex_head}..'({len(val)}B)" if len(val) > 4 else f"b'{hex_head}'"
    if isinstance(val, str):
        return repr(val) if len(val) <= 40 else repr(val[:37] + "...")
    if isinstance(val, enum.Enum):
        return f"{type(val).__name__}.{val.name}"
    if isinstance(val, Path):
        return repr(str(val))

    cls = type(val)
    cls_name = cls.__name__

    if cls_name == "Tensor" and hasattr(val, "shape") and hasattr(val, "dtype"):
        shape_list = list(val.shape)
        dtype_short = str(val.dtype).replace("torch.", "")
        dev = str(val.device)
        extra = ""
        if (
            dev == "cpu"
            and val.ndim == 1
            and 0 < val.numel() <= 16
            and "int" in dtype_short
        ):
            with contextlib.suppress(Exception):
                extra = f", vals={val.tolist()}"
        return f"Tensor(shape={shape_list}, {dtype_short}, {dev}{extra})"

    if cls_name == "ndarray" and hasattr(val, "shape") and hasattr(val, "dtype"):
        shape_list = list(val.shape)
        extra = ""
        if val.ndim == 1 and 0 < val.size <= 16 and "int" in str(val.dtype):
            with contextlib.suppress(Exception):
                extra = f", vals={val.tolist()}"
        return f"ndarray(shape={shape_list}, {val.dtype}{extra})"

    if cls_name == "Request" and hasattr(val, "request_id"):
        st = getattr(getattr(val, "status", None), "name", getattr(val, "status", "?"))
        comp = getattr(val, "num_computed_tokens", "?")
        tot = getattr(val, "num_tokens", "?")
        pre = getattr(val, "num_preemptions", 0)
        extra_pre = f", preempt={pre}" if pre else ""
        return f"Request(id={val.request_id!r}, st={st}, comp={comp}/{tot}{extra_pre})"

    if cls_name == "KVCacheBlock" and hasattr(val, "block_id"):
        has_h = getattr(val, "block_hash", None) is not None
        return f"Block(id={val.block_id}, ref={val.ref_cnt}, hashed={has_h})"

    if cls_name == "KVCacheBlocks" and hasattr(val, "blocks"):
        try:
            ids = val.get_block_ids()
            return f"KVCacheBlocks(ids={ids})"
        except Exception:
            return "KVCacheBlocks(...)"

    if cls_name == "SchedulerOutput" and hasattr(val, "total_num_scheduled_tokens"):
        new_n = len(getattr(val, "scheduled_new_reqs", ()))
        cached_r = getattr(val, "scheduled_cached_reqs", None)
        cached_n = (
            len(getattr(cached_r, "req_ids", ()))
            if cached_r is not None and hasattr(cached_r, "req_ids")
            else getattr(cached_r, "num_reqs", 0)
        )
        sched_map = dict(list(getattr(val, "num_scheduled_tokens", {}).items())[:4])
        return (
            f"SchedulerOutput(new={new_n}, running={cached_n}, "
            f"toks={sched_map}, total={val.total_num_scheduled_tokens})"
        )

    if cls_name == "SamplingParams":
        return (
            f"SamplingParams(max_toks={getattr(val, 'max_tokens', '?')}, "
            f"temp={getattr(val, 'temperature', '?')})"
        )

    if _depth >= 2:
        return f"<{cls_name}>"

    if isinstance(val, dict):
        n = len(val)
        if n == 0:
            return "{}"
        items = [
            f"{summarize_value(k, 24, _depth + 1)}: {summarize_value(v, 36, _depth + 1)}"
            for k, v in list(val.items())[:3]
        ]
        suffix = f", ...+{n - 3}" if n > 3 else ""
        res = "{" + ", ".join(items) + suffix + "}"
        return res if len(res) <= max_len else res[: max_len - 3] + "...}"

    if isinstance(val, (list, tuple, set)):
        n = len(val)
        open_b, close_b = (
            ("[", "]")
            if isinstance(val, list)
            else (("(", ")") if isinstance(val, tuple) else ("{", "}"))
        )
        if n == 0:
            return f"{open_b}{close_b}"
        seq = list(val)[:4]
        if all(isinstance(x, int) for x in seq) and n <= 12:
            return repr(val)
        items = [summarize_value(x, 36, _depth + 1) for x in seq]
        suffix = f", ...+{n - 4}" if n > 4 else ""
        res = f"{open_b}{', '.join(items)}{suffix}{close_b}"
        return res if len(res) <= max_len else res[: max_len - 4] + f"...{close_b}"

    if dataclasses.is_dataclass(val) and not isinstance(val, type):
        fields = dataclasses.fields(val)[:3]
        parts = [
            f"{f.name}={summarize_value(getattr(val, f.name, None), 28, _depth + 1)}"
            for f in fields
        ]
        more = "..." if len(dataclasses.fields(val)) > 3 else ""
        return f"{cls_name}({', '.join(parts)}{more})"

    layer_name = _GLOBAL_MODULE_NAMES.get(id(val)) or inspect.getattr_static(
        val, "layer_name", None
    )
    if isinstance(layer_name, str):
        return f"<{cls_name} layer={layer_name}>"

    return f"<{cls_name}>"


class ExecutionTracer:
    """基于 sys.setprofile + threading.setprofile 的零入侵 Python 执行图录制器。"""

    def __init__(
        self,
        *,
        repo_root: Path,
        vllm_pkg_dir: Path,
        trace_file: Path,
        scope: str,
        include_paths: list[str],
        collapse_layers: bool,
        include_warmup: bool,
        include_c_calls: bool,
        max_depth: int,
        max_events: int,
    ) -> None:
        self.repo_root = repo_root.resolve()
        self.vllm_pkg_dir = vllm_pkg_dir.resolve()
        self.trace_file = trace_file
        self.scope = scope
        self.include_paths = [p.strip() for p in include_paths if p.strip()]
        self.collapse_layers = collapse_layers
        self.include_warmup = include_warmup
        self.include_c_calls = include_c_calls
        self.max_depth = max_depth
        self.max_events = max_events

        self._fp = trace_file.open("w", encoding="utf-8", buffering=1024 * 64)
        self._lock = threading.RLock()
        self._t0 = time.perf_counter()
        self._enabled = False
        self._pause_depth = 0
        self._truncated = False
        self._event_seq = 0

        self._code_cache: dict[CodeType, tuple[bool, str]] = {}
        self._obj_seq_counter: Counter[str] = Counter()
        self._obj_labels: dict[int, tuple[type, str]] = {}
        self._module_names: dict[int, str] = {}
        self._layer_indices: dict[int, int] = {}
        self._min_layer_index: int | None = None
        self._max_layer_index: int = -1

        self._tls = threading.local()

        self.func_call_counts: Counter[str] = Counter()
        self.func_self_time_ms: Counter[str] = Counter()
        self.visited_files_ordered: list[str] = []
        self._visited_files_set: set[str] = set()
        self.visited_classes_ordered: list[str] = []
        self._visited_classes_set: set[str] = set()

    def write_header(self, meta_lines: list[str]) -> None:
        with self._lock:
            self._fp.write("=" * 96 + "\n")
            for line in meta_lines:
                self._fp.write(f"# {line}\n")
            self._fp.write("=" * 96 + "\n\n")
            self._fp.flush()

    def mark_phase(self, title: str) -> None:
        now_ms = (time.perf_counter() - self._t0) * 1000.0
        with self._lock:
            self._fp.write(f"\n{'=' * 20} [+{now_ms:8.2f}ms] {title} {'=' * 20}\n")
            self._fp.flush()

    @contextlib.contextmanager
    def paused(self):
        self._pause_depth += 1
        try:
            yield
        finally:
            self._pause_depth -= 1

    def register_from_engine_core(self, engine_core: Any) -> None:
        with contextlib.suppress(Exception):
            worker = engine_core.model_executor.driver_worker.worker
            self._index_model(worker.model_runner.model)

    def register_from_worker_wrapper(self, wrapper: Any) -> None:
        with contextlib.suppress(Exception):
            inner = getattr(wrapper, "worker", wrapper)
            self._index_model(inner.model_runner.model)

    def register_model_modules(self, llm: Any) -> None:
        with contextlib.suppress(Exception):
            engine_core = llm.llm_engine.engine_core.engine_core
            worker = engine_core.model_executor.driver_worker.worker
            self._index_model(worker.model_runner.model)

    def _index_model(self, model: Any) -> None:
        min_idx = self._min_layer_index
        max_idx = self._max_layer_index
        for name, mod in model.named_modules():
            if not name:
                name = "<root_model>"
            # PP 模式下未分配到当前 stage 的层通常是 PPMissingLayer，不计入有效首末层范围
            if type(mod).__name__ == "PPMissingLayer":
                continue
            mod_id = id(mod)
            self._module_names[mod_id] = name
            _GLOBAL_MODULE_NAMES[mod_id] = name
            m = LAYER_INDEX_RE.search(name)
            if m:
                idx = int(m.group(1))
                self._layer_indices[mod_id] = idx
                if min_idx is None or idx < min_idx:
                    min_idx = idx
                if idx > max_idx:
                    max_idx = idx
        self._min_layer_index = min_idx
        self._max_layer_index = max_idx

    def start(self) -> None:
        if self._enabled:
            return
        self._enabled = True
        threading.setprofile(self._profile_hook)
        sys.setprofile(self._profile_hook)

    def stop(self) -> None:
        if not self._enabled:
            return
        self._enabled = False
        sys.setprofile(None)
        threading.setprofile(None)
        with self._lock:
            self._fp.flush()

    def close(self) -> None:
        self.stop()
        with self._lock:
            if not self._fp.closed:
                self._fp.close()

    def _classify_code(self, code: CodeType) -> tuple[bool, str]:
        cached = self._code_cache.get(code)
        if cached is not None:
            return cached

        # 过滤 import 顶层模块 (<module>) 与 class 定义体语句块（仅真实函数/方法具备 CO_OPTIMIZED）
        if not (code.co_flags & inspect.CO_OPTIMIZED):
            res = (False, "")
            self._code_cache[code] = res
            return res

        func_name = code.co_name
        if func_name in NOISY_FUNC_NAMES or (
            func_name.startswith("__")
            and func_name.endswith("__")
            and func_name not in ("__init__", "__call__", "__post_init__")
        ):
            res = (False, "")
            self._code_cache[code] = res
            return res

        raw_file = code.co_filename
        if not raw_file or raw_file.startswith("<"):
            res = (False, "")
            self._code_cache[code] = res
            return res

        try:
            abs_path = Path(raw_file).resolve()
        except Exception:
            res = (False, "")
            self._code_cache[code] = res
            return res

        if not abs_path.is_relative_to(self.vllm_pkg_dir):
            res = (False, "")
            self._code_cache[code] = res
            return res

        # 无论在 wheel site-packages 还是源码目录运行，统一归一化为 vllm/... 相对路径
        rel_str = "vllm/" + abs_path.relative_to(self.vllm_pkg_dir).as_posix()

        if self.include_paths:
            keep = any(sub in rel_str for sub in self.include_paths)
        elif self.scope in ("vllm_all", "all"):
            keep = True
        else:
            keep = rel_str.startswith(FOCUS_PATH_PREFIXES)

        res = (keep, rel_str)
        self._code_cache[code] = res
        return res

    def _format_owner_and_func(
        self, frame: FrameType, rel_path: str
    ) -> tuple[str, str | None, int | None]:
        code = frame.f_code
        func_name = code.co_name
        qual = getattr(code, "co_qualname", func_name)
        def_cls = qual.rsplit(".", 1)[0] if "." in qual else None

        f_locals = frame.f_locals
        if "self" in f_locals:
            self_obj = f_locals["self"]
            rt_type = type(self_obj)
            rt_cls = rt_type.__name__
            obj_id = id(self_obj)

            mod_name = self._module_names.get(obj_id)
            layer_idx = self._layer_indices.get(obj_id)
            if mod_name is None:
                ln = inspect.getattr_static(self_obj, "layer_name", None)
                if isinstance(ln, str):
                    mod_name = ln
                    m = LAYER_INDEX_RE.search(ln)
                    if m:
                        layer_idx = int(m.group(1))

            prev = self._obj_labels.get(obj_id)
            if prev is not None and prev[0] is rt_type:
                inst_tag = prev[1]
            else:
                self._obj_seq_counter[rt_cls] += 1
                seq_n = self._obj_seq_counter[rt_cls]
                inst_tag = f"#{seq_n}"
                self._obj_labels[obj_id] = (rt_type, inst_tag)

            owner = f"{rt_cls}{inst_tag}[{mod_name}]" if mod_name else f"{rt_cls}{inst_tag}"
            if def_cls and def_cls != rt_cls and "<locals>" not in def_cls:
                return f"{owner}({def_cls}).{func_name}", rt_cls, layer_idx
            return f"{owner}.{func_name}", rt_cls, layer_idx

        if "cls" in f_locals and isinstance(f_locals["cls"], type):
            cls_name = f_locals["cls"].__name__
            return f"{cls_name}.{func_name}", cls_name, None

        mod_short = rel_path.removesuffix(".py").replace("/", ".")
        return f"{mod_short}::{qual}", def_cls, None

    def _format_call_args(self, frame: FrameType) -> str:
        code = frame.f_code
        total_named = code.co_argcount + code.co_kwonlyargcount
        varnames = code.co_varnames
        f_locals = frame.f_locals

        parts: list[str] = []
        for idx in range(total_named):
            name = varnames[idx]
            if idx == 0 and name in ("self", "cls"):
                continue
            if name in f_locals:
                parts.append(f"{name}={summarize_value(f_locals[name], 64)}")
            if len(parts) >= 5:
                if total_named - idx - 1 > 0:
                    parts.append("...")
                break

        idx_cursor = total_named
        if code.co_flags & inspect.CO_VARARGS and idx_cursor < len(varnames):
            vname = varnames[idx_cursor]
            idx_cursor += 1
            vval = f_locals.get(vname)
            if vval:
                parts.append(f"*{vname}={summarize_value(vval, 48)}")
        if code.co_flags & inspect.CO_VARKEYWORDS and idx_cursor < len(varnames):
            kname = varnames[idx_cursor]
            kval = f_locals.get(kname)
            if kval:
                parts.append(f"**{kname}={summarize_value(kval, 48)}")

        return ", ".join(parts)

    def _get_thread_state(self) -> dict[str, Any]:
        st = getattr(self._tls, "state", None)
        if st is None:
            st = {
                "stack": [],
                "mute_frame": None,
                "mute_reason": "",
                "muted_subcalls": 0,
                "collapsed_banner_emitted": False,
                "tname": threading.current_thread().name,
            }
            self._tls.state = st
        return st

    def _profile_hook(self, frame: FrameType, event: str, arg: Any) -> None:
        if not self._enabled or self._pause_depth > 0 or self._truncated:
            return

        if event == "call":
            st = self._get_thread_state()
            if st["mute_frame"] is not None:
                st["muted_subcalls"] += 1
                return

            keep, rel_path = self._classify_code(frame.f_code)
            if not keep:
                return

            stack = st["stack"]
            depth = len(stack)
            if depth >= self.max_depth:
                return

            label, cls_name, layer_idx = self._format_owner_and_func(frame, rel_path)
            func_name = frame.f_code.co_name

            first_l = self._min_layer_index if self._min_layer_index is not None else 0
            last_l = self._max_layer_index

            if (
                self.collapse_layers
                and layer_idx is not None
                and func_name
                in ("forward", "__call__", "get_kv_cache_spec", "get_attn_backend")
                and first_l < layer_idx < last_l
            ):
                st["mute_frame"] = frame
                st["mute_reason"] = "layer"
                st["muted_subcalls"] = 0
                if not st["collapsed_banner_emitted"]:
                    st["collapsed_banner_emitted"] = True
                    end_l = last_l - 1
                    indent = "  " * depth
                    now_ms = (time.perf_counter() - self._t0) * 1000.0
                    self._emit_line(
                        f"{now_ms:9.3f}ms [{st['tname']}] {indent}"
                        f"... [collapsed middle layers {first_l + 1}..{end_l} "
                        f"(identical call graph to layer {first_l})] ..."
                    )
                return

            if layer_idx == first_l or (last_l > first_l and layer_idx == last_l):
                st["collapsed_banner_emitted"] = False

            args_str = self._format_call_args(frame)
            now = time.perf_counter()
            now_ms = (now - self._t0) * 1000.0
            indent = "  " * depth
            lineno = frame.f_lineno

            self._emit_line(
                f"{now_ms:9.3f}ms [{st['tname']}] {indent}-> "
                f"{label}({args_str})  @ {rel_path}:{lineno}"
            )

            stat_key = (
                f"{cls_name}.{func_name}"
                if cls_name
                else f"{rel_path}:{func_name}"
            )
            self.func_call_counts[stat_key] += 1
            if rel_path not in self._visited_files_set:
                self._visited_files_set.add(rel_path)
                self.visited_files_ordered.append(rel_path)
            if cls_name and cls_name not in self._visited_classes_set:
                self._visited_classes_set.add(cls_name)
                self.visited_classes_ordered.append(cls_name)

            stack.append((frame, label, stat_key, now))

            if not self.include_warmup and func_name in DUMMY_WARMUP_METHODS:
                st["mute_frame"] = frame
                st["mute_reason"] = "warmup"
                st["muted_subcalls"] = 0

        elif event == "return":
            st = self._get_thread_state()
            if st["mute_frame"] is not None:
                if frame is not st["mute_frame"]:
                    return
                mute_reason = st["mute_reason"]
                skipped = st["muted_subcalls"]
                st["mute_frame"] = None
                st["mute_reason"] = ""
                st["muted_subcalls"] = 0
                if mute_reason == "layer":
                    return
            else:
                skipped = 0

            stack = st["stack"]
            if not stack or stack[-1][0] is not frame:
                for idx in range(len(stack) - 1, -1, -1):
                    if stack[idx][0] is frame:
                        del stack[idx + 1 :]
                        break
                else:
                    return

            _, label, stat_key, start_t = stack.pop()
            if frame.f_code.co_name == "initialize_model" and hasattr(
                arg, "named_modules"
            ):
                with self.paused(), contextlib.suppress(Exception):
                    self._index_model(arg)

            now = time.perf_counter()
            dur_ms = (now - start_t) * 1000.0
            now_ms = (now - self._t0) * 1000.0
            self.func_self_time_ms[stat_key] += dur_ms

            indent = "  " * len(stack)
            ret_str = summarize_value(arg, 84)
            skip_note = (
                f" (skipped {skipped} internal warmup sub-calls)" if skipped else ""
            )
            self._emit_line(
                f"{now_ms:9.3f}ms [{st['tname']}] {indent}<- "
                f"{label} => {ret_str}  [{dur_ms:.3f}ms]{skip_note}"
            )

        elif event == "c_call" and self.include_c_calls:
            st = self._get_thread_state()
            if st["mute_frame"] is not None or not st["stack"]:
                return
            if st["stack"][-1][0] is not frame:
                return
            c_name = getattr(arg, "__qualname__", getattr(arg, "__name__", ""))
            if not c_name or c_name in ("len", "isinstance", "getattr", "hasattr"):
                return
            now_ms = (time.perf_counter() - self._t0) * 1000.0
            indent = "  " * len(st["stack"])
            self._emit_line(
                f"{now_ms:9.3f}ms [{st['tname']}] {indent}.. [C-CALL] {c_name}"
            )

    def _emit_line(self, body: str) -> None:
        with self._lock:
            if self._truncated:
                return
            self._event_seq += 1
            if self._event_seq > self.max_events:
                self._truncated = True
                self._fp.write(
                    f"\n[WARN] Reached max_events={self.max_events}, trace truncated. "
                    "Pass --max-events <N> or use --scope kv_focus.\n"
                )
                self._fp.flush()
                return
            self._fp.write(f"{self._event_seq:06d} {body}\n")


def write_summary_md(
    summary_path: Path,
    *,
    title: str,
    case: str,
    meta_info: dict[str, Any],
    tracer: ExecutionTracer,
    notes: list[str],
    elapsed_s: float,
) -> None:
    lines: list[str] = [
        f"# Execution Trace Summary: `{title}`",
        "",
        "## 1. 运行配置元数据",
        f"- **Case**: `{case}`",
        f"- **Total Recorded Events**: `{tracer._event_seq}` (truncated={tracer._truncated})",
        f"- **Wall Time**: `{elapsed_s:.2f}s`",
        f"- **Metadata**: `{meta_info}`",
        f"- **Workload Output**: `{notes}`",
        "",
        "## 2. 按首次触发顺序经过的源码文件清单（阅读路线图）",
    ]
    for idx, fpath in enumerate(tracer.visited_files_ordered, 1):
        lines.append(f"{idx}. `{fpath}`")

    lines.extend(
        [
            "",
            "## 3. 按首次触发顺序参与的核心具体类清单",
            ", ".join(f"`{c}`" for c in tracer.visited_classes_ordered) or "(none)",
            "",
            "## 4. 调用频次 Top 35 方法统计",
            "| 排名 | 类.方法 | 调用次数 | 累计包含耗时 (ms) |",
            "|---:|:---|---:|---:|",
        ]
    )
    for rank, (fn_key, cnt) in enumerate(tracer.func_call_counts.most_common(35), 1):
        t_ms = tracer.func_self_time_ms[fn_key]
        lines.append(f"| {rank} | `{fn_key}` | {cnt} | {t_ms:.2f} |")

    lines.append("")
    summary_path.write_text("\n".join(lines), encoding="utf-8")


def install_kv_semantic_hooks(
    kv_log_fp: Any, tracer: ExecutionTracer, trace_phase: str
) -> None:
    """针对 v0.10.2 / v0.11.0 挂载高层 KV 语义事件钩子（产出 kv_events.log 书签导航）。"""
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.engine.core import EngineCore

    t0 = time.perf_counter()
    step_counter = 0

    def emit_kv(tag: str, msg: str) -> None:
        ms = (time.perf_counter() - t0) * 1000.0
        line = f"[+{ms:8.2f}ms] [seq~{tracer._event_seq:06d}] [{tag}] {msg}\n"
        kv_log_fp.write(line)
        kv_log_fp.flush()

    if trace_phase in ("kv_init+generate", "all"):
        orig_init_kv = EngineCore._initialize_kv_caches

        @functools.wraps(orig_init_kv)
        def wrapped_init_kv(self, vllm_config):
            with tracer.paused():
                tracer.register_from_engine_core(self)
                if trace_phase == "kv_init+generate":
                    tracer.mark_phase("PHASE 1: EngineCore._initialize_kv_caches")
                emit_kv(
                    "KV-INIT-START",
                    "Starting KV Cache spec query, memory profile & allocation",
                )
            if trace_phase == "kv_init+generate":
                tracer.start()
            try:
                res = orig_init_kv(self, vllm_config)
                with tracer.paused():
                    if isinstance(res, tuple) and len(res) == 3:
                        n_gpu, n_cpu, kv_cfg = res
                        emit_kv(
                            "KV-INIT-DONE",
                            f"num_gpu_blocks={n_gpu}, num_cpu_blocks={n_cpu}, "
                            f"groups={len(kv_cfg.kv_cache_groups)}",
                        )
                    else:
                        emit_kv("KV-INIT-DONE", f"result={summarize_value(res)}")
                return res
            finally:
                if trace_phase == "kv_init+generate":
                    tracer.stop()

        EngineCore._initialize_kv_caches = wrapped_init_kv

    orig_sched = Scheduler.schedule
    orig_get_comp = KVCacheManager.get_computed_blocks
    orig_alloc = KVCacheManager.allocate_slots
    orig_free = KVCacheManager.free

    @functools.wraps(orig_sched)
    def wrapped_sched(self, *a, **kw):
        nonlocal step_counter
        out = orig_sched(self, *a, **kw)
        with tracer.paused():
            if out.total_num_scheduled_tokens > 0:
                step_counter += 1
                emit_kv(
                    f"STEP-{step_counter:03d}",
                    f"scheduled_toks={dict(out.num_scheduled_tokens)} "
                    f"total={out.total_num_scheduled_tokens} "
                    f"free_blocks={self.kv_cache_manager.block_pool.get_num_free_blocks()}",
                )
        return out

    @functools.wraps(orig_get_comp)
    def wrapped_get_comp(self, request):
        ret = orig_get_comp(self, request)
        blocks, hits = ret[0], ret[1]
        with tracer.paused():
            if hits > 0:
                emit_kv(
                    "GPU-APC-HIT",
                    f"req={request.request_id} hit_tokens={hits} "
                    f"reused_blocks={blocks.get_block_ids()}",
                )
        return ret

    @functools.wraps(orig_alloc)
    def wrapped_alloc(self, request, num_new_tokens, *a, **kw):
        res = orig_alloc(self, request, num_new_tokens, *a, **kw)
        with tracer.paused():
            all_blks = [
                [b.block_id for b in mgr.req_to_blocks.get(request.request_id, [])]
                for mgr in self.coordinator.single_type_managers
            ]
            emit_kv(
                "ALLOC-SLOTS",
                f"req={request.request_id} comp={request.num_computed_tokens} "
                f"+new_toks={num_new_tokens} -> "
                f"new_blocks={res.get_block_ids() if res else 'OOM(None)'} "
                f"req_table={all_blks} free_left={self.block_pool.get_num_free_blocks()}",
            )
        return res

    @functools.wraps(orig_free)
    def wrapped_free(self, request):
        comp_before = getattr(request, "num_computed_tokens", "?")
        is_fin = request.is_finished() if hasattr(request, "is_finished") else True
        orig_free(self, request)
        with tracer.paused():
            if not is_fin:
                emit_kv(
                    "PREEMPT-FREE",
                    f"req={request.request_id} computed_before={comp_before} "
                    f"free_blocks_now={self.block_pool.get_num_free_blocks()}",
                )
            else:
                emit_kv(
                    "FINISH-FREE",
                    f"req={request.request_id} free_blocks_now={self.block_pool.get_num_free_blocks()} "
                    f"cached_hash_entries={len(self.block_pool.cached_block_hash_to_block)}",
                )

    Scheduler.schedule = wrapped_sched
    KVCacheManager.get_computed_blocks = wrapped_get_comp
    KVCacheManager.allocate_slots = wrapped_alloc
    KVCacheManager.free = wrapped_free

    with contextlib.suppress(Exception):
        from vllm.v1.worker.block_table import BlockTable

        orig_slot_map = BlockTable.compute_slot_mapping

        @functools.wraps(orig_slot_map)
        def wrapped_slot_map(self, req_indices, positions):
            orig_slot_map(self, req_indices, positions)
            if tracer._enabled:
                with tracer.paused():
                    n_act = int(positions.shape[0])
                    if 0 < n_act <= 96:
                        slots = [
                            int(s)
                            for s in self.slot_mapping_np[:n_act].tolist()
                            if s >= 0
                        ]
                        if slots:
                            emit_kv(
                                "SLOT-MAP",
                                f"toks={len(slots)} "
                                f"pos={positions[: len(slots)].tolist()} "
                                f"slots={slots}",
                            )

        BlockTable.compute_slot_mapping = wrapped_slot_map

    with contextlib.suppress(Exception):
        from vllm.distributed.kv_transfer.kv_connector.v1.shared_storage_connector import (
            SharedStorageConnector,
        )

        orig_match = SharedStorageConnector.get_num_new_matched_tokens

        @functools.wraps(orig_match)
        def wrapped_match(self, request, num_computed_tokens):
            ext_toks, is_async = orig_match(self, request, num_computed_tokens)
            if ext_toks:
                with tracer.paused():
                    emit_kv(
                        "SHARED-STORAGE-HIT",
                        f"req={request.request_id} gpu_hit={num_computed_tokens} "
                        f"ext_hit_tokens={ext_toks} async_load={is_async}",
                    )
            return ext_toks, is_async

        SharedStorageConnector.get_num_new_matched_tokens = wrapped_match


def install_child_process_bootstrap_if_needed() -> None:
    """当 spawn 拉起 WorkerProc 或 EngineCoreProc 子进程时，在 __mp_main__ 导入阶段自动挂载独立追踪器。"""
    raw_cfg = os.environ.get(SUBPROC_CFG_ENV)
    if not raw_cfg:
        return

    import atexit

    cfg = json.loads(raw_cfg)
    run_dir = Path(cfg["run_dir"])
    scope = cfg["scope"]
    include_paths = cfg["include_paths"]
    collapse_layers = cfg["collapse_layers"]
    include_warmup = cfg["include_warmup"]
    include_c_calls = cfg["include_c_calls"]
    max_depth = cfg["max_depth"]
    max_events = cfg["max_events"]
    trace_phase = cfg["trace_phase"]
    case_name = cfg["case"]

    import vllm
    from vllm.v1.engine.core import EngineCoreProc
    from vllm.v1.executor.multiproc_executor import WorkerProc

    vllm_pkg_dir = Path(vllm.__file__).resolve().parent
    repo_root = vllm_pkg_dir.parent

    # 1) 钩住多卡 WorkerProc 子进程 (TP=2 / PP=2)
    # 注意：WorkerProc.worker_busy_loop 通过 getattr(self.worker, method) 直接分发到
    # WorkerWrapperBase 或内层 GPU Worker，因此直接在实例方法上加启停包装最精确且零空转噪音。
    orig_worker_init = WorkerProc.__init__
    orig_worker_shutdown = WorkerProc.shutdown

    def _finalize_worker_tracer(proc_obj: Any) -> None:
        if getattr(proc_obj, "_p40_finalized", False):
            return
        proc_obj._p40_finalized = True
        w_tracer: ExecutionTracer | None = getattr(proc_obj, "_p40_tracer", None)
        if w_tracer is None:
            return
        w_tracer.close()
        elapsed = time.perf_counter() - getattr(proc_obj, "_p40_t0", time.perf_counter())
        write_summary_md(
            run_dir / f"worker_rank{proc_obj.rank}_summary.md",
            title=f"{case_name} [Worker rank={proc_obj.rank}]",
            case=case_name,
            meta_info={"rank": proc_obj.rank, "pid": os.getpid()},
            tracer=w_tracer,
            notes=[f"Worker rank={proc_obj.rank} RPC trace"],
            elapsed_s=elapsed,
        )

    @functools.wraps(orig_worker_init)
    def wrapped_worker_init(self, *args, **kwargs):
        rank = kwargs.get("rank", args[2] if len(args) > 2 else 0)
        w_trace_path = run_dir / f"worker_rank{rank}_trace.log"
        w_tracer = ExecutionTracer(
            repo_root=repo_root,
            vllm_pkg_dir=vllm_pkg_dir,
            trace_file=w_trace_path,
            scope=scope,
            include_paths=include_paths,
            collapse_layers=collapse_layers,
            include_warmup=include_warmup,
            include_c_calls=include_c_calls,
            max_depth=max_depth,
            max_events=max_events,
        )
        w_tracer.write_header(
            [
                f"vLLM Spawned WorkerProc Trace (rank={rank}, pid={os.getpid()})",
                f"Case        : {case_name}",
                f"Source Tree : {vllm_pkg_dir}",
            ]
        )
        self._p40_tracer = w_tracer
        self._p40_t0 = time.perf_counter()
        self._p40_finalized = False
        atexit.register(_finalize_worker_tracer, self)

        if trace_phase == "all":
            w_tracer.mark_phase(f"WorkerProc(rank={rank}).__init__")
            w_tracer.start()
        try:
            orig_worker_init(self, *args, **kwargs)
        finally:
            if trace_phase != "all":
                w_tracer.stop()

        w_tracer.register_from_worker_wrapper(self.worker)
        inner_worker = getattr(self.worker, "worker", None)

        def _wrap_rpc_target(holder: Any, attr_name: str, phase_gate: tuple[str, ...]) -> None:
            if holder is None or not hasattr(holder, attr_name):
                return
            orig_fn = getattr(holder, attr_name)

            @functools.wraps(orig_fn)
            def _traced_fn(*f_args, **f_kwargs):
                active = trace_phase in phase_gate
                if active:
                    w_tracer.mark_phase(f"RPC rank={self.rank}: {attr_name}")
                    w_tracer.start()
                try:
                    return orig_fn(*f_args, **f_kwargs)
                finally:
                    if active and trace_phase != "all":
                        w_tracer.stop()

            setattr(holder, attr_name, _traced_fn)

        _wrap_rpc_target(inner_worker, "get_kv_cache_spec", ("kv_init+generate", "all"))
        _wrap_rpc_target(self.worker, "initialize_from_config", ("kv_init+generate", "all"))
        _wrap_rpc_target(inner_worker, "execute_model", ("kv_init+generate", "generate", "all"))

        # 同时为 Worker 侧挂载物理块表 SLOT-MAP 钩子（独立输出到 worker_rankN_slots.log）
        with contextlib.suppress(Exception):
            from vllm.v1.worker.block_table import BlockTable

            slot_fp = (run_dir / f"worker_rank{rank}_slots.log").open("w", encoding="utf-8")
            self._p40_slot_fp = slot_fp
            orig_slot_map = BlockTable.compute_slot_mapping

            @functools.wraps(orig_slot_map)
            def _worker_slot_map(bt_self, req_indices, positions):
                orig_slot_map(bt_self, req_indices, positions)
                if w_tracer._enabled:
                    with w_tracer.paused():
                        n_act = int(positions.shape[0])
                        if 0 < n_act <= 96:
                            slots = [
                                int(s)
                                for s in bt_self.slot_mapping_np[:n_act].tolist()
                                if s >= 0
                            ]
                            if slots:
                                slot_fp.write(
                                    f"[seq~{w_tracer._event_seq:06d}] [SLOT-MAP rank={rank}] "
                                    f"toks={len(slots)} pos={positions[:len(slots)].tolist()} slots={slots}\n"
                                )
                                slot_fp.flush()

            BlockTable.compute_slot_mapping = _worker_slot_map

    @functools.wraps(orig_worker_shutdown)
    def wrapped_worker_shutdown(self, *args, **kwargs):
        try:
            return orig_worker_shutdown(self, *args, **kwargs)
        finally:
            slot_fp = getattr(self, "_p40_slot_fp", None)
            if slot_fp is not None and not slot_fp.closed:
                slot_fp.close()
            _finalize_worker_tracer(self)

    WorkerProc.__init__ = wrapped_worker_init
    WorkerProc.shutdown = wrapped_worker_shutdown

    # 2) 钩住独立 EngineCoreProc 子进程 (PP=2 或显式 --multiproc 时触发)
    orig_ec_init = EngineCoreProc.__init__
    orig_ec_loop = EngineCoreProc.run_busy_loop
    orig_ec_shutdown = EngineCoreProc.shutdown

    def _finalize_ec_tracer(ec_obj: Any) -> None:
        if getattr(ec_obj, "_p40_ec_finalized", False):
            return
        ec_obj._p40_ec_finalized = True
        ec_tracer: ExecutionTracer | None = getattr(ec_obj, "_p40_ec_tracer", None)
        ec_kv_fp = getattr(ec_obj, "_p40_ec_kv_fp", None)
        if ec_tracer is not None:
            ec_tracer.close()
            elapsed = time.perf_counter() - getattr(ec_obj, "_p40_ec_t0", time.perf_counter())
            write_summary_md(
                run_dir / "engine_core_summary.md",
                title=f"{case_name} [EngineCoreProc]",
                case=case_name,
                meta_info={"pid": os.getpid()},
                tracer=ec_tracer,
                notes=["Spawned EngineCoreProc trace"],
                elapsed_s=elapsed,
            )
        if ec_kv_fp is not None and not ec_kv_fp.closed:
            ec_kv_fp.close()

    @functools.wraps(orig_ec_init)
    def wrapped_ec_init(self, *args, **kwargs):
        ec_trace_path = run_dir / "engine_core_trace.log"
        ec_kv_fp = (run_dir / "engine_core_kv_events.log").open("w", encoding="utf-8")
        ec_kv_fp.write(f"# EngineCoreProc KV Semantic Timeline — case={case_name}\n\n")
        ec_tracer = ExecutionTracer(
            repo_root=repo_root,
            vllm_pkg_dir=vllm_pkg_dir,
            trace_file=ec_trace_path,
            scope=scope,
            include_paths=include_paths,
            collapse_layers=collapse_layers,
            include_warmup=include_warmup,
            include_c_calls=include_c_calls,
            max_depth=max_depth,
            max_events=max_events,
        )
        ec_tracer.write_header(
            [
                f"vLLM Spawned EngineCoreProc Trace (pid={os.getpid()})",
                f"Case        : {case_name}",
                f"Source Tree : {vllm_pkg_dir}",
            ]
        )
        install_kv_semantic_hooks(ec_kv_fp, ec_tracer, trace_phase)
        self._p40_ec_tracer = ec_tracer
        self._p40_ec_kv_fp = ec_kv_fp
        self._p40_ec_t0 = time.perf_counter()
        self._p40_ec_finalized = False
        atexit.register(_finalize_ec_tracer, self)
        if trace_phase == "all":
            ec_tracer.start()
        orig_ec_init(self, *args, **kwargs)

    @functools.wraps(orig_ec_loop)
    def wrapped_ec_loop(self, *args, **kwargs):
        ec_tracer: ExecutionTracer | None = getattr(self, "_p40_ec_tracer", None)
        if ec_tracer is not None:
            ec_tracer.mark_phase("EngineCoreProc.run_busy_loop")
            ec_tracer.start()
        return orig_ec_loop(self, *args, **kwargs)

    @functools.wraps(orig_ec_shutdown)
    def wrapped_ec_shutdown(self, *args, **kwargs):
        try:
            return orig_ec_shutdown(self, *args, **kwargs)
        finally:
            _finalize_ec_tracer(self)

    EngineCoreProc.__init__ = wrapped_ec_init
    EngineCoreProc.run_busy_loop = wrapped_ec_loop
    EngineCoreProc.shutdown = wrapped_ec_shutdown


def configure_p40_env_before_import(args: argparse.Namespace) -> tuple[str, str]:
    """在 import vllm 前自动配置 P40 离线、缓存隔离、GPU 可见性与多进程开关。"""
    p40_root = args.p40_root.resolve()
    vllm_ver = detect_installed_vllm_version()
    env_tag = Path(sys.prefix).name or "vllm-trace"

    cache_base = p40_root / "cache" / env_tag
    for sub in ("triton", "vllm", "inductor"):
        (cache_base / sub).mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("PYTHONNOUSERSITE", "1")
    os.environ.setdefault("HF_HOME", str(p40_root / "models" / ".cache"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("TRITON_CACHE_DIR", str(cache_base / "triton"))
    os.environ.setdefault("VLLM_CACHE_ROOT", str(cache_base / "vllm"))
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(cache_base / "inductor"))

    attn_backend = args.attention_backend or resolve_default_attn_backend(vllm_ver)
    os.environ["VLLM_ATTENTION_BACKEND"] = attn_backend

    needs_multi_gpu = args.case in ("tp2", "pp2")
    gpu_ids = args.gpu_ids or ("0,1" if needs_multi_gpu else "0")
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_ids

    # PP>1 在 v0.10.2 中需要 EngineCoreProc 运行 step_with_batch_queue，故开启 V1_MULTIPROCESSING=1；
    # 单卡和 TP=2 默认设 VLLM_ENABLE_V1_MULTIPROCESSING=0 让主进程直接运行 InprocClient 连通调用栈。
    use_engine_mp = bool(args.multiproc or args.case == "pp2")
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "1" if use_engine_mp else "0"
    if needs_multi_gpu or use_engine_mp:
        os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

    return vllm_ver, attn_backend


def build_case_llm_kwargs(
    args: argparse.Namespace, model_path: str
) -> tuple[dict[str, Any], Path | None]:
    from vllm.config import KVTransferConfig

    case = args.case
    cleanup_dir: Path | None = None

    default_blocks = {
        "prefill-decode": 32,
        "block32": 24,
        "chunked-prefill": 32,
        "prefix-cache": 32,
        "preempt": 12,
        "shared-storage-connector": 32,
        "tp2": 32,
        "pp2": 32,
    }[case]

    block_size = args.block_size or (32 if case == "block32" else 16)
    num_blocks = args.num_gpu_blocks or default_blocks
    max_batched = args.max_num_batched_tokens or (
        32 if case == "chunked-prefill" else 256
    )

    kwargs: dict[str, Any] = {
        "model": model_path,
        "dtype": args.dtype,
        "enforce_eager": True,
        "block_size": block_size,
        "max_model_len": 256,
        "max_num_seqs": 4,
        "max_num_batched_tokens": max_batched,
        "gpu_memory_utilization": 0.50,
        "num_gpu_blocks_override": num_blocks,
        "enable_prefix_caching": (case != "shared-storage-connector"),
    }

    if case == "tp2":
        kwargs["tensor_parallel_size"] = 2
        kwargs["distributed_executor_backend"] = "mp"
        kwargs["disable_custom_all_reduce"] = True
    elif case == "pp2":
        kwargs["pipeline_parallel_size"] = 2
        kwargs["distributed_executor_backend"] = "mp"
    elif case == "shared-storage-connector":
        storage_dir = Path("/tmp/vllm_p40_shared_storage_kv")
        shutil.rmtree(storage_dir, ignore_errors=True)
        storage_dir.mkdir(parents=True, exist_ok=True)
        cleanup_dir = storage_dir
        kwargs["kv_transfer_config"] = KVTransferConfig(
            kv_connector="SharedStorageConnector",
            kv_role="kv_both",
            kv_connector_extra_config={"shared_storage_path": str(storage_dir)},
        )

    return kwargs, cleanup_dir


def run_case_workload(
    case: str, llm: Any, tracer: ExecutionTracer, block_size: int
) -> list[str]:
    from vllm import SamplingParams, TokensPrompt

    notes: list[str] = []

    if case in ("prefill-decode", "block32", "tp2"):
        p_len = block_size + 4
        gen_len = block_size
        tracer.mark_phase(
            f"CASE [{case}]: {p_len}-token Prefill + {gen_len}-token Decode (cross block boundary)"
        )
        prompt = TokensPrompt(prompt_token_ids=[100 + i for i in range(p_len)])
        params = SamplingParams(temperature=0.0, max_tokens=gen_len, ignore_eos=True)
        out = llm.generate([prompt], params, use_tqdm=False)[0]
        notes.append(
            f"prompt_len={p_len}, generated_tokens={list(out.outputs[0].token_ids)}"
        )

    elif case == "pp2":
        tracer.mark_phase(
            "CASE [pp2]: 3 concurrent requests across 2 Pipeline Stages (microbatch queue)"
        )
        prompts = [
            TokensPrompt(prompt_token_ids=[150 + r * 50 + i for i in range(20)])
            for r in range(3)
        ]
        params = SamplingParams(temperature=0.0, max_tokens=8, ignore_eos=True)
        outs = llm.generate(prompts, params, use_tqdm=False)
        for idx, o in enumerate(outs):
            notes.append(f"req[{idx}] out={list(o.outputs[0].token_ids)}")

    elif case == "chunked-prefill":
        tracer.mark_phase(
            "CASE [chunked-prefill]: Mixed Decode (req_0, 20 toks) + Multi-step Chunked Prefill (req_1, 70 toks, budget=32)"
        )
        p_short = TokensPrompt(prompt_token_ids=[100 + i for i in range(20)])
        p_long = TokensPrompt(prompt_token_ids=[300 + i for i in range(70)])
        params = SamplingParams(temperature=0.0, max_tokens=8, ignore_eos=True)
        outs = llm.generate([p_short, p_long], params, use_tqdm=False)
        for idx, o in enumerate(outs):
            notes.append(f"req[{idx}] out_len={len(o.outputs[0].token_ids)}")

    elif case == "prefix-cache":
        shared_len = block_size * 2
        shared_prefix = [200 + i for i in range(shared_len)]
        p1 = TokensPrompt(prompt_token_ids=shared_prefix + [501, 502, 503, 504])
        p2 = TokensPrompt(prompt_token_ids=shared_prefix + [601, 602, 603, 604])
        params = SamplingParams(temperature=0.0, max_tokens=4, ignore_eos=True)

        tracer.mark_phase(
            f"CASE [prefix-cache] Round 1: Cold Prefill ({shared_len + 4} toks -> cache 2 full blocks)"
        )
        out1 = llm.generate([p1], params, use_tqdm=False)[0]
        notes.append(f"round1 out={list(out1.outputs[0].token_ids)}")

        tracer.mark_phase(
            f"CASE [prefix-cache] Round 2: Warm Prefill (expect {shared_len}-token zero-copy GPU APC hit)"
        )
        out2 = llm.generate([p2], params, use_tqdm=False)[0]
        notes.append(f"round2 out={list(out2.outputs[0].token_ids)}")

    elif case == "preempt":
        p_len = block_size + 4
        gen_len = block_size * 2 + 4
        tracer.mark_phase(
            f"CASE [preempt]: 3 concurrent requests (prompt={p_len}, gen={gen_len}) on 12-block pool -> force Preemption"
        )
        prompts = [
            TokensPrompt(prompt_token_ids=[300 + r * 100 + i for i in range(p_len)])
            for r in range(3)
        ]
        params = SamplingParams(temperature=0.0, max_tokens=gen_len, ignore_eos=True)
        outs = llm.generate(prompts, params, use_tqdm=False)
        for idx, o in enumerate(outs):
            notes.append(f"req[{idx}] out_len={len(o.outputs[0].token_ids)}")

    elif case == "shared-storage-connector":
        # SharedStorageConnector 按 (len(prompt)-1)//block_size*block_size 对齐目录哈希：
        # 36 tokens (2 满块 + 4 尾词) 在存与查两侧均对齐到前 32 tokens，确保第 2 轮 100% 触发外部 safetensors 命中。
        shared_prefix = [800 + i for i in range(block_size * 2)]
        p1 = TokensPrompt(prompt_token_ids=shared_prefix + [911, 912, 913, 914])
        p2 = TokensPrompt(prompt_token_ids=shared_prefix + [921, 922, 923, 924])
        params = SamplingParams(temperature=0.0, max_tokens=3, ignore_eos=True)

        tracer.mark_phase(
            "CASE [shared-storage-connector] Round 1: Save per-layer KV to /tmp safetensors via save_kv_layer"
        )
        out1 = llm.generate([p1], params, use_tqdm=False)[0]
        notes.append(f"round1_disk_save out={list(out1.outputs[0].token_ids)}")

        tracer.mark_phase(
            "CASE [shared-storage-connector] Round 2: Hit SharedStorageConnector & inject safetensors via start_load_kv"
        )
        out2 = llm.generate([p2], params, use_tqdm=False)[0]
        notes.append(f"round2_disk_load out={list(out2.outputs[0].token_ids)}")

    return notes


def run_single_case(args: argparse.Namespace) -> Path:
    vllm_ver, attn_backend = configure_p40_env_before_import(args)

    p40_root = args.p40_root.resolve()
    model_path = args.model or str(p40_root / "models" / "Qwen2.5-0.5B-Instruct")
    out_root = (args.out_dir or (p40_root / "results" / "v0102-traces")).resolve()

    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = f"_{args.tag}" if args.tag else ""
    run_dir = (out_root / f"{ts}_{args.case}{suffix}").resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    include_list = [p.strip() for p in args.include_paths.split(",") if p.strip()]

    # 若当前 Case 会派生 WorkerProc 或 EngineCoreProc 子进程，向环境变量写入子进程追踪配置
    if args.case in ("tp2", "pp2") or args.multiproc:
        os.environ[SUBPROC_CFG_ENV] = json.dumps(
            {
                "run_dir": str(run_dir),
                "case": args.case,
                "scope": args.scope,
                "include_paths": include_list,
                "collapse_layers": not args.no_collapse_layers,
                "include_warmup": args.include_warmup,
                "include_c_calls": args.include_c_calls,
                "max_depth": args.max_depth,
                "max_events": args.max_events,
                "trace_phase": args.trace_phase,
            }
        )

    import torch
    import vllm
    from vllm import LLM

    vllm_pkg_dir = Path(vllm.__file__).resolve().parent
    repo_root = vllm_pkg_dir.parent

    trace_path = run_dir / "trace.log"
    kv_events_path = run_dir / "kv_events.log"
    summary_path = run_dir / "summary.md"

    llm_kwargs, cleanup_dir = build_case_llm_kwargs(args, model_path)
    effective_block_size = int(llm_kwargs["block_size"])

    tracer = ExecutionTracer(
        repo_root=repo_root,
        vllm_pkg_dir=vllm_pkg_dir,
        trace_file=trace_path,
        scope=args.scope,
        include_paths=include_list,
        collapse_layers=not args.no_collapse_layers,
        include_warmup=args.include_warmup,
        include_c_calls=args.include_c_calls,
        max_depth=args.max_depth,
        max_events=args.max_events,
    )

    dev_desc = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    tracer.write_header(
        [
            f"vLLM P40 Execution Trace (vllm={vllm.__version__}, dist_ver={vllm_ver})",
            f"Installed Package : {vllm_pkg_dir}",
            f"PyTorch           : {torch.__version__} (CUDA={torch.version.cuda})",
            f"GPU               : {dev_desc} (CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')})",
            f"Attention Backend : {attn_backend}",
            f"Case              : {args.case} | EngineMP={os.environ.get('VLLM_ENABLE_V1_MULTIPROCESSING')}",
            f"Scope             : {args.scope} | Phase: {args.trace_phase} | CollapseLayers: {not args.no_collapse_layers}",
            f"LLM Kwargs        : {llm_kwargs}",
        ]
    )

    notes: list[str] = []
    t_start = time.perf_counter()
    try:
        with kv_events_path.open("w", encoding="utf-8") as kv_fp:
            kv_fp.write(f"# High-level KV Semantic Timeline — case={args.case}\n\n")
            install_kv_semantic_hooks(kv_fp, tracer, args.trace_phase)

            print(f"==> [{args.case}] Initializing LLM -> {run_dir}", flush=True)
            if args.trace_phase == "all":
                tracer.mark_phase("PHASE 0: LLM.__init__")
                tracer.start()

            llm = None
            try:
                llm = LLM(**llm_kwargs)
                tracer.register_model_modules(llm)
                tracer.start()
                notes = run_case_workload(args.case, llm, tracer, effective_block_size)
            finally:
                tracer.close()
                # 显式关闭分布式/多进程引擎，确保 WorkerProc/EngineCoreProc 触发 shutdown 落盘各自的 trace 文件
                if llm is not None:
                    with contextlib.suppress(Exception):
                        llm.llm_engine.engine_core.shutdown()
                    del llm
    finally:
        if cleanup_dir is not None:
            shutil.rmtree(cleanup_dir, ignore_errors=True)
        with contextlib.suppress(Exception):
            from vllm.distributed.parallel_state import destroy_model_parallel

            destroy_model_parallel()

    # 给子进程 0.5s 完成 summary 落盘
    if SUBPROC_CFG_ENV in os.environ:
        time.sleep(0.5)

    elapsed_s = time.perf_counter() - t_start
    write_summary_md(
        summary_path,
        title=args.case,
        case=args.case,
        meta_info={
            "vllm": vllm.__version__,
            "attn_backend": attn_backend,
            "gpu_ids": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "llm_kwargs": {k: str(v) for k, v in llm_kwargs.items()},
        },
        tracer=tracer,
        notes=notes,
        elapsed_s=elapsed_s,
    )

    produced = sorted(p.name for p in run_dir.iterdir())
    total_kb = sum(p.stat().st_size for p in run_dir.iterdir()) / 1024.0
    print(
        f"==> [{args.case}] Done in {elapsed_s:.2f}s! "
        f"main_events={tracer._event_seq} (dir total {total_kb:.1f} KiB)\n"
        f"    Files in {run_dir}:\n      " + "\n      ".join(produced),
        flush=True,
    )
    return run_dir


def run_suite(args: argparse.Namespace) -> None:
    p40_root = args.p40_root.resolve()
    out_root = (args.out_dir or (p40_root / "results" / "v0102-traces")).resolve()
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    suite_dir = (out_root / f"suite_{ts}_p40").resolve()
    suite_dir.mkdir(parents=True, exist_ok=True)

    passthrough_argv: list[str] = []
    skip_next = False
    for tok in sys.argv[1:]:
        if skip_next:
            skip_next = False
            continue
        if tok in ("--case", "--out-dir"):
            skip_next = True
            continue
        if tok.startswith(("--case=", "--out-dir=")):
            continue
        passthrough_argv.append(tok)

    results: list[tuple[str, str, str]] = []
    for idx, case_name in enumerate(ALL_P40_CASES, 1):
        print(
            f"\n[{idx}/{len(ALL_P40_CASES)}] >>> Launching isolated subprocess for case: {case_name}",
            flush=True,
        )
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--case",
            case_name,
            "--out-dir",
            str(suite_dir),
            *passthrough_argv,
        ]
        env = os.environ.copy()
        env.pop(SUBPROC_CFG_ENV, None)
        proc = subprocess.run(cmd, env=env, check=False)
        subdirs = sorted(suite_dir.glob(f"*_{case_name}*"))
        rel = subdirs[-1].name if subdirs else "-"
        status = "OK" if proc.returncode == 0 else f"FAILED(rc={proc.returncode})"
        results.append((case_name, status, rel))

    index_lines = [
        "# P40 vLLM Execution Trace Suite Index",
        "",
        "| Case | Status | Trace Directory |",
        "|:---|:---|:---|",
    ]
    for cname, st, rel in results:
        index_lines.append(f"| `{cname}` | `{st}` | `{rel}/` |")
    (suite_dir / "INDEX.md").write_text("\n".join(index_lines) + "\n", encoding="utf-8")

    tar_path = suite_dir.with_suffix(".tar.gz")
    with tarfile.open(tar_path, "w:gz") as tar:
        tar.add(suite_dir, arcname=suite_dir.name)

    tar_mb = tar_path.stat().st_size / (1024 * 1024)
    print(
        f"\n{'=' * 76}\n"
        f"Suite finished! Copy this archive back to your study machine:\n"
        f"  {tar_path} ({tar_mb:.2f} MiB)\n"
        f"{'=' * 76}",
        flush=True,
    )


def main() -> None:
    args = build_parser().parse_args()
    if args.case == "suite":
        run_suite(args)
    else:
        run_single_case(args)


if __name__ == "__mp_main__":
    install_child_process_bootstrap_if_needed()
elif __name__ == "__main__":
    main()
