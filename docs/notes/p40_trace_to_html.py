#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""将 p40_v0102_case_tracer.py 生成的 trace.log + kv_events.log 转换为单文件交互式 HTML 调用树。

特性：
  1. 单文件零外部依赖（内联 CSS + 原生 JS + 紧凑树状 JSON 数据），任意浏览器或 Cursor Live Preview 即开；
  2. 底部常驻横向滚动滑杆 + 右侧 Sticky 吸边源码定位胶囊：再长的参数行也能随时左右拖动，且文件名、跳父函数、复制路径与复制单行调用栈按钮永远贴在视野右侧触手可及；
  3. 专为 Remote-SSH 打造的双通道源码行号直跳（支持一键跳当前函数或直接跳父函数找兄弟调用）：
     - 通道 A（零配置，推荐）：运行本脚本加 `--serve`，点击行号或「↑父函数」直接通过远端 Cursor IPC Socket 调用 `remote-cli/cursor -r -g file:line` 在当前已打开的 Cursor 窗口秒开源码；
     - 通道 B（纯静态 HTML）：使用 `cursor://vscode-remote/ssh-remote+<SSH_HOST>/...` 协议，在外部浏览器点击即可将已打开的 SSH 远程 Cursor 窗口切到前台并定位到对应行；
  4. 点击条目持久高亮（再次点击取消高亮），跳转看源码切回页面后一眼定位原位置；
  5. 按需懒加载 DOM 子树 + 叶子节点单行合并 + KV 语义事件与核心里程碑侧边栏导航。

用法示例：
  # 1) 转换目录或单个 trace.log 为静态 HTML
  python3 docs/notes/p40_trace_to_html.py p40-v0102-traces/suite_20261201_153930_p40

  # 2) 转换并启动本地 HTTP + Cursor IPC 跳转桥接服务（在 Cursor 内置预览或外部浏览器打开均可零配置跳源码）
  python3 docs/notes/p40_trace_to_html.py p40-v0102-traces/suite_20261201_153930_p40 --serve
"""

from __future__ import annotations

import argparse
import functools
import glob
import html
import json
import os
import re
import socket
import subprocess
import urllib.parse
from dataclasses import dataclass, field
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

DEFAULT_SERVE_PORT = 18765

PHASE_RE = re.compile(r"^={10,}\s*\[\+\s*([0-9.]+)ms\]\s*(.+?)\s*={10,}\s*$")
EVENT_PREFIX_RE = re.compile(r"^(\d{6,})\s+([0-9.]+)ms\s+\[([^\]]+)\] (.*)$")
CALL_TARGET_RE = re.compile(
    r"^([A-Za-z0-9_#.:\[\]<>/-]+(?:\([A-Za-z0-9_.]+\))?\.[A-Za-z0-9_<>]+|"
    r"[A-Za-z0-9_.]+\:\:[A-Za-z0-9_.<>]+)\((.*)\)$",
    re.DOTALL,
)
RETURN_TAIL_RE = re.compile(
    r"^(.*?)\s\s\[([0-9.]+)ms\](?:\s+\((skipped \d+ internal warmup sub-calls)\))?$",
    re.DOTALL,
)
KV_EVENT_RE = re.compile(
    r"^\[\+\s*([0-9.]+)ms\]\s+\[seq~(\d+)\]\s+\[([^\]]+)\]\s*(.*)$"
)
SLOT_EVENT_RE = re.compile(r"^\[seq~(\d+)\]\s+\[([^\]]+)\]\s*(.*)$")

MILESTONE_PATTERNS: tuple[tuple[str, str], ...] = (
    ("LLM#1.__init__", "LLM.__init__ 入口"),
    ("LLMEngine.from_engine_args", "创建 LLMEngine"),
    ("EngineArgs#1.create_engine_config", "构建 VllmConfig"),
    ("EngineCore#1.__init__", "创建 EngineCore"),
    ("EngineCoreProc#1.__init__", "创建 EngineCoreProc"),
    (".init_device", "Worker.init_device"),
    (".load_model", "加载模型权重 load_model"),
    ("._initialize_kv_caches", "初始化 KV Cache"),
    (".determine_available_memory", "显存压测 Profile"),
    (".initialize_from_config", "分配 GPU KV 张量"),
    (".compile_or_warm_up_model", "模型预热 Warmup"),
    ("Scheduler#1.__init__", "创建 Scheduler"),
    ("KVCacheManager#1.__init__", "创建 KVCacheManager"),
    ("LLM#1.generate", "LLM.generate 推理入口"),
)


@dataclass
class CallNode:
    node_id: int
    kind: str  # "call" | "collapsed" | "ccall" | "warn"
    seq: int
    end_seq: int
    ts_ms: float
    dur_ms: float
    thread: str
    depth: int
    label: str
    args: str = ""
    ret: str = ""
    loc: str = ""
    parent_loc: str = ""
    skip_note: str = ""
    children: list[CallNode] = field(default_factory=list)

    def to_compact(self) -> list[Any]:
        kind_code = {"call": 0, "collapsed": 1, "ccall": 2, "warn": 3}.get(self.kind, 0)
        return [
            self.node_id,
            kind_code,
            self.seq,
            self.end_seq,
            round(self.ts_ms, 3),
            round(self.dur_ms, 3) if self.dur_ms >= 0 else -1,
            self.thread,
            self.label,
            self.args,
            self.ret,
            self.loc,
            self.skip_note,
            [c.to_compact() for c in self.children],
        ]


@dataclass
class PhaseSection:
    index: int
    ts_ms: float
    title: str
    roots: list[CallNode] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "ts_ms": round(self.ts_ms, 2),
            "title": self.title,
            "roots": [r.to_compact() for r in self.roots],
        }


def _parse_call_body(body: str) -> tuple[str, str, str]:
    loc = ""
    if "  @ " in body:
        call_part, loc = body.rsplit("  @ ", 1)
        loc = loc.strip()
    else:
        call_part = body

    m = CALL_TARGET_RE.match(call_part)
    if m:
        return m.group(1), m.group(2), loc

    lpar = call_part.find("(")
    if lpar != -1 and call_part.endswith(")"):
        return call_part[:lpar], call_part[lpar + 1 : -1], loc
    return call_part, "", loc


def _parse_return_body(body: str) -> tuple[str, str, float, str]:
    dur_ms = -1.0
    skip_note = ""
    m = RETURN_TAIL_RE.match(body)
    if m:
        head = m.group(1)
        dur_ms = float(m.group(2))
        skip_note = m.group(3) or ""
    else:
        head = body

    if " => " in head:
        label, ret_str = head.split(" => ", 1)
    else:
        label, ret_str = head, ""
    return label.strip(), ret_str.strip(), dur_ms, skip_note


def parse_trace_log(
    trace_path: Path,
) -> tuple[dict[str, str], list[PhaseSection], list[dict[str, Any]], dict[str, Any]]:
    meta: dict[str, str] = {}
    phases: list[PhaseSection] = []
    milestones: list[dict[str, Any]] = []
    seen_milestone_keys: set[str] = set()

    next_node_id = 1
    total_calls = 0
    total_leaves = 0
    max_seq = 0
    truncated_msg = ""

    thread_stacks: dict[str, list[CallNode]] = {}

    def ensure_phase(default_ts: float = 0.0) -> PhaseSection:
        if not phases:
            phases.append(PhaseSection(index=0, ts_ms=default_ts, title="Execution Trace"))
        return phases[-1]

    def close_all_open_stacks() -> None:
        for st in thread_stacks.values():
            st.clear()

    in_header_banner = False
    with trace_path.open("r", encoding="utf-8", errors="replace") as fp:
        for raw_line in fp:
            line = raw_line.rstrip("\r\n")
            if not line:
                continue

            if line.startswith("=" * 40):
                in_header_banner = not in_header_banner
                continue

            if in_header_banner and line.startswith("# "):
                kv = line[2:].split(":", 1)
                if len(kv) == 2:
                    meta[kv[0].strip()] = kv[1].strip()
                continue

            pm = PHASE_RE.match(line)
            if pm:
                close_all_open_stacks()
                phases.append(
                    PhaseSection(
                        index=len(phases),
                        ts_ms=float(pm.group(1)),
                        title=pm.group(2).strip(),
                    )
                )
                continue

            if line.startswith("[WARN]"):
                truncated_msg = line
                cur_phase = ensure_phase()
                cur_phase.roots.append(
                    CallNode(
                        node_id=next_node_id,
                        kind="warn",
                        seq=max_seq,
                        end_seq=max_seq,
                        ts_ms=0.0,
                        dur_ms=-1.0,
                        thread="MainThread",
                        depth=0,
                        label=line,
                    )
                )
                next_node_id += 1
                continue

            em = EVENT_PREFIX_RE.match(line)
            if not em:
                continue

            seq = int(em.group(1))
            if seq > max_seq:
                max_seq = seq
            ts_ms = float(em.group(2))
            thread = em.group(3)
            rest = em.group(4)

            stripped = rest.lstrip(" ")
            indent_spaces = len(rest) - len(stripped)
            depth = indent_spaces // 2

            cur_phase = ensure_phase(ts_ms)
            stack = thread_stacks.setdefault(thread, [])

            if stripped.startswith("-> "):
                label, args, loc = _parse_call_body(stripped[3:])
                while stack and stack[-1].depth >= depth:
                    stack.pop()

                parent_loc = stack[-1].loc if stack else ""
                node = CallNode(
                    node_id=next_node_id,
                    kind="call",
                    seq=seq,
                    end_seq=seq,
                    ts_ms=ts_ms,
                    dur_ms=-1.0,
                    thread=thread,
                    depth=depth,
                    label=label,
                    args=args,
                    loc=loc,
                    parent_loc=parent_loc,
                )
                next_node_id += 1
                total_calls += 1

                if stack:
                    stack[-1].children.append(node)
                else:
                    cur_phase.roots.append(node)
                stack.append(node)

                for pat, m_title in MILESTONE_PATTERNS:
                    if pat not in seen_milestone_keys and (
                        label == pat or label.endswith(pat)
                    ):
                        seen_milestone_keys.add(pat)
                        milestones.append(
                            {
                                "node_id": node.node_id,
                                "seq": seq,
                                "ts_ms": round(ts_ms, 2),
                                "title": m_title,
                                "label": label,
                            }
                        )
                        break

            elif stripped.startswith("<- "):
                ret_label, ret_str, dur_ms, skip_note = _parse_return_body(stripped[3:])
                matched_idx = -1
                for idx in range(len(stack) - 1, -1, -1):
                    if stack[idx].label == ret_label and stack[idx].depth == depth:
                        matched_idx = idx
                        break
                if matched_idx == -1:
                    for idx in range(len(stack) - 1, -1, -1):
                        if stack[idx].label == ret_label:
                            matched_idx = idx
                            break

                if matched_idx != -1:
                    target = stack[matched_idx]
                    del stack[matched_idx:]
                    target.ret = ret_str
                    target.dur_ms = dur_ms
                    target.end_seq = seq
                    target.skip_note = skip_note

            elif stripped.startswith("... [collapsed"):
                while stack and stack[-1].depth >= depth:
                    stack.pop()
                cnode = CallNode(
                    node_id=next_node_id,
                    kind="collapsed",
                    seq=seq,
                    end_seq=seq,
                    ts_ms=ts_ms,
                    dur_ms=-1.0,
                    thread=thread,
                    depth=depth,
                    label=stripped,
                )
                next_node_id += 1
                if stack:
                    stack[-1].children.append(cnode)
                else:
                    cur_phase.roots.append(cnode)

            elif stripped.startswith(".. [C-CALL]"):
                cnode = CallNode(
                    node_id=next_node_id,
                    kind="ccall",
                    seq=seq,
                    end_seq=seq,
                    ts_ms=ts_ms,
                    dur_ms=-1.0,
                    thread=thread,
                    depth=depth,
                    label=stripped[3:].strip(),
                )
                next_node_id += 1
                if stack:
                    stack[-1].children.append(cnode)
                else:
                    cur_phase.roots.append(cnode)

    def count_leaves(nodes: list[CallNode]) -> int:
        cnt = 0
        for n in nodes:
            if not n.children:
                cnt += 1
            else:
                cnt += count_leaves(n.children)
        return cnt

    for p in phases:
        total_leaves += count_leaves(p.roots)

    stats = {
        "total_calls": total_calls,
        "total_leaves": total_leaves,
        "total_nodes": next_node_id - 1,
        "max_seq": max_seq,
        "phase_count": len(phases),
        "truncated": truncated_msg,
    }
    return meta, phases, milestones, stats


def find_companion_kv_log(trace_path: Path) -> Path | None:
    name = trace_path.name
    parent = trace_path.parent
    candidates: list[Path] = []
    if name == "trace.log":
        candidates.append(parent / "kv_events.log")
    elif name == "engine_core_trace.log":
        candidates.append(parent / "engine_core_kv_events.log")
        candidates.append(parent / "kv_events.log")
    elif name.startswith("worker_rank") and name.endswith("_trace.log"):
        prefix = name.removesuffix("_trace.log")
        candidates.append(parent / f"{prefix}_slots.log")

    for c in candidates:
        if c.is_file():
            return c
    return None


def parse_kv_events_log(kv_path: Path | None) -> list[dict[str, Any]]:
    if kv_path is None or not kv_path.is_file():
        return []
    events: list[dict[str, Any]] = []
    with kv_path.open("r", encoding="utf-8", errors="replace") as fp:
        for raw in fp:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            m = KV_EVENT_RE.match(line)
            if m:
                events.append(
                    {
                        "ts_ms": float(m.group(1)),
                        "seq": int(m.group(2)),
                        "tag": m.group(3),
                        "msg": m.group(4),
                    }
                )
                continue
            sm = SLOT_EVENT_RE.match(line)
            if sm:
                events.append(
                    {
                        "ts_ms": -1.0,
                        "seq": int(sm.group(1)),
                        "tag": sm.group(2),
                        "msg": sm.group(3),
                    }
                )
    return events


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>__PAGE_TITLE__</title>
<style>
  :root {
    --bg: #0f1117;
    --bg-panel: #161922;
    --bg-hover: #1e2330;
    --bg-active: #28324a;
    --bg-badge: #212634;
    --border: #2a3040;
    --scroll-track: #141821;
    --scroll-thumb: #3b455e;
    --scroll-thumb-hover: #56658a;
    --text: #e2e8f0;
    --text-dim: #8b95a8;
    --text-muted: #5c667a;
    --cls-color: #7dd3fc;
    --fn-color: #fde047;
    --mod-color: #c084fc;
    --arg-name: #94a3b8;
    --arg-val: #a7f3d0;
    --ret-color: #fca5a5;
    --loc-color: #60a5fa;
    --accent: #38bdf8;
    --dur-fast: #64748b;
    --dur-mid: #38bdf8;
    --dur-slow: #f59e0b;
    --dur-hot: #f43f5e;
    --hl-bg: #243656;
    --hl-bg-hover: #2c4268;
    --hl-border: #f59e0b;
    --font-mono: "JetBrains Mono", "Fira Code", "Cascadia Code", Consolas, monospace;
  }
  [data-theme="light"] {
    --bg: #f8fafc;
    --bg-panel: #ffffff;
    --bg-hover: #f1f5f9;
    --bg-active: #dbeafe;
    --bg-badge: #e2e8f0;
    --border: #cbd5e1;
    --scroll-track: #e2e8f0;
    --scroll-thumb: #94a3b8;
    --scroll-thumb-hover: #64748b;
    --text: #0f172a;
    --text-dim: #475569;
    --text-muted: #94a3b8;
    --cls-color: #0369a1;
    --fn-color: #b45309;
    --mod-color: #7e22ce;
    --arg-name: #64748b;
    --arg-val: #047857;
    --ret-color: #be123c;
    --loc-color: #2563eb;
    --accent: #0284c7;
    --dur-fast: #64748b;
    --dur-mid: #0284c7;
    --dur-slow: #d97706;
    --dur-hot: #e11d48;
    --hl-bg: #dbeafe;
    --hl-bg-hover: #bfdbfe;
    --hl-border: #d97706;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0; height: 100%;
    background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", system-ui, sans-serif;
    font-size: 13px; overflow: hidden;
  }
  /* 醒目易拖拽的横向/纵向滚动滑杆 */
  ::-webkit-scrollbar { width: 12px; height: 12px; }
  ::-webkit-scrollbar-track { background: var(--scroll-track); }
  ::-webkit-scrollbar-thumb {
    background: var(--scroll-thumb); border-radius: 6px;
    border: 2px solid var(--scroll-track);
  }
  ::-webkit-scrollbar-thumb:hover { background: var(--scroll-thumb-hover); }
  ::-webkit-scrollbar-corner { background: var(--scroll-track); }

  .app { display: flex; flex-direction: column; height: 100vh; }

  /* 顶部控制栏 */
  .topbar {
    display: flex; flex-wrap: wrap; align-items: center; gap: 7px;
    padding: 7px 12px; background: var(--bg-panel);
    border-bottom: 1px solid var(--border); z-index: 30;
  }
  .brand {
    font-weight: 700; font-size: 13.5px; color: var(--accent);
    margin-right: 4px; display: flex; align-items: center; gap: 6px;
  }
  .stat-pill {
    font-size: 11px; padding: 2px 7px; border-radius: 999px;
    background: var(--bg-badge); color: var(--text-dim); font-family: var(--font-mono);
  }
  .ctrl-group {
    display: flex; align-items: center; gap: 4px;
    padding-left: 7px; border-left: 1px solid var(--border);
  }
  button, select, input[type="text"] {
    background: var(--bg-badge); color: var(--text);
    border: 1px solid var(--border); border-radius: 5px;
    padding: 4px 7px; font-size: 12px; outline: none;
  }
  button { cursor: pointer; transition: background 0.12s, border-color 0.12s; }
  button:hover { background: var(--bg-hover); border-color: var(--accent); }
  button.active { background: var(--accent); color: #0f172a; font-weight: 600; border-color: var(--accent); }
  input[type="text"] { width: 180px; font-family: var(--font-mono); }
  input[type="text"]:focus { border-color: var(--accent); }
  label.chk {
    display: inline-flex; align-items: center; gap: 4px;
    font-size: 12px; color: var(--text-dim); cursor: pointer; user-select: none;
    padding: 2px 3px;
  }
  label.chk:hover { color: var(--text); }
  .search-stat { font-size: 11px; color: var(--text-dim); min-width: 48px; text-align: center; font-family: var(--font-mono); }

  /* 主体双栏：关键修复 min-width: 0 让右侧容器正常出现底部横向滑杆 */
  .main { display: flex; flex: 1; min-height: 0; min-width: 0; }
  .sidebar {
    width: 300px; min-width: 210px; max-width: 440px; flex-shrink: 0;
    background: var(--bg-panel); border-right: 1px solid var(--border);
    display: flex; flex-direction: column; overflow: hidden;
  }
  .sidebar.hidden { display: none; }
  .side-tabs { display: flex; border-bottom: 1px solid var(--border); }
  .side-tab {
    flex: 1; text-align: center; padding: 7px 6px; font-size: 12px; font-weight: 600;
    cursor: pointer; color: var(--text-dim); border: none; border-radius: 0;
    background: transparent; border-bottom: 2px solid transparent;
  }
  .side-tab.active { color: var(--accent); border-bottom-color: var(--accent); background: var(--bg-hover); }
  .side-filter {
    padding: 6px 8px; border-bottom: 1px solid var(--border);
    display: flex; gap: 4px; flex-wrap: wrap;
  }
  .tag-btn { font-size: 10px; padding: 2px 6px; border-radius: 4px; }
  .side-list { flex: 1; overflow-y: auto; padding: 6px; }
  .bm-item {
    padding: 6px 8px; margin-bottom: 4px; border-radius: 5px;
    cursor: pointer; border: 1px solid transparent;
    font-size: 12px; line-height: 1.4;
  }
  .bm-item:hover { background: var(--bg-hover); border-color: var(--border); }
  .bm-head { display: flex; align-items: center; justify-content: space-between; gap: 6px; margin-bottom: 2px; }
  .bm-tag {
    font-family: var(--font-mono); font-size: 10.5px; font-weight: 700;
    padding: 1px 5px; border-radius: 3px; background: var(--bg-badge);
  }
  .bm-tag.step { color: #38bdf8; }
  .bm-tag.alloc { color: #4ade80; }
  .bm-tag.slot { color: #c084fc; }
  .bm-tag.free { color: #fb923c; }
  .bm-tag.hit { color: #facc15; }
  .bm-tag.ms { color: #f472b6; }
  .bm-seq { font-family: var(--font-mono); font-size: 10.5px; color: var(--text-muted); }
  .bm-msg { font-family: var(--font-mono); font-size: 11px; color: var(--text-dim); word-break: break-all; }

  /* 右侧树视图区：同时承载纵向与横向滚动条（滑杆常驻窗口底边） */
  .content {
    flex: 1; min-width: 0; min-height: 0;
    overflow-x: auto; overflow-y: auto;
    padding: 10px 16px 40px 16px;
  }
  .meta-box {
    margin-bottom: 12px; background: var(--bg-panel); border: 1px solid var(--border);
    border-radius: 6px; padding: 6px 12px; max-width: 100%;
  }
  .meta-box summary { cursor: pointer; font-weight: 600; color: var(--text-dim); font-size: 12px; }
  .meta-grid {
    display: grid; grid-template-columns: repeat(auto-fill, minmax(320px, 1fr));
    gap: 4px 16px; margin-top: 8px; font-family: var(--font-mono); font-size: 11.5px;
  }
  .meta-k { color: var(--text-muted); }
  .meta-v { color: var(--text); word-break: break-all; }

  /* 重要：移除 overflow:hidden，使用 width:max-content 让长行完整撑开横向滑杆 */
  .phase-card {
    margin-bottom: 14px; border: 1px solid var(--border);
    border-radius: 7px; background: var(--bg-panel);
    min-width: 100%; width: max-content;
  }
  .wrap-mode .phase-card { width: 100%; }
  .phase-header {
    padding: 7px 12px; background: var(--bg-badge);
    border-bottom: 1px solid var(--border); border-radius: 6px 6px 0 0;
    display: flex; align-items: center; justify-content: space-between; gap: 20px;
    font-weight: 700; font-size: 12.5px; color: var(--accent);
    cursor: pointer; user-select: none;
    position: sticky; left: 0;
  }
  .phase-body { padding: 6px 10px; font-family: var(--font-mono); font-size: 12px; line-height: 1.55; }
  .phase-card.collapsed .phase-body { display: none; }

  /* 树节点 */
  .tree-ul {
    list-style: none; margin: 0; padding-left: 17px;
    border-left: 1px dashed var(--border);
  }
  .tree-root { padding-left: 2px; border-left: none; }
  .tree-li { margin: 1px 0; }
  .node-row {
    display: flex; align-items: baseline; gap: 5px;
    padding: 1.5px 6px; border-radius: 4px;
    white-space: nowrap; cursor: pointer;
  }
  .wrap-mode .node-row { white-space: pre-wrap; word-break: break-all; }
  .node-row:hover { background: var(--bg-hover); }
  .node-row.row-hl {
    background: var(--hl-bg);
    box-shadow: inset 3px 0 0 var(--hl-border);
    outline: 1px solid rgba(245, 158, 11, 0.5);
  }
  .node-row.row-hl:hover { background: var(--hl-bg-hover); }
  .node-row.flash {
    background: var(--bg-active) !important;
    outline: 1px solid var(--accent);
  }
  .node-row.search-hit { background: rgba(250, 204, 21, 0.14); }
  .node-row.search-current {
    background: rgba(56, 189, 248, 0.26) !important;
    outline: 1px solid var(--accent);
  }

  .twisty {
    display: inline-block; width: 14px; text-align: center;
    cursor: pointer; user-select: none; color: var(--text-dim);
    font-size: 11px; flex-shrink: 0;
  }
  .twisty:hover { color: var(--accent); transform: scale(1.15); }
  .twisty.leaf { color: var(--text-muted); cursor: default; transform: none; }

  .seq-tag { color: var(--text-muted); font-size: 10.5px; flex-shrink: 0; user-select: none; }
  .thread-badge {
    font-size: 10px; padding: 0 5px; border-radius: 3px;
    background: rgba(192, 132, 252, 0.15); color: var(--mod-color);
    border: 1px solid rgba(192, 132, 252, 0.35); flex-shrink: 0;
  }
  .bg-thread-box {
    margin-top: 8px; border-top: 1px dashed var(--border); padding-top: 6px;
  }
  .bg-thread-box > summary {
    cursor: pointer; user-select: none; font-size: 11.5px;
    color: var(--mod-color); padding: 3px 6px; border-radius: 4px;
    background: rgba(192, 132, 252, 0.08); display: inline-block; margin-bottom: 4px;
  }
  .bg-thread-box > summary:hover { background: rgba(192, 132, 252, 0.16); }
  .dur-badge {
    font-size: 10.5px; padding: 0 5px; border-radius: 3px;
    background: var(--bg-badge); flex-shrink: 0;
  }
  .dur-fast { color: var(--dur-fast); }
  .dur-mid { color: var(--dur-mid); font-weight: 600; }
  .dur-slow { color: var(--dur-slow); font-weight: 700; background: rgba(245, 158, 11, 0.14); }
  .dur-hot { color: var(--dur-hot); font-weight: 700; background: rgba(244, 63, 94, 0.16); }

  .n-cls { color: var(--cls-color); font-weight: 600; }
  .n-mod { color: var(--mod-color); }
  .n-fn { color: var(--fn-color); font-weight: 600; }
  .n-args { color: var(--arg-val); }
  .n-arrow { color: var(--text-muted); margin: 0 2px; }
  .n-ret { color: var(--ret-color); }
  .n-cnt {
    font-size: 10px; color: var(--text-muted);
    background: var(--bg-badge); padding: 0 5px; border-radius: 999px;
    cursor: pointer; flex-shrink: 0;
  }

  /* 右侧常驻吸边源码位置胶囊：无论行多长，不用拉滑杆也能直接点击跳转或拷贝！ */
  .loc-box {
    margin-left: auto;
    position: sticky; right: 0;
    display: inline-flex; align-items: center; gap: 4px;
    padding: 0 6px 0 18px;
    background: linear-gradient(90deg, transparent 0%, var(--bg-panel) 14px, var(--bg-panel) 100%);
    flex-shrink: 0;
  }
  .node-row:hover .loc-box {
    background: linear-gradient(90deg, transparent 0%, var(--bg-hover) 14px, var(--bg-hover) 100%);
  }
  .node-row.row-hl .loc-box {
    background: linear-gradient(90deg, transparent 0%, var(--hl-bg) 14px, var(--hl-bg) 100%);
  }
  .node-row.row-hl:hover .loc-box {
    background: linear-gradient(90deg, transparent 0%, var(--hl-bg-hover) 14px, var(--hl-bg-hover) 100%);
  }
  .n-loc {
    color: var(--loc-color); font-size: 11px; text-decoration: none;
    opacity: 0.92; user-select: text; cursor: pointer;
  }
  .n-loc:hover { opacity: 1; text-decoration: underline; }
  .copy-btn {
    font-size: 10px; padding: 0px 5px;
    background: var(--bg-badge); border: 1px solid var(--border);
    color: var(--text-dim); border-radius: 3px; line-height: 1.4;
  }
  .copy-btn:hover { color: var(--accent); border-color: var(--accent); }
  .parent-btn {
    color: var(--loc-color);
    border-color: rgba(96, 165, 250, 0.36);
  }
  .parent-btn:hover { color: var(--accent); border-color: var(--accent); }

  .ipc-dot {
    display: inline-block; width: 7px; height: 7px; border-radius: 50%;
    background: #64748b; margin-right: 2px;
  }
  .ipc-dot.online { background: #22c55e; box-shadow: 0 0 6px #22c55e; }

  .special-collapsed {
    color: var(--mod-color); font-style: italic; font-size: 11.5px;
    padding: 2px 8px; opacity: 0.9;
  }
  .special-ccall { color: var(--text-dim); font-size: 11px; }
  .special-warn { color: var(--dur-hot); font-weight: 700; padding: 4px 8px; }
  .toast {
    position: fixed; bottom: 22px; right: 24px; padding: 7px 14px;
    max-width: min(780px, 92vw); overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
    background: var(--accent); color: #0f172a; font-weight: 600;
    border-radius: 6px; font-size: 12px; display: none; z-index: 99;
    box-shadow: 0 4px 14px rgba(0,0,0,0.35);
  }
</style>
</head>
<body>
<div class="app">
  <div class="topbar">
    <div class="brand">
      <button id="btnToggleSide" title="切换左侧书签导航栏">☰</button>
      <span>__SHORT_TITLE__</span>
      <span class="stat-pill" id="statSummary"></span>
    </div>

    <div class="ctrl-group" title="按调用栈深度一键折叠或展开">
      <span style="color:var(--text-dim);font-size:11.5px;">层级:</span>
      <button data-depth="0">折叠</button>
      <button data-depth="1">L1</button>
      <button data-depth="2" class="active">L2</button>
      <button data-depth="3">L3</button>
      <button data-depth="4">L4</button>
      <button data-depth="99">全部</button>
    </div>

    <div class="ctrl-group">
      <input type="text" id="searchInput" placeholder="搜索类名/函数/参数 (Enter)...">
      <button id="btnPrev" title="上一个匹配">↑</button>
      <button id="btnNext" title="下一个匹配">↓</button>
      <span class="search-stat" id="searchStat">0/0</span>
    </div>

    <div class="ctrl-group">
      <label class="chk" title="隐藏 Python 首次 import 模块产生的 ::<module>() 节点（其内部调用会自动上提保留）">
        <input type="checkbox" id="chkHideModule" checked> 隐藏 &lt;module&gt;
      </label>
      <label class="chk" title="隐藏 vllm.utils / logging_utils / plugins / envs 辅助包装与日志格式化节点（内部业务子调用会自动上提，不会断树）">
        <input type="checkbox" id="chkHideUtils"> 隐藏 utils/日志/plugins
      </label>
      <select id="selMinDur" title="只显示耗时达到阈值的调用分支">
        <option value="0">耗时: 全部</option>
        <option value="0.1">≥ 0.1 ms</option>
        <option value="1">≥ 1 ms</option>
        <option value="10">≥ 10 ms</option>
        <option value="100">≥ 100 ms</option>
      </select>
    </div>

    <div class="ctrl-group">
      <label class="chk" title="长参数自动换行显示">
        <input type="checkbox" id="chkWrap"> 换行
      </label>
      <button id="btnClearHl" style="display:none;" title="清除所有已高亮的条目">清除高亮</button>
      <span class="ipc-dot" id="ipcDot" title="Cursor 本地跳转服务状态"></span>
      <select id="selIdeScheme" title="点击 @ 文件:行号 时的跳转方式">
        <option value="auto">跳转: 自动 (优先IPC直跳 / SSH远程Cursor)</option>
        <option value="cursor-ssh">跳转: Cursor (SSH 远程窗口)</option>
        <option value="vscode-ssh">跳转: VS Code (SSH 远程窗口)</option>
        <option value="cursor-local">跳转: Cursor (纯本地文件)</option>
        <option value="copy">点击仅复制 路径:行号</option>
      </select>
      <input type="text" id="sshHostInput" style="width:128px;" placeholder="SSH主机名(如p40)" title="填写 Cursor 左下角绿色状态栏 'SSH: xxx' 中的主机名，外部浏览器点击即可唤醒该远程窗口">
      <button id="btnTheme" title="切换深色/浅色主题">☀/☾</button>
    </div>
  </div>

  <div class="main">
    <aside class="sidebar" id="sidebar">
      <div class="side-tabs">
        <button class="side-tab active" data-tab="kv">KV 语义事件 (<span id="kvCount">0</span>)</button>
        <button class="side-tab" data-tab="ms">核心里程碑 (<span id="msCount">0</span>)</button>
      </div>
      <div class="side-filter" id="kvFilterBar"></div>
      <div class="side-list" id="sideList"></div>
    </aside>

    <main class="content" id="contentArea">
      <details class="meta-box">
        <summary>运行环境、源码根路径设置与使用提示 (点击展开)</summary>
        <div style="margin-top:8px;display:flex;flex-wrap:wrap;align-items:center;gap:10px;font-size:12px;">
          <span style="color:var(--text-dim);">远端仓库绝对路径:</span>
          <input type="text" id="repoRootInput" style="width:360px;" value="__REPO_ROOT__">
          <span style="color:var(--text-dim);">IPC 服务地址:</span>
          <input type="text" id="ipcUrlInput" style="width:200px;" value="http://127.0.0.1:__SERVE_PORT__">
        </div>
        <div class="meta-grid" id="metaGrid"></div>
      </details>
      <div id="phasesContainer"></div>
    </main>
  </div>
</div>
<div class="toast" id="toast"></div>

<script id="trace-payload" type="application/json">__JSON_PAYLOAD__</script>
<script>
(() => {
  const PAYLOAD = JSON.parse(document.getElementById("trace-payload").textContent);
  const { meta, phases, milestones, kv_events, stats } = PAYLOAD;

  const nodeById = new Map();
  const parentById = new Map();
  const phaseOfNode = new Map();
  const seqIndex = [];

  function indexTree(nodes, parentId, phaseIdx) {
    for (const n of nodes) {
      const id = n[0];
      nodeById.set(id, n);
      parentById.set(id, parentId);
      phaseOfNode.set(id, phaseIdx);
      if (n[2] > 0) seqIndex.push({ seq: n[2], id, thread: n[6] });
      if (n[12] && n[12].length) indexTree(n[12], id, phaseIdx);
    }
  }
  phases.forEach((p, idx) => indexTree(p.roots, 0, idx));
  seqIndex.sort((a, b) => a.seq - b.seq);

  let hideModule = true;
  let hideUtils = false;
  let minDur = 0;
  let currentMaxDepth = 2;
  let activeSideTab = kv_events.length > 0 ? "kv" : "ms";
  let kvTagFilter = "ALL";
  let searchHits = [];
  let searchCursor = -1;
  let searchQuery = "";
  let ipcOnline = false;
  const highlightedIds = new Set();
  let lastJumpId = 0;

  const statSummary = document.getElementById("statSummary");
  const phasesContainer = document.getElementById("phasesContainer");
  const sideList = document.getElementById("sideList");
  const kvFilterBar = document.getElementById("kvFilterBar");
  const repoRootInput = document.getElementById("repoRootInput");
  const ipcUrlInput = document.getElementById("ipcUrlInput");
  const selIdeScheme = document.getElementById("selIdeScheme");
  const sshHostInput = document.getElementById("sshHostInput");
  const ipcDot = document.getElementById("ipcDot");
  const toastEl = document.getElementById("toast");
  const btnClearHl = document.getElementById("btnClearHl");

  // 恢复持久化的跳转设置
  try {
    const savedHost = localStorage.getItem("vllm_trace_ssh_host");
    if (savedHost) sshHostInput.value = savedHost;
    const savedScheme = localStorage.getItem("vllm_trace_ide_scheme");
    if (savedScheme) selIdeScheme.value = savedScheme;
  } catch (_) {}

  sshHostInput.addEventListener("input", () => {
    try { localStorage.setItem("vllm_trace_ssh_host", sshHostInput.value.trim()); } catch (_) {}
  });
  selIdeScheme.addEventListener("change", () => {
    try { localStorage.setItem("vllm_trace_ide_scheme", selIdeScheme.value); } catch (_) {}
    sshHostInput.style.display = selIdeScheme.value === "copy" || selIdeScheme.value === "cursor-local" ? "none" : "";
  });

  // 自动探测是否由 --serve 打开，或本机 18765 端口 IPC 服务是否在线
  function getIpcBase() {
    if (location.protocol.startsWith("http") && location.port) {
      // 如果当前页面本身就跑在 --serve 下，优先尝试同源 /_ping
      return location.origin;
    }
    return ipcUrlInput.value.replace(/\/+$/, "");
  }

  async function checkIpcServer() {
    const candidates = [];
    if (location.protocol.startsWith("http")) candidates.push(location.origin);
    candidates.push(ipcUrlInput.value.replace(/\/+$/, ""));
    for (const base of candidates) {
      try {
        const ctl = new AbortController();
        setTimeout(() => ctl.abort(), 600);
        const r = await fetch(`${base}/_ping`, { signal: ctl.signal });
        if (r.ok) {
          ipcUrlInput.value = base;
          ipcOnline = true;
          ipcDot.classList.add("online");
          ipcDot.title = `Cursor IPC 桥接在线 (${base})：点击源码链接将直接在当前远程 Cursor 窗口打开对应行`;
          return;
        }
      } catch (_) {}
    }
    ipcOnline = false;
    ipcDot.classList.remove("online");
    ipcDot.title = "未检测到 --serve 进程：将使用 SSH 远程 URI 协议 (cursor://vscode-remote/ssh-remote+...) 唤醒 Cursor";
  }
  checkIpcServer();

  // 兼容 HTTP / iframe / 非安全上下文的可靠剪贴板拷贝
  function copyText(text, toastMsg) {
    const msg = toastMsg || `已复制: ${text}`;
    if (navigator.clipboard && window.isSecureContext) {
      navigator.clipboard.writeText(text).then(
        () => showToast(msg),
        () => fallbackCopy(text, msg)
      );
    } else {
      fallbackCopy(text, msg);
    }
  }

  function fallbackCopy(text, toastMsg) {
    const msg = toastMsg || `已复制: ${text}`;
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.left = "-9999px";
    document.body.appendChild(ta);
    ta.focus();
    ta.select();
    try {
      document.execCommand("copy");
      showToast(msg);
    } catch (_) {
      showToast(`复制受限，请直接选中文字 Ctrl+C: ${text}`);
    }
    document.body.removeChild(ta);
  }

  statSummary.textContent = `${stats.total_calls.toLocaleString()} 调用 | ${phases.length} 阶段`;
  document.getElementById("kvCount").textContent = kv_events.length;
  document.getElementById("msCount").textContent = milestones.length;

  const metaGrid = document.getElementById("metaGrid");
  for (const [k, v] of Object.entries(meta)) {
    const div = document.createElement("div");
    div.innerHTML = `<span class="meta-k">${esc(k)}:</span> <span class="meta-v">${esc(v)}</span>`;
    metaGrid.appendChild(div);
  }

  function showToast(msg) {
    toastEl.textContent = msg;
    toastEl.style.display = "block";
    clearTimeout(showToast._t);
    showToast._t = setTimeout(() => { toastEl.style.display = "none"; }, 2000);
  }

  function esc(s) {
    if (!s) return "";
    return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }

  const NOISE_PREFIX_RE = /^vllm\.(utils|logger|logging_utils|plugins|envs)\b/;
  function isNoiseUtilNode(n) {
    if (n[1] !== 0) return false;
    const label = n[7] || "";
    const loc = n[10] || "";
    return NOISE_PREFIX_RE.test(label) || loc.startsWith("vllm/logging_utils/");
  }

  // 判断节点是否应“透明跳过（隐藏自身，但将其内部可见业务子节点平滑上提）”
  function isTransparentSkipped(n) {
    if (n[1] !== 0) return false;
    const label = n[7] || "";
    if (hideModule && label.endsWith("::<module>")) return true;
    if (hideUtils && isNoiseUtilNode(n)) return true;
    return false;
  }

  function isNodeVisible(n) {
    const kind = n[1];
    const dur = n[5];
    if (isTransparentSkipped(n)) return false;
    if (minDur > 0 && kind === 0) {
      if (dur >= 0 && dur < minDur && !hasSlowDescendant(n, minDur)) return false;
    }
    return true;
  }

  function hasSlowDescendant(n, threshold) {
    const ch = n[12];
    for (let i = 0; i < ch.length; i++) {
      if (ch[i][5] >= threshold || hasSlowDescendant(ch[i], threshold)) return true;
    }
    return false;
  }

  function collectVisibleList(raw) {
    if (!raw || !raw.length) return [];
    const out = [];
    for (let i = 0; i < raw.length; i++) {
      const c = raw[i];
      if (isTransparentSkipped(c)) {
        const lifted = collectVisibleList(c[12]);
        for (let j = 0; j < lifted.length; j++) out.push(lifted[j]);
        continue;
      }
      if (isNodeVisible(c)) out.push(c);
    }
    return out;
  }

  function getVisibleChildren(n) {
    return collectVisibleList(n[12]);
  }

  function formatLabelHtml(label) {
    if (label.includes("::")) {
      const idx = label.indexOf("::");
      return `<span class="n-cls">${esc(label.slice(0, idx))}</span>::<span class="n-fn">${esc(label.slice(idx + 2))}</span>`;
    }
    const dot = label.lastIndexOf(".");
    if (dot === -1) return `<span class="n-fn">${esc(label)}</span>`;
    let owner = label.slice(0, dot);
    const fn = label.slice(dot + 1);
    let ownerHtml = esc(owner).replace(/\[([^\]]+)\]/g, `<span class="n-mod">[$1]</span>`);
    return `<span class="n-cls">${ownerHtml}</span>.<span class="n-fn">${esc(fn)}</span>`;
  }

  // 将单个节点的原始标签规整为简洁的 "类名.函数名" 或 "函数名"（剥离实例序号 #N 与模块路径 [xxx]）
  function formatStackFrame(label) {
    if (!label) return "";
    if (label.includes("::")) {
      const idx = label.indexOf("::");
      const qual = label.slice(idx + 2).replace(/\.<locals>\./g, ".");
      if (qual === "<module>") {
        return `${label.slice(0, idx)}::<module>`;
      }
      return qual;
    }
    return label.replace(/#\d+/g, "").replace(/\[[^\]]*\]/g, "");
  }

  // 向上回溯调用链，生成单行调用栈: func1 -> func2 -> func3
  function buildCallStackText(targetId) {
    const frames = [];
    let cur = targetId;
    while (cur && cur !== 0) {
      const node = nodeById.get(cur);
      if (node) {
        if (node[1] === 0) {
          if (cur === targetId || !isTransparentSkipped(node)) {
            frames.push(formatStackFrame(node[7]));
          }
        } else if (cur === targetId) {
          frames.push(node[7].replace(/^\[C-CALL\]\s*/, ""));
        }
      }
      cur = parentById.get(cur) || 0;
    }
    frames.reverse();
    return frames.join(" -> ");
  }

  // 查找当前节点的父函数节点（自动跳过被透明隐藏上提的节点）
  function resolveParentCallNode(id) {
    let pid = parentById.get(id) || 0;
    while (pid && pid !== 0) {
      const pn = nodeById.get(pid);
      if (!pn) break;
      if (pn[1] === 0 && !isTransparentSkipped(pn)) {
        if (pn[10]) return pn;
      }
      pid = parentById.get(pid) || 0;
    }
    return null;
  }

  function isRowHighlighted(id) {
    return highlightedIds.has(id) || lastJumpId === id;
  }

  function syncClearHlBtn() {
    const cnt = highlightedIds.size + (lastJumpId && !highlightedIds.has(lastJumpId) ? 1 : 0);
    if (cnt > 0) {
      btnClearHl.style.display = "";
      btnClearHl.textContent = cnt > 1 ? `清除高亮 (${cnt})` : "清除高亮";
    } else {
      btnClearHl.style.display = "none";
    }
  }

  function syncRowHighlightDom(id) {
    if (!id) return;
    const li = domLiById.get(id);
    if (!li) return;
    const row = li.querySelector(":scope > .node-row");
    if (row) {
      row.classList.toggle("row-hl", isRowHighlighted(id));
    }
  }

  // 点击条目：高亮该条目；再次点击已高亮条目：取消高亮
  function toggleRowHighlight(id) {
    if (isRowHighlighted(id)) {
      highlightedIds.delete(id);
      if (lastJumpId === id) lastJumpId = 0;
    } else {
      highlightedIds.add(id);
    }
    syncRowHighlightDom(id);
    syncClearHlBtn();
  }

  // 点击行号/父函数跳转代码时自动标记最近跳转行，切回页面可立即定位
  function markJumpHighlight(id) {
    if (!id) return;
    const prev = lastJumpId;
    lastJumpId = id;
    if (prev && prev !== id) syncRowHighlightDom(prev);
    syncRowHighlightDom(id);
    syncClearHlBtn();
  }

  function clearAllHighlights() {
    highlightedIds.clear();
    lastJumpId = 0;
    document.querySelectorAll(".node-row.row-hl").forEach(el => el.classList.remove("row-hl"));
    syncClearHlBtn();
  }

  function durBadgeHtml(dur) {
    if (dur < 0) {
      return `<span class="dur-badge dur-fast" title="后台守护线程常驻阻塞，或录制结束时尚未返回">未返回</span>`;
    }
    let cls = "dur-fast";
    if (dur >= 100) cls = "dur-hot";
    else if (dur >= 10) cls = "dur-slow";
    else if (dur >= 1) cls = "dur-mid";
    const txt = dur >= 100 ? `${dur.toFixed(1)}ms` : `${dur.toFixed(3)}ms`;
    return `<span class="dur-badge ${cls}">${txt}</span>`;
  }

  function buildStaticUri(loc, mode) {
    const root = repoRootInput.value.replace(/\/+$/, "");
    const fullWithLine = `${root}/${loc}:1`;
    if (mode === "cursor-local") {
      return root.startsWith("/") ? `cursor://file${fullWithLine}` : `cursor://file/${fullWithLine}`;
    }
    const ide = mode === "vscode-ssh" ? "vscode" : "cursor";
    const host = sshHostInput.value.trim();
    if (!host) return "";
    return `${ide}://vscode-remote/ssh-remote+${encodeURIComponent(host)}${fullWithLine.startsWith("/") ? "" : "/"}${fullWithLine}`;
  }

  async function handleOpenSource(e, loc, sourceNodeId, targetDesc) {
    e.preventDefault();
    e.stopPropagation();
    if (sourceNodeId) {
      markJumpHighlight(sourceNodeId);
    }
    const desc = targetDesc ? `${targetDesc} (${loc})` : loc;
    const mode = selIdeScheme.value;
    if (mode === "copy") {
      copyText(loc, `已复制: ${desc}`);
      return;
    }

    // 优先使用本地 IPC 桥接服务直接在当前已打开的远程 Cursor 窗口打开文件+行号
    if (mode === "auto") {
      const base = ipcUrlInput.value.replace(/\/+$/, "");
      try {
        const r = await fetch(`${base}/_open?loc=${encodeURIComponent(loc)}`);
        if (r.ok) {
          const data = await r.json();
          if (data.ok) {
            ipcOnline = true;
            ipcDot.classList.add("online");
            showToast(`已在 Cursor 打开: ${desc}`);
            return;
          }
        }
      } catch (_) {
        ipcOnline = false;
        ipcDot.classList.remove("online");
      }
    }

    // 回退到 SSH 远程 URI 协议 (外部浏览器可前台唤醒已连接的远程 Cursor 窗口)
    const effectiveMode = mode === "auto" ? "cursor-ssh" : mode;
    if (effectiveMode === "cursor-ssh" || effectiveMode === "vscode-ssh") {
      if (!sshHostInput.value.trim()) {
        sshHostInput.focus();
        copyText(loc);
        showToast(`请先在顶栏填写 SSH 主机名 (或运行 --serve 免配置直跳)；已为你复制 ${loc}`);
        return;
      }
    }
    const uri = buildStaticUri(loc, effectiveMode);
    if (uri) {
      window.location.href = uri;
    }
  }

  const domLiById = new Map();

  function bindRowHighlightClick(rowEl, id) {
    rowEl.onclick = () => {
      const sel = window.getSelection ? window.getSelection().toString() : "";
      if (sel && sel.length > 0) return;
      toggleRowHighlight(id);
    };
  }

  function appendLocBox(rowEl, id, loc, includeStackBtn) {
    const parentNode = resolveParentCallNode(id);
    if (!loc && !(parentNode && parentNode[10]) && !includeStackBtn) return;

    const locBox = document.createElement("span");
    locBox.className = "loc-box";

    if (loc) {
      const a = document.createElement("a");
      a.className = "n-loc";
      a.textContent = `@ ${loc}`;
      a.href = `#${loc}`;
      a.title = `点击在远程 Cursor 中打开 ${loc}`;
      a.onclick = (e) => handleOpenSource(e, loc, id);
      locBox.appendChild(a);
    }

    if (parentNode && parentNode[10]) {
      const parentLoc = parentNode[10];
      const parentShort = formatStackFrame(parentNode[7]);
      const pBtn = document.createElement("button");
      pBtn.className = "copy-btn parent-btn";
      pBtn.textContent = "↑父函数";
      pBtn.title = `点击跳转到父函数源码: ${parentShort} (@ ${parentLoc})\n按住 Alt 点击可在当前调用树中定位父节点`;
      pBtn.onclick = (e) => {
        e.preventDefault();
        e.stopPropagation();
        if (e.altKey) {
          revealAndFocusNode(parentNode[0]);
          return;
        }
        handleOpenSource(e, parentLoc, id, `父函数 ${parentShort}`);
      };
      locBox.appendChild(pBtn);
    }

    if (loc) {
      const cpBtn = document.createElement("button");
      cpBtn.className = "copy-btn";
      cpBtn.textContent = "复制";
      cpBtn.title = "复制 相对路径:行号 (可在 Cursor 按 Ctrl+P 粘贴回车直达)";
      cpBtn.onclick = (e) => {
        e.stopPropagation();
        copyText(loc);
      };
      locBox.appendChild(cpBtn);
    }

    if (includeStackBtn) {
      const stackBtn = document.createElement("button");
      stackBtn.className = "copy-btn";
      stackBtn.textContent = "调用栈";
      stackBtn.title = "复制当前条目往上的单行调用栈 (func1 -> func2 -> func3)";
      stackBtn.onclick = (e) => {
        e.stopPropagation();
        const stackText = buildCallStackText(id);
        const depthCnt = stackText ? stackText.split(" -> ").length : 0;
        copyText(stackText, `已复制调用栈 (${depthCnt} 层): ${stackText}`);
      };
      locBox.appendChild(stackBtn);
    }

    rowEl.appendChild(locBox);
  }

  function createNodeLi(n, relDepth, expandLimit) {
    const id = n[0];
    const kind = n[1];
    const seq = n[2];
    const dur = n[5];
    const thread = n[6];
    const label = n[7];
    const args = n[8];
    const ret = n[9];
    const loc = n[10];
    const skipNote = n[11];

    const li = document.createElement("li");
    li.className = "tree-li";
    li.dataset.nid = id;

    if (kind !== 0) {
      const div = document.createElement("div");
      const cls = kind === 1 ? "special-collapsed" : (kind === 2 ? "special-ccall" : "special-warn");
      div.className = `node-row ${cls}`;
      if (isRowHighlighted(id)) {
        div.classList.add("row-hl");
      }
      const tBadge = thread && thread !== "MainThread" ? `<span class="thread-badge">🧵 ${esc(thread)}</span>` : "";
      div.innerHTML = `<span class="twisty leaf">·</span><span class="seq-tag">#${String(seq).padStart(6, "0")}</span>${tBadge}<span>${esc(label)}</span>`;
      if (kind === 2) {
        appendLocBox(div, id, "", true);
      }
      bindRowHighlightClick(div, id);
      li.appendChild(div);
      domLiById.set(id, li);
      return li;
    }

    const visChildren = getVisibleChildren(n);
    const hasKids = visChildren.length > 0;
    const shouldOpen = hasKids && relDepth < expandLimit && (expandLimit >= 99 || visChildren.length <= 250);

    const row = document.createElement("div");
    row.className = "node-row";
    if (isRowHighlighted(id)) {
      row.classList.add("row-hl");
    }
    if (searchQuery && matchesQuery(n, searchQuery)) {
      row.classList.add("search-hit");
    }

    const twisty = document.createElement("span");
    twisty.className = hasKids ? "twisty" : "twisty leaf";
    twisty.textContent = hasKids ? (shouldOpen ? "▾" : "▸") : "·";
    row.appendChild(twisty);

    const seqSpan = document.createElement("span");
    seqSpan.className = "seq-tag";
    seqSpan.textContent = `#${String(seq).padStart(6, "0")}`;
    row.appendChild(seqSpan);

    if (thread && thread !== "MainThread") {
      const thSpan = document.createElement("span");
      thSpan.className = "thread-badge";
      thSpan.textContent = `🧵 ${thread}`;
      thSpan.title = `并发/后台线程: ${thread}`;
      row.appendChild(thSpan);
    }

    row.insertAdjacentHTML("beforeend", durBadgeHtml(dur));

    if (hasKids) {
      const cntBadge = document.createElement("span");
      cntBadge.className = "n-cnt";
      cntBadge.textContent = `${visChildren.length}`;
      cntBadge.title = `包含 ${visChildren.length} 个直接子调用 (点击展开/折叠)`;
      cntBadge.onclick = (e) => { e.stopPropagation(); toggleNode(id, li, n, relDepth); };
      row.appendChild(cntBadge);
    }

    const sigSpan = document.createElement("span");
    let sigHtml = `${formatLabelHtml(label)}(<span class="n-args">${esc(args)}</span>)`;
    if (ret !== "") {
      sigHtml += `<span class="n-arrow">=&gt;</span><span class="n-ret">${esc(ret)}</span>`;
    }
    if (skipNote) {
      sigHtml += ` <span class="n-cnt">${esc(skipNote)}</span>`;
    }
    sigSpan.innerHTML = sigHtml;
    row.appendChild(sigSpan);

    appendLocBox(row, id, loc, true);

    if (hasKids) {
      twisty.onclick = (e) => { e.stopPropagation(); toggleNode(id, li, n, relDepth); };
      sigSpan.style.cursor = "pointer";
      sigSpan.ondblclick = () => toggleNode(id, li, n, relDepth);
    }
    bindRowHighlightClick(row, id);

    li.appendChild(row);
    domLiById.set(id, li);

    if (shouldOpen) {
      renderChildrenUl(li, visChildren, relDepth + 1, expandLimit);
      li.dataset.open = "1";
    } else {
      li.dataset.open = "0";
    }
    return li;
  }

  function renderChildrenUl(parentLi, visChildren, nextDepth, expandLimit) {
    let ul = parentLi.querySelector(":scope > ul.tree-ul");
    if (!ul) {
      ul = document.createElement("ul");
      ul.className = "tree-ul";
      const frag = document.createDocumentFragment();
      for (let i = 0; i < visChildren.length; i++) {
        frag.appendChild(createNodeLi(visChildren[i], nextDepth, expandLimit));
      }
      ul.appendChild(frag);
      parentLi.appendChild(ul);
    }
    ul.style.display = "block";
  }

  function toggleNode(id, li, n, relDepth, forceOpen) {
    const isOpen = li.dataset.open === "1";
    const targetOpen = forceOpen !== undefined ? forceOpen : !isOpen;
    const twisty = li.querySelector(":scope > .node-row > .twisty");
    if (targetOpen) {
      const visChildren = getVisibleChildren(n);
      if (!visChildren.length) return;
      renderChildrenUl(li, visChildren, relDepth + 1, 0);
      li.dataset.open = "1";
      if (twisty) twisty.textContent = "▾";
    } else {
      const ul = li.querySelector(":scope > ul.tree-ul");
      if (ul) ul.style.display = "none";
      li.dataset.open = "0";
      if (twisty) twisty.textContent = "▸";
    }
  }

  function renderAllPhases(expandLimit) {
    domLiById.clear();
    phasesContainer.innerHTML = "";
    const frag = document.createDocumentFragment();

    phases.forEach((p, pIdx) => {
      const card = document.createElement("section");
      card.className = "phase-card";
      card.dataset.pidx = pIdx;

      const header = document.createElement("div");
      header.className = "phase-header";
      header.innerHTML = `<span>[+${p.ts_ms.toFixed(2)}ms] ${esc(p.title)}</span><span style="font-size:11px;color:var(--text-dim);">点击标题折叠阶段 ▾</span>`;
      header.onclick = () => card.classList.toggle("collapsed");
      card.appendChild(header);

      const body = document.createElement("div");
      body.className = "phase-body";
      const rootUl = document.createElement("ul");
      rootUl.className = "tree-ul tree-root";

      const visRoots = collectVisibleList(p.roots);
      const hasMain = visRoots.some(r => !r[6] || r[6] === "MainThread");
      const primaryThread = hasMain ? "MainThread" : (visRoots[0] ? visRoots[0][6] : "MainThread");
      const bgGroups = new Map();

      for (const r of visRoots) {
        const th = r[6] || "MainThread";
        if (th === primaryThread) {
          rootUl.appendChild(createNodeLi(r, 0, expandLimit));
        } else {
          if (!bgGroups.has(th)) bgGroups.set(th, []);
          bgGroups.get(th).push(r);
        }
      }
      body.appendChild(rootUl);

      // 将后台/并发辅助线程单独归组到卡片底部折叠区，避免穿插在主线程末尾造成序号倒跳错觉
      for (const [thName, bgRoots] of bgGroups.entries()) {
        const details = document.createElement("details");
        details.className = "bg-thread-box";
        const isTelemetry = thName.includes("usage");
        if (!isTelemetry && expandLimit >= 99) {
          details.open = true;
        }
        const firstSeq = String(bgRoots[0][2]).padStart(6, "0");
        const summary = document.createElement("summary");
        summary.textContent = `🧵 并发/后台线程 [${thName}] · ${bgRoots.length} 个根调用 (起始 #${firstSeq}，独立于主线程栈)`;
        details.appendChild(summary);

        const bgUl = document.createElement("ul");
        bgUl.className = "tree-ul tree-root";
        for (const br of bgRoots) {
          bgUl.appendChild(createNodeLi(br, 0, expandLimit));
        }
        details.appendChild(bgUl);
        body.appendChild(details);
      }

      card.appendChild(body);
      frag.appendChild(card);
    });

    phasesContainer.appendChild(frag);
  }

  function revealAndFocusNode(targetId) {
    const n = nodeById.get(targetId);
    if (!n) return;

    let needRerender = false;
    if (hideModule && n[7].endsWith("::<module>")) {
      hideModule = false;
      document.getElementById("chkHideModule").checked = false;
      needRerender = true;
    }
    if (hideUtils && isNoiseUtilNode(n)) {
      hideUtils = false;
      document.getElementById("chkHideUtils").checked = false;
      needRerender = true;
    }
    if (minDur > 0 && !isNodeVisible(n)) {
      minDur = 0;
      document.getElementById("selMinDur").value = "0";
      needRerender = true;
    }
    if (needRerender) {
      renderAllPhases(currentMaxDepth);
    }

    const chain = [];
    let cur = targetId;
    while (cur && cur !== 0) {
      chain.push(cur);
      cur = parentById.get(cur) || 0;
    }
    chain.reverse();

    const pIdx = phaseOfNode.get(targetId);
    const card = phasesContainer.querySelector(`.phase-card[data-pidx="${pIdx}"]`);
    if (card) card.classList.remove("collapsed");

    for (let i = 0; i < chain.length - 1; i++) {
      const ancId = chain[i];
      const ancLi = domLiById.get(ancId);
      const ancNode = nodeById.get(ancId);
      if (ancLi && ancNode) {
        const bgBox = ancLi.closest("details.bg-thread-box");
        if (bgBox) bgBox.open = true;
        toggleNode(ancId, ancLi, ancNode, i, true);
      }
    }

    const targetLi = domLiById.get(targetId);
    if (!targetLi) return;
    const bgBox = targetLi.closest("details.bg-thread-box");
    if (bgBox) bgBox.open = true;
    const row = targetLi.querySelector(":scope > .node-row");
    if (!row) return;

    document.querySelectorAll(".node-row.flash").forEach(el => el.classList.remove("flash"));
    row.classList.add("flash");
    row.scrollIntoView({ behavior: "smooth", block: "center", inline: "nearest" });
  }

  function findNearestNodeBySeq(targetSeq) {
    if (!seqIndex.length) return null;
    // 优先匹配主线程且当前未被透明隐藏的业务节点，避免误跳到后台线程或被折叠的包装层
    const pool = seqIndex.filter(it => {
      const nd = nodeById.get(it.id);
      return nd && (!it.thread || it.thread === "MainThread") && !isTransparentSkipped(nd);
    });
    const arr = pool.length ? pool : seqIndex;
    let lo = 0, hi = arr.length - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (arr[mid].seq < targetSeq) lo = mid + 1;
      else hi = mid;
    }
    let best = arr[lo];
    if (lo > 0 && Math.abs(arr[lo - 1].seq - targetSeq) < Math.abs(best.seq - targetSeq)) {
      best = arr[lo - 1];
    }
    return best.id;
  }

  function tagColorClass(tag) {
    if (tag.startsWith("STEP")) return "step";
    if (tag.includes("ALLOC") || tag.includes("INIT")) return "alloc";
    if (tag.includes("SLOT")) return "slot";
    if (tag.includes("FREE") || tag.includes("PREEMPT")) return "free";
    if (tag.includes("HIT")) return "hit";
    return "ms";
  }

  function renderSidebar() {
    sideList.innerHTML = "";
    kvFilterBar.innerHTML = "";

    if (activeSideTab === "kv") {
      const tags = ["ALL", "STEP", "ALLOC", "SLOT", "FREE", "HIT"];
      kvFilterBar.style.display = "flex";
      tags.forEach(t => {
        const b = document.createElement("button");
        b.className = "tag-btn" + (kvTagFilter === t ? " active" : "");
        b.textContent = t;
        b.onclick = () => { kvTagFilter = t; renderSidebar(); };
        kvFilterBar.appendChild(b);
      });

      const frag = document.createDocumentFragment();
      kv_events.forEach(ev => {
        if (kvTagFilter !== "ALL" && !ev.tag.includes(kvTagFilter)) return;
        const item = document.createElement("div");
        item.className = "bm-item";
        const tsTxt = ev.ts_ms >= 0 ? `+${ev.ts_ms.toFixed(1)}ms ` : "";
        item.innerHTML = `
          <div class="bm-head">
            <span class="bm-tag ${tagColorClass(ev.tag)}">${esc(ev.tag)}</span>
            <span class="bm-seq">${tsTxt}seq~${String(ev.seq).padStart(6, "0")}</span>
          </div>
          <div class="bm-msg">${esc(ev.msg)}</div>
        `;
        item.onclick = () => {
          const nid = findNearestNodeBySeq(ev.seq);
          if (nid) revealAndFocusNode(nid);
        };
        frag.appendChild(item);
      });
      if (!kv_events.length) {
        sideList.innerHTML = `<div style="padding:14px;color:var(--text-muted);">未检测到同目录 kv_events.log，可切换到「核心里程碑」标签页导航。</div>`;
      } else {
        sideList.appendChild(frag);
      }
    } else {
      kvFilterBar.style.display = "none";
      const frag = document.createDocumentFragment();
      milestones.forEach(ms => {
        const item = document.createElement("div");
        item.className = "bm-item";
        item.innerHTML = `
          <div class="bm-head">
            <span class="bm-tag ms">${esc(ms.title)}</span>
            <span class="bm-seq">+${ms.ts_ms}ms #${String(ms.seq).padStart(6, "0")}</span>
          </div>
          <div class="bm-msg">${esc(ms.label)}</div>
        `;
        item.onclick = () => revealAndFocusNode(ms.node_id);
        frag.appendChild(item);
      });
      sideList.appendChild(frag);
    }
  }

  function matchesQuery(n, q) {
    if (n[1] !== 0) return false;
    return (
      n[7].toLowerCase().includes(q) ||
      n[8].toLowerCase().includes(q) ||
      n[10].toLowerCase().includes(q)
    );
  }

  function runSearch(q) {
    searchQuery = q.trim().toLowerCase();
    searchHits = [];
    searchCursor = -1;
    document.querySelectorAll(".node-row.search-hit, .node-row.search-current").forEach(el => {
      el.classList.remove("search-hit", "search-current");
    });

    if (!searchQuery) {
      document.getElementById("searchStat").textContent = "0/0";
      return;
    }

    for (const [id, n] of nodeById.entries()) {
      if (isNodeVisible(n) && matchesQuery(n, searchQuery)) {
        searchHits.push(id);
        const li = domLiById.get(id);
        if (li) {
          const r = li.querySelector(":scope > .node-row");
          if (r) r.classList.add("search-hit");
        }
      }
    }
    if (searchHits.length > 0) {
      stepSearch(1);
    } else {
      document.getElementById("searchStat").textContent = "0/0";
    }
  }

  function stepSearch(delta) {
    if (!searchHits.length) return;
    searchCursor = (searchCursor + delta + searchHits.length) % searchHits.length;
    document.getElementById("searchStat").textContent = `${searchCursor + 1}/${searchHits.length}`;
    const targetId = searchHits[searchCursor];
    revealAndFocusNode(targetId);
    document.querySelectorAll(".node-row.search-current").forEach(el => el.classList.remove("search-current"));
    const li = domLiById.get(targetId);
    if (li) {
      const r = li.querySelector(":scope > .node-row");
      if (r) { r.classList.add("search-hit", "search-current"); }
    }
  }

  document.querySelectorAll("button[data-depth]").forEach(btn => {
    btn.onclick = () => {
      document.querySelectorAll("button[data-depth]").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      currentMaxDepth = parseInt(btn.dataset.depth, 10);
      renderAllPhases(currentMaxDepth);
    };
  });

  document.getElementById("chkHideModule").onchange = (e) => {
    hideModule = e.target.checked;
    renderAllPhases(currentMaxDepth);
  };
  document.getElementById("chkHideUtils").onchange = (e) => {
    hideUtils = e.target.checked;
    renderAllPhases(currentMaxDepth);
  };
  document.getElementById("selMinDur").onchange = (e) => {
    minDur = parseFloat(e.target.value);
    renderAllPhases(currentMaxDepth);
  };
  document.getElementById("chkWrap").onchange = (e) => {
    document.getElementById("contentArea").classList.toggle("wrap-mode", e.target.checked);
  };
  btnClearHl.onclick = () => clearAllHighlights();
  document.getElementById("btnToggleSide").onclick = () => {
    document.getElementById("sidebar").classList.toggle("hidden");
  };
  document.getElementById("btnTheme").onclick = () => {
    const cur = document.documentElement.getAttribute("data-theme");
    document.documentElement.setAttribute("data-theme", cur === "light" ? "dark" : "light");
  };

  document.querySelectorAll(".side-tab").forEach(tab => {
    tab.onclick = () => {
      document.querySelectorAll(".side-tab").forEach(t => t.classList.remove("active"));
      tab.classList.add("active");
      activeSideTab = tab.dataset.tab;
      renderSidebar();
    };
  });
  if (activeSideTab === "ms") {
    document.querySelectorAll(".side-tab").forEach(t => t.classList.toggle("active", t.dataset.tab === "ms"));
  }

  const searchInput = document.getElementById("searchInput");
  searchInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      const q = searchInput.value.trim().toLowerCase();
      if (q === searchQuery && searchHits.length > 0) {
        stepSearch(e.shiftKey ? -1 : 1);
      } else {
        runSearch(searchInput.value);
      }
    }
  });
  document.getElementById("btnNext").onclick = () => {
    if (searchInput.value.trim().toLowerCase() !== searchQuery) runSearch(searchInput.value);
    else stepSearch(1);
  };
  document.getElementById("btnPrev").onclick = () => stepSearch(-1);

  renderSidebar();
  renderAllPhases(currentMaxDepth);
})();
</script>
</body>
</html>
"""


def convert_single_trace(
    trace_path: Path,
    repo_root: Path,
    out_html: Path | None = None,
    serve_port: int = DEFAULT_SERVE_PORT,
) -> Path:
    meta, phases, milestones, stats = parse_trace_log(trace_path)
    kv_path = find_companion_kv_log(trace_path)
    kv_events = parse_kv_events_log(kv_path)

    case_name = meta.get("Case", trace_path.parent.name).split("|")[0].strip()
    short_title = f"vLLM Trace · {case_name} ({trace_path.name})"
    page_title = f"{case_name} — {trace_path.name} | vLLM Call Tree"

    payload = {
        "meta": meta,
        "phases": [p.to_dict() for p in phases],
        "milestones": milestones,
        "kv_events": kv_events,
        "stats": stats,
    }
    json_str = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace(
        "</script>", "<\\/script>"
    )

    html_out = (
        HTML_TEMPLATE.replace("__PAGE_TITLE__", html.escape(page_title))
        .replace("__SHORT_TITLE__", html.escape(short_title))
        .replace("__REPO_ROOT__", html.escape(repo_root.as_posix()))
        .replace("__SERVE_PORT__", str(serve_port))
        .replace("__JSON_PAYLOAD__", json_str)
    )

    target_html = out_html or trace_path.with_suffix(".html")
    target_html.write_text(html_out, encoding="utf-8")
    return target_html


def write_suite_index_html(suite_dir: Path, generated_htmls: list[Path]) -> Path:
    rows: list[str] = []
    for hp in sorted(generated_htmls):
        rel = hp.relative_to(suite_dir).as_posix()
        case_dir = hp.parent.name
        size_kb = hp.stat().st_size / 1024.0
        rows.append(
            f'<li><a href="{html.escape(rel)}">{html.escape(case_dir)} / <strong>{html.escape(hp.name)}</strong></a>'
            f' <span class="sz">({size_kb:.0f} KiB)</span></li>'
        )

    idx_path = suite_dir / "INDEX.html"
    idx_html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>vLLM Trace Suite — Interactive HTML Index</title>
<style>
  body {{ background:#0f1117; color:#e2e8f0; font-family:system-ui,sans-serif; max-width:860px; margin:40px auto; padding:0 20px; }}
  h1 {{ color:#38bdf8; font-size:20px; border-bottom:1px solid #2a3040; padding-bottom:10px; }}
  ul {{ line-height:2.1; font-family:"JetBrains Mono",monospace; font-size:13.5px; }}
  a {{ color:#7dd3fc; text-decoration:none; }}
  a:hover {{ text-decoration:underline; color:#fde047; }}
  .sz {{ color:#64748b; font-size:12px; margin-left:8px; }}
</style>
</head>
<body>
  <h1>vLLM Execution Trace Suite — 交互式调用树索引 ({html.escape(suite_dir.name)})</h1>
  <ul>
    {"".join(rows)}
  </ul>
</body>
</html>
"""
    idx_path.write_text(idx_html, encoding="utf-8")
    return idx_path


def _find_cursor_remote_cli() -> str | None:
    patterns = [
        os.path.expanduser("~/.cursor-server/bin/linux-*/**/remote-cli/cursor"),
        os.path.expanduser("~/.cursor-server/cli/servers/**/remote-cli/cursor"),
        os.path.expanduser("~/.vscode-server/bin/**/remote-cli/code"),
    ]
    candidates: list[str] = []
    for pat in patterns:
        candidates.extend(glob.glob(pat, recursive=True))
    candidates = [c for c in candidates if os.path.isfile(c) and os.access(c, os.X_OK)]
    if not candidates:
        return None
    candidates.sort(key=os.path.getmtime, reverse=True)
    return candidates[0]


def _find_alive_ipc_sockets() -> list[str]:
    socks: list[str] = []
    env_sock = os.environ.get("VSCODE_IPC_HOOK_CLI")
    if env_sock and os.path.exists(env_sock):
        socks.append(env_sock)

    uid = os.getuid()
    discovered = sorted(
        glob.glob(f"/run/user/{uid}/vscode-ipc-*.sock") + glob.glob("/tmp/vscode-ipc-*.sock"),
        key=os.path.getmtime,
        reverse=True,
    )
    for s in discovered:
        if s not in socks:
            socks.append(s)

    alive: list[str] = []
    for s in socks:
        probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            probe.settimeout(0.2)
            probe.connect(s)
            alive.append(s)
        except OSError:
            pass
        finally:
            probe.close()
    return alive


def open_in_running_cursor(repo_root: Path, loc: str) -> tuple[bool, str]:
    """通过远端活跃的 VSCODE_IPC_HOOK_CLI 套接字直接在当前已打开的 Cursor 窗口定位文件与行号。"""
    # loc 形如 "vllm/v1/engine/core_client.py:432"
    if ":" in loc:
        rel_file, line_str = loc.rsplit(":", 1)
        line_no = int(line_str) if line_str.isdigit() else 1
    else:
        rel_file, line_no = loc, 1

    abs_file = (repo_root / rel_file).resolve()
    if not abs_file.is_file():
        return False, f"File not found: {abs_file}"

    cli = _find_cursor_remote_cli()
    if not cli:
        return False, "remote-cli/cursor not found under ~/.cursor-server"

    alive_socks = _find_alive_ipc_sockets()
    if not alive_socks:
        return False, "No active vscode-ipc-*.sock found"

    target_spec = f"{abs_file}:{line_no}:1"
    last_err = ""
    for sock_path in alive_socks:
        env = os.environ.copy()
        env["VSCODE_IPC_HOOK_CLI"] = sock_path
        proc = subprocess.run(
            [cli, "-r", "-g", target_spec],
            env=env,
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if proc.returncode == 0:
            return True, f"Opened {target_spec} via {os.path.basename(sock_path)}"
        last_err = (proc.stderr or proc.stdout).strip()

    return False, last_err or "remote-cli invocation failed"


def serve_traces(serve_root: Path, repo_root: Path, entry_rel: str, port: int) -> None:
    class TraceBridgeHandler(SimpleHTTPRequestHandler):
        def end_headers(self) -> None:
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
            self.send_header("Cache-Control", "no-store")
            super().end_headers()

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.end_headers()

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/_ping":
                self._send_json({"ok": True, "repo_root": str(repo_root)})
                return
            if parsed.path == "/_open":
                qs = urllib.parse.parse_qs(parsed.query)
                loc = (qs.get("loc") or [""])[0]
                ok, msg = open_in_running_cursor(repo_root, loc)
                self._send_json({"ok": ok, "msg": msg}, status=200 if ok else 500)
                return
            super().do_GET()

        def _send_json(self, obj: dict[str, Any], status: int = 200) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, fmt: str, *args: Any) -> None:
            # 仅打印错误或源码打开动作，避免静态请求刷屏
            if "/_open" in self.path:
                super().log_message(fmt, *args)

    handler_cls = functools.partial(TraceBridgeHandler, directory=str(serve_root))
    ThreadingHTTPServer.allow_reuse_address = True
    with ThreadingHTTPServer(("127.0.0.1", port), handler_cls) as httpd:
        url = f"http://127.0.0.1:{port}/{entry_rel}"
        print(
            f"\n{'=' * 74}\n"
            f"🚀 Trace HTML 预览与 Cursor 源码直跳服务已启动！\n"
            f"   访问地址 : {url}\n"
            f"   仓库目录 : {repo_root}\n"
            f"   在 Cursor 内置预览打开方法：\n"
            f"     按 Ctrl+Shift+P -> 输入 'Simple Browser: Show' -> 粘贴上方 URL 回车\n"
            f"     (或直接按住 Ctrl 点击上方链接！点击任意 @ vllm/...:行号 将直接在侧边编辑器跳到对应行)\n"
            f"{'=' * 74}\n",
            flush=True,
        )
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\n已停止服务。")


def main() -> None:
    default_repo = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="将 trace.log + kv_events.log 转换为单文件交互式可折叠 HTML 调用树"
    )
    parser.add_argument(
        "target",
        type=Path,
        help="trace.log 文件路径，或者包含 trace.log 的 Case 目录 / Suite 目录",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=default_repo,
        help=f"远端 vLLM 源码仓库根目录（默认: {default_repo}）",
    )
    parser.add_argument(
        "-o", "--output", type=Path, default=None, help="单文件模式下的自定义输出 HTML 路径"
    )
    parser.add_argument(
        "--serve",
        action="store_true",
        help="转换完成后启动本地 HTTP + Cursor IPC 桥接服务，支持零配置一键跳源码",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_SERVE_PORT,
        help=f"--serve 监听端口（默认: {DEFAULT_SERVE_PORT}）",
    )
    args = parser.parse_args()

    target = args.target.resolve()
    repo_root = args.repo_root.resolve()

    if target.is_file():
        out = convert_single_trace(target, repo_root, args.output, serve_port=args.port)
        print(f"[OK] {target} -> {out} ({out.stat().st_size / 1024:.1f} KiB)")
        if args.serve:
            serve_traces(out.parent, repo_root, out.name, args.port)
        return

    if target.is_dir():
        trace_files = sorted(
            p
            for p in target.rglob("*trace.log")
            if p.name == "trace.log" or p.name.endswith("_trace.log")
        )
        if not trace_files:
            raise SystemExit(f"在目录 {target} 下未找到任何 *trace.log 文件")

        generated: list[Path] = []
        for tf in trace_files:
            out = convert_single_trace(tf, repo_root, serve_port=args.port)
            generated.append(out)
            print(
                f"[OK] {tf.relative_to(target)} -> {out.relative_to(target)} "
                f"({out.stat().st_size / 1024:.1f} KiB)"
            )

        entry_rel = generated[0].relative_to(target).as_posix()
        if len(generated) > 1 and any(p.parent != target for p in generated):
            idx_html = write_suite_index_html(target, generated)
            entry_rel = idx_html.name
            print(f"[INDEX] Suite 导航页已生成: {idx_html}")

        if args.serve:
            serve_traces(target, repo_root, entry_rel, args.port)
        return

    raise SystemExit(f"路径不存在: {target}")


if __name__ == "__main__":
    main()
