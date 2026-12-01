#!/usr/bin/env python3
"""P40 vLLM 压测 + 多维观测 + 可选 scx_layered + 自动轻量打包组合脚本。

把现有手工双终端流程合并为单命令顺序执行：
1. (可选) 校验并启动 scx_layered (--enable-gpu-support)，确认进入 enabled；
2. 启动 p40_vllm_load.py（开启观测时自动用 nsys launch 包裹，TP/PP 自动设 spawn）；
3. 等待模型加载与 warmup 结束（检测到“开始压测”日志锚点后才开始计时）；
4. 预留前段稳态缓冲 -> 采集 pidstat/schedstat -> 采集 py-spy -> 恢复缓冲 -> 采集 nsys -> 预留尾段缓冲；
5. 等待压测自然结束，自动运行 nsys stats、GPU 空洞统计、汇总摘要提取；
6. (可选) 停止 scx_layered 并确认恢复 disabled，最后自动打出一份排除大文件的轻量 tar.gz 包。
"""

from __future__ import annotations

import argparse
import math
import os
import re
import shutil
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

DEFAULT_ROOT = Path("/data/paul/work/p40-ai")
DEFAULT_VENV_PY = DEFAULT_ROOT / "envs/vllm-p40/bin/python"
DEFAULT_LOAD_SCRIPT = DEFAULT_ROOT / "src/bench/p40_vllm_load.py"
DEFAULT_MODEL = DEFAULT_ROOT / "models/TinyLlama-1.1B-Chat-v1.0"
DEFAULT_RESULTS_ROOT = DEFAULT_ROOT / "results"
DEFAULT_SCX_BIN = DEFAULT_ROOT / "artifacts/scx-layered-d790ba71/scx_layered"
NSYS_SESSION = "p40vllm"


def log(msg: str) -> None:
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] [run_case] {msg}", flush=True)


def parse_args() -> argparse.Namespace:
    local_load = Path(__file__).resolve().with_name("p40_vllm_load.py")
    default_load = local_load if local_load.is_file() else DEFAULT_LOAD_SCRIPT
    default_py = DEFAULT_VENV_PY if DEFAULT_VENV_PY.is_file() else Path(sys.executable)

    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    # Case 与目录 / 打包参数
    p.add_argument("--case", required=True, help="Case 名称，结果存入 <results-root>/<case>")
    p.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    p.add_argument("--python", type=Path, default=default_py, help="运行 p40_vllm_load.py 的 Python 解释器")
    p.add_argument("--load-script", type=Path, default=default_load, help="p40_vllm_load.py 路径")
    p.add_argument("--no-observe", action="store_true", help="仅跑纯净压测（不挂 nsys、不采 pidstat/py-spy）")
    p.add_argument("--no-pack", action="store_true", help="结束后不打 tar.gz 轻量包")

    # scx_layered 开关与配置
    p.add_argument("--scx", action="store_true", help="启动 scx_layered 调度器")
    p.add_argument("--scx-config", type=Path, help="scx_layered 的 JSON 配置文件路径")
    p.add_argument("--scx-bin", type=Path, default=DEFAULT_SCX_BIN, help="scx_layered 二进制路径")
    p.add_argument("--no-scx-gpu-support", action="store_true", help="不向 scx_layered 传 --enable-gpu-support")
    p.add_argument("--scx-stats-sec", type=int, default=5, help="scx_layered --stats 打印周期秒数")

    # 透传给 p40_vllm_load.py 的核心压测参数
    p.add_argument("--deployment", choices=("single", "tp", "pp", "replicas"), default="single")
    p.add_argument("--gpu-id", type=int, default=0)
    p.add_argument("--gpu-ids", help="逗号分隔的物理 GPU，例如 0,1")
    p.add_argument("--port", type=int)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--served-model-name")
    p.add_argument("--warmup", type=float, default=30.0, help="预热秒数（默认 30s）")
    p.add_argument("--duration", type=float, default=240.0, help="正式压测秒数（默认 240s）")
    p.add_argument("--interval", type=float, default=10.0, help="指标打印窗口秒数")
    p.add_argument("--qps", type=float, default=3.0, help="总请求到达率 QPS")
    p.add_argument("--max-inflight", type=int, default=32)
    p.add_argument("--max-model-len", type=int, default=2048)
    p.add_argument("--max-num-seqs", type=int, default=8)
    p.add_argument("--max-num-batched-tokens", type=int, default=2048)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.80)
    p.add_argument("--disable-custom-all-reduce", action="store_true")
    p.add_argument("--timeout", type=float, default=120.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ignore-eos", action="store_true")
    p.add_argument("--prompt-file", type=Path)

    # 采集窗口时间护栏参数
    p.add_argument("--pre-obs-sec", type=float, default=60.0, help="正式压测开始后、启动采集前的纯净稳态秒数（>=20s）")
    p.add_argument("--pidstat-sec", type=int, default=30, help="pidstat 与 schedstat 采集秒数（>=10s）")
    p.add_argument("--pyspy-sec", type=int, default=30, help="py-spy 采集秒数（>=10s）")
    p.add_argument("--recover-sec", type=float, default=15.0, help="py-spy 结束后到 nsys 开始前的稳态恢复秒数（>=10s）")
    p.add_argument("--nsys-sec", type=int, default=25, help="nsys 采集秒数（10~60s，稀疏低 QPS 建议 30s）")
    p.add_argument("--post-obs-sec", type=float, default=40.0, help="全部采集结束后至少保留的尾段压测秒数（>=20s）")
    p.add_argument("--nsys-cpuctxsw", choices=("none", "process-tree"), default="none")

    args = p.parse_args()

    if not re.fullmatch(r"[A-Za-z0-9._-]+", args.case):
        p.error("--case 只能包含字母、数字、点、下划线和连字符")

    try:
        gpu_ids = (
            tuple(int(x.strip()) for x in args.gpu_ids.split(","))
            if args.gpu_ids
            else (args.gpu_id,)
        )
    except ValueError:
        p.error("--gpu-ids 必须是逗号分隔的整数")
    if args.deployment == "single" and len(gpu_ids) != 1:
        p.error("single 模式只能指定 1 张 GPU")
    if args.deployment in ("tp", "pp", "replicas") and len(gpu_ids) < 2:
        p.error(f"{args.deployment} 模式至少需要 2 张 GPU")
    args.gpu_ids_tuple = gpu_ids

    if args.scx:
        if not args.scx_config:
            p.error("启用 --scx 时必须通过 --scx-config 指定 JSON 配置文件")
        if not args.scx_config.is_file():
            p.error(f"scx 配置文件不存在：{args.scx_config}")
        if not args.scx_bin.is_file():
            p.error(f"scx_layered 二进制不存在：{args.scx_bin}")
    elif args.scx_config:
        p.error("指定了 --scx-config 但未开启 --scx；如需启用请同时加上 --scx")

    if not args.python.is_file():
        p.error(f"Python 解释器不存在：{args.python}")
    if not args.load_script.is_file():
        p.error(f"压测脚本不存在：{args.load_script}")

    # 时间窗口合理性检查与自动兜底，防止采集比压测还长或前后缓冲过短
    if args.warmup < 10:
        p.error("--warmup 不能小于 10s，避免冷启动混入正式窗口")
    if not args.no_observe:
        if args.pre_obs_sec < 20:
            p.error("--pre-obs-sec 不能小于 20s，需留足前段无扰动稳态窗口")
        if args.pidstat_sec < 10 or args.pyspy_sec < 10:
            p.error("--pidstat-sec 和 --pyspy-sec 不能小于 10s")
        if args.recover_sec < 10:
            p.error("--recover-sec 不能小于 10s，需留出 py-spy 后的队列恢复时间")
        if not (10 <= args.nsys_sec <= 60):
            p.error("--nsys-sec 必须在 [10, 60] 秒之间，避免过短或撑爆磁盘")
        if args.post_obs_sec < 20:
            p.error("--post-obs-sec 不能小于 20s，避免采集未完压测已退出")

        min_duration = (
            args.pre_obs_sec
            + args.pidstat_sec
            + args.pyspy_sec
            + args.recover_sec
            + args.nsys_sec
            + args.post_obs_sec
        )
        if args.duration < min_duration:
            log(
                f"提示：当前 --duration={args.duration:.0f}s 小于采集全流程所需最短时长 "
                f"{min_duration:.0f}s，已自动上调 --duration={min_duration:.0f}s"
            )
            args.duration = min_duration

    return args


def read_sched_ext_state() -> str:
    state_file = Path("/sys/kernel/sched_ext/state")
    if not state_file.is_file():
        return "unavailable"
    return state_file.read_text(encoding="utf-8").strip()


def stop_process_group(proc: subprocess.Popen | None, name: str, timeout: float = 12.0) -> None:
    if proc is None or proc.poll() is not None:
        return
    log(f"正在停止 {name} (pid={proc.pid}) ...")
    try:
        os.killpg(proc.pid, signal.SIGINT)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return
        time.sleep(0.2)
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait(timeout=5)


def start_scx_layered(args: argparse.Namespace, run_dir: Path) -> tuple[subprocess.Popen, any]:
    shutil.copy2(args.scx_config, run_dir / "scx-config.json")
    cmd_base = [str(args.scx_bin)]
    if not args.no_scx_gpu_support:
        cmd_base.append("--enable-gpu-support")

    # 启动前先做语法校验
    subprocess.run(
        [*cmd_base, "--print-and-exit", f"f:{args.scx_config}"],
        check=True,
        stdout=subprocess.DEVNULL,
    )

    scx_log_f = (run_dir / "scx-stats.log").open("w", encoding="utf-8")
    run_cmd = [*cmd_base, "--stats", str(args.scx_stats_sec), f"f:{args.scx_config}"]
    log(f"启动 scx_layered: {' '.join(run_cmd)}")
    proc = subprocess.Popen(
        run_cmd,
        stdout=scx_log_f,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )

    deadline = time.monotonic() + 12.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"scx_layered 启动失败退出，请检查 {run_dir / 'scx-stats.log'}")
        if read_sched_ext_state() == "enabled":
            log("确认 /sys/kernel/sched_ext/state = enabled")
            return proc, scx_log_f
        time.sleep(0.3)
    stop_process_group(proc, "scx_layered")
    raise RuntimeError(f"scx_layered 在 12s 内未进入 enabled，请检查 {run_dir / 'scx-stats.log'}")


def build_load_command(args: argparse.Namespace) -> list[str]:
    cmd: list[str] = []
    if not args.no_observe:
        cmd.extend([
            "nsys",
            "launch",
            f"--session-new={NSYS_SESSION}",
            "--trace=cuda,nvtx,osrt",
            "--osrt-threshold=1000",
        ])
    cmd.extend([
        str(args.python),
        str(args.load_script),
        "--deployment",
        args.deployment,
        "--gpu-ids",
        ",".join(map(str, args.gpu_ids_tuple)),
        "--model",
        str(args.model),
        "--warmup",
        str(args.warmup),
        "--duration",
        str(args.duration),
        "--interval",
        str(args.interval),
        "--qps",
        str(args.qps),
        "--max-inflight",
        str(args.max_inflight),
        "--max-model-len",
        str(args.max_model_len),
        "--max-num-seqs",
        str(args.max_num_seqs),
        "--max-num-batched-tokens",
        str(args.max_num_batched_tokens),
        "--gpu-memory-utilization",
        str(args.gpu_memory_utilization),
        "--timeout",
        str(args.timeout),
        "--seed",
        str(args.seed),
    ])
    if args.port is not None:
        cmd.extend(["--port", str(args.port)])
    if args.served_model_name:
        cmd.extend(["--served-model-name", args.served_model_name])
    if args.disable_custom_all_reduce:
        cmd.append("--disable-custom-all-reduce")
    if args.ignore_eos:
        cmd.append("--ignore-eos")
    if args.prompt_file:
        cmd.extend(["--prompt-file", str(args.prompt_file)])
    return cmd


def collect_sched_delta(pids: list[str], duration: float, out_path: Path) -> None:
    def snap() -> dict[tuple[int, int], tuple]:
        res = {}
        for pid in pids:
            tdir = Path(f"/proc/{pid}/task")
            if not tdir.is_dir():
                continue
            for tp in tdir.iterdir():
                try:
                    comm = (tp / "comm").read_text(encoding="utf-8").strip()
                    run_ns, wait_ns, slices = map(
                        int, (tp / "schedstat").read_text(encoding="utf-8").split()[:3]
                    )
                    st = (tp / "stat").read_text(encoding="utf-8")
                    cpu = int(st[st.rfind(")") + 2 :].split()[36])
                    vcs = nvcs = 0
                    allow = ""
                    for line in (tp / "status").read_text(encoding="utf-8").splitlines():
                        if line.startswith("voluntary_ctxt_switches:"):
                            vcs = int(line.split()[1])
                        elif line.startswith("nonvoluntary_ctxt_switches:"):
                            nvcs = int(line.split()[1])
                        elif line.startswith("Cpus_allowed_list:"):
                            allow = line.split()[1]
                    res[(int(pid), int(tp.name))] = (
                        comm, run_ns, wait_ns, slices, vcs, nvcs, cpu, allow
                    )
                except Exception:
                    continue
        return res

    s0 = snap()
    time.sleep(duration)
    s1 = snap()

    rows = []
    for key, v1 in s1.items():
        if key not in s0:
            continue
        v0 = s0[key]
        d_run = (v1[1] - v0[1]) / 1e6
        d_wait = (v1[2] - v0[2]) / 1e6
        d_sl = v1[3] - v0[3]
        d_vcs = v1[4] - v0[4]
        d_nvcs = v1[5] - v0[5]
        if d_run < 1.0 and d_wait < 1.0 and d_vcs == 0 and d_nvcs == 0:
            continue
        avg_w_us = (d_wait * 1000.0 / d_sl) if d_sl > 0 else 0.0
        wpct = (d_wait * 100.0 / (d_run + d_wait)) if (d_run + d_wait) > 0 else 0.0
        rows.append((
            d_run, key[0], key[1], v1[0], f"{v0[6]}->{v1[6]}", v1[7],
            d_wait, wpct, d_sl, avg_w_us, d_vcs, d_nvcs,
        ))
    rows.sort(reverse=True)

    lines = [
        f"{'PID':>7} {'TID':>7} {'COMM':<16} {'CPU0->1':>7} {'ALLOW':<7} "
        f"{'ON_CPU_ms':>10} {'RQ_WAIT_ms':>10} {'WAIT%':>6} {'SLICES':>8} "
        f"{'AVG_W_us':>9} {'VCS':>8} {'NVCS':>8}"
    ]
    for r in rows:
        lines.append(
            f"{r[1]:7d} {r[2]:7d} {r[3]:<16} {r[4]:>7} {r[5]:<7} "
            f"{r[0]:10.1f} {r[6]:10.1f} {r[7]:5.1f}% {r[8]:8d} "
            f"{r[9]:9.1f} {r[10]:8d} {r[11]:8d}"
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def discover_pids(gpu_ids: tuple[int, ...], run_dir: Path) -> tuple[list[str], list[str]]:
    gpu_pids: list[str] = []
    for gid in gpu_ids:
        out = subprocess.check_output(
            ["nvidia-smi", "-i", str(gid), "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
            text=True,
        )
        for line in out.splitlines():
            tok = line.strip()
            if tok.isdigit() and tok not in gpu_pids:
                gpu_pids.append(tok)
                break

    api_res = subprocess.run(
        ["pgrep", "-f", "vllm.entrypoints.openai.api_server"],
        capture_output=True,
        text=True,
        check=False,
    )
    api_pids = [x.strip() for x in api_res.stdout.splitlines() if x.strip().isdigit()]
    all_pids = list(dict.fromkeys([*api_pids, *gpu_pids]))

    info = f"GPU_PIDS={','.join(gpu_pids)} API_PIDS={','.join(api_pids)} ALL_PIDS={','.join(all_pids)}\n"
    (run_dir / "pids.txt").write_text(info, encoding="utf-8")
    log(info.strip())

    ps_out = subprocess.check_output(
        ["ps", "-eLo", "pid,ppid,tid,psr,stat,pri,ni,pcpu,comm,wchan:24", "--sort=pid,tid"],
        text=True,
    )
    ps_lines = ps_out.splitlines()
    keep = [ps_lines[0]] if ps_lines else []
    pid_set = set(all_pids)
    for line in ps_lines[1:]:
        parts = line.split()
        if parts and parts[0] in pid_set:
            keep.append(line)
    (run_dir / "threads.txt").write_text("\n".join(keep) + "\n", encoding="utf-8")
    return gpu_pids, all_pids


def sleep_checked(seconds: float, load_proc: subprocess.Popen, stage: str) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if load_proc.poll() is not None:
            raise RuntimeError(f"压测进程在 [{stage}] 阶段提前退出 (rc={load_proc.returncode})")
        time.sleep(min(0.5, max(0.05, deadline - time.monotonic())))


def run_observations(args: argparse.Namespace, run_dir: Path, load_proc: subprocess.Popen) -> None:
    log(f"1/4 前段纯净稳态缓冲 {args.pre_obs_sec:.0f}s ...")
    sleep_checked(args.pre_obs_sec, load_proc, "pre-obs")

    gpu_pids, all_pids = discover_pids(args.gpu_ids_tuple, run_dir)
    if not gpu_pids:
        raise RuntimeError("nvidia-smi 未查到目标 GPU 上的计算进程")

    log(f"2/4 采集 pidstat + schedstat ({args.pidstat_sec}s) ...")
    sched_thread = threading.Thread(
        target=collect_sched_delta,
        args=(all_pids, float(args.pidstat_sec), run_dir / "schedstat.txt"),
        daemon=True,
    )
    sched_thread.start()
    with (run_dir / "pidstat.txt").open("w", encoding="utf-8") as f_p, (
        run_dir / "pidstat-threads.txt"
    ).open("w", encoding="utf-8") as f_pt:
        p1 = subprocess.Popen(
            ["pidstat", "-u", "-w", "-p", ",".join(gpu_pids), "1", str(args.pidstat_sec)],
            stdout=f_p,
            stderr=subprocess.STDOUT,
        )
        p2 = subprocess.Popen(
            ["pidstat", "-t", "-u", "-w", "-p", ",".join(all_pids), "1", str(args.pidstat_sec)],
            stdout=f_pt,
            stderr=subprocess.STDOUT,
        )
        p1.wait()
        p2.wait()
    sched_thread.join()

    log(f"3/4 采集 py-spy ({args.pyspy_sec}s, pids={','.join(gpu_pids)}) ...")
    pyspy_procs = []
    pyspy_logs = []
    for pid in gpu_pids:
        lf = (run_dir / f"pyspy-{pid}-raw.log").open("w", encoding="utf-8")
        pyspy_logs.append(lf)
        pyspy_procs.append(
            subprocess.Popen(
                [
                    "py-spy", "record",
                    "--pid", pid,
                    "--duration", str(args.pyspy_sec),
                    "--rate", "99",
                    "--threads", "--idle", "--native",
                    "--format", "raw",
                    "--output", str(run_dir / f"pyspy-{pid}.raw"),
                ],
                stdout=lf,
                stderr=subprocess.STDOUT,
            )
        )
    for sp in pyspy_procs:
        sp.wait()
    for lf in pyspy_logs:
        lf.close()

    log(f"等待 {args.recover_sec:.0f}s 让服务从 py-spy 栈回溯扰动恢复稳态 ...")
    sleep_checked(args.recover_sec, load_proc, "recover")

    log(f"4/4 采集 Nsight Systems ({args.nsys_sec}s, cpuctxsw={args.nsys_cpuctxsw}) ...")
    subprocess.run(
        [
            "nsys", "start",
            f"--session={NSYS_SESSION}",
            "--sample=none",
            f"--cpuctxsw={args.nsys_cpuctxsw}",
            "--force-overwrite=true",
            f"--output={run_dir / 'trace'}",
        ],
        check=True,
    )
    sleep_checked(float(args.nsys_sec), load_proc, "nsys-window")
    subprocess.run(["nsys", "stop", f"--session={NSYS_SESSION}"], check=True)
    log("采集阶段全部完成，等待压测尾段自然结束 ...")


def analyze_gpu_gaps(sqlite_path: Path, out_path: Path) -> None:
    if not sqlite_path.is_file():
        return
    conn = sqlite3.connect(str(sqlite_path))
    cur = conn.cursor()
    tables = {r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    targets = [
        t for t in ("CUPTI_ACTIVITY_KIND_KERNEL", "CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET")
        if t in tables
    ]
    by_dev: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for t in targets:
        for dev, s, e in cur.execute(f"SELECT deviceId, start, end FROM {t} WHERE end > start"):
            by_dev[int(dev)].append((int(s), int(e)))
    conn.close()

    def pct(vals: list[float], q: float) -> float:
        if not vals:
            return 0.0
        pos = (len(vals) - 1) * q / 100.0
        lo, hi = math.floor(pos), math.ceil(pos)
        return vals[lo] if lo == hi else vals[lo] + (vals[hi] - vals[lo]) * (pos - lo)

    lines = []
    for dev in sorted(by_dev):
        ivs = sorted(by_dev[dev])
        merged = [list(ivs[0])]
        gaps_us = []
        for s, e in ivs[1:]:
            if s > merged[-1][1]:
                gaps_us.append((s - merged[-1][1]) / 1000.0)
                merged.append([s, e])
            elif e > merged[-1][1]:
                merged[-1][1] = e
        win_ms = (merged[-1][1] - merged[0][0]) / 1e6
        busy_ms = sum(e - s for s, e in merged) / 1e6
        gs = sorted(gaps_us)
        intra = [g for g in gs if 100.0 <= g < 100000.0]
        g1000 = [g for g in gs if 1000.0 <= g < 100000.0]
        idle_100m = [g for g in gs if g >= 100000.0]
        lines.append(
            f"GPU {dev}: window={win_ms:.1f}ms busy={busy_ms:.1f}ms ({busy_ms * 100.0 / win_ms:.1f}%) "
            f"merged_spans={len(merged)} intra_gaps(0.1~100ms)={len(intra)}({sum(intra) / 1000.0:.1f}ms) "
            f"intra_gaps(1~100ms)={len(g1000)}({sum(g1000) / 1000.0:.1f}ms) idle_periods(>=100ms)={len(idle_100m)} "
            f"intra_gap_us(p50/p95/p99/max)={pct(intra, 50):.1f}/{pct(intra, 95):.1f}/{pct(intra, 99):.1f}/{(intra[-1] if intra else 0.0):.1f}"
        )
    out_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def postprocess_and_summarize(args: argparse.Namespace, run_dir: Path) -> None:
    rep = run_dir / "trace.nsys-rep"
    if not args.no_observe and rep.is_file():
        log("导出 Nsight Systems 汇总报表与 GPU 空洞统计 ...")
        with (run_dir / "summary.txt").open("w", encoding="utf-8") as f_sum:
            subprocess.run(
                [
                    "nsys", "stats",
                    "--force-export=true",
                    "--report", "cuda_gpu_kern_sum:base",
                    "--report", "cuda_gpu_mem_time_sum",
                    "--report", "cuda_api_sum",
                    str(rep),
                ],
                stdout=f_sum,
                stderr=subprocess.STDOUT,
                check=False,
            )
        stats_full = run_dir / "stats.txt"
        with stats_full.open("w", encoding="utf-8") as f_st:
            subprocess.run(
                [
                    "nsys", "stats",
                    "--report", "cuda_gpu_kern_sum",
                    "--report", "cuda_api_sum",
                    "--report", "cuda_gpu_mem_time_sum",
                    "--report", "nvtx_sum",
                    "--report", "osrt_sum",
                    "--report", "cuda_gpu_trace",
                    str(rep),
                ],
                stdout=f_st,
                stderr=subprocess.STDOUT,
                check=False,
            )
        # 切出轻量 stats-sum.txt（完整 5 张汇总表 + 前 200 行 trace 样本）
        trace_pat = re.compile(r"(CUDA GPU Trace|cuda_gpu_trace|Start.*Duration.*CorrId)")
        kept: list[str] = []
        in_trace = False
        trace_cnt = 0
        for line in stats_full.read_text(encoding="utf-8", errors="replace").splitlines():
            if not in_trace and trace_pat.search(line):
                in_trace = True
            if not in_trace:
                kept.append(line)
            elif trace_cnt < 200:
                kept.append(line)
                trace_cnt += 1
            else:
                break
        (run_dir / "stats-sum.txt").write_text("\n".join(kept) + "\n", encoding="utf-8")
        analyze_gpu_gaps(run_dir / "trace.sqlite", run_dir / "gpu-gaps.txt")

    # 生成单文件速览摘要 quick-report.txt
    sections: list[str] = [f"===== Case: {args.case} ====="]
    load_log = run_dir / "load.log"
    if load_log.is_file():
        l_lines = load_log.read_text(encoding="utf-8", errors="replace").splitlines()
        wins = [x for x in l_lines if " window=" in x]
        tots = [x for x in l_lines if " total=" in x]
        sections.append("\n--- 1. Load Windows (前段无 py-spy 扰动窗口 + 全程汇总) ---")
        pre_win_cnt = max(1, int(args.pre_obs_sec // max(1.0, args.interval)))
        sections.extend(wins[:pre_win_cnt] if not args.no_observe else wins)
        sections.extend(tots)

    for title, fname in (
        ("2. GPU Timeline Gaps", "gpu-gaps.txt"),
        ("3. Thread Schedstat Delta", "schedstat.txt"),
    ):
        fp = run_dir / fname
        if fp.is_file():
            sections.append(f"\n--- {title} ({fname}) ---")
            sections.append(fp.read_text(encoding="utf-8").strip())

    # 提炼 py-spy 各进程 Top 8 活跃调用栈写入 quick-report.txt
    raw_files = sorted(run_dir.glob("pyspy-*.raw"))
    if raw_files:
        sections.append("\n--- 4. py-spy Top Active Callers ---")
        idle_pat = re.compile(
            r"(epoll_wait|epoll_pwait|futex_wait|__futex_abstimed_wait|"
            r"pthread_cond_wait|pthread_cond_timedwait|sem_wait|poll\b|clock_nanosleep|read\b.*libc)"
        )
        for rf in raw_files:
            caller_cnt: dict[str, int] = defaultdict(int)
            tot_act = 0
            for line in rf.read_text(encoding="utf-8", errors="replace").splitlines():
                if not line.strip():
                    continue
                stack, cnt_s = line.rsplit(" ", 1)
                cnt = int(cnt_s)
                frames = stack.split(";")
                if idle_pat.search(frames[-1]):
                    continue
                tot_act += cnt
                py_f = [f for f in frames[1:] if ".py:" in f]
                caller_cnt[py_f[-1] if py_f else f"<native> {frames[-1]}"] += cnt
            sections.append(f"[{rf.name}] active_samples={tot_act}")
            for fn, c in sorted(caller_cnt.items(), key=lambda x: -x[1])[:8]:
                sections.append(f"  {c:6d} ({c * 100.0 / max(1, tot_act):5.1f}%)  {fn}")

    report_text = "\n".join(sections) + "\n"
    (run_dir / "quick-report.txt").write_text(report_text, encoding="utf-8")
    print(report_text, flush=True)


def pack_case_archive(args: argparse.Namespace) -> Path:
    tar_path = args.results_root / f"{args.case}-lite.tar.gz"
    subprocess.run(
        [
            "tar", "-czf", str(tar_path),
            "--exclude=*.sqlite",
            "--exclude=*.sqlite-*",
            "--exclude=*.nsys-rep",
            "--exclude=*.qdstrm",
            "--exclude=stats.txt",
            "-C", str(args.results_root),
            args.case,
        ],
        check=True,
    )
    size_kb = tar_path.stat().st_size / 1024.0
    log(f"已生成轻量分析包: {tar_path} ({size_kb:.1f} KiB)")
    return tar_path


def main() -> None:
    args = parse_args()
    run_dir = (args.results_root / args.case).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    # 开启内核 schedstat 以便采集 RQ_WAIT_ms
    subprocess.run(["sysctl", "-w", "kernel.sched_schedstats=1"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if not args.no_observe:
        subprocess.run(["nsys", "shutdown", f"--session={NSYS_SESSION}"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    if not args.scx and read_sched_ext_state() == "enabled":
        raise SystemExit("错误：当前未指定 --scx，但系统 /sys/kernel/sched_ext/state 仍为 enabled，请先关闭残留调度器")

    scx_proc: subprocess.Popen | None = None
    scx_log_f = None
    load_proc: subprocess.Popen | None = None
    load_log_f = None

    meta = (
        f"case={args.case}\n"
        f"started_at={datetime.now():%Y-%m-%d %H:%M:%S}\n"
        f"argv={' '.join(sys.argv)}\n"
        f"scx={args.scx} scx_config={args.scx_config}\n"
        f"observe={not args.no_observe}\n"
    )
    (run_dir / "case-meta.txt").write_text(meta, encoding="utf-8")

    try:
        if args.scx:
            scx_proc, scx_log_f = start_scx_layered(args, run_dir)

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        if not args.no_observe and args.deployment in ("tp", "pp"):
            env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

        load_cmd = build_load_command(args)
        log(f"启动压测: {' '.join(load_cmd)}")

        bench_started = threading.Event()
        load_log_path = run_dir / "load.log"
        load_log_f = load_log_path.open("w", encoding="utf-8")

        load_proc = subprocess.Popen(
            load_cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
        )

        def _tee_stdout() -> None:
            assert load_proc is not None and load_proc.stdout is not None
            for line in load_proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                load_log_f.write(line)
                load_log_f.flush()
                if "开始压测 duration=" in line:
                    bench_started.set()

        tee_thread = threading.Thread(target=_tee_stdout, daemon=True)
        tee_thread.start()

        # 等待模型加载 + warmup 完成，上限 warmup + 300s
        wait_limit = args.warmup + 300.0
        deadline = time.monotonic() + wait_limit
        while not bench_started.is_set():
            if load_proc.poll() is not None:
                raise RuntimeError(f"压测进程在进入正式窗口前异常退出 (rc={load_proc.returncode})，请检查 {load_log_path}")
            if time.monotonic() >= deadline:
                raise TimeoutError(f"等待模型就绪与预热超时 ({wait_limit:.0f}s)")
            bench_started.wait(timeout=0.5)

        log("检测到正式压测开始锚点")
        if not args.no_observe:
            run_observations(args, run_dir, load_proc)

        rc = load_proc.wait()
        tee_thread.join(timeout=5.0)
        load_log_f.close()
        if rc != 0:
            raise RuntimeError(f"压测进程返回非零退出码 rc={rc}")

        postprocess_and_summarize(args, run_dir)

    finally:
        stop_process_group(load_proc, "load_generator")
        if load_log_f is not None and not load_log_f.closed:
            load_log_f.close()
        if not args.no_observe:
            subprocess.run(["nsys", "shutdown", f"--session={NSYS_SESSION}"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if scx_proc is not None:
            stop_process_group(scx_proc, "scx_layered")
            if scx_log_f is not None:
                scx_log_f.close()
            log(f"scx_layered 已停止，当前 sched_ext/state = {read_sched_ext_state()}")

    if not args.no_pack:
        pack_case_archive(args)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log("收到中断信号，已执行清理退出")
        raise SystemExit(130)
