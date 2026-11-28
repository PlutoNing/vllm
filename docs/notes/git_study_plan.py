#!/usr/bin/env python3
"""Git 提交演进学习计划生成脚本。

输入起点与终点两个 commit/tag/branch，按时间正序（从旧到新）列出 `(start, end]`
区间内的提交历史，默认自动排除 merge 提交，生成带复选框（`- [ ]`）的 Markdown 学习计划文件。

包含信息：
1. 起点与终点的拓扑诊断（是否为直接祖先、共同分叉点 merge-base、线性度检查）；
2. 高频标签（如 [Core]/[V1]）与高频改动模块概览；
3. 每个提交的序号、短/长 Hash、日期、作者、Commit Message、PR 链接、增删行数统计、改动文件明细；
4. 支持按目录路径（--paths）或标题正则（--grep / --exclude-grep）精准过滤核心演进提交。

用法示例：
  # 1) 生成 v0.6.1.post1 到 v0.7.0 的完整非 merge 提交清单
  python docs/notes/git_study_plan.py v0.6.1.post1 v0.7.0 -o docs/notes/plan_061_070.md

  # 2) 只提取 v0.6.1.post1 到 v0.9.0 之间关于 V1 核心调度与引擎的演进提交
  python docs/notes/git_study_plan.py v0.6.1.post1 v0.9.0 \\
      --paths vllm/v1/core vllm/v1/engine \\
      -o docs/notes/plan_v1_core.md

  # 3) 提取 v0.29.0 到 v0.30.0 之间排除纯文档/CI 的核心提交，并附带完整 Commit 正文
  python docs/notes/git_study_plan.py v0.29.0 v0.30.0 \\
      --exclude-grep '^\\[(Doc|Docs|CI|CI/Build)\\]' \\
      --with-body \\
      -o docs/notes/plan_029_030.md
      # 用法 1：按你的原始需求，全量列出两个节点间所有非 merge 提交与改动文件
python3 docs/notes/git_study_plan.py v0.6.1.post1 v0.7.0 \
    -o docs/notes/plan_061_to_070_all.md

# 用法 2（强烈推荐）：从 4129 个提交里精准提取 V1 核心调度器的 129 个诞生演进提交（仅需 0.5 秒）
python3 docs/notes/git_study_plan.py v0.6.1.post1 v0.9.0 \
    --paths vllm/v1/core \
    --with-body \
    -o docs/notes/plan_v1_core_birth.md

# 用法 3：查看现代版本（如 v0.29.0 -> v0.30.0）在核心引擎与调度上的 41 个演进提交
python3 docs/notes/git_study_plan.py v0.29.0 v0.30.0 \
    --paths vllm/v1/core vllm/v1/engine \
    --with-body \
    -o docs/notes/plan_029_to_030_core.md

# 用法 4：看 v0.19.0 -> v0.20.0 整体提交，但排除纯文档和 CI 噪音
python3 docs/notes/git_study_plan.py v0.19.0 v0.20.0 \
    --exclude-grep '^\[(Doc|Docs|CI|CI/Build)\]' \
    -o docs/notes/plan_019_to_020_filtered.md
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

RECORD_START = "\x1eCOMMIT_START\x1f"
META_END = "\x1eMETA_END"
FIELD_SEP = "\x1f"

PR_NUM_RE = re.compile(r"\(#(\d+)\)")
TAG_PREFIX_RE = re.compile(r"^(\[[^\]]+\])")


@dataclass
class FileChange:
    status: str
    path: str
    added: str
    deleted: str

    @property
    def added_int(self) -> int:
        return int(self.added) if self.added.isdigit() else 0

    @property
    def deleted_int(self) -> int:
        return int(self.deleted) if self.deleted.isdigit() else 0


@dataclass
class CommitEntry:
    full_hash: str
    short_hash: str
    date: str
    author: str
    subject: str
    body: str
    files: list[FileChange] = field(default_factory=list)

    @property
    def total_added(self) -> int:
        return sum(f.added_int for f in self.files)

    @property
    def total_deleted(self) -> int:
        return sum(f.deleted_int for f in self.files)


def run_git(repo: Path, args: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    cmd = ["git", "-C", str(repo), "-c", "core.quotepath=false", *args]
    return subprocess.run(
        cmd,
        check=check,
        text=True,
        encoding="utf-8",
        errors="replace",
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def resolve_commit_info(repo: Path, rev: str) -> tuple[str, str, str, str]:
    """校验并返回 (full_hash, short_hash, date, subject)。"""
    res = run_git(repo, ["rev-parse", "--verify", f"{rev}^{{commit}}"], check=False)
    if res.returncode != 0:
        raise ValueError(f"无法解析提交引用 '{rev}': {res.stderr.strip()}")
    full_hash = res.stdout.strip()
    meta = run_git(
        repo,
        ["log", "-1", f"--format=%h{FIELD_SEP}%cs{FIELD_SEP}%s", full_hash],
    ).stdout.rstrip("\n")
    short_hash, date_str, subject = meta.split(FIELD_SEP, 2)
    return full_hash, short_hash, date_str, subject


def check_is_ancestor(repo: Path, anc: str, desc: str) -> bool:
    res = run_git(repo, ["merge-base", "--is-ancestor", anc, desc], check=False)
    return res.returncode == 0


def count_commits(repo: Path, rev_range: str, extra_args: list[str] | None = None) -> int:
    args = ["rev-list", "--count", *(extra_args or []), rev_range]
    res = run_git(repo, args)
    return int(res.stdout.strip())


def parse_commit_stream(raw_output: str) -> list[CommitEntry]:
    if not raw_output.strip():
        return []

    chunks = raw_output.split(RECORD_START)
    entries: list[CommitEntry] = []

    for chunk in chunks:
        if not chunk.strip():
            continue
        if META_END not in chunk:
            continue

        meta_part, stat_part = chunk.split(META_END, 1)
        fields = meta_part.split(FIELD_SEP, 5)
        if len(fields) < 6:
            continue
        full_hash, short_hash, date_str, author, subject, body = fields

        raw_lines: list[tuple[str, str]] = []
        numstat_lines: list[tuple[str, str, str]] = []

        for line in stat_part.splitlines():
            line_stripped = line.strip()
            if not line_stripped:
                continue
            if line.startswith(":"):
                # 格式: :100644 100644 sha1 sha2 M\tpath  或 R100\told\tnew
                tab_parts = line.split("\t")
                header_tokens = tab_parts[0].split()
                status = header_tokens[-1] if header_tokens else "?"
                if len(tab_parts) >= 3:
                    display_path = f"{tab_parts[1]} -> {tab_parts[2]}"
                elif len(tab_parts) == 2:
                    display_path = tab_parts[1]
                else:
                    display_path = ""
                raw_lines.append((status, display_path))
            else:
                # 格式: added\tdeleted\tpath (或 rename 路径)
                tab_parts = line.split("\t")
                if len(tab_parts) >= 3:
                    added, deleted = tab_parts[0], tab_parts[1]
                    if len(tab_parts) >= 4:
                        path_str = f"{tab_parts[2]} -> {tab_parts[3]}"
                    else:
                        path_str = tab_parts[2]
                    numstat_lines.append((added, deleted, path_str))

        files: list[FileChange] = []
        if len(raw_lines) == len(numstat_lines):
            for (status, raw_path), (added, deleted, num_path) in zip(raw_lines, numstat_lines):
                files.append(
                    FileChange(
                        status=status,
                        path=raw_path or num_path,
                        added=added,
                        deleted=deleted,
                    )
                )
        else:
            for added, deleted, num_path in numstat_lines:
                files.append(FileChange(status="M", path=num_path, added=added, deleted=deleted))

        entries.append(
            CommitEntry(
                full_hash=full_hash,
                short_hash=short_hash,
                date=date_str,
                author=author,
                subject=subject.strip(),
                body=body.strip(),
                files=files,
            )
        )

    return entries


def fetch_commits(
    repo: Path,
    start: str,
    end: str,
    include_merges: bool,
    paths: list[str],
    only_matched_files: bool = False,
) -> list[CommitEntry]:
    fmt = f"{RECORD_START}%H{FIELD_SEP}%h{FIELD_SEP}%cs{FIELD_SEP}%an{FIELD_SEP}%s{FIELD_SEP}%b{META_END}"
    args = [
        "log",
        "--reverse",
        "--raw",
        "--numstat",
        f"--format={fmt}",
    ]
    if not include_merges:
        args.append("--no-merges")
    if paths and not only_matched_files:
        args.append("--full-diff")
    args.append(f"{start}..{end}")
    if paths:
        args.append("--")
        args.extend(paths)

    res = run_git(repo, args)
    return parse_commit_stream(res.stdout)


def format_subject_with_pr_link(subject: str, repo_url: str) -> tuple[str, str]:
    """提取 PR 链接（若有），返回 (原始标题, PR Markdown 链接或空串)。"""
    m = PR_NUM_RE.search(subject)
    if not m or not repo_url:
        return subject, ""
    pr_num = m.group(1)
    return subject, f"[#{pr_num}]({repo_url.rstrip('/')}/pull/{pr_num})"


def summarize_module(file_path: str) -> str:
    clean = file_path.split(" -> ")[-1].lstrip("{")
    parts = clean.split("/")
    if len(parts) >= 3 and parts[0] == "vllm":
        if parts[1] == "v1" and len(parts) >= 4:
            return "/".join(parts[:3])  # e.g. vllm/v1/core
        return "/".join(parts[:2])      # e.g. vllm/core, vllm/worker
    if len(parts) >= 2:
        return parts[0]                 # e.g. tests, docs, csrc
    return clean


def render_markdown(
    *,
    start_rev: str,
    end_rev: str,
    start_info: tuple[str, str, str, str],
    end_info: tuple[str, str, str, str],
    mb_info: tuple[str, str, str, str],
    is_ancestor: bool,
    only_in_start: int,
    raw_total: int,
    raw_merges: int,
    entries: list[CommitEntry],
    paths: list[str],
    grep_pat: str | None,
    exclude_grep_pat: str | None,
    max_files: int,
    with_body: bool,
    compact: bool,
    repo_url: str,
) -> str:
    lines: list[str] = []
    s_full, s_short, s_date, s_subj = start_info
    e_full, e_short, e_date, e_subj = end_info
    mb_full, mb_short, mb_date, mb_subj = mb_info

    lines.append(f"# vLLM 提交演进学习计划：`{start_rev}` -> `{end_rev}`")
    lines.append("")
    lines.append(f"- **生成时间**: `{datetime.now():%Y-%m-%d %H:%M:%S}`")
    lines.append(f"- **起点 (不含)**: `{start_rev}` (`{s_short}`, {s_date}) — {s_subj}")
    lines.append(f"- **终点 (包含)**: `{end_rev}` (`{e_short}`, {e_date}) — {e_subj}")

    if is_ancestor:
        lines.append(
            f"- **历史拓扑检查**: **同一直线祖先关系**（`{start_rev}` 是 `{end_rev}` 的直接祖先，无分叉）"
        )
    else:
        lines.append(
            f"- **历史拓扑检查**: **存在分叉**（`{start_rev}` 不是 `{end_rev}` 的直接祖先）"
        )
        lines.append(
            f"  - 共同分叉基点 (`merge-base`): `{mb_short}` ({mb_date}) — {mb_subj}"
        )
        lines.append(
            f"  - 仅在 `{start_rev}` 分支上独有的提交数 (`{end_rev}..{start_rev}`): **{only_in_start}** 个（例如本地注释或 release 分支 cherry-pick）"
        )
        lines.append(
            f"  - 因此 `{start_rev}..{end_rev}` 实际等价于从共同基点 `{mb_short}..{end_rev}` 的演进路径"
        )

    non_merge_raw = raw_total - raw_merges
    linearity = "纯线性（0 个 merge commit）" if raw_merges == 0 else f"包含 {raw_merges} 个 merge commit（已排除）"
    lines.append(
        f"- **区间原始提交数**: 共 **{raw_total}** 个（{linearity}，非 merge 提交 **{non_merge_raw}** 个）"
    )

    filter_desc: list[str] = []
    if paths:
        filter_desc.append(f"路径限定 `{', '.join(paths)}`")
    if grep_pat:
        filter_desc.append(f"标题匹配 `/{grep_pat}/`")
    if exclude_grep_pat:
        filter_desc.append(f"标题排除 `/{exclude_grep_pat}/`")

    if filter_desc:
        lines.append(
            f"- **过滤条件**: {' + '.join(filter_desc)} -> 筛选后剩余 **{len(entries)}** 个提交"
        )
    else:
        lines.append(f"- **计划收录提交数**: **{len(entries)}** 个（按时间从旧到新排序）")

    total_add = sum(e.total_added for e in entries)
    total_del = sum(e.total_deleted for e in entries)
    total_file_touches = sum(len(e.files) for e in entries)
    lines.append(
        f"- **代码改动规模**: 累计触及文件 **{total_file_touches}** 次（`+{total_add}` / `-{total_del}` 行）"
    )
    lines.append("")

    # 高频标签与模块概览
    if entries:
        tag_counter: Counter[str] = Counter()
        mod_counter: Counter[str] = Counter()
        for e in entries:
            m = TAG_PREFIX_RE.match(e.subject)
            tag_counter[m.group(1) if m else "(无前缀标签)"] += 1
            seen_mods = {summarize_module(f.path) for f in e.files}
            for mod in seen_mods:
                mod_counter[mod] += 1

        top_tags = ", ".join(f"`{k}` ({v})" for k, v in tag_counter.most_common(10))
        top_mods = ", ".join(f"`{k}` ({v})" for k, v in mod_counter.most_common(10))
        lines.append("## 概览与常用命令")
        lines.append("")
        lines.append(f"- **Top 提交分类**: {top_tags}")
        lines.append(f"- **Top 涉及模块 (按提交数)**: {top_mods}")
        lines.append("- **常用学习命令**:")
        lines.append("  - 查看单次提交完整说明与代码 Diff：`git show <hash>`")
        lines.append("  - 只看单次提交里某个文件的改动：`git show <hash> -- <file>`")
        lines.append("  - Cherry-pick 到当前实验分支：`git cherry-pick <hash>`（仅应用改动不提交加 `-n`）")
        lines.append("  - 不破坏当前编译环境，挂载临时目录对照阅读：`git worktree add ../vllm-study <hash>`")
        lines.append("")

    lines.append("## 逐提交学习清单（按时间正序）")
    lines.append("")

    width = max(4, len(str(len(entries))))
    for idx, entry in enumerate(entries, start=1):
        idx_str = f"{idx:0{width}d}"
        subj, pr_link = format_subject_with_pr_link(entry.subject, repo_url)

        if compact:
            pr_part = f" ({pr_link})" if pr_link else ""
            lines.append(
                f"- [ ] `#{idx_str}` `{entry.short_hash}` ({entry.date}) {subj}{pr_part} "
                f"— *{len(entry.files)} files, +{entry.total_added}/-{entry.total_deleted}*"
            )
            continue

        lines.append(f"### - [ ] #{idx_str} `{entry.short_hash}` ({entry.date}) {subj}")
        meta_items = [
            f"**Hash**: `{entry.full_hash}`",
            f"**Author**: {entry.author}",
        ]
        if pr_link:
            meta_items.append(f"**PR**: {pr_link}")
        meta_items.append(
            f"**Stat**: {len(entry.files)} files (`+{entry.total_added}` / `-{entry.total_deleted}`)"
        )
        lines.append(f"- {' | '.join(meta_items)}")
        lines.append(f"- **Cmd**: `git show {entry.short_hash}` | `git cherry-pick {entry.short_hash}`")

        if with_body and entry.body:
            lines.append("- **Message**:")
            for bline in entry.body.splitlines():
                lines.append(f"  > {bline}" if bline.strip() else "  >")

        if entry.files:
            lines.append("- **Files**:")
            shown_files = entry.files if max_files <= 0 else entry.files[:max_files]
            for fc in shown_files:
                lines.append(
                    f"  - `{fc.status}` `{fc.path}` (`+{fc.added}` / `-{fc.deleted}`)"
                )
            if max_files > 0 and len(entry.files) > max_files:
                omitted = len(entry.files) - max_files
                lines.append(f"  - *... 其余 {omitted} 个文件已省略（调大或去掉 `--max-files` 可全量展开）*")
        lines.append("")

    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    default_repo = Path(__file__).resolve().parents[2]
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("start", help="起始 commit / tag / branch（结果不包含该提交本身）")
    p.add_argument("end", help="结束 commit / tag / branch（结果包含该提交）")
    p.add_argument(
        "-o",
        "--output",
        type=Path,
        required=True,
        help="生成的 Markdown 学习计划输出文件路径",
    )
    p.add_argument(
        "--repo",
        type=Path,
        default=default_repo,
        help=f"Git 仓库根目录（默认: {default_repo}）",
    )
    p.add_argument(
        "--paths",
        nargs="+",
        default=[],
        help="仅保留改动了指定目录/文件的提交（例如: vllm/v1/core vllm/v1/engine）",
    )
    p.add_argument(
        "--only-matched-files",
        action="store_true",
        help="配合 --paths 使用时，文件列表仅展示匹配路径的文件（默认展示该提交改动的全部文件）",
    )
    p.add_argument(
        "--grep",
        default=None,
        help="按正则表达式筛选提交标题（忽略大小写，如 '\\[Core\\]|\\[V1\\]'）",
    )
    p.add_argument(
        "--exclude-grep",
        default=None,
        help="按正则表达式排除提交标题（忽略大小写，如 '^\\[(Doc|Docs|CI|CI/Build)\\]'）",
    )
    p.add_argument(
        "--max-files",
        type=int,
        default=0,
        help="每个提交最多列出的文件数，0 表示列出全部改动文件（默认: 0）",
    )
    p.add_argument(
        "--with-body",
        action="store_true",
        help="附带完整的 Commit Message 多行正文说明",
    )
    p.add_argument(
        "--compact",
        action="store_true",
        help="紧凑单行模式（不展开文件列表，适合数千条提交的快速目录浏览）",
    )
    p.add_argument(
        "--include-merges",
        action="store_true",
        help="保留 merge 提交（默认会自动排除所有 merge 提交）",
    )
    p.add_argument(
        "--repo-url",
        default="https://github.com/vllm-project/vllm",
        help="用于生成 PR 链接的 GitHub 仓库地址",
    )
    return p.parse_args()


def main() -> int:
    t0 = time.monotonic()
    args = parse_args()
    repo = args.repo.resolve()

    try:
        start_info = resolve_commit_info(repo, args.start)
        end_info = resolve_commit_info(repo, args.end)
    except ValueError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    is_ancestor = check_is_ancestor(repo, start_info[0], end_info[0])
    mb_sha = run_git(repo, ["merge-base", start_info[0], end_info[0]]).stdout.strip()
    mb_info = resolve_commit_info(repo, mb_sha)
    only_in_start = 0 if is_ancestor else count_commits(repo, f"{end_info[0]}..{start_info[0]}")

    raw_total = count_commits(repo, f"{start_info[0]}..{end_info[0]}")
    raw_merges = count_commits(repo, f"{start_info[0]}..{end_info[0]}", ["--merges"])

    entries = fetch_commits(
        repo=repo,
        start=start_info[0],
        end=end_info[0],
        include_merges=args.include_merges,
        paths=args.paths,
        only_matched_files=args.only_matched_files,
    )

    if args.grep:
        inc_re = re.compile(args.grep, re.IGNORECASE)
        entries = [e for e in entries if inc_re.search(e.subject)]

    if args.exclude_grep:
        exc_re = re.compile(args.exclude_grep, re.IGNORECASE)
        entries = [e for e in entries if not exc_re.search(e.subject)]

    md_text = render_markdown(
        start_rev=args.start,
        end_rev=args.end,
        start_info=start_info,
        end_info=end_info,
        mb_info=mb_info,
        is_ancestor=is_ancestor,
        only_in_start=only_in_start,
        raw_total=raw_total,
        raw_merges=raw_merges,
        entries=entries,
        paths=args.paths,
        grep_pat=args.grep,
        exclude_grep_pat=args.exclude_grep,
        max_files=args.max_files,
        with_body=args.with_body,
        compact=args.compact,
        repo_url=args.repo_url,
    )

    out_path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(md_text, encoding="utf-8")

    elapsed = time.monotonic() - t0
    anc_msg = "直接祖先(同一直线)" if is_ancestor else f"存在分叉(merge-base={mb_info[1]}, 起点独有={only_in_start})"
    print(
        f"[OK] 已生成学习计划: {out_path}\n"
        f"     区间: {args.start} ({start_info[1]}) -> {args.end} ({end_info[1]})\n"
        f"     拓扑: {anc_msg} | 原始提交={raw_total} (merge={raw_merges}) | 输出提交={len(entries)} | 耗时={elapsed:.2f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
