# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Zero-token host CLI context watermark, `base -> current` line-count footprint, and handoff export.

Shared by `scripts/verify_local.py --pulse` (interactive CLI maintenance across `agy`, `claude`,
`codex`, and `pi` on macOS, Linux, and Windows without `ps` process-tree climbing) and
`--workflow forersi-maintain` (`maintenance_loop.py`).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from loguru import logger

from forersi.agent_runtimes.antigravity.telemetry.usage import apply_agy_record, find_agy_transcript
from forersi.agent_runtimes.claude_code.usage import apply_claude_record
from forersi.agent_runtimes.codex.usage import apply_codex_record
from forersi.agent_runtimes.lifecycle.cache_lifecycle import evaluate_window_lifecycle
from forersi.agent_runtimes.lifecycle.context_window import resolve_auto_compact_tokens
from forersi.agent_runtimes.pi.usage import apply_pi_record
from forersi.agent_runtimes.usage.saved_transcript import list_saved_member_transcript_files
from forersi.agent_runtimes.usage.store import (
    decode_member_entry,
    stat_sig,
    update_incremental_jsonl_ledger,
)
from forersi.agent_runtimes.usage.transcript_heritage import (
    extract_human_dialogue_heritage,
    extract_settled_step_heritage,
    inspect_transcript_principle_reads,
    normalize_path_key,
)
from forersi.config import AgentConfig
from forersi.utils.paths import replace_path, safe_expanduser, write_private_text
from forersi.utils.process import BACKGROUND_PROCESS_FLAGS
from forersi.workflow_runtimes.exploration_pool import collect_workspace_code_footprint
from forersi.workflow_runtimes.handoffs.briefing import (
    TURN1_DISK_VERIFICATION_CONTRACT,
)
from forersi.workflow_runtimes.handoffs.register_projection import match_sensitive_principle_paths

__all__ = [
    "compute_touched_file_line_deltas",
    "run_host_fast_pulse",
]

REGISTER_PATH_TOKEN_RE = re.compile(
    r"(?:src|scripts|docs|tests|terminal|tasks|\.github|\.agents)/[A-Za-z0-9_./-]+|"
    r"(?:AGENTS|CLAUDE|CONTRIBUTING(?:_zh)?|README(?:_zh)?)\.md|"
    r"pyproject\.toml|setup\.py|MANIFEST\.in"
)
RECENT_ACTIVE_TRANSCRIPT_WINDOW_SECONDS = 21_600.0
CONCURRENT_SESSION_AMBIGUITY_SECONDS = 900.0


@dataclass(frozen=True, slots=True)
class HostTranscriptBinding:
    """Deterministic zero-`ps` host CLI transcript resolution result across 4 harnesses and 3 OSes."""

    status: str
    harness: str
    transcript_path: Path | None
    detail: str = ""


def run_host_fast_pulse(
    resolved_root: Path,
    *,
    base_ref: str | None,
    changed_rel_paths: Sequence[str],
    diff_stat: str,
    orphan_files: Sequence[str],
    register_file: Path | None = None,
    export_handoff_path: Path | None = None,
    emit_pulse_stdout: bool = True,
) -> int:
    """Render `<2s` zero-token host watermark, register, `base -> current` line counts, and standards."""
    git_meta_dir = resolve_worktree_git_dir(resolved_root)
    default_git_register = git_meta_dir / "forersi_register.md"
    per_member_registers_dir = resolved_root / "runtime" / "registers"
    per_member_registers = (
        sorted(
            per_member_registers_dir.glob("*.md"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if per_member_registers_dir.is_dir()
        else []
    )
    candidates = (
        [register_file.expanduser().resolve()]
        if register_file is not None
        else [
            default_git_register,
            resolved_root / ".git" / "forersi_register.md",
            resolved_root / "runtime" / "working_register.md",
            *per_member_registers,
        ]
    )
    active_register = next((cand for cand in candidates if cand.is_file()), None)
    reg_text = (
        active_register.read_text(encoding="utf-8", errors="replace").strip()
        if active_register is not None
        else ""
    )

    diff_target = base_ref or "HEAD"
    planned_register_paths = extract_planned_register_paths(reg_text)
    matched_standards = match_sensitive_principle_paths(
        changed_rel_paths,
        planned_paths=planned_register_paths,
        repository_root=resolved_root,
        default_topics=("code_style", "code_review"),
    )

    binding = resolve_host_cli_transcript(resolved_root)
    watermark_lines, rotation_reason, unread_post_compaction = evaluate_host_transcript_watermark(
        binding=binding,
        git_meta_dir=git_meta_dir,
        matched_standards=matched_standards,
    )

    out_lines: list[str] = [
        f"=== ForeRSI Fast Pulse (`{resolved_root}`) ===",
        "\n[0] Host Session Context Watermark:",
        *watermark_lines,
    ]
    if active_register is not None:
        out_lines.append(f"\n[1] Live Working Register (`{active_register}`):")
        out_lines.append(reg_text if reg_text else "(empty register file)")
    else:
        target_hint = (
            register_file.expanduser().resolve()
            if register_file is not None
            else default_git_register
        )
        out_lines.append(
            f"\n[1] Live Working Register: none written yet (maintain in-place non-compressed "
            f"register with planned target paths at `{target_hint}`)."
        )

    out_lines.append(
        f"\n[2] Git Diff & Real-Time File Line-Count Footprint "
        f"(vs `{diff_target}`, {len(changed_rel_paths)} touched/untracked path(s)):"
    )
    out_lines.append(diff_stat if diff_stat else "(clean against base)")

    footprint = collect_workspace_code_footprint(
        resolved_root / "src" if (resolved_root / "src").is_dir() else resolved_root
    )
    raw_top = footprint.get("top_largest_files")
    top_str = (
        ", ".join(f"`{name}` ({cnt}L)" for name, cnt in raw_top)
        if isinstance(raw_top, list) and raw_top
        else "none"
    )
    footprint_deltas = compute_touched_file_line_deltas(
        resolved_root,
        diff_target=diff_target,
        changed_rel_paths=changed_rel_paths,
    )
    out_lines.append(
        f"- Source footprint: {footprint['source_files']} files, {footprint['total_lines']} lines | "
        f"Largest repo files: {top_str}"
    )
    if footprint_deltas:
        out_lines.append(
            "- Touched file line-count ledger (base -> current, sorted by current size):"
        )
        for rel_path, base_lines, curr_lines, state_tag in footprint_deltas[:16]:
            delta = curr_lines - base_lines
            if state_tag == "new":
                out_lines.append(f"  * `{rel_path}`: 0L (new) -> {curr_lines}L ({delta:+d}L)")
            elif state_tag == "deleted":
                out_lines.append(f"  * `{rel_path}`: {base_lines}L -> 0L (deleted, {delta:+d}L)")
            else:
                out_lines.append(f"  * `{rel_path}`: {base_lines}L -> {curr_lines}L ({delta:+d}L)")
    else:
        out_lines.append("- Touched file line-count ledger: none")

    out_lines.append(
        f"\n[3] Zero-Caller Orphan New Python Files: "
        f"{list(orphan_files) if orphan_files else 'none (0 orphans)'}"
    )

    out_lines.append(
        "\n[4] Mandatory Self-Read Topic Standards (`read_file` in full & reconcile vs `git diff`):"
    )
    unread_set = set(unread_post_compaction)
    for std_path in matched_standards:
        flag = (
            " (unread since latest compaction; read in full now)"
            if std_path in unread_set
            else ""
        )
        out_lines.append(f"- `{std_path}`{flag}")

    if export_handoff_path is not None:
        resolved_export = export_handoff_path.expanduser().resolve()
        write_deterministic_slice_handoff_bundle(
            export_path=resolved_export,
            resolved_root=resolved_root,
            diff_target=diff_target,
            diff_stat=diff_stat,
            active_register=active_register,
            reg_text=reg_text,
            footprint_deltas=footprint_deltas,
            matched_standards=matched_standards,
            binding=binding,
            rotation_reason=rotation_reason,
        )
        out_lines.append(f"\n[5] Exported Deterministic Turn-1 Handoff Bundle: `{resolved_export}`")

    if emit_pulse_stdout:
        sys.stdout.write("\n".join(out_lines) + "\n")
        sys.stdout.flush()
    return 0


def compute_touched_file_line_deltas(
    resolved_root: Path,
    *,
    diff_target: str,
    changed_rel_paths: Sequence[str],
) -> list[tuple[str, int, int, str]]:
    """Compute `(rel_path, base_lines, current_lines, state_tag)` in one `git cat-file --batch` call."""
    if not changed_rel_paths:
        return []

    base_counts: dict[str, int | None] = dict.fromkeys(changed_rel_paths, None)
    if shutil.which("git") is not None and (resolved_root / ".git").exists():
        query_payload = "".join(f"{diff_target}:{rel}\n" for rel in changed_rel_paths).encode(
            "utf-8", errors="surrogateescape"
        )
        batch_proc = subprocess.run(
            ["git", "cat-file", "--batch"],
            cwd=str(resolved_root),
            input=query_payload,
            capture_output=True,
            check=False,
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
        if batch_proc.returncode == 0 and batch_proc.stdout:
            buf = batch_proc.stdout
            cursor = 0
            total_len = len(buf)
            for rel_path in changed_rel_paths:
                nl = buf.find(b"\n", cursor)
                if nl == -1:
                    break
                header = buf[cursor:nl].decode("utf-8", errors="replace")
                cursor = nl + 1
                parts = header.split()
                if len(parts) >= 3 and parts[1] == "blob" and parts[2].isdigit():
                    blob_size = int(parts[2])
                    blob = buf[cursor : min(total_len, cursor + blob_size)]
                    base_counts[rel_path] = blob.count(b"\n")
                    cursor = min(total_len, cursor + blob_size + 1)

    rows: list[tuple[str, int, int, str]] = []
    for rel_path in changed_rel_paths:
        full_p = resolved_root / rel_path
        base_cnt = base_counts.get(rel_path)
        if full_p.is_file():
            try:
                if full_p.stat().st_size > 2 * 1024 * 1024:
                    continue
                curr_cnt = full_p.read_bytes().count(b"\n")
            except OSError:
                continue
            if base_cnt is None:
                rows.append((rel_path, 0, curr_cnt, "new"))
            else:
                rows.append((rel_path, base_cnt, curr_cnt, "modified"))
        elif base_cnt is not None:
            rows.append((rel_path, base_cnt, 0, "deleted"))
    rows.sort(key=lambda item: (-item[2], -abs(item[2] - item[1]), item[0]))
    return rows


def resolve_worktree_git_dir(resolved_root: Path) -> Path:
    """Resolve the active worktree Git metadata directory (supporting linked `.git` pointer files)."""
    dot_git = resolved_root / ".git"
    if dot_git.is_dir():
        return dot_git
    if dot_git.is_file():
        with suppress(OSError, UnicodeDecodeError):
            lines = dot_git.read_text(encoding="utf-8", errors="replace").splitlines()
            if lines and lines[0].lower().startswith("gitdir:"):
                raw_target = lines[0].partition(":")[2].strip()
                candidate = Path(raw_target)
                if not candidate.is_absolute():
                    candidate = (resolved_root / candidate).resolve()
                if candidate.is_dir():
                    return candidate
    return dot_git


def extract_planned_register_paths(register_text: str) -> list[str]:
    """Extract repo-relative paths declared inside a live working register before edits exist."""
    if not register_text:
        return []
    return sorted(
        {
            match.group(0).rstrip(".,:;)`")
            for match in REGISTER_PATH_TOKEN_RE.finditer(register_text)
        }
    )


def resolve_host_cli_transcript(resolved_root: Path) -> HostTranscriptBinding:
    """Resolve the active host CLI transcript via explicit env vars or exact `cwd` header match (zero `ps`)."""
    mcp_addr = os.environ.get("FORERSI_MCP_ADDRESS_FILE", "").strip()
    if mcp_addr and (mcp_path := safe_expanduser(mcp_addr)) is not None:
        decoded = decode_member_entry(mcp_path.name)
        if decoded is not None and len(mcp_path.parents) >= 3:
            session_dir = mcp_path.parents[2]
            if (session_dir / "runtime").is_dir():
                workgroup_name, agent_name, _ = decoded
                files = list_saved_member_transcript_files(session_dir, workgroup_name, agent_name)
                if files:
                    raw_harness = mcp_path.parent.name.strip().lower()
                    harness_key = "agy" if raw_harness == "antigravity" else raw_harness
                    return HostTranscriptBinding(
                        status="bound",
                        harness=harness_key,
                        transcript_path=files[-1],
                        detail=f"forersi:{workgroup_name}/{agent_name}",
                    )

    agy_cid = os.environ.get("ANTIGRAVITY_CONVERSATION_ID", "").strip()
    if agy_cid:
        app_data = os.environ.get("ANTIGRAVITY_APP_DATA_DIR", "").strip()
        if app_data and (app_data_path := safe_expanduser(app_data)) is not None:
            explicit_agy = (
                app_data_path
                / "brain"
                / agy_cid
                / ".system_generated"
                / "logs"
                / "transcript.jsonl"
            )
            if explicit_agy.is_file():
                return HostTranscriptBinding(
                    status="bound",
                    harness="agy",
                    transcript_path=explicit_agy.resolve(),
                    detail=f"cid={agy_cid}",
                )
        found_agy = find_agy_transcript(agy_cid)
        if found_agy is not None:
            return HostTranscriptBinding(
                status="bound",
                harness="agy",
                transcript_path=found_agy,
                detail=f"cid={agy_cid}",
            )

    pi_env = os.environ.get("PI_SESSION_FILE", "").strip()
    if pi_env and (pi_path := safe_expanduser(pi_env)) is not None and pi_path.is_file():
        return HostTranscriptBinding(
            status="bound",
            harness="pi",
            transcript_path=pi_path.resolve(),
            detail="env=PI_SESSION_FILE",
        )

    claude_sid = os.environ.get("CLAUDE_SESSION_ID", "").strip()
    if claude_sid:
        claude_base = (
            safe_expanduser(os.environ.get("CLAUDE_CONFIG_DIR") or "")
            or (Path.home() / ".claude")
        )
        projects_dir = claude_base / "projects"
        if projects_dir.is_dir():
            for cand in sorted(projects_dir.rglob(f"{claude_sid}.jsonl")):
                if cand.is_file() and "subagents" not in cand.parts:
                    return HostTranscriptBinding(
                        status="bound",
                        harness="claude",
                        transcript_path=cand.resolve(),
                        detail=f"sid={claude_sid}",
                    )

    codex_tid = os.environ.get("CODEX_THREAD_ID", "").strip()
    if codex_tid:
        codex_base = (
            safe_expanduser(os.environ.get("CODEX_HOME") or "")
            or (Path.home() / ".codex")
        )
        sessions_dir = codex_base / "sessions"
        if sessions_dir.is_dir():
            matches = sorted(
                (p for p in sessions_dir.rglob(f"*{codex_tid}*.jsonl") if p.is_file()),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if matches:
                return HostTranscriptBinding(
                    status="bound",
                    harness="codex",
                    transcript_path=matches[0].resolve(),
                    detail=f"tid={codex_tid}",
                )

    return match_host_transcript_by_exact_cwd(resolved_root)


def match_host_transcript_by_exact_cwd(resolved_root: Path) -> HostTranscriptBinding:
    """Match active `claude`, `codex`, or `pi` JSONL headers by exact normalized worktree `cwd`."""
    target_key = os.path.normcase(str(resolved_root))
    now = time.time()
    cutoff = now - RECENT_ACTIVE_TRANSCRIPT_WINDOW_SECONDS
    matched: list[tuple[float, str, Path]] = []

    def norm_cwd(raw_value: object) -> str:
        if not isinstance(raw_value, str) or not raw_value.strip():
            return ""
        if (expanded := safe_expanduser(raw_value)) is not None:
            with suppress(OSError):
                return os.path.normcase(str(expanded.resolve()))
        return os.path.normcase(raw_value.strip())

    claude_projects = (
        (
            safe_expanduser(os.environ.get("CLAUDE_CONFIG_DIR") or "")
            or (Path.home() / ".claude")
        )
        / "projects"
    )
    if claude_projects.is_dir():
        for proj_dir in claude_projects.iterdir():
            if not proj_dir.is_dir():
                continue
            for jf in proj_dir.glob("*.jsonl"):
                with suppress(OSError):
                    st = jf.stat()
                    if st.st_mtime < cutoff:
                        continue
                    with jf.open("r", encoding="utf-8", errors="replace") as handle:
                        for _ in range(6):
                            line = handle.readline()
                            if not line:
                                break
                            if not line.lstrip().startswith("{"):
                                continue
                            with suppress(ValueError):
                                rec = json.loads(line)
                                if (
                                    isinstance(rec, dict)
                                    and not rec.get("isSidechain")
                                    and norm_cwd(rec.get("cwd")) == target_key
                                ):
                                    matched.append((st.st_mtime, "claude", jf.resolve()))
                                    break

    codex_sessions = (
        (safe_expanduser(os.environ.get("CODEX_HOME") or "") or (Path.home() / ".codex"))
        / "sessions"
    )
    if codex_sessions.is_dir():
        for jf in codex_sessions.rglob("rollout-*.jsonl"):
            with suppress(OSError):
                st = jf.stat()
                if st.st_mtime < cutoff:
                    continue
                with jf.open("r", encoding="utf-8", errors="replace") as handle:
                    first_line = handle.readline()
                if first_line.lstrip().startswith("{"):
                    with suppress(ValueError):
                        rec = json.loads(first_line)
                        payload = rec.get("payload") if isinstance(rec, dict) else None
                        if (
                            isinstance(rec, dict)
                            and rec.get("type") == "session_meta"
                            and isinstance(payload, dict)
                            and norm_cwd(payload.get("cwd")) == target_key
                        ):
                            matched.append((st.st_mtime, "codex", jf.resolve()))

    pi_sessions = (
        (
            safe_expanduser(os.environ.get("PI_CODING_AGENT_DIR") or "")
            or (Path.home() / ".pi" / "agent")
        )
        / "sessions"
    )
    if pi_sessions.is_dir():
        for jf in pi_sessions.rglob("*.jsonl"):
            with suppress(OSError):
                st = jf.stat()
                if st.st_mtime < cutoff:
                    continue
                with jf.open("r", encoding="utf-8", errors="replace") as handle:
                    first_line = handle.readline()
                if first_line.lstrip().startswith("{"):
                    with suppress(ValueError):
                        rec = json.loads(first_line)
                        if (
                            isinstance(rec, dict)
                            and rec.get("type") == "session"
                            and norm_cwd(rec.get("cwd")) == target_key
                        ):
                            matched.append((st.st_mtime, "pi", jf.resolve()))

    if not matched:
        return HostTranscriptBinding(
            status="ambient_shell",
            harness="",
            transcript_path=None,
            detail="no active CLI session bound to this worktree",
        )

    matched.sort(key=lambda item: item[0], reverse=True)
    freshest_mtime = matched[0][0]
    concurrent = [
        item
        for item in matched
        if (freshest_mtime - item[0]) <= CONCURRENT_SESSION_AMBIGUITY_SECONDS
    ]
    unique_paths = {item[2] for item in concurrent}
    if len(unique_paths) >= 2:
        return HostTranscriptBinding(
            status="ambiguous_concurrent_sessions",
            harness="",
            transcript_path=None,
            detail=(
                f"{len(unique_paths)} concurrent CLI transcripts share cwd `{resolved_root}`; "
                "export session ID env var (`CLAUDE_SESSION_ID` / `CODEX_THREAD_ID` / `PI_SESSION_FILE`) "
                "to disambiguate."
            ),
        )
    _, harness, chosen_path = matched[0]
    return HostTranscriptBinding(
        status="bound",
        harness=harness,
        transcript_path=chosen_path,
        detail="cwd_exact_match",
    )


def evaluate_host_transcript_watermark(
    *,
    binding: HostTranscriptBinding,
    git_meta_dir: Path,
    matched_standards: Sequence[Path],
) -> tuple[list[str], str | None, list[Path]]:
    """Inspect host CLI transcript watermarks and cache in `<git-dir>/forersi_pulse_watermark.json`."""
    if binding.status != "bound" or binding.transcript_path is None:
        return ([f"- Status: `{binding.status}` ({binding.detail})"], None, [])

    appliers = {
        "agy": apply_agy_record,
        "claude": apply_claude_record,
        "codex": apply_codex_record,
        "pi": apply_pi_record,
    }
    applier = appliers.get(binding.harness)
    if applier is None:
        return ([f"- Status: unsupported harness `{binding.harness}`"], None, [])

    tpath = binding.transcript_path
    sig = stat_sig(tpath)
    cache_file = git_meta_dir / "forersi_pulse_watermark.json"
    cached_payload: dict[str, object] | None = None
    if cache_file.is_file():
        with suppress(OSError, ValueError):
            loaded = json.loads(cache_file.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                cached_payload = loaded

    sig_list = list(sig) if sig is not None else []
    call_count = 0
    latest_prompt_tokens = 0
    compaction_events = 0
    auto_compact_tokens = AgentConfig.AUTO_COMPACT_TOKENS
    root_model = ""
    read_keys: frozenset[str] = frozenset()

    if (
        cached_payload is not None
        and cached_payload.get("transcript_path") == str(tpath)
        and cached_payload.get("stat_sig") == sig_list
    ):
        raw_calls = cached_payload.get("call_count")
        raw_latest = cached_payload.get("latest_prompt_tokens")
        raw_comp = cached_payload.get("compaction_events")
        raw_auto = cached_payload.get("auto_compact_tokens")
        call_count = raw_calls if isinstance(raw_calls, int) else 0
        latest_prompt_tokens = raw_latest if isinstance(raw_latest, int) else 0
        compaction_events = raw_comp if isinstance(raw_comp, int) else 0
        auto_compact_tokens = (
            raw_auto
            if isinstance(raw_auto, int) and raw_auto > 0
            else AgentConfig.AUTO_COMPACT_TOKENS
        )
        root_model = str(cached_payload.get("root_model") or "")
        raw_reads = cached_payload.get("reads_since_compaction")
        if isinstance(raw_reads, list):
            read_keys = frozenset(x for x in raw_reads if isinstance(x, str))
    else:
        snap = update_incremental_jsonl_ledger(
            tpath,
            state_key=(binding.harness, ()),
            harness=binding.harness,
            pricing_overrides={},
            apply_record=applier,
        )
        trace = snap.prompt_trace
        explicit_compactions, read_keys = inspect_transcript_principle_reads((tpath,))
        compaction_events = max(trace.compaction_events, explicit_compactions)
        call_count = trace.call_count
        latest_prompt_tokens = trace.latest_prompt_tokens
        root_model = trace.root_model or snap.current_model or ""
        auto_compact_tokens = resolve_auto_compact_tokens(root_model or None)
        if git_meta_dir.is_dir():
            try:
                write_private_text(
                    cache_file,
                    json.dumps(
                        {
                            "transcript_path": str(tpath),
                            "harness": binding.harness,
                            "stat_sig": sig_list,
                            "call_count": call_count,
                            "latest_prompt_tokens": latest_prompt_tokens,
                            "compaction_events": compaction_events,
                            "auto_compact_tokens": auto_compact_tokens,
                            "root_model": root_model,
                            "reads_since_compaction": sorted(read_keys),
                        },
                        ensure_ascii=False,
                        indent=2,
                    )
                    + "\n",
                )
            except OSError as error:
                logger.debug("Failed to persist host pulse cache {}: {}", cache_file, error)

    rotation_reason = evaluate_window_lifecycle(
        compaction_events=compaction_events,
        latest_prompt_tokens=latest_prompt_tokens,
        auto_compact_tokens=auto_compact_tokens,
    ).reason
    unread_post_compaction: list[Path] = []
    if compaction_events > 0:
        for std_path in matched_standards:
            candidate_keys = {normalize_path_key(std_path)}
            if std_path.suffix.lower() == ".md":
                if std_path.name.endswith("_zh.md"):
                    counterpart = std_path.with_name(f"{std_path.name.removesuffix('_zh.md')}.md")
                else:
                    counterpart = std_path.with_name(f"{std_path.stem}_zh.md")
                candidate_keys.add(normalize_path_key(counterpart))
            if not (candidate_keys & read_keys):
                unread_post_compaction.append(std_path)

    model_tag = f", model=`{root_model}`" if root_model else ""
    lines = [
        f"- Bound CLI: `{binding.harness}` ({binding.detail}{model_tag}) | transcript=`{tpath}`",
        f"- Watermark: calls={call_count}, compactions={compaction_events}, "
        f"latest_prompt_tokens={latest_prompt_tokens}/{auto_compact_tokens}",
    ]
    if unread_post_compaction:
        lines.append(
            f"- Re-anchor needed after {compaction_events} compaction(s): "
            f"{len(unread_post_compaction)} matched standard(s) in [4] have not yet been re-read "
            "in full since the latest compaction. Call `read_file` in full on every flagged path "
            "and reconcile against `git diff` before writing further edits."
        )
    if rotation_reason is not None:
        lines.append(
            f"- Clean-boundary handoff recommended ({rotation_reason}): context degradation "
            "watermark reached. Finish stabilizing the current slice (`<3s` probe green, clean "
            "slice boundary), overwrite the live working register, export a noise-stripped Turn-1 "
            "handoff via `uv run --no-sync python scripts/verify_local.py --pulse "
            "--export-handoff tmp/forersi_handoff.md`, and hand off to a fresh 0-compaction session."
        )
    return lines, rotation_reason, unread_post_compaction


def write_deterministic_slice_handoff_bundle(
    *,
    export_path: Path,
    resolved_root: Path,
    diff_target: str,
    diff_stat: str,
    active_register: Path | None,
    reg_text: str,
    footprint_deltas: Sequence[tuple[str, int, int, str]],
    matched_standards: Sequence[Path],
    binding: HostTranscriptBinding,
    rotation_reason: str | None,
) -> None:
    """Write a deterministic zero-LLM Turn-1 slice handoff Markdown bundle to `export_path`."""
    sections: list[str] = [
        f"# Deterministic Turn-1 Slice Handoff (`{resolved_root}`)",
        "",
        "## 1. Turn-1 Disk Reality & Standard Verification Contract",
        f"- {TURN1_DISK_VERIFICATION_CONTRACT}",
        f"- Worktree path: `{resolved_root}` (diff baseline: `{diff_target}`)",
        "- Run `uv run --no-sync python scripts/verify_local.py --pulse` and `read_file` in full on:",
        *(f"  * `{std}`" for std in matched_standards),
        "",
        f"## 2. Live Working Register ({f'`{active_register}`' if active_register else 'none on disk'})",
        reg_text if reg_text else "(no register file written)",
        "",
        "## 3. Touched File Line-Count Footprint (`base -> current`)",
        diff_stat if diff_stat else "(clean against base)",
    ]
    for rel_path, base_lines, curr_lines, state_tag in footprint_deltas[:24]:
        delta = curr_lines - base_lines
        sections.append(
            f"- `{rel_path}` ({state_tag}): {base_lines}L -> {curr_lines}L ({delta:+d}L)"
        )

    if binding.status == "bound" and binding.transcript_path is not None:
        tpath = binding.transcript_path
        sections.extend(
            [
                "",
                "## 4. Predecessor Session Metadata & Archived Transcript Path",
                f"- Harness: `{binding.harness}` ({binding.detail}) | "
                f"rotation_trigger=`{rotation_reason or 'manual_export'}`",
                f"- Archived raw transcript (for on-demand targeted grep/read only; do NOT read whole file): `{tpath}`",
            ]
        )
        spine, full_qa = extract_human_dialogue_heritage((tpath,))
        if spine:
            sections.extend(["", "## 5. Verbatim Chronological Human Input Spine", *spine])
        if full_qa:
            sections.extend(["", "## 6. Complete Coalesced Visible Q&A Before Handoff", *full_qa])
        settled = extract_settled_step_heritage((tpath,))
        if settled:
            sections.extend(["", "## 7. Complete Settled Step Conclusions & Submissions", *settled])

    export_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_export = export_path.with_suffix(export_path.suffix + ".tmp")
    write_private_text(tmp_export, "\n".join(sections).rstrip() + "\n")
    replace_path(tmp_export, export_path)
