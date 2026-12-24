# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Workflow-neutral non-compressed Live Working Register (`runtime/working_register.md`).

Maintains an in-place overwritten (zero chronological diary bloat, zero arbitrary line-count
caps) live working register per session and appends a plain conversational closing note at the
three 100% prefix-KV-cache-safe physical boundaries across all four CLI harnesses (`codex`,
`claude_code`, `antigravity`, `pi`):
  1. The end of every small-step `StateGraph` prompt (`ExplorerPoolDriver`, `RsiDefaultWorkflow`,
     `ForersiMaintainWorkflow`);
  2. The end of the next prompt dispatched after context compaction or reconnect (`BaseAgent`);
  3. The end of any mid-turn `BaseAgent.preempt_and_steer` factual update.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path

from forersi.config import WorkflowConfig
from forersi.utils.paths import write_private_text
from forersi.workflow_runtimes.exploration_pool import (
    ACTIVE_EXPLORATION_STATUSES,
    EXPLORATION_DB_FILENAME,
    EXPLORATIONS_DIR_NAME,
    ExplorationItem,
    ExplorationPool,
    collect_workspace_code_footprint,
)
from forersi.workflow_runtimes.shared_docs import (
    SHARED_DIR_NAME,
    count_cached_corpus_entries,
    extract_session_untested_leads,
)
from forersi.workflow_runtimes.telemetry_header import resolve_cache_subdirs
from forersi.workflow_runtimes.types import BASELINE_ID
from forersi.workflows.principles import PrincipleTopic, resolve_principle_paths

__all__ = [
    "OPERATOR_INTENT_CONTEXT_HEADING",
    "OPERATOR_INTENT_DELTA_HEADING",
    "PERIODIC_PRINCIPLE_REPLENISH_STRIDE",
    "STAGNATION_PRINCIPLE_REPLENISH_STEP",
    "WORKING_REGISTER_FILENAME",
    "WORKING_REGISTER_HEADING",
    "WORKING_REGISTER_NOTE_FILENAME",
    "append_working_register_reminder",
    "build_and_persist_working_register",
    "build_operator_intent_pointer_lines",
    "format_operator_intent_context_block",
    "format_operator_intent_delta_block",
    "format_working_register_reminder",
    "match_sensitive_principle_paths",
    "read_active_operator_intent_lines",
    "read_operator_intent_block_signatures",
    "read_operator_intent_snapshot",
    "should_replenish_full_principles",
    "working_register_path",
]

OPERATOR_INTENT_CONTEXT_HEADING = WorkflowConfig.OPERATOR_INTENT_CONTEXT_HEADING
OPERATOR_INTENT_DELTA_HEADING = "# Task Requirements Update (`shared/operator_intent.md` delta)"
PERIODIC_PRINCIPLE_REPLENISH_STRIDE = 6
STAGNATION_PRINCIPLE_REPLENISH_STEP = 4
WORKING_REGISTER_FILENAME = "working_register.md"
WORKING_REGISTER_NOTE_FILENAME = "working_register_notes.md"
WORKING_REGISTER_HEADING = WorkflowConfig.WORKING_REGISTER_HEADING
PROBE_CMD_RE = re.compile(
    r"`([^`\n]{6,220})`|(?:^|\n)\s*(?:\$\s*)?((?:pytest|uv run|python|bash|mpirun|cargo|bench|eval|\./)[^\n]{2,200})",
    re.IGNORECASE,
)


def working_register_path(session_directory: Path) -> Path:
    """Return `<session>/runtime/working_register.md`."""
    return (
        session_directory.expanduser().resolve()
        / WorkflowConfig.RUNTIME_DIR_NAME
        / WORKING_REGISTER_FILENAME
    )


def match_sensitive_principle_paths(
    touched_paths: Sequence[str | Path] = (),
    *,
    planned_paths: Sequence[str | Path] = (),
    repository_root: Path | None = None,
    compacted: bool = False,
    default_topics: Sequence[PrincipleTopic] = (),
) -> tuple[Path, ...]:
    """Resolve full on-disk topic principle files triggered by compaction, planned, or touched surfaces."""
    topics: list[PrincipleTopic] = list(default_topics)

    def add_topic(topic: PrincipleTopic) -> None:
        if topic not in topics:
            topics.append(topic)

    if compacted:
        for base_topic in ("code_style", "code_review", "oversight", "eval"):
            add_topic(base_topic)

    for raw_path in (*touched_paths, *planned_paths):
        norm = str(raw_path).strip().replace("\\", "/").lower()
        if not norm:
            continue
        if norm.endswith(".j2") or "/prompts/" in norm or "/workflows/" in norm:
            add_topic("code_style")
            add_topic("oversight")
            add_topic("ui_copy")
        if (
            norm.endswith((".tsx", ".jsx", ".css", ".html", ".svg", ".png"))
            or "/ui/" in norm
            or "/site/" in norm
        ):
            add_topic("ui_copy")
        if norm.endswith(".md") or "/docs/" in norm or "readme" in norm:
            add_topic("doc_style")
            add_topic("ui_copy")
        if norm.endswith((".py", ".rs")) or "verify_local" in norm:
            add_topic("code_style")
            add_topic("code_review")

    return resolve_principle_paths(topics, repository_root=repository_root)


def extract_live_probe_commands(shared_dir: Path) -> list[str]:
    """Extract runnable probe and benchmark commands from `target_profile.md` and `experiment_runbook.md`."""
    commands: list[str] = []
    seen: set[str] = set()
    for doc_name in ("target_profile.md", "experiment_runbook.md"):
        doc_path = shared_dir / doc_name
        if not doc_path.is_file():
            continue
        text = ""
        with suppress(OSError, UnicodeDecodeError):
            text = doc_path.read_text(encoding="utf-8", errors="replace")
        if not text:
            continue
        for match in PROBE_CMD_RE.finditer(text):
            cmd = (match.group(1) or match.group(2) or "").strip()
            if not cmd or (" " not in cmd and "/" not in cmd):
                continue
            low = cmd.lower()
            is_command = any(
                token in low
                for token in (
                    "pytest",
                    "python",
                    "uv ",
                    "bench",
                    "eval",
                    "probe",
                    "cargo",
                    "./",
                    "bash",
                    "forersi ",
                )
            )
            if is_command and cmd not in seen:
                seen.add(cmd)
                commands.append(f"`{doc_name}`: `{cmd}`")
            if len(commands) >= 8:
                return commands
    return commands


def read_task_goal_and_constraints(session_dir: Path) -> tuple[str, list[str]]:
    """Read the latest `TaskRevision` goal and stop conditions without duplicating `operator_intent.md`."""
    task_dir = session_dir / WorkflowConfig.RUNTIME_DIR_NAME / "task"
    if not task_dir.is_dir():
        return "", []
    revisions = sorted(task_dir.glob("revision_*.json"))
    if not revisions:
        return "", []
    with suppress(OSError, json.JSONDecodeError):
        payload = json.loads(revisions[-1].read_text(encoding="utf-8"))
        sub: Mapping[str, object] | None = None
        if isinstance(payload, Mapping):
            nested = payload.get("task_submission")
            sub = nested if isinstance(nested, Mapping) else payload
        if not isinstance(sub, Mapping):
            return "", []
        intent_exists = (session_dir / SHARED_DIR_NAME / "operator_intent.md").is_file()
        goal = "" if intent_exists else " ".join(str(sub.get("goal") or "").split())
        details: list[str] = []
        constraints = sub.get("constraints")
        if isinstance(constraints, Mapping):
            stops = constraints.get("stop_conditions")
            if isinstance(stops, list) and stops:
                details.append(f"- Stop conditions: {stops}")
            common = constraints.get("common_constraints")
            if not intent_exists and isinstance(common, Mapping) and common:
                details.append(f"- Common invariants: {dict(common)}")
        return goal, details
    return "", []


def read_operator_intent_snapshot(session_dir: Path) -> tuple[Path, str, int, str]:
    """Return `(resolved_path, sha256_prefix, revision, full_text)` for `shared/operator_intent.md`."""
    intent_path = (
        session_dir.expanduser().resolve() / SHARED_DIR_NAME / "operator_intent.md"
    ).resolve()
    if not intent_path.is_file():
        return intent_path, "", 0, ""
    raw_bytes = b""
    with suppress(OSError):
        raw_bytes = intent_path.read_bytes()
    if not raw_bytes:
        return intent_path, "", 0, ""
    raw_text = raw_bytes.decode("utf-8", errors="replace").strip()
    if not raw_text:
        return intent_path, "", 0, ""
    digest = hashlib.sha256(raw_bytes).hexdigest()[:16]
    rev_state_path = (
        session_dir.expanduser().resolve()
        / WorkflowConfig.RUNTIME_DIR_NAME
        / ".operator-intent-revision.json"
    )
    revision = 0
    if rev_state_path.is_file():
        with suppress(OSError, UnicodeError, json.JSONDecodeError, ValueError, TypeError):
            parsed = json.loads(rev_state_path.read_text(encoding="utf-8"))
            if isinstance(parsed, Mapping) and isinstance(parsed.get("revision"), int):
                revision = max(0, int(parsed["revision"]))
    return intent_path, digest, revision, raw_text


def read_active_operator_intent_lines(shared_dir: Path) -> list[str]:
    """Read root task requirements plus active user updates across revisions without dropping middle sections."""
    intent_path = shared_dir / "operator_intent.md"
    if not intent_path.is_file():
        return []
    with suppress(OSError, UnicodeDecodeError):
        raw = intent_path.read_text(encoding="utf-8", errors="replace").strip()
        if not raw:
            return []
        sections = [sec.strip() for sec in re.split(r"\n(?=##\s+)", raw) if sec.strip()]
        kept_lines: list[str] = []
        seen_directive_norms: set[str] = set()
        for sec_idx, section in enumerate(sections):
            sec_lines = [line.rstrip() for line in section.splitlines() if line.strip()]
            if not sec_lines:
                continue
            if sec_idx == 0:
                kept_lines.extend(sec_lines)
                for ln in sec_lines:
                    if not ln.lstrip().startswith("#"):
                        seen_directive_norms.add(" ".join(ln.lstrip("-* ").split()).lower())
                continue
            sec_heading = sec_lines[0]
            unique_body: list[str] = []
            for ln in sec_lines[1:]:
                stripped = ln.strip()
                if stripped.startswith("###"):
                    unique_body.append(ln)
                    continue
                norm = " ".join(stripped.lstrip("-* ").split()).lower()
                if not norm or norm in seen_directive_norms:
                    continue
                seen_directive_norms.add(norm)
                unique_body.append(ln)
            non_subhead = [ln for ln in unique_body if not ln.strip().startswith("###")]
            if non_subhead:
                kept_lines.append(sec_heading)
                kept_lines.extend(unique_body)
        return kept_lines
    return []


def _split_intent_sections(raw_text: str) -> tuple[str, list[tuple[str, str]]]:
    """Split `operator_intent.md` into `(preamble, [(full_section_block, body_signature), ...])`."""
    parts = re.split(r"(?m)(?=^## \[)", raw_text)
    preamble = ""
    blocks: list[tuple[str, str]] = []
    for part in parts:
        cleaned = part.strip()
        if not cleaned:
            continue
        if cleaned.startswith("## ["):
            _, _, body = cleaned.partition("\n")
            blocks.append((cleaned, " ".join(body.split())))
        elif not preamble:
            preamble = cleaned
    return preamble, blocks


def read_operator_intent_block_signatures(raw_text: str) -> tuple[str, ...]:
    """Return normalized body signatures for all `## [...]` entries in `operator_intent.md`."""
    if not raw_text.strip():
        return ()
    preamble, blocks = _split_intent_sections(raw_text)
    if blocks:
        return tuple(sig for _, sig in blocks if sig)
    norm_preamble = " ".join(preamble.split())
    return (norm_preamble,) if norm_preamble else ()


def format_operator_intent_context_block(session_dir: Path) -> tuple[str, str]:
    """Render the complete verbatim `shared/operator_intent.md` block for key-moment injection.

    Returns `(rendered_block, sha256_prefix)` when `shared/operator_intent.md` exists and is
    non-empty, or `("", "")` otherwise.
    """
    intent_path, digest, revision, full_text = read_operator_intent_snapshot(session_dir)
    if not full_text:
        return "", ""
    rev_clause = f"revision={revision}, " if revision > 0 else ""
    active_lines = read_active_operator_intent_lines(intent_path.parent)
    body = "\n".join(active_lines).strip() if active_lines else full_text
    block = (
        f"{OPERATOR_INTENT_CONTEXT_HEADING}\n"
        f"- Source: `{intent_path}` ({rev_clause}sha256=`{digest}`)\n\n"
        f"{body}"
    )
    return block, digest


def format_operator_intent_delta_block(
    session_dir: Path,
    *,
    delivered_blocks: Sequence[str],
) -> tuple[str, str, tuple[str, ...]]:
    """Render only newly added or modified `## [...]` blocks for mid-session uncompacted updates."""
    intent_path, digest, revision, full_text = read_operator_intent_snapshot(session_dir)
    if not full_text:
        return "", "", ()
    current_sigs = read_operator_intent_block_signatures(full_text)
    if not delivered_blocks:
        full_block, _ = format_operator_intent_context_block(session_dir)
        return full_block, digest, current_sigs
    _, blocks = _split_intent_sections(full_text)
    if not blocks:
        full_block, _ = format_operator_intent_context_block(session_dir)
        return full_block, digest, current_sigs
    delivered_set = set(delivered_blocks)
    delta_sections = [full_sec for full_sec, sig in blocks if sig and sig not in delivered_set]
    if not delta_sections:
        return "", digest, current_sigs
    rev_clause = f"revision={revision}, " if revision > 0 else ""
    delta_body = "\n\n".join(delta_sections).strip()
    rendered = (
        f"{OPERATOR_INTENT_DELTA_HEADING}\n"
        f"- Source: `{intent_path}` ({rev_clause}sha256=`{digest}`)\n\n"
        f"{delta_body}"
    )
    return rendered, digest, current_sigs


def build_operator_intent_pointer_lines(session_dir: Path) -> list[str]:
    """Build single-owner `shared/operator_intent.md` pointer lines for ordinary intermediate steps."""
    intent_path, digest, revision, raw_text = read_operator_intent_snapshot(session_dir)
    if not raw_text:
        return []
    raw_bytes_len = len(raw_text.encode("utf-8"))
    headings = [
        line.strip()[3:].strip()
        for line in raw_text.splitlines()
        if line.strip().startswith("## [")
    ]
    latest_clause = f"; latest entry `{headings[-1]}`" if headings else ""
    rev_clause = f"revision={revision}, " if revision > 0 else ""
    return [
        (
            f"- Task requirements (`{intent_path}`, "
            f"{rev_clause}sha256=`{digest}`, {raw_bytes_len:,} bytes{latest_clause}): "
            "delivered in full on Turn 1 and re-injected automatically after any context "
            "compaction, rotation, reset, or task update; re-open on disk anytime you want to "
            "check exact wording."
        ),
    ]


def collect_pool_register_state(
    session_dir: Path,
    items: Sequence[ExplorationItem],
    *,
    active_workspace_override: Path | None = None,
) -> tuple[list[str], list[str], Path | None]:
    """Collect recent falsified dead ends, code footprint lines, and the active workspace path."""
    dead_ends: list[str] = []
    for item in reversed(items):
        if (
            item.exploration_id
            and item.exploration_id != BASELINE_ID
            and item.status == "retired"
            and (item.branch_stop_reason or item.analysis_summary)
        ):
            why = (item.branch_stop_reason or item.analysis_summary or "").strip()
            dead_ends.append(f"- `#{item.exploration_id}` ({item.name}): {why}")
            if len(dead_ends) >= 5:
                break
    dead_ends.reverse()

    baseline_item = next((it for it in items if it.exploration_id == BASELINE_ID), None)
    baseline_lines: int | None = None
    if baseline_item and baseline_item.code_workspace_path:
        base_static_fp = (
            (
                baseline_item.verified_workspace_fingerprint
                or baseline_item.submitted_workspace_fingerprint
            )
            if baseline_item.status in ("mature", "retired")
            else None
        )
        base_fp = collect_workspace_code_footprint(
            Path(baseline_item.code_workspace_path),
            workspace_fingerprint=base_static_fp,
        )
        raw_files = base_fp.get("source_files")
        raw_total = base_fp.get("total_lines")
        if isinstance(raw_files, int) and raw_files > 0 and isinstance(raw_total, int):
            baseline_lines = raw_total

    target_ws = active_workspace_override
    target_label = "worktree"
    target_static_fp: str | None = None
    if target_ws is None:
        lead_item = next(
            (
                it
                for it in reversed(items)
                if it.exploration_id != BASELINE_ID
                and it.status in (*ACTIVE_EXPLORATION_STATUSES, "mature")
                and it.code_workspace_path
                and Path(it.code_workspace_path).is_dir()
            ),
            baseline_item,
        )
        if lead_item is not None and lead_item.code_workspace_path:
            target_ws = Path(lead_item.code_workspace_path)
            target_label = f"#{lead_item.exploration_id}"
            if lead_item.status in ("mature", "retired"):
                target_static_fp = (
                    lead_item.verified_workspace_fingerprint
                    or lead_item.submitted_workspace_fingerprint
                )

    footprint_lines: list[str] = []
    if target_ws is not None and target_ws.is_dir():
        fp = collect_workspace_code_footprint(
            target_ws,
            baseline_total_lines=baseline_lines,
            workspace_fingerprint=target_static_fp,
        )
        raw_top = fp.get("top_largest_files")
        top_desc = (
            ", ".join(f"`{name}` ({cnt}L)" for name, cnt in raw_top)
            if isinstance(raw_top, list) and raw_top
            else "none"
        )
        delta_val = fp.get("delta_vs_baseline_lines")
        delta_clause = (
            f" (vs `#0`: {'+' if delta_val >= 0 else ''}{delta_val}L)"
            if isinstance(delta_val, int)
            else ""
        )
        footprint_lines.append(
            f"- Workspace `{target_label}` (`{target_ws}`): {fp['source_files']} source files, "
            f"{fp['total_lines']} total lines{delta_clause} | Largest files: {top_desc}"
        )

    archive_root = session_dir / WorkflowConfig.RUNTIME_DIR_NAME / "reference_shared_archive"
    if archive_root.is_dir():
        archived_refs = sorted(p.name for p in archive_root.iterdir() if p.is_dir())
        if archived_refs:
            footprint_lines.append(
                f"- Read-only `--reference` shared archive(s): `{archive_root}` ({', '.join(archived_refs)})"
            )
    return dead_ends, footprint_lines, target_ws


def build_and_persist_working_register(
    session_directory: Path,
    *,
    active_step: str | None = None,
    active_member: str | None = None,
    compaction_events: int = 0,
    compaction_reanchor_due: bool = False,
    latest_steers: Sequence[str] = (),
    dynamic_sections: Sequence[tuple[str, Sequence[str]]] = (),
    touched_paths: Sequence[str | Path] = (),
    planned_paths: Sequence[str | Path] = (),
    active_workspace: Path | None = None,
    repository_root: Path | None = None,
    default_topics: Sequence[PrincipleTopic] = (),
    items: Sequence[ExplorationItem] | None = None,
) -> tuple[str, tuple[Path, ...]]:
    """Overwrite `<session>/runtime/working_register.md` in place with live non-compressed truths.

    Eliminates chronological diary accumulation by overwriting the register cleanly each step while
    preserving full active operator intent, pending obligations/slices, invariants, fast probes,
    falsified dead ends, untested primary corpus leads, and code footprint telemetry without
    arbitrary line-count or byte-count compression caps.
    """
    resolved_session = session_directory.expanduser().resolve()
    shared_dir = resolved_session / SHARED_DIR_NAME
    db_path = resolved_session / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME
    resolved_items: list[ExplorationItem]
    if items is not None:
        resolved_items = list(items)
    else:
        resolved_items = []
        if db_path.is_file():
            with suppress(OSError, sqlite3.Error, ValueError):
                resolved_items = ExplorationPool(resolved_session, read_only=True).list()

    goal, task_constraint_lines = read_task_goal_and_constraints(resolved_session)
    intent_pointer_lines = build_operator_intent_pointer_lines(resolved_session)
    probe_cmds = extract_live_probe_commands(shared_dir)
    dead_ends, footprint_lines, resolved_ws = collect_pool_register_state(
        resolved_session,
        resolved_items,
        active_workspace_override=active_workspace,
    )

    corpus_path = shared_dir / "research_corpus.md"
    untested_leads = extract_session_untested_leads(corpus_path, resolved_items)
    literature_dir, repos_dir = resolve_cache_subdirs(resolved_session)
    cached_papers, cached_repos = count_cached_corpus_entries(
        literature_dir=literature_dir,
        repos_dir=repos_dir,
    )

    agent_note_candidates = [
        shared_dir / WORKING_REGISTER_NOTE_FILENAME,
        resolved_session / WorkflowConfig.RUNTIME_DIR_NAME / WORKING_REGISTER_NOTE_FILENAME,
    ]
    if resolved_ws is not None:
        agent_note_candidates.append(resolved_ws / ".git" / "forersi_register.md")
    agent_notes = ""
    for cand in agent_note_candidates:
        if cand.is_file():
            with suppress(OSError, UnicodeDecodeError):
                raw_note = cand.read_text(encoding="utf-8", errors="replace").strip()
                if raw_note:
                    agent_notes = f"Source `{cand}`:\n{raw_note}"
                    break

    effective_repo = repository_root or (
        resolved_ws if resolved_ws is not None and (resolved_ws / "docs").is_dir() else None
    )
    reanchor_paths = match_sensitive_principle_paths(
        touched_paths,
        planned_paths=planned_paths,
        repository_root=effective_repo,
        compacted=compaction_reanchor_due,
        default_topics=default_topics,
    )

    lines: list[str] = [
        WORKING_REGISTER_HEADING,
    ]
    focus_bits: list[str] = [f"session=`{resolved_session.name}`"]
    if active_member:
        focus_bits.append(f"member=`{active_member}`")
    if active_step:
        focus_bits.append(f"step=`{active_step}`")
    focus_bits.append(f"compactions={compaction_events}")
    focus_bits.append(f"reanchor_due={'yes' if compaction_reanchor_due else 'no'}")
    lines.append("- Live focus: " + " | ".join(focus_bits))

    if goal or task_constraint_lines or intent_pointer_lines:
        lines.append("\n## 1. Task Goal, Requirements & Invariants")
        if goal:
            lines.append(f"- Goal: {goal}")
        lines.extend(task_constraint_lines)
        lines.extend(intent_pointer_lines)

    clean_steers = [s.strip() for s in latest_steers if s and s.strip()]
    if clean_steers:
        lines.append("\n## 2. Recent Task & Watchdog Notes")
        for steer in clean_steers:
            lines.append(f"- {steer}")

    for sec_title, sec_rows in dynamic_sections:
        clean_rows = [row.rstrip() for row in sec_rows if row and row.strip()]
        if sec_title.strip() and clean_rows:
            lines.append(f"\n## {sec_title.strip()}")
            lines.extend(clean_rows)

    if agent_notes:
        lines.append("\n## Agent / Maintainer Live Scratch Register")
        lines.append(agent_notes)

    lines.append("\n## Verified Fast Probes, Code Footprint & Primary Research Anchors")
    for cmd_entry in probe_cmds:
        lines.append(f"- Fast probe / command anchor: {cmd_entry}")
    lines.extend(footprint_lines)
    lines.append(
        f"- Primary cache inventory: literature=`{literature_dir}` ({cached_papers} unpacked) | "
        f"repos=`{repos_dir}` ({cached_repos} cloned)"
    )
    if untested_leads:
        lines.append(
            "- Untested primary leads in `shared/research_corpus.md`: "
            + ", ".join(f"`{lead}`" for lead in untested_leads[:10])
        )

    if dead_ends:
        lines.append("\n## Recently Falsified Dead Ends (Do Not Repeat)")
        lines.extend(dead_ends)

    if reanchor_paths:
        lines.append(
            "\n## Mandatory Self-Verification Standards on Disk (Full Modules, Callers, Rendered Prompts & Raw Outputs Beyond `git diff`)"
        )
        for std_path in reanchor_paths:
            lines.append(f"- `{std_path}`")

    rendered = "\n".join(lines).rstrip() + "\n"
    reg_file = working_register_path(resolved_session)
    with suppress(OSError):
        reg_file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        write_private_text(reg_file, rendered)
    return rendered, reanchor_paths


def should_replenish_full_principles(
    *,
    turn_index: int,
    stride: int = PERIODIC_PRINCIPLE_REPLENISH_STRIDE,
    compacted: bool = False,
    stage_inflection: bool = False,
    stagnant_streak: int = 0,
) -> bool:
    """Return `True` when a multi-turn conversation should receive a full 5-principle refresh.

    Fires on periodic cadence (`turn_index > 1` and divisible by `stride`), immediately after any
    context compaction or reconnect, on genuine stage inflections (such as bounce feedback or
    ceiling/impasse restudy), or at stepped frontier-stall boundaries (`stagnant_streak > 0` and
    divisible by `STAGNATION_PRINCIPLE_REPLENISH_STEP`), avoiding per-step prompt bloat while
    preventing principle erosion over long unattended runs.
    """
    if (
        compacted
        or stage_inflection
        or (stagnant_streak > 0 and stagnant_streak % STAGNATION_PRINCIPLE_REPLENISH_STEP == 0)
    ):
        return True
    effective_stride = max(2, stride)
    return turn_index > 1 and (turn_index % effective_stride == 0)


def format_working_register_reminder(
    register_markdown: str,
    *,
    reanchor_paths: Sequence[Path] = (),
    require_self_read: bool = False,
) -> str:
    """Render `register_markdown` as a clean tail section preserving prefix KV-cache."""
    cleaned = register_markdown.strip()
    if not cleaned:
        return ""
    self_check_line = ""
    if require_self_read and reanchor_paths:
        joined = ", ".join(f"`{p}`" for p in reanchor_paths)
        self_check_line = (
            "\n\nBefore you settle this step: because context compacted or you are touching "
            "core code, prompt, or doc files, use `git diff` only to locate changed paths and "
            f"read {joined} in full alongside `shared/operator_intent.md`, the complete post-edit "
            "target modules (plus their callers and consumers), full rendered prompts or doc "
            "sections outside the diff, and raw runtime outputs in `artifacts/`. Share your "
            "concrete technical findings plainly in your reply, then call "
            "the active step exit tool in this same turn."
        )
    return f"{cleaned}{self_check_line}"


def _build_compact_working_register_pointer(
    session_directory: Path,
    *,
    active_step: str | None,
    active_member: str | None,
    compaction_events: int,
    dynamic_sections: Sequence[tuple[str, Sequence[str]]],
) -> str:
    """Build a 2-4 line disk-pointer tail for uncompacted ordinary intermediate steps."""
    resolved_session = session_directory.expanduser().resolve()
    reg_file = working_register_path(resolved_session)
    focus_bits: list[str] = [f"session=`{resolved_session.name}`"]
    if active_member:
        focus_bits.append(f"member=`{active_member}`")
    if active_step:
        focus_bits.append(f"step=`{active_step}`")
    focus_bits.append(f"compactions={compaction_events}")
    focus_bits.append(f"register=`{reg_file}`")
    lines: list[str] = [
        WORKING_REGISTER_HEADING,
        "- Live focus: " + " | ".join(focus_bits),
    ]
    intent_lines = build_operator_intent_pointer_lines(resolved_session)
    if intent_lines:
        lines.extend(intent_lines)
    for _, sec_rows in dynamic_sections[:1]:
        added = 0
        for row in sec_rows:
            if row and row.strip():
                lines.append(row.rstrip())
                added += 1
                if added >= 2:
                    break
    return "\n".join(lines)


def append_working_register_reminder(
    prompt: str,
    session_directory: Path,
    *,
    active_step: str | None = None,
    active_member: str | None = None,
    compaction_events: int = 0,
    compaction_reanchor_due: bool = False,
    latest_steers: Sequence[str] = (),
    dynamic_sections: Sequence[tuple[str, Sequence[str]]] = (),
    touched_paths: Sequence[str | Path] = (),
    planned_paths: Sequence[str | Path] = (),
    active_workspace: Path | None = None,
    repository_root: Path | None = None,
    default_topics: Sequence[PrincipleTopic] = (),
    items: Sequence[ExplorationItem] | None = None,
) -> str:
    """Persist `runtime/working_register.md` on disk and append full or compact pointer tail."""
    if WORKING_REGISTER_HEADING in prompt:
        return prompt
    register_md, reanchor_paths = build_and_persist_working_register(
        session_directory,
        active_step=active_step,
        active_member=active_member,
        compaction_events=compaction_events,
        compaction_reanchor_due=compaction_reanchor_due,
        latest_steers=latest_steers,
        dynamic_sections=dynamic_sections,
        touched_paths=touched_paths,
        planned_paths=planned_paths,
        active_workspace=active_workspace,
        repository_root=repository_root,
        default_topics=default_topics,
        items=items,
    )
    has_steers = any(s and s.strip() for s in latest_steers)
    tail_body = (
        register_md
        if (compaction_reanchor_due or has_steers)
        else _build_compact_working_register_pointer(
            session_directory,
            active_step=active_step,
            active_member=active_member,
            compaction_events=compaction_events,
            dynamic_sections=dynamic_sections,
        )
    )
    require_read = bool(compaction_reanchor_due or touched_paths or planned_paths)
    reminder = format_working_register_reminder(
        tail_body,
        reanchor_paths=reanchor_paths,
        require_self_read=require_read,
    )
    if not reminder:
        return prompt
    return f"{prompt.rstrip()}\n\n{reminder}"
