# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Read-only Live Working Register data structures, session collectors, and Markdown renderers.

Projects exploration-pool dead ends, workspace code footprints, shadowed-card-pruned knowledge
anchors, and matched on-disk principle files into immutable `WorkingRegisterSnapshot` objects and
renders full re-anchor register bodies, compact intermediate pointers, and self-read reminders
without acquiring locks or writing to disk.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from forersi.config import WorkflowConfig
from forersi.workflow_runtimes.exploration_pool import (
    ExplorationItem,
    collect_workspace_code_footprint,
)
from forersi.workflow_runtimes.handoffs.intent_projection import (
    build_operator_intent_pointer_lines,
)
from forersi.workflow_runtimes.knowledge.shared_docs import (
    CODEBASE_HOTSPOTS_FILENAME,
    SHARED_DIR_NAME,
)
from forersi.workflow_runtimes.knowledge.store import (
    KnowledgeStore,
    list_knowledge_companion_files,
    read_snapshot_package_provenance,
    resolve_sibling_local_overlay_dir,
)
from forersi.workflow_runtimes.standards import PrincipleTopic, resolve_principle_paths
from forersi.workflow_runtimes.types import BASELINE_ID

__all__ = [
    "WorkingRegisterSnapshot",
    "collect_knowledge_anchor_lines",
    "collect_pool_register_state",
    "format_register_live_focus_line",
    "format_working_register_reminder",
    "match_sensitive_principle_paths",
    "render_compact_working_register_pointer",
    "render_working_register_body",
    "resolve_register_target_session",
]


@dataclass(frozen=True, slots=True)
class WorkingRegisterSnapshot:
    """Immutable read-only projection of live session truths rendered into `<seat>.md`."""

    focus_line: str
    goal: str = ""
    constraint_lines: tuple[str, ...] = ()
    intent_pointer_lines: tuple[str, ...] = ()
    latest_steers: tuple[str, ...] = ()
    dynamic_sections: tuple[tuple[str, tuple[str, ...]], ...] = ()
    worktree_notes: str = ""
    probe_commands: tuple[str, ...] = ()
    footprint_lines: tuple[str, ...] = ()
    knowledge_anchor_lines: tuple[str, ...] = ()
    literature_dir: Path | None = None
    literature_count: int = 0
    repos_dir: Path | None = None
    repos_count: int = 0
    dead_ends: tuple[str, ...] = ()
    reanchor_paths: tuple[Path, ...] = ()


# ------------------------------------------------------------------
# Session target resolution, focus header, and principle matching
# ------------------------------------------------------------------


def resolve_register_target_session(
    session_directory: Path,
    target_session_directory: Path | None = None,
) -> Path:
    """Resolve the authoritative target session directory for a main workflow or attached subworkflow."""
    resolved = session_directory.expanduser().resolve()
    if target_session_directory is not None:
        return target_session_directory.expanduser().resolve()
    if (
        not (resolved / SHARED_DIR_NAME).is_dir()
        and resolved.parent.name == WorkflowConfig.SUBWORKFLOWS_DIR_NAME
        and (resolved.parents[1] / SHARED_DIR_NAME).is_dir()
    ):
        return resolved.parents[1]
    return resolved


def format_register_live_focus_line(
    resolved_session: Path,
    *,
    active_member: str | None,
    active_step: str | None,
    compaction_events: int,
    compaction_reanchor_due: bool,
) -> str:
    """Format the canonical line-2 `- Live focus:` header written to `runtime/registers/<seat>.md`."""
    focus_bits = [
        f"session=`{resolved_session.name}`",
        *([f"member=`{active_member}`"] if active_member else []),
        *([f"step=`{active_step}`"] if active_step else []),
        f"compactions={compaction_events}",
        f"reanchor_due={'yes' if compaction_reanchor_due else 'no'}",
    ]
    return "- Live focus: " + " | ".join(focus_bits)


def match_sensitive_principle_paths(
    touched_paths: Sequence[str | Path] = (),
    *,
    planned_paths: Sequence[str | Path] = (),
    repository_root: Path | None = None,
    compacted: bool = False,
    default_topics: Sequence[PrincipleTopic] = (),
) -> tuple[Path, ...]:
    """Resolve full on-disk topic principle files triggered by compaction, planned, or touched surfaces.

    Called by `register`, `monitoring.host_pulse`, and `forersi-maintain.state_machine`. Pure
    read-only resolution returning deduplicated paths in deterministic topic order.
    """
    topics: list[PrincipleTopic] = list(default_topics)

    def _add_topics(*items: PrincipleTopic) -> None:
        for topic in items:
            if topic not in topics:
                topics.append(topic)

    if compacted:
        _add_topics("code_style", "code_review", "oversight", "eval")
    for raw_path in (*touched_paths, *planned_paths):
        norm = str(raw_path).strip().replace("\\", "/").lower()
        if not norm:
            continue
        if norm.endswith(".j2") or "/prompts/" in norm or "/workflows/" in norm:
            _add_topics("code_style", "oversight", "ui_copy")
        if (
            norm.endswith((".tsx", ".jsx", ".css", ".html", ".svg", ".png"))
            or "/ui/" in norm
            or "/site/" in norm
        ):
            _add_topics("ui_copy")
        if norm.endswith(".md") or "/docs/" in norm or "readme" in norm:
            _add_topics("doc_style", "ui_copy")
        if norm.endswith((".py", ".rs")) or "verify_local" in norm:
            _add_topics("code_style", "code_review")
    return resolve_principle_paths(topics, repository_root=repository_root)


# ------------------------------------------------------------------
# Pure Markdown rendering and tail reminder formatting
# ------------------------------------------------------------------


def render_working_register_body(snapshot: WorkingRegisterSnapshot) -> str:
    """Render the workflow-managed top half of `<seat>.md` from `snapshot` (pure, zero I/O)."""
    lines: list[str] = [WorkflowConfig.WORKING_REGISTER_HEADING, snapshot.focus_line]
    if snapshot.goal or snapshot.constraint_lines or snapshot.intent_pointer_lines:
        lines.extend(
            [
                "\n## 1. Task Goal, Requirements & Invariants",
                *([f"- Goal: {snapshot.goal}"] if snapshot.goal else []),
                *snapshot.constraint_lines,
                *snapshot.intent_pointer_lines,
            ]
        )
    if snapshot.latest_steers:
        lines.extend(
            ["\n## 2. Recent Task & Watchdog Notes", *(f"- {s}" for s in snapshot.latest_steers)]
        )
    for sec_title, sec_rows in snapshot.dynamic_sections:
        lines.extend([f"\n## {sec_title}", *sec_rows])
    if snapshot.worktree_notes:
        lines.extend(["\n## Agent / Maintainer Live Scratch Register", snapshot.worktree_notes])

    lines.extend(
        [
            "\n## Verified Fast Probes, Code Footprint & Primary Research Anchors",
            *(f"- Fast probe / command anchor: {cmd}" for cmd in snapshot.probe_commands),
            *snapshot.footprint_lines,
            *snapshot.knowledge_anchor_lines,
            f"- Primary cache inventory: literature=`{snapshot.literature_dir}` "
            f"({snapshot.literature_count} unpacked) | repos=`{snapshot.repos_dir}` "
            f"({snapshot.repos_count} cloned)",
        ]
    )
    if snapshot.dead_ends:
        lines.extend(["\n## Recently Falsified Dead Ends (Do Not Repeat)", *snapshot.dead_ends])
    if snapshot.reanchor_paths:
        lines.extend(
            [
                "\n## Mandatory Self-Verification Standards on Disk "
                "(Full Modules, Callers, Rendered Prompts & Raw Outputs Beyond `git diff`)",
                *(f"- `{path}`" for path in snapshot.reanchor_paths),
            ]
        )
    return "\n".join(lines).rstrip()


def render_compact_working_register_pointer(
    session_directory: Path,
    *,
    register_file: Path,
    scratchpad_heading: str,
    target_session_directory: Path | None = None,
    active_step: str | None = None,
    active_member: str | None = None,
    compaction_events: int = 0,
    dynamic_sections: Sequence[tuple[str, Sequence[str]]] = (),
) -> str:
    """Render a compact disk-pointer tail for uncompacted ordinary intermediate steps.

    Called by `register.append_working_register_reminder`. Preserves live session knowledge
    override attribution (`[overrides ...]`) and the first summary bullet of each dynamic section.
    """
    resolved = session_directory.expanduser().resolve()
    target_session = resolve_register_target_session(resolved, target_session_directory)
    focus_bits = [
        f"session=`{resolved.name}`",
        *([f"member=`{active_member}`"] if active_member else []),
        *([f"step=`{active_step}`"] if active_step else []),
        f"compactions={compaction_events}",
        f"register=`{register_file}`",
    ]
    intent_lines = list(
        dict.fromkeys(
            (
                *build_operator_intent_pointer_lines(resolved),
                *(
                    build_operator_intent_pointer_lines(target_session)
                    if target_session != resolved
                    else ()
                ),
            )
        )
    )
    lines = [
        WorkflowConfig.WORKING_REGISTER_HEADING,
        "- Live focus: " + " | ".join(focus_bits),
        *intent_lines,
        *(
            [
                f"- Persistent seat scratchpad: edit `{scratchpad_heading}` at the bottom of "
                f"`{register_file}` to retain suspended branches and deferred leads across steps and shifts."
            ]
            if scratchpad_heading.strip()
            else []
        ),
    ]
    hotspots_candidate = target_session / SHARED_DIR_NAME / CODEBASE_HOTSPOTS_FILENAME
    if hotspots_candidate.is_file():
        lines.append(f"- Hotspot symbol spans (`Lstart-Lend`): `{hotspots_candidate.resolve()}`")
    session_kb_index = target_session / "knowledge" / "index.md"
    if session_kb_index.is_file():
        session_kb_store = KnowledgeStore(target_session)
        session_kb_entries = session_kb_store.list_session_recent()
        if session_kb_entries:
            shadowed_map = session_kb_store.shadowed_package_map()
            preview = ", ".join(
                (
                    f"`{entry.relative_path}` [overrides {', '.join(overridden)}]"
                    if (overridden := shadowed_map.get(entry.relative_path))
                    else f"`{entry.relative_path}`"
                )
                for entry in session_kb_entries[:6]
            )
            more = f" (+{len(session_kb_entries) - 6} more)" if len(session_kb_entries) > 6 else ""
            lines.append(
                f"- Live session knowledge (`{session_kb_index.resolve()}`, "
                f"{len(session_kb_entries)} card(s), authoritative over mounted packages): "
                f"{preview}{more}"
            )
    for _, sec_rows in dynamic_sections:
        if clean_rows := [row.rstrip() for row in sec_rows if row and row.strip()]:
            lines.append(clean_rows[0])
    return "\n".join(lines)


def format_working_register_reminder(
    register_markdown: str,
    *,
    reanchor_paths: Sequence[Path] = (),
    require_self_read: bool = False,
    compacted: bool = False,
    compaction_events: int = 0,
) -> str:
    """Format `register_markdown` as a clean tail section preserving prefix KV-cache.

    Called by `register.append_working_register_reminder` and exported on `forersi.workflow_runtimes`.
    Pure function with zero side effects.
    """
    if not (cleaned := register_markdown.strip()):
        return ""
    if not (require_self_read and reanchor_paths):
        return cleaned
    joined = ", ".join(f"`{path}`" for path in reanchor_paths)
    if compacted and compaction_events > 0:
        lead = (
            f"because your context just compacted (with active `shared/operator_intent.md` "
            f"requirements included inline above), use `git diff` only to locate changed paths "
            f"and re-open {joined} as needed alongside"
        )
    elif compacted:
        lead = (
            f"on this anchor turn (with active `shared/operator_intent.md` requirements or summary "
            f"above; open the file directly via `read_file` whenever you need exact verbatim "
            f"clauses), use `git diff` only to locate changed paths and re-open {joined} as "
            f"needed alongside"
        )
    else:
        lead = (
            f"because you are touching core code, prompt, or doc files, use `git diff` only to "
            f"locate changed paths and read {joined} in full (plus `shared/operator_intent.md` if "
            f"not already fresh in context),"
        )
    return (
        f"{cleaned}\n\nBefore you settle this step: {lead} the complete post-edit target modules "
        "(plus their callers and consumers), full rendered prompts or doc sections outside the "
        "diff, and raw runtime outputs in `artifacts/`. Share your concrete technical findings "
        "plainly in your reply, then call the active step exit tool in this same turn."
    )


# ------------------------------------------------------------------
# Read-only exploration-pool and shadowed-knowledge collectors
# ------------------------------------------------------------------


def collect_pool_register_state(
    session_dir: Path,
    items: Sequence[ExplorationItem],
    *,
    active_workspace_override: Path | None = None,
) -> tuple[list[str], list[str], Path | None]:
    """Collect recent falsified dead ends, workspace code footprint lines, and resolved workspace."""
    dead_ends: list[str] = []
    seen_dead: set[tuple[str, str]] = set()
    for item in reversed(items):
        why = (item.branch_stop_reason or item.analysis_summary or "").strip()
        if (
            (exp_id := item.exploration_id)
            and exp_id != BASELINE_ID
            and item.status == "retired"
            and why
            and (dedup_key := (exp_id, " ".join(item.name.split()).lower())) not in seen_dead
        ):
            dead_ends.append(f"- `#{exp_id}` ({item.name}): {why}")
            seen_dead.add(dedup_key)
            if len(dead_ends) >= 5:
                break
    dead_ends.reverse()

    base_item = next((item for item in items if item.exploration_id == BASELINE_ID), None)
    base_lines: int | None = None
    if base_item and base_item.code_workspace_path:
        base_fp = collect_workspace_code_footprint(
            Path(base_item.code_workspace_path),
            workspace_fingerprint=_settled_item_fingerprint(base_item),
        )
        if (
            isinstance(src_files := base_fp.get("source_files"), int)
            and src_files > 0
            and isinstance(raw_total := base_fp.get("total_lines"), int)
        ):
            base_lines = raw_total

    target_ws, target_prefix, target_label, target_fp = (
        active_workspace_override,
        "Active workspace",
        "worktree",
        None,
    )
    if target_ws is not None:
        resolved_override = target_ws.expanduser().resolve()
        matched = next(
            (
                item
                for item in reversed(items)
                if item.exploration_id
                and item.code_workspace_path
                and Path(item.code_workspace_path).resolve() == resolved_override
            ),
            None,
        )
        if matched and matched.exploration_id:
            target_label = f"#{matched.exploration_id}"
    else:
        lead = next(
            (
                item
                for item in reversed(items)
                if item.exploration_id != BASELINE_ID
                and item.status == "mature"
                and item.code_workspace_path
                and Path(item.code_workspace_path).is_dir()
            ),
            base_item,
        )
        if lead and lead.code_workspace_path:
            target_ws = Path(lead.code_workspace_path)
            target_prefix = (
                "Baseline workspace"
                if lead.exploration_id == BASELINE_ID
                else "Latest mature frontier workspace"
            )
            target_label = f"#{lead.exploration_id}"
            target_fp = _settled_item_fingerprint(lead)

    footprint_lines: list[str] = []
    if target_ws is not None and target_ws.is_dir():
        footprint = collect_workspace_code_footprint(
            target_ws, baseline_total_lines=base_lines, workspace_fingerprint=target_fp
        )
        raw_top = footprint.get("top_largest_files")
        top_text = (
            ", ".join(f"`{name}` ({count}L)" for name, count in raw_top)
            if isinstance(raw_top, list) and raw_top
            else "none"
        )
        delta_text = (
            f" (vs `#0`: {delta_val:+d}L)"
            if isinstance(delta_val := footprint.get("delta_vs_baseline_lines"), int)
            else ""
        )
        footprint_lines.append(
            f"- {target_prefix} `{target_label}` (`{target_ws}`): "
            f"{footprint['source_files']} source files, "
            f"{footprint['total_lines']} total lines{delta_text} | Largest files: {top_text}"
        )
    if (hotspots_file := session_dir / SHARED_DIR_NAME / CODEBASE_HOTSPOTS_FILENAME).is_file():
        footprint_lines.append(
            f"- Codebase hotspot symbol map (`Lstart-Lend` spans): `{hotspots_file.resolve()}`"
        )
    if (
        arch_root := session_dir / WorkflowConfig.RUNTIME_DIR_NAME / "reference_shared_archive"
    ).is_dir() and (
        arch_refs := sorted(path.name for path in arch_root.iterdir() if path.is_dir())
    ):
        footprint_lines.append(
            f"- Read-only `--reference` shared archive(s): `{arch_root}` ({', '.join(arch_refs)})"
        )
    return dead_ends, footprint_lines, target_ws


def collect_knowledge_anchor_lines(
    *,
    resolved_session: Path,
    target_session: Path,
) -> list[str]:
    """Collect active session and mounted knowledge anchors, filtering shadowed mounted slices."""
    kb_roots: list[tuple[str, Path]] = []
    seen_kb_roots: set[Path] = set()
    seen_package_names: set[str] = set()

    def _register_kb_root(label: str, path: Path, *, package_key: str | None = None) -> None:
        resolved_kb = path.resolve()
        if resolved_kb in seen_kb_roots:
            return
        if package_key is not None:
            norm_pkg = package_key.strip().lower()
            if norm_pkg and norm_pkg in seen_package_names:
                return
            if norm_pkg:
                seen_package_names.add(norm_pkg)
        seen_kb_roots.add(resolved_kb)
        kb_roots.append((label, resolved_kb))

    scan_sessions: tuple[tuple[str, Path], ...] = (
        (("", target_session), ("local:", resolved_session))
        if resolved_session != target_session
        else (("", target_session),)
    )
    session_shadowed_keys: set[str] = set()
    for prefix, sess_root in scan_sessions:
        session_kb_index = sess_root / "knowledge" / "index.md"
        if session_kb_index.is_file():
            sess_entries = KnowledgeStore(sess_root, package_roots=()).list_session()
            session_shadowed_keys.update(entry.relative_path for entry in sess_entries)
            if not prefix or sess_entries:
                _register_kb_root(
                    f"{prefix}session" if prefix else "session", session_kb_index.parent
                )
        runtime_kb_root = sess_root / WorkflowConfig.RUNTIME_DIR_NAME / "knowledge"
        if runtime_kb_root.is_dir():
            with suppress(OSError):
                for pkg_dir in sorted(runtime_kb_root.iterdir()):
                    pkg_index = pkg_dir / "index.md"
                    if not pkg_dir.is_symlink() and pkg_dir.is_dir() and pkg_index.is_file():
                        manifest_name, _, _ = read_snapshot_package_provenance(pkg_dir)
                        logical_pkg = manifest_name or pkg_dir.name
                        _register_kb_root(logical_pkg, pkg_dir, package_key=logical_pkg)

    anchor_lines: list[str] = []
    for kb_label, kb_root in kb_roots:
        is_session_kb = kb_label == "session" or kb_label.endswith(":session")
        if not is_session_kb:
            pkg_entries = KnowledgeStore(
                target_session, directory=kb_root, package_roots=()
            ).list_session()
            if not pkg_entries or (
                session_shadowed_keys
                and all(entry.relative_path in session_shadowed_keys for entry in pkg_entries)
            ):
                continue
        comp_files = list_knowledge_companion_files(kb_root)
        if not is_session_kb and session_shadowed_keys and comp_files:
            overlay_root = resolve_sibling_local_overlay_dir(kb_root)
            filtered_comp: list[Path] = []
            for comp_file in comp_files:
                resolved_comp = comp_file.resolve()
                rel_parts: tuple[str, ...] = ()
                if resolved_comp.is_relative_to(kb_root):
                    rel_parts = resolved_comp.relative_to(kb_root).parts
                elif overlay_root is not None and resolved_comp.is_relative_to(overlay_root):
                    rel_parts = resolved_comp.relative_to(overlay_root).parts
                if (
                    len(rel_parts) >= 2
                    and f"{rel_parts[0]}/{rel_parts[1]}.md" in session_shadowed_keys
                ):
                    continue
                filtered_comp.append(comp_file)
            comp_files = tuple(filtered_comp)
        if comp_files:
            rel_companions = [
                f"`{(cf.resolve().relative_to(kb_root).as_posix() if cf.resolve().is_relative_to(kb_root) else cf.resolve().as_posix())}`"
                for cf in comp_files[:6]
            ]
            more_suffix = f" (+{len(comp_files) - 6} more)" if len(comp_files) > 6 else ""
            comp_clause = (
                "companion `<category>/<slug>/*` scripts & `<15s` probes: "
                + ", ".join(rel_companions)
                + more_suffix
            )
        else:
            comp_clause = "inspect `<category>/<slug>.md` cards and sibling `<category>/<slug>/*` scripts/probes"
        anchor_lines.append(f"- Knowledge `{kb_label}` (`{kb_root / 'index.md'}`): {comp_clause}")
    return anchor_lines


def _settled_item_fingerprint(item: ExplorationItem | None) -> str | None:
    """Return an immutable content fingerprint for settled `mature` or `retired` items."""
    if item is None or item.status not in ("mature", "retired"):
        return None
    return item.verified_workspace_fingerprint or item.submitted_workspace_fingerprint
