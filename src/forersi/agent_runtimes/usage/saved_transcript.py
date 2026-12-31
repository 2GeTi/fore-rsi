# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Read-only terminal panes and transcript formatting for paused or archived workflow members."""

from __future__ import annotations

import asyncio
import base64
import json
import re
import sqlite3
import subprocess
import threading
from collections import OrderedDict
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote

from forersi.agent_runtimes import (
    HARNESS_STORAGE_DIRS,
    find_saved_member_harnesses,
    get_agent_runtime_class,
)
from forersi.agent_runtimes.base_runtime import (
    AGENT_STATE_METADATA_KEY,
    member_pane_key,
)
from forersi.agent_runtimes.usage.store import (
    AGENT_NUMBER_SUFFIX_RE,
    BUILTIN_ROLE_NAMES,
    can_use_claude_transcript_link,
    decode_member_entry,
    encode_member_stem,
    infer_role_name,
    merge_codex_rollout_files,
    parse_member_seat_and_generation,
    read_binding_text_strict,
    read_checkpoint_retired_records,
    stat_sig,
    workgroup_rank,
)
from forersi.agent_runtimes.usage.transcript_heritage import (
    TranscriptTurnRecord,
    inspect_transcript_principle_reads,
    is_synthetic_api_error_record,
    parse_transcript_turn_records,
    resolve_logical_seat_identity,
    strip_codex_synthetic_user_boilerplate,
)
from forersi.agent_runtimes.usage.turn_attribution import (
    TurnAttributionIndex,
    display_speaker_label,
    load_turn_attribution_index,
)
from forersi.config import (
    AgentConfig,
    WorkflowConfig,
    read_ui_language,
    ui_language_path,
)
from forersi.sessions.location import rebase_session_internal_path
from forersi.utils.math_text import render_markdown_math
from forersi.utils.terminal import (
    DORMANT_JSON_WIRE_BYTE_CAP,
    PANE_FOCUS_EVENTS,
    PANE_FOCUS_SUBSCRIPTIONS,
    PaneLocation,
    can_subscribe_terminal_events,
    clamp_dormant_text_to_json_budget,
    ensure_terminal_pane,
    report_terminal_metadata,
    subscribe_terminal_events,
)

__all__ = [
    "MAX_HYDRATED_MEMBER_PANES",
    "TranscriptTurnRecord",
    "agent_sort_key",
    "cancel_lazy_pane_hydration",
    "clip_fold_tool_output",
    "collect_mirrored_codex_thread_ids",
    "collect_seat_lineage_transcripts",
    "count_member_tool_breakdown",
    "count_member_tool_calls",
    "discover_saved_members",
    "encode_dormant_fold_marker",
    "format_cached_transcript_segment",
    "format_dormant_member_header",
    "format_dormant_member_transcript",
    "format_transcript_markdown_ansi",
    "format_transcript_user_turn",
    "format_transient_continuation_notice",
    "has_substantive_saved_member_work",
    "infer_member_role_name",
    "inspect_transcript_principle_reads",
    "is_transient_continuation_prompt",
    "iter_transcript_tool_calls",
    "list_saved_member_transcript_files",
    "member_transcript_signature",
    "mount_saved_member_panes",
    "normalize_model_and_effort",
    "normalize_transcript_model_label",
    "parse_transcript_turn_records",
    "render_saved_member_transcript",
    "resolve_logical_seat_identity",
    "sync_dormant_member_pane",
    "transcript_files_have_substantive_work",
    "workgroup_order",
]

DORMANT_FOLD_OSC_PREFIX = "\x1b]777;fold;"
MAX_FOLD_DETAIL_LINES = 80
MAX_FOLD_DETAIL_CHARS = 4_800
_FOLD_ID_FILE_STRIDE = 1_000_000
_MAX_TOOL_OUTPUT_RETAIN_CHARS = MAX_FOLD_DETAIL_CHARS * 2 + 512
_MAX_TOOL_OUTPUT_RETAIN_LINES = MAX_FOLD_DETAIL_LINES + 12
_MAX_SEGMENT_CACHE_BYTES = 96_000_000

_SEGMENT_CACHE_LOCK = threading.Lock()
_SEGMENT_CACHE: OrderedDict[tuple[object, ...], tuple[int, str]] = OrderedDict()
_SEGMENT_CACHE_BYTES = 0
TRANSIENT_CONTINUATION_PREFIXES: tuple[str, ...] = (
    "Your previous turn was interrupted by a transient API or connection error.",
    "The previous turn was interrupted by a transient API or connection error.",
)
EFFORT_TOKEN_SET = frozenset({"low", "medium", "high", "xhigh", "max"})
EMBEDDED_EFFORT_PAREN_RE = re.compile(
    r"\s*\((low|medium|high|xhigh|max)\)\s*$",
    flags=re.IGNORECASE,
)
EMBEDDED_EFFORT_SUFFIX_RE = re.compile(
    r"^(gemini-[0-9a-z.-]+?)-(low|medium|high|xhigh|max)$",
    flags=re.IGNORECASE,
)
TRANSCRIPT_MD_LINK_RE = re.compile(r"\[([^\[\]\n]+)\]\(([^()\s]+)\)")
TRANSCRIPT_HEADING_RE = re.compile(r"^(\s*)#{1,6}\s+(.+?)\s*$")
TRANSCRIPT_BULLET_RE = re.compile(r"^(\s*)[-*+]\s+(.+)$")
TRANSCRIPT_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
TRANSCRIPT_BOLD_RE = re.compile(r"\*\*([^\*\n]+?)\*\*")
_CANONICAL_UUID_RE = re.compile(
    r"([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})",
    flags=re.IGNORECASE,
)


def _transcript_dedup_key(resolved_path: Path) -> str:
    """Return a canonical conversation/thread identity key across native and mirrored paths."""
    if ".system_generated" in resolved_path.parts:
        sys_idx = resolved_path.parts.index(".system_generated")
        if sys_idx >= 1 and (conv_id := resolved_path.parts[sys_idx - 1].strip().lower()):
            return f"agy:{conv_id}"
    if match := _CANONICAL_UUID_RE.search(resolved_path.stem):
        return f"uuid:{match.group(1).lower()}"
    return f"path:{resolved_path}"


MAX_HYDRATED_MEMBER_PANES = 6
_LAZY_STUB_MOUNT_CONCURRENCY = 8


@dataclass(frozen=True, slots=True)
class _LazySavedPaneSpec:
    """Metadata needed to lazily render or evict one dormant saved member pane on focus."""

    session_directory: Path
    workspace_id: str
    workgroup_name: str
    agent_name: str
    pane_label: str
    model_label: str
    tokens: dict[str, str]
    tool_calls: int = 0


_LAZY_PANE_REGISTRY: dict[str, dict[str, _LazySavedPaneSpec]] = {}
_LAZY_HYDRATION_TASKS: dict[str, asyncio.Task[None]] = {}
_LAZY_HYDRATION_LIMITS: dict[str, int] = {}


async def cancel_lazy_pane_hydration(terminal_session_name: str) -> None:
    """Cancel any active lazy-pane hydration watcher and clear registered specs for `terminal_session_name`."""
    _LAZY_PANE_REGISTRY.pop(terminal_session_name, None)
    _LAZY_HYDRATION_LIMITS.pop(terminal_session_name, None)
    task = _LAZY_HYDRATION_TASKS.pop(terminal_session_name, None)
    if task is not None and not task.done():
        task.cancel()
        with suppress(asyncio.CancelledError, Exception):
            await task


async def mount_saved_member_panes(
    terminal_session_name: str,
    session_directory: Path,
    workspace_id: str,
    *,
    paused_members: AbstractSet[tuple[str, str]] | None = None,
    member_states: Mapping[tuple[str, str], str] | None = None,
    member_tool_calls: Mapping[tuple[str, str], int] | None = None,
    member_models: Mapping[tuple[str, str], str] | None = None,
    default_state: str = "retired",
    role_configs: Mapping[str, AgentConfig] | None = None,
    skip_members: Collection[tuple[str, str]] = (),
    inner_session_name: str | None = None,
    max_hydrated: int = MAX_HYDRATED_MEMBER_PANES,
) -> None:
    """Mount 100% lazy zero-PTY metadata stubs for saved workflow members and hydrate on focus (#109).

    Single canonical implementation shared by `standby`, `resume`, post-run settlement, and offline
    archived viewing. Avoids startup transcript rendering and file scans across dozens of retired
    members by mounting lightweight placeholder stubs under a bounded `Semaphore(8)` concurrency
    limit and hydrating only focused panes via a bounded LRU (`max_hydrated`, default 6) that
    evicts least-recently-used unviewed panes back to stubs.
    """
    skipped = set(skip_members)
    discovered = await asyncio.to_thread(discover_saved_members, session_directory)
    active_unspawned: set[tuple[str, str]] = set()
    if paused_members:
        active_unspawned.update((wg, ag) for wg, ag in paused_members if wg and ag)
    if member_states:
        active_unspawned.update(
            (wg, ag)
            for (wg, ag), st in member_states.items()
            if wg and ag and st and st != "retired"
        )
    members = (discovered | active_unspawned) - skipped
    if not members:
        return
    ordered = sorted(
        members,
        key=lambda pair: (int(workgroup_order(pair[0])), pair[0], agent_sort_key(pair[1])),
    )
    configs_by_role = dict(role_configs) if role_configs else {}
    role_lookup = {name.lower(): name for name in configs_by_role}
    cwd = session_directory.resolve()

    specs: dict[str, _LazySavedPaneSpec] = {}
    for workgroup_name, agent_name in ordered:
        explicit_state = (
            member_states.get((workgroup_name, agent_name)) if member_states is not None else None
        )
        if explicit_state:
            state = explicit_state
        elif paused_members is not None and (workgroup_name, agent_name) in paused_members:
            state = "paused"
        else:
            state = default_state
        explicit_steps = (
            member_tool_calls.get((workgroup_name, agent_name))
            if member_tool_calls is not None
            else None
        )
        tool_calls = max(0, int(explicit_steps)) if explicit_steps is not None else 0
        tokens = {
            "forersi_group": workgroup_name,
            "forersi_group_order": workgroup_order(workgroup_name),
            "forersi_member": agent_name,
            AGENT_STATE_METADATA_KEY: state,
        }
        base_key = member_pane_key(workgroup_name, agent_name)
        if inner_session_name:
            tokens["forersi_inner_session"] = inner_session_name
            pane_key = f"forersi.inner.{inner_session_name}.{base_key}"
            pane_label = f"{inner_session_name}:{workgroup_name}/{agent_name}"
        else:
            pane_key = base_key
            pane_label = f"{workgroup_name}/{agent_name}"
        model_label = ""
        if member_models is not None and (workgroup_name, agent_name) in member_models:
            model_label = member_models[(workgroup_name, agent_name)]
        else:
            role_cfg = configs_by_role.get(
                infer_member_role_name(workgroup_name, agent_name, role_lookup)
            )
            if role_cfg is not None:
                model_label = normalize_transcript_model_label(role_cfg.model, role_cfg.effort)
        specs[pane_key] = _LazySavedPaneSpec(
            session_directory=cwd,
            workspace_id=workspace_id,
            workgroup_name=workgroup_name,
            agent_name=agent_name,
            pane_label=pane_label,
            model_label=model_label,
            tokens=tokens,
            tool_calls=tool_calls,
        )

    # Stage 1: mount ultra-lightweight placeholder stubs under bounded concurrency (zero transcript I/O).
    mount_sem = asyncio.Semaphore(_LAZY_STUB_MOUNT_CONCURRENCY)

    async def _mount_stub(pane_key: str, spec: _LazySavedPaneSpec) -> None:
        stub_text = format_dormant_member_header(
            spec.workgroup_name,
            spec.agent_name,
            model_label=spec.model_label,
            tool_calls=spec.tool_calls,
            live_headless=False,
            placeholder=True,
        )
        async with mount_sem:
            await ensure_terminal_pane(
                terminal_session_name,
                key=pane_key,
                working_directory=spec.session_directory,
                workspace_id=spec.workspace_id,
                label=spec.pane_label,
                tokens=spec.tokens,
                dormant=True,
                dormant_text=stub_text,
            )

    await asyncio.gather(*(_mount_stub(k, spec) for k, spec in specs.items()))

    # Stage 2: merge specs into the per-session registry and ensure one focus hydration watcher runs.
    registry = _LAZY_PANE_REGISTRY.setdefault(terminal_session_name, {})
    registry.update(specs)
    _LAZY_HYDRATION_LIMITS[terminal_session_name] = max(1, max_hydrated)
    existing = _LAZY_HYDRATION_TASKS.get(terminal_session_name)
    if existing is None or existing.done():
        task = asyncio.create_task(_watch_and_hydrate_lazy_panes(terminal_session_name))
        _LAZY_HYDRATION_TASKS[terminal_session_name] = task
        task.add_done_callback(
            lambda t: (
                _LAZY_HYDRATION_TASKS.pop(terminal_session_name, None)
                if _LAZY_HYDRATION_TASKS.get(terminal_session_name) is t
                else None
            )
        )


async def _watch_and_hydrate_lazy_panes(terminal_session_name: str) -> None:
    """Hydrate focused dormant saved member panes on demand and evict oldest LRU panes back to stubs."""
    from forersi.utils.terminal import query_outer_pane_views

    hydrated_lru: OrderedDict[str, None] = OrderedDict()

    async def _sync_focused() -> None:
        registry = _LAZY_PANE_REGISTRY.get(terminal_session_name)
        if not registry:
            return
        max_hydrated = _LAZY_HYDRATION_LIMITS.get(terminal_session_name, MAX_HYDRATED_MEMBER_PANES)
        viewed_ids, panes_by_key = await query_outer_pane_views(terminal_session_name)
        viewed_keys = {
            pane_key
            for pane_key, view in panes_by_key.items()
            if view.pane_id in viewed_ids and view.dormant and pane_key in registry
        }
        # Drop any pane from LRU that was promoted into a live PTY, removed, or evicted by the server LRU.
        for tracked_key in list(hydrated_lru):
            pane_info = panes_by_key.get(tracked_key)
            if (
                pane_info is None
                or not pane_info.dormant
                or not pane_info.dormant_text_loaded
                or tracked_key not in registry
            ):
                hydrated_lru.pop(tracked_key, None)

        for pane_key in viewed_keys:
            if pane_key in hydrated_lru:
                hydrated_lru.move_to_end(pane_key)
                continue
            spec = registry.get(pane_key)
            if spec is None:
                continue
            tokens = dict(spec.tokens)
            rendered = await asyncio.to_thread(
                format_dormant_member_transcript,
                spec.session_directory,
                spec.workgroup_name,
                spec.agent_name,
                model_label=spec.model_label,
                tool_calls=spec.tool_calls,
            )
            # Re-verify pane is still dormant before updating so a concurrently resumed PTY wins.
            _, fresh_panes = await query_outer_pane_views(terminal_session_name)
            fresh_info = fresh_panes.get(pane_key)
            if fresh_info is not None and not fresh_info.dormant:
                continue
            await ensure_terminal_pane(
                terminal_session_name,
                key=pane_key,
                working_directory=spec.session_directory,
                workspace_id=spec.workspace_id,
                label=spec.pane_label,
                tokens=tokens,
                dormant=True,
                dormant_text=rendered,
            )
            hydrated_lru[pane_key] = None
            hydrated_lru.move_to_end(pane_key)

        while len(hydrated_lru) > max_hydrated:
            evict_key = next((k for k in hydrated_lru if k not in viewed_keys), None)
            if evict_key is None:
                break
            hydrated_lru.pop(evict_key, None)
            spec = registry.get(evict_key)
            if spec is None:
                continue
            pane_info = panes_by_key.get(evict_key)
            if pane_info is not None and not pane_info.dormant:
                continue
            stub = format_dormant_member_header(
                spec.workgroup_name,
                spec.agent_name,
                model_label=spec.model_label,
                tool_calls=spec.tool_calls,
                live_headless=False,
                placeholder=True,
            )
            with suppress(OSError, subprocess.CalledProcessError):
                await ensure_terminal_pane(
                    terminal_session_name,
                    key=evict_key,
                    working_directory=spec.session_directory,
                    workspace_id=spec.workspace_id,
                    label=spec.pane_label,
                    tokens=spec.tokens,
                    dormant=True,
                    dormant_text=stub,
                )

    try:
        await _sync_focused()
        if can_subscribe_terminal_events(terminal_session_name):
            async for envelope in subscribe_terminal_events(
                terminal_session_name, PANE_FOCUS_SUBSCRIPTIONS
            ):
                if envelope.get("event") in PANE_FOCUS_EVENTS:
                    await _sync_focused()
        else:
            prior_viewed: frozenset[str] | None = None
            while True:
                await asyncio.sleep(0.5)
                viewed_now, _ = await query_outer_pane_views(terminal_session_name)
                frozen = frozenset(viewed_now)
                if frozen != prior_viewed:
                    prior_viewed = frozen
                    await _sync_focused()
    except (asyncio.CancelledError, OSError, subprocess.CalledProcessError):
        return


def clip_fold_tool_output(raw_output: str) -> str:
    """Bound per-tool raw stdout kept in memory to fold-detail display limits."""
    if len(raw_output) <= _MAX_TOOL_OUTPUT_RETAIN_CHARS:
        return raw_output
    clipped = raw_output[:_MAX_TOOL_OUTPUT_RETAIN_CHARS]
    lines = clipped.splitlines()
    if len(lines) > _MAX_TOOL_OUTPUT_RETAIN_LINES:
        return "\n".join(lines[:_MAX_TOOL_OUTPUT_RETAIN_LINES]) + "\n…"
    return clipped + "\n…"


def format_cached_transcript_segment(
    path: Path,
    *,
    fold_id_start: int,
    is_zh: bool,
    extra_key: object,
    render_fn: Callable[[Path], str],
) -> str:
    """Render `path` once per `(mtime_ns, size)` across all backends under a shared 96 MB LRU."""
    global _SEGMENT_CACHE_BYTES

    try:
        resolved = path.resolve()
        st = resolved.stat()
    except OSError:
        return ""
    key = (resolved, st.st_mtime_ns, st.st_size, fold_id_start, is_zh, extra_key)
    with _SEGMENT_CACHE_LOCK:
        if (cached := _SEGMENT_CACHE.get(key)) is not None:
            _SEGMENT_CACHE.move_to_end(key)
            return cached[1]

    rendered = render_fn(resolved)
    byte_cost = len(rendered.encode("utf-8", errors="replace"))
    if byte_cost <= _MAX_SEGMENT_CACHE_BYTES // 2:
        with _SEGMENT_CACHE_LOCK:
            if (prev := _SEGMENT_CACHE.pop(key, None)) is not None:
                _SEGMENT_CACHE_BYTES = max(0, _SEGMENT_CACHE_BYTES - prev[0])
            _SEGMENT_CACHE[key] = (byte_cost, rendered)
            _SEGMENT_CACHE_BYTES += byte_cost
            while _SEGMENT_CACHE and _SEGMENT_CACHE_BYTES > _MAX_SEGMENT_CACHE_BYTES:
                _, (evicted, _) = _SEGMENT_CACHE.popitem(last=False)
                _SEGMENT_CACHE_BYTES = max(0, _SEGMENT_CACHE_BYTES - evicted)
    return rendered


def member_transcript_signature(
    session_directory: Path,
    workgroup_name: str,
    agent_name: str,
    *,
    is_zh: bool | None = None,
) -> tuple[object, ...]:
    """Compute a fast stat-only signature covering all saved transcript files and sender attribution."""
    resolved_zh = read_ui_language(ui_language_path()) == "zh" if is_zh is None else is_zh
    transcript_files = list_saved_member_transcript_files(
        session_directory, workgroup_name, agent_name
    )
    attribution = load_turn_attribution_index(session_directory, workgroup_name, agent_name)
    file_sigs = tuple(
        (
            str(path),
            stat_sig(path),
            stat_sig(path.with_name("transcript_full.jsonl"))
            if path.name == "transcript.jsonl" and ".system_generated" in path.parts
            else None,
        )
        for path in transcript_files
    )
    return (resolved_zh, attribution.cache_signature(), file_sigs)


def _format_member_steps_label(tool_calls: int, *, is_zh: bool) -> str:
    """Format non-zero tool-call steps with clear localized units (`63 步` / `63 steps`)."""
    steps = max(0, int(tool_calls))
    if steps <= 0:
        return ""
    if is_zh:
        return f"{steps} 步"
    return "1 step" if steps == 1 else f"{steps} steps"


def format_dormant_member_header(
    workgroup_name: str,
    agent_name: str,
    *,
    model_label: str = "",
    tool_calls: int = 0,
    live_headless: bool = False,
    placeholder: bool = False,
) -> str:
    """Build a `<0.1ms` ANSI header (plus optional unviewed placeholder notice) without reading JSONLs."""
    is_zh = read_ui_language(ui_language_path()) == "zh"
    clean_model = normalize_transcript_model_label(model_label)
    steps_label = _format_member_steps_label(tool_calls, is_zh=is_zh)
    meta_parts = [part for part in (clean_model, steps_label) if part]
    badge = f"  \x1b[2m{' · '.join(meta_parts)}\x1b[0m" if meta_parts else ""
    header = f"\x1b[1;36m{workgroup_name}/{agent_name}\x1b[0m{badge}"
    if not placeholder:
        return header
    if live_headless:
        notice = "● 后台执行中" if is_zh else "● Running in background"
        return f"{header}\n\n\x1b[36m{notice}\x1b[0m\n"
    ready = "点击加载完整对话记录" if is_zh else "Select pane to view transcript"
    return f"{header}\n\n\x1b[2m({ready})\x1b[0m\n"


async def sync_dormant_member_pane(
    terminal_session_name: str,
    *,
    pane_key: str,
    working_directory: Path,
    workspace_id: str,
    label: str,
    tokens: Mapping[str, str],
    session_directory: Path,
    workgroup_name: str,
    agent_name: str,
    model_label: str,
    live_headless: bool,
    hydrate_full: bool,
    tool_calls: int | None = None,
    existing_pane_id: str | None = None,
    existing_terminal_id: str | None = None,
    existing_dormant_ready: bool = False,
    keep_existing_text: bool = False,
) -> PaneLocation:
    """Sync a dormant sidebar pane via metadata-only update, `<0.1ms` placeholder, or full transcript."""
    if not hydrate_full and existing_dormant_ready and existing_pane_id and existing_terminal_id:
        await report_terminal_metadata(terminal_session_name, "pane", existing_pane_id, tokens)
        return {
            "pane_id": existing_pane_id,
            "terminal_id": existing_terminal_id,
            "workspace_id": workspace_id,
            "created": False,
        }
    if hydrate_full:
        dormant_text: str | None = await asyncio.to_thread(
            format_dormant_member_transcript,
            session_directory,
            workgroup_name,
            agent_name,
            model_label=model_label,
            tool_calls=tool_calls,
            live_headless=live_headless,
        )
    elif keep_existing_text:
        dormant_text = None
    else:
        dormant_text = format_dormant_member_header(
            workgroup_name,
            agent_name,
            model_label=model_label,
            tool_calls=max(0, int(tool_calls or 0)),
            live_headless=live_headless,
            placeholder=True,
        )
    return await ensure_terminal_pane(
        terminal_session_name,
        key=pane_key,
        working_directory=working_directory,
        workspace_id=workspace_id,
        label=label,
        tokens=tokens,
        dormant=True,
        dormant_text=dormant_text,
    )


def format_dormant_member_transcript(
    session_directory: Path,
    workgroup_name: str,
    agent_name: str,
    *,
    model_label: str = "",
    tool_calls: int | None = None,
    live_headless: bool = False,
) -> str:
    """Build the ANSI-styled header, full Turn-1-onward transcript body, and optional live footer."""
    is_zh = read_ui_language(ui_language_path()) == "zh"
    counted_steps = count_member_tool_calls(session_directory, workgroup_name, agent_name)
    resolved_steps = max(max(0, int(tool_calls or 0)), counted_steps)
    header = format_dormant_member_header(
        workgroup_name,
        agent_name,
        model_label=model_label,
        tool_calls=resolved_steps,
    )
    body = render_saved_member_transcript(session_directory, workgroup_name, agent_name).strip()
    if live_headless:
        live_notice = (
            "\x1b[36m● 后台执行中\x1b[0m" if is_zh else "\x1b[36m● Running in background\x1b[0m"
        )
        if body:
            assembled = f"{header}\n\n{body}\n\n{live_notice}\n"
        else:
            starting = "正在启动本轮推理…" if is_zh else "Starting turn…"
            assembled = f"{header}\n\n\x1b[2m({starting})\x1b[0m\n\n{live_notice}\n"
    elif body:
        assembled = f"{header}\n\n{body}\n"
    else:
        empty_label = "暂无历史记录" if is_zh else "No saved transcript"
        assembled = f"{header}\n\n\x1b[2m({empty_label})\x1b[0m\n"
    return clamp_dormant_text_to_json_budget(
        assembled,
        DORMANT_JSON_WIRE_BYTE_CAP,
        is_zh=is_zh,
        preserve_header=True,
    )


def render_saved_member_transcript(
    session_directory: Path,
    workgroup_name: str,
    agent_name: str,
) -> str:
    """Format the complete saved conversation history from Turn 1 onward chronologically."""
    transcript_files = list_saved_member_transcript_files(
        session_directory, workgroup_name, agent_name
    )
    if not transcript_files:
        return ""

    is_zh = read_ui_language(ui_language_path()) == "zh"
    attribution = load_turn_attribution_index(session_directory, workgroup_name, agent_name)
    attr_sig = attribution.cache_signature()
    agy_root = (
        session_directory
        / WorkflowConfig.RUNTIME_DIR_NAME
        / WorkflowConfig.HARNESSES_DIR_NAME
        / "agy"
    )
    agy_dir = agy_root if agy_root.is_dir() else None
    member_stem = encode_member_stem(workgroup_name, agent_name)

    segments: list[str] = []
    for file_idx, path in enumerate(transcript_files):
        fold_base = file_idx * _FOLD_ID_FILE_STRIDE + 1
        if path.name == "transcript.jsonl" and ".system_generated" in path.parts:
            from forersi.agent_runtimes.antigravity.telemetry.transcript_view import (
                format_native_transcript,
            )

            sys_idx = path.parts.index(".system_generated")
            if sys_idx >= 1 and (
                text := format_native_transcript(
                    path.parts[sys_idx - 1],
                    agy_dir=agy_dir,
                    member_stem=member_stem,
                    fold_id_start=fold_base,
                    attribution=attribution,
                    is_zh=is_zh,
                )
            ):
                segments.append(text)
            continue

        if text := format_cached_transcript_segment(
            path,
            fold_id_start=fold_base,
            is_zh=is_zh,
            extra_key=attr_sig,
            render_fn=lambda resolved, fb=fold_base: format_jsonl_messages(
                resolved,
                fold_id_start=fb,
                attribution=attribution,
                is_zh=is_zh,
            ),
        ):
            segments.append(text)
    return "\n\n".join(segments)


def workgroup_order(workgroup_name: str) -> str:
    """Return a zero-free numeric sort token ordering `global`, `watchdogs`, `explorers`, `checkers`, and `experimenters`."""
    return str(workgroup_rank(workgroup_name))


def _safe_mtime(path: Path) -> float:
    """Return `path.stat().st_mtime`, or `0.0` when `path` is concurrently rotated or locked."""
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def discover_saved_members(session_directory: Path) -> set[tuple[str, str]]:
    """Return all `(workgroup_name, agent_name)` pairs that own saved harness conversations."""
    harnesses_root = (
        session_directory / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.HARNESSES_DIR_NAME
    )
    try:
        if not harnesses_root.is_dir():
            return set()
        subdirs = list(harnesses_root.iterdir())
    except OSError:
        return set()
    candidates: set[tuple[str, str]] = set()
    for subdir in subdirs:
        with suppress(OSError):
            if not subdir.is_dir():
                continue
        scan_dirs = [subdir, subdir / "conversations", subdir / "projects" / "agents"]
        for scan_dir in scan_dirs:
            with suppress(OSError):
                if not scan_dir.is_dir():
                    continue
                for entry in scan_dir.iterdir():
                    parsed = decode_member_entry(entry.name)
                    if parsed is not None:
                        candidates.add((parsed[0], parsed[1]))
    with suppress(OSError):
        has_codex_dir = (harnesses_root / "codex").is_dir()
    if has_codex_dir:
        # Break import cycle with agent_runtimes.codex.usage.
        from forersi.agent_runtimes.codex.usage import discover_codex_history_members

        for hist_member in discover_codex_history_members(session_directory):
            parsed = decode_member_entry(hist_member)
            if parsed is not None:
                candidates.add((parsed[0], parsed[1]))
    return {
        pair
        for pair in candidates
        if find_saved_member_harnesses(session_directory, pair[0], pair[1])
        or list_saved_member_transcript_files(session_directory, pair[0], pair[1])
    }


def collect_seat_lineage_transcripts(
    session_directory: Path,
    workgroup_name: str,
    agent_name: str,
    *,
    predecessor_member: str | None = None,
) -> tuple[tuple[str, tuple[Path, ...]], ...]:
    """Return chronological `((generation_label, transcript_files), ...)` across `-1 -> -2 -> ... -> -k`.

    Covers both generational successor seats (`watchdog-1`, `watchdog-1-2`, ..., `watchdog-1-14`)
    and in-place reset seats (`global/coordinator` archiving multiple historical conversations),
    dropping a brand-new successor's empty unstarted transcript file so the final entry is always
    the immediate predecessor generation.
    """
    seat_base, _, current_gen = resolve_logical_seat_identity(workgroup_name, agent_name)
    candidates: set[tuple[str, str]] = set(discover_saved_members(session_directory))
    candidates.add((workgroup_name, agent_name))
    for retired_key in read_checkpoint_retired_records(session_directory):
        if "/" in retired_key:
            ret_wg, _, ret_agent = retired_key.partition("/")
            if ret_wg and ret_agent:
                candidates.add((ret_wg, ret_agent))
    if predecessor_member and "/" in predecessor_member.strip("/"):
        pred_wg, _, pred_agent = predecessor_member.strip().strip("/").partition("/")
        if pred_wg and pred_agent:
            candidates.add((pred_wg, pred_agent))

    matched_generations: list[tuple[int, float, str, tuple[Path, ...]]] = []
    for cand_wg, cand_agent in candidates:
        if cand_wg != workgroup_name:
            continue
        cand_base, _, cand_gen = resolve_logical_seat_identity(cand_wg, cand_agent)
        if cand_base != seat_base:
            continue
        files = tuple(list_saved_member_transcript_files(session_directory, cand_wg, cand_agent))
        if not files:
            continue
        if cand_agent == agent_name and len(files) > 1:
            trimmed_files = list(files)
            while len(trimmed_files) > 1:
                tail_records = parse_transcript_turn_records(trimmed_files[-1])
                tail_has_settled = any(
                    rec.assistant_visible_text
                    or rec.structured_submissions
                    or (rec.user_text and not rec.is_automated_bootstrap)
                    for rec in tail_records
                )
                if tail_has_settled:
                    break
                trimmed_files.pop()
            files = tuple(trimmed_files)
        if cand_agent == agent_name and cand_gen == current_gen and current_gen > 1:
            has_settled = any(
                rec.assistant_visible_text or rec.structured_submissions
                for f in files
                for rec in parse_transcript_turn_records(f)
            )
            if not has_settled:
                continue
        latest_mtime = max((_safe_mtime(f) for f in files), default=0.0)
        matched_generations.append((cand_gen, latest_mtime, cand_agent, files))

    matched_generations.sort(key=lambda row: (row[0], row[1], row[2]))
    if not matched_generations:
        return ()

    if len(matched_generations) == 1 and matched_generations[0][2] == agent_name:
        sole_files = list(matched_generations[0][3])
        if len(sole_files) > 1:
            tail_records = parse_transcript_turn_records(sole_files[-1])
            tail_has_settled = any(
                rec.assistant_visible_text
                or rec.structured_submissions
                or (rec.user_text and not rec.is_automated_bootstrap)
                for rec in tail_records
            )
            if not tail_has_settled:
                sole_files.pop()
        if len(sole_files) > 1:
            return tuple(
                (f"{workgroup_name}/{agent_name}#shift-{idx}", (path,))
                for idx, path in enumerate(sole_files, start=1)
            )
        return ((f"{workgroup_name}/{agent_name}", tuple(sole_files)),)

    return tuple(
        (f"{workgroup_name}/{cand_agent}", files) for _, _, cand_agent, files in matched_generations
    )


def list_saved_member_transcript_files(
    session_directory: Path,
    workgroup_name: str,
    agent_name: str,
) -> list[Path]:
    """Return chronological saved conversation JSONL files for `(workgroup_name, agent_name)` across all harnesses."""
    harnesses = list(find_saved_member_harnesses(session_directory, workgroup_name, agent_name))
    harnesses_root = (
        session_directory / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.HARNESSES_DIR_NAME
    )
    with suppress(OSError):
        if harnesses_root.is_dir():
            for harness_key, storage_dir in HARNESS_STORAGE_DIRS.items():
                if harness_key not in harnesses and (harnesses_root / storage_dir).is_dir():
                    harnesses.append(harness_key)

    discovered: list[Path] = []
    index_by_key: dict[str, int] = {}
    active_keys: set[str] = set()

    def add_path(candidate: Path, *, is_active: bool = False) -> None:
        try:
            if not candidate.is_file():
                return
            resolved = candidate.resolve()
            cand_size = resolved.stat().st_size
        except OSError:
            return
        dedup_key = _transcript_dedup_key(resolved)
        if is_active:
            active_keys.add(dedup_key)
        existing_idx = index_by_key.get(dedup_key)
        if existing_idx is None:
            index_by_key[dedup_key] = len(discovered)
            discovered.append(resolved)
            return
        existing_path = discovered[existing_idx]
        if existing_path == resolved:
            return
        with suppress(OSError):
            if cand_size > existing_path.stat().st_size:
                discovered[existing_idx] = resolved

    for raw in read_checkpoint_retired_records(session_directory).get(
        f"{workgroup_name}/{agent_name}", ()
    ):
        add_path(Path(rebase_session_internal_path(raw, session_directory)))

    for harness in harnesses:
        runtime_cls = get_agent_runtime_class(harness)
        if runtime_cls.harness_name == "agy":
            # Break import cycle with agent_runtimes.antigravity.telemetry.usage.
            from forersi.agent_runtimes.antigravity.telemetry.record_file import (
                agy_member_conversations_dir,
            )
            from forersi.agent_runtimes.antigravity.telemetry.usage import find_agy_transcript

            id_path = runtime_cls.member_file_path(
                session_directory, workgroup_name, agent_name, ".id"
            )
            root_conversation_ids: list[str] = []
            history_path = runtime_cls.member_file_path(
                session_directory, workgroup_name, agent_name, ".history-ids"
            )
            with suppress(OSError):
                if history_path.is_file():
                    for line in history_path.read_text(
                        encoding="utf-8", errors="replace"
                    ).splitlines():
                        conversation_id = line.strip()
                        if conversation_id and conversation_id not in root_conversation_ids:
                            root_conversation_ids.append(conversation_id)
            with suppress(OSError):
                if id_path.parent.is_dir():
                    scope_files = sorted(
                        id_path.parent.glob(f"{id_path.stem}.scope-*.id"),
                        key=_safe_mtime,
                    )
                    for meta in scope_files:
                        with suppress(OSError):
                            conversation_id = meta.read_text(
                                encoding="utf-8", errors="replace"
                            ).strip()
                            if conversation_id and conversation_id not in root_conversation_ids:
                                root_conversation_ids.append(conversation_id)
            conversations_directory = agy_member_conversations_dir(id_path)
            with suppress(OSError):
                if conversations_directory.is_dir():
                    owned_dirs: list[Path] = []
                    for entry in conversations_directory.iterdir():
                        with suppress(OSError):
                            if entry.is_dir():
                                owned_dirs.append(entry)
                    owned_dirs.sort(key=_safe_mtime)
                    for owned_dir in owned_dirs:
                        if owned_dir.name not in root_conversation_ids:
                            root_conversation_ids.append(owned_dir.name)
            active_id = ""
            with suppress(OSError):
                if id_path.is_file():
                    active_id = id_path.read_text(encoding="utf-8", errors="replace").strip()
                    if active_id:
                        if active_id in root_conversation_ids:
                            root_conversation_ids.remove(active_id)
                        root_conversation_ids.append(active_id)
            for conversation_id in root_conversation_ids:
                with suppress(OSError):
                    if transcript_path := find_agy_transcript(
                        conversation_id, agy_dir=id_path.parent, member_stem=id_path.stem
                    ):
                        add_path(transcript_path, is_active=(conversation_id == active_id))
        elif runtime_cls.harness_name == "pi":
            member_dir = runtime_cls.member_file_path(session_directory, workgroup_name, agent_name)
            with suppress(OSError):
                if member_dir.is_dir():
                    archived = sorted(
                        [*member_dir.glob("scope-*.jsonl"), *member_dir.glob("archive-*.jsonl")],
                        key=_safe_mtime,
                    )
                    for path in archived:
                        add_path(path)
                    add_path(member_dir / "session.jsonl", is_active=True)
                    for path in sorted(member_dir.glob("*.jsonl"), key=_safe_mtime):
                        add_path(path)
        elif runtime_cls.harness_name == "claude":
            from forersi.agent_runtimes.account_profiles import (
                default_harness_config_dir,
                isolated_profiles_directory,
                resolve_profile_config_dir,
            )
            from forersi.sessions.location import owns_native_harness_storage

            session_file = runtime_cls.member_file_path(
                session_directory, workgroup_name, agent_name, ".session"
            )
            claude_dir = session_file.parent
            project_directory = claude_dir / "projects" / "agents" / session_file.stem
            owns_native = owns_native_harness_storage(session_directory)
            resolved_session_dir = session_directory.resolve()
            fallback_profiles: list[Path] = []
            if owns_native:
                for base_prof in (
                    resolve_profile_config_dir("claude"),
                    default_harness_config_dir("claude"),
                ):
                    if base_prof not in fallback_profiles:
                        fallback_profiles.append(base_prof)
                iso_root = isolated_profiles_directory("claude")
                with suppress(OSError):
                    if iso_root.is_dir():
                        for prof_entry in sorted(iso_root.iterdir()):
                            if prof_entry.is_dir() and prof_entry not in fallback_profiles:
                                fallback_profiles.append(prof_entry)

            claude_by_name: OrderedDict[str, Path] = OrderedDict()
            claude_candidates: list[Path] = []
            history_file = runtime_cls.member_file_path(
                session_directory, workgroup_name, agent_name, ".history-sessions"
            )
            with suppress(OSError):
                if history_file.is_file():
                    for raw_line in history_file.read_text(
                        encoding="utf-8", errors="replace"
                    ).splitlines():
                        with suppress(ValueError):
                            _collect_claude_binding_candidates(
                                json.loads(raw_line),
                                claude_dir=claude_dir,
                                project_directory=project_directory,
                                resolved_session_dir=resolved_session_dir,
                                owns_native=owns_native,
                                fallback_profiles=fallback_profiles,
                                candidates=claude_candidates,
                            )
            with suppress(OSError):
                if claude_dir.is_dir():
                    scope_sessions = sorted(
                        claude_dir.glob(f"{session_file.stem}.scope-*.session"),
                        key=_safe_mtime,
                    )
                    for meta_file in scope_sessions:
                        with suppress(OSError, ValueError):
                            _collect_claude_binding_candidates(
                                json.loads(meta_file.read_text(encoding="utf-8")),
                                claude_dir=claude_dir,
                                project_directory=project_directory,
                                resolved_session_dir=resolved_session_dir,
                                owns_native=owns_native,
                                fallback_profiles=fallback_profiles,
                                candidates=claude_candidates,
                            )
            with suppress(OSError):
                if project_directory.is_dir():
                    claude_candidates.extend(
                        sorted(project_directory.glob("*.jsonl"), key=_safe_mtime)
                    )
            with suppress(OSError, ValueError):
                if session_file.is_file():
                    _collect_claude_binding_candidates(
                        json.loads(session_file.read_text(encoding="utf-8")),
                        claude_dir=claude_dir,
                        project_directory=project_directory,
                        resolved_session_dir=resolved_session_dir,
                        owns_native=owns_native,
                        fallback_profiles=fallback_profiles,
                        candidates=claude_candidates,
                    )
            for candidate in claude_candidates:
                with suppress(OSError):
                    if not candidate.is_file():
                        continue
                    existing = claude_by_name.get(candidate.name)
                    if existing is None or candidate.stat().st_size > existing.stat().st_size:
                        claude_by_name[candidate.name] = candidate
            for claude_root in claude_by_name.values():
                add_path(claude_root)
        elif runtime_cls.harness_name == "codex":
            # Break import cycle with agent_runtimes.codex.
            from forersi.agent_runtimes.codex.threads import (
                find_mirrored_codex_rollouts,
                member_record_files,
            )

            id_path = runtime_cls.member_file_path(
                session_directory, workgroup_name, agent_name, ".id"
            )
            native_rollouts: list[Path] = []
            with suppress(OSError, sqlite3.Error):
                native_rollouts = [
                    r
                    for r in member_record_files(session_directory, id_path)
                    if r.suffix == ".jsonl"
                ]
            mirrored_rollouts: list[Path] = []
            with suppress(OSError):
                mirrored_rollouts = find_mirrored_codex_rollouts(
                    id_path.parent / "sessions",
                    collect_mirrored_codex_thread_ids(id_path),
                )
            for rollout in merge_codex_rollout_files(native_rollouts, mirrored_rollouts):
                add_path(rollout)

    # Return trajectories in strict chronological order (oldest -> newest) so `[-1]` is always latest.
    discovered.sort(
        key=lambda path: (
            _safe_mtime(path),
            1 if _transcript_dedup_key(path) in active_keys else 0,
            path.name,
        )
    )
    return discovered


def _collect_claude_binding_candidates(
    payload: object,
    *,
    claude_dir: Path,
    project_directory: Path,
    resolved_session_dir: Path,
    owns_native: bool,
    fallback_profiles: Sequence[Path],
    candidates: list[Path],
) -> None:
    """Resolve workflow-owned and unbound Turn-1 `<native_profile>/projects/*/<id>.jsonl` transcripts."""
    if not isinstance(payload, dict):
        return
    from forersi.agent_runtimes.claude_code.record_file import is_bound_claude_transcript
    from forersi.sessions.location import is_foreign_os_path

    raw_id = payload.get("id")
    conversation_id = raw_id.strip() if isinstance(raw_id, str) else ""
    safe_id = (
        conversation_id
        if conversation_id and "/" not in conversation_id and "\\" not in conversation_id
        else ""
    )
    owned_transcript = project_directory / f"{safe_id}.jsonl" if safe_id else None
    bound_link_present = False
    raw_previous = payload.get("previous_transcript_links")
    all_links = [
        payload.get("transcript_link"),
        *(raw_previous if isinstance(raw_previous, list) else ()),
    ]
    if owns_native:
        for idx, raw_link in enumerate(all_links):
            if not (isinstance(raw_link, str) and raw_link.strip()):
                continue
            clean_link = raw_link.strip()
            if is_foreign_os_path(clean_link):
                continue
            link_path = Path(clean_link).expanduser()
            if not can_use_claude_transcript_link(link_path, claude_dir=claude_dir):
                continue
            candidates.append(link_path)
            if idx == 0:
                with suppress(OSError):
                    bound_link_present = link_path.is_file()

    if not safe_id:
        return
    agents_root = claude_dir / "projects" / "agents"
    with suppress(OSError):
        if owned_transcript is not None and owned_transcript.is_file():
            candidates.append(owned_transcript)
        else:
            if agents_root.is_dir():
                candidates.extend(
                    match
                    for match in sorted(agents_root.glob(f"*/{safe_id}.jsonl"))
                    if match.is_file()
                )
            local_projects = claude_dir / "projects"
            if local_projects.is_dir():
                candidates.extend(
                    match
                    for match in sorted(local_projects.glob(f"*/{safe_id}.jsonl"))
                    if match.is_file()
                )

    if owns_native and not bound_link_present:
        raw_profile = str(payload.get("native_profile") or "").strip()
        profile_dirs: list[Path] = []
        if raw_profile and not is_foreign_os_path(raw_profile):
            profile_dirs.append(Path(raw_profile).expanduser())
        for fb_prof in fallback_profiles:
            if fb_prof not in profile_dirs:
                profile_dirs.append(fb_prof)
        for prof_dir in profile_dirs:
            projects_root = prof_dir / "projects"
            with suppress(OSError):
                if not projects_root.is_dir():
                    continue
                for native_cand in sorted(projects_root.glob(f"*/{safe_id}.jsonl")):
                    if not can_use_claude_transcript_link(native_cand, claude_dir=claude_dir):
                        continue
                    if native_cand.is_symlink():
                        if not native_cand.resolve().is_relative_to(resolved_session_dir):
                            continue
                    elif native_cand.is_file():
                        if (
                            owned_transcript is not None
                            and not is_bound_claude_transcript(native_cand, owned_transcript)
                            and native_cand.stat().st_nlink > 1
                        ):
                            continue
                    else:
                        continue
                    candidates.append(native_cand)


def collect_mirrored_codex_thread_ids(id_path: Path, *, strict: bool = False) -> list[str]:
    """Return chronological Codex `thread_id`s from `.history-ids`, `.scope-*.id`, and `.id`."""
    canonical_stem = id_path.name.split(".", 1)[0]
    parent_dir = id_path.parent
    thread_ids: list[str] = []
    if strict:
        raw_main_history, _ = read_binding_text_strict(parent_dir / f"{canonical_stem}.history-ids")
        if raw_main_history:
            for raw_line in raw_main_history.splitlines():
                if (clean_id := raw_line.strip()) and clean_id not in thread_ids:
                    thread_ids.append(clean_id)
        for scoped_history in sorted(parent_dir.glob(f"{canonical_stem}.scope-*.history-ids")):
            raw_scoped_history, _ = read_binding_text_strict(scoped_history)
            if raw_scoped_history is None:
                raise FileNotFoundError(scoped_history)
            for raw_line in raw_scoped_history.splitlines():
                if (clean_id := raw_line.strip()) and clean_id not in thread_ids:
                    thread_ids.append(clean_id)
        for scoped_id_file in sorted(parent_dir.glob(f"{canonical_stem}.scope-*.id")):
            raw_scoped_id, _ = read_binding_text_strict(scoped_id_file)
            if raw_scoped_id is None:
                raise FileNotFoundError(scoped_id_file)
            if clean_id := raw_scoped_id.strip():
                if clean_id in thread_ids:
                    thread_ids.remove(clean_id)
                thread_ids.append(clean_id)
        raw_active_id, _ = read_binding_text_strict(parent_dir / f"{canonical_stem}.id")
        if raw_active_id and (clean_id := raw_active_id.strip()):
            if clean_id in thread_ids:
                thread_ids.remove(clean_id)
            thread_ids.append(clean_id)
        return thread_ids

    history_files: tuple[Path, ...] = ()
    with suppress(OSError):
        history_files = (
            parent_dir / f"{canonical_stem}.history-ids",
            *sorted(parent_dir.glob(f"{canonical_stem}.scope-*.history-ids")),
        )
    for history_file in history_files:
        with suppress(OSError):
            if history_file.is_file():
                for raw_line in history_file.read_text(
                    encoding="utf-8", errors="replace"
                ).splitlines():
                    clean_id = raw_line.strip()
                    if clean_id and clean_id not in thread_ids:
                        thread_ids.append(clean_id)
    candidate_files: tuple[Path, ...] = ()
    with suppress(OSError):
        candidate_files = (
            *sorted(parent_dir.glob(f"{canonical_stem}.scope-*.id")),
            parent_dir / f"{canonical_stem}.id",
        )
    for candidate_file in candidate_files:
        with suppress(OSError):
            if candidate_file.is_file():
                clean_id = candidate_file.read_text(encoding="utf-8", errors="replace").strip()
                if clean_id:
                    if clean_id in thread_ids:
                        thread_ids.remove(clean_id)
                    thread_ids.append(clean_id)
    return thread_ids


def infer_member_role_name(
    workgroup_name: str,
    agent_name: str,
    role_lookup: Mapping[str, str] | None = None,
) -> str:
    """Map `(workgroup_name, agent_name)` to its canonical workflow role name."""
    extra = role_lookup or {}
    known = {**BUILTIN_ROLE_NAMES, **{k.lower(): v for k, v in extra.items()}}
    stem = AGENT_NUMBER_SUFFIX_RE.sub("", agent_name.strip()).lower()
    if stem in known:
        return known[stem]
    group_stem = "coordinator" if workgroup_name == "global" else workgroup_name.rstrip("s").lower()
    if group_stem in known:
        return known[group_stem]
    return infer_role_name(agent_name, extra)


def normalize_model_and_effort(
    raw_model: str | None,
    raw_effort: str | None = None,
) -> tuple[str, str]:
    """Return `(canonical_model, effort)` without duplicate embedded effort suffixes."""
    effort = (raw_effort or "").strip().lower()
    text = (raw_model or "").strip()
    if not text:
        return ("", effort)
    if not effort:
        if " · " in text:
            head, _, tail = text.rpartition(" · ")
            if tail.strip().lower() in EFFORT_TOKEN_SET:
                text, effort = head.strip(), tail.strip().lower()
        else:
            head, sep, tail = text.rpartition(" ")
            if sep and tail.strip().lower() in EFFORT_TOKEN_SET:
                text, effort = head.strip(), tail.strip().lower()
    if match := EMBEDDED_EFFORT_PAREN_RE.search(text):
        if not effort:
            effort = match.group(1).lower()
        text = EMBEDDED_EFFORT_PAREN_RE.sub("", text).strip()
    from forersi.agent_runtimes.antigravity.customizations import canonicalize_agy_model_slug

    canonical_agy, embedded_agy_effort = canonicalize_agy_model_slug(text, include_cached=False)
    if canonical_agy is not None:
        text = canonical_agy
        if not effort and embedded_agy_effort:
            effort = embedded_agy_effort
    elif suffix_match := EMBEDDED_EFFORT_SUFFIX_RE.match(text):
        if not effort:
            effort = suffix_match.group(2).lower()
        text = suffix_match.group(1).lower()
    return (text, effort)


def normalize_transcript_model_label(
    raw_model: str | None,
    raw_effort: str | None = None,
) -> str:
    """Format a clean `model effort` header tag without duplicated effort suffixes."""
    model, effort = normalize_model_and_effort(raw_model, raw_effort)
    if not model:
        return effort
    return f"{model} {effort}" if effort else model


def encode_dormant_fold_marker(fold_id: int, detail_lines: Sequence[str]) -> str:
    """Encode an OSC-777 foldable detail block ignored by legacy terminals and expandable in ForeRSI."""
    cleaned: list[str] = []
    total_chars = 0
    truncated = False
    for raw in detail_lines:
        for sub in raw.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
            safe = sub.replace("\x1b]", "").replace("\x07", "")
            if (
                len(cleaned) >= MAX_FOLD_DETAIL_LINES
                or total_chars + len(safe) > MAX_FOLD_DETAIL_CHARS
            ):
                truncated = True
                break
            cleaned.append(f"    \x1b[2m│\x1b[0m {safe}")
            total_chars += len(safe) + 1
        if truncated:
            break
    if not cleaned:
        return ""
    if truncated:
        cleaned.append("    \x1b[2m│ …\x1b[0m")
    payload = "\n".join(cleaned).encode("utf-8", errors="replace")
    b64 = base64.standard_b64encode(payload).decode("ascii")
    return f"{DORMANT_FOLD_OSC_PREFIX}{fold_id};{b64}\x07"


def clean_transcript_links(text: str) -> str:
    """Replace `[label](file://...)` or `[label](https://...)` links with clean cyan labels."""

    def replace_link(match: re.Match[str]) -> str:
        label = match.group(1).strip()
        target = match.group(2).strip()
        if label.startswith(("file://", "http://", "https://")) or "%E" in label.upper():
            decoded = unquote(label)
            tail = decoded.rstrip("/").rsplit("/", 1)[-1]
            if tail:
                label = tail
        elif not label and target:
            label = unquote(target.rstrip("/").rsplit("/", 1)[-1])
        return f"\x1b[36m{label}\x1b[39m"

    return TRANSCRIPT_MD_LINK_RE.sub(replace_link, text)


def format_transcript_markdown_ansi(raw_prose: str) -> str:
    """Render Markdown headings, lists, bold spans, inline code, math, and fenced code into clean ANSI."""
    stripped = raw_prose.strip()
    if not stripped:
        return ""
    output_lines: list[str] = []
    in_code_fence = False
    for raw_line in stripped.splitlines():
        line = raw_line.rstrip()
        fence_probe = line.lstrip()
        if fence_probe.startswith("```"):
            in_code_fence = not in_code_fence
            continue
        if in_code_fence:
            output_lines.append(f"  \x1b[2m│\x1b[0m \x1b[36m{line}\x1b[0m")
            continue
        if not line.strip():
            if output_lines and output_lines[-1] != "":
                output_lines.append("")
            continue
        rendered = clean_transcript_links(line)
        if "$" in rendered or "\\" in rendered:
            rendered = render_markdown_math(rendered)
        if heading_match := TRANSCRIPT_HEADING_RE.match(rendered):
            title_text = TRANSCRIPT_BOLD_RE.sub(r"\1", heading_match.group(2).strip())
            title_text = TRANSCRIPT_INLINE_CODE_RE.sub(r"\1", title_text)
            if output_lines and output_lines[-1] != "":
                output_lines.append("")
            output_lines.append(f"\x1b[1;36m{title_text}\x1b[0m")
            continue
        if bullet_match := TRANSCRIPT_BULLET_RE.match(rendered):
            indent = "  " if len(bullet_match.group(1)) < 2 else "    "
            rendered = f"{indent}\x1b[2m•\x1b[0m {bullet_match.group(2)}"
        rendered = TRANSCRIPT_INLINE_CODE_RE.sub(
            lambda m: f"\x1b[36m{m.group(1)}\x1b[39m", rendered
        )
        rendered = TRANSCRIPT_BOLD_RE.sub(lambda m: f"\x1b[1m{m.group(1)}\x1b[22m", rendered)
        output_lines.append(rendered)
    return "\n".join(output_lines).strip()


def is_transient_continuation_prompt(raw_text: str) -> bool:
    """Return `True` when `raw_text` is an automatic transient-disconnect retry prompt."""
    cleaned = " ".join(raw_text.strip().split())
    return any(cleaned.startswith(prefix) for prefix in TRANSIENT_CONTINUATION_PREFIXES)


def format_transient_continuation_notice(count: int, *, is_zh: bool) -> str:
    """Render coalesced transient reconnect retries as one compact dim gray status line."""
    if count <= 1:
        text = "⟳ 连接中断后自动续跑" if is_zh else "⟳ Auto-continued after transient disconnect"
    else:
        text = (
            f"⟳ 连接中断后自动续跑（已合并 {count} 次重试）"
            if is_zh
            else f"⟳ Auto-continued after transient disconnect ({count} retries coalesced)"
        )
    return f"\x1b[2m{text}\x1b[0m"


def format_transcript_user_turn(
    raw_text: str,
    *,
    attribution: TurnAttributionIndex | None,
    make_fold: Callable[[list[str]], str],
    is_zh: bool,
) -> str:
    """Render one incoming turn as a minimal single-line foldable speaker prefix."""
    raw_lines = [ln.rstrip() for ln in raw_text.splitlines()]
    if not any(ln.strip() for ln in raw_lines):
        return ""
    raw_speaker = attribution.resolve_speaker(raw_text) if attribution is not None else None
    speaker_label = display_speaker_label(raw_speaker, is_zh=is_zh)
    full_lines = _strip_leading_speaker_prefix(
        raw_lines,
        raw_speaker=raw_speaker,
        speaker_label=speaker_label,
    )
    non_empty = [ln.strip() for ln in full_lines if ln.strip()]
    if not non_empty:
        return ""
    skip_task_header = raw_speaker in (None, "", "workflow", "system", "host")
    head_line = _pick_user_turn_headline(full_lines, skip_task_header=skip_task_header)
    head = head_line[:140]
    colon = "：" if is_zh else ": "
    extra = ""
    if len(non_empty) > 1:
        extra = (
            f" \x1b[2m(+{len(non_empty) - 1} 行)\x1b[0m"
            if is_zh
            else f" \x1b[2m(+{len(non_empty) - 1} lines)\x1b[0m"
        )
    marker = (
        make_fold(full_lines)
        if (len(non_empty) > 1 or len(head_line) > 140 or len(full_lines) > 1)
        else ""
    )
    return f"{marker}\x1b[1;36m{speaker_label}{colon}\x1b[0m\x1b[1m{head}\x1b[0m{extra}"


def _pick_user_turn_headline(lines: Sequence[str], *, skip_task_header: bool) -> str:
    """Select the primary human-readable headline for a collapsed turn summary row."""
    non_empty = [ln.strip() for ln in lines if ln.strip()]
    if not non_empty:
        return ""
    start_idx = 0
    if skip_task_header and non_empty[0].startswith("## Task Requirements ("):
        for idx, raw_line in enumerate(lines):
            stripped = raw_line.strip()
            if idx > 0 and stripped.startswith(
                (
                    "Let's ",
                    "Step ",
                    "Before we jump",
                    "[Coordinator Wakeup",
                    "Read ",
                )
            ):
                start_idx = idx
                break
    for raw_line in lines[start_idx:]:
        stripped = raw_line.strip()
        if not stripped:
            continue
        if stripped.startswith(("Read only the primary files", "Read only the task declaration")):
            continue
        cleaned = stripped.lstrip("# ").strip()
        if cleaned:
            return cleaned
    return non_empty[0].lstrip("# ").strip() or non_empty[0]


def _strip_leading_speaker_prefix(
    lines: Sequence[str],
    *,
    raw_speaker: str | None,
    speaker_label: str,
) -> list[str]:
    """Strip redundant leading `{speaker}:` / `{speaker}：` prefixes matching the attributed speaker."""
    cleaned = [ln.rstrip() for ln in lines]
    first_idx = next((idx for idx, ln in enumerate(cleaned) if ln.strip()), None)
    if first_idx is None:
        return cleaned

    tokens: list[str] = []
    if raw_speaker is not None:
        raw_clean = raw_speaker.strip()
        short_clean = raw_clean.rsplit("/", 1)[-1].strip()
        short_low = short_clean.lower()
        for candidate in (raw_clean, short_clean):
            if candidate and candidate not in tokens:
                tokens.append(candidate)
        if short_low in ("", "workflow", "system", "host"):
            for alias in ("workflow", "工作流"):
                if alias not in tokens:
                    tokens.append(alias)
        elif short_low in ("you", "user", "operator", "human"):
            for alias in ("you", "operator", "user", "你"):
                if alias not in tokens:
                    tokens.append(alias)
    label_clean = speaker_label.strip()
    if label_clean and label_clean not in tokens:
        tokens.append(label_clean)
    if not tokens:
        return cleaned

    ordered_tokens = sorted(tokens, key=len, reverse=True)
    head_line = cleaned[first_idx]
    stripped_any = False
    while True:
        probe = head_line.lstrip()
        probe_low = probe.lower()
        matched_len = 0
        for token in ordered_tokens:
            tok_low = token.lower()
            if probe_low.startswith((f"{tok_low}:", f"{tok_low}：")):
                matched_len = len(token) + 1
                break
        if matched_len == 0:
            break
        head_line = probe[matched_len:].lstrip(" \t")
        stripped_any = True

    if not stripped_any:
        return cleaned
    if head_line.strip():
        cleaned[first_idx] = head_line
        return cleaned
    if any(ln.strip() for ln in cleaned[first_idx + 1 :]):
        remainder = cleaned[first_idx + 1 :]
        while remainder and not remainder[0].strip():
            remainder.pop(0)
        return remainder
    return [ln.rstrip() for ln in lines]


def agent_sort_key(agent_name: str) -> tuple[int, str, int, int]:
    """Order `explorer` before `checker` within a workgroup and sort `(seat, generation)` numerically."""
    role_rank = {
        "coordinator": 0,
        "supervisor": 1,
        "maintainer": 1,
        "watchdog": 1,
        "auditor": 1,
        "explorer": 2,
        "knowledge": 2,
        "checker": 3,
        "experimenter": 4,
    }
    prefix, seat, generation = parse_member_seat_and_generation(agent_name)
    return (role_rank.get(prefix, 9), prefix, seat, generation)


def format_jsonl_messages(
    path: Path,
    *,
    fold_id_start: int = 1,
    attribution: TurnAttributionIndex | None = None,
    is_zh: bool | None = None,
) -> str:
    """Extract readable user prompts, assistant turns, expandable reasoning, and tool calls/outputs from JSONL."""
    resolved_zh = read_ui_language(ui_language_path()) == "zh" if is_zh is None else is_zh
    chunks: list[str] = []
    codex_event_fallback: list[str] = []
    has_codex_response_items = False
    fold_id = max(1, fold_id_start)
    pending_transient_retries = 0
    pending_event_transient_retries = 0

    def next_fold(detail_lines: list[str]) -> str:
        nonlocal fold_id
        marker = encode_dormant_fold_marker(fold_id, detail_lines)
        if marker:
            fold_id += 1
        return marker

    def flush_transient(target_chunks: list[str], *, event_stream: bool = False) -> None:
        nonlocal pending_transient_retries, pending_event_transient_retries
        count = pending_event_transient_retries if event_stream else pending_transient_retries
        if count > 0:
            target_chunks.append(format_transient_continuation_notice(count, is_zh=resolved_zh))
            if event_stream:
                pending_event_transient_retries = 0
            else:
                pending_transient_retries = 0

    def push_user_turn(
        raw_text: str, target_chunks: list[str], *, event_stream: bool = False
    ) -> None:
        nonlocal pending_transient_retries, pending_event_transient_retries
        if is_transient_continuation_prompt(raw_text):
            if event_stream:
                pending_event_transient_retries += 1
            else:
                pending_transient_retries += 1
            return
        flush_transient(target_chunks, event_stream=event_stream)
        rendered_user = format_transcript_user_turn(
            raw_text,
            attribution=attribution,
            make_fold=next_fold,
            is_zh=resolved_zh,
        )
        if rendered_user:
            target_chunks.append(rendered_user)

    try:
        parsed_entries: list[dict[str, object]] = []
        tool_outputs_by_id: dict[str, str] = {}
        with path.open("rb") as handle:
            for raw_bytes in handle:
                stripped_bytes = raw_bytes.strip()
                if not stripped_bytes:
                    continue
                try:
                    entry = json.loads(stripped_bytes.decode("utf-8", errors="replace"))
                except ValueError:
                    continue
                if not isinstance(entry, dict):
                    continue
                rec_type = entry.get("type")
                payload = entry.get("payload")
                if (
                    rec_type == "response_item"
                    and isinstance(payload, dict)
                    and payload.get("type") in ("function_call_output", "custom_tool_call_output")
                ):
                    call_id = str(payload.get("call_id") or "").strip()
                    out = payload.get("output")
                    if call_id and out is not None:
                        raw_out_str = (
                            out if isinstance(out, str) else json.dumps(out, ensure_ascii=False)
                        )
                        tool_outputs_by_id[call_id] = clip_fold_tool_output(raw_out_str)
                    continue
                msg = raw_msg if isinstance(raw_msg := entry.get("message"), dict) else entry
                if (msg.get("role") or rec_type) == "toolResult":
                    tool_call_id = str(
                        msg.get("toolCallId") or msg.get("tool_use_id") or ""
                    ).strip()
                    out_txt = extract_plain_tool_output(msg.get("content"))
                    if tool_call_id and out_txt:
                        tool_outputs_by_id[tool_call_id] = clip_fold_tool_output(out_txt)
                    continue
                content_list = msg.get("content")
                if isinstance(content_list, list):
                    kept_blocks: list[object] = []
                    mutated_blocks = False
                    for block in content_list:
                        if isinstance(block, dict) and block.get("type") in (
                            "tool_result",
                            "toolResult",
                        ):
                            tool_call_id = str(
                                block.get("tool_use_id") or block.get("toolCallId") or ""
                            ).strip()
                            out_txt = extract_plain_tool_output(block.get("content"))
                            if tool_call_id and out_txt:
                                tool_outputs_by_id[tool_call_id] = clip_fold_tool_output(out_txt)
                            mutated_blocks = True
                        else:
                            kept_blocks.append(block)
                    if mutated_blocks:
                        if not kept_blocks:
                            continue
                        if isinstance(entry.get("message"), dict):
                            entry = {**entry, "message": {**msg, "content": kept_blocks}}
                        else:
                            entry = {**entry, "content": kept_blocks}
                parsed_entries.append(entry)

        coalesced_entries = coalesce_streaming_message_entries(parsed_entries)
        for entry in coalesced_entries:
            if entry.get("isMeta") or is_synthetic_api_error_record(entry):
                continue
            rec_type = entry.get("type")
            payload = entry.get("payload")
            if rec_type == "response_item" and isinstance(payload, dict):
                ptype = payload.get("type")
                if ptype == "message":
                    role = payload.get("role")
                    if role not in ("user", "assistant", "agent"):
                        continue
                    is_assistant = role in ("assistant", "agent")
                    text = extract_content_text(
                        payload.get("content"),
                        tool_outputs_by_id=tool_outputs_by_id,
                        make_fold=next_fold,
                        render_prose_math=is_assistant,
                    )
                    if role == "user":
                        text = strip_codex_synthetic_user_boilerplate(text)
                    if not text:
                        continue
                    if role == "user":
                        has_codex_response_items = True
                        push_user_turn(text, chunks)
                    elif is_assistant:
                        has_codex_response_items = True
                        flush_transient(chunks)
                        chunks.append(text)
                elif ptype in ("function_call", "custom_tool_call") and isinstance(
                    tname := payload.get("name"), str
                ):
                    has_codex_response_items = True
                    flush_transient(chunks)
                    raw_args = payload.get("arguments") or payload.get("input")
                    parsed_args: object = raw_args
                    if isinstance(raw_args, str) and raw_args.lstrip().startswith("{"):
                        try:
                            parsed_args = json.loads(raw_args)
                        except ValueError:
                            parsed_args = None
                    hint = format_tool_input_hint(parsed_args)
                    call_id = str(payload.get("call_id") or "").strip()
                    detail_lines = build_generic_tool_detail(
                        parsed_args if parsed_args is not None else raw_args,
                        tool_outputs_by_id.get(call_id, ""),
                    )
                    marker = next_fold(detail_lines) if detail_lines else ""
                    lead = "  " if marker else ""
                    chunks.append(f"{marker}{lead}\x1b[32m• {tname}\x1b[0m{hint}")
                elif ptype == "reasoning":
                    summary_txt = extract_content_text(payload.get("summary"))
                    if summary_txt:
                        summary_lines = [
                            line.strip() for line in summary_txt.splitlines() if line.strip()
                        ]
                        if summary_lines:
                            has_codex_response_items = True
                            flush_transient(chunks)
                            marker = (
                                next_fold([line.rstrip() for line in summary_txt.splitlines()])
                                if len(summary_lines) > 1 or len(summary_lines[-1]) > 120
                                else ""
                            )
                            lead = "  " if marker else ""
                            chunks.append(
                                f"{marker}{lead}\x1b[2;3m· {summary_lines[-1][:120]}\x1b[0m"
                            )
                continue
            if rec_type == "event_msg" and isinstance(payload, dict):
                ev_type = payload.get("type")
                ev_msg = payload.get("message")
                if isinstance(ev_msg, str) and ev_msg.strip():
                    if ev_type == "user_message":
                        push_user_turn(ev_msg.strip(), codex_event_fallback, event_stream=True)
                    elif ev_type == "agent_message":
                        flush_transient(codex_event_fallback, event_stream=True)
                        codex_event_fallback.append(format_transcript_markdown_ansi(ev_msg.strip()))
                continue

            msg = raw_msg if isinstance(raw_msg := entry.get("message"), dict) else entry
            role = msg.get("role") or entry.get("type")
            if role not in ("user", "assistant", "agent"):
                continue
            raw_content = msg.get("content") if msg.get("content") is not None else msg.get("text")
            is_assistant = role in ("assistant", "agent")
            text = extract_content_text(
                raw_content,
                tool_outputs_by_id=tool_outputs_by_id,
                make_fold=next_fold,
                render_prose_math=is_assistant,
            )
            if not text:
                continue
            if role == "user":
                push_user_turn(text, chunks)
            elif is_assistant:
                flush_transient(chunks)
                chunks.append(text)
        flush_transient(chunks)
        flush_transient(codex_event_fallback, event_stream=True)
    except OSError:
        return ""
    if not has_codex_response_items and codex_event_fallback:
        chunks.extend(codex_event_fallback)
    return "\n\n".join(chunks)


def extract_plain_tool_output(raw_content: object) -> str:
    """Extract plain text from a structured `tool_result` content field."""
    if isinstance(raw_content, str):
        return raw_content.strip()
    if isinstance(raw_content, list):
        out: list[str] = []
        for entry in raw_content:
            if isinstance(entry, str) and entry.strip():
                out.append(entry.strip())
            elif (
                isinstance(entry, dict)
                and isinstance(txt := entry.get("text"), str)
                and txt.strip()
            ):
                out.append(txt.strip())
        return "\n".join(out)
    return ""


def build_generic_tool_detail(raw_input: object, raw_output: str) -> list[str]:
    """Format expandable argument + execution output lines for a JSONL tool call."""
    lines: list[str] = []
    if isinstance(raw_input, dict) and raw_input:
        if isinstance(cmd := raw_input.get("command") or raw_input.get("cmd"), str) and cmd.strip():
            for idx, line in enumerate(cmd.strip().splitlines()):
                lines.append(f"\x1b[36m{'$ ' if idx == 0 else '  '}{line}\x1b[0m")
        else:
            lines.extend(json.dumps(raw_input, ensure_ascii=False, indent=2).splitlines())
    elif isinstance(raw_input, str) and raw_input.strip():
        lines.extend(raw_input.strip().splitlines())
    if raw_output and raw_output.strip():
        if lines:
            lines.append("\x1b[2m── output ──\x1b[0m")
        lines.extend(raw_output.strip().splitlines())
    return lines


def format_tool_input_hint(raw_input: object) -> str:
    """Format a compact one-field argument preview for a tool call block."""
    if isinstance(raw_input, dict):
        for key in (
            "file_path",
            "path",
            "command",
            "cmd",
            "pattern",
            "description",
            "session_name",
        ):
            if isinstance(val := raw_input.get(key), str) and val.strip():
                first = " ".join(val.strip().splitlines()[0].split())
                return f" \x1b[2m{first[:72]}\x1b[0m"
    return ""


def coalesce_streaming_message_entries(
    entries: Sequence[dict[str, object]],
) -> list[dict[str, object]]:
    """Merge streaming JSONL rows sharing message/step IDs across Claude, Pi, Codex, and Agy."""
    result: list[dict[str, object]] = []
    index_by_message_id: dict[str, int] = {}
    for entry in entries:
        rtype = entry.get("type")
        if rtype == "PLANNER_RESPONSE" and entry.get("step_index") is not None:
            step_key = f"agy:step:{entry.get('step_index')}"
            existing_idx = index_by_message_id.get(step_key)
            if existing_idx is None:
                index_by_message_id[step_key] = len(result)
                result.append(dict(entry))
            else:
                prev_entry = result[existing_idx]
                prev_text = str(prev_entry.get("content") or prev_entry.get("response") or "")
                new_text = str(entry.get("content") or entry.get("response") or "")
                merged_entry = {**prev_entry, **entry}
                if len(prev_text) > len(new_text) and prev_text.startswith(new_text):
                    if "content" in prev_entry:
                        merged_entry["content"] = prev_text
                    if "response" in prev_entry:
                        merged_entry["response"] = prev_text
                prev_calls = prev_entry.get("tool_calls")
                new_calls = entry.get("tool_calls")
                if isinstance(prev_calls, list) and not isinstance(new_calls, list):
                    merged_entry["tool_calls"] = prev_calls
                result[existing_idx] = merged_entry
            continue
        if (
            rtype == "response_item"
            and isinstance(payload := entry.get("payload"), dict)
            and payload.get("type") == "message"
            and isinstance(payload_id := payload.get("id"), str)
            and payload_id.strip()
            and isinstance(p_content := payload.get("content"), list)
        ):
            codex_key = f"codex:msg:{payload_id.strip()}"
            existing_idx = index_by_message_id.get(codex_key)
            if existing_idx is None:
                index_by_message_id[codex_key] = len(result)
                result.append({**entry, "payload": {**payload, "content": list(p_content)}})
            else:
                prev_payload = result[existing_idx].get("payload")
                prev_blocks = (
                    prev_content
                    if isinstance(prev_payload, dict)
                    and isinstance(prev_content := prev_payload.get("content"), list)
                    else []
                )
                merged_blocks = merge_streaming_content_blocks(prev_blocks, p_content)
                merged_payload = (
                    {**prev_payload, **payload, "content": merged_blocks}
                    if isinstance(prev_payload, dict)
                    else {**payload, "content": merged_blocks}
                )
                result[existing_idx] = {**result[existing_idx], **entry, "payload": merged_payload}
            continue
        raw_message = entry.get("message")
        if not isinstance(raw_message, dict):
            result.append(entry)
            continue
        role = raw_message.get("role") or rtype
        message_id = str(raw_message.get("id") or entry.get("id") or "").strip()
        content = raw_message.get("content")
        if role not in ("assistant", "agent") or not message_id or not isinstance(content, list):
            result.append(entry)
            continue
        msg_key = f"msg:{message_id}"
        existing_idx = index_by_message_id.get(msg_key)
        if existing_idx is None:
            copied_message = {**raw_message, "content": list(content)}
            index_by_message_id[msg_key] = len(result)
            result.append({**entry, "message": copied_message})
            continue
        existing_entry = result[existing_idx]
        existing_message = existing_entry.get("message")
        if not isinstance(existing_message, dict) or not isinstance(
            existing_blocks := existing_message.get("content"), list
        ):
            result[existing_idx] = entry
            continue
        merged_blocks = merge_streaming_content_blocks(existing_blocks, content)
        result[existing_idx] = {
            **existing_entry,
            **entry,
            "message": {**existing_message, **raw_message, "content": merged_blocks},
        }
    return result


def merge_streaming_content_blocks(
    prior_blocks: Sequence[object],
    incoming_blocks: Sequence[object],
) -> list[object]:
    """Merge cumulative or per-block streamed `content` arrays for one `message.id`."""
    merged = list(prior_blocks)
    for block in incoming_blocks:
        if not isinstance(block, dict):
            if block not in merged:
                merged.append(block)
            continue
        block_type = block.get("type")
        if block_type in ("tool_use", "toolCall"):
            tool_id = str(block.get("id") or "").strip()
            replaced = False
            if tool_id:
                for idx, existing in enumerate(merged):
                    if (
                        isinstance(existing, dict)
                        and existing.get("type") in ("tool_use", "toolCall")
                        and str(existing.get("id") or "").strip() == tool_id
                    ):
                        merged[idx] = block
                        replaced = True
                        break
            if not replaced:
                merged.append(block)
        elif block_type == "thinking":
            new_thought = str(block.get("thinking") or "")
            replaced = False
            for idx, existing in enumerate(merged):
                if isinstance(existing, dict) and existing.get("type") == "thinking":
                    old_thought = str(existing.get("thinking") or "")
                    if new_thought.startswith(old_thought) or old_thought.startswith(new_thought):
                        merged[idx] = block if len(new_thought) >= len(old_thought) else existing
                        replaced = True
                        break
            if not replaced:
                merged.append(block)
        elif block_type in ("text", "output_text", "input_text"):
            new_text = str(block.get("text") or "")
            replaced = False
            for idx, existing in enumerate(merged):
                if isinstance(existing, dict) and existing.get("type") == block_type:
                    old_text = str(existing.get("text") or "")
                    if new_text.startswith(old_text) or old_text.startswith(new_text):
                        merged[idx] = block if len(new_text) >= len(old_text) else existing
                        replaced = True
                        break
            if not replaced:
                merged.append(block)
        elif block not in merged:
            merged.append(block)
    return merged


def extract_content_text(
    content: object,
    *,
    tool_outputs_by_id: Mapping[str, str] | None = None,
    make_fold: object = None,
    render_prose_math: bool = False,
) -> str:
    """Flatten string or structured content-block arrays into trimmed text with optional fold markers."""
    if isinstance(content, str):
        stripped = content.strip()
        if not stripped:
            return ""
        return format_transcript_markdown_ansi(stripped) if render_prose_math else stripped
    if isinstance(content, list):
        parts: list[str] = []
        outputs = tool_outputs_by_id or {}
        fold_fn = make_fold if callable(make_fold) else None
        for item in content:
            if isinstance(item, str) and item.strip():
                parts.append(
                    format_transcript_markdown_ansi(item) if render_prose_math else item.strip()
                )
            elif isinstance(item, dict):
                block_type = item.get("type")
                if block_type in ("tool_result", "toolResult"):
                    continue
                if block_type == "thinking" and isinstance(thought := item.get("thinking"), str):
                    lines = [line.strip() for line in thought.splitlines() if line.strip()]
                    if lines:
                        marker = ""
                        if fold_fn is not None and (len(lines) > 1 or len(lines[-1]) > 120):
                            marker = str(fold_fn([line.rstrip() for line in thought.splitlines()]))
                        lead = "  " if marker else ""
                        parts.append(f"{marker}{lead}\x1b[2;3m· {lines[-1][:120]}\x1b[0m")
                elif block_type in ("tool_use", "toolCall") and isinstance(
                    tool_name := item.get("name"), str
                ):
                    raw_input = item.get("input") or item.get("arguments")
                    hint = format_tool_input_hint(raw_input)
                    tool_call_id = str(item.get("id") or "").strip()
                    marker = ""
                    if fold_fn is not None:
                        details = build_generic_tool_detail(
                            raw_input, outputs.get(tool_call_id, "")
                        )
                        if details:
                            marker = str(fold_fn(details))
                    lead = "  " if marker else ""
                    parts.append(f"{marker}{lead}\x1b[32m• {tool_name}\x1b[0m{hint}")
                else:
                    text = item.get("text")
                    if isinstance(text, str) and text.strip():
                        parts.append(
                            format_transcript_markdown_ansi(text)
                            if render_prose_math
                            else text.strip()
                        )
        return "\n".join(parts)
    return ""


def transcript_files_have_substantive_work(paths: Sequence[Path]) -> bool:
    """Return `True` when any transcript in `paths` has assistant replies or step submissions."""
    for path in paths:
        if not path.is_file():
            continue
        for record in parse_transcript_turn_records(path):
            if bool(record.structured_submissions) or bool(record.assistant_visible_text.strip()):
                return True
    return False


_TRANSCRIPT_TOOL_COUNT_CACHE: dict[Path, tuple[int, int, int, int, int, int, int, int]] = {}
_MAX_TRANSCRIPT_TOOL_COUNT_CACHE_ENTRIES = 1024


def _iter_line_tool_calls(lines: Sequence[str]) -> Iterator[tuple[str, object]]:
    """Yield `(tool_name, args_payload)` from already-split JSONL transcript lines."""
    for raw_line in lines:
        stripped = raw_line.strip()
        if not stripped.startswith("{"):
            continue
        try:
            entry = json.loads(stripped)
        except ValueError:
            continue
        if not isinstance(entry, dict):
            continue
        if entry.get("type") in {"function_call", "tool_call"} and isinstance(
            entry.get("name"), str
        ):
            yield entry["name"], entry.get("arguments") or entry.get("input")
        if entry.get("type") == "PLANNER_RESPONSE":
            for tc in entry.get("tool_calls") or entry.get("toolCalls") or ():
                if isinstance(tc, dict) and isinstance(tc.get("name"), str):
                    yield (
                        tc["name"],
                        tc.get("arguments") or tc.get("argumentsJson") or tc.get("args"),
                    )
        for key in ("toolCall", "tool_info", "payload"):
            obj = entry.get(key)
            if isinstance(obj, dict) and isinstance(obj.get("name"), str):
                if key == "payload":
                    payload_type = obj.get("type")
                    if payload_type is not None and payload_type not in (
                        "function_call",
                        "custom_tool_call",
                        "tool_call",
                    ):
                        continue
                yield (
                    obj["name"],
                    obj.get("parameters") or obj.get("arguments") or obj.get("input"),
                )
        planner = entry.get("plannerResponse") or entry.get("planner_response")
        if isinstance(planner, dict):
            for tc in planner.get("toolCalls") or planner.get("tool_calls") or ():
                if isinstance(tc, dict) and isinstance(tc.get("name"), str):
                    yield (
                        tc["name"],
                        tc.get("arguments") or tc.get("argumentsJson") or tc.get("args"),
                    )
        msg = entry.get("message")
        blocks = msg.get("content") if isinstance(msg, dict) else entry.get("content")
        if isinstance(blocks, list):
            for blk in blocks:
                if (
                    isinstance(blk, dict)
                    and blk.get("type")
                    in {"tool_use", "server_tool_use", "toolCall", "function_call"}
                    and isinstance(blk.get("name"), str)
                ):
                    yield blk["name"], blk.get("input") or blk.get("arguments")


def iter_transcript_tool_calls(
    transcript_paths: Sequence[Path],
) -> Iterator[tuple[str, object]]:
    """Yield `(tool_name, args_payload)` structurally across all four harness JSONL formats."""
    for tx_path in transcript_paths:
        try:
            text = tx_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        yield from _iter_line_tool_calls(text.splitlines())


def _count_tool_calls_in_text(text: str) -> tuple[int, int]:
    total = 0
    non_mcp = 0
    for name, _ in _iter_line_tool_calls(text.splitlines()):
        total += 1
        lowered = name.lower()
        if lowered != "call_mcp_tool" and not lowered.startswith(("mcp__", "mcp_frsi_", "forersi")):
            non_mcp += 1
    return total, non_mcp


def _count_transcript_file_tool_breakdown(resolved: Path) -> tuple[int, int]:
    """Incrementally count `(total, non_mcp)` tool calls per JSONL file by `(ino, mtime_ns, size)`."""
    try:
        st = resolved.stat()
    except OSError:
        _TRANSCRIPT_TOOL_COUNT_CACHE.pop(resolved, None)
        return 0, 0
    cached = _TRANSCRIPT_TOOL_COUNT_CACHE.get(resolved)
    if (
        cached is not None
        and cached[0] == st.st_ino
        and cached[1] == st.st_mtime_ns
        and cached[2] == st.st_size
    ):
        return cached[6], cached[7]
    if cached is not None and cached[0] == st.st_ino and st.st_size >= cached[3]:
        start_offset = cached[3]
        base_total, base_non_mcp = cached[4], cached[5]
    else:
        start_offset = 0
        base_total, base_non_mcp = 0, 0
    try:
        with resolved.open("rb") as fh:
            if start_offset:
                fh.seek(start_offset)
            chunk = fh.read()
    except OSError:
        return base_total, base_non_mcp
    last_nl = chunk.rfind(b"\n")
    if last_nl != -1:
        committed_bytes = chunk[: last_nl + 1]
        trailing_bytes = chunk[last_nl + 1 :]
        dt, dn = _count_tool_calls_in_text(committed_bytes.decode("utf-8", errors="replace"))
        base_total += dt
        base_non_mcp += dn
        committed_offset = start_offset + last_nl + 1
    else:
        trailing_bytes = chunk
        committed_offset = start_offset
    tt, tn = (
        _count_tool_calls_in_text(trailing_bytes.decode("utf-8", errors="replace"))
        if trailing_bytes
        else (0, 0)
    )
    total = base_total + tt
    non_mcp = base_non_mcp + tn
    if (
        len(_TRANSCRIPT_TOOL_COUNT_CACHE) >= _MAX_TRANSCRIPT_TOOL_COUNT_CACHE_ENTRIES
        and resolved not in _TRANSCRIPT_TOOL_COUNT_CACHE
    ):
        _TRANSCRIPT_TOOL_COUNT_CACHE.clear()
    _TRANSCRIPT_TOOL_COUNT_CACHE[resolved] = (
        st.st_ino,
        st.st_mtime_ns,
        st.st_size,
        committed_offset,
        base_total,
        base_non_mcp,
        total,
        non_mcp,
    )
    return total, non_mcp


def count_member_tool_breakdown(
    session_directory: Path,
    workgroup: str,
    agent_name: str,
    *,
    active_files: Sequence[Path] = (),
) -> tuple[int, int]:
    """Count `(total_tool_calls, non_mcp_tool_calls)` across saved and active JSONL transcripts."""
    seen_files: list[Path] = []
    seen_set: set[Path] = set()
    for raw in (
        *active_files,
        *list_saved_member_transcript_files(session_directory, workgroup, agent_name),
    ):
        resolved = raw.expanduser().resolve()
        if resolved not in seen_set and resolved.is_file():
            seen_set.add(resolved)
            seen_files.append(resolved)

    total = 0
    non_mcp = 0
    for path in seen_files:
        ft, fn = _count_transcript_file_tool_breakdown(path)
        total += ft
        non_mcp += fn
    return total, non_mcp


def count_member_tool_calls(
    session_directory: Path,
    workgroup: str,
    agent_name: str,
    *,
    active_files: Sequence[Path] = (),
) -> int:
    """Count total tool calls recorded across saved and active JSONL transcripts."""
    total, _ = count_member_tool_breakdown(
        session_directory,
        workgroup,
        agent_name,
        active_files=active_files,
    )
    return total


def has_substantive_saved_member_work(
    session_directory: Path,
    workgroup_name: str,
    agent_name: str,
    *,
    extra_files: Sequence[Path] = (),
) -> bool:
    """Return `True` when `(workgroup_name, agent_name)` recorded any tool step or assistant reply."""
    if (
        count_member_tool_calls(
            session_directory,
            workgroup_name,
            agent_name,
            active_files=extra_files,
        )
        > 0
    ):
        return True
    saved_files = list_saved_member_transcript_files(
        session_directory,
        workgroup_name,
        agent_name,
    )
    combined = tuple(dict.fromkeys((*extra_files, *saved_files)))
    return transcript_files_have_substantive_work(combined)
