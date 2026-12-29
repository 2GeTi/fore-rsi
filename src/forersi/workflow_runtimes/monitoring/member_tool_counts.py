# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-owner `O(1)` / `O(delta)` per-member transcript discovery and tool-call step counting.

Encapsulates four-harness binding-marker `stat` signatures (`agy`, `claude`, `codex`, `pi`),
rotation materialization barriers, native-vs-mirrored transcript deduplication, and its own
isolated `TranscriptCursorStore` so sidebar badges, dormant views, and progress guards never
rescan full JSONL histories or pollute `InFlightPulseMonitor` compaction counters.

Counting flow:
    resolve_session_root (LRU) --> compute 4-harness binding stat signature
      +-- cached & signature matches --> reuse saved transcript paths
      +-> discover via saved_transcript --> cache only once active bindings materialized
    --> merge saved + active files (dedup native/mirrored copies by conversation, keep larger)
    --> advance isolated TranscriptCursorStore per path --> sum (total_calls, non_mcp_calls)
"""

from __future__ import annotations

import json
import os
import stat
import threading
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path

from forersi.agent_runtimes.usage.saved_transcript import (
    encode_member_stem,
    list_saved_member_transcript_files,
)
from forersi.agent_runtimes.usage.store import stat_sig
from forersi.workflow_runtimes.monitoring.transcript_cursor import TranscriptCursorStore

__all__ = [
    "count_member_tool_breakdown",
    "count_member_tool_calls",
    "list_cached_member_transcript_files",
]


class _MemberToolCounter:
    """Single-owner cache for per-member saved transcript discovery and incremental tool counts."""

    _MAX_CACHED_MEMBER_LISTS = 2048
    _MAX_CACHED_DIRS = 256

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cursor_store = TranscriptCursorStore()
        self._resolved_session_dirs: OrderedDict[Path, Path] = OrderedDict()
        self._harness_scope_sigs: OrderedDict[
            Path,
            tuple[int, dict[str, tuple[tuple[str, tuple[int, int] | None], ...]]],
        ] = OrderedDict()
        self._saved_files_cache: OrderedDict[
            tuple[Path, str, str],
            tuple[tuple[object, ...], tuple[Path, ...]],
        ] = OrderedDict()

    def list_saved_files(
        self,
        session_directory: Path,
        workgroup_name: str,
        agent_name: str,
    ) -> tuple[Path, ...]:
        """Return chronological saved transcripts gated behind binding-marker `stat` signatures."""
        session_root = self._resolve_session_root(session_directory)
        stem = encode_member_stem(workgroup_name, agent_name)
        cache_key = (session_root, workgroup_name, agent_name)
        binding_sig = self._member_binding_signature(session_root, stem)
        with self._lock:
            cached = self._saved_files_cache.get(cache_key)
            if cached is not None and cached[0] == binding_sig:
                self._saved_files_cache.move_to_end(cache_key)
                return cached[1]
        discovered = tuple(
            list_saved_member_transcript_files(session_root, workgroup_name, agent_name)
        )
        # Never freeze a partial history list while a newly bound `.id` / `.session` (including
        # 2nd+ in-place rotations) has not yet written its `.jsonl` file on disk.
        if self._active_bindings_materialized(session_root, stem, discovered):
            with self._lock:
                self._saved_files_cache[cache_key] = (binding_sig, discovered)
                self._saved_files_cache.move_to_end(cache_key)
                while len(self._saved_files_cache) > self._MAX_CACHED_MEMBER_LISTS:
                    self._saved_files_cache.popitem(last=False)
        return discovered

    def count_breakdown(
        self,
        session_directory: Path,
        workgroup_name: str,
        agent_name: str,
        *,
        active_files: Sequence[Path] = (),
    ) -> tuple[int, int]:
        """Return `(total_tool_calls, non_mcp_native_tool_calls)` for `(workgroup_name, agent_name)`."""
        saved_files = self.list_saved_files(session_directory, workgroup_name, agent_name)
        merged = _merge_member_transcript_paths(
            saved_files,
            active_files,
            saved_pre_resolved=True,
        )
        total = 0
        non_mcp = 0
        for path in merged:
            cur = self._cursor_store.advance(path, pre_resolved=True)
            total += cur.tool_calls_total
            non_mcp += max(0, cur.tool_calls_total - cur.mcp_calls)
        return max(0, total), max(0, non_mcp)

    def _resolve_session_root(self, session_directory: Path) -> Path:
        with self._lock:
            cached = self._resolved_session_dirs.get(session_directory)
            if cached is not None:
                return cached
        try:
            resolved = session_directory.resolve()
        except OSError:
            resolved = session_directory
        with self._lock:
            self._resolved_session_dirs[session_directory] = resolved
            if len(self._resolved_session_dirs) > self._MAX_CACHED_DIRS:
                self._resolved_session_dirs.popitem(last=False)
        return resolved

    def _scoped_binding_signatures(
        self,
        harness_dir: Path,
        dir_mtime_ns: int,
        stem: str,
    ) -> tuple[tuple[str, tuple[int, int] | None], ...]:
        """Return `(filename, stat_sig)` for `<stem>.scope-*` files via one `scandir` per `dir_mtime_ns`."""
        with self._lock:
            cached = self._harness_scope_sigs.get(harness_dir)
            if cached is not None and cached[0] == dir_mtime_ns:
                self._harness_scope_sigs.move_to_end(harness_dir)
                return cached[1].get(stem, ())

        grouped: dict[str, list[tuple[str, tuple[int, int] | None]]] = {}
        with suppress(OSError), os.scandir(harness_dir) as entries:
            for entry in entries:
                name = entry.name
                scope_pos = name.find(".scope-")
                if scope_pos <= 0:
                    continue
                entry_stem = name[:scope_pos]
                grouped.setdefault(entry_stem, []).append((name, stat_sig(Path(entry.path))))
        by_stem = {k: tuple(sorted(v)) for k, v in grouped.items()}
        with self._lock:
            self._harness_scope_sigs[harness_dir] = (dir_mtime_ns, by_stem)
            self._harness_scope_sigs.move_to_end(harness_dir)
            while len(self._harness_scope_sigs) > self._MAX_CACHED_DIRS:
                self._harness_scope_sigs.popitem(last=False)
        return by_stem.get(stem, ())

    def _member_binding_signature(
        self,
        session_root: Path,
        stem: str,
    ) -> tuple[object, ...]:
        """Build a lightweight `stat` signature covering harness rotation, scope, and checkpoint markers."""
        runtime_root = session_root / "runtime"
        ckpt_sig = stat_sig(runtime_root / "workflow" / "checkpoint.json")
        harnesses_root = runtime_root / "harnesses"
        if _dir_mtime_ns(harnesses_root) is None:
            return (ckpt_sig,)

        agy_dir = harnesses_root / "agy"
        agy_mtime = _dir_mtime_ns(agy_dir)
        agy_sig = (
            (
                agy_mtime,
                stat_sig(agy_dir / f"{stem}.id"),
                stat_sig(agy_dir / f"{stem}.history-ids"),
                self._scoped_binding_signatures(agy_dir, agy_mtime, stem),
                _dir_mtime_ns(agy_dir / "conversations" / stem),
            )
            if agy_mtime is not None
            else None
        )

        claude_dir = harnesses_root / "claude"
        claude_mtime = _dir_mtime_ns(claude_dir)
        claude_sig = (
            (
                claude_mtime,
                stat_sig(claude_dir / f"{stem}.session"),
                stat_sig(claude_dir / f"{stem}.history-sessions"),
                self._scoped_binding_signatures(claude_dir, claude_mtime, stem),
                _dir_mtime_ns(claude_dir / "projects" / "agents" / stem),
            )
            if claude_mtime is not None
            else None
        )

        codex_dir = harnesses_root / "codex"
        codex_mtime = _dir_mtime_ns(codex_dir)
        codex_sig: tuple[object, ...] | None = None
        if codex_mtime is not None:
            from forersi.agent_runtimes.codex.threads import snapshot_codex_dir_tree_sig
            from forersi.sessions.manager import session_index_path

            idx_db = session_index_path()
            codex_sig = (
                codex_mtime,
                stat_sig(codex_dir / f"{stem}.id"),
                stat_sig(codex_dir / f"{stem}.history-ids"),
                self._scoped_binding_signatures(codex_dir, codex_mtime, stem),
                stat_sig(idx_db),
                stat_sig(Path(f"{idx_db}-wal")),
                snapshot_codex_dir_tree_sig(codex_dir / "sessions"),
            )

        pi_member_dir = harnesses_root / "pi" / stem
        pi_mtime = _dir_mtime_ns(pi_member_dir)
        pi_sig = (
            (pi_mtime, stat_sig(pi_member_dir / "session.jsonl"))
            if pi_mtime is not None
            else None
        )
        return (ckpt_sig, agy_sig, claude_sig, codex_sig, pi_sig)

    def _active_bindings_materialized(
        self,
        session_root: Path,
        stem: str,
        discovered: Sequence[Path],
    ) -> bool:
        """Return whether every bound active/scoped conversation ID has materialized in `discovered`."""
        harnesses_root = session_root / "runtime" / "harnesses"

        agy_dir = harnesses_root / "agy"
        if (agy_mtime := _dir_mtime_ns(agy_dir)) is not None:
            agy_id_files = [
                agy_dir / f"{stem}.id",
                *(
                    agy_dir / name
                    for name, _ in self._scoped_binding_signatures(agy_dir, agy_mtime, stem)
                    if name.endswith(".id")
                ),
            ]
            for id_file in agy_id_files:
                with suppress(OSError):
                    if (
                        id_file.is_file()
                        and (cid := id_file.read_text(encoding="utf-8", errors="replace").strip())
                        and not any(cid in path.parts for path in discovered)
                    ):
                        return False

        claude_dir = harnesses_root / "claude"
        if (claude_mtime := _dir_mtime_ns(claude_dir)) is not None:
            claude_meta_files = [
                claude_dir / f"{stem}.session",
                *(
                    claude_dir / name
                    for name, _ in self._scoped_binding_signatures(claude_dir, claude_mtime, stem)
                    if name.endswith(".session")
                ),
            ]
            for meta_file in claude_meta_files:
                with suppress(OSError, ValueError):
                    if meta_file.is_file():
                        payload = json.loads(
                            meta_file.read_text(encoding="utf-8", errors="replace")
                        )
                        if isinstance(payload, Mapping):
                            cid = str(payload.get("id") or "").strip()
                            raw_link = str(payload.get("transcript_link") or "").strip()
                            link_name = Path(raw_link).name if raw_link else ""
                            if (cid or link_name) and not any(
                                (cid and path.name == f"{cid}.jsonl")
                                or (link_name and path.name == link_name)
                                for path in discovered
                            ):
                                return False

        codex_dir = harnesses_root / "codex"
        if (codex_mtime := _dir_mtime_ns(codex_dir)) is not None:
            codex_id_files = [
                codex_dir / f"{stem}.id",
                *(
                    codex_dir / name
                    for name, _ in self._scoped_binding_signatures(codex_dir, codex_mtime, stem)
                    if name.endswith(".id") and not name.endswith(".history-ids")
                ),
            ]
            for id_file in codex_id_files:
                with suppress(OSError):
                    if (
                        id_file.is_file()
                        and (tid := id_file.read_text(encoding="utf-8", errors="replace").strip())
                        and not any(tid in path.name for path in discovered)
                    ):
                        return False

        return True


_SHARED_MEMBER_TOOL_COUNTER = _MemberToolCounter()


def list_cached_member_transcript_files(
    session_directory: Path,
    workgroup_name: str,
    agent_name: str,
) -> tuple[Path, ...]:
    """Return chronological saved member transcripts gated behind binding-marker `stat` signatures.

    Called by `activity_pulse.resolve_live_transcript_path` and `telemetry_snapshot` structural
    rotation accounting so repeated polls avoid full-directory transcript rediscovery.
    """
    return _SHARED_MEMBER_TOOL_COUNTER.list_saved_files(
        session_directory,
        workgroup_name,
        agent_name,
    )


def count_member_tool_breakdown(
    session_directory: Path,
    workgroup_name: str,
    agent_name: str,
    *,
    active_files: Sequence[Path] = (),
) -> tuple[int, int]:
    """Return `(total_tool_calls, non_mcp_native_tool_calls)` executed by `(workgroup_name, agent_name)`.

    Called on worker threads by `BaseAgent._refresh_live_non_mcp_tool_count`,
    `BaseAgent._capture_tool_error_progress_snapshot`, and `sidecar/checker/checker.py`.
    Pure read-only transcript inspection; advances only in-memory seek offsets.
    """
    return _SHARED_MEMBER_TOOL_COUNTER.count_breakdown(
        session_directory,
        workgroup_name,
        agent_name,
        active_files=active_files,
    )


def count_member_tool_calls(
    session_directory: Path,
    workgroup_name: str,
    agent_name: str,
    *,
    active_files: Sequence[Path] = (),
) -> int:
    """Return cumulative tool-call steps executed by `(workgroup_name, agent_name)` in `O(1)` / `O(delta)`.

    Called on worker threads by `BaseWorkflow.refresh_member_tool_calls`, `BaseAgent.set_state`,
    `sidebar_panes.sync_workflow_sidebar_panes`, `handoffs/roster.py`, `saved_transcript` offline
    and dormant hydration, and `SessionPollCache` fallback views.
    """
    return _SHARED_MEMBER_TOOL_COUNTER.count_breakdown(
        session_directory,
        workgroup_name,
        agent_name,
        active_files=active_files,
    )[0]


# ------------------------------------------------------------------
# Filesystem stat and conversation-path deduplication helpers
# ------------------------------------------------------------------


def _dir_mtime_ns(path: Path) -> int | None:
    """Return directory `st_mtime_ns` in one `os.stat` call, or `None` when absent."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    return st.st_mtime_ns if stat.S_ISDIR(st.st_mode) else None


def _conversation_file_dedup_key(path: Path) -> str:
    """Return a conversation-scoped deduplication key collapsing native and mirrored transcripts."""
    if path.name == "transcript.jsonl" and ".system_generated" in path.parts:
        sys_idx = path.parts.index(".system_generated")
        if sys_idx >= 1:
            return f"agy:{path.parts[sys_idx - 1]}"
    if (
        path.suffix == ".jsonl"
        and path.name != "session.jsonl"
        and not path.name.startswith(("archive-", "scope-"))
    ):
        return f"jsonl:{path.name}"
    return str(path)


def _merge_member_transcript_paths(
    saved_files: Sequence[Path],
    active_files: Sequence[Path],
    *,
    saved_pre_resolved: bool = False,
) -> tuple[Path, ...]:
    """Merge chronological member transcripts, preferring the fresher larger copy per conversation."""
    if not active_files and len(saved_files) <= 1 and saved_pre_resolved:
        return tuple(saved_files)
    by_key: OrderedDict[str, tuple[Path, int]] = OrderedDict()
    for is_saved, group in ((True, saved_files), (False, active_files)):
        for raw_path in group:
            try:
                resolved = raw_path if (is_saved and saved_pre_resolved) else raw_path.resolve()
                size = os.stat(resolved).st_size
            except OSError:
                continue
            dedup_key = _conversation_file_dedup_key(resolved)
            prior = by_key.get(dedup_key)
            if prior is None or size >= prior[1]:
                by_key[dedup_key] = (resolved, size)
    return tuple(entry[0] for entry in by_key.values())
