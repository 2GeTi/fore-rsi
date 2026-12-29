# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""External CLI harness transcript and virtual-history collector for Codex, Antigravity, and Claude.

Owns `ExternalHarnessCollector` and its bounded Codex rollout lookup cache, surfacing unmirrored
or newer live JSONL transcripts from harness-native storage while enforcing cross-session
relocation, foreign-thread, symlink-containment, and hardlink isolation invariants.
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
from collections.abc import Iterator, Sequence
from contextlib import suppress
from pathlib import Path
from typing import NamedTuple

from .primitives import (
    is_foreign_os_path,
    open_readonly_sqlite,
    read_json_dict,
    remote_path_is_inside,
    remote_user_state_directory,
    safe_expanduser,
    safe_home_directory,
)
from .session_state import is_remote_relocated_session_directory

__all__ = [
    "ExternalHarnessCollector",
    "ExternalHarnessEntries",
]

_CODEX_MISSING_ROLLOUT_RECHECK_SECONDS = 5.0


class ExternalHarnessEntries(NamedTuple):
    """Virtual external transcript files and synthesized Codex history blobs for one scan tick."""

    rollout_files: dict[str, Path]
    history_payloads: dict[str, bytes]


class ExternalHarnessCollector:
    """Discover external Codex, Antigravity, and Claude transcripts across session roots."""

    __slots__ = ("_codex_rollout_cache",)

    def __init__(self) -> None:
        self._codex_rollout_cache: dict[str, tuple[Path | None, float]] = {}

    def collect(self, scan_targets: Sequence[tuple[Path, str]]) -> ExternalHarnessEntries:
        """Collect external rollout paths and virtual Codex `.history-ids`/`.subagent-ids` blobs."""
        workflow_roots = _expand_workflow_roots(scan_targets)
        rollout_files, history_payloads = self._collect_codex_entries(workflow_roots)
        rollout_files.update(_collect_agy_and_claude_entries(workflow_roots))
        return ExternalHarnessEntries(
            rollout_files=rollout_files,
            history_payloads=history_payloads,
        )

    def _collect_codex_entries(
        self,
        workflow_roots: Sequence[tuple[Path, str]],
    ) -> tuple[dict[str, Path], dict[str, bytes]]:
        """Resolve external Codex rollout JSONL paths and synthesize `.history-ids`/`.subagent-ids`."""
        (
            owned_homes,
            thread_owners,
            indexed_workflow_members,
            indexed_workflow_subagents,
        ) = _read_remote_codex_index()
        default_codex_home = _resolve_default_codex_home()
        now_monotonic = time.monotonic()
        rollout_entries: dict[str, Path] = {}
        history_entries: dict[str, bytes] = {}

        for workflow_root, root_prefix in workflow_roots:
            codex_directory = workflow_root / "runtime" / "harnesses" / "codex"
            workflow_keys = {str(workflow_root), str(workflow_root.resolve())}
            owns_native_storage = not is_remote_relocated_session_directory(
                workflow_root,
                read_json_dict(workflow_root / "runtime" / "workflow.json"),
            )
            matched_member_threads: dict[str, list[str]] = {}
            matched_subagent_threads: dict[str, list[str]] = {}
            owned_indexed_threads: set[str] = set()
            active_id_file_threads: set[str] = set()
            discovered_thread_ids: list[str] = []

            if codex_directory.is_dir():
                for pattern, target_threads in (
                    ("*.history-ids", matched_member_threads),
                    ("*.subagent-ids", matched_subagent_threads),
                ):
                    files: list[Path] = []
                    with suppress(OSError):
                        files = sorted(codex_directory.glob(pattern))
                    for record_path in files:
                        stem = record_path.name.split(".", 1)[0]
                        if not stem.startswith("member-"):
                            continue
                        bucket = target_threads.setdefault(stem, [])
                        for thread_id in _iter_file_thread_ids(record_path):
                            if thread_id not in bucket:
                                bucket.append(thread_id)
                            if thread_id not in discovered_thread_ids:
                                discovered_thread_ids.append(thread_id)
                id_files: list[Path] = []
                with suppress(OSError):
                    id_files = sorted(codex_directory.glob("*.id"))
                for id_file in id_files:
                    for thread_id in _iter_file_thread_ids(id_file):
                        active_id_file_threads.add(thread_id)
                        if thread_id not in discovered_thread_ids:
                            discovered_thread_ids.append(thread_id)

            for indexed_source, target_threads in (
                (indexed_workflow_members, matched_member_threads),
                (indexed_workflow_subagents, matched_subagent_threads),
            ):
                for (indexed_workflow, member_name), thread_list in indexed_source.items():
                    if indexed_workflow in workflow_keys and member_name.startswith("member-"):
                        stem = member_name.split(".", 1)[0]
                        bucket = target_threads.setdefault(stem, [])
                        for item_id in thread_list:
                            owned_indexed_threads.add(item_id)
                            if item_id not in bucket:
                                bucket.append(item_id)

            if (
                not codex_directory.is_dir()
                and not matched_member_threads
                and not matched_subagent_threads
            ):
                continue

            relative_codex_posix = f"{root_prefix}runtime/harnesses/codex"
            for suffix, target_threads in (
                (".history-ids", matched_member_threads),
                (".subagent-ids", matched_subagent_threads),
            ):
                for stem, thread_list in sorted(target_threads.items()):
                    if thread_list:
                        history_entries[f"{relative_codex_posix}/{stem}{suffix}"] = (
                            "\n".join(thread_list) + "\n"
                        ).encode("utf-8")
                        for item_id in thread_list:
                            if item_id not in discovered_thread_ids:
                                discovered_thread_ids.append(item_id)

            for thread_id in discovered_thread_ids:
                if "/" in thread_id or "\\" in thread_id or thread_id in (".", ".."):
                    continue
                is_foreign_thread = any(
                    owner not in workflow_keys for owner in thread_owners.get(thread_id, ())
                )
                owned_home = next(
                    (
                        owned_homes[(workflow_key, thread_id)]
                        for workflow_key in workflow_keys
                        if (workflow_key, thread_id) in owned_homes
                    ),
                    None,
                )
                can_probe_native = (
                    owns_native_storage
                    and not is_foreign_thread
                    and (
                        owned_home is not None
                        or thread_id in owned_indexed_threads
                        or thread_id in active_id_file_threads
                    )
                )
                cache_key = f"{relative_codex_posix}:{thread_id}"
                cached_entry = self._codex_rollout_cache.get(cache_key)
                rollout_file: Path | None = None
                if cached_entry is not None:
                    cached_path, checked_at = cached_entry
                    if cached_path is not None and cached_path.is_file():
                        cached_is_local_snapshot = (
                            codex_directory.is_dir()
                            and remote_path_is_inside(cached_path, codex_directory)
                        )
                        if not (
                            cached_is_local_snapshot
                            and can_probe_native
                            and (
                                thread_id in active_id_file_threads
                                or now_monotonic - checked_at
                                >= _CODEX_MISSING_ROLLOUT_RECHECK_SECONDS
                            )
                        ):
                            rollout_file = cached_path
                    elif now_monotonic - checked_at < _CODEX_MISSING_ROLLOUT_RECHECK_SECONDS:
                        continue
                if rollout_file is None:
                    search_homes: list[Path] = []
                    if owned_home is not None and owns_native_storage and not is_foreign_thread:
                        search_homes.append(owned_home)
                    if (
                        default_codex_home is not None
                        and owns_native_storage
                        and not is_foreign_thread
                        and (
                            thread_id in owned_indexed_threads
                            or thread_id in active_id_file_threads
                        )
                        and default_codex_home not in search_homes
                    ):
                        search_homes.append(default_codex_home)
                    if codex_directory.is_dir() and codex_directory not in search_homes:
                        search_homes.append(codex_directory)
                    rollout_file = _locate_remote_codex_rollout(thread_id, search_homes)
                    self._codex_rollout_cache[cache_key] = (rollout_file, now_monotonic)
                if rollout_file is not None:
                    virtual_posix = f"{relative_codex_posix}/sessions/{rollout_file.name}"
                    rollout_entries[virtual_posix] = rollout_file
        return rollout_entries, history_entries


def _expand_workflow_roots(
    scan_targets: Sequence[tuple[Path, str]],
) -> list[tuple[Path, str]]:
    """Expand `(session_dir, prefix)` targets to include direct `subworkflows/*` children."""
    workflow_roots: list[tuple[Path, str]] = []
    for base_root, virtual_prefix in scan_targets:
        workflow_roots.append((base_root, virtual_prefix))
        subworkflows_directory = base_root / "subworkflows"
        if subworkflows_directory.is_dir():
            with suppress(OSError):
                for child_directory in sorted(subworkflows_directory.iterdir()):
                    if child_directory.is_dir():
                        workflow_roots.append(
                            (
                                child_directory,
                                f"{virtual_prefix}subworkflows/{child_directory.name}/",
                            )
                        )
    return workflow_roots


def _iter_file_thread_ids(file_path: Path) -> Iterator[str]:
    """Yield sanitized single-segment thread IDs from a `.id`/`.history-ids`/`.subagent-ids` file."""
    with suppress(OSError):
        for raw_line in file_path.read_text(encoding="utf-8", errors="replace").splitlines():
            candidate_id = raw_line.strip()
            if (
                candidate_id
                and "/" not in candidate_id
                and "\\" not in candidate_id
                and candidate_id not in (".", "..")
            ):
                yield candidate_id


def _resolve_default_codex_home() -> Path | None:
    """Resolve `CODEX_HOME` or `~/.codex` safely without crashing on missing `HOME`."""
    env_codex = os.environ.get("CODEX_HOME", "").strip()
    if env_codex:
        return safe_expanduser(env_codex)
    home_dir = safe_home_directory()
    return (home_dir / ".codex") if home_dir is not None else None


def _read_remote_codex_index() -> tuple[
    dict[tuple[str, str], Path],
    dict[str, set[str]],
    dict[tuple[str, str], list[str]],
    dict[tuple[str, str], list[str]],
]:
    """Read `(workflow, thread_id) -> codex_home`, thread owners, member threads, and subagents."""
    session_index_file = remote_user_state_directory() / "sessions.sqlite3"
    if not session_index_file.is_file():
        return {}, {}, {}, {}
    owned_homes: dict[tuple[str, str], Path] = {}
    thread_owners: dict[str, set[str]] = {}
    workflow_members: dict[tuple[str, str], list[str]] = {}
    workflow_subagents: dict[tuple[str, str], list[str]] = {}
    try:
        with open_readonly_sqlite(session_index_file, timeout=5.0) as connection:
            for table_name, target_map in (
                ("codex_thread_history", workflow_members),
                ("codex_threads", workflow_members),
                ("codex_subagent_threads", workflow_subagents),
            ):
                try:
                    cursor = connection.execute(
                        f"SELECT workflow, member, thread_id, codex_home FROM {table_name} "
                        "ORDER BY rowid ASC"
                    )
                    try:
                        fetched = cursor.fetchall()
                    finally:
                        cursor.close()
                except sqlite3.Error:
                    continue
                for workflow_path, member_name, thread_id, codex_home in fetched:
                    clean_workflow = str(workflow_path or "")
                    clean_id = str(thread_id or "")
                    resolved_owner: str | None = None
                    if clean_workflow and clean_id:
                        canonical_owner = clean_workflow
                        with suppress(OSError):
                            resolved_owner = str(Path(clean_workflow).resolve())
                            canonical_owner = resolved_owner
                            if codex_home:
                                owned_homes[(resolved_owner, clean_id)] = Path(str(codex_home))
                        thread_owners.setdefault(clean_id, set()).add(canonical_owner)
                        if codex_home:
                            owned_homes[(clean_workflow, clean_id)] = Path(str(codex_home))
                    if clean_workflow and member_name and clean_id:
                        workflow_keys = (
                            (clean_workflow, resolved_owner)
                            if resolved_owner and resolved_owner != clean_workflow
                            else (clean_workflow,)
                        )
                        for workflow_key in workflow_keys:
                            bucket = target_map.setdefault((workflow_key, str(member_name)), [])
                            if clean_id not in bucket:
                                bucket.append(clean_id)
    except (OSError, sqlite3.Error, ValueError):
        pass
    return owned_homes, thread_owners, workflow_members, workflow_subagents


def _locate_remote_codex_rollout(thread_id: str, search_homes: Sequence[Path]) -> Path | None:
    """Locate the newest uncompressed `rollout-*-<thread_id>*.jsonl` file across `search_homes`.

    On equal `(mtime_ns, file_size)` (for example right after per-turn `shutil.copy2` mirrors a
    live `CODEX_HOME` rollout into `runtime/harnesses/codex/sessions/`), earlier `search_homes`
    (live external `owned_home` / `default_codex_home`) take precedence over the local snapshot.
    """
    pattern = f"rollout-*-{thread_id}*.jsonl"
    candidates: list[tuple[int, Path]] = []
    for home_index, home_directory in enumerate(search_homes):
        sessions_root = home_directory / "sessions"
        if sessions_root.is_dir():
            with suppress(OSError):
                candidates.extend(
                    (home_index, match) for match in sessions_root.rglob(pattern) if match.is_file()
                )
        archived_root = home_directory / "archived_sessions"
        if archived_root.is_dir():
            with suppress(OSError):
                candidates.extend(
                    (home_index, match) for match in archived_root.glob(pattern) if match.is_file()
                )
    if not candidates:
        return None

    def candidate_sort_key(entry: tuple[int, Path]) -> tuple[int, int, int]:
        home_index, candidate_path = entry
        with suppress(OSError):
            candidate_stat = candidate_path.stat()
            return (candidate_stat.st_mtime_ns, candidate_stat.st_size, -home_index)
        return (0, 0, -home_index)

    candidates.sort(key=candidate_sort_key)
    return candidates[-1][1]


def _discover_agy_brain_roots() -> list[Path]:
    """Discover native Antigravity `brain/` roots across `~/.gemini` and isolated account profiles."""
    home_dir = safe_home_directory()
    agy_brain_roots: list[Path] = []
    if home_dir is not None:
        for gemini_store in ("antigravity-cli", "antigravity"):
            cand_brain = home_dir / ".gemini" / gemini_store / "brain"
            if cand_brain.is_dir():
                agy_brain_roots.append(cand_brain)
    agy_profiles_root = (
        remote_user_state_directory() / "account_profiles" / "antigravity" / "profiles"
    )
    if agy_profiles_root.is_dir():
        with suppress(OSError):
            for prof_dir in sorted(agy_profiles_root.iterdir()):
                for sub_brain in (
                    prof_dir / "brain",
                    prof_dir / ".gemini" / "antigravity-cli" / "brain",
                    prof_dir / ".gemini" / "antigravity" / "brain",
                ):
                    if sub_brain.is_dir() and sub_brain not in agy_brain_roots:
                        agy_brain_roots.append(sub_brain)
    return agy_brain_roots


def _discover_claude_profile_roots() -> list[Path]:
    """Discover native Claude config roots across active profile, `CLAUDE_CONFIG_DIR`, and `~/.claude`."""
    claude_profile_roots: list[Path] = []
    claude_account_root = remote_user_state_directory() / "account_profiles" / "claude"
    active_claude_id = str(
        read_json_dict(claude_account_root / "active.json").get("profile_id") or ""
    ).strip()
    if active_claude_id and active_claude_id not in ("default", "none"):
        cand_active_claude = claude_account_root / "profiles" / active_claude_id
        if cand_active_claude.is_dir():
            claude_profile_roots.append(cand_active_claude)
    env_claude_dir = os.environ.get("CLAUDE_CONFIG_DIR", "").strip()
    if env_claude_dir and not is_foreign_os_path(env_claude_dir):
        cand_env_claude = safe_expanduser(env_claude_dir)
        if (
            cand_env_claude is not None
            and cand_env_claude.is_dir()
            and cand_env_claude not in claude_profile_roots
        ):
            claude_profile_roots.append(cand_env_claude)
    home_dir = safe_home_directory()
    if home_dir is not None:
        default_claude_dir = home_dir / ".claude"
        if default_claude_dir.is_dir() and default_claude_dir not in claude_profile_roots:
            claude_profile_roots.append(default_claude_dir)
    claude_profiles_root = claude_account_root / "profiles"
    if claude_profiles_root.is_dir():
        with suppress(OSError):
            for prof_dir in sorted(claude_profiles_root.iterdir()):
                if prof_dir.is_dir() and prof_dir not in claude_profile_roots:
                    claude_profile_roots.append(prof_dir)
    return claude_profile_roots


def _collect_agy_and_claude_entries(
    workflow_roots: Sequence[tuple[Path, str]],
) -> dict[str, Path]:
    """Stream external unmirrored or newer `agy` and `claude` member JSONLs on live/faulted runs."""
    agy_brain_roots = _discover_agy_brain_roots()
    claude_profile_roots = _discover_claude_profile_roots()
    external_entries: dict[str, Path] = {}

    for workflow_root, root_prefix in workflow_roots:
        if is_remote_relocated_session_directory(
            workflow_root,
            read_json_dict(workflow_root / "runtime" / "workflow.json"),
        ):
            continue

        agy_dir = workflow_root / "runtime" / "harnesses" / "agy"
        if agy_dir.is_dir() and agy_brain_roots:
            _collect_agy_workflow_entries(
                agy_dir,
                root_prefix=root_prefix,
                agy_brain_roots=agy_brain_roots,
                external_entries=external_entries,
            )

        claude_dir = workflow_root / "runtime" / "harnesses" / "claude"
        if claude_dir.is_dir():
            _collect_claude_workflow_entries(
                claude_dir,
                workflow_root=workflow_root,
                root_prefix=root_prefix,
                claude_profile_roots=claude_profile_roots,
                external_entries=external_entries,
            )
    return external_entries


def _collect_agy_workflow_entries(
    agy_dir: Path,
    *,
    root_prefix: str,
    agy_brain_roots: Sequence[Path],
    external_entries: dict[str, Path],
) -> None:
    """Resolve newer external Antigravity `transcript.jsonl` files for one workflow root."""
    agy_pairs: list[tuple[str, str]] = []
    seen_agy_pairs: set[tuple[str, str]] = set()
    for pattern in ("member-*.history-ids", "member-*.id"):
        files: list[Path] = []
        with suppress(OSError):
            files = sorted(agy_dir.glob(pattern))
        for meta_file in files:
            stem = meta_file.name.split(".", 1)[0]
            if not stem.startswith("member-"):
                continue
            for conv_id in _iter_file_thread_ids(meta_file):
                if (stem, conv_id) not in seen_agy_pairs:
                    seen_agy_pairs.add((stem, conv_id))
                    agy_pairs.append((stem, conv_id))

    for stem, conv_id in agy_pairs:
        owned_transcript = (
            agy_dir
            / "conversations"
            / stem
            / conv_id
            / ".system_generated"
            / "logs"
            / "transcript.jsonl"
        )
        best_path: Path | None = None
        best_key = (-1, -1)
        if owned_transcript.is_file():
            with suppress(OSError):
                st = owned_transcript.stat()
                best_key = (st.st_size, st.st_mtime_ns)
        for brain_root in agy_brain_roots:
            ext_transcript = (
                brain_root / conv_id / ".system_generated" / "logs" / "transcript.jsonl"
            )
            if not ext_transcript.is_file():
                continue
            with suppress(OSError):
                if owned_transcript.is_file() and os.path.samefile(
                    ext_transcript, owned_transcript
                ):
                    continue
                ext_st = ext_transcript.stat()
                cand_key = (ext_st.st_size, ext_st.st_mtime_ns)
                if cand_key > best_key:
                    best_key = cand_key
                    best_path = ext_transcript
        if best_path is not None:
            virtual_posix = (
                f"{root_prefix}runtime/harnesses/agy/conversations/{stem}/{conv_id}"
                "/.system_generated/logs/transcript.jsonl"
            )
            external_entries[virtual_posix] = best_path


def _collect_claude_workflow_entries(
    claude_dir: Path,
    *,
    workflow_root: Path,
    root_prefix: str,
    claude_profile_roots: Sequence[Path],
    external_entries: dict[str, Path],
) -> None:
    """Resolve newer external Claude `<conv_id>.jsonl` transcripts with symlink/hardlink guards."""
    claude_bindings: list[tuple[str, dict[str, object]]] = []
    with suppress(OSError):
        for history_file in sorted(claude_dir.glob("member-*.history-sessions")):
            stem = history_file.name.split(".", 1)[0]
            if not stem.startswith("member-"):
                continue
            with suppress(OSError):
                for raw_line in history_file.read_text(
                    encoding="utf-8", errors="replace"
                ).splitlines():
                    stripped = raw_line.strip()
                    if not stripped:
                        continue
                    with suppress(ValueError):
                        parsed_hist = json.loads(stripped)
                        if isinstance(parsed_hist, dict):
                            claude_bindings.append((stem, parsed_hist))
        for session_file in sorted(claude_dir.glob("member-*.session")):
            stem = session_file.name.split(".", 1)[0]
            if not stem.startswith("member-"):
                continue
            parsed_sess = read_json_dict(session_file)
            if parsed_sess:
                claude_bindings.append((stem, parsed_sess))

    for stem, parsed in claude_bindings:
        conv_id = str(parsed.get("id") or "").strip()
        if not conv_id or "/" in conv_id or "\\" in conv_id or conv_id in (".", ".."):
            continue
        raw_link = str(parsed.get("transcript_link") or "").strip()
        raw_previous = parsed.get("previous_transcript_links")
        all_links = [
            raw_link,
            *(
                str(item).strip()
                for item in (raw_previous if isinstance(raw_previous, list) else ())
                if isinstance(item, str) and str(item).strip()
            ),
        ]
        candidate_paths: list[Path] = []
        bound_link_present = False
        for idx, link_str in enumerate(all_links):
            if not link_str or is_foreign_os_path(link_str):
                continue
            link_cand = safe_expanduser(link_str)
            if link_cand is None:
                continue
            if link_cand not in candidate_paths:
                candidate_paths.append(link_cand)
            if idx == 0:
                with suppress(OSError):
                    bound_link_present = link_cand.is_file()

        if not bound_link_present:
            raw_profile = str(parsed.get("native_profile") or "").strip()
            search_profiles: list[Path] = []
            if (
                raw_profile
                and not is_foreign_os_path(raw_profile)
                and (prof_cand := safe_expanduser(raw_profile)) is not None
            ):
                search_profiles.append(prof_cand)
            for fb_prof in claude_profile_roots:
                if fb_prof not in search_profiles:
                    search_profiles.append(fb_prof)
            for prof_dir in search_profiles:
                projects_root = prof_dir / "projects"
                if not projects_root.is_dir():
                    continue
                with suppress(OSError):
                    for cand in sorted(projects_root.glob(f"*/{conv_id}.jsonl")):
                        if cand not in candidate_paths:
                            candidate_paths.append(cand)

        owned_claude = claude_dir / "projects" / "agents" / stem / f"{conv_id}.jsonl"
        best_claude: Path | None = None
        best_claude_key = (-1, -1)
        if owned_claude.is_file():
            with suppress(OSError):
                own_st = owned_claude.stat()
                best_claude_key = (own_st.st_size, own_st.st_mtime_ns)
        for cand in candidate_paths:
            with suppress(OSError):
                if cand.is_symlink():
                    resolved_target = cand.resolve()
                    if not remote_path_is_inside(resolved_target, workflow_root):
                        continue
                if not cand.is_file():
                    continue
                if owned_claude.is_file() and os.path.samefile(cand, owned_claude):
                    continue
                ext_st = cand.stat()
                if not cand.is_symlink() and ext_st.st_nlink > 1:
                    continue
                cand_key = (ext_st.st_size, ext_st.st_mtime_ns)
                if cand_key > best_claude_key:
                    best_claude_key = cand_key
                    best_claude = cand
        if best_claude is not None:
            virtual_posix = (
                f"{root_prefix}runtime/harnesses/claude/projects/agents/{stem}/{conv_id}.jsonl"
            )
            external_entries[virtual_posix] = best_claude
