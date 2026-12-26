# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Workflow-owned `conversations/<member>/<uuid>/` storage and native `brain/<uuid>` symlinks for `agy`."""

from __future__ import annotations

import os
import shutil
from collections.abc import Collection
from contextlib import suppress
from pathlib import Path
from uuid import UUID

from forersi.agent_runtimes.account_profiles import (
    isolated_profiles_directory,
    resolve_host_home,
)
from forersi.utils.paths import (
    append_unique_lines,
    is_link_or_junction,
    link_directory,
    read_unique_lines,
    remove_directory_tree,
    unlink_link_or_junction,
    write_private_text,
)
from forersi.workflow_runtimes.session_location import owns_native_harness_storage

__all__ = [
    "AGY_BRAIN_STORES",
    "agy_member_conversations_dir",
    "bind_agy_member_conversations",
    "can_use_native_agy_brain",
    "is_agy_brain_owned_outside_workflow",
    "is_link_or_junction",
    "iter_unlinked_agy_profile_brain_dirs",
    "link_directory",
    "read_agy_foreign_host_ids",
    "reconcile_agy_relocated_storage",
    "remove_agy_brain_entry",
    "remove_agy_workflow_storage",
    "snapshot_agy_active_conversation",
    "snapshot_agy_member_conversations",
    "snapshot_agy_portable_storage",
]

AGY_BRAIN_STORES: tuple[str, ...] = ("antigravity-cli", "antigravity")


def iter_unlinked_agy_profile_brain_dirs() -> tuple[Path, ...]:
    """Return real (non-symlink) `brain/` directories inside isolated `antigravity` profiles."""
    profiles_root = isolated_profiles_directory("antigravity")
    if not profiles_root.is_dir():
        return ()
    brain_dirs: list[Path] = []
    with suppress(OSError):
        for profile_dir in sorted(profiles_root.iterdir()):
            if not profile_dir.is_dir() or is_link_or_junction(profile_dir):
                continue
            brain_dir = profile_dir / "brain"
            if brain_dir.is_dir() and not is_link_or_junction(brain_dir):
                brain_dirs.append(brain_dir)
    return tuple(brain_dirs)


def bind_agy_member_conversations(
    member_id_file: Path,
    *conversation_ids: str | None,
    in_flight: bool = False,
) -> None:
    """Move native `~/.gemini/*/brain/<uuid>` trees into `<session>/runtime/harnesses/agy/conversations/`.

    Called both live when a newly minted `conversation_id` is reported (`in_flight=True`, pre-linking
    the owned directory or performing an atomic same-device POSIX directory rename so open append
    descriptors keep writing into the moved inode) and at idle/stopped lifecycle boundaries
    (`open_conversation`, `prepare_dormant_identity`, `on_turn_event` `Stop`, `on_status_report`
    `idle`, `run_agy_headless_turn_loop` exit, `reset_conversation`, and `stop_agent_runtime`) so raw
    `transcript.jsonl` and `transcript_full.jsonl` files reside inside the session directory while
    native `agy` accesses `~/.gemini/antigravity-cli/brain/<uuid>` transparently via a directory
    symlink (or Windows junction when `SeCreateSymbolicLinkPrivilege` is unavailable).

    Binding flow:
        collect root UUIDs (`conversation_ids` + `.id` + `.history-ids`) + descendant subagent UUIDs
            --> `~/.gemini/<store>/brain/<uuid>` is real dir?
                +-- `in_flight=True`  --> atomic same-FS `os.rename` on POSIX & link `<native> -> <owned>`
                +-- `in_flight=False` --> move/merge to `<owned>` & link `<native> -> <owned>`
            --> active `<uuid>` not yet created on disk? pre-create `<owned>` & link `<native> -> <owned>`
    """
    # Break import cycle with `.usage`.
    from .usage import discover_agy_descendant_ids, read_agy_member_ids

    agy_dir = member_id_file.parent.resolve()
    session_root = agy_dir.parent.parent.parent
    if not owns_native_harness_storage(session_root):
        return
    foreign_ids: set[str] = set()
    for raw_foreign in read_agy_foreign_host_ids(agy_dir):
        with suppress(ValueError):
            foreign_ids.add(str(UUID(raw_foreign)))

    explicit_raw: list[str] = [
        conversation_id
        for conversation_id in conversation_ids
        if isinstance(conversation_id, str) and conversation_id.strip()
    ]
    active_id, history_ids = read_agy_member_ids(member_id_file)
    if active_id:
        explicit_raw.append(active_id)
    seeds: list[str] = [*explicit_raw, *history_ids]

    active_set: set[str] = set()
    for raw in explicit_raw:
        with suppress(ValueError):
            normalized_active = str(UUID(raw.strip()))
            if normalized_active not in foreign_ids:
                active_set.add(normalized_active)

    normalized_roots: list[str] = []
    for raw in seeds:
        with suppress(ValueError):
            conversation_id = str(UUID(raw.strip()))
            if conversation_id not in foreign_ids and conversation_id not in normalized_roots:
                normalized_roots.append(conversation_id)
    if not normalized_roots:
        return

    all_ids = list(normalized_roots)
    for subagent_id in discover_agy_descendant_ids(normalized_roots, agy_dir=agy_dir):
        with suppress(ValueError):
            normalized_subagent = str(UUID(subagent_id))
            if normalized_subagent not in foreign_ids and normalized_subagent not in all_ids:
                all_ids.append(normalized_subagent)

    member_conv_root = agy_member_conversations_dir(member_id_file)
    native_root = resolve_host_home() / ".gemini"
    unlinked_profile_brains = iter_unlinked_agy_profile_brain_dirs()
    for conversation_id in all_ids:
        if any(
            (
                (native_root / store / "brain" / conversation_id).exists()
                or is_link_or_junction(native_root / store / "brain" / conversation_id)
            )
            and not can_use_native_agy_brain(
                conversation_id,
                native_root / store / "brain" / conversation_id,
                agy_dir=agy_dir,
            )
            for store in AGY_BRAIN_STORES
        ):
            continue
        owned = member_conv_root / conversation_id
        candidate_brains = [
            *(native_root / store / "brain" / conversation_id for store in AGY_BRAIN_STORES),
            *(brain_root / conversation_id for brain_root in unlinked_profile_brains),
        ]
        for native in candidate_brains:
            if is_link_or_junction(native):
                continue
            if native.is_dir():
                owned.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                try:
                    if in_flight:
                        if (
                            os.name != "nt"
                            and not owned.exists()
                            and native.stat().st_dev == owned.parent.stat().st_dev
                        ):
                            os.rename(native, owned)
                            link_directory(native, owned)
                        else:
                            mirror_agy_brain_logs(native, owned)
                        continue
                    if not owned.exists():
                        shutil.move(str(native), str(owned))
                    else:
                        shutil.copytree(native, owned, dirs_exist_ok=True)
                        remove_directory_tree(native, ignore_errors=True)
                    link_directory(native, owned)
                except OSError:
                    continue
        if (
            conversation_id in active_set
            and not owned.exists()
            and not any(
                (native_root / store / "brain" / conversation_id).exists()
                or is_link_or_junction(native_root / store / "brain" / conversation_id)
                for store in AGY_BRAIN_STORES
            )
        ):
            with suppress(OSError):
                owned.mkdir(mode=0o700, parents=True, exist_ok=True)
        if owned.is_dir():
            for store in AGY_BRAIN_STORES:
                if store != "antigravity-cli" and not (native_root / store).is_dir():
                    continue
                store_native = native_root / store / "brain" / conversation_id
                if not store_native.exists() and not is_link_or_junction(store_native):
                    with suppress(OSError):
                        store_native.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                        link_directory(store_native, owned)


def agy_member_conversations_dir(member_id_file: Path) -> Path:
    """Return `<session>/runtime/harnesses/agy/conversations/<member_stem>` owning `<uuid>/` trees."""
    return member_id_file.parent / "conversations" / member_id_file.stem


def snapshot_agy_active_conversation(
    member_id_file: Path,
    conversation_id: str | None = None,
) -> None:
    """Mirror only this member's active Antigravity conversation and its active subagents."""
    # Break import cycle with `.usage`.
    from .usage import discover_agy_descendant_ids

    agy_dir = member_id_file.parent.resolve()
    session_root = agy_dir.parent.parent.parent
    if not owns_native_harness_storage(session_root):
        return
    foreign_ids: set[str] = set()
    for raw_foreign in read_agy_foreign_host_ids(agy_dir):
        with suppress(ValueError):
            foreign_ids.add(str(UUID(raw_foreign)))

    raw_active = conversation_id.strip() if isinstance(conversation_id, str) else ""
    if not raw_active and member_id_file.is_file():
        with suppress(OSError):
            raw_active = member_id_file.read_text(encoding="utf-8", errors="replace").strip()
    if not raw_active:
        return
    try:
        active_uuid = str(UUID(raw_active))
    except ValueError:
        return
    if active_uuid in foreign_ids:
        return

    all_ids = [active_uuid]
    for subagent_id in discover_agy_descendant_ids((active_uuid,), agy_dir=agy_dir):
        with suppress(ValueError):
            normalized_subagent = str(UUID(subagent_id))
            if normalized_subagent not in foreign_ids and normalized_subagent not in all_ids:
                all_ids.append(normalized_subagent)
    mirror_agy_conversation_ids(member_id_file, agy_dir, all_ids)


def snapshot_agy_member_conversations(
    member_id_file: Path,
    *conversation_ids: str | None,
) -> None:
    """Mirror unlinked native `brain/<uuid>` root and subagent logs into `<session>/runtime/harnesses/agy/`."""
    # Break import cycle with `.usage`.
    from .usage import discover_agy_descendant_ids, read_agy_member_ids

    agy_dir = member_id_file.parent.resolve()
    foreign_ids: set[str] = set()
    for raw_foreign in read_agy_foreign_host_ids(agy_dir):
        with suppress(ValueError):
            foreign_ids.add(str(UUID(raw_foreign)))
    member_stem = member_id_file.stem
    active_id, history_ids = read_agy_member_ids(member_id_file)
    scope_ids: list[str] = []
    with suppress(OSError):
        for scope_file in sorted(agy_dir.glob(f"{member_stem}.scope-*.id")):
            if scope_file.is_file():
                raw_scope = scope_file.read_text(encoding="utf-8", errors="replace").strip()
                if raw_scope:
                    scope_ids.append(raw_scope)
    seeds: list[str] = [
        *(
            conversation_id
            for conversation_id in conversation_ids
            if isinstance(conversation_id, str) and conversation_id.strip()
        ),
        *([active_id] if active_id else []),
        *history_ids,
        *scope_ids,
    ]
    normalized_roots: list[str] = []
    for raw in seeds:
        with suppress(ValueError):
            conversation_id = str(UUID(raw.strip()))
            if conversation_id not in foreign_ids and conversation_id not in normalized_roots:
                normalized_roots.append(conversation_id)
    if not normalized_roots:
        return
    all_ids = list(normalized_roots)
    for subagent_id in discover_agy_descendant_ids(normalized_roots, agy_dir=agy_dir):
        with suppress(ValueError):
            normalized_subagent = str(UUID(subagent_id))
            if normalized_subagent not in foreign_ids and normalized_subagent not in all_ids:
                all_ids.append(normalized_subagent)
    mirror_agy_conversation_ids(member_id_file, agy_dir, all_ids)


def read_agy_foreign_host_ids(agy_directory: Path) -> set[str]:
    """Read host-owned `conversation_id`s recorded during same-machine session relocation."""
    return set(read_unique_lines(agy_directory / ".foreign-host-ids"))


def can_use_native_agy_brain(
    conversation_id: str,
    native_brain: Path,
    *,
    agy_dir: Path | None,
) -> bool:
    """Return whether `native_brain` belongs to `agy_dir` rather than another session on this host."""
    if agy_dir is None:
        return True
    resolved_agy_dir = agy_dir.resolve()
    if conversation_id in read_agy_foreign_host_ids(resolved_agy_dir):
        return False
    if is_link_or_junction(native_brain):
        try:
            resolved_target = native_brain.resolve(strict=True)
        except OSError:
            return False
        return resolved_target.is_relative_to(resolved_agy_dir)
    session_root = resolved_agy_dir.parent.parent.parent
    return owns_native_harness_storage(session_root)


def is_agy_brain_owned_outside_workflow(
    conversation_id: str,
    resolved_workflow: Path,
    native_root: Path,
    *,
    foreign_host_ids: Collection[str] = (),
) -> bool:
    """Return whether `~/.gemini/*/brain/<conversation_id>` belongs to another live workflow."""
    if conversation_id in foreign_host_ids:
        return True
    for store_name in AGY_BRAIN_STORES:
        native_brain = native_root / store_name / "brain" / conversation_id
        if not (is_link_or_junction(native_brain) and native_brain.exists()):
            continue
        try:
            resolved_target = native_brain.resolve(strict=True)
        except OSError:
            continue
        if not resolved_target.is_relative_to(resolved_workflow):
            return True
    return False


def remove_agy_workflow_storage(workflow_directory: Path, agy_directory: Path) -> None:
    """Delete `.db`/`.pb` conversation stores, `brain/<uuid>` trees, summaries, and `frsi_*` MCP caches."""
    from forersi.agent_runtimes.usage_store import decode_member_entry

    from .customizations import cleanup_agy_mcp_server_caches, ensure_agy_mcp_server_name
    from .ephemeral import delete_agy_conversations

    if not owns_native_harness_storage(workflow_directory):
        return
    native_root = resolve_host_home() / ".gemini"
    session_ids = extract_retired_agy_conversation_ids(workflow_directory)
    for record in agy_directory.glob("member-*.id"):
        with suppress(OSError, ValueError):
            session_ids.add(str(UUID(record.read_text(encoding="utf-8").strip())))
    for history_record in agy_directory.glob("member-*.history-ids"):
        for line in read_unique_lines(history_record):
            with suppress(ValueError):
                session_ids.add(str(UUID(line)))
    conv_root = agy_directory / "conversations"
    if conv_root.is_dir():
        for owned_entry in conv_root.glob("*/*"):
            with suppress(ValueError):
                session_ids.add(str(UUID(owned_entry.name)))

    resolved_workflow = workflow_directory.resolve()
    foreign_ids = read_agy_foreign_host_ids(agy_directory)
    owned_session_ids = {
        conversation_id
        for conversation_id in session_ids
        if not is_agy_brain_owned_outside_workflow(
            conversation_id,
            resolved_workflow,
            native_root,
            foreign_host_ids=foreign_ids,
        )
    }
    delete_agy_conversations(owned_session_ids, agy_dir=agy_directory)

    mcp_names: set[str] = set()
    for name_file in (agy_directory / "mcp-name", *agy_directory.glob("member-*.mcp-name")):
        if name_file.is_file():
            with suppress(OSError):
                if raw_name := name_file.read_text(encoding="utf-8").strip():
                    mcp_names.add(raw_name)
    if agy_directory.is_dir():
        with suppress(OSError):
            for entry in agy_directory.iterdir():
                if (parsed := decode_member_entry(entry.name)) is not None:
                    mcp_names.add(
                        ensure_agy_mcp_server_name(resolved_workflow, parsed[0], parsed[1])
                    )
    cleanup_agy_mcp_server_caches(mcp_names)


def snapshot_agy_portable_storage(agy_directory: Path) -> None:
    """Mirror unlinked `~/.gemini/*/brain/<uuid>` root and subagent logs into `agy_directory`."""
    from forersi.agent_runtimes.usage_store import decode_member_entry, encode_member_stem

    if not agy_directory.is_dir():
        return
    member_stems: set[str] = set()
    with suppress(OSError):
        for entry in agy_directory.iterdir():
            if not entry.is_file():
                continue
            parsed = decode_member_entry(entry.name)
            if parsed is None or parsed[2] is None:
                continue
            if parsed[2] in ("id", "history-ids") or parsed[2].endswith(".id"):
                member_stems.add(encode_member_stem(parsed[0], parsed[1]))
    for stem in sorted(member_stems):
        snapshot_agy_member_conversations(agy_directory / f"{stem}.id")


def reconcile_agy_relocated_storage(workflow_directory: Path, agy_directory: Path) -> None:
    """Link relocated `conversations/<member>/<uuid>` trees and archive missing or foreign IDs."""
    from .usage import discover_agy_descendant_ids

    if not agy_directory.is_dir():
        return
    resolved_workflow = workflow_directory.resolve()
    native_root = resolve_host_home() / ".gemini"
    foreign_ids = read_agy_foreign_host_ids(agy_directory)
    with suppress(OSError):
        (agy_directory / "mcp-name").unlink(missing_ok=True)
        for member_mcp_file in agy_directory.glob("member-*.mcp-name"):
            member_mcp_file.unlink(missing_ok=True)

    def mark_if_foreign_live_brain(conversation_id: str) -> None:
        for store_name in AGY_BRAIN_STORES:
            native_brain = native_root / store_name / "brain" / conversation_id
            if not native_brain.exists():
                continue
            try:
                resolved_target = native_brain.resolve(strict=True)
            except OSError:
                continue
            if not resolved_target.is_relative_to(resolved_workflow):
                foreign_ids.add(conversation_id)

    owned_conversations: list[tuple[str, Path]] = []
    conversations_root = agy_directory / "conversations"
    if conversations_root.is_dir():
        for owned_conversation in sorted(conversations_root.glob("member-*/*")):
            if not owned_conversation.is_dir():
                continue
            with suppress(ValueError):
                valid_uuid = str(UUID(owned_conversation.name))
                mark_if_foreign_live_brain(valid_uuid)
                owned_conversations.append((valid_uuid, owned_conversation))

    conversation_stores = [
        native_root / store_name / "conversations" for store_name in AGY_BRAIN_STORES
    ]
    for id_file in sorted(agy_directory.glob("member-*.id")):
        try:
            conversation_id = id_file.read_text(encoding="utf-8").strip()
        except OSError:
            continue
        if not conversation_id:
            continue
        mark_if_foreign_live_brain(conversation_id)
        has_local_database = any(
            (store_path / f"{conversation_id}{suffix}").is_file()
            for store_path in conversation_stores
            for suffix in (".db", ".pb")
        )
        owned_by_other = is_agy_brain_owned_outside_workflow(
            conversation_id,
            resolved_workflow,
            native_root,
            foreign_host_ids=foreign_ids,
        )
        if has_local_database and not owned_by_other:
            continue
        member_stem = id_file.name.split(".scope-", 1)[0].removesuffix(".id")
        with suppress(OSError):
            append_unique_lines(agy_directory / f"{member_stem}.history-ids", (conversation_id,))
            id_file.unlink(missing_ok=True)

    seed_roots: list[str] = []
    for id_entry in sorted(agy_directory.glob("member-*.id")):
        with suppress(OSError, ValueError):
            seed_roots.append(str(UUID(id_entry.read_text(encoding="utf-8").strip())))
    for history_record in sorted(agy_directory.glob("member-*.history-ids")):
        for line in read_unique_lines(history_record):
            with suppress(ValueError):
                valid_history_id = str(UUID(line))
                mark_if_foreign_live_brain(valid_history_id)
                seed_roots.append(valid_history_id)
    for retired_id in extract_retired_agy_conversation_ids(workflow_directory):
        mark_if_foreign_live_brain(retired_id)
    for subagent_id in discover_agy_descendant_ids(seed_roots, agy_dir=agy_directory):
        with suppress(ValueError):
            mark_if_foreign_live_brain(str(UUID(subagent_id)))

    if foreign_ids:
        with suppress(OSError):
            write_private_text(
                agy_directory / ".foreign-host-ids",
                "\n".join(sorted(foreign_ids)) + "\n",
            )

    for valid_uuid, owned_conversation in owned_conversations:
        if valid_uuid in foreign_ids:
            continue
        for store_name in AGY_BRAIN_STORES:
            if store_name != "antigravity-cli" and not (native_root / store_name).is_dir():
                continue
            native_brain = native_root / store_name / "brain" / valid_uuid
            if is_link_or_junction(native_brain) and not native_brain.exists():
                remove_agy_brain_entry(native_brain)
            if native_brain.exists() or is_link_or_junction(native_brain):
                continue
            with suppress(OSError):
                native_brain.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                link_directory(native_brain, owned_conversation)


def remove_agy_brain_entry(brain_entry: Path) -> None:
    """Remove a native `brain/<uuid>` symlink, Windows junction, or directory cleanly."""
    if is_link_or_junction(brain_entry):
        unlink_link_or_junction(brain_entry)
        return
    if brain_entry.exists():
        remove_directory_tree(brain_entry, ignore_errors=True)


def mirror_agy_brain_logs(native_brain: Path, owned_brain: Path) -> None:
    """Non-destructively mirror `transcript*.jsonl` from an unlinked `native_brain` into `owned_brain`."""
    # Break import cycle with `usage_store` -> `agent_runtimes`.
    from forersi.agent_runtimes.usage_store import mirror_transcript_file

    native_logs = native_brain / ".system_generated" / "logs"
    if not native_logs.is_dir():
        return
    owned_logs = owned_brain / ".system_generated" / "logs"
    with suppress(OSError):
        owned_logs.mkdir(mode=0o700, parents=True, exist_ok=True)
        for log_file in sorted(native_logs.glob("transcript*.jsonl")):
            if log_file.is_symlink() or not log_file.is_file():
                continue
            mirror_transcript_file(log_file, owned_logs / log_file.name)


def mirror_agy_conversation_ids(
    member_id_file: Path,
    agy_dir: Path,
    conversation_ids: list[str],
) -> None:
    """Mirror unlinked native `brain/<uuid>` logs for `conversation_ids` into workflow storage."""
    member_conv_root = agy_member_conversations_dir(member_id_file)
    native_root = resolve_host_home() / ".gemini"
    unlinked_profile_brains = iter_unlinked_agy_profile_brain_dirs()
    for conversation_id in conversation_ids:
        owned = member_conv_root / conversation_id
        candidate_brains = [
            *(native_root / store / "brain" / conversation_id for store in AGY_BRAIN_STORES),
            *(brain_root / conversation_id for brain_root in unlinked_profile_brains),
        ]
        for native in candidate_brains:
            if (
                is_link_or_junction(native)
                or not native.is_dir()
                or not can_use_native_agy_brain(conversation_id, native, agy_dir=agy_dir)
            ):
                continue
            mirror_agy_brain_logs(native, owned)


def extract_retired_agy_conversation_ids(workflow_directory: Path) -> set[str]:
    """Extract normalized Antigravity conversation UUIDs from `checkpoint.json` `retired_records`."""
    from forersi.agent_runtimes.usage_store import read_checkpoint_retired_records

    retired_ids: set[str] = set()
    for raw_paths in read_checkpoint_retired_records(workflow_directory).values():
        for raw_path in raw_paths:
            parts = Path(raw_path).parts
            for marker, offset in (("brain", 1), ("conversations", 2)):
                if marker in parts:
                    marker_index = parts.index(marker)
                    if marker_index + offset < len(parts):
                        with suppress(ValueError):
                            retired_ids.add(str(UUID(parts[marker_index + offset])))
    return retired_ids
