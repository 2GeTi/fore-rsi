# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Workflow-owned `conversations/<member>/<uuid>/` storage and native `brain/<uuid>` symlinks for `agy`."""

from __future__ import annotations

import os
import shutil
from contextlib import suppress
from pathlib import Path
from uuid import UUID

from forersi.utils.paths import remove_directory_tree
from forersi.workflow_runtimes.session_location import owns_native_harness_storage

__all__ = [
    "AGY_BRAIN_STORES",
    "agy_member_conversations_dir",
    "bind_agy_member_conversations",
    "can_use_native_agy_brain",
    "is_link_or_junction",
    "link_directory",
    "read_agy_foreign_host_ids",
    "remove_agy_brain_entry",
    "snapshot_agy_active_conversation",
    "snapshot_agy_member_conversations",
]

AGY_BRAIN_STORES: tuple[str, ...] = ("antigravity-cli", "antigravity")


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
    native_root = Path.home() / ".gemini"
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
        for store in AGY_BRAIN_STORES:
            native = native_root / store / "brain" / conversation_id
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


def mirror_agy_conversation_ids(
    member_id_file: Path,
    agy_dir: Path,
    conversation_ids: list[str],
) -> None:
    """Mirror unlinked native `brain/<uuid>` logs for `conversation_ids` into workflow storage."""
    member_conv_root = agy_member_conversations_dir(member_id_file)
    native_root = Path.home() / ".gemini"
    for conversation_id in conversation_ids:
        owned = member_conv_root / conversation_id
        for store in AGY_BRAIN_STORES:
            native = native_root / store / "brain" / conversation_id
            if (
                is_link_or_junction(native)
                or not native.is_dir()
                or not can_use_native_agy_brain(conversation_id, native, agy_dir=agy_dir)
            ):
                continue
            mirror_agy_brain_logs(native, owned)


def read_agy_foreign_host_ids(agy_directory: Path) -> set[str]:
    """Read host-owned `conversation_id`s recorded during same-machine session relocation."""
    marker_file = agy_directory / ".foreign-host-ids"
    if not marker_file.is_file():
        return set()
    try:
        return {
            line.strip()
            for line in marker_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
    except OSError:
        return set()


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


def is_link_or_junction(path: Path) -> bool:
    """Return whether `path` is a symbolic link or Windows directory junction."""
    if path.is_symlink():
        return True
    is_junction = getattr(path, "is_junction", None)
    return bool(callable(is_junction) and is_junction())


def link_directory(link_path: Path, target_dir: Path) -> None:
    """Create a directory symlink `link_path -> target_dir`, falling back to a Windows junction."""
    resolved_target = target_dir.resolve()
    if is_link_or_junction(link_path) and link_path.resolve() == resolved_target:
        return
    try:
        link_path.symlink_to(resolved_target, target_is_directory=True)
    except FileExistsError:
        if not is_link_or_junction(link_path) or link_path.resolve() != resolved_target:
            raise
    except OSError as error:
        if os.name != "nt" or getattr(error, "winerror", None) != 1314:
            raise
        import _winapi

        if not is_link_or_junction(link_path) and not link_path.exists():
            _winapi.CreateJunction(str(resolved_target), str(link_path))


def remove_agy_brain_entry(brain_entry: Path) -> None:
    """Remove a native `brain/<uuid>` symlink, Windows junction, or directory cleanly."""
    if is_link_or_junction(brain_entry):
        try:
            brain_entry.unlink(missing_ok=True)
        except OSError:
            with suppress(OSError):
                os.rmdir(brain_entry)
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
