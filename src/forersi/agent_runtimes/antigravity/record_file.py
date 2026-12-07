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

__all__ = [
    "AGY_BRAIN_STORES",
    "agy_member_conversations_dir",
    "bind_agy_member_conversations",
    "is_link_or_junction",
    "link_directory",
    "remove_agy_brain_entry",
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
    from .usage import discover_agy_descendant_ids, read_agy_member_ids

    agy_dir = member_id_file.parent
    explicit_raw: list[str] = [
        cid for cid in conversation_ids if isinstance(cid, str) and cid.strip()
    ]
    active_id, history_ids = read_agy_member_ids(member_id_file)
    if active_id:
        explicit_raw.append(active_id)
    seeds: list[str] = [*explicit_raw, *history_ids]

    active_set: set[str] = set()
    for raw in explicit_raw:
        with suppress(ValueError):
            active_set.add(str(UUID(raw.strip())))

    normalized_roots: list[str] = []
    for raw in seeds:
        with suppress(ValueError):
            cid = str(UUID(raw.strip()))
            if cid not in normalized_roots:
                normalized_roots.append(cid)
    if not normalized_roots:
        return

    all_ids = list(normalized_roots)
    for sub_id in discover_agy_descendant_ids(normalized_roots, agy_dir=agy_dir):
        with suppress(ValueError):
            norm_sub = str(UUID(sub_id))
            if norm_sub not in all_ids:
                all_ids.append(norm_sub)

    member_conv_root = agy_member_conversations_dir(member_id_file)
    native_root = Path.home() / ".gemini"
    for cid in all_ids:
        owned = member_conv_root / cid
        for store in AGY_BRAIN_STORES:
            native = native_root / store / "brain" / cid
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
            cid in active_set
            and not owned.exists()
            and not any(
                (native_root / store / "brain" / cid).exists()
                or is_link_or_junction(native_root / store / "brain" / cid)
                for store in AGY_BRAIN_STORES
            )
        ):
            with suppress(OSError):
                owned.mkdir(mode=0o700, parents=True, exist_ok=True)
        if owned.is_dir():
            for store in AGY_BRAIN_STORES:
                if store != "antigravity-cli" and not (native_root / store).is_dir():
                    continue
                store_native = native_root / store / "brain" / cid
                if not store_native.exists() and not is_link_or_junction(store_native):
                    with suppress(OSError):
                        store_native.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                        link_directory(store_native, owned)


def agy_member_conversations_dir(member_id_file: Path) -> Path:
    """Return `<session>/runtime/harnesses/agy/conversations/<member_stem>` owning `<uuid>/` trees."""
    return member_id_file.parent / "conversations" / member_id_file.stem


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
