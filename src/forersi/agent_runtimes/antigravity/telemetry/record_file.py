# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Workflow-owned `conversations/<member>/<uuid>/` storage and native `brain/<uuid>` symlinks for `agy`."""

from __future__ import annotations

import os
import shutil
import stat
import threading
from collections import OrderedDict
from collections.abc import Collection, Iterable
from contextlib import suppress
from pathlib import Path
from uuid import UUID

from loguru import logger

from forersi.agent_runtimes.account_profiles import (
    isolated_profiles_directory,
    resolve_host_home,
)
from forersi.sessions.location import owns_native_harness_storage
from forersi.utils.paths import (
    append_unique_lines,
    is_link_or_junction,
    link_directory,
    read_unique_lines,
    remove_directory_tree,
    unlink_link_or_junction,
    write_private_text,
)

__all__ = [
    "AGY_BRAIN_STORES",
    "agy_member_conversations_dir",
    "bind_agy_member_conversations",
    "can_use_native_agy_brain",
    "is_agy_brain_owned_outside_workflow",
    "is_link_or_junction",
    "iter_agy_profile_store_roots",
    "iter_unlinked_agy_profile_brain_dirs",
    "link_directory",
    "purge_agy_unsettled_conversation",
    "read_agy_foreign_host_ids",
    "reconcile_agy_relocated_storage",
    "remove_agy_brain_entry",
    "remove_agy_workflow_storage",
    "snapshot_agy_active_conversation",
    "snapshot_agy_member_conversations",
    "snapshot_agy_portable_storage",
]

AGY_BRAIN_STORES: tuple[str, ...] = ("antigravity-cli", "antigravity")

_AGY_PROFILE_STORE_CACHE_LOCK = threading.Lock()
_AGY_PROFILE_STORE_CACHE: tuple[Path, Path, tuple[object, ...], tuple[Path, ...]] | None = None

_AGY_FOREIGN_IDS_CACHE_LOCK = threading.Lock()
_AGY_FOREIGN_IDS_CACHE: OrderedDict[Path, tuple[tuple[int, int, int] | None, frozenset[str]]] = (
    OrderedDict()
)


def _normalize_uuid(raw: str | None) -> str | None:
    if not raw or not isinstance(raw, str) or not raw.strip():
        return None
    with suppress(ValueError):
        return str(UUID(raw.strip()))
    return None


def _normalize_owned_uuids(
    raw_ids: Iterable[str | None],
    *,
    foreign_ids: Collection[str] = (),
) -> list[str]:
    ordered: list[str] = []
    for raw in raw_ids:
        uid = _normalize_uuid(raw)
        if uid and uid not in foreign_ids and uid not in ordered:
            ordered.append(uid)
    return ordered


def _profile_store_tree_sig(profiles_root: Path) -> tuple[object, ...] | None:
    """Build a structural signature across `profiles_root` and its `acct-*/{brain,conversations}` entries."""
    try:
        root_st = profiles_root.stat()
        entries = sorted(profiles_root.iterdir(), key=lambda p: p.name)
    except OSError:
        return None
    child_sigs: list[tuple[object, ...]] = []
    for entry in entries:
        try:
            est = entry.lstat()
        except OSError:
            continue
        if not stat.S_ISDIR(est.st_mode) or is_link_or_junction(entry):
            continue
        sub_sigs: list[tuple[str, int, int, int, str | None]] = []
        for sub_name in ("brain", "conversations"):
            sub_path = entry / sub_name
            try:
                sst = sub_path.lstat()
            except OSError:
                continue
            link_target: str | None = None
            if stat.S_ISLNK(sst.st_mode) or is_link_or_junction(sub_path):
                with suppress(OSError):
                    link_target = os.readlink(sub_path)
            sub_sigs.append((sub_name, sst.st_ino, sst.st_mtime_ns, sst.st_mode, link_target))
        child_sigs.append((entry.name, est.st_ino, est.st_mtime_ns, tuple(sub_sigs)))
    return (root_st.st_ino, root_st.st_mtime_ns, root_st.st_size, tuple(child_sigs))


def iter_agy_profile_store_roots() -> tuple[Path, ...]:
    """Return deduplicated isolated profile store roots distinct from the active `$HOME/.gemini/*` stores.

    Includes both legacy unlinked profile directories and resolved targets of symlinked
    `profiles/acct-*/{brain,conversations}` (so alternate-`$HOME` processes sharing a host's
    `XDG_STATE_HOME` still discover, bind, snapshot, and clean their own conversations).
    Cached by `(profiles_root, native_root, tree_sig)` covering child `acct-*` directories and
    their `brain`/`conversations` symlink targets so mutations invalidate immediately.
    """
    global _AGY_PROFILE_STORE_CACHE
    profiles_root = isolated_profiles_directory("antigravity")
    native_root = resolve_host_home() / ".gemini"
    tree_sig = _profile_store_tree_sig(profiles_root)
    if tree_sig is None:
        return ()

    with _AGY_PROFILE_STORE_CACHE_LOCK:
        cached = _AGY_PROFILE_STORE_CACHE
        if (
            cached is not None
            and cached[0] == profiles_root
            and cached[1] == native_root
            and cached[2] == tree_sig
        ):
            return cached[3]

    seen: set[Path] = set()
    for store_name in AGY_BRAIN_STORES:
        with suppress(OSError):
            seen.add((native_root / store_name).resolve())
    roots: list[Path] = []
    with suppress(OSError):
        for profile_dir in sorted(profiles_root.iterdir()):
            if not profile_dir.is_dir() or is_link_or_junction(profile_dir):
                continue
            for subdir_name in ("brain", "conversations"):
                sub_path = profile_dir / subdir_name
                if not sub_path.is_dir():
                    continue
                with suppress(OSError):
                    store_root = (
                        sub_path.resolve().parent
                        if is_link_or_junction(sub_path)
                        else profile_dir.resolve()
                    )
                    if store_root not in seen:
                        seen.add(store_root)
                        roots.append(store_root)
    result = tuple(roots)
    with _AGY_PROFILE_STORE_CACHE_LOCK:
        _AGY_PROFILE_STORE_CACHE = (profiles_root, native_root, tree_sig, result)
    return result


def iter_unlinked_agy_profile_brain_dirs() -> tuple[Path, ...]:
    """Return deduplicated `brain/` directories owned by isolated profiles outside `$HOME/.gemini/*`."""
    brain_dirs: list[Path] = []
    for store_root in iter_agy_profile_store_roots():
        brain_dir = store_root / "brain"
        if brain_dir.is_dir():
            brain_dirs.append(brain_dir)
    return tuple(brain_dirs)


def _collect_owned_agy_conversation_ids(
    member_id_file: Path,
    *conversation_ids: str | None,
    active_only: bool = False,
    include_scopes: bool = False,
    strict: bool = False,
    resolved_agy_dir: Path | None = None,
    foreign_ids: Collection[str] | None = None,
) -> tuple[Path, list[str], set[str]]:
    """Resolve `(agy_dir, root_and_descendant_uuids, active_uuid_set)` excluding foreign host IDs."""
    from forersi.agent_runtimes.antigravity.telemetry.usage import (
        discover_agy_descendant_ids,
        read_agy_member_ids,
    )

    agy_dir = resolved_agy_dir if resolved_agy_dir is not None else member_id_file.parent.resolve()
    resolved_foreign = (
        set(_normalize_owned_uuids(foreign_ids))
        if foreign_ids is not None
        else set(_normalize_owned_uuids(read_agy_foreign_host_ids(agy_dir)))
    )
    if active_only:
        raw_active = next(
            (c.strip() for c in conversation_ids if isinstance(c, str) and c.strip()),
            "",
        )
        if not raw_active and member_id_file.is_file():
            if strict:
                raw_active = member_id_file.read_text(encoding="utf-8", errors="replace").strip()
            else:
                with suppress(OSError):
                    raw_active = member_id_file.read_text(
                        encoding="utf-8", errors="replace"
                    ).strip()
        roots = _normalize_owned_uuids((raw_active,), foreign_ids=resolved_foreign)
        active_set = set(roots)
    else:
        active_id, history_ids = read_agy_member_ids(member_id_file, strict=strict)
        explicit = [c for c in conversation_ids if isinstance(c, str) and c.strip()]
        if active_id:
            explicit.append(active_id)
        scope_ids: list[str] = []
        if include_scopes and not strict:
            with suppress(OSError):
                for sf in sorted(agy_dir.glob(f"{member_id_file.stem}.scope-*.id")):
                    if sf.is_file() and (
                        raw_s := sf.read_text(encoding="utf-8", errors="replace").strip()
                    ):
                        scope_ids.append(raw_s)
        active_set = set(_normalize_owned_uuids(explicit, foreign_ids=resolved_foreign))
        roots = _normalize_owned_uuids(
            (*explicit, *history_ids, *scope_ids), foreign_ids=resolved_foreign
        )

    if not roots:
        return agy_dir, [], active_set
    descendants = _normalize_owned_uuids(
        discover_agy_descendant_ids(
            roots,
            agy_dir=agy_dir,
            member_stem=member_id_file.stem,
        ),
        foreign_ids=resolved_foreign,
    )
    all_ids = list(dict.fromkeys((*roots, *descendants)))
    return agy_dir, all_ids, active_set


def bind_agy_member_conversations(
    member_id_file: Path,
    *conversation_ids: str | None,
    in_flight: bool = False,
    active_only: bool = False,
) -> None:
    """Move native `~/.gemini/*/brain/<uuid>` trees into `<session>/runtime/harnesses/agy/conversations/`."""
    session_root = member_id_file.parent.resolve().parent.parent.parent
    if not owns_native_harness_storage(session_root):
        return
    agy_dir, all_ids, active_set = _collect_owned_agy_conversation_ids(
        member_id_file,
        *conversation_ids,
        active_only=active_only,
    )
    if not all_ids:
        return

    member_conv_root = agy_member_conversations_dir(member_id_file)
    native_root = resolve_host_home() / ".gemini"
    extra_brains = iter_unlinked_agy_profile_brain_dirs()
    for cid in all_ids:
        ownership_roots = (
            *(native_root / store / "brain" / cid for store in AGY_BRAIN_STORES),
            *(brain_root / cid for brain_root in extra_brains),
        )
        if any(
            (nb.exists() or is_link_or_junction(nb))
            and not can_use_native_agy_brain(cid, nb, agy_dir=agy_dir)
            for nb in ownership_roots
        ):
            continue
        owned = member_conv_root / cid
        for native in ownership_roots:
            if is_link_or_junction(native) or not native.is_dir():
                continue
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
            cid in active_set
            and not owned.exists()
            and not any(nb.exists() or is_link_or_junction(nb) for nb in ownership_roots)
        ):
            try:
                owned.mkdir(mode=0o700, parents=True, exist_ok=True)
            except OSError as error:
                logger.warning("Failed to create agy conversation dir {}: {}", owned, error)
        if owned.is_dir():
            link_targets: list[Path] = [
                native_root / store / "brain" / cid
                for store in AGY_BRAIN_STORES
                if store == "antigravity-cli" or (native_root / store).is_dir()
            ]
            link_targets.extend(brain_root / cid for brain_root in extra_brains)
            for store_native in link_targets:
                if not store_native.exists() and not is_link_or_junction(store_native):
                    try:
                        store_native.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                        link_directory(store_native, owned)
                    except OSError as error:
                        logger.warning(
                            "Failed to link agy brain {} -> {}: {}", store_native, owned, error
                        )


def agy_member_conversations_dir(member_id_file: Path) -> Path:
    """Return `<session>/runtime/harnesses/agy/conversations/<member_stem>` owning `<uuid>/` trees."""
    return member_id_file.parent / "conversations" / member_id_file.stem


def snapshot_agy_active_conversation(
    member_id_file: Path,
    conversation_id: str | None = None,
) -> None:
    """Mirror only this member's active Antigravity conversation and its active subagents."""
    session_root = member_id_file.parent.resolve().parent.parent.parent
    if not owns_native_harness_storage(session_root):
        return
    agy_dir, all_ids, _ = _collect_owned_agy_conversation_ids(
        member_id_file,
        conversation_id,
        active_only=True,
    )
    if all_ids:
        mirror_agy_conversation_ids(member_id_file, agy_dir, all_ids)


def snapshot_agy_member_conversations(
    member_id_file: Path,
    *conversation_ids: str | None,
    resolved_agy_dir: Path | None = None,
    native_root: Path | None = None,
    extra_brains: tuple[Path, ...] | None = None,
    foreign_ids: Collection[str] | None = None,
    owns_native: bool | None = None,
) -> bool:
    """Mirror unlinked native `brain/<uuid>` root and subagent logs into `<session>/runtime/harnesses/agy/`."""
    try:
        agy_dir, all_ids, _ = _collect_owned_agy_conversation_ids(
            member_id_file,
            *conversation_ids,
            include_scopes=True,
            strict=True,
            resolved_agy_dir=resolved_agy_dir,
            foreign_ids=foreign_ids,
        )
    except OSError as error:
        logger.warning(
            "Failed to read Antigravity member bindings for {}: {}",
            member_id_file,
            error,
        )
        return False
    if all_ids:
        return mirror_agy_conversation_ids(
            member_id_file,
            agy_dir,
            all_ids,
            native_root=native_root,
            extra_brains=extra_brains,
            foreign_ids=foreign_ids,
            owns_native=owns_native,
        )
    return True


def read_agy_foreign_host_ids(agy_directory: Path) -> set[str]:
    """Read host-owned `conversation_id`s recorded during same-machine session relocation."""
    marker = agy_directory / ".foreign-host-ids"
    try:
        st = marker.stat()
        sig: tuple[int, int, int] | None = (st.st_ino, st.st_mtime_ns, st.st_size)
    except OSError:
        sig = None
    with _AGY_FOREIGN_IDS_CACHE_LOCK:
        cached = _AGY_FOREIGN_IDS_CACHE.get(marker)
        if cached is not None and cached[0] == sig:
            _AGY_FOREIGN_IDS_CACHE.move_to_end(marker)
            return set(cached[1])
    loaded = frozenset(read_unique_lines(marker)) if sig is not None else frozenset()
    with _AGY_FOREIGN_IDS_CACHE_LOCK:
        _AGY_FOREIGN_IDS_CACHE[marker] = (sig, loaded)
        _AGY_FOREIGN_IDS_CACHE.move_to_end(marker)
        while len(_AGY_FOREIGN_IDS_CACHE) > 256:
            _AGY_FOREIGN_IDS_CACHE.popitem(last=False)
    return set(loaded)


def can_use_native_agy_brain(
    conversation_id: str,
    native_brain: Path,
    *,
    agy_dir: Path | None,
    foreign_ids: Collection[str] | None = None,
    owns_native: bool | None = None,
) -> bool:
    """Return whether `native_brain` belongs to `agy_dir` rather than another session on this host."""
    if agy_dir is None:
        return True
    resolved_agy_dir = agy_dir if (foreign_ids is not None and owns_native is not None) else agy_dir.resolve()
    effective_foreign = (
        foreign_ids if foreign_ids is not None else read_agy_foreign_host_ids(resolved_agy_dir)
    )
    if conversation_id in effective_foreign:
        return False
    if is_link_or_junction(native_brain):
        try:
            return native_brain.resolve(strict=True).is_relative_to(resolved_agy_dir)
        except OSError:
            return False
    if owns_native is not None:
        return owns_native
    return owns_native_harness_storage(resolved_agy_dir.parent.parent.parent)


def is_agy_brain_owned_outside_workflow(
    conversation_id: str,
    resolved_workflow: Path,
    native_root: Path,
    *,
    foreign_host_ids: Collection[str] = (),
) -> bool:
    """Return whether `~/.gemini/*/brain/<conversation_id>` or isolated profile brains belong to another live workflow."""
    if conversation_id in foreign_host_ids:
        return True
    candidate_roots: list[Path] = [
        *(native_root / store_name for store_name in AGY_BRAIN_STORES),
        *iter_agy_profile_store_roots(),
    ]
    for store_root in candidate_roots:
        native_brain = store_root / "brain" / conversation_id
        if is_link_or_junction(native_brain) and native_brain.exists():
            with suppress(OSError):
                if not native_brain.resolve(strict=True).is_relative_to(resolved_workflow):
                    return True
    return False


def remove_agy_workflow_storage(workflow_directory: Path, agy_directory: Path) -> None:
    """Delete `.db`/`.pb` conversation stores, `brain/<uuid>` trees, summaries, and `frsi_*` MCP caches."""
    from forersi.agent_runtimes.antigravity.customizations import (
        cleanup_agy_mcp_server_caches,
        ensure_agy_mcp_server_name,
    )
    from forersi.agent_runtimes.antigravity.ephemeral import delete_agy_conversations
    from forersi.agent_runtimes.usage.store import decode_member_entry

    if not owns_native_harness_storage(workflow_directory):
        return
    native_root = resolve_host_home() / ".gemini"
    session_ids = extract_retired_agy_conversation_ids(workflow_directory)
    for record in agy_directory.glob("member-*.id"):
        with suppress(OSError):
            if uid := _normalize_uuid(record.read_text(encoding="utf-8")):
                session_ids.add(uid)
    for history_record in agy_directory.glob("member-*.history-ids"):
        session_ids.update(_normalize_owned_uuids(read_unique_lines(history_record)))
    if (conv_root := agy_directory / "conversations").is_dir():
        session_ids.update(_normalize_owned_uuids(entry.name for entry in conv_root.glob("*/*")))

    resolved_workflow = workflow_directory.resolve()
    foreign_ids = read_agy_foreign_host_ids(agy_directory)
    owned_session_ids = {
        cid
        for cid in session_ids
        if not is_agy_brain_owned_outside_workflow(
            cid, resolved_workflow, native_root, foreign_host_ids=foreign_ids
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
    from forersi.agent_runtimes.isolation import remove_isolated_agy_workflow_homes

    remove_isolated_agy_workflow_homes(resolved_workflow)


def snapshot_agy_portable_storage(
    agy_directory: Path,
    *,
    member_stems: Collection[str] | None = None,
) -> bool:
    """Mirror unlinked `~/.gemini/*/brain/<uuid>` root and subagent logs into `agy_directory`.

    When `member_stems` is supplied, only mirrors the specified dirty member stems instead of
    walking every seat in `agy_directory`. Pre-computes host-level brain roots, foreign host IDs,
    and ownership once per pass so multi-seat scans avoid O(seats * profiles) stat storms.
    """
    from forersi.agent_runtimes.usage.store import decode_member_entry, encode_member_stem

    if not agy_directory.is_dir():
        return True
    resolved_agy_dir = agy_directory.resolve()
    owns_native = owns_native_harness_storage(resolved_agy_dir.parent.parent.parent)
    if not owns_native:
        return True

    target_stems: list[str]
    if member_stems is not None:
        target_stems = sorted({s.strip() for s in member_stems if s and s.strip()})
        if not target_stems:
            return True
    else:
        discovered_stems: set[str] = set()
        try:
            for entry in resolved_agy_dir.iterdir():
                if (
                    entry.is_file()
                    and (parsed := decode_member_entry(entry.name)) is not None
                    and parsed[2]
                    and (parsed[2] in ("id", "history-ids") or parsed[2].endswith(".id"))
                ):
                    discovered_stems.add(encode_member_stem(parsed[0], parsed[1]))
        except OSError as error:
            logger.warning("Failed to list agy storage directory {}: {}", resolved_agy_dir, error)
            return False
        target_stems = sorted(discovered_stems)
        if not target_stems:
            return True

    native_root = resolve_host_home() / ".gemini"
    extra_brains = iter_unlinked_agy_profile_brain_dirs()
    foreign_ids = frozenset(_normalize_owned_uuids(read_agy_foreign_host_ids(resolved_agy_dir)))

    all_ok = True
    for stem in target_stems:
        if not snapshot_agy_member_conversations(
            resolved_agy_dir / f"{stem}.id",
            resolved_agy_dir=resolved_agy_dir,
            native_root=native_root,
            extra_brains=extra_brains,
            foreign_ids=foreign_ids,
            owns_native=owns_native,
        ):
            all_ok = False
    return all_ok


def reconcile_agy_relocated_storage(workflow_directory: Path, agy_directory: Path) -> bool:
    """Link relocated `conversations/<member>/<uuid>` trees and archive missing or foreign IDs."""
    from forersi.agent_runtimes.antigravity.telemetry.usage import discover_agy_descendant_ids

    if not agy_directory.is_dir():
        return True
    resolved_workflow = workflow_directory.resolve()
    native_root = resolve_host_home() / ".gemini"
    all_ok = True
    try:
        foreign_ids = read_agy_foreign_host_ids(agy_directory)
    except OSError as error:
        logger.warning("Failed to read agy foreign-host IDs in {}: {}", agy_directory, error)
        return False
    try:
        (agy_directory / "mcp-name").unlink(missing_ok=True)
        for member_mcp_file in agy_directory.glob("member-*.mcp-name"):
            member_mcp_file.unlink(missing_ok=True)
        for member_add_dirs_file in agy_directory.glob("member-*.add-dirs.json"):
            member_add_dirs_file.unlink(missing_ok=True)
    except OSError as error:
        logger.warning(
            "Failed to clean relocated agy MCP cache markers in {}: {}", agy_directory, error
        )
        all_ok = False

    extra_stores = iter_agy_profile_store_roots()

    def mark_if_foreign_live_brain(cid: str) -> None:
        for store_root in (*(native_root / s for s in AGY_BRAIN_STORES), *extra_stores):
            native_brain = store_root / "brain" / cid
            if native_brain.exists():
                with suppress(OSError):
                    if not native_brain.resolve(strict=True).is_relative_to(resolved_workflow):
                        foreign_ids.add(cid)

    owned_conversations: list[tuple[str, Path]] = []
    if (conv_root := agy_directory / "conversations").is_dir():
        try:
            for owned_conv in sorted(conv_root.glob("member-*/*")):
                if owned_conv.is_dir() and (uid := _normalize_uuid(owned_conv.name)):
                    mark_if_foreign_live_brain(uid)
                    owned_conversations.append((uid, owned_conv))
        except OSError as error:
            logger.warning("Failed to scan agy conversations under {}: {}", conv_root, error)
            all_ok = False

    conv_stores = [
        *(native_root / s / "conversations" for s in AGY_BRAIN_STORES),
        *(store_root / "conversations" for store_root in extra_stores),
    ]
    for id_file in sorted(agy_directory.glob("member-*.id")):
        try:
            cid = id_file.read_text(encoding="utf-8").strip()
        except OSError as error:
            logger.warning("Failed to read agy id {}: {}", id_file, error)
            all_ok = False
            continue
        if not cid:
            continue
        mark_if_foreign_live_brain(cid)
        has_local_db = any(
            (sp / f"{cid}{sfx}").is_file() for sp in conv_stores for sfx in (".db", ".pb")
        )
        if has_local_db and not is_agy_brain_owned_outside_workflow(
            cid, resolved_workflow, native_root, foreign_host_ids=foreign_ids
        ):
            continue
        member_stem = id_file.name.split(".scope-", 1)[0].removesuffix(".id")
        try:
            append_unique_lines(agy_directory / f"{member_stem}.history-ids", (cid,))
            id_file.unlink(missing_ok=True)
        except OSError as error:
            logger.warning("Failed to archive agy id {}: {}", id_file, error)
            all_ok = False

    seed_roots: list[str] = []
    for id_entry in sorted(agy_directory.glob("member-*.id")):
        with suppress(OSError):
            if uid := _normalize_uuid(id_entry.read_text(encoding="utf-8")):
                seed_roots.append(uid)
    for history_record in sorted(agy_directory.glob("member-*.history-ids")):
        try:
            history_ids = read_unique_lines(history_record)
        except OSError as error:
            logger.warning("Failed to read agy history record {}: {}", history_record, error)
            all_ok = False
            continue
        for uid in _normalize_owned_uuids(history_ids):
            mark_if_foreign_live_brain(uid)
            seed_roots.append(uid)
    for retired_id in extract_retired_agy_conversation_ids(workflow_directory):
        mark_if_foreign_live_brain(retired_id)
    for sub_id in _normalize_owned_uuids(
        discover_agy_descendant_ids(seed_roots, agy_dir=agy_directory)
    ):
        mark_if_foreign_live_brain(sub_id)

    if foreign_ids:
        try:
            write_private_text(
                agy_directory / ".foreign-host-ids", "\n".join(sorted(foreign_ids)) + "\n"
            )
        except OSError as error:
            logger.warning("Failed to record agy foreign host IDs in {}: {}", agy_directory, error)
            all_ok = False

    for uid, owned_conv in owned_conversations:
        if uid in foreign_ids:
            continue
        relink_roots: list[Path] = [
            native_root / store_name
            for store_name in AGY_BRAIN_STORES
            if store_name == "antigravity-cli" or (native_root / store_name).is_dir()
        ]
        relink_roots.extend(extra_stores)
        for store_root in relink_roots:
            native_brain = store_root / "brain" / uid
            if is_link_or_junction(native_brain) and not native_brain.exists():
                remove_agy_brain_entry(native_brain)
            if not native_brain.exists() and not is_link_or_junction(native_brain):
                try:
                    native_brain.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                    link_directory(native_brain, owned_conv)
                except OSError as error:
                    logger.warning(
                        "Failed to link relocated agy brain {} -> {}: {}",
                        native_brain,
                        owned_conv,
                        error,
                    )
                    all_ok = False
    return all_ok


def remove_agy_brain_entry(brain_entry: Path) -> None:
    """Remove a native `brain/<uuid>` symlink, Windows junction, or directory cleanly."""
    if is_link_or_junction(brain_entry):
        unlink_link_or_junction(brain_entry)
    elif brain_entry.exists():
        remove_directory_tree(brain_entry, ignore_errors=True)


def purge_agy_unsettled_conversation(
    member_id_file: Path,
    conversation_id: str | None,
) -> bool:
    """Delete a zero-progress Turn-1 `conversations/<member>/<uuid>` stub, links, and store rows."""
    from forersi.agent_runtimes.antigravity.ephemeral import delete_agy_conversations

    if not conversation_id or not conversation_id.strip():
        return False
    try:
        valid_uuid = str(UUID(conversation_id.strip()))
    except ValueError:
        return False
    agy_dir = member_id_file.parent.resolve()
    history_ids_file = member_id_file.with_suffix(".history-ids")
    if history_ids_file.is_file() and valid_uuid in _normalize_owned_uuids(
        read_unique_lines(history_ids_file)
    ):
        return False
    session_root = agy_dir.parent.parent.parent.resolve()
    native_root = resolve_host_home() / ".gemini"
    if not owns_native_harness_storage(session_root) or is_agy_brain_owned_outside_workflow(
        valid_uuid,
        session_root,
        native_root,
        foreign_host_ids=read_agy_foreign_host_ids(agy_dir),
    ):
        return False
    member_conv_root = agy_member_conversations_dir(member_id_file)
    owned = member_conv_root / valid_uuid
    candidate_stores = [
        *(native_root / store_name for store_name in AGY_BRAIN_STORES),
        *iter_agy_profile_store_roots(),
    ]
    removed = owned.exists() or is_link_or_junction(owned)
    if not removed:
        for st_root in candidate_stores:
            brain_cand = st_root / "brain" / valid_uuid
            if (
                brain_cand.exists()
                or is_link_or_junction(brain_cand)
                or any(
                    (st_root / "conversations" / f"{valid_uuid}{sfx}").is_file()
                    for sfx in (".pb", ".db", ".db-wal", ".db-shm")
                )
            ):
                removed = True
                break
    delete_agy_conversations((valid_uuid,), agy_dir=agy_dir)
    if owned.exists() or is_link_or_junction(owned):
        remove_agy_brain_entry(owned)
        removed = True
    try:
        if member_conv_root.is_dir() and not any(member_conv_root.iterdir()):
            member_conv_root.rmdir()
    except OSError as error:
        logger.debug("Failed to remove empty agy member conv dir {}: {}", member_conv_root, error)
    return removed


def mirror_agy_brain_logs(native_brain: Path, owned_brain: Path) -> bool:
    """Non-destructively mirror `transcript*.jsonl` from an unlinked `native_brain` into `owned_brain`."""
    from forersi.agent_runtimes.usage.store import mirror_transcript_file

    native_logs = native_brain / ".system_generated" / "logs"
    if not native_logs.is_dir():
        return True
    owned_logs = owned_brain / ".system_generated" / "logs"
    try:
        owned_logs.mkdir(mode=0o700, parents=True, exist_ok=True)
        for log_file in sorted(native_logs.glob("transcript*.jsonl")):
            if log_file.is_file() and not log_file.is_symlink():
                mirror_transcript_file(log_file, owned_logs / log_file.name)
        return True
    except OSError as error:
        logger.warning(
            "Failed to mirror agy brain logs {} -> {}: {}", native_logs, owned_logs, error
        )
        return False


def mirror_agy_conversation_ids(
    member_id_file: Path,
    agy_dir: Path,
    conversation_ids: list[str],
    *,
    native_root: Path | None = None,
    extra_brains: tuple[Path, ...] | None = None,
    foreign_ids: Collection[str] | None = None,
    owns_native: bool | None = None,
) -> bool:
    """Mirror unlinked native `brain/<uuid>` logs for `conversation_ids` into workflow storage."""
    member_conv_root = agy_member_conversations_dir(member_id_file)
    resolved_native_root = native_root if native_root is not None else (resolve_host_home() / ".gemini")
    resolved_extra_brains = (
        extra_brains if extra_brains is not None else iter_unlinked_agy_profile_brain_dirs()
    )
    resolved_foreign = (
        foreign_ids if foreign_ids is not None else read_agy_foreign_host_ids(agy_dir)
    )
    resolved_owns = (
        owns_native
        if owns_native is not None
        else owns_native_harness_storage(agy_dir.parent.parent.parent)
    )
    if not resolved_owns:
        return True
    brain_roots = (
        *(resolved_native_root / store / "brain" for store in AGY_BRAIN_STORES),
        *resolved_extra_brains,
    )
    existing_brain_roots = tuple(root for root in brain_roots if root.is_dir())
    if not existing_brain_roots:
        return True

    all_ok = True
    for cid in conversation_ids:
        if cid in resolved_foreign:
            continue
        owned = member_conv_root / cid
        for brain_root in existing_brain_roots:
            native = brain_root / cid
            if (
                not is_link_or_junction(native)
                and native.is_dir()
                and can_use_native_agy_brain(
                    cid,
                    native,
                    agy_dir=agy_dir,
                    foreign_ids=resolved_foreign,
                    owns_native=resolved_owns,
                )
                and not mirror_agy_brain_logs(native, owned)
            ):
                all_ok = False
    return all_ok


def extract_retired_agy_conversation_ids(workflow_directory: Path) -> set[str]:
    """Extract normalized Antigravity conversation UUIDs from `checkpoint.json` `retired_records`."""
    from forersi.agent_runtimes.usage.store import read_checkpoint_retired_records

    retired_ids: set[str] = set()
    for raw_paths in read_checkpoint_retired_records(workflow_directory).values():
        for raw_path in raw_paths:
            parts = Path(raw_path).parts
            for marker, offset in (("brain", 1), ("conversations", 2)):
                if (
                    marker in parts
                    and (idx := parts.index(marker)) + offset < len(parts)
                    and (uid := _normalize_uuid(parts[idx + offset]))
                ):
                    retired_ids.add(uid)
    return retired_ids
