# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-track knowledge-package discovery, five-tier resolution, subtopic slicing, and snapshotting.

Supports public and private flat 9-section knowledge packages across five priority tiers alongside
each session's writable `<session>/knowledge/` directory:
- Any directory containing a flat root `index.md` + `<category>/<slug>.md` articles is treated
  as a leaf knowledge package and verified via `validate_knowledge_tree(..., source="builtin")`.
- Passing `<pkg>/<category>` mounts the `<pkg>` package snapshot once (preserving cross-category
  `../<other>/<slug>.md` links on disk) while recording `subtopic="<category>"` so specific seats
  focus directly on their assigned subtopic slice.
- Specs resolve in strict five-tier priority order:
    1. Explicit filesystem path (`./my-kb`, `../my-kb`, `/abs/path/to/kb`)
    2. Workspace / repository private `local/knowledge/<pkg>` (Git-ignored)
    3. Workspace / repository public `knowledge/<pkg>` (when distinct from packaged built-ins)
    4. User-level `~/.config/forersi/knowledge/<pkg>` (`user_config_dir() / "knowledge"`)
    5. Packaged built-in `knowledge/<pkg>` (source checkout or wheel `share/forersi/knowledge/`)
- Active sessions snapshot mounted packages into `<session>/runtime/knowledge/<slug>/` with
  `<session>/runtime/knowledge/manifest.json` so detached hosts, `forersi resume`, relocated
  directories, `--ssh` delta mirrors, `--reference` continuations, offline `Work progress` TUI,
  and `report.md` stay self-contained without dangling external links.
"""

from __future__ import annotations

import functools
import importlib.metadata
import json
import os
import re
import shutil
import sys
import sysconfig
from collections.abc import Iterable, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from forersi.config import WorkflowConfig, user_config_dir
from forersi.sessions.location import resolve_enclosing_git_root
from forersi.utils.paths import (
    exclusive_file_lock,
    remove_directory_tree,
    safe_expanduser,
    write_private_text,
)
from forersi.workflow_runtimes.knowledge.store import (
    IGNORED_KNOWLEDGE_ASSET_NAMES,
    INDEX_FILENAME,
    KNOWLEDGE_DIR_NAME,
    KnowledgeEntry,
    copy_knowledge_tree,
    is_companion_overlay_only_dir,
    locate_public_knowledge_anchor,
    prune_shadowed_mounted_knowledge,
    read_snapshot_package_provenance,
    read_snapshot_shadowed_cards,
    resolve_sibling_local_overlay_dir,
    validate_companion_overlay_tree,
    validate_knowledge_tree,
)

__all__ = [
    "BUILTIN_KNOWLEDGE_DIR",
    "KNOWLEDGE_MANIFEST_FILENAME",
    "LOCAL_DIR_NAME",
    "PUBLIC_KNOWLEDGE_DIR_NAME",
    "SESSION_KNOWLEDGE_DIR_NAME",
    "KnowledgeOrigin",
    "KnowledgeOutputScope",
    "ResolvedKnowledge",
    "SessionKnowledgeAssembly",
    "SnapshottedKnowledge",
    "candidate_knowledge_roots",
    "discover_available_knowledge",
    "discover_unmounted_session_knowledge",
    "inherit_reference_session_knowledge",
    "initialize_session_knowledge",
    "is_knowledge_package_dir",
    "load_snapshotted_session_knowledge",
    "packaged_builtin_knowledge_roots",
    "parse_knowledge_slice_spec",
    "resolve_builtin_knowledge_dir",
    "resolve_knowledge_output_target",
    "resolve_knowledge_specs",
    "session_knowledge_manifest_path",
    "session_knowledge_snapshots_root",
    "snapshot_session_knowledge",
]

PUBLIC_KNOWLEDGE_DIR_NAME = KNOWLEDGE_DIR_NAME
LOCAL_DIR_NAME = "local"
SESSION_KNOWLEDGE_DIR_NAME = KNOWLEDGE_DIR_NAME
KNOWLEDGE_MANIFEST_FILENAME = "manifest.json"
BUILTIN_KNOWLEDGE_DIR = (Path(__file__).resolve().parents[4] / PUBLIC_KNOWLEDGE_DIR_NAME).resolve()

_SLUG_CLEAN_RE = re.compile(r"[^a-z0-9_-]+")
_CATEGORY_SEGMENT_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_SKIP_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "__pycache__",
        "node_modules",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        "templates",
    }
)

type KnowledgeOrigin = Literal["explicit", "local", "project", "user", "builtin"]
type KnowledgeOutputScope = KnowledgeOrigin | Literal["session"]

_ORIGIN_PRIORITY_RANK: dict[KnowledgeOrigin, int] = {
    "explicit": 0,
    "local": 1,
    "project": 2,
    "user": 3,
    "builtin": 4,
}


@dataclass(frozen=True, slots=True)
class ResolvedKnowledge:
    """One validated knowledge package (with optional `<category>` slice and `local/` overlays)."""

    slug: str
    name: str
    description: str
    entry_count: int
    source_directory: Path
    origin: KnowledgeOrigin
    subtopic: str | None = None
    overlay_directories: tuple[Path, ...] = ()
    local_overlay_files: tuple[str, ...] = ()
    shadowed_cards: tuple[str, ...] = ()

    @property
    def total_count(self) -> int:
        """Return total indexed 9-section articles in the underlying package."""
        return self.entry_count

    @property
    def spec_name(self) -> str:
        """Return `<name>/<subtopic>` when sliced, otherwise `<name>`."""
        return f"{self.name}/{self.subtopic}" if self.subtopic else self.name

    @property
    def focus_source_directory(self) -> Path:
        """Return `<source_directory>/<subtopic>` when sliced, else `source_directory`."""
        if self.subtopic:
            return (self.source_directory / self.subtopic).resolve()
        return self.source_directory


@dataclass(frozen=True, slots=True)
class SnapshottedKnowledge:
    """One read-only knowledge package materialized inside `<session>/runtime/knowledge/<slug>/`."""

    slug: str
    name: str
    description: str
    entry_count: int
    directory: Path
    origin: KnowledgeOrigin
    source_directory: str = ""
    local_overlay_files: tuple[str, ...] = ()
    shadowed_cards: tuple[str, ...] = ()

    @property
    def total_count(self) -> int:
        """Return total indexed 9-section articles inside the snapshotted package."""
        return self.entry_count

    @property
    def index_path(self) -> Path:
        """Return `<directory>/index.md` inside the session snapshot."""
        return self.directory / INDEX_FILENAME

    def shadowed_categories(self) -> tuple[str, ...]:
        """Return sorted category names previously present here before session overrides shadowed them."""
        cats: list[str] = []
        for rel in self.shadowed_cards:
            cat = rel.split("/", 1)[0].strip()
            if cat and _CATEGORY_SEGMENT_RE.match(cat) and cat not in cats:
                cats.append(cat)
        return tuple(sorted(cats))

    def available_categories(self) -> tuple[str, ...]:
        """Return sorted category directory names available inside `self.directory`."""
        if not self.directory.is_dir():
            return ()
        cats: list[str] = []
        with suppress(OSError):
            for child in sorted(self.directory.iterdir(), key=lambda p: p.name):
                if (
                    child.is_dir()
                    and not child.is_symlink()
                    and not child.name.startswith(".")
                    and child.name not in IGNORED_KNOWLEDGE_ASSET_NAMES
                    and _CATEGORY_SEGMENT_RE.match(child.name)
                ):
                    cats.append(child.name)
        return tuple(cats)

    def resolve_focus_directory(self, subtopic: str | None = None) -> Path:
        """Return `<directory>/<subtopic>` when `subtopic` is provided, else `self.directory`."""
        if not subtopic:
            return self.directory
        cleaned = subtopic.strip().strip("/")
        target = (self.directory / cleaned).resolve()
        if not target.is_relative_to(self.directory.resolve()) or not target.is_dir():
            raise ValueError(
                f"Knowledge subtopic {cleaned!r} does not exist under package {self.name!r} "
                f"(available categories: {list(self.available_categories())})."
            )
        return target


@dataclass(frozen=True, slots=True)
class SessionKnowledgeAssembly:
    """Resolved session knowledge snapshots plus custom knowledge directories for one workflow."""

    snapshots: tuple[SnapshottedKnowledge, ...]
    snapshots_root: Path
    custom_dirs: tuple[Path, ...]
    unsnapshotted_custom_dirs: tuple[Path, ...]


def session_knowledge_snapshots_root(session_directory: Path) -> Path:
    """Return `<session>/runtime/knowledge`."""
    return (
        session_directory.expanduser().resolve()
        / WorkflowConfig.RUNTIME_DIR_NAME
        / SESSION_KNOWLEDGE_DIR_NAME
    )


def session_knowledge_manifest_path(session_directory: Path) -> Path:
    """Return `<session>/runtime/knowledge/manifest.json`."""
    return session_knowledge_snapshots_root(session_directory) / KNOWLEDGE_MANIFEST_FILENAME


@functools.cache
def _packaged_knowledge_directory() -> Path | None:
    """Locate packaged `share/forersi/knowledge` via `importlib.metadata` across wheel installs."""
    with suppress(importlib.metadata.PackageNotFoundError, OSError):
        dist = importlib.metadata.distribution("forersi")
        marker = ("share", "forersi", PUBLIC_KNOWLEDGE_DIR_NAME)
        for entry in dist.files or ():
            parts = Path(str(entry)).parts
            for idx in range(len(parts) - len(marker) + 1):
                if parts[idx : idx + len(marker)] == marker:
                    located = Path(str(dist.locate_file(entry))).resolve()
                    tail_depth = len(parts) - (idx + len(marker))
                    kb_root = located.parents[tail_depth - 1] if tail_depth > 0 else located
                    if kb_root.is_dir():
                        return kb_root.resolve()
                    break
    return None


@functools.cache
def packaged_builtin_knowledge_roots() -> tuple[Path, ...]:
    """Locate packaged `knowledge/` across editable checkouts and wheel installs."""
    candidates: list[Path] = []
    if (
        BUILTIN_KNOWLEDGE_DIR.parent / "pyproject.toml"
    ).is_file() and BUILTIN_KNOWLEDGE_DIR.is_dir():
        candidates.append(BUILTIN_KNOWLEDGE_DIR)
    if packaged_dir := _packaged_knowledge_directory():
        candidates.append(packaged_dir)

    data_prefixes = {
        Path(sys.prefix),
        Path(sys.base_prefix),
        Path(sysconfig.get_path("data")),
    }
    for prefix in sorted(data_prefixes, key=str):
        installed = (prefix / "share" / "forersi" / PUBLIC_KNOWLEDGE_DIR_NAME).resolve()
        if installed.is_dir():
            candidates.append(installed)

    unique: list[Path] = []
    seen: set[Path] = set()
    for root in candidates:
        resolved = root.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(resolved)
    return tuple(unique)


def resolve_builtin_knowledge_dir(package_name: str) -> Path:
    """Resolve a built-in domain knowledge package directory (`general`, `inference`, `workflows`, etc.)."""
    cleaned = package_name.strip().strip("/\\")
    for root in packaged_builtin_knowledge_roots():
        candidate = (root / cleaned).resolve()
        if candidate.is_dir():
            return candidate
    return (BUILTIN_KNOWLEDGE_DIR / cleaned).resolve()


def candidate_knowledge_roots(
    working_directory: Path | None = None,
) -> list[tuple[KnowledgeOrigin, Path]]:
    """Return ordered `(origin, root_dir)` search roots (`local -> project -> user -> builtin`)."""
    cwd = (working_directory or Path.cwd()).expanduser().resolve()
    git_root = resolve_enclosing_git_root(cwd)
    builtin_roots = packaged_builtin_knowledge_roots()
    builtin_set = set(builtin_roots)
    repo_root_candidate = BUILTIN_KNOWLEDGE_DIR.parent
    source_repo_root = (
        repo_root_candidate if (repo_root_candidate / "pyproject.toml").is_file() else None
    )

    search_bases: list[Path] = []
    for base in (cwd, git_root, source_repo_root):
        if base is not None:
            resolved_base = base.resolve()
            if resolved_base not in search_bases:
                search_bases.append(resolved_base)

    project_bases: list[Path] = []
    for base in (cwd, git_root):
        if base is not None:
            resolved_base = base.resolve()
            if resolved_base not in project_bases:
                project_bases.append(resolved_base)

    ordered: list[tuple[KnowledgeOrigin, Path]] = []
    seen: set[Path] = set()

    def add_root(origin: KnowledgeOrigin, path: Path | None) -> None:
        if path is None or not path.is_dir():
            return
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            ordered.append((origin, resolved))

    for base in search_bases:
        add_root("local", base / LOCAL_DIR_NAME / PUBLIC_KNOWLEDGE_DIR_NAME)
    for base in project_bases:
        proj_kbs = (base / PUBLIC_KNOWLEDGE_DIR_NAME).resolve()
        if proj_kbs not in builtin_set:
            add_root("project", proj_kbs)
    add_root("user", user_config_dir() / PUBLIC_KNOWLEDGE_DIR_NAME)
    for builtin_root in builtin_roots:
        add_root("builtin", builtin_root)
    return ordered


def is_knowledge_package_dir(directory: Path) -> bool:
    """Return `True` when `directory` is a flat knowledge package root containing `index.md`."""
    if not directory.is_dir() or directory.is_symlink() or directory.parent.name == "templates":
        return False
    return (directory / INDEX_FILENAME).is_file() and not (directory / INDEX_FILENAME).is_symlink()


def parse_knowledge_slice_spec(raw_spec: str) -> tuple[str, str | None]:
    """Split `<pkg>` or `<pkg>/<category>` allocation specs into `(package_token, subtopic)`."""
    cleaned = raw_spec.strip().replace("\\", "/").strip("/")
    if not cleaned:
        raise ValueError("Knowledge specification cannot be empty.")
    if "/" not in cleaned:
        return cleaned, None
    pkg, rest = cleaned.split("/", 1)
    pkg = pkg.strip()
    rest = rest.strip("/")
    if not pkg or not rest or "/" in rest or not _CATEGORY_SEGMENT_RE.match(rest):
        raise ValueError(
            f"Invalid knowledge slice {raw_spec!r}; expected `<package>` or `<package>/<category>`."
        )
    return pkg, rest


def resolve_knowledge_specs(
    specs: Iterable[str | Path],
    *,
    working_directory: Path | None = None,
) -> tuple[ResolvedKnowledge, ...]:
    """Resolve CLI, workflow, or Coordinator knowledge specs (including `<pkg>/<category>` slices).

    Resolution flow:
        normalize & split comma/list specs
          --> Tier 1: explicit filesystem path (`./kb`, `/abs/kb`, or `<pkg>/<category>` subpath)
          --> Tiers 2..5: `local/knowledge/` -> `knowledge/` -> user config -> builtin
          --> leaf package (`<pkg>/index.md`) -> `validate_knowledge_tree`
          --> `<pkg>/<category>` subtopic slice -> validate `<pkg>` + verify `<category>` dir
          --> parent group folder -> deterministically expand all leaf packages beneath it
        [missing target, invalid tree, or cross-group bare-name ambiguity] --> raise `ValueError`
    """
    base_cwd = (working_directory or Path.cwd()).expanduser().resolve()
    roots = candidate_knowledge_roots(base_cwd)

    resolved_items: list[ResolvedKnowledge] = []
    seen_pairs: set[tuple[Path, str | None]] = set()
    dir_to_slug: dict[Path, str] = {}
    used_slugs: set[str] = set()

    for raw_spec in _iter_normalized_specs(specs):
        expanded = _resolve_single_spec(raw_spec, base_cwd=base_cwd, roots=roots)
        for origin, leaf_dir, preferred_name, subtopic in expanded:
            canonical_dir = leaf_dir.resolve()
            if (canonical_dir, subtopic) in seen_pairs:
                continue
            entry_count, description = _inspect_validated_knowledge_leaf(canonical_dir)
            if subtopic is not None:
                _validate_subtopic_dir(canonical_dir, subtopic, raw_spec=raw_spec)
            seen_pairs.add((canonical_dir, subtopic))

            snap_name, snap_origin, snap_overlays = read_snapshot_package_provenance(canonical_dir)
            is_existing_snapshot = snap_origin in (
                "explicit",
                "local",
                "project",
                "user",
                "builtin",
            )
            if is_existing_snapshot:
                assert snap_origin is not None
                origin = snap_origin
            snap_shadowed = (
                tuple(sorted(read_snapshot_shadowed_cards(canonical_dir)))
                if is_existing_snapshot
                else ()
            )
            clean_name = (
                preferred_name or snap_name or canonical_dir.name
            ).strip() or canonical_dir.name
            overlay_dirs = (
                ()
                if is_existing_snapshot
                else _discover_package_companion_overlays(
                    canonical_dir,
                    origin=origin,
                    base_cwd=base_cwd,
                    roots=roots,
                )
            )
            if canonical_dir in dir_to_slug:
                slug = dir_to_slug[canonical_dir]
            else:
                base_slug = _slugify_name(clean_name) or _slugify_name(canonical_dir.name) or "kb"
                slug = base_slug
                suffix = 2
                while slug in used_slugs:
                    slug = f"{base_slug}-{suffix}"
                    suffix += 1
                used_slugs.add(slug)
                dir_to_slug[canonical_dir] = slug

            resolved_items.append(
                ResolvedKnowledge(
                    slug=slug,
                    name=clean_name,
                    description=description,
                    entry_count=entry_count,
                    source_directory=canonical_dir,
                    origin=origin,
                    subtopic=subtopic,
                    overlay_directories=overlay_dirs,
                    local_overlay_files=tuple(sorted(snap_overlays)),
                    shadowed_cards=snap_shadowed,
                )
            )
    return tuple(resolved_items)


def discover_available_knowledge(
    *,
    working_directory: Path | None = None,
    origins: Sequence[KnowledgeOrigin] = ("local", "project", "user", "builtin"),
) -> tuple[ResolvedKnowledge, ...]:
    """Scan configured `knowledge/` roots for valid leaf knowledge packages without mutating disk."""
    base_cwd = (working_directory or Path.cwd()).expanduser().resolve()
    allowed_origins = set(origins)
    discovered: list[ResolvedKnowledge] = []
    seen_dirs: set[Path] = set()
    seen_names: set[str] = set()

    all_roots = candidate_knowledge_roots(base_cwd)
    for origin, root in all_roots:
        if origin not in allowed_origins:
            continue
        leaf_dirs: list[Path] = []
        with suppress(ValueError, OSError):
            leaf_dirs = _collect_leaf_knowledge_dirs(root, allow_empty=True)
        for leaf_dir in leaf_dirs:
            canonical_dir = leaf_dir.resolve()
            if canonical_dir in seen_dirs:
                continue
            try:
                entry_count, description = _inspect_validated_knowledge_leaf(canonical_dir)
                overlay_dirs = _discover_package_companion_overlays(
                    canonical_dir,
                    origin=origin,
                    base_cwd=base_cwd,
                    roots=all_roots,
                )
            except (OSError, UnicodeError, ValueError):
                continue
            seen_dirs.add(canonical_dir)
            clean_name = canonical_dir.name
            base_slug = _slugify_name(clean_name) or "kb"
            if base_slug in seen_names:
                rel_slug = _slugify_name(
                    canonical_dir.relative_to(root).as_posix().replace("/", "-")
                )
                slug = rel_slug if (rel_slug and rel_slug not in seen_names) else base_slug
                if slug in seen_names:
                    continue
            else:
                slug = base_slug
            seen_names.add(slug)
            discovered.append(
                ResolvedKnowledge(
                    slug=slug,
                    name=clean_name,
                    description=description,
                    entry_count=entry_count,
                    source_directory=canonical_dir,
                    origin=origin,
                    overlay_directories=overlay_dirs,
                )
            )
    return tuple(discovered)


_SESSION_OUTPUT_ALIASES: frozenset[str] = frozenset(
    {"session", "session/knowledge", "<session>/knowledge"}
)
type _WritableTierScope = Literal["local", "project", "user"]


def _is_windows_drive_or_unc(raw_text: str) -> bool:
    """Return `True` when `raw_text` carries a Windows drive prefix (`C:...`) or UNC root (`//...`)."""
    return raw_text.startswith(("//", "\\\\")) or (
        len(raw_text) >= 2 and raw_text[0].isalpha() and raw_text[1] == ":"
    )


def _normalize_scoped_knowledge_tail(
    raw_tail: str,
    *,
    scope_tag: _WritableTierScope,
    original_spec: str,
) -> str:
    """Validate and strip redundant tier prefixes (`local/knowledge/`, `knowledge/`, `./`) from a scoped tail."""
    stripped_tail = raw_tail.strip()
    if not stripped_tail or _is_windows_drive_or_unc(stripped_tail):
        raise ValueError(f"Invalid knowledge output target {original_spec!r}.")
    normalized = stripped_tail.replace("\\", "/")
    if normalized.startswith(("/", "~")) or ":" in normalized:
        raise ValueError(f"Invalid knowledge output target {original_spec!r}.")
    while normalized.startswith("./"):
        normalized = normalized[2:]
    normalized = normalized.strip("/")

    local_prefix = f"{LOCAL_DIR_NAME}/{PUBLIC_KNOWLEDGE_DIR_NAME}"
    public_prefix = PUBLIC_KNOWLEDGE_DIR_NAME
    if scope_tag == "local":
        if normalized == local_prefix or normalized.startswith(f"{local_prefix}/"):
            normalized = normalized[len(local_prefix) :].lstrip("/")
        elif normalized == public_prefix or normalized.startswith(f"{public_prefix}/"):
            normalized = normalized[len(public_prefix) :].lstrip("/")
    else:
        if normalized == local_prefix or normalized.startswith(f"{local_prefix}/"):
            raise ValueError(
                f"Knowledge output target {original_spec!r} uses a `{local_prefix}/` path that "
                f"conflicts with `output_scope={scope_tag!r}`."
            )
        if normalized == public_prefix or normalized.startswith(f"{public_prefix}/"):
            normalized = normalized[len(public_prefix) :].lstrip("/")

    parts = normalized.split("/") if normalized else []
    if (
        not normalized
        or _is_windows_drive_or_unc(normalized)
        or any(part in ("", ".", "..") for part in parts)
    ):
        raise ValueError(f"Invalid knowledge output target {original_spec!r}.")
    return normalized


def _resolve_contained_scoped_target(
    scope_root: Path,
    raw_tail: str,
    *,
    scope_tag: _WritableTierScope,
    original_spec: str,
) -> Path:
    """Resolve `raw_tail` strictly inside `scope_root` (rejecting root equality, traversal, and read-only targets)."""
    pkg_tail = _normalize_scoped_knowledge_tail(
        raw_tail,
        scope_tag=scope_tag,
        original_spec=original_spec,
    )
    resolved_root = scope_root.resolve()
    resolved_out = (resolved_root / pkg_tail).resolve()
    if resolved_out == resolved_root or not resolved_out.is_relative_to(resolved_root):
        raise ValueError(
            f"Knowledge output target {original_spec!r} escapes `{scope_tag}` root {resolved_root}."
        )
    _ensure_writable_knowledge_output(resolved_out)
    return resolved_out


def resolve_knowledge_output_target(
    target_spec: str | Path | None = None,
    *,
    output_scope: KnowledgeOutputScope | None = None,
    working_directory: Path | None = None,
    session_directory: Path | None = None,
) -> tuple[KnowledgeOutputScope, Path]:
    """Resolve a user-requested persistent or session knowledge output target across 5 scopes.

    Supported forms (never locking persistent output solely to `local/`):
        - Empty / `"session"` -> `("session", <session>/knowledge)` when `session_directory` is set
        - Explicit filesystem path (`./pkg`, `/abs/pkg`, `~/pkg`, `local/knowledge/<pkg>`,
          `knowledge/<pkg>`) -> `(classified_scope, resolved_dir)`
        - Scoped tier token (`local:<pkg>`, `project:<pkg>`, `user:<pkg>`) or explicit
          `output_scope` combined with `<pkg>` / `knowledge/<pkg>` / `local/knowledge/<pkg>`
        - Bare package name `<pkg>`: resolves to an existing writable package in
          `local/knowledge/<pkg>` -> project `knowledge/<pkg>` -> `~/.config/forersi/knowledge/<pkg>`
          when already present, otherwise creates under `<project_or_cwd>/local/knowledge/<pkg>`.
    """
    base_cwd = (working_directory or Path.cwd()).expanduser().resolve()
    git_root = resolve_enclosing_git_root(base_cwd)
    project_base = (git_root or base_cwd).resolve()
    raw = str(target_spec).strip() if target_spec is not None else ""
    sess_kb = (
        (session_directory.expanduser().resolve() / KNOWLEDGE_DIR_NAME).resolve()
        if session_directory is not None
        else None
    )

    if output_scope == "builtin" or raw.startswith("builtin:"):
        raise ValueError(
            "Cannot write to immutable `builtin` knowledge scope; use `project`, `local`, "
            "`user`, `explicit`, or `session`."
        )

    if raw in _SESSION_OUTPUT_ALIASES:
        if output_scope not in (None, "session"):
            raise ValueError(
                f"Knowledge output target {raw!r} conflicts with `output_scope={output_scope!r}`."
            )
        if sess_kb is None:
            raise ValueError(
                "Provide a target knowledge package or path (e.g. `local/knowledge/<pkg>`, "
                "`knowledge/<pkg>`, `~/.config/forersi/knowledge/<pkg>`, or `/path/to/pkg`)."
            )
        return ("session", sess_kb)

    if not raw:
        if output_scope in (None, "session"):
            if sess_kb is None:
                raise ValueError(
                    "Provide a target knowledge package or path (e.g. `local/knowledge/<pkg>`, "
                    "`knowledge/<pkg>`, `~/.config/forersi/knowledge/<pkg>`, or `/path/to/pkg`)."
                )
            return ("session", sess_kb)
        raise ValueError(
            f"Provide a knowledge package or path for `output_scope={output_scope!r}`."
        )

    tier_roots: dict[_WritableTierScope, Path] = {
        "local": (project_base / LOCAL_DIR_NAME / PUBLIC_KNOWLEDGE_DIR_NAME).resolve(),
        "project": (project_base / PUBLIC_KNOWLEDGE_DIR_NAME).resolve(),
        "user": (user_config_dir() / PUBLIC_KNOWLEDGE_DIR_NAME).resolve(),
    }

    prefixed_scope: _WritableTierScope | None = None
    prefixed_tail = ""
    for scope_tag in ("local", "project", "user"):
        prefix = f"{scope_tag}:"
        if raw.startswith(prefix):
            prefixed_scope = scope_tag
            prefixed_tail = raw[len(prefix) :]
            break

    if prefixed_scope is not None:
        if output_scope is not None and output_scope != prefixed_scope:
            raise ValueError(
                f"Knowledge output target {raw!r} conflicts with `output_scope={output_scope!r}`."
            )
        return (
            prefixed_scope,
            _resolve_contained_scoped_target(
                tier_roots[prefixed_scope],
                prefixed_tail,
                scope_tag=prefixed_scope,
                original_spec=raw,
            ),
        )

    expanded = safe_expanduser(raw)
    if expanded is None:
        raise ValueError(f"Invalid knowledge output target {raw!r}.")
    is_win_drive_or_unc = _is_windows_drive_or_unc(raw)
    if is_win_drive_or_unc and (os.name != "nt" or not expanded.is_absolute()):
        raise ValueError(f"Invalid knowledge output target {raw!r}.")
    is_explicit_abs_or_home = expanded.is_absolute() or raw.startswith(("~", "/", "\\"))

    if output_scope == "session":
        if sess_kb is None:
            raise ValueError("Cannot resolve `output_scope='session'` without a session directory.")
        cand_raw = (
            expanded.resolve() if expanded.is_absolute() else (base_cwd / expanded).resolve()
        )
        if cand_raw == sess_kb:
            return ("session", sess_kb)
        raise ValueError(
            f"Knowledge output target {raw!r} conflicts with `output_scope='session'` "
            f"(expected `{sess_kb}`)."
        )

    if output_scope in ("local", "project", "user"):
        scope_root = tier_roots[output_scope]
        if is_explicit_abs_or_home:
            resolved_out = expanded.resolve()
            if resolved_out == scope_root or not resolved_out.is_relative_to(scope_root):
                raise ValueError(
                    f"Explicit path {raw!r} ({resolved_out}) lies outside "
                    f"`output_scope={output_scope!r}` root {scope_root}."
                )
            _ensure_writable_knowledge_output(resolved_out)
            return (output_scope, resolved_out)
        return (
            output_scope,
            _resolve_contained_scoped_target(
                scope_root,
                raw,
                scope_tag=output_scope,
                original_spec=f"{output_scope}:{raw}",
            ),
        )

    if output_scope == "explicit":
        if ":" in raw and not (os.name == "nt" and expanded.is_absolute()):
            raise ValueError(f"Invalid explicit knowledge output path {raw!r}.")
        resolved_out = (
            expanded.resolve() if expanded.is_absolute() else (base_cwd / expanded).resolve()
        )
        if sess_kb is not None and resolved_out == sess_kb:
            raise ValueError(
                f"Knowledge output target {raw!r} points to the session knowledge directory; "
                "use `output_scope='session'` instead of `output_scope='explicit'`."
            )
        _ensure_writable_knowledge_output(resolved_out)
        return ("explicit", resolved_out)

    # Auto-detect scope (`output_scope is None`).
    if sess_kb is not None:
        cand_raw = (
            expanded.resolve() if expanded.is_absolute() else (base_cwd / expanded).resolve()
        )
        if cand_raw == sess_kb:
            return ("session", sess_kb)

    normalized = raw.replace("\\", "/")
    rel_no_dot = normalized
    while rel_no_dot.startswith("./"):
        rel_no_dot = rel_no_dot[2:]
    local_prefix = f"{LOCAL_DIR_NAME}/{PUBLIC_KNOWLEDGE_DIR_NAME}"
    public_prefix = PUBLIC_KNOWLEDGE_DIR_NAME

    if not is_explicit_abs_or_home:
        if rel_no_dot in (local_prefix, f"{local_prefix}/") or rel_no_dot.startswith(
            f"{local_prefix}/"
        ):
            return (
                "local",
                _resolve_contained_scoped_target(
                    tier_roots["local"],
                    rel_no_dot,
                    scope_tag="local",
                    original_spec=raw,
                ),
            )
        if (
            rel_no_dot == f"{public_prefix}/"
            or rel_no_dot.startswith(f"{public_prefix}/")
            or (rel_no_dot == public_prefix and raw.startswith("."))
        ):
            return (
                "project",
                _resolve_contained_scoped_target(
                    tier_roots["project"],
                    rel_no_dot,
                    scope_tag="project",
                    original_spec=raw,
                ),
            )

    looks_path = is_explicit_abs_or_home or raw.startswith(".") or "/" in normalized
    if looks_path:
        resolved_out = (
            expanded.resolve() if expanded.is_absolute() else (base_cwd / expanded).resolve()
        )
        _ensure_writable_knowledge_output(resolved_out)
        roots = candidate_knowledge_roots(base_cwd)
        return (_classify_explicit_origin(resolved_out, roots), resolved_out)

    # Bare `<pkg>` name: reuse existing writable package in `local -> project -> user`,
    # otherwise target `local/knowledge/<pkg>` under `project_base`.
    pkg_name = normalized.strip("/")
    if not pkg_name or ":" in pkg_name or ".." in Path(pkg_name).parts:
        raise ValueError(f"Invalid knowledge package name {raw!r}.")
    writable_candidates: tuple[tuple[KnowledgeOrigin, Path], ...] = (
        ("local", (tier_roots["local"] / pkg_name).resolve()),
        ("project", (tier_roots["project"] / pkg_name).resolve()),
        ("user", (tier_roots["user"] / pkg_name).resolve()),
    )
    for origin, cand in writable_candidates:
        if cand.is_dir() and _is_writable_knowledge_target(cand):
            return (origin, cand)
    default_local = writable_candidates[0][1]
    _ensure_writable_knowledge_output(default_local)
    return ("local", default_local)


def snapshot_session_knowledge(
    session_directory: Path,
    packages: Sequence[ResolvedKnowledge],
    *,
    additive: bool = True,
) -> tuple[SnapshottedKnowledge, ...]:
    """Copy resolved knowledge packages into `<session>/runtime/knowledge/<slug>/` + `manifest.json`."""
    root = session_knowledge_snapshots_root(session_directory)
    if not packages and (not additive or not root.is_dir()):
        return ()

    root.mkdir(mode=0o755, parents=True, exist_ok=True)
    with exclusive_file_lock(root / ".manifest.lock"):
        existing = load_snapshotted_session_knowledge(session_directory) if additive else ()
        if not packages and not existing:
            return ()

        if not additive:
            for child in list(root.iterdir()):
                if child.name == KNOWLEDGE_MANIFEST_FILENAME:
                    child.unlink(missing_ok=True)
                elif child.is_dir() and not child.is_symlink():
                    remove_directory_tree(child)

        by_slug: dict[str, SnapshottedKnowledge] = {item.slug: item for item in existing}
        by_source: dict[str, str] = {
            item.source_directory: item.slug for item in by_slug.values() if item.source_directory
        }
        by_name: dict[str, str] = {item.name.lower(): item.slug for item in by_slug.values()}

        for kb in packages:
            src_str = str(kb.source_directory.resolve())
            if kb.source_directory.resolve().parent == root.resolve() and kb.slug in by_slug:
                continue
            existing_slug_for_src = by_source.get(src_str)
            if existing_slug_for_src and existing_slug_for_src in by_slug:
                target_slug = existing_slug_for_src
            elif kb.name.lower() in by_name and kb.origin != "explicit":
                target_slug = by_name[kb.name.lower()]
            else:
                base_slug = kb.slug
                target_slug = base_slug
                suffix = 2
                while target_slug in by_slug:
                    target_slug = f"{base_slug}-{suffix}"
                    suffix += 1

            dest_dir = (root / target_slug).resolve()
            prior_snap = by_slug.get(target_slug)
            if additive and prior_snap is not None and kb.source_directory.resolve() != dest_dir:
                prior_rank = _ORIGIN_PRIORITY_RANK.get(prior_snap.origin, 4)
                new_rank = _ORIGIN_PRIORITY_RANK.get(kb.origin, 4)
                if new_rank > prior_rank or (
                    new_rank == prior_rank
                    and bool(prior_snap.local_overlay_files)
                    and not kb.overlay_directories
                    and not kb.local_overlay_files
                ):
                    continue
            in_place_reuse = kb.source_directory.resolve() == dest_dir
            overlay_relpaths: set[str] = set(kb.local_overlay_files)
            if prior_snap is not None and in_place_reuse:
                overlay_relpaths.update(prior_snap.local_overlay_files)
            if not in_place_reuse:
                copy_knowledge_tree(kb.source_directory, dest_dir)
                for overlay_dir in kb.overlay_directories:
                    overlay_relpaths.update(
                        _copy_companion_overlay_into_snapshot(overlay_dir, dest_dir)
                    )
            verified_overlay_relpaths = tuple(
                sorted(
                    rel
                    for rel in overlay_relpaths
                    if (dest_dir / rel).is_file() and not (dest_dir / rel).is_symlink()
                )
            )
            shadowed_relpaths: set[str] = set(kb.shadowed_cards)
            if prior_snap is not None and in_place_reuse:
                shadowed_relpaths.update(prior_snap.shadowed_cards)
            verified_shadowed_cards = tuple(
                sorted(rel for rel in shadowed_relpaths if rel and not (dest_dir / rel).exists())
            )
            snap = SnapshottedKnowledge(
                slug=target_slug,
                name=kb.name,
                description=kb.description,
                entry_count=kb.entry_count,
                directory=dest_dir,
                origin=kb.origin,
                source_directory=src_str,
                local_overlay_files=verified_overlay_relpaths,
                shadowed_cards=verified_shadowed_cards,
            )
            by_slug[target_slug] = snap
            by_source[src_str] = target_slug
            by_name[kb.name.lower()] = target_slug

        ordered = tuple(by_slug.values())
        manifest_payload = {
            "knowledge": [
                {
                    "slug": item.slug,
                    "name": item.name,
                    "description": item.description,
                    "entry_count": item.entry_count,
                    "origin": item.origin,
                    "source_directory": item.source_directory,
                    **(
                        {"local_overlay_files": list(item.local_overlay_files)}
                        if item.local_overlay_files
                        else {}
                    ),
                    **(
                        {"shadowed_cards": list(item.shadowed_cards)}
                        if item.shadowed_cards
                        else {}
                    ),
                }
                for item in ordered
            ]
        }
        manifest_path = root / KNOWLEDGE_MANIFEST_FILENAME
        write_private_text(
            manifest_path,
            json.dumps(manifest_payload, ensure_ascii=False, indent=2) + "\n",
        )
        with suppress(OSError):
            manifest_path.chmod(0o644)
        session_kb_index = (
            session_directory.expanduser().resolve() / KNOWLEDGE_DIR_NAME / INDEX_FILENAME
        )
        if session_kb_index.is_file() and prune_shadowed_mounted_knowledge(session_directory):
            return load_snapshotted_session_knowledge(session_directory)
        return ordered


def load_snapshotted_session_knowledge(
    session_directory: Path,
) -> tuple[SnapshottedKnowledge, ...]:
    """Load persisted `SnapshottedKnowledge` records from `<session>/runtime/knowledge/`."""
    root = session_knowledge_snapshots_root(session_directory)
    manifest_path = session_knowledge_manifest_path(session_directory)
    if not root.is_dir():
        return ()

    loaded: list[SnapshottedKnowledge] = []
    seen_slugs: set[str] = set()
    if manifest_path.is_file():
        try:
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            payload = None
        entries = payload.get("knowledge") if isinstance(payload, dict) else None
        if isinstance(entries, list):
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                slug = str(entry.get("slug") or "").strip()
                if not slug or slug in seen_slugs or "/" in slug or "\\" in slug:
                    continue
                kb_dir = (root / slug).resolve()
                if not is_knowledge_package_dir(kb_dir):
                    continue
                raw_origin = str(entry.get("origin") or "explicit").strip()
                origin: KnowledgeOrigin = (
                    raw_origin  # type: ignore[assignment]
                    if raw_origin in ("explicit", "local", "project", "user", "builtin")
                    else "explicit"
                )
                entry_n = entry.get("entry_count")
                desc = str(entry.get("description") or "").strip()
                if not isinstance(entry_n, int) or not desc:
                    with suppress(OSError, UnicodeError, ValueError):
                        entry_n, fallback_desc = _inspect_validated_knowledge_leaf(kb_dir)
                        desc = desc or fallback_desc
                raw_overlays = entry.get("local_overlay_files")
                overlay_files = (
                    tuple(
                        sorted(
                            {
                                str(rel).strip().strip("/")
                                for rel in raw_overlays
                                if isinstance(rel, str) and str(rel).strip()
                            }
                        )
                    )
                    if isinstance(raw_overlays, list)
                    else ()
                )
                raw_shadowed = entry.get("shadowed_cards")
                shadowed_cards = (
                    tuple(
                        sorted(
                            {
                                str(rel).strip().strip("/")
                                for rel in raw_shadowed
                                if isinstance(rel, str) and str(rel).strip()
                            }
                        )
                    )
                    if isinstance(raw_shadowed, list)
                    else ()
                )
                seen_slugs.add(slug)
                loaded.append(
                    SnapshottedKnowledge(
                        slug=slug,
                        name=str(entry.get("name") or slug).strip() or slug,
                        description=desc,
                        entry_count=int(entry_n) if isinstance(entry_n, int) else 0,
                        directory=kb_dir,
                        origin=origin,
                        source_directory=str(entry.get("source_directory") or "").strip(),
                        local_overlay_files=overlay_files,
                        shadowed_cards=shadowed_cards,
                    )
                )

    for child in sorted(root.iterdir()):
        if (
            child.name == KNOWLEDGE_MANIFEST_FILENAME
            or child.name in seen_slugs
            or not is_knowledge_package_dir(child)
        ):
            continue
        try:
            entry_n, desc = _inspect_validated_knowledge_leaf(child)
        except (OSError, UnicodeError, ValueError):
            continue
        seen_slugs.add(child.name)
        loaded.append(
            SnapshottedKnowledge(
                slug=child.name,
                name=child.name,
                description=desc,
                entry_count=entry_n,
                directory=child.resolve(),
                origin="explicit",
            )
        )
    return tuple(loaded)


def initialize_session_knowledge(
    session_directory: Path,
    *,
    declared_knowledge: Sequence[str | Path],
    declared_knowledge_dirs: Sequence[Path],
    config_knowledge: Sequence[str | Path],
    working_directory: Path,
    workflow_base_dir: Path,
) -> SessionKnowledgeAssembly:
    """Resolve workflow declarations, custom directories, and CLI `--knowledge` into session snapshots.

    Called by `BaseWorkflow.__init__`. Keeps existing resumed snapshots additive and preserves
    any non-package custom directories in `unsnapshotted_custom_dirs`.
    """
    existing_snapshots = load_snapshotted_session_knowledge(session_directory)
    has_existing = bool(existing_snapshots)
    existing_names = {
        *(snap.slug.lower() for snap in existing_snapshots),
        *(snap.name.lower() for snap in existing_snapshots),
    }
    existing_sources = {
        str(expanded_src.resolve())
        for snap in existing_snapshots
        if snap.source_directory
        and (expanded_src := safe_expanduser(snap.source_directory)) is not None
    }

    declared_specs_resolved: list[ResolvedKnowledge] = []
    for spec in declared_knowledge:
        declared_specs_resolved.extend(
            _resolve_declared_knowledge_spec(
                spec,
                working_directory=working_directory,
                workflow_base_dir=workflow_base_dir,
            )
        )
    default_builtin_dirs = {
        resolve_builtin_knowledge_dir(item.name).resolve() for item in declared_specs_resolved
    } | {item.source_directory.resolve() for item in declared_specs_resolved}

    custom_dirs: list[Path] = []
    custom_resolved: list[ResolvedKnowledge] = []
    unsnapshotted_custom: list[Path] = []
    for raw_dir in declared_knowledge_dirs:
        resolved_dir = Path(raw_dir).expanduser().resolve()
        if resolved_dir in default_builtin_dirs or resolved_dir in custom_dirs:
            continue
        custom_dirs.append(resolved_dir)
        if has_existing and (
            resolved_dir.name.lower() in existing_names or str(resolved_dir) in existing_sources
        ):
            continue
        if is_knowledge_package_dir(resolved_dir):
            try:
                custom_resolved.extend(
                    resolve_knowledge_specs((resolved_dir,), working_directory=workflow_base_dir)
                )
            except ValueError:
                unsnapshotted_custom.append(resolved_dir)
        elif resolved_dir.is_dir():
            unsnapshotted_custom.append(resolved_dir)

    default_to_snapshot = [
        item
        for item in (*custom_resolved, *declared_specs_resolved)
        if not has_existing
        or (
            item.slug.lower() not in existing_names
            and item.name.lower() not in existing_names
            and str(item.source_directory.resolve()) not in existing_sources
        )
    ]

    cli_resolved: list[ResolvedKnowledge] = []
    if config_knowledge:
        cli_resolved.extend(
            resolve_knowledge_specs(
                config_knowledge,
                working_directory=Path.cwd().resolve(),
            )
        )

    resolved_list = [*default_to_snapshot, *cli_resolved]
    snapshots_root = session_knowledge_snapshots_root(session_directory)
    if resolved_list:
        snapshots = snapshot_session_knowledge(
            session_directory,
            resolved_list,
            additive=has_existing,
        )
    elif has_existing:
        session_kb_index = (
            session_directory.expanduser().resolve() / KNOWLEDGE_DIR_NAME / INDEX_FILENAME
        )
        if session_kb_index.is_file() and snapshots_root.is_dir():
            with exclusive_file_lock(snapshots_root / ".manifest.lock"):
                prune_shadowed_mounted_knowledge(session_directory)
                snapshots = load_snapshotted_session_knowledge(session_directory)
        else:
            snapshots = existing_snapshots
    else:
        snapshots = ()
    return SessionKnowledgeAssembly(
        snapshots=snapshots,
        snapshots_root=snapshots_root,
        custom_dirs=tuple(custom_dirs),
        unsnapshotted_custom_dirs=tuple(unsnapshotted_custom),
    )


def discover_unmounted_session_knowledge(
    working_directory: Path,
    mounted_knowledge: Sequence[SnapshottedKnowledge],
    *,
    excluded_builtin_slugs: frozenset[str] = frozenset({"workflows"}),
) -> tuple[ResolvedKnowledge, ...]:
    """Return valid optional knowledge packages in `local/knowledge/` and `knowledge/` not yet mounted."""
    mounted_keys = {
        *(kb.slug.lower() for kb in mounted_knowledge),
        *(kb.name.lower() for kb in mounted_knowledge),
        *(
            str(Path(kb.source_directory).resolve())
            for kb in mounted_knowledge
            if kb.source_directory
        ),
    }
    discovered = discover_available_knowledge(working_directory=working_directory)
    return tuple(
        item
        for item in discovered
        if not (item.origin == "builtin" and item.slug.lower() in excluded_builtin_slugs)
        and item.slug.lower() not in mounted_keys
        and item.name.lower() not in mounted_keys
        and str(item.source_directory.resolve()) not in mounted_keys
    )


def inherit_reference_session_knowledge(
    session_directory: Path,
    reference_directories: Sequence[Path],
    mounted_knowledge: Sequence[SnapshottedKnowledge],
) -> tuple[SnapshottedKnowledge, ...] | None:
    """Additively snapshot knowledge packages from `--reference` sessions not already mounted.

    Returns the updated `SnapshottedKnowledge` tuple when new reference packages were snapshotted,
    or `None` when nothing changed or snapshot resolution failed safely.
    """
    existing_kb_keys = {
        *(kb.slug.lower() for kb in mounted_knowledge),
        *(kb.name.lower() for kb in mounted_knowledge),
        *(
            str(Path(kb.source_directory).resolve())
            for kb in mounted_knowledge
            if kb.source_directory
        ),
    }
    inherited_kbs: list[ResolvedKnowledge] = []
    for ref_dir in reference_directories:
        for snap_kb in load_snapshotted_session_knowledge(ref_dir):
            if (
                is_knowledge_package_dir(snap_kb.directory)
                and snap_kb.slug.lower() not in existing_kb_keys
                and snap_kb.name.lower() not in existing_kb_keys
            ):
                existing_kb_keys.add(snap_kb.slug.lower())
                existing_kb_keys.add(snap_kb.name.lower())
                inherited_kbs.append(
                    ResolvedKnowledge(
                        slug=snap_kb.slug,
                        name=snap_kb.name,
                        description=snap_kb.description,
                        entry_count=snap_kb.entry_count,
                        source_directory=snap_kb.directory,
                        origin=snap_kb.origin,
                        local_overlay_files=snap_kb.local_overlay_files,
                        shadowed_cards=snap_kb.shadowed_cards,
                    )
                )
    if not inherited_kbs:
        return None
    with suppress(OSError, ValueError):
        return snapshot_session_knowledge(
            session_directory,
            inherited_kbs,
            additive=True,
        )
    return None


# ------------------------------------------------------------------
# Private five-tier resolution, subtopic slicing, and summary helpers
# ------------------------------------------------------------------


def _iter_normalized_specs(specs: Iterable[str | Path]) -> list[str]:
    items: list[str] = []
    for raw in specs:
        if isinstance(raw, Path):
            text = str(raw).strip()
            if text:
                items.append(text)
            continue
        for piece in str(raw).split(","):
            cleaned = piece.strip()
            if cleaned:
                items.append(cleaned)
    return items


def _classify_explicit_origin(
    target_dir: Path,
    roots: Sequence[tuple[KnowledgeOrigin, Path]],
) -> KnowledgeOrigin:
    resolved = target_dir.resolve()
    for origin, root in roots:
        if resolved == root or resolved.is_relative_to(root):
            return origin
    return "explicit"


def _is_writable_knowledge_target(target_dir: Path) -> bool:
    """Reject writing into installed wheel `site-packages` / `share/forersi/knowledge` trees."""
    resolved = target_dir.resolve()
    for builtin_root in packaged_builtin_knowledge_roots():
        if resolved == builtin_root or resolved.is_relative_to(builtin_root):
            return (builtin_root.parent / "pyproject.toml").is_file()
    return True


def _ensure_writable_knowledge_output(target_dir: Path) -> None:
    if not _is_writable_knowledge_target(target_dir):
        raise ValueError(
            f"Refusing to write into immutable installed built-in knowledge directory {target_dir}; "
            "write to `local/knowledge/<pkg>`, a repository checkout `knowledge/<pkg>`, "
            "`~/.config/forersi/knowledge/<pkg>`, or an explicit writable path."
        )


def _validate_subtopic_dir(pkg_dir: Path, subtopic: str, *, raw_spec: str) -> Path:
    if not _CATEGORY_SEGMENT_RE.match(subtopic):
        raise ValueError(
            f"Invalid knowledge subtopic {subtopic!r} in {raw_spec!r}; expected lowercase kebab-case."
        )
    sub_dir = (pkg_dir / subtopic).resolve()
    if (
        not sub_dir.is_relative_to(pkg_dir.resolve())
        or not sub_dir.is_dir()
        or sub_dir.is_symlink()
    ):
        raise ValueError(
            f"Knowledge subtopic {subtopic!r} does not exist under package {pkg_dir.name!r} ({pkg_dir})."
        )
    return sub_dir


def _split_package_or_subtopic(
    candidate: Path,
    raw_spec: str,
) -> list[tuple[Path, str | None]]:
    """Resolve `candidate` as a leaf package, a `<pkg>/<category>` slice, or a group folder."""
    if candidate.is_file():
        if candidate.name == INDEX_FILENAME and is_knowledge_package_dir(candidate.parent):
            leaf = candidate.parent.resolve()
            validate_knowledge_tree(leaf, source="builtin")
            return [(leaf, None)]
        raise ValueError(
            f"Knowledge target {raw_spec!r} points to a file ({candidate}); pass a package directory."
        )
    if not candidate.is_dir():
        raise ValueError(f"Knowledge directory does not exist: {raw_spec!r} ({candidate}).")

    resolved = candidate.resolve()
    if is_knowledge_package_dir(resolved):
        _inspect_validated_knowledge_leaf(resolved)
        return [(resolved, None)]

    # Check if `candidate` is a `<category>` directory directly inside an enclosing knowledge package!
    parent = resolved.parent
    if is_knowledge_package_dir(parent):
        _inspect_validated_knowledge_leaf(parent)
        _validate_subtopic_dir(parent, resolved.name, raw_spec=raw_spec)
        return [(parent, resolved.name)]

    return [(leaf, None) for leaf in _collect_leaf_knowledge_dirs(resolved, raw_spec=raw_spec)]


def _resolve_single_spec(
    raw_spec: str,
    *,
    base_cwd: Path,
    roots: Sequence[tuple[KnowledgeOrigin, Path]],
) -> list[tuple[KnowledgeOrigin, Path, str | None, str | None]]:
    raw = raw_spec.strip()
    expanded_path = safe_expanduser(raw)
    if expanded_path is None:
        raise ValueError(f"Knowledge path does not exist: {raw_spec!r}.")
    looks_explicit = (
        expanded_path.is_absolute()
        or raw.startswith((".", "~", "/", "\\"))
        or (len(raw) >= 2 and raw[0].isalpha() and raw[1] == ":")
    )
    if looks_explicit:
        candidate = (
            expanded_path.resolve()
            if expanded_path.is_absolute()
            else (base_cwd / expanded_path).resolve()
        )
        if not candidate.exists():
            raise ValueError(f"Knowledge path does not exist: {raw_spec!r} ({candidate}).")
        return [
            (_classify_explicit_origin(d, roots), d, None, sub)
            for d, sub in _split_package_or_subtopic(candidate, raw_spec)
        ]

    normalized_rel = raw.replace("\\", "/").strip("/")
    if not normalized_rel or ".." in Path(normalized_rel).parts:
        candidate = (base_cwd / expanded_path).resolve()
        if candidate.exists():
            return [
                ("explicit", d, None, sub)
                for d, sub in _split_package_or_subtopic(candidate, raw_spec)
            ]
        raise ValueError(f"Invalid knowledge specification: {raw_spec!r}.")

    # Relative path with separator (`<pkg>/<category>` or `<group>/<pkg>` or explicit cwd subpath)
    if "/" in normalized_rel:
        cwd_candidate = (base_cwd / normalized_rel).resolve()
        if cwd_candidate.exists() and not any(
            cwd_candidate == root or cwd_candidate.is_relative_to(root) for _, root in roots
        ):
            return [
                ("explicit", d, None, sub)
                for d, sub in _split_package_or_subtopic(cwd_candidate, raw_spec)
            ]

        parts = normalized_rel.split("/")
        for origin, root in roots:
            if (
                origin == "local"
                and len(parts) >= 2
                and any(
                    (cand := (root / Path(*parts[:depth])).resolve()).is_relative_to(root)
                    and is_companion_overlay_only_dir(cand)
                    for depth in range(len(parts), 0, -1)
                )
            ):
                continue
            sub_target = (root / normalized_rel).resolve()
            if sub_target.is_dir() and sub_target.is_relative_to(root):
                items = _split_package_or_subtopic(sub_target, raw_spec)
                return [(origin, d, d.name if len(items) == 1 else None, sub) for d, sub in items]
            # If `<pkg>` exists in this higher-priority tier (`root / parts[0]`) as a valid package,
            # report a missing subtopic rather than silently falling through to a lower tier.
            if len(parts) == 2:
                pkg_cand = (root / parts[0]).resolve()
                if pkg_cand.is_relative_to(root) and is_knowledge_package_dir(pkg_cand):
                    _inspect_validated_knowledge_leaf(pkg_cand)
                    _validate_subtopic_dir(pkg_cand, parts[1], raw_spec=raw_spec)

        if cwd_candidate.exists():
            return [
                ("explicit", d, None, sub)
                for d, sub in _split_package_or_subtopic(cwd_candidate, raw_spec)
            ]
        searched = ", ".join(str(r) for _, r in roots) or str(base_cwd)
        raise ValueError(
            f"Knowledge package or subtopic {raw_spec!r} was not found under configured knowledge "
            f"directories ({searched})."
        )

    # Bare `<pkg>` name: search Tiers 2..5 (`local -> project -> user -> builtin`) in priority order.
    by_origin: list[tuple[KnowledgeOrigin, list[Path]]] = []
    for origin, root in roots:
        if by_origin and by_origin[-1][0] == origin:
            by_origin[-1][1].append(root)
        else:
            by_origin.append((origin, [root]))

    for origin, tier_roots in by_origin:
        for root in tier_roots:
            direct = (root / normalized_rel).resolve()
            if direct.is_dir() and direct.is_relative_to(root):
                if origin == "local" and is_companion_overlay_only_dir(direct):
                    continue
                items = _split_package_or_subtopic(direct, raw_spec)
                preferred = normalized_rel if len(items) == 1 and items[0][1] is None else None
                return [(origin, d, preferred, sub) for d, sub in items]

        nested_matches: list[tuple[Path, Path]] = []
        seen_nested: set[Path] = set()
        for root in tier_roots:
            for match_dir in _find_named_package_dirs_under_root(root, normalized_rel):
                resolved_match = match_dir.resolve()
                if resolved_match not in seen_nested:
                    seen_nested.add(resolved_match)
                    nested_matches.append((root, resolved_match))
        if len(nested_matches) > 1:
            choices = ", ".join(f"`{m.relative_to(r).as_posix()}`" for r, m in nested_matches)
            raise ValueError(
                f"Knowledge package name {raw_spec!r} is ambiguous across groups ({choices}); "
                f"pass `<group>/{normalized_rel}` or an explicit path."
            )
        if len(nested_matches) == 1:
            _, chosen = nested_matches[0]
            items = _split_package_or_subtopic(chosen, raw_spec)
            preferred = (
                normalized_rel if len(items) == 1 and chosen.name == normalized_rel else None
            )
            return [(origin, d, preferred, sub) for d, sub in items]

    root_paths = {r for _, r in roots}
    cwd_direct = (base_cwd / normalized_rel).resolve()
    if cwd_direct.exists() and cwd_direct not in root_paths:
        return [
            ("explicit", d, None, sub)
            for d, sub in _split_package_or_subtopic(cwd_direct, raw_spec)
        ]

    searched = ", ".join(str(r) for _, r in roots) or str(base_cwd)
    raise ValueError(
        f"Knowledge package {raw_spec!r} was not found under configured knowledge directories ({searched})."
    )


_BUILTIN_LEAF_SUMMARY_CACHE: dict[
    tuple[Path, int | None],
    tuple[int, str],
] = {}


def _collect_leaf_knowledge_dirs(
    root_dir: Path,
    *,
    raw_spec: str = "",
    allow_empty: bool = False,
) -> list[Path]:
    resolved_root = root_dir.resolve()
    if is_knowledge_package_dir(resolved_root):
        _inspect_validated_knowledge_leaf(resolved_root)
        return [resolved_root]

    leaves: list[Path] = []

    def walk(current: Path) -> None:
        try:
            children = sorted(current.iterdir(), key=lambda p: p.name)
        except OSError:
            return
        for child in children:
            if (
                not child.is_dir()
                or child.is_symlink()
                or child.name.startswith(".")
                or child.name in _SKIP_DIR_NAMES
            ):
                continue
            if is_knowledge_package_dir(child):
                resolved_leaf = child.resolve()
                _inspect_validated_knowledge_leaf(resolved_leaf)
                leaves.append(resolved_leaf)
            else:
                walk(child)

    walk(resolved_root)
    if not leaves and not allow_empty:
        label = raw_spec or str(resolved_root)
        raise ValueError(
            f"No valid knowledge package (containing `{INDEX_FILENAME}`) found under "
            f"{label!r} ({resolved_root})."
        )
    return sorted(leaves, key=lambda p: p.relative_to(resolved_root).as_posix())


def _find_named_package_dirs_under_root(root_dir: Path, target_name: str) -> list[Path]:
    resolved_root = root_dir.resolve()
    matches: list[Path] = []

    def walk(current: Path) -> None:
        try:
            children = sorted(current.iterdir(), key=lambda p: p.name)
        except OSError:
            return
        for child in children:
            if (
                not child.is_dir()
                or child.is_symlink()
                or child.name.startswith(".")
                or child.name in _SKIP_DIR_NAMES
            ):
                continue
            if child.name == target_name and is_knowledge_package_dir(child):
                matches.append(child.resolve())
            elif not is_knowledge_package_dir(child):
                walk(child)

    walk(resolved_root)
    return sorted(matches, key=lambda p: p.relative_to(resolved_root).as_posix())


def _stat_mtime_ns(path: Path) -> int | None:
    with suppress(OSError):
        return path.stat().st_mtime_ns
    return None


def _inspect_validated_knowledge_leaf(leaf_dir: Path) -> tuple[int, str]:
    resolved_leaf = leaf_dir.resolve()
    is_immutable_builtin = any(
        resolved_leaf.is_relative_to(b_root) for b_root in packaged_builtin_knowledge_roots()
    )
    cache_key: tuple[Path, int | None] | None = None
    if is_immutable_builtin:
        cache_key = (resolved_leaf, _stat_mtime_ns(resolved_leaf / INDEX_FILENAME))
        if (cached := _BUILTIN_LEAF_SUMMARY_CACHE.get(cache_key)) is not None:
            return cached

    entries: list[KnowledgeEntry] = validate_knowledge_tree(resolved_leaf, source="builtin")
    entry_count = len(entries)
    categories: list[str] = []
    for entry in entries:
        if entry.category_title not in categories:
            categories.append(entry.category_title)
    cat_preview = ", ".join(categories[:4])
    if len(categories) > 4:
        cat_preview = f"{cat_preview}, +{len(categories) - 4} more"

    noun = "article" if entry_count == 1 else "articles"
    counts_label = f"{entry_count} {noun}"
    description = f"{counts_label} ({cat_preview})" if cat_preview else counts_label
    summary = (entry_count, description)
    if cache_key is not None:
        _BUILTIN_LEAF_SUMMARY_CACHE[cache_key] = summary
    return summary


def _discover_package_companion_overlays(
    canonical_dir: Path,
    *,
    origin: KnowledgeOrigin,
    base_cwd: Path,
    roots: Sequence[tuple[KnowledgeOrigin, Path]],
) -> tuple[Path, ...]:
    """Discover and validate `local/knowledge/[<group>/]<pkg>/<cat>/<slug>/` overlays (low -> high priority)."""
    if origin not in ("explicit", "project", "builtin"):
        return ()
    sibling_ov = resolve_sibling_local_overlay_dir(canonical_dir)
    if origin == "explicit":
        if sibling_ov is None or sibling_ov == canonical_dir:
            return ()
        validate_companion_overlay_tree(sibling_ov, base_package_root=canonical_dir)
        return (sibling_ov,)

    anchor = locate_public_knowledge_anchor(canonical_dir)
    if anchor is None:
        return ()
    _, rel_parts = anchor

    if origin == "project":
        git_root = resolve_enclosing_git_root(base_cwd)
        scoped_local_roots: list[Path] = []
        for proj_base in (git_root, base_cwd):
            if proj_base is None:
                continue
            cand_root = (proj_base.resolve() / LOCAL_DIR_NAME / PUBLIC_KNOWLEDGE_DIR_NAME).resolve()
            if cand_root.is_dir() and cand_root not in scoped_local_roots:
                scoped_local_roots.append(cand_root)
    else:
        scoped_local_roots = [
            tier_root.resolve()
            for tier_origin, tier_root in reversed(roots)
            if tier_origin == "local"
        ]

    tier_candidates: list[Path] = []
    for local_root in scoped_local_roots:
        raw_cand = local_root / Path(*rel_parts)
        if is_companion_overlay_only_dir(raw_cand):
            resolved_cand = raw_cand.resolve()
            if resolved_cand != canonical_dir and resolved_cand not in tier_candidates:
                tier_candidates.append(resolved_cand)

    candidates: list[Path] = []
    if sibling_ov is not None and sibling_ov != canonical_dir and sibling_ov not in tier_candidates:
        candidates.append(sibling_ov)
    candidates.extend(tier_candidates)

    for ov_dir in candidates:
        validate_companion_overlay_tree(ov_dir, base_package_root=canonical_dir)
    return tuple(candidates)


def _copy_companion_overlay_into_snapshot(overlay_dir: Path, snapshot_pkg_dir: Path) -> set[str]:
    """Copy validated `local/knowledge/<pkg>/<cat>/<slug>/*` files into `snapshot_pkg_dir`."""
    overlay_map = validate_companion_overlay_tree(overlay_dir, base_package_root=snapshot_pkg_dir)
    copied_relpaths: set[str] = set()
    for card_key, files in overlay_map.items():
        card_src_root = (overlay_dir / card_key).resolve()
        card_dst_root = (snapshot_pkg_dir / card_key).resolve()
        for src_file in files:
            rel_inside_card = src_file.relative_to(card_src_root).as_posix()
            dst_file = (card_dst_root / rel_inside_card).resolve()
            dst_file.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
            shutil.copy2(src_file, dst_file, follow_symlinks=False)
            copied_relpaths.add(f"{card_key}/{rel_inside_card}")
    return copied_relpaths


def _slugify_name(raw: str) -> str:
    return _SLUG_CLEAN_RE.sub("-", raw.strip().lower()).strip("-_")


def _resolve_declared_knowledge_spec(
    spec: str | Path,
    *,
    working_directory: Path,
    workflow_base_dir: Path,
) -> tuple[ResolvedKnowledge, ...]:
    """Resolve a `cls.knowledge` spec against `working_directory`, falling back to `workflow_base_dir`."""
    raw = str(spec).strip()
    if raw.startswith("."):
        return resolve_knowledge_specs((spec,), working_directory=workflow_base_dir)
    try:
        return resolve_knowledge_specs((spec,), working_directory=working_directory)
    except ValueError:
        if workflow_base_dir != working_directory:
            return resolve_knowledge_specs((spec,), working_directory=workflow_base_dir)
        raise
