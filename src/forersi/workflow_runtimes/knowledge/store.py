# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Read-only single-track knowledge store, `<category>/<slug>.md` shadowing, and package discovery.

Owns the read-only `KnowledgeStore` view over `<session>/knowledge/` and snapshotted
`<session>/runtime/knowledge/<slug>/` packages, typed `manifest.json` provenance parsing,
visibility and sibling `local/knowledge/` overlay discovery, and companion-asset scanning with a
bounded thread-safe `(path, mtime_ns, size_bytes)` line-count LRU cache.

Never mutates disk on read or construction; index rebuilding, tree validation, and atomic
publication live in `publication.py`, while probe Python resolution and shell isolation live in
`probes.py`.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from forersi.utils.paths import read_json_object, safe_expanduser
from forersi.workflow_runtimes.knowledge.markdown import parse_knowledge_index_markdown

__all__ = [
    "IGNORED_KNOWLEDGE_ASSET_NAMES",
    "INDEX_FILENAME",
    "KNOWLEDGE_DIR_NAME",
    "LOCAL_OVERLAY_SNAPSHOT_PREFIX",
    "MAX_ASSET_FILE_BYTES",
    "CompanionAsset",
    "KnowledgeEntry",
    "KnowledgePackageOrigin",
    "KnowledgeStore",
    "KnowledgeTreeVisibility",
    "collect_companion_assets",
    "discover_effective_session_knowledge_roots",
    "discover_persisted_session_knowledge_roots",
    "is_companion_overlay_only_dir",
    "is_ignored_knowledge_asset_parts",
    "iter_knowledge_tree_paths",
    "list_knowledge_companion_directories",
    "list_knowledge_companion_files",
    "locate_public_knowledge_anchor",
    "read_indexed_entries",
    "read_snapshot_package_provenance",
    "read_snapshot_shadowed_cards",
    "resolve_knowledge_tree_visibility",
    "resolve_session_knowledge_directory",
    "resolve_sibling_local_overlay_dir",
    "resolve_sibling_local_overlay_path",
]

KNOWLEDGE_DIR_NAME = "knowledge"
INDEX_FILENAME = "index.md"
LOCAL_OVERLAY_SNAPSHOT_PREFIX = "@local/"
MAX_ASSET_FILE_BYTES = 2 * 1024 * 1024

IGNORED_KNOWLEDGE_ASSET_NAMES: frozenset[str] = frozenset(
    {".DS_Store", "__pycache__", ".mypy_cache", ".pytest_cache", ".ruff_cache"}
)

type _CompanionAssetOrigin = Literal["public", "local", "session"]
type _ManifestPackageOrigin = Literal["local", "project", "user", "builtin", "explicit"]
type KnowledgePackageOrigin = Literal[
    "session",
    "local",
    "project",
    "user",
    "builtin",
    "explicit",
]
type KnowledgeTreeVisibility = Literal["auto", "public", "private", "session"]


_VALID_MANIFEST_ORIGINS: frozenset[str] = frozenset(get_args(_ManifestPackageOrigin.__value__))


class _KnowledgeManifestEntry(BaseModel):
    """Typed boundary schema for one entry in `<session>/runtime/knowledge/manifest.json`."""

    model_config = ConfigDict(extra="ignore")

    slug: str = ""
    name: str | None = None
    origin: _ManifestPackageOrigin | None = None
    local_overlay_files: tuple[str, ...] = ()
    shadowed_cards: tuple[str, ...] = ()

    @field_validator("slug", mode="before")
    @classmethod
    def _coerce_slug(cls, value: object) -> str:
        return str(value).strip() if value is not None else ""

    @field_validator("name", mode="before")
    @classmethod
    def _coerce_name(cls, value: object) -> str | None:
        if value is None:
            return None
        return str(value).strip() or None

    @field_validator("origin", mode="before")
    @classmethod
    def _coerce_origin(cls, value: object) -> str | None:
        if isinstance(value, str) and (cleaned := value.strip()) in _VALID_MANIFEST_ORIGINS:
            return cleaned
        return None

    @field_validator("local_overlay_files", "shadowed_cards", mode="before")
    @classmethod
    def _coerce_rel_paths(cls, value: object) -> tuple[str, ...]:
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
            return ()
        return tuple(
            cleaned
            for item in value
            if isinstance(item, str) and (cleaned := item.strip().strip("/"))
        )


class _KnowledgeManifest(BaseModel):
    """Typed boundary schema for `<session>/runtime/knowledge/manifest.json`."""

    model_config = ConfigDict(extra="ignore")

    knowledge: tuple[_KnowledgeManifestEntry, ...] = Field(default_factory=tuple)

    @field_validator("knowledge", mode="before")
    @classmethod
    def _filter_mapping_entries(cls, value: object) -> list[object]:
        if not isinstance(value, list):
            return []
        return [item for item in value if isinstance(item, Mapping)]


@dataclass(frozen=True, slots=True)
class CompanionAsset:
    """Metadata, off-thread file stats, and containment root for one `<category>/<slug>/` file."""

    relative_path: str
    path: Path
    containment_root: Path
    origin: _CompanionAssetOrigin
    mtime_ns: int = 0
    size_bytes: int = 0
    line_count: int | None = 0


@dataclass(frozen=True, slots=True)
class KnowledgeEntry:
    """Metadata, resolved path, and pre-scanned companion assets for one 9-section article."""

    category: str
    category_title: str
    slug: str
    title: str
    summary: str
    path: Path
    source: Literal["session", "builtin"]
    package_name: str = ""
    package_origin: KnowledgePackageOrigin = "builtin"
    companion_assets: tuple[CompanionAsset, ...] = ()

    @property
    def relative_path(self) -> str:
        """Return `<category>/<slug>.md` relative to its knowledge package root."""
        return f"{self.category}/{self.slug}.md"

    @property
    def unique_key(self) -> str:
        """Return a collision-free disclosure key across session and multi-package entries."""
        scope = f"{self.source}:{self.package_name}" if self.package_name else self.source
        return f"{scope}:{self.relative_path}"

    @property
    def assets_directory(self) -> Path:
        """Return the optional companion `<category>/<slug>/` asset directory beside `self.path`."""
        return self.path.with_suffix("")


class KnowledgeStore:
    """Read-only view over `<session>/knowledge/` and mounted `<session>/runtime/knowledge/*` packages.

    Does not create directories on construction so inspecting saved or offline sessions never
    mutates disk. Published session cards under `<session>/knowledge/` logically shadow mounted
    package cards sharing the same `<category>/<slug>.md` key.
    """

    def __init__(
        self,
        session_directory: Path,
        *,
        directory: Path | None = None,
        package_roots: Sequence[Path] | None = None,
    ) -> None:
        """Bind `<session_directory>/knowledge` (or explicit `directory`) and read-only `package_roots`."""
        self.session_directory = session_directory.resolve()
        self.directory = (
            directory.resolve()
            if directory is not None
            else (self.session_directory / KNOWLEDGE_DIR_NAME)
        )
        resolved_roots = (
            discover_persisted_session_knowledge_roots(self.session_directory)
            if package_roots is None
            else package_roots
        )
        self.package_roots: tuple[Path, ...] = tuple(
            dict.fromkeys(Path(root).resolve() for root in resolved_roots)
        )

    @property
    def session_index_path(self) -> Path:
        """Return `<session>/knowledge/index.md`."""
        return self.directory / INDEX_FILENAME

    def active_package_index_paths(self) -> list[Path]:
        """Return mounted `<package_root>/index.md` paths with at least one unshadowed indexed article."""
        seen_relpaths = {entry.relative_path for entry in self.list_session()}
        active_paths: list[Path] = []
        for root in self.package_roots:
            has_unshadowed = False
            for entry in read_indexed_entries(root, source="builtin"):
                if entry.relative_path in seen_relpaths:
                    continue
                seen_relpaths.add(entry.relative_path)
                has_unshadowed = True
            if has_unshadowed:
                active_paths.append(root / INDEX_FILENAME)
        return active_paths

    def session_signature(self) -> tuple[tuple[str, int, int], ...]:
        """Return a deterministic `(rel_path, mtime_ns, size)` signature for `<session>/knowledge/`."""
        return _tree_signature(self.directory, prefix="session")

    def combined_signature(self) -> tuple[tuple[str, int, int], ...]:
        """Return a deterministic signature covering `<session>/knowledge/`, mounted packages, and local overlays."""
        rows: list[tuple[str, int, int]] = list(self.session_signature())
        seen_manifests: set[Path] = set()
        for root in self.package_roots:
            pkg = root.name
            rows.extend(_tree_signature(root, prefix=f"pkg:{pkg}"))
            manifest_file = root.parent / "manifest.json"
            if manifest_file not in seen_manifests:
                seen_manifests.add(manifest_file)
                with suppress(OSError):
                    if not manifest_file.is_symlink() and manifest_file.is_file():
                        st = manifest_file.stat()
                        rows.append((f"manifest:{root.parent.name}", st.st_mtime_ns, st.st_size))
            if overlay_dir := resolve_sibling_local_overlay_dir(root):
                rows.extend(_tree_signature(overlay_dir, prefix=f"overlay:{pkg}"))
        return tuple(rows)

    def list_session(self) -> list[KnowledgeEntry]:
        """Return published session `KnowledgeEntry` items from `<session>/knowledge/index.md`."""
        return read_indexed_entries(self.directory, source="session")

    def list_session_recent(self) -> list[KnowledgeEntry]:
        """Return published session cards ordered by newest file `mtime_ns` descending.

        Breaks equal-timestamp ties by ascending `relative_path` so newly published or updated
        cards always surface first without tail-truncating front-alphabetical core topic cards.
        """
        entries = self.list_session()
        if len(entries) <= 1:
            return entries
        return sorted(
            entries,
            key=lambda entry: (-_entry_mtime_ns(entry), entry.relative_path),
        )

    def list_packages(self, *, include_shadowed: bool = False) -> list[KnowledgeEntry]:
        """Return mounted package entries deduplicated by logical `<category>/<slug>.md` key.

        When `include_shadowed` is `False` (default), mounted entries superseded by a published
        `<session>/knowledge/<category>/<slug>.md` card (or an earlier mounted package) are
        shadowed so readers resolve session truth first. When `include_shadowed` is `True`, all
        cross-package entries are preserved and deduplicated per `(package_name, relative_path)`.
        """
        shadowed_relpaths = (
            set() if include_shadowed else {entry.relative_path for entry in self.list_session()}
        )
        return self._list_packages_with_shadow_set(
            shadowed_relpaths=shadowed_relpaths,
            include_shadowed=include_shadowed,
        )

    def shadowed_package_map(self) -> dict[str, tuple[str, ...]]:
        """Map session-overridden `<category>/<slug>.md` keys to superseded mounted package names."""
        session_relpaths = {entry.relative_path for entry in self.list_session()}
        return self._shadowed_package_map_for(session_relpaths)

    def list_all(self) -> list[KnowledgeEntry]:
        """Return the single logical view: session entries followed by unshadowed mounted entries."""
        session_entries = self.list_session()
        session_relpaths = {entry.relative_path for entry in session_entries}
        mounted_entries = self._list_packages_with_shadow_set(
            shadowed_relpaths=session_relpaths,
            include_shadowed=False,
        )
        return [*session_entries, *mounted_entries]

    def session_card_highlights(self, *, limit: int = 8) -> list[dict[str, object]]:
        """Return concise metadata for the most recently published/modified `<session>/knowledge/` cards."""
        session_entries = self.list_session_recent()
        if not session_entries:
            return []
        shadowed_map = self._shadowed_package_map_for(
            {entry.relative_path for entry in session_entries}
        )
        shown = session_entries[:limit] if limit > 0 else session_entries
        highlights: list[dict[str, object]] = []
        for entry in shown:
            probe_asset = next(
                (asset for asset in entry.companion_assets if asset.path.name == "verify_probe.py"),
                None,
            )
            highlights.append(
                {
                    "relative_path": entry.relative_path,
                    "path": entry.path,
                    "title": entry.title,
                    "summary": entry.summary,
                    "assets_dir": entry.assets_directory if entry.companion_assets else None,
                    "probe_path": probe_asset.path if probe_asset is not None else None,
                    "overrides_packages": shadowed_map.get(entry.relative_path, ()),
                }
            )
        return highlights

    def _list_packages_with_shadow_set(
        self,
        *,
        shadowed_relpaths: set[str],
        include_shadowed: bool,
    ) -> list[KnowledgeEntry]:
        seen_keys: set[str | tuple[str, str]] = set()
        entries: list[KnowledgeEntry] = []
        for root in self.package_roots:
            for entry in read_indexed_entries(root, source="builtin"):
                rel = entry.relative_path
                dedup_key: str | tuple[str, str] = (
                    (entry.package_name or root.name, rel) if include_shadowed else rel
                )
                if rel in shadowed_relpaths or dedup_key in seen_keys:
                    continue
                seen_keys.add(dedup_key)
                entries.append(entry)
        return entries

    def _shadowed_package_map_for(
        self,
        session_relpaths: set[str],
    ) -> dict[str, tuple[str, ...]]:
        if not session_relpaths:
            return {}
        shadowed: dict[str, list[str]] = {}
        for root in self.package_roots:
            manifest_name, _, _ = read_snapshot_package_provenance(root)
            default_pkg = manifest_name or root.name
            for entry in read_indexed_entries(root, source="builtin"):
                if entry.relative_path not in session_relpaths:
                    continue
                pkg = entry.package_name or default_pkg
                bucket = shadowed.setdefault(entry.relative_path, [])
                if pkg not in bucket:
                    bucket.append(pkg)
            for rel in sorted(read_snapshot_shadowed_cards(root) & session_relpaths):
                bucket = shadowed.setdefault(rel, [])
                if default_pkg not in bucket:
                    bucket.append(default_pkg)
        return {rel: tuple(pkgs) for rel, pkgs in shadowed.items()}


# ------------------------------------------------------------------
# Public visibility, overlay, manifest, & session discovery API
# ------------------------------------------------------------------


def locate_public_knowledge_anchor(root: Path) -> tuple[Path, tuple[str, ...]] | None:
    """Return `(enclosing_base, rel_package_parts)` when `root` sits under a public `knowledge/` tree.

    Supports both flat `knowledge/<pkg>` and grouped `knowledge/<group...>/<pkg>` layouts while
    excluding `local/knowledge/`, `runtime/knowledge/`, `outputs/`, `remote_sessions/`, and
    user-global `~/.config/forersi/knowledge/` trees.
    """
    resolved = root.resolve()
    with suppress(ImportError, OSError, RuntimeError):
        from forersi.config import user_config_dir

        user_kb_root = (user_config_dir() / KNOWLEDGE_DIR_NAME).resolve()
        if resolved == user_kb_root or resolved.is_relative_to(user_kb_root):
            return None

    parts = resolved.parts
    for idx in range(len(parts) - 1):
        if (parts[idx], parts[idx + 1]) in (
            ("local", KNOWLEDGE_DIR_NAME),
            ("runtime", KNOWLEDGE_DIR_NAME),
            ("outputs", KNOWLEDGE_DIR_NAME),
        ):
            return None

    for idx in range(len(parts) - 1, -1, -1):
        if parts[idx] != KNOWLEDGE_DIR_NAME:
            continue
        if idx > 0 and parts[idx - 1] in ("local", "runtime", "outputs"):
            return None
        prefix_parts = parts[:idx]
        if "outputs" in prefix_parts or "remote_sessions" in prefix_parts:
            return None
        rel_parts = parts[idx + 1 :]
        if not rel_parts:
            return None
        if any(seg in ("local", "runtime", "outputs", "templates") for seg in rel_parts):
            return None
        base_dir = Path(*prefix_parts) if prefix_parts else Path("/")
        return (base_dir.resolve(), tuple(rel_parts))
    return None


def resolve_knowledge_tree_visibility(
    root: Path,
    *,
    source: Literal["session", "builtin"] = "builtin",
) -> Literal["public", "private", "session"]:
    """Classify `root` as `'public'` (`knowledge/[<group>/]<pkg>`), `'private'`, or `'session'`."""
    if source == "session":
        return "session"
    resolved = root.resolve()
    parts = resolved.parts
    for idx in range(len(parts) - 1):
        pair = (parts[idx], parts[idx + 1])
        if pair == ("local", KNOWLEDGE_DIR_NAME):
            return "private"
        if pair == ("runtime", KNOWLEDGE_DIR_NAME):
            _, snap_origin, _ = read_snapshot_package_provenance(resolved)
            if snap_origin in ("local", "user"):
                return "private"
            if snap_origin in ("project", "builtin"):
                return "public"
            return "session"
        if pair == ("outputs", KNOWLEDGE_DIR_NAME):
            return "session"
    with suppress(ImportError, OSError, RuntimeError):
        from forersi.config import user_config_dir

        user_kb_root = (user_config_dir() / KNOWLEDGE_DIR_NAME).resolve()
        if resolved == user_kb_root or resolved.is_relative_to(user_kb_root):
            return "private"
    if locate_public_knowledge_anchor(resolved) is not None:
        return "public"
    if resolved.name == KNOWLEDGE_DIR_NAME:
        if (
            (resolved.parent / "workflow.py").is_file()
            and "outputs" not in parts
            and "local" not in parts
        ):
            return "public"
        return "session"
    return "private"


def is_companion_overlay_only_dir(directory: Path) -> bool:
    """Return `True` when `directory` is a non-symlink companion overlay tree with zero `index.md` packages."""
    with suppress(OSError):
        if (
            directory.is_symlink()
            or not directory.is_dir()
            or directory.parent.name == "templates"
            or (directory / INDEX_FILENAME).exists()
            or (directory / INDEX_FILENAME).is_symlink()
        ):
            return False
        stack: list[Path] = [directory.resolve()]
        while stack:
            current = stack.pop()
            for child in current.iterdir():
                if (
                    child.name.startswith(".")
                    or child.name in IGNORED_KNOWLEDGE_ASSET_NAMES
                    or child.name in ("templates", "node_modules")
                    or child.is_symlink()
                    or not child.is_dir()
                ):
                    continue
                if (child / INDEX_FILENAME).exists() or (child / INDEX_FILENAME).is_symlink():
                    return False
                stack.append(child)
        return True
    return False


def resolve_sibling_local_overlay_path(package_root: Path) -> Path | None:
    """Return `<base>/local/knowledge/[<group>/]<pkg>` candidate path for a writable public package."""
    anchor = locate_public_knowledge_anchor(package_root)
    if anchor is None:
        return None
    base_dir, rel_parts = anchor
    if base_dir.name == "forersi" and base_dir.parent.name == "share":
        return None
    return base_dir / "local" / KNOWLEDGE_DIR_NAME / Path(*rel_parts)


def resolve_sibling_local_overlay_dir(package_root: Path) -> Path | None:
    """Return `<base>/local/knowledge/[<group>/]<pkg>` when present on disk as a pure companion overlay."""
    candidate = resolve_sibling_local_overlay_path(package_root)
    if candidate is not None and is_companion_overlay_only_dir(candidate):
        return candidate.resolve()
    return None


def read_snapshot_package_provenance(
    package_root: Path,
) -> tuple[str | None, KnowledgePackageOrigin | None, frozenset[str]]:
    """Read `(name, origin, local_overlay_files)` from `<session>/runtime/knowledge/manifest.json`."""
    resolved_root = package_root.resolve()
    manifest = _load_knowledge_manifest(resolved_root.parent / "manifest.json")
    if manifest is None:
        return (None, None, frozenset())
    for item in manifest.knowledge:
        if item.slug != resolved_root.name:
            continue
        return (item.name, item.origin, frozenset(item.local_overlay_files))
    return (None, None, frozenset())


def read_snapshot_shadowed_cards(package_root: Path) -> frozenset[str]:
    """Read `<category>/<slug>.md` cards pruned from `package_root` via `manifest.json`."""
    resolved_root = package_root.resolve()
    manifest = _load_knowledge_manifest(resolved_root.parent / "manifest.json")
    if manifest is None:
        return frozenset()
    for item in manifest.knowledge:
        if item.slug == resolved_root.name:
            return frozenset(item.shadowed_cards)
    return frozenset()


def discover_persisted_session_knowledge_roots(session_directory: Path) -> tuple[Path, ...]:
    """Return snapshotted `<session>/runtime/knowledge/<slug>/` package roots on disk."""
    runtime_kb_root = session_directory.resolve() / "runtime" / KNOWLEDGE_DIR_NAME
    if not runtime_kb_root.is_dir():
        return ()
    ordered: list[Path] = []
    seen: set[Path] = set()
    if manifest := _load_knowledge_manifest(runtime_kb_root / "manifest.json"):
        for item in manifest.knowledge:
            if not item.slug or "/" in item.slug or "\\" in item.slug:
                continue
            cand = (runtime_kb_root / item.slug).resolve()
            if cand not in seen and (cand / INDEX_FILENAME).is_file():
                seen.add(cand)
                ordered.append(cand)
    with suppress(OSError):
        for child in sorted(runtime_kb_root.iterdir(), key=lambda p: p.name):
            if child.is_dir() and not child.is_symlink() and (child / INDEX_FILENAME).is_file():
                resolved_child = child.resolve()
                if resolved_child not in seen:
                    seen.add(resolved_child)
                    ordered.append(resolved_child)
    return tuple(ordered)


def resolve_session_knowledge_directory(
    session_directory: Path,
    raw_checkpoint: Mapping[str, object] | None = None,
) -> Path:
    """Resolve the output `knowledge/` directory owned or curated by `session_directory`."""
    resolved = session_directory.resolve()
    own_kb = (resolved / KNOWLEDGE_DIR_NAME).resolve()
    shares_parent_kb = resolved.parent.name == "subworkflows" and resolved.name.startswith(
        "sidecar-knowledge"
    )
    parent_kb = (
        (resolved.parent.parent / KNOWLEDGE_DIR_NAME).resolve() if shares_parent_kb else None
    )
    ckpt = raw_checkpoint
    if ckpt is None:
        ckpt = read_json_object(resolved / "runtime" / "workflow" / "checkpoint.json")
    if isinstance(ckpt, Mapping):
        raw_out = ckpt.get("output_target_dir")
        if isinstance(raw_out, str) and raw_out.strip():
            cand = safe_expanduser(raw_out.strip())
            if cand is not None:
                if cand.exists():
                    return cand.resolve()
                if (own_kb / INDEX_FILENAME).is_file():
                    return own_kb
                if parent_kb is not None and (parent_kb / INDEX_FILENAME).is_file():
                    return parent_kb
                return cand.resolve()
    if (own_kb / INDEX_FILENAME).is_file():
        return own_kb
    if parent_kb is not None and ((parent_kb / INDEX_FILENAME).is_file() or not own_kb.is_dir()):
        return parent_kb
    return own_kb


def discover_effective_session_knowledge_roots(session_directory: Path) -> tuple[Path, ...]:
    """Return snapshotted `runtime/knowledge/*` package roots, inheriting parent roots on sidecars."""
    resolved = session_directory.resolve()
    roots = discover_persisted_session_knowledge_roots(resolved)
    if roots:
        return roots
    if resolved.parent.name == "subworkflows":
        return discover_persisted_session_knowledge_roots(resolved.parent.parent)
    return ()


def list_knowledge_companion_directories(
    root: Path,
    *,
    category: str | None = None,
) -> tuple[Path, ...]:
    """Return existing non-empty `<category>/<slug>/` companion code/probe directories under `root`."""
    clean_category = (category or "").strip().strip("/")
    entries = read_indexed_entries(root, source="builtin")
    return tuple(
        entry.assets_directory
        for entry in entries
        if (not clean_category or entry.category == clean_category) and entry.companion_assets
    )


def list_knowledge_companion_files(
    root: Path,
    *,
    category: str | None = None,
) -> tuple[Path, ...]:
    """Return `<category>/<slug>/*` companion scripts/probes interleaved across categories under `root`.

    Prioritizes runnable `.py` mechanism scripts across all cards and categories first, followed by
    runnable `*probe*.py` falsification scripts, then other companion code files, and finally
    `.md` coordinate maps (`code_refs.md`) so earlier cards' `code_refs.md` files never crowd
    subsequent cards' `.py` scripts out of bounded Turn-1 or prompt windows.
    """
    clean_category = (category or "").strip().strip("/")
    entries = read_indexed_entries(root, source="builtin")
    tiers_by_category: tuple[dict[str, list[Path]], ...] = ({}, {}, {}, {})
    for entry in entries:
        if clean_category and entry.category != clean_category:
            continue
        if not entry.companion_assets:
            continue
        ordered_assets = sorted(
            (asset.path for asset in entry.companion_assets),
            key=lambda p: p.name,
        )
        for path in ordered_assets:
            suffix_low = path.suffix.lower()
            if suffix_low == ".py":
                tier_idx = 1 if "probe" in path.stem.lower() else 0
            elif suffix_low == ".md":
                tier_idx = 3
            else:
                tier_idx = 2
            tiers_by_category[tier_idx].setdefault(entry.category, []).append(path)

    interleaved: list[Path] = []
    for by_category in tiers_by_category:
        buckets = [items for _, items in sorted(by_category.items())]
        idx = 0
        while True:
            added_in_round = False
            for bucket in buckets:
                if idx < len(bucket):
                    interleaved.append(bucket[idx])
                    added_in_round = True
            if not added_in_round:
                break
            idx += 1
    return tuple(interleaved)


def iter_knowledge_tree_paths(root: Path) -> list[Path]:
    """Return sorted descendant paths under `root` without following directory symlinks."""
    found: list[Path] = []
    stack: list[Path] = [root]
    while stack:
        current = stack.pop()
        try:
            children = sorted(current.iterdir())
        except OSError:
            continue
        for child in children:
            found.append(child)
            if not child.is_symlink() and child.is_dir():
                stack.append(child)
    found.sort()
    return found


def is_ignored_knowledge_asset_parts(parts: Sequence[str]) -> bool:
    """Return `True` when any relative path segment is ignored cache or bytecode noise."""
    return any(
        part in IGNORED_KNOWLEDGE_ASSET_NAMES or part.endswith((".pyc", ".pyo")) for part in parts
    )


def collect_companion_assets(
    *,
    article_path: Path,
    source: Literal["session", "builtin"],
    package_origin: KnowledgePackageOrigin,
    overlay_assets_directory: Path | None,
    local_overlay_relpaths: frozenset[str],
) -> tuple[CompanionAsset, ...]:
    """Scan `<category>/<slug>/` and any `local/knowledge/` overlay into immutable `CompanionAsset`s."""
    by_rel: dict[str, CompanionAsset] = {}
    base_root = article_path.parent.parent.resolve()
    default_origin: _CompanionAssetOrigin = (
        "session"
        if (source == "session" or package_origin == "session")
        else ("local" if package_origin in ("local", "user") else "public")
    )
    assets_dir = article_path.with_suffix("")
    with suppress(OSError):
        if not assets_dir.is_symlink() and assets_dir.is_dir():
            resolved_assets = assets_dir.resolve(strict=True)
            for candidate in iter_knowledge_tree_paths(resolved_assets):
                rel_parts = candidate.relative_to(resolved_assets).parts
                if (
                    is_ignored_knowledge_asset_parts(rel_parts)
                    or candidate.is_symlink()
                    or not candidate.is_file()
                ):
                    continue
                rel_posix = candidate.relative_to(resolved_assets).as_posix()
                origin: _CompanionAssetOrigin = (
                    "local" if rel_posix in local_overlay_relpaths else default_origin
                )
                by_rel[rel_posix] = _stat_companion_asset(
                    candidate,
                    relative_path=rel_posix,
                    containment_root=base_root,
                    origin=origin,
                )

    if overlay_assets_directory is not None:
        with suppress(OSError):
            if not overlay_assets_directory.is_symlink() and overlay_assets_directory.is_dir():
                resolved_overlay = overlay_assets_directory.resolve(strict=True)
                overlay_root = resolved_overlay.parent.parent.resolve()
                for candidate in iter_knowledge_tree_paths(resolved_overlay):
                    rel_parts = candidate.relative_to(resolved_overlay).parts
                    if (
                        is_ignored_knowledge_asset_parts(rel_parts)
                        or candidate.is_symlink()
                        or not candidate.is_file()
                    ):
                        continue
                    rel_posix = candidate.relative_to(resolved_overlay).as_posix()
                    by_rel[rel_posix] = _stat_companion_asset(
                        candidate,
                        relative_path=rel_posix,
                        containment_root=overlay_root,
                        origin="local",
                    )

    return tuple(by_rel[key] for key in sorted(by_rel))


# ------------------------------------------------------------------
# Private manifest decoding, LRU companion stat cache, & index reader
# ------------------------------------------------------------------


_COMPANION_LINE_COUNT_LOCK = threading.Lock()
_COMPANION_LINE_COUNT_CACHE: OrderedDict[tuple[Path, int, int], int | None] = OrderedDict()


def _load_knowledge_manifest(manifest_file: Path) -> _KnowledgeManifest | None:
    """Parse `<session>/runtime/knowledge/manifest.json` once at the boundary via Pydantic v2."""
    if not manifest_file.is_file() or manifest_file.is_symlink():
        return None
    with suppress(OSError, UnicodeError, ValidationError):
        return _KnowledgeManifest.model_validate_json(manifest_file.read_text(encoding="utf-8"))
    return None


def _stat_companion_asset(
    candidate: Path,
    *,
    relative_path: str,
    containment_root: Path,
    origin: _CompanionAssetOrigin,
) -> CompanionAsset:
    """Stat `candidate` and sample UTF-8 line count with a bounded `(path, mtime, size)` LRU cache."""
    try:
        st = candidate.stat()
        mtime_ns, size_bytes = st.st_mtime_ns, st.st_size
    except OSError:
        return CompanionAsset(
            relative_path=relative_path,
            path=candidate,
            containment_root=containment_root,
            origin=origin,
        )

    cache_key = (candidate, mtime_ns, size_bytes)
    with _COMPANION_LINE_COUNT_LOCK:
        if cache_key in _COMPANION_LINE_COUNT_CACHE:
            _COMPANION_LINE_COUNT_CACHE.move_to_end(cache_key)
            return CompanionAsset(
                relative_path=relative_path,
                path=candidate,
                containment_root=containment_root,
                origin=origin,
                mtime_ns=mtime_ns,
                size_bytes=size_bytes,
                line_count=_COMPANION_LINE_COUNT_CACHE[cache_key],
            )

    if size_bytes == 0:
        line_count: int | None = 0
    else:
        try:
            with candidate.open("rb") as stream:
                sample = stream.read(min(size_bytes, MAX_ASSET_FILE_BYTES))
            line_count = None if b"\x00" in sample[:8192] else len(sample.splitlines())
        except OSError:
            line_count = 0

    with _COMPANION_LINE_COUNT_LOCK:
        _COMPANION_LINE_COUNT_CACHE[cache_key] = line_count
        _COMPANION_LINE_COUNT_CACHE.move_to_end(cache_key)
        while len(_COMPANION_LINE_COUNT_CACHE) > 2048:
            _COMPANION_LINE_COUNT_CACHE.popitem(last=False)

    return CompanionAsset(
        relative_path=relative_path,
        path=candidate,
        containment_root=containment_root,
        origin=origin,
        mtime_ns=mtime_ns,
        size_bytes=size_bytes,
        line_count=line_count,
    )


def read_indexed_entries(
    root: Path,
    *,
    source: Literal["session", "builtin"],
) -> list[KnowledgeEntry]:
    """Read indexed `KnowledgeEntry` records from `<root>/index.md` tolerating read-only views."""
    index_path = root / INDEX_FILENAME
    if (
        not root.is_dir()
        or root.is_symlink()
        or not index_path.is_file()
        or index_path.is_symlink()
    ):
        return []
    try:
        resolved_root = root.resolve(strict=True)
        raw_index = index_path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return []

    manifest_name, manifest_origin, manifest_overlays = (
        read_snapshot_package_provenance(resolved_root)
        if source == "builtin"
        else (None, None, frozenset())
    )
    pkg_name = (manifest_name or resolved_root.name) if source == "builtin" else ""
    if source == "session":
        pkg_origin: KnowledgePackageOrigin = "session"
        live_sibling_overlay: Path | None = None
    elif manifest_origin is not None:
        pkg_origin = manifest_origin
        live_sibling_overlay = None
    else:
        vis = resolve_knowledge_tree_visibility(resolved_root, source="builtin")
        pkg_origin = "local" if vis == "private" else "builtin"
        live_sibling_overlay = (
            resolve_sibling_local_overlay_dir(resolved_root) if vis == "public" else None
        )

    parsed_index = parse_knowledge_index_markdown(raw_index, index_label=str(index_path))
    entries: list[KnowledgeEntry] = []
    for bullet in parsed_index.bullets:
        target_path = resolved_root / bullet.category / f"{bullet.slug}.md"
        if target_path.is_symlink() or not target_path.is_file():
            continue
        card_prefix = f"{bullet.category}/{bullet.slug}/"
        card_overlay_rels = frozenset(
            ov[len(card_prefix) :] for ov in manifest_overlays if ov.startswith(card_prefix)
        )
        overlay_assets_dir: Path | None = None
        if live_sibling_overlay is not None:
            cand_ov = live_sibling_overlay / bullet.category / bullet.slug
            with suppress(OSError):
                if cand_ov.is_dir() and not cand_ov.is_symlink():
                    overlay_assets_dir = cand_ov.resolve()
        entries.append(
            KnowledgeEntry(
                category=bullet.category,
                category_title=bullet.category_title,
                slug=bullet.slug,
                title=bullet.title,
                summary=bullet.summary,
                path=target_path,
                source=source,
                package_name=pkg_name,
                package_origin=pkg_origin,
                companion_assets=collect_companion_assets(
                    article_path=target_path,
                    source=source,
                    package_origin=pkg_origin,
                    overlay_assets_directory=overlay_assets_dir,
                    local_overlay_relpaths=card_overlay_rels,
                ),
            )
        )
    return entries


def _entry_mtime_ns(entry: KnowledgeEntry) -> int:
    """Return newest modification timestamp in nanoseconds across an article and its companions."""
    best = 0
    with suppress(OSError):
        best = entry.path.stat().st_mtime_ns
    for asset in entry.companion_assets:
        if asset.mtime_ns > best:
            best = asset.mtime_ns
    return best


def _tree_signature(directory: Path, *, prefix: str) -> tuple[tuple[str, int, int], ...]:
    if not directory.is_dir() or directory.is_symlink():
        return ()
    rows: list[tuple[str, int, int]] = []
    with suppress(OSError):
        resolved = directory.resolve()
        for candidate in iter_knowledge_tree_paths(resolved):
            rel_parts = candidate.relative_to(resolved).parts
            if (
                is_ignored_knowledge_asset_parts(rel_parts)
                or candidate.is_symlink()
                or not candidate.is_file()
            ):
                continue
            st = candidate.stat()
            rows.append(
                (
                    f"{prefix}:{candidate.relative_to(resolved).as_posix()}",
                    st.st_mtime_ns,
                    st.st_size,
                )
            )
    return tuple(rows)
