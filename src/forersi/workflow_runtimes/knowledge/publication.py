# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Knowledge tree validation, `<1ms` index rebuilding, snapshots, diffs, and atomic publication.

Owns write-side and verification operations over flat 9-section knowledge directories and sibling
`local/knowledge/` companion overlays: deterministic `index.md` generation, full-tree error-
aggregating validation, bytecode cleanup, in-memory file snapshots and unified diffs, SHA-256
content digests, and crash-atomic staging/backup directory swaps.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import os
import shutil
import uuid
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from forersi.utils.math_text import contains_cjk
from forersi.utils.paths import (
    exclusive_file_lock,
    remove_directory_tree,
    replace_path,
    safe_expanduser,
    write_private_text,
)
from forersi.workflow_runtimes.knowledge.markdown import (
    collect_article_relative_link_errors,
    collect_markdown_validation_errors,
    collect_public_companion_file_leak_errors,
    collect_public_local_path_leak_errors,
    format_validation_errors,
    humanize_category_slug,
    parse_knowledge_index_markdown,
    validate_category_and_slug,
)
from forersi.workflow_runtimes.knowledge.store import (
    IGNORED_KNOWLEDGE_ASSET_NAMES,
    INDEX_FILENAME,
    KNOWLEDGE_DIR_NAME,
    LOCAL_OVERLAY_SNAPSHOT_PREFIX,
    MAX_ASSET_FILE_BYTES,
    KnowledgeEntry,
    KnowledgePackageOrigin,
    KnowledgeStore,
    KnowledgeTreeVisibility,
    collect_companion_assets,
    is_ignored_knowledge_asset_parts,
    iter_knowledge_tree_paths,
    read_indexed_entries,
    read_snapshot_package_provenance,
    read_snapshot_shadowed_cards,
    resolve_knowledge_tree_visibility,
)

__all__ = [
    "KnowledgeTurnDiff",
    "cleanup_knowledge_bytecode_artifacts",
    "compute_knowledge_tree_digest",
    "copy_knowledge_tree",
    "diff_knowledge_snapshots",
    "initialize_empty_knowledge_tree",
    "mirror_companion_overlay_tree",
    "mirror_knowledge_tree",
    "prune_shadowed_mounted_knowledge",
    "rebuild_knowledge_index",
    "snapshot_knowledge_files",
    "validate_companion_overlay_tree",
    "validate_knowledge_tree",
]

_MAX_ENTRY_ASSETS_BYTES = 16 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class KnowledgeTurnDiff:
    """In-memory snapshot comparison produced after a staged `Knowledge` turn settles."""

    added: tuple[str, ...]
    modified: tuple[str, ...]
    removed: tuple[str, ...]
    cards_before: int
    cards_after: int
    added_lines: int
    removed_lines: int
    unified_diff: str

    @property
    def has_changes(self) -> bool:
        """Return whether any card or companion file changed relative to `before_files`."""
        return bool(self.added or self.modified or self.removed)

    @property
    def net_lines_delta(self) -> int:
        """Return net line-count delta (`added_lines - removed_lines`)."""
        return self.added_lines - self.removed_lines


def rebuild_knowledge_index(
    root: Path,
    *,
    title: str | None = None,
) -> Path:
    """Scan `<root>/<category>/<slug>.md` in `<1ms` and atomically write `<root>/index.md`.

    Called by `verify_knowledge_turn_precheck`, `copy_knowledge_tree`, and `reference_adoption`.
    Preserves any leading SPDX HTML comment, custom `# <Title>`, and custom `## <Category>`
    headings from an existing `index.md`, removes empty category directories when validation passes,
    and writes `<root>/index.md` atomically via `write_private_text`. Raises `ValueError`
    aggregating all article or naming errors without modifying `index.md` on failure.
    """
    resolved_root = _require_expanded_path(root, label="knowledge root").resolve()
    resolved_root.mkdir(mode=0o755, parents=True, exist_ok=True)
    index_path = resolved_root / INDEX_FILENAME

    leading_html_comment = ""
    existing_top_title: str | None = None
    existing_category_titles: dict[str, str] = {}
    if index_path.is_file() and not index_path.is_symlink():
        with suppress(OSError, UnicodeError):
            parsed_existing = parse_knowledge_index_markdown(
                index_path.read_text(encoding="utf-8"),
                index_label=str(index_path),
            )
            leading_html_comment = parsed_existing.leading_html_comment
            existing_top_title = parsed_existing.top_heading
            existing_category_titles = parsed_existing.category_titles

    entries_by_cat: dict[str, list[tuple[str, str, str]]] = {}
    all_cjk = False
    errors: list[str] = []
    for cat_dir in sorted(resolved_root.iterdir(), key=lambda p: p.name):
        if (
            not cat_dir.is_dir()
            or cat_dir.is_symlink()
            or cat_dir.name.startswith(".")
            or cat_dir.name in IGNORED_KNOWLEDGE_ASSET_NAMES
        ):
            continue
        if (cat_dir / INDEX_FILENAME).exists():
            errors.append(
                f"Nested `{cat_dir.name}/index.md` is not supported under {resolved_root}; "
                "place `<category>/<slug>.md` directly under the root directory."
            )
            continue
        for md_file in sorted(cat_dir.glob("*.md"), key=lambda p: p.name):
            if md_file.is_symlink() or md_file.name == INDEX_FILENAME:
                continue
            slug = md_file.stem
            try:
                validate_category_and_slug(cat_dir.name, slug, root=resolved_root)
            except ValueError as err:
                errors.append(str(err))
                continue
            try:
                raw_md = md_file.read_text(encoding="utf-8")
            except (OSError, UnicodeError) as err:
                errors.append(f"{md_file}: unreadable UTF-8 article ({err}).")
                continue
            art_title, art_summary, md_errors = collect_markdown_validation_errors(
                raw_md,
                source_label=str(md_file),
            )
            if md_errors or art_title is None:
                errors.extend(md_errors)
                continue
            if contains_cjk(art_title) or contains_cjk(art_summary):
                all_cjk = True
            entries_by_cat.setdefault(cat_dir.name, []).append(
                (f"{cat_dir.name}/{slug}.md", art_title, art_summary)
            )
        if cat_dir.name not in entries_by_cat and not errors:
            _remove_empty_category_dir(cat_dir)

    if errors:
        raise ValueError(format_validation_errors(errors, scope_label=str(resolved_root)))

    top_heading = (
        title.strip()
        if title and title.strip()
        else (existing_top_title or ("知识索引" if all_cjk else "Knowledge Index"))
    )
    lines: list[str] = []
    if leading_html_comment:
        lines.extend((leading_html_comment, ""))
    lines.append(f"# {top_heading}")
    for cat_slug in sorted(entries_by_cat):
        cat_heading = existing_category_titles.get(cat_slug) or humanize_category_slug(cat_slug)
        lines.extend(("", f"## {cat_heading}", ""))
        for rel_posix, art_title, art_summary in entries_by_cat[cat_slug]:
            lines.append(f"- [{art_title}]({rel_posix}): {art_summary}")

    write_private_text(index_path, "\n".join(lines).rstrip() + "\n")
    with suppress(OSError):
        index_path.chmod(0o644)
    return index_path


def validate_companion_overlay_tree(
    overlay_root: Path,
    *,
    base_package_root: Path,
) -> dict[str, tuple[Path, ...]]:
    """Validate a zero-fork `local/knowledge/<pkg>/<cat>/<slug>/` companion overlay against `base_package_root`.

    Called by `resolver`, `verify_knowledge_turn_precheck`, and `mirror_companion_overlay_tree`.
    Ensures zero symlinks, zero orphan `<cat>/<slug>/` folders missing a matching `<cat>/<slug>.md`
    article in `base_package_root`, and regular companion files within the 2 MiB / 16 MiB limits.
    """
    candidate_overlay = Path(overlay_root)
    if candidate_overlay.is_symlink():
        raise ValueError(f"Local companion overlay {candidate_overlay} must not be a symlink.")
    resolved_overlay = candidate_overlay.resolve(strict=True)
    if not resolved_overlay.is_dir():
        raise ValueError(f"Local companion overlay {resolved_overlay} is not a directory.")
    if (resolved_overlay / INDEX_FILENAME).exists():
        raise ValueError(
            f"Overlay directory {resolved_overlay} contains `{INDEX_FILENAME}`; either remove "
            f"`{INDEX_FILENAME}` for a companion-only overlay on `{base_package_root}`, or validate "
            "it as a standalone private knowledge package."
        )

    base_entries = validate_knowledge_tree(base_package_root, source="builtin")
    valid_pairs = {(entry.category, entry.slug) for entry in base_entries}
    overlay_files_by_card: dict[str, tuple[Path, ...]] = {}

    for cat_entry in sorted(resolved_overlay.iterdir(), key=lambda p: p.name):
        if cat_entry.name in IGNORED_KNOWLEDGE_ASSET_NAMES or cat_entry.name.startswith("."):
            continue
        if cat_entry.is_symlink():
            raise ValueError(
                f"Symlink {cat_entry} is not permitted inside local overlay {resolved_overlay}."
            )
        if not cat_entry.is_dir():
            raise ValueError(
                f"Unexpected file {cat_entry} at root of companion overlay {resolved_overlay}; "
                "place private companion files inside `<category>/<slug>/`."
            )
        for slug_entry in sorted(cat_entry.iterdir(), key=lambda p: p.name):
            if slug_entry.name in IGNORED_KNOWLEDGE_ASSET_NAMES or slug_entry.name.startswith("."):
                continue
            if slug_entry.is_symlink():
                raise ValueError(
                    f"Symlink {slug_entry} is not permitted inside local overlay {resolved_overlay}."
                )
            if not slug_entry.is_dir():
                raise ValueError(
                    f"Unexpected file {slug_entry} in companion-only overlay {resolved_overlay}; "
                    f"keep `<category>/<slug>.md` in `{base_package_root}` and place private "
                    "companion files inside `local/knowledge/<pkg>/<category>/<slug>/`."
                )
            pair = (cat_entry.name, slug_entry.name)
            if pair not in valid_pairs:
                raise ValueError(
                    f"Local overlay directory `{cat_entry.name}/{slug_entry.name}/` under "
                    f"{resolved_overlay} does not match any indexed `<category>/<slug>.md` card "
                    f"in `{base_package_root}`."
                )
            validated_files = _validate_entry_assets_directory(slug_entry)
            overlay_files_by_card[f"{cat_entry.name}/{slug_entry.name}"] = tuple(validated_files)

    return overlay_files_by_card


def validate_knowledge_tree(
    root: Path,
    *,
    source: Literal["session", "builtin"] = "builtin",
    visibility: KnowledgeTreeVisibility = "auto",
) -> list[KnowledgeEntry]:
    """Deterministically validate a flat 9-section knowledge tree in `<3ms`, aggregating all errors.

    Called by `resolver`, `workflow_check.hygiene`, `verify_knowledge_turn_precheck`,
    `mirror_knowledge_tree`, `dossier`, and `overlay`. Verifies structural and security invariants:
        - `root` is a non-symlink directory with `<root>/index.md` and zero nested `<subdir>/index.md`.
        - Every indexed `<category>/<slug>.md` passes 9-section validation and matches `# <Title>`.
        - 100% of relative links (`../<category>/<slug>.md`, `./<slug>/...`) resolve inside `root`.
        - Public packages (`knowledge/<pkg>/`) contain zero machine-local paths across articles and
          public companion files.
        - Zero symlinks, zero unindexed files, and zero orphan `<category>/<slug>/` directories exist.
    """
    candidate_root = Path(root)
    if candidate_root.is_symlink():
        raise ValueError(f"Knowledge root {candidate_root} must not be a symlink.")
    resolved_root = candidate_root.resolve(strict=True)
    if not resolved_root.is_dir():
        raise ValueError(f"Knowledge root {resolved_root} is not a directory.")

    errors: list[str] = []
    for child_dir in sorted(resolved_root.iterdir(), key=lambda p: p.name):
        if (
            child_dir.is_dir()
            and not child_dir.is_symlink()
            and (child_dir / INDEX_FILENAME).exists()
        ):
            errors.append(
                f"Nested `{child_dir.name}/index.md` found under {resolved_root}; "
                "use flat `<root>/index.md` + `<root>/<category>/<slug>.md`."
            )

    index_path = resolved_root / INDEX_FILENAME
    if index_path.is_symlink() or not index_path.is_file():
        errors.append(f"Missing required knowledge index {index_path}.")
        raise ValueError(format_validation_errors(errors, scope_label=str(resolved_root)))

    manifest_name, manifest_origin, manifest_overlays = (
        read_snapshot_package_provenance(resolved_root)
        if source == "builtin"
        else (None, None, frozenset())
    )
    effective_visibility = (
        resolve_knowledge_tree_visibility(resolved_root, source=source)
        if visibility == "auto"
        else visibility
    )
    pkg_origin: KnowledgePackageOrigin = (
        manifest_origin
        if manifest_origin is not None
        else (
            "session"
            if effective_visibility == "session"
            else ("local" if effective_visibility == "private" else "builtin")
        )
    )
    pkg_name = (manifest_name or resolved_root.name) if source == "builtin" else ""
    parsed_index = parse_knowledge_index_markdown(
        index_path.read_text(encoding="utf-8"),
        index_label=str(index_path),
        strict=True,
    )
    errors.extend(parsed_index.errors)

    entries: list[KnowledgeEntry] = []
    seen_relpaths: set[str] = set()
    article_texts: list[tuple[Path, str]] = []

    for bullet in parsed_index.bullets:
        try:
            validate_category_and_slug(bullet.category, bullet.slug, root=resolved_root)
        except ValueError as err:
            errors.append(str(err))
        target_path = resolved_root / bullet.category / f"{bullet.slug}.md"
        if target_path.is_symlink() or not target_path.is_file():
            errors.append(
                f"{index_path}:{bullet.line_no}: indexed article `{bullet.relative_path}` "
                "does not exist as a regular file."
            )
            continue
        seen_relpaths.add(bullet.relative_path)
        try:
            raw_article = target_path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as err:
            errors.append(f"{target_path}: unreadable UTF-8 article ({err}).")
            continue
        article_texts.append((target_path, raw_article))
        actual_title, extracted_summary, md_errors = collect_markdown_validation_errors(
            raw_article,
            source_label=str(target_path),
        )
        errors.extend(md_errors)
        if actual_title is not None and bullet.title != actual_title:
            errors.append(
                f"{index_path}:{bullet.line_no}: indexed title {bullet.title!r} does not match "
                f"`# {actual_title}` in {target_path}."
            )
        clean_summary = bullet.summary or extracted_summary
        if not clean_summary:
            errors.append(
                f"{index_path}:{bullet.line_no}: summary for `{bullet.relative_path}` must not be empty."
            )
        resolved_article_path = target_path.resolve(strict=True)
        card_prefix = f"{bullet.category}/{bullet.slug}/"
        card_overlay_rels = frozenset(
            ov[len(card_prefix) :] for ov in manifest_overlays if ov.startswith(card_prefix)
        )
        entries.append(
            KnowledgeEntry(
                category=bullet.category,
                category_title=bullet.category_title,
                slug=bullet.slug,
                title=actual_title or bullet.title,
                summary=clean_summary,
                path=resolved_article_path,
                source=source,
                package_name=pkg_name,
                package_origin=pkg_origin,
                companion_assets=collect_companion_assets(
                    article_path=resolved_article_path,
                    source=source,
                    package_origin=pkg_origin,
                    overlay_assets_directory=None,
                    local_overlay_relpaths=card_overlay_rels,
                ),
            )
        )

    if parsed_index.top_heading is None and not errors:
        errors.append(f"{index_path} is empty; include a top-level `# <Title>` heading.")

    valid_asset_dirs: set[Path] = set()
    public_companion_files: list[Path] = []
    for entry in entries:
        assets_dir = entry.assets_directory
        try:
            validated_assets = _validate_entry_assets_directory(assets_dir)
        except ValueError as err:
            errors.append(str(err))
            if assets_dir.is_dir() and not assets_dir.is_symlink():
                valid_asset_dirs.add(assets_dir.resolve(strict=True))
            continue
        if assets_dir.is_dir():
            valid_asset_dirs.add(assets_dir.resolve(strict=True))
            if effective_visibility == "public":
                public_companion_files.extend(
                    asset_file
                    for asset_file in validated_assets
                    if asset_file.relative_to(resolved_root).as_posix() not in manifest_overlays
                )

    valid_category_dirs = {
        (resolved_root / entry.category).resolve(strict=True)
        for entry in entries
        if (resolved_root / entry.category).is_dir()
    }
    resolved_index = index_path.resolve(strict=True)
    for path in iter_knowledge_tree_paths(resolved_root):
        rel_parts = path.relative_to(resolved_root).parts
        if is_ignored_knowledge_asset_parts(rel_parts):
            continue
        if path.is_symlink():
            errors.append(f"Symlink {path} is not permitted inside {resolved_root}.")
            continue
        resolved_candidate = path.resolve(strict=True)
        if any(
            resolved_candidate == asset_root or resolved_candidate.is_relative_to(asset_root)
            for asset_root in valid_asset_dirs
        ):
            continue
        if resolved_candidate == resolved_index:
            continue
        if path.is_dir():
            if resolved_candidate not in valid_category_dirs:
                errors.append(
                    f"Orphan directory {path} under {resolved_root}; companion directories must "
                    "match an indexed `<category>/<slug>.md` article."
                )
            continue
        rel_posix = path.relative_to(resolved_root).as_posix()
        if rel_posix not in seen_relpaths:
            errors.append(
                f"Unindexed file {path} under {resolved_root}; rebuild `{INDEX_FILENAME}` or place "
                "companion files inside `<category>/<slug>/`."
            )

    shadowed_cards = (
        read_snapshot_shadowed_cards(resolved_root) if source == "builtin" else frozenset()
    )
    for article_path, raw_article in article_texts:
        errors.extend(
            collect_article_relative_link_errors(
                article_path,
                raw_article,
                resolved_root=resolved_root,
                shadowed_cards=shadowed_cards,
            )
        )
        if effective_visibility == "public":
            errors.extend(collect_public_local_path_leak_errors(article_path, raw_article))

    if effective_visibility == "public":
        for asset_path in public_companion_files:
            errors.extend(collect_public_companion_file_leak_errors(asset_path))

    if errors:
        raise ValueError(format_validation_errors(errors, scope_label=str(resolved_root)))

    return entries


def snapshot_knowledge_files(
    root: Path,
    *,
    overlay_root: Path | None = None,
) -> dict[str, bytes]:
    """Read `{rel_posix: raw_bytes}` across `root` (and optional `@local/` `overlay_root`) in `<0.5ms`."""
    scan_targets: list[tuple[Path, str]] = []
    if (expanded_root := safe_expanduser(root)) is not None:
        scan_targets.append((expanded_root.resolve(), ""))
    if overlay_root is not None and (expanded_ov := safe_expanduser(overlay_root)) is not None:
        scan_targets.append((Path(os.path.abspath(expanded_ov)), LOCAL_OVERLAY_SNAPSHOT_PREFIX))
    snapshot: dict[str, bytes] = {}
    for directory, key_prefix in scan_targets:
        if not directory.is_dir() or directory.is_symlink():
            continue
        resolved = directory.resolve()
        for candidate in iter_knowledge_tree_paths(resolved):
            rel_parts = candidate.relative_to(resolved).parts
            if (
                is_ignored_knowledge_asset_parts(rel_parts)
                or candidate.is_symlink()
                or not candidate.is_file()
            ):
                continue
            snapshot[f"{key_prefix}{candidate.relative_to(resolved).as_posix()}"] = (
                candidate.read_bytes()
            )
    return snapshot


def diff_knowledge_snapshots(
    before_files: Mapping[str, bytes],
    after_files: Mapping[str, bytes],
) -> KnowledgeTurnDiff:
    """Compute card counts, added/modified/removed paths, and `difflib` unified diff across snapshots."""

    def is_card_rel(rel_posix: str) -> bool:
        parts = rel_posix.split("/")
        return len(parts) == 2 and parts[1].endswith(".md") and parts[1] != INDEX_FILENAME

    cards_before = sum(1 for k in before_files if is_card_rel(k))
    cards_after = sum(1 for k in after_files if is_card_rel(k))
    added = tuple(sorted(k for k in after_files if k not in before_files and k != INDEX_FILENAME))
    removed = tuple(sorted(k for k in before_files if k not in after_files and k != INDEX_FILENAME))
    modified = tuple(
        sorted(
            k
            for k in after_files
            if k in before_files and k != INDEX_FILENAME and after_files[k] != before_files[k]
        )
    )

    diff_chunks: list[str] = []
    added_lines = 0
    removed_lines = 0
    all_keys = sorted((set(before_files) | set(after_files)) - {INDEX_FILENAME})
    for rel_key in all_keys:
        old_bytes = before_files.get(rel_key)
        new_bytes = after_files.get(rel_key)
        if old_bytes == new_bytes:
            continue
        try:
            old_lines = old_bytes.decode("utf-8").splitlines() if old_bytes is not None else []
            new_lines = new_bytes.decode("utf-8").splitlines() if new_bytes is not None else []
        except UnicodeDecodeError:
            old_len = len(old_bytes) if old_bytes is not None else 0
            new_len = len(new_bytes) if new_bytes is not None else 0
            diff_chunks.append(f"Binary file {rel_key} changed ({old_len} -> {new_len} bytes)")
            continue
        from_label = f"a/{rel_key}" if old_bytes is not None else "/dev/null"
        to_label = f"b/{rel_key}" if new_bytes is not None else "/dev/null"
        hunk_lines = list(
            difflib.unified_diff(
                old_lines,
                new_lines,
                fromfile=from_label,
                tofile=to_label,
                lineterm="",
            )
        )
        for line in hunk_lines:
            if line.startswith("+") and not line.startswith("+++"):
                added_lines += 1
            elif line.startswith("-") and not line.startswith("---"):
                removed_lines += 1
        if hunk_lines:
            diff_chunks.append("\n".join(hunk_lines))

    return KnowledgeTurnDiff(
        added=added,
        modified=modified,
        removed=removed,
        cards_before=cards_before,
        cards_after=cards_after,
        added_lines=added_lines,
        removed_lines=removed_lines,
        unified_diff="\n\n".join(diff_chunks),
    )


def compute_knowledge_tree_digest(
    files: Mapping[str, bytes],
    *,
    changed_rel_paths: Sequence[str] | None = None,
    probe_python: str | None = None,
) -> str:
    """Compute a deterministic SHA-256 fingerprint across knowledge files and optional probe context."""
    digest = hashlib.sha256()
    for rel_posix, payload in sorted(files.items()):
        digest.update(rel_posix.encode("utf-8"))
        digest.update(b"\0")
        digest.update(hashlib.sha256(payload).digest())
        digest.update(b"\n")
    if changed_rel_paths is not None:
        digest.update(b"__changed__\0")
        for rel in sorted({r.strip() for r in changed_rel_paths if r and r.strip()}):
            digest.update(rel.encode("utf-8"))
            digest.update(b"\n")
    if probe_python:
        digest.update(b"__python__\0")
        digest.update(probe_python.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def initialize_empty_knowledge_tree(
    destination_dir: Path,
    *,
    title: str = "Knowledge Index",
) -> Path:
    """Create a schema-valid empty flat knowledge directory with `<destination_dir>/index.md`."""
    resolved = _require_expanded_path(destination_dir, label="knowledge destination").resolve()
    resolved.mkdir(mode=0o755, parents=True, exist_ok=True)
    index_file = resolved / INDEX_FILENAME
    if not index_file.is_file():
        write_private_text(index_file, f"# {title.strip() or 'Knowledge Index'}\n")
        with suppress(OSError):
            index_file.chmod(0o644)
    validate_knowledge_tree(resolved, source="builtin")
    return resolved


def copy_knowledge_tree(source_dir: Path, destination_dir: Path) -> Path:
    """Copy a flat knowledge tree cleanly into `destination_dir`, omitting cache noise."""
    src = _require_expanded_path(source_dir, label="source knowledge directory").resolve()
    dst = _require_expanded_path(destination_dir, label="destination knowledge directory").resolve()
    if not src.is_dir():
        raise ValueError(f"Source knowledge directory does not exist: {src}")
    if src == dst:
        return dst
    if dst.exists():
        remove_directory_tree(dst)
    dst.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
    _copy_tree_without_cache(src, dst)
    index_file = dst / INDEX_FILENAME
    if not index_file.is_file():
        rebuild_knowledge_index(dst)
    return dst


def cleanup_knowledge_bytecode_artifacts(root: Path) -> int:
    """Remove Python `__pycache__` directories and `.pyc`/`.pyo` files under `root` without following symlinks."""
    expanded = safe_expanduser(root)
    if expanded is None:
        return 0
    try:
        if expanded.is_symlink() or not expanded.is_dir():
            return 0
        resolved_root = expanded.resolve(strict=True)
    except OSError:
        return 0
    removed = 0
    for candidate in reversed(iter_knowledge_tree_paths(resolved_root)):
        if candidate == resolved_root or candidate.is_symlink():
            continue
        with suppress(OSError):
            if candidate.is_file() and candidate.name.endswith((".pyc", ".pyo")):
                candidate.unlink(missing_ok=True)
                removed += 1
            elif candidate.is_dir() and candidate.name == "__pycache__":
                remove_directory_tree(candidate, ignore_errors=True)
                removed += 1
    return removed


def mirror_knowledge_tree(
    source_dir: Path,
    target_dir: Path,
    *,
    visibility: KnowledgeTreeVisibility = "auto",
) -> Path:
    """Validate `source_dir` against destination visibility and atomically swap it into `target_dir`.

    Called by `sidecar-knowledge-*` after blind `Checker` approval.

    Publication flow:
        validate(source_dir, dest_visibility)
          --> copy_knowledge_tree(source_dir, sibling .staging-<pid>-<nonce>)
          --> validate(staging, dest_visibility)
          --> _atomic_swap_directory(staging, target_dir) + best-effort parent fsync
        [swap error] --> restore backup -> target_dir (never deletes backup if restore failed)
    """
    src = _require_expanded_path(source_dir, label="source knowledge directory").resolve()
    dst = _require_expanded_path(target_dir, label="target knowledge directory").resolve()
    effective_visibility = (
        resolve_knowledge_tree_visibility(dst) if visibility == "auto" else visibility
    )
    validate_knowledge_tree(src, source="builtin", visibility=effective_visibility)
    if src == dst:
        return dst

    dst.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
    staging = _unique_sibling_path(dst, label="staging")
    try:
        copy_knowledge_tree(src, staging)
        validate_knowledge_tree(staging, source="builtin", visibility=effective_visibility)
        _atomic_swap_directory(staging, dst)
    finally:
        if staging.exists():
            remove_directory_tree(staging)
    return dst


def mirror_companion_overlay_tree(
    source_overlay: Path | None,
    target_overlay: Path,
    *,
    base_package_root: Path,
) -> Path | None:
    """Atomically publish or prune a validated private `local/knowledge/<pkg>/` companion overlay.

    Called by `sidecar-knowledge-*` right after publishing `base_package_root`. Removes `target_overlay`
    and prunes empty parent directories up to `local/` when `source_overlay` has zero regular files;
    otherwise validates against `base_package_root` and swaps atomically via `_atomic_swap_directory`.
    """
    dst = Path(os.path.abspath(_require_expanded_path(target_overlay, label="target overlay")))
    stop_root: Path | None = None
    for parent in dst.parents:
        if parent.name == KNOWLEDGE_DIR_NAME and parent.parent.name == "local":
            stop_root = parent.parent
            break

    has_source_files = False
    if source_overlay is not None and source_overlay.is_dir() and not source_overlay.is_symlink():
        cleanup_knowledge_bytecode_artifacts(source_overlay)
        has_source_files = any(
            p.is_file()
            and not p.is_symlink()
            and not is_ignored_knowledge_asset_parts(p.relative_to(source_overlay).parts)
            for p in iter_knowledge_tree_paths(source_overlay)
        )

    if not has_source_files or source_overlay is None:
        if dst.is_symlink():
            dst.unlink(missing_ok=True)
        elif dst.is_dir():
            remove_directory_tree(dst)
        elif dst.is_file():
            dst.unlink(missing_ok=True)
        if stop_root is not None:
            cur = dst.parent
            while cur != stop_root and cur.is_relative_to(stop_root):
                with suppress(OSError):
                    if not cur.is_symlink() and cur.is_dir() and not any(cur.iterdir()):
                        cur.rmdir()
                        cur = cur.parent
                        continue
                break
        return None

    src = _require_expanded_path(source_overlay, label="source overlay").resolve()
    validate_companion_overlay_tree(src, base_package_root=base_package_root)
    if src == dst:
        return dst

    dst.parent.mkdir(mode=0o755, parents=True, exist_ok=True)
    staging = _unique_sibling_path(dst, label="staging")
    try:
        _copy_tree_without_cache(src, staging)
        validate_companion_overlay_tree(staging, base_package_root=base_package_root)
        _atomic_swap_directory(staging, dst)
    finally:
        if staging.exists():
            remove_directory_tree(staging)
    return dst


def prune_shadowed_mounted_knowledge(session_directory: Path) -> dict[str, tuple[str, ...]]:
    """Physically prune mounted `<session>/runtime/knowledge/<pkg>/` copies overridden by `<session>/knowledge/`.

    Called by `resolver`, `sidecar-knowledge-*`, and `reference_adoption`. Single physical owner
    ensuring published session override cards supersede mounted copies on disk as well as in memory:

        lock `<session>/runtime/knowledge/.manifest.lock`
          --> read published `<category>/<slug>.md` keys from `<session>/knowledge/index.md`
          --> per package: persist `shadowed_cards` tombstones into `manifest.json` FIRST
          --> remove matching `<pkg>/<cat>/<slug>.md`, companion `<pkg>/<cat>/<slug>/`, and empty `<pkg>/<cat>/`
          --> atomically rebuild `<pkg>/index.md` & refresh `entry_count`, `description`, and `local_overlay_files`
    """
    session_root = _require_expanded_path(session_directory, label="session directory").resolve()
    runtime_kb_root = session_root / "runtime" / KNOWLEDGE_DIR_NAME
    if runtime_kb_root.is_symlink() or not runtime_kb_root.is_dir():
        return {}

    pruned_by_rel: dict[str, list[str]] = {}
    lock_path = runtime_kb_root / ".manifest.lock"
    with exclusive_file_lock(lock_path):
        session_entries = KnowledgeStore(session_root, package_roots=()).list_session()
        session_relpaths = {entry.relative_path for entry in session_entries}
        if not session_relpaths:
            return {}

        manifest_file = runtime_kb_root / "manifest.json"
        manifest_payload: dict[str, object] = {}
        manifest_entries: list[dict[str, object]] = []
        if manifest_file.is_file() and not manifest_file.is_symlink():
            with suppress(OSError, UnicodeError, json.JSONDecodeError):
                parsed = json.loads(manifest_file.read_text(encoding="utf-8"))
                if isinstance(parsed, dict):
                    manifest_payload = dict(parsed)
                    raw_list = parsed.get("knowledge")
                    if isinstance(raw_list, list):
                        manifest_entries = [
                            dict(item) for item in raw_list if isinstance(item, dict)
                        ]
        by_slug: dict[str, dict[str, object]] = {
            slug: item for item in manifest_entries if (slug := str(item.get("slug") or "").strip())
        }

        def _persist_manifest() -> None:
            manifest_payload["knowledge"] = manifest_entries
            write_private_text(
                manifest_file,
                json.dumps(manifest_payload, ensure_ascii=False, indent=2) + "\n",
            )
            with suppress(OSError):
                manifest_file.chmod(0o644)

        pkg_dirs: list[Path] = []
        seen_pkg_dirs: set[Path] = set()
        for item in manifest_entries:
            slug = str(item.get("slug") or "").strip()
            if not slug or "/" in slug or "\\" in slug:
                continue
            cand = (runtime_kb_root / slug).resolve()
            if (
                cand not in seen_pkg_dirs
                and cand.is_dir()
                and not cand.is_symlink()
                and (cand / INDEX_FILENAME).is_file()
            ):
                seen_pkg_dirs.add(cand)
                pkg_dirs.append(cand)
        with suppress(OSError):
            for child in sorted(runtime_kb_root.iterdir(), key=lambda p: p.name):
                if (
                    child.is_dir()
                    and not child.is_symlink()
                    and not child.name.startswith(".")
                    and (child / INDEX_FILENAME).is_file()
                ):
                    resolved_child = child.resolve()
                    if resolved_child not in seen_pkg_dirs:
                        seen_pkg_dirs.add(resolved_child)
                        pkg_dirs.append(resolved_child)

        for pkg_dir in pkg_dirs:
            slug = pkg_dir.name
            entry_meta = by_slug.get(slug)
            pkg_name = (
                str(entry_meta.get("name") or "").strip() if entry_meta is not None else ""
            ) or slug
            prior_entries = read_indexed_entries(pkg_dir, source="builtin")
            matched_rels: set[str] = {
                entry.relative_path
                for entry in prior_entries
                if entry.relative_path in session_relpaths
            }
            index_file = pkg_dir / INDEX_FILENAME
            if index_file.is_file() and not index_file.is_symlink():
                with suppress(OSError, UnicodeError):
                    parsed_idx = parse_knowledge_index_markdown(
                        index_file.read_text(encoding="utf-8"),
                        index_label=str(index_file),
                    )
                    for bullet in parsed_idx.bullets:
                        if bullet.relative_path in session_relpaths:
                            matched_rels.add(bullet.relative_path)
            for rel in session_relpaths:
                cat, filename = rel.split("/", 1)
                card_slug = filename.removesuffix(".md")
                md_cand = pkg_dir / cat / filename
                assets_cand = pkg_dir / cat / card_slug
                if (
                    md_cand.exists()
                    or md_cand.is_symlink()
                    or assets_cand.exists()
                    or assets_cand.is_symlink()
                ):
                    matched_rels.add(rel)

            if not matched_rels:
                continue

            if entry_meta is None:
                prior_count, prior_desc = _format_package_summary(prior_entries)
                new_meta: dict[str, object] = {
                    "slug": slug,
                    "name": pkg_name,
                    "description": prior_desc,
                    "entry_count": prior_count,
                    "origin": "explicit",
                    "source_directory": "",
                }
                entry_meta = new_meta
                manifest_entries.append(entry_meta)
                by_slug[slug] = entry_meta

            # Tombstone-first: persist `shadowed_cards` BEFORE deleting any card or companion files
            # so concurrent validators and crash recovery never observe unexempted missing links.
            raw_shadowed = entry_meta.get("shadowed_cards")
            existing_shadowed = {
                str(rel).strip()
                for rel in (raw_shadowed if isinstance(raw_shadowed, list) else ())
                if isinstance(rel, str) and str(rel).strip()
            }
            updated_shadowed = sorted(existing_shadowed | matched_rels)
            if (
                updated_shadowed
                != (sorted(existing_shadowed) if isinstance(raw_shadowed, list) else [])
                or not manifest_file.is_file()
            ):
                entry_meta["shadowed_cards"] = updated_shadowed
                _persist_manifest()
            else:
                entry_meta["shadowed_cards"] = updated_shadowed

            for rel in sorted(matched_rels):
                cat, filename = rel.split("/", 1)
                card_slug = filename.removesuffix(".md")
                md_path = pkg_dir / cat / filename
                assets_dir = pkg_dir / cat / card_slug
                with suppress(OSError):
                    md_path.unlink(missing_ok=True)
                if assets_dir.is_symlink():
                    with suppress(OSError):
                        assets_dir.unlink(missing_ok=True)
                elif assets_dir.is_dir():
                    remove_directory_tree(assets_dir, ignore_errors=True)
                elif assets_dir.is_file():
                    with suppress(OSError):
                        assets_dir.unlink(missing_ok=True)
                _remove_empty_category_dir(pkg_dir / cat)
                bucket = pruned_by_rel.setdefault(rel, [])
                if pkg_name not in bucket:
                    bucket.append(pkg_name)

            rebuild_knowledge_index(pkg_dir)
            remaining = read_indexed_entries(pkg_dir, source="builtin")
            rem_count, rem_desc = _format_package_summary(remaining)
            entry_meta["entry_count"] = rem_count
            entry_meta["description"] = rem_desc

            raw_overlays = entry_meta.get("local_overlay_files")
            if isinstance(raw_overlays, list):
                pruned_prefixes = tuple(f"{rel.removesuffix('.md')}/" for rel in matched_rels)
                kept_overlays = [
                    str(ov).strip().strip("/")
                    for ov in raw_overlays
                    if isinstance(ov, str)
                    and str(ov).strip()
                    and not str(ov).strip().strip("/").startswith(pruned_prefixes)
                ]
                if kept_overlays:
                    entry_meta["local_overlay_files"] = kept_overlays
                else:
                    entry_meta.pop("local_overlay_files", None)
            _persist_manifest()

    return {rel: tuple(pkgs) for rel, pkgs in pruned_by_rel.items()}


# ------------------------------------------------------------------
# Private path guard, asset validation, cache-filtered copy, & atomic swap
# ------------------------------------------------------------------


def _require_expanded_path(path: Path, *, label: str) -> Path:
    """Expand leading `~` on `path`, failing closed with `ValueError` on unresolvable tilde tokens."""
    expanded = safe_expanduser(path)
    if expanded is None:
        raise ValueError(f"Invalid {label} path (could not expand home directory): {path!r}.")
    return expanded


def _remove_empty_category_dir(cat_dir: Path) -> None:
    """Remove `cat_dir` when it contains nothing except ignored non-symlink artifacts (e.g. `.DS_Store`)."""
    if cat_dir.is_symlink() or not cat_dir.is_dir():
        return
    with suppress(OSError):
        children = list(cat_dir.iterdir())
        if any(
            child.is_symlink()
            or not (
                child.name in IGNORED_KNOWLEDGE_ASSET_NAMES or child.name.endswith((".pyc", ".pyo"))
            )
            for child in children
        ):
            return
        for child in children:
            if child.is_dir() and not child.is_symlink():
                remove_directory_tree(child, ignore_errors=True)
            else:
                child.unlink(missing_ok=True)
        cat_dir.rmdir()


def _format_package_summary(entries: Sequence[KnowledgeEntry]) -> tuple[int, str]:
    """Build `(entry_count, description)` summary matching `resolver._inspect_validated_knowledge_leaf`."""
    count = len(entries)
    cats: list[str] = []
    for entry in entries:
        if entry.category_title not in cats:
            cats.append(entry.category_title)
    cat_preview = ", ".join(cats[:4])
    if len(cats) > 4:
        cat_preview = f"{cat_preview}, +{len(cats) - 4} more"
    noun = "article" if count == 1 else "articles"
    desc = f"{count} {noun} ({cat_preview})" if cat_preview else f"{count} {noun}"
    return count, desc


def _validate_entry_assets_directory(assets_directory: Path) -> list[Path]:
    """Validate optional `<category>/<slug>/` companion files against symlink and size limits."""
    if assets_directory.is_symlink():
        raise ValueError(f"Companion asset directory {assets_directory} must not be a symlink.")
    if not assets_directory.exists():
        return []
    if not assets_directory.is_dir():
        raise ValueError(f"Companion asset path {assets_directory} must be a directory.")
    resolved_assets = assets_directory.resolve(strict=True)
    total_bytes = 0
    files: list[Path] = []
    for candidate in iter_knowledge_tree_paths(resolved_assets):
        rel_parts = candidate.relative_to(resolved_assets).parts
        if is_ignored_knowledge_asset_parts(rel_parts):
            continue
        if candidate.is_symlink():
            raise ValueError(
                f"Symlink {candidate} is not permitted inside companion assets {resolved_assets}."
            )
        if candidate.is_dir():
            continue
        if not candidate.is_file():
            raise ValueError(f"Companion asset {candidate} must be a regular file.")
        size = candidate.stat().st_size
        if size > MAX_ASSET_FILE_BYTES:
            raise ValueError(
                f"Companion asset {candidate} ({size:,} bytes) exceeds 2 MiB per-file limit."
            )
        total_bytes += size
        if total_bytes > _MAX_ENTRY_ASSETS_BYTES:
            raise ValueError(
                f"Companion assets under {resolved_assets} ({total_bytes:,} bytes) exceed 16 MiB limit."
            )
        files.append(candidate)
    if not files:
        raise ValueError(
            f"Empty companion directory {resolved_assets}; remove it or add companion files."
        )
    return files


def _copy_tree_without_cache(source_dir: Path, destination_dir: Path) -> None:
    """Copy `source_dir` into `destination_dir` without symlinks or bytecode/cache artifacts."""

    def ignore_names(_directory: str, names: list[str]) -> set[str]:
        return {
            name
            for name in names
            if name in IGNORED_KNOWLEDGE_ASSET_NAMES or name.endswith((".pyc", ".pyo"))
        }

    shutil.copytree(source_dir, destination_dir, symlinks=False, ignore=ignore_names)


def _unique_sibling_path(destination: Path, *, label: str) -> Path:
    nonce = f"{os.getpid()}-{uuid.uuid4().hex[:8]}"
    candidate = destination.parent / f".{destination.name}.{label}-{nonce}"
    if candidate.exists():
        remove_directory_tree(candidate)
    return candidate


def _fsync_directory_best_effort(directory: Path) -> None:
    """Flush parent directory entries on POSIX so directory renames survive sudden power loss."""
    if os.name == "nt":
        return
    with suppress(OSError):
        dir_fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)


def _atomic_swap_directory(staging: Path, destination: Path) -> None:
    """Swap sibling `staging` directory into `destination` with rollback preserving `backup` on double fault.

    Handles existing directories, dangling or live symlinks, and stray regular files at
    `destination` without following symlinks or invoking `rmtree` on non-directory backups.

    Transaction flow:
        if destination exists or is_symlink --> replace_path(destination, backup)
        --> replace_path(staging, destination)
        --> _fsync_directory_best_effort(destination.parent)
        [replace error] --> restore backup -> destination when backup intact
        [finally]       --> remove backup ONLY when destination is a real directory
    """
    backup = _unique_sibling_path(destination, label="backup")
    had_existing = destination.is_symlink() or destination.exists()
    if had_existing:
        replace_path(destination, backup)
    try:
        replace_path(staging, destination)
        _fsync_directory_best_effort(destination.parent)
    except BaseException:
        if (
            had_existing
            and (backup.is_symlink() or backup.exists())
            and not (destination.is_symlink() or destination.exists())
        ):
            replace_path(backup, destination)
            _fsync_directory_best_effort(destination.parent)
        raise
    finally:
        if destination.is_dir() and not destination.is_symlink():
            if backup.is_symlink() or backup.is_file():
                backup.unlink(missing_ok=True)
            elif backup.is_dir():
                remove_directory_tree(backup)
