# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Optional public/private Agent Skill discovery, five-tier resolution, and session snapshotting.

Resolves `--skill` CLI arguments and `BaseWorkflow.skills` declarations across priority tiers:
    1. Explicit filesystem path (`./my-skill`, `/abs/path/to/my-skill`, or `.../SKILL.md`)
    2. Project or repository private `local/skills/`
    3. Project or repository public `skills/`
    4. User-level private `<user_config_dir>/skills/` (`~/.config/forersi/skills/`)
    5. Packaged public `skills/` (`<prefix>/share/forersi/skills/`)

Any directory containing `SKILL.md` is treated as a leaf skill; targeting a parent category
directory expands deterministically to all leaf skills beneath it, while ambiguous bare names
across categories fail fast at CLI validation (exit code `2`). Active sessions snapshot mounted
skills physically into `<session>/runtime/skills/` (with `.claude-plugin/plugin.json` and
`skills/<slug>/SKILL.md`) so detached hosts, `forersi resume`, relocated sessions, `--ssh`
mirrors, and managed `rsi-default` inner sessions stay self-contained.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import re
import shutil
import sys
import sysconfig
from collections.abc import Iterable, Sequence
from contextlib import suppress
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path

from forersi.config import WorkflowConfig, user_config_dir
from forersi.sessions.location import resolve_enclosing_git_root
from forersi.utils.paths import (
    is_link_or_junction,
    remove_directory_tree,
    safe_expanduser,
    unlink_link_or_junction,
    write_private_text,
)

__all__ = [
    "CLAUDE_PLUGIN_DIR_NAME",
    "SESSION_SKILLS_DIR_NAME",
    "SKILLS_MANIFEST_FILENAME",
    "SKILL_FILENAME",
    "SKIPPED_SKILL_WALK_DIRS",
    "ResolvedSkill",
    "SnapshottedSkill",
    "assign_unique_skill_slugs",
    "build_antigravity_skills_manifest",
    "candidate_skill_roots",
    "discover_available_skills",
    "discover_unmounted_session_skills",
    "ensure_claude_skill_plugin_dir",
    "inherit_reference_session_skills",
    "initialize_session_skills",
    "load_snapshotted_session_skills",
    "normalize_skill_directories",
    "parse_skill_frontmatter",
    "resolve_skill_specs",
    "session_skills_root",
    "snapshot_session_skills",
]

SKILL_FILENAME = "SKILL.md"
SESSION_SKILLS_DIR_NAME = "skills"
SKILLS_MANIFEST_FILENAME = "manifest.json"
CLAUDE_PLUGIN_DIR_NAME = ".claude-plugin"
CLAUDE_PLUGIN_JSON_FILENAME = "plugin.json"

_SOURCE_REPO_ROOT = Path(__file__).resolve().parents[4]
_SAFE_SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")
SKIPPED_SKILL_WALK_DIRS = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        "build",
        "dist",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".claude-plugin",
        "shards",
    }
)


@dataclass(frozen=True, slots=True)
class ResolvedSkill:
    """Resolved leaf skill directory validated on disk before session snapshotting."""

    slug: str
    name: str
    description: str
    source_directory: Path
    skill_file: Path
    origin: str


@dataclass(frozen=True, slots=True)
class SnapshottedSkill:
    """Self-contained leaf skill materialized under `<session>/runtime/skills/skills/<slug>/`."""

    slug: str
    name: str
    description: str
    directory: Path
    skill_file: Path
    source_directory: str


# ------------------------------------------------------------------
# Discovery, five-tier resolution, and frontmatter parsing
# ------------------------------------------------------------------


def session_skills_root(session_directory: Path) -> Path:
    """Return `<session_directory>/runtime/skills`."""
    return (
        session_directory.expanduser().resolve()
        / WorkflowConfig.RUNTIME_DIR_NAME
        / SESSION_SKILLS_DIR_NAME
    )


def candidate_skill_roots(
    working_directory: Path | None = None,
) -> tuple[tuple[str, Path], ...]:
    """Return existing `(tier, directory)` skill roots in precedence order (`local`, `project`, `user`, `builtin`)."""
    base_wd = (working_directory or Path.cwd()).expanduser().resolve()
    git_root = resolve_enclosing_git_root(base_wd)
    builtin_source_skills = (_SOURCE_REPO_ROOT / "skills").resolve()

    raw_candidates: list[tuple[str, Path]] = [
        ("local", base_wd / "local" / "skills"),
        ("local", git_root / "local" / "skills"),
    ]
    if (_SOURCE_REPO_ROOT / "pyproject.toml").is_file():
        raw_candidates.append(("local", _SOURCE_REPO_ROOT / "local" / "skills"))

    for proj_root in (base_wd / "skills", git_root / "skills"):
        with suppress(OSError):
            if proj_root.is_dir() and proj_root.resolve() != builtin_source_skills:
                raw_candidates.append(("project", proj_root))

    raw_candidates.append(("user", user_config_dir() / "skills"))

    builtin_candidates: list[Path] = []
    if (_SOURCE_REPO_ROOT / "pyproject.toml").is_file():
        builtin_candidates.append(_SOURCE_REPO_ROOT / "skills")
    if packaged_dir := _packaged_skills_directory():
        builtin_candidates.append(packaged_dir)
    data_roots: list[Path] = [Path(sys.prefix), Path(sys.base_prefix)]
    if data_path := sysconfig.get_path("data"):
        data_roots.append(Path(data_path))
    for prefix in data_roots:
        builtin_candidates.append(prefix / "share" / "forersi" / "skills")
    builtin_candidates.append(_SOURCE_REPO_ROOT / "skills")
    for builtin_root in builtin_candidates:
        with suppress(OSError):
            if builtin_root.is_dir():
                raw_candidates.append(("builtin", builtin_root))
                break

    resolved: list[tuple[str, Path]] = []
    seen: set[Path] = set()
    for tier, root in raw_candidates:
        with suppress(OSError):
            if root.is_dir():
                canonical = root.resolve()
                if canonical not in seen:
                    seen.add(canonical)
                    resolved.append((tier, canonical))
    return tuple(resolved)


def parse_skill_frontmatter(skill_file: Path) -> tuple[str, str]:
    """Extract `(name, description)` from `SKILL.md` YAML frontmatter or Markdown fallback."""
    default_name = skill_file.parent.name
    try:
        text = skill_file.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return default_name, ""

    lines = text.splitlines()
    name = ""
    description = ""
    body_start = 0
    if lines and lines[0].strip() == "---":
        end_idx = next(
            (idx for idx in range(1, len(lines)) if lines[idx].strip() == "---"),
            None,
        )
        if end_idx is not None:
            body_start = end_idx + 1
            frontmatter_fields = _parse_simple_yaml_mapping(lines[1:end_idx])
            name = frontmatter_fields.get("name", "").strip()
            description = " ".join(frontmatter_fields.get("description", "").split())

    if not description:
        for raw_line in lines[body_start:]:
            stripped = raw_line.strip()
            if not stripped or stripped.startswith(("#", "<!--", "```")):
                continue
            description = " ".join(stripped.split())[:280]
            break

    return (name or default_name), description


def resolve_skill_specs(
    specs: Sequence[str | Path],
    *,
    working_directory: Path | None = None,
) -> tuple[ResolvedSkill, ...]:
    """Resolve CLI `--skill` and `BaseWorkflow.skills` entries into deduplicated `ResolvedSkill`s.

    Called by `cli.validation`, `BaseWorkflow.__init__`, `WorkflowRunner`, `inner_bootstrap`, and
    `overlay`. Validates non-empty UTF-8 `SKILL.md` plus symlink containment on every leaf skill
    and raises `ValueError` when a path/name does not exist, contains zero skills, or is ambiguous.

    Resolution tiers:
        explicit path (`Path` / `./` / `/` / `~`) --> relative path with `SKILL.md`
            --> `local/skills/` --> `skills/` --> `~/.config/forersi/skills/` --> packaged `skills/`
    """
    if not specs:
        return ()

    base_wd = (working_directory or Path.cwd()).expanduser().resolve()
    normalized_specs = _normalize_raw_skill_specs(specs, base_wd=base_wd)
    if not normalized_specs:
        return ()

    roots = candidate_skill_roots(base_wd)
    raw_matches: list[tuple[Path, str]] = []
    seen_dirs: set[Path] = set()

    for spec in normalized_specs:
        matched = _resolve_single_skill_spec(spec, base_wd=base_wd, roots=roots)
        for leaf_dir, origin in matched:
            resolved_dir = leaf_dir.resolve()
            _validate_leaf_skill_directory(resolved_dir)
            if resolved_dir not in seen_dirs:
                seen_dirs.add(resolved_dir)
                raw_matches.append((resolved_dir, origin))

    slugs = assign_unique_skill_slugs([directory for directory, _ in raw_matches])
    resolved_skills: list[ResolvedSkill] = []
    for (directory, origin), slug in zip(raw_matches, slugs, strict=True):
        skill_file = directory / SKILL_FILENAME
        name, description = parse_skill_frontmatter(skill_file)
        resolved_skills.append(
            ResolvedSkill(
                slug=slug,
                name=name,
                description=description,
                source_directory=directory,
                skill_file=skill_file,
                origin=origin,
            )
        )
    return tuple(resolved_skills)


def discover_available_skills(
    working_directory: Path | None = None,
) -> tuple[ResolvedSkill, ...]:
    """Discover all valid leaf skills across `local/skills/`, `skills/`, user config, and packaged roots."""
    base_wd = (working_directory or Path.cwd()).expanduser().resolve()
    roots = candidate_skill_roots(base_wd)
    raw_matches: list[tuple[Path, str, str, str]] = []
    seen_dirs: set[Path] = set()
    seen_names: set[str] = set()

    for tier, root_dir in roots:
        for leaf_dir in _collect_leaf_skill_dirs(root_dir):
            resolved_dir = leaf_dir.resolve()
            if resolved_dir in seen_dirs:
                continue
            try:
                _validate_leaf_skill_directory(resolved_dir)
            except (OSError, ValueError):
                continue
            skill_file = resolved_dir / SKILL_FILENAME
            name, description = parse_skill_frontmatter(skill_file)
            norm_name = _sanitize_skill_slug(name or resolved_dir.name).lower()
            seen_dirs.add(resolved_dir)
            if norm_name and norm_name in seen_names:
                continue
            if norm_name:
                seen_names.add(norm_name)
            raw_matches.append((resolved_dir, tier, name, description))

    if not raw_matches:
        return ()
    slugs = assign_unique_skill_slugs([directory for directory, _, _, _ in raw_matches])
    return tuple(
        ResolvedSkill(
            slug=slug,
            name=name,
            description=description,
            source_directory=directory,
            skill_file=directory / SKILL_FILENAME,
            origin=tier,
        )
        for (directory, tier, name, description), slug in zip(raw_matches, slugs, strict=True)
    )


def normalize_skill_directories(skill_directories: Sequence[Path]) -> tuple[Path, ...]:
    """Return deduplicated resolved leaf skill directories that contain `SKILL.md`."""
    resolved: list[Path] = []
    for raw_dir in skill_directories:
        expanded = safe_expanduser(raw_dir)
        if expanded is not None and (expanded / SKILL_FILENAME).is_file():
            resolved.append(expanded.resolve())
    return tuple(dict.fromkeys(resolved))


def assign_unique_skill_slugs(directories: Sequence[Path]) -> list[str]:
    """Assign collision-free filesystem slugs across `directories`, using parent names on collisions."""
    base_slugs = [_sanitize_skill_slug(d.name) for d in directories]
    counts: dict[str, int] = {}
    for slug in base_slugs:
        counts[slug] = counts.get(slug, 0) + 1

    assigned: list[str] = []
    occupied: set[str] = set()
    for directory, slug in zip(directories, base_slugs, strict=True):
        candidate = slug
        if counts[slug] > 1 and directory.parent.name:
            parent_slug = _sanitize_skill_slug(directory.parent.name)
            if parent_slug and parent_slug not in {"skills", "local"}:
                candidate = f"{parent_slug}-{slug}"
        unique = _next_available_slug(candidate, occupied)
        occupied.add(unique)
        assigned.append(unique)
    return assigned


# ------------------------------------------------------------------
# Session snapshotting, inheritance, and harness skill mount manifests
# ------------------------------------------------------------------


def load_snapshotted_session_skills(session_directory: Path) -> tuple[SnapshottedSkill, ...]:
    """Read materialized `SnapshottedSkill`s from `<session_directory>/runtime/skills/`."""
    root = session_skills_root(session_directory)
    skills_container = root / "skills"
    if is_link_or_junction(skills_container) or not skills_container.is_dir():
        return ()
    resolved_container = skills_container.resolve()

    manifest_entries: list[dict[str, object]] = []
    manifest_path = root / SKILLS_MANIFEST_FILENAME
    if manifest_path.is_file():
        with suppress(OSError, UnicodeError, json.JSONDecodeError):
            parsed = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(parsed, dict) and isinstance(parsed.get("skills"), list):
                manifest_entries = [item for item in parsed["skills"] if isinstance(item, dict)]

    loaded: list[SnapshottedSkill] = []
    seen_slugs: set[str] = set()
    for entry in manifest_entries:
        slug = str(entry.get("slug") or "").strip()
        if (
            not slug
            or slug in seen_slugs
            or slug in {".", ".."}
            or "/" in slug
            or "\\" in slug
            or Path(slug).parts != (slug,)
        ):
            continue
        raw_skill_dir = resolved_container / slug
        if is_link_or_junction(raw_skill_dir) or not raw_skill_dir.is_dir():
            continue
        skill_dir = raw_skill_dir.resolve()
        if skill_dir.parent != resolved_container:
            continue
        skill_file = raw_skill_dir / SKILL_FILENAME
        if not skill_file.is_file():
            continue
        if is_link_or_junction(skill_file):
            try:
                if not skill_file.resolve(strict=True).is_relative_to(skill_dir):
                    continue
            except OSError:
                continue
        seen_slugs.add(slug)
        fallback_name, fallback_desc = parse_skill_frontmatter(skill_file)
        name = str(entry.get("name") or "").strip() or fallback_name
        description = str(entry.get("description") or "").strip() or fallback_desc
        source_dir = str(entry.get("source_directory") or str(skill_dir))
        loaded.append(
            SnapshottedSkill(
                slug=slug,
                name=name,
                description=description,
                directory=skill_dir,
                skill_file=skill_dir / SKILL_FILENAME,
                source_directory=source_dir,
            )
        )

    with suppress(OSError):
        for child in sorted(resolved_container.iterdir()):
            if not child.is_dir() or is_link_or_junction(child) or child.name in seen_slugs:
                continue
            skill_file = child / SKILL_FILENAME
            if not skill_file.is_file():
                continue
            resolved_child = child.resolve()
            if is_link_or_junction(skill_file):
                try:
                    if not skill_file.resolve(strict=True).is_relative_to(resolved_child):
                        continue
                except OSError:
                    continue
            name, description = parse_skill_frontmatter(skill_file)
            seen_slugs.add(child.name)
            loaded.append(
                SnapshottedSkill(
                    slug=child.name,
                    name=name,
                    description=description,
                    directory=resolved_child,
                    skill_file=resolved_child / SKILL_FILENAME,
                    source_directory=str(resolved_child),
                )
            )
    return tuple(loaded)


def snapshot_session_skills(
    session_directory: Path,
    resolved_skills: Sequence[ResolvedSkill],
    *,
    additive: bool = False,
) -> tuple[SnapshottedSkill, ...]:
    """Materialize `resolved_skills` into `<session>/runtime/skills/` and write plugin metadata.

    Called by `initialize_session_skills`, `inherit_reference_session_skills`, `inner_bootstrap`,
    and `overlay`. Physically copies valid leaf skill files (excluding caches and out-of-bounds
    symlinks), reconciles duplicate slugs on additive resume, prunes removed skills and stale
    `shards/` when `additive=False`, and writes `.claude-plugin/plugin.json` plus `manifest.json`.
    """
    existing = load_snapshotted_session_skills(session_directory) if additive else ()
    if not resolved_skills and not existing:
        return ()

    root = session_skills_root(session_directory)
    skills_container = root / "skills"
    if is_link_or_junction(skills_container):
        unlink_link_or_junction(skills_container)
    skills_container.mkdir(mode=0o700, parents=True, exist_ok=True)

    merged_by_slug: dict[str, SnapshottedSkill] = {}
    slug_by_source: dict[str, str] = {}
    slug_by_name: dict[str, str] = {}
    stale_duplicate_dirs: list[Path] = []
    for item in existing:
        norm_existing_name = _sanitize_skill_slug(item.name or item.slug).lower()
        canonical_slug = slug_by_name.get(norm_existing_name)
        if canonical_slug is not None and canonical_slug != item.slug:
            base_prefix = f"{canonical_slug}-"
            if item.slug.startswith(base_prefix) and item.slug[len(base_prefix) :].isdecimal():
                stale_duplicate_dirs.append(item.directory)
                continue
        merged_by_slug[item.slug] = item
        slug_by_source[item.source_directory] = item.slug
        if norm_existing_name:
            slug_by_name.setdefault(norm_existing_name, item.slug)
    for stale_dir in stale_duplicate_dirs:
        if stale_dir.exists() and not is_link_or_junction(stale_dir):
            remove_directory_tree(stale_dir, ignore_errors=True)

    for skill in resolved_skills:
        source_str = str(skill.source_directory.resolve())
        norm_skill_name = _sanitize_skill_slug(skill.name or skill.slug).lower()
        if source_str in slug_by_source:
            target_slug = slug_by_source[source_str]
        elif norm_skill_name and norm_skill_name in slug_by_name:
            target_slug = slug_by_name[norm_skill_name]
        elif skill.slug not in merged_by_slug:
            target_slug = skill.slug
        else:
            existing_item = merged_by_slug[skill.slug]
            norm_existing = _sanitize_skill_slug(existing_item.name or existing_item.slug).lower()
            if (
                existing_item.source_directory == source_str
                or skill.source_directory.resolve() == existing_item.directory.resolve()
                or norm_existing == norm_skill_name
            ):
                target_slug = skill.slug
            else:
                target_slug = _next_available_slug(skill.slug, set(merged_by_slug))

        raw_target_dir = skills_container / target_slug
        if is_link_or_junction(raw_target_dir):
            unlink_link_or_junction(raw_target_dir)
        target_dir = raw_target_dir.resolve()
        if skill.source_directory.resolve() != target_dir:
            if raw_target_dir.exists():
                if raw_target_dir.is_dir():
                    remove_directory_tree(raw_target_dir, ignore_errors=True)
                else:
                    raw_target_dir.unlink(missing_ok=True)
            _materialize_skill_directory(skill.source_directory, target_dir, hardlink=False)

        skill_file = target_dir / SKILL_FILENAME
        name, description = parse_skill_frontmatter(skill_file)
        snapshotted = SnapshottedSkill(
            slug=target_slug,
            name=skill.name or name,
            description=skill.description or description,
            directory=target_dir,
            skill_file=skill_file,
            source_directory=source_str,
        )
        merged_by_slug[target_slug] = snapshotted
        slug_by_source[source_str] = target_slug
        if norm_skill_name:
            slug_by_name[norm_skill_name] = target_slug

    if not additive:
        active_slugs = set(merged_by_slug)
        with suppress(OSError):
            for entry in skills_container.iterdir():
                if entry.name not in active_slugs:
                    if is_link_or_junction(entry):
                        unlink_link_or_junction(entry)
                    elif entry.is_dir():
                        remove_directory_tree(entry, ignore_errors=True)
                    else:
                        entry.unlink(missing_ok=True)
        shards_dir = root / "shards"
        if is_link_or_junction(shards_dir):
            unlink_link_or_junction(shards_dir)
        elif shards_dir.exists():
            remove_directory_tree(shards_dir, ignore_errors=True)

    final_skills = tuple(merged_by_slug.values())
    _write_claude_plugin_manifest(root, plugin_name="forersi-session-skills")
    _write_skills_manifest(root, final_skills)
    return final_skills


def initialize_session_skills(
    session_directory: Path,
    *,
    declared_skills: Sequence[str | Path],
    config_skills: Sequence[str | Path],
    workflow_base_dir: Path,
) -> tuple[SnapshottedSkill, ...]:
    """Resolve workflow + CLI skill specs and materialize `<session>/runtime/skills/`.

    Called by `BaseWorkflow.__init__`. Preserves already-snapshotted skills additively on resume
    and reloads existing snapshots when no new specs are supplied.
    """
    has_existing = (session_skills_root(session_directory) / SESSION_SKILLS_DIR_NAME).is_dir()
    resolved_list: list[ResolvedSkill] = []
    if declared_skills:
        resolved_list.extend(
            resolve_skill_specs(declared_skills, working_directory=workflow_base_dir)
        )
    if config_skills:
        resolved_list.extend(
            resolve_skill_specs(config_skills, working_directory=Path.cwd().resolve())
        )
    if resolved_list:
        return snapshot_session_skills(
            session_directory,
            resolved_list,
            additive=has_existing,
        )
    if has_existing:
        return load_snapshotted_session_skills(session_directory)
    return ()


def discover_unmounted_session_skills(
    working_directory: Path,
    mounted_skills: Sequence[SnapshottedSkill],
) -> tuple[ResolvedSkill, ...]:
    """Return valid optional skills in `local/skills/` and `skills/` not yet mounted on a session."""
    mounted_keys = _mounted_skill_identity_keys(mounted_skills)
    discovered = discover_available_skills(working_directory)
    return tuple(
        item
        for item in discovered
        if item.slug.lower() not in mounted_keys
        and item.name.lower() not in mounted_keys
        and str(item.source_directory.resolve()) not in mounted_keys
    )


def inherit_reference_session_skills(
    session_directory: Path,
    reference_directories: Sequence[Path],
    mounted_skills: Sequence[SnapshottedSkill],
    *,
    workflow_base_dir: Path,
) -> tuple[SnapshottedSkill, ...] | None:
    """Additively snapshot skills from `--reference` sessions not already mounted on this session.

    Returns the updated `SnapshottedSkill` tuple when new reference skills were snapshotted, or
    `None` when nothing changed or snapshot resolution failed safely.
    """
    existing_keys = _mounted_skill_identity_keys(mounted_skills)
    inherited_dirs: list[Path] = []
    for ref_dir in reference_directories:
        for snap in load_snapshotted_session_skills(ref_dir):
            if (
                snap.skill_file.is_file()
                and snap.slug.lower() not in existing_keys
                and snap.name.lower() not in existing_keys
                and snap.directory not in inherited_dirs
            ):
                inherited_dirs.append(snap.directory)
    if not inherited_dirs:
        return None
    with suppress(OSError, ValueError):
        resolved_extra = resolve_skill_specs(inherited_dirs, working_directory=workflow_base_dir)
        return snapshot_session_skills(session_directory, resolved_extra, additive=True)
    return None


def ensure_claude_skill_plugin_dir(
    skill_directories: Sequence[Path],
    *,
    base_root: Path | None = None,
) -> Path | None:
    """Return a Claude `--plugin-dir` root containing `.claude-plugin/plugin.json` and `skills/<slug>/`.

    Reuses `<session>/runtime/skills/` directly when its exact materialized skill set matches
    `skill_directories`; otherwise builds a deterministic content-addressed shard under
    `<base_root>/shards/plugin-<digest>` (or `<user_config_dir>/.runtime-skill-shards/`).
    """
    resolved_dirs = normalize_skill_directories(skill_directories)
    if not resolved_dirs:
        return None

    inferred_root = base_root.expanduser().resolve() if base_root is not None else None
    if inferred_root is None:
        first_parent = resolved_dirs[0].parent
        if (
            first_parent.name == "skills"
            and (
                first_parent.parent / CLAUDE_PLUGIN_DIR_NAME / CLAUDE_PLUGIN_JSON_FILENAME
            ).is_file()
        ):
            inferred_root = first_parent.parent.resolve()

    if inferred_root is not None:
        full_container = inferred_root / "skills"
        if (
            full_container.is_dir()
            and (inferred_root / CLAUDE_PLUGIN_DIR_NAME / CLAUDE_PLUGIN_JSON_FILENAME).is_file()
        ):
            all_container_dirs = {
                child.resolve()
                for child in full_container.iterdir()
                if child.is_dir() and (child / SKILL_FILENAME).is_file()
            }
            if all_container_dirs == set(resolved_dirs):
                return inferred_root

    digest = hashlib.sha256(
        "\n".join(str(d) for d in sorted(resolved_dirs)).encode("utf-8")
    ).hexdigest()[:12]
    shard_parent = (
        inferred_root / "shards"
        if inferred_root is not None
        else (user_config_dir() / ".runtime-skill-shards")
    )
    raw_shard_root = shard_parent / f"plugin-{digest}"
    if is_link_or_junction(raw_shard_root):
        unlink_link_or_junction(raw_shard_root)
    shard_root = raw_shard_root.resolve()
    shard_skills = shard_root / "skills"
    used_slugs = assign_unique_skill_slugs(resolved_dirs)
    if (shard_root / CLAUDE_PLUGIN_DIR_NAME / CLAUDE_PLUGIN_JSON_FILENAME).is_file() and all(
        (shard_skills / slug / SKILL_FILENAME).is_file() for slug in used_slugs
    ):
        return shard_root

    if raw_shard_root.exists():
        if raw_shard_root.is_dir():
            remove_directory_tree(raw_shard_root, ignore_errors=True)
        else:
            raw_shard_root.unlink(missing_ok=True)
    shard_skills.mkdir(mode=0o700, parents=True, exist_ok=True)
    for source_dir, slug in zip(resolved_dirs, used_slugs, strict=True):
        _materialize_skill_directory(source_dir, shard_skills / slug, hardlink=True)
    _write_claude_plugin_manifest(shard_root, plugin_name=f"forersi-skills-{digest}")
    return shard_root


def build_antigravity_skills_manifest(
    skill_directories: Sequence[Path],
) -> dict[str, object] | None:
    """Build `.agents/skills.json` `entries` payload (1-level parent scan + `include_only`) for Antigravity."""
    resolved_dirs = normalize_skill_directories(skill_directories)
    if not resolved_dirs:
        return None
    grouped: dict[Path, list[str]] = {}
    for directory in resolved_dirs:
        parent = directory.parent.resolve()
        names = grouped.setdefault(parent, [])
        if directory.name not in names:
            names.append(directory.name)
    entries = [
        {"path": str(parent_dir), "include_only": names} for parent_dir, names in grouped.items()
    ]
    return {"entries": entries}


# ------------------------------------------------------------------
# Internal discovery, disambiguation, frontmatter, and snapshot helpers
# ------------------------------------------------------------------


@functools.cache
def _packaged_skills_directory() -> Path | None:
    """Locate packaged `share/forersi/skills` via `importlib.metadata` across wheel overlays."""
    try:
        package = distribution("forersi")
    except PackageNotFoundError:
        return None

    marker = ("share", "forersi", "skills")
    for record in package.files or ():
        parts = record.parts
        for idx in range(len(parts) - len(marker) + 1):
            if parts[idx : idx + len(marker)] == marker:
                located = Path(str(package.locate_file(record)))
                tail_depth = len(parts) - (idx + len(marker))
                candidate = located
                for _ in range(tail_depth):
                    candidate = candidate.parent
                with suppress(OSError):
                    if candidate.is_dir():
                        return candidate.resolve()
                break
    return None


def _mounted_skill_identity_keys(mounted_skills: Sequence[SnapshottedSkill]) -> set[str]:
    """Build case-insensitive slug/name + canonical source path keys for mounted skills."""
    return {
        *(skill.slug.lower() for skill in mounted_skills),
        *(skill.name.lower() for skill in mounted_skills),
        *(str(Path(skill.source_directory).resolve()) for skill in mounted_skills),
    }


def _normalize_raw_skill_specs(
    specs: Sequence[str | Path],
    *,
    base_wd: Path,
) -> list[str | Path]:
    """Flatten comma-separated string specs while preserving existing paths containing commas."""
    normalized: list[str | Path] = []
    for entry in specs:
        if isinstance(entry, Path):
            normalized.append(entry)
            continue
        raw = str(entry).strip()
        if not raw:
            continue
        expanded = safe_expanduser(raw)
        path_exists = False
        if expanded is not None:
            with suppress(OSError):
                path_exists = expanded.exists() or (
                    not expanded.is_absolute() and (base_wd / expanded).exists()
                )
        parts = (raw,) if ("," not in raw or path_exists) else tuple(raw.split(","))
        for part in parts:
            cleaned = part.strip()
            if cleaned:
                normalized.append(cleaned)
    return normalized


def _is_explicit_filesystem_spec(raw: str) -> bool:
    """Return whether `raw` explicitly uses path anchors (`/`, `./`, `../`, `~`, `.`, `\\`, or drive)."""
    return (
        raw in {".", ".."}
        or raw.startswith(("/", "./", "../", "~"))
        or "\\" in raw
        or (len(raw) >= 2 and raw[0].isalpha() and raw[1] == ":")
    )


def _resolve_single_skill_spec(
    spec: str | Path,
    *,
    base_wd: Path,
    roots: Sequence[tuple[str, Path]],
) -> list[tuple[Path, str]]:
    """Resolve one `spec` into `[(leaf_skill_dir, origin), ...]` or raise `ValueError`."""
    if isinstance(spec, Path):
        return [
            (d, "path")
            for d in _expand_explicit_skill_path(spec, base_wd=base_wd, raw_label=str(spec))
        ]

    raw = spec.strip()
    if _is_explicit_filesystem_spec(raw):
        return [
            (d, "path")
            for d in _expand_explicit_skill_path(Path(raw), base_wd=base_wd, raw_label=raw)
        ]

    # Check relative path in `base_wd` if it exists and contains at least one leaf `SKILL.md`
    # (skipping a top-level `skills/` folder that contains only README files and zero skills).
    local_candidate = safe_expanduser(base_wd / raw)
    root_paths = {root_dir for _, root_dir in roots}
    if (
        local_candidate is not None
        and local_candidate.exists()
        and local_candidate.resolve() not in root_paths
    ):
        if local_candidate.is_file() and local_candidate.name == SKILL_FILENAME:
            return [(local_candidate.parent.resolve(), "path")]
        if local_candidate.is_dir():
            local_leaves = _collect_leaf_skill_dirs(local_candidate)
            if local_leaves:
                return [(d, "path") for d in local_leaves]

    normalized_rel = raw.replace("\\", "/").strip("/")
    if not normalized_rel:
        raise ValueError(f"Invalid empty --skill target: {spec!r}.")

    tiers = ("local", "project", "user", "builtin")
    if "/" in normalized_rel:
        for tier in tiers:
            tier_matches: list[tuple[Path, str]] = []
            for root_tier, root_dir in roots:
                if root_tier != tier:
                    continue
                target = (root_dir / normalized_rel).resolve()
                if not target.is_relative_to(root_dir) or not target.exists():
                    continue
                if target.is_file() and target.name == SKILL_FILENAME:
                    tier_matches.append((target.parent, tier))
                elif target.is_dir():
                    tier_matches.extend((d, tier) for d in _collect_leaf_skill_dirs(target))
            if tier_matches:
                return tier_matches
        raise ValueError(
            f"Skill {raw!r} not found (searched local/skills/, skills/, {user_config_dir() / 'skills'}, and packaged skills/)."
        )

    # Bare name without `/`: check tier-by-tier with strict disambiguation across categories.
    for tier in tiers:
        tier_roots = [root_dir for root_tier, root_dir in roots if root_tier == tier]
        if not tier_roots:
            continue

        leaf_candidates: list[tuple[Path, Path]] = []
        seen_leaf_dirs: set[Path] = set()
        seen_leaf_rels: set[str] = set()
        for root_dir in tier_roots:
            for leaf_dir in _collect_leaf_skill_dirs(root_dir):
                if leaf_dir in seen_leaf_dirs:
                    continue
                fm_name, _ = parse_skill_frontmatter(leaf_dir / SKILL_FILENAME)
                if leaf_dir.name == normalized_rel or fm_name == normalized_rel:
                    rel_label = leaf_dir.relative_to(root_dir).as_posix()
                    seen_leaf_dirs.add(leaf_dir)
                    if rel_label in seen_leaf_rels:
                        continue
                    seen_leaf_rels.add(rel_label)
                    leaf_candidates.append((root_dir, leaf_dir))

        if len(leaf_candidates) == 1:
            return [(leaf_candidates[0][1], tier)]
        if len(leaf_candidates) > 1:
            labels = [
                leaf_dir.relative_to(root_dir).as_posix() for root_dir, leaf_dir in leaf_candidates
            ]
            raise ValueError(
                f"Skill name {raw!r} is ambiguous across multiple categories: "
                f"{', '.join(labels)}. Pass '<category>/{raw}' or an explicit path."
            )

        category_candidates: list[tuple[Path, Path, list[Path]]] = []
        seen_cat_dirs: set[Path] = set()
        seen_cat_rels: set[str] = set()
        for root_dir in tier_roots:
            for cat_dir in _collect_category_dirs_by_name(root_dir, normalized_rel):
                if cat_dir in seen_cat_dirs:
                    continue
                leaves = _collect_leaf_skill_dirs(cat_dir)
                if leaves:
                    rel_label = cat_dir.relative_to(root_dir).as_posix()
                    seen_cat_dirs.add(cat_dir)
                    if rel_label in seen_cat_rels:
                        continue
                    seen_cat_rels.add(rel_label)
                    category_candidates.append((root_dir, cat_dir, leaves))

        if len(category_candidates) == 1:
            return [(d, tier) for d in category_candidates[0][2]]
        if len(category_candidates) > 1:
            labels = [
                cat_dir.relative_to(root_dir).as_posix()
                for root_dir, cat_dir, _ in category_candidates
            ]
            raise ValueError(
                f"Skill category {raw!r} is ambiguous across multiple paths: "
                f"{', '.join(labels)}. Pass an explicit relative category path."
            )

    raise ValueError(
        f"Skill {raw!r} not found (searched local/skills/, skills/, {user_config_dir() / 'skills'}, and packaged skills/)."
    )


def _validate_leaf_skill_directory(skill_dir: Path) -> None:
    """Verify `skill_dir` has a non-empty `SKILL.md` and zero dangling or out-of-bounds links."""
    resolved_root = skill_dir.resolve()
    skill_file = skill_dir / SKILL_FILENAME
    if is_link_or_junction(skill_file):
        try:
            target_skill = skill_file.resolve(strict=True)
        except OSError as error:
            raise ValueError(f"Skill file {skill_file} is a dangling symbolic link.") from error
        if not target_skill.is_relative_to(resolved_root):
            raise ValueError(
                f"Skill file {skill_file} points outside its skill directory ({target_skill})."
            )
    if not skill_file.is_file():
        raise ValueError(f"Missing {SKILL_FILENAME} in skill directory: {skill_dir}")
    try:
        content = skill_file.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise ValueError(f"Unreadable UTF-8 {SKILL_FILENAME} in {skill_dir}: {error}") from error
    if not content.strip():
        raise ValueError(f"Skill file {skill_file} must not be empty.")

    def check_links(current: Path) -> None:
        try:
            entries = sorted(current.iterdir(), key=lambda p: p.name)
        except OSError:
            return
        for entry in entries:
            if entry.name in SKIPPED_SKILL_WALK_DIRS:
                continue
            if is_link_or_junction(entry):
                try:
                    resolved_target = entry.resolve(strict=True)
                except OSError as error:
                    raise ValueError(
                        f"Skill directory {resolved_root} contains a dangling symbolic link: {entry}"
                    ) from error
                if not resolved_target.is_relative_to(resolved_root):
                    raise ValueError(
                        f"Skill directory {resolved_root} contains an out-of-bounds symbolic link: "
                        f"{entry} -> {resolved_target}"
                    )
                continue
            if entry.is_dir():
                check_links(entry)

    check_links(resolved_root)


def _expand_explicit_skill_path(
    path_spec: Path,
    *,
    base_wd: Path,
    raw_label: str,
) -> list[Path]:
    """Validate an explicit filesystem skill path and expand it to 1+ leaf skill directories."""
    expanded = safe_expanduser(path_spec)
    if expanded is None:
        raise ValueError(f"Skill path not found: {raw_label}")
    candidate = expanded.resolve() if expanded.is_absolute() else (base_wd / expanded).resolve()
    if not candidate.exists():
        raise ValueError(f"Skill path not found: {raw_label}")
    if candidate.is_file():
        if candidate.name != SKILL_FILENAME:
            raise ValueError(
                f"Skill file path must point to {SKILL_FILENAME} or a skill directory: {raw_label}"
            )
        return [candidate.parent.resolve()]
    if not candidate.is_dir():
        raise ValueError(f"Skill path is not a directory: {raw_label}")
    leaves = _collect_leaf_skill_dirs(candidate)
    if not leaves:
        raise ValueError(f"No {SKILL_FILENAME} found under skill directory: {raw_label}")
    return leaves


def _collect_leaf_skill_dirs(root: Path) -> list[Path]:
    """Recursively collect leaf skill directories containing `SKILL.md` in deterministic order."""
    resolved_root = root.expanduser().resolve()
    if not resolved_root.is_dir():
        return []
    if (resolved_root / SKILL_FILENAME).is_file():
        return [resolved_root]

    found: list[Path] = []

    def walk(current: Path) -> None:
        try:
            children = sorted(current.iterdir(), key=lambda p: p.name)
        except OSError:
            return
        for child in children:
            if (
                not child.is_dir()
                or is_link_or_junction(child)
                or child.name.startswith(".")
                or child.name in SKIPPED_SKILL_WALK_DIRS
            ):
                continue
            if (child / SKILL_FILENAME).is_file():
                found.append(child.resolve())
            else:
                walk(child)

    walk(resolved_root)
    return found


def _collect_category_dirs_by_name(root: Path, target_name: str) -> list[Path]:
    """Collect non-leaf category directories under `root` whose basename equals `target_name`."""
    resolved_root = root.expanduser().resolve()
    matches: list[Path] = []

    def walk(current: Path) -> None:
        try:
            children = sorted(current.iterdir(), key=lambda p: p.name)
        except OSError:
            return
        for child in children:
            if (
                not child.is_dir()
                or is_link_or_junction(child)
                or child.name.startswith(".")
                or child.name in SKIPPED_SKILL_WALK_DIRS
                or (child / SKILL_FILENAME).is_file()
            ):
                continue
            if child.name == target_name:
                matches.append(child.resolve())
            walk(child)

    walk(resolved_root)
    return matches


def _parse_simple_yaml_mapping(lines: Sequence[str]) -> dict[str, str]:
    """Parse flat `key: value` (including folded/block scalars) from `SKILL.md` YAML frontmatter."""
    result: dict[str, str] = {}
    idx = 0
    while idx < len(lines):
        raw = lines[idx]
        stripped = raw.strip()
        if not stripped or stripped.startswith("#") or ":" not in raw or raw[:1].isspace():
            idx += 1
            continue
        key, _, rest = raw.partition(":")
        clean_key = key.strip()
        value = rest.strip()
        if value in {"|", ">", "|-", ">-", "|+", ">+"}:
            block_lines: list[str] = []
            idx += 1
            while idx < len(lines):
                cont = lines[idx]
                if cont.strip() and not cont[:1].isspace():
                    break
                block_lines.append(cont.strip())
                idx += 1
            result[clean_key] = " ".join(part for part in block_lines if part)
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        result[clean_key] = value
        idx += 1
    return result


def _sanitize_skill_slug(raw_name: str) -> str:
    """Normalize `raw_name` to a safe filesystem directory slug."""
    cleaned = _SAFE_SLUG_RE.sub("-", raw_name.strip()).strip("-.")
    return cleaned or "skill"


def _next_available_slug(base_slug: str, occupied: set[str]) -> str:
    """Return `base_slug` or `<base_slug>-2`, `<base_slug>-3`, ... not in `occupied`."""
    if base_slug not in occupied:
        return base_slug
    counter = 2
    while f"{base_slug}-{counter}" in occupied:
        counter += 1
    return f"{base_slug}-{counter}"


def _iter_skill_files(source_dir: Path) -> Iterable[tuple[Path, Path]]:
    """Yield `(source_file, relative_path)` pairs inside `source_dir`, skipping caches and outside links."""
    resolved_root = source_dir.resolve()

    def walk(current: Path) -> Iterable[tuple[Path, Path]]:
        try:
            entries = sorted(current.iterdir(), key=lambda p: p.name)
        except OSError:
            return
        for entry in entries:
            if entry.name in SKIPPED_SKILL_WALK_DIRS or entry.name.endswith(
                (".pyc", ".pyo", ".DS_Store")
            ):
                continue
            if is_link_or_junction(entry):
                with suppress(OSError):
                    target = entry.resolve()
                    if target.is_file() and target.is_relative_to(resolved_root):
                        yield target, entry.relative_to(resolved_root)
                continue
            if entry.is_dir():
                yield from walk(entry)
            elif entry.is_file():
                yield entry, entry.relative_to(resolved_root)

    yield from walk(resolved_root)


def _materialize_skill_directory(
    source_dir: Path,
    target_dir: Path,
    *,
    hardlink: bool,
) -> None:
    """Materialize valid files from `source_dir` into `target_dir` via copy or hardlink fallback."""
    target_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    for source_file, rel_path in _iter_skill_files(source_dir):
        destination = target_dir / rel_path
        destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if hardlink:
            try:
                os.link(source_file, destination)
                continue
            except OSError:
                pass
        shutil.copy2(source_file, destination)


def _write_claude_plugin_manifest(plugin_root: Path, *, plugin_name: str) -> None:
    """Write `.claude-plugin/plugin.json` inside `plugin_root` for `claude --plugin-dir`."""
    manifest_dir = plugin_root / CLAUDE_PLUGIN_DIR_NAME
    manifest_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    payload = {
        "name": plugin_name,
        "version": "1.0.0",
        "description": "ForeRSI dynamically mounted session skills.",
    }
    write_private_text(
        manifest_dir / CLAUDE_PLUGIN_JSON_FILENAME,
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
    )


def _write_skills_manifest(root: Path, skills: Sequence[SnapshottedSkill]) -> None:
    """Persist `<session>/runtime/skills/manifest.json`."""
    payload = {
        "skills": [
            {
                "slug": item.slug,
                "name": item.name,
                "description": item.description,
                "source_directory": item.source_directory,
            }
            for item in skills
        ]
    }
    write_private_text(
        root / SKILLS_MANIFEST_FILENAME,
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
    )
