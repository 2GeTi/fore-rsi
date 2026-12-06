# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Session `<session>/meta_workflow/` artifact store, validator, and `base_patches/` recorder.

`MetaWorkflowStore` enforces ForeRSI's Layer-2 workspace boundary across writers and viewers:
  1. Task-evolved workflow code, `.j2` prompt overlays, built-in `knowledge_base/` entries, and
     immutable `revisions/v1..v3/` snapshots live strictly inside `<session>/meta_workflow/`.
  2. Proposed improvements to ForeRSI's own `base` modules (`default`, `inference`,
     `workflow_runtimes`, `agent_runtimes`, `terminal`) are recorded as unified diff `.patch`
     and rationale `.md` files under `<session>/meta_workflow/base_patches/` for human review,
     while installed ForeRSI source files are verified untouched.
"""

from __future__ import annotations

import importlib.util
import inspect
import json
import re
import shutil
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from itertools import count
from pathlib import Path, PurePosixPath
from types import ModuleType
from typing import Any, Literal

from jinja2 import (
    ChoiceLoader,
    Environment,
    FileSystemLoader,
    PrefixLoader,
    TemplateError,
)
from jinja2.meta import find_referenced_templates
from pydantic import BaseModel, ConfigDict, Field

from forersi.utils.paths import remove_directory_tree, write_private_text
from forersi.workflow_runtimes.base_workflow import BaseWorkflow
from forersi.workflow_runtimes.knowledge_base import (
    INDEX_FILENAME,
    KNOWLEDGE_BASE_DIR_NAME,
    KNOWLEDGE_KIND,
    META_KNOWLEDGE_KIND,
    validate_knowledge_tree,
)
from forersi.workflow_runtimes.types import RequiredText, SingleLineText

__all__ = [
    "BASE_PATCHES_DIR_NAME",
    "CHANGELOG_FILENAME",
    "MANIFEST_FILENAME",
    "MAX_META_REVISIONS",
    "META_WORKFLOW_DIR_NAME",
    "REVISIONS_DIR_NAME",
    "BasePatchRecord",
    "MetaActiveStage",
    "MetaRevisionRecord",
    "MetaRevisionStage",
    "MetaWorkflowManifest",
    "MetaWorkflowStore",
    "SourceStatMap",
    "load_workflow_class_from_file",
    "read_enclosing_manifest",
    "resolve_workflow_path_spec",
    "snapshot_source_tree_stats",
]

META_WORKFLOW_DIR_NAME = "meta_workflow"
MANIFEST_FILENAME = "manifest.json"
CHANGELOG_FILENAME = "changelog.md"
BASE_PATCHES_DIR_NAME = "base_patches"
REVISIONS_DIR_NAME = "revisions"
MAX_META_REVISIONS = 3
PYTHON_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
PATCH_SLUG_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
REVISION_DIR_RE = re.compile(r"^v\d+$")
DYNAMIC_MODULE_SEQ = count(1)
GUARDED_SOURCE_SUFFIXES = frozenset({".py", ".j2", ".md", ".toml", ".rs"})
EMPTY_KB_INDEX_STUBS = frozenset({"# Knowledge Index", "# Meta-Knowledge Index"})

type MetaRevisionStage = Literal["bootstrap", "probe", "co_evolve"]
type MetaActiveStage = Literal[
    "bootstrapping",
    "probing",
    "evolving_probe",
    "observing",
    "evolving_coevolve",
    "converged",
]
type SourceStatMap = dict[Path, tuple[int, int, bytes]]


class MetaRevisionRecord(BaseModel):
    """Metadata recorded in `manifest.json` for one accepted workflow evolution (`v1..v3`)."""

    model_config = ConfigDict(extra="forbid", strict=True)
    revision: int = Field(ge=1, le=MAX_META_REVISIONS)
    stage: MetaRevisionStage
    summary: RequiredText
    changed_files: list[SingleLineText] = Field(default_factory=list)
    explorer_concurrency_cap: int | None = Field(default=None, ge=1)
    pool_item_count: int = Field(default=0, ge=0)
    recorded_at: SingleLineText


class BasePatchRecord(BaseModel):
    """Metadata for one proposed unified diff targeting ForeRSI's `base` codebase."""

    model_config = ConfigDict(extra="forbid", strict=True)
    slug: SingleLineText
    title: SingleLineText
    target_files: list[SingleLineText]
    patch_file: SingleLineText
    rationale_file: SingleLineText
    recorded_at: SingleLineText


class MetaWorkflowManifest(BaseModel):
    """Persistent state of `<session>/meta_workflow/manifest.json` across runs, resumes, and viewers."""

    model_config = ConfigDict(extra="forbid", strict=True, validate_assignment=True)
    workflow_slug: SingleLineText
    class_name: SingleLineText
    base_workflow_name: SingleLineText
    base_import_module: SingleLineText
    base_class_name: SingleLineText
    seeded_from: SingleLineText | None = None
    revision: int = Field(default=0, ge=0, le=MAX_META_REVISIONS)
    max_revisions: int = Field(default=MAX_META_REVISIONS, ge=1, le=MAX_META_REVISIONS)
    converged: bool = False
    active_stage: MetaActiveStage | None = None
    history: list[MetaRevisionRecord] = Field(default_factory=list)
    base_patches: list[BasePatchRecord] = Field(default_factory=list)

    def resolved_active_stage(self) -> MetaActiveStage:
        """Return explicit `active_stage` or derive standby/converged phase from `(revision, converged)`."""
        if self.active_stage is not None:
            return self.active_stage
        if self.converged or self.revision >= self.max_revisions:
            return "converged"
        if self.revision == 0:
            return "probing" if self.seeded_from is not None else "bootstrapping"
        if self.history and self.history[-1].stage != "bootstrap":
            return "observing"
        if self.revision == 1:
            return "probing"
        return "observing"

    @property
    def is_evolving_round(self) -> bool:
        """Return whether `MetaArchitect`/`MetaChecker` is actively crafting or auditing a revision."""
        return self.resolved_active_stage() in (
            "bootstrapping",
            "evolving_probe",
            "evolving_coevolve",
        )


class MetaWorkflowStore:
    """Own scaffolding, validation, revision snapshots, and base patches under `<session>/meta_workflow/`.

    Store lifecycle:
        `ensure_scaffold()` --> create `manifest.json`, `<slug>/workflow.py`, `prompts/`,
                                `knowledge_base/{knowledge,meta-knowledge}/index.md`, `base_patches/`
            --> `set_active_stage()` --> publish live `bootstrapping` / `probing` / `evolving_*` state
            --> `validate_package()` --> check symlink containment, load `workflow.py:<ClassName>`,
                                         compile `.j2` overlays against `fallback_prompts_dirs`,
                                         and run `validate_knowledge_tree()`
            --> `commit_revision()`  --> bump `revision` (`<= 3`), snapshot `revisions/vK/`,
                                         and update `changelog.md` & `<slug>/README.md`
            --> `record_base_patch()` --> validate unified diff & write `base_patches/<slug>.{patch,md}`
    """

    def __init__(
        self,
        session_directory: Path,
        *,
        base_workflow_name: str = "default",
        base_import_module: str = "forersi.rsi_workflows.default.workflow",
        base_class_name: str = "DefaultWorkflow",
    ) -> None:
        """Bind `<session_directory>/meta_workflow` without mutating disk on read-only inspection."""
        self.session_directory = session_directory.resolve()
        self.directory = self.session_directory / META_WORKFLOW_DIR_NAME
        self.manifest_path = self.directory / MANIFEST_FILENAME
        self.changelog_path = self.directory / CHANGELOG_FILENAME
        self.base_patches_dir = self.directory / BASE_PATCHES_DIR_NAME
        self.revisions_dir = self.directory / REVISIONS_DIR_NAME
        clean_base = re.sub(r"[^a-z0-9_]+", "_", base_workflow_name.lower()).strip("_") or "default"
        self.default_slug = f"evolved_{clean_base}"
        pascal = "".join(part.capitalize() for part in clean_base.split("_") if part) or "Default"
        self.default_class_name = f"Evolved{pascal}Workflow"
        self.base_workflow_name = base_workflow_name
        self.base_import_module = base_import_module
        self.base_class_name = base_class_name

    def read_manifest(self) -> MetaWorkflowManifest | None:
        """Read `manifest.json` if present on disk, returning `None` before scaffolding."""
        if not self.manifest_path.is_file():
            return None
        raw = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        return MetaWorkflowManifest.model_validate(raw)

    def manifest_or_default(self) -> MetaWorkflowManifest:
        """Return persisted `manifest.json` or an in-memory default without touching disk."""
        existing = self.read_manifest()
        if existing is not None:
            return existing
        return MetaWorkflowManifest(
            workflow_slug=self.default_slug,
            class_name=self.default_class_name,
            base_workflow_name=self.base_workflow_name,
            base_import_module=self.base_import_module,
            base_class_name=self.base_class_name,
        )

    def package_directory(self, manifest: MetaWorkflowManifest | None = None) -> Path:
        """Return `<session>/meta_workflow/<workflow_slug>`."""
        active = manifest or self.read_manifest()
        slug = active.workflow_slug if active is not None else self.default_slug
        return self.directory / slug

    def revision_snapshot_directory(self, revision: int) -> Path:
        """Return `<session>/meta_workflow/revisions/v<revision>`."""
        return self.revisions_dir / f"v{revision}"

    def active_package_directory(self, manifest: MetaWorkflowManifest | None = None) -> Path:
        """Return the immutable committed `revisions/vK/` (or seeded `v0/`) snapshot when available."""
        active = manifest or self.read_manifest()
        if active is not None and (active.revision >= 1 or active.seeded_from is not None):
            snap = self.revision_snapshot_directory(active.revision)
            if snap.is_dir():
                return snap
        return self.package_directory(active)

    def restore_working_package(self, manifest: MetaWorkflowManifest | None = None) -> None:
        """Reset `<slug>/` to the latest committed `revisions/vK/` (or seeded `v0/`) snapshot.

        Called by `MetaEvolutionSubflow.run_round` whenever an evolution attempt is rejected,
        cancelled, or interrupted so unapproved edits never linger in `<slug>/`.
        """
        active = manifest or self.read_manifest()
        if active is None:
            return
        pkg = self.package_directory(active)
        if active.revision >= 1 or active.seeded_from is not None:
            snap = self.revision_snapshot_directory(active.revision)
            if snap.is_dir():
                if pkg.exists():
                    remove_directory_tree(pkg)
                shutil.copytree(
                    snap,
                    pkg,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
                )
                return
        if pkg.exists():
            remove_directory_tree(pkg)
        self.ensure_package_files(active)

    def workflow_file_spec(self, manifest: MetaWorkflowManifest | None = None) -> str:
        """Return the canonical `--workflow <abs_path>/workflow.py:<ClassName>` spec."""
        active = manifest or self.read_manifest()
        cls_name = active.class_name if active is not None else self.default_class_name
        wf_file = self.package_directory(active) / "workflow.py"
        return f"{wf_file.resolve()}:{cls_name}"

    def list_package_files(
        self,
        manifest: MetaWorkflowManifest | None = None,
        *,
        revision: int | None = None,
    ) -> list[tuple[str, Path]]:
        """Return ordered `(relative_posix_path, file_path)` inspectable files in `<slug>/` (or `revisions/vK/`).

        Orders `workflow.py` first, `.j2` prompt overlays second, `knowledge_base/` entries third,
        and remaining files last while skipping `__pycache__`, untouched `__init__.py`, and empty
        knowledge index stubs so TUI viewers show concrete workflow code and assets directly.
        """
        active = manifest or self.read_manifest()
        if active is None:
            return []
        snap_dir = self.revision_snapshot_directory(revision) if revision is not None else None
        pkg = snap_dir if (snap_dir is not None and snap_dir.is_dir()) else self.package_directory(active)
        if not pkg.is_dir():
            return []

        entries: list[tuple[tuple[int, str], str, Path]] = []
        for path in pkg.rglob("*"):
            if "__pycache__" in path.parts or not path.is_file() or path.suffix == ".pyc":
                continue
            rel = path.relative_to(pkg).as_posix()
            if rel in ("__init__.py", "README.md"):
                continue
            if rel.endswith(f"/{INDEX_FILENAME}") and rel.startswith(f"{KNOWLEDGE_BASE_DIR_NAME}/"):
                try:
                    if path.read_text(encoding="utf-8", errors="replace").strip() in EMPTY_KB_INDEX_STUBS:
                        continue
                except OSError:
                    continue
            rank = (
                0
                if rel == "workflow.py"
                else 1
                if rel.startswith("prompts/")
                else 2
                if rel.startswith(f"{KNOWLEDGE_BASE_DIR_NAME}/")
                else 3
            )
            entries.append(((rank, rel), rel, path))
        entries.sort(key=lambda item: item[0])
        return [(rel, path) for _, rel, path in entries]

    def ensure_scaffold(self) -> MetaWorkflowManifest:
        """Create `<session>/meta_workflow/<slug>/` and `manifest.json` when absent, then return manifest."""
        existing = self.read_manifest()
        if existing is not None:
            self.ensure_package_files(existing)
            return existing

        manifest = MetaWorkflowManifest(
            workflow_slug=self.default_slug,
            class_name=self.default_class_name,
            base_workflow_name=self.base_workflow_name,
            base_import_module=self.base_import_module,
            base_class_name=self.base_class_name,
            active_stage="bootstrapping",
        )
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.base_patches_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.ensure_package_files(manifest)
        self.save_manifest(manifest)
        self.write_readme(manifest)
        return manifest

    def seed_from_package(
        self,
        source_package_dir: Path,
        *,
        seeded_from: str,
    ) -> MetaWorkflowManifest:
        """Seed `<session>/meta_workflow/<slug>/` and immutable `revisions/v0/` from `source_package_dir`."""
        existing = self.read_manifest()
        if existing is not None:
            self.ensure_package_files(existing)
            return existing

        resolved_src = source_package_dir.expanduser().resolve()
        wf_src = resolved_src / "workflow.py"
        if not wf_src.is_file():
            raise ValueError(f"Cannot seed meta_workflow without workflow.py: {resolved_src}")
        enclosing = read_enclosing_manifest(resolved_src)
        if enclosing is not None and PYTHON_IDENT_RE.fullmatch(enclosing.workflow_slug):
            slug = enclosing.workflow_slug
            class_name = enclosing.class_name
        else:
            slug = self.default_slug
            class_name = discover_workflow_class_name(wf_src)

        manifest = MetaWorkflowManifest(
            workflow_slug=slug,
            class_name=class_name,
            base_workflow_name=self.base_workflow_name,
            base_import_module=self.base_import_module,
            base_class_name=self.base_class_name,
            seeded_from=seeded_from.strip(),
            active_stage="probing",
        )
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.base_patches_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        pkg = self.package_directory(manifest)
        if pkg.exists():
            remove_directory_tree(pkg)
        shutil.copytree(
            resolved_src,
            pkg,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "README.md"),
        )
        self.ensure_package_files(manifest)
        self.write_readme(manifest)
        self.archive_revision_snapshot(manifest, 0)
        write_private_text(
            self.changelog_path,
            "# Meta-Workflow Evolution Changelog\n\n"
            f"Seeded baseline `v0` from `{manifest.seeded_from}`.\n",
        )
        self.save_manifest(manifest)
        return manifest

    def set_active_stage(
        self,
        manifest: MetaWorkflowManifest,
        stage: MetaActiveStage | None,
    ) -> MetaWorkflowManifest:
        """Persist `manifest.active_stage` when it changes so live TUI views track Layer-2 phases."""
        if manifest.active_stage == stage:
            return manifest
        manifest.active_stage = stage
        self.save_manifest(manifest)
        return manifest

    def ensure_package_files(self, manifest: MetaWorkflowManifest) -> None:
        """Ensure required package directories, skeleton `workflow.py`, and knowledge indexes exist."""
        pkg = self.package_directory(manifest)
        (pkg / "prompts").mkdir(mode=0o700, parents=True, exist_ok=True)
        kb_dir = pkg / KNOWLEDGE_BASE_DIR_NAME
        (kb_dir / KNOWLEDGE_KIND).mkdir(mode=0o700, parents=True, exist_ok=True)
        (kb_dir / META_KNOWLEDGE_KIND).mkdir(mode=0o700, parents=True, exist_ok=True)
        self.base_patches_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

        init_file = pkg / "__init__.py"
        if not init_file.exists():
            write_private_text(
                init_file,
                "# SPDX-License-Identifier: Apache-2.0\n"
                "# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project\n\n"
                f'"""Evolved ForeRSI workflow package `{manifest.workflow_slug}`."""\n',
            )
        wf_file = pkg / "workflow.py"
        if not wf_file.exists():
            write_private_text(wf_file, render_initial_workflow_source(manifest))
        k_index = kb_dir / KNOWLEDGE_KIND / INDEX_FILENAME
        if not k_index.exists():
            write_private_text(k_index, "# Knowledge Index\n")
        mk_index = kb_dir / META_KNOWLEDGE_KIND / INDEX_FILENAME
        if not mk_index.exists():
            write_private_text(mk_index, "# Meta-Knowledge Index\n")
        patches_index = self.base_patches_dir / INDEX_FILENAME
        if not patches_index.exists():
            write_private_text(
                patches_index,
                "# Proposed ForeRSI Base Patches\n\n"
                "Unified diffs proposed during Layer-2 meta-evolution for human review.\n",
            )

    def validate_package(
        self,
        manifest: MetaWorkflowManifest,
        *,
        fallback_prompts_dirs: Sequence[Path],
        required_base_cls: type[BaseWorkflow] = BaseWorkflow,
        forersi_source_root: Path | None = None,
        baseline_source_stats: SourceStatMap | None = None,
        package_dir: Path | None = None,
    ) -> type[Any]:
        """Validate containment, base-code immutability, Python class, Jinja2 templates, and knowledge tree."""
        if (
            forersi_source_root is not None
            and baseline_source_stats is not None
            and (dirty := diff_source_tree_stats(forersi_source_root, baseline_source_stats))
        ):
            joined = ", ".join(dirty[:5])
            raise ValueError(
                f"Installed ForeRSI base files were modified ({joined}). Revert all edits outside "
                f"{self.directory} and submit base improvements via `propose_base_patch` instead."
            )

        pkg = package_dir if package_dir is not None else self.package_directory(manifest)
        if not pkg.is_dir():
            raise ValueError(f"Evolved workflow package directory is missing: {pkg}")
        verify_directory_containment(self.directory)

        wf_file = pkg / "workflow.py"
        if not wf_file.is_file():
            raise ValueError(f"Missing workflow module: {wf_file}")
        loaded_cls = load_workflow_class_from_file(wf_file, manifest.class_name)
        if not issubclass(loaded_cls, required_base_cls):
            raise TypeError(
                f"{manifest.class_name} in {wf_file} must subclass `{required_base_cls.__name__}`."
            )
        validate_evolved_hook_signatures(loaded_cls, required_base_cls, self.session_directory)

        prompts_dir = pkg / "prompts"
        if prompts_dir.is_dir():
            compile_prompt_overlays(prompts_dir, fallback_prompts_dirs=fallback_prompts_dirs)

        kb_dir = pkg / KNOWLEDGE_BASE_DIR_NAME
        if kb_dir.is_dir():
            validate_knowledge_tree(kb_dir, source="builtin")
        return loaded_cls

    def commit_revision(
        self,
        manifest: MetaWorkflowManifest,
        *,
        stage: MetaRevisionStage,
        summary: str,
        changed_files: Sequence[str],
        converged: bool = False,
        explorer_concurrency_cap: int | None = None,
        pool_item_count: int = 0,
        calibrated_trajectories: bool = False,
    ) -> MetaWorkflowManifest:
        """Record an accepted revision (`v1..v3`), snapshot `revisions/vK/`, and update docs."""
        if manifest.revision >= manifest.max_revisions:
            raise ValueError(
                f"Maximum workflow evolution revisions ({manifest.max_revisions}) already reached."
            )
        next_rev = manifest.revision + 1
        timestamp = datetime.now(UTC).isoformat(timespec="seconds")
        clean_files = sorted({item.strip() for item in changed_files if item.strip()})
        record = MetaRevisionRecord(
            revision=next_rev,
            stage=stage,
            summary=summary.strip(),
            changed_files=clean_files,
            explorer_concurrency_cap=explorer_concurrency_cap,
            pool_item_count=max(0, pool_item_count),
            recorded_at=timestamp,
        )
        manifest.revision = next_rev
        manifest.converged = converged or next_rev >= manifest.max_revisions
        manifest.active_stage = (
            "converged"
            if manifest.converged
            else (
                "probing"
                if stage == "bootstrap" and not calibrated_trajectories
                else "observing"
            )
        )
        manifest.history.append(record)
        self.write_readme(manifest)
        self.archive_revision_snapshot(manifest, next_rev)
        self.save_manifest(manifest)
        self.append_changelog(record)
        return manifest

    def mark_converged(
        self,
        manifest: MetaWorkflowManifest,
        *,
        note: str,
    ) -> MetaWorkflowManifest:
        """Mark `manifest.converged = True` without incrementing `revision` when already optimal."""
        manifest.converged = True
        manifest.active_stage = "converged"
        self.save_manifest(manifest)
        existing = (
            self.changelog_path.read_text(encoding="utf-8")
            if self.changelog_path.is_file()
            else "# Meta-Workflow Evolution Changelog\n"
        )
        stamp = datetime.now(UTC).isoformat(timespec="seconds")
        block = f"\n## Converged at v{manifest.revision} ({stamp})\n\n{note.strip()}\n"
        write_private_text(self.changelog_path, existing.rstrip() + "\n" + block)
        self.write_readme(manifest)
        return manifest

    def archive_revision_snapshot(self, manifest: MetaWorkflowManifest, revision: int) -> None:
        """Copy `<slug>/` into `<session>/meta_workflow/revisions/v<revision>/` for audit and reuse."""
        pkg = self.package_directory(manifest)
        if not pkg.is_dir():
            return
        self.revisions_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        dest = self.revision_snapshot_directory(revision)
        if dest.exists():
            remove_directory_tree(dest)
        shutil.copytree(
            pkg,
            dest,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )

    def record_base_patch(
        self,
        manifest: MetaWorkflowManifest,
        *,
        slug: str,
        title: str,
        target_files: Sequence[str],
        rationale_markdown: str,
        unified_diff: str,
    ) -> BasePatchRecord:
        """Validate and persist a unified diff `.patch` + `.md` rationale for Layer-3 human review."""
        clean_slug = slug.strip().lower()
        if not PATCH_SLUG_RE.fullmatch(clean_slug):
            raise ValueError(
                f"Invalid patch slug {slug!r}; use lowercase kebab-case such as 'scheduler-slot-hook'."
            )
        cleaned_targets = validate_patch_targets(target_files)
        diff_text = unified_diff.strip()
        if "--- " not in diff_text or "+++ " not in diff_text or "@@ " not in diff_text:
            raise ValueError(
                "`unified_diff` must be a valid unified diff containing `--- `, `+++ `, and `@@ ` hunks."
            )
        self.base_patches_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        patch_rel = f"{BASE_PATCHES_DIR_NAME}/{clean_slug}.patch"
        doc_rel = f"{BASE_PATCHES_DIR_NAME}/{clean_slug}.md"
        write_private_text(self.directory / patch_rel, diff_text + "\n")
        targets_list = "\n".join(f"- `{path}`" for path in cleaned_targets)
        doc_body = (
            f"# {title.strip()}\n\n"
            f"Patch file: [`{clean_slug}.patch`]({clean_slug}.patch)\n\n"
            f"## Target Base Files\n\n{targets_list}\n\n"
            f"## Motivation and Design Rationale\n\n{rationale_markdown.strip()}\n"
        )
        write_private_text(self.directory / doc_rel, doc_body)

        timestamp = datetime.now(UTC).isoformat(timespec="seconds")
        record = BasePatchRecord(
            slug=clean_slug,
            title=title.strip(),
            target_files=cleaned_targets,
            patch_file=patch_rel,
            rationale_file=doc_rel,
            recorded_at=timestamp,
        )
        manifest.base_patches = [p for p in manifest.base_patches if p.slug != clean_slug]
        manifest.base_patches.append(record)
        self.save_manifest(manifest)
        self.rewrite_base_patches_index(manifest)
        self.write_readme(manifest)
        return record

    def save_manifest(self, manifest: MetaWorkflowManifest) -> None:
        """Atomically persist `manifest.json`."""
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        write_private_text(
            self.manifest_path,
            json.dumps(manifest.model_dump(), ensure_ascii=False, indent=2) + "\n",
        )

    def append_changelog(self, record: MetaRevisionRecord) -> None:
        """Append one revision entry to `<session>/meta_workflow/changelog.md`."""
        header = (
            self.changelog_path.read_text(encoding="utf-8").rstrip() + "\n\n"
            if self.changelog_path.is_file()
            else "# Meta-Workflow Evolution Changelog\n\n"
        )
        files_md = (
            "\n".join(f"- `{item}`" for item in record.changed_files)
            if record.changed_files
            else "- (package metadata / context update)"
        )
        entry = (
            f"## v{record.revision} — `{record.stage}` ({record.recorded_at})\n\n"
            f"{record.summary}\n\n"
            f"### Modified Files\n\n{files_md}\n"
        )
        write_private_text(self.changelog_path, header + entry)

    def rewrite_base_patches_index(self, manifest: MetaWorkflowManifest) -> None:
        """Render `<session>/meta_workflow/base_patches/index.md` from `manifest.base_patches`."""
        lines = [
            "# Proposed ForeRSI Base Patches",
            "",
            "Unified diffs proposed during Layer-2 meta-evolution for human review and adoption.",
            "",
        ]
        for patch in manifest.base_patches:
            targets = ", ".join(f"`{t}`" for t in patch.target_files)
            lines.append(
                f"- [{patch.title}]({patch.slug}.md) ([diff]({patch.slug}.patch)) — {targets}"
            )
        write_private_text(self.base_patches_dir / INDEX_FILENAME, "\n".join(lines) + "\n")

    def write_readme(self, manifest: MetaWorkflowManifest) -> None:
        """Write `<workflow_slug>/README.md` with standalone CLI launch and resume instructions."""
        pkg = self.package_directory(manifest)
        dir_spec = self.directory.resolve()
        file_spec = self.workflow_file_spec(manifest)
        status = "converged" if manifest.converged else "evolving"
        patches_note = (
            f"\nSee [`../{BASE_PATCHES_DIR_NAME}/index.md`](../{BASE_PATCHES_DIR_NAME}/index.md) "
            f"for {len(manifest.base_patches)} proposed ForeRSI base patch(es).\n"
            if manifest.base_patches
            else ""
        )
        content = (
            f"# {manifest.class_name} (`v{manifest.revision}`, {status})\n\n"
            f"Evolved from `{manifest.base_workflow_name}` inside `{pkg}`.\n\n"
            f"## Run Standalone on a New Task\n\n"
            f"```bash\n"
            f"forersi --session next-run --workflow {dir_spec} --task task.md\n"
            f"```\n\n"
            f"## Switch an Existing Stopped Session onto This Workflow\n\n"
            f"```bash\n"
            f"forersi resume --session existing-run --workflow {dir_spec}\n"
            f"```\n\n"
            f"Explicit class target: `{file_spec}`\n"
            f"{patches_note}"
        )
        write_private_text(pkg / "README.md", content)


def resolve_workflow_path_spec(raw_spec: str) -> str | None:
    """Resolve a workflow directory or `.py` file path into canonical `<abs_file.py>:<ClassName>`.

    Accepts `<session>/meta_workflow` (via `manifest.json`), `<slug>/` or `revisions/vK/` package
    directories (via `workflow.py`), or standalone `<file.py>` modules when `raw_spec` names an
    existing filesystem path or uses explicit path syntax (`/`, `\\`, `.`, `~`, `.py`). Returns
    `None` when `raw_spec` is a plain workflow/module identifier rather than a path.
    """
    candidate = Path(raw_spec).expanduser()
    looks_like_path = (
        raw_spec.endswith(".py")
        or "/" in raw_spec
        or "\\" in raw_spec
        or raw_spec.startswith((".", "~"))
    )
    if candidate.is_dir():
        resolved_dir = candidate.resolve()
        manifest_file = resolved_dir / MANIFEST_FILENAME
        if manifest_file.is_file():
            manifest = MetaWorkflowManifest.model_validate(
                json.loads(manifest_file.read_text(encoding="utf-8"))
            )
            snap_wf = resolved_dir / REVISIONS_DIR_NAME / f"v{manifest.revision}" / "workflow.py"
            has_committed_snap = manifest.revision >= 1 or manifest.seeded_from is not None
            wf_file = (
                snap_wf.resolve()
                if has_committed_snap and snap_wf.is_file()
                else (resolved_dir / manifest.workflow_slug / "workflow.py").resolve()
            )
            if not wf_file.is_file():
                raise ValueError(f"Missing workflow module in {candidate}: {wf_file}")
            return f"{wf_file}:{manifest.class_name}"
        wf_file = (resolved_dir / "workflow.py").resolve()
        if wf_file.is_file():
            if enclosing := read_enclosing_manifest(resolved_dir):
                return f"{wf_file}:{enclosing.class_name}"
            cls_name = discover_workflow_class_name(wf_file)
            return f"{wf_file}:{cls_name}"
        if looks_like_path:
            raise ValueError(
                f"Workflow directory {raw_spec!r} must contain '{MANIFEST_FILENAME}' or 'workflow.py'."
            )
        return None

    if candidate.is_file() and candidate.suffix == ".py":
        resolved = candidate.resolve()
        if resolved.name == "workflow.py" and (
            enclosing := read_enclosing_manifest(resolved.parent)
        ):
            return f"{resolved}:{enclosing.class_name}"
        return f"{resolved}:{discover_workflow_class_name(resolved)}"

    if looks_like_path:
        raise ValueError(f"Workflow path not found: {raw_spec}")
    return None


def read_enclosing_manifest(package_dir: Path) -> MetaWorkflowManifest | None:
    """Return enclosing `MetaWorkflowManifest` in O(1) when `package_dir` is `<slug>/` or `revisions/vK/`."""
    parent = package_dir.parent
    parent_manifest = parent / MANIFEST_FILENAME
    if parent_manifest.is_file():
        manifest = MetaWorkflowManifest.model_validate(
            json.loads(parent_manifest.read_text(encoding="utf-8"))
        )
        if package_dir.name == manifest.workflow_slug:
            return manifest
    if parent.name == REVISIONS_DIR_NAME and REVISION_DIR_RE.fullmatch(package_dir.name):
        root_manifest = parent.parent / MANIFEST_FILENAME
        if root_manifest.is_file():
            return MetaWorkflowManifest.model_validate(
                json.loads(root_manifest.read_text(encoding="utf-8"))
            )
    return None


def discover_workflow_class_name(module_file: Path) -> str:
    """Import `module_file` and return the unambiguous concrete `BaseWorkflow` subclass defined in it."""
    module = load_module_from_file(module_file)
    defined = [
        obj
        for _, obj in inspect.getmembers(module, inspect.isclass)
        if issubclass(obj, BaseWorkflow)
        and obj is not BaseWorkflow
        and not inspect.isabstract(obj)
        and obj.__module__ == module.__name__
    ]
    if len(defined) == 1:
        return defined[0].__name__
    if len(defined) > 1:
        most_derived = [
            cls
            for cls in defined
            if all(cls is other or issubclass(cls, other) for other in defined)
        ]
        if len(most_derived) == 1:
            return most_derived[0].__name__
        names = ", ".join(sorted(cls.__name__ for cls in defined))
        raise ValueError(
            f"{module_file} defines multiple workflow classes ({names}); pass '{module_file}:ClassName'."
        )
    raise ValueError(f"{module_file} does not define a concrete BaseWorkflow subclass.")


def load_workflow_class_from_file(module_file: Path, class_name: str) -> type[Any]:
    """Dynamically load concrete `class_name` from `module_file` (`<path/to/workflow.py>`)."""
    if not PYTHON_IDENT_RE.fullmatch(class_name):
        raise ValueError(f"Invalid workflow class name {class_name!r}.")
    resolved = module_file.expanduser().resolve()
    try:
        module = load_module_from_file(resolved)
    except ValueError as error:
        raise ValueError(f"Error importing {resolved}:{class_name}: {error}") from error
    target = getattr(module, class_name, None)
    if not isinstance(target, type) or inspect.isabstract(target):
        raise ValueError(f"{resolved} does not define a concrete class {class_name!r}.")
    return target


def load_module_from_file(module_file: Path) -> ModuleType:
    """Execute `module_file` (binding its package root to `manifest.workflow_slug` across `revisions/vK/`)."""
    resolved = module_file.expanduser().resolve()
    if not resolved.is_file() or resolved.suffix != ".py":
        raise ValueError(f"Workflow file must be an existing `.py` module: {module_file}")
    enclosing_manifest = read_enclosing_manifest(resolved.parent)
    pkg_name = (
        enclosing_manifest.workflow_slug
        if enclosing_manifest is not None
        else resolved.parent.name
    )
    is_package = bool(
        PYTHON_IDENT_RE.fullmatch(pkg_name) and (resolved.parent / "__init__.py").is_file()
    )
    mod_qualname = (
        f"{pkg_name}.{resolved.stem}"
        if is_package
        else f"forersi_dynamic_{next(DYNAMIC_MODULE_SEQ)}"
    )
    parent_dir = str(resolved.parent.parent)
    added_path = False
    if is_package and enclosing_manifest is None and parent_dir not in sys.path:
        sys.path.insert(0, parent_dir)
        added_path = True
    try:
        if is_package:
            for stale_key in [
                key
                for key in sys.modules
                if key == pkg_name or key.startswith(f"{pkg_name}.")
            ]:
                sys.modules.pop(stale_key, None)
            pkg_init = resolved.parent / "__init__.py"
            pkg_spec = importlib.util.spec_from_file_location(
                pkg_name, pkg_init, submodule_search_locations=[str(resolved.parent)]
            )
            if pkg_spec is not None and pkg_spec.loader is not None:
                pkg_mod = importlib.util.module_from_spec(pkg_spec)
                pkg_mod.__path__ = [str(resolved.parent)]
                sys.modules[pkg_name] = pkg_mod
                pkg_spec.loader.exec_module(pkg_mod)
        spec = importlib.util.spec_from_file_location(mod_qualname, resolved)
        if spec is None or spec.loader is None:
            raise ValueError(f"Cannot create module spec from {resolved}.")
        module = importlib.util.module_from_spec(spec)
        sys.modules[mod_qualname] = module
        spec.loader.exec_module(module)
        return module
    except Exception as error:
        raise ValueError(str(error)) from error
    finally:
        if added_path and parent_dir in sys.path:
            sys.path.remove(parent_dir)


def snapshot_source_tree_stats(root: Path) -> SourceStatMap:
    """Capture `(mtime_ns, size, bytes)` across source/template files under `root` to guard immutability."""
    resolved = root.resolve()
    stats: SourceStatMap = {}
    if not resolved.is_dir():
        return stats
    for path in resolved.rglob("*"):
        if "__pycache__" in path.parts or not path.is_file():
            continue
        if path.suffix in GUARDED_SOURCE_SUFFIXES:
            st = path.stat()
            stats[path] = (st.st_mtime_ns, st.st_size, path.read_bytes())
    return stats


def diff_source_tree_stats(root: Path, baseline: Mapping[Path, tuple[int, int, bytes]]) -> list[str]:
    """Return relative paths under `root` whose contents diverged from `baseline`.

    Unchanged `(mtime_ns, size)` entries skip reading file bytes; files whose timestamp changed
    (such as an accidental edit reverted via `git checkout`) pass once their bytes match `baseline`.
    """
    resolved = root.resolve()
    current_files: dict[Path, tuple[int, int]] = {}
    if resolved.is_dir():
        for path in resolved.rglob("*"):
            if "__pycache__" in path.parts or not path.is_file():
                continue
            if path.suffix in GUARDED_SOURCE_SUFFIXES:
                st = path.stat()
                current_files[path] = (st.st_mtime_ns, st.st_size)

    changed: list[str] = []
    for path in sorted(set(baseline) | set(current_files)):
        prior = baseline.get(path)
        now = current_files.get(path)
        if prior is None or now is None:
            changed.append(path.relative_to(resolved).as_posix())
            continue
        base_mtime, base_size, base_bytes = prior
        cur_mtime, cur_size = now
        if cur_mtime == base_mtime and cur_size == base_size:
            continue
        if cur_size != base_size or path.read_bytes() != base_bytes:
            changed.append(path.relative_to(resolved).as_posix())
    return changed


def verify_directory_containment(root: Path) -> None:
    """Reject any file or symlink inside `root` whose resolved target escapes `root`."""
    resolved_root = root.resolve()
    for entry in resolved_root.rglob("*"):
        target = entry.resolve()
        if not target.is_relative_to(resolved_root):
            raise ValueError(f"Path {entry} resolves outside isolated meta_workflow root {resolved_root}.")


def compile_prompt_overlays(
    prompts_dir: Path,
    *,
    fallback_prompts_dirs: Sequence[Path],
) -> None:
    """Parse, compile, and verify target paths of every `.j2` template in `prompts_dir`."""
    fallback_paths = [Path(p).resolve() for p in fallback_prompts_dirs]
    paths = [prompts_dir.resolve(), *fallback_paths]
    prefixed = {path.parent.name: FileSystemLoader(path) for path in paths if path.parent.name}
    env = Environment(
        loader=ChoiceLoader([FileSystemLoader(paths), PrefixLoader(prefixed)]),
        autoescape=False,
        trim_blocks=True,
        lstrip_blocks=True,
        keep_trailing_newline=True,
    )
    known_role_templates = {
        tpl.relative_to(fb).as_posix()
        for fb in fallback_paths
        if fb.is_dir()
        for tpl in fb.rglob("*.j2")
    }
    overlay_files = sorted(prompts_dir.rglob("*.j2"))
    referenced_by_overlays: set[str] = set()
    parsed_rels: list[str] = []
    for template_file in overlay_files:
        rel = template_file.relative_to(prompts_dir).as_posix()
        source = template_file.read_text(encoding="utf-8")
        try:
            ast = env.parse(source)
            env.get_template(rel)
        except TemplateError as error:
            raise ValueError(f"Jinja2 template error in prompts/{rel}: {error}") from error
        parsed_rels.append(rel)
        for ref in find_referenced_templates(ast):
            if isinstance(ref, str) and ref:
                referenced_by_overlays.add(ref)
                if "/" in ref:
                    _, _, tail = ref.partition("/")
                    referenced_by_overlays.add(tail)

    if known_role_templates:
        for rel in parsed_rels:
            if rel not in known_role_templates and rel not in referenced_by_overlays:
                valid_list = ", ".join(sorted(known_role_templates))
                raise ValueError(
                    f"Unknown prompt overlay 'prompts/{rel}' does not match any active role "
                    f"template ({valid_list}) and is not included/extended by another overlay."
                )


def validate_patch_targets(target_files: Sequence[str]) -> list[str]:
    """Ensure every patch target is a clean relative repository path without `..` traversal."""
    if not target_files:
        raise ValueError("`target_files` must list at least one relative ForeRSI file path.")
    cleaned: list[str] = []
    for raw in target_files:
        norm = raw.strip().replace("\\", "/")
        pure = PurePosixPath(norm)
        if not norm or pure.is_absolute() or ".." in pure.parts:
            raise ValueError(
                f"Invalid base target path {raw!r}; pass repository-relative paths such as 'src/forersi/...'."
            )
        cleaned.append(pure.as_posix())
    return cleaned


def validate_evolved_hook_signatures(
    loaded_cls: type[Any],
    base_cls: type[BaseWorkflow],
    session_directory: Path,
) -> None:
    """Verify that any live workflow hook overridden on `loaded_cls` matches the runtime calling convention."""
    cap = getattr(loaded_cls, "explorer_quota_cap", None)
    if cap is not None and (isinstance(cap, bool) or not isinstance(cap, int) or cap < 1):
        raise ValueError(
            f"`{loaded_cls.__name__}.explorer_quota_cap` must be `None` or a positive integer, got {cap!r}."
        )
    prompt_ctx = getattr(loaded_cls, "evolved_prompt_context", None)
    if prompt_ctx is not None:
        if not callable(prompt_ctx):
            raise TypeError(f"`{loaded_cls.__name__}.evolved_prompt_context` must be callable.")
        try:
            inspect.signature(prompt_ctx).bind(session_directory)
        except TypeError as error:
            raise ValueError(
                f"`{loaded_cls.__name__}.evolved_prompt_context` must accept `(session_directory: Path)` "
                f"(use `@classmethod def evolved_prompt_context(cls, session_directory: Path)`): {error}"
            ) from error

    hook_specs: tuple[tuple[str, tuple[object, ...], dict[str, object]], ...] = (
        ("effective_team_roles", (None, {}), {}),
        ("extra_role_tools", (None, None), {}),
        ("role_conversation_reset_tokens", (None, "Explorer"), {"continuous": False}),
        ("effective_watchdog_interval_seconds", (None, 3600), {"time_budget": None}),
        ("validate_direction_submission", (None, None, ""), {}),
        (
            "validate_exploration_submission",
            (None, None),
            {"record_markdown": "", "experiment_spec": None, "evaluation_mode": None},
        ),
        ("validate_experiment_report", (None, None, None), {}),
        (
            "validate_conclusion_submission",
            (None, None),
            {
                "action": "start_new_round",
                "analysis_summary": "",
                "adopted_conditions": (),
                "publish": False,
                "conclusion_markdown": None,
            },
        ),
        (
            "can_fast_track_screen",
            (None, None),
            {"evaluation_mode": None, "had_checker_feedback": False},
        ),
    )
    for hook_name, pos_args, kw_args in hook_specs:
        candidate_fn = getattr(loaded_cls, hook_name, None)
        base_fn = getattr(base_cls, hook_name, None)
        if candidate_fn is None or candidate_fn is base_fn:
            continue
        if not callable(candidate_fn):
            raise TypeError(f"`{loaded_cls.__name__}.{hook_name}` must be a method.")
        try:
            inspect.signature(candidate_fn).bind(*pos_args, **kw_args)
        except TypeError as error:
            raise ValueError(
                f"Invalid signature on `{loaded_cls.__name__}.{hook_name}`: {error}"
            ) from error


def render_initial_workflow_source(manifest: MetaWorkflowManifest) -> str:
    """Render the initial runnable `workflow.py` subclassing `DefaultWorkflow` or `InferenceWorkflow`."""
    return (
        "# SPDX-License-Identifier: Apache-2.0\n"
        "# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project\n\n"
        f'"""Evolved workflow `{manifest.workflow_slug}` generated by ForeRSI Layer-2 meta-evolution."""\n\n'
        "from pathlib import Path\n\n"
        f"from {manifest.base_import_module} import {manifest.base_class_name}\n\n"
        "PACKAGE_DIR = Path(__file__).resolve().parent\n"
        'PROMPTS_DIR = (PACKAGE_DIR / "prompts").resolve()\n'
        'KNOWLEDGE_BASE_DIR = (PACKAGE_DIR / "knowledge_base").resolve()\n\n\n'
        f"class {manifest.class_name}({manifest.base_class_name}):\n"
        f'    """Task-adapted workflow evolved from `{manifest.base_workflow_name}`.\n\n'
        "    Hot-mountable across `meta_*` and standalone `--workflow` runs across three pillars:\n"
        "      1. Architecture & Harness topology:\n"
        "         - `explorer_quota_cap: int | None = None`\n"
        "         - `effective_team_roles(self, roles)` -> `dict[str, list[AgentAllocation]]`\n"
        "         - `role_conversation_reset_tokens(self, role_name, *, continuous=False)` -> `int | None`\n"
        "      2. Mechanisms & Custom Role Tools:\n"
        "         - `extra_role_tools(self, agent)` -> `Sequence[AgentTool]`\n"
        "         - `effective_watchdog_interval_seconds(self, interval_seconds, *, time_budget=None)` -> `float`\n"
        "         - `validate_direction_submission(self, submission, record_markdown)` -> raise `ValueError`\n"
        "         - `validate_exploration_submission(self, item, *, record_markdown, experiment_spec, evaluation_mode)`\n"
        "         - `validate_experiment_report(self, item, report)` -> raise `ValueError`\n"
        "         - `validate_conclusion_submission(self, item, *, action, analysis_summary, adopted_conditions, publish, conclusion_markdown=None)`\n"
        "         - `can_fast_track_screen(self, item, *, evaluation_mode=None, had_checker_feedback=False)` -> `bool`\n"
        "      3. Prompt & Knowledge overlays:\n"
        "         - `evolved_prompt_context(cls, session_directory)` / `extra_prompt_context(self)` -> `dict[str, object]`\n"
        '    """\n\n'
        f'    workflow_name = "{manifest.workflow_slug}"\n'
        f"    prompts_dirs = (PROMPTS_DIR, *{manifest.base_class_name}.prompts_dirs)\n"
        f"    knowledge_base_dirs = (KNOWLEDGE_BASE_DIR, *{manifest.base_class_name}.knowledge_base_dirs)\n\n"
        "    @classmethod\n"
        "    def evolved_prompt_context(cls, session_directory: Path) -> dict[str, object]:\n"
        '        """Return workflow-scoped Jinja2 variables shared by live meta and standalone runs."""\n'
        "        return {}\n\n"
        "    def extra_prompt_context(self) -> dict[str, object]:\n"
        '        """Merge evolved workflow variables onto inherited prompt context."""\n'
        "        return {\n"
        "            **super().extra_prompt_context(),\n"
        "            **self.evolved_prompt_context(self.session_directory),\n"
        "        }\n"
    )
