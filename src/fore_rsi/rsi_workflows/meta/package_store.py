# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Isolated `<session>/meta_workflow/` package store, validator, and `base_patches/` recorder.

`MetaWorkflowStore` enforces ForeRSI's Layer-2 workspace boundary:
  1. Evolved workflow code, `.j2` prompt overlays, and built-in `knowledge_base/` entries live
     exclusively inside `<session>/meta_workflow/<workflow_slug>/`.
  2. Proposed changes to ForeRSI's installed `base` modules (`default`, `inference`,
     `workflow_runtimes`, `agent_runtimes`, `terminal`) are recorded strictly as unified diff
     `.patch` + rationale `.md` artifacts under `<session>/meta_workflow/base_patches/` for
     human review and re-engineering, while installed ForeRSI source files are verified untouched.
"""

from __future__ import annotations

import importlib.util
import inspect
import json
import re
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from itertools import count
from pathlib import Path, PurePosixPath
from typing import Literal

from jinja2 import (
    ChoiceLoader,
    Environment,
    FileSystemLoader,
    PrefixLoader,
    TemplateError,
)
from pydantic import BaseModel, ConfigDict, Field

from fore_rsi.rsi_workflows.default.workflow import DefaultWorkflow
from fore_rsi.utils.paths import write_private_text
from fore_rsi.workflow_runtimes.knowledge_base import (
    INDEX_FILENAME,
    KNOWLEDGE_BASE_DIR_NAME,
    KNOWLEDGE_KIND,
    META_KNOWLEDGE_KIND,
    validate_knowledge_tree,
)
from fore_rsi.workflow_runtimes.types import RequiredText, SingleLineText

__all__ = [
    "BASE_PATCHES_DIR_NAME",
    "MAX_META_REVISIONS",
    "META_WORKFLOW_DIR_NAME",
    "BasePatchRecord",
    "MetaRevisionRecord",
    "MetaRevisionStage",
    "MetaWorkflowManifest",
    "MetaWorkflowStore",
    "load_workflow_class_from_file",
    "snapshot_source_tree_stats",
]

META_WORKFLOW_DIR_NAME = "meta_workflow"
MANIFEST_FILENAME = "manifest.json"
CHANGELOG_FILENAME = "changelog.md"
BASE_PATCHES_DIR_NAME = "base_patches"
MAX_META_REVISIONS = 3
PYTHON_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
PATCH_SLUG_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
DYNAMIC_MODULE_SEQ = count(1)
GUARDED_SOURCE_SUFFIXES = frozenset({".py", ".j2", ".md", ".toml", ".rs"})

type MetaRevisionStage = Literal["bootstrap", "probe", "co_evolve"]
type SourceStatMap = dict[Path, tuple[int, int, bytes]]


class MetaRevisionRecord(BaseModel):
    """Metadata recorded in `manifest.json` for one accepted workflow evolution (`v1..v3`)."""

    model_config = ConfigDict(extra="forbid", strict=True)
    revision: int = Field(ge=1, le=MAX_META_REVISIONS)
    stage: MetaRevisionStage
    summary: RequiredText
    changed_files: list[SingleLineText] = Field(default_factory=list)
    nudges_count: int = Field(default=0, ge=0)
    suggested_directions_count: int = Field(default=0, ge=0)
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
    """Persistent state of `<session>/meta_workflow/manifest.json` across runs and resumes."""

    model_config = ConfigDict(extra="forbid", strict=True, validate_assignment=True)
    workflow_slug: SingleLineText
    class_name: SingleLineText
    base_workflow_name: SingleLineText
    base_import_module: SingleLineText
    base_class_name: SingleLineText
    revision: int = Field(default=0, ge=0, le=MAX_META_REVISIONS)
    max_revisions: int = Field(default=MAX_META_REVISIONS, ge=1, le=MAX_META_REVISIONS)
    converged: bool = False
    history: list[MetaRevisionRecord] = Field(default_factory=list)
    base_patches: list[BasePatchRecord] = Field(default_factory=list)


class MetaWorkflowStore:
    """Own scaffolding, validation, publication, and patch recording under `<session>/meta_workflow/`.

    Store lifecycle:
        `ensure_scaffold()` --> create `manifest.json`, `<slug>/workflow.py`, `prompts/`,
                                `knowledge_base/{knowledge,meta-knowledge}/index.md`, `base_patches/`
            --> `validate_package()` --> check symlink containment, load `workflow.py:<ClassName>`,
                                         compile `.j2` overlays against `fallback_prompts_dirs`,
                                         and run `validate_knowledge_tree()`
            --> `commit_revision()`  --> bump `revision` (`<= 3`), append `changelog.md` & `README.md`
            --> `record_base_patch()` --> validate unified diff & write `base_patches/<slug>.{patch,md}`
    """

    def __init__(
        self,
        session_directory: Path,
        *,
        base_workflow_name: str = "default",
        base_import_module: str = "fore_rsi.rsi_workflows.default.workflow",
        base_class_name: str = "DefaultWorkflow",
    ) -> None:
        """Bind `<session_directory>/meta_workflow` without mutating disk on read-only inspection."""
        self.session_directory = session_directory.resolve()
        self.directory = self.session_directory / META_WORKFLOW_DIR_NAME
        self.manifest_path = self.directory / MANIFEST_FILENAME
        self.changelog_path = self.directory / CHANGELOG_FILENAME
        self.base_patches_dir = self.directory / BASE_PATCHES_DIR_NAME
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

    def workflow_file_spec(self, manifest: MetaWorkflowManifest | None = None) -> str:
        """Return the standalone `--workflow <abs_path>/workflow.py:<ClassName>` spec."""
        active = manifest or self.read_manifest()
        cls_name = active.class_name if active is not None else self.default_class_name
        wf_file = self.package_directory(active) / "workflow.py"
        return f"{wf_file.resolve()}:{cls_name}"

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
        )
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.base_patches_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.ensure_package_files(manifest)
        self.save_manifest(manifest)
        self.write_readme(manifest)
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
        fore_rsi_source_root: Path | None = None,
        baseline_source_stats: SourceStatMap | None = None,
    ) -> type[DefaultWorkflow]:
        """Validate containment, base-code immutability, Python class, Jinja2 templates, and knowledge tree."""
        if (
            fore_rsi_source_root is not None
            and baseline_source_stats is not None
            and (dirty := diff_source_tree_stats(fore_rsi_source_root, baseline_source_stats))
        ):
            joined = ", ".join(dirty[:5])
            raise ValueError(
                f"Installed ForeRSI base files were modified ({joined}). Revert all edits outside "
                f"{self.directory} and submit base improvements via `propose_base_patch` instead."
            )

        pkg = self.package_directory(manifest)
        if not pkg.is_dir():
            raise ValueError(f"Evolved workflow package directory is missing: {pkg}")
        verify_directory_containment(self.directory)

        wf_file = pkg / "workflow.py"
        if not wf_file.is_file():
            raise ValueError(f"Missing workflow module: {wf_file}")
        loaded_cls = load_workflow_class_from_file(wf_file, manifest.class_name)
        if not issubclass(loaded_cls, DefaultWorkflow):
            raise TypeError(
                f"{manifest.class_name} in {wf_file} must subclass `DefaultWorkflow` (or `InferenceWorkflow`)."
            )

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
        nudges_count: int = 0,
        suggested_directions_count: int = 0,
    ) -> MetaWorkflowManifest:
        """Record an accepted workflow revision (`v1..v3`), update `changelog.md` & `README.md`, and save."""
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
            nudges_count=nudges_count,
            suggested_directions_count=suggested_directions_count,
            recorded_at=timestamp,
        )
        manifest.revision = next_rev
        manifest.converged = converged or next_rev >= manifest.max_revisions
        manifest.history.append(record)
        self.save_manifest(manifest)
        self.append_changelog(record)
        self.write_readme(manifest)
        return manifest

    def mark_converged(self, manifest: MetaWorkflowManifest, *, note: str) -> MetaWorkflowManifest:
        """Mark `manifest.converged = True` without incrementing `revision` when `v2` is already optimal."""
        manifest.converged = True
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
        spec = self.workflow_file_spec(manifest)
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
            f"fore-rsi --session next-run --workflow {spec} --task task.md\n"
            f"```\n\n"
            f"## Switch an Existing Stopped Session onto This Workflow\n\n"
            f"```bash\n"
            f"fore-rsi resume --session existing-run --workflow {spec}\n"
            f"```\n"
            f"{patches_note}"
        )
        write_private_text(pkg / "README.md", content)


def load_workflow_class_from_file(module_file: Path, class_name: str) -> type:
    """Dynamically load `class_name` from `module_file` (`<path/to/workflow.py>`)."""
    resolved = module_file.expanduser().resolve()
    if not resolved.is_file() or resolved.suffix != ".py":
        raise ValueError(f"Workflow file must be an existing `.py` module: {module_file}")
    if not PYTHON_IDENT_RE.fullmatch(class_name):
        raise ValueError(f"Invalid workflow class name {class_name!r}.")
    parent_dir = str(resolved.parent.parent)
    pkg_name = resolved.parent.name
    is_package = bool(
        PYTHON_IDENT_RE.fullmatch(pkg_name) and (resolved.parent / "__init__.py").is_file()
    )
    mod_qualname = (
        f"{pkg_name}.{resolved.stem}"
        if is_package
        else f"fore_rsi_dynamic_{next(DYNAMIC_MODULE_SEQ)}"
    )
    added_path = False
    if is_package and parent_dir not in sys.path:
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
                sys.modules[pkg_name] = pkg_mod
                pkg_spec.loader.exec_module(pkg_mod)
        spec = importlib.util.spec_from_file_location(mod_qualname, resolved)
        if spec is None or spec.loader is None:
            raise ValueError(f"Cannot create module spec from {resolved}.")
        module = importlib.util.module_from_spec(spec)
        sys.modules[mod_qualname] = module
        spec.loader.exec_module(module)
    except Exception as error:
        raise ValueError(f"Error importing {resolved}:{class_name}: {error}") from error
    finally:
        if added_path and parent_dir in sys.path:
            sys.path.remove(parent_dir)

    target = getattr(module, class_name, None)
    if not isinstance(target, type) or inspect.isabstract(target):
        raise ValueError(f"{resolved} does not define a concrete class {class_name!r}.")
    return target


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
    """Parse and compile every `.j2` template in `prompts_dir` with `ChoiceLoader` + `PrefixLoader`."""
    paths = [prompts_dir.resolve(), *(Path(p).resolve() for p in fallback_prompts_dirs)]
    prefixed = {path.parent.name: FileSystemLoader(path) for path in paths if path.parent.name}
    env = Environment(
        loader=ChoiceLoader([FileSystemLoader(paths), PrefixLoader(prefixed)]),
        autoescape=False,
        trim_blocks=True,
        lstrip_blocks=True,
        keep_trailing_newline=True,
    )
    for template_file in sorted(prompts_dir.rglob("*.j2")):
        rel = template_file.relative_to(prompts_dir).as_posix()
        source = template_file.read_text(encoding="utf-8")
        try:
            env.parse(source)
            env.get_template(rel)
        except TemplateError as error:
            raise ValueError(f"Jinja2 template error in prompts/{rel}: {error}") from error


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
                f"Invalid base target path {raw!r}; pass repository-relative paths such as 'src/fore_rsi/...'."
            )
        cleaned.append(pure.as_posix())
    return cleaned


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
        f'    """Task-adapted workflow overlay evolved from `{manifest.base_workflow_name}`."""\n\n'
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
