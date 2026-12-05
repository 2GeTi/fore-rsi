# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Session-wide `Workflow` (`meta_workflow/`) evolution tab renderer for `ProgressDetails`."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from rich.console import Group, RenderableType
from rich.style import Style
from rich.text import Text

from .detail_widgets import (
    PROSE_MAX_WIDTH,
    TABLE_MAX_WIDTH,
    DisclosureBody,
    MaxWidthBlock,
    OverviewNoteBlock,
    section_heading,
    summarize_lead_text,
)
from .exploration_graph import MetaWorkflowNode
from .i18n import COLOR_AMBER, COLOR_BLUE, COLOR_GREEN, COLOR_LAVENDER
from .overview_tab import OVERVIEW_NOTE_CELLS

if TYPE_CHECKING:
    from forersi.workflow_runtimes.meta_workflow_store import (
        MetaRevisionRecord,
        MetaWorkflowManifest,
    )

    from .app import WorkProgressApp
    from .details import ProgressDetails

__all__ = [
    "active_meta_package_view",
    "format_meta_stage_summary",
    "render_workflow_view",
]

STAGE_LABELS: dict[str, str] = {
    "bootstrap": "Bootstrap",
    "probe": "Post-probe",
    "co_evolve": "Co-evolve",
}


def render_workflow_view(details: ProgressDetails) -> RenderableType:
    """Render Layer-2 workflow evolution status, revisions, package code, and base patches."""
    app = details.app
    manifest: MetaWorkflowManifest | None = app.meta_manifest
    if manifest is None:
        return Text(app.empty_message(), style="dim")

    parts: list[RenderableType] = []
    store = app.meta_store
    pkg_files, active_pkg_dir, snapshot_rev = active_meta_package_view(app)
    pkg_dir = store.package_directory(manifest)
    rel_pkg = display_relative_path(pkg_dir)
    rel_active_pkg = display_relative_path(active_pkg_dir)
    rel_meta_dir = display_relative_path(store.directory)
    rel_reuse_target = rel_active_pkg if snapshot_rev is not None else rel_meta_dir

    # Section 1: Evolution status, session-scoped storage path, and standalone reuse command.
    parts.append(
        section_heading(
            app.tr("Workflow evolution"),
            f"{manifest.workflow_slug} ({manifest.class_name})",
        )
    )
    stage_text, stage_color = format_meta_stage_summary(
        app, manifest, live=app.show_live_progress
    )
    meta_row = Text("  ")
    meta_row.append(stage_text, style=f"bold {stage_color}")
    meta_row.append(
        f"   {app.tr('Base workflow')}: {manifest.base_workflow_name}"
        f"  ·  {app.tr('Session artifact')}: {rel_pkg}/",
        style="dim",
    )
    parts.append(MaxWidthBlock(meta_row, max_width=TABLE_MAX_WIDTH))

    if manifest.revision >= 1:
        cmd_row = Text("  ")
        cmd_row.append(f"{app.tr('Reuse standalone')}: ", style="dim")
        cmd_row.append(
            f"forersi --session next-run --workflow {rel_reuse_target} --task task.md",
            style=f"bold {COLOR_BLUE}",
        )
        parts.append(MaxWidthBlock(cmd_row, max_width=TABLE_MAX_WIDTH))

    # Section 2: Bounded `v1..v3` revision timeline with causal diagnoses and changed files.
    parts.append(Text(""))
    parts.append(
        section_heading(
            app.tr("Revisions ({count}/{limit})").format(
                count=manifest.revision, limit=manifest.max_revisions
            )
        )
    )
    selected_rev = (
        app.selected.revision if isinstance(app.selected, MetaWorkflowNode) else None
    )
    if not manifest.history:
        resolved_stage = manifest.resolved_active_stage()
        if not app.show_live_progress:
            boot_msg = app.tr("Paused")
        elif resolved_stage == "probing":
            boot_msg = app.tr("Collecting Probe Wave 1 trajectories before evolving v1…")
        elif resolved_stage in ("evolving_probe", "evolving_coevolve"):
            boot_msg = app.tr("Evolving workflow…")
        else:
            boot_msg = app.tr("Bootstrapping initial workflow v1 alongside #0 warm-up…")
        parts.append(
            MaxWidthBlock(Text(f"  ◌ {boot_msg}", style="dim"), max_width=PROSE_MAX_WIDTH)
        )
    else:
        for idx, record in enumerate(manifest.history):
            if idx > 0:
                parts.append(Text(""))
            parts.extend(
                render_revision_card(
                    details,
                    manifest,
                    record,
                    highlighted=(selected_rev == record.revision),
                )
            )

    # Section 3: Expandable syntax-highlighted files inside `<slug>/` (or selected `revisions/vK/`).
    if pkg_files:
        parts.append(Text(""))
        parts.append(
            section_heading(
                app.tr("Package files ({count})").format(count=len(pkg_files)),
                f"{rel_active_pkg}/",
            )
        )
        for idx, (rel_file, file_path) in enumerate(pkg_files):
            if idx > 0:
                parts.append(Text(""))
            expanded = rel_file in details.expanded_meta_files
            parts.append(
                details.collapsible_header(
                    rel_file,
                    expanded=expanded,
                    action=f"app.toggle_meta_file({rel_file!r})",
                    indent="  ",
                )
            )
            if expanded:
                is_md = file_path.suffix.lower() in (".md", ".markdown")
                body = details.render_disclosed_document(
                    file_path,
                    fallback=app.tr("Loading report…"),
                    title=None,
                )
                parts.append(
                    DisclosureBody(
                        MaxWidthBlock(
                            body,
                            max_width=PROSE_MAX_WIDTH if is_md else TABLE_MAX_WIDTH,
                        )
                    )
                )

    # Section 4: Proposed unified diffs targeting ForeRSI's `base` (`meta_workflow/base_patches/`).
    parts.append(Text(""))
    parts.append(
        section_heading(
            app.tr("Base patches ({count})").format(count=len(manifest.base_patches)),
            f"{rel_meta_dir}/base_patches/",
        )
    )
    if not manifest.base_patches:
        parts.append(
            MaxWidthBlock(
                Text(
                    "  "
                    + app.tr(
                        "Installed ForeRSI base files are verified untouched; any proposed base "
                        "runtime improvements appear under meta_workflow/base_patches/."
                    ),
                    style="dim",
                ),
                max_width=PROSE_MAX_WIDTH,
            )
        )
    else:
        for idx, patch in enumerate(manifest.base_patches):
            if idx > 0:
                parts.append(Text(""))
            expanded = patch.slug in details.expanded_base_patches
            targets_badge = ", ".join(patch.target_files[:2])
            if len(patch.target_files) > 2:
                targets_badge += f" +{len(patch.target_files) - 2}"
            parts.append(
                details.collapsible_header(
                    patch.title,
                    expanded=expanded,
                    action=f"app.toggle_base_patch({patch.slug!r})",
                    badge=targets_badge,
                    indent="  ",
                )
            )
            if expanded:
                rationale_path = store.directory / patch.rationale_file
                diff_path = store.directory / patch.patch_file
                rationale_body = details.render_disclosed_document(
                    rationale_path,
                    fallback=app.tr("Loading report…"),
                    title=patch.title,
                )
                diff_body = details.render_disclosed_document(
                    diff_path,
                    fallback=app.tr("Loading report…"),
                    title=None,
                )
                parts.append(
                    DisclosureBody(
                        Group(
                            MaxWidthBlock(rationale_body, max_width=PROSE_MAX_WIDTH),
                            Text(""),
                            MaxWidthBlock(diff_body, max_width=TABLE_MAX_WIDTH),
                        )
                    )
                )
            else:
                snippet, _ = summarize_lead_text(
                    f"{patch.patch_file}  ·  {', '.join(patch.target_files)}",
                    OVERVIEW_NOTE_CELLS,
                )
                parts.append(
                    MaxWidthBlock(Text(snippet, style="dim"), max_width=PROSE_MAX_WIDTH, indent="    ")
                )

    return Group(*parts)


def active_meta_package_view(
    app: WorkProgressApp,
) -> tuple[list[tuple[str, Path]], Path, int | None]:
    """Return `(files, root_directory, snapshot_revision)` for the active `Workflow` selection."""
    manifest = app.meta_manifest
    if manifest is None:
        return ([], app.meta_store.directory, None)
    selected = app.selected
    if (
        isinstance(selected, MetaWorkflowNode)
        and selected.revision < manifest.revision
        and (rev_files := app.meta_revision_files.get(selected.revision))
    ):
        return (
            rev_files,
            app.meta_store.revision_snapshot_directory(selected.revision),
            selected.revision,
        )
    return (app.meta_package_files, app.meta_store.package_directory(manifest), None)


def render_revision_card(
    details: ProgressDetails,
    manifest: MetaWorkflowManifest,
    record: MetaRevisionRecord,
    *,
    highlighted: bool,
) -> list[RenderableType]:
    """Render one clickable `v1..v3` revision row with stage badge, summary, and modified files."""
    app = details.app
    is_final_converged = manifest.converged and record.revision == manifest.revision
    accent = COLOR_GREEN if is_final_converged else COLOR_LAVENDER
    stage_name = app.tr(STAGE_LABELS.get(record.stage, "Post-probe"))
    click_meta = {"@click": f"app.select_meta_revision({record.revision})"}

    row = Text("  ")
    row.append(
        "◆ " if highlighted else "✓ ",
        style=Style(color=accent, bold=highlighted, meta=click_meta),
    )
    rev_title = app.tr("Workflow v{revision}").format(revision=record.revision)
    row.append(
        rev_title,
        style=Style(color=accent if highlighted else COLOR_BLUE, bold=True, meta=click_meta),
    )

    badges = [
        stage_name,
        app.tr("at {count} nodes").format(count=record.pool_item_count),
    ]
    if is_final_converged:
        badges.append(app.tr("Converged"))
    if record.nudges_count > 0:
        badges.append(app.tr("{count} nudges").format(count=record.nudges_count))
    if record.suggested_directions_count > 0:
        badges.append(
            app.tr("{count} directions").format(count=record.suggested_directions_count)
        )
    if record.explorer_concurrency_cap is not None:
        badges.append(
            app.tr("cap {cap}").format(cap=record.explorer_concurrency_cap)
        )
    badges.append(record.recorded_at)
    row.append("   " + " · ".join(badges), style="dim")

    blocks: list[RenderableType] = [MaxWidthBlock(row, max_width=TABLE_MAX_WIDTH)]
    blocks.append(OverviewNoteBlock(Text(record.summary.strip()), max_width=PROSE_MAX_WIDTH))
    if record.changed_files:
        files_text = Text("    ")
        files_text.append(", ".join(record.changed_files), style=COLOR_AMBER)
        blocks.append(MaxWidthBlock(files_text, max_width=PROSE_MAX_WIDTH))
    return blocks


def format_meta_stage_summary(
    app: WorkProgressApp,
    manifest: MetaWorkflowManifest,
    *,
    live: bool,
) -> tuple[str, str]:
    """Return `(localized_status_label, hex_color)` summarizing `manifest` for banners and headers."""
    tr = app.tr
    stage = manifest.resolved_active_stage()
    rev = manifest.revision
    if manifest.converged or stage == "converged":
        return (
            f"✓ {tr('Workflow v{revision}').format(revision=rev)} · {tr('Converged')}",
            COLOR_GREEN,
        )
    if not live:
        shown_rev = max(1, rev)
        return (
            f"{tr('Workflow v{revision}').format(revision=shown_rev)} · {tr('Paused')}",
            COLOR_LAVENDER,
        )
    if stage == "bootstrapping":
        return (
            f"● {tr('Workflow v{revision}').format(revision=1)} · {tr('Bootstrapping…')}",
            COLOR_LAVENDER,
        )
    if stage in ("evolving_probe", "evolving_coevolve"):
        target = min(manifest.max_revisions, rev + 1)
        arrow_lbl = tr("Workflow v{current}→v{target}").format(current=rev, target=target)
        return (f"● {arrow_lbl} · {tr('Evolving…')}", COLOR_LAVENDER)
    if stage == "probing":
        return (
            f"● {tr('Workflow v{revision}').format(revision=rev)} · {tr('Probing')}",
            COLOR_LAVENDER,
        )
    return (
        f"● {tr('Workflow v{revision}').format(revision=rev)} · {tr('Observing')}",
        COLOR_LAVENDER,
    )


def display_relative_path(path: Path) -> str:
    """Format `path` relative to `Path.cwd()` when nested inside it, else as a clean POSIX string."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()
