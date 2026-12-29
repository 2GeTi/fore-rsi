// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the Herdr and ForeRSI projects

//! Desktop ForeRSI sidebar cell rendering, pinned shortcuts, and hit-target registration.

use std::collections::HashSet;

use super::super::sidebar::{
    displayed_workspace_status, render_parent_group_toggle, render_workspace_rows, workspace_rows,
};
use super::super::*;
use super::chrome::render_sidebar_bottom_chrome;
use super::controls::{
    effective_viewed_inner_session, progress_pane, root_session_dir_for, ui_language_is_chinese,
};
use super::graphics::{render_brand_header_cells, BRAND_HEADER_ROWS};
use super::layout::{
    endpoint_row_geometry, navigation_row_geometry, MemberRowSpec, MemberStateColumn,
    SidebarListLayout,
};
use super::tree::{
    endpoint_navigation_rows, localized_group_label, member_agent_state, member_label,
    member_row_visuals, navigation_rows, truncate_member_label_preserving_seat,
    EndpointNavigationRow, NavigationRow, WORK_PROGRESS_LABEL, WORK_PROGRESS_LABEL_ZH,
};

const TERMINAL_SHORTCUT_LABEL: &str = "+ Terminal";

struct RowRenderContext<'a> {
    endpoint_id: &'a ClientEndpointId,
    endpoint_active: bool,
    multi_endpoint: bool,
    snapshot: &'a ClientShellSnapshot,
    config: &'a ClientShellConfig,
    collapsed_groups: &'a HashSet<String>,
    navigating: bool,
    selected_workspace: bool,
    dragged_workspace: bool,
    state_column: MemberStateColumn,
}

/// Render the unified tree and keep Herdr's existing pane and workspace hit paths.
pub(in crate::client::shell) fn render_sidebar(
    buffer: &mut Buffer,
    area: Rect,
    snapshot: &ClientShellSnapshot,
    config: &ClientShellConfig,
    state: &mut ShellRenderState<'_>,
    hits: &mut ShellHitMap,
    workflow_sidebar: bool,
) {
    render_sidebar_background(buffer, area, &config.palette);
    if area.height == 0 || area.width <= 1 {
        return;
    }
    let palette = &config.palette;
    let rows = navigation_rows(snapshot, config, state.collapsed_groups, workflow_sidebar);
    let geometry = navigation_row_geometry(&rows, snapshot, state.collapsed_groups, config);
    let selected_workspace_id = state.selected_workspace_id;
    let active_endpoint_id = state.active_endpoint_id;
    let layout = SidebarListLayout::prepare(
        area,
        Some(snapshot),
        geometry,
        config,
        state,
        hits,
        |reveal_focused, reveal_navigation| {
            rows.iter().position(|row| match row {
                NavigationRow::Workspace { workspace, .. } => {
                    if reveal_navigation {
                        selected_workspace_id.is_some_and(|target| {
                            target.matches(active_endpoint_id, &workspace.workspace_id)
                        })
                    } else {
                        workspace.focused && !workflow_sidebar
                    }
                }
                NavigationRow::Member { member, .. } => reveal_focused && member.pane.focused,
                NavigationRow::InnerProgress { focused, .. } => reveal_focused && *focused,
                NavigationRow::InnerSession { active, .. } => reveal_focused && *active,
                NavigationRow::Group { .. } => false,
            })
        },
    );
    let state_column = MemberStateColumn::measure(
        rows.iter().map(|row| (row, snapshot)),
        layout.content_width,
        config,
    );
    for (index, rect) in layout.visible_rows(*state.workspace_scroll) {
        let row = &rows[index];
        let (selected_workspace, dragged_workspace) = match row {
            NavigationRow::Workspace { workspace, .. } => (
                state.selected_workspace_id.is_some_and(|target| {
                    target.matches(state.active_endpoint_id, &workspace.workspace_id)
                }),
                state.dragged_workspace_id == Some(workspace.workspace_id.as_str()),
            ),
            NavigationRow::Group { .. }
            | NavigationRow::Member { .. }
            | NavigationRow::InnerSession { .. }
            | NavigationRow::InnerProgress { .. } => (false, false),
        };
        let context = RowRenderContext {
            endpoint_id: &ClientEndpointId::Local,
            endpoint_active: true,
            multi_endpoint: false,
            snapshot,
            config,
            collapsed_groups: state.collapsed_groups,
            navigating: state.selected_workspace_id.is_some(),
            selected_workspace,
            dragged_workspace,
            state_column,
        };
        render_row(buffer, rect, row, &context, hits, palette);
    }
    render_scrollbar_if_needed(buffer, &layout, hits, palette);
    if let Some(row) = state
        .workspace_drop_indicator_row
        .filter(|row| *row >= layout.body.y && *row < layout.body.bottom())
    {
        put_text(
            buffer,
            layout.body.x,
            row,
            layout.content_width,
            &"─".repeat(layout.content_width as usize),
            Style::default().fg(palette.accent),
        );
    }
    render_sidebar_bottom_chrome(
        buffer,
        area,
        layout.body.width,
        Some(snapshot),
        layout.bottom_chrome,
        state.sidebar_is_light,
        config,
        hits,
    );
}

/// Render all endpoint roots, workspaces, workflow groups, and Agent panes in one tree.
pub(in crate::client::shell) fn render_endpoint_sidebar(
    buffer: &mut Buffer,
    area: Rect,
    config: &ClientShellConfig,
    state: &mut ShellRenderState<'_>,
    hits: &mut ShellHitMap,
) {
    render_sidebar_background(buffer, area, &config.palette);
    if area.height == 0 || area.width <= 1 {
        return;
    }
    let palette = &config.palette;
    let empty_collapsed_groups = HashSet::new();
    let rows = endpoint_navigation_rows(
        state.endpoints,
        state.collapsed_endpoints,
        state.collapsed_groups,
        state.remote_collapsed_groups,
        config,
    );
    let active_snapshot = state
        .endpoints
        .iter()
        .find(|endpoint| &endpoint.endpoint_id == state.active_endpoint_id)
        .and_then(|endpoint| endpoint.snapshot.as_deref());
    let geometry = endpoint_row_geometry(&rows, state, &empty_collapsed_groups, config);
    let selected_workspace_id = state.selected_workspace_id;
    let active_endpoint_id = state.active_endpoint_id;
    let layout = SidebarListLayout::prepare(
        area,
        active_snapshot,
        geometry,
        config,
        state,
        hits,
        |_reveal_focused, reveal_navigation| {
            rows.iter().position(|row| match row {
                EndpointNavigationRow::Endpoint { .. } => false,
                EndpointNavigationRow::Content { endpoint, row, .. } => match row {
                    NavigationRow::Workspace { workspace, .. } => {
                        if reveal_navigation {
                            selected_workspace_id.is_some_and(|target| {
                                target.matches(&endpoint.endpoint_id, &workspace.workspace_id)
                            })
                        } else {
                            endpoint.endpoint_id == *active_endpoint_id && workspace.focused
                        }
                    }
                    NavigationRow::Group { .. }
                    | NavigationRow::Member { .. }
                    | NavigationRow::InnerSession { .. }
                    | NavigationRow::InnerProgress { .. } => false,
                },
            })
        },
    );
    let state_column = MemberStateColumn::measure(
        rows.iter().filter_map(|row| match row {
            EndpointNavigationRow::Content { snapshot, row, .. } => Some((row, *snapshot)),
            EndpointNavigationRow::Endpoint { .. } => None,
        }),
        layout.content_width,
        config,
    );
    for (index, rect) in layout.visible_rows(*state.workspace_scroll) {
        match &rows[index] {
            EndpointNavigationRow::Endpoint { endpoint } => {
                let collapsed = state.collapsed_endpoints.contains(&endpoint.endpoint_id);
                let status_badge = crate::client::shell::endpoints::sidebar::render_endpoint_row(
                    buffer,
                    rect,
                    if collapsed { "▸" } else { "▾" },
                    endpoint,
                    &endpoint.endpoint_id == state.active_endpoint_id && collapsed,
                    state.machine_diagnostics,
                    palette,
                );
                hits.machines.push(MachineHit {
                    rect,
                    status_badge,
                    collapse_toggle: Rect::new(
                        rect.x.saturating_add(1),
                        rect.y,
                        u16::from(rect.width > 1),
                        1,
                    ),
                    endpoint_id: endpoint.endpoint_id.clone(),
                });
            }
            EndpointNavigationRow::Content {
                endpoint,
                snapshot,
                row,
            } => {
                let collapsed_groups =
                    crate::client::shell::endpoints::sidebar::collapsed_groups_for_endpoint(
                        state,
                        &endpoint.endpoint_id,
                    )
                    .unwrap_or(&empty_collapsed_groups);
                let selected = match row {
                    NavigationRow::Workspace { workspace, .. } => {
                        state.selected_workspace_id.is_some_and(|target| {
                            target.matches(&endpoint.endpoint_id, &workspace.workspace_id)
                        })
                    }
                    NavigationRow::Group { .. }
                    | NavigationRow::Member { .. }
                    | NavigationRow::InnerSession { .. }
                    | NavigationRow::InnerProgress { .. } => false,
                };
                let context = RowRenderContext {
                    endpoint_id: &endpoint.endpoint_id,
                    endpoint_active: &endpoint.endpoint_id == state.active_endpoint_id,
                    multi_endpoint: true,
                    snapshot,
                    config,
                    collapsed_groups,
                    navigating: state.selected_workspace_id.is_some(),
                    selected_workspace: selected,
                    dragged_workspace: false,
                    state_column,
                };
                render_row(buffer, rect, row, &context, hits, palette);
                if endpoint.status != ClientEndpointStatus::Online {
                    buffer.set_style(
                        rect,
                        Style::default()
                            .fg(palette.overlay0)
                            .add_modifier(Modifier::DIM),
                    );
                }
            }
        }
    }
    render_scrollbar_if_needed(buffer, &layout, hits, palette);
    render_sidebar_bottom_chrome(
        buffer,
        area,
        layout.body.width,
        active_snapshot,
        layout.bottom_chrome,
        state.sidebar_is_light,
        config,
        hits,
    );
}

/// Pin the ForeRSI brand header, progress shortcut, and terminal creation above the scrollable tree.
pub(in crate::client::shell::render) fn render_progress_shortcuts(
    buffer: &mut Buffer,
    mut area: Rect,
    snapshot: &ClientShellSnapshot,
    config: &ClientShellConfig,
    state: &ShellRenderState<'_>,
    hits: &mut ShellHitMap,
    workflow_sidebar: bool,
) -> Rect {
    let pane = progress_pane(snapshot);
    let viewed_inner = effective_viewed_inner_session(snapshot);
    let root_dir = root_session_dir_for(snapshot);
    if config.fore_rsi && !state.sidebar_collapsed && area.width >= 16 && area.height >= 10 {
        render_sidebar_background(
            buffer,
            Rect::new(area.x, area.y, area.width, BRAND_HEADER_ROWS),
            &config.palette,
        );
        let brand_rect = Rect::new(area.x, area.y, area.width - 1, BRAND_HEADER_ROWS);
        hits.sidebar_brand = brand_rect;
        if !state.kitty_brand_logo {
            render_brand_header_cells(buffer, brand_rect, &config.palette, state.sidebar_is_light);
        }
        if config.mouse_capture {
            if let Some(progress) = pane {
                push_root_progress_hit(
                    brand_rect,
                    &progress.pane_id,
                    root_dir.as_deref(),
                    state,
                    hits,
                );
            }
        }
        area = Rect::new(
            area.x,
            area.y + BRAND_HEADER_ROWS,
            area.width,
            area.height - BRAND_HEADER_ROWS,
        );
    }
    let Some(pane) = pane else {
        return area;
    };
    if area.width <= 1 || area.height <= 1 {
        return area;
    }
    let height = if area.height >= 4 { 2 } else { 1 };
    render_sidebar_background(
        buffer,
        Rect::new(area.x, area.y, area.width, height),
        &config.palette,
    );
    let row = Rect::new(area.x, area.y, area.width - 1, 1);
    let label = if config.fore_rsi && ui_language_is_chinese() {
        WORK_PROGRESS_LABEL_ZH
    } else {
        WORK_PROGRESS_LABEL
    };
    let outer_progress_focused = pane.focused && viewed_inner.is_none();
    render_progress_row_content(buffer, row, label, outer_progress_focused, &config.palette);
    if workflow_sidebar && config.mouse_capture && !config.fore_rsi {
        let width = display_width(TERMINAL_SHORTCUT_LABEL).min(row.width);
        hits.sidebar_new_terminal = Rect::new(row.x, row.y + 1, width, 1);
        put_text(
            buffer,
            row.x,
            row.y + 1,
            width,
            TERMINAL_SHORTCUT_LABEL,
            Style::default().fg(config.palette.overlay1),
        );
    }
    push_root_progress_hit(row, &pane.pane_id, root_dir.as_deref(), state, hits);
    Rect::new(area.x, area.y + height, area.width, area.height - height)
}

/// Draw one tree row and register its existing Herdr interaction target.
fn render_row(
    buffer: &mut Buffer,
    rect: Rect,
    row: &NavigationRow<'_>,
    context: &RowRenderContext<'_>,
    hits: &mut ShellHitMap,
    palette: &Palette,
) {
    match row {
        NavigationRow::Workspace { entry, workspace } => {
            let status =
                displayed_workspace_status(context.snapshot, workspace, context.collapsed_groups);
            let workspace_rows =
                workspace_rows(workspace, status, entry.indented, &context.config.spaces);
            render_workspace_rows(
                buffer,
                rect,
                status,
                context.config.status_indicators,
                entry,
                workspace_rows,
                context.endpoint_active && workspace.focused,
                context.selected_workspace,
                context.navigating,
                context.dragged_workspace,
                palette,
            );
            let group_toggle = render_parent_group_toggle(
                buffer,
                rect,
                context.snapshot,
                entry.index,
                context.collapsed_groups,
                palette,
            );
            hits.workspaces.push(WorkspaceHit {
                rect,
                endpoint_id: context.endpoint_id.clone(),
                workspace_id: workspace.workspace_id.clone(),
                indented: entry.indented,
                group_toggle,
            });
        }
        NavigationRow::Group {
            label,
            depth,
            inner_rail,
        } => {
            let is_zh = context.config.fore_rsi && ui_language_is_chinese();
            let display_label = localized_group_label(label, is_zh);
            let (x, style) = if *inner_rail {
                render_inner_rail(buffer, rect, palette);
                (
                    rect.x.saturating_add(3),
                    Style::default().fg(palette.overlay1),
                )
            } else {
                (
                    rect.x.saturating_add(depth.saturating_mul(2)),
                    Style::default()
                        .fg(palette.overlay1)
                        .add_modifier(Modifier::BOLD),
                )
            };
            put_text(
                buffer,
                x,
                rect.y,
                rect.width.saturating_sub(x.saturating_sub(rect.x)),
                &display_label,
                style,
            );
        }
        NavigationRow::Member {
            member,
            depth,
            inner_rail,
        } => {
            let is_zh = context.config.fore_rsi && ui_language_is_chinese();
            let pane = member.pane;
            if *inner_rail {
                render_inner_rail(buffer, rect, palette);
            }
            let label = member_label(*member, is_zh);
            let agent_state = member_agent_state(*member, context.snapshot);
            let (status_icon, icon_style, name_style, state_style) = member_row_visuals(
                *member,
                agent_state,
                palette,
                context.config.status_indicators,
                None,
            );
            let status_icon_width = display_width(status_icon);
            let row_layout = context.state_column.layout_member_row(
                rect,
                &MemberRowSpec {
                    member: *member,
                    depth: *depth,
                    inner_rail: *inner_rail,
                    label,
                    agent_state,
                    status_icon_width,
                    is_zh,
                },
            );
            if context.endpoint_active && pane.focused {
                let hl_rect = if *inner_rail && rect.width > 2 {
                    Rect::new(rect.x + 2, rect.y, rect.width - 2, rect.height)
                } else {
                    rect
                };
                buffer.set_style(hl_rect, Style::default().bg(palette.active_row_bg));
            }
            put_text(
                buffer,
                row_layout.icon_x,
                rect.y,
                status_icon_width,
                status_icon,
                icon_style,
            );
            let trunc_name = truncate_member_label_preserving_seat(label, row_layout.name_width);
            let drawn_name_w = display_width(&trunc_name).min(row_layout.name_width);
            put_text(
                buffer,
                row_layout.name_x,
                rect.y,
                drawn_name_w,
                &trunc_name,
                name_style,
            );
            if let Some(ref state_text) = row_layout.state_text {
                put_text(
                    buffer,
                    row_layout.state_x,
                    rect.y,
                    rect.right().saturating_sub(row_layout.state_x),
                    state_text,
                    state_style,
                );
            }
            if context.multi_endpoint {
                hits.endpoint_agents.push((
                    rect,
                    context.endpoint_id.clone(),
                    pane.pane_id.clone(),
                ));
            } else {
                hits.agents.push((rect, pane.pane_id.clone()));
            }
        }
        NavigationRow::InnerSession {
            name,
            node_badge,
            live,
            expanded,
            default_open,
            active,
        } => {
            if *active && !*expanded {
                buffer.set_style(rect, Style::default().bg(palette.active_row_bg));
            }
            let chevron = if *expanded { " ▾ " } else { " ▸ " };
            let chevron_end = put_segment(
                buffer,
                rect.x,
                rect.y,
                rect.right(),
                chevron,
                Style::default().fg(palette.overlay1),
            );
            let dot_end = put_segment(
                buffer,
                chevron_end,
                rect.y,
                rect.right(),
                if *live { "● " } else { "○ " },
                Style::default().fg(if *live {
                    palette.green
                } else {
                    palette.overlay0
                }),
            );
            let badge_w = if node_badge.is_empty() {
                0
            } else {
                display_width(node_badge).saturating_add(1)
            };
            let name_pad = if badge_w > 0 {
                badge_w.saturating_add(1)
            } else {
                0
            };
            let right_limit = rect.right().saturating_sub(name_pad);
            if right_limit > dot_end {
                let name_style = if *active || *live {
                    Style::default()
                        .fg(palette.text)
                        .add_modifier(Modifier::BOLD)
                } else {
                    Style::default().fg(palette.subtext0)
                };
                put_text(
                    buffer,
                    dot_end,
                    rect.y,
                    right_limit.saturating_sub(dot_end),
                    name,
                    name_style,
                );
            }
            if !node_badge.is_empty() && rect.width > badge_w.saturating_add(6) {
                let bx = rect.right().saturating_sub(badge_w);
                put_text(
                    buffer,
                    bx,
                    rect.y,
                    display_width(node_badge),
                    node_badge,
                    Style::default().fg(if *active || *live {
                        palette.accent
                    } else {
                        palette.overlay1
                    }),
                );
            }
            let chevron_w = chevron_end.saturating_sub(rect.x);
            if chevron_w > 0 {
                hits.fore_rsi_inner_toggles.push(ForeRsiInnerToggleHit {
                    rect: Rect::new(rect.x, rect.y, chevron_w, rect.height),
                    inner_session: (*name).to_owned(),
                    default_open: *default_open,
                });
            }
            if let (Some(progress), Some(rdir)) = (
                progress_pane(context.snapshot),
                root_session_dir_for(context.snapshot),
            ) {
                let body_x = chevron_end.min(rect.right());
                if rect.right() > body_x {
                    hits.fore_rsi_view_switches.push(ForeRsiViewSwitchHit {
                        rect: Rect::new(body_x, rect.y, rect.right() - body_x, rect.height),
                        progress_pane_id: progress.pane_id.clone(),
                        root_session_dir: rdir.into_owned(),
                        inner_session: Some((*name).to_owned()),
                        default_open: *default_open,
                    });
                }
            }
        }
        NavigationRow::InnerProgress {
            session_name,
            default_open,
            focused,
        } => {
            let is_zh = context.config.fore_rsi && ui_language_is_chinese();
            let label = if is_zh {
                WORK_PROGRESS_LABEL_ZH
            } else {
                WORK_PROGRESS_LABEL
            };
            render_inner_rail(buffer, rect, palette);
            let content = Rect::new(
                rect.x.saturating_add(2).min(rect.right()),
                rect.y,
                rect.width.saturating_sub(2),
                rect.height,
            );
            render_progress_row_content(buffer, content, label, *focused, palette);
            if let (Some(progress), Some(rdir)) = (
                progress_pane(context.snapshot),
                root_session_dir_for(context.snapshot),
            ) {
                hits.fore_rsi_view_switches.push(ForeRsiViewSwitchHit {
                    rect,
                    progress_pane_id: progress.pane_id.clone(),
                    root_session_dir: rdir.into_owned(),
                    inner_session: Some((*session_name).to_owned()),
                    default_open: *default_open,
                });
            }
        }
    }
}

fn render_inner_rail(buffer: &mut Buffer, rect: Rect, palette: &Palette) {
    put_segment(
        buffer,
        rect.x,
        rect.y,
        rect.right(),
        " │",
        Style::default()
            .fg(palette.overlay0)
            .add_modifier(Modifier::DIM),
    );
}

fn render_progress_row_content(
    buffer: &mut Buffer,
    rect: Rect,
    label: &str,
    focused: bool,
    palette: &Palette,
) {
    if rect.is_empty() {
        return;
    }
    if focused {
        buffer.set_style(rect, Style::default().bg(palette.active_row_bg));
        let marker_end = put_segment(
            buffer,
            rect.x,
            rect.y,
            rect.right(),
            " ◉ ",
            Style::default()
                .fg(palette.accent)
                .add_modifier(Modifier::BOLD),
        );
        put_text(
            buffer,
            marker_end,
            rect.y,
            rect.right().saturating_sub(marker_end),
            label,
            Style::default()
                .fg(palette.text)
                .add_modifier(Modifier::BOLD),
        );
    } else {
        let shortcut_style = Style::default().fg(palette.accent);
        let marker_end = put_segment(buffer, rect.x, rect.y, rect.right(), " ◈ ", shortcut_style);
        put_text(
            buffer,
            marker_end,
            rect.y,
            rect.right().saturating_sub(marker_end),
            label,
            shortcut_style,
        );
    }
}

fn push_root_progress_hit(
    rect: Rect,
    pane_id: &str,
    root_dir: Option<&str>,
    state: &ShellRenderState<'_>,
    hits: &mut ShellHitMap,
) {
    if let Some(root_dir) = root_dir {
        hits.fore_rsi_view_switches.push(ForeRsiViewSwitchHit {
            rect,
            progress_pane_id: pane_id.to_owned(),
            root_session_dir: root_dir.to_owned(),
            inner_session: None,
            default_open: false,
        });
    } else if state.endpoints.len() > 1 {
        hits.endpoint_agents
            .push((rect, state.active_endpoint_id.clone(), pane_id.to_owned()));
    } else {
        hits.agents.push((rect, pane_id.to_owned()));
    }
}

fn render_scrollbar_if_needed(
    buffer: &mut Buffer,
    layout: &SidebarListLayout<'_>,
    hits: &mut ShellHitMap,
    palette: &Palette,
) {
    if !layout.show_scrollbar {
        return;
    }
    hits.workspace_scrollbar = Rect::new(
        layout.body.right() - 1,
        layout.body.y,
        1,
        layout.body.height,
    );
    crate::client::shell::scroll::render_list_scrollbar(
        buffer,
        hits.workspace_scrollbar,
        layout.metrics,
        palette,
    );
}
