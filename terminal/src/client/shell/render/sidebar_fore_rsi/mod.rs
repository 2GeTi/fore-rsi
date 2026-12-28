// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the Herdr and ForeRSI projects

//! Workspace, workflow-group, and pane navigation for the ForeRSI terminal.
//!
//! The workflow supplies group metadata; this client only arranges existing panes.
//! A progress view is an ordinary pane, so selecting it uses the same focus path
//! as selecting an agent.

mod chrome;
mod controls;
mod graphics;

use std::{
    borrow::Cow,
    collections::{BTreeMap, HashMap, HashSet},
};

pub(in crate::client::shell) use chrome::{
    global_alert_uses_view_request, has_non_progress_global_alert, render_fore_rsi_global_alert_bar,
};
use chrome::{prepare_sidebar_bottom_chrome, render_sidebar_bottom_chrome};
#[cfg(test)]
pub(in crate::client::shell) use controls::with_test_ui_language_path;
pub(in crate::client::shell) use controls::{
    active_alert_kind_token, arm_or_confirm_workflow_finish, budget_button_target,
    expand_inner_session, expire_optimistic_deadlines, has_active_workflow_agents,
    has_workflow_agent_panes, is_inner_session_expanded, next_optimistic_deadline, progress_pane,
    request_fore_rsi_open_alert_detail, request_fore_rsi_open_budget,
    request_fore_rsi_resume_alert, request_fore_rsi_view_switch, request_workflow_resume,
    request_workflow_stop, resumable_session_dir, session_controls, toggle_inner_session_expanded,
    toggle_ui_language, ui_language_is_chinese, workflow_status_token, workflow_workspace_id,
};
use controls::{
    effective_viewed_inner_session, parse_inner_catalog, root_session_dir_for, token,
    InnerCatalogEntry, AGENT_SEAT_TOOL_CALLS_METADATA_KEY, AGENT_STATE_METADATA_KEY,
    AGENT_TOOL_CALLS_METADATA_KEY, AGENT_WAIT_TARGET_METADATA_KEY, ENTRY_TOKEN, GROUP_ORDER_TOKEN,
    GROUP_TOKEN, INNER_CATALOG_TOKEN, INNER_SESSIONS_GROUP_KEY, INNER_SESSION_TOKEN,
    LEGACY_TRUNCATED_TOKEN_VALUE_LEN, MEMBER_TOKEN, VIEW_TOKEN,
};
pub(in crate::client::shell) use graphics::{
    brand_logo_placement, charts_overlay_blocks_surface_patch, charts_overlay_changed_on_disk,
    sync_and_collect_chart_placements,
};
use graphics::{render_brand_header_cells, BRAND_HEADER_ROWS};

use super::agent_sidebar::ordered_agent_pane_ids;
use super::sidebar::{
    displayed_workspace_status, render_parent_group_toggle, render_workspace_rows,
    workspace_entries, workspace_rows,
};
use super::*;
use crate::protocol::{ClientShellAgent, ClientShellPane};

const WORK_PROGRESS_LABEL: &str = "Work progress";
const WORK_PROGRESS_LABEL_ZH: &str = "工作进展";
const TERMINAL_LABEL: &str = "Terminal";
const TERMINAL_LABEL_ZH: &str = "终端";
/// Blank cells kept between the longest member name and the shared state column, which ends flush
/// against the sidebar divider or scrollbar.
const MEMBER_STATE_GAP: u16 = 1;

/// Sidebar-wide column that every member's state word (`运行中`, `paused`) starts at.
///
/// Appending the state right after each name made the words jump left and right with name
/// length. One shared column keeps them aligned; full words are used when every name still fits
/// beside them, otherwise the compact words (`运行`, `quota out`) leave more room for names.
#[derive(Clone, Copy, Default)]
struct MemberStateColumn {
    width: u16,
    compact: bool,
}

impl MemberStateColumn {
    /// Measure every member row once so scrolling never shifts the column.
    fn measure<'a>(
        rows: impl Iterator<Item = (&'a NavigationRow<'a>, &'a ClientShellSnapshot)>,
        row_width: u16,
        config: &ClientShellConfig,
    ) -> Self {
        let is_zh = config.fore_rsi && ui_language_is_chinese();
        let mut full_width = 0;
        let mut compact_width = 0;
        // (cells before the name, name width) for rows that show a state word.
        let mut names = Vec::new();
        let mut min_names = Vec::new();
        for (row, snapshot) in rows {
            let NavigationRow::Member {
                member,
                depth,
                inner_rail,
            } = row
            else {
                continue;
            };
            let Some(state) = member_agent_state(*member, snapshot) else {
                continue;
            };
            full_width = full_width.max(display_width(localized_agent_state(state, is_zh)));
            compact_width = compact_width.max(display_width(compact_agent_state(state, is_zh)));
            // Status icons are one cell wide and followed by one blank cell.
            let name_x = member_indent(*depth, *inner_rail).saturating_add(2);
            let label = member_label(*member, is_zh);
            let label_w = display_width(label);
            let min_w = u16::try_from(min_member_label_budget(label))
                .unwrap_or(4)
                .min(label_w);
            let steps_extra = member_tool_calls(*member).map_or(0, |steps| {
                1u16.saturating_add(display_width(&steps.to_string()))
            });
            if !*inner_rail {
                min_names.push((name_x, min_w));
            }
            names.push((name_x, label_w.saturating_add(steps_extra)));
        }
        let fits_all = |items: &[(u16, u16)], column_width: u16| {
            let reserved = column_width.saturating_add(MEMBER_STATE_GAP);
            items.iter().all(|(name_x, width)| {
                name_x.saturating_add(*width).saturating_add(reserved) <= row_width
            })
        };
        if fits_all(&names, full_width)
            || (full_width == compact_width && fits_all(&min_names, full_width))
        {
            Self {
                width: full_width,
                compact: false,
            }
        } else if fits_all(&min_names, compact_width) {
            Self {
                width: compact_width,
                compact: true,
            }
        } else {
            Self {
                width: 0,
                compact: true,
            }
        }
    }

    fn resolve_row_state<'a>(
        self,
        member: Member<'a>,
        state: &'a str,
        free_after_full_name: u16,
        is_zh: bool,
    ) -> Cow<'a, str> {
        let max_non_truncating = free_after_full_name.max(self.width);
        if matches!(state, "waiting" | "queued" | "sleeping") {
            if let Some(target) = member
                .token(AGENT_WAIT_TARGET_METADATA_KEY)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                for tier in [
                    WaitLabelTier::Full,
                    WaitLabelTier::Compact,
                    WaitLabelTier::Tight,
                ] {
                    if let Some(cand) = format_wait_target_tier(target, tier, is_zh) {
                        if display_width(&cand) <= max_non_truncating {
                            return cand;
                        }
                    }
                }
            }
        }
        Cow::Borrowed(if self.compact {
            compact_agent_state(state, is_zh)
        } else {
            localized_agent_state(state, is_zh)
        })
    }
}

/// Pane identity is available before the harness has been detected as an agent.
#[derive(Clone, Copy)]
struct Member<'a> {
    pane: &'a ClientShellPane,
    agent: Option<&'a ClientShellAgent>,
    tab_label: Option<&'a str>,
    seat_label_override: Option<&'a str>,
    accumulated_steps: Option<u64>,
}

impl<'a> Member<'a> {
    fn token(self, key: &str) -> Option<&'a str> {
        token(&self.pane.tokens, key)
    }
}

#[derive(Default)]
struct ForeRsiGroup<'a> {
    order: Option<u64>,
    has_entry: bool,
    members: Vec<Member<'a>>,
}

/// Rows in the unified workspace → group → pane tree.
enum NavigationRow<'a> {
    Workspace {
        entry: WorkspaceEntry,
        workspace: &'a ClientShellWorkspace,
    },
    Group {
        label: &'a str,
        depth: u16,
        inner_rail: bool,
    },
    Member {
        member: Member<'a>,
        depth: u16,
        inner_rail: bool,
    },
    InnerSession {
        name: &'a str,
        node_badge: &'a str,
        live: bool,
        expanded: bool,
        default_open: bool,
        active: bool,
    },
    InnerProgress {
        session_name: &'a str,
        default_open: bool,
        focused: bool,
    },
}

enum EndpointNavigationRow<'a> {
    Endpoint {
        endpoint: &'a ClientShellEndpoint,
    },
    Content {
        endpoint: &'a ClientShellEndpoint,
        row: NavigationRow<'a>,
    },
}

/// Render the unified tree and keep Herdr's existing pane and workspace hit paths.
pub(crate) fn render_sidebar(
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
    let bottom_chrome = prepare_sidebar_bottom_chrome(area, Some(snapshot), config);
    hits.sidebar_divider = Rect::new(area.right() - 1, area.y, 1, area.height);
    hits.sidebar_section_divider = Rect::default();
    hits.sidebar_resume = Rect::default();
    hits.sidebar_pause = Rect::default();
    hits.sidebar_finish = Rect::default();
    hits.sidebar_budget = Rect::default();
    let body = Rect::new(
        area.x,
        area.y,
        area.width - 1,
        area.height.saturating_sub(bottom_chrome.rows),
    );
    hits.workspace_body = body;
    hits.agent_body = Rect::default();
    hits.workspace_scrollbar = Rect::default();
    hits.agent_scrollbar = Rect::default();
    hits.workspace_scroll_metrics = None;
    hits.agent_scroll_metrics = None;
    hits.workspace_max_scroll = 0;

    let rows = navigation_rows(snapshot, config, state.collapsed_groups, workflow_sidebar);
    let heights = rows
        .iter()
        .map(|row| match row {
            NavigationRow::Workspace { entry, workspace } => workspace_rows(
                workspace,
                displayed_workspace_status(snapshot, workspace, state.collapsed_groups),
                entry.indented,
                &config.spaces,
            )
            .len()
            .max(1),
            NavigationRow::Group { .. }
            | NavigationRow::Member { .. }
            | NavigationRow::InnerSession { .. }
            | NavigationRow::InnerProgress { .. } => 1,
        })
        .map(|height| height.min(u16::MAX as usize) as u16)
        .collect::<Vec<_>>();
    let gaps = rows
        .iter()
        .enumerate()
        .map(|(index, cur)| {
            let cur_in_inner = matches!(
                cur,
                NavigationRow::InnerProgress { .. }
                    | NavigationRow::Group {
                        inner_rail: true,
                        ..
                    }
                    | NavigationRow::Member {
                        inner_rail: true,
                        ..
                    }
            );
            u16::from(match rows.get(index + 1) {
                Some(
                    NavigationRow::Workspace { .. }
                    | NavigationRow::Group {
                        depth: 0,
                        inner_rail: false,
                        ..
                    },
                ) => true,
                Some(NavigationRow::InnerSession { .. }) if cur_in_inner => true,
                _ => false,
            })
        })
        .collect::<Vec<_>>();
    let can_reveal = body.height > 1;
    let reveal_focused = can_reveal && std::mem::take(state.reveal_focused_workspace);
    let reveal_navigation = can_reveal && std::mem::take(state.reveal_navigation_workspace);
    if reveal_focused || reveal_navigation {
        let target = rows.iter().position(|row| match row {
            NavigationRow::Workspace { workspace, .. } => {
                if reveal_navigation {
                    state.selected_workspace_id.is_some_and(|target| {
                        target.matches(state.active_endpoint_id, &workspace.workspace_id)
                    })
                } else {
                    workspace.focused && !workflow_sidebar
                }
            }
            NavigationRow::Member { member, .. } => reveal_focused && member.pane.focused,
            NavigationRow::InnerProgress { focused, .. } => reveal_focused && *focused,
            NavigationRow::InnerSession { active, .. } => reveal_focused && *active,
            NavigationRow::Group { .. } => false,
        });
        if let Some(target) = target {
            *state.workspace_scroll = super::scroll::list_scroll_start_to_reveal(
                &heights,
                &gaps,
                body.height,
                *state.workspace_scroll,
                target,
            );
        }
    }
    let metrics =
        super::scroll::list_scroll_metrics(&heights, &gaps, body.height, *state.workspace_scroll);
    *state.workspace_scroll = metrics
        .max_offset_from_bottom
        .saturating_sub(metrics.offset_from_bottom);
    *state.agent_scroll = 0;
    hits.workspace_scroll_metrics = Some(metrics);
    hits.workspace_max_scroll = metrics.max_offset_from_bottom;
    let show_scrollbar = metrics.max_offset_from_bottom > 0 && body.width > 1;
    let content_width = body.width.saturating_sub(u16::from(show_scrollbar));
    let state_column = MemberStateColumn::measure(
        rows.iter().map(|row| (row, snapshot)),
        content_width,
        config,
    );
    let mut y = body.y;
    for (index, row) in rows.iter().enumerate().skip(*state.workspace_scroll) {
        let height = heights[index].min(body.height);
        if y >= body.bottom() || y.saturating_add(height) > body.bottom() {
            break;
        }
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
        render_row(
            buffer,
            Rect::new(body.x, y, content_width, height),
            row,
            &context,
            hits,
            palette,
        );
        y = y.saturating_add(height).saturating_add(gaps[index]);
    }
    if show_scrollbar {
        hits.workspace_scrollbar = Rect::new(body.right() - 1, body.y, 1, body.height);
        super::scroll::render_list_scrollbar(buffer, hits.workspace_scrollbar, metrics, palette);
    }
    if let Some(row) = state
        .workspace_drop_indicator_row
        .filter(|row| *row >= body.y && *row < body.bottom())
    {
        put_text(
            buffer,
            body.x,
            row,
            content_width,
            &"─".repeat(content_width as usize),
            Style::default().fg(palette.accent),
        );
    }
    render_sidebar_bottom_chrome(
        buffer,
        area,
        body.width,
        Some(snapshot),
        bottom_chrome,
        state.sidebar_is_light,
        config,
        hits,
    );
}

/// Render all endpoint roots, workspaces, workflow groups, and Agent panes in one tree.
pub(crate) fn render_endpoint_sidebar(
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
    let bottom_chrome = prepare_sidebar_bottom_chrome(area, active_snapshot, config);
    hits.sidebar_divider = Rect::new(area.right() - 1, area.y, 1, area.height);
    hits.sidebar_section_divider = Rect::default();
    hits.sidebar_resume = Rect::default();
    hits.sidebar_pause = Rect::default();
    hits.sidebar_finish = Rect::default();
    hits.sidebar_budget = Rect::default();
    hits.workspace_body = Rect::new(
        area.x,
        area.y,
        area.width - 1,
        area.height.saturating_sub(bottom_chrome.rows),
    );
    hits.agent_body = Rect::default();
    hits.workspace_scrollbar = Rect::default();
    hits.agent_scrollbar = Rect::default();
    hits.workspace_scroll_metrics = None;
    hits.agent_scroll_metrics = None;
    hits.workspace_max_scroll = 0;

    let heights = rows
        .iter()
        .map(|row| match row {
            EndpointNavigationRow::Endpoint { .. } => 1,
            EndpointNavigationRow::Content { endpoint, row } => match row {
                NavigationRow::Workspace { entry, workspace } => {
                    let collapsed_groups =
                        crate::client::shell::endpoints::sidebar::collapsed_groups_for_endpoint(
                            state,
                            &endpoint.endpoint_id,
                        )
                        .unwrap_or(&empty_collapsed_groups);
                    workspace_rows(
                        workspace,
                        displayed_workspace_status(
                            snapshot_for(endpoint),
                            workspace,
                            collapsed_groups,
                        ),
                        entry.indented,
                        &config.spaces,
                    )
                    .len()
                    .max(1)
                    .min(u16::MAX as usize) as u16
                }
                NavigationRow::Group { .. }
                | NavigationRow::Member { .. }
                | NavigationRow::InnerSession { .. }
                | NavigationRow::InnerProgress { .. } => 1,
            },
        })
        .collect::<Vec<_>>();
    let gaps = rows
        .iter()
        .enumerate()
        .map(|(index, row)| match (row, rows.get(index + 1)) {
            (
                EndpointNavigationRow::Content {
                    endpoint,
                    row: NavigationRow::Workspace { .. },
                },
                Some(EndpointNavigationRow::Content {
                    endpoint: next_endpoint,
                    row: NavigationRow::Workspace { entry, .. },
                }),
            ) if endpoint.endpoint_id == next_endpoint.endpoint_id => {
                u16::from(!entry.indented) * config.spaces.row_gap
            }
            _ => 0,
        })
        .collect::<Vec<_>>();
    let body = hits.workspace_body;
    let can_reveal = body.height > 1;
    let reveal_focused = can_reveal && std::mem::take(state.reveal_focused_workspace);
    let reveal_navigation = can_reveal && std::mem::take(state.reveal_navigation_workspace);
    if reveal_focused || reveal_navigation {
        let target = rows.iter().position(|row| match row {
            EndpointNavigationRow::Endpoint { .. } => false,
            EndpointNavigationRow::Content { endpoint, row } => match row {
                NavigationRow::Workspace { workspace, .. } => {
                    if reveal_navigation {
                        state.selected_workspace_id.is_some_and(|target| {
                            target.matches(&endpoint.endpoint_id, &workspace.workspace_id)
                        })
                    } else {
                        endpoint.endpoint_id == *state.active_endpoint_id && workspace.focused
                    }
                }
                NavigationRow::Group { .. }
                | NavigationRow::Member { .. }
                | NavigationRow::InnerSession { .. }
                | NavigationRow::InnerProgress { .. } => false,
            },
        });
        if let Some(target) = target {
            *state.workspace_scroll = super::scroll::list_scroll_start_to_reveal(
                &heights,
                &gaps,
                body.height,
                *state.workspace_scroll,
                target,
            );
        }
    }
    let metrics =
        super::scroll::list_scroll_metrics(&heights, &gaps, body.height, *state.workspace_scroll);
    *state.workspace_scroll = metrics
        .max_offset_from_bottom
        .saturating_sub(metrics.offset_from_bottom);
    *state.agent_scroll = 0;
    hits.workspace_scroll_metrics = Some(metrics);
    hits.workspace_max_scroll = metrics.max_offset_from_bottom;
    let show_scrollbar = metrics.max_offset_from_bottom > 0 && body.width > 1;
    let content_width = body.width.saturating_sub(u16::from(show_scrollbar));
    let state_column = MemberStateColumn::measure(
        rows.iter().filter_map(|row| match row {
            EndpointNavigationRow::Content { endpoint, row } => {
                endpoint.snapshot.as_deref().map(|snapshot| (row, snapshot))
            }
            EndpointNavigationRow::Endpoint { .. } => None,
        }),
        content_width,
        config,
    );
    let mut y = body.y;
    for (index, row) in rows.iter().enumerate().skip(*state.workspace_scroll) {
        let height = heights[index].min(body.height);
        if y >= body.bottom() || y.saturating_add(height) > body.bottom() {
            break;
        }
        match row {
            EndpointNavigationRow::Endpoint { endpoint } => {
                let rect = Rect::new(body.x, y, content_width, height);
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
            EndpointNavigationRow::Content { endpoint, row } => {
                let Some(snapshot) = endpoint.snapshot.as_deref() else {
                    continue;
                };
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
                render_row(
                    buffer,
                    Rect::new(body.x, y, content_width, height),
                    row,
                    &context,
                    hits,
                    palette,
                );
                if endpoint.status != ClientEndpointStatus::Online {
                    buffer.set_style(
                        Rect::new(body.x, y, content_width, height),
                        Style::default()
                            .fg(palette.overlay0)
                            .add_modifier(Modifier::DIM),
                    );
                }
            }
        }
        y = y.saturating_add(height).saturating_add(gaps[index]);
    }
    if show_scrollbar {
        hits.workspace_scrollbar = Rect::new(body.right() - 1, body.y, 1, body.height);
        super::scroll::render_list_scrollbar(buffer, hits.workspace_scrollbar, metrics, palette);
    }
    render_sidebar_bottom_chrome(
        buffer,
        area,
        body.width,
        active_snapshot,
        bottom_chrome,
        state.sidebar_is_light,
        config,
        hits,
    );
}

/// Expand the owning navigation scopes and return a pane's row in the unified tree.
///
/// Focus actions use this same projection path as rendering so a pane hidden by a
/// collapsed endpoint or worktree group becomes visible before its row is revealed.
pub(crate) fn reveal_endpoint_pane(
    endpoints: &[ClientShellEndpoint],
    collapsed_endpoints: &mut HashSet<ClientEndpointId>,
    collapsed_groups: &mut HashSet<String>,
    remote_collapsed_groups: &mut HashMap<ClientEndpointId, HashSet<String>>,
    config: &ClientShellConfig,
    endpoint_id: &ClientEndpointId,
    pane_id: &str,
) -> Option<usize> {
    collapsed_endpoints.remove(endpoint_id);
    let worktree_key = endpoints
        .iter()
        .find(|endpoint| &endpoint.endpoint_id == endpoint_id)
        .and_then(|endpoint| endpoint.snapshot.as_deref())
        .and_then(|snapshot| {
            let pane = snapshot.panes.iter().find(|pane| pane.pane_id == pane_id)?;
            let workspace = snapshot
                .workspaces
                .iter()
                .find(|workspace| workspace.workspace_id == pane.workspace_id)?;
            workspace
                .worktree
                .as_ref()
                .filter(|worktree| worktree.is_linked_worktree)
                .map(|worktree| worktree.key.clone())
        });
    if let Some(worktree_key) = worktree_key {
        if endpoint_id.is_local() {
            collapsed_groups.remove(&worktree_key);
        } else {
            remote_collapsed_groups
                .entry(endpoint_id.clone())
                .or_default()
                .remove(&worktree_key);
        }
    }
    endpoint_navigation_rows(
        endpoints,
        collapsed_endpoints,
        collapsed_groups,
        remote_collapsed_groups,
        config,
    )
    .iter()
    .position(|row| {
        matches!(
            row,
            EndpointNavigationRow::Content {
                endpoint,
                row: NavigationRow::Member { member, .. },
            } if &endpoint.endpoint_id == endpoint_id && member.pane.pane_id == pane_id
        )
    })
}
/// Pin the ForeRSI brand header, progress shortcut, and terminal creation above the scrollable tree.
pub(super) fn render_progress_shortcuts(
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
                if let Some(ref rdir) = root_dir {
                    hits.fore_rsi_view_switches.push(ForeRsiViewSwitchHit {
                        rect: brand_rect,
                        progress_pane_id: progress.pane_id.clone(),
                        root_session_dir: rdir.as_ref().to_owned(),
                        inner_session: None,
                        default_open: false,
                    });
                } else if state.endpoints.len() > 1 {
                    hits.endpoint_agents.push((
                        brand_rect,
                        state.active_endpoint_id.clone(),
                        progress.pane_id.clone(),
                    ));
                } else {
                    hits.agents.push((brand_rect, progress.pane_id.clone()));
                }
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
    if outer_progress_focused {
        buffer.set_style(row, Style::default().bg(config.palette.active_row_bg));
        let marker_end = put_segment(
            buffer,
            row.x,
            row.y,
            row.right(),
            " ◉ ",
            Style::default()
                .fg(config.palette.accent)
                .add_modifier(Modifier::BOLD),
        );
        put_text(
            buffer,
            marker_end,
            row.y,
            row.right().saturating_sub(marker_end),
            label,
            Style::default()
                .fg(config.palette.text)
                .add_modifier(Modifier::BOLD),
        );
    } else {
        let shortcut_style = Style::default().fg(config.palette.accent);
        let marker_end = put_segment(buffer, row.x, row.y, row.right(), " ◈ ", shortcut_style);
        put_text(
            buffer,
            marker_end,
            row.y,
            row.right().saturating_sub(marker_end),
            label,
            shortcut_style,
        );
    }
    if workflow_sidebar && config.mouse_capture && !config.fore_rsi {
        let label = format!("+ {TERMINAL_LABEL}");
        let width = display_width(&label).min(row.width);
        hits.sidebar_new_terminal = Rect::new(row.x, row.y + 1, width, 1);
        put_text(
            buffer,
            row.x,
            row.y + 1,
            width,
            &label,
            Style::default().fg(config.palette.overlay1),
        );
    }
    if let Some(rdir) = root_dir {
        hits.fore_rsi_view_switches.push(ForeRsiViewSwitchHit {
            rect: row,
            progress_pane_id: pane.pane_id.clone(),
            root_session_dir: rdir.into_owned(),
            inner_session: None,
            default_open: false,
        });
    } else if state.endpoints.len() > 1 {
        hits.endpoint_agents
            .push((row, state.active_endpoint_id.clone(), pane.pane_id.clone()));
    } else {
        hits.agents.push((row, pane.pane_id.clone()));
    }
    Rect::new(area.x, area.y + height, area.width, area.height - height)
}

/// Project each pane into its actual workspace and group once. The entry reference only
/// affects ordering; it never replaces the member's name or creates a second row.
fn navigation_rows<'a>(
    snapshot: &'a ClientShellSnapshot,
    config: &ClientShellConfig,
    collapsed_groups: &HashSet<String>,
    workflow_sidebar: bool,
) -> Vec<NavigationRow<'a>> {
    let agents: HashMap<_, _> = snapshot
        .agents
        .iter()
        .map(|a| (a.pane_id.as_str(), a))
        .collect();
    let ranks: HashMap<_, _> = ordered_agent_pane_ids(snapshot, config.agent_panel_sort)
        .into_iter()
        .enumerate()
        .map(|(rank, id)| (id, rank))
        .collect();
    let entries: HashSet<_> = snapshot
        .workspaces
        .iter()
        .filter_map(|w| token(&w.tokens, ENTRY_TOKEN))
        .collect();
    let workflow_workspace = workflow_workspace_id(snapshot);
    let mut by_workspace = HashMap::<&str, BTreeMap<Option<&str>, ForeRsiGroup>>::new();
    let mut by_inner = HashMap::<&str, BTreeMap<Option<&str>, ForeRsiGroup>>::new();
    let mut extra_inner_names: Vec<&str> = Vec::new();
    for pane in &snapshot.panes {
        let mut member = Member {
            pane,
            agent: agents.get(pane.pane_id.as_str()).copied(),
            tab_label: None,
            seat_label_override: None,
            accumulated_steps: None,
        };
        if let Some(inner_name) = member.token(INNER_SESSION_TOKEN).filter(|s| !s.is_empty()) {
            if member.token(VIEW_TOKEN) == Some("progress") {
                continue;
            }
            if !extra_inner_names.contains(&inner_name) {
                extra_inner_names.push(inner_name);
            }
            let label = member.token(GROUP_TOKEN);
            let group = by_inner
                .entry(inner_name)
                .or_default()
                .entry(label)
                .or_default();
            if let Some(order) = member
                .token(GROUP_ORDER_TOKEN)
                .and_then(|s| s.parse::<u64>().ok())
            {
                group.order = Some(group.order.map_or(order, |current| current.min(order)));
            }
            group.members.push(member);
            continue;
        }
        let label = member.token(GROUP_TOKEN);
        let entry = entries.contains(pane.terminal_id.as_str());
        let declared_member = label.is_some() && snapshot.agent_view_label.is_none();
        // A workflow workspace uses this tree to switch shells as well as agents.
        let workflow_pane =
            workflow_sidebar && workflow_workspace == Some(pane.workspace_id.as_str());
        let visible =
            entry || declared_member || workflow_pane || ranks.contains_key(&pane.pane_id);
        if !visible || member.token(VIEW_TOKEN) == Some("progress") {
            continue;
        }
        // A tab name identifies an unnamed standalone shell, not an individual split.
        if workflow_pane
            && member.agent.is_none()
            && pane.label.is_none()
            && !snapshot
                .panes
                .iter()
                .any(|other| other.tab_id == pane.tab_id && other.pane_id != pane.pane_id)
        {
            member.tab_label = snapshot
                .tabs
                .iter()
                .find(|tab| tab.tab_id == pane.tab_id)
                .map(|tab| tab.label.as_str());
        }
        let group = by_workspace
            .entry(&pane.workspace_id)
            .or_default()
            .entry(label)
            .or_default();
        group.has_entry |= entry;
        if let Some(order) = member
            .token(GROUP_ORDER_TOKEN)
            .and_then(|s| s.parse::<u64>().ok())
        {
            group.order = Some(group.order.map_or(order, |current| current.min(order)));
        }
        group.members.push(member);
    }

    // In a single-workspace workflow, the progress shortcut already identifies the view.
    // Keep workspace rows for ordinary terminals and whenever there is a choice of workspaces.
    let show_workspace = snapshot.workspaces.len() != 1 || workflow_workspace.is_none();
    let mut rows = Vec::new();
    for entry in workspace_entries(snapshot, collapsed_groups) {
        let Some(workspace) = snapshot.workspaces.get(entry.index) else {
            continue;
        };
        let depth = if show_workspace {
            let depth = u16::from(entry.indented) + 1;
            rows.push(NavigationRow::Workspace { entry, workspace });
            depth
        } else {
            0
        };
        let Some(groups) = by_workspace.remove(workspace.workspace_id.as_str()) else {
            continue;
        };
        let mut groups = groups.into_iter().collect::<Vec<_>>();
        groups.sort_by_key(|(label, g)| (!g.has_entry, g.order.unwrap_or(u64::MAX), *label));
        for (label, mut group) in groups {
            if let Some(label) = label {
                rows.push(NavigationRow::Group {
                    label,
                    depth,
                    inner_rail: false,
                });
                if config.fore_rsi {
                    group.members = consolidate_fore_rsi_seat_members(group.members, snapshot);
                }
            }
            group.members.sort_by_key(|m| {
                let member_key = workflow_member_sort_key(m.token(MEMBER_TOKEN));
                (
                    !entries.contains(m.pane.terminal_id.as_str()),
                    member_key.0,
                    member_key.1,
                    member_key.2,
                    member_key.3,
                    ranks.get(&m.pane.pane_id).copied().unwrap_or(usize::MAX),
                )
            });
            rows.extend(
                group
                    .members
                    .into_iter()
                    .map(|member| NavigationRow::Member {
                        member,
                        depth: depth + u16::from(label.is_some()),
                        inner_rail: false,
                    }),
            );
        }
    }

    if workflow_sidebar {
        let mut catalog = parse_inner_catalog(snapshot);
        let has_complete_catalog = progress_pane(snapshot)
            .and_then(|pane| token(&pane.tokens, INNER_CATALOG_TOKEN))
            .is_some_and(|raw| raw.chars().count() != LEGACY_TRUNCATED_TOKEN_VALUE_LEN);
        if !has_complete_catalog {
            let root_completed = matches!(
                workflow_status_token(snapshot),
                Some("completed" | "stopped_condition")
            );
            for extra in extra_inner_names {
                if !catalog.iter().any(|entry| entry.name == extra) {
                    catalog.push(InnerCatalogEntry {
                        name: extra,
                        node_badge: "",
                        live: false,
                        completed: root_completed,
                    });
                }
            }
        }
        if !catalog.is_empty() {
            let viewed_inner = effective_viewed_inner_session(snapshot);
            let progress_focused = progress_pane(snapshot).is_some_and(|p| p.focused);
            rows.push(NavigationRow::Group {
                label: INNER_SESSIONS_GROUP_KEY,
                depth: 0,
                inner_rail: false,
            });
            for entry in catalog {
                let default_open = entry.live || viewed_inner.as_deref() == Some(entry.name);
                let expanded =
                    is_inner_session_expanded(collapsed_groups, entry.name, default_open);
                let progress_on_this =
                    progress_focused && viewed_inner.as_deref() == Some(entry.name);
                let member_focused = snapshot.panes.iter().any(|p| {
                    p.focused && token(&p.tokens, INNER_SESSION_TOKEN) == Some(entry.name)
                });
                rows.push(NavigationRow::InnerSession {
                    name: entry.name,
                    node_badge: entry.node_badge,
                    live: entry.live,
                    expanded,
                    default_open,
                    active: progress_on_this || member_focused,
                });
                if expanded {
                    rows.push(NavigationRow::InnerProgress {
                        session_name: entry.name,
                        default_open,
                        focused: progress_on_this,
                    });
                    if let Some(groups) = by_inner.remove(entry.name) {
                        let mut groups = groups.into_iter().collect::<Vec<_>>();
                        groups.sort_by_key(|(label, g)| {
                            (!g.has_entry, g.order.unwrap_or(u64::MAX), *label)
                        });
                        for (label, mut group) in groups {
                            if let Some(label) = label {
                                rows.push(NavigationRow::Group {
                                    label,
                                    depth: 1,
                                    inner_rail: true,
                                });
                                if config.fore_rsi {
                                    group.members =
                                        consolidate_fore_rsi_seat_members(group.members, snapshot);
                                }
                            }
                            group.members.sort_by_key(|m| {
                                let member_key = workflow_member_sort_key(m.token(MEMBER_TOKEN));
                                (
                                    member_key.0,
                                    member_key.1,
                                    member_key.2,
                                    member_key.3,
                                    ranks.get(&m.pane.pane_id).copied().unwrap_or(usize::MAX),
                                )
                            });
                            rows.extend(group.members.into_iter().map(|member| {
                                NavigationRow::Member {
                                    member,
                                    depth: 1 + u16::from(label.is_some()),
                                    inner_rail: true,
                                }
                            }));
                        }
                    }
                }
            }
        }
    }
    rows
}

fn endpoint_navigation_rows<'a>(
    endpoints: &'a [ClientShellEndpoint],
    collapsed_endpoints: &HashSet<ClientEndpointId>,
    collapsed_groups: &HashSet<String>,
    remote_collapsed_groups: &HashMap<ClientEndpointId, HashSet<String>>,
    config: &ClientShellConfig,
) -> Vec<EndpointNavigationRow<'a>> {
    let empty_collapsed_groups = HashSet::new();
    let mut rows = Vec::new();
    for endpoint in endpoints {
        rows.push(EndpointNavigationRow::Endpoint { endpoint });
        if collapsed_endpoints.contains(&endpoint.endpoint_id) {
            continue;
        }
        let Some(snapshot) = endpoint.snapshot.as_deref() else {
            continue;
        };
        let endpoint_groups = if endpoint.endpoint_id.is_local() {
            collapsed_groups
        } else {
            remote_collapsed_groups
                .get(&endpoint.endpoint_id)
                .unwrap_or(&empty_collapsed_groups)
        };
        rows.extend(
            navigation_rows(snapshot, config, endpoint_groups, false)
                .into_iter()
                .map(|row| EndpointNavigationRow::Content { endpoint, row }),
        );
    }
    rows
}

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
            if *inner_rail {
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
                let x = rect.x.saturating_add(3);
                put_text(
                    buffer,
                    x,
                    rect.y,
                    rect.width.saturating_sub(x.saturating_sub(rect.x)),
                    &display_label,
                    Style::default().fg(palette.overlay1),
                );
            } else {
                let x = rect.x.saturating_add(depth.saturating_mul(2));
                put_text(
                    buffer,
                    x,
                    rect.y,
                    rect.width.saturating_sub(x.saturating_sub(rect.x)),
                    &display_label,
                    Style::default()
                        .fg(palette.overlay1)
                        .add_modifier(Modifier::BOLD),
                );
            }
        }
        NavigationRow::Member {
            member,
            depth,
            inner_rail,
        } => {
            let is_zh = context.config.fore_rsi && ui_language_is_chinese();
            let pane = member.pane;
            if *inner_rail {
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
            let x = rect.x.saturating_add(member_indent(*depth, *inner_rail));
            let content = Rect::new(
                x,
                rect.y,
                rect.width.saturating_sub(x.saturating_sub(rect.x)),
                rect.height,
            );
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
            let name_x = content.x.saturating_add(status_icon_width + 1);
            let step_badge = member_tool_calls(*member).map(|steps| steps.to_string());
            let full_label_and_steps_w = display_width(label).saturating_add(
                step_badge
                    .as_deref()
                    .map_or(0, |b| 1u16.saturating_add(display_width(b))),
            );
            let free_after_full_name = rect.right().saturating_sub(
                name_x
                    .saturating_add(full_label_and_steps_w)
                    .saturating_add(MEMBER_STATE_GAP),
            );
            // The state word sits in the sidebar-wide column so every row shares one left edge;
            // explicit wait targets (`等 #12 评测`) right-expand into spare slack without truncating names.
            let state_text = agent_state
                .filter(|_| context.state_column.width > 0)
                .map(|state| {
                    context.state_column.resolve_row_state(
                        *member,
                        state,
                        free_after_full_name,
                        is_zh,
                    )
                });
            let eff_state_col_w = state_text
                .as_deref()
                .map_or(context.state_column.width, |txt| {
                    display_width(txt).max(context.state_column.width)
                });
            let state_x = rect.right().saturating_sub(eff_state_col_w);
            let min_name_w = u16::try_from(min_member_label_budget(label))
                .unwrap_or(4)
                .min(rect.right().saturating_sub(name_x));
            let show_state = state_text.is_some()
                && state_x
                    >= name_x
                        .saturating_add(min_name_w)
                        .saturating_add(MEMBER_STATE_GAP);
            let name_limit = if show_state {
                state_x.saturating_sub(MEMBER_STATE_GAP)
            } else {
                rect.right()
            };
            let name_width = name_limit.saturating_sub(name_x);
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
                content.x,
                content.y,
                status_icon_width,
                status_icon,
                icon_style,
            );
            let step_style = if agent_state == Some("retired") {
                Style::default()
                    .fg(palette.overlay0)
                    .add_modifier(Modifier::DIM)
            } else {
                Style::default()
                    .fg(palette.overlay1)
                    .add_modifier(Modifier::DIM)
            };
            let (trunc_name, shown_badge) =
                fit_member_label_and_steps(label, step_badge.as_deref(), usize::from(name_width));
            let drawn_name_w = display_width(&trunc_name).min(name_width);
            put_text(
                buffer,
                name_x,
                content.y,
                drawn_name_w,
                &trunc_name,
                name_style,
            );
            if let Some(badge) = shown_badge {
                let badge_x = name_x.saturating_add(drawn_name_w).saturating_add(1);
                put_text(
                    buffer,
                    badge_x,
                    content.y,
                    name_limit.saturating_sub(badge_x),
                    badge,
                    step_style,
                );
            }
            if let Some(ref state_text) = state_text.filter(|_| show_state) {
                put_text(
                    buffer,
                    state_x,
                    content.y,
                    rect.right().saturating_sub(state_x),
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
            if *focused && rect.width > 2 {
                buffer.set_style(
                    Rect::new(rect.x + 2, rect.y, rect.width - 2, rect.height),
                    Style::default().bg(palette.active_row_bg),
                );
            }
            let x = rect.x.saturating_add(2);
            let marker = if *focused { " ◉ " } else { " ◈ " };
            let marker_style = if *focused {
                Style::default()
                    .fg(palette.accent)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(palette.accent)
            };
            let marker_end = put_segment(buffer, x, rect.y, rect.right(), marker, marker_style);
            let text_style = if *focused {
                Style::default()
                    .fg(palette.text)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(palette.accent)
            };
            if rect.right() > marker_end {
                put_text(
                    buffer,
                    marker_end,
                    rect.y,
                    rect.right().saturating_sub(marker_end),
                    label,
                    text_style,
                );
            }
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

fn snapshot_for(endpoint: &ClientShellEndpoint) -> &ClientShellSnapshot {
    endpoint
        .snapshot
        .as_deref()
        .expect("endpoint navigation content requires a snapshot")
}

/// Cells between the row's left edge and a member's status icon at `depth`.
fn member_indent(depth: u16, inner_rail: bool) -> u16 {
    if inner_rail {
        4
    } else if depth <= 1 {
        depth.saturating_mul(2)
    } else {
        3 + depth.saturating_sub(2).saturating_mul(2)
    }
}

/// Name shown for a member row: canonical logical seat override, workflow member, detected agent, pane label, or tab name.
fn member_label<'a>(member: Member<'a>, is_zh: bool) -> &'a str {
    member
        .seat_label_override
        .or_else(|| member.token(MEMBER_TOKEN))
        .or_else(|| {
            member.agent.and_then(|agent| {
                agent
                    .display_agent
                    .as_deref()
                    .or(agent.name.as_deref())
                    .or(agent.agent.as_deref())
                    .or(agent.title.as_deref())
            })
        })
        .or(member.pane.label.as_deref())
        .or(member.tab_label)
        .unwrap_or(if is_zh {
            TERMINAL_LABEL_ZH
        } else {
            TERMINAL_LABEL
        })
}

/// State word key for a member row, reconciling the member's own state with the session status.
///
/// A stopped or completed session pauses or retires members still advertising live states, while
/// the global Coordinator entry stays `ready` whenever its terminal can still be attached.
fn member_agent_state<'a>(
    member: Member<'a>,
    snapshot: &'a ClientShellSnapshot,
) -> Option<&'a str> {
    let raw_agent_state = member.token(AGENT_STATE_METADATA_KEY);
    if let Some(inner_name) = member.token(INNER_SESSION_TOKEN) {
        if let Some(entry) = parse_inner_catalog(snapshot)
            .into_iter()
            .find(|entry| entry.name == inner_name)
        {
            if entry.completed
                && (member.agent.is_none() || member.pane.terminal_id.is_empty())
                && matches!(
                    raw_agent_state,
                    Some(
                        "running"
                            | "queued"
                            | "ready"
                            | "waiting"
                            | "sleeping"
                            | "pausing"
                            | "paused"
                            | "quota_exhausted"
                            | "auth_required"
                    )
                )
            {
                return Some("retired");
            }
            if !entry.live
                && matches!(
                    raw_agent_state,
                    Some("running" | "queued" | "ready" | "waiting" | "sleeping" | "pausing")
                )
            {
                return Some("paused");
            }
        }
        return raw_agent_state;
    }
    let session_wf_status = workflow_status_token(snapshot);
    let is_global_entry = member.token(GROUP_TOKEN) == Some("global");
    let is_completed_wf = matches!(session_wf_status, Some("completed" | "stopped_condition"));
    let is_paused_wf = controls::is_paused_or_stopped_workflow_status(session_wf_status);
    let has_live_agent = member.agent.is_some() && !member.pane.terminal_id.is_empty();
    match raw_agent_state {
        Some(
            "running" | "queued" | "ready" | "waiting" | "sleeping" | "pausing" | "paused"
            | "quota_exhausted" | "auth_required",
        ) if !is_global_entry && is_completed_wf => Some("retired"),
        Some("running" | "queued" | "ready" | "waiting" | "sleeping" | "pausing")
            if !is_global_entry && is_paused_wf =>
        {
            Some("paused")
        }
        Some(
            "running" | "queued" | "ready" | "waiting" | "sleeping" | "pausing" | "paused"
            | "retired" | "failed" | "quota_exhausted" | "auth_required",
        ) if is_global_entry && (is_paused_wf || is_completed_wf) => {
            if has_live_agent {
                Some("ready")
            } else if matches!(raw_agent_state, Some("failed")) {
                Some("failed")
            } else if is_completed_wf || matches!(raw_agent_state, Some("retired")) {
                Some("retired")
            } else if matches!(raw_agent_state, Some("quota_exhausted" | "auth_required")) {
                raw_agent_state
            } else {
                Some("paused")
            }
        }
        state => state,
    }
}

fn raw_member_tool_calls(member: Member<'_>) -> Option<u64> {
    member
        .token(AGENT_TOOL_CALLS_METADATA_KEY)?
        .trim()
        .parse::<u64>()
        .ok()
}

fn raw_member_seat_tool_calls(member: Member<'_>) -> Option<u64> {
    member
        .token(AGENT_SEAT_TOOL_CALLS_METADATA_KEY)?
        .trim()
        .parse::<u64>()
        .ok()
}

fn member_tool_calls(member: Member<'_>) -> Option<u64> {
    member
        .accumulated_steps
        .or_else(|| raw_member_seat_tool_calls(member))
        .or_else(|| raw_member_tool_calls(member))
}

fn canonical_logical_seat_slice(raw_name: &str) -> Option<((&str, u64), &str, u64)> {
    let (prefix, seat_num, generation) = parse_workflow_member_name(raw_name);
    if seat_num == 0 || prefix.is_empty() {
        return None;
    }
    if generation > 1 {
        if let Some((canonical, _)) = raw_name.rsplit_once('-') {
            return Some(((prefix, seat_num), canonical, generation));
        }
    }
    Some(((prefix, seat_num), raw_name, generation))
}

type SeatKey<'a> = (&'a str, u64);
type SeatShiftPriority = (u8, u8, u64, u8);
type SeatMemberCandidate<'a> = (Member<'a>, &'a str, &'a str, u64);
type BestSeatMember<'a> = (Member<'a>, &'a str, SeatShiftPriority);

fn seat_shift_priority(
    member: Member<'_>,
    generation: u64,
    snapshot: &ClientShellSnapshot,
) -> SeatShiftPriority {
    let focused_rank = u8::from(member.pane.focused);
    let state_rank = match member_agent_state(member, snapshot) {
        Some("running" | "queued") => 5,
        Some("waiting" | "sleeping" | "ready") => 4,
        Some("quota_exhausted" | "auth_required" | "failed") => 3,
        Some("paused" | "pausing") => 2,
        Some("retired") => 1,
        _ => 0,
    };
    let live_term = u8::from(!member.pane.terminal_id.is_empty());
    (focused_rank, state_rank, generation, live_term)
}

/// Fold multi-generation shift panes (`watchdog-1..watchdog-1-22`) into one canonical logical seat row
/// displaying accumulated tool-call steps across rotations.
fn consolidate_fore_rsi_seat_members<'a>(
    members: Vec<Member<'a>>,
    snapshot: &'a ClientShellSnapshot,
) -> Vec<Member<'a>> {
    let mut passthrough: Vec<Member<'a>> = Vec::new();
    let mut seat_order: Vec<SeatKey<'a>> = Vec::new();
    let mut by_seat: HashMap<SeatKey<'a>, Vec<SeatMemberCandidate<'a>>> = HashMap::new();
    for member in members {
        let Some(raw_name) = member.token(MEMBER_TOKEN) else {
            passthrough.push(member);
            continue;
        };
        let Some((seat_key, canonical_label, generation)) = canonical_logical_seat_slice(raw_name)
        else {
            passthrough.push(member);
            continue;
        };
        by_seat
            .entry(seat_key)
            .or_insert_with(|| {
                seat_order.push(seat_key);
                Vec::new()
            })
            .push((member, raw_name, canonical_label, generation));
    }
    for seat_key in seat_order {
        let Some(group) = by_seat.remove(&seat_key) else {
            continue;
        };
        let mut per_shift_steps: HashMap<&'a str, u64> = HashMap::new();
        let mut max_seat_token_steps: u64 = 0;
        let mut saw_step_token = false;
        let mut best: Option<BestSeatMember<'a>> = None;
        for (m, raw_name, canonical_label, generation) in group {
            if let Some(steps) = raw_member_tool_calls(m) {
                saw_step_token = true;
                let slot = per_shift_steps.entry(raw_name).or_insert(0);
                *slot = (*slot).max(steps);
            }
            if let Some(seat_steps) = raw_member_seat_tool_calls(m) {
                saw_step_token = true;
                max_seat_token_steps = max_seat_token_steps.max(seat_steps);
            }
            let prio = seat_shift_priority(m, generation, snapshot);
            if best.as_ref().is_none_or(|(_, _, cur_p)| prio > *cur_p) {
                best = Some((m, canonical_label, prio));
            }
        }
        if let Some((mut incumbent, canonical_label, _)) = best {
            let summed_steps: u64 = per_shift_steps.values().copied().sum();
            let total_steps = summed_steps.max(max_seat_token_steps);
            incumbent.seat_label_override = Some(canonical_label);
            incumbent.accumulated_steps = saw_step_token.then_some(total_steps);
            passthrough.push(incumbent);
        }
    }
    passthrough
}

fn min_member_label_budget(label: &str) -> usize {
    let (head, _, _) = parse_workflow_member_name(label);
    if head.len() < label.len() {
        let tail = &label[head.len()..];
        let first_head_w = head
            .chars()
            .next()
            .and_then(unicode_width::UnicodeWidthChar::width)
            .unwrap_or(1)
            .max(1);
        return usize::from(display_width(tail))
            .saturating_add(first_head_w)
            .saturating_add(1);
    }
    4
}

fn fit_member_label_and_steps<'a>(
    label: &str,
    step_badge: Option<&'a str>,
    avail: usize,
) -> (String, Option<&'a str>) {
    if let Some(badge) = step_badge {
        let badge_and_space = usize::from(display_width(badge)).saturating_add(1);
        if avail >= badge_and_space.saturating_add(min_member_label_budget(label)) {
            return (
                truncate_member_label_preserving_seat(label, avail - badge_and_space),
                Some(badge),
            );
        }
    }
    (truncate_member_label_preserving_seat(label, avail), None)
}

/// Shorten a numbered seat label (`experimenter-1-10` -> `ex…-1-10`) without clipping its seat suffix.
fn truncate_member_label_preserving_seat(label: &str, max_width: usize) -> String {
    if usize::from(display_width(label)) <= max_width {
        return label.to_owned();
    }
    let (head, _, _) = parse_workflow_member_name(label);
    if head.len() < label.len() {
        let tail = &label[head.len()..];
        let tail_w = usize::from(display_width(tail));
        if max_width >= tail_w.saturating_add(2) {
            let head_with_ellipsis = crate::ui::truncate_end(head, max_width - tail_w);
            if !head_with_ellipsis.is_empty() && head_with_ellipsis != "…" {
                return format!("{head_with_ellipsis}{tail}");
            }
        }
    }
    crate::ui::truncate_end(label, max_width)
}

fn parse_workflow_member_name(name: &str) -> (&str, u64, u64) {
    if let Some((rest, last_tail)) = name.rsplit_once('-') {
        if !rest.is_empty() {
            if let Ok(last_num) = last_tail.parse::<u64>() {
                if let Some((head, mid_tail)) = rest.rsplit_once('-') {
                    if !head.is_empty() {
                        if let Ok(seat_num) = mid_tail.parse::<u64>() {
                            return (head, seat_num, last_num);
                        }
                    }
                }
                return (rest, last_num, 1);
            }
        }
    }
    (name, 0, 1)
}

fn workflow_member_sort_key(member_name: Option<&str>) -> (u8, u64, u64, &str) {
    let Some(name) = member_name else {
        return (6, u64::MAX, u64::MAX, "");
    };
    let (prefix, seat, generation) = parse_workflow_member_name(name);
    let role_rank = match prefix {
        "coordinator" => 0,
        "supervisor" | "maintainer" | "watchdog" | "auditor" => 1,
        "explorer" | "knowledge" => 2,
        "checker" => 3,
        "experimenter" => 4,
        _ => 5,
    };
    (role_rank, seat, generation, name)
}

fn localized_group_label(label: &str, is_zh: bool) -> Cow<'_, str> {
    if label == INNER_SESSIONS_GROUP_KEY {
        return Cow::Borrowed(if is_zh { "子会话" } else { "Inner sessions" });
    }
    if !is_zh {
        return Cow::Borrowed(label);
    }
    match label {
        "global" => Cow::Borrowed("全局"),
        "watchdogs" => Cow::Borrowed("巡检池"),
        "auditors" => Cow::Borrowed("稽核池"),
        "supervisors" => Cow::Borrowed("监督池"),
        "maintainers" => Cow::Borrowed("维护池"),
        "explorers" => Cow::Borrowed("探索池"),
        "knowledge" => Cow::Borrowed("知识池"),
        "verifiers" => Cow::Borrowed("核验池"),
        "designers" => Cow::Borrowed("设计池"),
        "checkers" => Cow::Borrowed("审查池"),
        "experimenters" => Cow::Borrowed("实验池"),
        _ => Cow::Borrowed(label),
    }
}

#[derive(Clone, Copy)]
enum WaitLabelTier {
    Full,
    Compact,
    Tight,
}

fn member_state_display<'a>(
    member: Member<'a>,
    state: &'a str,
    compact: bool,
    is_zh: bool,
) -> Cow<'a, str> {
    if matches!(state, "waiting" | "queued" | "sleeping") {
        if let Some(target) = member
            .token(AGENT_WAIT_TARGET_METADATA_KEY)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let tier = if compact {
                WaitLabelTier::Compact
            } else {
                WaitLabelTier::Full
            };
            if let Some(formatted) = format_wait_target_tier(target, tier, is_zh) {
                return formatted;
            }
        }
    }
    Cow::Borrowed(if compact {
        compact_agent_state(state, is_zh)
    } else {
        localized_agent_state(state, is_zh)
    })
}

fn format_wait_target_tier<'a>(
    target: &'a str,
    tier: WaitLabelTier,
    is_zh: bool,
) -> Option<Cow<'a, str>> {
    if let Some(item_tag) = target.strip_prefix("eval:") {
        let item = item_tag.trim();
        if !item.is_empty() {
            return Some(Cow::Owned(match (is_zh, tier) {
                (true, WaitLabelTier::Full) => format!("等 {item} 评测"),
                (true, WaitLabelTier::Compact) => format!("等{item}评测"),
                (true, WaitLabelTier::Tight) => format!("等{item}测"),
                (false, WaitLabelTier::Full) => format!("await {item} eval"),
                (false, WaitLabelTier::Compact) => format!("{item} eval"),
                (false, WaitLabelTier::Tight) => format!("{item}ev"),
            }));
        }
    }
    if let Some(item_tag) = target.strip_prefix("review:") {
        let item = item_tag.trim();
        if !item.is_empty() {
            return Some(Cow::Owned(match (is_zh, tier) {
                (true, WaitLabelTier::Full) => format!("等 {item} 盲审"),
                (true, WaitLabelTier::Compact) => format!("等{item}盲审"),
                (true, WaitLabelTier::Tight) => format!("等{item}审"),
                (false, WaitLabelTier::Full) => format!("await {item} review"),
                (false, WaitLabelTier::Compact) => format!("{item} rev"),
                (false, WaitLabelTier::Tight) => format!("{item}rv"),
            }));
        }
    }
    if let Some(item_tag) = target.strip_prefix("closeout:") {
        let item = item_tag.trim();
        if !item.is_empty() {
            return Some(Cow::Owned(match (is_zh, tier) {
                (true, WaitLabelTier::Full) => format!("等 {item} 结项"),
                (true, WaitLabelTier::Compact) => format!("等{item}结项"),
                (true, WaitLabelTier::Tight) => format!("等{item}结"),
                (false, WaitLabelTier::Full) => format!("await {item} close"),
                (false, WaitLabelTier::Compact) => format!("{item} close"),
                (false, WaitLabelTier::Tight) => format!("{item}cl"),
            }));
        }
    }
    let compact = !matches!(tier, WaitLabelTier::Full);
    match target {
        "eval" => Some(Cow::Borrowed(if is_zh {
            "等评测"
        } else if compact {
            "eval"
        } else {
            "await eval"
        })),
        "review" => Some(Cow::Borrowed(if is_zh {
            "等盲审"
        } else if compact {
            "review"
        } else {
            "await review"
        })),
        "closeout" => Some(Cow::Borrowed(if is_zh {
            "等结项"
        } else if compact {
            "closeout"
        } else {
            "await closeout"
        })),
        "inner" => Some(Cow::Borrowed(if is_zh {
            "盯内层"
        } else if compact {
            "inner"
        } else {
            "watch inner"
        })),
        "curation" => Some(Cow::Borrowed(if is_zh {
            if compact {
                "等整理"
            } else {
                "等知识整理"
            }
        } else if compact {
            "curate"
        } else {
            "await curation"
        })),
        "slot" => Some(Cow::Borrowed(if is_zh {
            "等槽位"
        } else if compact {
            "slot"
        } else {
            "await slot"
        })),
        _ => None,
    }
}

fn compact_agent_state(state: &str, is_zh: bool) -> &str {
    if !is_zh {
        return match state {
            "auth_required" => "sign in",
            "quota_exhausted" => "quota out",
            _ => state,
        };
    }
    match state {
        "ready" => "就绪",
        "queued" => "排队",
        "running" => "运行",
        "auth_required" => "需登录",
        "quota_exhausted" => "缺额度",
        "waiting" => "等待",
        "sleeping" => "休眠",
        "pausing" | "paused" => "暂停",
        "retired" => "换班",
        "completed" => "完成",
        "failed" => "失败",
        _ => state,
    }
}

fn localized_agent_state(state: &str, is_zh: bool) -> &str {
    if !is_zh {
        return match state {
            "auth_required" => "sign in required",
            "quota_exhausted" => "quota exhausted",
            _ => state,
        };
    }
    match state {
        "ready" => "就绪",
        "queued" => "排队中",
        "running" => "运行中",
        "auth_required" => "需登录",
        "quota_exhausted" => "额度耗尽",
        "waiting" => "等待中",
        "sleeping" => "休眠",
        "pausing" => "暂停中",
        "paused" => "已暂停",
        "retired" => "已换班",
        "completed" => "已完成",
        "failed" => "失败",
        _ => state,
    }
}

/// Single-owner icon and foreground styles for a ForeRSI member row across desktop and `<80`-col mobile.
fn member_row_visuals(
    member: Member<'_>,
    agent_state: Option<&str>,
    palette: &Palette,
    indicators: crate::config::StatusIndicatorStyle,
    row_bg: Option<ratatui::style::Color>,
) -> (&'static str, Style, Style, Style) {
    use crate::api::types::AgentStatus;

    let with_bg = |style: Style| match row_bg {
        Some(bg) => style.bg(bg),
        None => style,
    };
    let paused_style = with_bg(Style::default().fg(palette.paused_slate()));
    let retired_style = with_bg(
        Style::default()
            .fg(palette.overlay0)
            .add_modifier(Modifier::DIM),
    );
    let uniform = |status, color| {
        let st = with_bg(Style::default().fg(color));
        (status_icon(status, indicators), st, st, st)
    };
    match agent_state {
        Some("paused") => (
            "‖",
            paused_style,
            with_bg(Style::default().fg(palette.subtext0)),
            paused_style,
        ),
        Some("retired") => (
            status_icon(AgentStatus::Unknown, indicators),
            retired_style,
            retired_style,
            retired_style,
        ),
        Some("completed") => uniform(AgentStatus::Done, palette.green),
        Some("waiting") => uniform(AgentStatus::Idle, palette.teal),
        Some("sleeping") => uniform(AgentStatus::Unknown, palette.mauve),
        Some("quota_exhausted") => uniform(AgentStatus::Blocked, palette.peach),
        Some("auth_required") => uniform(AgentStatus::Blocked, palette.yellow),
        Some("failed") => uniform(AgentStatus::Blocked, palette.red),
        _ => {
            let status = member
                .agent
                .map_or(AgentStatus::Unknown, |a| a.agent_status);
            let st = with_bg(Style::default().fg(match agent_state {
                Some("ready") => palette.blue,
                Some("running") => palette.green,
                Some("queued" | "pausing") => palette.yellow,
                _ => palette.subtext0,
            }));
            (
                status_icon(status, indicators),
                with_bg(Style::default().fg(status_color(status, palette))),
                st,
                st,
            )
        }
    }
}

pub(in crate::client::shell) struct ForeRsiMobileRow {
    pub(in crate::client::shell) lines: Vec<ratatui::text::Line<'static>>,
    pub(in crate::client::shell) background: ratatui::style::Color,
    pub(in crate::client::shell) target: Option<ClientMobileTarget>,
}

/// Semantic badge color for the `<80`-col mobile `switch` button when a ForeRSI alert or member block is active.
pub(in crate::client::shell) fn fore_rsi_mobile_attention_color(
    snapshot: &ClientShellSnapshot,
    palette: &Palette,
) -> Option<ratatui::style::Color> {
    progress_pane(snapshot)?;
    let wf_status = workflow_status_token(snapshot);
    if matches!(wf_status, Some("paused_fault" | "failed" | "interrupted"))
        || snapshot
            .panes
            .iter()
            .any(|p| token(&p.tokens, AGENT_STATE_METADATA_KEY) == Some("failed"))
    {
        return Some(palette.red);
    }
    if matches!(wf_status, Some("paused_quota"))
        || snapshot
            .panes
            .iter()
            .any(|p| token(&p.tokens, AGENT_STATE_METADATA_KEY) == Some("quota_exhausted"))
    {
        return Some(palette.peach);
    }
    if matches!(
        wf_status,
        Some("paused_auth" | "stopped_budget" | "stopped_deadline")
    ) || snapshot
        .panes
        .iter()
        .any(|p| token(&p.tokens, AGENT_STATE_METADATA_KEY) == Some("auth_required"))
    {
        return Some(palette.yellow);
    }
    None
}

/// Render ForeRSI workflow status and seat-state tallies in the 2nd row of the `<80`-col mobile header.
pub(in crate::client::shell) fn render_fore_rsi_mobile_summary(
    buffer: &mut Buffer,
    area: Rect,
    snapshot: &ClientShellSnapshot,
    config: &ClientShellConfig,
) -> bool {
    if !config.fore_rsi || area.is_empty() || progress_pane(snapshot).is_none() {
        return false;
    }
    let is_zh = ui_language_is_chinese();
    let palette = &config.palette;
    let rows = navigation_rows(snapshot, config, &HashSet::new(), true);
    let (mut failed, mut auth, mut quota, mut running, mut waiting, mut paused, mut retired) =
        (0usize, 0, 0, 0, 0, 0, 0);
    for row in &rows {
        if let NavigationRow::Member {
            member,
            inner_rail: false,
            ..
        } = row
        {
            match member_agent_state(*member, snapshot) {
                Some("failed") => failed += 1,
                Some("auth_required") => auth += 1,
                Some("quota_exhausted") => quota += 1,
                Some("running" | "queued") => running += 1,
                Some("waiting" | "sleeping" | "ready") => waiting += 1,
                Some("paused" | "pausing") => paused += 1,
                Some("retired") => retired += 1,
                _ => {}
            }
        }
    }
    let bg = palette.panel_bg;
    let st = |fg, m| Style::default().fg(fg).bg(bg).add_modifier(m);
    let mut segments: Vec<(String, Style)> = Vec::new();
    if let Some(status) = workflow_status_token(snapshot) {
        let (glyph, zh, en, color) = match status {
            "running" => ("●", "运行中", "running", palette.green),
            "pausing" | "paused" => ("‖", "已暂停", "paused", palette.paused_slate()),
            "paused_quota" => ("!", "额度用尽", "quota out", palette.peach),
            "paused_quota_ready" => ("●", "额度就绪", "quota ready", palette.green),
            "paused_auth" => ("!", "需登录", "sign in", palette.yellow),
            "paused_fault" | "failed" | "interrupted" => ("!", "异常暂停", "fault", palette.red),
            "stopped_budget" => ("■", "预算上限", "budget", palette.yellow),
            "stopped_deadline" => ("■", "时限已到", "time up", palette.yellow),
            "completed" | "stopped_condition" => ("✓", "已完成", "completed", palette.green),
            "stopped" => ("■", "已停止", "stopped", palette.red),
            _ => ("·", status, status, palette.subtext0),
        };
        let label = if is_zh { zh } else { en };
        segments.push((format!("{glyph} {label}"), st(color, Modifier::BOLD)));
    }
    for (count, zh, en, style) in [
        (failed, "失败", "failed", st(palette.red, Modifier::empty())),
        (
            auth,
            "需登录",
            "sign in",
            st(palette.yellow, Modifier::empty()),
        ),
        (
            quota,
            "缺额度",
            "quota",
            st(palette.peach, Modifier::empty()),
        ),
        (
            running,
            "运行",
            "running",
            st(palette.green, Modifier::empty()),
        ),
        (waiting, "待命", "idle", st(palette.teal, Modifier::empty())),
        (
            paused,
            "暂停",
            "paused",
            st(palette.paused_slate(), Modifier::empty()),
        ),
        (
            retired,
            "换班",
            "retired",
            st(palette.overlay0, Modifier::DIM),
        ),
    ] {
        if count > 0 {
            segments.push((format!("{count} {}", if is_zh { zh } else { en }), style));
        }
    }
    if segments.is_empty() {
        return false;
    }
    let mut x = area.x.saturating_add(1);
    let sep_style = st(palette.overlay0, Modifier::empty());
    for (idx, (text, style)) in segments.iter().enumerate() {
        let sep = if idx == 0 { "" } else { " · " };
        if area.right().saturating_sub(x) < display_width(sep).saturating_add(display_width(text)) {
            if area.right().saturating_sub(x) >= 2 {
                put_text(buffer, x, area.y, 2, " …", sep_style);
            }
            break;
        }
        if !sep.is_empty() {
            x = put_segment(buffer, x, area.y, area.right(), sep, sep_style);
        }
        x = put_segment(buffer, x, area.y, area.right(), text, *style);
    }
    true
}

/// Build `<80`-col mobile switcher rows with full ForeRSI `paused` vs `retired` vs `failed`/`quota` parity.
pub(in crate::client::shell) fn collect_fore_rsi_mobile_rows(
    snapshot: &ClientShellSnapshot,
    active_endpoint_id: &ClientEndpointId,
    collapsed_groups: &HashSet<String>,
    config: &ClientShellConfig,
    content_width: u16,
) -> Option<Vec<ForeRsiMobileRow>> {
    use ratatui::text::{Line, Span};

    if !config.fore_rsi {
        return None;
    }
    let progress = progress_pane(snapshot)?;
    let is_zh = ui_language_is_chinese();
    let palette = &config.palette;
    let viewed_inner = effective_viewed_inner_session(snapshot);
    let root_focused = progress.focused && viewed_inner.is_none();
    let root_dir = root_session_dir_for(snapshot).map(Cow::into_owned);
    let progress_label = if is_zh {
        WORK_PROGRESS_LABEL_ZH
    } else {
        WORK_PROGRESS_LABEL
    };
    let mk_span =
        |s: String, fg, bg, m| Span::styled(s, Style::default().fg(fg).bg(bg).add_modifier(m));
    let view_target = |inner: Option<String>, default_open: bool| {
        root_dir
            .as_ref()
            .map(|rdir| ClientMobileTarget::ForeRsiView {
                progress_pane_id: progress.pane_id.clone(),
                root_session_dir: rdir.clone(),
                inner_session: inner,
                default_open,
            })
    };

    let root_bg = if root_focused {
        palette.surface_dim
    } else {
        palette.panel_bg
    };
    let mut items = vec![ForeRsiMobileRow {
        lines: vec![Line::from(vec![
            mk_span(
                (if root_focused { "  ◉ " } else { "  ◈ " }).to_owned(),
                palette.accent,
                root_bg,
                Modifier::BOLD,
            ),
            mk_span(
                progress_label.to_owned(),
                if root_focused {
                    palette.text
                } else {
                    palette.accent
                },
                root_bg,
                Modifier::BOLD,
            ),
        ])],
        background: root_bg,
        target: view_target(None, false).or_else(|| {
            Some(ClientMobileTarget::Agent {
                endpoint_id: active_endpoint_id.clone(),
                pane_id: progress.pane_id.clone(),
            })
        }),
    }];

    for row in navigation_rows(snapshot, config, collapsed_groups, true) {
        match row {
            NavigationRow::Group {
                label, inner_rail, ..
            } => {
                let title = localized_group_label(label, is_zh);
                let prefix = if inner_rail { "  │ " } else { " " };
                let mods = if inner_rail {
                    Modifier::empty()
                } else {
                    Modifier::BOLD | Modifier::UNDERLINED
                };
                items.push(ForeRsiMobileRow {
                    lines: vec![Line::from(mk_span(
                        format!("{prefix}{title} "),
                        palette.overlay1,
                        palette.panel_bg,
                        mods,
                    ))],
                    background: palette.panel_bg,
                    target: None,
                });
            }
            NavigationRow::Member {
                member, inner_rail, ..
            } => {
                let bg = if member.pane.focused {
                    palette.surface_dim
                } else {
                    palette.panel_bg
                };
                let label = member_label(member, is_zh);
                let agent_state = member_agent_state(member, snapshot);
                let (icon, icon_style, name_style, state_style) = member_row_visuals(
                    member,
                    agent_state,
                    palette,
                    config.status_indicators,
                    Some(bg),
                );
                let state_word = agent_state.map_or(Cow::Borrowed(""), |st| {
                    member_state_display(member, st, false, is_zh)
                });
                let lead = if inner_rail { "  │ " } else { "  " };
                let lead_w = display_width(lead)
                    .saturating_add(display_width(icon))
                    .saturating_add(1);
                let state_w = display_width(&state_word);
                let avail_before_state = content_width
                    .saturating_sub(lead_w)
                    .saturating_sub(state_w.saturating_add(u16::from(state_w > 0) * 2))
                    .max(6);
                let step_badge = member_tool_calls(member).map(|steps| steps.to_string());
                let step_style = Style::default()
                    .fg(if agent_state == Some("retired") {
                        palette.overlay0
                    } else {
                        palette.overlay1
                    })
                    .bg(bg)
                    .add_modifier(Modifier::DIM);
                let (trunc_name, shown_badge) = fit_member_label_and_steps(
                    label,
                    step_badge.as_deref(),
                    usize::from(avail_before_state),
                );
                let badge_cells = shown_badge.map_or(0, |b| display_width(b).saturating_add(1));
                let pad_cells = content_width
                    .saturating_sub(
                        lead_w
                            .saturating_add(display_width(&trunc_name))
                            .saturating_add(badge_cells),
                    )
                    .saturating_sub(state_w)
                    .max(1);
                let mut spans = vec![
                    mk_span(lead.to_owned(), palette.overlay0, bg, Modifier::DIM),
                    Span::styled(icon, icon_style),
                    Span::styled(" ", Style::default().bg(bg)),
                    Span::styled(trunc_name, name_style),
                ];
                if let Some(badge) = shown_badge {
                    spans.push(Span::styled(format!(" {badge}"), step_style));
                }
                if !state_word.is_empty() {
                    spans.push(Span::styled(
                        " ".repeat(usize::from(pad_cells)),
                        Style::default().bg(bg),
                    ));
                    spans.push(Span::styled(state_word.into_owned(), state_style));
                }
                items.push(ForeRsiMobileRow {
                    lines: vec![Line::from(spans)],
                    background: bg,
                    target: Some(ClientMobileTarget::Agent {
                        endpoint_id: active_endpoint_id.clone(),
                        pane_id: member.pane.pane_id.clone(),
                    }),
                });
            }
            NavigationRow::InnerSession {
                name,
                node_badge,
                live,
                default_open,
                active,
                ..
            } => {
                let bg = if active {
                    palette.surface_dim
                } else {
                    palette.panel_bg
                };
                let mut spans = vec![
                    Span::styled("  ", Style::default().bg(bg)),
                    mk_span(
                        (if live { "● " } else { "○ " }).to_owned(),
                        if live {
                            palette.green
                        } else {
                            palette.overlay0
                        },
                        bg,
                        Modifier::empty(),
                    ),
                    mk_span(
                        name.to_owned(),
                        if active || live {
                            palette.text
                        } else {
                            palette.subtext0
                        },
                        bg,
                        if active || live {
                            Modifier::BOLD
                        } else {
                            Modifier::empty()
                        },
                    ),
                ];
                if !node_badge.is_empty() {
                    spans.push(mk_span(
                        format!("  {node_badge}"),
                        palette.accent,
                        bg,
                        Modifier::empty(),
                    ));
                }
                items.push(ForeRsiMobileRow {
                    lines: vec![Line::from(spans)],
                    background: bg,
                    target: view_target(Some(name.to_owned()), default_open),
                });
            }
            NavigationRow::InnerProgress {
                session_name,
                default_open,
                focused,
            } => {
                let bg = if focused {
                    palette.surface_dim
                } else {
                    palette.panel_bg
                };
                items.push(ForeRsiMobileRow {
                    lines: vec![Line::from(vec![
                        mk_span("  │ ".to_owned(), palette.overlay0, bg, Modifier::DIM),
                        mk_span(
                            (if focused { "◉ " } else { "◈ " }).to_owned(),
                            palette.accent,
                            bg,
                            Modifier::empty(),
                        ),
                        mk_span(
                            progress_label.to_owned(),
                            if focused {
                                palette.text
                            } else {
                                palette.accent
                            },
                            bg,
                            if focused {
                                Modifier::BOLD
                            } else {
                                Modifier::empty()
                            },
                        ),
                    ])],
                    background: bg,
                    target: view_target(Some(session_name.to_owned()), default_open),
                });
            }
            NavigationRow::Workspace { .. } => {}
        }
    }
    Some(items)
}
