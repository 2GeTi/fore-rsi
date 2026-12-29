// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the Herdr and ForeRSI projects

//! Desktop sidebar viewport, scroll clamping, row geometry, and shared member state-column layout.

use std::{borrow::Cow, collections::HashSet};

use super::super::sidebar::{displayed_workspace_status, workspace_rows};
use super::super::*;
use super::chrome::{prepare_sidebar_bottom_chrome, SidebarBottomChrome};
use super::controls::ui_language_is_chinese;
use super::tree::{
    compact_agent_state, format_wait_target_tier, localized_agent_state, member_agent_state,
    member_label, member_wait_target, min_member_label_budget, EndpointNavigationRow, Member,
    NavigationRow, WaitLabelTier,
};

/// Blank cells kept between the longest member name and the shared state column, which ends flush
/// against the sidebar divider or scrollbar.
const MEMBER_STATE_GAP: u16 = 1;

/// Sidebar-wide column that every member's state word (`运行中`, `paused`) starts at.
///
/// Appending the state right after each name made the words jump left and right with name
/// length. One shared column keeps them aligned; Chinese states use uniform 3-character (6-cell)
/// words across all widths, while English switches from full words to compact words (`quota out`)
/// when needed to leave more room for names.
#[derive(Clone, Copy, Default)]
pub(super) struct MemberStateColumn {
    width: u16,
    compact: bool,
}

pub(super) struct MemberRowSpec<'a> {
    pub(super) member: Member<'a>,
    pub(super) depth: u16,
    pub(super) inner_rail: bool,
    pub(super) label: &'a str,
    pub(super) agent_state: Option<&'a str>,
    pub(super) status_icon_width: u16,
    pub(super) is_zh: bool,
}

pub(super) struct MemberRowLayout<'a> {
    pub(super) icon_x: u16,
    pub(super) name_x: u16,
    pub(super) name_width: u16,
    pub(super) state_x: u16,
    pub(super) state_text: Option<Cow<'a, str>>,
}

impl MemberStateColumn {
    /// Measure every member row once so scrolling never shifts the column.
    pub(super) fn measure<'a>(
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
            let min_w = min_member_label_budget(label).min(label_w);
            if !*inner_rail {
                min_names.push((name_x, min_w));
            }
            names.push((name_x, label_w));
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

    /// Resolve horizontal coordinates and right-aligned state text for one member row.
    pub(super) fn layout_member_row<'a>(
        self,
        rect: Rect,
        spec: &MemberRowSpec<'a>,
    ) -> MemberRowLayout<'a> {
        let icon_x = rect
            .x
            .saturating_add(member_indent(spec.depth, spec.inner_rail));
        let name_x = icon_x.saturating_add(spec.status_icon_width + 1);
        let free_after_full_name = rect.right().saturating_sub(
            name_x
                .saturating_add(display_width(spec.label))
                .saturating_add(MEMBER_STATE_GAP),
        );
        // The state word sits in the sidebar-wide column so every row shares one left edge;
        // explicit wait targets (`等 #12 评测`) right-expand into spare slack without truncating names.
        let state_text = spec.agent_state.filter(|_| self.width > 0).map(|state| {
            self.resolve_row_state(spec.member, state, free_after_full_name, spec.is_zh)
        });
        let eff_state_col_w = state_text
            .as_deref()
            .map_or(self.width, |txt| display_width(txt).max(self.width));
        let state_x = rect.right().saturating_sub(eff_state_col_w);
        let min_name_w =
            min_member_label_budget(spec.label).min(rect.right().saturating_sub(name_x));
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
        MemberRowLayout {
            icon_x,
            name_x,
            name_width: name_limit.saturating_sub(name_x),
            state_x,
            state_text: state_text.filter(|_| show_state),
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
        if let Some(target) = member_wait_target(member, state) {
            for tier in [
                WaitLabelTier::Full,
                WaitLabelTier::Compact,
                WaitLabelTier::Tight,
            ] {
                if let Some(candidate) = format_wait_target_tier(target, tier, is_zh) {
                    if display_width(&candidate) <= max_non_truncating {
                        return candidate;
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

pub(super) struct SidebarRowGeometry {
    pub(super) heights: Vec<u16>,
    pub(super) gaps: Vec<u16>,
}

/// Shared viewport, bottom-chrome reservation, reveal scroll, and scrollbar geometry for both
/// single-endpoint and multi-endpoint desktop sidebars.
pub(super) struct SidebarListLayout<'a> {
    pub(super) bottom_chrome: SidebarBottomChrome<'a>,
    pub(super) body: Rect,
    heights: Vec<u16>,
    gaps: Vec<u16>,
    pub(super) metrics: crate::pane::ScrollMetrics,
    pub(super) show_scrollbar: bool,
    pub(super) content_width: u16,
}

impl<'a> SidebarListLayout<'a> {
    /// Compute visible `(row_index, row_rect)` pairs starting at `scroll` within `self.body`.
    pub(super) fn visible_rows(&self, scroll: usize) -> Vec<(usize, Rect)> {
        let mut visible = Vec::new();
        let mut y = self.body.y;
        for (index, &raw_height) in self.heights.iter().enumerate().skip(scroll) {
            let height = raw_height.min(self.body.height);
            if y >= self.body.bottom() || y.saturating_add(height) > self.body.bottom() {
                break;
            }
            visible.push((index, Rect::new(self.body.x, y, self.content_width, height)));
            y = y.saturating_add(height).saturating_add(self.gaps[index]);
        }
        visible
    }
    pub(super) fn prepare(
        area: Rect,
        active_snapshot: Option<&'a ClientShellSnapshot>,
        geometry: SidebarRowGeometry,
        config: &ClientShellConfig,
        state: &mut ShellRenderState<'_>,
        hits: &mut ShellHitMap,
        find_reveal_target: impl FnOnce(bool, bool) -> Option<usize>,
    ) -> Self {
        let bottom_chrome = prepare_sidebar_bottom_chrome(area, active_snapshot, config);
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

        let can_reveal = body.height > 1;
        let reveal_focused = can_reveal && std::mem::take(state.reveal_focused_workspace);
        let reveal_navigation = can_reveal && std::mem::take(state.reveal_navigation_workspace);
        if reveal_focused || reveal_navigation {
            if let Some(target) = find_reveal_target(reveal_focused, reveal_navigation) {
                *state.workspace_scroll = crate::client::shell::scroll::list_scroll_start_to_reveal(
                    &geometry.heights,
                    &geometry.gaps,
                    body.height,
                    *state.workspace_scroll,
                    target,
                );
            }
        }
        let metrics = crate::client::shell::scroll::list_scroll_metrics(
            &geometry.heights,
            &geometry.gaps,
            body.height,
            *state.workspace_scroll,
        );
        *state.workspace_scroll = metrics
            .max_offset_from_bottom
            .saturating_sub(metrics.offset_from_bottom);
        *state.agent_scroll = 0;
        hits.workspace_scroll_metrics = Some(metrics);
        hits.workspace_max_scroll = metrics.max_offset_from_bottom;
        let show_scrollbar = metrics.max_offset_from_bottom > 0 && body.width > 1;
        let content_width = body.width.saturating_sub(u16::from(show_scrollbar));

        Self {
            bottom_chrome,
            body,
            heights: geometry.heights,
            gaps: geometry.gaps,
            metrics,
            show_scrollbar,
            content_width,
        }
    }
}

/// Cells between the row's left edge and a member's status icon at `depth`.
pub(super) fn member_indent(depth: u16, inner_rail: bool) -> u16 {
    if inner_rail {
        4
    } else if depth <= 1 {
        depth.saturating_mul(2)
    } else {
        3 + depth.saturating_sub(2).saturating_mul(2)
    }
}

pub(super) fn navigation_row_geometry(
    rows: &[NavigationRow<'_>],
    snapshot: &ClientShellSnapshot,
    collapsed_groups: &HashSet<String>,
    config: &ClientShellConfig,
) -> SidebarRowGeometry {
    let heights = rows
        .iter()
        .map(|row| navigation_row_height(row, snapshot, collapsed_groups, &config.spaces))
        .collect();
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
        .collect();
    SidebarRowGeometry { heights, gaps }
}

pub(super) fn endpoint_row_geometry(
    rows: &[EndpointNavigationRow<'_>],
    state: &ShellRenderState<'_>,
    empty_collapsed_groups: &HashSet<String>,
    config: &ClientShellConfig,
) -> SidebarRowGeometry {
    let heights = rows
        .iter()
        .map(|row| match row {
            EndpointNavigationRow::Endpoint { .. } => 1,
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
                    .unwrap_or(empty_collapsed_groups);
                navigation_row_height(row, snapshot, collapsed_groups, &config.spaces)
            }
        })
        .collect();
    let gaps = rows
        .iter()
        .enumerate()
        .map(|(index, row)| match (row, rows.get(index + 1)) {
            (
                EndpointNavigationRow::Content {
                    endpoint,
                    row: NavigationRow::Workspace { .. },
                    ..
                },
                Some(EndpointNavigationRow::Content {
                    endpoint: next_endpoint,
                    row: NavigationRow::Workspace { entry, .. },
                    ..
                }),
            ) if endpoint.endpoint_id == next_endpoint.endpoint_id => {
                u16::from(!entry.indented) * config.spaces.row_gap
            }
            _ => 0,
        })
        .collect();
    SidebarRowGeometry { heights, gaps }
}

fn navigation_row_height(
    row: &NavigationRow<'_>,
    snapshot: &ClientShellSnapshot,
    collapsed_groups: &HashSet<String>,
    spaces: &SpacesSidebarConfig,
) -> u16 {
    match row {
        NavigationRow::Workspace { entry, workspace } => workspace_rows(
            workspace,
            displayed_workspace_status(snapshot, workspace, collapsed_groups),
            entry.indented,
            spaces,
        )
        .len()
        .max(1)
        .min(u16::MAX as usize) as u16,
        NavigationRow::Group { .. }
        | NavigationRow::Member { .. }
        | NavigationRow::InnerSession { .. }
        | NavigationRow::InnerProgress { .. } => 1,
    }
}
