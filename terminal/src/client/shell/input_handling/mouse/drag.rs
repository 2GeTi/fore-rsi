//! Chrome drag-and-drop state machine, sidebar sizing, split-handle resizing,
//! and tab/workspace drop-target geometry.

use std::collections::HashSet;

use super::{list_scrollbar_top_offset, pane_scrollbar_offset};
use crate::client::shell::render;
use crate::client::shell::{
    contains, pane_surface_topology_signature, ClientChromeDrag, ClientShellInput,
    ClientShellOverlay, ClientShellState, PaneSplitHit,
};
use crossterm::event::MouseEvent;

const CHROME_DRAG_SEND_INTERVAL: std::time::Duration = std::time::Duration::from_millis(12);

fn pane_split_ratio(hit: &PaneSplitHit, grab_offset: i32, point: (u16, u16)) -> f32 {
    let (pointer, origin, length) = match hit.direction {
        crate::protocol::PaneSurfaceSplitDirection::Horizontal => {
            (i32::from(point.0), i32::from(hit.area.x), hit.area.width)
        }
        crate::protocol::PaneSurfaceSplitDirection::Vertical => {
            (i32::from(point.1), i32::from(hit.area.y), hit.area.height)
        }
    };
    ((pointer + grab_offset - origin) as f32 / f32::from(length.max(1))).clamp(0.1, 0.9)
}

fn drag_threshold_reached(mouse: MouseEvent, start_column: u16, start_row: u16) -> bool {
    mouse
        .column
        .abs_diff(start_column)
        .max(mouse.row.abs_diff(start_row))
        >= 1
}

impl ClientShellState {
    pub(super) fn set_sidebar_width_from_column(
        &mut self,
        column: u16,
        outcome: &mut ClientShellInput,
    ) {
        let (min, max) = crate::config::validated_sidebar_bounds(
            self.config.sidebar_min_width,
            self.config.sidebar_max_width,
        )
        .unwrap_or((18, 36));
        let width = column.saturating_add(1).clamp(min, max);
        if self.sidebar_width != width {
            self.sidebar_width = width;
            self.sidebar_width_manual = true;
            self.invalidate_pane_surface();
            outcome.repaint = true;
            outcome.resize = true;
        }
    }

    pub(super) fn set_sidebar_section_from_row(
        &mut self,
        row: u16,
        outcome: &mut ClientShellInput,
    ) {
        let divider = self.hits.sidebar_divider;
        if divider.height == 0 {
            return;
        }
        let ratio = row.saturating_sub(divider.y) as f32 / divider.height as f32;
        let ratio = ratio.clamp(0.1, 0.9);
        if (self.sidebar_section_split - ratio).abs() > f32::EPSILON {
            self.sidebar_section_split = ratio;
            self.sidebar_section_split_manual = true;
            outcome.repaint = true;
        }
    }

    pub(super) fn handle_chrome_drag_move(
        &mut self,
        mouse: MouseEvent,
        point: (u16, u16),
        outcome: &mut ClientShellInput,
    ) -> bool {
        match self.chrome_drag.as_ref() {
            Some(ClientChromeDrag::SidebarWidth) => {
                self.set_sidebar_width_from_column(mouse.column, outcome);
                return true;
            }
            Some(ClientChromeDrag::SidebarSection) => {
                self.set_sidebar_section_from_row(mouse.row, outcome);
                return true;
            }
            Some(ClientChromeDrag::WorkspaceScrollbar { grab_row_offset }) => {
                if let Some(metrics) = self.hits.workspace_scroll_metrics {
                    let next = list_scrollbar_top_offset(
                        metrics,
                        self.hits.workspace_scrollbar,
                        mouse.row,
                        Some(*grab_row_offset),
                    );
                    if next != self.workspace_scroll {
                        self.workspace_scroll = next;
                        outcome.repaint = true;
                    }
                }
                return true;
            }
            Some(ClientChromeDrag::AgentScrollbar { grab_row_offset }) => {
                if let Some(metrics) = self.hits.agent_scroll_metrics {
                    let next = list_scrollbar_top_offset(
                        metrics,
                        self.hits.agent_scrollbar,
                        mouse.row,
                        Some(*grab_row_offset),
                    );
                    if next != self.agent_scroll {
                        self.agent_scroll = next;
                        outcome.repaint = true;
                    }
                }
                return true;
            }
            Some(ClientChromeDrag::NavigatorScrollbar { grab_row_offset }) => {
                if let Some(metrics) = self.hits.navigator_scroll_metrics {
                    let top_offset = list_scrollbar_top_offset(
                        metrics,
                        self.hits.navigator_scrollbar,
                        mouse.row,
                        Some(*grab_row_offset),
                    );
                    self.scroll_navigator_to(top_offset, metrics.viewport_rows);
                    outcome.repaint = true;
                }
                return true;
            }
            Some(ClientChromeDrag::HelpScrollbar { grab_row_offset }) => {
                if let (Some(metrics), Some(ClientShellOverlay::Help(help))) =
                    (self.hits.help_scroll_metrics, self.overlay.as_mut())
                {
                    let next = list_scrollbar_top_offset(
                        metrics,
                        self.hits.help_scrollbar,
                        mouse.row,
                        Some(*grab_row_offset),
                    );
                    if next != help.scroll {
                        help.scroll = next;
                        outcome.repaint = true;
                    }
                }
                return true;
            }
            Some(ClientChromeDrag::PaneScrollbar {
                hit,
                grab_row_offset,
                last_sent_offset,
                last_sent_at,
            }) => {
                let current_hit = self
                    .hits
                    .panes
                    .iter()
                    .find(|current| current.pane_id == hit.pane_id)
                    .cloned()
                    .unwrap_or_else(|| hit.clone());
                let Some(offset) =
                    pane_scrollbar_offset(&current_hit, mouse.row, Some(*grab_row_offset))
                else {
                    self.chrome_drag = None;
                    return true;
                };
                let now = std::time::Instant::now();
                let should_send = *last_sent_offset != Some(offset)
                    && last_sent_at
                        .is_none_or(|last| now.duration_since(last) >= CHROME_DRAG_SEND_INTERVAL);
                if should_send {
                    if let Some(ClientChromeDrag::PaneScrollbar {
                        last_sent_offset,
                        last_sent_at,
                        ..
                    }) = self.chrome_drag.as_mut()
                    {
                        *last_sent_offset = Some(offset);
                        *last_sent_at = Some(now);
                    }
                    self.push_pane_scroll_offset(current_hit.pane_id, offset, outcome);
                }
                return true;
            }
            Some(ClientChromeDrag::PaneSplit {
                hit,
                tab_id,
                grab_offset,
                last_sent_at,
                ..
            }) => {
                let hit = hit.clone();
                let tab_id = tab_id.clone();
                let grab_offset = *grab_offset;
                match self.pane_split_target_is_current(&hit, &tab_id) {
                    Some(true) => {}
                    Some(false) => {
                        self.chrome_drag = None;
                        return true;
                    }
                    None => return true,
                }
                let ratio = pane_split_ratio(&hit, grab_offset, point);
                let now = std::time::Instant::now();
                let should_send = last_sent_at
                    .is_none_or(|last| now.duration_since(last) >= CHROME_DRAG_SEND_INTERVAL);
                if let Some(ClientChromeDrag::PaneSplit {
                    last_sent_ratio,
                    last_sent_at,
                    ..
                }) = self.chrome_drag.as_mut()
                {
                    if should_send {
                        *last_sent_ratio = Some(ratio);
                        *last_sent_at = Some(now);
                    }
                }
                if should_send {
                    self.push_endpoint_method(
                        crate::api::types::Method::LayoutSetSplitRatio(
                            crate::api::types::LayoutSetSplitRatioParams {
                                tab_id: Some(tab_id),
                                pane_id: None,
                                path: hit.path,
                                ratio,
                            },
                        ),
                        outcome,
                    );
                }
                return true;
            }
            Some(ClientChromeDrag::Tab { .. }) => {
                let insert_index = self.tab_drop_index_at(point);
                if let Some(ClientChromeDrag::Tab {
                    insert_index: current,
                    ..
                }) = self.chrome_drag.as_mut()
                {
                    *current = insert_index;
                }
                outcome.repaint = true;
                return true;
            }
            Some(ClientChromeDrag::Workspace { .. }) => {
                let target = self.workspace_drop_target_at(point);
                if let Some(ClientChromeDrag::Workspace {
                    target: current, ..
                }) = self.chrome_drag.as_mut()
                {
                    *current = target;
                }
                outcome.repaint = true;
                return true;
            }
            None => {}
        }
        if let Some(press) = self.workspace_press.as_ref() {
            if drag_threshold_reached(mouse, press.start_column, press.start_row)
                && !self.config.fore_rsi
            {
                let source_workspace_id = press.workspace_id.clone();
                if self.endpoint_workspace_is_draggable(press) {
                    if let Some(target) = self.workspace_drop_target_at(point) {
                        self.chrome_drag = Some(ClientChromeDrag::Workspace {
                            source_workspace_id,
                            target: Some(target),
                        });
                        outcome.repaint = true;
                    }
                }
            }
            return true;
        }
        if let Some(press) = self.tab_press.as_ref() {
            if drag_threshold_reached(mouse, press.start_column, press.start_row)
                && !self.config.fore_rsi
            {
                if let Some(insert_index) = self.tab_drop_index_at(point) {
                    self.chrome_drag = Some(ClientChromeDrag::Tab {
                        tab_id: press.tab_id.clone(),
                        workspace_id: press.workspace_id.clone(),
                        insert_index: Some(insert_index),
                    });
                    outcome.repaint = true;
                }
            }
            return true;
        }
        false
    }

    pub(super) fn handle_chrome_drag_release(
        &mut self,
        mouse: MouseEvent,
        point: (u16, u16),
        outcome: &mut ClientShellInput,
    ) -> bool {
        if let Some(drag) = self.chrome_drag.take() {
            self.workspace_press = None;
            self.tab_press = None;
            match drag {
                ClientChromeDrag::Tab {
                    tab_id,
                    workspace_id,
                    ..
                } => {
                    let insert_index = self.tab_drop_index_at(point);
                    let valid_drop = self.snapshot.as_deref().is_some_and(|snapshot| {
                        snapshot.focused_workspace_id.as_deref() == Some(workspace_id.as_str())
                            && snapshot
                                .tabs
                                .iter()
                                .any(|tab| tab.tab_id == tab_id && tab.workspace_id == workspace_id)
                            && insert_index.is_some_and(|index| {
                                index
                                    <= snapshot
                                        .tabs
                                        .iter()
                                        .filter(|tab| tab.workspace_id == workspace_id)
                                        .count()
                            })
                    });
                    if valid_drop {
                        self.push_endpoint_method(
                            crate::api::types::Method::TabMove(crate::api::types::TabMoveParams {
                                tab_id,
                                insert_index: insert_index.unwrap_or_default(),
                            }),
                            outcome,
                        );
                    }
                    outcome.repaint = true;
                }
                ClientChromeDrag::Workspace {
                    source_workspace_id,
                    target,
                } => {
                    if let Some((before_workspace_id, _)) = target {
                        if let Some(method) = self.workspace_move_method(
                            &source_workspace_id,
                            before_workspace_id.as_deref(),
                        ) {
                            self.push_endpoint_method(method, outcome);
                        }
                    }
                    outcome.repaint = true;
                }
                ClientChromeDrag::PaneScrollbar {
                    hit,
                    grab_row_offset,
                    last_sent_offset,
                    ..
                } => {
                    let current_hit = self
                        .hits
                        .panes
                        .iter()
                        .find(|current| current.pane_id == hit.pane_id)
                        .cloned()
                        .unwrap_or(hit);
                    if let Some(offset) =
                        pane_scrollbar_offset(&current_hit, mouse.row, Some(grab_row_offset))
                    {
                        if last_sent_offset != Some(offset) {
                            self.push_pane_scroll_offset(current_hit.pane_id, offset, outcome);
                        }
                    }
                }
                ClientChromeDrag::PaneSplit {
                    hit,
                    tab_id,
                    grab_offset,
                    last_sent_ratio,
                    ..
                } => {
                    let target_is_current =
                        self.pane_split_target_is_current(&hit, &tab_id) == Some(true);
                    let ratio = pane_split_ratio(&hit, grab_offset, point);
                    if target_is_current
                        && last_sent_ratio.is_none_or(|sent| (sent - ratio).abs() > f32::EPSILON)
                    {
                        self.push_endpoint_method(
                            crate::api::types::Method::LayoutSetSplitRatio(
                                crate::api::types::LayoutSetSplitRatioParams {
                                    tab_id: Some(tab_id),
                                    pane_id: None,
                                    path: hit.path,
                                    ratio,
                                },
                            ),
                            outcome,
                        );
                    }
                }
                ClientChromeDrag::SidebarWidth | ClientChromeDrag::SidebarSection => {
                    self.persist_chrome_preferences(outcome);
                }
                ClientChromeDrag::WorkspaceScrollbar { .. }
                | ClientChromeDrag::AgentScrollbar { .. }
                | ClientChromeDrag::HelpScrollbar { .. }
                | ClientChromeDrag::NavigatorScrollbar { .. } => {}
            }
            return true;
        }
        if let Some(press) = self.workspace_press.take() {
            self.finish_endpoint_workspace_press(press, outcome);
            return true;
        }
        if let Some(press) = self.tab_press.take() {
            self.push_endpoint_method(
                crate::api::types::Method::TabFocus(crate::api::types::TabTarget {
                    tab_id: press.tab_id,
                }),
                outcome,
            );
            return true;
        }
        false
    }

    fn pane_split_target_is_current(&self, hit: &PaneSplitHit, tab_id: &str) -> Option<bool> {
        let snapshot = self.snapshot.as_deref()?;
        let surface = self.pane_surface.as_ref()?;
        if snapshot.revision != surface.projection_revision {
            return None;
        }
        Some(
            snapshot.focused_tab_id.as_deref() == Some(tab_id)
                && pane_surface_topology_signature(surface) == hit.topology_signature,
        )
    }

    fn tab_drop_index_at(&self, point: (u16, u16)) -> Option<usize> {
        let snapshot = self.snapshot.as_deref()?;
        let workspace_id = snapshot.focused_workspace_id.as_deref()?;
        let tabs = snapshot
            .tabs
            .iter()
            .filter(|tab| tab.workspace_id == workspace_id)
            .collect::<Vec<_>>();
        let visible = self
            .hits
            .tabs
            .iter()
            .filter_map(|(rect, tab_id)| {
                tabs.iter()
                    .position(|tab| tab.tab_id == *tab_id)
                    .map(|index| (index, *rect))
            })
            .collect::<Vec<_>>();
        let (first_index, first_rect) = *visible.first()?;
        let (last_index, last_rect) = *visible.last()?;
        if point.1 != first_rect.y {
            return None;
        }
        if contains(self.hits.tab_scroll_left, point) {
            return Some(0);
        }
        if contains(self.hits.tab_scroll_right, point) {
            return Some(tabs.len());
        }
        let left_edge = if first_index == 0 {
            first_rect.x
        } else {
            self.hits.tab_scroll_left.right()
        };
        let right_edge = if last_index + 1 >= tabs.len() {
            last_rect.right()
        } else {
            self.hits.tab_scroll_right.x.saturating_sub(1)
        };
        if point.0 <= left_edge {
            return Some(first_index);
        }
        if point.0 >= right_edge {
            return Some(last_index + 1);
        }
        for (index, rect) in visible {
            let midpoint = rect.x + rect.width / 2;
            if point.0 < midpoint {
                return Some(index);
            }
            if point.0 < rect.right() {
                return Some(index + 1);
            }
        }
        Some(last_index + 1)
    }

    fn workspace_drop_target_at(&self, point: (u16, u16)) -> Option<(Option<String>, u16)> {
        if self.hits.workspace_body.height == 0
            || point.1 < self.hits.workspace_body.y.saturating_sub(1)
            || point.1 >= self.hits.new_workspace.y
            || self
                .hits
                .workspaces
                .iter()
                .any(|hit| hit.endpoint_id != self.active_endpoint_id && contains(hit.rect, point))
        {
            return None;
        }
        let snapshot = self.snapshot.as_deref()?;
        let mut slots = self
            .hits
            .workspaces
            .iter()
            .filter(|hit| hit.endpoint_id == self.active_endpoint_id && !hit.indented)
            .filter(|hit| {
                hit.group_toggle.as_ref().is_none_or(|(_, key)| {
                    snapshot
                        .workspaces
                        .iter()
                        .find(|workspace| {
                            workspace.worktree.as_ref().is_some_and(|worktree| {
                                worktree.key == *key && !worktree.is_linked_worktree
                            })
                        })
                        .is_some_and(|workspace| workspace.workspace_id == hit.workspace_id)
                })
            })
            .map(|hit| (Some(hit.workspace_id.clone()), hit.rect.y.saturating_sub(1)))
            .collect::<Vec<_>>();
        let empty_collapsed_groups = HashSet::new();
        let collapsed_groups = self
            .collapsed_groups_for_endpoint(&self.active_endpoint_id)
            .unwrap_or(&empty_collapsed_groups);
        let entries = render::workspace_entries(snapshot, collapsed_groups);
        let last_hit = self
            .hits
            .workspaces
            .iter()
            .rev()
            .find(|hit| hit.endpoint_id == self.active_endpoint_id)?;
        let last_position = entries.iter().position(|entry| {
            snapshot
                .workspaces
                .get(entry.index)
                .is_some_and(|workspace| workspace.workspace_id == last_hit.workspace_id)
        })?;
        let next = entries.get(last_position + 1);
        if !next.is_some_and(|entry| {
            entry.indented
                || last_hit.group_toggle.as_ref().is_some_and(|(_, key)| {
                    snapshot.workspaces[entry.index]
                        .worktree
                        .as_ref()
                        .is_some_and(|worktree| worktree.key == *key)
                })
        }) {
            let before = next.and_then(|entry| {
                snapshot
                    .workspaces
                    .get(entry.index)
                    .map(|workspace| workspace.workspace_id.clone())
            });
            let row = last_hit.rect.bottom();
            if row < self.hits.new_workspace.y {
                slots.push((before, row));
            }
        }
        slots
            .into_iter()
            .enumerate()
            .min_by_key(|(index, (_, row))| (point.1.abs_diff(*row), *index))
            .map(|(_, target)| target)
    }

    fn workspace_move_method(
        &self,
        source_workspace_id: &str,
        before_workspace_id: Option<&str>,
    ) -> Option<crate::api::types::Method> {
        let snapshot = self.snapshot.as_deref()?;
        let source = snapshot
            .workspaces
            .iter()
            .find(|workspace| workspace.workspace_id == source_workspace_id)?;
        if source
            .worktree
            .as_ref()
            .is_some_and(|worktree| worktree.is_linked_worktree)
            || before_workspace_id == Some(source_workspace_id)
        {
            return None;
        }
        let roots = snapshot
            .workspaces
            .iter()
            .filter(|workspace| {
                !workspace
                    .worktree
                    .as_ref()
                    .is_some_and(|worktree| worktree.is_linked_worktree)
            })
            .collect::<Vec<_>>();
        let source_position = roots
            .iter()
            .position(|workspace| workspace.workspace_id == source_workspace_id)?;
        let remaining = roots
            .iter()
            .copied()
            .filter(|workspace| workspace.workspace_id != source_workspace_id)
            .collect::<Vec<_>>();
        let insert_position = match before_workspace_id {
            Some(target) => remaining
                .iter()
                .position(|workspace| workspace.workspace_id == target)?,
            None => remaining.len(),
        };
        if source.worktree.is_none() && insert_position == source_position {
            return None;
        }

        if let Some(worktree) = source.worktree.as_ref() {
            let workspace_ids = std::iter::once(source.workspace_id.clone())
                .chain(
                    snapshot
                        .workspaces
                        .iter()
                        .filter(|workspace| workspace.workspace_id != source.workspace_id)
                        .filter(|workspace| {
                            workspace
                                .worktree
                                .as_ref()
                                .is_some_and(|candidate| candidate.key == worktree.key)
                        })
                        .map(|workspace| workspace.workspace_id.clone()),
                )
                .collect::<Vec<_>>();
            if before_workspace_id.is_some_and(|target| workspace_ids.iter().any(|id| id == target))
            {
                return None;
            }
            Some(crate::api::types::Method::WorkspaceMoveBlock(
                crate::api::types::WorkspaceMoveBlockParams {
                    workspace_ids,
                    before_workspace_id: before_workspace_id.map(str::to_owned),
                },
            ))
        } else {
            let insert_index = before_workspace_id
                .and_then(|target| {
                    snapshot
                        .workspaces
                        .iter()
                        .position(|workspace| workspace.workspace_id == target)
                })
                .unwrap_or(snapshot.workspaces.len());
            Some(crate::api::types::Method::WorkspaceMove(
                crate::api::types::WorkspaceMoveParams {
                    workspace_id: source.workspace_id.clone(),
                    insert_index,
                },
            ))
        }
    }
}
