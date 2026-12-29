//! Mouse text-selection dragging, word-selection drag bridge, edge autoscroll,
//! repaint throttling, wheel-while-selecting, and release/copy handling.

use super::{clamped_pane_cell, relative_pane_cell};
use crate::client::shell::{
    contains, ClientPaneClick, ClientSelectionAutoscroll, ClientSelectionAutoscrollDirection,
    ClientShellInput, ClientShellState, PaneHit,
};
use crossterm::event::{KeyModifiers, MouseButton, MouseEvent, MouseEventKind};

const SELECTION_AUTOSCROLL_INTERVAL: std::time::Duration = std::time::Duration::from_millis(30);
const SELECTION_REPAINT_INTERVAL: std::time::Duration = std::time::Duration::from_millis(16);

fn selection_edge_scroll_lines(distance: u16) -> usize {
    usize::from(distance).saturating_mul(3).clamp(3, 15)
}

impl ClientShellState {
    pub(in crate::client::shell) fn stop_selection_autoscroll(&mut self) {
        self.selection_autoscroll = None;
        self.selection_autoscroll_deadline = None;
    }

    pub(in crate::client::shell) fn request_selection_drag_repaint(
        &mut self,
        now: std::time::Instant,
    ) -> bool {
        let deadline = self
            .last_composed_at
            .map(|last| last + SELECTION_REPAINT_INTERVAL);
        self.selection_repaint_deadline = deadline.filter(|deadline| now < *deadline);
        self.selection_repaint_deadline.is_none()
    }

    pub(crate) fn tick_selection_autoscroll(
        &mut self,
        now: std::time::Instant,
    ) -> ClientShellInput {
        let mut outcome = ClientShellInput::default();
        if self
            .selection_repaint_deadline
            .is_some_and(|deadline| now >= deadline)
        {
            self.selection_repaint_deadline = None;
            outcome.repaint = true;
        }
        if self
            .selection_autoscroll_deadline
            .is_none_or(|deadline| now < deadline)
        {
            return outcome;
        }
        let Some(mut autoscroll) = self.selection_autoscroll.clone() else {
            self.selection_autoscroll_deadline = None;
            return outcome;
        };
        let dragging = self.word_selection_gesture.as_ref().map_or_else(
            || {
                self.selection.as_ref().is_some_and(|selection| {
                    selection.pane_id == autoscroll.pane_id && selection.is_dragging()
                })
            },
            |gesture| gesture.pane_id == autoscroll.pane_id && gesture.dragged && !gesture.released,
        );
        if !dragging {
            self.stop_selection_autoscroll();
            return outcome;
        }
        let Some(hit) = self
            .hits
            .panes
            .iter()
            .find(|hit| hit.pane_id == autoscroll.pane_id)
            .cloned()
        else {
            self.stop_selection_autoscroll();
            return outcome;
        };
        if hit.inner_rect != autoscroll.inner_rect {
            self.stop_selection_autoscroll();
            return outcome;
        }
        let next_offset = match autoscroll.direction {
            ClientSelectionAutoscrollDirection::Up => autoscroll
                .offset_from_bottom
                .saturating_add(1)
                .min(autoscroll.max_offset_from_bottom),
            ClientSelectionAutoscrollDirection::Down => {
                autoscroll.offset_from_bottom.saturating_sub(1)
            }
        };
        if next_offset == autoscroll.offset_from_bottom {
            self.stop_selection_autoscroll();
            return outcome;
        }
        autoscroll.offset_from_bottom = next_offset;
        let metrics = crate::pane::ScrollMetrics {
            offset_from_bottom: next_offset,
            max_offset_from_bottom: autoscroll.max_offset_from_bottom,
            viewport_rows: hit.scroll.map_or(0, |metrics| metrics.viewport_rows),
        };
        self.apply_selection_scroll_offset(
            &hit,
            autoscroll.last_mouse_column,
            autoscroll.last_mouse_row,
            metrics,
            next_offset,
            &mut outcome,
        );
        self.selection_autoscroll = Some(autoscroll);
        self.selection_autoscroll_deadline = Some(now + SELECTION_AUTOSCROLL_INTERVAL);
        outcome.repaint = true;
        outcome
    }

    pub(super) fn handle_selection_mouse(
        &mut self,
        mouse: MouseEvent,
        point: (u16, u16),
        outcome: &mut ClientShellInput,
    ) -> bool {
        if mouse.kind == MouseEventKind::Drag(MouseButton::Left) {
            if let Some(hit) = self.active_selection_pane() {
                self.update_selection_drag(&hit, mouse.column, mouse.row, outcome);
                // Consume every motion, but do not rebuild a frame for every intermediate position.
                outcome.repaint |= !outcome.actions.is_empty()
                    || self.request_selection_drag_repaint(std::time::Instant::now());
                return true;
            }
        }
        if mouse.kind == MouseEventKind::Up(MouseButton::Left)
            && self.word_selection_gesture.is_some()
        {
            self.finish_word_selection(outcome);
            outcome.repaint = true;
            return true;
        }
        if mouse.kind == MouseEventKind::Up(MouseButton::Left) && self.selection.is_some() {
            self.stop_selection_autoscroll();
            let copied = self
                .selection
                .as_mut()
                .is_some_and(crate::input::selection::Selection::finish);
            if copied && self.config.copy_on_select {
                self.request_selection_copy(outcome, true);
                self.selection = None;
            } else if let Some(sel_pane_id) = self
                .selection
                .as_ref()
                .filter(|sel| sel.is_just_click())
                .map(|sel| sel.pane_id.clone())
            {
                if mouse.modifiers.is_empty() {
                    if let Some(hit) = self
                        .hits
                        .panes
                        .iter()
                        .find(|hit| {
                            hit.pane_id == sel_pane_id
                                && !hit.mouse_reporting
                                && contains(hit.inner_rect, point)
                        })
                        .cloned()
                    {
                        self.push_pane_mouse_event(&hit, mouse, mouse.modifiers, outcome);
                    }
                }
                self.selection = None;
            }
            if copied {
                self.last_pane_click = None;
            }
            outcome.repaint = true;
            return true;
        }
        self.scroll_in_progress_selection(mouse, outcome)
    }

    pub(super) fn start_pane_selection_click(
        &mut self,
        hit: &PaneHit,
        mouse: MouseEvent,
        previous_pane_click: Option<ClientPaneClick>,
        outcome: &mut ClientShellInput,
    ) {
        let (col, viewport_row) = relative_pane_cell(hit.inner_rect, mouse.column, mouse.row);
        let click = ClientPaneClick {
            pane_id: hit.pane_id.clone(),
            viewport_row,
            col,
            at: std::time::Instant::now(),
        };
        let allows_word_click = mouse.modifiers.is_empty()
            || (hit.mouse_reporting && mouse.modifiers == KeyModifiers::SHIFT);
        if allows_word_click
            && previous_pane_click
                .as_ref()
                .is_some_and(|previous| previous.is_double_click_for(&click))
        {
            self.request_word_selection(hit, click.viewport_row, click.col, outcome);
        } else {
            if allows_word_click {
                self.last_pane_click = Some(click);
            }
            self.selection = Some(crate::input::selection::Selection::anchor(
                hit.pane_id.clone(),
                viewport_row,
                col,
                hit.scroll,
            ));
        }
    }

    fn selection_scroll_metrics(&self, hit: &PaneHit) -> Option<crate::pane::ScrollMetrics> {
        let metrics = hit.scroll?;
        Some(
            self.selection_autoscroll
                .as_ref()
                .filter(|autoscroll| autoscroll.pane_id == hit.pane_id)
                .map_or(metrics, |autoscroll| crate::pane::ScrollMetrics {
                    offset_from_bottom: autoscroll.offset_from_bottom,
                    max_offset_from_bottom: autoscroll.max_offset_from_bottom,
                    viewport_rows: metrics.viewport_rows,
                }),
        )
    }

    fn active_selection_pane(&self) -> Option<PaneHit> {
        let pane_id = if let Some(gesture) = self.word_selection_gesture.as_ref() {
            if gesture.released {
                return None;
            }
            &gesture.pane_id
        } else {
            &self
                .selection
                .as_ref()
                .filter(|selection| selection.is_in_progress())?
                .pane_id
        };
        self.hits
            .panes
            .iter()
            .find(|hit| &hit.pane_id == pane_id)
            .cloned()
    }

    fn update_selection_cursor_with_metrics(
        &mut self,
        hit: &PaneHit,
        column: u16,
        row: u16,
        metrics: Option<crate::pane::ScrollMetrics>,
        outcome: &mut ClientShellInput,
    ) {
        if self.word_selection_gesture.is_some() {
            let (col, viewport_row) = clamped_pane_cell(hit.inner_rect, column, row);
            let absolute_row =
                crate::input::selection::absolute_row_for_viewport(viewport_row, metrics);
            self.drag_word_selection((absolute_row, col), outcome);
        } else if let Some(selection) = self.selection.as_mut() {
            selection.drag(column, row, hit.inner_rect, metrics);
        }
    }

    fn apply_selection_scroll_offset(
        &mut self,
        hit: &PaneHit,
        column: u16,
        row: u16,
        metrics: crate::pane::ScrollMetrics,
        offset_from_bottom: usize,
        outcome: &mut ClientShellInput,
    ) {
        let projected = crate::pane::ScrollMetrics {
            offset_from_bottom,
            ..metrics
        };
        self.update_selection_cursor_with_metrics(hit, column, row, Some(projected), outcome);
        self.push_pane_scroll_offset(hit.pane_id.clone(), offset_from_bottom, outcome);
    }

    fn update_selection_drag(
        &mut self,
        hit: &PaneHit,
        column: u16,
        row: u16,
        outcome: &mut ClientShellInput,
    ) {
        let metrics = self.selection_scroll_metrics(hit);
        let was_dragging = self
            .selection
            .as_ref()
            .is_some_and(crate::input::selection::Selection::is_dragging);
        let moved_from_anchor = self.selection.as_ref().is_some_and(|selection| {
            let (anchor_row, anchor_col) = selection.anchor_screen_pos(hit.inner_rect, metrics);
            anchor_row != row || anchor_col != column
        });
        self.update_selection_cursor_with_metrics(hit, column, row, metrics, outcome);
        let is_dragging = self
            .word_selection_gesture
            .as_ref()
            .map_or(was_dragging || moved_from_anchor, |gesture| gesture.dragged);
        if is_dragging {
            if let Some(selection) = self.selection.as_mut() {
                if selection.is_just_click() {
                    selection.force_dragging();
                }
            }
            self.last_pane_click = None;
        }
        if !is_dragging {
            self.stop_selection_autoscroll();
            return;
        }

        let Some(metrics) = metrics else {
            self.stop_selection_autoscroll();
            return;
        };
        let top = hit.inner_rect.y;
        let bottom = hit.inner_rect.y + hit.inner_rect.height.saturating_sub(1);
        let (direction, immediate_lines) = if row < top {
            (
                ClientSelectionAutoscrollDirection::Up,
                selection_edge_scroll_lines(top - row),
            )
        } else if row > bottom {
            (
                ClientSelectionAutoscrollDirection::Down,
                selection_edge_scroll_lines(row - bottom),
            )
        } else if row == top {
            (ClientSelectionAutoscrollDirection::Up, 0)
        } else if row == bottom {
            (ClientSelectionAutoscrollDirection::Down, 0)
        } else {
            self.stop_selection_autoscroll();
            return;
        };

        let offset_from_bottom = match direction {
            ClientSelectionAutoscrollDirection::Up => metrics
                .offset_from_bottom
                .saturating_add(immediate_lines)
                .min(metrics.max_offset_from_bottom),
            ClientSelectionAutoscrollDirection::Down => {
                metrics.offset_from_bottom.saturating_sub(immediate_lines)
            }
        };
        if offset_from_bottom != metrics.offset_from_bottom {
            self.apply_selection_scroll_offset(
                hit,
                column,
                row,
                metrics,
                offset_from_bottom,
                outcome,
            );
        }
        self.selection_autoscroll = Some(ClientSelectionAutoscroll {
            pane_id: hit.pane_id.clone(),
            direction,
            last_mouse_column: column,
            last_mouse_row: row,
            inner_rect: hit.inner_rect,
            offset_from_bottom,
            max_offset_from_bottom: metrics.max_offset_from_bottom,
        });
        self.selection_autoscroll_deadline =
            Some(std::time::Instant::now() + SELECTION_AUTOSCROLL_INTERVAL);
    }

    fn scroll_in_progress_selection(
        &mut self,
        mouse: MouseEvent,
        outcome: &mut ClientShellInput,
    ) -> bool {
        if !matches!(
            mouse.kind,
            MouseEventKind::ScrollUp | MouseEventKind::ScrollDown
        ) {
            return false;
        }
        let Some(hit) = self.active_selection_pane() else {
            return false;
        };
        let Some(metrics) = self.selection_scroll_metrics(&hit) else {
            return false;
        };
        let offset_from_bottom = match mouse.kind {
            MouseEventKind::ScrollUp => metrics
                .offset_from_bottom
                .saturating_add(self.config.mouse_scroll_lines)
                .min(metrics.max_offset_from_bottom),
            MouseEventKind::ScrollDown => metrics
                .offset_from_bottom
                .saturating_sub(self.config.mouse_scroll_lines),
            _ => unreachable!(),
        };
        if offset_from_bottom != metrics.offset_from_bottom {
            self.apply_selection_scroll_offset(
                &hit,
                mouse.column,
                mouse.row,
                metrics,
                offset_from_bottom,
                outcome,
            );
            outcome.repaint = true;
        }
        true
    }
}
