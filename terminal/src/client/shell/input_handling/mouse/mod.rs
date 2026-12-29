//! Mouse input routing for the client shell.
//!
//! Splits shell mouse handling along six orthogonal boundaries:
//! - [`mod.rs`]: top-level precedence dispatch (`handle_mouse`) and shared pane/scrollbar
//!   coordinate math.
//! - [`overlays`]: modal overlay mouse routing (`GlobalMenu`, `ContextMenu`, `Settings`, `Help`,
//!   `Navigator`, `Rename`, `ConfirmClose`).
//! - [`chrome`]: shell chrome hit-testing, ForeRSI sidebar/alert actions, chrome wheel scrolling,
//!   and right-click context menus.
//! - [`drag`]: chrome drag-and-drop state machine, sidebar sizing, split-handle resizing, and
//!   tab/workspace drop-target geometry.
//! - [`selection`]: text/word selection dragging, edge autoscroll ticks, repaint throttling,
//!   wheel-while-selecting, and release/copy handling.
//! - [`pane_routing`]: pane scroll IPC queueing, pane/popup mouse wire encoding, active button
//!   gestures, hover deduplication, Ctrl+click link activation, and right-click passthrough.
//!
//! Dispatch precedence in [`ClientShellState::handle_mouse`]:
//! ```text
//! MouseEvent --> clear stale hover & update Ctrl+hover link preview
//!            --> exit blocked Navigate preview on Left-Down
//!            --> Onboarding overlay
//!            --> URL Ctrl+click suppression & pending PaneLinkActivate fallback buffer
//!            --> active pane_mouse_gesture (Drag / Up)
//!            --> popup pane (popup_pending / hits.popup / popup_terminal_id)
//!            --> Ctrl+LeftClick PaneLinkActivate
//!            --> notification toast dismiss / focus
//!            --> mobile layout mouse handler
//!            --> active chrome drag & pending workspace/tab press (Drag / Up)
//!            --> modal overlays (GlobalMenu / ContextMenu / Settings / Help / Navigator / modals)
//!            --> active selection drag / release / wheel-while-selecting
//!            --> button & wheel dispatch (Right / Scroll / Left / Middle / Moved)
//! ```

mod chrome;
mod drag;
mod overlays;
mod pane_routing;
mod selection;

use crate::client::shell::{
    contains, ClientShellInput, ClientShellMode, ClientShellOverlay, ClientShellState, PaneHit,
    PendingEndpointKind,
};
use crossterm::event::{MouseButton, MouseEvent, MouseEventKind};
use ratatui::layout::Rect;

pub(super) fn clamped_pane_cell(rect: Rect, column: u16, row: u16) -> (u16, u16) {
    (
        column
            .saturating_sub(rect.x)
            .min(rect.width.saturating_sub(1)),
        row.saturating_sub(rect.y)
            .min(rect.height.saturating_sub(1)),
    )
}

pub(super) fn relative_pane_cell(rect: Rect, column: u16, row: u16) -> (u16, u16) {
    (column.saturating_sub(rect.x), row.saturating_sub(rect.y))
}

fn scrollbar_offset_from_bottom(
    metrics: crate::pane::ScrollMetrics,
    track: Rect,
    row: u16,
    grab_row_offset: Option<u16>,
) -> usize {
    match grab_row_offset {
        Some(grab_row_offset) => {
            crate::ui::scrollbar_offset_from_drag_row(metrics, track, row, grab_row_offset)
        }
        None => crate::ui::scrollbar_offset_from_row(metrics, track, row),
    }
}

pub(super) fn list_scrollbar_top_offset(
    metrics: crate::pane::ScrollMetrics,
    track: Rect,
    row: u16,
    grab_row_offset: Option<u16>,
) -> usize {
    metrics
        .max_offset_from_bottom
        .saturating_sub(scrollbar_offset_from_bottom(
            metrics,
            track,
            row,
            grab_row_offset,
        ))
}

pub(super) fn pane_scrollbar_offset(
    hit: &PaneHit,
    row: u16,
    grab_row_offset: Option<u16>,
) -> Option<usize> {
    let track = hit.scrollbar_rect?;
    let metrics = hit.scroll?;
    (metrics.max_offset_from_bottom > 0)
        .then(|| scrollbar_offset_from_bottom(metrics, track, row, grab_row_offset))
}

impl ClientShellState {
    pub(super) fn focus_pane(&mut self, pane_id: String, outcome: &mut ClientShellInput) {
        self.push_endpoint_method(
            crate::api::types::Method::PaneFocus(crate::api::types::PaneTarget { pane_id }),
            outcome,
        );
    }

    /// Routes mouse input through overlays, shell controls, and pane interactions.
    ///
    /// Hit-test order determines which overlapping control receives the event;
    /// the sidebar toggle takes precedence over the agent scrollbar beneath it.
    pub(in crate::client::shell::input_handling) fn handle_mouse(
        &mut self,
        mouse: MouseEvent,
        outcome: &mut ClientShellInput,
    ) {
        if mouse.kind != MouseEventKind::Moved {
            self.last_pane_hover = None;
        }
        self.update_link_hover(mouse, outcome);
        let point = (mouse.column, mouse.row);
        if self.mode == ClientShellMode::Navigate
            && self.workspace_preview_action_blocked()
            && self.overlay.is_none()
            && !self.mobile_layout_active()
            && mouse.kind == MouseEventKind::Down(MouseButton::Left)
        {
            self.mode = self.copy_or_terminal_mode();
            self.navigate_workspace_id = None;
            outcome.repaint = true;
        }
        if matches!(self.overlay, Some(ClientShellOverlay::Onboarding)) {
            if mouse.kind == MouseEventKind::Down(MouseButton::Left)
                && contains(self.hits.overlay_primary, point)
            {
                self.complete_onboarding(outcome);
            }
            return;
        }
        if self.url_click_consumes_until_up {
            match mouse.kind {
                MouseEventKind::Drag(MouseButton::Left) => return,
                MouseEventKind::Up(MouseButton::Left) => {
                    self.url_click_consumes_until_up = false;
                    return;
                }
                MouseEventKind::Down(MouseButton::Left) => {
                    self.url_click_consumes_until_up = false;
                }
                _ => {}
            }
        }
        if !self.replaying_url_click
            && matches!(
                mouse.kind,
                MouseEventKind::Drag(MouseButton::Left) | MouseEventKind::Up(MouseButton::Left)
            )
        {
            if let Some(fallback_events) =
                self.pending_requests
                    .values_mut()
                    .find_map(|pending| match &mut pending.kind {
                        PendingEndpointKind::PaneLinkActivate {
                            fallback_events, ..
                        } if !fallback_events
                            .iter()
                            .any(|event| event.kind == MouseEventKind::Up(MouseButton::Left)) =>
                        {
                            Some(fallback_events)
                        }
                        _ => None,
                    })
            {
                fallback_events.push(mouse);
                return;
            }
        }
        if self.handle_active_pane_mouse_gesture(mouse, outcome) {
            return;
        }
        if self.handle_popup_mouse(mouse, point, outcome) {
            return;
        }
        if self.handle_ctrl_link_activate(mouse, point, outcome) {
            return;
        }
        if self.visible_endpoint_notice.is_some()
            && mouse.kind == MouseEventKind::Down(MouseButton::Left)
            && contains(self.hits.notification_toast, point)
        {
            self.visible_endpoint_notice = None;
            outcome.repaint = true;
            return;
        }
        if self.overlay.is_none()
            && self.mode == ClientShellMode::Terminal
            && self
                .visible_notification
                .as_ref()
                .is_some_and(|notification| notification.event.pane_id.is_some())
            && mouse.kind == MouseEventKind::Down(MouseButton::Left)
            && contains(self.hits.notification_toast, point)
        {
            self.focus_visible_notification(outcome);
            return;
        }
        if self.handle_mobile_mouse(mouse, outcome) {
            return;
        }
        if mouse.kind == MouseEventKind::Drag(MouseButton::Left)
            && self.handle_chrome_drag_move(mouse, point, outcome)
        {
            return;
        }
        if mouse.kind == MouseEventKind::Up(MouseButton::Left)
            && self.handle_chrome_drag_release(mouse, point, outcome)
        {
            return;
        }
        if self.overlay.is_some() {
            self.handle_overlay_mouse(mouse, point, outcome);
            return;
        }
        if self.handle_selection_mouse(mouse, point, outcome) {
            return;
        }

        match mouse.kind {
            MouseEventKind::Down(MouseButton::Right) => {
                if !self.handle_pane_right_down(mouse, point, outcome) {
                    self.open_chrome_context_menu(mouse, point, outcome);
                }
            }
            MouseEventKind::ScrollUp | MouseEventKind::ScrollDown => {
                if !self.handle_chrome_scroll(mouse.kind, point, outcome) {
                    self.handle_pane_scroll(mouse, point, outcome);
                }
            }
            MouseEventKind::ScrollLeft | MouseEventKind::ScrollRight => {
                self.handle_pane_scroll(mouse, point, outcome);
            }
            MouseEventKind::Down(MouseButton::Left) => {
                if self.selection.take().is_some() {
                    outcome.repaint = true;
                }
                self.stop_selection_autoscroll();
                self.selection_highlight_clear_deadline = None;
                self.word_selection_gesture = None;
                let previous_pane_click = self.last_pane_click.take();
                self.workspace_press = None;
                self.tab_press = None;
                self.chrome_drag = None;
                if !self.handle_chrome_left_down(mouse, point, outcome) {
                    self.handle_pane_left_down(mouse, point, previous_pane_click, outcome);
                }
            }
            MouseEventKind::Down(MouseButton::Middle) => {
                self.handle_pane_middle_down(mouse, point, outcome);
            }
            MouseEventKind::Moved => {
                self.handle_pane_moved(mouse, point, outcome);
            }
            _ => {}
        }
    }
}
