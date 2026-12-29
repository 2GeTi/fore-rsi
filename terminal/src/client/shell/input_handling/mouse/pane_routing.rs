//! Pane/popup mouse protocol routing, active mouse gesture tracking, hover deduplication,
//! Ctrl+click link activation, right-click passthrough, and pane scroll IPC queueing.

use super::{clamped_pane_cell, relative_pane_cell};
use crate::client::shell::{
    contains, push_target_event, ClientInputTarget, ClientPaneClick, ClientPaneMouseGesture,
    ClientShellEndpointError, ClientShellInput, ClientShellMode, ClientShellState, PaneHit,
    PendingEndpointKind,
};
use crate::protocol::{
    ClientMouseButton, ClientMouseGeometry, ClientMouseKind, ClientMousePosition,
    ClientPaneInputEvent,
};
use crossterm::event::{KeyModifiers, MouseButton, MouseEvent, MouseEventKind};

impl ClientShellState {
    pub(in crate::client::shell::input_handling) fn push_pane_scroll_offset(
        &mut self,
        pane_id: String,
        offset_from_bottom: usize,
        outcome: &mut ClientShellInput,
    ) {
        self.pane_scroll_targets
            .insert(pane_id.clone(), offset_from_bottom);
        if self.pane_scroll_in_flight.contains_key(&pane_id) {
            self.pane_scroll_queued.insert(pane_id, offset_from_bottom);
            return;
        }
        self.dispatch_pane_scroll_offset(pane_id, offset_from_bottom, outcome);
    }

    pub(in crate::client::shell) fn complete_pane_scroll(
        &mut self,
        pane_id: String,
        serial: u64,
        result: Result<crate::api::types::ResponseResult, ClientShellEndpointError>,
        outcome: &mut ClientShellInput,
    ) -> bool {
        if self.pane_scroll_in_flight.get(&pane_id).copied() != Some(serial) {
            return false;
        }
        self.pane_scroll_in_flight.remove(&pane_id);
        let repaint = match result {
            Ok(crate::api::types::ResponseResult::PaneInfo { pane }) if pane.pane_id == pane_id => {
                if let Some(scroll) = pane.scroll {
                    if self.pane_scroll_targets.contains_key(&pane_id) {
                        self.pane_scroll_targets.insert(
                            pane_id.clone(),
                            usize::try_from(scroll.offset_from_bottom).unwrap_or(usize::MAX),
                        );
                    }
                }
                false
            }
            Ok(_) => {
                self.pane_scroll_queued.remove(&pane_id);
                self.pane_scroll_targets.remove(&pane_id);
                self.set_endpoint_error("endpoint returned an unexpected pane-scroll result");
                true
            }
            Err(_) => {
                self.pane_scroll_queued.remove(&pane_id);
                self.pane_scroll_targets.remove(&pane_id);
                true
            }
        };
        if let Some(offset) = self.pane_scroll_queued.remove(&pane_id) {
            self.dispatch_pane_scroll_offset(pane_id, offset, outcome);
        }
        repaint
    }

    pub(super) fn handle_active_pane_mouse_gesture(
        &mut self,
        mouse: MouseEvent,
        outcome: &mut ClientShellInput,
    ) -> bool {
        let Some(gesture) = self.pane_mouse_gesture.as_ref() else {
            return false;
        };
        let gesture_event = matches!(
            mouse.kind,
            MouseEventKind::Drag(button) | MouseEventKind::Up(button) if button == gesture.button
        );
        if gesture_event {
            let button = gesture.button;
            let modifiers = mouse.modifiers.difference(gesture.stripped_modifiers);
            let hit = if gesture.hit.popup {
                self.hits
                    .popup
                    .as_ref()
                    .filter(|hit| hit.pane_id == gesture.hit.pane_id)
                    .cloned()
            } else {
                self.hits
                    .panes
                    .iter()
                    .find(|hit| hit.pane_id == gesture.hit.pane_id)
                    .cloned()
            }
            .unwrap_or_else(|| gesture.hit.clone());
            let position = self.pane_mouse_position(&hit, mouse);
            let skip_duplicate_cell_drag = matches!(mouse.kind, MouseEventKind::Drag(_))
                && matches!(position, ClientMousePosition::Cell { .. })
                && position == gesture.last_position
                && modifiers
                    == gesture
                        .last_event
                        .modifiers
                        .difference(gesture.stripped_modifiers);
            if let Some(gesture) = self.pane_mouse_gesture.as_mut() {
                gesture.last_event = mouse;
                gesture.last_position = position;
            }
            if !skip_duplicate_cell_drag {
                if let Some(kind) = ClientMouseKind::from_crossterm(mouse.kind) {
                    self.push_pane_mouse_raw(&hit, kind, position, modifiers, outcome);
                }
            }
            if mouse.kind == MouseEventKind::Up(button) {
                self.pane_mouse_gesture = None;
            }
            return true;
        }
        matches!(
            mouse.kind,
            MouseEventKind::Down(_) | MouseEventKind::Drag(_) | MouseEventKind::Up(_)
        )
    }

    pub(super) fn handle_popup_mouse(
        &mut self,
        mouse: MouseEvent,
        point: (u16, u16),
        outcome: &mut ClientShellInput,
    ) -> bool {
        if self.popup_pending {
            return true;
        }
        if let Some(hit) = self.hits.popup.clone() {
            if contains(hit.inner_rect, point) {
                match mouse.kind {
                    MouseEventKind::Down(button) => {
                        self.push_pane_mouse_event(&hit, mouse, mouse.modifiers, outcome);
                        if hit.mouse_reporting {
                            self.record_pane_mouse_gesture(
                                hit,
                                mouse,
                                button,
                                KeyModifiers::empty(),
                            );
                        }
                    }
                    MouseEventKind::Moved if hit.mouse_reporting => {
                        self.push_pane_hover_event(&hit, mouse, outcome);
                    }
                    MouseEventKind::Moved => {
                        self.last_pane_hover = None;
                    }
                    MouseEventKind::ScrollUp
                    | MouseEventKind::ScrollDown
                    | MouseEventKind::ScrollLeft
                    | MouseEventKind::ScrollRight => {
                        self.push_pane_mouse_event(&hit, mouse, mouse.modifiers, outcome);
                    }
                    MouseEventKind::Up(_) | MouseEventKind::Drag(_) => {}
                }
            } else if mouse.kind == MouseEventKind::Moved {
                self.last_pane_hover = None;
            }
            return true;
        }
        self.popup_terminal_id.is_some()
    }

    pub(super) fn handle_ctrl_link_activate(
        &mut self,
        mouse: MouseEvent,
        point: (u16, u16),
        outcome: &mut ClientShellInput,
    ) -> bool {
        if !(self.config.mouse_capture
            && !self.replaying_url_click
            && self.overlay.is_none()
            && self.mode == ClientShellMode::Terminal
            && mouse.kind == MouseEventKind::Down(MouseButton::Left)
            && mouse.modifiers.contains(KeyModifiers::CONTROL))
        {
            return false;
        }
        let Some(hit) = self
            .hits
            .panes
            .iter()
            .find(|hit| contains(hit.inner_rect, point))
            .cloned()
        else {
            return false;
        };
        let (col, viewport_row) = relative_pane_cell(hit.inner_rect, mouse.column, mouse.row);
        let content_revision = self
            .pane_surface
            .as_ref()
            .and_then(|surface| {
                surface
                    .panes
                    .iter()
                    .find(|pane| pane.pane_id == hit.pane_id)
            })
            .map(|pane| pane.content_revision);
        self.last_pane_click = None;
        let pane_id = hit.pane_id.clone();
        self.push_endpoint_method_with_kind(
            crate::api::types::Method::PaneLinkActivate(
                crate::api::types::PaneLinkActivateParams {
                    pane_id: pane_id.clone(),
                    viewport_row,
                    col,
                    content_revision,
                    offset_from_bottom: hit.scroll.map(|metrics| metrics.offset_from_bottom as u64),
                },
            ),
            PendingEndpointKind::PaneLinkActivate {
                pane_id,
                inner_rect: hit.inner_rect,
                fallback_events: vec![mouse],
            },
            outcome,
        );
        true
    }

    pub(super) fn handle_pane_right_down(
        &mut self,
        mouse: MouseEvent,
        point: (u16, u16),
        outcome: &mut ClientShellInput,
    ) -> bool {
        let Some(hit) = self
            .hits
            .panes
            .iter()
            .find(|hit| contains(hit.inner_rect, point))
            .cloned()
        else {
            return false;
        };
        let pane_owns_right_click = self
            .snapshot
            .as_deref()
            .and_then(|snapshot| {
                snapshot
                    .panes
                    .iter()
                    .find(|pane| pane.pane_id == hit.pane_id)
            })
            .is_some_and(|pane| pane.right_click_passthrough)
            && mouse.modifiers.is_empty();
        let configured_modifiers = self
            .config
            .right_click_passthrough_modifiers
            .filter(|modifiers| *modifiers == mouse.modifiers);
        if !(hit.mouse_reporting && (pane_owns_right_click || configured_modifiers.is_some())) {
            return false;
        }
        let stripped_modifiers = configured_modifiers.unwrap_or(KeyModifiers::empty());
        self.push_pane_mouse_event(
            &hit,
            mouse,
            mouse.modifiers.difference(stripped_modifiers),
            outcome,
        );
        self.focus_pane(hit.pane_id.clone(), outcome);
        self.record_pane_mouse_gesture(hit, mouse, MouseButton::Right, stripped_modifiers);
        true
    }

    pub(super) fn handle_pane_left_down(
        &mut self,
        mouse: MouseEvent,
        point: (u16, u16),
        previous_pane_click: Option<ClientPaneClick>,
        outcome: &mut ClientShellInput,
    ) {
        let Some(hit) = self
            .hits
            .panes
            .iter()
            .find(|hit| contains(hit.rect, point))
            .cloned()
        else {
            return;
        };
        if hit.mouse_reporting
            && !mouse.modifiers.contains(KeyModifiers::SHIFT)
            && contains(hit.inner_rect, point)
        {
            self.push_pane_mouse_event(&hit, mouse, mouse.modifiers, outcome);
            self.record_pane_mouse_gesture(
                hit.clone(),
                mouse,
                MouseButton::Left,
                KeyModifiers::empty(),
            );
        } else if contains(hit.inner_rect, point) {
            self.start_pane_selection_click(&hit, mouse, previous_pane_click, outcome);
        }
        self.focus_pane(hit.pane_id, outcome);
    }

    pub(super) fn handle_pane_middle_down(
        &mut self,
        mouse: MouseEvent,
        point: (u16, u16),
        outcome: &mut ClientShellInput,
    ) {
        let Some(hit) = self
            .hits
            .panes
            .iter()
            .find(|hit| contains(hit.inner_rect, point) && hit.mouse_reporting)
            .cloned()
        else {
            return;
        };
        self.push_pane_mouse_event(&hit, mouse, mouse.modifiers, outcome);
        self.record_pane_mouse_gesture(hit, mouse, MouseButton::Middle, KeyModifiers::empty());
    }

    pub(super) fn handle_pane_moved(
        &mut self,
        mouse: MouseEvent,
        point: (u16, u16),
        outcome: &mut ClientShellInput,
    ) {
        if let Some(hit) = self
            .hits
            .panes
            .iter()
            .find(|hit| contains(hit.inner_rect, point) && hit.mouse_reporting)
            .cloned()
        {
            self.push_pane_hover_event(&hit, mouse, outcome);
        } else {
            self.last_pane_hover = None;
        }
    }

    pub(super) fn handle_pane_scroll(
        &mut self,
        mouse: MouseEvent,
        point: (u16, u16),
        outcome: &mut ClientShellInput,
    ) {
        let Some(hit) = self
            .hits
            .panes
            .iter()
            .find(|hit| {
                contains(hit.inner_rect, point)
                    || hit
                        .scrollbar_rect
                        .is_some_and(|track| contains(track, point))
            })
            .cloned()
        else {
            return;
        };
        if self.focused_pane_id().as_deref() != Some(hit.pane_id.as_str()) {
            self.focus_pane(hit.pane_id.clone(), outcome);
        }
        self.push_pane_mouse_event(&hit, mouse, mouse.modifiers, outcome);
    }

    pub(in crate::client::shell::input_handling) fn release_pane_mouse_gesture(
        &mut self,
        outcome: &mut ClientShellInput,
    ) {
        let Some(gesture) = self.pane_mouse_gesture.take() else {
            return;
        };
        let modifiers = gesture
            .last_event
            .modifiers
            .difference(gesture.stripped_modifiers);
        self.push_pane_mouse_raw(
            &gesture.hit,
            ClientMouseKind::Up(ClientMouseButton::from_crossterm(gesture.button)),
            gesture.last_position,
            modifiers,
            outcome,
        );
    }

    pub(super) fn push_pane_mouse_event(
        &self,
        hit: &PaneHit,
        mouse: MouseEvent,
        modifiers: KeyModifiers,
        outcome: &mut ClientShellInput,
    ) {
        let Some(kind) = ClientMouseKind::from_crossterm(mouse.kind) else {
            return;
        };
        let position = self.pane_mouse_position(hit, mouse);
        self.push_pane_mouse_raw(hit, kind, position, modifiers, outcome);
    }

    fn dispatch_pane_scroll_offset(
        &mut self,
        pane_id: String,
        offset_from_bottom: usize,
        outcome: &mut ClientShellInput,
    ) {
        if self.snapshot.is_none() {
            return;
        }
        self.next_scroll_serial = self.next_scroll_serial.saturating_add(1);
        let serial = self.next_scroll_serial;
        self.pane_scroll_targets
            .insert(pane_id.clone(), offset_from_bottom);
        self.pane_scroll_in_flight.insert(pane_id.clone(), serial);
        if !self.push_endpoint_method_with_kind(
            crate::api::types::Method::PaneScroll(crate::api::types::PaneScrollParams {
                pane_id: pane_id.clone(),
                offset_from_bottom: offset_from_bottom as u64,
            }),
            PendingEndpointKind::PaneScroll {
                pane_id: pane_id.clone(),
                serial,
            },
            outcome,
        ) {
            self.pane_scroll_targets.remove(&pane_id);
            self.pane_scroll_in_flight.remove(&pane_id);
        }
    }

    fn record_pane_mouse_gesture(
        &mut self,
        hit: PaneHit,
        mouse: MouseEvent,
        button: MouseButton,
        stripped_modifiers: KeyModifiers,
    ) {
        let last_position = self.pane_mouse_position(&hit, mouse);
        self.pane_mouse_gesture = Some(ClientPaneMouseGesture {
            last_position,
            hit,
            button,
            stripped_modifiers,
            last_event: mouse,
        });
    }

    fn pane_mouse_position(&self, hit: &PaneHit, mouse: MouseEvent) -> ClientMousePosition {
        let (clamped_col, clamped_row) = clamped_pane_cell(hit.inner_rect, mouse.column, mouse.row);
        let cell = ClientMousePosition::Cell {
            column: clamped_col,
            row: clamped_row,
        };
        if hit.sgr_pixel_mouse && hit.pixel_width > 0 && hit.pixel_height > 0 {
            self.host_mouse_pixels
                .and_then(|pixels| {
                    pixels
                        .pane_position(hit.inner_rect, hit.pixel_width, hit.pixel_height)
                        .and_then(|position| match position {
                            crate::input::mouse::Position::Pixels { x, y } => {
                                Some(ClientMousePosition::Pixels {
                                    x,
                                    y,
                                    column: clamped_col,
                                    row: clamped_row,
                                })
                            }
                            crate::input::mouse::Position::Cell { .. } => None,
                        })
                })
                .unwrap_or(cell)
        } else {
            cell
        }
    }

    fn push_pane_hover_event(
        &mut self,
        hit: &PaneHit,
        mouse: MouseEvent,
        outcome: &mut ClientShellInput,
    ) {
        let position = self.pane_mouse_position(hit, mouse);
        if let ClientMousePosition::Cell { column, row } = position {
            let key = (
                hit.popup,
                hit.pane_id.clone(),
                column,
                row,
                mouse.modifiers.bits(),
            );
            if self.last_pane_hover.as_ref() == Some(&key) {
                return;
            }
            self.last_pane_hover = Some(key);
        } else {
            self.last_pane_hover = None;
        }
        self.push_pane_mouse_raw(
            hit,
            ClientMouseKind::Moved,
            position,
            mouse.modifiers,
            outcome,
        );
    }

    fn push_pane_mouse_raw(
        &self,
        hit: &PaneHit,
        kind: ClientMouseKind,
        position: ClientMousePosition,
        modifiers: KeyModifiers,
        outcome: &mut ClientShellInput,
    ) {
        let geometry =
            matches!(position, ClientMousePosition::Pixels { .. }).then_some(ClientMouseGeometry {
                cols: hit.inner_rect.width,
                rows: hit.inner_rect.height,
                width_px: hit.pixel_width,
                height_px: hit.pixel_height,
            });
        let target = if hit.popup {
            ClientInputTarget::Popup(hit.pane_id.clone())
        } else {
            ClientInputTarget::Pane(hit.pane_id.clone())
        };
        push_target_event(
            target,
            ClientPaneInputEvent::Mouse {
                kind,
                position,
                geometry,
                modifiers: modifiers.bits(),
                lines: self.config.mouse_scroll_lines.min(u16::MAX as usize) as u16,
            },
            outcome,
        );
    }
}
