//! Mouse routing for modal shell overlays (menus, settings, help, navigator, rename, confirm).

use super::list_scrollbar_top_offset;
use crate::client::shell::{
    contains, ClientChromeDrag, ClientHelpOverlay, ClientSettingsOverlay, ClientSettingsSection,
    ClientShellInput, ClientShellOverlay, ClientShellState,
};
use crossterm::event::{MouseButton, MouseEvent, MouseEventKind};
use ratatui::layout::Rect;

enum OverlayScrollbarClick {
    Drag(u16),
    Jump(usize),
}

fn overlay_scrollbar_click(
    metrics: crate::pane::ScrollMetrics,
    track: Rect,
    row: u16,
) -> OverlayScrollbarClick {
    match crate::ui::scrollbar_thumb_grab_offset(metrics, track, row) {
        Some(grab_row_offset) => OverlayScrollbarClick::Drag(grab_row_offset),
        None => OverlayScrollbarClick::Jump(list_scrollbar_top_offset(metrics, track, row, None)),
    }
}

impl ClientShellState {
    pub(super) fn handle_overlay_mouse(
        &mut self,
        mouse: MouseEvent,
        point: (u16, u16),
        outcome: &mut ClientShellInput,
    ) {
        match self.overlay {
            Some(ClientShellOverlay::GlobalMenu(_)) => {
                self.handle_global_menu_mouse(mouse, point, outcome);
            }
            Some(ClientShellOverlay::ContextMenu(_)) => {
                self.handle_context_menu_mouse(mouse, point, outcome);
            }
            Some(ClientShellOverlay::Settings(_)) => {
                self.handle_settings_overlay_mouse(mouse, point, outcome);
            }
            Some(ClientShellOverlay::Help(_)) => {
                self.handle_help_overlay_mouse(mouse, point, outcome);
            }
            Some(ClientShellOverlay::Navigator(_)) => {
                self.handle_navigator_overlay_mouse(mouse, point, outcome);
            }
            Some(_) => {
                self.handle_modal_dialog_mouse(mouse, point, outcome);
            }
            None => {}
        }
    }

    fn handle_global_menu_mouse(
        &mut self,
        mouse: MouseEvent,
        point: (u16, u16),
        outcome: &mut ClientShellInput,
    ) {
        let row_hit = self
            .hits
            .global_menu_rows
            .iter()
            .find(|(rect, _)| contains(*rect, point))
            .copied();
        match mouse.kind {
            MouseEventKind::Moved => {
                if let (Some((_, index)), Some(ClientShellOverlay::GlobalMenu(menu))) =
                    (row_hit, self.overlay.as_mut())
                {
                    menu.highlighted = index;
                    outcome.repaint = true;
                }
            }
            MouseEventKind::Down(MouseButton::Left) => {
                if contains(self.hits.global_launcher, point) {
                    self.toggle_global_menu();
                    outcome.repaint = true;
                } else if let Some((_, index)) = row_hit {
                    self.activate_global_menu_item(index, outcome);
                } else if !self.handle_fore_rsi_footer_click(point, outcome) {
                    self.overlay = None;
                    outcome.repaint = true;
                }
            }
            _ => {}
        }
    }

    fn handle_context_menu_mouse(
        &mut self,
        mouse: MouseEvent,
        point: (u16, u16),
        outcome: &mut ClientShellInput,
    ) {
        let row_hit = self
            .hits
            .context_menu_rows
            .iter()
            .find(|(rect, _)| contains(*rect, point))
            .copied();
        match mouse.kind {
            MouseEventKind::Moved => {
                if let (Some((_, index)), Some(ClientShellOverlay::ContextMenu(menu))) =
                    (row_hit, self.overlay.as_mut())
                {
                    menu.highlighted = index;
                    outcome.repaint = true;
                }
            }
            MouseEventKind::Down(MouseButton::Left) => {
                if let Some((_, index)) = row_hit {
                    self.activate_context_menu_item(index, outcome);
                } else if !self.handle_fore_rsi_footer_click(point, outcome) {
                    self.overlay = None;
                    outcome.repaint = true;
                }
            }
            _ => {}
        }
    }

    fn handle_settings_overlay_mouse(
        &mut self,
        mouse: MouseEvent,
        point: (u16, u16),
        outcome: &mut ClientShellInput,
    ) {
        if mouse.kind != MouseEventKind::Down(MouseButton::Left) {
            return;
        }
        if let Some((_, section)) = self
            .hits
            .settings_tabs
            .iter()
            .find(|(rect, _)| contains(*rect, point))
            .copied()
        {
            self.select_settings_section(section, outcome);
        } else if let Some((_, index)) = self
            .hits
            .settings_choices
            .iter()
            .find(|(rect, _)| contains(*rect, point))
            .copied()
        {
            self.select_settings_choice(index);
            let immediate = matches!(
                self.overlay,
                Some(ClientShellOverlay::Settings(ClientSettingsOverlay {
                    section: ClientSettingsSection::Indicators
                        | ClientSettingsSection::Sound
                        | ClientSettingsSection::Toast,
                    ..
                }))
            );
            if immediate {
                self.apply_settings_choice(outcome);
            }
            outcome.repaint = true;
        } else if contains(self.hits.overlay_primary, point) {
            self.apply_settings_choice(outcome);
        } else if contains(self.hits.overlay_cancel, point)
            || !contains(self.hits.settings_popup, point)
        {
            let installing = matches!(
                self.overlay,
                Some(ClientShellOverlay::Settings(ClientSettingsOverlay {
                    installing_integrations: true,
                    ..
                }))
            );
            if !installing {
                self.cancel_settings_overlay();
                outcome.repaint = true;
            }
        }
    }

    fn handle_help_overlay_mouse(
        &mut self,
        mouse: MouseEvent,
        point: (u16, u16),
        outcome: &mut ClientShellInput,
    ) {
        match mouse.kind {
            MouseEventKind::ScrollUp => {
                if let Some(ClientShellOverlay::Help(help)) = self.overlay.as_mut() {
                    let next = help.scroll.saturating_sub(3);
                    if next != help.scroll {
                        help.scroll = next;
                        outcome.repaint = true;
                    }
                }
            }
            MouseEventKind::ScrollDown => {
                if let Some(ClientShellOverlay::Help(help)) = self.overlay.as_mut() {
                    let next = help.scroll.saturating_add(3).min(self.hits.help_max_scroll);
                    if next != help.scroll {
                        help.scroll = next;
                        outcome.repaint = true;
                    }
                }
            }
            MouseEventKind::Down(MouseButton::Left) => {
                if contains(self.hits.help_scrollbar, point) {
                    if let Some(metrics) = self.hits.help_scroll_metrics {
                        match overlay_scrollbar_click(metrics, self.hits.help_scrollbar, mouse.row)
                        {
                            OverlayScrollbarClick::Drag(grab_row_offset) => {
                                self.chrome_drag =
                                    Some(ClientChromeDrag::HelpScrollbar { grab_row_offset });
                            }
                            OverlayScrollbarClick::Jump(top_offset) => {
                                if let Some(ClientShellOverlay::Help(help)) = self.overlay.as_mut()
                                {
                                    help.scroll = top_offset;
                                    outcome.repaint = true;
                                }
                            }
                        }
                    }
                } else if contains(self.hits.overlay_cancel, point) {
                    let search_focused = matches!(
                        self.overlay,
                        Some(ClientShellOverlay::Help(ClientHelpOverlay {
                            search_focused: true,
                            ..
                        }))
                    );
                    if search_focused {
                        if let Some(ClientShellOverlay::Help(help)) = self.overlay.as_mut() {
                            help.search_focused = false;
                            help.query.clear();
                            help.scroll = 0;
                        }
                    } else {
                        self.overlay = None;
                    }
                    outcome.repaint = true;
                } else if !contains(self.hits.help_popup, point) {
                    self.overlay = None;
                    outcome.repaint = true;
                }
            }
            _ => {}
        }
    }

    fn handle_navigator_overlay_mouse(
        &mut self,
        mouse: MouseEvent,
        point: (u16, u16),
        outcome: &mut ClientShellInput,
    ) {
        let row_hit = self
            .hits
            .navigator_rows
            .iter()
            .find(|(rect, _)| contains(*rect, point))
            .cloned();
        match mouse.kind {
            MouseEventKind::Moved => {
                if let Some((_, target)) = row_hit {
                    if let Some(ClientShellOverlay::Navigator(navigator)) = self.overlay.as_mut() {
                        navigator.selected = Some(target);
                    }
                    outcome.repaint = true;
                }
            }
            MouseEventKind::Down(MouseButton::Left) => {
                if contains(self.hits.navigator_scrollbar, point) {
                    if let Some(metrics) = self.hits.navigator_scroll_metrics {
                        match overlay_scrollbar_click(
                            metrics,
                            self.hits.navigator_scrollbar,
                            mouse.row,
                        ) {
                            OverlayScrollbarClick::Drag(grab_row_offset) => {
                                self.chrome_drag =
                                    Some(ClientChromeDrag::NavigatorScrollbar { grab_row_offset });
                            }
                            OverlayScrollbarClick::Jump(top_offset) => {
                                self.scroll_navigator_to(top_offset, metrics.viewport_rows);
                                outcome.repaint = true;
                            }
                        }
                    }
                } else if contains(self.hits.navigator_search, point) {
                    if let Some(ClientShellOverlay::Navigator(navigator)) = self.overlay.as_mut() {
                        navigator.search_focused = true;
                        navigator.filter = None;
                    }
                    outcome.repaint = true;
                } else if let Some((_, target)) = row_hit {
                    if let Some(ClientShellOverlay::Navigator(navigator)) = self.overlay.as_mut() {
                        navigator.selected = Some(target);
                    }
                    self.accept_navigator_selection(outcome);
                } else if !contains(self.hits.navigator_popup, point) {
                    self.overlay = None;
                    outcome.repaint = true;
                }
            }
            MouseEventKind::ScrollUp => {
                self.move_navigator_selection(-3);
                outcome.repaint = true;
            }
            MouseEventKind::ScrollDown => {
                self.move_navigator_selection(3);
                outcome.repaint = true;
            }
            _ => {}
        }
    }

    fn handle_modal_dialog_mouse(
        &mut self,
        mouse: MouseEvent,
        point: (u16, u16),
        outcome: &mut ClientShellInput,
    ) {
        if mouse.kind != MouseEventKind::Down(MouseButton::Left) {
            return;
        }
        if contains(self.hits.overlay_primary, point) {
            match self.overlay.as_ref() {
                Some(ClientShellOverlay::Rename(_)) => self.save_rename_overlay(outcome),
                Some(ClientShellOverlay::ConfirmClose(_)) => {
                    self.accept_close_confirmation(outcome);
                }
                _ => {}
            }
        } else if contains(self.hits.overlay_clear, point) {
            if let Some(ClientShellOverlay::Rename(rename)) = self.overlay.as_mut() {
                rename.input.clear();
                outcome.repaint = true;
            }
        } else {
            self.overlay = None;
            outcome.repaint = true;
        }
    }
}
