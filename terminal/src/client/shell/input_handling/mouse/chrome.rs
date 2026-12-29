//! Shell chrome hit-testing: ForeRSI sidebar/alert actions, left-click chrome controls,
//! chrome wheel scrolling, and right-click context menus.

use super::{list_scrollbar_top_offset, pane_scrollbar_offset};
use crate::client::shell::render::sidebar_fore_rsi;
use crate::client::shell::{
    contains, ClientChromeDrag, ClientShellInput, ClientShellMode, ClientShellOverlay,
    ClientShellState, ClientTabPress, ClientWorkspacePress,
};
use crossterm::event::{MouseEvent, MouseEventKind};
use ratatui::layout::Rect;

const DOUBLE_CLICK_INTERVAL: std::time::Duration = std::time::Duration::from_millis(350);

fn start_sidebar_scrollbar_drag(
    metrics: Option<crate::pane::ScrollMetrics>,
    track: Rect,
    row: u16,
    scroll: &mut usize,
    make_drag: impl FnOnce(u16) -> ClientChromeDrag,
    outcome: &mut ClientShellInput,
) -> Option<ClientChromeDrag> {
    let metrics = metrics?;
    if let Some(grab_row_offset) = crate::ui::scrollbar_thumb_grab_offset(metrics, track, row) {
        return Some(make_drag(grab_row_offset));
    }
    let thumb = crate::ui::scrollbar_thumb(metrics, track)?;
    let next = list_scrollbar_top_offset(metrics, track, row, None);
    if next != *scroll {
        *scroll = next;
        outcome.repaint = true;
    }
    Some(make_drag(thumb.len / 2))
}

impl ClientShellState {
    /// Dispatch clicks on the ForeRSI sidebar footer and global alert pills
    /// (`▶ Resume`, `Pause`, `Finish`, alert actions, `detach`, and `EN` / `中文` toggle).
    pub(super) fn handle_fore_rsi_footer_click(
        &mut self,
        point: (u16, u16),
        outcome: &mut ClientShellInput,
    ) -> bool {
        if contains(self.hits.sidebar_resume, point) {
            self.dismiss_context_menu();
            self.trigger_fore_rsi_workflow_resume();
            outcome.repaint = true;
            return true;
        }
        if contains(self.hits.sidebar_pause, point) {
            self.dismiss_context_menu();
            if let Some(ctrl) = self
                .snapshot
                .as_deref()
                .and_then(sidebar_fore_rsi::session_controls)
                .filter(|ctrl| ctrl.can_pause)
            {
                let session_dir = ctrl.session_dir.into_owned();
                if sidebar_fore_rsi::request_workflow_stop(&session_dir, false).is_err() {
                    self.set_localized_endpoint_error(
                        "无法触发工作流暂停",
                        "Cannot trigger workflow pause",
                    );
                }
            }
            outcome.repaint = true;
            return true;
        }
        if contains(self.hits.sidebar_finish, point) {
            self.dismiss_context_menu();
            if let Some(ctrl) = self
                .snapshot
                .as_deref()
                .and_then(sidebar_fore_rsi::session_controls)
                .filter(|ctrl| ctrl.can_finish)
            {
                let session_dir = ctrl.session_dir.into_owned();
                if sidebar_fore_rsi::arm_or_confirm_workflow_finish(&session_dir)
                    && sidebar_fore_rsi::request_workflow_stop(&session_dir, true).is_err()
                {
                    self.set_localized_endpoint_error(
                        "无法触发任务终止",
                        "Cannot trigger task termination",
                    );
                }
            }
            outcome.repaint = true;
            return true;
        }
        if contains(self.hits.fore_rsi_alert_resume, point) {
            self.dismiss_context_menu();
            let uses_view_req = self
                .snapshot
                .as_deref()
                .is_some_and(sidebar_fore_rsi::global_alert_uses_view_request);
            if uses_view_req {
                let alert_kind = self
                    .snapshot
                    .as_deref()
                    .and_then(sidebar_fore_rsi::active_alert_kind_token)
                    .unwrap_or("")
                    .to_owned();
                if let Some((_, root_dir)) = self
                    .snapshot
                    .as_deref()
                    .and_then(sidebar_fore_rsi::budget_button_target)
                    .map(|(pid, rdir)| (pid.to_owned(), rdir.into_owned()))
                {
                    if sidebar_fore_rsi::request_fore_rsi_resume_alert(&root_dir, &alert_kind)
                        .is_err()
                    {
                        self.set_localized_endpoint_error(
                            "无法触发工作流恢复运行",
                            "Cannot trigger workflow resume",
                        );
                    }
                }
            } else {
                self.trigger_fore_rsi_workflow_resume();
            }
            outcome.repaint = true;
            return true;
        }
        if contains(self.hits.fore_rsi_alert_detail, point) {
            self.dismiss_context_menu();
            self.open_fore_rsi_budget_target(
                outcome,
                sidebar_fore_rsi::request_fore_rsi_open_alert_detail,
                "无法打开异常与暂停详情",
                "Cannot open pause & fault details",
            );
            outcome.repaint = true;
            return true;
        }
        if contains(self.hits.sidebar_budget, point)
            || contains(self.hits.fore_rsi_alert_budget, point)
        {
            self.dismiss_context_menu();
            self.open_fore_rsi_budget_target(
                outcome,
                sidebar_fore_rsi::request_fore_rsi_open_budget,
                "无法打开账号与预算设置",
                "Cannot open accounts & budgets dialog",
            );
            outcome.repaint = true;
            return true;
        }
        if contains(self.hits.sidebar_detach, point) {
            self.overlay = None;
            self.record_binding(
                crate::input::KeybindMatch::Action(crate::input::KeybindAction::Detach),
                outcome,
            );
            outcome.repaint = true;
            return true;
        }
        if contains(self.hits.language_toggle, point) {
            self.dismiss_context_menu();
            match sidebar_fore_rsi::toggle_ui_language() {
                Ok(is_zh) => {
                    self.fore_rsi_language_is_zh = is_zh;
                }
                Err(_) => {
                    self.set_localized_endpoint_error(
                        "无法保存界面语言",
                        "Cannot save interface language",
                    );
                }
            }
            outcome.repaint = true;
            return true;
        }
        false
    }

    pub(super) fn open_chrome_context_menu(
        &mut self,
        mouse: MouseEvent,
        point: (u16, u16),
        outcome: &mut ClientShellInput,
    ) {
        if !self.config.mouse_capture {
            return;
        }
        let workspace_id = (!self.sidebar_collapsed)
            .then(|| self.active_endpoint_workspace_at(point))
            .flatten();
        if let Some(workspace_id) = workspace_id {
            self.open_workspace_context_menu(workspace_id, mouse.column, mouse.row);
            outcome.repaint = true;
            return;
        }
        let tab_id = self
            .hits
            .tabs
            .iter()
            .find(|(rect, _)| contains(*rect, point))
            .map(|(_, tab_id)| tab_id.clone());
        if let Some(tab_id) = tab_id {
            self.open_tab_context_menu(tab_id, mouse.column, mouse.row);
            outcome.repaint = true;
            return;
        }
        let pane_id = self
            .hits
            .panes
            .iter()
            .find(|hit| contains(hit.rect, point))
            .map(|hit| hit.pane_id.clone());
        if let Some(pane_id) = pane_id {
            self.open_pane_context_menu(pane_id, mouse.column, mouse.row);
            outcome.repaint = true;
        }
    }

    pub(super) fn handle_chrome_scroll(
        &mut self,
        kind: MouseEventKind,
        point: (u16, u16),
        outcome: &mut ClientShellInput,
    ) -> bool {
        let up = kind == MouseEventKind::ScrollUp;
        if self.point_in_tab_bar(point) {
            let action = if up {
                crate::input::KeybindAction::PreviousTab
            } else {
                crate::input::KeybindAction::NextTab
            };
            self.record_binding(crate::input::KeybindMatch::Action(action), outcome);
            return true;
        }
        if contains(self.hits.agent_body, point) {
            let next = if up {
                self.agent_scroll.saturating_sub(1)
            } else {
                self.agent_scroll
                    .saturating_add(1)
                    .min(self.hits.agent_max_scroll)
            };
            if next != self.agent_scroll {
                self.agent_scroll = next;
                outcome.repaint = true;
            }
            return true;
        }
        if contains(self.hits.workspace_body, point) {
            let next = if up {
                self.workspace_scroll.saturating_sub(1)
            } else {
                self.workspace_scroll
                    .saturating_add(1)
                    .min(self.hits.workspace_max_scroll)
            };
            if next != self.workspace_scroll {
                self.workspace_scroll = next;
                outcome.repaint = true;
            }
            return true;
        }
        false
    }

    pub(super) fn handle_chrome_left_down(
        &mut self,
        mouse: MouseEvent,
        point: (u16, u16),
        outcome: &mut ClientShellInput,
    ) -> bool {
        // The toggle is painted over the agent scrollbar's last cell.
        if contains(self.hits.sidebar_toggle, point) {
            self.sidebar_collapsed = !self.sidebar_collapsed;
            self.sidebar_collapsed_manual = true;
            self.invalidate_pane_surface();
            outcome.repaint = true;
            outcome.resize = true;
            self.persist_chrome_preferences(outcome);
            return true;
        }
        if contains(self.hits.sidebar_divider, point) {
            let now = std::time::Instant::now();
            let double_click = self
                .last_sidebar_divider_click
                .is_some_and(|last| now.duration_since(last) <= DOUBLE_CLICK_INTERVAL);
            self.last_sidebar_divider_click = Some(now);
            if double_click {
                self.sidebar_width = self.config.sidebar_width;
                self.sidebar_width_manual = false;
                self.invalidate_pane_surface();
                outcome.repaint = true;
                outcome.resize = true;
                self.persist_chrome_preferences(outcome);
            } else {
                self.chrome_drag = Some(ClientChromeDrag::SidebarWidth);
                self.set_sidebar_width_from_column(mouse.column, outcome);
            }
            return true;
        }
        if contains(self.hits.sidebar_section_divider, point) {
            self.chrome_drag = Some(ClientChromeDrag::SidebarSection);
            self.set_sidebar_section_from_row(mouse.row, outcome);
            return true;
        }
        if contains(self.hits.workspace_scrollbar, point) {
            self.chrome_drag = start_sidebar_scrollbar_drag(
                self.hits.workspace_scroll_metrics,
                self.hits.workspace_scrollbar,
                mouse.row,
                &mut self.workspace_scroll,
                |grab_row_offset| ClientChromeDrag::WorkspaceScrollbar { grab_row_offset },
                outcome,
            );
            return true;
        }
        if contains(self.hits.agent_scrollbar, point) {
            self.chrome_drag = start_sidebar_scrollbar_drag(
                self.hits.agent_scroll_metrics,
                self.hits.agent_scrollbar,
                mouse.row,
                &mut self.agent_scroll,
                |grab_row_offset| ClientChromeDrag::AgentScrollbar { grab_row_offset },
                outcome,
            );
            return true;
        }
        if contains(self.hits.agent_sort_toggle, point) {
            self.config.agent_panel_sort = match self.config.agent_panel_sort {
                crate::config::AgentPanelSortConfig::Spaces => {
                    crate::config::AgentPanelSortConfig::Priority
                }
                crate::config::AgentPanelSortConfig::Priority => {
                    crate::config::AgentPanelSortConfig::Spaces
                }
            };
            self.agent_panel_sort_manual = true;
            self.agent_scroll = 0;
            self.persist_chrome_preferences(outcome);
            outcome.repaint = true;
            return true;
        }
        if self.handle_endpoint_machine_click(point, outcome) {
            return true;
        }
        if contains(self.hits.global_launcher, point) {
            self.toggle_global_menu();
            outcome.repaint = true;
            return true;
        }
        if self.handle_fore_rsi_footer_click(point, outcome) {
            return true;
        }
        if contains(self.hits.new_workspace, point) {
            self.record_binding(
                crate::input::KeybindMatch::Action(crate::input::KeybindAction::NewWorkspace),
                outcome,
            );
            return true;
        }
        if contains(self.hits.new_tab, point) || contains(self.hits.sidebar_new_terminal, point) {
            self.record_binding(
                crate::input::KeybindMatch::Action(crate::input::KeybindAction::NewTab),
                outcome,
            );
            return true;
        }
        if contains(self.hits.tab_scroll_left, point) {
            self.tab_scroll = self.tab_scroll.saturating_sub(1);
            outcome.repaint = true;
            return true;
        }
        if contains(self.hits.tab_scroll_right, point) {
            let tab_count = self
                .snapshot
                .as_deref()
                .and_then(|snapshot| {
                    snapshot.focused_workspace_id.as_deref().map(|id| {
                        snapshot
                            .tabs
                            .iter()
                            .filter(|tab| tab.workspace_id == id)
                            .count()
                    })
                })
                .unwrap_or(0);
            self.tab_scroll = self
                .tab_scroll
                .saturating_add(1)
                .min(tab_count.saturating_sub(1));
            outcome.repaint = true;
            return true;
        }
        let group_toggle = self.hits.workspaces.iter().find_map(|hit| {
            let (rect, key) = hit.group_toggle.as_ref()?;
            contains(*rect, point).then(|| (hit.endpoint_id.clone(), key.clone()))
        });
        if let Some((endpoint_id, key)) = group_toggle {
            self.toggle_collapsed_group(&endpoint_id, key);
            outcome.repaint = true;
            self.persist_chrome_preferences(outcome);
            return true;
        }
        let workspace_press = self
            .hits
            .workspaces
            .iter()
            .find(|hit| contains(hit.rect, point))
            .map(|hit| ClientWorkspacePress {
                endpoint_id: hit.endpoint_id.clone(),
                workspace_id: hit.workspace_id.clone(),
                start_column: mouse.column,
                start_row: mouse.row,
            });
        if let Some(workspace_press) = workspace_press {
            self.workspace_press = Some(workspace_press);
            return true;
        }
        let tab_press = self
            .config
            .mouse_capture
            .then(|| {
                self.hits
                    .tabs
                    .iter()
                    .find(|(rect, _)| contains(*rect, point))
                    .and_then(|(_, tab_id)| {
                        let tab = self
                            .snapshot
                            .as_deref()?
                            .tabs
                            .iter()
                            .find(|tab| tab.tab_id == *tab_id)?;
                        Some(ClientTabPress {
                            tab_id: tab.tab_id.clone(),
                            workspace_id: tab.workspace_id.clone(),
                            start_column: mouse.column,
                            start_row: mouse.row,
                        })
                    })
            })
            .flatten();
        if let Some(tab_press) = tab_press {
            self.tab_press = Some(tab_press);
            return true;
        }
        if self.handle_endpoint_agent_click(point, outcome) {
            return true;
        }
        if let Some(toggle) = self
            .hits
            .fore_rsi_inner_toggles
            .iter()
            .find(|hit| contains(hit.rect, point))
            .cloned()
        {
            sidebar_fore_rsi::toggle_inner_session_expanded(
                &mut self.collapsed_groups,
                &toggle.inner_session,
                toggle.default_open,
            );
            outcome.repaint = true;
            return true;
        }
        if let Some(sw) = self
            .hits
            .fore_rsi_view_switches
            .iter()
            .find(|hit| contains(hit.rect, point))
            .cloned()
        {
            if let Some(inner) = sw.inner_session.as_deref() {
                sidebar_fore_rsi::expand_inner_session(
                    &mut self.collapsed_groups,
                    inner,
                    sw.default_open,
                );
            }
            let _ = sidebar_fore_rsi::request_fore_rsi_view_switch(
                &sw.root_session_dir,
                sw.inner_session.as_deref(),
            );
            self.focus_pane(sw.progress_pane_id, outcome);
            outcome.repaint = true;
            return true;
        }
        let agent_pane_id = self
            .hits
            .agents
            .iter()
            .find(|(rect, _)| contains(*rect, point))
            .map(|(_, pane_id)| pane_id.clone());
        if let Some(pane_id) = agent_pane_id {
            self.focus_pane(pane_id, outcome);
            return true;
        }
        let scrollbar_hit = self
            .hits
            .panes
            .iter()
            .find(|hit| {
                hit.scrollbar_rect.is_some_and(|rect| contains(rect, point))
                    && hit
                        .scroll
                        .is_some_and(|metrics| metrics.max_offset_from_bottom > 0)
            })
            .cloned();
        if let Some(hit) = scrollbar_hit {
            self.mode = ClientShellMode::Terminal;
            self.focus_pane(hit.pane_id.clone(), outcome);
            let (Some(track), Some(metrics)) = (hit.scrollbar_rect, hit.scroll) else {
                return true;
            };
            if let Some(grab_row_offset) =
                crate::ui::scrollbar_thumb_grab_offset(metrics, track, mouse.row)
            {
                self.chrome_drag = Some(ClientChromeDrag::PaneScrollbar {
                    hit,
                    grab_row_offset,
                    last_sent_offset: None,
                    last_sent_at: None,
                });
            } else if let (Some(thumb), Some(offset)) = (
                crate::ui::scrollbar_thumb(metrics, track),
                pane_scrollbar_offset(&hit, mouse.row, None),
            ) {
                self.push_pane_scroll_offset(hit.pane_id.clone(), offset, outcome);
                self.chrome_drag = Some(ClientChromeDrag::PaneScrollbar {
                    hit,
                    grab_row_offset: thumb.len / 2,
                    last_sent_offset: Some(offset),
                    last_sent_at: Some(std::time::Instant::now()),
                });
            }
            return true;
        }
        let split_hit = self
            .hits
            .pane_splits
            .iter()
            .find(|hit| contains(hit.hit_rect, point))
            .cloned();
        if let Some(hit) = split_hit {
            let Some(tab_id) = self
                .snapshot
                .as_deref()
                .and_then(|snapshot| snapshot.focused_tab_id.clone())
            else {
                return true;
            };
            let pointer = match hit.direction {
                crate::protocol::PaneSurfaceSplitDirection::Horizontal => mouse.column,
                crate::protocol::PaneSurfaceSplitDirection::Vertical => mouse.row,
            };
            self.chrome_drag = Some(ClientChromeDrag::PaneSplit {
                grab_offset: i32::from(hit.pos) - i32::from(pointer),
                last_sent_ratio: None,
                last_sent_at: None,
                hit,
                tab_id,
            });
            return true;
        }
        false
    }

    fn dismiss_context_menu(&mut self) {
        if matches!(self.overlay, Some(ClientShellOverlay::ContextMenu(_))) {
            self.overlay = None;
        }
    }

    fn set_localized_endpoint_error(&mut self, zh: &'static str, en: &'static str) {
        self.set_endpoint_error(if sidebar_fore_rsi::ui_language_is_chinese() {
            zh
        } else {
            en
        });
    }

    fn trigger_fore_rsi_workflow_resume(&mut self) {
        if let Some(session_dir) = self
            .snapshot
            .as_deref()
            .and_then(sidebar_fore_rsi::resumable_session_dir)
            .map(std::borrow::Cow::into_owned)
        {
            if sidebar_fore_rsi::request_workflow_resume(&session_dir).is_err() {
                self.set_localized_endpoint_error(
                    "无法触发工作流恢复运行",
                    "Cannot trigger workflow resume",
                );
            }
        }
    }

    fn open_fore_rsi_budget_target<E>(
        &mut self,
        outcome: &mut ClientShellInput,
        request: impl FnOnce(&str) -> Result<(), E>,
        zh_error: &'static str,
        en_error: &'static str,
    ) {
        if let Some((pane_id, root_dir)) = self
            .snapshot
            .as_deref()
            .and_then(sidebar_fore_rsi::budget_button_target)
            .map(|(pid, rdir)| (pid.to_owned(), rdir.into_owned()))
        {
            if request(&root_dir).is_err() {
                self.set_localized_endpoint_error(zh_error, en_error);
            } else {
                self.focus_pane(pane_id, outcome);
            }
        }
    }

    fn point_in_tab_bar(&self, point: (u16, u16)) -> bool {
        self.hits
            .tabs
            .iter()
            .any(|(rect, _)| contains(*rect, point))
            || contains(self.hits.tab_scroll_left, point)
            || contains(self.hits.tab_scroll_right, point)
            || contains(self.hits.new_tab, point)
    }
}
