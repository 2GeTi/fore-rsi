// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the Herdr and ForeRSI projects

//! Workspace, workflow-group, and pane navigation for the ForeRSI terminal.
//!
//! The workflow supplies group metadata; this client only arranges existing panes.
//! A progress view is an ordinary pane, so selecting it uses the same focus path
//! as selecting an agent.

mod chrome;
mod controls;
mod draw;
mod graphics;
mod layout;
mod mobile;
mod tree;

pub(in crate::client::shell) use chrome::{
    global_alert_uses_view_request, has_non_progress_global_alert, render_fore_rsi_global_alert_bar,
};
#[cfg(test)]
pub(in crate::client::shell) use controls::with_test_ui_language_path;
pub(in crate::client::shell) use controls::{
    active_alert_kind_token, arm_or_confirm_workflow_finish, budget_button_target,
    expand_inner_session, expire_optimistic_deadlines, has_active_workflow_agents,
    has_workflow_agent_panes, next_optimistic_deadline, progress_pane,
    request_fore_rsi_open_alert_detail, request_fore_rsi_open_budget,
    request_fore_rsi_resume_alert, request_fore_rsi_view_switch, request_workflow_resume,
    request_workflow_stop, resumable_session_dir, session_controls, toggle_inner_session_expanded,
    toggle_ui_language, ui_language_is_chinese, workflow_workspace_id,
};
pub(super) use draw::render_progress_shortcuts;
pub(in crate::client::shell) use draw::{render_endpoint_sidebar, render_sidebar};
pub(in crate::client::shell) use graphics::{
    brand_logo_placement, charts_overlay_blocks_surface_patch, charts_overlay_changed_on_disk,
    sync_and_collect_chart_placements,
};
pub(in crate::client::shell) use mobile::{
    collect_fore_rsi_mobile_rows, fore_rsi_mobile_attention_color, render_fore_rsi_mobile_summary,
};
pub(in crate::client::shell) use tree::reveal_endpoint_pane;
