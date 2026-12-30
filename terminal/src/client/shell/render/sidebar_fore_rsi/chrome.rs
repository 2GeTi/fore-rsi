// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the Herdr and ForeRSI projects

//! ForeRSI sidebar bottom chrome, status/budget/control bars, and cross-page global alert pill.

use std::borrow::Cow;

use super::super::*;
use super::controls::{
    budget_button_target, is_confirming_finish, is_session_resuming, progress_pane,
    resumable_session_dir, root_session_dir_for, session_controls, session_stopping_mode, token,
    ui_language_is_chinese, workflow_status_token, ForeRsiControlBar, AGENT_STATE_METADATA_KEY,
    ALERT_KIND_TOKEN, ALERT_TEXT_TOKEN, BUDGET_ATTENTION_TOKEN,
};

const NEW_WORKSPACE_LABEL: &str = "new";
const RESUME_LABEL: &str = "▶ Resume";
const RESUME_COMPACT_LABEL: &str = "▶ Run";
const RESUME_LABEL_ZH: &str = "▶ 恢复运行";
const RESUME_COMPACT_LABEL_ZH: &str = "▶ 恢复";
const RESUMING_LABEL: &str = "↻ Resuming…";
const RESUMING_LABEL_ZH: &str = "↻ 恢复中…";
const PAUSE_LABEL: &str = "‖ Pause";
const PAUSE_COMPACT_LABEL: &str = "‖Pause";
const PAUSE_LABEL_ZH: &str = "‖ 暂停";
const PAUSE_COMPACT_LABEL_ZH: &str = "‖暂停";
const PAUSING_LABEL: &str = "↻ Pausing…";
const PAUSING_LABEL_ZH: &str = "↻ 暂停中…";
const FINISH_LABEL: &str = "■ Terminate";
const FINISH_COMPACT_LABEL: &str = "■ Stop";
const FINISH_LABEL_ZH: &str = "■ 终止";
const CONFIRM_FINISH_LABEL: &str = "■ Confirm";
const CONFIRM_FINISH_COMPACT_LABEL: &str = "■ Sure?";
const CONFIRM_FINISH_LABEL_ZH: &str = "■ 确认终止";
const CONFIRM_FINISH_COMPACT_LABEL_ZH: &str = "■ 确认";
const FINISHING_LABEL: &str = "↻ Terminating…";
const FINISHING_LABEL_ZH: &str = "↻ 终止中…";
const DETACH_LABEL: &str = "detach";
const DETACH_LABEL_ZH: &str = "后台运行";
const DETACH_COMPACT_LABEL_ZH: &str = "后台";
const BUDGET_LABEL: &str = "⚙ Accounts & Budgets";
const BUDGET_COMPACT_LABEL: &str = "⚙ Quota & Auth";
const BUDGET_AUTH_LABEL: &str = "! Accounts & Budgets (sign in)";
const BUDGET_AUTH_COMPACT_LABEL: &str = "! Accounts (sign in)";
const BUDGET_AUTH_MINI_LABEL: &str = "! Sign in";
const BUDGET_ACTION_LABEL: &str = "! Accounts & Budgets (action)";
const BUDGET_ACTION_COMPACT_LABEL: &str = "! Accounts (action)";
const BUDGET_ACTION_MINI_LABEL: &str = "! Budgets";
const BUDGET_READY_LABEL: &str = "! Accounts & Budgets (ready)";
const BUDGET_READY_COMPACT_LABEL: &str = "! Accounts (ready)";
const BUDGET_READY_MINI_LABEL: &str = "! Quota ready";
const BUDGET_LABEL_ZH: &str = "⚙ 账号与预算";
const BUDGET_COMPACT_LABEL_ZH: &str = "⚙ 账号与预算";
const BUDGET_AUTH_LABEL_ZH: &str = "! 账号与预算 (需登录)";
const BUDGET_AUTH_COMPACT_LABEL_ZH: &str = "! 账号 (需登录)";
const BUDGET_ACTION_LABEL_ZH: &str = "! 账号与预算 (需处理)";
const BUDGET_ACTION_COMPACT_LABEL_ZH: &str = "! 账号 (需处理)";
const BUDGET_READY_LABEL_ZH: &str = "! 账号与预算 (可恢复)";
const BUDGET_READY_COMPACT_LABEL_ZH: &str = "! 账号 (可恢复)";
const MENU_LABEL: &str = "menu";
const MENU_LABEL_ZH: &str = "菜单";
pub(super) struct SidebarBottomChrome<'a> {
    pub(super) controls: Option<ForeRsiControlBar<'a>>,
    pub(super) control_rows: u16,
    pub(super) has_budget_target: bool,
    pub(super) workflow_status: Option<&'a str>,
    pub(super) has_divider: bool,
    pub(super) has_footer_gap: bool,
    pub(super) rows: u16,
}

pub(super) fn prepare_sidebar_bottom_chrome<'a>(
    area: Rect,
    active_snapshot: Option<&'a ClientShellSnapshot>,
    config: &ClientShellConfig,
) -> SidebarBottomChrome<'a> {
    let controls = if config.fore_rsi && config.mouse_capture && area.height >= 3 {
        active_snapshot.and_then(session_controls)
    } else {
        None
    };
    let has_budget_target = if config.fore_rsi && config.mouse_capture && area.height >= 5 {
        active_snapshot.and_then(budget_button_target).is_some()
    } else {
        false
    };
    let workflow_status = if config.fore_rsi && area.height >= 4 {
        active_snapshot.and_then(workflow_status_token)
    } else {
        None
    };
    let base_rows = 1 + u16::from(has_budget_target) + u16::from(workflow_status.is_some());
    // Render crisp 3-row rounded fine-line outline buttons (`╭─╮│╰─╯`) whenever vertical room
    // permits (>= 26 rows), falling back cleanly to 1-row controls on cramped <= 24-row terminals.
    let control_rows = if controls.is_none() {
        0
    } else if area.height >= base_rows.saturating_add(23) {
        3
    } else {
        1
    };
    let content_rows = base_rows.saturating_add(control_rows);
    // Reserve a subtle 1-row hairline separator above the pinned dock whenever control/status
    // rows are present and enough vertical room remains for the scrollable member list.
    let has_divider =
        config.fore_rsi && content_rows > 1 && area.height >= content_rows.saturating_add(4);
    // Reserve 1 clean breathing row between primary controls and the bottom utility links when
    // vertical room permits so buttons never sit flush against the footer.
    let has_footer_gap =
        config.fore_rsi && controls.is_some() && area.height >= content_rows.saturating_add(5);
    let rows = content_rows
        .saturating_add(u16::from(has_divider))
        .saturating_add(u16::from(has_footer_gap));
    SidebarBottomChrome {
        controls,
        control_rows,
        has_budget_target,
        workflow_status,
        has_divider,
        has_footer_gap,
        rows,
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_sidebar_bottom_chrome(
    buffer: &mut Buffer,
    area: Rect,
    body_width: u16,
    active_snapshot: Option<&ClientShellSnapshot>,
    chrome: SidebarBottomChrome<'_>,
    sidebar_is_light: bool,
    config: &ClientShellConfig,
    hits: &mut ShellHitMap,
) {
    let footer_y = area.bottom() - 1;
    let mut next_chrome_y = footer_y.saturating_sub(u16::from(chrome.has_footer_gap));
    if let Some(ctrl) = chrome.controls {
        let ctrl_h = chrome.control_rows.max(1);
        next_chrome_y = next_chrome_y.saturating_sub(ctrl_h);
        render_fore_rsi_control_bar(
            buffer,
            Rect::new(area.x, next_chrome_y, body_width, ctrl_h),
            ctrl,
            sidebar_is_light,
            config,
            hits,
        );
    }
    let budget_attention = active_snapshot
        .and_then(progress_pane)
        .and_then(|p| token(&p.tokens, BUDGET_ATTENTION_TOKEN));
    let auth_needed = matches!(chrome.workflow_status, Some("paused_auth"))
        || budget_attention == Some("auth")
        || active_snapshot.is_some_and(|snap| {
            snap.panes
                .iter()
                .any(|p| token(&p.tokens, AGENT_STATE_METADATA_KEY) == Some("auth_required"))
        });
    if chrome.has_budget_target {
        next_chrome_y = next_chrome_y.saturating_sub(1);
        render_fore_rsi_budget_bar(
            buffer,
            Rect::new(area.x, next_chrome_y, body_width, 1),
            chrome.workflow_status,
            budget_attention,
            auth_needed,
            sidebar_is_light,
            config,
            hits,
        );
    }
    if let Some(status) = chrome.workflow_status {
        next_chrome_y = next_chrome_y.saturating_sub(1);
        render_fore_rsi_workflow_status(
            buffer,
            Rect::new(area.x, next_chrome_y, body_width, 1),
            status,
            sidebar_is_light,
            config,
        );
    }
    if chrome.has_divider && next_chrome_y > area.y {
        next_chrome_y = next_chrome_y.saturating_sub(1);
        render_sidebar_dock_divider(
            buffer,
            Rect::new(area.x, next_chrome_y, body_width, 1),
            sidebar_is_light,
            config,
        );
    }
    render_footer(
        buffer,
        Rect::new(area.x, footer_y, body_width.saturating_sub(1), 1),
        sidebar_is_light,
        config,
        active_snapshot
            .is_some_and(crate::client::shell::render::global_menu::global_menu_attention),
        hits,
    );
    hits.sidebar_toggle = Rect::new(
        area.right().saturating_sub(2),
        footer_y,
        u16::from(area.width > 1),
        u16::from(area.height > 0),
    );
    put_text(
        buffer,
        hits.sidebar_toggle.x,
        hits.sidebar_toggle.y,
        hits.sidebar_toggle.width,
        "«",
        Style::default().fg(config.palette.overlay0),
    );
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum GlobalAlertKind {
    QuotaReady,
    Quota,
    Auth,
    Budget,
    Deadline,
    Fault,
}

/// Return `true` when an actionable session/child alert should float on a non-`progress` pane.
pub(in crate::client::shell) fn has_non_progress_global_alert(
    snapshot: &ClientShellSnapshot,
) -> bool {
    let Some(progress) = progress_pane(snapshot) else {
        super::controls::clear_resuming_alert();
        return false;
    };
    if super::controls::active_alert_kind_token(snapshot).is_none() {
        super::controls::clear_resuming_alert();
    }
    if progress.focused {
        return false;
    }
    resolve_global_alert(snapshot).is_some()
}

/// Return `true` when the active global alert comes from `forersi_alert_kind` (`resume_alert` RPC).
pub(in crate::client::shell) fn global_alert_uses_view_request(
    snapshot: &ClientShellSnapshot,
) -> bool {
    resolve_global_alert(snapshot).is_some_and(|(_, _, from_explicit)| from_explicit)
}

/// Render a 1-row clickable global alert pill at the top-right of non-`progress` terminal panes.
///
/// Suppressed automatically whenever `Work progress` is focused so `#pause-bar` is never duplicated.
#[allow(clippy::too_many_arguments)]
pub(in crate::client::shell) fn render_fore_rsi_global_alert_bar(
    buffer: &mut Buffer,
    pane_surface: Rect,
    snapshot: &ClientShellSnapshot,
    light_theme: bool,
    config: &ClientShellConfig,
    top_offset: u16,
    hits: &mut ShellHitMap,
) -> Rect {
    use ratatui::style::Color;
    use ratatui::widgets::{Clear, Widget as _};

    hits.fore_rsi_alert_detail = Rect::default();
    hits.fore_rsi_alert_resume = Rect::default();
    hits.fore_rsi_alert_budget = Rect::default();
    let explicit_kind = super::controls::active_alert_kind_token(snapshot);
    if explicit_kind.is_none() {
        super::controls::clear_resuming_alert();
    }
    if pane_surface.width < 22
        || pane_surface.height == 0
        || !has_non_progress_global_alert(snapshot)
    {
        return Rect::default();
    }
    let Some((kind, headline, from_explicit)) = resolve_global_alert(snapshot) else {
        return Rect::default();
    };
    let is_zh = ui_language_is_chinese();
    let root_dir = root_session_dir_for(snapshot).unwrap_or(Cow::Borrowed(""));
    let resuming = !root_dir.is_empty()
        && (super::controls::is_alert_resuming(root_dir.as_ref(), explicit_kind)
            || is_session_resuming(root_dir.as_ref()));

    let (glyph, pill_bg, pill_fg, primary_bg) = match (kind, light_theme) {
        (GlobalAlertKind::QuotaReady, true) => (
            "●",
            Color::Rgb(236, 253, 245),
            Color::Rgb(6, 95, 70),
            Color::Rgb(5, 150, 105),
        ),
        (GlobalAlertKind::QuotaReady, false) => (
            "●",
            Color::Rgb(16, 48, 38),
            Color::Rgb(110, 231, 183),
            Color::Rgb(5, 150, 105),
        ),
        (GlobalAlertKind::Fault, true) => (
            "!",
            Color::Rgb(255, 241, 242),
            Color::Rgb(159, 18, 57),
            Color::Rgb(225, 29, 72),
        ),
        (GlobalAlertKind::Fault, false) => (
            "!",
            Color::Rgb(62, 20, 32),
            Color::Rgb(253, 164, 175),
            Color::Rgb(225, 29, 72),
        ),
        (_, true) => (
            if matches!(kind, GlobalAlertKind::Budget | GlobalAlertKind::Deadline) {
                "■"
            } else {
                "!"
            },
            Color::Rgb(255, 251, 235),
            Color::Rgb(146, 64, 14),
            Color::Rgb(37, 99, 235),
        ),
        (_, false) => (
            if matches!(kind, GlobalAlertKind::Budget | GlobalAlertKind::Deadline) {
                "■"
            } else {
                "!"
            },
            Color::Rgb(56, 38, 14),
            Color::Rgb(252, 211, 77),
            Color::Rgb(37, 99, 235),
        ),
    };

    let compact_alert = pane_surface.width < 64;
    let can_show_primary = config.mouse_capture
        && kind != GlobalAlertKind::Auth
        && (from_explicit || resumable_session_dir(snapshot).is_some());
    let primary_label = if !can_show_primary {
        None
    } else if resuming {
        Some(match (compact_alert, is_zh) {
            (true, true) => "[↻ 恢复…]",
            (true, false) => "[↻ Run…]",
            (false, true) => "[↻ 恢复中…]",
            (false, false) => "[↻ Resuming…]",
        })
    } else {
        Some(match (kind, compact_alert, is_zh) {
            (GlobalAlertKind::Deadline, true, _) => "[+2h]",
            (GlobalAlertKind::Deadline, false, true) => "[+2h 并恢复]",
            (GlobalAlertKind::Deadline, false, false) => "[+2h & Resume]",
            (GlobalAlertKind::Budget, true, true) => "[+预算]",
            (GlobalAlertKind::Budget, true, false) => "[+Budget]",
            (GlobalAlertKind::Budget, false, true) => "[+预算并恢复]",
            (GlobalAlertKind::Budget, false, false) => "[+Budget & Resume]",
            (_, true, true) => "[▶ 恢复]",
            (_, true, false) => "[▶ Run]",
            (_, false, true) => "[▶ 恢复运行]",
            (_, false, false) => "[▶ Resume]",
        })
    };
    let mut secondary_label = if config.mouse_capture && budget_button_target(snapshot).is_some() {
        Some(match (kind, compact_alert, is_zh) {
            (GlobalAlertKind::Auth, _, true) => "[去登录]",
            (GlobalAlertKind::Auth, _, false) => "[Sign in]",
            (_, true, true) => "[账号]",
            (_, true, false) => "[Acct]",
            (_, false, true) => "[账号与预算]",
            (_, false, false) => "[Accounts]",
        })
    } else {
        None
    };

    let max_pill_w = pane_surface.width.saturating_sub(1).min(88);
    let prefix = format!(" {glyph} ");
    let prefix_w = display_width(&prefix);
    let primary_w = primary_label.map_or(0, display_width);
    if kind != GlobalAlertKind::Auth && secondary_label.is_some() {
        let cand_sec_w = secondary_label.map_or(0, display_width);
        let cand_btns_w = primary_w
            .saturating_add(u16::from(primary_w > 0) * 2)
            .saturating_add(cand_sec_w)
            .saturating_add(1);
        let rem = max_pill_w
            .saturating_sub(prefix_w)
            .saturating_sub(cand_btns_w)
            .saturating_sub(1);
        if rem < 16 {
            secondary_label = None;
        }
    }
    let secondary_w = secondary_label.map_or(0, display_width);
    let buttons_w = primary_w
        .saturating_add(u16::from(primary_w > 0) * 2)
        .saturating_add(secondary_w)
        .saturating_add(u16::from(secondary_w > 0));
    let avail_headline_w = max_pill_w
        .saturating_sub(prefix_w)
        .saturating_sub(buttons_w)
        .saturating_sub(1);
    if avail_headline_w < 6 {
        return Rect::default();
    }
    let truncated_headline = if display_width(headline.as_ref()) > avail_headline_w {
        Cow::Owned(crate::ui::truncate_end(
            headline.as_ref(),
            usize::from(avail_headline_w),
        ))
    } else {
        headline
    };
    let headline_w = display_width(truncated_headline.as_ref()).min(avail_headline_w);
    let total_w = prefix_w
        .saturating_add(headline_w)
        .saturating_add(buttons_w)
        .saturating_add(1)
        .min(pane_surface.width);
    let y = pane_surface
        .y
        .saturating_add(top_offset)
        .min(pane_surface.bottom().saturating_sub(1));
    let x = pane_surface
        .right()
        .saturating_sub(total_w)
        .saturating_sub(u16::from(pane_surface.width > total_w));
    let rect = Rect::new(x, y, total_w, 1);

    Clear.render(rect, buffer);
    let base_style = Style::default()
        .fg(pill_fg)
        .bg(pill_bg)
        .add_modifier(Modifier::BOLD);
    buffer.set_style(rect, Style::default().bg(pill_bg));

    let right = rect.right();
    let after_prefix = put_segment(buffer, rect.x, rect.y, right, &prefix, base_style);
    let headline_limit = after_prefix.saturating_add(headline_w).min(right);
    put_text(
        buffer,
        after_prefix,
        rect.y,
        headline_limit.saturating_sub(after_prefix),
        truncated_headline.as_ref(),
        base_style,
    );
    if config.mouse_capture && headline_limit > rect.x && budget_button_target(snapshot).is_some() {
        hits.fore_rsi_alert_detail = Rect::new(rect.x, rect.y, headline_limit - rect.x, 1);
    }

    let mut cursor_x = headline_limit;
    if let Some(p_lbl) = primary_label {
        cursor_x = cursor_x.saturating_add(2).min(right);
        let btn_w = primary_w.min(right.saturating_sub(cursor_x));
        if btn_w > 0 {
            let btn_rect = Rect::new(cursor_x, rect.y, btn_w, 1);
            let p_style = Style::default()
                .fg(Color::Rgb(255, 255, 255))
                .bg(primary_bg)
                .add_modifier(Modifier::BOLD);
            buffer.set_style(btn_rect, p_style);
            put_text(
                buffer,
                btn_rect.x,
                btn_rect.y,
                btn_rect.width,
                p_lbl,
                p_style,
            );
            if !resuming {
                hits.fore_rsi_alert_resume = btn_rect;
            }
            cursor_x = btn_rect.right();
        }
    }
    if let Some(s_lbl) = secondary_label {
        cursor_x = cursor_x.saturating_add(1).min(right);
        let btn_w = secondary_w.min(right.saturating_sub(cursor_x));
        if btn_w > 0 {
            let btn_rect = Rect::new(cursor_x, rect.y, btn_w, 1);
            let s_style = if kind == GlobalAlertKind::Auth {
                Style::default()
                    .fg(Color::Rgb(255, 255, 255))
                    .bg(primary_bg)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default()
                    .fg(pill_fg)
                    .bg(pill_bg)
                    .add_modifier(Modifier::BOLD)
            };
            buffer.set_style(btn_rect, s_style);
            put_text(
                buffer,
                btn_rect.x,
                btn_rect.y,
                btn_rect.width,
                s_lbl,
                s_style,
            );
            hits.fore_rsi_alert_budget = btn_rect;
        }
    }
    rect
}

fn resolve_global_alert(
    snapshot: &ClientShellSnapshot,
) -> Option<(GlobalAlertKind, Cow<'_, str>, bool)> {
    let pane = progress_pane(snapshot)?;
    let is_zh = ui_language_is_chinese();
    let explicit_kind = token(&pane.tokens, ALERT_KIND_TOKEN).unwrap_or("");
    let explicit_text = token(&pane.tokens, ALERT_TEXT_TOKEN).unwrap_or("").trim();
    let (kind, from_explicit) = match explicit_kind {
        "quota_ready" => (GlobalAlertKind::QuotaReady, true),
        "quota" => (GlobalAlertKind::Quota, true),
        "auth" => (GlobalAlertKind::Auth, true),
        "budget" => (GlobalAlertKind::Budget, true),
        "deadline" => (GlobalAlertKind::Deadline, true),
        "fault" => (GlobalAlertKind::Fault, true),
        _ => match workflow_status_token(snapshot) {
            Some("paused_quota_ready") => (GlobalAlertKind::QuotaReady, false),
            Some("paused_quota") => (GlobalAlertKind::Quota, false),
            Some("paused_auth") => (GlobalAlertKind::Auth, false),
            Some("stopped_budget") => (GlobalAlertKind::Budget, false),
            Some("stopped_deadline") => (GlobalAlertKind::Deadline, false),
            Some("paused_fault" | "failed" | "interrupted") => (GlobalAlertKind::Fault, false),
            _ => return None,
        },
    };
    let text = if !explicit_text.is_empty() {
        if explicit_text.contains(['\n', '\r', '\t']) {
            Cow::Owned(
                explicit_text
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" "),
            )
        } else {
            Cow::Borrowed(explicit_text)
        }
    } else {
        let fallback = match (kind, is_zh) {
            (GlobalAlertKind::QuotaReady, true) => "额度预计已重置",
            (GlobalAlertKind::QuotaReady, false) => "Quota reset ready",
            (GlobalAlertKind::Quota, true) => "当前模型额度已用尽",
            (GlobalAlertKind::Quota, false) => "Model quota reached",
            (GlobalAlertKind::Auth, true) => "需要完成账号登录",
            (GlobalAlertKind::Auth, false) => "Sign-in required",
            (GlobalAlertKind::Budget, true) => "已达到预算上限",
            (GlobalAlertKind::Budget, false) => "Budget limit reached",
            (GlobalAlertKind::Deadline, true) => "已达到运行时间上限",
            (GlobalAlertKind::Deadline, false) => "Time limit reached",
            (GlobalAlertKind::Fault, true) => "运行异常暂停",
            (GlobalAlertKind::Fault, false) => "Paused on runtime error",
        };
        Cow::Borrowed(fallback)
    };
    Some((kind, text, from_explicit))
}

fn render_footer(
    buffer: &mut Buffer,
    area: Rect,
    light_theme: bool,
    config: &ClientShellConfig,
    attention: bool,
    hits: &mut ShellHitMap,
) {
    if area.width == 0 || !config.mouse_capture {
        return;
    }
    if config.fore_rsi {
        render_fore_rsi_footer(buffer, area, light_theme, config, attention, hits);
        return;
    }
    hits.new_workspace = Rect::new(area.x, area.y, 5.min(area.width), 1);
    put_text(
        buffer,
        area.x + 1,
        area.y,
        area.width.saturating_sub(1),
        NEW_WORKSPACE_LABEL,
        Style::default().fg(config.palette.overlay0),
    );
    let menu_width = display_width(MENU_LABEL)
        .saturating_add(if attention { 4 } else { 2 })
        .min(area.width);
    hits.global_launcher = Rect::new(
        area.right().saturating_sub(menu_width),
        area.y,
        menu_width,
        1,
    );
    if attention {
        put_text(
            buffer,
            hits.global_launcher.x + 1,
            area.y,
            2.min(menu_width.saturating_sub(1)),
            "● ",
            Style::default()
                .fg(config.palette.accent)
                .add_modifier(Modifier::BOLD),
        );
        put_text(
            buffer,
            hits.global_launcher.x + 3,
            area.y,
            menu_width.saturating_sub(3),
            MENU_LABEL,
            Style::default().fg(config.palette.overlay0),
        );
    } else {
        put_text(
            buffer,
            hits.global_launcher.x + 1,
            area.y,
            menu_width.saturating_sub(1),
            MENU_LABEL,
            Style::default().fg(config.palette.overlay0),
        );
    }
}

/// Semantic colors for the ForeRSI bottom sidebar dock pills, transparent action row, and hairline.
struct SidebarDockPalette {
    divider_fg: ratatui::style::Color,
    outline_fg: ratatui::style::Color,
    pill_bg: ratatui::style::Color,
    pill_fg: ratatui::style::Color,
    action_fg: ratatui::style::Color,
    muted_fg: ratatui::style::Color,
    chevron_fg: ratatui::style::Color,
    pause_icon_fg: ratatui::style::Color,
    finish_icon_fg: ratatui::style::Color,
    resume_border_fg: ratatui::style::Color,
    resume_bg: ratatui::style::Color,
    resume_icon_fg: ratatui::style::Color,
    resume_fg: ratatui::style::Color,
    confirm_border_fg: ratatui::style::Color,
    confirm_bg: ratatui::style::Color,
    confirm_fg: ratatui::style::Color,
    alert_bg: ratatui::style::Color,
    alert_fg: ratatui::style::Color,
    ready_bg: ratatui::style::Color,
    ready_fg: ratatui::style::Color,
}

impl SidebarDockPalette {
    fn for_theme(light_theme: bool) -> Self {
        use ratatui::style::Color;

        if light_theme {
            Self {
                divider_fg: Color::Rgb(218, 223, 232),
                outline_fg: Color::Rgb(199, 206, 220),
                pill_bg: Color::Rgb(230, 235, 242),
                pill_fg: Color::Rgb(31, 41, 55),
                action_fg: Color::Rgb(55, 65, 81),
                muted_fg: Color::Rgb(115, 126, 146),
                chevron_fg: Color::Rgb(156, 166, 184),
                pause_icon_fg: Color::Rgb(180, 105, 14),
                finish_icon_fg: Color::Rgb(190, 46, 74),
                resume_border_fg: Color::Rgb(52, 152, 98),
                resume_bg: Color::Rgb(232, 246, 238),
                resume_icon_fg: Color::Rgb(16, 138, 86),
                resume_fg: Color::Rgb(15, 92, 62),
                confirm_border_fg: Color::Rgb(209, 63, 88),
                confirm_bg: Color::Rgb(252, 235, 238),
                confirm_fg: Color::Rgb(176, 26, 52),
                alert_bg: Color::Rgb(254, 243, 214),
                alert_fg: Color::Rgb(146, 64, 14),
                ready_bg: Color::Rgb(223, 243, 234),
                ready_fg: Color::Rgb(15, 92, 62),
            }
        } else {
            Self {
                divider_fg: Color::Rgb(45, 49, 66),
                outline_fg: Color::Rgb(62, 70, 96),
                pill_bg: Color::Rgb(36, 42, 56),
                pill_fg: Color::Rgb(226, 232, 240),
                action_fg: Color::Rgb(203, 213, 225),
                muted_fg: Color::Rgb(138, 148, 168),
                chevron_fg: Color::Rgb(98, 108, 128),
                pause_icon_fg: Color::Rgb(245, 194, 107),
                finish_icon_fg: Color::Rgb(240, 113, 134),
                resume_border_fg: Color::Rgb(70, 158, 106),
                resume_bg: Color::Rgb(24, 48, 38),
                resume_icon_fg: Color::Rgb(74, 222, 128),
                resume_fg: Color::Rgb(209, 247, 226),
                confirm_border_fg: Color::Rgb(210, 74, 96),
                confirm_bg: Color::Rgb(58, 26, 36),
                confirm_fg: Color::Rgb(255, 192, 202),
                alert_bg: Color::Rgb(58, 42, 18),
                alert_fg: Color::Rgb(252, 211, 77),
                ready_bg: Color::Rgb(26, 53, 43),
                ready_fg: Color::Rgb(134, 239, 172),
            }
        }
    }
}

/// Compute the 1-cell horizontally inset dock inner span `(inner_x, inner_w)`.
fn dock_inner_span(area: Rect) -> (u16, u16) {
    let inset = u16::from(area.width >= 18);
    (
        area.x.saturating_add(inset),
        area.width.saturating_sub(inset.saturating_mul(2)),
    )
}

/// Paint a crisp 3-row rounded fine-line outline button (`╭─╮` / `│ lbl │` / `╰─╯`) with transparent
/// or softly tinted interior, degrading cleanly to a 1-row capsule when `rect.height < 3`.
#[allow(clippy::too_many_arguments)]
fn render_dock_outline_button(
    buffer: &mut Buffer,
    rect: Rect,
    label: &str,
    border_fg: ratatui::style::Color,
    outer_bg: ratatui::style::Color,
    text_style: Style,
    icon_style: Option<Style>,
) {
    if rect.width == 0 || rect.height == 0 {
        return;
    }
    if rect.height < 3 || rect.width < 4 {
        render_dock_pill(buffer, rect, label, text_style, icon_style, true);
        return;
    }
    let border_style = Style::default().fg(border_fg).bg(outer_bg);
    let inner_w = rect.width.saturating_sub(2);
    let top_rule = format!("╭{}╮", "─".repeat(usize::from(inner_w)));
    let bot_rule = format!("╰{}╯", "─".repeat(usize::from(inner_w)));
    let mid_y = rect.y.saturating_add(1);
    let bot_y = rect.y.saturating_add(2);

    put_text(buffer, rect.x, rect.y, rect.width, &top_rule, border_style);
    put_text(buffer, rect.x, mid_y, 1, "│", border_style);
    put_text(
        buffer,
        rect.right().saturating_sub(1),
        mid_y,
        1,
        "│",
        border_style,
    );
    put_text(buffer, rect.x, bot_y, rect.width, &bot_rule, border_style);

    let interior = Rect::new(rect.x.saturating_add(1), mid_y, inner_w, 1);
    render_dock_pill(buffer, interior, label, text_style, icon_style, true);
}

/// Paint a clean, bracket-free capsule with an optional semantic color on its leading icon glyph.
fn render_dock_pill(
    buffer: &mut Buffer,
    rect: Rect,
    label: &str,
    text_style: Style,
    icon_style: Option<Style>,
    centered: bool,
) {
    if rect.width == 0 || rect.height == 0 {
        return;
    }
    buffer.set_style(rect, text_style);
    let label_w = display_width(label);
    let inner_pad = if centered {
        rect.width.saturating_sub(label_w) / 2
    } else {
        u16::from(rect.width > label_w)
    };
    let text_x = rect.x.saturating_add(inner_pad);
    if let Some(ic_style) = icon_style {
        let mut chars = label.chars();
        if let Some(first) = chars.next() {
            let icon_len = first.len_utf8();
            let icon = &label[..icon_len];
            let rest = &label[icon_len..];
            let after_icon = put_segment(buffer, text_x, rect.y, rect.right(), icon, ic_style);
            put_text(
                buffer,
                after_icon,
                rect.y,
                rect.right().saturating_sub(after_icon),
                rest,
                text_style,
            );
            return;
        }
    }
    put_text(
        buffer,
        text_x,
        rect.y,
        rect.right().saturating_sub(text_x),
        label,
        text_style,
    );
}

/// Render a quiet hairline rule separating the scrollable member list from the pinned dock.
fn render_sidebar_dock_divider(
    buffer: &mut Buffer,
    area: Rect,
    light_theme: bool,
    config: &ClientShellConfig,
) {
    if area.width == 0 || area.height == 0 {
        return;
    }
    let dock = SidebarDockPalette::for_theme(light_theme);
    let (line_x, line_w) = dock_inner_span(area);
    if line_w == 0 {
        return;
    }
    let rule = "─".repeat(usize::from(line_w));
    put_text(
        buffer,
        line_x,
        area.y,
        line_w,
        &rule,
        Style::default()
            .fg(dock.divider_fg)
            .bg(config.palette.sidebar_bg),
    );
}

fn sidebar_footer_text_fg(light_theme: bool, config: &ClientShellConfig) -> ratatui::style::Color {
    use crate::host_term::theme::{HostAppearance, RgbColor};
    use ratatui::style::Color;

    if light_theme {
        if let Color::Rgb(r, g, b) = config.palette.subtext0 {
            if (RgbColor { r, g, b }).inferred_appearance() == HostAppearance::Dark {
                return Color::Rgb(r, g, b);
            }
        }
        Color::Rgb(100, 116, 139)
    } else {
        if let Color::Rgb(r, g, b) = config.palette.overlay1 {
            if (RgbColor { r, g, b }).inferred_appearance() == HostAppearance::Light {
                return Color::Rgb(r, g, b);
            }
        }
        Color::Rgb(148, 163, 184)
    }
}

fn sidebar_footer_separator_fg(
    light_theme: bool,
    config: &ClientShellConfig,
) -> ratatui::style::Color {
    use ratatui::style::Color;

    if light_theme {
        Color::Rgb(168, 178, 194)
    } else if let Color::Rgb(r, g, b) = config.palette.overlay0 {
        Color::Rgb(r, g, b)
    } else {
        Color::Rgb(108, 112, 134)
    }
}

/// Lay out `EN/中  后台运行  菜单` (`EN/中   detach   menu`) with airy whitespace and zero floating dots.
fn render_fore_rsi_footer(
    buffer: &mut Buffer,
    area: Rect,
    light_theme: bool,
    config: &ClientShellConfig,
    attention: bool,
    hits: &mut ShellHitMap,
) {
    use ratatui::style::Color;

    let is_zh = ui_language_is_chinese();
    let raw_menu = if is_zh { MENU_LABEL_ZH } else { MENU_LABEL };
    let menu_w = display_width(raw_menu).saturating_add(if attention { 2 } else { 0 });
    // Keep `EN/中` crisp at standard 26-col width in both languages; widen to `EN/中文` when extra
    // horizontal breathing room is available, and degrade cleanly on narrow sidebars.
    let candidates: &[(Option<&str>, &str, u16)] = if is_zh {
        &[
            (Some("中文"), DETACH_LABEL_ZH, 6),
            (Some("中"), DETACH_LABEL_ZH, 2),
            (Some("中文"), DETACH_COMPACT_LABEL_ZH, 6),
            (Some("中"), DETACH_COMPACT_LABEL_ZH, 2),
            (None, DETACH_COMPACT_LABEL_ZH, 2),
        ]
    } else {
        &[
            (Some("中文"), DETACH_LABEL, 6),
            (Some("中"), DETACH_LABEL, 2),
            (None, DETACH_LABEL, 2),
        ]
    };
    let (zh_part, raw_detach) = candidates
        .iter()
        .copied()
        .find_map(|(cand_zh, cand_detach, min_gap)| {
            let cand_lang_w = match cand_zh {
                Some(zh) => 3_u16.saturating_add(display_width(zh)),
                None => 2,
            };
            let outer_pad: u16 = if min_gap >= 6 { 2 } else { 1 };
            (area.width
                >= cand_lang_w
                    .saturating_add(display_width(cand_detach))
                    .saturating_add(menu_w)
                    .saturating_add(min_gap)
                    .saturating_add(outer_pad))
            .then_some((cand_zh, cand_detach))
        })
        .unwrap_or((
            None,
            if is_zh {
                DETACH_COMPACT_LABEL_ZH
            } else {
                DETACH_LABEL
            },
        ));
    let lang_w = match zh_part {
        Some(zh) => 3_u16.saturating_add(display_width(zh)),
        None => 2,
    };
    let detach_w = display_width(raw_detach);
    let total_min = lang_w
        .saturating_add(detach_w)
        .saturating_add(menu_w)
        .saturating_add(2);
    let right_pad = u16::from(area.width >= total_min.saturating_add(1));
    let left_pad = u16::from(area.width >= total_min.saturating_add(2));

    let footer_bg = config.palette.sidebar_bg;
    let link_fg = sidebar_footer_text_fg(light_theme, config);
    let active_lang_fg = if light_theme {
        Color::Rgb(30, 41, 59)
    } else if let Color::Rgb(r, g, b) = config.palette.text {
        Color::Rgb(r, g, b)
    } else {
        Color::Rgb(241, 245, 249)
    };
    let separator_fg = sidebar_footer_separator_fg(light_theme, config);
    let link_style = Style::default().fg(link_fg).bg(footer_bg);
    let active_lang_style = Style::default()
        .fg(active_lang_fg)
        .bg(footer_bg)
        .add_modifier(Modifier::BOLD);
    let separator_style = Style::default().fg(separator_fg).bg(footer_bg);

    let menu_slot_w = menu_w.saturating_add(right_pad).min(area.width);
    let menu_x = area.right().saturating_sub(menu_slot_w);
    hits.global_launcher = Rect::new(menu_x, area.y, menu_slot_w, 1);
    if attention {
        let menu_right = hits.global_launcher.right();
        let cur_x = put_segment(
            buffer,
            menu_x,
            area.y,
            menu_right,
            "● ",
            Style::default()
                .fg(config.palette.accent)
                .bg(footer_bg)
                .add_modifier(Modifier::BOLD),
        );
        let _ = put_segment(buffer, cur_x, area.y, menu_right, raw_menu, link_style);
    } else {
        put_text(
            buffer,
            menu_x,
            area.y,
            hits.global_launcher.width,
            raw_menu,
            link_style,
        );
    }

    let left_span = menu_x.saturating_sub(area.x);
    if left_span > lang_w {
        let lang_x = area
            .x
            .saturating_add(left_pad)
            .min(menu_x.saturating_sub(lang_w + 1));
        hits.language_toggle = Rect::new(
            area.x,
            area.y,
            lang_x.saturating_sub(area.x).saturating_add(lang_w),
            1,
        );
        let lang_right = lang_x.saturating_add(lang_w);
        if let Some(zh) = zh_part {
            let en_end = put_segment(
                buffer,
                lang_x,
                area.y,
                lang_right,
                "EN",
                if is_zh { link_style } else { active_lang_style },
            );
            let slash_end = put_segment(buffer, en_end, area.y, lang_right, "/", separator_style);
            let _ = put_segment(
                buffer,
                slash_end,
                area.y,
                lang_right,
                zh,
                if is_zh { active_lang_style } else { link_style },
            );
        } else {
            let compact_lang = if is_zh { "EN" } else { "中" };
            put_text(
                buffer,
                lang_x,
                area.y,
                lang_w,
                compact_lang,
                active_lang_style,
            );
        }

        let lang_end = hits.language_toggle.right();
        let mid_span = menu_x.saturating_sub(lang_end);
        if mid_span >= detach_w.saturating_add(2) {
            let detach_x = lang_end.saturating_add((mid_span - detach_w) / 2);
            hits.sidebar_detach = Rect::new(detach_x, area.y, detach_w, 1);
            put_text(buffer, detach_x, area.y, detach_w, raw_detach, link_style);
        }
    }
}

/// Render the pinned workflow lifecycle row (`• Status  Running` / `• 当前状态  运行中`, etc.)
/// directly above the left-sidebar control section.
fn render_fore_rsi_workflow_status(
    buffer: &mut Buffer,
    area: Rect,
    status: &str,
    light_theme: bool,
    config: &ClientShellConfig,
) {
    use ratatui::style::Color;

    if area.width == 0 || area.height == 0 {
        return;
    }
    let is_zh = ui_language_is_chinese();
    let dock = SidebarDockPalette::for_theme(light_theme);
    let (glyph, label, color, row_bg) = match status {
        "running" => (
            "•",
            if is_zh { "运行中" } else { "Running" },
            config.palette.green,
            None,
        ),
        "pausing" => (
            "‖",
            if is_zh { "暂停中…" } else { "Pausing…" },
            config.palette.yellow,
            None,
        ),
        "stopping" => (
            "■",
            if is_zh { "终止中…" } else { "Stopping…" },
            config.palette.red,
            None,
        ),
        "paused" => (
            "‖",
            if is_zh { "已暂停" } else { "Paused" },
            config.palette.yellow,
            None,
        ),
        "paused_quota" => (
            "!",
            if is_zh { "额度用尽" } else { "Quota out" },
            if light_theme {
                Color::Rgb(146, 64, 14)
            } else {
                Color::Rgb(252, 211, 77)
            },
            Some(if light_theme {
                Color::Rgb(255, 251, 235)
            } else {
                Color::Rgb(56, 38, 14)
            }),
        ),
        "paused_quota_ready" => (
            "•",
            if is_zh {
                "额度已恢复"
            } else {
                "Quota ready"
            },
            if light_theme {
                Color::Rgb(6, 95, 70)
            } else {
                Color::Rgb(110, 231, 183)
            },
            Some(if light_theme {
                Color::Rgb(236, 253, 245)
            } else {
                Color::Rgb(16, 48, 38)
            }),
        ),
        "paused_auth" => (
            "!",
            if is_zh { "需要登录" } else { "Sign in" },
            if light_theme {
                Color::Rgb(146, 64, 14)
            } else {
                Color::Rgb(252, 211, 77)
            },
            Some(if light_theme {
                Color::Rgb(255, 251, 235)
            } else {
                Color::Rgb(56, 38, 14)
            }),
        ),
        "paused_fault" => (
            "!",
            if is_zh { "异常暂停" } else { "Fault pause" },
            if light_theme {
                Color::Rgb(159, 18, 57)
            } else {
                Color::Rgb(253, 164, 175)
            },
            Some(if light_theme {
                Color::Rgb(255, 241, 242)
            } else {
                Color::Rgb(62, 20, 32)
            }),
        ),
        "stopped_deadline" => (
            "■",
            if is_zh { "时限已到" } else { "Time up" },
            if light_theme {
                Color::Rgb(146, 64, 14)
            } else {
                Color::Rgb(252, 211, 77)
            },
            Some(if light_theme {
                Color::Rgb(255, 251, 235)
            } else {
                Color::Rgb(56, 38, 14)
            }),
        ),
        "stopped_budget" => (
            "■",
            if is_zh { "预算用尽" } else { "Budget up" },
            if light_theme {
                Color::Rgb(146, 64, 14)
            } else {
                Color::Rgb(252, 211, 77)
            },
            Some(if light_theme {
                Color::Rgb(255, 251, 235)
            } else {
                Color::Rgb(56, 38, 14)
            }),
        ),
        "stopped_condition" => (
            "■",
            if is_zh { "达标停止" } else { "Goal met" },
            config.palette.green,
            None,
        ),
        "stopped" => (
            "■",
            if is_zh { "已停止" } else { "Stopped" },
            config.palette.red,
            None,
        ),
        "completed" => (
            "✓",
            if is_zh { "已完成" } else { "Completed" },
            config.palette.green,
            None,
        ),
        "failed" => (
            "✕",
            if is_zh { "运行失败" } else { "Failed" },
            config.palette.red,
            None,
        ),
        "interrupted" => (
            "!",
            if is_zh { "已中断" } else { "Interrupted" },
            config.palette.yellow,
            None,
        ),
        _ => ("·", status, config.palette.subtext0, None),
    };
    let (inner_x, inner_w) = dock_inner_span(area);
    let inner_right = inner_x.saturating_add(inner_w);
    if let Some(bg) = row_bg {
        buffer.set_style(
            Rect::new(inner_x, area.y, inner_w, 1),
            Style::default().bg(bg),
        );
    }
    let prefix = if is_zh { "当前状态  " } else { "Status  " };
    let full_width = display_width(glyph)
        .saturating_add(1)
        .saturating_add(display_width(prefix))
        .saturating_add(display_width(label));
    let mut status_style = Style::default().fg(color).add_modifier(Modifier::BOLD);
    let mut prefix_style = Style::default().fg(if row_bg.is_some() {
        color
    } else {
        dock.muted_fg
    });
    if let Some(bg) = row_bg {
        status_style = status_style.bg(bg);
        prefix_style = prefix_style.bg(bg);
    }
    let start_x = if row_bg.is_some() && inner_w > full_width {
        inner_x.saturating_add(1)
    } else {
        inner_x
    };
    if inner_right.saturating_sub(start_x) >= full_width {
        let glyph_prefix = format!("{glyph} ");
        let prefix_x = put_segment(
            buffer,
            start_x,
            area.y,
            inner_right,
            &glyph_prefix,
            status_style,
        );
        let label_x = put_segment(buffer, prefix_x, area.y, inner_right, prefix, prefix_style);
        put_text(
            buffer,
            label_x,
            area.y,
            inner_right.saturating_sub(label_x),
            label,
            status_style,
        );
        return;
    }
    let compact = format!("{glyph} {label}");
    let compact_x = if row_bg.is_some() && inner_w > display_width(&compact) {
        inner_x.saturating_add(1)
    } else {
        inner_x
    };
    put_text(
        buffer,
        compact_x,
        area.y,
        inner_right.saturating_sub(compact_x),
        &compact,
        status_style,
    );
}

/// Render the pinned `⚙ 账号与预算 ›` transparent action row (or tinted alert pill when attention is needed).
#[allow(clippy::too_many_arguments)]
fn render_fore_rsi_budget_bar(
    buffer: &mut Buffer,
    area: Rect,
    workflow_status: Option<&str>,
    budget_attention: Option<&str>,
    auth_needed: bool,
    light_theme: bool,
    config: &ClientShellConfig,
    hits: &mut ShellHitMap,
) {
    if area.width == 0 || area.height == 0 {
        return;
    }
    let is_zh = ui_language_is_chinese();
    let quota_ready =
        matches!(workflow_status, Some("paused_quota_ready")) || budget_attention == Some("ready");
    let action_needed = !auth_needed
        && !quota_ready
        && (budget_attention == Some("action")
            || matches!(
                workflow_status,
                Some("paused_quota" | "stopped_budget" | "stopped_deadline")
            ));
    let (pill_x, pill_w) = dock_inner_span(area);
    let dock = SidebarDockPalette::for_theme(light_theme);
    hits.sidebar_budget = area;

    if auth_needed || action_needed || quota_ready {
        let pick_alert_label =
            |full: &'static str, compact: &'static str, mini: &'static str| -> &'static str {
                if pill_w >= display_width(full).saturating_add(2) {
                    full
                } else if pill_w >= display_width(compact).saturating_add(2) {
                    compact
                } else {
                    mini
                }
            };
        let raw_label = if auth_needed {
            if is_zh {
                pick_alert_label(
                    BUDGET_AUTH_LABEL_ZH,
                    BUDGET_AUTH_COMPACT_LABEL_ZH,
                    BUDGET_AUTH_COMPACT_LABEL_ZH,
                )
            } else {
                pick_alert_label(
                    BUDGET_AUTH_LABEL,
                    BUDGET_AUTH_COMPACT_LABEL,
                    BUDGET_AUTH_MINI_LABEL,
                )
            }
        } else if quota_ready {
            if is_zh {
                pick_alert_label(
                    BUDGET_READY_LABEL_ZH,
                    BUDGET_READY_COMPACT_LABEL_ZH,
                    BUDGET_READY_COMPACT_LABEL_ZH,
                )
            } else {
                pick_alert_label(
                    BUDGET_READY_LABEL,
                    BUDGET_READY_COMPACT_LABEL,
                    BUDGET_READY_MINI_LABEL,
                )
            }
        } else if is_zh {
            pick_alert_label(
                BUDGET_ACTION_LABEL_ZH,
                BUDGET_ACTION_COMPACT_LABEL_ZH,
                BUDGET_ACTION_COMPACT_LABEL_ZH,
            )
        } else {
            pick_alert_label(
                BUDGET_ACTION_LABEL,
                BUDGET_ACTION_COMPACT_LABEL,
                BUDGET_ACTION_MINI_LABEL,
            )
        };
        let style = if auth_needed || action_needed {
            Style::default()
                .fg(dock.alert_fg)
                .bg(dock.alert_bg)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default()
                .fg(dock.ready_fg)
                .bg(dock.ready_bg)
                .add_modifier(Modifier::BOLD)
        };
        render_dock_pill(
            buffer,
            Rect::new(pill_x, area.y, pill_w, 1),
            raw_label,
            style,
            None,
            false,
        );
        return;
    }

    // Normal calm state: transparent background action row aligned with the top `工作进展` rail,
    // featuring a soft muted icon, crisp label, and subtle right-aligned `›` affordance.
    let (full_lbl, compact_lbl) = if is_zh {
        (BUDGET_LABEL_ZH, BUDGET_COMPACT_LABEL_ZH)
    } else {
        (BUDGET_LABEL, BUDGET_COMPACT_LABEL)
    };
    let raw_label = if pill_w >= display_width(full_lbl).saturating_add(2) {
        full_lbl
    } else {
        compact_lbl
    };
    let row_bg = config.palette.sidebar_bg;
    let icon_style = Style::default().fg(dock.muted_fg).bg(row_bg);
    let label_style = Style::default().fg(dock.action_fg).bg(row_bg);
    let chevron_style = Style::default().fg(dock.chevron_fg).bg(row_bg);
    let inner_right = pill_x.saturating_add(pill_w);
    let show_chevron = pill_w >= display_width(raw_label).saturating_add(2);
    let text_limit = if show_chevron {
        inner_right.saturating_sub(2)
    } else {
        inner_right
    };
    let mut chars = raw_label.chars();
    if let Some(first) = chars.next() {
        let icon_len = first.len_utf8();
        let after_icon = put_segment(
            buffer,
            pill_x,
            area.y,
            text_limit,
            &raw_label[..icon_len],
            icon_style,
        );
        put_text(
            buffer,
            after_icon,
            area.y,
            text_limit.saturating_sub(after_icon),
            &raw_label[icon_len..],
            label_style,
        );
    }
    if show_chevron && inner_right > pill_x {
        put_text(
            buffer,
            inner_right.saturating_sub(1),
            area.y,
            1,
            "›",
            chevron_style,
        );
    }
}

/// Render the pinned `▶ Resume` / `‖ Pause` / `■ Terminate` rounded outline button row above the footer.
fn render_fore_rsi_control_bar(
    buffer: &mut Buffer,
    area: Rect,
    ctrl: ForeRsiControlBar<'_>,
    light_theme: bool,
    config: &ClientShellConfig,
    hits: &mut ShellHitMap,
) {
    if area.width == 0 || area.height == 0 {
        return;
    }
    let is_zh = ui_language_is_chinese();
    let dock = SidebarDockPalette::for_theme(light_theme);
    let outer_bg = config.palette.sidebar_bg;
    let is_outlined = area.height >= 3;
    let (inner_x, inner_w) = dock_inner_span(area);
    let full_rect = Rect::new(inner_x, area.y, inner_w, area.height);
    let calm_bg = if is_outlined { outer_bg } else { dock.pill_bg };

    if is_session_resuming(ctrl.session_dir.as_ref()) {
        let raw_label = if is_zh {
            RESUMING_LABEL_ZH
        } else {
            RESUMING_LABEL
        };
        hits.sidebar_resume = area;
        render_dock_outline_button(
            buffer,
            full_rect,
            raw_label,
            dock.outline_fg,
            outer_bg,
            Style::default().fg(dock.muted_fg).bg(calm_bg),
            None,
        );
        return;
    }
    if let Some(finishing) = ctrl
        .stopping_status
        .or_else(|| session_stopping_mode(ctrl.session_dir.as_ref()))
    {
        let raw_label = match (finishing, is_zh) {
            (true, true) => FINISHING_LABEL_ZH,
            (true, false) => FINISHING_LABEL,
            (false, true) => PAUSING_LABEL_ZH,
            (false, false) => PAUSING_LABEL,
        };
        render_dock_outline_button(
            buffer,
            full_rect,
            raw_label,
            dock.outline_fg,
            outer_bg,
            Style::default().fg(dock.muted_fg).bg(calm_bg),
            None,
        );
        return;
    }

    let left_btn = if ctrl.can_resume {
        Some((
            if is_zh { RESUME_LABEL_ZH } else { RESUME_LABEL },
            dock.resume_border_fg,
            Style::default()
                .fg(dock.resume_fg)
                .bg(dock.resume_bg)
                .add_modifier(Modifier::BOLD),
            Some(
                Style::default()
                    .fg(dock.resume_icon_fg)
                    .bg(dock.resume_bg)
                    .add_modifier(Modifier::BOLD),
            ),
            true,
        ))
    } else if ctrl.can_pause {
        Some((
            if is_zh { PAUSE_LABEL_ZH } else { PAUSE_LABEL },
            dock.outline_fg,
            Style::default().fg(dock.pill_fg).bg(calm_bg),
            Some(
                Style::default()
                    .fg(dock.pause_icon_fg)
                    .bg(calm_bg)
                    .add_modifier(Modifier::BOLD),
            ),
            false,
        ))
    } else {
        None
    };

    let confirming = ctrl.can_finish && is_confirming_finish(ctrl.session_dir.as_ref());
    let right_btn = if ctrl.can_finish {
        let label = match (confirming, is_zh) {
            (true, true) => CONFIRM_FINISH_LABEL_ZH,
            (true, false) => CONFIRM_FINISH_LABEL,
            (false, true) => FINISH_LABEL_ZH,
            (false, false) => FINISH_LABEL,
        };
        let (border_fg, text_style, icon_style) = if confirming {
            (
                dock.confirm_border_fg,
                Style::default()
                    .fg(dock.confirm_fg)
                    .bg(dock.confirm_bg)
                    .add_modifier(Modifier::BOLD),
                None,
            )
        } else {
            (
                dock.outline_fg,
                Style::default().fg(dock.pill_fg).bg(calm_bg),
                Some(
                    Style::default()
                        .fg(dock.finish_icon_fg)
                        .bg(calm_bg)
                        .add_modifier(Modifier::BOLD),
                ),
            )
        };
        Some((label, border_fg, text_style, icon_style))
    } else {
        None
    };

    match (left_btn, right_btn) {
        (Some((raw_label, border_fg, text_style, icon_style, is_resume)), None) => {
            if is_resume {
                hits.sidebar_resume = area;
            } else {
                hits.sidebar_pause = area;
            }
            render_dock_outline_button(
                buffer, full_rect, raw_label, border_fg, outer_bg, text_style, icon_style,
            );
        }
        (None, Some((raw_label, border_fg, text_style, icon_style))) => {
            hits.sidebar_finish = area;
            render_dock_outline_button(
                buffer, full_rect, raw_label, border_fg, outer_bg, text_style, icon_style,
            );
        }
        (
            Some((_l_default, l_border_fg, l_style, l_icon_style, is_resume)),
            Some((_r_default, r_border_fg, r_style, r_icon_style)),
        ) => {
            let pair_candidates: &[(&str, &str, &str)] = match (is_zh, is_resume) {
                (true, true) => &[
                    (RESUME_LABEL_ZH, FINISH_LABEL_ZH, CONFIRM_FINISH_LABEL_ZH),
                    (
                        RESUME_LABEL_ZH,
                        FINISH_LABEL_ZH,
                        CONFIRM_FINISH_COMPACT_LABEL_ZH,
                    ),
                    (
                        RESUME_COMPACT_LABEL_ZH,
                        FINISH_LABEL_ZH,
                        CONFIRM_FINISH_COMPACT_LABEL_ZH,
                    ),
                ],
                (true, false) => &[
                    (PAUSE_LABEL_ZH, FINISH_LABEL_ZH, CONFIRM_FINISH_LABEL_ZH),
                    (
                        PAUSE_LABEL_ZH,
                        FINISH_LABEL_ZH,
                        CONFIRM_FINISH_COMPACT_LABEL_ZH,
                    ),
                    (
                        PAUSE_COMPACT_LABEL_ZH,
                        FINISH_LABEL_ZH,
                        CONFIRM_FINISH_COMPACT_LABEL_ZH,
                    ),
                ],
                (false, true) => &[
                    (RESUME_LABEL, FINISH_LABEL, CONFIRM_FINISH_LABEL),
                    (RESUME_LABEL, FINISH_COMPACT_LABEL, CONFIRM_FINISH_LABEL),
                    (
                        RESUME_LABEL,
                        FINISH_COMPACT_LABEL,
                        CONFIRM_FINISH_COMPACT_LABEL,
                    ),
                    (
                        RESUME_COMPACT_LABEL,
                        FINISH_COMPACT_LABEL,
                        CONFIRM_FINISH_COMPACT_LABEL,
                    ),
                ],
                (false, false) => &[
                    (PAUSE_LABEL, FINISH_LABEL, CONFIRM_FINISH_LABEL),
                    (PAUSE_LABEL, FINISH_COMPACT_LABEL, CONFIRM_FINISH_LABEL),
                    (
                        PAUSE_LABEL,
                        FINISH_COMPACT_LABEL,
                        CONFIRM_FINISH_COMPACT_LABEL,
                    ),
                    (
                        PAUSE_COMPACT_LABEL,
                        FINISH_COMPACT_LABEL,
                        CONFIRM_FINISH_COMPACT_LABEL,
                    ),
                ],
            };
            let chrome_overhead: u16 = if is_outlined { 4 } else { 2 };
            let (l_raw, r_normal, r_confirm) = pair_candidates
                .iter()
                .copied()
                .find(|&(cand_l, cand_rn, cand_rc)| {
                    let max_r = display_width(cand_rn).max(display_width(cand_rc));
                    inner_w
                        >= display_width(cand_l)
                            .saturating_add(max_r)
                            .saturating_add(chrome_overhead.saturating_mul(2))
                            .saturating_add(1)
                })
                .unwrap_or_else(|| pair_candidates[pair_candidates.len() - 1]);
            let r_raw = if confirming { r_confirm } else { r_normal };
            let l_text_w = display_width(l_raw);
            let r_text_w = display_width(r_raw);
            let l_min = l_text_w.saturating_add(chrome_overhead);
            let r_min = r_text_w.saturating_add(chrome_overhead);
            let gap: u16 = if l_min.saturating_add(r_min).saturating_add(2) <= inner_w {
                2
            } else {
                1
            };
            let avail = inner_w.saturating_sub(gap);
            let (l_pill_w, r_pill_w) = if l_min.saturating_add(r_min) <= avail {
                let half_l = avail / 2;
                let half_r = avail.saturating_sub(half_l);
                if l_min <= half_l && r_min <= half_r {
                    (half_l, half_r)
                } else if r_min > half_r {
                    (avail.saturating_sub(r_min), r_min)
                } else {
                    (l_min, avail.saturating_sub(l_min))
                }
            } else if l_text_w.saturating_add(r_text_w) <= avail {
                let extra = avail.saturating_sub(l_text_w.saturating_add(r_text_w));
                let l_extra = extra / 2;
                (
                    l_text_w.saturating_add(l_extra),
                    r_text_w.saturating_add(extra.saturating_sub(l_extra)),
                )
            } else {
                let half_l = avail / 2;
                (half_l, avail.saturating_sub(half_l))
            };

            let l_rect = Rect::new(inner_x, area.y, l_pill_w, area.height);
            render_dock_outline_button(
                buffer,
                l_rect,
                l_raw,
                l_border_fg,
                outer_bg,
                l_style,
                l_icon_style,
            );

            let r_x = l_rect.right().saturating_add(gap);
            if r_pill_w > 0 && r_x < area.right() {
                let r_rect = Rect::new(r_x, area.y, r_pill_w.min(area.right() - r_x), area.height);
                render_dock_outline_button(
                    buffer,
                    r_rect,
                    r_raw,
                    r_border_fg,
                    outer_bg,
                    r_style,
                    r_icon_style,
                );
                hits.sidebar_finish =
                    Rect::new(r_x, area.y, area.right().saturating_sub(r_x), area.height);
            }
            let l_hit = Rect::new(
                area.x,
                area.y,
                l_rect.right().saturating_sub(area.x),
                area.height,
            );
            if is_resume {
                hits.sidebar_resume = l_hit;
            } else {
                hits.sidebar_pause = l_hit;
            }
        }
        (None, None) => {}
    }
}
