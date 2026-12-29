// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the Herdr and ForeRSI projects

//! ForeRSI `<80`-column mobile header attention badge, status summary, and switcher rows.

use std::{borrow::Cow, collections::HashSet};

use super::super::*;
use super::controls::{
    effective_viewed_inner_session, progress_pane, root_session_dir_for, token,
    ui_language_is_chinese, workflow_status_token, AGENT_STATE_METADATA_KEY,
};
use super::tree::{
    format_wait_target_tier, localized_agent_state, localized_group_label, member_agent_state,
    member_label, member_row_visuals, member_wait_target, navigation_rows,
    truncate_member_label_preserving_seat, NavigationRow, WaitLabelTier, WORK_PROGRESS_LABEL,
    WORK_PROGRESS_LABEL_ZH,
};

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
    let has_member_state = |expected| {
        snapshot
            .panes
            .iter()
            .any(|pane| token(&pane.tokens, AGENT_STATE_METADATA_KEY) == Some(expected))
    };
    if matches!(wf_status, Some("paused_fault" | "failed" | "interrupted"))
        || has_member_state("failed")
    {
        return Some(palette.red);
    }
    if matches!(wf_status, Some("paused_quota")) || has_member_state("quota_exhausted") {
        return Some(palette.peach);
    }
    if matches!(
        wf_status,
        Some("paused_auth" | "stopped_budget" | "stopped_deadline")
    ) || has_member_state("auth_required")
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
    let styled = |fg, modifier| Style::default().fg(fg).bg(bg).add_modifier(modifier);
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
        segments.push((format!("{glyph} {label}"), styled(color, Modifier::BOLD)));
    }
    for (count, zh, en, fg, modifier) in [
        (failed, "失败", "failed", palette.red, Modifier::empty()),
        (auth, "需登录", "sign in", palette.yellow, Modifier::empty()),
        (quota, "待配额", "quota", palette.peach, Modifier::empty()),
        (running, "运行", "running", palette.green, Modifier::empty()),
        (waiting, "待命", "idle", palette.teal, Modifier::empty()),
        (
            paused,
            "暂停",
            "paused",
            palette.paused_slate(),
            Modifier::empty(),
        ),
        (retired, "退役", "retired", palette.overlay0, Modifier::DIM),
    ] {
        if count > 0 {
            segments.push((
                format!("{count} {}", if is_zh { zh } else { en }),
                styled(fg, modifier),
            ));
        }
    }
    if segments.is_empty() {
        return false;
    }
    let mut x = area.x.saturating_add(1);
    let sep_style = styled(palette.overlay0, Modifier::empty());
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
    let mk_span = |text: String, fg, bg, modifier| {
        Span::styled(text, Style::default().fg(fg).bg(bg).add_modifier(modifier))
    };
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
                let state_word = agent_state.map_or(Cow::Borrowed(""), |state| {
                    member_wait_target(member, state)
                        .and_then(|target| {
                            format_wait_target_tier(target, WaitLabelTier::Full, is_zh)
                        })
                        .unwrap_or_else(|| Cow::Borrowed(localized_agent_state(state, is_zh)))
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
                let trunc_name = truncate_member_label_preserving_seat(label, avail_before_state);
                let pad_cells = content_width
                    .saturating_sub(lead_w.saturating_add(display_width(&trunc_name)))
                    .saturating_sub(state_w)
                    .max(1);
                let mut spans = vec![
                    mk_span(lead.to_owned(), palette.overlay0, bg, Modifier::DIM),
                    Span::styled(icon, icon_style),
                    Span::styled(" ", Style::default().bg(bg)),
                    Span::styled(trunc_name, name_style),
                ];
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
