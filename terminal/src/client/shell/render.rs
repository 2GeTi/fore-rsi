use super::*;

#[path = "../shell/overlays.rs"]
mod overlays;
#[path = "../shell/sidebar.rs"]
pub(in crate::client::shell) mod sidebar;
#[path = "../shell/sidebar_fore_rsi/mod.rs"]
pub(in crate::client::shell) mod sidebar_fore_rsi;
#[path = "../shell/tabs.rs"]
mod tabs;

pub(super) use super::agent_sidebar::ordered_agent_pane_ids;
pub(super) use super::aggregate_navigation::navigator_rows as client_navigator_rows;
pub(super) use overlays::{render_client_overlay, render_context_menu, render_global_menu};
pub(super) use sidebar::{render_collapsed_sidebar, workspace_entries};
pub(super) use sidebar_fore_rsi::{render_endpoint_sidebar, render_sidebar};
pub(super) use tabs::{render_tab_bar, tab_bar_status_width};

pub(in crate::client::shell) fn render_sidebar_background(
    buffer: &mut Buffer,
    area: Rect,
    palette: &Palette,
) {
    buffer.set_style(area, Style::default().bg(palette.sidebar_bg));
    let separator_x = area.right().saturating_sub(1);
    for y in area.y..area.bottom() {
        if let Some(cell) = buffer.cell_mut((separator_x, y)) {
            cell.set_symbol("│");
            cell.set_style(Style::default().fg(palette.surface_dim));
        }
    }
}

pub(super) fn render_mode_bar(
    buffer: &mut Buffer,
    pane_area: Rect,
    mode: ClientShellMode,
    copy_mode: Option<&ClientCopyModeState>,
    endpoint_error: Option<&str>,
    fore_rsi: bool,
    fore_rsi_stop_armed: bool,
    update_available: bool,
    keybinds: &LiveKeybindConfig,
    palette: &Palette,
) -> Option<Rect> {
    if (mode == ClientShellMode::Terminal && endpoint_error.is_none() && !fore_rsi_stop_armed)
        || pane_area.is_empty()
    {
        return None;
    }
    let is_zh = fore_rsi && sidebar_fore_rsi::ui_language_is_chinese();

    let bar = Rect::new(
        pane_area.x,
        pane_area.y + pane_area.height.saturating_sub(1),
        pane_area.width,
        1,
    );
    let base = Style::default().fg(palette.overlay0).bg(palette.panel_bg);
    for x in bar.x..bar.x + bar.width {
        buffer[(x, bar.y)].set_symbol(" ").set_style(base);
    }

    let key = Style::default()
        .fg(palette.accent)
        .bg(palette.panel_bg)
        .add_modifier(Modifier::BOLD);
    let badge_fg = match palette.panel_bg {
        ratatui::style::Color::Reset => palette.surface_dim,
        color => color,
    };
    let mode_style = Style::default()
        .fg(badge_fg)
        .bg(if mode == ClientShellMode::Resize {
            palette.mauve
        } else {
            palette.accent
        })
        .add_modifier(Modifier::BOLD);
    let prefix = keybinds.primary_prefix_label();
    let prefix_rhs = |bindings: &crate::config::ActionKeybinds| {
        bindings
            .prefix_rhs_label()
            .unwrap_or_else(|| "unset".to_owned())
    };

    let mut segments = Vec::<(String, Style)>::new();
    if fore_rsi_stop_armed {
        let stop_style = Style::default()
            .fg(badge_fg)
            .bg(palette.yellow)
            .add_modifier(Modifier::BOLD);
        let detach = prefix_rhs(&keybinds.keybinds.detach);
        if is_zh {
            segments.extend([
                (" 退出 ".to_owned(), stop_style),
                (" 再按一次 ".to_owned(), base),
                ("Ctrl+C".to_owned(), key),
                (" 停止会话  ".to_owned(), base),
                (prefix, key),
                (" 再按 ".to_owned(), base),
                (detach, key),
                (" 后台运行".to_owned(), base),
            ]);
        } else {
            segments.extend([
                (" EXIT ".to_owned(), stop_style),
                (" Press ".to_owned(), base),
                ("Ctrl+C".to_owned(), key),
                (" again to stop session  ".to_owned(), base),
                (prefix, key),
                (" then ".to_owned(), base),
                (detach, key),
                (" detach".to_owned(), base),
            ]);
        }
    } else if let Some(error) = endpoint_error {
        segments.extend([
            (
                if is_zh { " 错误 " } else { " ERROR " }.to_owned(),
                mode_style,
            ),
            (format!(" {error}"), base),
        ]);
    } else {
        match mode {
            ClientShellMode::Prefix => {
                if is_zh {
                    segments.extend([
                        (" 前缀 ".to_owned(), mode_style),
                        (" ".to_owned(), base),
                        ("esc".to_owned(), key),
                        (" 取消  ".to_owned(), base),
                        (prefix, key),
                        (" 发送前缀  ".to_owned(), base),
                        (prefix_rhs(&keybinds.keybinds.workspace_picker), key),
                        (" 工作区导航  ".to_owned(), base),
                        (prefix_rhs(&keybinds.keybinds.help), key),
                        (" 快捷键".to_owned(), base),
                    ]);
                } else {
                    segments.extend([
                        (" PREFIX ".to_owned(), mode_style),
                        (" ".to_owned(), base),
                        ("esc".to_owned(), key),
                        (" cancel  ".to_owned(), base),
                        (prefix, key),
                        (" send prefix  ".to_owned(), base),
                        (prefix_rhs(&keybinds.keybinds.workspace_picker), key),
                        (" workspace nav  ".to_owned(), base),
                        (prefix_rhs(&keybinds.keybinds.help), key),
                        (" keybinds".to_owned(), base),
                    ]);
                }
            }
            ClientShellMode::Navigate => {
                if is_zh {
                    segments.extend([
                        (" 导航 ".to_owned(), mode_style),
                        (" esc 返回  ".to_owned(), base),
                        ("↑/↓".to_owned(), key),
                        (" 工作区  ".to_owned(), base),
                        ("tab".to_owned(), key),
                        (" 窗格  ".to_owned(), base),
                        (prefix_rhs(&keybinds.keybinds.help), key),
                        (" 快捷键".to_owned(), base),
                    ]);
                } else {
                    segments.extend([
                        (" NAVIGATE ".to_owned(), mode_style),
                        (" esc back  ".to_owned(), base),
                        ("↑/↓".to_owned(), key),
                        (" workspace  ".to_owned(), base),
                        ("tab".to_owned(), key),
                        (" pane  ".to_owned(), base),
                        (prefix_rhs(&keybinds.keybinds.help), key),
                        (" keybinds".to_owned(), base),
                    ]);
                }
            }
            ClientShellMode::Resize => {
                if is_zh {
                    segments.extend([
                        (" 缩放 ".to_owned(), mode_style),
                        ("  ".to_owned(), base),
                        ("h/l".to_owned(), key),
                        (" 宽度  ".to_owned(), base),
                        ("j/k".to_owned(), key),
                        (" 高度  ".to_owned(), base),
                        ("esc".to_owned(), key),
                        (" 完成".to_owned(), base),
                    ]);
                } else {
                    segments.extend([
                        (" RESIZE ".to_owned(), mode_style),
                        ("  ".to_owned(), base),
                        ("h/l".to_owned(), key),
                        (" width  ".to_owned(), base),
                        ("j/k".to_owned(), key),
                        (" height  ".to_owned(), base),
                        ("esc".to_owned(), key),
                        (" done".to_owned(), base),
                    ]);
                }
            }
            ClientShellMode::Copy => {
                let copy_mode = copy_mode?;
                let copy_badge = if is_zh { " 复制 " } else { " COPY " };
                if let Some(prompt) = copy_mode.search_prompt.as_ref() {
                    let marker = match prompt.direction {
                        crate::api::schema::PaneCopySearchDirection::Forward => "/",
                        crate::api::schema::PaneCopySearchDirection::Backward => "?",
                    };
                    buffer.set_stringn(
                        bar.x,
                        bar.y,
                        copy_badge,
                        usize::from(bar.width),
                        mode_style,
                    );
                    let prefix = 8.min(bar.width);
                    if bar.width >= 8 {
                        buffer.set_string(bar.x + 7, bar.y, marker, key);
                    }
                    let footer = if is_zh {
                        "  enter 搜索  esc 取消"
                    } else {
                        "  enter search  esc cancel"
                    };
                    let footer_width = if bar.width >= 50 {
                        display_width(footer)
                    } else {
                        0
                    };
                    let field = Rect::new(
                        bar.x + prefix,
                        bar.y,
                        bar.width.saturating_sub(prefix + footer_width),
                        1,
                    );
                    if let Some(cursor) = text_editor::render(
                        buffer,
                        field,
                        &prompt.query,
                        Style::default().fg(palette.text).bg(palette.panel_bg),
                    ) {
                        buffer[(cursor.x, cursor.y)]
                            .set_style(Style::default().fg(palette.panel_bg).bg(palette.text));
                    }
                    if footer_width > 0 {
                        buffer.set_string(bar.right() - footer_width, bar.y, footer, base);
                    }
                    return Some(bar);
                } else {
                    let select = match (copy_mode.selection.is_some(), is_zh) {
                        (true, true) => "选择中",
                        (false, true) => "选择",
                        (true, false) => "selecting",
                        (false, false) => "select",
                    };
                    let match_status = copy_mode
                        .search_current_global
                        .map(|current| format!(" {}/{}", current + 1, copy_mode.search_total))
                        .or_else(|| (!copy_mode.search_query.is_empty()).then(|| " 0/0".to_owned()))
                        .unwrap_or_default();
                    let (exit_keys, exit_label) = match (
                        copy_mode.search_query.is_empty() && copy_mode.selection.is_none(),
                        is_zh,
                    ) {
                        (true, true) => ("q/esc", " 退出"),
                        (false, true) => ("esc", " 清除  q 退出"),
                        (true, false) => ("q/esc", " exit"),
                        (false, false) => ("esc", " clear  q exit"),
                    };
                    segments.extend([
                        (copy_badge.to_owned(), mode_style),
                        (" ".to_owned(), base),
                        ("h/j/k/l w/b/e { }".to_owned(), key),
                        (if is_zh { " 移动  " } else { " move  " }.to_owned(), base),
                        ("/ ?".to_owned(), key),
                        (if is_zh { " 搜索  " } else { " search  " }.to_owned(), base),
                        ("n/N".to_owned(), key),
                        (
                            if is_zh {
                                format!(" 重复{match_status}  ")
                            } else {
                                format!(" repeat{match_status}  ")
                            },
                            base,
                        ),
                        ("v/space".to_owned(), key),
                        (format!(" {select}  "), base),
                        ("y/enter".to_owned(), key),
                        (if is_zh { " 复制  " } else { " copy  " }.to_owned(), base),
                        (exit_keys.to_owned(), key),
                        (exit_label.to_owned(), base),
                    ]);
                }
            }
            ClientShellMode::Terminal => unreachable!(),
        }
    }

    let mut x = bar.x;
    let end = bar.x + bar.width;
    for (text, style) in segments {
        if x >= end {
            break;
        }
        let remaining = end - x;
        buffer.set_stringn(x, bar.y, &text, usize::from(remaining), style);
        x = x.saturating_add(
            u16::try_from(UnicodeWidthStr::width(text.as_str()))
                .unwrap_or(u16::MAX)
                .min(remaining),
        );
    }
    if update_available && mode == ClientShellMode::Navigate {
        let update_label = if is_zh { " 可更新" } else { " update ready" };
        let width = display_width(update_label).min(bar.width);
        let area = Rect::new(bar.right().saturating_sub(width), bar.y, width, 1);
        buffer.set_style(area, Style::default().bg(palette.panel_bg));
        put_right_text(
            buffer,
            area,
            area.y,
            update_label,
            Style::default()
                .fg(palette.accent)
                .bg(palette.panel_bg)
                .add_modifier(Modifier::BOLD),
        );
    }
    Some(bar)
}

pub(super) struct ShellRenderState<'a> {
    pub(super) machine_diagnostics: &'a super::machine_diagnostics::MachineDiagnostics,
    pub(super) endpoints: &'a [ClientShellEndpoint],
    pub(super) active_endpoint_id: &'a ClientEndpointId,
    pub(super) collapsed_endpoints: &'a HashSet<ClientEndpointId>,
    pub(super) collapsed_groups: &'a HashSet<String>,
    pub(super) remote_collapsed_groups: &'a HashMap<ClientEndpointId, HashSet<String>>,
    pub(super) workspace_scroll: &'a mut usize,
    pub(super) agent_scroll: &'a mut usize,
    pub(super) tab_scroll: &'a mut usize,
    pub(super) reveal_focused_workspace: &'a mut bool,
    pub(super) reveal_focused_tab: &'a mut bool,
    pub(super) sidebar_collapsed: bool,
    pub(super) kitty_brand_logo: bool,
    pub(super) sidebar_is_light: bool,
    pub(super) sidebar_section_split: f32,
    pub(super) tab_drag_insert_index: Option<usize>,
    pub(super) selected_workspace_id: Option<&'a WorkspaceNavigationTarget>,
    pub(super) reveal_navigation_workspace: &'a mut bool,
    pub(super) dragged_workspace_id: Option<&'a str>,
    pub(super) workspace_drop_indicator_row: Option<u16>,
}

/// Lay out the pinned shortcut and the scrollable tree as one sidebar in every client view.
pub(super) fn render_sidebar_panel(
    buffer: &mut Buffer,
    area: Rect,
    snapshot: &ClientShellSnapshot,
    config: &ClientShellConfig,
    state: &mut ShellRenderState<'_>,
    hits: &mut ShellHitMap,
    workflow_sidebar: bool,
) {
    let tree = sidebar_fore_rsi::render_progress_shortcuts(
        buffer,
        area,
        snapshot,
        config,
        state,
        hits,
        workflow_sidebar,
    );
    match (state.endpoints.len() > 1, state.sidebar_collapsed) {
        (true, true) => {
            super::endpoint_sidebar::render_collapsed(buffer, tree, config, state, hits)
        }
        (true, false) => render_endpoint_sidebar(buffer, tree, config, state, hits),
        (false, true) => render_collapsed_sidebar(
            buffer,
            tree,
            snapshot,
            config,
            state
                .selected_workspace_id
                .map(|target| target.workspace_id.as_str()),
            hits,
        ),
        (false, false) => render_sidebar(
            buffer,
            tree,
            snapshot,
            config,
            state,
            hits,
            workflow_sidebar,
        ),
    }
    if !hits.sidebar_divider.is_empty() {
        hits.sidebar_divider = Rect::new(area.right() - 1, area.y, 1, area.height);
    }
}

pub(super) fn render_shell(
    buffer: &mut Buffer,
    layout: ClientShellLayout,
    snapshot: &ClientShellSnapshot,
    config: &ClientShellConfig,
    mut state: ShellRenderState<'_>,
) -> ShellHitMap {
    let mut hits = ShellHitMap::default();
    if layout.mobile_header.height > 0 {
        super::mobile::render_mobile_header(
            buffer,
            layout.mobile_header,
            snapshot,
            config,
            &mut hits,
        );
    }
    if layout.sidebar.width > 0 {
        render_sidebar_panel(
            buffer,
            layout.sidebar,
            snapshot,
            config,
            &mut state,
            &mut hits,
            layout.workflow_sidebar,
        );
    }
    if layout.tab_bar.height > 0 {
        render_tab_bar(
            buffer,
            layout.tab_bar,
            snapshot,
            config,
            state.tab_scroll,
            state.reveal_focused_tab,
            state.tab_drag_insert_index,
            &mut hits,
        );
    }
    if !config.mouse_capture {
        hits.sidebar_divider = Rect::default();
        hits.sidebar_section_divider = Rect::default();
        hits.workspace_scrollbar = Rect::default();
        hits.agent_scrollbar = Rect::default();
        hits.agent_sort_toggle = Rect::default();
        hits.new_workspace = Rect::default();
        hits.sidebar_resume = Rect::default();
        hits.sidebar_pause = Rect::default();
        hits.sidebar_finish = Rect::default();
        hits.sidebar_detach = Rect::default();
        hits.language_toggle = Rect::default();
        hits.global_launcher = Rect::default();
        hits.machines.clear();
        hits.workspaces.clear();
        hits.agents.clear();
        hits.endpoint_agents.clear();
        hits.fore_rsi_view_switches.clear();
        hits.fore_rsi_inner_toggles.clear();
        hits.tab_scroll_left = Rect::default();
        hits.tab_scroll_right = Rect::default();
        hits.new_tab = Rect::default();
        hits.pane_splits.clear();
    }
    hits
}

pub(super) fn put_right_text(buffer: &mut Buffer, area: Rect, y: u16, text: &str, style: Style) {
    let width = display_width(text).min(area.width);
    put_text(
        buffer,
        area.right().saturating_sub(width),
        y,
        width,
        text,
        style,
    );
}

pub(super) fn put_segment(
    buffer: &mut Buffer,
    x: u16,
    y: u16,
    right: u16,
    text: &str,
    style: Style,
) -> u16 {
    let width = display_width(text).min(right.saturating_sub(x));
    put_text(buffer, x, y, width, text, style);
    x.saturating_add(width)
}

pub(super) fn put_text(buffer: &mut Buffer, x: u16, y: u16, width: u16, text: &str, style: Style) {
    if width == 0 || y >= buffer.area.bottom() || x >= buffer.area.right() {
        return;
    }
    buffer.set_stringn(x, y, text, width as usize, style);
}

pub(super) fn display_width(text: &str) -> u16 {
    UnicodeWidthStr::width(text).min(u16::MAX as usize) as u16
}
