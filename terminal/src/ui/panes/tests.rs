//! Regression tests for pane layout, borders, scrollbars, selection styling, and dormant views.

use ratatui::{
    layout::{Direction, Rect},
    style::{Color, Modifier, Style},
    widgets::Borders,
    Frame,
};

use super::dormant::{dormant_pane_layout_and_metrics, render_dormant_ansi_text};
use super::layout::{apply_pane_chrome, compute_pane_infos, pane_inner_rect};
use super::render::{pane_border_title, render_pane_borders};
use super::selection::{
    automatic_selection_bg, automatic_selection_style, relative_luminance,
    render_selection_highlight,
};
use crate::app::state::Palette;
use crate::app::AppState;
use crate::config::PaneBordersConfig;
use crate::input::selection::Selection;
use crate::layout::{PaneId, PaneInfo};
use crate::terminal::{TerminalRuntime, TerminalRuntimeRegistry, TerminalState};
use crate::ui::text::display_width;
use crate::workspace::Workspace;

fn render_view_pane_borders(
    app: &AppState,
    ws: &Workspace,
    split_borders: &[crate::layout::SplitBorder],
    frame: &mut Frame,
) {
    render_pane_borders(app, ws, &app.view.pane_infos, split_borders, frame);
}

#[test]
fn unavailable_pane_renders_restore_failure_without_a_runtime() {
    let mut app = AppState::test_new();
    app.workspaces = vec![Workspace::test_new("unavailable")];
    app.active = Some(0);
    app.ensure_test_terminals();
    let pane_id = app.workspaces[0].tabs[0].root_pane;
    let terminal_id = app.workspaces[0].terminal_id(pane_id).unwrap().clone();
    app.terminals.get_mut(&terminal_id).unwrap().restore_error =
        Some("Saved directory is unavailable. Restart to retry.".into());
    let runtimes = TerminalRuntimeRegistry::new();
    let area = Rect::new(0, 0, 80, 24);
    let layout = crate::ui::compute_tab_surface_for(
        &app,
        &runtimes,
        Some(crate::ui::TabSurfaceTarget {
            workspace_index: 0,
            tab_index: 0,
        }),
        area,
        false,
        Default::default(),
    );
    let (buffer, cursor, _, _) =
        crate::server::render_stream::render_tab_surface_virtual(&app, &runtimes, layout, area);
    let text: String = buffer.content.iter().map(|cell| cell.symbol()).collect();
    assert!(text.contains("Saved directory is unavailable."));
    assert!(cursor.is_none_or(|cursor| !cursor.visible));
}

#[test]
fn pane_border_title_trims_and_truncates() {
    assert_eq!(
        pane_border_title(" claude ", 20).as_deref(),
        Some(" claude ")
    );
    assert_eq!(pane_border_title("", 20), None);
    assert_eq!(pane_border_title("abcdef", 8).as_deref(), Some(" abc… "));
    assert_eq!(pane_border_title("abcdef", 4), None);
}

#[test]
fn pane_border_title_truncates_cjk_by_display_width() {
    let title = pane_border_title("1 模块组织（已定）", 12).unwrap();

    assert_eq!(title, " 1 模块… ");
    assert!(display_width(title.as_str()) <= 10);
}

#[test]
fn pane_border_renderer_places_adjacent_cjk_by_display_width() {
    let mut app = AppState::test_new();
    app.view.terminal_area = Rect::new(0, 0, 12, 3);
    let ws = Workspace::test_new("test");
    let pane_id = ws.tabs[0].root_pane;
    app.view.pane_infos = vec![PaneInfo {
        id: pane_id,
        rect: Rect::new(0, 0, 12, 3),
        inner_rect: Rect::default(),
        scrollbar_rect: None,
        borders: Borders::ALL,
        is_focused: false,
    }];

    let terminal_id = ws.tabs[0].panes[&pane_id].attached_terminal_id.clone();
    let mut terminal_state = TerminalState::new(terminal_id.clone(), "/tmp".into());
    terminal_state.set_manual_label("1 模块组织（已定）".into());
    app.terminals.insert(terminal_id, terminal_state);

    let mut terminal = ratatui::Terminal::new(ratatui::backend::TestBackend::new(12, 3)).unwrap();
    terminal
        .draw(|frame| render_view_pane_borders(&app, &ws, &[], frame))
        .unwrap();

    let buffer = terminal.backend().buffer();
    assert_eq!(buffer[(4, 0)].symbol(), "模");
    assert_eq!(buffer[(5, 0)].symbol(), " ");
    assert_eq!(buffer[(6, 0)].symbol(), "块");
}

#[test]
fn default_horizontal_split_uses_one_shared_divider_column() {
    let mut workspace = Workspace::test_new("test");
    let root = workspace.tabs[0].root_pane;
    let right = workspace.test_split(Direction::Horizontal);
    workspace.tabs[0].layout.focus_pane(root);

    let infos = apply_pane_chrome(
        workspace.tabs[0].layout.panes(Rect::new(0, 0, 100, 20)),
        PaneBordersConfig::Auto,
        false,
        true,
    );
    let left = infos.iter().find(|info| info.id == root).unwrap();
    let right = infos.iter().find(|info| info.id == right).unwrap();

    assert_eq!(left.rect.x + left.rect.width, right.rect.x);
    assert!(!left.borders.contains(Borders::RIGHT));
    assert!(right.borders.contains(Borders::LEFT));
}

#[test]
fn default_vertical_split_uses_one_shared_divider_row() {
    let mut workspace = Workspace::test_new("test");
    let root = workspace.tabs[0].root_pane;
    let bottom = workspace.test_split(Direction::Vertical);
    workspace.tabs[0].layout.focus_pane(root);

    let infos = apply_pane_chrome(
        workspace.tabs[0].layout.panes(Rect::new(0, 0, 100, 20)),
        PaneBordersConfig::Auto,
        false,
        true,
    );
    let top = infos.iter().find(|info| info.id == root).unwrap();
    let bottom = infos.iter().find(|info| info.id == bottom).unwrap();

    assert_eq!(top.rect.y + top.rect.height, bottom.rect.y);
    assert!(!top.borders.contains(Borders::BOTTOM));
    assert!(bottom.borders.contains(Borders::TOP));
}

#[test]
fn disabled_outer_borders_keep_only_shared_pane_dividers() {
    let mut workspace = Workspace::test_new("test");
    let root = workspace.tabs[0].root_pane;
    let right = workspace.test_split(Direction::Horizontal);
    workspace.tabs[0].layout.focus_pane(root);

    let infos = apply_pane_chrome(
        workspace.tabs[0].layout.panes(Rect::new(0, 0, 100, 20)),
        PaneBordersConfig::Auto,
        false,
        false,
    );
    let left = infos.iter().find(|info| info.id == root).unwrap();
    let right = infos.iter().find(|info| info.id == right).unwrap();

    assert_eq!(left.borders, Borders::NONE);
    assert_eq!(right.borders, Borders::LEFT);
}

#[test]
fn pane_gaps_keep_independent_bordered_panes() {
    let mut workspace = Workspace::test_new("test");
    let root = workspace.tabs[0].root_pane;
    let right = workspace.test_split(Direction::Horizontal);
    workspace.tabs[0].layout.focus_pane(root);

    let infos = apply_pane_chrome(
        workspace.tabs[0].layout.panes(Rect::new(0, 0, 100, 20)),
        PaneBordersConfig::Auto,
        true,
        true,
    );
    let left = infos.iter().find(|info| info.id == root).unwrap();
    let right = infos.iter().find(|info| info.id == right).unwrap();

    assert_eq!(left.rect.x + left.rect.width, right.rect.x);
    assert_eq!(left.borders, Borders::ALL);
    assert_eq!(right.borders, Borders::ALL);
}

#[test]
fn borderless_pane_gaps_add_one_empty_cell_between_panes() {
    let mut workspace = Workspace::test_new("test");
    let root = workspace.tabs[0].root_pane;
    let right = workspace.test_split(Direction::Horizontal);
    workspace.tabs[0].layout.focus_pane(root);

    let infos = apply_pane_chrome(
        workspace.tabs[0].layout.panes(Rect::new(0, 0, 100, 20)),
        PaneBordersConfig::Off,
        true,
        true,
    );
    let left = infos.iter().find(|info| info.id == root).unwrap();
    let right = infos.iter().find(|info| info.id == right).unwrap();

    assert_eq!(left.rect, Rect::new(0, 0, 49, 20));
    assert_eq!(right.rect, Rect::new(50, 0, 50, 20));
    assert!(left.borders.is_empty());
    assert!(right.borders.is_empty());
}

#[test]
fn disabled_pane_borders_make_inner_rect_equal_visual_rect() {
    let mut workspace = Workspace::test_new("test");
    workspace.test_split(Direction::Horizontal);

    let infos = apply_pane_chrome(
        workspace.tabs[0].layout.panes(Rect::new(0, 0, 100, 20)),
        PaneBordersConfig::Off,
        false,
        true,
    );

    for info in infos {
        assert!(info.borders.is_empty());
        assert_eq!(pane_inner_rect(info.rect, info.borders), info.rect);
    }
}

#[test]
fn always_pane_borders_frame_lone_pane() {
    let workspace = Workspace::test_new("test");
    let area = Rect::new(0, 0, 100, 20);

    let default_infos = apply_pane_chrome(
        workspace.tabs[0].layout.panes(area),
        PaneBordersConfig::Auto,
        false,
        true,
    );
    assert_eq!(default_infos[0].borders, Borders::NONE);

    let framed_infos = apply_pane_chrome(
        workspace.tabs[0].layout.panes(area),
        PaneBordersConfig::Always,
        false,
        true,
    );
    assert_eq!(framed_infos[0].borders, Borders::ALL);

    let no_outer_infos = apply_pane_chrome(
        workspace.tabs[0].layout.panes(area),
        PaneBordersConfig::Always,
        false,
        false,
    );
    assert_eq!(no_outer_infos[0].borders, Borders::NONE);
}

#[test]
fn global_pane_border_renderer_composes_junctions_and_focus_style() {
    let mut app = AppState::test_new();
    app.view.terminal_area = Rect::new(0, 0, 4, 4);
    app.view.pane_infos = vec![
        PaneInfo {
            id: PaneId::from_raw(1),
            rect: Rect::new(0, 0, 2, 2),
            inner_rect: Rect::default(),
            scrollbar_rect: None,
            borders: Borders::TOP | Borders::LEFT,
            is_focused: true,
        },
        PaneInfo {
            id: PaneId::from_raw(2),
            rect: Rect::new(2, 0, 2, 2),
            inner_rect: Rect::default(),
            scrollbar_rect: None,
            borders: Borders::TOP | Borders::LEFT | Borders::RIGHT,
            is_focused: false,
        },
        PaneInfo {
            id: PaneId::from_raw(3),
            rect: Rect::new(0, 2, 2, 2),
            inner_rect: Rect::default(),
            scrollbar_rect: None,
            borders: Borders::TOP | Borders::LEFT | Borders::BOTTOM,
            is_focused: false,
        },
        PaneInfo {
            id: PaneId::from_raw(4),
            rect: Rect::new(2, 2, 2, 2),
            inner_rect: Rect::default(),
            scrollbar_rect: None,
            borders: Borders::ALL,
            is_focused: false,
        },
    ];
    let split_borders = vec![
        crate::layout::SplitBorder {
            pos: 2,
            direction: Direction::Horizontal,
            ratio: 0.5,
            area: Rect::new(0, 0, 4, 4),
            path: vec![],
        },
        crate::layout::SplitBorder {
            pos: 2,
            direction: Direction::Vertical,
            ratio: 0.5,
            area: Rect::new(0, 0, 4, 4),
            path: vec![false],
        },
    ];
    let ws = Workspace::test_new("test");
    let mut terminal = ratatui::Terminal::new(ratatui::backend::TestBackend::new(4, 4)).unwrap();

    terminal
        .draw(|frame| render_view_pane_borders(&app, &ws, &split_borders, frame))
        .unwrap();

    let buffer = terminal.backend().buffer();
    assert_eq!(buffer[(2, 2)].symbol(), "┼");
    assert_eq!(buffer[(2, 2)].style().fg, Some(app.palette.accent));
    assert_eq!(buffer[(2, 1)].symbol(), "│");
    assert_eq!(buffer[(2, 1)].style().fg, Some(app.palette.accent));
}

#[test]
fn gapped_pane_focus_does_not_color_neighbor_border() {
    let mut app = AppState::test_new();
    app.pane_gaps = true;
    app.view.terminal_area = Rect::new(0, 0, 4, 3);
    app.view.pane_infos = vec![
        PaneInfo {
            id: PaneId::from_raw(1),
            rect: Rect::new(0, 0, 2, 3),
            inner_rect: Rect::default(),
            scrollbar_rect: None,
            borders: Borders::ALL,
            is_focused: true,
        },
        PaneInfo {
            id: PaneId::from_raw(2),
            rect: Rect::new(2, 0, 2, 3),
            inner_rect: Rect::default(),
            scrollbar_rect: None,
            borders: Borders::ALL,
            is_focused: false,
        },
    ];
    let ws = Workspace::test_new("test");
    let mut terminal = ratatui::Terminal::new(ratatui::backend::TestBackend::new(4, 3)).unwrap();

    terminal
        .draw(|frame| render_view_pane_borders(&app, &ws, &[], frame))
        .unwrap();

    let buffer = terminal.backend().buffer();
    assert_eq!(buffer[(1, 1)].style().fg, Some(app.palette.accent));
    assert_eq!(buffer[(2, 1)].style().fg, Some(app.palette.overlay0));
}

#[tokio::test]
async fn pane_scrollbar_gutter_is_reserved_before_scrollback_exists() {
    let mut app = AppState::test_new();
    let mut workspace = Workspace::test_new("test");
    let root_pane = workspace.tabs[0].root_pane;
    workspace.tabs[0].runtimes.insert(
        root_pane,
        TerminalRuntime::test_with_scrollback_bytes(40, 8, 1024, b"ready\n"),
    );
    app.workspaces = vec![workspace];
    app.active = Some(0);

    let area = Rect::new(10, 3, 40, 8);
    let terminal_runtimes = TerminalRuntimeRegistry::new();
    let infos = compute_pane_infos(
        &app,
        &terminal_runtimes,
        area,
        false,
        crate::kitty_graphics::HostCellSize::default(),
    );
    let info = &infos[0];

    assert_eq!(info.rect, area);
    assert_eq!(info.scrollbar_rect, None);
    assert_eq!(info.inner_rect, Rect::new(10, 3, 39, 8));
}

#[tokio::test]
async fn alternate_screen_reclaims_scrollbar_gutter_and_restores_it_on_exit() {
    let mut app = AppState::test_new();
    let mut workspace = Workspace::test_new("test");
    let root_pane = workspace.tabs[0].root_pane;
    workspace.tabs[0].runtimes.insert(
        root_pane,
        TerminalRuntime::test_with_scrollback_bytes(
            40,
            8,
            1024,
            b"one\ntwo\nthree\nfour\nfive\nsix\nseven\neight\nnine\nten\n",
        ),
    );
    app.workspaces = vec![workspace];
    app.active = Some(0);

    let area = Rect::new(10, 3, 40, 8);
    let terminal_runtimes = TerminalRuntimeRegistry::new();
    let assert_geometry = |expected_width, has_scrollbar| {
        let infos = compute_pane_infos(
            &app,
            &terminal_runtimes,
            area,
            true,
            crate::kitty_graphics::HostCellSize::default(),
        );
        assert_eq!(
            infos[0].inner_rect,
            Rect::new(area.x, area.y, expected_width, area.height)
        );
        assert_eq!(infos[0].scrollbar_rect.is_some(), has_scrollbar);
        assert_eq!(
            app.workspaces[0].tabs[0].runtimes[&root_pane].current_size(),
            (area.height, expected_width)
        );
    };

    assert_geometry(39, true);
    app.workspaces[0].tabs[0].runtimes[&root_pane].test_process_pty_bytes(b"\x1b[?1049h");
    assert_geometry(40, false);
    app.workspaces[0].tabs[0].runtimes[&root_pane].test_process_pty_bytes(b"\x1b[?1049l");
    assert_geometry(39, true);
}

#[tokio::test]
async fn zoomed_pane_scrollbar_gutter_is_reserved_before_scrollback_exists() {
    let mut app = AppState::test_new();
    let mut workspace = Workspace::test_new("test");
    workspace.zoomed = true;
    let root_pane = workspace.tabs[0].root_pane;
    workspace.tabs[0].runtimes.insert(
        root_pane,
        TerminalRuntime::test_with_scrollback_bytes(40, 8, 1024, b"ready\n"),
    );
    app.workspaces = vec![workspace];
    app.active = Some(0);

    let area = Rect::new(10, 3, 40, 8);
    let terminal_runtimes = TerminalRuntimeRegistry::new();
    let infos = compute_pane_infos(
        &app,
        &terminal_runtimes,
        area,
        false,
        crate::kitty_graphics::HostCellSize::default(),
    );
    let info = &infos[0];

    assert_eq!(info.rect, area);
    assert_eq!(info.scrollbar_rect, None);
    assert_eq!(info.inner_rect, Rect::new(10, 3, 39, 8));
}

#[tokio::test]
async fn zoomed_multi_pane_keeps_border_space() {
    let mut app = AppState::test_new();
    let mut workspace = Workspace::test_new("test");
    let focused_pane = workspace.test_split(Direction::Horizontal);
    workspace.zoomed = true;
    workspace.tabs[0].runtimes.insert(
        focused_pane,
        TerminalRuntime::test_with_scrollback_bytes(40, 8, 1024, b"ready\n"),
    );
    app.workspaces = vec![workspace];
    app.active = Some(0);

    let area = Rect::new(10, 3, 40, 8);
    let terminal_runtimes = TerminalRuntimeRegistry::new();
    let infos = compute_pane_infos(
        &app,
        &terminal_runtimes,
        area,
        false,
        crate::kitty_graphics::HostCellSize::default(),
    );
    let info = &infos[0];

    assert_eq!(info.id, focused_pane);
    assert_eq!(info.rect, area);
    assert_eq!(info.scrollbar_rect, None);
    assert_eq!(info.inner_rect, Rect::new(11, 4, 37, 6));
}

#[tokio::test]
async fn tiny_pane_does_not_reserve_scrollbar_gutter() {
    let mut app = AppState::test_new();
    let mut workspace = Workspace::test_new("test");
    let root_pane = workspace.tabs[0].root_pane;
    workspace.tabs[0].runtimes.insert(
        root_pane,
        TerminalRuntime::test_with_scrollback_bytes(4, 8, 1024, b"ready\n"),
    );
    app.workspaces = vec![workspace];
    app.active = Some(0);

    let area = Rect::new(10, 3, 4, 8);
    let terminal_runtimes = TerminalRuntimeRegistry::new();
    let infos = compute_pane_infos(
        &app,
        &terminal_runtimes,
        area,
        false,
        crate::kitty_graphics::HostCellSize::default(),
    );
    let info = &infos[0];

    assert_eq!(info.rect, area);
    assert_eq!(info.scrollbar_rect, None);
    assert_eq!(info.inner_rect, area);
}

#[tokio::test]
async fn pane_scrollbar_setting_controls_reserved_column() {
    let mut app = AppState::test_new();
    let mut workspace = Workspace::test_new("test");
    let root_pane = workspace.tabs[0].root_pane;
    workspace.tabs[0].runtimes.insert(
        root_pane,
        TerminalRuntime::test_with_scrollback_bytes(
            40,
            8,
            1024,
            b"one\ntwo\nthree\nfour\nfive\nsix\nseven\neight\nnine\nten\n",
        ),
    );
    app.workspaces = vec![workspace];
    app.active = Some(0);

    let area = Rect::new(10, 3, 40, 8);
    let terminal_runtimes = TerminalRuntimeRegistry::new();
    let infos = compute_pane_infos(
        &app,
        &terminal_runtimes,
        area,
        false,
        crate::kitty_graphics::HostCellSize::default(),
    );
    let info = &infos[0];

    assert_eq!(info.rect, area);
    assert_eq!(info.scrollbar_rect, Some(Rect::new(49, 3, 1, 8)));
    assert_eq!(info.inner_rect, Rect::new(10, 3, 39, 8));

    app.pane_scrollbars = false;
    let infos = compute_pane_infos(
        &app,
        &terminal_runtimes,
        area,
        false,
        crate::kitty_graphics::HostCellSize::default(),
    );
    let info = &infos[0];

    assert_eq!(info.rect, area);
    assert_eq!(info.scrollbar_rect, None);
    assert_eq!(info.inner_rect, area);
}

#[test]
fn selection_highlight_uses_one_uniform_style() {
    let palette = Palette::catppuccin();
    let host_theme = crate::host_term::theme::TerminalTheme {
        foreground: None,
        background: Some(crate::host_term::theme::RgbColor {
            r: 12,
            g: 14,
            b: 16,
        }),
        ..Default::default()
    };
    let expected_style = automatic_selection_style(&palette, host_theme);
    let selection = Some(Selection::absolute_range(
        PaneId::from_raw(1),
        (0, 0),
        (0, 2),
    ));
    let backend = ratatui::backend::TestBackend::new(4, 1);
    let mut terminal = ratatui::Terminal::new(backend).unwrap();

    terminal
        .draw(|frame| {
            let buf = frame.buffer_mut();
            buf[(0, 0)].set_style(
                Style::default()
                    .fg(Color::Rgb(10, 220, 120))
                    .bg(Color::Black),
            );
            buf[(1, 0)].set_style(
                Style::default()
                    .fg(Color::Rgb(220, 180, 40))
                    .bg(Color::DarkGray)
                    .add_modifier(Modifier::BOLD),
            );
            buf[(2, 0)].set_style(Style::default().fg(Color::Blue).bg(Color::Reset));
            render_selection_highlight(
                selection.as_ref(),
                frame.buffer_mut(),
                &PaneId::from_raw(1),
                Rect::new(0, 0, 4, 1),
                None,
                &palette,
                host_theme,
            );
        })
        .unwrap();

    let buffer = terminal.backend().buffer();
    let first = buffer[(0, 0)].style();
    let second = buffer[(1, 0)].style();
    let third = buffer[(2, 0)].style();

    assert_eq!(first.fg, expected_style.fg);
    assert_eq!(second.fg, expected_style.fg);
    assert_eq!(third.fg, expected_style.fg);
    assert_eq!(first.bg, expected_style.bg);
    assert_eq!(second.bg, expected_style.bg);
    assert_eq!(third.bg, expected_style.bg);
    assert_eq!(first.add_modifier, expected_style.add_modifier);
    assert_eq!(second.add_modifier, expected_style.add_modifier);
    assert_eq!(third.add_modifier, expected_style.add_modifier);
    assert!(!second.add_modifier.contains(Modifier::BOLD));
}

#[test]
fn automatic_selection_background_uses_host_background() {
    let bg = automatic_selection_bg(
        &Palette::terminal(),
        crate::host_term::theme::TerminalTheme {
            foreground: Some(crate::host_term::theme::RgbColor {
                r: 230,
                g: 230,
                b: 230,
            }),
            background: Some(crate::host_term::theme::RgbColor {
                r: 12,
                g: 14,
                b: 16,
            }),
            ..Default::default()
        },
    );

    let Color::Rgb(r, g, b) = bg else {
        panic!("selection background should resolve to rgb");
    };
    assert!(relative_luminance((r, g, b)) > relative_luminance((12, 14, 16)));
}

#[test]
fn automatic_selection_rgb_style_is_readable_with_or_without_host_background() {
    for (background, selected_bg, selected_fg) in [
        ((239, 241, 245), (172, 174, 176), (0, 0, 0)),
        ((26, 27, 38), (90, 91, 99), (255, 255, 255)),
        ((45, 53, 59), (104, 110, 114), (255, 255, 255)),
    ] {
        let mut palette = Palette::catppuccin();
        let (r, g, b) = background;
        palette.panel_bg = Color::Rgb(r, g, b);
        let expected = Style::reset()
            .bg(Color::Rgb(selected_bg.0, selected_bg.1, selected_bg.2))
            .fg(Color::Rgb(selected_fg.0, selected_fg.1, selected_fg.2));

        assert_eq!(
            automatic_selection_style(&palette, Default::default()),
            expected
        );
        assert_eq!(
            automatic_selection_style(
                &Palette::terminal(),
                crate::host_term::theme::TerminalTheme {
                    background: Some(crate::host_term::theme::RgbColor { r, g, b }),
                    ..Default::default()
                },
            ),
            expected
        );
    }
}

#[test]
fn automatic_selection_preserves_symbolic_palette_fallbacks() {
    let mut palette = Palette::terminal();
    assert_eq!(
        automatic_selection_style(&palette, Default::default()),
        Style::reset().fg(Color::White).bg(Color::DarkGray)
    );
    for fallback in [Color::Blue, Color::White, Color::Indexed(42), Color::Reset] {
        palette.surface_dim = fallback;
        assert_eq!(
            automatic_selection_bg(&palette, Default::default()),
            fallback
        );
    }
}

#[test]
fn dormant_pane_scrolls_and_reserves_scrollbar_gutter() {
    let mut body = String::from("\x1b[1;36mexperimenters/experimenter-2\x1b[0m\n\n");
    for idx in 1..=20 {
        body.push_str(&format!("line-{idx:02} diagnostic output\n"));
    }
    let area = Rect::new(0, 0, 40, 8);
    let (inner, bar, bottom_metrics) = dormant_pane_layout_and_metrics(&body, area, true, 0);
    assert_eq!(inner, Rect::new(0, 0, 39, 8));
    assert_eq!(bar, Some(Rect::new(39, 0, 1, 8)));
    assert_eq!(bottom_metrics.viewport_rows, 6);
    assert_eq!(bottom_metrics.max_offset_from_bottom, 14);
    assert_eq!(bottom_metrics.offset_from_bottom, 0);

    let (_, _, top_metrics) = dormant_pane_layout_and_metrics(&body, area, true, 999);
    assert_eq!(top_metrics.offset_from_bottom, 14);

    let backend = ratatui::backend::TestBackend::new(40, 8);
    let mut terminal = ratatui::Terminal::new(backend).expect("test terminal");
    terminal
        .draw(|frame| {
            render_dormant_ansi_text(frame, inner, &body, 0);
        })
        .expect("draw bottom");
    let bottom_view: String = (0..8)
        .map(|y| {
            (0..39)
                .map(|x| terminal.backend().buffer()[(x, y)].symbol())
                .collect::<String>()
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert!(bottom_view.contains("experimenters/experimenter-2"));
    assert!(bottom_view.contains("line-20"));
    assert!(!bottom_view.contains("line-01"));

    terminal
        .draw(|frame| {
            render_dormant_ansi_text(frame, inner, &body, top_metrics.max_offset_from_bottom);
        })
        .expect("draw top");
    let top_view: String = (0..8)
        .map(|y| {
            (0..39)
                .map(|x| terminal.backend().buffer()[(x, y)].symbol())
                .collect::<String>()
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert!(top_view.contains("experimenters/experimenter-2"));
    assert!(top_view.contains("line-01"));
    assert!(!top_view.contains("line-20"));
}

#[test]
fn dormant_pane_scrolls_past_u16_max_and_wraps_long_lines() {
    let mut huge = String::from("\x1b[1;36mexplorers/explorer-1\x1b[0m\n\n");
    huge.push_str("wrapped-top-paragraph-alpha-beta-gamma-delta-epsilon-zeta-eta-theta\n\n");
    for idx in 1..=70_000 {
        huge.push_str(&format!("row-{idx:05}\n"));
    }
    let area = Rect::new(0, 0, 28, 8);
    let (inner, bar, bottom) = dormant_pane_layout_and_metrics(&huge, area, true, 0);
    assert_eq!(inner, Rect::new(0, 0, 27, 8));
    assert!(bar.is_some());
    assert!(bottom.max_offset_from_bottom > usize::from(u16::MAX));

    let backend = ratatui::backend::TestBackend::new(27, 8);
    let mut terminal = ratatui::Terminal::new(backend).expect("test terminal");
    terminal
        .draw(|frame| {
            render_dormant_ansi_text(frame, inner, &huge, 0);
        })
        .expect("draw 70k bottom");
    let bottom_view: String = (0..8)
        .map(|y| {
            (0..27)
                .map(|x| terminal.backend().buffer()[(x, y)].symbol())
                .collect::<String>()
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert!(bottom_view.contains("explorers/explorer-1"));
    assert!(bottom_view.contains("row-70000"));
    assert!(!bottom_view.contains("row-00001"));

    terminal
        .draw(|frame| {
            render_dormant_ansi_text(frame, inner, &huge, bottom.max_offset_from_bottom);
        })
        .expect("draw 70k top");
    let top_view: String = (0..8)
        .map(|y| {
            (0..27)
                .map(|x| terminal.backend().buffer()[(x, y)].symbol())
                .collect::<String>()
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert!(top_view.contains("wrapped-top-paragraph"));
    assert!(!top_view.contains("row-70000"));
}
