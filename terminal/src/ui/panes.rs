use std::{
    cell::RefCell,
    collections::VecDeque,
    hash::{Hash, Hasher},
    sync::Arc,
};

use ratatui::{
    buffer::Buffer,
    layout::{Direction, Rect},
    style::{Color, Modifier, Style},
    text::{Line, Span, Text},
    widgets::{Block, Borders, Paragraph, Widget, Wrap},
    Frame,
};

use super::scrollbar::{render_pane_scrollbar, should_show_scrollbar};
#[cfg(test)]
use super::text::display_width;
use super::text::truncate_end;
use super::widgets::panel_contrast_fg;
use crate::app::state::Palette;
use crate::app::AppState;
use crate::layout::{PaneId, PaneInfo};
use crate::popup_size::resolve_popup_geometry;
use crate::terminal::{TerminalRuntime, TerminalRuntimeRegistry};

pub(crate) fn pane_is_scrolled_back(rt: &TerminalRuntime) -> bool {
    rt.scroll_metrics()
        .is_some_and(|metrics| metrics.offset_from_bottom > 0)
}

fn pane_border_title(label: &str, pane_width: u16, _focused: bool) -> Option<String> {
    let label = label.trim();
    if label.is_empty() || pane_width <= 4 {
        return None;
    }
    let max_label_width = pane_width.saturating_sub(4) as usize;
    Some(format!(" {} ", truncate_end(label, max_label_width)))
}

// Full view computation reaches this helper for active and background panes.
// Keep terminal queries narrow, allocation-free, and short under the core lock.
fn terminal_inner_rect(rt: &TerminalRuntime, pane_inner: Rect, pane_scrollbars: bool) -> Rect {
    terminal_inner_rect_for(pane_inner, pane_scrollbars && !rt.alternate_screen_active())
}

fn terminal_inner_rect_for(pane_inner: Rect, scrollbar_gutter: bool) -> Rect {
    if !scrollbar_gutter || pane_inner.width <= 4 {
        return pane_inner;
    }

    Rect::new(
        pane_inner.x,
        pane_inner.y,
        pane_inner.width.saturating_sub(1),
        pane_inner.height,
    )
}

fn zoomed_pane_borders(app: &AppState, multi_pane: bool) -> Borders {
    if app.pane_borders.shows_borders(multi_pane) && app.pane_outer_borders {
        Borders::ALL
    } else {
        Borders::NONE
    }
}

/// Where a pane that is about to be created will sit in its tab.
#[derive(Debug, Clone, Copy)]
pub(crate) enum NewPanePlacement {
    /// The only pane of a new tab or workspace.
    Alone,
    /// The pane created by splitting `target` in workspace `ws_idx`.
    Split {
        ws_idx: usize,
        target: PaneId,
        direction: Direction,
        ratio: f32,
    },
    /// A pane split off and immediately zoomed over its tab.
    ZoomedOverlay,
    /// An existing pane in workspace `ws_idx` getting a new terminal.
    Existing { ws_idx: usize, pane: PaneId },
}

/// Terminal rows and columns a new pane gets once its tab is laid out in
/// `area`, so its program starts at that size instead of being resized.
pub(crate) fn new_pane_terminal_size(
    app: &AppState,
    area: Rect,
    placement: NewPanePlacement,
) -> (u16, u16) {
    let laid_out = |panes: Vec<PaneInfo>, index: usize| {
        let infos = apply_pane_chrome(
            panes,
            app.pane_borders,
            app.pane_gaps,
            app.pane_outer_borders,
        );
        pane_inner_rect(infos[index].rect, infos[index].borders)
    };
    // A lone pane has no neighbors, so its chrome matches a zoomed single pane.
    let alone = || pane_inner_rect(area, zoomed_pane_borders(app, false));
    let tab_for = |ws_idx: usize, pane: PaneId| {
        let ws = app.workspaces.get(ws_idx)?;
        ws.tabs.get(ws.find_tab_index_for_pane(pane)?)
    };
    let pane_inner = match placement {
        NewPanePlacement::Alone => alone(),
        NewPanePlacement::Existing { ws_idx, pane } => tab_for(ws_idx, pane)
            .and_then(|tab| {
                if tab.zoomed && tab.layout.focused() == pane {
                    let multi_pane = tab.layout.pane_count() > 1;
                    return Some(pane_inner_rect(area, zoomed_pane_borders(app, multi_pane)));
                }
                let panes = tab.layout.panes(area);
                let index = panes.iter().position(|info| info.id == pane)?;
                Some(laid_out(panes, index))
            })
            .unwrap_or_else(alone),
        NewPanePlacement::ZoomedOverlay => pane_inner_rect(area, zoomed_pane_borders(app, true)),
        NewPanePlacement::Split {
            ws_idx,
            target,
            direction,
            ratio,
        } => tab_for(ws_idx, target)
            .and_then(|tab| tab.layout.panes_after_split(area, target, direction, ratio))
            .map(|(panes, new_index)| laid_out(panes, new_index))
            .unwrap_or_else(alone),
    };
    new_terminal_size(app, pane_inner)
}

/// Terminal rows and columns for every pane of `layout` laid out in `area`, in
/// pane order, so a multi-pane layout can start each program at its final size.
pub(crate) fn new_layout_terminal_sizes(
    app: &AppState,
    area: Rect,
    layout: &crate::layout::TileLayout,
) -> Vec<(u16, u16)> {
    apply_pane_chrome(
        layout.panes(area),
        app.pane_borders,
        app.pane_gaps,
        app.pane_outer_borders,
    )
    .into_iter()
    .map(|info| new_terminal_size(app, pane_inner_rect(info.rect, info.borders)))
    .collect()
}

fn new_terminal_size(app: &AppState, pane_inner: Rect) -> (u16, u16) {
    // A new program starts on the primary screen, which reserves the gutter.
    let inner = terminal_inner_rect_for(pane_inner, app.pane_scrollbars);
    (
        inner.height.max(crate::pane::MIN_PANE_ROWS),
        inner.width.max(crate::pane::MIN_PANE_COLS),
    )
}

pub(crate) fn pane_inner_rect(area: Rect, borders: Borders) -> Rect {
    if borders.is_empty() {
        area
    } else {
        Block::default().borders(borders).inner(area)
    }
}

fn ranges_overlap(a_start: u16, a_len: u16, b_start: u16, b_len: u16) -> bool {
    a_start < b_start.saturating_add(b_len) && b_start < a_start.saturating_add(a_len)
}

fn pane_to_right<'a>(info: &PaneInfo, panes: &'a [PaneInfo]) -> Option<&'a PaneInfo> {
    let right = info.rect.x.saturating_add(info.rect.width);
    panes.iter().find(|other| {
        other.id != info.id
            && other.rect.x == right
            && ranges_overlap(
                info.rect.y,
                info.rect.height,
                other.rect.y,
                other.rect.height,
            )
    })
}

fn pane_below<'a>(info: &PaneInfo, panes: &'a [PaneInfo]) -> Option<&'a PaneInfo> {
    let bottom = info.rect.y.saturating_add(info.rect.height);
    panes.iter().find(|other| {
        other.id != info.id
            && other.rect.y == bottom
            && ranges_overlap(info.rect.x, info.rect.width, other.rect.x, other.rect.width)
    })
}

fn shrink_for_one_cell_gap(size: u16) -> u16 {
    if size > 1 {
        size - 1
    } else {
        size
    }
}

pub(crate) fn apply_pane_chrome(
    panes: Vec<PaneInfo>,
    pane_borders: crate::config::PaneBordersConfig,
    pane_gaps: bool,
    pane_outer_borders: bool,
) -> Vec<PaneInfo> {
    let multi_pane = panes.len() > 1;
    let bordered = pane_borders.shows_borders(multi_pane);
    let outer_left = panes.iter().map(|info| info.rect.x).min().unwrap_or(0);
    let outer_top = panes.iter().map(|info| info.rect.y).min().unwrap_or(0);
    let outer_right = panes
        .iter()
        .map(|info| info.rect.x.saturating_add(info.rect.width))
        .max()
        .unwrap_or(0);
    let outer_bottom = panes
        .iter()
        .map(|info| info.rect.y.saturating_add(info.rect.height))
        .max()
        .unwrap_or(0);
    panes
        .iter()
        .cloned()
        .map(|mut info| {
            let right_neighbor = multi_pane.then(|| pane_to_right(&info, &panes)).flatten();
            let below_neighbor = multi_pane.then(|| pane_below(&info, &panes)).flatten();

            if multi_pane && pane_gaps && !pane_borders.draws_borders() {
                if right_neighbor.is_some() {
                    info.rect.width = shrink_for_one_cell_gap(info.rect.width);
                }
                if below_neighbor.is_some() {
                    info.rect.height = shrink_for_one_cell_gap(info.rect.height);
                }
            }

            info.borders = if !bordered {
                Borders::NONE
            } else {
                let mut borders = Borders::ALL;
                if !pane_gaps {
                    if right_neighbor.is_some() {
                        borders.remove(Borders::RIGHT);
                    }
                    if below_neighbor.is_some() {
                        borders.remove(Borders::BOTTOM);
                    }
                }
                if !pane_outer_borders {
                    if info.rect.x == outer_left {
                        borders.remove(Borders::LEFT);
                    }
                    if info.rect.y == outer_top {
                        borders.remove(Borders::TOP);
                    }
                    if info.rect.x.saturating_add(info.rect.width) == outer_right {
                        borders.remove(Borders::RIGHT);
                    }
                    if info.rect.y.saturating_add(info.rect.height) == outer_bottom {
                        borders.remove(Borders::BOTTOM);
                    }
                }
                borders
            };
            info
        })
        .collect()
}

fn runtime_for_tab_pane<'a>(
    _app: &'a AppState,
    terminal_runtimes: &'a TerminalRuntimeRegistry,
    _workspace_index: usize,
    tab: &'a crate::workspace::Tab,
    pane_id: crate::layout::PaneId,
) -> Option<(&'a crate::terminal::TerminalId, &'a TerminalRuntime)> {
    let terminal_id = tab.terminal_id(pane_id)?;
    #[cfg(test)]
    if let Some(runtime) = _app
        .workspaces
        .get(_workspace_index)?
        .test_runtimes
        .get(&pane_id)
        .or_else(|| tab.runtimes.get(&pane_id))
    {
        return Some((terminal_id, runtime));
    }
    terminal_runtimes
        .get(terminal_id)
        .map(|runtime| (terminal_id, runtime))
}

fn stable_scrollbar_gutter(
    rt: &TerminalRuntime,
    pane_inner: Rect,
    pane_scrollbars: bool,
) -> (Rect, Option<Rect>) {
    let inner_rect = terminal_inner_rect(rt, pane_inner, pane_scrollbars);
    if inner_rect == pane_inner {
        return (inner_rect, None);
    }
    let gutter = Rect::new(
        pane_inner.x + pane_inner.width.saturating_sub(1),
        pane_inner.y,
        1,
        pane_inner.height,
    );
    let scrollbar_rect = rt
        .scroll_metrics()
        .filter(|metrics| should_show_scrollbar(*metrics))
        .map(|_| gutter);

    (inner_rect, scrollbar_rect)
}

/// Resize every visible runtime in a tab to the geometry it would receive if the tab were selected.
pub(super) fn resize_tab_panes(
    app: &AppState,
    terminal_runtimes: &TerminalRuntimeRegistry,
    workspace_index: usize,
    tab: &crate::workspace::Tab,
    area: Rect,
    cell_size: crate::kitty_graphics::HostCellSize,
) {
    let multi_pane = tab.layout.pane_count() > 1;

    if tab.zoomed {
        let focused_id = tab.layout.focused();
        if let Some((terminal_id, rt)) =
            runtime_for_tab_pane(app, terminal_runtimes, workspace_index, tab, focused_id)
        {
            let pane_inner = pane_inner_rect(area, zoomed_pane_borders(app, multi_pane));
            let inner_rect = terminal_inner_rect(rt, pane_inner, app.pane_scrollbars);
            if !app.direct_attach_resize_locks.contains(terminal_id) {
                rt.resize(
                    inner_rect.height,
                    inner_rect.width,
                    cell_size.width_px,
                    cell_size.height_px,
                );
            }
        }
        return;
    }

    for info in apply_pane_chrome(
        tab.layout.panes(area),
        app.pane_borders,
        app.pane_gaps,
        app.pane_outer_borders,
    ) {
        let pane_inner = pane_inner_rect(info.rect, info.borders);

        if let Some((terminal_id, rt)) =
            runtime_for_tab_pane(app, terminal_runtimes, workspace_index, tab, info.id)
        {
            let inner_rect = terminal_inner_rect(rt, pane_inner, app.pane_scrollbars);
            if !app.direct_attach_resize_locks.contains(terminal_id) {
                rt.resize(
                    inner_rect.height,
                    inner_rect.width,
                    cell_size.width_px,
                    cell_size.height_px,
                );
            }
        }
    }
}

/// Compute pane layout info and optionally resize pane runtimes to match.
pub(super) fn compute_pane_infos_for_tab(
    app: &AppState,
    terminal_runtimes: &TerminalRuntimeRegistry,
    ws_idx: usize,
    tab_idx: usize,
    area: Rect,
    resize_panes: bool,
    cell_size: crate::kitty_graphics::HostCellSize,
) -> Vec<PaneInfo> {
    let Some(tab) = app
        .workspaces
        .get(ws_idx)
        .and_then(|workspace| workspace.tabs.get(tab_idx))
    else {
        return Vec::new();
    };

    let multi_pane = tab.layout.pane_count() > 1;

    if tab.zoomed {
        let focused_id = tab.layout.focused();
        let borders = zoomed_pane_borders(app, multi_pane);
        let pane_inner = pane_inner_rect(area, borders);
        let mut inner_rect = pane_inner;
        let mut scrollbar_rect = None;
        if let Some(rt) = app.runtime_for_pane_in_workspace(terminal_runtimes, ws_idx, focused_id) {
            (inner_rect, scrollbar_rect) =
                stable_scrollbar_gutter(rt, pane_inner, app.pane_scrollbars);
            if resize_panes
                && tab.terminal_id(focused_id).is_some_and(|terminal_id| {
                    !app.direct_attach_resize_locks.contains(terminal_id)
                })
            {
                rt.resize(
                    inner_rect.height,
                    inner_rect.width,
                    cell_size.width_px,
                    cell_size.height_px,
                );
            }
        } else if let Some(terminal) = tab
            .terminal_id(focused_id)
            .and_then(|id| app.terminals.get(id))
            .filter(|t| t.restore_error.is_none())
        {
            if let Some(raw) = terminal.effective_dormant_text() {
                terminal.record_dormant_inner_size(pane_inner.width, pane_inner.height);
                let (dormant_inner, dormant_bar, _) = dormant_pane_layout_and_metrics(
                    &raw,
                    pane_inner,
                    app.pane_scrollbars,
                    terminal.dormant_scroll_offset,
                );
                inner_rect = dormant_inner;
                scrollbar_rect = dormant_bar;
            }
        }
        return vec![PaneInfo {
            id: focused_id,
            rect: area,
            inner_rect,
            scrollbar_rect,
            borders,
            is_focused: true,
        }];
    }

    let mut pane_infos = apply_pane_chrome(
        tab.layout.panes(area),
        app.pane_borders,
        app.pane_gaps,
        app.pane_outer_borders,
    );

    for info in &mut pane_infos {
        let pane_inner = pane_inner_rect(info.rect, info.borders);

        let mut inner_rect = pane_inner;
        let mut scrollbar_rect = None;
        if let Some(rt) = app.runtime_for_pane_in_workspace(terminal_runtimes, ws_idx, info.id) {
            (inner_rect, scrollbar_rect) =
                stable_scrollbar_gutter(rt, pane_inner, app.pane_scrollbars);
            if resize_panes
                && tab.terminal_id(info.id).is_some_and(|terminal_id| {
                    !app.direct_attach_resize_locks.contains(terminal_id)
                })
            {
                rt.resize(
                    inner_rect.height,
                    inner_rect.width,
                    cell_size.width_px,
                    cell_size.height_px,
                );
            }
        } else if let Some(terminal) = tab
            .terminal_id(info.id)
            .and_then(|id| app.terminals.get(id))
            .filter(|t| t.restore_error.is_none())
        {
            if let Some(raw) = terminal.effective_dormant_text() {
                terminal.record_dormant_inner_size(pane_inner.width, pane_inner.height);
                let (dormant_inner, dormant_bar, _) = dormant_pane_layout_and_metrics(
                    &raw,
                    pane_inner,
                    app.pane_scrollbars,
                    terminal.dormant_scroll_offset,
                );
                inner_rect = dormant_inner;
                scrollbar_rect = dormant_bar;
            }
        }

        info.inner_rect = inner_rect;
        info.scrollbar_rect = scrollbar_rect;
    }

    pane_infos
}

#[cfg(test)]
fn compute_pane_infos(
    app: &AppState,
    terminal_runtimes: &TerminalRuntimeRegistry,
    area: Rect,
    resize_panes: bool,
    cell_size: crate::kitty_graphics::HostCellSize,
) -> Vec<PaneInfo> {
    let Some(workspace_index) = app.active else {
        return Vec::new();
    };
    let Some(tab_index) = app
        .workspaces
        .get(workspace_index)
        .map(crate::workspace::Workspace::active_tab_index)
    else {
        return Vec::new();
    };
    compute_pane_infos_for_tab(
        app,
        terminal_runtimes,
        workspace_index,
        tab_index,
        area,
        resize_panes,
        cell_size,
    )
}

pub(super) fn render_panes(
    app: &AppState,
    terminal_runtimes: &TerminalRuntimeRegistry,
    frame: &mut Frame,
    target: Option<super::tab_surface::TabSurfaceTarget>,
    pane_infos: &[PaneInfo],
    split_borders: &[crate::layout::SplitBorder],
) {
    let Some(target) = target else {
        return;
    };
    let ws_idx = target.workspace_index;
    let Some(ws) = app.workspaces.get(ws_idx) else {
        return;
    };

    for info in pane_infos {
        if let Some(rt) = app.runtime_for_pane_in_workspace(terminal_runtimes, ws_idx, info.id) {
            let show_cursor = info.is_focused
                && !pane_is_scrolled_back(rt)
                && app.pane_exposes_host_cursor(ws_idx, info.id);
            rt.render(frame, info.inner_rect, show_cursor);
            render_pane_scrollbar(app, frame, info, rt);
        } else if let Some(terminal) = ws
            .tabs
            .get(target.tab_index)
            .and_then(|tab| tab.terminal_id(info.id))
            .and_then(|id| app.terminals.get(id))
        {
            if let Some(reason) = terminal.restore_error.as_deref() {
                frame.render_widget(
                    Paragraph::new(reason).wrap(Wrap { trim: false }),
                    info.inner_rect,
                );
            } else if let Some(dormant_text) = terminal.effective_dormant_text() {
                let metrics = render_dormant_ansi_text(
                    frame,
                    info.inner_rect,
                    &dormant_text,
                    terminal.dormant_scroll_offset,
                );
                if let (Some(track), Some(metrics)) = (info.scrollbar_rect, metrics) {
                    super::scrollbar::render_pane_scrollbar_buffer(
                        frame.buffer_mut(),
                        metrics,
                        track,
                        &app.palette,
                        info.is_focused,
                    );
                }
            } else if terminal.dormant {
                frame.render_widget(
                    Paragraph::new("  Reloading transcript...")
                        .style(Style::default().add_modifier(Modifier::DIM))
                        .wrap(Wrap { trim: false }),
                    info.inner_rect,
                );
            }
        }
    }

    render_pane_borders(app, ws, pane_infos, split_borders, frame);
}

fn parse_dormant_ansi_lines(raw: &str) -> Vec<Line<'static>> {
    let mut lines: Vec<Line<'static>> = Vec::new();
    let mut style = Style::default();
    for raw_line in raw.split('\n') {
        let clean_line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        let mut spans: Vec<Span<'static>> = Vec::new();
        let mut plain = String::new();
        let mut chars = clean_line.chars().peekable();
        while let Some(ch) = chars.next() {
            if ch == '\x1b' {
                match chars.peek().copied() {
                    Some('[') => {
                        let _ = chars.next();
                        if !plain.is_empty() {
                            spans.push(Span::styled(std::mem::take(&mut plain), style));
                        }
                        let mut seq = String::new();
                        for c in chars.by_ref() {
                            if ('@'..='~').contains(&c) {
                                if c == 'm' {
                                    style = apply_ansi_sgr(style, &seq);
                                }
                                break;
                            }
                            seq.push(c);
                        }
                    }
                    Some(']') => {
                        let _ = chars.next();
                        while let Some(c) = chars.next() {
                            if c == '\x07' {
                                break;
                            }
                            if c == '\x1b' && chars.peek() == Some(&'\\') {
                                let _ = chars.next();
                                break;
                            }
                        }
                    }
                    Some('(' | ')' | '*' | '+') => {
                        let _ = chars.next();
                        let _ = chars.next();
                    }
                    _ => {}
                }
            } else {
                plain.push(ch);
            }
        }
        if !plain.is_empty() {
            spans.push(Span::styled(plain, style));
        }
        lines.push(Line::from(spans));
    }
    if lines.len() > 1 && lines.last().is_some_and(|line| line.spans.is_empty()) {
        lines.pop();
    }
    lines
}

struct DormantParsedDoc {
    lines: Vec<Line<'static>>,
    span_widths: Vec<usize>,
    approx_bytes: usize,
}

struct DormantWrappedDoc {
    parsed: Arc<DormantParsedDoc>,
    prefix_rows: Vec<usize>,
    approx_bytes: usize,
}

const MAX_DORMANT_PARSED_CACHE: usize = 32;
const MAX_DORMANT_PARSED_CACHE_BYTES: usize = 16 * 1024 * 1024;
const MAX_DORMANT_WRAPPED_CACHE: usize = 64;
const MAX_DORMANT_WRAPPED_CACHE_BYTES: usize = 16 * 1024 * 1024;

type DormantParsedCacheEntry = ((u64, usize), Arc<DormantParsedDoc>);
type DormantWrappedCacheEntry = ((u64, usize, u16), Arc<DormantWrappedDoc>);

thread_local! {
    static DORMANT_PARSED_CACHE: RefCell<VecDeque<DormantParsedCacheEntry>> =
        const { RefCell::new(VecDeque::new()) };
    static DORMANT_WRAPPED_CACHE: RefCell<VecDeque<DormantWrappedCacheEntry>> =
        const { RefCell::new(VecDeque::new()) };
}

fn hash_dormant_raw(raw: &str) -> (u64, usize) {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    raw.hash(&mut hasher);
    (hasher.finish(), raw.len())
}

fn cached_dormant_parsed(raw: &str, key: (u64, usize)) -> Arc<DormantParsedDoc> {
    if let Some(hit) = DORMANT_PARSED_CACHE.with(|cache| {
        let mut guard = cache.borrow_mut();
        if let Some(pos) = guard.iter().position(|(k, _)| *k == key) {
            let entry = guard.remove(pos).expect("valid index");
            let doc = Arc::clone(&entry.1);
            guard.push_back(entry);
            return Some(doc);
        }
        None
    }) {
        return hit;
    }
    let lines = parse_dormant_ansi_lines(raw);
    let span_widths: Vec<usize> = lines
        .iter()
        .map(|line| {
            line.spans
                .iter()
                .map(|span| unicode_width::UnicodeWidthStr::width(span.content.as_ref()))
                .sum()
        })
        .collect();
    let approx_bytes = raw.len().saturating_add(
        span_widths
            .len()
            .saturating_mul(std::mem::size_of::<usize>()),
    );
    let built = Arc::new(DormantParsedDoc {
        lines,
        span_widths,
        approx_bytes,
    });
    DORMANT_PARSED_CACHE.with(|cache| {
        let mut guard = cache.borrow_mut();
        guard.push_back((key, Arc::clone(&built)));
        let mut total_bytes: usize = guard.iter().map(|(_, doc)| doc.approx_bytes).sum();
        while (guard.len() > MAX_DORMANT_PARSED_CACHE
            || total_bytes > MAX_DORMANT_PARSED_CACHE_BYTES)
            && guard.len() > 1
        {
            if let Some((_, evicted)) = guard.pop_front() {
                total_bytes = total_bytes.saturating_sub(evicted.approx_bytes);
            }
        }
    });
    built
}

fn cached_dormant_wrapped(raw: &str, width: u16) -> Arc<DormantWrappedDoc> {
    cached_dormant_wrapped_with_key(raw, hash_dormant_raw(raw), width)
}

fn cached_dormant_wrapped_with_key(
    raw: &str,
    text_key: (u64, usize),
    width: u16,
) -> Arc<DormantWrappedDoc> {
    let w = width.max(1);
    let wrap_key = (text_key.0, text_key.1, w);
    if let Some(hit) = DORMANT_WRAPPED_CACHE.with(|cache| {
        let mut guard = cache.borrow_mut();
        if let Some(pos) = guard.iter().position(|(k, _)| *k == wrap_key) {
            let entry = guard.remove(pos).expect("valid index");
            let doc = Arc::clone(&entry.1);
            guard.push_back(entry);
            return Some(doc);
        }
        None
    }) {
        return hit;
    }
    let parsed = cached_dormant_parsed(raw, text_key);
    let width_u = usize::from(w);
    let mut prefix_rows = Vec::with_capacity(parsed.lines.len() + 1);
    prefix_rows.push(0);
    let mut acc = 0usize;
    for (line, &span_w) in parsed.lines.iter().zip(parsed.span_widths.iter()) {
        let rows = if span_w <= width_u {
            1
        } else {
            Paragraph::new(Text::from(vec![line.clone()]))
                .wrap(Wrap { trim: false })
                .line_count(w)
                .max(1)
        };
        acc = acc.saturating_add(rows);
        prefix_rows.push(acc);
    }
    let approx_bytes = parsed.approx_bytes.saturating_add(
        prefix_rows
            .len()
            .saturating_mul(std::mem::size_of::<usize>()),
    );
    let built = Arc::new(DormantWrappedDoc {
        parsed,
        prefix_rows,
        approx_bytes,
    });
    DORMANT_WRAPPED_CACHE.with(|cache| {
        let mut guard = cache.borrow_mut();
        guard.push_back((wrap_key, Arc::clone(&built)));
        let mut total_bytes: usize = guard.iter().map(|(_, doc)| doc.approx_bytes).sum();
        while (guard.len() > MAX_DORMANT_WRAPPED_CACHE
            || total_bytes > MAX_DORMANT_WRAPPED_CACHE_BYTES)
            && guard.len() > 1
        {
            if let Some((_, evicted)) = guard.pop_front() {
                total_bytes = total_bytes.saturating_sub(evicted.approx_bytes);
            }
        }
    });
    built
}

fn dormant_doc_metrics(
    doc: &DormantWrappedDoc,
    width: u16,
    height: u16,
    offset_from_bottom: usize,
) -> (bool, usize, crate::pane::ScrollMetrics) {
    let width_u = usize::from(width.max(1));
    let visible_rows = usize::from(height.max(1));
    let lines = &doc.parsed.lines;
    if lines.is_empty() {
        return (
            false,
            0,
            crate::pane::ScrollMetrics {
                offset_from_bottom: 0,
                max_offset_from_bottom: 0,
                viewport_rows: visible_rows,
            },
        );
    }
    let first_width = doc.parsed.span_widths.first().copied().unwrap_or(0);
    let total_all = doc.prefix_rows.last().copied().unwrap_or(0);
    if total_all <= visible_rows {
        return (
            false,
            0,
            crate::pane::ScrollMetrics {
                offset_from_bottom: 0,
                max_offset_from_bottom: 0,
                viewport_rows: visible_rows,
            },
        );
    }
    let pin_header = lines.len() >= 2 && first_width <= width_u && visible_rows >= 4;
    let body_start = if pin_header {
        if lines.get(1).is_some_and(|line| line.spans.is_empty()) && lines.len() > 2 {
            2
        } else {
            1
        }
    } else {
        0
    };
    let viewport_rows = if pin_header {
        visible_rows.saturating_sub(2).max(1)
    } else {
        visible_rows
    };
    let body_rows = total_all.saturating_sub(doc.prefix_rows[body_start]);
    let max_offset_from_bottom = body_rows.saturating_sub(viewport_rows);
    (
        pin_header,
        body_start,
        crate::pane::ScrollMetrics {
            offset_from_bottom: offset_from_bottom.min(max_offset_from_bottom),
            max_offset_from_bottom,
            viewport_rows,
        },
    )
}

pub(crate) fn dormant_pane_layout_and_metrics(
    raw: &str,
    pane_inner: Rect,
    pane_scrollbars: bool,
    offset_from_bottom: usize,
) -> (Rect, Option<Rect>, crate::pane::ScrollMetrics) {
    if pane_inner.width == 0 || pane_inner.height == 0 || raw.is_empty() {
        return (
            pane_inner,
            None,
            crate::pane::ScrollMetrics {
                offset_from_bottom: 0,
                max_offset_from_bottom: 0,
                viewport_rows: usize::from(pane_inner.height),
            },
        );
    }
    let text_key = hash_dormant_raw(raw);
    let min_lines_for_scrollbar = usize::from(pane_inner.height).saturating_add(2);
    if pane_scrollbars
        && pane_inner.width > 1
        && pane_inner.height >= 4
        && raw
            .as_bytes()
            .iter()
            .filter(|&&b| b == b'\n')
            .take(min_lines_for_scrollbar + 1)
            .count()
            > min_lines_for_scrollbar
    {
        let inner_rect = Rect::new(
            pane_inner.x,
            pane_inner.y,
            pane_inner.width.saturating_sub(1),
            pane_inner.height,
        );
        let gutter = Rect::new(
            pane_inner.x + pane_inner.width.saturating_sub(1),
            pane_inner.y,
            1,
            pane_inner.height,
        );
        let gutter_doc = cached_dormant_wrapped_with_key(raw, text_key, inner_rect.width);
        let (_, _, gutter_metrics) = dormant_doc_metrics(
            &gutter_doc,
            inner_rect.width,
            inner_rect.height,
            offset_from_bottom,
        );
        if should_show_scrollbar(gutter_metrics) {
            return (inner_rect, Some(gutter), gutter_metrics);
        }
    }
    let full_doc = cached_dormant_wrapped_with_key(raw, text_key, pane_inner.width);
    let (_, _, full_metrics) = dormant_doc_metrics(
        &full_doc,
        pane_inner.width,
        pane_inner.height,
        offset_from_bottom,
    );
    if pane_scrollbars && pane_inner.width > 1 && should_show_scrollbar(full_metrics) {
        let inner_rect = Rect::new(
            pane_inner.x,
            pane_inner.y,
            pane_inner.width.saturating_sub(1),
            pane_inner.height,
        );
        let gutter = Rect::new(
            pane_inner.x + pane_inner.width.saturating_sub(1),
            pane_inner.y,
            1,
            pane_inner.height,
        );
        let gutter_doc = cached_dormant_wrapped_with_key(raw, text_key, inner_rect.width);
        let (_, _, gutter_metrics) = dormant_doc_metrics(
            &gutter_doc,
            inner_rect.width,
            inner_rect.height,
            offset_from_bottom,
        );
        return (inner_rect, Some(gutter), gutter_metrics);
    }
    (pane_inner, None, full_metrics)
}

fn render_dormant_ansi_text(
    frame: &mut Frame,
    area: Rect,
    raw: &str,
    offset_from_bottom: usize,
) -> Option<crate::pane::ScrollMetrics> {
    if area.width == 0 || area.height == 0 || raw.is_empty() {
        return None;
    }
    let doc = cached_dormant_wrapped(raw, area.width);
    let lines = &doc.parsed.lines;
    let (pin_header, body_start, metrics) =
        dormant_doc_metrics(&doc, area.width, area.height, offset_from_bottom);
    if metrics.max_offset_from_bottom == 0 {
        frame.render_widget(
            Paragraph::new(Text::from(lines.clone())).wrap(Wrap { trim: false }),
            area,
        );
        return Some(metrics);
    }

    let body_area = if pin_header {
        let rule_width = usize::from(area.width.saturating_sub(3)).max(1);
        let header_lines = vec![
            lines[0].clone(),
            Line::from(Span::styled(
                format!("  {}", "─".repeat(rule_width)),
                Style::default().add_modifier(Modifier::DIM),
            )),
        ];
        frame.render_widget(
            Paragraph::new(Text::from(header_lines)),
            Rect::new(area.x, area.y, area.width, 2),
        );
        Rect::new(
            area.x,
            area.y + 2,
            area.width,
            area.height.saturating_sub(2),
        )
    } else {
        area
    };
    if body_area.height == 0 || body_start >= lines.len() {
        return Some(metrics);
    }
    let scroll_top = metrics
        .max_offset_from_bottom
        .saturating_sub(metrics.offset_from_bottom);
    let start_abs_row = doc.prefix_rows[body_start].saturating_add(scroll_top);
    let end_abs_row = start_abs_row.saturating_add(usize::from(body_area.height));
    let rel_first =
        doc.prefix_rows[body_start..lines.len()].partition_point(|&r| r <= start_abs_row);
    let first_line = (body_start + rel_first.saturating_sub(1)).min(lines.len().saturating_sub(1));
    let rel_end = doc.prefix_rows[first_line + 1..].partition_point(|&r| r < end_abs_row);
    let last_line = (first_line + 1 + rel_end + 1).min(lines.len());
    let sub_scroll = start_abs_row.saturating_sub(doc.prefix_rows[first_line]);
    frame.render_widget(
        Paragraph::new(Text::from(lines[first_line..last_line].to_vec()))
            .wrap(Wrap { trim: false })
            .scroll((u16::try_from(sub_scroll).unwrap_or(u16::MAX), 0)),
        body_area,
    );
    Some(metrics)
}

pub(crate) fn dormant_logical_line_at_viewport_row(
    raw: &str,
    pane_inner: Rect,
    offset_from_bottom: usize,
    viewport_row: u16,
) -> Option<usize> {
    if pane_inner.width == 0 || pane_inner.height == 0 || raw.is_empty() {
        return None;
    }
    if viewport_row >= pane_inner.height {
        return None;
    }
    let doc = cached_dormant_wrapped(raw, pane_inner.width);
    let lines_len = doc.parsed.lines.len();
    if lines_len == 0 {
        return None;
    }
    let (pin_header, body_start, metrics) = dormant_doc_metrics(
        &doc,
        pane_inner.width,
        pane_inner.height,
        offset_from_bottom,
    );
    let total_rows = doc.prefix_rows.last().copied().unwrap_or(0);
    let abs_row = if metrics.max_offset_from_bottom == 0 {
        usize::from(viewport_row)
    } else if pin_header {
        if viewport_row < 2 {
            return None;
        }
        let body_row = usize::from(viewport_row - 2);
        let scroll_top = metrics
            .max_offset_from_bottom
            .saturating_sub(metrics.offset_from_bottom);
        doc.prefix_rows[body_start]
            .saturating_add(scroll_top)
            .saturating_add(body_row)
    } else {
        let scroll_top = metrics
            .max_offset_from_bottom
            .saturating_sub(metrics.offset_from_bottom);
        doc.prefix_rows[body_start]
            .saturating_add(scroll_top)
            .saturating_add(usize::from(viewport_row))
    };
    if abs_row >= total_rows {
        return None;
    }
    let idx = doc
        .prefix_rows
        .partition_point(|&r| r <= abs_row)
        .saturating_sub(1);
    (idx < lines_len).then_some(idx)
}

pub(crate) fn dormant_visible_line_range(
    raw: &str,
    pane_inner: Rect,
    offset_from_bottom: usize,
) -> std::ops::Range<usize> {
    if pane_inner.width == 0 || pane_inner.height == 0 || raw.is_empty() {
        return 0..0;
    }
    let doc = cached_dormant_wrapped(raw, pane_inner.width);
    let lines_len = doc.parsed.lines.len();
    if lines_len == 0 {
        return 0..0;
    }
    let (pin_header, body_start, metrics) = dormant_doc_metrics(
        &doc,
        pane_inner.width,
        pane_inner.height,
        offset_from_bottom,
    );
    if metrics.max_offset_from_bottom == 0 {
        return body_start..lines_len;
    }
    let body_height = if pin_header {
        usize::from(pane_inner.height.saturating_sub(2))
    } else {
        usize::from(pane_inner.height)
    };
    if body_height == 0 || body_start >= lines_len {
        return 0..0;
    }
    let scroll_top = metrics
        .max_offset_from_bottom
        .saturating_sub(metrics.offset_from_bottom);
    let start_abs_row = doc.prefix_rows[body_start].saturating_add(scroll_top);
    let end_abs_row = start_abs_row.saturating_add(body_height);
    let rel_first = doc.prefix_rows[body_start..lines_len].partition_point(|&r| r <= start_abs_row);
    let first_line = (body_start + rel_first.saturating_sub(1)).min(lines_len.saturating_sub(1));
    let rel_end = doc.prefix_rows[first_line + 1..].partition_point(|&r| r < end_abs_row);
    let last_line = (first_line + 1 + rel_end).min(lines_len);
    first_line..last_line
}

pub(crate) fn dormant_scroll_offset_for_line(
    raw: &str,
    pane_area: Rect,
    pane_scrollbars: bool,
    target_line: usize,
) -> usize {
    let (active_inner, _, metrics) =
        dormant_pane_layout_and_metrics(raw, pane_area, pane_scrollbars, 0);
    if metrics.max_offset_from_bottom == 0 || active_inner.width == 0 || active_inner.height == 0 {
        return 0;
    }
    let doc = cached_dormant_wrapped(raw, active_inner.width);
    let (_, body_start, _) = dormant_doc_metrics(&doc, active_inner.width, active_inner.height, 0);
    if target_line <= body_start {
        return metrics.max_offset_from_bottom;
    }
    let clamped_idx = target_line.min(doc.parsed.lines.len().saturating_sub(1));
    let line_row_from_body =
        doc.prefix_rows[clamped_idx].saturating_sub(doc.prefix_rows[body_start]);
    let center_margin = metrics.viewport_rows / 3;
    let desired_scroll_top = line_row_from_body
        .saturating_sub(center_margin)
        .min(metrics.max_offset_from_bottom);
    metrics
        .max_offset_from_bottom
        .saturating_sub(desired_scroll_top)
}

fn dormant_total_virtual_rows_for(
    doc: &DormantWrappedDoc,
    pin_header: bool,
    body_start: usize,
) -> usize {
    let total_all = doc.prefix_rows.last().copied().unwrap_or(0);
    if pin_header {
        2usize.saturating_add(total_all.saturating_sub(doc.prefix_rows[body_start]))
    } else {
        total_all
    }
}

fn render_dormant_virtual_row(
    doc: &DormantWrappedDoc,
    width: u16,
    pin_header: bool,
    body_start: usize,
    scroll_top: usize,
    virtual_row: usize,
) -> (Buffer, bool) {
    let w = width.max(1);
    let row_area = Rect::new(0, 0, w, 1);
    let mut buffer = Buffer::empty(row_area);
    let lines = &doc.parsed.lines;
    if lines.is_empty() {
        return (buffer, false);
    }
    if pin_header && (virtual_row == scroll_top || virtual_row == 0) {
        Paragraph::new(Text::from(vec![lines[0].clone()])).render(row_area, &mut buffer);
        return (buffer, false);
    }
    if pin_header && (virtual_row == scroll_top.saturating_add(1) || virtual_row == 1) {
        let rule_width = usize::from(w.saturating_sub(3)).max(1);
        let divider = Line::from(Span::raw(format!("  {}", "─".repeat(rule_width))));
        Paragraph::new(Text::from(vec![divider])).render(row_area, &mut buffer);
        return (buffer, false);
    }
    let doc_abs_row = if pin_header {
        doc.prefix_rows[body_start].saturating_add(virtual_row.saturating_sub(2))
    } else {
        virtual_row
    };
    let idx = doc
        .prefix_rows
        .partition_point(|&p| p <= doc_abs_row)
        .saturating_sub(1);
    if idx >= lines.len() {
        return (buffer, false);
    }
    let sub_row = doc_abs_row.saturating_sub(doc.prefix_rows[idx]);
    let line_rows = doc.prefix_rows[idx + 1].saturating_sub(doc.prefix_rows[idx]);
    Paragraph::new(Text::from(vec![lines[idx].clone()]))
        .wrap(Wrap { trim: false })
        .scroll((u16::try_from(sub_row).unwrap_or(u16::MAX), 0))
        .render(row_area, &mut buffer);
    (buffer, sub_row + 1 < line_rows)
}

fn dormant_buffer_row_slice(
    buffer: &Buffer,
    width: u16,
    col_start: u16,
    col_end: u16,
) -> (String, Vec<(usize, u16, u16)>) {
    let w = width.max(1);
    let c0 = col_start.min(w.saturating_sub(1));
    let c1 = col_end.min(w.saturating_sub(1));
    if c0 > c1 {
        return (String::new(), Vec::new());
    }
    let mut out = String::new();
    let mut spans = Vec::new();
    let mut x = 0u16;
    while x < w {
        let sym = buffer[(x, 0)].symbol();
        let cell_w = u16::try_from(unicode_width::UnicodeWidthStr::width(sym))
            .unwrap_or(1)
            .max(1);
        let glyph_end = x
            .saturating_add(cell_w.saturating_sub(1))
            .min(w.saturating_sub(1));
        if glyph_end >= c0 && x <= c1 {
            let byte_start = out.len();
            out.push_str(sym);
            spans.push((byte_start, x, glyph_end));
        }
        x = x.saturating_add(cell_w);
    }
    (out, spans)
}

pub(crate) fn extract_dormant_selection_text(
    raw: &str,
    pane_inner: Rect,
    offset_from_bottom: usize,
    anchor: (u32, u16),
    cursor: (u32, u16),
) -> Option<String> {
    let width = pane_inner.width;
    let height = pane_inner.height;
    if width == 0 || height == 0 || raw.is_empty() {
        return Some(String::new());
    }
    let ((start_row, start_col), (end_row, end_col)) =
        if anchor.0 < cursor.0 || (anchor.0 == cursor.0 && anchor.1 <= cursor.1) {
            (anchor, cursor)
        } else {
            (cursor, anchor)
        };
    let doc = cached_dormant_wrapped(raw, width);
    let (pin_header, body_start, metrics) =
        dormant_doc_metrics(&doc, width, height, offset_from_bottom);
    let total_rows = dormant_total_virtual_rows_for(&doc, pin_header, body_start);
    if total_rows == 0 || (start_row as usize) >= total_rows {
        return Some(String::new());
    }
    let scroll_top = metrics
        .max_offset_from_bottom
        .saturating_sub(metrics.offset_from_bottom);
    let r0 = start_row as usize;
    let r1 = (end_row as usize).min(total_rows.saturating_sub(1));
    let max_col = width.saturating_sub(1);
    let mut out = String::new();
    for r in r0..=r1 {
        let c0 = if r == r0 { start_col.min(max_col) } else { 0 };
        let c1 = if r == r1 {
            end_col.min(max_col)
        } else {
            max_col
        };
        let (buf, soft_wraps) =
            render_dormant_virtual_row(&doc, width, pin_header, body_start, scroll_top, r);
        let (slice, _) = dormant_buffer_row_slice(&buf, width, c0, c1);
        let is_last = r == r1;
        let unwrap_join = !is_last && soft_wraps && c1 == max_col;
        if unwrap_join {
            let trimmed_pad = slice.trim_end_matches(' ');
            out.push_str(trimmed_pad);
            if slice.len() > trimmed_pad.len() && !trimmed_pad.is_empty() {
                // Preserve a single separating space only if the wrap broke at whitespace.
                let next_first_space = {
                    let (next_buf, _) = render_dormant_virtual_row(
                        &doc,
                        width,
                        pin_header,
                        body_start,
                        scroll_top,
                        r + 1,
                    );
                    next_buf[(0, 0)].symbol() == " "
                };
                if !next_first_space && slice.ends_with(' ') {
                    let full_line_trimmed = {
                        let (full_s, _) = dormant_buffer_row_slice(&buf, width, 0, max_col);
                        full_s.trim_end_matches(' ').len()
                    };
                    if full_line_trimmed < usize::from(width) {
                        // Ratatui word-wrapped before a word that did not fit remaining cells.
                    }
                }
            }
        } else {
            out.push_str(slice.trim_end_matches(' '));
            if !is_last {
                out.push('\n');
            }
        }
    }
    Some(out)
}

pub(crate) fn dormant_copy_motion_target(
    raw: &str,
    pane_inner: Rect,
    offset_from_bottom: usize,
    cursor: (u32, u16),
    motion: crate::api::types::PaneCopyMotion,
) -> crate::pane::TerminalTextPoint {
    use crate::api::types::PaneCopyMotion;

    let width = pane_inner.width.max(1);
    let height = pane_inner.height.max(1);
    let max_col = width.saturating_sub(1);
    if raw.is_empty() {
        return crate::pane::TerminalTextPoint {
            row: cursor.0,
            col: cursor.1.min(max_col),
        };
    }
    let doc = cached_dormant_wrapped(raw, width);
    let (pin_header, body_start, metrics) =
        dormant_doc_metrics(&doc, width, height, offset_from_bottom);
    let total_rows = dormant_total_virtual_rows_for(&doc, pin_header, body_start);
    if total_rows == 0 {
        return crate::pane::TerminalTextPoint {
            row: cursor.0,
            col: cursor.1.min(max_col),
        };
    }
    let scroll_top = metrics
        .max_offset_from_bottom
        .saturating_sub(metrics.offset_from_bottom);
    let cur_row = (cursor.0 as usize).min(total_rows.saturating_sub(1));
    let row_text = |r: usize| -> String {
        let (buf, _) =
            render_dormant_virtual_row(&doc, width, pin_header, body_start, scroll_top, r);
        let (s, _) = dormant_buffer_row_slice(&buf, width, 0, max_col);
        s.trim_end_matches(' ').to_owned()
    };

    match motion {
        PaneCopyMotion::LineEnd => {
            let text = row_text(cur_row);
            let col = crate::input::copy_mode::last_character_col(&text).unwrap_or(0);
            crate::pane::TerminalTextPoint {
                row: cur_row as u32,
                col: col.min(max_col),
            }
        }
        PaneCopyMotion::FirstNonBlank => {
            let text = row_text(cur_row);
            let col = crate::input::copy_mode::first_non_blank_col(&text).unwrap_or(0);
            crate::pane::TerminalTextPoint {
                row: cur_row as u32,
                col: col.min(max_col),
            }
        }
        PaneCopyMotion::PreviousParagraph | PaneCopyMotion::NextParagraph => {
            let step: isize = if motion == PaneCopyMotion::PreviousParagraph {
                -1
            } else {
                1
            };
            let mut r = cur_row as isize;
            let max_r = (total_rows.saturating_sub(1)) as isize;
            while (0..=max_r).contains(&(r + step))
                && row_text((r + step) as usize).trim().is_empty()
            {
                r += step;
            }
            while (0..=max_r).contains(&(r + step))
                && !row_text((r + step) as usize).trim().is_empty()
            {
                r += step;
            }
            if (0..=max_r).contains(&(r + step)) {
                r += step;
            }
            crate::pane::TerminalTextPoint {
                row: r.clamp(0, max_r) as u32,
                col: cursor.1.min(max_col),
            }
        }
        PaneCopyMotion::NextWordStart
        | PaneCopyMotion::PreviousWordStart
        | PaneCopyMotion::NextWordEnd
        | PaneCopyMotion::NextBigWordStart
        | PaneCopyMotion::PreviousBigWordStart
        | PaneCopyMotion::NextBigWordEnd => {
            let big = matches!(
                motion,
                PaneCopyMotion::NextBigWordStart
                    | PaneCopyMotion::PreviousBigWordStart
                    | PaneCopyMotion::NextBigWordEnd
            );
            let backward = matches!(
                motion,
                PaneCopyMotion::PreviousWordStart | PaneCopyMotion::PreviousBigWordStart
            );
            let want_end = matches!(
                motion,
                PaneCopyMotion::NextWordEnd | PaneCopyMotion::NextBigWordEnd
            );
            let classify = |ch: char| -> u8 {
                if ch.is_whitespace() {
                    0
                } else if big || ch.is_alphanumeric() || ch == '_' {
                    1
                } else {
                    2
                }
            };
            let row_cells = |r: usize| -> Vec<(u16, u8)> {
                let text = row_text(r);
                let mut cells = Vec::new();
                let mut col = 0u16;
                for ch in text.chars() {
                    let w = u16::try_from(unicode_width::UnicodeWidthChar::width(ch).unwrap_or(1))
                        .unwrap_or(1)
                        .max(1);
                    cells.push((col, classify(ch)));
                    col = col.saturating_add(w);
                }
                cells
            };
            let mut points: Vec<(u32, u16, u8)> = Vec::new();
            let scan_start = cur_row.saturating_sub(8);
            let scan_end = (cur_row + 8).min(total_rows.saturating_sub(1));
            for r in scan_start..=scan_end {
                let cells = row_cells(r);
                if cells.is_empty() {
                    points.push((r as u32, 0, 0));
                } else {
                    for (c, cls) in cells {
                        points.push((r as u32, c, cls));
                    }
                    points.push((r as u32, max_col, 0));
                }
            }
            if points.is_empty() {
                return crate::pane::TerminalTextPoint {
                    row: cur_row as u32,
                    col: cursor.1.min(max_col),
                };
            }
            let cur_pos = (cur_row as u32, cursor.1.min(max_col));
            let mut idx = points
                .iter()
                .position(|&(r, c, _)| (r, c) >= cur_pos)
                .unwrap_or(points.len() - 1);
            if backward {
                idx = idx.saturating_sub(1);
                while idx > 0 && points[idx].2 == 0 {
                    idx -= 1;
                }
                let cls = points[idx].2;
                while idx > 0 && points[idx - 1].2 == cls && points[idx - 1].0 == points[idx].0 {
                    idx -= 1;
                }
            } else if want_end {
                if idx + 1 < points.len() {
                    idx += 1;
                }
                while idx + 1 < points.len() && points[idx].2 == 0 {
                    idx += 1;
                }
                let cls = points[idx].2;
                while idx + 1 < points.len()
                    && points[idx + 1].2 == cls
                    && points[idx + 1].0 == points[idx].0
                {
                    idx += 1;
                }
            } else {
                let start_cls = points[idx].2;
                if start_cls != 0 {
                    while idx + 1 < points.len()
                        && points[idx].2 == start_cls
                        && points[idx + 1].0 == points[idx].0
                    {
                        idx += 1;
                    }
                    if idx < points.len() && points[idx].2 == start_cls {
                        idx = (idx + 1).min(points.len() - 1);
                    }
                }
                while idx + 1 < points.len() && points[idx].2 == 0 {
                    idx += 1;
                }
            }
            crate::pane::TerminalTextPoint {
                row: points[idx].0,
                col: points[idx].1.min(max_col),
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn search_dormant_text(
    raw: &str,
    pane_inner: Rect,
    offset_from_bottom: usize,
    query: &str,
    case_sensitive: bool,
    forward: bool,
    cursor: (u32, u16),
    previous: Option<((u32, u16), (u32, u16))>,
    max_matches: usize,
) -> (
    Vec<crate::api::types::PaneTextRange>,
    usize,
    Option<usize>,
    Option<usize>,
) {
    use crate::api::types::{PaneTextPoint, PaneTextRange};

    let width = pane_inner.width.max(1);
    let height = pane_inner.height.max(1);
    if query.is_empty() || raw.is_empty() {
        return (Vec::new(), 0, None, None);
    }
    let doc = cached_dormant_wrapped(raw, width);
    let (pin_header, body_start, metrics) =
        dormant_doc_metrics(&doc, width, height, offset_from_bottom);
    let total_rows = dormant_total_virtual_rows_for(&doc, pin_header, body_start);
    let scroll_top = metrics
        .max_offset_from_bottom
        .saturating_sub(metrics.offset_from_bottom);
    let max_col = width.saturating_sub(1);
    let needle = if case_sensitive {
        query.to_owned()
    } else {
        query.to_lowercase()
    };

    let mut all_matches: Vec<PaneTextRange> = Vec::new();
    for r in 0..total_rows {
        let (buf, _) =
            render_dormant_virtual_row(&doc, width, pin_header, body_start, scroll_top, r);
        let (row_str, spans) = dormant_buffer_row_slice(&buf, width, 0, max_col);
        let trimmed = row_str.trim_end_matches(' ');
        if trimmed.is_empty() {
            continue;
        }
        let hay = if case_sensitive {
            trimmed.to_owned()
        } else {
            trimmed.to_lowercase()
        };
        if hay.len() != trimmed.len() {
            // Unicode case-folding length shift fallback: match char-by-char.
            let hay_chars: Vec<(usize, char)> = trimmed.char_indices().collect();
            let needle_chars: Vec<char> = needle.chars().collect();
            if needle_chars.is_empty() || hay_chars.len() < needle_chars.len() {
                continue;
            }
            for i in 0..=(hay_chars.len() - needle_chars.len()) {
                let ok = hay_chars[i..i + needle_chars.len()]
                    .iter()
                    .map(|&(_, c)| c.to_lowercase().next().unwrap_or(c))
                    .eq(needle_chars.iter().copied());
                if ok {
                    let b_start = hay_chars[i].0;
                    let last_pair = hay_chars[i + needle_chars.len() - 1];
                    let b_end = last_pair.0 + last_pair.1.len_utf8();
                    let start_col = spans
                        .iter()
                        .rfind(|&&(bs, _, _)| bs <= b_start)
                        .map_or(0, |&(_, c, _)| c);
                    let end_col = spans
                        .iter()
                        .rfind(|&&(bs, _, _)| bs < b_end)
                        .map_or(start_col, |&(_, _, ce)| ce);
                    all_matches.push(PaneTextRange {
                        start: PaneTextPoint {
                            row: r as u32,
                            col: start_col,
                        },
                        end: PaneTextPoint {
                            row: r as u32,
                            col: end_col,
                        },
                    });
                }
            }
            continue;
        }
        let mut search_from = 0usize;
        while let Some(rel_idx) = hay[search_from..].find(&needle) {
            let b_start = search_from + rel_idx;
            let b_end = b_start + needle.len();
            let start_col = spans
                .iter()
                .rfind(|&&(bs, _, _)| bs <= b_start)
                .map_or(0, |&(_, c, _)| c);
            let end_col = spans
                .iter()
                .rfind(|&&(bs, _, _)| bs < b_end)
                .map_or(start_col, |&(_, _, ce)| ce);
            all_matches.push(PaneTextRange {
                start: PaneTextPoint {
                    row: r as u32,
                    col: start_col,
                },
                end: PaneTextPoint {
                    row: r as u32,
                    col: end_col,
                },
            });
            search_from = b_start + needle.chars().next().map_or(1, char::len_utf8);
        }
    }

    let total = all_matches.len();
    if total == 0 {
        return (Vec::new(), 0, None, None);
    }
    let chosen_global = if let Some((prev_s, prev_e)) = previous {
        if forward {
            all_matches
                .iter()
                .position(|m| {
                    (m.start.row, m.start.col) > prev_s
                        || ((m.start.row, m.start.col) == prev_s && (m.end.row, m.end.col) > prev_e)
                })
                .unwrap_or(0)
        } else {
            all_matches
                .iter()
                .rposition(|m| (m.start.row, m.start.col) < prev_s)
                .unwrap_or(total - 1)
        }
    } else if forward {
        all_matches
            .iter()
            .position(|m| (m.start.row, m.start.col) >= cursor)
            .unwrap_or(0)
    } else {
        all_matches
            .iter()
            .rposition(|m| (m.start.row, m.start.col) <= cursor)
            .unwrap_or(total - 1)
    };

    let window_len = total.min(max_matches.max(1));
    let win_start = if total <= window_len {
        0
    } else {
        chosen_global
            .saturating_sub(window_len / 2)
            .min(total - window_len)
    };
    let window = all_matches[win_start..win_start + window_len].to_vec();
    let current_in_win = chosen_global.saturating_sub(win_start);
    (window, total, Some(current_in_win), Some(chosen_global))
}

pub(crate) fn resolve_dormant_link_at(
    raw: &str,
    pane_inner: Rect,
    offset_from_bottom: usize,
    col: u16,
    viewport_row: u16,
    resolve: fn(&str, usize) -> Option<std::ops::Range<usize>>,
) -> (Option<String>, Vec<crate::api::types::PaneLinkRegion>) {
    let width = pane_inner.width;
    let height = pane_inner.height;
    if width == 0 || height == 0 || raw.is_empty() || col >= width || viewport_row >= height {
        return (None, Vec::new());
    }
    let doc = cached_dormant_wrapped(raw, width);
    let (pin_header, body_start, metrics) =
        dormant_doc_metrics(&doc, width, height, offset_from_bottom);
    let scroll_top = metrics
        .max_offset_from_bottom
        .saturating_sub(metrics.offset_from_bottom);
    let virtual_row = scroll_top.saturating_add(usize::from(viewport_row));
    let total_rows = dormant_total_virtual_rows_for(&doc, pin_header, body_start);
    if virtual_row >= total_rows {
        return (None, Vec::new());
    }
    let (buf, _) =
        render_dormant_virtual_row(&doc, width, pin_header, body_start, scroll_top, virtual_row);
    let max_col = width.saturating_sub(1);
    let (row_str, spans) = dormant_buffer_row_slice(&buf, width, 0, max_col);
    let Some(&(byte_idx, _, _)) = spans.iter().find(|&&(_, cs, ce)| col >= cs && col <= ce) else {
        return (None, Vec::new());
    };
    let Some(range) = resolve(&row_str, byte_idx) else {
        return (None, Vec::new());
    };
    let url = row_str.get(range.clone()).map(ToOwned::to_owned);
    let start_col = spans
        .iter()
        .rfind(|&&(bs, _, _)| bs <= range.start)
        .map_or(col, |&(_, cs, _)| cs);
    let end_col = spans
        .iter()
        .rfind(|&&(bs, _, _)| bs < range.end)
        .map_or(start_col, |&(_, _, ce)| ce);
    (
        url,
        vec![crate::api::types::PaneLinkRegion {
            row: viewport_row,
            start_col,
            end_col,
        }],
    )
}

fn apply_ansi_sgr(mut style: Style, params: &str) -> Style {
    if params.is_empty() {
        return Style::default();
    }
    let codes: Vec<u16> = params
        .split(';')
        .map(|part| part.parse::<u16>().unwrap_or(0))
        .collect();
    let mut idx = 0;
    while idx < codes.len() {
        match codes[idx] {
            0 => style = Style::default(),
            1 => style = style.add_modifier(Modifier::BOLD),
            2 => style = style.add_modifier(Modifier::DIM),
            3 => style = style.add_modifier(Modifier::ITALIC),
            4 => style = style.add_modifier(Modifier::UNDERLINED),
            5 => style = style.add_modifier(Modifier::SLOW_BLINK),
            6 => style = style.add_modifier(Modifier::RAPID_BLINK),
            7 => style = style.add_modifier(Modifier::REVERSED),
            8 => style = style.add_modifier(Modifier::HIDDEN),
            9 => style = style.add_modifier(Modifier::CROSSED_OUT),
            22 => style = style.remove_modifier(Modifier::BOLD | Modifier::DIM),
            23 => style = style.remove_modifier(Modifier::ITALIC),
            24 => style = style.remove_modifier(Modifier::UNDERLINED),
            25 => style = style.remove_modifier(Modifier::SLOW_BLINK | Modifier::RAPID_BLINK),
            27 => style = style.remove_modifier(Modifier::REVERSED),
            28 => style = style.remove_modifier(Modifier::HIDDEN),
            29 => style = style.remove_modifier(Modifier::CROSSED_OUT),
            30 => style.fg = Some(Color::Black),
            31 => style.fg = Some(Color::Red),
            32 => style.fg = Some(Color::Green),
            33 => style.fg = Some(Color::Yellow),
            34 => style.fg = Some(Color::Blue),
            35 => style.fg = Some(Color::Magenta),
            36 => style.fg = Some(Color::Cyan),
            37 => style.fg = Some(Color::Gray),
            38 if idx + 2 < codes.len() && codes[idx + 1] == 5 => {
                style.fg = Some(Color::Indexed(codes[idx + 2] as u8));
                idx += 2;
            }
            38 if idx + 4 < codes.len() && codes[idx + 1] == 2 => {
                style.fg = Some(Color::Rgb(
                    codes[idx + 2] as u8,
                    codes[idx + 3] as u8,
                    codes[idx + 4] as u8,
                ));
                idx += 4;
            }
            39 => style.fg = Some(Color::Reset),
            40 => style.bg = Some(Color::Black),
            41 => style.bg = Some(Color::Red),
            42 => style.bg = Some(Color::Green),
            43 => style.bg = Some(Color::Yellow),
            44 => style.bg = Some(Color::Blue),
            45 => style.bg = Some(Color::Magenta),
            46 => style.bg = Some(Color::Cyan),
            47 => style.bg = Some(Color::Gray),
            48 if idx + 2 < codes.len() && codes[idx + 1] == 5 => {
                style.bg = Some(Color::Indexed(codes[idx + 2] as u8));
                idx += 2;
            }
            48 if idx + 4 < codes.len() && codes[idx + 1] == 2 => {
                style.bg = Some(Color::Rgb(
                    codes[idx + 2] as u8,
                    codes[idx + 3] as u8,
                    codes[idx + 4] as u8,
                ));
                idx += 4;
            }
            49 => style.bg = Some(Color::Reset),
            90 => style.fg = Some(Color::DarkGray),
            91 => style.fg = Some(Color::LightRed),
            92 => style.fg = Some(Color::LightGreen),
            93 => style.fg = Some(Color::LightYellow),
            94 => style.fg = Some(Color::LightBlue),
            95 => style.fg = Some(Color::LightMagenta),
            96 => style.fg = Some(Color::LightCyan),
            97 => style.fg = Some(Color::White),
            100 => style.bg = Some(Color::DarkGray),
            101 => style.bg = Some(Color::LightRed),
            102 => style.bg = Some(Color::LightGreen),
            103 => style.bg = Some(Color::LightYellow),
            104 => style.bg = Some(Color::LightBlue),
            105 => style.bg = Some(Color::LightMagenta),
            106 => style.bg = Some(Color::LightCyan),
            107 => style.bg = Some(Color::White),
            _ => {}
        }
        idx += 1;
    }
    style
}

pub(crate) fn popup_pane_rects(app: &AppState, area: Rect) -> Option<(Rect, Rect)> {
    let popup = app.popup_pane.as_ref()?;
    resolve_popup_geometry(popup.width, popup.height, area)
        .map(|geometry| (geometry.outer, geometry.inner))
}

pub(super) fn resize_popup_pane(
    app: &AppState,
    terminal_runtimes: &TerminalRuntimeRegistry,
    area: Rect,
    cell_size: crate::kitty_graphics::HostCellSize,
) {
    let Some(popup) = app.popup_pane.as_ref() else {
        return;
    };
    let Some((_outer, inner)) = popup_pane_rects(app, area) else {
        return;
    };
    if app.direct_attach_resize_locks.contains(&popup.terminal_id) {
        return;
    }
    if let Some(rt) = terminal_runtimes.get(&popup.terminal_id) {
        rt.resize(
            inner.height,
            inner.width,
            cell_size.width_px,
            cell_size.height_px,
        );
    }
}

#[derive(Clone, Copy, Default)]
struct LineCell {
    up: bool,
    down: bool,
    left: bool,
    right: bool,
}

fn render_pane_borders(
    app: &AppState,
    ws: &crate::workspace::Workspace,
    pane_infos: &[PaneInfo],
    split_borders: &[crate::layout::SplitBorder],
    frame: &mut Frame,
) {
    if !app.pane_borders.draws_borders() || pane_infos.iter().all(|info| info.borders.is_empty()) {
        return;
    }

    let mut cells = std::collections::HashMap::<(u16, u16), LineCell>::new();
    for info in pane_infos {
        add_pane_border_cells(&mut cells, info);
    }
    add_split_border_cells(app.pane_gaps, split_borders, &mut cells);

    let buf = frame.buffer_mut();
    let area = buf.area;
    for ((x, y), line) in cells {
        if x < area.x
            || x >= area.x.saturating_add(area.width)
            || y < area.y
            || y >= area.y.saturating_add(area.height)
        {
            continue;
        }
        let focused = pane_infos
            .iter()
            .any(|info| info.is_focused && line_touches_pane(x, y, info, app.pane_gaps));
        let symbol = line_cell_symbol(line);
        if symbol.is_empty() {
            continue;
        }
        let cell = &mut buf[(x, y)];
        cell.set_symbol(symbol);
        let color = if focused {
            app.palette.accent
        } else {
            app.palette.overlay0
        };
        cell.set_style(Style::default().fg(color));
    }

    render_pane_border_titles(app, ws, pane_infos, frame);
}

fn add_split_border_cells(
    pane_gaps: bool,
    split_borders: &[crate::layout::SplitBorder],
    cells: &mut std::collections::HashMap<(u16, u16), LineCell>,
) {
    if pane_gaps {
        return;
    }

    for split in split_borders {
        match split.direction {
            ratatui::layout::Direction::Horizontal => {
                let x = split.pos;
                let end = split.area.y.saturating_add(split.area.height);
                for y in split.area.y..=end {
                    if !cells.contains_key(&(x, y)) {
                        continue;
                    }
                    let left = x
                        .checked_sub(1)
                        .and_then(|left_x| cells.get(&(left_x, y)))
                        .is_some_and(|cell| cell.left || cell.right);
                    let right = cells
                        .get(&(x.saturating_add(1), y))
                        .is_some_and(|cell| cell.left || cell.right);
                    let cell = cells.entry((x, y)).or_default();
                    cell.up |= y > split.area.y;
                    cell.down |= y + 1 < end;
                    cell.left |= left;
                    cell.right |= right;
                }
            }
            ratatui::layout::Direction::Vertical => {
                let y = split.pos;
                let end = split.area.x.saturating_add(split.area.width);
                for x in split.area.x..=end {
                    if !cells.contains_key(&(x, y)) {
                        continue;
                    }
                    let up = y
                        .checked_sub(1)
                        .and_then(|up_y| cells.get(&(x, up_y)))
                        .is_some_and(|cell| cell.up || cell.down);
                    let down = cells
                        .get(&(x, y.saturating_add(1)))
                        .is_some_and(|cell| cell.up || cell.down);
                    let cell = cells.entry((x, y)).or_default();
                    cell.left |= x > split.area.x;
                    cell.right |= x + 1 < end;
                    cell.up |= up;
                    cell.down |= down;
                }
            }
        }
    }
}

fn add_pane_border_cells(
    cells: &mut std::collections::HashMap<(u16, u16), LineCell>,
    info: &PaneInfo,
) {
    let rect = info.rect;
    if rect.width == 0 || rect.height == 0 {
        return;
    }
    let right = rect.x.saturating_add(rect.width).saturating_sub(1);
    let bottom = rect.y.saturating_add(rect.height).saturating_sub(1);

    if info.borders.contains(Borders::TOP) {
        for x in rect.x..=right {
            let cell = cells.entry((x, rect.y)).or_default();
            cell.left |= x > rect.x;
            cell.right |= x < right;
        }
    }
    if info.borders.contains(Borders::BOTTOM) {
        for x in rect.x..=right {
            let cell = cells.entry((x, bottom)).or_default();
            cell.left |= x > rect.x;
            cell.right |= x < right;
        }
    }
    if info.borders.contains(Borders::LEFT) {
        for y in rect.y..=bottom {
            let cell = cells.entry((rect.x, y)).or_default();
            cell.up |= y > rect.y;
            cell.down |= y < bottom;
        }
    }
    if info.borders.contains(Borders::RIGHT) {
        for y in rect.y..=bottom {
            let cell = cells.entry((right, y)).or_default();
            cell.up |= y > rect.y;
            cell.down |= y < bottom;
        }
    }
}

fn line_touches_pane(x: u16, y: u16, info: &PaneInfo, pane_gaps: bool) -> bool {
    let rect = info.rect;
    if rect.width == 0 || rect.height == 0 {
        return false;
    }
    let right = rect.x.saturating_add(rect.width).saturating_sub(1);
    let bottom = rect.y.saturating_add(rect.height).saturating_sub(1);
    let in_rows = y >= rect.y && y <= bottom;
    let in_cols = x >= rect.x && x <= right;
    let own_border =
        (in_rows && (x == rect.x || x == right)) || (in_cols && (y == rect.y || y == bottom));

    if pane_gaps {
        return own_border;
    }

    let shared_right = rect.x.saturating_add(rect.width);
    let shared_bottom = rect.y.saturating_add(rect.height);
    own_border
        || (in_rows && x == shared_right)
        || (in_cols && y == shared_bottom)
        || (x == shared_right && y == shared_bottom)
}

fn render_pane_border_titles(
    app: &AppState,
    ws: &crate::workspace::Workspace,
    pane_infos: &[PaneInfo],
    frame: &mut Frame,
) {
    let buf = frame.buffer_mut();
    let area = buf.area;
    for info in pane_infos {
        if !info.borders.contains(Borders::TOP) || info.rect.width <= 4 {
            continue;
        }
        let Some(title) = ws
            .pane_state(info.id)
            .and_then(|pane| app.terminals.get(&pane.attached_terminal_id))
            .and_then(|terminal| terminal.border_label(app.show_agent_labels_on_pane_borders))
            .and_then(|label| pane_border_title(&label, info.rect.width, info.is_focused))
        else {
            continue;
        };
        let y = info.rect.y;
        if y < area.y || y >= area.y.saturating_add(area.height) {
            continue;
        }
        let start_x = info.rect.x.saturating_add(1);
        let end_x = info
            .rect
            .x
            .saturating_add(info.rect.width)
            .saturating_sub(1)
            .min(area.x.saturating_add(area.width));
        if start_x >= end_x {
            continue;
        }
        let color = if info.is_focused {
            app.palette.accent
        } else {
            app.palette.overlay0
        };
        let mut style = Style::default().fg(color);
        if info.is_focused {
            style = style.add_modifier(Modifier::BOLD);
        }
        buf.set_stringn(
            start_x,
            y,
            title,
            end_x.saturating_sub(start_x) as usize,
            style,
        );
    }
}

fn line_cell_symbol(line: LineCell) -> &'static str {
    match (line.up, line.down, line.left, line.right) {
        (true, true, true, true) => "┼",
        (true, true, true, false) => "┤",
        (true, true, false, true) => "├",
        (true, false, true, true) => "┴",
        (false, true, true, true) => "┬",
        (true, true, false, false) | (true, false, false, false) | (false, true, false, false) => {
            "│"
        }
        (false, false, true, true) | (false, false, true, false) | (false, false, false, true) => {
            "─"
        }
        (false, true, false, true) => "┌",
        (false, true, true, false) => "┐",
        (true, false, false, true) => "└",
        (true, false, true, false) => "┘",
        _ => "",
    }
}

pub(crate) fn render_selection_highlight<P: PartialEq>(
    selection: Option<&crate::input::selection::Selection<P>>,
    buffer: &mut Buffer,
    pane_id: &P,
    inner: Rect,
    scroll_metrics: Option<crate::pane::ScrollMetrics>,
    p: &Palette,
    host_theme: crate::host_term::theme::TerminalTheme,
) {
    let Some(selection) =
        selection.filter(|selection| selection.is_visible() && &selection.pane_id == pane_id)
    else {
        return;
    };
    let style = automatic_selection_style(p, host_theme);
    for y in 0..inner.height {
        for x in 0..inner.width {
            if selection.contains(y, x, scroll_metrics) {
                buffer[(inner.x + x, inner.y + y)].set_style(style);
            }
        }
    }
}

type Rgb = (u8, u8, u8);

fn automatic_selection_style(
    p: &Palette,
    host_theme: crate::host_term::theme::TerminalTheme,
) -> Style {
    let bg = automatic_selection_bg(p, host_theme);
    Style::reset().fg(selection_fg_for_bg(bg, p)).bg(bg)
}

fn automatic_selection_bg(
    p: &Palette,
    host_theme: crate::host_term::theme::TerminalTheme,
) -> Color {
    let fallback = selection_palette_background(p);
    let Some(background) = host_theme
        .background
        .map(|color| (color.r, color.g, color.b))
        .or(match fallback {
            Color::Rgb(r, g, b) => Some((r, g, b)),
            _ => None,
        })
    else {
        return fallback;
    };

    let target = if relative_luminance(background) < 0.5 {
        (255, 255, 255)
    } else {
        (0, 0, 0)
    };
    let selected = mix_rgb(background, target, 0.28);
    Color::Rgb(selected.0, selected.1, selected.2)
}

fn selection_palette_background(p: &Palette) -> Color {
    if p.panel_bg == Color::Reset {
        p.surface_dim
    } else {
        p.panel_bg
    }
}

fn selection_fg_for_bg(bg: Color, p: &Palette) -> Color {
    if let Color::Rgb(r, g, b) = bg {
        let luminance = relative_luminance((r, g, b));
        let black_contrast = (luminance + 0.05) / 0.05;
        let white_contrast = 1.05 / (luminance + 0.05);
        return if black_contrast > white_contrast {
            Color::Rgb(0, 0, 0)
        } else {
            Color::Rgb(255, 255, 255)
        };
    }

    color_to_rgb(bg)
        .map(|bg| {
            if relative_luminance(bg) < 0.5 {
                Color::White
            } else {
                Color::Black
            }
        })
        .unwrap_or_else(|| panel_contrast_fg(p))
}

fn mix_rgb(base: Rgb, target: Rgb, amount: f32) -> Rgb {
    fn channel(base: u8, target: u8, amount: f32) -> u8 {
        (f32::from(base) + (f32::from(target) - f32::from(base)) * amount).round() as u8
    }
    (
        channel(base.0, target.0, amount),
        channel(base.1, target.1, amount),
        channel(base.2, target.2, amount),
    )
}

fn relative_luminance(color: Rgb) -> f32 {
    fn channel(value: u8) -> f32 {
        let value = f32::from(value) / 255.0;
        if value <= 0.03928 {
            value / 12.92
        } else {
            ((value + 0.055) / 1.055).powf(2.4)
        }
    }
    0.2126 * channel(color.0) + 0.7152 * channel(color.1) + 0.0722 * channel(color.2)
}

fn color_to_rgb(color: Color) -> Option<Rgb> {
    match color {
        Color::Reset => None,
        Color::Black => Some((0, 0, 0)),
        Color::Red => Some((128, 0, 0)),
        Color::Green => Some((0, 128, 0)),
        Color::Yellow => Some((128, 128, 0)),
        Color::Blue => Some((0, 0, 128)),
        Color::Magenta => Some((128, 0, 128)),
        Color::Cyan => Some((0, 128, 128)),
        Color::Gray => Some((192, 192, 192)),
        Color::DarkGray => Some((128, 128, 128)),
        Color::LightRed => Some((255, 0, 0)),
        Color::LightGreen => Some((0, 255, 0)),
        Color::LightYellow => Some((255, 255, 0)),
        Color::LightBlue => Some((0, 0, 255)),
        Color::LightMagenta => Some((255, 0, 255)),
        Color::LightCyan => Some((0, 255, 255)),
        Color::White => Some((255, 255, 255)),
        Color::Rgb(r, g, b) => Some((r, g, b)),
        Color::Indexed(_) => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::PaneBordersConfig;
    use crate::input::selection::Selection;
    use crate::layout::PaneId;
    use crate::terminal::TerminalRuntime;
    use crate::terminal::TerminalState;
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
            pane_border_title(" claude ", 20, false).as_deref(),
            Some(" claude ")
        );
        assert_eq!(
            pane_border_title(" claude ", 20, true).as_deref(),
            Some(" claude ")
        );
        assert_eq!(pane_border_title("", 20, false), None);
        assert_eq!(
            pane_border_title("abcdef", 8, false).as_deref(),
            Some(" abc… ")
        );
        assert_eq!(
            pane_border_title("abcdef", 8, true).as_deref(),
            Some(" abc… ")
        );
        assert_eq!(pane_border_title("abcdef", 4, false), None);
    }

    #[test]
    fn pane_border_title_truncates_cjk_by_display_width() {
        let title = pane_border_title("1 模块组织（已定）", 12, false).unwrap();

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

        let mut terminal =
            ratatui::Terminal::new(ratatui::backend::TestBackend::new(12, 3)).unwrap();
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
        let right = workspace.test_split(ratatui::layout::Direction::Horizontal);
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
        let bottom = workspace.test_split(ratatui::layout::Direction::Vertical);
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
        let right = workspace.test_split(ratatui::layout::Direction::Horizontal);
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
        let right = workspace.test_split(ratatui::layout::Direction::Horizontal);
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
        let right = workspace.test_split(ratatui::layout::Direction::Horizontal);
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
        workspace.test_split(ratatui::layout::Direction::Horizontal);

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
                direction: ratatui::layout::Direction::Horizontal,
                ratio: 0.5,
                area: Rect::new(0, 0, 4, 4),
                path: vec![],
            },
            crate::layout::SplitBorder {
                pos: 2,
                direction: ratatui::layout::Direction::Vertical,
                ratio: 0.5,
                area: Rect::new(0, 0, 4, 4),
                path: vec![false],
            },
        ];
        let ws = Workspace::test_new("test");
        let mut terminal =
            ratatui::Terminal::new(ratatui::backend::TestBackend::new(4, 4)).unwrap();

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
        let mut terminal =
            ratatui::Terminal::new(ratatui::backend::TestBackend::new(4, 3)).unwrap();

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
        let focused_pane = workspace.test_split(ratatui::layout::Direction::Horizontal);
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
}
