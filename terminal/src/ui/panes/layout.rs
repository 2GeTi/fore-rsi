//! Pure pane layout geometry, border chrome, scrollbar gutter reservation, and runtime sizing.

use ratatui::{
    layout::{Direction, Rect},
    widgets::{Block, Borders},
};

use super::dormant::dormant_pane_layout_and_metrics;
use crate::app::AppState;
use crate::layout::{PaneId, PaneInfo};
use crate::popup_size::resolve_popup_geometry;
use crate::terminal::{TerminalId, TerminalRuntime, TerminalRuntimeRegistry};
use crate::ui::scrollbar::should_show_scrollbar;

pub(crate) fn pane_is_scrolled_back(rt: &TerminalRuntime) -> bool {
    rt.scroll_metrics()
        .is_some_and(|metrics| metrics.offset_from_bottom > 0)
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

pub(crate) fn pane_inner_rect(area: Rect, borders: Borders) -> Rect {
    if borders.is_empty() {
        area
    } else {
        Block::default().borders(borders).inner(area)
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

/// Resize every visible runtime in a tab to the geometry it would receive if the tab were selected.
pub(in crate::ui) fn resize_tab_panes(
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
        let pane_inner = pane_inner_rect(area, zoomed_pane_borders(app, multi_pane));
        resize_single_tab_pane(
            app,
            terminal_runtimes,
            workspace_index,
            tab,
            focused_id,
            pane_inner,
            cell_size,
        );
        return;
    }

    for info in apply_pane_chrome(
        tab.layout.panes(area),
        app.pane_borders,
        app.pane_gaps,
        app.pane_outer_borders,
    ) {
        let pane_inner = pane_inner_rect(info.rect, info.borders);
        resize_single_tab_pane(
            app,
            terminal_runtimes,
            workspace_index,
            tab,
            info.id,
            pane_inner,
            cell_size,
        );
    }
}

/// Compute pane layout info and optionally resize pane runtimes to match.
pub(in crate::ui) fn compute_pane_infos_for_tab(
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
    let mut pane_infos = if tab.zoomed {
        vec![PaneInfo {
            id: tab.layout.focused(),
            rect: area,
            inner_rect: area,
            scrollbar_rect: None,
            borders: zoomed_pane_borders(app, multi_pane),
            is_focused: true,
        }]
    } else {
        apply_pane_chrome(
            tab.layout.panes(area),
            app.pane_borders,
            app.pane_gaps,
            app.pane_outer_borders,
        )
    };

    for info in &mut pane_infos {
        let pane_inner = pane_inner_rect(info.rect, info.borders);
        let (inner_rect, scrollbar_rect) = resolve_pane_content_geometry(
            app,
            terminal_runtimes,
            ws_idx,
            tab,
            info.id,
            pane_inner,
            resize_panes,
            cell_size,
        );
        info.inner_rect = inner_rect;
        info.scrollbar_rect = scrollbar_rect;
    }

    pane_infos
}

pub(in crate::ui) fn resize_popup_pane(
    app: &AppState,
    terminal_runtimes: &TerminalRuntimeRegistry,
    area: Rect,
    cell_size: crate::kitty_graphics::HostCellSize,
) {
    let Some(popup) = app.popup_pane.as_ref() else {
        return;
    };
    let Some(geometry) = resolve_popup_geometry(popup.width, popup.height, area) else {
        return;
    };
    if let Some(rt) = terminal_runtimes.get(&popup.terminal_id) {
        resize_runtime_if_unlocked(app, &popup.terminal_id, rt, geometry.inner, cell_size);
    }
}

#[cfg(test)]
pub(super) fn compute_pane_infos(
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

fn new_terminal_size(app: &AppState, pane_inner: Rect) -> (u16, u16) {
    // A new program starts on the primary screen, which reserves the gutter.
    let inner = terminal_inner_rect_for(pane_inner, app.pane_scrollbars);
    (
        inner.height.max(crate::pane::MIN_PANE_ROWS),
        inner.width.max(crate::pane::MIN_PANE_COLS),
    )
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

fn runtime_for_tab_pane<'a>(
    _app: &'a AppState,
    terminal_runtimes: &'a TerminalRuntimeRegistry,
    _workspace_index: usize,
    tab: &'a crate::workspace::Tab,
    pane_id: PaneId,
) -> Option<(&'a TerminalId, &'a TerminalRuntime)> {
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

fn resize_runtime_if_unlocked(
    app: &AppState,
    terminal_id: &TerminalId,
    rt: &TerminalRuntime,
    inner_rect: Rect,
    cell_size: crate::kitty_graphics::HostCellSize,
) {
    if !app.direct_attach_resize_locks.contains(terminal_id) {
        rt.resize(
            inner_rect.height,
            inner_rect.width,
            cell_size.width_px,
            cell_size.height_px,
        );
    }
}

fn resize_single_tab_pane(
    app: &AppState,
    terminal_runtimes: &TerminalRuntimeRegistry,
    workspace_index: usize,
    tab: &crate::workspace::Tab,
    pane_id: PaneId,
    pane_inner: Rect,
    cell_size: crate::kitty_graphics::HostCellSize,
) {
    if let Some((terminal_id, rt)) =
        runtime_for_tab_pane(app, terminal_runtimes, workspace_index, tab, pane_id)
    {
        let inner_rect = terminal_inner_rect(rt, pane_inner, app.pane_scrollbars);
        resize_runtime_if_unlocked(app, terminal_id, rt, inner_rect, cell_size);
    }
}

#[allow(clippy::too_many_arguments)]
fn resolve_pane_content_geometry(
    app: &AppState,
    terminal_runtimes: &TerminalRuntimeRegistry,
    ws_idx: usize,
    tab: &crate::workspace::Tab,
    pane_id: PaneId,
    pane_inner: Rect,
    resize_panes: bool,
    cell_size: crate::kitty_graphics::HostCellSize,
) -> (Rect, Option<Rect>) {
    if let Some(rt) = app.runtime_for_pane_in_workspace(terminal_runtimes, ws_idx, pane_id) {
        let (inner_rect, scrollbar_rect) =
            stable_scrollbar_gutter(rt, pane_inner, app.pane_scrollbars);
        if resize_panes {
            if let Some(terminal_id) = tab.terminal_id(pane_id) {
                resize_runtime_if_unlocked(app, terminal_id, rt, inner_rect, cell_size);
            }
        }
        return (inner_rect, scrollbar_rect);
    }

    if let Some(terminal) = tab
        .terminal_id(pane_id)
        .and_then(|id| app.terminals.get(id))
        .filter(|terminal| terminal.restore_error.is_none())
    {
        if let Some(raw) = terminal.effective_dormant_text() {
            terminal.record_dormant_inner_size(pane_inner.width, pane_inner.height);
            let (dormant_inner, dormant_bar, _) = dormant_pane_layout_and_metrics(
                raw,
                pane_inner,
                app.pane_scrollbars,
                terminal.dormant_scroll_offset,
            );
            return (dormant_inner, dormant_bar);
        }
    }

    (pane_inner, None)
}
