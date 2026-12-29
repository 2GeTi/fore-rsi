//! Pane layout geometry, border/content rendering, selection styling, and dormant ANSI views.
//!
//! Splits pane concerns along orthogonal boundaries:
//! - [`layout`]: pure pane chrome, inner-rect/gutter geometry, new-pane sizing, and runtime resizing
//! - [`render`]: live/dormant pane dispatch and box-drawing border + title rendering
//! - [`selection`]: uniform selection highlight and automatic WCAG contrast styling
//! - [`dormant`]: zero-PTY ANSI SGR parsing, LRU parse/wrap caches, viewport layout, and rendering
//! - [`dormant_text`]: selection extraction, copy-mode motions, search, and link resolution

mod dormant;
mod dormant_text;
mod layout;
mod render;
mod selection;

#[cfg(test)]
mod tests;

pub(crate) use dormant::{
    dormant_logical_line_at_viewport_row, dormant_pane_layout_and_metrics,
    dormant_scroll_offset_for_line, dormant_visible_line_range,
};
pub(crate) use dormant_text::{
    dormant_copy_motion_target, extract_dormant_selection_text, resolve_dormant_link_at,
    search_dormant_text,
};
pub(crate) use layout::{
    apply_pane_chrome, new_layout_terminal_sizes, new_pane_terminal_size, pane_inner_rect,
    pane_is_scrolled_back, NewPanePlacement,
};
pub(super) use layout::{compute_pane_infos_for_tab, resize_popup_pane, resize_tab_panes};
pub(super) use render::render_panes;
pub(crate) use selection::render_selection_highlight;
