//! Zero-PTY dormant ANSI transcript parsing, LRU caches, viewport geometry, and rendering.
//!
//! Preserves three critical invariants:
//! - Full ANSI SGR handling including partial attribute resets (`22..=25`, `27..=29`)
//!   and 16/256/RGB foreground & background colors.
//! - Thread-local LRU parse (256) and wrap (512) caches keyed by a single `(hash, len)`
//!   digest so layout probes avoid re-hashing or double-wrapping large transcripts.
//! - A newline fast-path in [`dormant_pane_layout_and_metrics`] that directly wraps at
//!   the scrollbar-gutter width whenever the transcript obviously exceeds viewport height.

use std::{
    cell::RefCell,
    collections::VecDeque,
    hash::{Hash, Hasher},
    ops::Range,
    sync::Arc,
};

use ratatui::{
    buffer::Buffer,
    layout::Rect,
    style::{Color, Modifier, Style},
    text::{Line, Span, Text},
    widgets::{Paragraph, Widget, Wrap},
    Frame,
};

use crate::pane::ScrollMetrics;
use crate::ui::scrollbar::should_show_scrollbar;

const MAX_DORMANT_PARSED_CACHE: usize = 256;
const MAX_DORMANT_WRAPPED_CACHE: usize = 512;

const ANSI_BASIC_COLORS: [Color; 8] = [
    Color::Black,
    Color::Red,
    Color::Green,
    Color::Yellow,
    Color::Blue,
    Color::Magenta,
    Color::Cyan,
    Color::Gray,
];

const ANSI_BRIGHT_COLORS: [Color; 8] = [
    Color::DarkGray,
    Color::LightRed,
    Color::LightGreen,
    Color::LightYellow,
    Color::LightBlue,
    Color::LightMagenta,
    Color::LightCyan,
    Color::White,
];

pub(super) struct DormantParsedDoc {
    pub(super) lines: Vec<Line<'static>>,
    span_widths: Vec<usize>,
}

pub(super) struct DormantWrappedDoc {
    pub(super) parsed: Arc<DormantParsedDoc>,
    pub(super) prefix_rows: Vec<usize>,
}

/// Resolved wrap/scroll projection of a dormant transcript for one viewport.
pub(super) struct DormantViewport {
    pub(super) doc: Arc<DormantWrappedDoc>,
    pub(super) width: u16,
    pub(super) pin_header: bool,
    pub(super) body_start: usize,
    pub(super) metrics: ScrollMetrics,
}

impl DormantViewport {
    pub(super) fn from_raw(raw: &str, width: u16, height: u16, offset_from_bottom: usize) -> Self {
        let doc = cached_dormant_wrapped(raw, width);
        let (pin_header, body_start, metrics) =
            dormant_doc_metrics(&doc, width, height, offset_from_bottom);
        Self {
            doc,
            width: width.max(1),
            pin_header,
            body_start,
            metrics,
        }
    }

    pub(super) fn scroll_top(&self) -> usize {
        self.metrics
            .max_offset_from_bottom
            .saturating_sub(self.metrics.offset_from_bottom)
    }

    pub(super) fn total_virtual_rows(&self) -> usize {
        let total_all = self.doc.prefix_rows.last().copied().unwrap_or(0);
        if self.pin_header {
            2usize.saturating_add(total_all.saturating_sub(self.doc.prefix_rows[self.body_start]))
        } else {
            total_all
        }
    }

    /// Returns `(first_line, visible_end_line, sub_scroll_rows)` for a scrolled body viewport.
    fn visible_body_line_bounds(&self, body_height: usize) -> (usize, usize, usize) {
        let lines_len = self.doc.parsed.lines.len();
        let start_abs_row = self.doc.prefix_rows[self.body_start].saturating_add(self.scroll_top());
        let end_abs_row = start_abs_row.saturating_add(body_height);
        let rel_first = self.doc.prefix_rows[self.body_start..lines_len]
            .partition_point(|&r| r <= start_abs_row);
        let first_line =
            (self.body_start + rel_first.saturating_sub(1)).min(lines_len.saturating_sub(1));
        let rel_end = self.doc.prefix_rows[first_line + 1..].partition_point(|&r| r < end_abs_row);
        let visible_end = (first_line + 1 + rel_end).min(lines_len);
        let sub_scroll = start_abs_row.saturating_sub(self.doc.prefix_rows[first_line]);
        (first_line, visible_end, sub_scroll)
    }

    /// Renders a single virtual row into a 1-row buffer and reports whether the logical
    /// line continues onto the next virtual row (soft wrap).
    pub(super) fn render_virtual_row(&self, virtual_row: usize) -> (Buffer, bool) {
        let w = self.width;
        let row_area = Rect::new(0, 0, w, 1);
        let mut buffer = Buffer::empty(row_area);
        let lines = &self.doc.parsed.lines;
        if lines.is_empty() {
            return (buffer, false);
        }
        let scroll_top = self.scroll_top();
        if self.pin_header && (virtual_row == scroll_top || virtual_row == 0) {
            Paragraph::new(Text::from(vec![lines[0].clone()])).render(row_area, &mut buffer);
            return (buffer, false);
        }
        if self.pin_header && (virtual_row == scroll_top.saturating_add(1) || virtual_row == 1) {
            let rule_width = usize::from(w.saturating_sub(3)).max(1);
            let divider = Line::from(Span::raw(format!("  {}", "─".repeat(rule_width))));
            Paragraph::new(Text::from(vec![divider])).render(row_area, &mut buffer);
            return (buffer, false);
        }
        let doc_abs_row = if self.pin_header {
            self.doc.prefix_rows[self.body_start].saturating_add(virtual_row.saturating_sub(2))
        } else {
            virtual_row
        };
        let idx = self
            .doc
            .prefix_rows
            .partition_point(|&p| p <= doc_abs_row)
            .saturating_sub(1);
        if idx >= lines.len() {
            return (buffer, false);
        }
        let sub_row = doc_abs_row.saturating_sub(self.doc.prefix_rows[idx]);
        let line_rows = self.doc.prefix_rows[idx + 1].saturating_sub(self.doc.prefix_rows[idx]);
        Paragraph::new(Text::from(vec![lines[idx].clone()]))
            .wrap(Wrap { trim: false })
            .scroll((u16::try_from(sub_row).unwrap_or(u16::MAX), 0))
            .render(row_area, &mut buffer);
        (buffer, sub_row + 1 < line_rows)
    }
}

type DormantParsedCacheEntry = ((u64, usize), Arc<DormantParsedDoc>);
type DormantWrappedCacheEntry = ((u64, usize, u16), Arc<DormantWrappedDoc>);

thread_local! {
    static DORMANT_PARSED_CACHE: RefCell<VecDeque<DormantParsedCacheEntry>> =
        const { RefCell::new(VecDeque::new()) };
    static DORMANT_WRAPPED_CACHE: RefCell<VecDeque<DormantWrappedCacheEntry>> =
        const { RefCell::new(VecDeque::new()) };
}

fn lru_get<K: PartialEq, V>(cache: &RefCell<VecDeque<(K, Arc<V>)>>, key: &K) -> Option<Arc<V>> {
    let mut guard = cache.borrow_mut();
    let pos = guard.iter().position(|(candidate, _)| candidate == key)?;
    let entry = guard.remove(pos).expect("valid index");
    let value = Arc::clone(&entry.1);
    guard.push_back(entry);
    Some(value)
}

fn lru_insert<K, V>(
    cache: &RefCell<VecDeque<(K, Arc<V>)>>,
    key: K,
    value: Arc<V>,
    capacity: usize,
) {
    let mut guard = cache.borrow_mut();
    if guard.len() >= capacity {
        guard.pop_front();
    }
    guard.push_back((key, value));
}

fn hash_dormant_raw(raw: &str) -> (u64, usize) {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    raw.hash(&mut hasher);
    (hasher.finish(), raw.len())
}

fn cached_dormant_parsed(raw: &str, key: (u64, usize)) -> Arc<DormantParsedDoc> {
    if let Some(hit) = DORMANT_PARSED_CACHE.with(|cache| lru_get(cache, &key)) {
        return hit;
    }
    let lines = parse_dormant_ansi_lines(raw);
    let span_widths = lines
        .iter()
        .map(|line| {
            line.spans
                .iter()
                .map(|span| unicode_width::UnicodeWidthStr::width(span.content.as_ref()))
                .sum()
        })
        .collect();
    let built = Arc::new(DormantParsedDoc { lines, span_widths });
    DORMANT_PARSED_CACHE.with(|cache| {
        lru_insert(cache, key, Arc::clone(&built), MAX_DORMANT_PARSED_CACHE);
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
    if let Some(hit) = DORMANT_WRAPPED_CACHE.with(|cache| lru_get(cache, &wrap_key)) {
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
    let built = Arc::new(DormantWrappedDoc {
        parsed,
        prefix_rows,
    });
    DORMANT_WRAPPED_CACHE.with(|cache| {
        lru_insert(
            cache,
            wrap_key,
            Arc::clone(&built),
            MAX_DORMANT_WRAPPED_CACHE,
        );
    });
    built
}

fn dormant_doc_metrics(
    doc: &DormantWrappedDoc,
    width: u16,
    height: u16,
    offset_from_bottom: usize,
) -> (bool, usize, ScrollMetrics) {
    let width_u = usize::from(width.max(1));
    let visible_rows = usize::from(height.max(1));
    let lines = &doc.parsed.lines;
    if lines.is_empty() {
        return (
            false,
            0,
            ScrollMetrics {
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
            ScrollMetrics {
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
        ScrollMetrics {
            offset_from_bottom: offset_from_bottom.min(max_offset_from_bottom),
            max_offset_from_bottom,
            viewport_rows,
        },
    )
}

fn dormant_gutter_layout(
    raw: &str,
    text_key: (u64, usize),
    pane_inner: Rect,
    offset_from_bottom: usize,
) -> (Rect, Rect, ScrollMetrics) {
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
    (inner_rect, gutter, gutter_metrics)
}

pub(crate) fn dormant_pane_layout_and_metrics(
    raw: &str,
    pane_inner: Rect,
    pane_scrollbars: bool,
    offset_from_bottom: usize,
) -> (Rect, Option<Rect>, ScrollMetrics) {
    if pane_inner.width == 0 || pane_inner.height == 0 || raw.is_empty() {
        return (
            pane_inner,
            None,
            ScrollMetrics {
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
        let (inner_rect, gutter, gutter_metrics) =
            dormant_gutter_layout(raw, text_key, pane_inner, offset_from_bottom);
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
        let (inner_rect, gutter, gutter_metrics) =
            dormant_gutter_layout(raw, text_key, pane_inner, offset_from_bottom);
        return (inner_rect, Some(gutter), gutter_metrics);
    }
    (pane_inner, None, full_metrics)
}

pub(super) fn render_dormant_ansi_text(
    frame: &mut Frame,
    area: Rect,
    raw: &str,
    offset_from_bottom: usize,
) -> Option<ScrollMetrics> {
    if area.width == 0 || area.height == 0 || raw.is_empty() {
        return None;
    }
    let view = DormantViewport::from_raw(raw, area.width, area.height, offset_from_bottom);
    let lines = &view.doc.parsed.lines;
    if view.metrics.max_offset_from_bottom == 0 {
        frame.render_widget(
            Paragraph::new(Text::from(lines.clone())).wrap(Wrap { trim: false }),
            area,
        );
        return Some(view.metrics);
    }

    let body_area = if view.pin_header {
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
    if body_area.height == 0 || view.body_start >= lines.len() {
        return Some(view.metrics);
    }
    let (first_line, visible_end, sub_scroll) =
        view.visible_body_line_bounds(usize::from(body_area.height));
    let last_line = visible_end.saturating_add(1).min(lines.len());
    frame.render_widget(
        Paragraph::new(Text::from(lines[first_line..last_line].to_vec()))
            .wrap(Wrap { trim: false })
            .scroll((u16::try_from(sub_scroll).unwrap_or(u16::MAX), 0)),
        body_area,
    );
    Some(view.metrics)
}

pub(crate) fn dormant_logical_line_at_viewport_row(
    raw: &str,
    pane_inner: Rect,
    offset_from_bottom: usize,
    viewport_row: u16,
) -> Option<usize> {
    if pane_inner.width == 0
        || pane_inner.height == 0
        || raw.is_empty()
        || viewport_row >= pane_inner.height
    {
        return None;
    }
    let view =
        DormantViewport::from_raw(raw, pane_inner.width, pane_inner.height, offset_from_bottom);
    let lines_len = view.doc.parsed.lines.len();
    if lines_len == 0 {
        return None;
    }
    let total_rows = view.doc.prefix_rows.last().copied().unwrap_or(0);
    let abs_row = if view.metrics.max_offset_from_bottom == 0 {
        usize::from(viewport_row)
    } else if view.pin_header {
        if viewport_row < 2 {
            return None;
        }
        view.doc.prefix_rows[view.body_start]
            .saturating_add(view.scroll_top())
            .saturating_add(usize::from(viewport_row - 2))
    } else {
        view.doc.prefix_rows[view.body_start]
            .saturating_add(view.scroll_top())
            .saturating_add(usize::from(viewport_row))
    };
    if abs_row >= total_rows {
        return None;
    }
    let idx = view
        .doc
        .prefix_rows
        .partition_point(|&r| r <= abs_row)
        .saturating_sub(1);
    (idx < lines_len).then_some(idx)
}

pub(crate) fn dormant_visible_line_range(
    raw: &str,
    pane_inner: Rect,
    offset_from_bottom: usize,
) -> Range<usize> {
    if pane_inner.width == 0 || pane_inner.height == 0 || raw.is_empty() {
        return 0..0;
    }
    let view =
        DormantViewport::from_raw(raw, pane_inner.width, pane_inner.height, offset_from_bottom);
    let lines_len = view.doc.parsed.lines.len();
    if lines_len == 0 {
        return 0..0;
    }
    if view.metrics.max_offset_from_bottom == 0 {
        return view.body_start..lines_len;
    }
    let body_height = if view.pin_header {
        usize::from(pane_inner.height.saturating_sub(2))
    } else {
        usize::from(pane_inner.height)
    };
    if body_height == 0 || view.body_start >= lines_len {
        return 0..0;
    }
    let (first_line, last_line, _) = view.visible_body_line_bounds(body_height);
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
    let view = DormantViewport::from_raw(raw, active_inner.width, active_inner.height, 0);
    if target_line <= view.body_start {
        return metrics.max_offset_from_bottom;
    }
    let clamped_idx = target_line.min(view.doc.parsed.lines.len().saturating_sub(1));
    let line_row_from_body =
        view.doc.prefix_rows[clamped_idx].saturating_sub(view.doc.prefix_rows[view.body_start]);
    let center_margin = metrics.viewport_rows / 3;
    let desired_scroll_top = line_row_from_body
        .saturating_sub(center_margin)
        .min(metrics.max_offset_from_bottom);
    metrics
        .max_offset_from_bottom
        .saturating_sub(desired_scroll_top)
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

fn parse_extended_ansi_color(codes: &[u16], idx: usize) -> Option<(Color, usize)> {
    match codes.get(idx + 1).copied() {
        Some(5) if idx + 2 < codes.len() => Some((Color::Indexed(codes[idx + 2] as u8), 2)),
        Some(2) if idx + 4 < codes.len() => Some((
            Color::Rgb(
                codes[idx + 2] as u8,
                codes[idx + 3] as u8,
                codes[idx + 4] as u8,
            ),
            4,
        )),
        _ => None,
    }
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
            code @ 30..=37 => style.fg = Some(ANSI_BASIC_COLORS[(code - 30) as usize]),
            38 => {
                if let Some((color, consumed)) = parse_extended_ansi_color(&codes, idx) {
                    style.fg = Some(color);
                    idx += consumed;
                }
            }
            39 => style.fg = Some(Color::Reset),
            code @ 40..=47 => style.bg = Some(ANSI_BASIC_COLORS[(code - 40) as usize]),
            48 => {
                if let Some((color, consumed)) = parse_extended_ansi_color(&codes, idx) {
                    style.bg = Some(color);
                    idx += consumed;
                }
            }
            49 => style.bg = Some(Color::Reset),
            code @ 90..=97 => style.fg = Some(ANSI_BRIGHT_COLORS[(code - 90) as usize]),
            code @ 100..=107 => style.bg = Some(ANSI_BRIGHT_COLORS[(code - 100) as usize]),
            _ => {}
        }
        idx += 1;
    }
    style
}
