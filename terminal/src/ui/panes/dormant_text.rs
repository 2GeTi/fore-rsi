//! Dormant transcript text selection, copy-mode motion, search, and link hit-testing.

use std::ops::Range;

use ratatui::{buffer::Buffer, layout::Rect};

use super::dormant::DormantViewport;
use crate::api::types::{PaneCopyMotion, PaneLinkRegion, PaneTextPoint, PaneTextRange};
use crate::pane::TerminalTextPoint;

fn buffer_row_slice(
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

fn byte_range_to_cols(
    spans: &[(usize, u16, u16)],
    byte_start: usize,
    byte_end: usize,
    default_start: u16,
) -> (u16, u16) {
    let start_col = spans
        .iter()
        .rfind(|&&(bs, _, _)| bs <= byte_start)
        .map_or(default_start, |&(_, c, _)| c);
    let end_col = spans
        .iter()
        .rfind(|&&(bs, _, _)| bs < byte_end)
        .map_or(start_col, |&(_, _, ce)| ce);
    (start_col, end_col)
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
    let view = DormantViewport::from_raw(raw, width, height, offset_from_bottom);
    let total_rows = view.total_virtual_rows();
    if total_rows == 0 || (start_row as usize) >= total_rows {
        return Some(String::new());
    }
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
        let (buf, soft_wraps) = view.render_virtual_row(r);
        let (slice, _) = buffer_row_slice(&buf, width, c0, c1);
        let is_last = r == r1;
        let unwrap_join = !is_last && soft_wraps && c1 == max_col;
        out.push_str(slice.trim_end_matches(' '));
        if !is_last && !unwrap_join {
            out.push('\n');
        }
    }
    Some(out)
}

pub(crate) fn dormant_copy_motion_target(
    raw: &str,
    pane_inner: Rect,
    offset_from_bottom: usize,
    cursor: (u32, u16),
    motion: PaneCopyMotion,
) -> TerminalTextPoint {
    let width = pane_inner.width.max(1);
    let height = pane_inner.height.max(1);
    let max_col = width.saturating_sub(1);
    if raw.is_empty() {
        return TerminalTextPoint {
            row: cursor.0,
            col: cursor.1.min(max_col),
        };
    }
    let view = DormantViewport::from_raw(raw, width, height, offset_from_bottom);
    let total_rows = view.total_virtual_rows();
    if total_rows == 0 {
        return TerminalTextPoint {
            row: cursor.0,
            col: cursor.1.min(max_col),
        };
    }
    let cur_row = (cursor.0 as usize).min(total_rows.saturating_sub(1));
    let row_text = |r: usize| -> String {
        let (buf, _) = view.render_virtual_row(r);
        let (s, _) = buffer_row_slice(&buf, width, 0, max_col);
        s.trim_end_matches(' ').to_owned()
    };

    match motion {
        PaneCopyMotion::LineEnd => {
            let text = row_text(cur_row);
            let col = crate::input::copy_mode::last_character_col(&text).unwrap_or(0);
            TerminalTextPoint {
                row: cur_row as u32,
                col: col.min(max_col),
            }
        }
        PaneCopyMotion::FirstNonBlank => {
            let text = row_text(cur_row);
            let col = crate::input::copy_mode::first_non_blank_col(&text).unwrap_or(0);
            TerminalTextPoint {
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
            TerminalTextPoint {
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
                return TerminalTextPoint {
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
            TerminalTextPoint {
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
) -> (Vec<PaneTextRange>, usize, Option<usize>, Option<usize>) {
    let width = pane_inner.width.max(1);
    let height = pane_inner.height.max(1);
    if query.is_empty() || raw.is_empty() {
        return (Vec::new(), 0, None, None);
    }
    let view = DormantViewport::from_raw(raw, width, height, offset_from_bottom);
    let total_rows = view.total_virtual_rows();
    let max_col = width.saturating_sub(1);
    let needle = if case_sensitive {
        query.to_owned()
    } else {
        query.to_lowercase()
    };

    let mut all_matches: Vec<PaneTextRange> = Vec::new();
    for r in 0..total_rows {
        let (buf, _) = view.render_virtual_row(r);
        let (row_str, spans) = buffer_row_slice(&buf, width, 0, max_col);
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
                    let (start_col, end_col) = byte_range_to_cols(&spans, b_start, b_end, 0);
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
            let (start_col, end_col) = byte_range_to_cols(&spans, b_start, b_end, 0);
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
    resolve: fn(&str, usize) -> Option<Range<usize>>,
) -> (Option<String>, Vec<PaneLinkRegion>) {
    let width = pane_inner.width;
    let height = pane_inner.height;
    if width == 0 || height == 0 || raw.is_empty() || col >= width || viewport_row >= height {
        return (None, Vec::new());
    }
    let view = DormantViewport::from_raw(raw, width, height, offset_from_bottom);
    let virtual_row = view.scroll_top().saturating_add(usize::from(viewport_row));
    if virtual_row >= view.total_virtual_rows() {
        return (None, Vec::new());
    }
    let (buf, _) = view.render_virtual_row(virtual_row);
    let max_col = width.saturating_sub(1);
    let (row_str, spans) = buffer_row_slice(&buf, width, 0, max_col);
    let Some(&(byte_idx, _, _)) = spans.iter().find(|&&(_, cs, ce)| col >= cs && col <= ce) else {
        return (None, Vec::new());
    };
    let Some(range) = resolve(&row_str, byte_idx) else {
        return (None, Vec::new());
    };
    let url = row_str.get(range.clone()).map(ToOwned::to_owned);
    let (start_col, end_col) = byte_range_to_cols(&spans, range.start, range.end, col);
    (
        url,
        vec![PaneLinkRegion {
            row: viewport_row,
            start_col,
            end_col,
        }],
    )
}
