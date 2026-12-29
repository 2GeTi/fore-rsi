//! Full-frame and incremental span diffing with wide-grapheme coverage and
//! unambiguous inline cursor advancement.

use std::cmp;

use unicode_width::UnicodeWidthStr;

use crate::protocol::{CellData, FrameData};

use super::stream::{AnsiStream, SanitizedHyperlinks};

/// Single-pass profiling counters collected directly during cell emission.
#[derive(Clone, Copy, Default)]
pub(super) struct BlitMetrics {
    pub(super) scanned_cells: u64,
    pub(super) changed_cells: u64,
    pub(super) changed_runs: u64,
}

impl BlitMetrics {
    #[inline]
    fn record_emit(&mut self, in_run: &mut bool) {
        self.changed_cells += 1;
        if !*in_run {
            self.changed_runs += 1;
            *in_run = true;
        }
    }
}

/// Emits every visible cell in `frame`, skipping continuation cells covered by
/// wide graphemes and batching contiguous inline-safe ASCII / wide CJK runs.
pub(super) fn emit_full_frame<'a>(
    stream: &mut AnsiStream<'a>,
    frame: &FrameData,
    links: &'a SanitizedHyperlinks<'_>,
) -> BlitMetrics {
    let mut metrics = BlitMetrics {
        scanned_cells: frame.cells.len() as u64,
        ..BlitMetrics::default()
    };
    let width = usize::from(frame.width);
    if width == 0 || frame.height == 0 {
        return metrics;
    }

    for (row_idx, row_cells) in frame
        .cells
        .chunks_exact(width)
        .take(usize::from(frame.height))
        .enumerate()
    {
        let row = row_idx as u16;
        let mut to_skip = 0usize;
        let mut next_inline_col = None;
        let mut in_run = false;

        for (col_idx, cell) in row_cells.iter().enumerate() {
            if to_skip > 0 {
                to_skip -= 1;
                continue;
            }
            if cell.skip {
                next_inline_col = None;
                in_run = false;
                continue;
            }

            let col = col_idx as u16;
            let cursor_position = (next_inline_col != Some(col)).then_some((col, row));
            stream.write_cell(cursor_position, cell, links.get(cell));
            let cell_w = cell_width(cell);
            next_inline_col = inline_next_column(cell, cell_w, col, frame.width);
            to_skip = cell_w.saturating_sub(1);
            metrics.record_emit(&mut in_run);
        }
    }
    metrics
}

/// A single horizontal slice of current and previous cells to diff at `(row, start_col)`.
pub(super) struct DiffSpan<'a> {
    pub(super) row: u16,
    pub(super) start_col: u16,
    pub(super) frame_width: u16,
    pub(super) curr: &'a [CellData],
    pub(super) prev: &'a [CellData],
}

/// Diffs every row of `frame` against `prev` through [`emit_diff_span`].
pub(super) fn emit_diff_frame<'a>(
    stream: &mut AnsiStream<'a>,
    frame: &FrameData,
    prev: &FrameData,
    curr_links: &'a SanitizedHyperlinks<'_>,
    prev_links: &SanitizedHyperlinks<'_>,
) -> BlitMetrics {
    let mut metrics = BlitMetrics {
        scanned_cells: frame.cells.len() as u64,
        ..BlitMetrics::default()
    };
    let width = usize::from(frame.width);
    if width == 0 || frame.height == 0 {
        return metrics;
    }

    for (row_idx, (curr_row, prev_row)) in frame
        .cells
        .chunks_exact(width)
        .zip(prev.cells.chunks_exact(width))
        .take(usize::from(frame.height))
        .enumerate()
    {
        emit_diff_span(
            stream,
            DiffSpan {
                row: row_idx as u16,
                start_col: 0,
                frame_width: frame.width,
                curr: curr_row,
                prev: prev_row,
            },
            curr_links,
            prev_links,
            &mut metrics,
        );
    }
    metrics
}

/// Diffs one horizontal span `(row, start_col..)` against `prev`.
///
/// Shared by full-frame diffing and retained-surface incremental patches so
/// wide-grapheme reveal/skip invalidation and inline CUP batching have a single
/// source of truth.
pub(super) fn emit_diff_span<'a>(
    stream: &mut AnsiStream<'a>,
    span: DiffSpan<'_>,
    curr_links: &'a SanitizedHyperlinks<'_>,
    prev_links: &SanitizedHyperlinks<'_>,
    metrics: &mut BlitMetrics,
) {
    let mut invalidated = 0usize;
    let mut to_skip = 0usize;
    // Clients disable host autowrap, so unambiguous inline runs never wrap into
    // adjacent rows even during a concurrent resize.
    let mut next_inline_col = None;
    let mut in_run = false;

    for (offset, (cell, prev_cell)) in span.curr.iter().zip(span.prev.iter()).enumerate() {
        let col = span.start_col + offset as u16;
        let curr_width = cell_width(cell);
        let changed = !cell.skip
            && (invalidated > 0 || !cells_visually_equal(curr_links, cell, prev_links, prev_cell))
            && to_skip == 0;
        if changed {
            let cursor_position =
                (next_inline_col != Some(col) || invalidated > 0).then_some((col, span.row));
            stream.write_cell(cursor_position, cell, curr_links.get(cell));
            next_inline_col = inline_next_column(cell, curr_width, col, span.frame_width);
            metrics.record_emit(&mut in_run);
        } else {
            in_run = false;
        }

        to_skip = curr_width.saturating_sub(1);
        let prev_width = if prev_cell.symbol == cell.symbol {
            curr_width
        } else {
            cell_width(prev_cell)
        };
        let affected_width = cmp::max(curr_width, prev_width);
        invalidated = cmp::max(affected_width, invalidated).saturating_sub(1);
    }
}

fn cells_visually_equal(
    curr_links: &SanitizedHyperlinks<'_>,
    cell: &CellData,
    prev_links: &SanitizedHyperlinks<'_>,
    prev_cell: &CellData,
) -> bool {
    cell.symbol == prev_cell.symbol
        && cell.fg == prev_cell.fg
        && cell.bg == prev_cell.bg
        && cell.modifier == prev_cell.modifier
        && curr_links.get(cell) == prev_links.get(prev_cell)
}

fn cell_width(cell: &CellData) -> usize {
    let bytes = cell.symbol.as_bytes();
    if bytes.len() == 1 && (0x20..=0x7e).contains(&bytes[0]) {
        return 1;
    }
    if is_halfwidth_katakana_voiced_grapheme(&cell.symbol) {
        return 2;
    }
    cell.symbol.width()
}

fn is_halfwidth_katakana_voiced_grapheme(symbol: &str) -> bool {
    let mut chars = symbol.chars();
    let (Some(base), Some(mark), None) = (chars.next(), chars.next(), chars.next()) else {
        return false;
    };
    ('\u{ff66}'..='\u{ff9d}').contains(&base) && matches!(mark, '\u{ff9e}' | '\u{ff9f}')
}

/// Predicts the column the host cursor lands on after writing `cell` only when
/// every terminal agrees on its advance width; otherwise returns `None` so the
/// next painted cell re-anchors explicitly with CUP.
fn inline_next_column(cell: &CellData, width: usize, col: u16, frame_width: u16) -> Option<u16> {
    if cell.symbol.is_ascii() && width == 1 {
        let next = col.saturating_add(1);
        return (next < frame_width).then_some(next);
    }
    if width == 2 {
        let mut chars = cell.symbol.chars();
        if let (Some(ch), None) = (chars.next(), chars.next()) {
            if is_unambiguous_wide_cjk_char(ch) {
                let next = col.saturating_add(2);
                return (next < frame_width).then_some(next);
            }
        }
    }
    None
}

fn is_unambiguous_wide_cjk_char(ch: char) -> bool {
    matches!(
        ch,
        '\u{3000}'..='\u{3029}'
            | '\u{3030}'..='\u{303e}'
            | '\u{3400}'..='\u{4dbf}'
            | '\u{4e00}'..='\u{9ffc}'
            | '\u{ac00}'..='\u{d7a3}'
            | '\u{f900}'..='\u{fa6d}'
            | '\u{fa70}'..='\u{fad9}'
            | '\u{fe30}'..='\u{fe4f}'
            | '\u{ff01}'..='\u{ff60}'
            | '\u{ffe0}'..='\u{ffe6}'
    )
}
