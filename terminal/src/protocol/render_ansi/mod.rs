//! Frame blitting — encodes [`FrameData`] and incremental [`PaneSurfacePatchRow`]
//! updates into minimal ANSI/VT escape streams.
//!
//! Each emitted frame follows one synchronized envelope:
//!
//! ```text
//! CSI ? 2026 h (BSU) --> CSI ? 25 l (hide) --> OSC 8 close --> [CSI 2 J on first frame]
//!                    --> full redraw or row-span diff (CUP, canonical SGR, OSC 8, UTF-8)
//!                    --> close open OSC 8 & reset SGR --> CUP + [DECSCUSR] + DECTCEM
//!                    --> CSI ? 2026 l (ESU) --> [post-sync IME CUP + DECTCEM on non-Windows]
//! ```
//!
//! Submodule split by orthogonal responsibility:
//! - [`stream`]: canonical SGR style/color state machine, OSC 8 sanitization, and zero-alloc byte emission
//! - [`diff`]: full-frame and span-based incremental diffing with wide-grapheme / CJK inline batching

mod diff;
mod stream;

#[cfg(test)]
mod tests;

use std::ops::Range;
use std::time::Instant;

use crate::protocol::{CellData, CursorState, FrameData, PaneSurfacePatchRow};

use self::diff::{BlitMetrics, DiffSpan};
use self::stream::{
    AnsiStream, HostCursorState, ImeAnchorPolicy, SanitizedHyperlinks, REVERSED_MODIFIER,
    SYNC_OUTPUT_END,
};

const MAX_PREALLOC_BYTES: usize = 256 * 1024;

/// Controls whether the host terminal's hardware cursor may be shown for a frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum HostCursorMode {
    /// Reflect `frame.cursor.visible` directly on the host terminal cursor.
    #[default]
    Native,
    /// Keep the host terminal cursor hidden while parking it at the logical cursor
    /// cell (used when the client renders a reverse-video block cursor in cells).
    Suppressed,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct CursorMemory {
    last_visible: Option<(u16, u16)>,
    last_shape: u8,
    mode: HostCursorMode,
}

#[derive(Clone, Copy, Debug)]
struct FrameSize {
    width: u16,
    height: u16,
}

impl FrameSize {
    fn of(frame: &FrameData) -> Self {
        Self {
            width: frame.width,
            height: frame.height,
        }
    }

    fn clamp_cursor(self, x: u16, y: u16) -> (u16, u16) {
        (
            x.min(self.width.saturating_sub(1)),
            y.min(self.height.saturating_sub(1)),
        )
    }

    fn cell_index(self, x: u16, y: u16) -> Option<usize> {
        (x < self.width && y < self.height)
            .then(|| usize::from(y) * usize::from(self.width) + usize::from(x))
    }
}

/// Returns the byte offset of the final DEC 2026 end-of-sync sequence (`CSI ? 2026 l`).
///
/// Called by Kitty graphics emitters (`server::render_stream`, `client::graphics::frame_output`)
/// to splice image payloads immediately before ending synchronized output.
pub(crate) fn final_sync_output_end(bytes: &[u8]) -> Option<usize> {
    bytes
        .windows(SYNC_OUTPUT_END.len())
        .rposition(|window| window == SYNC_OUTPUT_END)
}

/// Returns a copy of `frame` with its visible cursor cell rendered in reverse video.
///
/// Called by `client::state::ClientState` when drawing the cursor in cell content
/// instead of showing the host terminal cursor.
pub(crate) fn frame_with_drawn_cursor(mut frame: FrameData) -> FrameData {
    if let Some(cursor) = frame.cursor.as_ref().filter(|cursor| cursor.visible) {
        let size = FrameSize::of(&frame);
        let (x, y) = size.clamp_cursor(cursor.x, cursor.y);
        if let Some(cell) = size
            .cell_index(x, y)
            .and_then(|idx| frame.cells.get_mut(idx))
        {
            cell.modifier ^= REVERSED_MODIFIER;
        }
    }
    frame
}

/// Bytes and deferred encoder cursor state produced for one terminal frame.
pub(crate) struct EncodedBlit {
    /// Terminal escape bytes ready to write to the host terminal.
    pub(crate) bytes: Vec<u8>,
    /// Whether this frame was encoded as a full redraw.
    pub(crate) full: bool,
    next_cursor: CursorMemory,
}

/// Stateful encoder that diffs semantic [`FrameData`] snapshots and retained
/// [`PaneSurfacePatchRow`] updates into ANSI escape streams.
///
/// `encode` / `encode_patch` are side-effect-free on the committed baseline so
/// callers can abort on write failure without corrupting encoder state; callers
/// advance the baseline via `commit` / `commit_patch` only after I/O succeeds.
#[derive(Default)]
pub(crate) struct BlitEncoder {
    last_frame: Option<FrameData>,
    cursor: CursorMemory,
}

impl BlitEncoder {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn is_current(&self, frame: &FrameData) -> bool {
        self.last_frame.as_ref() == Some(frame)
    }

    /// Encodes `frame` against the committed baseline (or as a full redraw when
    /// `repaint` is true, no baseline exists, or dimensions changed).
    pub(crate) fn encode(
        &self,
        frame: &FrameData,
        repaint: bool,
        cursor_mode: HostCursorMode,
    ) -> EncodedBlit {
        self.encode_frame_with_policy(
            frame,
            repaint,
            cursor_mode,
            ImeAnchorPolicy::platform_default(),
        )
    }

    /// Commits a previously encoded full or diff frame as the new baseline.
    pub(crate) fn commit(&mut self, frame: FrameData, encoded: EncodedBlit) {
        self.cursor = encoded.next_cursor;
        self.last_frame = Some(frame);
    }

    /// Encodes disjoint incremental `rows` and an optional cursor update directly
    /// against the committed baseline without rebuilding a full `FrameData`.
    ///
    /// Returns `None` if no baseline exists, any row exceeds frame bounds, any
    /// touched cell carries an OSC 8 hyperlink, or rows overlap.
    pub(crate) fn encode_patch(
        &self,
        rows: &[PaneSurfacePatchRow],
        cursor: Option<CursorState>,
        cursor_mode: HostCursorMode,
    ) -> Option<EncodedBlit> {
        let frame = self.last_frame.as_ref()?;
        if rows.iter().any(|row| !patch_row_fits(frame, row)) || patch_rows_overlap(rows) {
            return None;
        }
        // Metadata-only revisions need no output unless cursor state or visibility policy changed.
        if rows.is_empty() && cursor == frame.cursor && self.cursor.mode == cursor_mode {
            return Some(EncodedBlit {
                bytes: Vec::new(),
                full: false,
                next_cursor: self.cursor,
            });
        }

        let estimated = rows
            .iter()
            .map(|row| row.cells.len().saturating_mul(2))
            .sum::<usize>()
            .saturating_add(64)
            .min(MAX_PREALLOC_BYTES);
        let mut stream = AnsiStream::with_capacity(estimated);
        stream.begin_frame(false);

        let empty_links = SanitizedHyperlinks::empty();
        let mut metrics = BlitMetrics::default();
        for row in rows {
            let range = patch_row_range(frame, row)?;
            diff::emit_diff_span(
                &mut stream,
                DiffSpan {
                    row: row.y,
                    start_col: row.x,
                    frame_width: frame.width,
                    curr: &row.cells,
                    prev: &frame.cells[range],
                },
                &empty_links,
                &empty_links,
                &mut metrics,
            );
        }

        Some(self.finish_blit(
            stream,
            FrameSize::of(frame),
            cursor.as_ref(),
            cursor_mode,
            ImeAnchorPolicy::platform_default(),
            false,
        ))
    }

    /// Augments raw incremental `rows` with reverse-video cursor cell toggles so
    /// a client-drawn cursor moves cleanly without a full-frame re-encode.
    pub(crate) fn patch_rows_with_drawn_cursor(
        &self,
        rows: &[PaneSurfacePatchRow],
        cursor: Option<&CursorState>,
    ) -> Option<Vec<PaneSurfacePatchRow>> {
        let frame = self.last_frame.as_ref()?;
        let size = FrameSize::of(frame);
        let mut rows = rows.to_vec();
        let previous = frame
            .cursor
            .as_ref()
            .filter(|cursor| cursor.visible)
            .map(|cursor| size.clamp_cursor(cursor.x, cursor.y));
        let next = cursor
            .filter(|cursor| cursor.visible)
            .map(|cursor| size.clamp_cursor(cursor.x, cursor.y));

        if let Some((x, y)) = previous.filter(|position| Some(*position) != next) {
            if patch_cell_mut(&mut rows, x, y).is_none() {
                push_toggled_cursor_cell(frame, size, &mut rows, x, y)?;
            }
        }
        if let Some((x, y)) = next {
            if let Some(cell) = patch_cell_mut(&mut rows, x, y) {
                cell.modifier ^= REVERSED_MODIFIER;
            } else if previous != next {
                push_toggled_cursor_cell(frame, size, &mut rows, x, y)?;
            }
        }
        Some(rows)
    }

    /// Atomically applies `rows`, `cursor`, and `encoded` cursor memory to the
    /// committed baseline. Leaves the baseline untouched if any row is out of bounds.
    pub(crate) fn commit_patch(
        &mut self,
        rows: &[PaneSurfacePatchRow],
        cursor: Option<CursorState>,
        encoded: EncodedBlit,
    ) -> bool {
        let Some(frame) = self.last_frame.as_mut() else {
            return false;
        };
        if rows.iter().any(|row| patch_row_range(frame, row).is_none()) {
            return false;
        }
        for row in rows {
            if let Some(range) = patch_row_range(frame, row) {
                frame.cells[range].clone_from_slice(&row.cells);
            }
        }
        frame.cursor = cursor;
        self.cursor = encoded.next_cursor;
        true
    }

    fn encode_frame_with_policy(
        &self,
        frame: &FrameData,
        repaint: bool,
        cursor_mode: HostCursorMode,
        ime_anchor: ImeAnchorPolicy,
    ) -> EncodedBlit {
        let previous_frame = self.last_frame.as_ref();
        let diff_base = (!repaint)
            .then_some(previous_frame)
            .flatten()
            .filter(|prev| prev.width == frame.width && prev.height == frame.height);
        let full = diff_base.is_none();
        // Only clear the host screen on the very first frame; resize/repaint redraws
        // overwrite every cell in place inside DEC 2026 sync to avoid flash.
        let clear_screen = previous_frame.is_none();

        let prof_started = crate::ui::render_prof::timer();
        let capacity = if full {
            frame
                .cells
                .len()
                .saturating_mul(2)
                .saturating_add(64)
                .min(MAX_PREALLOC_BYTES)
        } else {
            256
        };

        let curr_links = SanitizedHyperlinks::from_frame(frame);
        let mut stream = AnsiStream::with_capacity(capacity);
        stream.begin_frame(clear_screen);

        let metrics = match diff_base {
            Some(prev) => {
                let prev_links = SanitizedHyperlinks::from_frame(prev);
                diff::emit_diff_frame(&mut stream, frame, prev, &curr_links, &prev_links)
            }
            None => diff::emit_full_frame(&mut stream, frame, &curr_links),
        };

        let encoded = self.finish_blit(
            stream,
            FrameSize::of(frame),
            frame.cursor.as_ref(),
            cursor_mode,
            ime_anchor,
            full,
        );
        record_prof_stats(prof_started, encoded.bytes.len(), metrics, full);
        encoded
    }

    fn finish_blit(
        &self,
        stream: AnsiStream<'_>,
        size: FrameSize,
        cursor: Option<&CursorState>,
        cursor_mode: HostCursorMode,
        ime_anchor: ImeAnchorPolicy,
        full: bool,
    ) -> EncodedBlit {
        let mut next_cursor = self.cursor;
        let host_cursor = resolve_host_cursor(size, cursor, &mut next_cursor, cursor_mode);
        let bytes = stream.finish_frame(host_cursor, &mut next_cursor.last_shape, ime_anchor);
        EncodedBlit {
            bytes,
            full,
            next_cursor,
        }
    }
}

fn resolve_host_cursor(
    size: FrameSize,
    cursor: Option<&CursorState>,
    memory: &mut CursorMemory,
    mode: HostCursorMode,
) -> HostCursorState {
    memory.mode = mode;
    let (position, raw_visible, shape) = match cursor {
        Some(cursor) => {
            let position = size.clamp_cursor(cursor.x, cursor.y);
            if cursor.visible {
                memory.last_visible = Some(position);
            }
            let shape = if cursor.shape <= 6 { cursor.shape } else { 0 };
            (position, cursor.visible, shape)
        }
        None => {
            let (x, y) = memory.last_visible.unwrap_or((u16::MAX, u16::MAX));
            (size.clamp_cursor(x, y), false, 0)
        }
    };
    HostCursorState {
        position,
        visible: raw_visible && mode == HostCursorMode::Native,
        shape,
    }
}

fn record_prof_stats(started: Option<Instant>, bytes_len: usize, metrics: BlitMetrics, full: bool) {
    if started.is_none() {
        return;
    }
    crate::ui::render_prof::duration_since("ansi_encode.total", started);
    crate::ui::render_prof::counter("ansi_encode.bytes", bytes_len as u64);
    crate::ui::render_prof::counter("ansi_encode.scanned_cells", metrics.scanned_cells);
    crate::ui::render_prof::counter("ansi_encode.changed_cells", metrics.changed_cells);
    crate::ui::render_prof::counter("ansi_encode.changed_runs", metrics.changed_runs);
    crate::ui::render_prof::event(if full {
        "ansi_encode.full"
    } else {
        "ansi_encode.partial"
    });
}

fn patch_row_range(frame: &FrameData, row: &PaneSurfacePatchRow) -> Option<Range<usize>> {
    let width = usize::from(frame.width);
    let row_end = usize::from(row.x).checked_add(row.cells.len())?;
    if row.y >= frame.height || row_end > width {
        return None;
    }
    let start = usize::from(row.y)
        .checked_mul(width)?
        .checked_add(usize::from(row.x))?;
    let end = start.checked_add(row.cells.len())?;
    (end <= frame.cells.len()).then_some(start..end)
}

fn patch_row_fits(frame: &FrameData, row: &PaneSurfacePatchRow) -> bool {
    let Some(range) = patch_row_range(frame, row) else {
        return false;
    };
    row.cells.iter().all(|cell| cell.hyperlink.is_none())
        && frame.cells[range]
            .iter()
            .all(|cell| cell.hyperlink.is_none())
}

fn patch_rows_overlap(rows: &[PaneSurfacePatchRow]) -> bool {
    if rows.len() < 2 {
        return false;
    }
    let mut spans = rows
        .iter()
        .map(|row| {
            let start = usize::from(row.x);
            (row.y, start, start.saturating_add(row.cells.len()))
        })
        .collect::<Vec<_>>();
    spans.sort_unstable();
    spans
        .windows(2)
        .any(|pair| pair[0].0 == pair[1].0 && pair[1].1 < pair[0].2)
}

fn patch_cell_mut(rows: &mut [PaneSurfacePatchRow], x: u16, y: u16) -> Option<&mut CellData> {
    rows.iter_mut().rev().find_map(|row| {
        if row.y != y || x < row.x {
            return None;
        }
        row.cells.get_mut(usize::from(x - row.x))
    })
}

fn push_toggled_cursor_cell(
    frame: &FrameData,
    size: FrameSize,
    rows: &mut Vec<PaneSurfacePatchRow>,
    x: u16,
    y: u16,
) -> Option<()> {
    let mut cell = frame.cells.get(size.cell_index(x, y)?)?.clone();
    cell.modifier ^= REVERSED_MODIFIER;
    rows.push(PaneSurfacePatchRow {
        x,
        y,
        cells: vec![cell],
    });
    Some(())
}
