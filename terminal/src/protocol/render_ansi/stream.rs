//! Zero-allocation ANSI/VT escape stream writer, canonical SGR state machine,
//! OSC 8 hyperlink sanitization, and DEC 2026 synchronized-output framing.

use std::borrow::Cow;

use crate::protocol::{underline_style_from_modifier, CellData, FrameData};

const SYNC_OUTPUT_BEGIN: &[u8] = b"\x1b[?2026h";
pub(super) const SYNC_OUTPUT_END: &[u8] = b"\x1b[?2026l";
const CURSOR_HIDE: &[u8] = b"\x1b[?25l";
const CURSOR_SHOW: &[u8] = b"\x1b[?25h";
const CLEAR_SCREEN: &[u8] = b"\x1b[2J";
const SGR_RESET: &[u8] = b"\x1b[0m";
const OSC8_CLOSE: &[u8] = b"\x1b]8;;\x1b\\";

// `ratatui::Modifier` bit positions 0..=8 map directly to SGR 1..=9 (bit 3 is underline).
const UNDERLINED_BIT: u16 = 1 << 3;
pub(super) const REVERSED_MODIFIER: u16 = 1 << 6;
const NON_UNDERLINE_MODIFIER_MASK: u16 = 0x01FF & !UNDERLINED_BIT;

#[derive(Clone, Copy)]
enum ColorTarget {
    Foreground,
    Background,
}

/// Canonicalized SGR color parsed once from a packed wire `u32`.
///
/// Unknown tags and out-of-range named indices normalize to `Default` so
/// visually equivalent wire encodings deduplicate without building strings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SgrColor {
    Default,
    Standard(u8),
    Bright(u8),
    Indexed(u8),
    Rgb(u8, u8, u8),
}

impl SgrColor {
    fn from_packed(val: u32) -> Self {
        match val >> 24 {
            0x00 => match val & 0xFF {
                code @ 0x01..=0x08 => Self::Standard((code - 1) as u8),
                code @ 0x09..=0x10 => Self::Bright((code - 9) as u8),
                _ => Self::Default,
            },
            0x01 => Self::Indexed((val & 0xFF) as u8),
            0x02 => Self::Rgb(
                ((val >> 16) & 0xFF) as u8,
                ((val >> 8) & 0xFF) as u8,
                (val & 0xFF) as u8,
            ),
            _ => Self::Default,
        }
    }

    fn write_sgr(self, out: &mut Vec<u8>, target: ColorTarget) {
        let (default_code, std_base, bright_base, extended_prefix): (&[u8], u8, u8, &[u8]) =
            match target {
                ColorTarget::Foreground => (b"39", 30, 90, b"38"),
                ColorTarget::Background => (b"49", 40, 100, b"48"),
            };
        match self {
            Self::Default => out.extend_from_slice(default_code),
            Self::Standard(idx) => push_u8(out, std_base + idx),
            Self::Bright(idx) => push_u8(out, bright_base + idx),
            Self::Indexed(idx) => {
                out.extend_from_slice(extended_prefix);
                out.extend_from_slice(b";5;");
                push_u8(out, idx);
            }
            Self::Rgb(r, g, b) => {
                out.extend_from_slice(extended_prefix);
                out.extend_from_slice(b";2;");
                push_u8(out, r);
                out.push(b';');
                push_u8(out, g);
                out.push(b';');
                push_u8(out, b);
            }
        }
    }
}

/// Canonical cell SGR state; two cells produce identical SGR bytes iff their
/// `SgrStyle` values are equal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SgrStyle {
    fg: SgrColor,
    bg: SgrColor,
    attrs: u16,
    /// `0` = none, `1` = single (`4`), `2..=5` = extended (`4:2`..`4:5`).
    underline: u8,
}

impl SgrStyle {
    pub(super) fn from_cell(cell: &CellData) -> Self {
        Self::from_raw(cell.fg, cell.bg, cell.modifier)
    }

    pub(super) fn from_raw(fg: u32, bg: u32, modifier: u16) -> Self {
        let underline = if modifier & UNDERLINED_BIT == 0 {
            0
        } else {
            match underline_style_from_modifier(modifier) {
                style @ 2..=5 => style,
                _ => 1,
            }
        };
        Self {
            fg: SgrColor::from_packed(fg),
            bg: SgrColor::from_packed(bg),
            attrs: modifier & NON_UNDERLINE_MODIFIER_MASK,
            underline,
        }
    }

    /// Writes a reset-prefixed SGR sequence (`\x1b[0;...;fg;bgm`) directly into `out`.
    ///
    /// Always leading with `0` guarantees stale attributes or extended underline
    /// styles cannot leak across terminals with uneven partial-reset support.
    pub(super) fn write_sequence(self, out: &mut Vec<u8>) {
        out.extend_from_slice(b"\x1b[0");
        for bit in 0..=8u16 {
            if bit == 3 {
                match self.underline {
                    0 => {}
                    1 => out.extend_from_slice(b";4"),
                    style => {
                        out.extend_from_slice(b";4:");
                        out.push(b'0' + style);
                    }
                }
            } else if self.attrs & (1 << bit) != 0 {
                out.push(b';');
                out.push(b'1' + bit as u8);
            }
        }
        out.push(b';');
        self.fg.write_sgr(out, ColorTarget::Foreground);
        out.push(b';');
        self.bg.write_sgr(out, ColorTarget::Background);
        out.push(b'm');
    }
}

/// Pre-sanitized OSC 8 hyperlink table for a single frame.
///
/// Clean URIs borrow straight from `FrameData::hyperlinks` without allocating;
/// URIs containing control characters (including ESC `0x1b` and BEL `0x07`) are
/// stripped once per frame rather than per cell.
pub(super) struct SanitizedHyperlinks<'a>(Vec<Option<Cow<'a, str>>>);

impl<'a> SanitizedHyperlinks<'a> {
    pub(super) fn empty() -> Self {
        Self(Vec::new())
    }

    pub(super) fn from_frame(frame: &'a FrameData) -> Self {
        if frame.hyperlinks.is_empty() {
            return Self::empty();
        }
        Self(
            frame
                .hyperlinks
                .iter()
                .map(|uri| sanitize_hyperlink_uri(uri))
                .collect(),
        )
    }

    pub(super) fn get(&self, cell: &CellData) -> Option<&str> {
        let index = cell.hyperlink? as usize;
        self.0.get(index)?.as_deref()
    }
}

fn sanitize_hyperlink_uri(uri: &str) -> Option<Cow<'_, str>> {
    if uri.is_empty() {
        return None;
    }
    // `char::is_control` covers C0/C1 control characters, including ESC (0x1b) and BEL (0x07).
    if !uri.chars().any(char::is_control) {
        return Some(Cow::Borrowed(uri));
    }
    let sanitized: String = uri.chars().filter(|ch| !ch.is_control()).collect();
    (!sanitized.is_empty()).then_some(Cow::Owned(sanitized))
}

/// Whether to re-emit the resolved cursor anchor after ending DEC 2026 sync.
///
/// Non-Windows targets repeat final CUP + DECTCEM after `CSI ? 2026 l` so native
/// IMEs track candidate-window placement; Windows Terminal exposes that repeat as
/// visible cursor movement, so Windows keeps cursor updates inside sync only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ImeAnchorPolicy(bool);

impl ImeAnchorPolicy {
    #[cfg(any(not(windows), test))]
    pub(super) const REPEAT_AFTER_SYNC: Self = Self(true);
    #[cfg(any(windows, test))]
    pub(super) const INSIDE_SYNC_ONLY: Self = Self(false);

    pub(super) const fn platform_default() -> Self {
        #[cfg(windows)]
        {
            Self::INSIDE_SYNC_ONLY
        }
        #[cfg(not(windows))]
        {
            Self::REPEAT_AFTER_SYNC
        }
    }
}

/// Resolved host-terminal cursor state emitted at the tail of each frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct HostCursorState {
    pub(super) position: (u16, u16),
    pub(super) visible: bool,
    /// DECSCUSR parameter (`0..=6`, where `0` means terminal default).
    pub(super) shape: u8,
}

/// Low-allocation byte-stream emitter for one synchronized terminal frame.
pub(super) struct AnsiStream<'a> {
    bytes: Vec<u8>,
    last_style: Option<SgrStyle>,
    active_hyperlink: Option<&'a str>,
}

impl<'a> AnsiStream<'a> {
    pub(super) fn with_capacity(capacity: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(capacity),
            last_style: None,
            active_hyperlink: None,
        }
    }

    /// Opens a DEC 2026 synchronized update, hides the hardware cursor, resets
    /// any outer OSC 8 state, and optionally clears the screen (`ED 2`).
    pub(super) fn begin_frame(&mut self, clear_screen: bool) {
        self.bytes.extend_from_slice(SYNC_OUTPUT_BEGIN);
        self.bytes.extend_from_slice(CURSOR_HIDE);
        self.bytes.extend_from_slice(OSC8_CLOSE);
        if clear_screen {
            self.bytes.extend_from_slice(CLEAR_SCREEN);
        }
    }

    /// Emits a single cell with optional CUP positioning, deduplicated SGR, and
    /// deduplicated OSC 8 hyperlink transitions.
    pub(super) fn write_cell(
        &mut self,
        cursor_position: Option<(u16, u16)>,
        cell: &CellData,
        hyperlink: Option<&'a str>,
    ) {
        if cell.skip {
            return;
        }
        if let Some(position) = cursor_position {
            push_cup(&mut self.bytes, position);
        }
        let style = SgrStyle::from_cell(cell);
        if self.last_style != Some(style) {
            style.write_sequence(&mut self.bytes);
            self.last_style = Some(style);
        }
        if self.active_hyperlink != hyperlink {
            if self.active_hyperlink.is_some() {
                self.bytes.extend_from_slice(OSC8_CLOSE);
            }
            self.active_hyperlink = hyperlink;
            if let Some(uri) = hyperlink {
                self.bytes.extend_from_slice(b"\x1b]8;;");
                self.bytes.extend_from_slice(uri.as_bytes());
                self.bytes.extend_from_slice(b"\x1b\\");
            }
        }
        self.bytes.extend_from_slice(cell.symbol.as_bytes());
    }

    /// Closes any open OSC 8 hyperlink and resets SGR if any cell was painted.
    pub(super) fn finish_cells(&mut self) {
        if self.active_hyperlink.take().is_some() {
            self.bytes.extend_from_slice(OSC8_CLOSE);
        }
        if self.last_style.is_some() {
            self.bytes.extend_from_slice(SGR_RESET);
        }
    }

    /// Finishes cell output, emits the resolved cursor position/shape/visibility
    /// inside DEC 2026 sync, closes sync, and optionally repeats the IME anchor.
    pub(super) fn finish_frame(
        mut self,
        host_cursor: HostCursorState,
        last_shape: &mut u8,
        ime_anchor: ImeAnchorPolicy,
    ) -> Vec<u8> {
        self.finish_cells();
        let visibility = if host_cursor.visible {
            CURSOR_SHOW
        } else {
            CURSOR_HIDE
        };

        // Position cursor and update DECSCUSR while hidden so terminals never
        // flash the hardware cursor at the last painted cell.
        push_cup(&mut self.bytes, host_cursor.position);
        if host_cursor.shape != *last_shape {
            self.bytes.extend_from_slice(b"\x1b[");
            push_u8(&mut self.bytes, host_cursor.shape);
            self.bytes.extend_from_slice(b" q");
            *last_shape = host_cursor.shape;
        }
        self.bytes.extend_from_slice(visibility);
        self.bytes.extend_from_slice(SYNC_OUTPUT_END);

        if ime_anchor.0 {
            push_cup(&mut self.bytes, host_cursor.position);
            self.bytes.extend_from_slice(visibility);
        }
        self.bytes
    }

    #[cfg(test)]
    pub(super) fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }
}

fn push_cup(out: &mut Vec<u8>, (x, y): (u16, u16)) {
    out.extend_from_slice(b"\x1b[");
    push_u16(out, y.saturating_add(1));
    out.push(b';');
    push_u16(out, x.saturating_add(1));
    out.push(b'H');
}

fn push_u8(out: &mut Vec<u8>, value: u8) {
    if value >= 100 {
        out.push(b'0' + value / 100);
    }
    if value >= 10 {
        out.push(b'0' + (value / 10) % 10);
    }
    out.push(b'0' + value % 10);
}

fn push_u16(out: &mut Vec<u8>, mut value: u16) {
    let mut buf = [0u8; 5];
    let mut len = 0;
    loop {
        buf[len] = b'0' + (value % 10) as u8;
        len += 1;
        value /= 10;
        if value == 0 {
            break;
        }
    }
    for &digit in buf[..len].iter().rev() {
        out.push(digit);
    }
}
