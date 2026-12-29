//! Stateless byte scanners and decoders for terminal input protocols.
//!
//! Owns wire-level framing and decoding rules with zero timer or mutable framer state:
//! - Bracketed paste (`CSI 200 ~ ... CSI 201 ~`, XTerm mode 2004)
//! - UTF-8 character boundary scanning (including `ESC` + UTF-8 Alt chords)
//! - X10 default mouse (`CSI M Cb Cx Cy`) and SGR/SGR-pixel mouse (`CSI < Cb ; x ; y M/m`)
//! - Control-string framing (OSC `BEL`/`ST`, DCS/APC/PM/SOS `ST`)
//! - Host terminal replies (OSC 10/11/4 theme, XTWINOPS `CSI 6;h;w t`, DEC/Ghostty `CSI ?997;n`)
//! - Kitty `CSI u` shape detection for coalesced `ESC ESC` disambiguation

use crossterm::event::{KeyCode, KeyModifiers, MouseButton, MouseEvent, MouseEventKind};

use crate::host_term::theme::{
    parse_default_color_response, parse_palette_color_response, HostAppearance,
};
use crate::input::{parse_terminal_key_sequence, TerminalKey};

use super::RawInputEvent;

pub(super) const ESC: u8 = 0x1b;
pub(super) const BRACKETED_PASTE_START: &[u8] = b"\x1b[200~";
pub(super) const BRACKETED_PASTE_END: &[u8] = b"\x1b[201~";
pub(super) const MAX_DISCARDED_CONTROL_TAIL_BYTES: usize = 128;
const MAX_ORPHANED_SGR_MOUSE_TAIL_BYTES: usize = 32;

const COLOR_SCHEME_DARK_REPORT: &[u8] = HostAppearance::Dark.color_scheme_report();
const COLOR_SCHEME_LIGHT_REPORT: &[u8] = HostAppearance::Light.color_scheme_report();

/// Control-string framing family for timed-out host replies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ControlStringFamily {
    /// OSC (`ESC ]`), terminated by either ST (`ESC \`) or BEL (`0x07`).
    Osc,
    /// DCS (`ESC P`), APC (`ESC _`), PM (`ESC ^`), SOS (`ESC X`), terminated only by ST.
    StTerminated,
    /// Host CSI reply (`CSI 6;...t` or `CSI ?997;...n`), terminated by an ECMA-48 CSI final byte.
    HostReplyCsi,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ControlString {
    Complete {
        len: usize,
        family: ControlStringFamily,
    },
    Incomplete {
        family: ControlStringFamily,
    },
}

/// Classification of buffered bytes arriving after an SGR mouse prefix timed out.
pub(super) enum SgrMouseContinuation {
    Incomplete,
    Complete(usize),
    Invalid,
}

/// One SGR mouse report (`CSI < Cb ; x ; y M/m`) with raw 1-based coordinates:
/// cells normally (mode 1006), or pixels when the host reports SGR pixels (mode 1016).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SgrMouseReport {
    kind: MouseEventKind,
    modifiers: KeyModifiers,
    pub(crate) x: u32,
    pub(crate) y: u32,
}

impl SgrMouseReport {
    /// Converts this report into a crossterm `MouseEvent` at a 0-based cell.
    pub(crate) fn at_cell(self, column: u16, row: u16) -> MouseEvent {
        MouseEvent {
            kind: self.kind,
            column,
            row,
            modifiers: self.modifiers,
        }
    }
}

// ---------------------------------------------------------------------------
// Public framed-event decoding & bracketed paste helpers
// ---------------------------------------------------------------------------

/// Decodes bytes that the byte framer already split into complete input.
///
/// Applies no timing policy of its own: if trailing bytes are a lone `ESC` or
/// Alt introducer released by the reader after timeout, decodes them as a key.
#[cfg(any(unix, test))]
pub(crate) fn parse_framed_input(data: &[u8]) -> Vec<RawInputEvent> {
    let mut events = Vec::new();
    let mut rest = data;
    while !rest.is_empty() {
        let Some((event, consumed)) = extract_one_event(rest) else {
            if let Some(event) = decode_released_escape_key(rest) {
                events.push(event);
            }
            break;
        };
        events.push(event);
        rest = &rest[consumed..];
    }
    events
}

/// Decodes chunks released by `RawInputByteFramer` into typed events.
#[cfg(any(windows, test))]
pub(super) fn decode_framed_chunks(chunks: Vec<Vec<u8>>) -> Vec<RawInputEvent> {
    chunks
        .into_iter()
        .filter_map(|chunk| decode_framed_chunk(&chunk))
        .collect()
}

/// Decodes one complete chunk released by the byte framer.
#[cfg(any(windows, test))]
fn decode_framed_chunk(chunk: &[u8]) -> Option<RawInputEvent> {
    if let Some(event) = decode_released_escape_key(chunk) {
        return Some(event);
    }
    extract_one_event(chunk).map(|(event, _consumed)| {
        tracing::debug!(raw_bytes = ?chunk, event = ?event, "raw input event parsed");
        event
    })
}

/// Decodes a lone `ESC` or legacy Alt introducer (`ESC [`, `ESC O`, `ESC ESC`)
/// that the byte framer explicitly released as a standalone key after timeout.
fn decode_released_escape_key(chunk: &[u8]) -> Option<RawInputEvent> {
    if chunk == [ESC] {
        return Some(RawInputEvent::Key(
            TerminalKey::new(KeyCode::Esc, KeyModifiers::empty()).with_vt_bytes(chunk.to_vec()),
        ));
    }
    if is_alt_key_introducer(chunk) {
        let text = std::str::from_utf8(chunk).ok()?;
        return parse_terminal_key_sequence(text)
            .map(|key| RawInputEvent::Key(key.with_vt_bytes(chunk.to_vec())));
    }
    None
}

/// Returns the UTF-8 payload when `data` is exactly one complete bracketed paste.
pub(crate) fn complete_text_bracketed_paste(data: &[u8]) -> Option<&str> {
    if !data.starts_with(BRACKETED_PASTE_START) {
        return None;
    }
    let end = find_subsequence(data, BRACKETED_PASTE_END)?;
    if end + BRACKETED_PASTE_END.len() != data.len() {
        return None;
    }
    std::str::from_utf8(&data[BRACKETED_PASTE_START.len()..end]).ok()
}

/// Distinguishes recoverable oversized interactive pastes from generic oversized input.
pub(crate) fn is_complete_text_bracketed_paste(data: &[u8]) -> bool {
    complete_text_bracketed_paste(data).is_some()
}

/// Returns true when `buffer` holds the start of a bracketed paste without its terminator.
pub(super) fn has_pending_bracketed_paste(buffer: &[u8]) -> bool {
    buffer.starts_with(BRACKETED_PASTE_START)
        && find_subsequence(buffer, BRACKETED_PASTE_END).is_none()
}

// ---------------------------------------------------------------------------
// Core stateless event extraction
// ---------------------------------------------------------------------------

/// Extracts the first complete event from the front of `buffer`, returning `(event, bytes_consumed)`.
///
/// Returns `None` when `buffer` begins with an incomplete sequence (including lone `ESC`,
/// unfinished CSI/OSC/SS3, partial UTF-8, or unclosed bracketed paste).
pub(super) fn extract_one_event(buffer: &[u8]) -> Option<(RawInputEvent, usize)> {
    if buffer.is_empty() {
        return None;
    }

    if buffer.starts_with(BRACKETED_PASTE_START) {
        let end = find_subsequence(buffer, BRACKETED_PASTE_END)?;
        let content = std::str::from_utf8(&buffer[BRACKETED_PASTE_START.len()..end]).ok()?;
        return Some((
            RawInputEvent::Paste(content.to_owned()),
            end + BRACKETED_PASTE_END.len(),
        ));
    }

    if buffer[0] == ESC {
        return extract_escape_event(buffer);
    }

    let consumed = first_complete_utf8_char_len(buffer)?;
    let text = std::str::from_utf8(&buffer[..consumed]).ok()?;
    let key = parse_terminal_key_sequence(text)?
        .with_text_commit()
        .with_vt_bytes(buffer[..consumed].to_vec());
    Some((RawInputEvent::Key(key), consumed))
}

fn extract_escape_event(buffer: &[u8]) -> Option<(RawInputEvent, usize)> {
    let seq_len = complete_escape_sequence_len(buffer)?;
    let raw = &buffer[..seq_len];

    // Legacy X10 mouse bytes may exceed 0x7F and are not valid UTF-8, so decode before str conversion.
    if raw.starts_with(b"\x1b[M") {
        let event = parse_default_mouse(raw)
            .map(RawInputEvent::Mouse)
            .unwrap_or(RawInputEvent::Unsupported);
        return Some((event, seq_len));
    }

    let seq = std::str::from_utf8(raw).ok()?;

    if let Some((kind, color)) = parse_default_color_response(seq) {
        return Some((RawInputEvent::HostDefaultColor { kind, color }, seq_len));
    }
    if let Some((index, color)) = parse_palette_color_response(seq) {
        return Some((
            RawInputEvent::HostPaletteColors {
                colors: vec![(index, color)],
            },
            seq_len,
        ));
    }

    match seq {
        "\x1b[I" => return Some((RawInputEvent::OuterFocusGained, seq_len)),
        "\x1b[O" => return Some((RawInputEvent::OuterFocusLost, seq_len)),
        _ => {}
    }

    if let Some(appearance) = parse_host_color_scheme_report(raw) {
        return Some((RawInputEvent::HostColorSchemeChanged(appearance), seq_len));
    }
    if let Some((width_px, height_px)) = parse_host_cell_size_report(raw) {
        return Some((
            RawInputEvent::HostCellSizeReport {
                width_px,
                height_px,
            },
            seq_len,
        ));
    }
    if let Some(mouse) = parse_sgr_mouse(raw) {
        return Some((RawInputEvent::Mouse(mouse), seq_len));
    }
    if let Some(key) = parse_terminal_key_sequence(seq) {
        return Some((RawInputEvent::Key(key.with_vt_bytes(raw.to_vec())), seq_len));
    }

    tracing::debug!(sequence = ?seq, "dropping unsupported escape sequence");
    Some((RawInputEvent::Unsupported, seq_len))
}

// ---------------------------------------------------------------------------
// Escape sequence & control string framing
// ---------------------------------------------------------------------------

/// Computes the byte length of a complete escape sequence at the start of `buffer`.
fn complete_escape_sequence_len(buffer: &[u8]) -> Option<usize> {
    if buffer.len() == 1 {
        return None;
    }

    // A lone Escape immediately followed by a complete mouse report splits into two events.
    if buffer.starts_with(b"\x1b\x1b[<") {
        if let Some(mouse_len) = find_csi_final_byte(&buffer[1..], |b| matches!(b, b'M' | b'm')) {
            if parse_sgr_mouse(&buffer[1..1 + mouse_len]).is_some() {
                return Some(1);
            }
        }
    }
    if buffer.len() >= 7
        && buffer.starts_with(b"\x1b\x1b[M")
        && parse_default_mouse(&buffer[1..7]).is_some()
    {
        return Some(1);
    }

    if buffer.starts_with(b"\x1b\x1b") {
        return complete_escape_sequence_len(&buffer[1..]).map(|len| len + 1);
    }

    if buffer.starts_with(b"\x1b[") {
        if buffer.starts_with(b"\x1b[<") {
            return find_csi_final_byte(buffer, |b| matches!(b, b'M' | b'm'));
        }
        if buffer.starts_with(b"\x1b[M") {
            return (buffer.len() >= 6).then_some(6);
        }
        return find_csi_final_byte(buffer, is_csi_final_byte);
    }

    if let Some(control) = control_string(buffer) {
        return match control {
            ControlString::Complete { len, .. } => Some(len),
            ControlString::Incomplete { .. } => None,
        };
    }

    if buffer.starts_with(b"\x1bO") {
        return (buffer.len() >= 3).then_some(3);
    }

    let escaped_char_width = utf8_char_width(buffer[1])?;
    if buffer.len() < 1 + escaped_char_width {
        return None;
    }
    std::str::from_utf8(&buffer[1..1 + escaped_char_width]).ok()?;
    Some(1 + escaped_char_width)
}

/// Whether `bytes` starts with a complete Kitty key report (`CSI <digit>[0-9;:]* u`).
///
/// Excludes `CSI u` (cursor restore) and private replies such as `CSI ? 7 u`.
pub(super) fn starts_with_kitty_key_report(bytes: &[u8]) -> bool {
    let Some(rest) = bytes.strip_prefix(b"\x1b[") else {
        return false;
    };
    let params = rest
        .iter()
        .take_while(|byte| byte.is_ascii_digit() || matches!(byte, b';' | b':'))
        .count();
    rest.first().is_some_and(u8::is_ascii_digit) && rest.get(params) == Some(&b'u')
}

/// `ESC` plus a byte that can also introduce a longer sequence: Alt+[, Alt+O, and Alt+Esc.
pub(super) fn is_alt_key_introducer(buffer: &[u8]) -> bool {
    matches!(buffer, [ESC, b'[' | b'O' | ESC])
}

/// Pending bytes that could still represent a standalone key or host text binding.
#[cfg(any(unix, test))]
pub(super) fn is_escape_key_prefix(buffer: &[u8]) -> bool {
    matches!(
        buffer,
        [ESC] | [ESC, b'[' | b'O' | b'P' | b']' | b'X' | b'^' | b'_' | ESC]
    )
}

/// Whether bytes after a held `ESC` or `ESC [` still read as one escape sequence
/// (mouse report, host reply, or bracketed paste) rather than a subsequent key.
#[cfg(unix)]
pub(super) fn continues_escape_sequence(buffer: &[u8]) -> bool {
    match buffer {
        [ESC] | [ESC, b'['] => true,
        // OSC, DCS and APC host replies can also split right after their ESC.
        [ESC, b']' | b'P' | b'_', ..] => true,
        [ESC, b'[', next, ..] => *next == b'M' || matches!(*next, 0x20..=0x3f),
        _ => false,
    }
}

#[cfg(unix)]
pub(super) fn could_continue_as_mouse_report(buffer: &[u8]) -> bool {
    [b"\x1b[<".as_slice(), b"\x1b[M"]
        .iter()
        .any(|prefix| buffer.starts_with(prefix) || prefix.starts_with(buffer))
}

pub(super) fn control_string(buffer: &[u8]) -> Option<ControlString> {
    let family = match buffer.get(..2)? {
        b"\x1b]" => ControlStringFamily::Osc,
        b"\x1bP" | b"\x1b_" | b"\x1b^" | b"\x1bX" => ControlStringFamily::StTerminated,
        _ => return None,
    };

    Some(match control_string_terminator(buffer, family) {
        Some(len) => ControlString::Complete { len, family },
        None => ControlString::Incomplete { family },
    })
}

pub(super) fn control_string_terminator(
    buffer: &[u8],
    family: ControlStringFamily,
) -> Option<usize> {
    match family {
        ControlStringFamily::Osc => osc_string_terminator(buffer),
        ControlStringFamily::StTerminated => st_string_terminator(buffer),
        ControlStringFamily::HostReplyCsi => None,
    }
}

pub(super) fn osc_string_terminator(buffer: &[u8]) -> Option<usize> {
    let st = st_string_terminator(buffer);
    let bel = buffer
        .iter()
        .position(|byte| *byte == 0x07)
        .map(|idx| idx + 1);
    match (st, bel) {
        (Some(st), Some(bel)) => Some(st.min(bel)),
        (st, bel) => st.or(bel),
    }
}

fn st_string_terminator(buffer: &[u8]) -> Option<usize> {
    find_subsequence(buffer, b"\x1b\\").map(|idx| idx + 2)
}

/// ECMA-48 CSI final bytes occupy `0x40..=0x7E` (`@` through `~`).
const fn is_csi_final_byte(byte: u8) -> bool {
    matches!(byte, 0x40..=0x7e)
}

fn find_csi_final_byte(buffer: &[u8], is_final: impl Fn(u8) -> bool) -> Option<usize> {
    buffer
        .iter()
        .enumerate()
        .skip(2)
        .find_map(|(idx, &byte)| is_final(byte).then_some(idx + 1))
}

pub(super) fn find_subsequence(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

// ---------------------------------------------------------------------------
// UTF-8 boundary helpers
// ---------------------------------------------------------------------------

fn first_complete_utf8_char_len(buffer: &[u8]) -> Option<usize> {
    let width = utf8_char_width(*buffer.first()?)?;
    if buffer.len() < width {
        return None;
    }
    std::str::from_utf8(&buffer[..width]).ok()?;
    Some(width)
}

pub(super) fn starts_with_incomplete_utf8_char(buffer: &[u8]) -> bool {
    match std::str::from_utf8(buffer) {
        Ok(_) => false,
        Err(err) => err.valid_up_to() == 0 && err.error_len().is_none(),
    }
}

const fn utf8_char_width(first: u8) -> Option<usize> {
    if first < 0x80 {
        Some(1)
    } else if first & 0b1110_0000 == 0b1100_0000 {
        Some(2)
    } else if first & 0b1111_0000 == 0b1110_0000 {
        Some(3)
    } else if first & 0b1111_1000 == 0b1111_0000 {
        Some(4)
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// Host terminal reply decoders & tail discard helpers
// ---------------------------------------------------------------------------

pub(super) fn parse_host_color_scheme_report(buffer: &[u8]) -> Option<HostAppearance> {
    match buffer {
        COLOR_SCHEME_DARK_REPORT => Some(HostAppearance::Dark),
        COLOR_SCHEME_LIGHT_REPORT => Some(HostAppearance::Light),
        _ => None,
    }
}

/// Parses an XTWINOPS cell size report (`CSI 6 ; height ; width t`) into `(width_px, height_px)`.
pub(super) fn parse_host_cell_size_report(buffer: &[u8]) -> Option<(u32, u32)> {
    let body = buffer.strip_prefix(b"\x1b[")?.strip_suffix(b"t")?;
    let text = std::str::from_utf8(body).ok()?;
    let mut params = text.split(';');
    if params.next()? != "6" {
        return None;
    }
    let height_px = params.next()?.parse::<u32>().ok()?;
    let width_px = params.next()?.parse::<u32>().ok()?;
    if params.next().is_some() || width_px == 0 || height_px == 0 {
        return None;
    }
    Some((width_px, height_px))
}

pub(super) fn starts_with_incomplete_default_color_response(buffer: &[u8]) -> bool {
    // Prefix check keeps this constant-cost for ordinary input.
    matches!(buffer.get(..5), Some(b"\x1b]10;" | b"\x1b]11;"))
        && matches!(
            control_string(buffer),
            Some(ControlString::Incomplete {
                family: ControlStringFamily::Osc
            })
        )
}

#[cfg(windows)]
pub(super) fn is_incomplete_host_default_color_prefix(buffer: &[u8]) -> bool {
    buffer.starts_with(b"\x1b]")
        && matches!(
            control_string(buffer),
            Some(ControlString::Incomplete {
                family: ControlStringFamily::Osc
            })
        )
        && [b"\x1b]10;".as_slice(), b"\x1b]11;".as_slice()]
            .iter()
            .any(|prefix| prefix.starts_with(buffer) || buffer.starts_with(prefix))
}

pub(super) fn starts_with_incomplete_host_color_scheme_report(buffer: &[u8]) -> bool {
    buffer.starts_with(b"\x1b[?")
        && (COLOR_SCHEME_DARK_REPORT.starts_with(buffer)
            || COLOR_SCHEME_LIGHT_REPORT.starts_with(buffer))
        && buffer.len() < COLOR_SCHEME_DARK_REPORT.len()
}

pub(super) fn starts_with_incomplete_host_cell_size_report(buffer: &[u8]) -> bool {
    let Some(body) = buffer.strip_prefix(b"\x1b[") else {
        return false;
    };
    if body.is_empty() || body.last() == Some(&b't') {
        return false;
    }

    let mut params = body.split(|byte| *byte == b';');
    if params.next() != Some(b"6".as_slice()) {
        return false;
    }
    let height = params.next();
    let width = params.next();
    params.next().is_none()
        && height.is_none_or(|value| value.iter().all(u8::is_ascii_digit))
        && width.is_none_or(|value| value.iter().all(u8::is_ascii_digit))
        && !(height.is_some_and(<[u8]>::is_empty) && width.is_some())
}

#[cfg(windows)]
pub(super) const fn plausible_host_color_tail_byte(byte: u8) -> bool {
    byte.is_ascii_hexdigit() || is_osc_color_punct_or_rgb_marker(byte)
}

const fn is_osc_color_punct_or_rgb_marker(byte: u8) -> bool {
    matches!(
        byte,
        b';' | b':'
            | b'/'
            | b'#'
            | b'?'
            | b'.'
            | b'_'
            | b'-'
            | b'+'
            | b'r'
            | b'g'
            | b'b'
            | b'R'
            | b'G'
            | b'B'
            | ESC
    )
}

pub(super) fn plausible_control_string_tail(family: ControlStringFamily, buffer: &[u8]) -> bool {
    match family {
        // Deliberately excludes hex letters a-f so plain typing like `a` exits generic OSC discard.
        ControlStringFamily::Osc => buffer
            .iter()
            .all(|&byte| byte.is_ascii_digit() || is_osc_color_punct_or_rgb_marker(byte)),
        ControlStringFamily::StTerminated => buffer.last() == Some(&ESC),
        ControlStringFamily::HostReplyCsi => false,
    }
}

/// Consumes parameter/intermediate bytes (`0x20..=0x3F`) of a timed-out host CSI reply.
///
/// Returns `true` when discard finishes (either at a CSI final byte, an unexpected non-CSI
/// byte left intact for normal parsing, or the byte cap).
pub(super) fn discard_host_reply_csi_tail(
    buffer: &mut Vec<u8>,
    discarded_tail_bytes: &mut usize,
) -> bool {
    let remaining = MAX_DISCARDED_CONTROL_TAIL_BYTES.saturating_sub(*discarded_tail_bytes);
    let inspected = buffer.len().min(remaining);

    for index in 0..inspected {
        match buffer[index] {
            0x20..=0x3f => {}
            0x40..=0x7e => {
                buffer.drain(..=index);
                return true;
            }
            _ => {
                buffer.drain(..index);
                return true;
            }
        }
    }

    buffer.drain(..inspected);
    *discarded_tail_bytes = discarded_tail_bytes.saturating_add(inspected);
    *discarded_tail_bytes >= MAX_DISCARDED_CONTROL_TAIL_BYTES
}

// ---------------------------------------------------------------------------
// Mouse protocol decoding & split-tail validation
// ---------------------------------------------------------------------------

/// Parses one complete SGR mouse report (`CSI < Cb ; x ; y M/m`) preserving 1-based `u32` coordinates.
pub(crate) fn parse_sgr_mouse_report(sequence: &[u8]) -> Option<SgrMouseReport> {
    let body = sequence.strip_prefix(b"\x1b[<")?;
    let (&final_byte, payload) = body.split_last()?;
    if final_byte != b'M' && final_byte != b'm' {
        return None;
    }
    let mut parts = payload.split(|byte| *byte == b';');
    let cb = u8::try_from(parse_report_number(parts.next()?)?).ok()?;
    let x = parse_report_number(parts.next()?)?;
    let y = parse_report_number(parts.next()?)?;
    if parts.next().is_some() {
        return None;
    }
    let (kind, modifiers) = parse_mouse_cb(cb)?;
    let kind = match (final_byte, kind) {
        (b'm', MouseEventKind::Down(button)) => MouseEventKind::Up(button),
        (_, kind) => kind,
    };
    Some(SgrMouseReport {
        kind,
        modifiers,
        x,
        y,
    })
}

fn parse_sgr_mouse(sequence: &[u8]) -> Option<MouseEvent> {
    let report = parse_sgr_mouse_report(sequence)?;
    let column = u16::try_from(report.x.checked_sub(1)?).ok()?;
    let row = u16::try_from(report.y.checked_sub(1)?).ok()?;
    Some(report.at_cell(column, row))
}

fn parse_default_mouse(sequence: &[u8]) -> Option<MouseEvent> {
    let &[ESC, b'[', b'M', encoded_cb, encoded_column, encoded_row] = sequence else {
        return None;
    };
    let cb = encoded_cb.checked_sub(32)?;
    let column = u16::from(encoded_column).checked_sub(33)?;
    let row = u16::from(encoded_row).checked_sub(33)?;
    let (kind, modifiers) = parse_mouse_cb(cb)?;
    Some(MouseEvent {
        kind,
        column,
        row,
        modifiers,
    })
}

fn parse_report_number(value: &[u8]) -> Option<u32> {
    (!value.is_empty() && value.iter().all(u8::is_ascii_digit))
        .then(|| std::str::from_utf8(value).ok()?.parse().ok())
        .flatten()
}

fn parse_mouse_cb(cb: u8) -> Option<(MouseEventKind, KeyModifiers)> {
    let button_number = (cb & 0b0000_0011) | ((cb & 0b1100_0000) >> 4);
    let dragging = cb & 0b0010_0000 == 0b0010_0000;

    let kind = match (button_number, dragging) {
        (0, false) => MouseEventKind::Down(MouseButton::Left),
        (1, false) => MouseEventKind::Down(MouseButton::Middle),
        (2, false) => MouseEventKind::Down(MouseButton::Right),
        (0, true) => MouseEventKind::Drag(MouseButton::Left),
        (1, true) => MouseEventKind::Drag(MouseButton::Middle),
        (2, true) => MouseEventKind::Drag(MouseButton::Right),
        (3, false) => MouseEventKind::Up(MouseButton::Left),
        // Crossterm cannot represent extended-button drags; preserve position as motion
        // so a stuck host button never suppresses hover.
        (3, true) | (4, true) | (5, true) | (8, true) | (9, true) => MouseEventKind::Moved,
        (4, false) => MouseEventKind::ScrollUp,
        (5, false) => MouseEventKind::ScrollDown,
        (6, false) => MouseEventKind::ScrollLeft,
        (7, false) => MouseEventKind::ScrollRight,
        _ => return None,
    };

    let mut modifiers = KeyModifiers::empty();
    if cb & 0b0000_0100 != 0 {
        modifiers |= KeyModifiers::SHIFT;
    }
    if cb & 0b0000_1000 != 0 {
        modifiers |= KeyModifiers::ALT;
    }
    if cb & 0b0001_0000 != 0 {
        modifiers |= KeyModifiers::CONTROL;
    }

    Some((kind, modifiers))
}

pub(super) fn starts_with_incomplete_sgr_mouse_sequence(buffer: &[u8]) -> bool {
    buffer.starts_with(b"\x1b[<")
        && buffer[3..]
            .iter()
            .all(|byte| byte.is_ascii_digit() || *byte == b';')
}

#[cfg(any(windows, test))]
pub(super) fn starts_with_incomplete_default_mouse_sequence(buffer: &[u8]) -> bool {
    buffer.starts_with(b"\x1b[M") && buffer.len() < 6
}

pub(super) fn starts_with_incomplete_orphaned_sgr_mouse_tail(buffer: &[u8]) -> bool {
    if buffer.len() > MAX_ORPHANED_SGR_MOUSE_TAIL_BYTES {
        return false;
    }
    (buffer.len() < 3 && b"[<".starts_with(buffer))
        || (buffer.starts_with(b"[<")
            && buffer[2..]
                .iter()
                .all(|byte| byte.is_ascii_digit() || *byte == b';'))
}

pub(super) fn discard_complete_orphaned_sgr_mouse_tail(buffer: &mut Vec<u8>) -> bool {
    let Some(terminator_len) = buffer
        .iter()
        .position(|byte| matches!(*byte, b'M' | b'm'))
        .map(|idx| idx + 1)
    else {
        return false;
    };
    if terminator_len > MAX_ORPHANED_SGR_MOUSE_TAIL_BYTES {
        return false;
    }
    let mut sequence = Vec::with_capacity(terminator_len + 1);
    sequence.push(ESC);
    sequence.extend_from_slice(&buffer[..terminator_len]);
    if parse_sgr_mouse(&sequence).is_none() {
        return false;
    }
    buffer.drain(..terminator_len);
    true
}

pub(super) fn classify_sgr_mouse_continuation(prefix: &[u8], tail: &[u8]) -> SgrMouseContinuation {
    let remaining = MAX_DISCARDED_CONTROL_TAIL_BYTES.saturating_sub(prefix.len());
    let tail = &tail[..tail.len().min(remaining)];
    let final_index = tail
        .iter()
        .position(|byte| !byte.is_ascii_digit() && *byte != b';');
    let payload_len = final_index.unwrap_or(tail.len());
    let mut report = Vec::with_capacity(prefix.len() + payload_len + 1);
    report.extend_from_slice(prefix);
    report.extend_from_slice(&tail[..payload_len]);
    if !plausible_sgr_mouse_prefix(&report) {
        return SgrMouseContinuation::Invalid;
    }
    if let Some(index) = final_index {
        report.push(tail[index]);
        return if parse_sgr_mouse(&report).is_some() {
            SgrMouseContinuation::Complete(index + 1)
        } else {
            SgrMouseContinuation::Invalid
        };
    }
    if report.len() >= MAX_DISCARDED_CONTROL_TAIL_BYTES {
        SgrMouseContinuation::Invalid
    } else {
        SgrMouseContinuation::Incomplete
    }
}

/// Validates that a partial SGR mouse prefix can still complete into a valid cell mouse report.
pub(super) fn plausible_sgr_mouse_prefix(report: &[u8]) -> bool {
    let Some(body) = report.strip_prefix(b"\x1b[<") else {
        return false;
    };
    let mut fields = body.split(|byte| *byte == b';').enumerate().peekable();
    while let Some((field, digits)) = fields.next() {
        if field > 2 {
            return false;
        }
        if digits.is_empty() {
            return fields.peek().is_none();
        }
        if !digits.iter().all(u8::is_ascii_digit) {
            return false;
        }
        let Some(value) = std::str::from_utf8(digits)
            .ok()
            .and_then(|digits| digits.parse::<u16>().ok())
        else {
            return false;
        };
        if field == 0 && value > u16::from(u8::MAX) {
            return false;
        }
        if fields.peek().is_some()
            && ((field == 0 && parse_mouse_cb(value as u8).is_none()) || (field == 1 && value == 0))
        {
            return false;
        }
    }
    true
}
