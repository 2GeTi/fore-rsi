//! Raw terminal byte-stream framing and protocol decoding.
//!
//! Splits terminal input ingestion into three orthogonal layers:
//! - [`protocol`]: stateless byte scanners and decoders for bracketed paste, UTF-8,
//!   X10/SGR mouse reports, Kitty/legacy keys, control strings, and host terminal replies.
//! - [`host_replies`]: single-owner tracker for pending host-terminal queries (OSC 10/11/4
//!   colors, XTWINOPS cell size, DEC/Ghostty color scheme) and their bounded hold windows.
//! - [`framer`]: stateful byte framer (`RawInputByteFramer`) and typed Windows/test wrapper
//!   (`RawInputFramer`) using a single [`framer::RecoveryState`] enum so mutually exclusive
//!   timeout/discard modes cannot overlap.
//!
//! Data flow:
//! ```text
//! raw stdin bytes --> RawInputByteFramer::push / flush_timeout
//!                 --> complete raw byte frames
//!                 --> protocol::parse_framed_input / decode_framed_chunk
//!                 --> RawInputEvent
//! ```

mod framer;
mod host_replies;
mod protocol;
#[cfg(test)]
mod tests;

use crossterm::event::MouseEvent;

use crate::host_term::theme::{DefaultColorKind, HostAppearance, RgbColor};
use crate::input::{TerminalKey, TextCommit};

#[cfg(any(windows, test))]
pub(crate) use framer::RawInputFramer;
#[cfg(test)]
pub(crate) use framer::{parse_raw_input_bytes_sync, INCOMPLETE_SEQUENCE_FLUSH_TIMEOUT_MS};
#[cfg(any(unix, test))]
pub(crate) use framer::{RawInputByteFramer, RAW_INPUT_IDLE_FLUSH_TIMEOUT_MS};
#[cfg(all(test, unix))]
pub(crate) use framer::{
    MOUSE_ACTIVE_CSI_INTRODUCER_FLUSH_TIMEOUT_MS, MOUSE_ACTIVE_ESCAPE_SEQUENCE_FLUSH_TIMEOUT_MS,
};

pub(crate) use protocol::{complete_text_bracketed_paste, is_complete_text_bracketed_paste};
#[cfg(any(unix, test))]
pub(crate) use protocol::{parse_framed_input, parse_sgr_mouse_report};

/// Canonical event decoded from raw host terminal input or wire input messages.
#[derive(Debug)]
pub enum RawInputEvent {
    Key(TerminalKey),
    Text(TextCommit),
    Paste(String),
    Mouse(MouseEvent),
    OuterFocusGained,
    OuterFocusLost,
    HostDefaultColor {
        kind: DefaultColorKind,
        color: RgbColor,
    },
    HostPaletteColors {
        colors: Vec<(u8, RgbColor)>,
    },
    HostColorSchemeChanged(HostAppearance),
    // The dimensions are only read by the Unix client.
    #[cfg_attr(not(any(unix, test)), allow(dead_code))]
    HostCellSizeReport {
        width_px: u32,
        height_px: u32,
    },
    Unsupported,
}
