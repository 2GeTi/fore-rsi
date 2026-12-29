//! Stateful raw byte-stream framer and typed Windows/test event wrapper.
//!
//! `RawInputByteFramer` buffers incoming terminal bytes, reassembles split escape
//! sequences and UTF-8 characters, applies platform-aware Escape/mouse/host-reply
//! disambiguation timeouts, and discards orphaned sequence tails safely.
//!
//! All post-timeout recovery modes live inside the single [`RecoveryState`] enum so
//! mutually exclusive states (mouse-tail disambiguation, orphaned SGR tail watch,
//! timed-out SGR continuation absorption, control-string tail discard, and Windows
//! host-color tail recovery) cannot overlap or leak stale counters.

#[cfg(windows)]
use std::time::{Duration, Instant};

use crate::input::parse_terminal_key_sequence;

use super::host_replies::HostReplyTracker;
#[cfg(windows)]
use super::host_replies::HOST_COLOR_TAIL_RECOVERY_GRACE;
#[cfg(any(unix, test))]
use super::protocol::is_escape_key_prefix;
use super::protocol::{
    classify_sgr_mouse_continuation, control_string, control_string_terminator,
    discard_complete_orphaned_sgr_mouse_tail, discard_host_reply_csi_tail, extract_one_event,
    has_pending_bracketed_paste, is_alt_key_introducer, plausible_control_string_tail,
    plausible_sgr_mouse_prefix, starts_with_incomplete_default_color_response,
    starts_with_incomplete_host_cell_size_report, starts_with_incomplete_host_color_scheme_report,
    starts_with_incomplete_orphaned_sgr_mouse_tail, starts_with_incomplete_sgr_mouse_sequence,
    starts_with_incomplete_utf8_char, starts_with_kitty_key_report, ControlString,
    ControlStringFamily, SgrMouseContinuation, ESC, MAX_DISCARDED_CONTROL_TAIL_BYTES,
};
#[cfg(unix)]
use super::protocol::{continues_escape_sequence, could_continue_as_mouse_report};
#[cfg(any(windows, test))]
use super::protocol::{decode_framed_chunks, starts_with_incomplete_default_mouse_sequence};
#[cfg(windows)]
use super::protocol::{
    is_incomplete_host_default_color_prefix, osc_string_terminator, plausible_host_color_tail_byte,
};
#[cfg(any(windows, test))]
use super::RawInputEvent;

#[cfg(any(unix, test))]
pub(crate) const RAW_INPUT_IDLE_FLUSH_TIMEOUT_MS: i32 = 10;
#[cfg(any(unix, test))]
pub(crate) const MOUSE_ACTIVE_ESCAPE_SEQUENCE_FLUSH_TIMEOUT_MS: i32 = 150;
/// Local non-SSH Unix PTYs deliver mouse sequences without network packet splits,
/// so a short disambiguation window keeps lone Escape responsive while still
/// bridging local PTY write boundaries.
#[cfg(any(unix, test))]
const LOCAL_MOUSE_ACTIVE_ESCAPE_SEQUENCE_FLUSH_TIMEOUT_MS: i32 = 25;
/// Covers the 33 ms split in #4630 without gluing legacy Alt+[ to the next key.
#[cfg(any(unix, test))]
pub(crate) const MOUSE_ACTIVE_CSI_INTRODUCER_FLUSH_TIMEOUT_MS: i32 = 50;
/// Covers the 350 ms mouse tail delay in #3480. Other input ends it early (#4751).
#[cfg(unix)]
const DISAMBIGUATED_MOUSE_TAIL_FLUSH_TIMEOUT_MS: i32 = 500;
/// Bytes already inside a sequence cannot be a key, so wait long enough for a
/// split read over a slow link before giving up on them.
#[cfg(any(unix, test))]
pub(crate) const INCOMPLETE_SEQUENCE_FLUSH_TIMEOUT_MS: i32 = 500;

/// Synchronously parses a slice of raw terminal input bytes (test utility).
#[cfg(test)]
pub(crate) fn parse_raw_input_bytes_sync(data: &[u8]) -> Vec<RawInputEvent> {
    let mut framer = RawInputFramer::default();
    let mut events = framer.push(data);
    events.extend(framer.flush_timeout());
    events
}

// ---------------------------------------------------------------------------
// RecoveryState: mutually exclusive timeout & tail-absorption modes
// ---------------------------------------------------------------------------

/// Exclusive post-timeout / disambiguation recovery state for `RawInputByteFramer`.
///
/// State transitions:
/// ```text
/// Normal --[Unix confirmed disambiguation timeout on ESC / ESC[]--> AwaitingMouseTail
///        --[lone ESC flushed]-------------------------------------> OrphanedSgrMouseAfterEsc
///        --[incomplete SGR mouse timeout]-------------------------> TimedOutSgrMouse
///        --[incomplete OSC/ST/CSI-reply timeout]------------------> DiscardControlTail
///        --[Windows expired default-color OSC prefix]-------------> WindowsHostColorTail
/// [valid tail consumed | invalid continuation | cap/deadline] ----> Normal
/// ```
#[derive(Debug, Default)]
enum RecoveryState {
    #[default]
    Normal,
    /// Unix confirmed escape disambiguation held an ambiguous `ESC` or `ESC[`
    /// prefix once past keyboard timing to catch a delayed mouse tail (#3480, #4751).
    #[cfg(unix)]
    AwaitingMouseTail { prefix_len: usize },
    /// A lone `ESC` was just flushed on timeout; watch for an orphaned `[<...M/m` tail.
    OrphanedSgrMouseAfterEsc,
    /// A partial SGR mouse prefix (`CSI < ...`) timed out; keep the discarded prefix
    /// separate from continuation bytes awaiting validation (#3911).
    TimedOutSgrMouse { prefix: Vec<u8> },
    /// Discarding the tail of a timed-out control string or host CSI reply up to its
    /// terminator or the discarded-byte cap.
    DiscardControlTail {
        family: ControlStringFamily,
        discarded_bytes: usize,
    },
    /// Windows-only bounded grace window after a default-color OSC query expired mid-reply.
    #[cfg(windows)]
    WindowsHostColorTail {
        deadline: Instant,
        split_st: bool,
        discarded_bytes: usize,
    },
}

enum RecoveryStep {
    /// Active recovery state consumed bytes or exited to `Normal`; loop again.
    Continue,
    /// Waiting for additional bytes to decide whether the buffered tail completes.
    NeedMoreBytes,
    /// In `Normal` state; ready to extract complete events from `buffer`.
    ReadyToExtract,
}

// ---------------------------------------------------------------------------
// RawInputFramer (Windows input pump & synchronous test wrapper)
// ---------------------------------------------------------------------------

/// Byte framer paired with typed event decoding, used by the Windows console input pump.
#[cfg(any(windows, test))]
#[derive(Default)]
pub(crate) struct RawInputFramer {
    byte_framer: RawInputByteFramer,
}

#[cfg(any(windows, test))]
impl RawInputFramer {
    pub(crate) fn for_host_input() -> Self {
        Self {
            byte_framer: RawInputByteFramer::for_host_input(),
        }
    }

    #[cfg(windows)]
    pub(crate) fn host_default_color_query_sent(&mut self, escape_grace: Duration) {
        self.byte_framer
            .host_replies
            .on_windows_default_color_query_sent(escape_grace);
    }

    pub(crate) fn push(&mut self, data: &[u8]) -> Vec<RawInputEvent> {
        decode_framed_chunks(self.byte_framer.push(data))
    }

    #[cfg(windows)]
    pub(crate) fn holds_host_default_color_escape(&self) -> bool {
        self.byte_framer.buffer.as_slice() == [ESC]
            && self
                .byte_framer
                .host_replies
                .windows_holds_default_color_escape()
    }

    #[cfg(all(test, not(windows)))]
    pub(crate) fn holds_host_default_color_escape(&self) -> bool {
        false
    }

    pub(crate) fn has_pending_bracketed_paste(&self) -> bool {
        self.byte_framer.has_pending_bracketed_paste()
    }

    pub(crate) fn has_pending_default_mouse_sequence(&self) -> bool {
        starts_with_incomplete_default_mouse_sequence(&self.byte_framer.buffer)
    }

    pub(crate) fn flush_timeout(&mut self) -> Vec<RawInputEvent> {
        decode_framed_chunks(self.byte_framer.flush_timeout())
    }

    pub(crate) fn flush_keyboard_escape(&mut self) -> Vec<RawInputEvent> {
        if self.byte_framer.buffer.as_slice() == [ESC] {
            self.byte_framer.recovery = RecoveryState::OrphanedSgrMouseAfterEsc;
            decode_framed_chunks(vec![std::mem::take(&mut self.byte_framer.buffer)])
        } else {
            self.flush_timeout()
        }
    }

    /// Semantic input ends mouse recovery, unlike another idle interval.
    pub(crate) fn flush_interrupted(&mut self) -> Vec<RawInputEvent> {
        #[cfg(windows)]
        if self.byte_framer.buffer.as_slice() == [ESC] {
            self.byte_framer
                .host_replies
                .interrupt_windows_lone_escape();
        }
        let mut chunks = self.byte_framer.flush_timeout();
        if matches!(
            self.byte_framer.recovery,
            RecoveryState::TimedOutSgrMouse { .. }
        ) {
            self.byte_framer.recovery = RecoveryState::Normal;
        }
        chunks.extend(self.byte_framer.drain_available_chunks());
        decode_framed_chunks(chunks)
    }

    #[cfg(all(test, windows))]
    pub(super) fn expire_windows_host_color_tail_deadline(&mut self) {
        if let RecoveryState::WindowsHostColorTail { deadline, .. } = &mut self.byte_framer.recovery
        {
            *deadline = Instant::now();
        }
    }
}

// ---------------------------------------------------------------------------
// RawInputByteFramer
// ---------------------------------------------------------------------------

/// Persistent byte-stream framer for host terminal stdin reads.
#[derive(Default)]
pub(crate) struct RawInputByteFramer {
    buffer: Vec<u8>,
    recovery: RecoveryState,
    host_replies: HostReplyTracker,
    split_coalesced_escape: bool,
    #[cfg(unix)]
    host_escape_disambiguation_active: bool,
    #[cfg(any(unix, test))]
    local_pty: bool,
}

impl RawInputByteFramer {
    pub(crate) fn for_host_input() -> Self {
        Self::with_host_input_policy(
            crate::platform::capabilities().preserve_legacy_doubled_escape_input,
        )
    }

    pub(crate) fn with_host_input_policy(preserve_legacy_doubled_escape_input: bool) -> Self {
        Self {
            split_coalesced_escape: !preserve_legacy_doubled_escape_input,
            ..Self::default()
        }
    }

    /// Appends newly read bytes and drains every complete framed chunk.
    pub(crate) fn push(&mut self, data: &[u8]) -> Vec<Vec<u8>> {
        if data.is_empty() {
            return self.push_buffered();
        }
        // Bytes arriving after the idle limit are never part of an abandoned OSC 10/11 reply.
        self.drop_abandoned_host_color_reply();
        self.buffer.extend_from_slice(data);
        let chunks = self.push_buffered();
        self.host_replies.record_partial_color_reply(
            starts_with_incomplete_default_color_response(&self.buffer),
        );
        chunks
    }

    /// Hold a lone trailing `ESC` for one idle flush so an OSC 10/11/4 reply split
    /// at its introducer stitches back together instead of leaking (#549).
    #[cfg(any(unix, test))]
    pub(crate) fn host_color_query_sent(&mut self) {
        self.host_replies.on_color_query_sent();
    }

    /// Same hold window as `host_color_query_sent`, for the XTWINOPS cell-size reply.
    #[cfg(any(unix, test))]
    pub(crate) fn host_cell_size_query_sent(&mut self) {
        self.host_replies.on_cell_size_query_sent();
    }

    #[cfg(any(unix, test))]
    pub(crate) fn enable_host_color_scheme_change_tracking(&mut self) {
        self.host_replies.enable_color_scheme_change_tracking();
    }

    /// Arms the bounded host-reply window when focus gain will emit an appearance query.
    #[cfg(any(not(windows), test))]
    pub(crate) fn enable_host_appearance_query_on_focus(&mut self) {
        self.host_replies.enable_appearance_query_on_focus();
    }

    #[cfg(any(unix, test))]
    pub(crate) fn has_pending_input(&self) -> bool {
        !self.buffer.is_empty()
    }

    #[cfg(unix)]
    pub(crate) fn set_host_escape_disambiguation_active(&mut self, active: bool) {
        self.host_escape_disambiguation_active = active;
    }

    #[cfg(unix)]
    pub(crate) fn set_local_pty(&mut self, local_pty: bool) {
        self.local_pty = local_pty;
    }

    #[cfg(any(windows, test))]
    pub(crate) fn has_pending_bracketed_paste(&self) -> bool {
        has_pending_bracketed_paste(&self.buffer)
    }

    /// Selects how long the Unix stdin reader should wait before calling `flush_timeout`.
    ///
    /// Only prefixes that could still be a standalone key (`ESC`, `ESC [` etc.) use
    /// short keyboard/mouse windows; bytes already inside a sequence wait long enough
    /// for split reads over slow links.
    #[cfg(any(unix, test))]
    pub(crate) fn idle_flush_timeout_ms(&self, host_mouse_capture_active: bool) -> i32 {
        if self.buffer.is_empty() {
            return RAW_INPUT_IDLE_FLUSH_TIMEOUT_MS;
        }
        // A reply Herdr asked for can split right after its introducer.
        if self.host_replies.is_awaiting_reply()
            && matches!(self.buffer.as_slice(), b"\x1b[" | b"\x1b]")
        {
            return INCOMPLETE_SEQUENCE_FLUSH_TIMEOUT_MS;
        }
        if is_escape_key_prefix(&self.buffer) {
            if !host_mouse_capture_active {
                return RAW_INPUT_IDLE_FLUSH_TIMEOUT_MS;
            }
            return match self.buffer.as_slice() {
                [ESC] => {
                    if self.local_pty {
                        LOCAL_MOUSE_ACTIVE_ESCAPE_SEQUENCE_FLUSH_TIMEOUT_MS
                    } else {
                        MOUSE_ACTIVE_ESCAPE_SEQUENCE_FLUSH_TIMEOUT_MS
                    }
                }
                // A mouse report split after ESC[ is still ambiguous with legacy Alt+[.
                b"\x1b[" => MOUSE_ACTIVE_CSI_INTRODUCER_FLUSH_TIMEOUT_MS,
                _ => RAW_INPUT_IDLE_FLUSH_TIMEOUT_MS,
            };
        }
        if self.buffer.first() == Some(&ESC) || starts_with_incomplete_utf8_char(&self.buffer) {
            return INCOMPLETE_SEQUENCE_FLUSH_TIMEOUT_MS;
        }
        RAW_INPUT_IDLE_FLUSH_TIMEOUT_MS
    }

    /// How long to keep holding input after a first idle flush held an ambiguous prefix.
    #[cfg(unix)]
    pub(crate) fn held_input_flush_timeout_ms(&self) -> i32 {
        if matches!(self.recovery, RecoveryState::AwaitingMouseTail { .. }) {
            DISAMBIGUATED_MOUSE_TAIL_FLUSH_TIMEOUT_MS
        } else {
            RAW_INPUT_IDLE_FLUSH_TIMEOUT_MS
        }
    }

    /// Advances timeout disambiguation after the reader observed an idle period.
    pub(crate) fn flush_timeout(&mut self) -> Vec<Vec<u8>> {
        let mut chunks = self.drain_available_chunks();
        self.host_replies.expire_if_quiet();

        #[cfg(windows)]
        let host_color_query_expired = self.host_replies.take_expired_windows_default_color_query();

        if self.handle_recovery_timeout() {
            return chunks;
        }
        if self.buffer.is_empty() {
            return chunks;
        }

        // A confirmed host sends Escape as `CSI 27u`, so a mouse report prefix
        // that outlives keyboard timing may still get a delayed tail (#3480).
        // Finishing that wait also counts as this prefix's one-flush host-reply hold.
        #[cfg(unix)]
        let mouse_wait_served = match self.recovery {
            RecoveryState::AwaitingMouseTail { .. } => {
                self.recovery = RecoveryState::Normal;
                true
            }
            _ => false,
        };
        #[cfg(not(unix))]
        let mouse_wait_served = false;

        #[cfg(unix)]
        if !mouse_wait_served
            && self.host_escape_disambiguation_active
            && is_escape_key_prefix(&self.buffer)
            && could_continue_as_mouse_report(&self.buffer)
        {
            self.recovery = RecoveryState::AwaitingMouseTail {
                prefix_len: self.buffer.len(),
            };
            return chunks;
        }

        if let Some(released) = self.flush_pending_buffer_on_timeout(
            mouse_wait_served,
            #[cfg(windows)]
            host_color_query_expired,
        ) {
            chunks.push(released);
        }
        chunks
    }

    // -----------------------------------------------------------------------
    // Internal framing & recovery state transitions
    // -----------------------------------------------------------------------

    fn push_buffered(&mut self) -> Vec<Vec<u8>> {
        #[cfg(unix)]
        if let RecoveryState::AwaitingMouseTail { prefix_len } = self.recovery {
            self.recovery = RecoveryState::Normal;
            if !continues_escape_sequence(&self.buffer) {
                // The held prefix already outlived keyboard timing; release it as a key.
                let mut chunks = vec![self.buffer.drain(..prefix_len).collect()];
                chunks.extend(self.drain_available_chunks());
                return chunks;
            }
        }
        self.drain_available_chunks()
    }

    fn drop_abandoned_host_color_reply(&mut self) {
        if !self.host_replies.has_partial_color_reply_timestamp()
            || !starts_with_incomplete_default_color_response(&self.buffer)
            || !self
                .host_replies
                .is_partial_color_reply_abandoned(self.buffer.len())
        {
            return;
        }
        tracing::debug!(
            len = self.buffer.len(),
            "dropping unfinished host color response before new input"
        );
        self.buffer.clear();
        self.host_replies.clear_partial_color_reply();
    }

    /// Handles timeout behavior for active recovery modes that own the buffer.
    ///
    /// Returns `true` when the active recovery mode handled the timeout completely.
    fn handle_recovery_timeout(&mut self) -> bool {
        match &mut self.recovery {
            // Idle is not evidence that a mouse report ended; continuation stays bounded.
            RecoveryState::TimedOutSgrMouse { .. } => true,
            #[cfg(windows)]
            RecoveryState::WindowsHostColorTail { .. } => true,
            RecoveryState::DiscardControlTail {
                family: ControlStringFamily::HostReplyCsi,
                ..
            } => true,
            RecoveryState::DiscardControlTail {
                family,
                discarded_bytes,
            } => {
                let family = *family;
                let keep_split_st = self.buffer.last() == Some(&ESC);
                let keep_discarding = plausible_control_string_tail(family, &self.buffer);
                *discarded_bytes = discarded_bytes.saturating_add(self.buffer.len());
                let within_cap = *discarded_bytes <= MAX_DISCARDED_CONTROL_TAIL_BYTES;
                self.buffer.clear();
                if keep_discarding && within_cap {
                    if keep_split_st {
                        self.buffer.push(ESC);
                    }
                } else {
                    self.recovery = RecoveryState::Normal;
                }
                true
            }
            RecoveryState::Normal | RecoveryState::OrphanedSgrMouseAfterEsc => false,
            #[cfg(unix)]
            RecoveryState::AwaitingMouseTail { .. } => false,
        }
    }

    /// Decides whether a non-empty incomplete buffer should be held, discarded, or
    /// released as a standalone key when an idle timeout fires.
    fn flush_pending_buffer_on_timeout(
        &mut self,
        mouse_wait_served: bool,
        #[cfg(windows)] host_color_query_expired: bool,
    ) -> Option<Vec<u8>> {
        if matches!(self.recovery, RecoveryState::OrphanedSgrMouseAfterEsc)
            && self.buffer.starts_with(b"[<")
        {
            tracing::debug!(
                len = self.buffer.len(),
                "discarding incomplete orphaned SGR mouse tail after input timeout"
            );
            let mut prefix = vec![ESC];
            prefix.append(&mut self.buffer);
            self.enter_timed_out_sgr_mouse(prefix);
            return None;
        }

        if starts_with_incomplete_sgr_mouse_sequence(&self.buffer) {
            tracing::debug!(
                bytes = ?self.buffer,
                "discarding incomplete SGR mouse sequence after input timeout"
            );
            let prefix = std::mem::take(&mut self.buffer);
            self.enter_timed_out_sgr_mouse(prefix);
            return None;
        }

        if has_pending_bracketed_paste(&self.buffer) {
            tracing::trace!(
                len = self.buffer.len(),
                "waiting for bracketed paste terminator"
            );
            return None;
        }

        #[cfg(windows)]
        if self.host_replies.windows_default_color_query_issued()
            && is_incomplete_host_default_color_prefix(&self.buffer)
        {
            if self.host_replies.windows_default_color_deadline().is_some()
                && self.buffer.len() <= MAX_DISCARDED_CONTROL_TAIL_BYTES
            {
                return None;
            }
            if host_color_query_expired && self.buffer.len() <= MAX_DISCARDED_CONTROL_TAIL_BYTES {
                let split_st = self.buffer.last() == Some(&ESC);
                let discarded_bytes = self.buffer.len() - usize::from(split_st);
                self.recovery = RecoveryState::WindowsHostColorTail {
                    deadline: Instant::now() + HOST_COLOR_TAIL_RECOVERY_GRACE,
                    split_st,
                    discarded_bytes,
                };
                self.buffer.clear();
                if split_st {
                    self.buffer.push(ESC);
                }
                return None;
            }
            self.buffer.clear();
            return None;
        }

        if starts_with_incomplete_default_color_response(&self.buffer) {
            if self
                .host_replies
                .is_partial_color_reply_abandoned(self.buffer.len())
            {
                // The host went quiet mid-reply; never let it hold input (#5052).
                tracing::debug!(
                    len = self.buffer.len(),
                    "dropping unfinished host color response after idle limit"
                );
                self.buffer.clear();
                self.host_replies.clear_partial_color_reply();
                return None;
            }
            tracing::trace!(
                len = self.buffer.len(),
                "waiting for host color response terminator"
            );
            return None;
        }

        if self.host_replies.is_awaiting_csi_reply() && self.buffer.as_slice() == b"\x1b[" {
            if self.host_replies.try_hold_one_flush(mouse_wait_served) {
                tracing::trace!("holding incomplete host CSI reply one flush");
                return None;
            }
            self.host_replies.abandon_csi_replies();
        }

        if self.host_replies.is_awaiting_cell_size()
            && starts_with_incomplete_host_cell_size_report(&self.buffer)
        {
            tracing::debug!(
                len = self.buffer.len(),
                "discarding incomplete host cell size report after input timeout"
            );
            self.host_replies.abandon_cell_size_reply();
            self.enter_control_discard(ControlStringFamily::HostReplyCsi);
            return None;
        }

        if starts_with_incomplete_host_color_scheme_report(&self.buffer) {
            if self.host_replies.is_awaiting_appearance()
                && self.host_replies.try_hold_one_flush(false)
            {
                tracing::trace!(
                    len = self.buffer.len(),
                    "holding incomplete host color scheme report one flush"
                );
                return None;
            }
            tracing::debug!(
                len = self.buffer.len(),
                "discarding incomplete host color scheme report after input timeout"
            );
            self.host_replies.abandon_appearance_reply();
            self.enter_control_discard(ControlStringFamily::HostReplyCsi);
            return None;
        }

        // Legacy hosts send Alt+[, Alt+O, and Alt+Esc as ESC plus that byte. Control-string
        // introducers (OSC, DCS, APC, PM, SOS) keep the discard path so reply tails cannot leak (#344).
        if is_alt_key_introducer(&self.buffer) && !self.host_replies.is_awaiting_reply() {
            self.recovery = RecoveryState::Normal;
            return Some(std::mem::take(&mut self.buffer));
        }

        if let Some(ControlString::Incomplete { family }) = control_string(&self.buffer) {
            tracing::debug!(
                len = self.buffer.len(),
                "discarding incomplete host control string after input timeout"
            );
            self.enter_control_discard(family);
            return None;
        }

        if self.buffer.as_slice() == [ESC] {
            return self.flush_lone_escape(mouse_wait_served);
        }

        if let Ok(text) = std::str::from_utf8(&self.buffer) {
            if parse_terminal_key_sequence(text).is_some() {
                self.recovery = RecoveryState::Normal;
                return Some(std::mem::take(&mut self.buffer));
            }
        }

        if starts_with_incomplete_utf8_char(&self.buffer) {
            tracing::trace!(bytes = ?self.buffer, "waiting for UTF-8 continuation bytes");
            return None;
        }

        if self.buffer.first() == Some(&ESC) && starts_with_incomplete_utf8_char(&self.buffer[1..])
        {
            tracing::trace!(bytes = ?self.buffer, "waiting for escaped UTF-8 continuation bytes");
            return None;
        }

        tracing::debug!(bytes = ?self.buffer, "dropping incomplete raw input buffer after timeout");
        self.recovery = RecoveryState::Normal;
        self.buffer.clear();
        None
    }

    fn flush_lone_escape(&mut self, mouse_wait_served: bool) -> Option<Vec<u8>> {
        #[cfg(windows)]
        if self
            .host_replies
            .windows_color_escape_pending_before_expiry()
        {
            // Native console reply fragments can arrive across several idle polls.
            return None;
        }
        if self.host_replies.is_awaiting_reply()
            && self.host_replies.try_hold_one_flush(mouse_wait_served)
        {
            tracing::trace!("holding lone escape one flush while awaiting host reply");
            return None;
        }
        // No continuation arrived; give up the hold window so Escape is not delayed again.
        self.host_replies.abandon_all_on_escape_flush();
        tracing::warn!(
            bytes = ?self.buffer,
            "flushing lone escape after input timeout; if this follows an alt chord or focus switch it may reach the pane as plain esc"
        );
        self.recovery = RecoveryState::OrphanedSgrMouseAfterEsc;
        Some(std::mem::take(&mut self.buffer))
    }

    fn enter_timed_out_sgr_mouse(&mut self, prefix: Vec<u8>) {
        self.recovery = if prefix.len() < MAX_DISCARDED_CONTROL_TAIL_BYTES
            && plausible_sgr_mouse_prefix(&prefix)
        {
            RecoveryState::TimedOutSgrMouse { prefix }
        } else {
            RecoveryState::Normal
        };
    }

    fn enter_control_discard(&mut self, family: ControlStringFamily) {
        self.recovery = RecoveryState::DiscardControlTail {
            family,
            discarded_bytes: 0,
        };
        self.buffer.clear();
    }

    fn drain_available_chunks(&mut self) -> Vec<Vec<u8>> {
        let mut chunks = Vec::new();

        loop {
            match self.step_recovery() {
                RecoveryStep::Continue => continue,
                RecoveryStep::NeedMoreBytes => break,
                RecoveryStep::ReadyToExtract => {}
            }

            // Kitty key reports carry Alt in their modifiers and are never Alt-prefixed,
            // so ESC before a complete report is its own key. WezTerm sends an Escape press
            // as bare ESC and release as a Kitty report; quick taps deliver both together (#1266).
            if self.buffer.starts_with(b"\x1b\x1b")
                && (self.split_coalesced_escape || starts_with_kitty_key_report(&self.buffer[1..]))
            {
                chunks.push(vec![ESC]);
                self.buffer.drain(..1);
                continue;
            }

            let Some((event, consumed)) = extract_one_event(&self.buffer) else {
                break;
            };
            self.host_replies.on_event_decoded(&event);
            chunks.push(self.buffer[..consumed].to_vec());
            self.buffer.drain(..consumed);
        }

        chunks
    }

    fn step_recovery(&mut self) -> RecoveryStep {
        match &mut self.recovery {
            RecoveryState::Normal => RecoveryStep::ReadyToExtract,
            #[cfg(unix)]
            RecoveryState::AwaitingMouseTail { .. } => RecoveryStep::ReadyToExtract,
            RecoveryState::TimedOutSgrMouse { prefix } => {
                match classify_sgr_mouse_continuation(prefix, &self.buffer) {
                    SgrMouseContinuation::Incomplete => return RecoveryStep::NeedMoreBytes,
                    SgrMouseContinuation::Complete(len) => {
                        self.buffer.drain(..len);
                    }
                    SgrMouseContinuation::Invalid => {}
                }
                self.recovery = RecoveryState::Normal;
                RecoveryStep::Continue
            }
            RecoveryState::OrphanedSgrMouseAfterEsc => {
                if starts_with_incomplete_orphaned_sgr_mouse_tail(&self.buffer) {
                    return RecoveryStep::NeedMoreBytes;
                }
                let _ = discard_complete_orphaned_sgr_mouse_tail(&mut self.buffer);
                self.recovery = RecoveryState::Normal;
                RecoveryStep::Continue
            }
            RecoveryState::DiscardControlTail {
                family: ControlStringFamily::HostReplyCsi,
                discarded_bytes,
            } => {
                if discard_host_reply_csi_tail(&mut self.buffer, discarded_bytes) {
                    self.recovery = RecoveryState::Normal;
                    RecoveryStep::Continue
                } else {
                    RecoveryStep::NeedMoreBytes
                }
            }
            RecoveryState::DiscardControlTail { family, .. } => {
                let Some(terminator_len) = control_string_terminator(&self.buffer, *family) else {
                    return RecoveryStep::NeedMoreBytes;
                };
                self.buffer.drain(..terminator_len);
                self.recovery = RecoveryState::Normal;
                RecoveryStep::Continue
            }
            #[cfg(windows)]
            RecoveryState::WindowsHostColorTail {
                deadline,
                split_st,
                discarded_bytes,
            } => {
                let deadline = *deadline;
                let split_st = *split_st;
                let discarded_bytes = *discarded_bytes;
                self.step_windows_host_color_tail(deadline, split_st, discarded_bytes)
            }
        }
    }

    #[cfg(windows)]
    fn step_windows_host_color_tail(
        &mut self,
        deadline: Instant,
        split_st: bool,
        discarded_bytes: usize,
    ) -> RecoveryStep {
        if split_st && self.buffer.len() > 1 && self.buffer[1] != b'\\' {
            self.buffer.drain(..1);
            self.recovery = RecoveryState::Normal;
            return RecoveryStep::Continue;
        }
        let terminator_len = osc_string_terminator(&self.buffer);
        if let Some(new_escape) = self
            .buffer
            .windows(2)
            .position(|pair| pair[0] == ESC && pair[1] != b'\\')
        {
            if terminator_len.is_none_or(|len| new_escape < len) {
                self.buffer.drain(..new_escape);
                self.recovery = RecoveryState::Normal;
                return RecoveryStep::Continue;
            }
        }
        let body_len = terminator_len
            .map(|len| len - if self.buffer[len - 1] == 0x07 { 1 } else { 2 })
            .unwrap_or(self.buffer.len());
        if let Some(invalid) = self.buffer[..body_len]
            .iter()
            .position(|byte| !plausible_host_color_tail_byte(*byte))
        {
            self.buffer.drain(..invalid);
            self.recovery = RecoveryState::Normal;
            return RecoveryStep::Continue;
        }
        if let Some(terminator_len) = terminator_len {
            if discarded_bytes + terminator_len <= MAX_DISCARDED_CONTROL_TAIL_BYTES {
                self.buffer.drain(..terminator_len);
                self.recovery = RecoveryState::Normal;
                return RecoveryStep::Continue;
            }
        }
        if Instant::now() >= deadline
            || discarded_bytes + self.buffer.len() >= MAX_DISCARDED_CONTROL_TAIL_BYTES
        {
            self.recovery = RecoveryState::Normal;
            return RecoveryStep::Continue;
        }
        RecoveryStep::NeedMoreBytes
    }

    // -----------------------------------------------------------------------
    // Test inspection & clock helpers
    // -----------------------------------------------------------------------

    #[cfg(test)]
    pub(super) fn has_timed_out_mouse_prefix(&self) -> bool {
        matches!(self.recovery, RecoveryState::TimedOutSgrMouse { .. })
    }

    #[cfg(test)]
    pub(super) fn pending_len(&self) -> usize {
        self.buffer.len()
    }

    #[cfg(test)]
    pub(super) fn age_partial_host_color_reply(&mut self, by: std::time::Duration) {
        self.host_replies.age_partial_color_reply(by);
    }

    #[cfg(test)]
    pub(super) fn age_host_reply_activity(&mut self, by: std::time::Duration) {
        self.host_replies.age_reply_activity(by);
    }
}
