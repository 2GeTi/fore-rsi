//! Single-owner state tracker for host-terminal query/reply protection windows.
//!
//! Tracks pending OSC 10/11/4 color queries, XTWINOPS `CSI 16t` cell-size queries,
//! DEC/Ghostty `CSI ?996n` appearance queries, and Windows default-color query deadlines
//! so split host replies are stitched cleanly without permanently delaying plain `Esc`
//! or `Alt+[` input when a host ignores a query.

use std::time::{Duration, Instant};

use super::protocol::MAX_DISCARDED_CONTROL_TAIL_BYTES;
use super::RawInputEvent;

const HOST_COLOR_QUERY_REPLIES: u16 = 258;
#[cfg(any(unix, test))]
const HOST_CELL_SIZE_QUERY_REPLIES: u16 = 1;

/// How long after the last query or reply `ESC [` / `ESC ]` is still treated as
/// a possible host reply instead of a standalone key.
pub(super) const HOST_REPLY_QUIET_WINDOW: Duration = Duration::from_secs(1);

/// How long an unfinished OSC 10/11 reply may wait for its next read before
/// being dropped (#5052).
pub(super) const HOST_COLOR_REPLY_IDLE_LIMIT: Duration = Duration::from_secs(1);

#[cfg(windows)]
pub(super) const HOST_COLOR_TAIL_RECOVERY_GRACE: Duration = Duration::from_millis(100);

/// Tracks whether a Windows default-color query was ever issued and its active deadline.
#[cfg(windows)]
#[derive(Debug, Clone, Copy)]
struct WindowsDefaultColorQuery {
    deadline: Option<Instant>,
}

/// Stateful tracker for outstanding host-terminal queries and reply hold windows.
#[derive(Default)]
pub(super) struct HostReplyTracker {
    color_replies_awaited: u16,
    cell_size_replies_awaited: u16,
    appearance_reply_awaited: bool,
    /// Last query sent or reply received; expires unanswered queries automatically.
    reply_activity_at: Option<Instant>,
    /// Last read that left an unfinished OSC 10/11 reply buffered.
    partial_color_reply_read_at: Option<Instant>,
    held_pending_esc: bool,
    color_scheme_change_tracking: bool,
    appearance_query_on_focus: bool,
    #[cfg(windows)]
    windows_default_color_query: Option<WindowsDefaultColorQuery>,
}

impl HostReplyTracker {
    // -----------------------------------------------------------------------
    // Query registration & opt-in tracking policies
    // -----------------------------------------------------------------------

    /// Arms the split-reply hold window for a full host theme query (OSC 10/11 + 256 palette).
    pub(super) fn on_color_query_sent(&mut self) {
        self.add_awaited_color_replies(HOST_COLOR_QUERY_REPLIES);
    }

    #[cfg(windows)]
    pub(super) fn on_windows_default_color_query_sent(&mut self, reply_window: Duration) {
        self.add_awaited_color_replies(2);
        self.windows_default_color_query = Some(WindowsDefaultColorQuery {
            deadline: Some(Instant::now() + reply_window),
        });
    }

    fn add_awaited_color_replies(&mut self, replies: u16) {
        self.color_replies_awaited = self.color_replies_awaited.saturating_add(replies);
        self.held_pending_esc = false;
        self.reply_activity_at = Some(Instant::now());
    }

    #[cfg(any(unix, test))]
    pub(super) fn on_cell_size_query_sent(&mut self) {
        self.cell_size_replies_awaited = HOST_CELL_SIZE_QUERY_REPLIES;
        self.held_pending_esc = false;
        self.reply_activity_at = Some(Instant::now());
    }

    fn on_appearance_query_sent(&mut self) {
        self.appearance_reply_awaited = true;
        self.held_pending_esc = false;
        self.reply_activity_at = Some(Instant::now());
    }

    #[cfg(any(unix, test))]
    pub(super) fn enable_color_scheme_change_tracking(&mut self) {
        self.color_scheme_change_tracking = true;
    }

    #[cfg(any(not(windows), test))]
    pub(super) fn enable_appearance_query_on_focus(&mut self) {
        self.appearance_query_on_focus = true;
    }

    // -----------------------------------------------------------------------
    // Event observation & expiration
    // -----------------------------------------------------------------------

    /// Updates reply counters, quiet-window liveness, and opt-in re-arm triggers
    /// after one complete `RawInputEvent` is extracted from the byte stream.
    pub(super) fn on_event_decoded(&mut self, event: &RawInputEvent) {
        match event {
            RawInputEvent::HostDefaultColor { .. } | RawInputEvent::HostPaletteColors { .. } => {
                self.color_replies_awaited = self.color_replies_awaited.saturating_sub(1);
            }
            RawInputEvent::HostCellSizeReport { .. } => {
                self.cell_size_replies_awaited = self.cell_size_replies_awaited.saturating_sub(1);
            }
            RawInputEvent::OuterFocusGained if self.appearance_query_on_focus => {
                self.on_appearance_query_sent();
            }
            RawInputEvent::HostColorSchemeChanged(_) => {
                self.appearance_reply_awaited = false;
                if self.color_scheme_change_tracking {
                    self.on_color_query_sent();
                }
            }
            _ => {}
        }

        if is_host_reply_event(event) && self.reply_activity_at.is_some() {
            // Long reply bursts (e.g. 256 palette entries) keep the quiet window alive.
            self.reply_activity_at = Some(Instant::now());
        }
        self.held_pending_esc = false;
    }

    pub(super) fn is_awaiting_reply(&self) -> bool {
        (self.color_replies_awaited > 0
            || self.cell_size_replies_awaited > 0
            || self.appearance_reply_awaited)
            && self
                .reply_activity_at
                .is_some_and(|at| at.elapsed() < HOST_REPLY_QUIET_WINDOW)
    }

    pub(super) fn is_awaiting_cell_size(&self) -> bool {
        self.cell_size_replies_awaited > 0
    }

    pub(super) fn is_awaiting_appearance(&self) -> bool {
        self.appearance_reply_awaited
    }

    pub(super) fn is_awaiting_csi_reply(&self) -> bool {
        self.cell_size_replies_awaited > 0 || self.appearance_reply_awaited
    }

    /// Stops expecting replies the host never sent so ordinary input is not held.
    pub(super) fn expire_if_quiet(&mut self) {
        if self.is_awaiting_reply() || self.reply_activity_at.is_none() {
            return;
        }
        // The Windows default-color query keeps its own explicit reply deadline.
        #[cfg(windows)]
        if self.windows_default_color_deadline().is_some() {
            return;
        }
        self.color_replies_awaited = 0;
        self.cell_size_replies_awaited = 0;
        self.appearance_reply_awaited = false;
        self.held_pending_esc = false;
        self.reply_activity_at = None;
    }

    // -----------------------------------------------------------------------
    // Partial OSC 10/11 reply idle protection (#5052)
    // -----------------------------------------------------------------------

    pub(super) fn record_partial_color_reply(&mut self, is_incomplete: bool) {
        self.partial_color_reply_read_at = is_incomplete.then(Instant::now);
    }

    pub(super) fn clear_partial_color_reply(&mut self) {
        self.partial_color_reply_read_at = None;
    }

    pub(super) fn has_partial_color_reply_timestamp(&self) -> bool {
        self.partial_color_reply_read_at.is_some()
    }

    /// Whether a buffered unfinished OSC 10/11 reply has waited past its idle
    /// limit or grown past any real reply, so it can no longer hold input.
    pub(super) fn is_partial_color_reply_abandoned(&self, buffer_len: usize) -> bool {
        #[cfg(windows)]
        if self.windows_default_color_deadline().is_some() {
            return false;
        }
        buffer_len >= MAX_DISCARDED_CONTROL_TAIL_BYTES
            || self
                .partial_color_reply_read_at
                .is_none_or(|at| at.elapsed() >= HOST_COLOR_REPLY_IDLE_LIMIT)
    }

    // -----------------------------------------------------------------------
    // One-flush hold & abandonment transitions
    // -----------------------------------------------------------------------

    /// Holds an ambiguous prefix (`ESC`, `ESC [`, or `ESC [ ? 9 9 7 ...`) for one extra flush
    /// if not already held (and not already served by the Unix mouse-tail hold).
    pub(super) fn try_hold_one_flush(&mut self, already_served: bool) -> bool {
        if !self.held_pending_esc && !already_served {
            self.held_pending_esc = true;
            true
        } else {
            false
        }
    }

    pub(super) fn abandon_csi_replies(&mut self) {
        self.cell_size_replies_awaited = 0;
        self.appearance_reply_awaited = false;
        self.held_pending_esc = false;
    }

    pub(super) fn abandon_cell_size_reply(&mut self) {
        self.cell_size_replies_awaited = 0;
        self.held_pending_esc = false;
    }

    pub(super) fn abandon_appearance_reply(&mut self) {
        self.appearance_reply_awaited = false;
        self.held_pending_esc = false;
    }

    pub(super) fn abandon_all_on_escape_flush(&mut self) {
        self.color_replies_awaited = 0;
        self.cell_size_replies_awaited = 0;
        self.appearance_reply_awaited = false;
        self.held_pending_esc = false;
        #[cfg(windows)]
        self.clear_windows_default_color_deadline();
    }

    // -----------------------------------------------------------------------
    // Windows default-color query deadline helpers
    // -----------------------------------------------------------------------

    #[cfg(windows)]
    pub(super) fn windows_default_color_query_issued(&self) -> bool {
        self.windows_default_color_query.is_some()
    }

    #[cfg(windows)]
    pub(super) fn windows_default_color_deadline(&self) -> Option<Instant> {
        self.windows_default_color_query
            .and_then(|query| query.deadline)
    }

    #[cfg(windows)]
    fn clear_windows_default_color_deadline(&mut self) {
        if let Some(query) = &mut self.windows_default_color_query {
            query.deadline = None;
        }
    }

    /// Checks and consumes an expired Windows default-color query deadline.
    #[cfg(windows)]
    pub(super) fn take_expired_windows_default_color_query(&mut self) -> bool {
        let expired = self
            .windows_default_color_deadline()
            .is_some_and(|deadline| Instant::now() >= deadline);
        if expired {
            self.clear_windows_default_color_deadline();
            self.color_replies_awaited = 0;
        }
        expired
    }

    #[cfg(windows)]
    pub(super) fn windows_holds_default_color_escape(&self) -> bool {
        self.color_replies_awaited > 0
            && self
                .windows_default_color_deadline()
                .is_some_and(|deadline| Instant::now() < deadline)
    }

    #[cfg(windows)]
    pub(super) fn windows_color_escape_pending_before_expiry(&self) -> bool {
        self.color_replies_awaited > 0 && self.windows_default_color_deadline().is_some()
    }

    #[cfg(windows)]
    pub(super) fn interrupt_windows_lone_escape(&mut self) {
        self.held_pending_esc = true;
        self.clear_windows_default_color_deadline();
    }

    // -----------------------------------------------------------------------
    // Test clock helpers
    // -----------------------------------------------------------------------

    #[cfg(test)]
    pub(super) fn age_partial_color_reply(&mut self, by: Duration) {
        self.partial_color_reply_read_at = self
            .partial_color_reply_read_at
            .and_then(|at| at.checked_sub(by));
    }

    #[cfg(test)]
    pub(super) fn age_reply_activity(&mut self, by: Duration) {
        self.reply_activity_at = self.reply_activity_at.and_then(|at| at.checked_sub(by));
    }
}

fn is_host_reply_event(event: &RawInputEvent) -> bool {
    matches!(
        event,
        RawInputEvent::HostDefaultColor { .. }
            | RawInputEvent::HostPaletteColors { .. }
            | RawInputEvent::HostCellSizeReport { .. }
            | RawInputEvent::HostColorSchemeChanged(_)
    )
}
