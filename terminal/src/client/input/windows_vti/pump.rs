//! Raw-VT re-framing, physical-Escape vs split-SGR-mouse disambiguation, bracketed-paste
//! Win32 key-record decoding, and default-mouse (`\x1b[M`) nested-key suppression.

use super::super::windows_client_input_event_from_raw;
use super::mapper::{
    parse_win32_input_mode_key_record, EscapeOrigin, PlatformInputItem, WindowsInputMapper,
};
use crate::input::WindowsKeyRecord;

pub(super) struct WindowsInputPump {
    pub(super) framer: crate::input::raw_input::RawInputFramer,
    pending_escape_origin: Option<EscapeOrigin>,
    paste_from_win32_key_records: bool,
    pending_physical_escape: Option<(crate::protocol::ClientInputEvent, bool)>,
    default_mouse_candidate: DefaultMouseCandidate,
    consumed_default_mouse_keys: Vec<WindowsKeyRecord>,
}

#[derive(Default)]
struct DefaultMouseCandidate {
    active: bool,
    events: Vec<crate::protocol::ClientInputEvent>,
    unreleased_keys: Vec<WindowsKeyRecord>,
}

impl Default for WindowsInputPump {
    fn default() -> Self {
        Self {
            framer: crate::input::raw_input::RawInputFramer::for_host_input(),
            pending_escape_origin: None,
            paste_from_win32_key_records: false,
            pending_physical_escape: None,
            default_mouse_candidate: DefaultMouseCandidate::default(),
            consumed_default_mouse_keys: Vec::new(),
        }
    }
}

impl WindowsInputPump {
    pub(super) fn process(
        &mut self,
        item: PlatformInputItem,
    ) -> Vec<crate::protocol::ClientInputEvent> {
        let mut events = Vec::new();
        if let Some((escape, open_bracket)) = self.pending_physical_escape.take() {
            let raw_bytes = item.raw_bytes();
            let continues_sgr = if open_bracket {
                raw_bytes.is_some_and(|bytes| bytes.starts_with(b"<"))
            } else {
                raw_bytes.is_some_and(|bytes| bytes.starts_with(b"[<"))
            };
            if continues_sgr {
                let prefix: &[u8] = if open_bracket { b"\x1b[" } else { b"\x1b" };
                let raw_events = self.framer.push(prefix);
                events.extend(self.process_raw_events(raw_events));
            } else if !open_bracket && raw_bytes == Some(b"[") {
                self.pending_physical_escape = Some((escape, true));
                return events;
            } else {
                events.push(escape);
                if open_bracket {
                    let raw_events = self.framer.push(b"[");
                    events.extend(self.process_raw_events(raw_events));
                }
            }
        }
        if let Some(escape) = item.physical_escape_press() {
            if !self.framer.has_pending_bracketed_paste() {
                let raw_events = self.flush_before_semantic();
                events.extend(self.process_raw_events(raw_events));
                self.pending_physical_escape = Some((escape, false));
                return events;
            }
        }

        let mut next = match item {
            PlatformInputItem::Bytes(bytes) => {
                self.pending_escape_origin = None;
                let raw_events = self.framer.push(&bytes);
                self.process_raw_events(raw_events)
            }
            PlatformInputItem::Escape(origin) => {
                self.pending_escape_origin = Some(origin);
                let raw_events = self.framer.push(b"\x1b");
                self.process_raw_events(raw_events)
            }
            PlatformInputItem::Semantic(event) => {
                let raw_events = self.flush_before_semantic();
                let mut events = self.process_raw_events(raw_events);
                events.push(event);
                events
            }
            PlatformInputItem::PasteAwareBytes {
                paste_bytes,
                raw_bytes,
                win32_paste_bytes,
                nested_record,
            } => {
                if self.consume_default_mouse_key_event(nested_record) {
                    Vec::new()
                } else {
                    let pending_paste = self.framer.has_pending_bracketed_paste();
                    if !pending_paste && self.framer.has_pending_default_mouse_sequence() {
                        self.stage_default_mouse_record(nested_record, &raw_bytes);
                    }
                    let decode_win32_record = self.paste_from_win32_key_records || !pending_paste;
                    self.pending_escape_origin = if decode_win32_record && !pending_paste {
                        WindowsInputMapper::raw_escape_origin(nested_record)
                    } else {
                        None
                    };
                    let raw_events = if decode_win32_record {
                        if pending_paste {
                            self.framer.push(&win32_paste_bytes)
                        } else {
                            self.framer.push(&raw_bytes)
                        }
                    } else {
                        self.framer.push(&paste_bytes)
                    };
                    if decode_win32_record && self.framer.has_pending_bracketed_paste() {
                        self.paste_from_win32_key_records = true;
                    }
                    self.process_raw_events(raw_events)
                }
            }
            PlatformInputItem::PasteAwareKey {
                bytes,
                win32_paste_bytes,
                events,
                nested_record,
            } => {
                let suppress_consumed_key = nested_record
                    .is_some_and(|record| self.consume_default_mouse_key_event(record));
                if suppress_consumed_key {
                    Vec::new()
                } else if self.framer.has_pending_bracketed_paste() {
                    let bytes = if self.paste_from_win32_key_records {
                        &win32_paste_bytes
                    } else {
                        &bytes
                    };
                    let raw_events = self.framer.push(bytes);
                    self.process_raw_events(raw_events)
                } else if let Some(record) =
                    nested_record.filter(|_| self.framer.has_pending_default_mouse_sequence())
                {
                    self.stage_default_mouse_key(record, &win32_paste_bytes, events);
                    let raw_events = self.framer.push(&win32_paste_bytes);
                    self.process_raw_events(raw_events)
                } else {
                    let raw_events = if events.is_empty() {
                        self.framer.flush_timeout()
                    } else {
                        self.flush_before_semantic()
                    };
                    let mut output = self.process_raw_events(raw_events);
                    output.extend(events);
                    output
                }
            }
        };
        events.append(&mut next);
        events
    }

    pub(super) fn idle(&mut self) -> Vec<crate::protocol::ClientInputEvent> {
        let mut events = Vec::new();
        if let Some((escape, open_bracket)) = self.pending_physical_escape.take() {
            events.push(escape);
            if open_bracket {
                let raw_events = self.framer.push(b"[");
                events.extend(self.process_raw_events(raw_events));
            }
        }
        let raw_events = if self.pending_escape_origin == Some(EscapeOrigin::Keyboard) {
            self.pending_escape_origin = None;
            self.framer.flush_keyboard_escape()
        } else {
            self.framer.flush_timeout()
        };
        events.extend(self.process_raw_events(raw_events));
        events
    }

    fn flush_before_semantic(&mut self) -> Vec<crate::input::raw_input::RawInputEvent> {
        // A scan-code-zero reply prefix can outlive an unrelated keyboard record.
        if self.pending_escape_origin == Some(EscapeOrigin::HostReply)
            && self.framer.holds_host_default_color_escape()
        {
            return Vec::new();
        }
        self.pending_escape_origin = None;
        self.framer.flush_interrupted()
    }

    fn process_raw_events(
        &mut self,
        mut events: Vec<crate::input::raw_input::RawInputEvent>,
    ) -> Vec<crate::protocol::ClientInputEvent> {
        for event in &mut events {
            if let crate::input::raw_input::RawInputEvent::Paste(text) = event {
                let decoded = if self.paste_from_win32_key_records {
                    None
                } else {
                    decode_win32_paste_payload(text)
                };
                if let Some(decoded) = decoded {
                    *text = decoded;
                } else {
                    decode_windows_terminal_paste_enters(text);
                }
                self.paste_from_win32_key_records = false;
            }
        }

        let accepted_default_mouse = self.default_mouse_candidate.active
            && events
                .iter()
                .any(|event| matches!(event, crate::input::raw_input::RawInputEvent::Mouse(_)));
        let mut output = Self::raw_events_to_client_events(events);
        if self.default_mouse_candidate.active && !self.framer.has_pending_default_mouse_sequence()
        {
            self.default_mouse_candidate.active = false;
            if accepted_default_mouse {
                self.default_mouse_candidate.events.clear();
                self.consumed_default_mouse_keys
                    .append(&mut self.default_mouse_candidate.unreleased_keys);
            } else {
                let mut staged = std::mem::take(&mut self.default_mouse_candidate.events);
                self.default_mouse_candidate.unreleased_keys.clear();
                staged.append(&mut output);
                output = staged;
            }
        }
        output
    }

    fn stage_default_mouse_key(
        &mut self,
        record: WindowsKeyRecord,
        raw_bytes: &[u8],
        events: Vec<crate::protocol::ClientInputEvent>,
    ) {
        self.default_mouse_candidate.events.extend(events);
        self.stage_default_mouse_record(record, raw_bytes);
    }

    fn stage_default_mouse_record(&mut self, record: WindowsKeyRecord, raw_bytes: &[u8]) {
        self.default_mouse_candidate.active = true;
        if record.key_down
            && !raw_bytes.is_empty()
            && (record.virtual_key_code != 0 || record.virtual_scan_code != 0)
        {
            if matching_key_index(&self.default_mouse_candidate.unreleased_keys, record).is_none() {
                self.default_mouse_candidate.unreleased_keys.push(record);
            }
        } else if !record.key_down {
            remove_matching_key(&mut self.default_mouse_candidate.unreleased_keys, record);
        }
    }

    fn consume_default_mouse_key_event(&mut self, record: WindowsKeyRecord) -> bool {
        let Some(index) = matching_key_index(&self.consumed_default_mouse_keys, record) else {
            return false;
        };
        self.consumed_default_mouse_keys.remove(index);
        !record.key_down
    }

    fn raw_events_to_client_events(
        events: Vec<crate::input::raw_input::RawInputEvent>,
    ) -> Vec<crate::protocol::ClientInputEvent> {
        events
            .into_iter()
            .filter_map(windows_client_input_event_from_raw)
            .collect()
    }
}

/// WezTerm can put serialized key records inside raw bracketed-paste markers.
/// Only recognize a complete payload of matching text press/release pairs and
/// modifier-only reports. Mixed, incomplete, or unsupported payloads stay opaque.
pub(super) fn decode_win32_paste_payload(text: &str) -> Option<String> {
    let mut reports = text.split_inclusive('_');
    let mut units = Vec::new();
    while let Some(report) = reports.next() {
        let pressed = parse_win32_paste_record(report)?;
        if WindowsInputMapper::key_record_is_modifier_only(pressed) {
            continue;
        }
        if !pressed.key_down || pressed.unicode == 0 {
            return None;
        }
        let released = parse_win32_paste_record(reports.next()?)?;
        if released
            != (WindowsKeyRecord {
                key_down: false,
                ..pressed
            })
        {
            return None;
        }
        units.push(pressed.unicode);
    }
    if units.is_empty() {
        return None;
    }
    // Decode locally so invalid or incomplete surrogates cannot leak into the
    // next paste, and reject rather than partially replacing malformed text.
    String::from_utf16(&units).ok()
}

fn parse_win32_paste_record(report: &str) -> Option<WindowsKeyRecord> {
    let body = report.strip_prefix("\x1b[")?.strip_suffix('_')?;
    if !body
        .bytes()
        .all(|byte| byte.is_ascii_digit() || byte == b';')
        || !matches!(body.split(';').nth(3), Some("0" | "1"))
    {
        return None;
    }
    let record = parse_win32_input_mode_key_record(body)?;
    // This compatibility exception covers the captured one-unit records, not
    // repeated key streams that could expand a small paste into large output.
    (record.repeat_count == 1).then_some(record)
}

fn decode_windows_terminal_paste_enters(text: &mut String) {
    const ENTER_REPORT_PAIR: &str = "\x1b[13;28;13;1;0;1_\x1b[13;28;13;0;0;1_";

    // Windows Terminal can encode pasted newlines as an adjacent unmodified
    // Enter press/release pair. Keep every other report-shaped payload opaque.
    if text.contains(ENTER_REPORT_PAIR) {
        *text = text.replace(ENTER_REPORT_PAIR, "\r");
    }
}

fn matching_key_index(keys: &[WindowsKeyRecord], record: WindowsKeyRecord) -> Option<usize> {
    keys.iter().position(|candidate| {
        candidate.virtual_key_code == record.virtual_key_code
            && candidate.virtual_scan_code == record.virtual_scan_code
    })
}

fn remove_matching_key(keys: &mut Vec<WindowsKeyRecord>, record: WindowsKeyRecord) -> bool {
    let Some(index) = matching_key_index(keys, record) else {
        return false;
    };
    keys.remove(index);
    true
}
