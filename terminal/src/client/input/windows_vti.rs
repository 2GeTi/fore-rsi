//! Windows console input reader loop, mouse-coalescing backpressure queue, and VTI test harness.
//!
//! - `mapper.rs` — stateful `WindowsInputRecord` and serialized Win32-input-mode CSI translator
//! - `pump.rs` — raw-VT re-framing, physical-Escape vs SGR-mouse disambiguation, and paste/default-mouse state machine

mod mapper;
mod pump;
#[cfg(test)]
mod tests;

#[cfg(windows)]
use std::collections::VecDeque;
#[cfg(windows)]
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(windows)]
use std::sync::Arc;
#[cfg(windows)]
use std::{fs::OpenOptions, io::Write as _};

#[cfg(windows)]
use tokio::sync::mpsc;

#[cfg(windows)]
use super::ClientLoopEvent;
#[cfg(windows)]
use crate::input::WindowsKeyRecord;

#[cfg(all(test, windows))]
use mapper::is_oem_virtual_key;
#[cfg(windows)]
use mapper::PlatformInputItem;
use mapper::{WindowsInputMapper, WindowsInputRecord, WindowsMouseRecord};
use pump::WindowsInputPump;

#[cfg(windows)]
enum WindowsInputItems {
    Items(Vec<PlatformInputItem>),
    Idle,
    Closed,
}

#[cfg(windows)]
#[derive(Default)]
struct WindowsInputTraceBatch {
    raw_keys: Vec<WindowsKeyRecord>,
    mapped_event_groups: Vec<Vec<crate::protocol::ClientInputEvent>>,
}

#[cfg(windows)]
#[derive(Default)]
struct WindowsInputHandoff {
    pending: VecDeque<Vec<crate::protocol::ClientInputEvent>>,
    backpressured: bool,
}

/// Test handle that feeds native key records through the real Windows input
/// translation (mapper + pump), for cross-module conformance tests.
#[cfg(all(test, windows))]
#[derive(Default)]
pub(crate) struct TestWindowsInput(WindowsInputTranslator);

#[cfg(test)]
#[derive(Default)]
struct WindowsInputTranslator {
    mapper: WindowsInputMapper,
    pump: WindowsInputPump,
}

// ---------------------------------------------------------------------------
// Primary console reader entrypoints
// ---------------------------------------------------------------------------

#[cfg(windows)]
/// The console input buffer: standard input when it is the console, otherwise
/// the attached console's `CONIN$` (stdin redirected, e.g. mintty).
pub(super) fn console_input_handle() -> std::io::Result<windows_sys::Win32::Foundation::HANDLE> {
    use windows_sys::Win32::Foundation::{
        GENERIC_READ, GENERIC_WRITE, HANDLE, INVALID_HANDLE_VALUE,
    };
    use windows_sys::Win32::Storage::FileSystem::{
        CreateFileW, FILE_SHARE_READ, FILE_SHARE_WRITE, OPEN_EXISTING,
    };
    use windows_sys::Win32::System::Console::{GetConsoleMode, GetStdHandle, STD_INPUT_HANDLE};

    let is_console = |handle: HANDLE| {
        let mut mode = 0;
        !handle.is_null()
            && handle != INVALID_HANDLE_VALUE
            && unsafe { GetConsoleMode(handle, &mut mode) } != 0
    };

    // SAFETY: querying the process standard input handle has no preconditions.
    let stdin: HANDLE = unsafe { GetStdHandle(STD_INPUT_HANDLE) };
    if is_console(stdin) {
        return Ok(stdin);
    }
    let name: Vec<u16> = "CONIN$".encode_utf16().chain(Some(0)).collect();
    // SAFETY: `name` is NUL-terminated and outlives the call; the handle is owned
    // by the reader for the rest of the process.
    let conin = unsafe {
        CreateFileW(
            name.as_ptr(),
            GENERIC_READ | GENERIC_WRITE,
            FILE_SHARE_READ | FILE_SHARE_WRITE,
            std::ptr::null(),
            OPEN_EXISTING,
            0,
            std::ptr::null_mut(),
        )
    };
    if is_console(conin) {
        Ok(conin)
    } else {
        Err(std::io::Error::last_os_error())
    }
}

#[cfg(windows)]
pub(super) fn raw_console_reader_loop(
    handle: windows_sys::Win32::Foundation::HANDLE,
    event_tx: mpsc::Sender<ClientLoopEvent>,
    should_quit: &Arc<AtomicBool>,
    host_color_query_sent: bool,
) {
    let mut mapper = WindowsInputMapper::default();
    let mut pump = WindowsInputPump::default();
    if host_color_query_sent {
        // Native records distinguish physical Escape from scan-code-zero host replies.
        pump.framer
            .host_default_color_query_sent(std::time::Duration::from_secs(1));
        super::super::query_host_terminal_theme();
    }
    let mut handoff = WindowsInputHandoff::default();

    while !should_quit.load(Ordering::Acquire) {
        let mut trace = windows_input_trace_enabled().then(WindowsInputTraceBatch::default);
        match windows_console_input_items(handle, &mut mapper, trace.as_mut()) {
            WindowsInputItems::Items(items) => {
                process_platform_input_items(items, &mut pump, &mut handoff, trace.as_mut());
            }
            WindowsInputItems::Idle => {
                process_platform_input_items(
                    mapper.idle(),
                    &mut pump,
                    &mut handoff,
                    trace.as_mut(),
                );
                push_platform_input_events(pump.idle(), &mut handoff, trace.as_mut());
            }
            WindowsInputItems::Closed => return,
        }
        let handoff_open = handoff.try_flush(&event_tx);
        if let Some(trace) = trace
            .filter(|trace| !trace.raw_keys.is_empty() || !trace.mapped_event_groups.is_empty())
        {
            tracing::info!(
                raw_keys = ?trace.raw_keys,
                mapped_event_groups = ?trace.mapped_event_groups,
                "windows input trace: input batch"
            );
        }
        if !handoff_open {
            return;
        }
    }
}

#[cfg(windows)]
pub(super) fn trace_input_transport(value: &str) {
    let Some(path) = std::env::var_os("HERDR_WINDOWS_INPUT_TRACE_FILE") else {
        return;
    };
    if let Ok(mut output) = OpenOptions::new().create(true).append(true).open(path) {
        let _ = writeln!(output, "{value}");
    }
}

#[cfg(not(windows))]
fn trace_input_transport(_value: &str) {}

// ---------------------------------------------------------------------------
// Backpressured handoff queue and Win32 OS record ingestion
// ---------------------------------------------------------------------------

#[cfg(windows)]
impl WindowsInputHandoff {
    fn push(&mut self, events: Vec<crate::protocol::ClientInputEvent>) {
        if events.is_empty() {
            return;
        }
        if self.backpressured {
            self.push_backpressured(events);
        } else {
            self.pending.push_back(events);
        }
    }

    fn try_flush(&mut self, event_tx: &mpsc::Sender<ClientLoopEvent>) -> bool {
        // Keep draining the console while the client loop is busy. Blocking here
        // lets the OpenSSH/ConPTY input path lose pieces of raw VT reports.
        loop {
            if self.pending.is_empty() {
                self.backpressured = false;
                return true;
            }
            match event_tx.try_reserve() {
                Ok(permit) => {
                    let Some(events) = self.pending.pop_front() else {
                        continue;
                    };
                    permit.send(ClientLoopEvent::StdinEvents(events));
                }
                Err(mpsc::error::TrySendError::Full(_)) => {
                    if !self.backpressured {
                        self.backpressured = true;
                        let pending = std::mem::take(&mut self.pending);
                        for events in pending {
                            self.push_backpressured(events);
                        }
                    }
                    return true;
                }
                Err(mpsc::error::TrySendError::Closed(_)) => return false,
            }
        }
    }

    fn push_backpressured(&mut self, events: Vec<crate::protocol::ClientInputEvent>) {
        if let Some(previous) = self.pending.back_mut() {
            if let ([previous_event], [next_event]) = (previous.as_slice(), events.as_slice()) {
                if windows_mouse_motion_can_replace(previous_event, next_event) {
                    *previous = events;
                    return;
                }
            }
        }
        self.pending.push_back(events);
    }
}

#[cfg(windows)]
fn process_platform_input_items(
    items: Vec<PlatformInputItem>,
    pump: &mut WindowsInputPump,
    handoff: &mut WindowsInputHandoff,
    mut trace: Option<&mut WindowsInputTraceBatch>,
) {
    for item in items {
        push_platform_input_events(pump.process(item), handoff, trace.as_deref_mut());
    }
}

#[cfg(windows)]
fn push_platform_input_events(
    events: Vec<crate::protocol::ClientInputEvent>,
    handoff: &mut WindowsInputHandoff,
    trace: Option<&mut WindowsInputTraceBatch>,
) {
    if events.is_empty() {
        return;
    }
    if let Some(trace) = trace {
        trace.mapped_event_groups.push(events.clone());
    }
    handoff.push(events);
}

#[cfg(windows)]
fn windows_mouse_motion_can_replace(
    previous: &crate::protocol::ClientInputEvent,
    next: &crate::protocol::ClientInputEvent,
) -> bool {
    use crate::protocol::{ClientInputEvent, ClientMouseKind};

    let (
        ClientInputEvent::Mouse {
            kind: previous_kind,
            modifiers: previous_modifiers,
            ..
        },
        ClientInputEvent::Mouse {
            kind: next_kind,
            modifiers: next_modifiers,
            ..
        },
    ) = (previous, next)
    else {
        return false;
    };
    if previous_modifiers != next_modifiers {
        return false;
    }
    matches!(
        (previous_kind, next_kind),
        (ClientMouseKind::Moved, ClientMouseKind::Moved)
    ) || matches!(
        (previous_kind, next_kind),
        (ClientMouseKind::Drag(previous), ClientMouseKind::Drag(next)) if previous == next
    )
}

#[cfg(windows)]
fn windows_console_input_items(
    handle: windows_sys::Win32::Foundation::HANDLE,
    mapper: &mut WindowsInputMapper,
    mut trace: Option<&mut WindowsInputTraceBatch>,
) -> WindowsInputItems {
    const WAIT_OBJECT_0: u32 = 0;
    const WAIT_TIMEOUT: u32 = 258;

    match unsafe { windows_sys::Win32::System::Threading::WaitForSingleObject(handle, 10) } {
        WAIT_OBJECT_0 => {}
        WAIT_TIMEOUT => return WindowsInputItems::Idle,
        _ => return WindowsInputItems::Closed,
    }

    let mut records = [windows_sys::Win32::System::Console::INPUT_RECORD::default(); 64];
    let mut read = 0;
    let ok = unsafe {
        windows_sys::Win32::System::Console::ReadConsoleInputW(
            handle,
            records.as_mut_ptr(),
            records.len() as u32,
            &mut read,
        )
    };
    if ok == 0 {
        return WindowsInputItems::Closed;
    }

    let mut items = Vec::new();
    for record in records.iter().take(read as usize) {
        if let Some(record) = windows_console_input_record_from_os(*record) {
            if let (Some(trace), WindowsInputRecord::Key(key)) = (trace.as_deref_mut(), record) {
                trace.raw_keys.push(key);
            }
            items.extend(mapper.translate(record));
        }
    }
    WindowsInputItems::Items(items)
}

#[cfg(windows)]
fn windows_console_input_record_from_os(
    record: windows_sys::Win32::System::Console::INPUT_RECORD,
) -> Option<WindowsInputRecord> {
    use windows_sys::Win32::System::Console::{FOCUS_EVENT, KEY_EVENT, MOUSE_EVENT};

    match record.EventType as u32 {
        KEY_EVENT => {
            let key = unsafe { record.Event.KeyEvent };
            let unicode = unsafe { key.uChar.UnicodeChar };
            Some(WindowsInputRecord::Key(WindowsKeyRecord {
                key_down: key.bKeyDown != 0,
                repeat_count: key.wRepeatCount,
                virtual_key_code: key.wVirtualKeyCode,
                virtual_scan_code: key.wVirtualScanCode,
                unicode,
                control_key_state: key.dwControlKeyState,
            }))
        }
        MOUSE_EVENT => {
            let mouse = unsafe { record.Event.MouseEvent };
            Some(WindowsInputRecord::Mouse(WindowsMouseRecord {
                x: mouse.dwMousePosition.X.max(0) as u16,
                y: mouse.dwMousePosition.Y.max(0) as u16,
                button_state: mouse.dwButtonState,
                control_key_state: mouse.dwControlKeyState,
                event_flags: mouse.dwEventFlags,
            }))
        }
        FOCUS_EVENT => {
            let focus = unsafe { record.Event.FocusEvent };
            Some(WindowsInputRecord::Focus(focus.bSetFocus != 0))
        }
        _ => None,
    }
}

#[cfg(windows)]
fn windows_input_trace_enabled() -> bool {
    std::env::var_os("HERDR_WINDOWS_INPUT_TRACE").is_some()
}

// ---------------------------------------------------------------------------
// Test harness adapters
// ---------------------------------------------------------------------------

#[cfg(all(test, windows))]
impl TestWindowsInput {
    pub(crate) fn key_in_layout(
        &mut self,
        record: crate::input::WindowsKeyRecord,
        layout: windows_sys::Win32::UI::Input::KeyboardAndMouse::HKL,
    ) -> Vec<crate::protocol::ClientInputEvent> {
        let oem_char = (is_oem_virtual_key(record.virtual_key_code) && record.unicode == 0)
            .then(|| {
                crate::platform::resolve_base_printable_key_in_layout(
                    record.virtual_key_code,
                    record.virtual_scan_code,
                    layout,
                )
            })
            .flatten();
        self.0
            .mapper
            .translate_key_with_oem_char(record, oem_char)
            .into_iter()
            .flat_map(|item| self.0.pump.process(item))
            .collect()
    }

    pub(crate) fn idle(&mut self) -> Vec<crate::protocol::ClientInputEvent> {
        self.0.idle()
    }
}

#[cfg(test)]
impl WindowsInputTranslator {
    fn translate(&mut self, record: WindowsInputRecord) -> Vec<crate::protocol::ClientInputEvent> {
        let mut events = Vec::new();
        for item in self.mapper.translate(record) {
            events.extend(self.pump.process(item));
        }
        events
    }

    fn idle(&mut self) -> Vec<crate::protocol::ClientInputEvent> {
        let mut events = Vec::new();
        for item in self.mapper.idle() {
            events.extend(self.pump.process(item));
        }
        events.extend(self.pump.idle());
        events
    }
}
