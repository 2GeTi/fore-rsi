//! Blocking client socket transport for the headless server.
//!
//! Organizes the thin-client connection lifecycle into orthogonal single-owner modules:
//! - [`handshake`]: timed cross-platform handshake read, protocol/geometry validation, and typed session negotiation
//! - [`writer`]: prioritized three-lane outbound backpressure queue, RAII sender leases, and writer thread loop
//! - [`inbound`]: post-handshake frame read loop, input-batch limits, endpoint request decoding, and observer stream setup
//!
//! Connection lifecycle:
//! ```text
//! accept --> blocking handshake (4 s deadline; Windows PeekNamedPipe fallback)
//!        --> welcome frame --> clear handshake timeout
//!        --> spawn writer thread (exclusive ClientWriterReceiver closes queue on drop)
//!        --> register ServerEvent::Client[Shell]Connected (strictly before read loop)
//!        --> inbound read loop (Unix ClientStreamReader + 30 s observer write timeout)
//!        [quit / registration failed] --> queue ServerShutdown --> drop handles --> clean exit
//!        [detach / disconnect / error] --> notify main loop --> drop stream & leases
//! ```

mod handshake;
mod inbound;
#[cfg(test)]
mod tests;
mod writer;

use std::io;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use interprocess::local_socket::traits::Stream as _;
use interprocess::TryClone as _;
use tokio::sync::mpsc;

use crate::ipc::LocalStream;
use crate::protocol::{self, AttachScrollDirection, AttachScrollSource, ClientPaneInputEvent};

pub(crate) use writer::ClientWriter;

/// Internal event sent from client transport threads to the main event loop.
#[derive(Debug)]
pub(crate) enum ServerEvent {
    /// A new client completed the handshake.
    ClientConnected {
        client_id: u64,
        cols: u16,
        rows: u16,
        cell_width_px: u32,
        cell_height_px: u32,
        pixel_mouse: bool,
        writer: ClientWriter,
    },
    /// A client-owned shell completed its dedicated handshake.
    ClientShellConnected {
        client_id: u64,
        surface_cols: u16,
        surface_rows: u16,
        cell_width_px: u32,
        cell_height_px: u32,
        pixel_mouse: bool,
        direct_graphics: bool,
        endpoint_keybindings: bool,
        mouse_capture: bool,
        surface_active: bool,
        surface_reuse: bool,
        surface_delta: bool,
        surface_scroll: bool,
        writer: ClientWriter,
    },
    /// A client sent an input message.
    ClientInput { client_id: u64, data: Vec<u8> },
    /// A client reported the one armed Kitty regular-file response.
    GraphicsTransmissionResult {
        client_id: u64,
        transfer_id: u64,
        image_id: u32,
        success: bool,
    },
    GraphicsTransmissionStarted {
        client_id: u64,
        transfer_id: u64,
        image_id: u32,
    },
    /// A fully decoded interactive paste exceeded the text-input limit.
    ClientPasteRejected {
        client_id: u64,
        size: usize,
        max: usize,
    },
    /// A client sent local clipboard image bytes to paste into a remote pane.
    ClientClipboardImage {
        client_id: u64,
        target: crate::protocol::ClientClipboardImageTarget,
        extension: String,
        data: Vec<u8>,
    },
    /// A client requested direct attach to one terminal.
    ClientAttachTerminal {
        client_id: u64,
        terminal_id: String,
        takeover: bool,
    },
    /// A client requested read-only observation of one terminal.
    ClientObserveTerminal { client_id: u64, target: String },
    /// A client requested writable control of one terminal.
    ClientControlTerminal {
        client_id: u64,
        target: String,
        takeover: bool,
    },
    /// A direct terminal attach client requested scrollback movement.
    ClientAttachScroll {
        client_id: u64,
        source: AttachScrollSource,
        direction: AttachScrollDirection,
        lines: u16,
        column: Option<u16>,
        row: Option<u16>,
        modifiers: u8,
    },
    /// A direct terminal attach client delivered one structured mouse event.
    ClientAttachMouse {
        client_id: u64,
        kind: crate::protocol::ClientMouseKind,
        position: crate::protocol::ClientMousePosition,
        geometry: Option<crate::protocol::ClientMouseGeometry>,
        modifiers: u8,
        lines: u16,
    },
    /// A client sent a resize message.
    ClientResize {
        client_id: u64,
        cols: u16,
        rows: u16,
        cell_width_px: u32,
        cell_height_px: u32,
        pixel_mouse: bool,
    },
    /// A client-owned shell recomputed its pane viewport.
    ClientShellResize {
        client_id: u64,
        surface_cols: u16,
        surface_rows: u16,
        cell_width_px: u32,
        cell_height_px: u32,
        pixel_mouse: bool,
    },
    /// A client-owned shell delivered semantic input to one stable pane target.
    ClientShellPaneInput {
        client_id: u64,
        pane_id: String,
        events: Vec<ClientPaneInputEvent>,
    },
    /// A client-owned shell delivered semantic input to its active popup terminal.
    ClientShellPopupInput {
        client_id: u64,
        terminal_id: String,
        events: Vec<ClientPaneInputEvent>,
    },
    /// A direct-attach client delivered semantic pane input events for its attached terminal.
    TerminalAttachInputEvents {
        client_id: u64,
        events: Vec<ClientPaneInputEvent>,
    },
    /// A client-owned shell published one host terminal theme observation.
    ClientShellHostTheme {
        client_id: u64,
        update: crate::protocol::ClientHostThemeUpdate,
    },
    /// A client-owned shell reported whether its outer terminal has focus.
    ClientShellFocus { client_id: u64, focused: bool },
    /// A client-owned shell updated its local mouse-capture preference.
    ClientShellMouseCapture { client_id: u64, enabled: bool },
    /// The committed shell asks the server to replay presentation effects before input resumes.
    ClientShellPresentationSync { client_id: u64, token: String },
    /// A client-owned shell invoked one endpoint operation through this connection.
    ClientShellEndpointRequest {
        client_id: u64,
        boot_id: String,
        request: Box<crate::api::types::Request>,
    },
    /// A well-framed endpoint request could not be dispatched by this server.
    ClientShellEndpointRequestError {
        client_id: u64,
        boot_id: String,
        request_id: String,
        code: &'static str,
        message: String,
    },
    /// One chunk of a deferred endpoint operation's final response is ready.
    ClientShellEndpointResponseChunkReady {
        client_id: u64,
        boot_id: String,
        request_id: String,
        final_chunk: bool,
        data: Vec<u8>,
    },
    /// A client detached gracefully.
    ClientDetach { client_id: u64 },
    /// A client connection was lost.
    ClientDisconnected { client_id: u64 },
    /// A client writer drained its render slot and can accept another render.
    ClientWriterDrained { client_id: u64 },
    /// Ctrl+C or external shutdown signal received.
    QuitSignal,
}

/// Runs the blocking handshake, spawns the client writer thread, registers the
/// connection with `HeadlessServer`, and drives the inbound read loop.
///
/// Called on a dedicated `herdr-client-conn` thread spawned by `accept` (Unix)
/// or `spawn_windows_client_accept_thread` (Windows).
///
/// Failure and teardown invariants:
/// - Handshake failures write any protocol rejection before returning `Ok(())`.
/// - If writer thread creation fails, the exclusive `ClientWriterReceiver` drops
///   immediately and marks the queue closed.
/// - Registration via `server_event_tx.blocking_send` completes before entering
///   the read loop so health pings and detach events never overtake registration.
/// - If the server shuts down or drops `server_event_rx` before registration
///   completes, a `ServerShutdown` frame is queued and the function returns
///   immediately so all sender leases drop and the writer thread exits cleanly.
pub(crate) fn handle_client_handshake(
    mut stream: LocalStream,
    client_id: u64,
    server_event_tx: &mpsc::Sender<ServerEvent>,
    should_quit: &Arc<AtomicBool>,
) -> io::Result<()> {
    if should_quit.load(Ordering::Acquire) {
        return Ok(());
    }

    // Reset to blocking mode — the accept loop sets nonblocking but
    // the handshake thread needs blocking I/O for read_message/write_message.
    stream.set_nonblocking(false)?;

    let Some(negotiated) = handshake::read_and_negotiate(&mut stream, client_id, should_quit)?
    else {
        return Ok(());
    };

    if should_quit.load(Ordering::Acquire) {
        return Ok(());
    }

    let welcome = negotiated.welcome_message()?;
    protocol::write_message(&mut stream, &welcome).map_err(|e| io::Error::other(e.to_string()))?;
    handshake::clear_recv_timeout(&stream, client_id)?;

    let (writer, writer_rx) = writer::channel();
    let write_stream = stream.try_clone()?;
    let writer_event_tx = server_event_tx.clone();
    crate::thread_spawn::spawn_named("herdr-client-writer", move || {
        writer::run_writer_loop(write_stream, client_id, writer_rx, writer_event_tx);
    })?;

    if should_quit.load(Ordering::Acquire) {
        writer::send_shutdown_to_unregistered_client(&writer);
        return Ok(());
    }

    let (connected, session_mode) = negotiated.into_session(client_id, writer);
    if let Err(err) = server_event_tx.blocking_send(connected) {
        if let ServerEvent::ClientConnected { writer, .. }
        | ServerEvent::ClientShellConnected { writer, .. } = err.0
        {
            writer::send_shutdown_to_unregistered_client(&writer);
        }
        return Ok(());
    }

    inbound::run_read_loop(
        stream,
        client_id,
        session_mode,
        server_event_tx,
        should_quit,
    )
}
