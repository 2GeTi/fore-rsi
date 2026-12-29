//! Timed cross-platform handshake framing, protocol negotiation, and geometry bounds.
//!
//! Converts an untrusted initial [`ClientMessage`] into a validated
//! [`NegotiatedClient`] enum (or writes the exact protocol-appropriate rejection
//! frame before closing). Enforces [`HANDSHAKE_TIMEOUT`] natively on Unix and
//! via `PeekNamedPipe` deadline polling on Windows when named-pipe receive
//! timeouts report `ErrorKind::Unsupported`.

use std::io;
use std::sync::atomic::AtomicBool;
#[cfg(windows)]
use std::sync::atomic::Ordering;
use std::time::Duration;

use interprocess::local_socket::traits::Stream as _;
use tracing::{debug, warn};

use crate::ipc::LocalStream;
use crate::protocol::endpoint::{
    EndpointClientHello, EndpointServerWelcome, ENDPOINT_HELLO_KIND, ENDPOINT_PROTOCOL_GENERATION,
    ENDPOINT_WELCOME_KIND,
};
use crate::protocol::{
    self, ClientMessage, ClientSurfaceSize, RenderEncoding, ServerMessage, MAX_FRAME_SIZE,
    PROTOCOL_VERSION,
};

use super::inbound::ReadSessionMode;
use super::{ClientWriter, ServerEvent};

/// Minimum accepted attached client size.
///
/// Narrow observers must be allowed to drive narrow renders, otherwise the
/// server wraps pane content against a wider width and the client sees the
/// right edge clipped.
pub(super) const MIN_CLIENT_COLS: u16 = 1;
pub(super) const MIN_CLIENT_ROWS: u16 = 1;

/// How long to wait for a client handshake before closing the connection.
/// Set to 4 seconds (rather than 5) to guarantee the connection is closed
/// within the 5-second deadline, even with OS timer slack, thread scheduling,
/// and cleanup overhead.
pub(super) const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(4);

pub(super) const MAX_CLIENT_SHELL_DIMENSION: u16 = 4096;
const MAX_CLIENT_SHELL_CELLS: u32 = 1_000_000;
pub(super) const MAX_CLIENT_CELL_SIZE_PX: u32 = 4096;

/// Clamp client-reported terminal dimensions to a minimum viable size.
pub(super) fn clamp_terminal_size(cols: u16, rows: u16) -> (u16, u16) {
    (cols.max(MIN_CLIENT_COLS), rows.max(MIN_CLIENT_ROWS))
}

/// Validates client-shell surface and cell pixel dimensions against safe limits.
pub(super) fn client_shell_geometry_error(
    surface_size: ClientSurfaceSize,
    cell_width_px: u32,
    cell_height_px: u32,
) -> Option<&'static str> {
    if surface_size.cols == 0 || surface_size.rows == 0 {
        return Some("client shell requires a non-empty pane surface");
    }
    if surface_size.cols > MAX_CLIENT_SHELL_DIMENSION
        || surface_size.rows > MAX_CLIENT_SHELL_DIMENSION
        || u32::from(surface_size.cols) * u32::from(surface_size.rows) > MAX_CLIENT_SHELL_CELLS
    {
        return Some("client shell pane surface exceeds the safe geometry limit");
    }
    if cell_width_px > MAX_CLIENT_CELL_SIZE_PX || cell_height_px > MAX_CLIENT_CELL_SIZE_PX {
        return Some("client shell cell pixel size exceeds the safe geometry limit");
    }
    None
}

/// Validated direct-terminal client handshake parameters.
pub(super) struct TerminalHandshake {
    cols: u16,
    rows: u16,
    cell_width_px: u32,
    cell_height_px: u32,
    pixel_mouse: bool,
}

/// Typed outcome of a successful handshake.
///
/// Encoding the protocol track as a sum type ensures direct-terminal and
/// client-shell connections cannot mix welcome formats, registration events, or
/// endpoint control writers.
pub(super) enum NegotiatedClient {
    Terminal(TerminalHandshake),
    ClientShell(Box<EndpointClientHello>),
}

impl NegotiatedClient {
    /// Builds the wire `Welcome` or `EndpointControl(endpoint.welcome.v1)` reply.
    pub(super) fn welcome_message(&self) -> io::Result<ServerMessage> {
        match self {
            Self::Terminal(_) => Ok(ServerMessage::Welcome {
                version: PROTOCOL_VERSION,
                encoding: RenderEncoding::TerminalAnsi,
                error: None,
            }),
            Self::ClientShell(_) => {
                let welcome = EndpointServerWelcome::compatible(
                    crate::server::client_io::commands::supported_client_shell_method_names()
                        .iter()
                        .map(|method| (*method).to_owned())
                        .collect(),
                );
                Ok(ServerMessage::EndpointControl {
                    kind: ENDPOINT_WELCOME_KIND.into(),
                    data: serde_json::to_string(&welcome).map_err(io::Error::other)?,
                })
            }
        }
    }

    /// Converts the negotiated handshake into its registration event and read-loop mode.
    pub(super) fn into_session(
        self,
        client_id: u64,
        writer: ClientWriter,
    ) -> (ServerEvent, ReadSessionMode) {
        match self {
            Self::Terminal(handshake) => (
                ServerEvent::ClientConnected {
                    client_id,
                    cols: handshake.cols,
                    rows: handshake.rows,
                    cell_width_px: handshake.cell_width_px,
                    cell_height_px: handshake.cell_height_px,
                    pixel_mouse: handshake.pixel_mouse,
                    writer,
                },
                ReadSessionMode::Terminal,
            ),
            Self::ClientShell(hello) => {
                let control_writer = writer.control.clone();
                (
                    ServerEvent::ClientShellConnected {
                        client_id,
                        surface_cols: hello.surface_size.cols,
                        surface_rows: hello.surface_size.rows,
                        cell_width_px: hello.cell_width_px,
                        cell_height_px: hello.cell_height_px,
                        pixel_mouse: hello.pixel_mouse,
                        direct_graphics: hello.direct_graphics,
                        endpoint_keybindings: hello.endpoint_keybindings,
                        mouse_capture: hello.mouse_capture,
                        surface_active: hello.surface_active,
                        surface_reuse: hello.surface_reuse,
                        surface_delta: hello.surface_delta,
                        surface_scroll: hello.surface_scroll,
                        writer,
                    },
                    ReadSessionMode::ClientShell { control_writer },
                )
            }
        }
    }
}

enum HandshakeRejection {
    Terminal {
        encoding: RenderEncoding,
        reason: String,
    },
    Endpoint {
        code: &'static str,
        message: String,
    },
}

impl HandshakeRejection {
    fn write_to(&self, stream: &mut LocalStream) {
        let response = match self {
            Self::Terminal { encoding, reason } => ServerMessage::Welcome {
                version: PROTOCOL_VERSION,
                encoding: *encoding,
                error: Some(reason.clone()),
            },
            Self::Endpoint { code, message } => {
                let welcome = EndpointServerWelcome::incompatible(code, message.clone());
                ServerMessage::EndpointControl {
                    kind: ENDPOINT_WELCOME_KIND.into(),
                    data: serde_json::to_string(&welcome).unwrap_or_else(|_| "{}".into()),
                }
            }
        };
        let _ = protocol::write_message(stream, &response);
    }
}

/// Reads and validates the client's first handshake frame within [`HANDSHAKE_TIMEOUT`].
///
/// Returns `Ok(Some(negotiated))` on a valid handshake, `Ok(None)` when the
/// client closed, timed out, sent an oversized/malformed frame, or failed
/// version/codec/geometry negotiation (after writing any protocol rejection),
/// and `Err(err)` only on OS socket configuration errors.
pub(super) fn read_and_negotiate(
    stream: &mut LocalStream,
    client_id: u64,
    should_quit: &AtomicBool,
) -> io::Result<Option<NegotiatedClient>> {
    let hello = match read_handshake_message(stream, client_id, should_quit)? {
        Ok(msg) => msg,
        Err(protocol::FramingError::UnexpectedEof) => {
            debug!(client_id, "client disconnected before handshake");
            return Ok(None);
        }
        Err(protocol::FramingError::Oversized { claimed, max }) => {
            warn!(client_id, claimed, max, "oversized handshake from client");
            return Ok(None);
        }
        Err(err) => {
            debug!(client_id, err = %err, "failed to read client hello");
            return Ok(None);
        }
    };

    match negotiate_handshake(hello, client_id) {
        Ok(negotiated) => Ok(Some(negotiated)),
        Err(rejection) => {
            rejection.write_to(stream);
            Ok(None)
        }
    }
}

/// Clears the receive timeout configured during handshake before entering the read loop.
pub(super) fn clear_recv_timeout(stream: &LocalStream, client_id: u64) -> io::Result<()> {
    set_client_recv_timeout(
        stream,
        None,
        "failed to clear client handshake read timeout",
        client_id,
    )
    .map(|_| ())
}

fn negotiate_handshake(
    hello: ClientMessage,
    client_id: u64,
) -> Result<NegotiatedClient, HandshakeRejection> {
    match hello {
        ClientMessage::TerminalHello {
            version,
            cols,
            rows,
            cell_width_px,
            cell_height_px,
            pixel_mouse,
        } => {
            if let protocol::VersionCheck::Incompatible(reason) =
                protocol::check_client_version(version)
            {
                return Err(HandshakeRejection::Terminal {
                    encoding: RenderEncoding::TerminalAnsi,
                    reason,
                });
            }
            let (cols, rows) = clamp_terminal_size(cols, rows);
            Ok(NegotiatedClient::Terminal(TerminalHandshake {
                cols,
                rows,
                cell_width_px,
                cell_height_px,
                pixel_mouse,
            }))
        }
        ClientMessage::EndpointControl { kind, data } if kind == ENDPOINT_HELLO_KIND => {
            let hello: EndpointClientHello =
                serde_json::from_str(&data).map_err(|error| HandshakeRejection::Endpoint {
                    code: "invalid_hello",
                    message: format!("invalid endpoint hello: {error}"),
                })?;
            if hello.generation != ENDPOINT_PROTOCOL_GENERATION {
                return Err(HandshakeRejection::Endpoint {
                    code: "unsupported_generation",
                    message: format!(
                        "endpoint generation {} is unsupported; this server supports generation {ENDPOINT_PROTOCOL_GENERATION}",
                        hello.generation
                    ),
                });
            }
            if !hello.supports_required_codecs() {
                return Err(HandshakeRejection::Endpoint {
                    code: "no_common_core",
                    message: "client and server have no compatible endpoint core codecs".to_owned(),
                });
            }
            if let Some(reason) = client_shell_geometry_error(
                hello.surface_size,
                hello.cell_width_px,
                hello.cell_height_px,
            ) {
                return Err(HandshakeRejection::Endpoint {
                    code: "invalid_surface",
                    message: reason.to_owned(),
                });
            }
            Ok(NegotiatedClient::ClientShell(Box::new(hello)))
        }
        ClientMessage::ClientShellHello { .. } => Err(HandshakeRejection::Terminal {
            encoding: RenderEncoding::SemanticFrame,
            reason: "this client predates the stable endpoint protocol; upgrade the Herdr client"
                .to_owned(),
        }),
        _ => {
            debug!(client_id, "first message was not a handshake, closing");
            Err(HandshakeRejection::Terminal {
                encoding: RenderEncoding::SemanticFrame,
                reason: "expected TerminalHello or ClientShellHello as first message".to_owned(),
            })
        }
    }
}

fn read_handshake_message(
    stream: &mut LocalStream,
    client_id: u64,
    should_quit: &AtomicBool,
) -> io::Result<Result<ClientMessage, protocol::FramingError>> {
    let native_timeout_set = set_client_recv_timeout(
        stream,
        Some(HANDSHAKE_TIMEOUT),
        "client handshake read timeout unavailable",
        client_id,
    )?;

    // Enforce HANDSHAKE_TIMEOUT via PeekNamedPipe polling when Windows named
    // pipes report `Unsupported` for native socket receive timeouts.
    #[cfg(windows)]
    if !native_timeout_set {
        let mut timed_reader = DeadlineLocalStreamReader {
            stream,
            deadline: std::time::Instant::now() + HANDSHAKE_TIMEOUT,
            should_quit,
        };
        return Ok(protocol::read_message(&mut timed_reader, MAX_FRAME_SIZE));
    }

    #[cfg(not(windows))]
    let _ = (native_timeout_set, should_quit);

    Ok(protocol::read_message(stream, MAX_FRAME_SIZE))
}

#[cfg(windows)]
fn set_client_recv_timeout(
    stream: &LocalStream,
    timeout: Option<Duration>,
    context: &'static str,
    client_id: u64,
) -> io::Result<bool> {
    match stream.set_recv_timeout(timeout) {
        Ok(()) => Ok(true),
        Err(err) if err.kind() == io::ErrorKind::Unsupported => {
            debug!(client_id, err = %err, context, "client socket receive timeout unavailable");
            Ok(false)
        }
        Err(err) => Err(err),
    }
}

#[cfg(not(windows))]
fn set_client_recv_timeout(
    stream: &LocalStream,
    timeout: Option<Duration>,
    _context: &'static str,
    _client_id: u64,
) -> io::Result<bool> {
    stream.set_recv_timeout(timeout)?;
    Ok(true)
}

#[cfg(windows)]
struct DeadlineLocalStreamReader<'a> {
    stream: &'a mut LocalStream,
    deadline: std::time::Instant,
    should_quit: &'a AtomicBool,
}

#[cfg(windows)]
impl io::Read for DeadlineLocalStreamReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        loop {
            if self.should_quit.load(Ordering::Acquire) {
                return Err(io::Error::new(
                    io::ErrorKind::ConnectionAborted,
                    "server shutting down during client handshake",
                ));
            }
            match crate::ipc::poll_local_stream_read_count(self.stream, buf)? {
                crate::ipc::LocalStreamReadCount::Data(read) => return Ok(read),
                crate::ipc::LocalStreamReadCount::Closed => return Ok(0),
                crate::ipc::LocalStreamReadCount::Pending => {
                    let Some(remaining) = self
                        .deadline
                        .checked_duration_since(std::time::Instant::now())
                    else {
                        return Err(io::Error::new(
                            io::ErrorKind::TimedOut,
                            "client handshake timed out",
                        ));
                    };
                    crate::ipc::wait_local_stream_readable(self.stream, remaining)?;
                }
            }
        }
    }
}
