//! Post-handshake client read loop, inbound message validation, and observer stream setup.
//!
//! Reads framed [`ClientMessage`] values from the local stream, enforces input
//! batch and payload limits, answers registered endpoint health pings directly
//! on the control lane, configures Unix observer send timeouts without breaking
//! blocking reads, and forwards typed [`ServerEvent`] values to `HeadlessServer`.

use std::io;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
#[cfg(unix)]
use std::time::Duration;

#[cfg(unix)]
use interprocess::local_socket::traits::Stream as _;
use tokio::sync::mpsc;
use tracing::{debug, warn};

use crate::ipc::LocalStream;
use crate::protocol::{
    self, ClientHostThemeUpdate, ClientMessage, ClientMouseKind, ClientPaneInputEvent,
    ServerMessage, MAX_CLIPBOARD_IMAGE_PAYLOAD, MAX_GRAPHICS_FRAME_SIZE,
};
use crate::server::client_io::commands;

use super::handshake::{clamp_terminal_size, client_shell_geometry_error};
use super::writer::ClientControlWriter;
use super::ServerEvent;

#[cfg(unix)]
const OBSERVER_WRITE_TIMEOUT: Duration = Duration::from_secs(30);

/// Maximum input payload size (bytes) for a single `ClientMessage::Input` or
/// structured semantic input batch.
pub(super) const MAX_INPUT_PAYLOAD: usize = 1024 * 1024; // 1 MB

/// Maximum expanded structured input events accepted in one client message.
pub(super) const MAX_INPUT_EVENT_BATCH: usize = 4096;

/// Maximum palette entries in a single host terminal theme update.
const MAX_HOST_THEME_PALETTE_COLORS: usize = 256;

/// Negotiated session role carried into the post-handshake read loop.
///
/// Only generation-1 client-shell connections own a control writer for in-band
/// endpoint health pongs; direct-terminal connections cannot construct one.
pub(super) enum ReadSessionMode {
    Terminal,
    ClientShell { control_writer: ClientControlWriter },
}

enum InboundAction {
    Forward(ServerEvent),
    Ignore,
    Detach,
    Disconnect,
    StopQuietly,
    #[cfg(unix)]
    Fatal(io::Error),
}

#[derive(serde::Deserialize)]
struct EndpointRequestHead {
    id: String,
    method: String,
}

pub(super) enum DecodedEndpointRequest {
    Dispatch(Box<crate::api::types::Request>),
    Error {
        request_id: String,
        code: &'static str,
        message: String,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum InputEventLimit {
    WithinLimits,
    TooManyEvents,
    PasteTooLarge { size: usize },
    InputPayloadTooLarge { size: usize },
}

/// Runs the blocking client read loop until detach, disconnect, fatal stream
/// error, main-loop shutdown, or server quit.
///
/// On Unix, reads go through `ClientStreamReader` so switching the shared
/// socket to nonblocking mode for `ObserveTerminal` write timeouts preserves
/// blocking partial-frame reassembly without busy polling.
pub(super) fn run_read_loop(
    mut stream: LocalStream,
    client_id: u64,
    session_mode: ReadSessionMode,
    server_event_tx: &mpsc::Sender<ServerEvent>,
    should_quit: &Arc<AtomicBool>,
) -> io::Result<()> {
    while !should_quit.load(Ordering::Acquire) {
        let message = match read_client_message(&mut stream) {
            Ok(msg) => msg,
            Err(protocol::FramingError::UnexpectedEof) => {
                let _ =
                    server_event_tx.blocking_send(ServerEvent::ClientDisconnected { client_id });
                break;
            }
            Err(protocol::FramingError::Oversized { claimed, max }) => {
                warn!(
                    client_id,
                    claimed, max, "oversized message from client, closing"
                );
                let _ =
                    server_event_tx.blocking_send(ServerEvent::ClientDisconnected { client_id });
                break;
            }
            Err(err) => {
                debug!(client_id, err = %err, "client read error, closing");
                let _ =
                    server_event_tx.blocking_send(ServerEvent::ClientDisconnected { client_id });
                break;
            }
        };

        match handle_client_message(message, client_id, &stream, &session_mode) {
            InboundAction::Forward(event) => {
                if server_event_tx.blocking_send(event).is_err() {
                    break;
                }
            }
            InboundAction::Ignore => {}
            InboundAction::Detach => {
                let _ = server_event_tx.blocking_send(ServerEvent::ClientDetach { client_id });
                break;
            }
            InboundAction::Disconnect => {
                let _ =
                    server_event_tx.blocking_send(ServerEvent::ClientDisconnected { client_id });
                break;
            }
            InboundAction::StopQuietly => break,
            #[cfg(unix)]
            InboundAction::Fatal(err) => {
                let _ = crate::platform::shutdown_client_stream(&stream);
                let _ =
                    server_event_tx.blocking_send(ServerEvent::ClientDisconnected { client_id });
                return Err(err);
            }
        }
    }

    debug!(client_id, "client read thread exiting");
    Ok(())
}

fn read_client_message(stream: &mut LocalStream) -> Result<ClientMessage, protocol::FramingError> {
    #[cfg(unix)]
    {
        protocol::read_message(
            &mut crate::platform::ClientStreamReader(stream),
            MAX_GRAPHICS_FRAME_SIZE,
        )
    }
    #[cfg(windows)]
    {
        protocol::read_message(stream, MAX_GRAPHICS_FRAME_SIZE)
    }
}

fn handle_client_message(
    msg: ClientMessage,
    client_id: u64,
    stream: &LocalStream,
    session_mode: &ReadSessionMode,
) -> InboundAction {
    match msg {
        ClientMessage::Input { data } => {
            if data.len() > MAX_INPUT_PAYLOAD {
                if crate::input::raw_input::is_complete_text_bracketed_paste(&data) {
                    warn!(
                        client_id,
                        size = data.len(),
                        max = MAX_INPUT_PAYLOAD,
                        "oversized bracketed paste from client, rejecting"
                    );
                    InboundAction::Forward(ServerEvent::ClientPasteRejected {
                        client_id,
                        size: data.len(),
                        max: MAX_INPUT_PAYLOAD,
                    })
                } else {
                    warn!(
                        client_id,
                        size = data.len(),
                        "oversized input from client, closing"
                    );
                    InboundAction::Disconnect
                }
            } else {
                InboundAction::Forward(ServerEvent::ClientInput { client_id, data })
            }
        }
        ClientMessage::ObserveTerminal { target } => {
            #[cfg(unix)]
            if let Err(err) = configure_unix_observer_stream(stream) {
                return InboundAction::Fatal(err);
            }
            #[cfg(not(unix))]
            let _ = stream;
            InboundAction::Forward(ServerEvent::ClientObserveTerminal { client_id, target })
        }
        ClientMessage::ControlTerminal { target, takeover } => {
            InboundAction::Forward(ServerEvent::ClientControlTerminal {
                client_id,
                target,
                takeover,
            })
        }
        ClientMessage::GraphicsTransmissionResult {
            transfer_id,
            image_id,
            success,
        } => InboundAction::Forward(ServerEvent::GraphicsTransmissionResult {
            client_id,
            transfer_id,
            image_id,
            success,
        }),
        ClientMessage::GraphicsTransmissionStarted {
            transfer_id,
            image_id,
        } => InboundAction::Forward(ServerEvent::GraphicsTransmissionStarted {
            client_id,
            transfer_id,
            image_id,
        }),
        ClientMessage::ClipboardImage {
            target,
            extension,
            data,
        } => {
            if data.len() > MAX_CLIPBOARD_IMAGE_PAYLOAD {
                warn!(
                    client_id,
                    size = data.len(),
                    "oversized clipboard image from client, closing"
                );
                InboundAction::Disconnect
            } else {
                InboundAction::Forward(ServerEvent::ClientClipboardImage {
                    client_id,
                    target,
                    extension,
                    data,
                })
            }
        }
        ClientMessage::Resize {
            cols,
            rows,
            cell_width_px,
            cell_height_px,
            pixel_mouse,
        } => {
            let (cols, rows) = clamp_terminal_size(cols, rows);
            InboundAction::Forward(ServerEvent::ClientResize {
                client_id,
                cols,
                rows,
                cell_width_px,
                cell_height_px,
                pixel_mouse,
            })
        }
        ClientMessage::ClientShellResize {
            cell_width_px,
            cell_height_px,
            surface_size,
            pixel_mouse,
        } => {
            if let Some(reason) =
                client_shell_geometry_error(surface_size, cell_width_px, cell_height_px)
            {
                warn!(client_id, %reason, "invalid client shell resize, closing");
                return InboundAction::Disconnect;
            }
            InboundAction::Forward(ServerEvent::ClientShellResize {
                client_id,
                surface_cols: surface_size.cols,
                surface_rows: surface_size.rows,
                cell_width_px,
                cell_height_px,
                pixel_mouse,
            })
        }
        ClientMessage::ClientShellHostTheme { update } => {
            if matches!(
                &update,
                ClientHostThemeUpdate::PaletteColors(colors)
                    if colors.len() > MAX_HOST_THEME_PALETTE_COLORS
            ) {
                warn!(client_id, "invalid client shell host theme update, closing");
                return InboundAction::Disconnect;
            }
            InboundAction::Forward(ServerEvent::ClientShellHostTheme { client_id, update })
        }
        ClientMessage::ClientShellFocus { focused } => {
            InboundAction::Forward(ServerEvent::ClientShellFocus { client_id, focused })
        }
        ClientMessage::ClientShellMouseCapture { enabled } => {
            InboundAction::Forward(ServerEvent::ClientShellMouseCapture { client_id, enabled })
        }
        ClientMessage::ClientShellPaneInput { pane_id, events } => {
            classify_pane_input_events(client_id, "targeted pane", events, |events| {
                ServerEvent::ClientShellPaneInput {
                    client_id,
                    pane_id,
                    events,
                }
            })
        }
        ClientMessage::ClientShellPopupInput {
            terminal_id,
            events,
        } => classify_pane_input_events(client_id, "popup", events, |events| {
            ServerEvent::ClientShellPopupInput {
                client_id,
                terminal_id,
                events,
            }
        }),
        ClientMessage::ClientShellEndpointRequest { boot_id, request } => {
            decode_endpoint_command_event(client_id, boot_id, &request)
        }
        ClientMessage::EndpointControl { kind, data }
            if kind == crate::protocol::endpoint::TERMINAL_ATTACH_INPUT_EVENTS_KIND =>
        {
            let Ok(events) = serde_json::from_str::<Vec<ClientPaneInputEvent>>(&data) else {
                warn!(
                    client_id,
                    "malformed direct-attach input event batch, closing"
                );
                return InboundAction::Disconnect;
            };
            classify_pane_input_events(client_id, "direct-attach", events, |events| {
                ServerEvent::TerminalAttachInputEvents { client_id, events }
            })
        }
        ClientMessage::EndpointControl { kind, data }
            if kind == crate::protocol::endpoint::PRESENTATION_EFFECTS_SYNC_KIND =>
        {
            InboundAction::Forward(ServerEvent::ClientShellPresentationSync {
                client_id,
                token: data,
            })
        }
        ClientMessage::EndpointControl { kind, data } => {
            let Some(response) = endpoint_health_response(&kind, data) else {
                debug!(client_id, %kind, "ignoring unknown endpoint control message");
                return InboundAction::Ignore;
            };
            let ReadSessionMode::ClientShell { control_writer } = session_mode else {
                return InboundAction::Ignore;
            };
            let mut framed = Vec::new();
            if protocol::write_message(&mut framed, &response).is_err()
                || control_writer.send(framed).is_err()
            {
                return InboundAction::StopQuietly;
            }
            InboundAction::Ignore
        }
        ClientMessage::Detach => InboundAction::Detach,
        ClientMessage::AttachTerminal {
            terminal_id,
            takeover,
        } => InboundAction::Forward(ServerEvent::ClientAttachTerminal {
            client_id,
            terminal_id,
            takeover,
        }),
        ClientMessage::AttachScroll {
            source,
            direction,
            lines,
            column,
            row,
            modifiers,
        } => InboundAction::Forward(ServerEvent::ClientAttachScroll {
            client_id,
            source,
            direction,
            lines,
            column,
            row,
            modifiers,
        }),
        ClientMessage::AttachMouse {
            kind,
            position,
            geometry,
            modifiers,
            lines,
        } => InboundAction::Forward(ServerEvent::ClientAttachMouse {
            client_id,
            kind,
            position,
            geometry,
            modifiers,
            lines,
        }),
        ClientMessage::TerminalHello { .. } | ClientMessage::ClientShellHello { .. } => {
            // Duplicate handshake — ignore.
            InboundAction::Ignore
        }
    }
}

#[cfg(unix)]
fn configure_unix_observer_stream(stream: &LocalStream) -> io::Result<()> {
    // macOS Unix sockets can block even with per-send MSG_DONTWAIT.
    // ClientStreamReader preserves blocking reads on the shared socket.
    stream.set_send_timeout(Some(OBSERVER_WRITE_TIMEOUT))?;
    stream.set_nonblocking(true)
}

pub(super) fn endpoint_health_response(kind: &str, data: String) -> Option<ServerMessage> {
    (kind == crate::protocol::endpoint::HEALTH_PING_KIND).then(|| ServerMessage::EndpointControl {
        kind: crate::protocol::endpoint::HEALTH_PONG_KIND.into(),
        data,
    })
}

pub(super) fn decode_endpoint_request(request: &str) -> serde_json::Result<DecodedEndpointRequest> {
    let head = serde_json::from_str::<EndpointRequestHead>(request)?;
    if !commands::supports_client_shell_method_name(&head.method) {
        return Ok(DecodedEndpointRequest::Error {
            request_id: head.id,
            code: "unsupported_method",
            message: format!("method {:?} is not available on this machine", head.method),
        });
    }
    Ok(
        match serde_json::from_str::<crate::api::types::Request>(request) {
            Ok(request) => DecodedEndpointRequest::Dispatch(Box::new(request)),
            Err(error) => DecodedEndpointRequest::Error {
                request_id: head.id,
                code: "invalid_request",
                message: format!("invalid endpoint request: {error}"),
            },
        },
    )
}

fn decode_endpoint_command_event(client_id: u64, boot_id: String, request: &str) -> InboundAction {
    if boot_id.len() > commands::MAX_ENDPOINT_BOOT_ID_BYTES
        || request.len() > commands::MAX_ENDPOINT_COMMAND_BYTES
    {
        warn!(
            client_id,
            boot_id_size = boot_id.len(),
            request_size = request.len(),
            "oversized client shell endpoint command, closing"
        );
        return InboundAction::Disconnect;
    }

    let decoded = match decode_endpoint_request(request) {
        Ok(decoded) => decoded,
        Err(error) => {
            warn!(client_id, %error, "invalid endpoint request envelope, closing");
            return InboundAction::Disconnect;
        }
    };

    let request_id = match &decoded {
        DecodedEndpointRequest::Dispatch(request) => request.id.as_str(),
        DecodedEndpointRequest::Error { request_id, .. } => request_id,
    };
    if request_id.len() > commands::MAX_ENDPOINT_REQUEST_ID_BYTES {
        warn!(
            client_id,
            "oversized client shell endpoint request id, closing"
        );
        return InboundAction::Disconnect;
    }

    let event = match decoded {
        DecodedEndpointRequest::Dispatch(request) => ServerEvent::ClientShellEndpointRequest {
            client_id,
            boot_id,
            request,
        },
        DecodedEndpointRequest::Error {
            request_id,
            code,
            message,
        } => ServerEvent::ClientShellEndpointRequestError {
            client_id,
            boot_id,
            request_id,
            code,
            message,
        },
    };
    InboundAction::Forward(event)
}

fn classify_pane_input_events(
    client_id: u64,
    context: &'static str,
    events: Vec<ClientPaneInputEvent>,
    build_event: impl FnOnce(Vec<ClientPaneInputEvent>) -> ServerEvent,
) -> InboundAction {
    match pane_input_event_limit(&events) {
        InputEventLimit::WithinLimits => InboundAction::Forward(build_event(events)),
        InputEventLimit::TooManyEvents => {
            warn!(
                client_id,
                count = events.len(),
                context,
                "oversized input event batch, closing"
            );
            InboundAction::Disconnect
        }
        InputEventLimit::PasteTooLarge { size } => {
            warn!(
                client_id,
                size,
                max = MAX_INPUT_PAYLOAD,
                context,
                "oversized paste input, rejecting"
            );
            InboundAction::Forward(ServerEvent::ClientPasteRejected {
                client_id,
                size,
                max: MAX_INPUT_PAYLOAD,
            })
        }
        InputEventLimit::InputPayloadTooLarge { size } => {
            warn!(
                client_id,
                size,
                max = MAX_INPUT_PAYLOAD,
                context,
                "oversized input payload, closing"
            );
            InboundAction::Disconnect
        }
    }
}

pub(super) fn pane_input_event_limit(events: &[ClientPaneInputEvent]) -> InputEventLimit {
    let mut expanded_events = 0usize;
    let mut paste_bytes = 0usize;
    let mut input_bytes = 0usize;
    for event in events {
        expanded_events = expanded_events.saturating_add(match event {
            ClientPaneInputEvent::Key { repeat_count, .. } => usize::from((*repeat_count).max(1)),
            ClientPaneInputEvent::Mouse {
                kind: ClientMouseKind::ScrollUp | ClientMouseKind::ScrollDown,
                lines,
                ..
            } => usize::from((*lines).max(1)),
            ClientPaneInputEvent::TextCommit(_)
            | ClientPaneInputEvent::Mouse { .. }
            | ClientPaneInputEvent::Paste(_) => 1,
        });
        match event {
            ClientPaneInputEvent::Key {
                repeat_count,
                generated_text,
                ..
            } => {
                if let Some(text) = generated_text {
                    input_bytes = input_bytes.saturating_add(
                        text.len()
                            .saturating_mul(usize::from((*repeat_count).max(1))),
                    );
                }
            }
            ClientPaneInputEvent::TextCommit(text) => {
                input_bytes = input_bytes.saturating_add(text.len());
            }
            ClientPaneInputEvent::Mouse { .. } => {}
            ClientPaneInputEvent::Paste(text) => {
                paste_bytes = paste_bytes.saturating_add(text.len());
            }
        }
    }

    if expanded_events > MAX_INPUT_EVENT_BATCH {
        return InputEventLimit::TooManyEvents;
    }

    let payload_bytes = paste_bytes.saturating_add(input_bytes);
    if payload_bytes <= MAX_INPUT_PAYLOAD {
        InputEventLimit::WithinLimits
    } else if input_bytes == 0 {
        InputEventLimit::PasteTooLarge {
            size: payload_bytes,
        }
    } else {
        InputEventLimit::InputPayloadTooLarge {
            size: payload_bytes,
        }
    }
}
