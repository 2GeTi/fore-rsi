use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{SendError, TrySendError};
use std::sync::Arc;
use std::time::Duration;

use interprocess::local_socket::traits::Listener as _;
#[cfg(not(windows))]
use interprocess::local_socket::traits::Stream as _;
use interprocess::TryClone as _;
use tokio::sync::mpsc;

use crate::ipc::LocalStream;
use crate::protocol::endpoint::{
    EndpointClientHello, EndpointServerWelcome, ENDPOINT_HELLO_KIND, ENDPOINT_PROTOCOL_GENERATION,
    ENDPOINT_WELCOME_KIND,
};
use crate::protocol::{
    self, ClientMessage, ClientPaneInputEvent, RenderEncoding, ServerMessage, MAX_FRAME_SIZE,
    PROTOCOL_VERSION,
};

use super::handshake::{
    clamp_terminal_size, client_shell_geometry_error, HANDSHAKE_TIMEOUT, MAX_CLIENT_CELL_SIZE_PX,
    MAX_CLIENT_SHELL_DIMENSION, MIN_CLIENT_COLS, MIN_CLIENT_ROWS,
};
use super::inbound::{
    decode_endpoint_request, endpoint_health_response, pane_input_event_limit, run_read_loop,
    DecodedEndpointRequest, InputEventLimit, ReadSessionMode, MAX_INPUT_EVENT_BATCH,
    MAX_INPUT_PAYLOAD,
};
#[cfg(unix)]
use super::writer::write_framed_bytes;
use super::writer::{channel, run_writer_loop, ClientWriteItem};
use super::{handle_client_handshake, ServerEvent};

struct TestSocketPath(PathBuf);

impl Drop for TestSocketPath {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn unique_test_path(name: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let filename = format!("h{}-{nanos}.sock", std::process::id());
    #[cfg(unix)]
    {
        let _ = name;
        PathBuf::from("/tmp").join(filename)
    }
    #[cfg(windows)]
    {
        std::env::temp_dir().join(format!("herdr-{name}-{filename}"))
    }
}

fn local_stream_pair(name: &str) -> (LocalStream, LocalStream, TestSocketPath) {
    let path = unique_test_path(name);
    let _ = std::fs::remove_file(&path);
    let listener = crate::ipc::bind_local_listener(&path).unwrap();
    let client = crate::ipc::connect_local_stream(&path).unwrap();
    let server = listener.accept().unwrap();
    (client, server, TestSocketPath(path))
}

fn endpoint_hello(surface_cols: u16, surface_rows: u16) -> ClientMessage {
    let hello = EndpointClientHello {
        generation: ENDPOINT_PROTOCOL_GENERATION,
        cell_width_px: 8,
        cell_height_px: 16,
        surface_size: crate::protocol::ClientSurfaceSize {
            cols: surface_cols,
            rows: surface_rows,
        },
        pixel_mouse: true,
        direct_graphics: true,
        endpoint_keybindings: true,
        mouse_capture: true,
        surface_active: true,
        surface_reuse: false,
        surface_delta: false,
        surface_scroll: false,
        snapshot_codecs: vec![crate::protocol::endpoint::SNAPSHOT_CODEC_V1.into()],
        surface_codecs: vec![crate::protocol::endpoint::SURFACE_CODEC_V1.into()],
        input_codecs: vec![crate::protocol::endpoint::INPUT_CODEC_V1.into()],
        blob_codecs: vec![crate::protocol::endpoint::BLOB_CODEC_V1.into()],
    };
    ClientMessage::EndpointControl {
        kind: ENDPOINT_HELLO_KIND.into(),
        data: serde_json::to_string(&hello).unwrap(),
    }
}

fn endpoint_welcome(message: ServerMessage) -> EndpointServerWelcome {
    let ServerMessage::EndpointControl { kind, data } = message else {
        panic!("expected endpoint welcome");
    };
    assert_eq!(kind, ENDPOINT_WELCOME_KIND);
    serde_json::from_str(&data).unwrap()
}

fn recv_server_event(receiver: &mut mpsc::Receiver<ServerEvent>, context: &str) -> ServerEvent {
    let deadline = std::time::Instant::now() + Duration::from_secs(1);
    loop {
        match receiver.try_recv() {
            Ok(event) => return event,
            Err(mpsc::error::TryRecvError::Empty) if std::time::Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(1));
            }
            Err(err) => panic!("{context}: {err}"),
        }
    }
}

fn bracketed_paste_with_total_len(total_len: usize) -> Vec<u8> {
    const DELIMITER_BYTES: usize = b"\x1b[200~".len() + b"\x1b[201~".len();
    assert!(total_len >= DELIMITER_BYTES);
    let mut data = Vec::with_capacity(total_len);
    data.extend_from_slice(b"\x1b[200~");
    data.resize(total_len - b"\x1b[201~".len(), b'x');
    data.extend_from_slice(b"\x1b[201~");
    data
}

fn frame_server_message(message: &ServerMessage) -> Vec<u8> {
    let mut bytes = Vec::new();
    protocol::write_message(&mut bytes, message).expect("frame server message");
    bytes
}

fn spawn_terminal_read_loop(
    server_stream: LocalStream,
    client_id: u64,
    server_event_tx: mpsc::Sender<ServerEvent>,
    should_quit: Arc<AtomicBool>,
) -> std::thread::JoinHandle<std::io::Result<()>> {
    std::thread::spawn(move || {
        run_read_loop(
            server_stream,
            client_id,
            ReadSessionMode::Terminal,
            &server_event_tx,
            &should_quit,
        )
    })
}

#[test]
fn health_ping_echoes_a_pong_without_entering_server_state() {
    let pong =
        endpoint_health_response(crate::protocol::endpoint::HEALTH_PING_KIND, "probe".into())
            .unwrap();
    assert!(matches!(
        pong,
        ServerMessage::EndpointControl { kind, data }
            if kind == crate::protocol::endpoint::HEALTH_PONG_KIND && data == "probe"
    ));
    assert!(endpoint_health_response("future.control", String::new()).is_none());
}

#[test]
fn client_writer_queue_keeps_render_slot_bounded() {
    let (writer, _receiver) = channel();
    let first = frame_server_message(&ServerMessage::WindowTitle {
        title: Some("first".into()),
    });
    let second = frame_server_message(&ServerMessage::WindowTitle {
        title: Some("second".into()),
    });

    writer.render.try_send(first).expect("first render fits");
    assert!(matches!(
        writer.render.try_send(second),
        Err(TrySendError::Full(_))
    ));
}

#[test]
fn ordered_direct_follows_older_render_and_stays_bounded() {
    let (writer, receiver) = channel();
    writer.render.try_send(b"old".to_vec()).unwrap();
    writer.render.send_ordered(b"direct".to_vec()).unwrap();
    assert!(matches!(
        writer.render.send_ordered(b"second".to_vec()),
        Err(TrySendError::Full(_))
    ));
    writer.render.try_send(b"new".to_vec()).unwrap();

    for expected in [b"old".as_slice(), b"direct", b"new"] {
        assert_eq!(
            receiver.recv(),
            Some(ClientWriteItem::Render(expected.to_vec()))
        );
    }
    receiver.close();
    assert!(matches!(
        writer.render.send_ordered(b"closed".to_vec()),
        Err(TrySendError::Disconnected(_))
    ));
}

#[test]
fn client_writer_prioritizes_control_and_reports_render_drain() {
    let (mut client_stream, server_stream, _path) = local_stream_pair("client-writer-priority");
    let (writer, receiver) = channel();
    writer
        .render
        .try_send(frame_server_message(&ServerMessage::WindowTitle {
            title: Some("render".into()),
        }))
        .expect("queue render");
    writer
        .control
        .send(frame_server_message(&ServerMessage::ReloadSoundConfig))
        .expect("queue control");

    let (server_event_tx, mut server_event_rx) = mpsc::channel(4);
    let handle = std::thread::spawn(move || {
        run_writer_loop(server_stream, 9, receiver, server_event_tx);
    });

    match protocol::read_message(&mut client_stream, MAX_FRAME_SIZE).expect("read control") {
        ServerMessage::ReloadSoundConfig => {}
        other => panic!("expected control message first, got {other:?}"),
    }
    match protocol::read_message(&mut client_stream, MAX_FRAME_SIZE).expect("read render") {
        ServerMessage::WindowTitle { title } => assert_eq!(title.as_deref(), Some("render")),
        other => panic!("expected render message second, got {other:?}"),
    }
    match server_event_rx
        .blocking_recv()
        .expect("writer drained render slot")
    {
        ServerEvent::ClientWriterDrained { client_id } => assert_eq!(client_id, 9),
        other => panic!("expected writer drained event, got {other:?}"),
    }

    drop(writer);
    handle.join().expect("writer exits after senders drop");
}

#[test]
fn client_writer_exits_when_all_writer_handles_drop() {
    let (_client_stream, server_stream, _path) = local_stream_pair("client-writer-drop");
    let (writer, receiver) = channel();
    let (server_event_tx, _server_event_rx) = mpsc::channel(4);
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        run_writer_loop(server_stream, 11, receiver, server_event_tx);
        let _ = done_tx.send(());
    });

    drop(writer);
    done_rx
        .recv_timeout(Duration::from_millis(100))
        .expect("writer exits without polling after senders drop");
}

#[test]
fn client_writer_clone_keeps_loop_alive_until_final_drop() {
    let (mut client_stream, server_stream, _path) = local_stream_pair("client-writer-clone-drop");
    let (writer, receiver) = channel();
    let cloned_writer = writer.clone();
    let (server_event_tx, _server_event_rx) = mpsc::channel(4);
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        run_writer_loop(server_stream, 12, receiver, server_event_tx);
        let _ = done_tx.send(());
    });

    drop(writer);
    cloned_writer
        .control
        .send(frame_server_message(&ServerMessage::ReloadSoundConfig))
        .expect("cloned writer still sends after original drops");
    match protocol::read_message(&mut client_stream, MAX_FRAME_SIZE)
        .expect("read control from cloned writer")
    {
        ServerMessage::ReloadSoundConfig => {}
        other => panic!("expected cloned control message, got {other:?}"),
    }
    assert!(
        done_rx.recv_timeout(Duration::from_millis(100)).is_err(),
        "writer exited while cloned handles were still alive"
    );

    drop(cloned_writer);
    done_rx
        .recv_timeout(Duration::from_millis(100))
        .expect("writer exits after final cloned writer drops");
}

#[test]
fn client_writer_closes_queue_after_socket_write_failure() {
    let (client_stream, server_stream, _path) = local_stream_pair("client-writer-socket-failure");
    #[cfg(not(windows))]
    server_stream
        .set_send_timeout(Some(Duration::from_millis(100)))
        .expect("set test send timeout");
    let (writer, receiver) = channel();
    let (server_event_tx, _server_event_rx) = mpsc::channel(4);
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        run_writer_loop(server_stream, 13, receiver, server_event_tx);
        let _ = done_tx.send(());
    });

    drop(client_stream);
    writer
        .control
        .send(vec![b'x'; 1024 * 1024])
        .expect("message is accepted before the writer observes socket failure");
    done_rx
        .recv_timeout(Duration::from_secs(1))
        .expect("writer exits after socket write failure");

    assert!(matches!(writer.control.send(vec![b'y']), Err(SendError(_))));
    assert!(matches!(
        writer.render.try_send(vec![b'z']),
        Err(TrySendError::Disconnected(_))
    ));
}

/// Keeps both kernel socket buffers far below the frame size so the writer must
/// block for the observer instead of accepting the whole frame at once. Without
/// this the reset path would only be exercised when the platform default buffers
/// happen to be smaller than the frame.
#[cfg(unix)]
fn limit_local_stream_buffers(stream: &LocalStream) {
    use std::os::fd::AsRawFd as _;

    let LocalStream::UdSocket(socket) = stream;
    let bytes: libc::c_int = 64 * 1024;
    for option in [libc::SO_SNDBUF, libc::SO_RCVBUF] {
        let result = unsafe {
            libc::setsockopt(
                socket.inner().as_raw_fd(),
                libc::SOL_SOCKET,
                option,
                std::ptr::addr_of!(bytes).cast(),
                std::mem::size_of::<libc::c_int>() as libc::socklen_t,
            )
        };
        assert_eq!(result, 0, "setsockopt({option}) failed");
    }
}

#[cfg(unix)]
#[test]
fn observer_write_timeout_resets_when_sending_makes_progress() {
    use std::io::Read as _;

    // A slow observer that keeps draining must not be disconnected, because every
    // partial write resets the writer's deadline. Keep the drain cadence far below
    // the write timeout so a loaded runner's scheduler jitter cannot manufacture a
    // stall, while the transfer still outlasts the timeout so the reset is required
    // (otherwise the writer could finish within one timeout window without resetting).
    const WRITE_TIMEOUT: Duration = Duration::from_secs(1);
    const DRAIN_INTERVAL: Duration = Duration::from_millis(25);
    const TOTAL_BYTES: usize = 1024 * 1024;

    let (mut client, mut server, _path) = local_stream_pair("slow-observer");
    limit_local_stream_buffers(&server);
    limit_local_stream_buffers(&client);
    server.set_send_timeout(Some(WRITE_TIMEOUT)).unwrap();
    server.set_nonblocking(true).unwrap();
    let worker = std::thread::spawn(move || {
        assert!(write_framed_bytes(&mut server, &vec![b'x'; TOTAL_BYTES]));
    });
    client
        .set_recv_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    let mut received = 0;
    let mut buffer = [0; 16 * 1024];
    while received < TOTAL_BYTES {
        let count = client.read(&mut buffer).unwrap();
        assert_ne!(count, 0, "observer disconnected while making progress");
        received += count;
        std::thread::sleep(DRAIN_INTERVAL);
    }
    worker.join().unwrap();
}

#[cfg(unix)]
#[test]
fn stalled_observer_timeout_releases_writer_and_reader() {
    let (mut client, server, _path) = local_stream_pair("stalled-observer");
    let writer_stream = server.try_clone().expect("clone writer stream");
    let (writer, receiver) = channel();
    let (events, event_rx) = mpsc::channel(8);
    let reader_events = events.clone();
    let (reader_done_tx, reader_done) = std::sync::mpsc::channel();
    let reader = std::thread::spawn(move || {
        let result = run_read_loop(
            server,
            14,
            ReadSessionMode::Terminal,
            &reader_events,
            &Arc::new(AtomicBool::new(false)),
        );
        let _ = reader_done_tx.send(result);
    });
    protocol::write_message(
        &mut client,
        &ClientMessage::ObserveTerminal {
            target: "w1:p1".into(),
        },
    )
    .expect("observe request");
    let mut event_rx = event_rx;
    assert!(matches!(
        event_rx.blocking_recv(),
        Some(ServerEvent::ClientObserveTerminal { client_id: 14, .. })
    ));
    let LocalStream::UdSocket(socket) = &writer_stream;
    assert_eq!(
        socket.inner().write_timeout().unwrap(),
        Some(Duration::from_secs(30))
    );
    assert_eq!(socket.inner().read_timeout().unwrap(), None);
    let mut resize = Vec::new();
    protocol::write_message(
        &mut resize,
        &ClientMessage::Resize {
            cols: 80,
            rows: 24,
            cell_width_px: 0,
            cell_height_px: 0,
            pixel_mouse: false,
        },
    )
    .unwrap();
    client.write_all(&resize[..2]).unwrap();
    std::thread::sleep(Duration::from_millis(20));
    client.write_all(&resize[2..]).unwrap();
    assert!(matches!(
        event_rx.blocking_recv(),
        Some(ServerEvent::ClientResize { client_id: 14, .. })
    ));
    writer_stream
        .set_send_timeout(Some(Duration::from_millis(200)))
        .unwrap();
    let (writer_done_tx, writer_done) = std::sync::mpsc::channel();
    let worker = std::thread::spawn(move || {
        run_writer_loop(writer_stream, 14, receiver, events);
        let _ = writer_done_tx.send(());
    });
    writer.render.try_send(vec![0; 4 * 1024 * 1024]).unwrap();
    writer_done
        .recv_timeout(Duration::from_millis(350))
        .expect("writer timed out");
    reader_done
        .recv_timeout(Duration::from_secs(2))
        .expect("reader released")
        .unwrap();
    worker.join().unwrap();
    reader.join().unwrap();
    assert!(writer.control.send(vec![1]).is_err());
}

#[test]
fn clamp_terminal_size_bounds_and_preserves_narrow_sizes() {
    assert_eq!(
        clamp_terminal_size(0, 0),
        (MIN_CLIENT_COLS, MIN_CLIENT_ROWS)
    );
    assert_eq!(
        clamp_terminal_size(MIN_CLIENT_COLS, MIN_CLIENT_ROWS),
        (MIN_CLIENT_COLS, MIN_CLIENT_ROWS)
    );
    assert_eq!(clamp_terminal_size(40, 12), (40, 12));
    assert_eq!(clamp_terminal_size(120, 40), (120, 40));
}

#[test]
fn client_shell_geometry_rejects_unsafe_dimensions_and_cell_sizes() {
    assert!(client_shell_geometry_error(
        crate::protocol::ClientSurfaceSize { cols: 80, rows: 24 },
        8,
        16,
    )
    .is_none());
    assert!(client_shell_geometry_error(
        crate::protocol::ClientSurfaceSize {
            cols: MAX_CLIENT_SHELL_DIMENSION,
            rows: MAX_CLIENT_SHELL_DIMENSION,
        },
        8,
        16,
    )
    .is_some());
    assert!(client_shell_geometry_error(
        crate::protocol::ClientSurfaceSize { cols: 80, rows: 24 },
        MAX_CLIENT_CELL_SIZE_PX + 1,
        16,
    )
    .is_some());
}

#[test]
fn unknown_endpoint_method_returns_correlated_error() {
    let decoded =
        decode_endpoint_request(r#"{"id":"req-1","method":"plugin.future","params":{"value":1}}"#)
            .unwrap();
    assert!(matches!(
        decoded,
        DecodedEndpointRequest::Error {
            request_id,
            code: "unsupported_method",
            ..
        } if request_id == "req-1"
    ));
}

#[test]
fn malformed_known_endpoint_method_returns_correlated_error() {
    let decoded =
        decode_endpoint_request(r#"{"id":"req-2","method":"workspace.focus","params":{}}"#)
            .unwrap();
    assert!(matches!(
        decoded,
        DecodedEndpointRequest::Error {
            request_id,
            code: "invalid_request",
            ..
        } if request_id == "req-2"
    ));
}

#[test]
fn handshake_negotiates_terminal_ansi_encoding() {
    let (mut client_stream, server_stream, _path) = local_stream_pair("client-handshake-ansi");
    let (server_event_tx, mut server_event_rx) = mpsc::channel(4);
    let should_quit = Arc::new(AtomicBool::new(false));
    let handshake_quit = should_quit.clone();
    let handle = std::thread::spawn(move || {
        handle_client_handshake(server_stream, 42, &server_event_tx, &handshake_quit)
    });

    protocol::write_message(
        &mut client_stream,
        &ClientMessage::TerminalHello {
            version: PROTOCOL_VERSION,
            cols: 100,
            rows: 30,
            cell_width_px: 8,
            cell_height_px: 16,
            pixel_mouse: true,
        },
    )
    .expect("write hello");

    let welcome: ServerMessage =
        protocol::read_message(&mut client_stream, MAX_FRAME_SIZE).expect("read welcome");
    match welcome {
        ServerMessage::Welcome {
            version,
            encoding,
            error,
        } => {
            assert_eq!(version, PROTOCOL_VERSION);
            assert_eq!(encoding, RenderEncoding::TerminalAnsi);
            assert_eq!(error, None);
        }
        other => panic!("expected Welcome, got {other:?}"),
    }

    match server_event_rx
        .blocking_recv()
        .expect("client connected event")
    {
        ServerEvent::ClientConnected {
            client_id,
            cols,
            rows,
            cell_width_px,
            cell_height_px,
            pixel_mouse,
            writer,
        } => {
            assert_eq!(client_id, 42);
            assert_eq!((cols, rows), (100, 30));
            assert_eq!((cell_width_px, cell_height_px), (8, 16));
            assert!(pixel_mouse);
            drop(writer);
        }
        other => panic!("expected ClientConnected, got {other:?}"),
    }

    drop(client_stream);
    should_quit.store(true, Ordering::Release);
    handle
        .join()
        .expect("handshake thread join")
        .expect("handshake thread result");
}

#[test]
fn dedicated_client_shell_handshake_uses_surface_viewport() {
    let (mut client_stream, server_stream, _path) = local_stream_pair("client-shell-handshake");
    let (server_event_tx, mut server_event_rx) = mpsc::channel(4);
    let should_quit = Arc::new(AtomicBool::new(false));
    let handshake_quit = should_quit.clone();
    let handle = std::thread::spawn(move || {
        handle_client_handshake(server_stream, 43, &server_event_tx, &handshake_quit)
    });

    protocol::write_message(&mut client_stream, &endpoint_hello(80, 29))
        .expect("write shell hello");

    let welcome: ServerMessage =
        protocol::read_message(&mut client_stream, MAX_FRAME_SIZE).expect("read welcome");
    let welcome = endpoint_welcome(welcome);
    assert_eq!(welcome.generation, ENDPOINT_PROTOCOL_GENERATION);
    assert!(welcome.error.is_none());
    match server_event_rx
        .blocking_recv()
        .expect("client shell connected event")
    {
        ServerEvent::ClientShellConnected {
            client_id,
            surface_cols,
            surface_rows,
            cell_width_px,
            cell_height_px,
            pixel_mouse,
            direct_graphics,
            endpoint_keybindings,
            mouse_capture,
            surface_active,
            surface_reuse,
            surface_delta,
            surface_scroll,
            writer,
        } => {
            assert!(!surface_reuse);
            assert!(!surface_delta);
            assert!(!surface_scroll);
            assert_eq!(client_id, 43);
            assert_eq!((surface_cols, surface_rows), (80, 29));
            assert_eq!((cell_width_px, cell_height_px), (8, 16));
            assert!(pixel_mouse);
            assert!(direct_graphics);
            assert!(endpoint_keybindings);
            assert!(mouse_capture);
            assert!(surface_active);
            drop(writer);
        }
        other => panic!("expected ClientShellConnected, got {other:?}"),
    }

    drop(client_stream);
    should_quit.store(true, Ordering::Release);
    handle
        .join()
        .expect("handshake thread join")
        .expect("handshake thread result");
}

#[test]
fn endpoint_health_waits_for_registration_but_not_the_initial_snapshot() {
    let (mut client, server, _path) = local_stream_pair("startup-health");
    let (events, mut pending) = mpsc::channel(1);
    events
        .blocking_send(ServerEvent::ClientWriterDrained { client_id: 99 })
        .unwrap();
    let server_events = events.clone();
    let server_thread = std::thread::spawn(move || {
        handle_client_handshake(
            server,
            43,
            &server_events,
            &Arc::new(AtomicBool::new(false)),
        )
    });
    let mut reader = client.try_clone().unwrap();
    let (messages, received) = std::sync::mpsc::channel();
    let client_thread = std::thread::spawn(move || {
        for _ in 0..3 {
            let message: ServerMessage =
                protocol::read_message(&mut reader, MAX_FRAME_SIZE).unwrap();
            messages.send(message).unwrap();
        }
    });
    protocol::write_message(&mut client, &endpoint_hello(80, 29)).unwrap();
    let welcome = endpoint_welcome(received.recv_timeout(Duration::from_secs(2)).unwrap());
    assert!(welcome.error.is_none());
    let ping = ClientMessage::EndpointControl {
        kind: crate::protocol::endpoint::HEALTH_PING_KIND.into(),
        data: "startup".into(),
    };
    protocol::write_message(&mut client, &ping).unwrap();
    assert!(matches!(
        received.recv_timeout(Duration::from_millis(100)),
        Err(std::sync::mpsc::RecvTimeoutError::Timeout)
    ));
    assert!(matches!(
        pending.blocking_recv(),
        Some(ServerEvent::ClientWriterDrained { client_id: 99 })
    ));
    let Some(ServerEvent::ClientShellConnected { writer, .. }) = pending.blocking_recv() else {
        panic!("registration must precede other client events");
    };
    assert!(matches!(
        received.recv_timeout(Duration::from_secs(2)).unwrap(),
        ServerMessage::EndpointControl { kind, .. }
            if kind == crate::protocol::endpoint::HEALTH_PONG_KIND
    ));

    // Registered transports answer health checks while the state loop is still busy.
    events
        .blocking_send(ServerEvent::ClientWriterDrained { client_id: 99 })
        .unwrap();
    protocol::write_message(&mut client, &ping).unwrap();
    assert!(matches!(
        received.recv_timeout(Duration::from_secs(2)).unwrap(),
        ServerMessage::EndpointControl { kind, .. }
            if kind == crate::protocol::endpoint::HEALTH_PONG_KIND
    ));
    protocol::write_message(&mut client, &ClientMessage::Detach).unwrap();
    assert!(matches!(
        pending.blocking_recv(),
        Some(ServerEvent::ClientWriterDrained { client_id: 99 })
    ));
    assert!(matches!(
        pending.blocking_recv(),
        Some(ServerEvent::ClientDetach { client_id: 43 })
    ));
    server_thread.join().unwrap().unwrap();
    client_thread.join().unwrap();
    drop(writer);
}

#[test]
fn dedicated_client_shell_handshake_rejects_empty_surface() {
    let (mut client_stream, server_stream, _path) = local_stream_pair("client-shell-empty-surface");
    let (server_event_tx, mut server_event_rx) = mpsc::channel(4);
    let should_quit = Arc::new(AtomicBool::new(false));
    let handshake_quit = should_quit.clone();
    let handle = std::thread::spawn(move || {
        handle_client_handshake(server_stream, 43, &server_event_tx, &handshake_quit)
    });

    protocol::write_message(&mut client_stream, &endpoint_hello(0, 29))
        .expect("write empty shell hello");

    let welcome: ServerMessage =
        protocol::read_message(&mut client_stream, MAX_FRAME_SIZE).expect("read welcome");
    let welcome = endpoint_welcome(welcome);
    assert!(welcome
        .error
        .is_some_and(|error| error.message.contains("non-empty pane surface")));
    handle
        .join()
        .expect("handshake thread join")
        .expect("handshake thread result");
    assert!(server_event_rx.try_recv().is_err());
}

#[test]
fn client_read_loop_stops_after_detach() {
    let (mut client_stream, server_stream, _path) = local_stream_pair("client-read-detach");
    let (server_event_tx, mut server_event_rx) = mpsc::channel(4);
    let should_quit = Arc::new(AtomicBool::new(false));
    let read_quit = should_quit.clone();
    let handle = spawn_terminal_read_loop(server_stream, 7, server_event_tx, read_quit);

    let mut messages = Vec::new();
    protocol::write_message(&mut messages, &ClientMessage::Detach).unwrap();
    protocol::write_message(
        &mut messages,
        &ClientMessage::ClipboardImage {
            target: crate::protocol::ClientClipboardImageTarget::DirectTerminal,
            extension: "png".into(),
            data: vec![1, 2, 3],
        },
    )
    .unwrap();
    client_stream
        .write_all(&messages)
        .expect("write detach and trailing message");

    assert!(matches!(
        recv_server_event(&mut server_event_rx, "detach event"),
        ServerEvent::ClientDetach { client_id: 7 }
    ));
    handle
        .join()
        .expect("read thread join")
        .expect("read thread result");
    assert!(server_event_rx.try_recv().is_err());
}

#[test]
fn client_read_loop_ignores_unknown_endpoint_control() {
    let (mut client_stream, server_stream, _path) = local_stream_pair("client-read-future-control");
    let (server_event_tx, mut server_event_rx) = mpsc::channel(4);
    let should_quit = Arc::new(AtomicBool::new(false));
    let read_quit = should_quit.clone();
    let handle = spawn_terminal_read_loop(server_stream, 7, server_event_tx, read_quit);

    protocol::write_message(
        &mut client_stream,
        &ClientMessage::EndpointControl {
            kind: "future.optional.v1".into(),
            data: "{}".into(),
        },
    )
    .unwrap();
    protocol::write_message(&mut client_stream, &ClientMessage::Detach).unwrap();

    assert!(matches!(
        recv_server_event(&mut server_event_rx, "detach after future control"),
        ServerEvent::ClientDetach { client_id: 7 }
    ));
    handle
        .join()
        .expect("read thread join")
        .expect("read thread result");
}

#[test]
fn client_read_loop_closes_on_unsafe_shell_resize() {
    let (mut client_stream, server_stream, _path) = local_stream_pair("client-read-unsafe-resize");
    let (server_event_tx, mut server_event_rx) = mpsc::channel(4);
    let should_quit = Arc::new(AtomicBool::new(false));
    let read_quit = should_quit.clone();
    let handle = spawn_terminal_read_loop(server_stream, 7, server_event_tx, read_quit);

    protocol::write_message(
        &mut client_stream,
        &ClientMessage::ClientShellResize {
            cell_width_px: 8,
            cell_height_px: 16,
            surface_size: crate::protocol::ClientSurfaceSize {
                cols: MAX_CLIENT_SHELL_DIMENSION,
                rows: MAX_CLIENT_SHELL_DIMENSION,
            },
            pixel_mouse: false,
        },
    )
    .unwrap();

    assert!(matches!(
        recv_server_event(&mut server_event_rx, "unsafe resize disconnect"),
        ServerEvent::ClientDisconnected { client_id: 7 }
    ));
    handle
        .join()
        .expect("read thread join")
        .expect("read thread result");
}

#[test]
fn client_read_loop_rejects_oversized_bracketed_paste_without_disconnect() {
    let (mut client_stream, server_stream, _path) = local_stream_pair("client-read-oversized");
    let (server_event_tx, mut server_event_rx) = mpsc::channel(4);
    let should_quit = Arc::new(AtomicBool::new(false));
    let read_quit = should_quit.clone();
    let handle = spawn_terminal_read_loop(server_stream, 7, server_event_tx, read_quit);

    protocol::write_message(
        &mut client_stream,
        &ClientMessage::Input {
            data: bracketed_paste_with_total_len(MAX_INPUT_PAYLOAD),
        },
    )
    .expect("write maximum-size bracketed paste");

    match recv_server_event(&mut server_event_rx, "maximum-size paste event") {
        ServerEvent::ClientInput { client_id, data } => {
            assert_eq!(client_id, 7);
            assert_eq!(data.len(), MAX_INPUT_PAYLOAD);
        }
        other => panic!("expected maximum-size ClientInput, got {other:?}"),
    }

    protocol::write_message(
        &mut client_stream,
        &ClientMessage::Input {
            data: bracketed_paste_with_total_len(MAX_INPUT_PAYLOAD + 1),
        },
    )
    .expect("write oversized bracketed paste");

    match recv_server_event(&mut server_event_rx, "oversized paste rejection") {
        ServerEvent::ClientPasteRejected {
            client_id,
            size,
            max,
        } => {
            assert_eq!(client_id, 7);
            assert_eq!(size, MAX_INPUT_PAYLOAD + 1);
            assert_eq!(max, MAX_INPUT_PAYLOAD);
        }
        ServerEvent::ClientDisconnected { .. } => {
            panic!("oversized input must be rejected without disconnecting the client")
        }
        other => panic!("expected ClientPasteRejected, got {other:?}"),
    }

    protocol::write_message(
        &mut client_stream,
        &ClientMessage::Input {
            data: b"still connected".to_vec(),
        },
    )
    .expect("write valid input after rejection");

    match recv_server_event(&mut server_event_rx, "valid input after rejection") {
        ServerEvent::ClientInput { client_id, data } => {
            assert_eq!(client_id, 7);
            assert_eq!(data, b"still connected");
        }
        other => panic!("expected ClientInput after rejection, got {other:?}"),
    }

    drop(client_stream);
    should_quit.store(true, Ordering::Release);
    handle
        .join()
        .expect("read thread join")
        .expect("read thread result");
}

#[test]
fn client_read_loop_disconnects_oversized_non_paste_input() {
    let (mut client_stream, server_stream, _path) =
        local_stream_pair("client-read-oversized-non-paste");
    let (server_event_tx, mut server_event_rx) = mpsc::channel(4);
    let should_quit = Arc::new(AtomicBool::new(false));
    let read_quit = should_quit.clone();
    let handle = spawn_terminal_read_loop(server_stream, 7, server_event_tx, read_quit);

    protocol::write_message(
        &mut client_stream,
        &ClientMessage::Input {
            data: vec![b'x'; MAX_INPUT_PAYLOAD + 1],
        },
    )
    .expect("write oversized non-paste input");

    assert!(matches!(
        recv_server_event(&mut server_event_rx, "oversized non-paste disconnect"),
        ServerEvent::ClientDisconnected { client_id: 7 }
    ));

    drop(client_stream);
    should_quit.store(true, Ordering::Release);
    handle
        .join()
        .expect("read thread join")
        .expect("read thread result");
}

#[test]
fn client_read_loop_disconnects_marker_wrapped_invalid_utf8() {
    let (mut client_stream, server_stream, _path) =
        local_stream_pair("client-read-invalid-utf8-paste");
    let (server_event_tx, mut server_event_rx) = mpsc::channel(4);
    let should_quit = Arc::new(AtomicBool::new(false));
    let read_quit = should_quit.clone();
    let handle = spawn_terminal_read_loop(server_stream, 7, server_event_tx, read_quit);
    let mut data = bracketed_paste_with_total_len(MAX_INPUT_PAYLOAD + 1);
    data[b"\x1b[200~".len()] = 0xff;

    protocol::write_message(&mut client_stream, &ClientMessage::Input { data })
        .expect("write marker-wrapped invalid UTF-8 input");

    assert!(matches!(
        recv_server_event(&mut server_event_rx, "invalid UTF-8 input disconnect"),
        ServerEvent::ClientDisconnected { client_id: 7 }
    ));

    drop(client_stream);
    should_quit.store(true, Ordering::Release);
    handle
        .join()
        .expect("read thread join")
        .expect("read thread result");
}

#[test]
fn client_read_loop_uses_authoritative_shell_resize_surface() {
    let (mut client_stream, server_stream, _path) = local_stream_pair("client-read-resize");
    let (server_event_tx, mut server_event_rx) = mpsc::channel(4);
    let should_quit = Arc::new(AtomicBool::new(false));
    let read_quit = should_quit.clone();
    let handle = spawn_terminal_read_loop(server_stream, 7, server_event_tx, read_quit);

    protocol::write_message(
        &mut client_stream,
        &ClientMessage::ClientShellResize {
            cell_width_px: 8,
            cell_height_px: 16,
            surface_size: crate::protocol::ClientSurfaceSize { cols: 60, rows: 15 },
            pixel_mouse: true,
        },
    )
    .expect("write shell resize");
    assert!(matches!(
        recv_server_event(&mut server_event_rx, "shell resize"),
        ServerEvent::ClientShellResize {
            client_id: 7,
            surface_cols: 60,
            surface_rows: 15,
            cell_width_px: 8,
            cell_height_px: 16,
            pixel_mouse: true,
        }
    ));

    protocol::write_message(&mut client_stream, &ClientMessage::Detach).expect("write detach");
    assert!(matches!(
        recv_server_event(&mut server_event_rx, "detach event"),
        ServerEvent::ClientDetach { client_id: 7 }
    ));
    handle
        .join()
        .expect("read thread join")
        .expect("read thread result");
}

#[test]
fn client_read_loop_keeps_single_host_theme_updates_ordered_and_palette_bounded() {
    let (mut client_stream, server_stream, _path) = local_stream_pair("client-read-host-theme");
    let (server_event_tx, mut server_event_rx) = mpsc::channel(4);
    let should_quit = Arc::new(AtomicBool::new(false));
    let read_quit = should_quit.clone();
    let handle = spawn_terminal_read_loop(server_stream, 7, server_event_tx, read_quit);

    let colors = (0..=u8::MAX)
        .map(|index| {
            (
                index,
                crate::protocol::ClientHostColor {
                    r: index,
                    g: 0,
                    b: 0,
                },
            )
        })
        .collect();
    protocol::write_message(
        &mut client_stream,
        &ClientMessage::ClientShellHostTheme {
            update: crate::protocol::ClientHostThemeUpdate::PaletteColors(colors),
        },
    )
    .expect("write bounded palette update");
    protocol::write_message(
        &mut client_stream,
        &ClientMessage::ClientShellHostTheme {
            update: crate::protocol::ClientHostThemeUpdate::Appearance(
                crate::protocol::ClientHostAppearance::Dark,
            ),
        },
    )
    .expect("write ordered appearance update");

    assert!(matches!(
        recv_server_event(&mut server_event_rx, "bounded palette update"),
        ServerEvent::ClientShellHostTheme {
            client_id: 7,
            update: crate::protocol::ClientHostThemeUpdate::PaletteColors(colors),
        } if colors.len() == 256
    ));
    assert!(matches!(
        recv_server_event(&mut server_event_rx, "ordered appearance update"),
        ServerEvent::ClientShellHostTheme {
            client_id: 7,
            update: crate::protocol::ClientHostThemeUpdate::Appearance(
                crate::protocol::ClientHostAppearance::Dark
            ),
        }
    ));

    let colors = vec![(0, crate::protocol::ClientHostColor { r: 0, g: 0, b: 0 }); 257];
    protocol::write_message(
        &mut client_stream,
        &ClientMessage::ClientShellHostTheme {
            update: crate::protocol::ClientHostThemeUpdate::PaletteColors(colors),
        },
    )
    .expect("write oversized palette update");
    assert!(matches!(
        recv_server_event(&mut server_event_rx, "oversized palette disconnect"),
        ServerEvent::ClientDisconnected { client_id: 7 }
    ));

    drop(client_stream);
    should_quit.store(true, Ordering::Release);
    handle
        .join()
        .expect("read thread join")
        .expect("read thread result");
}

#[test]
fn pane_input_limits_charge_scroll_repeats() {
    let oversized_scroll = ClientPaneInputEvent::Mouse {
        kind: crate::protocol::ClientMouseKind::ScrollUp,
        position: crate::protocol::ClientMousePosition::Cell { column: 0, row: 0 },
        geometry: None,
        modifiers: 0,
        lines: (MAX_INPUT_EVENT_BATCH + 1) as u16,
    };
    assert_eq!(
        pane_input_event_limit(&[oversized_scroll]),
        InputEventLimit::TooManyEvents
    );
}

#[test]
fn handshake_timeout_is_within_five_second_deadline() {
    // The handshake timeout must be short enough that
    // the connection is guaranteed to close within 5 seconds even with
    // OS overhead (thread scheduling, timer slack, cleanup).
    assert!(
        HANDSHAKE_TIMEOUT < Duration::from_secs(5),
        "HANDSHAKE_TIMEOUT ({:?}) must be less than 5 seconds to guarantee \
         connection close within the 5-second deadline",
        HANDSHAKE_TIMEOUT
    );
}
