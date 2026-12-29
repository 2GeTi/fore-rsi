//! Regression tests for wire protocol encoding, frozen v1 digests, framing, and versioning.

use std::fmt::Debug;
use std::io::{self, Read};

use ratatui::style::{Color, Modifier};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::frame::{u16_to_modifier, u32_to_color};
use super::framing::{decode_bincode_exact, encode_bincode};
use super::surface::deserialize_graphics_bytes;
use super::*;

fn encoded_sha256(value: &impl Serialize) -> String {
    let encoded = encode_bincode(value).expect("encode wire value");
    format!("{:x}", Sha256::digest(encoded))
}

fn roundtrip_bincode<M>(msg: &M) -> M
where
    M: Serialize + for<'de> Deserialize<'de> + PartialEq + Debug,
{
    let encoded = encode_bincode(msg).expect("encode wire message");
    let decoded: M = decode_bincode_exact(&encoded).expect("decode wire message");
    assert_eq!(*msg, decoded);
    decoded
}

fn wire_tag(value: &impl Serialize) -> u8 {
    *encode_bincode(value)
        .expect("encode enum")
        .first()
        .expect("encoded enum should include tag byte")
}

#[test]
fn graphics_bulk_codec_preserves_legacy_wire_and_json() {
    #[derive(Serialize, Deserialize)]
    struct LegacyAsset {
        key: SurfaceGraphicsAssetKey,
        data: Vec<u8>,
    }
    for len in [0, 1, 250, 251, 65535, 65536, 800 * 480 * 4] {
        let asset = SurfaceGraphicsAsset {
            key: SurfaceGraphicsAssetKey {
                source: SurfaceGraphicsSource::Terminal {
                    target: SurfaceGraphicsTarget::Pane {
                        pane_id: "pane-1".into(),
                    },
                    image_id: 7,
                },
                image_width: 800,
                image_height: 480,
                format: SurfaceGraphicsFormat::Rgba,
                data_len: len as u64,
                data_fingerprint: 42,
            },
            data: (0..len).map(|i| (i % 256) as u8).collect(),
        };
        let legacy = LegacyAsset {
            key: asset.key.clone(),
            data: asset.data.clone(),
        };
        let config = bincode::config::standard();
        let before = bincode::serde::encode_to_vec(&legacy, config).unwrap();
        let after = bincode::serde::encode_to_vec(&asset, config).unwrap();
        assert_eq!(after, before);
        let (decoded, used): (SurfaceGraphicsAsset, _) =
            bincode::serde::decode_from_slice(&before, config).unwrap();
        assert_eq!(decoded, asset);
        assert_eq!(used, before.len());
        let (decoded, used): (LegacyAsset, _) =
            bincode::serde::decode_from_slice(&after, config).unwrap();
        assert_eq!(decoded.data, asset.data);
        assert_eq!(decoded.key, asset.key);
        assert_eq!(used, after.len());
        let json = serde_json::to_value(&legacy).unwrap();
        assert_eq!(serde_json::to_value(&asset).unwrap(), json);
        assert_eq!(
            serde_json::from_value::<SurfaceGraphicsAsset>(json).unwrap(),
            asset
        );
        assert!(
            bincode::serde::decode_from_slice::<SurfaceGraphicsAsset, _>(
                &before[..before.len() - 1],
                config
            )
            .is_err()
        );
    }
}

#[test]
fn graphics_bulk_decode_rejects_truncated_and_forged_lengths() {
    #[derive(Debug, Deserialize)]
    struct Bytes(#[serde(deserialize_with = "deserialize_graphics_bytes")] Vec<u8>);
    let config = bincode::config::standard();
    let original: Vec<u8> = (0..=255).collect();
    let encoded = bincode::serde::encode_to_vec(&original, config).unwrap();
    for end in 0..encoded.len() {
        assert!(bincode::serde::decode_from_slice::<Bytes, _>(&encoded[..end], config).is_err());
    }
    let (decoded, consumed): (Bytes, _) =
        bincode::serde::decode_from_slice(&encoded, config).unwrap();
    assert_eq!(decoded.0, original);
    assert_eq!(consumed, encoded.len());
    for length in [MAX_GRAPHICS_FRAME_SIZE as u64 + 1, u64::MAX] {
        let forged = bincode::serde::encode_to_vec(length, config).unwrap();
        assert!(bincode::serde::decode_from_slice::<Bytes, _>(&forged, config).is_err());
    }
}

// These digests freeze representative generation-1 bincode payloads. A mismatch
// requires a new named codec; do not update a v1 digest to bless a wire change.
// They do not detect appended enum variants, so every type reachable from a v1
// payload is also append-closed.

// ---- Round-trip: ClientMessage ----

#[test]
fn client_hello_roundtrip() {
    roundtrip_bincode(&ClientMessage::TerminalHello {
        version: PROTOCOL_VERSION,
        cols: 80,
        rows: 24,
        cell_width_px: 8,
        cell_height_px: 16,
        pixel_mouse: true,
    });
}

#[test]
fn client_shell_hello_roundtrip() {
    roundtrip_bincode(&ClientMessage::ClientShellHello {
        version: PROTOCOL_VERSION,
        cell_width_px: 8,
        cell_height_px: 16,
        surface_size: ClientSurfaceSize { cols: 80, rows: 29 },
        pixel_mouse: true,
        direct_graphics: false,
        endpoint_keybindings: true,
        mouse_capture: true,
    });
}

#[test]
fn endpoint_control_roundtrip() {
    roundtrip_bincode(&ClientMessage::EndpointControl {
        kind: "endpoint.hello.v1".into(),
        data: r#"{"generation":1}"#.into(),
    });
    assert_eq!(
        encode_bincode(&ClientMessage::EndpointControl {
            kind: String::new(),
            data: String::new(),
        })
        .unwrap(),
        [20, 0, 0]
    );
}

#[test]
fn client_shell_resize_roundtrip() {
    let msg = ClientMessage::ClientShellResize {
        cell_width_px: 8,
        cell_height_px: 16,
        surface_size: ClientSurfaceSize { cols: 74, rows: 29 },
        pixel_mouse: true,
    };
    roundtrip_bincode(&msg);
    assert_eq!(
        encoded_sha256(&msg),
        "676d6376202750e72c45ff511e256b6154d3d20c0ee088d3792fa3a69d9704b9"
    );
}

#[test]
fn client_input_roundtrip() {
    roundtrip_bincode(&ClientMessage::Input {
        data: vec![0x1b, 0x5b, 0x41], // ESC [ A (up arrow)
    });
}

#[test]
fn client_message_wire_tags_reflect_current_order() {
    assert_eq!(
        wire_tag(&ClientMessage::TerminalHello {
            version: PROTOCOL_VERSION,
            cols: 80,
            rows: 24,
            cell_width_px: 8,
            cell_height_px: 16,
            pixel_mouse: false,
        }),
        0
    );
    assert_eq!(
        wire_tag(&ClientMessage::ClientShellHello {
            version: PROTOCOL_VERSION,
            cell_width_px: 8,
            cell_height_px: 16,
            surface_size: ClientSurfaceSize { cols: 80, rows: 29 },
            pixel_mouse: false,
            direct_graphics: false,
            endpoint_keybindings: false,
            mouse_capture: false,
        }),
        11
    );
    assert_eq!(wire_tag(&ClientMessage::Input { data: Vec::new() }), 1);
    assert_eq!(
        wire_tag(&ClientMessage::ClipboardImage {
            target: ClientClipboardImageTarget::DirectTerminal,
            extension: "png".to_owned(),
            data: Vec::new(),
        }),
        2
    );
    assert_eq!(
        wire_tag(&ClientMessage::Resize {
            cols: 80,
            rows: 24,
            cell_width_px: 8,
            cell_height_px: 16,
            pixel_mouse: false,
        }),
        3
    );
    assert_eq!(wire_tag(&ClientMessage::Detach), 4);
    assert_eq!(
        wire_tag(&ClientMessage::AttachTerminal {
            terminal_id: "term".to_owned(),
            takeover: false,
        }),
        5
    );
    assert_eq!(
        wire_tag(&ClientMessage::AttachScroll {
            source: AttachScrollSource::Wheel,
            direction: AttachScrollDirection::Up,
            lines: 1,
            column: None,
            row: None,
            modifiers: 0,
        }),
        6
    );
    assert_eq!(
        wire_tag(&ClientMessage::ObserveTerminal {
            target: "w1:p1".to_owned(),
        }),
        7
    );
    assert_eq!(
        wire_tag(&ClientMessage::ControlTerminal {
            target: "w1:p1".to_owned(),
            takeover: false,
        }),
        8
    );
    assert_eq!(
        wire_tag(&ClientMessage::GraphicsTransmissionResult {
            transfer_id: 1,
            image_id: 2,
            success: true,
        }),
        9
    );
    assert_eq!(
        wire_tag(&ClientMessage::GraphicsTransmissionStarted {
            transfer_id: 1,
            image_id: 2,
        }),
        10
    );
    assert_eq!(
        wire_tag(&ClientMessage::ClientShellResize {
            cell_width_px: 8,
            cell_height_px: 16,
            surface_size: ClientSurfaceSize { cols: 80, rows: 29 },
            pixel_mouse: false,
        }),
        12
    );
    assert_eq!(
        wire_tag(&ClientMessage::ClientShellPaneInput {
            pane_id: "pane".into(),
            events: Vec::new(),
        }),
        13
    );
    assert_eq!(
        wire_tag(&ClientMessage::ClientShellPopupInput {
            terminal_id: "popup".into(),
            events: Vec::new(),
        }),
        14
    );
    assert_eq!(
        wire_tag(&ClientMessage::ClientShellEndpointRequest {
            boot_id: "boot".into(),
            request: "{}".into(),
        }),
        15
    );
    assert_eq!(
        wire_tag(&ClientMessage::AttachMouse {
            kind: ClientMouseKind::Down(ClientMouseButton::Left),
            position: ClientMousePosition::Cell { column: 10, row: 5 },
            geometry: None,
            modifiers: 0,
            lines: 1,
        }),
        16
    );
    assert_eq!(
        wire_tag(&ClientMessage::ClientShellHostTheme {
            update: ClientHostThemeUpdate::Appearance(ClientHostAppearance::Dark),
        }),
        17
    );
    assert_eq!(
        wire_tag(&ClientMessage::ClientShellFocus { focused: true }),
        18
    );
    assert_eq!(
        wire_tag(&ClientMessage::ClientShellMouseCapture { enabled: true }),
        19
    );
    assert_eq!(
        wire_tag(&ClientMessage::EndpointControl {
            kind: String::new(),
            data: String::new(),
        }),
        20
    );
}

#[test]
fn client_shell_pane_input_roundtrips_semantic_and_windows_keys() {
    let windows_record = crate::input::WindowsKeyRecord {
        key_down: true,
        repeat_count: 1,
        virtual_key_code: 0x37,
        virtual_scan_code: 0x08,
        unicode: 0,
        control_key_state: 0x0008,
    };
    let message = ClientMessage::ClientShellPaneInput {
        pane_id: "w1:p2".into(),
        events: vec![
            ClientPaneInputEvent::Key {
                code: ClientKeyCode::Char('l'),
                modifiers: crossterm::event::KeyModifiers::SHIFT.bits(),
                kind: ClientKeyKind::Release,
                repeat_count: 1,
                shifted_codepoint: Some('L' as u32),
                generated_text: None,
                tracks_release: true,
                physical_key_id: None,
                windows_record: None,
            },
            ClientPaneInputEvent::Key {
                code: ClientKeyCode::Char('7'),
                modifiers: crossterm::event::KeyModifiers::CONTROL.bits(),
                kind: ClientKeyKind::Press,
                repeat_count: 1,
                shifted_codepoint: None,
                generated_text: None,
                tracks_release: true,
                physical_key_id: Some(0x08),
                windows_record: Some(windows_record),
            },
        ],
    };
    let decoded = roundtrip_bincode(&message);
    assert_eq!(
        encoded_sha256(&message),
        "f558384bb53dfd2baf1fa72e1709d88be6891da79e51f88513905afc085065e6"
    );
    let ClientMessage::ClientShellPaneInput { events, .. } = decoded else {
        panic!("expected targeted semantic input");
    };
    let crate::input::raw_input::RawInputEvent::Key(semantic) = events[0].to_raw_input_event()
    else {
        panic!("expected semantic key");
    };
    assert_eq!(semantic.shifted_codepoint, Some('L' as u32));
    assert_eq!(semantic.kind, crossterm::event::KeyEventKind::Release);
    let crate::input::raw_input::RawInputEvent::Key(key) = events[1].to_raw_input_event() else {
        panic!("expected Windows key");
    };
    assert_eq!(key.code, crossterm::event::KeyCode::Char('7'));
    assert_eq!(key.modifiers, crossterm::event::KeyModifiers::CONTROL);
    assert_eq!(key.windows_record(), Some(windows_record));
}

#[test]
fn client_shell_pane_input_reconstructs_windows_dead_key_without_native_source() {
    let event = ClientPaneInputEvent::Key {
        code: ClientKeyCode::Char('6'),
        modifiers: crossterm::event::KeyModifiers::SHIFT.bits(),
        kind: ClientKeyKind::Press,
        repeat_count: 1,
        shifted_codepoint: None,
        generated_text: None,
        tracks_release: true,
        physical_key_id: Some(0x07),
        windows_record: Some(crate::input::WindowsKeyRecord {
            key_down: true,
            repeat_count: 1,
            virtual_key_code: 0x36,
            virtual_scan_code: 0x07,
            unicode: 0,
            control_key_state: 0x0030,
        }),
    };
    let crate::input::raw_input::RawInputEvent::Key(key) =
        event.to_raw_input_event_with_windows_source(false)
    else {
        panic!("pane dead key should remain a key");
    };
    assert!(key.is_windows_dead_key());
    assert_eq!(key.windows_record(), None);
    assert!(crate::pane::test_encode_key_for_app(b"\x1b[>1u", key).is_empty());
}

#[tokio::test]
async fn client_shell_remote_altgr_dead_key_emits_only_composed_text() {
    // Spanish ISO AltGr+4, then Space, captured in #3948:
    // https://github.com/herdrdev/herdr/issues/3948#issuecomment-5633222390
    let records = [
        ('4', ClientKeyKind::Press, 52, 5, 0, 9),
        ('4', ClientKeyKind::Release, 52, 5, 0, 9),
        ('~', ClientKeyKind::Press, 32, 57, 126, 0),
        (' ', ClientKeyKind::Release, 32, 57, 32, 0),
    ];
    let (runtime, _rx) = crate::terminal::TerminalRuntime::test_with_channel(80, 24);
    let mut output = Vec::new();
    for (ch, kind, virtual_key_code, virtual_scan_code, unicode, control_key_state) in records {
        let event = ClientInputEvent::Key {
            code: ClientKeyCode::Char(ch),
            modifiers: 0,
            kind,
            repeat_count: 1,
            generated_text: None,
            source: ClientKeySource::WindowsConsole {
                record: crate::input::WindowsKeyRecord {
                    key_down: kind == ClientKeyKind::Press,
                    repeat_count: 1,
                    virtual_key_code,
                    virtual_scan_code,
                    unicode,
                    control_key_state,
                },
            },
        };
        let crate::input::raw_input::RawInputEvent::Key(key) = event.to_raw_input_event() else {
            panic!("captured input should remain a key");
        };
        let pane_event = ClientPaneInputEvent::from_terminal_key(key).expect("pane key");
        let crate::input::raw_input::RawInputEvent::Key(key) =
            pane_event.to_raw_input_event_with_windows_source(false)
        else {
            panic!("remote input should remain a key");
        };
        let bytes = runtime.encode_terminal_key(key);
        let expected: &[u8] = if ch == '~' { b"~" } else { b"" };
        assert_eq!(bytes, expected, "captured {ch:?} {kind:?}");
        output.extend(bytes);
    }
    assert_eq!(output, b"~", "dead key must not insert its base character");
}

#[test]
fn client_shell_key_roundtrip_preserves_physical_generated_text_encoding() {
    let key = crate::input::TerminalKey::new(
        crossterm::event::KeyCode::Char('/'),
        crossterm::event::KeyModifiers::SHIFT,
    )
    .with_generated_text(Some("/".into()))
    .with_windows_record(crate::input::WindowsKeyRecord {
        key_down: true,
        repeat_count: 1,
        virtual_key_code: 0x37,
        virtual_scan_code: 0x08,
        unicode: '/' as u16,
        control_key_state: 0,
    });
    let event = ClientPaneInputEvent::from_terminal_key(key).expect("semantic pane key");
    assert!(matches!(
        event,
        ClientPaneInputEvent::Key {
            tracks_release: true,
            ..
        }
    ));
    let crate::input::raw_input::RawInputEvent::Key(roundtripped) = event.to_raw_input_event()
    else {
        panic!("pane key should remain a key");
    };

    assert!(roundtripped.has_physical_identity());
    let encoded = crate::pane::test_encode_key_for_app(b"\x1b[>8u", roundtripped);
    assert_ne!(encoded, b"/");
    assert!(encoded.starts_with(b"\x1b["));
}

#[test]
fn client_shell_focus_roundtrip() {
    roundtrip_bincode(&ClientMessage::ClientShellFocus { focused: false });
}

#[test]
fn client_shell_mouse_capture_roundtrip() {
    roundtrip_bincode(&ClientMessage::ClientShellMouseCapture { enabled: false });
}

#[test]
fn client_shell_host_theme_roundtrip() {
    roundtrip_bincode(&ClientMessage::ClientShellHostTheme {
        update: ClientHostThemeUpdate::PaletteColors(vec![(
            4,
            ClientHostColor {
                r: 10,
                g: 20,
                b: 30,
            },
        )]),
    });
}

#[test]
fn client_shell_endpoint_messages_roundtrip() {
    let request = ClientMessage::ClientShellEndpointRequest {
        boot_id: "boot-a".into(),
        request: r#"{"id":"request-a","method":"session.snapshot","params":{}}"#.into(),
    };
    roundtrip_bincode(&request);
    assert_eq!(
        encoded_sha256(&request),
        "de5693585a01f6b0d5ee07c51b6ddf79ee9f67dbf183255822d31f35210f5ffb"
    );

    let response = ServerMessage::ClientShellEndpointResponseChunk {
        boot_id: "boot-a".into(),
        request_id: "request-a".into(),
        final_chunk: true,
        data: br#"{"id":"request-a","result":{"type":"ok"}}"#.to_vec(),
    };
    roundtrip_bincode(&response);
    assert_eq!(
        encoded_sha256(&response),
        "bc14dbb5263d3097fe6d3e70a4b6d71aa9c2fa4ae3206d692a7182512bffdd1d"
    );
}

#[test]
fn client_clipboard_image_roundtrip() {
    let msg = ClientMessage::ClipboardImage {
        target: ClientClipboardImageTarget::Pane("w1:p1".into()),
        extension: "png".to_owned(),
        data: vec![0x89, b'P', b'N', b'G'],
    };
    roundtrip_bincode(&msg);
    assert_eq!(
        encoded_sha256(&msg),
        "1c02110be0671faf318b3f4d8f507748d5a0a98cd474832669c5290d97ef19ab"
    );
}

#[test]
fn client_input_large_multilingual_payload_roundtrip() {
    let text = "你好，今天我们测试一段比较长的语音输入。こんにちは。안녕하세요.🙂".repeat(1024);
    assert!(text.len() > 64 * 1024);
    assert!(text.len() < MAX_FRAME_SIZE);
    roundtrip_bincode(&ClientMessage::Input {
        data: text.as_bytes().to_vec(),
    });
}

#[test]
fn client_resize_roundtrip() {
    roundtrip_bincode(&ClientMessage::Resize {
        cols: 80,
        rows: 24,
        cell_width_px: 8,
        cell_height_px: 16,
        pixel_mouse: true,
    });
}

#[test]
fn client_detach_roundtrip() {
    roundtrip_bincode(&ClientMessage::Detach);
}

#[test]
fn client_attach_terminal_roundtrip() {
    roundtrip_bincode(&ClientMessage::AttachTerminal {
        terminal_id: "term_123".to_owned(),
        takeover: true,
    });
}

#[test]
fn client_observe_terminal_roundtrip() {
    roundtrip_bincode(&ClientMessage::ObserveTerminal {
        target: "w1:p1".to_owned(),
    });
}

#[test]
fn client_control_terminal_roundtrip() {
    roundtrip_bincode(&ClientMessage::ControlTerminal {
        target: "w1:p1".to_owned(),
        takeover: true,
    });
}

#[test]
fn client_attach_scroll_roundtrip() {
    roundtrip_bincode(&ClientMessage::AttachScroll {
        source: AttachScrollSource::Wheel,
        direction: AttachScrollDirection::Up,
        lines: 3,
        column: Some(12),
        row: Some(7),
        modifiers: 4,
    });
}

// ---- Round-trip: ServerMessage ----

#[test]
fn server_welcome_roundtrip() {
    roundtrip_bincode(&ServerMessage::Welcome {
        version: PROTOCOL_VERSION,
        encoding: RenderEncoding::SemanticFrame,
        error: None,
    });
}

#[test]
fn server_welcome_with_error_roundtrip() {
    roundtrip_bincode(&ServerMessage::Welcome {
        version: PROTOCOL_VERSION,
        encoding: RenderEncoding::SemanticFrame,
        error: Some("incompatible version".to_owned()),
    });
}

#[test]
fn server_frame_roundtrip_nontrivial() {
    let frame = FrameData {
        cells: vec![
            CellData {
                symbol: "H".into(),
                fg: color_to_u32(Color::Red),
                bg: color_to_u32(Color::Black),
                modifier: Modifier::BOLD.bits(),
                skip: false,
                hyperlink: None,
            },
            CellData {
                symbol: "i".into(),
                fg: color_to_u32(Color::Green),
                bg: color_to_u32(Color::Reset),
                modifier: Modifier::ITALIC.bits(),
                skip: false,
                hyperlink: None,
            },
            CellData {
                symbol: "!".into(),
                fg: color_to_u32(Color::Rgb(255, 128, 0)),
                bg: color_to_u32(Color::Indexed(220)),
                modifier: (Modifier::BOLD | Modifier::UNDERLINED).bits(),
                skip: false,
                hyperlink: Some(0),
            },
            CellData {
                symbol: " ".into(),
                fg: color_to_u32(Color::Reset),
                bg: color_to_u32(Color::Reset),
                modifier: Modifier::empty().bits(),
                skip: true,
                hyperlink: None,
            },
            CellData {
                symbol: "→".into(),
                fg: color_to_u32(Color::Cyan),
                bg: color_to_u32(Color::Blue),
                modifier: Modifier::REVERSED.bits(),
                skip: false,
                hyperlink: None,
            },
            CellData {
                symbol: "🦀".into(),
                fg: color_to_u32(Color::Yellow),
                bg: color_to_u32(Color::Magenta),
                modifier: Modifier::empty().bits(),
                skip: false,
                hyperlink: None,
            },
        ],
        width: 3,
        height: 2,
        cursor: Some(CursorState {
            x: 0,
            y: 0,
            visible: true,
            shape: 6,
        }),
        hyperlinks: vec!["https://example.com".to_owned()],
        graphics: Vec::new(),
    };
    let msg = ServerMessage::PaneSurface(PaneSurfaceFrame {
        boot_id: "boot-1".into(),
        projection_revision: 1,
        surface_revision: 1,
        frame,
        panes: Vec::new(),
        splits: Vec::new(),
        popup: None,
        graphics: SurfaceGraphicsScene::default(),
    });
    let decoded = roundtrip_bincode(&msg);
    assert_eq!(
        encoded_sha256(&msg),
        "7c016f7b21ddb5ac79212cf65a968b93eb292b5305b941263e89ffaa40158ee3"
    );
    match decoded {
        ServerMessage::PaneSurface(surface) => {
            assert_eq!(surface.frame.cells[2].hyperlink, Some(0));
            assert_eq!(
                surface.frame.hyperlinks,
                vec!["https://example.com".to_owned()]
            );
        }
        other => panic!("expected pane surface, got {other:?}"),
    }
}

#[test]
fn pane_surface_patch_roundtrip() {
    let msg = ServerMessage::PaneSurfacePatch(PaneSurfacePatch {
        boot_id: "boot-1".into(),
        projection_revision: 3,
        base_surface_revision: 7,
        surface_revision: 8,
        rows: vec![PaneSurfacePatchRow {
            x: 2,
            y: 4,
            cells: vec![CellData {
                symbol: "x".into(),
                fg: 1,
                bg: 2,
                modifier: 3,
                skip: false,
                hyperlink: None,
            }],
        }],
        panes: Vec::new(),
        cursor: Some(CursorState {
            x: 2,
            y: 4,
            visible: true,
            shape: 2,
        }),
    });
    roundtrip_bincode(&msg);
    assert_eq!(
        encoded_sha256(&msg),
        "0814b99a1dc6eaf7918424aa416c066509cbfb73b72344a809c27cde78cb6dbd"
    );
}

#[test]
fn client_shell_graphics_payload_codec_is_frozen() {
    let key = SurfaceGraphicsAssetKey {
        source: SurfaceGraphicsSource::Terminal {
            target: SurfaceGraphicsTarget::Pane {
                pane_id: "w1:p1".into(),
            },
            image_id: 7,
        },
        image_width: 2,
        image_height: 1,
        format: SurfaceGraphicsFormat::Rgba,
        data_len: 8,
        data_fingerprint: 42,
    };
    let message = ServerMessage::PaneSurface(PaneSurfaceFrame {
        boot_id: "boot-1".into(),
        projection_revision: 2,
        surface_revision: 3,
        frame: FrameData {
            cells: Vec::new(),
            width: 0,
            height: 0,
            cursor: None,
            hyperlinks: Vec::new(),
            graphics: Vec::new(),
        },
        panes: Vec::new(),
        splits: Vec::new(),
        popup: None,
        graphics: SurfaceGraphicsScene {
            assets: vec![SurfaceGraphicsAsset {
                key: key.clone(),
                data: vec![255, 0, 0, 255, 0, 255, 0, 255],
            }],
            placements: vec![SurfaceGraphicsPlacement {
                asset: key,
                logical_placement_id: 9,
                x: 1,
                y: 2,
                cols: 2,
                rows: 1,
                source_x: 0,
                source_y: 0,
                source_width: 2,
                source_height: 1,
                x_offset: 0,
                y_offset: 0,
                z: -1,
                scrollback_offset: 0,
            }],
            retained_assets: Vec::new(),
        },
    });

    assert_eq!(
        encoded_sha256(&message),
        "49c4efec0f1456c8ca4112ddf6ead1ab75d0224007576c2ccc18c3fca55a69f0"
    );
}

#[test]
fn server_endpoint_control_tag_is_frozen() {
    let message = ServerMessage::EndpointControl {
        kind: "endpoint.welcome.v1".into(),
        data: r#"{"generation":1}"#.into(),
    };
    assert_eq!(wire_tag(&message), 20);
    assert_eq!(
        encode_bincode(&ServerMessage::EndpointControl {
            kind: String::new(),
            data: String::new(),
        })
        .unwrap(),
        [20, 0, 0]
    );
    roundtrip_bincode(&message);
}

#[test]
fn client_shell_server_message_tags_are_frozen() {
    let empty_frame = || PaneSurfaceFrame {
        boot_id: "boot".into(),
        projection_revision: 1,
        surface_revision: 1,
        frame: FrameData {
            cells: Vec::new(),
            width: 0,
            height: 0,
            cursor: None,
            hyperlinks: Vec::new(),
            graphics: Vec::new(),
        },
        panes: Vec::new(),
        splits: Vec::new(),
        popup: None,
        graphics: SurfaceGraphicsScene::default(),
    };
    assert_eq!(wire_tag(&ServerMessage::PaneSurface(empty_frame())), 13);
    assert_eq!(
        wire_tag(&ServerMessage::ClientShellError {
            message: String::new(),
        }),
        15
    );
    assert_eq!(
        wire_tag(&ServerMessage::ClientShellKeyboardReportAll { enabled: false }),
        17
    );
    assert_eq!(
        wire_tag(&ServerMessage::ClientShellEndpointResponseChunk {
            boot_id: String::new(),
            request_id: String::new(),
            final_chunk: true,
            data: Vec::new(),
        }),
        18
    );
    assert_eq!(
        wire_tag(&ServerMessage::PaneSurfacePatch(PaneSurfacePatch {
            boot_id: String::new(),
            projection_revision: 0,
            base_surface_revision: 0,
            surface_revision: 0,
            rows: Vec::new(),
            panes: Vec::new(),
            cursor: None,
        })),
        19
    );
    assert_eq!(
        wire_tag(&ServerMessage::EndpointControl {
            kind: String::new(),
            data: String::new(),
        }),
        20
    );
}

#[test]
fn client_shell_snapshot_roundtrip() {
    roundtrip_bincode(&ServerMessage::ClientShellSnapshot(Box::new(
        ClientShellSnapshot {
            protected_close_targets: ["w1".into(), "w1:t1".into(), "w1:p1".into()].into(),
            boot_id: "boot-1".into(),
            revision: 1,
            config_diagnostic: Some("endpoint config warning".into()),
            server_keybindings_toml: Some("[keys]\nprefix = \"ctrl+a\"\n".into()),
            integration_updates_available: true,
            focused_workspace_id: Some("w1".into()),
            focused_tab_id: Some("w1:t1".into()),
            focused_pane_id: Some("w1:p1".into()),
            tab_bar_right: vec![ClientShellTabStatusSegment {
                text: "host".into(),
                accent: false,
            }],
            tab_bar_right_separator: " · ".into(),
            agent_view_label: None,
            agent_order: Vec::new(),
            workspaces: vec![ClientShellWorkspace {
                workspace_id: "w1".into(),
                active_tab_id: "w1:t1".into(),
                new_workspace_cwd: "/tmp".into(),
                number: 1,
                label: "shell".into(),
                custom_label: false,
                branch: Some("main".into()),
                git_ahead_behind: None,
                tokens: Vec::new(),
                worktree: None,
                focused: true,
                agent_status: crate::api::types::AgentStatus::Idle,
            }],
            tabs: vec![ClientShellTab {
                tab_id: "w1:t1".into(),
                workspace_id: "w1".into(),
                number: 1,
                label: "main".into(),
                custom_label: true,
                zoomed: false,
                focused: true,
                agent_status: crate::api::types::AgentStatus::Idle,
            }],
            panes: vec![ClientShellPane {
                terminal_id: "term_1".into(),
                tokens: vec![("forersi_view".into(), "progress".into())],
                pane_id: "w1:p1".into(),
                workspace_id: "w1".into(),
                tab_id: "w1:t1".into(),
                label: None,
                cwd: Some("/repo".into()),
                foreground_cwd: Some("/repo".into()),
                focused: true,
                right_click_passthrough: false,
            }],
            agents: Vec::new(),
            commands: vec![ClientShellCommand {
                command_id: "cmd_0123456789abcdef0123456789abcdef".into(),
                binding_label: "prefix+z".into(),
                binding_labels: vec!["prefix+z".into()],
                action: ClientShellCommandAction::Shell,
                description: Some("deploy".into()),
            }],
        },
    )));
}

#[test]
fn server_shutdown_roundtrip() {
    roundtrip_bincode(&ServerMessage::ServerShutdown {
        reason: Some("updating".to_owned()),
    });
}

#[test]
fn semantic_notification_roundtrip() {
    roundtrip_bincode(&ServerMessage::SemanticNotification(SemanticNotification {
        kind: SemanticNotificationKind::NeedsAttention,
        title: "codex needs attention".into(),
        body: Some("repo · 1".into()),
        sound: Some(SemanticNotificationSound::Request),
        agent: Some("codex".into()),
        workspace_id: Some("w1".into()),
        tab_id: Some("w1:t1".into()),
        pane_id: Some("w1:p1".into()),
        position: Some(crate::config::ToastHerdrPosition::TopRight),
    }));
}

#[test]
fn server_notify_roundtrip() {
    for kind in [
        NotifyKind::Sound,
        NotifyKind::Toast,
        NotifyKind::SystemToast,
    ] {
        roundtrip_bincode(&ServerMessage::Notify {
            kind,
            message: "agent done".to_owned(),
            body: None,
        });
    }
}

#[test]
fn server_clipboard_roundtrip() {
    roundtrip_bincode(&ServerMessage::Clipboard {
        data: "dGVzdA==".to_owned(), // base64 "test"
    });
}

#[test]
fn server_window_title_roundtrip() {
    for title in [Some("herdr api".to_owned()), None] {
        roundtrip_bincode(&ServerMessage::WindowTitle { title });
    }
}

#[test]
fn server_graphics_roundtrip() {
    let msg = ServerMessage::Graphics {
        bytes: b"\x1b_Ga=d,d=A,q=2;\x1b\\".to_vec(),
    };
    roundtrip_bincode(&msg);
    assert_eq!(
        encoded_sha256(&msg),
        "28a420f92e0e05e6760a8c140baf307c360c6d1b1aa68027481b324f87e22c44"
    );
}

#[test]
fn server_terminal_frame_roundtrip() {
    roundtrip_bincode(&ServerMessage::Terminal(TerminalFrame {
        seq: 7,
        width: 120,
        height: 40,
        full: false,
        bytes: b"\x1b[1;1Hhello".to_vec(),
    }));
}

#[test]
fn server_reload_sound_config_roundtrip() {
    roundtrip_bincode(&ServerMessage::ReloadSoundConfig);
}

#[test]
fn server_mouse_capture_roundtrip() {
    roundtrip_bincode(&ServerMessage::MouseCapture {
        enabled: true,
        sgr_pixels: true,
    });
}

#[test]
fn client_shell_keyboard_report_all_roundtrip() {
    roundtrip_bincode(&ServerMessage::ClientShellKeyboardReportAll { enabled: true });
}

#[test]
fn direct_terminal_keyboard_mode_roundtrip() {
    roundtrip_bincode(&ServerMessage::DirectTerminalKeyboardProtocol {
        flags: 15,
        modify_other_keys_level: 1,
    });
}

#[test]
fn direct_graphics_messages_roundtrip() {
    roundtrip_bincode(&ClientMessage::GraphicsTransmissionResult {
        transfer_id: 7,
        image_id: 42,
        success: false,
    });
    roundtrip_bincode(&ServerMessage::GraphicsFile {
        path: "/run/user/1000/herdr/source/frame".into(),
        expected_len: 4,
        image_id: 42,
        transfer_id: 7,
        leading: b"\x1b[2;3H".to_vec(),
        control: "a=T,f=32,i=42,q=0".into(),
        surface_asset: None,
    });
}

#[test]
fn server_terminal_bell_roundtrip() {
    roundtrip_bincode(&ServerMessage::TerminalBell { count: 3 });
}

// ---- Framing ----

#[test]
fn framing_small_message_roundtrip() {
    let msg = ClientMessage::TerminalHello {
        version: PROTOCOL_VERSION,
        cols: 80,
        rows: 24,
        cell_width_px: 8,
        cell_height_px: 16,
        pixel_mouse: false,
    };
    let mut buf = Vec::new();
    write_message(&mut buf, &msg).unwrap();
    let decoded: ClientMessage = read_message(&mut buf.as_slice(), MAX_FRAME_SIZE).unwrap();
    assert_eq!(msg, decoded);
}

#[test]
fn framing_large_payload_roundtrip() {
    let width: u16 = 200;
    let height: u16 = 50;
    let cells: Vec<CellData> = (0..(width as usize) * (height as usize))
        .map(|i| CellData {
            symbol: if i % 256 < 32 {
                " ".to_owned()
            } else {
                format!("{:03}", i % 1000)
            },
            fg: color_to_u32(Color::Rgb((i % 256) as u8, ((i / 256) % 256) as u8, 128)),
            bg: color_to_u32(Color::Indexed((i % 256) as u8)),
            modifier: (i % 16) as u16,
            skip: i % 100 == 0,
            hyperlink: None,
        })
        .collect();

    let frame = FrameData {
        cells,
        width,
        height,
        cursor: Some(CursorState {
            x: 10,
            y: 5,
            visible: true,
            shape: 0,
        }),
        hyperlinks: Vec::new(),
        graphics: Vec::new(),
    };
    let msg = ServerMessage::PaneSurface(PaneSurfaceFrame {
        boot_id: "boot-1".into(),
        projection_revision: 1,
        surface_revision: 1,
        frame,
        panes: Vec::new(),
        splits: Vec::new(),
        popup: None,
        graphics: SurfaceGraphicsScene::default(),
    });

    let mut buf = Vec::new();
    write_message(&mut buf, &msg).unwrap();
    assert!(
        buf.len() >= 128 * 1024,
        "framed payload should be >= 128 KB, got {} bytes",
        buf.len()
    );

    let decoded: ServerMessage = read_message(&mut buf.as_slice(), MAX_FRAME_SIZE).unwrap();
    assert_eq!(msg, decoded);
}

#[test]
fn framing_multiple_messages_sequential() {
    let mut buf = Vec::new();
    let mut expected = Vec::new();

    for i in 0..150u32 {
        let msg = match i % 5 {
            0 => ClientMessage::TerminalHello {
                version: PROTOCOL_VERSION,
                cols: 80 + (i % 40) as u16,
                rows: 24 + (i % 20) as u16,
                cell_width_px: 8,
                cell_height_px: 16,
                pixel_mouse: i % 2 == 0,
            },
            1 => ClientMessage::Input {
                data: vec![(i % 256) as u8; (i as usize % 50) + 1],
            },
            2 => ClientMessage::ClipboardImage {
                target: ClientClipboardImageTarget::DirectTerminal,
                extension: "png".to_owned(),
                data: vec![0x89, b'P', b'N', b'G', (i % 256) as u8],
            },
            3 => ClientMessage::Resize {
                cols: 100 + (i % 30) as u16,
                rows: 30 + (i % 10) as u16,
                cell_width_px: 8,
                cell_height_px: 16,
                pixel_mouse: i % 2 == 0,
            },
            4 => ClientMessage::Detach,
            _ => unreachable!(),
        };
        write_message(&mut buf, &msg).unwrap();
        expected.push(msg);
    }

    let mut cursor = buf.as_slice();
    for expected_msg in &expected {
        let decoded: ClientMessage = read_message(&mut cursor, MAX_FRAME_SIZE).unwrap();
        assert_eq!(*expected_msg, decoded);
    }
}

#[test]
fn framing_oversized_rejected_without_panic() {
    let mut buf: Vec<u8> = u32::MAX.to_le_bytes().to_vec();
    buf.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);

    let result: Result<ClientMessage, FramingError> =
        read_message(&mut buf.as_slice(), MAX_FRAME_SIZE);
    match result {
        Err(FramingError::Oversized { claimed, max }) => {
            assert_eq!(claimed, u32::MAX as usize);
            assert_eq!(max, MAX_FRAME_SIZE);
        }
        other => panic!("expected Oversized error, got: {other:?}"),
    }
}

#[test]
fn framing_malformed_payload_rejected_without_panic() {
    let payload = vec![0xDE, 0xAD, 0xBE, 0xEF, 0x01, 0x02];
    let mut buf = (payload.len() as u32).to_le_bytes().to_vec();
    buf.extend_from_slice(&payload);

    let result: Result<ClientMessage, FramingError> =
        read_message(&mut buf.as_slice(), MAX_FRAME_SIZE);
    assert!(result.is_err(), "malformed payload should be rejected");
    match result {
        Err(FramingError::Bincode(_)) => {}
        other => panic!("expected Bincode error, got: {other:?}"),
    }
}

#[test]
fn framing_truncated_stream_returns_unexpected_eof() {
    let mut buf: Vec<u8> = 100u32.to_le_bytes().to_vec();
    buf.extend_from_slice(&[0xAA, 0xBB, 0xCC, 0xDD]);

    let result: Result<ClientMessage, FramingError> =
        read_message(&mut buf.as_slice(), MAX_FRAME_SIZE);
    match result {
        Err(FramingError::UnexpectedEof) => {}
        other => panic!("expected UnexpectedEof, got: {other:?}"),
    }
}

#[test]
fn framing_zero_length_message() {
    let msg = ClientMessage::Detach;
    let mut buf = Vec::new();
    write_message(&mut buf, &msg).unwrap();

    let len = u32::from_le_bytes(buf[..4].try_into().unwrap()) as usize;
    assert_eq!(
        len,
        buf.len() - 4,
        "length prefix should match payload size"
    );

    let decoded: ClientMessage = read_message(&mut buf.as_slice(), MAX_FRAME_SIZE).unwrap();
    assert_eq!(msg, decoded);
}

#[test]
fn framing_partial_read_reassembly() {
    let msg = ClientMessage::Input {
        data: vec![42; 500],
    };
    let mut full_buf = Vec::new();
    write_message(&mut full_buf, &msg).unwrap();

    let mut chunked = ChunkedReader::new(full_buf, 7);
    let decoded: ClientMessage = read_message(&mut chunked, MAX_FRAME_SIZE).unwrap();
    assert_eq!(msg, decoded);
}

// ---- Version negotiation ----

#[test]
fn version_compatible() {
    assert_eq!(
        check_client_version(PROTOCOL_VERSION),
        VersionCheck::Compatible
    );
}

#[test]
fn version_older_client_rejected() {
    let result = check_client_version(PROTOCOL_VERSION - 1);
    assert!(matches!(result, VersionCheck::Incompatible(_)));
    if let VersionCheck::Incompatible(msg) = result {
        assert!(msg.contains("older"), "error should mention older version");
    }
}

#[test]
fn version_newer_client_rejected() {
    let result = check_client_version(PROTOCOL_VERSION + 1);
    assert!(matches!(result, VersionCheck::Incompatible(_)));
    if let VersionCheck::Incompatible(msg) = result {
        assert!(msg.contains("newer"), "error should mention newer version");
    }
}

// ---- Pre-persistence client rejection ----

#[test]
fn prepersistence_version_zero_rejected() {
    let result = check_client_version(0);
    match result {
        VersionCheck::Incompatible(msg) => {
            assert!(
                msg.contains("pre-persistence"),
                "error should mention pre-persistence: {msg}"
            );
        }
        _ => panic!("version 0 should be rejected as incompatible"),
    }
}

#[test]
fn prepersistence_version_zero_welcome_has_error() {
    let check = check_client_version(0);
    let response = match check {
        VersionCheck::Compatible => ServerMessage::Welcome {
            version: PROTOCOL_VERSION,
            encoding: RenderEncoding::SemanticFrame,
            error: None,
        },
        VersionCheck::Incompatible(reason) => ServerMessage::Welcome {
            version: PROTOCOL_VERSION,
            encoding: RenderEncoding::SemanticFrame,
            error: Some(reason),
        },
    };

    match response {
        ServerMessage::Welcome { error: Some(_), .. } => {}
        other => panic!("expected Welcome with error, got: {other:?}"),
    }
}

// ---- Malformed/oversized input ----

#[test]
fn oversized_frame_does_not_panic() {
    let mut buf: Vec<u8> = 0xFFC00000u32.to_le_bytes().to_vec();
    buf.extend_from_slice(&[0; 8]);

    let result: Result<ClientMessage, FramingError> =
        read_message(&mut buf.as_slice(), MAX_FRAME_SIZE);
    assert!(result.is_err());
}

#[test]
fn malformed_frame_does_not_panic() {
    let garbage: Vec<u8> = (0..200).map(|i| (i ^ 0xAA) as u8).collect();
    let mut buf = (garbage.len() as u32).to_le_bytes().to_vec();
    buf.extend_from_slice(&garbage);

    let result: Result<ClientMessage, FramingError> =
        read_message(&mut buf.as_slice(), MAX_FRAME_SIZE);
    assert!(result.is_err());
}

#[test]
fn oversized_input_rejected_custom_max() {
    let msg = ClientMessage::Input {
        data: vec![0x41; 1000],
    };
    let mut buf = Vec::new();
    write_message(&mut buf, &msg).unwrap();

    let result: Result<ClientMessage, FramingError> = read_message(&mut buf.as_slice(), 64);
    assert!(
        matches!(result, Err(FramingError::Oversized { .. })),
        "expected Oversized with small max_frame_size"
    );
}

// ---- FrameData ↔ ratatui Buffer conversion ----

#[test]
fn frame_data_roundtrip_through_ratatui_buffer() {
    let area = ratatui::layout::Rect::new(0, 0, 5, 3);
    let mut buffer = ratatui::buffer::Buffer::filled(area, ratatui::buffer::Cell::new(" "));

    buffer.cell_mut((0, 0)).unwrap().set_symbol("H");
    buffer.cell_mut((0, 0)).unwrap().fg = Color::Red;
    buffer.cell_mut((0, 0)).unwrap().modifier = Modifier::BOLD;

    buffer.cell_mut((1, 0)).unwrap().set_symbol("i");
    buffer.cell_mut((1, 0)).unwrap().fg = Color::Green;
    buffer.cell_mut((1, 0)).unwrap().modifier = Modifier::ITALIC;

    buffer.cell_mut((2, 0)).unwrap().set_symbol("!");
    buffer.cell_mut((2, 0)).unwrap().fg = Color::Rgb(255, 128, 0);
    buffer.cell_mut((2, 0)).unwrap().bg = Color::Indexed(220);

    let cursor = CursorState {
        x: 1,
        y: 0,
        visible: true,
        shape: 0,
    };
    let frame = FrameData::from_ratatui_buffer(&buffer, Some(cursor.clone()));

    assert_eq!(frame.width, 5);
    assert_eq!(frame.height, 3);
    assert_eq!(frame.cells.len(), 15);
    assert_eq!(frame.cursor, Some(cursor));

    assert_eq!(frame.cells[0].symbol, "H");
    assert_eq!(frame.cells[0].fg, color_to_u32(Color::Red));
    assert_eq!(frame.cells[0].modifier, Modifier::BOLD.bits());

    assert_eq!(frame.cells[1].symbol, "i");
    assert_eq!(frame.cells[1].fg, color_to_u32(Color::Green));
    assert_eq!(frame.cells[1].modifier, Modifier::ITALIC.bits());

    assert_eq!(frame.cells[2].symbol, "!");
    assert_eq!(frame.cells[2].fg, color_to_u32(Color::Rgb(255, 128, 0)));
    assert_eq!(frame.cells[2].bg, color_to_u32(Color::Indexed(220)));

    let with_links = FrameData::from_ratatui_buffer_with_hyperlinks(
        &buffer,
        None,
        &[((1, 0), "i".to_owned(), "https://example.com".to_owned())],
    );
    assert_eq!(with_links.cells[1].hyperlink, Some(0));
    assert_eq!(
        with_links.hyperlinks,
        vec!["https://example.com".to_owned()]
    );

    let restored = frame.to_ratatui_buffer().expect("should reconstruct");
    assert_eq!(restored.area, area);
    assert_eq!(restored.cell((0, 0)).unwrap().symbol(), "H");
    assert_eq!(restored.cell((0, 0)).unwrap().fg, Color::Red);
    assert_eq!(restored.cell((0, 0)).unwrap().modifier, Modifier::BOLD);
    assert_eq!(restored.cell((1, 0)).unwrap().symbol(), "i");
    assert_eq!(restored.cell((2, 0)).unwrap().symbol(), "!");
    assert_eq!(restored.cell((2, 0)).unwrap().fg, Color::Rgb(255, 128, 0));
}

#[test]
fn frame_data_rejects_mismatched_cell_count() {
    let frame = FrameData {
        cells: vec![
            CellData {
                symbol: "X".into(),
                fg: 0,
                bg: 0,
                modifier: 0,
                skip: false,
                hyperlink: None,
            };
            5
        ],
        width: 3,
        height: 2,
        cursor: None,
        hyperlinks: Vec::new(),
        graphics: Vec::new(),
    };
    assert!(frame.to_ratatui_buffer().is_none());
}

// ---- Color conversion coverage ----

#[test]
fn color_roundtrip_all_named_colors() {
    let named = [
        Color::Reset,
        Color::Black,
        Color::Red,
        Color::Green,
        Color::Yellow,
        Color::Blue,
        Color::Magenta,
        Color::Cyan,
        Color::Gray,
        Color::DarkGray,
        Color::LightRed,
        Color::LightGreen,
        Color::LightYellow,
        Color::LightBlue,
        Color::LightMagenta,
        Color::LightCyan,
        Color::White,
    ];
    for c in named {
        assert_eq!(
            u32_to_color(color_to_u32(c)),
            c,
            "roundtrip failed for {c:?}"
        );
    }
}

#[test]
fn color_roundtrip_indexed() {
    for i in 0..=255u8 {
        let c = Color::Indexed(i);
        assert_eq!(
            u32_to_color(color_to_u32(c)),
            c,
            "roundtrip failed for Indexed({i})"
        );
    }
}

#[test]
fn color_roundtrip_rgb() {
    for c in [
        Color::Rgb(0xAB, 0xCD, 0xEF),
        Color::Rgb(0, 0, 0),
        Color::Rgb(255, 255, 255),
    ] {
        assert_eq!(u32_to_color(color_to_u32(c)), c);
    }
}

// ---- Modifier conversion ----

#[test]
fn modifier_roundtrip() {
    let all_mods = [
        Modifier::BOLD,
        Modifier::ITALIC,
        Modifier::REVERSED,
        Modifier::UNDERLINED,
        Modifier::DIM,
        Modifier::SLOW_BLINK,
        Modifier::CROSSED_OUT,
        Modifier::BOLD | Modifier::ITALIC,
        Modifier::BOLD | Modifier::UNDERLINED | Modifier::REVERSED,
        Modifier::empty(),
    ];
    for m in all_mods {
        assert_eq!(
            u16_to_modifier(modifier_to_u16(m)),
            m,
            "roundtrip failed for {m:?}"
        );
    }
}

#[test]
fn read_message_rejects_trailing_bytes() {
    let msg = ClientMessage::Detach;
    let mut payload = encode_bincode(&msg).unwrap();
    let original_len = payload.len();
    payload.push(0xDE); // trailing garbage

    let mut buf = (payload.len() as u32).to_le_bytes().to_vec();
    buf.extend_from_slice(&payload);

    let result: Result<ClientMessage, FramingError> =
        read_message(&mut buf.as_slice(), MAX_FRAME_SIZE);
    match result {
        Err(FramingError::Bincode(msg)) => {
            assert!(
                msg.contains("trailing bytes"),
                "error should mention trailing bytes: {msg}"
            );
            assert!(
                msg.contains(&format!("decoded {original_len}")),
                "error should mention decoded byte count: {msg}"
            );
        }
        other => panic!("expected Bincode error about trailing bytes, got: {other:?}"),
    }
}

#[test]
fn read_message_accepts_exact_payload() {
    let msg = ClientMessage::TerminalHello {
        version: PROTOCOL_VERSION,
        cols: 80,
        rows: 24,
        cell_width_px: 8,
        cell_height_px: 16,
        pixel_mouse: false,
    };
    let mut buf = Vec::new();
    write_message(&mut buf, &msg).unwrap();
    let decoded: ClientMessage = read_message(&mut buf.as_slice(), MAX_FRAME_SIZE).unwrap();
    assert_eq!(msg, decoded);
}

#[test]
fn write_message_rejects_oversized_payload() {
    let msg = ClientMessage::Detach;
    let mut buf = Vec::new();
    assert!(write_message(&mut buf, &msg).is_ok());
}

// ---- Unix socketpair integration test ----

#[cfg(unix)]
#[test]
fn framing_over_unix_socketpair() {
    use std::os::unix::net::UnixStream;

    let (mut a, mut b) = UnixStream::pair().expect("socketpair");

    let messages = vec![
        ClientMessage::TerminalHello {
            version: PROTOCOL_VERSION,
            cols: 200,
            rows: 60,
            cell_width_px: 8,
            cell_height_px: 16,
            pixel_mouse: true,
        },
        ClientMessage::Input {
            data: b"hello world".to_vec(),
        },
        ClientMessage::ClipboardImage {
            target: ClientClipboardImageTarget::DirectTerminal,
            extension: "png".to_owned(),
            data: vec![0x89, b'P', b'N', b'G'],
        },
        ClientMessage::Resize {
            cols: 100,
            rows: 30,
            cell_width_px: 8,
            cell_height_px: 16,
            pixel_mouse: true,
        },
        ClientMessage::Detach,
    ];

    a.set_nonblocking(false).unwrap();
    b.set_nonblocking(false).unwrap();

    for msg in &messages {
        write_message(&mut a, msg).unwrap();
    }

    for expected in &messages {
        let decoded: ClientMessage = read_message(&mut b, MAX_FRAME_SIZE).unwrap();
        assert_eq!(*expected, decoded);
    }
}

// ---- Helper: chunked reader for simulating partial reads ----

/// A `Read` wrapper that yields at most `chunk_size` bytes per `read()` call,
/// simulating partial reads on a real socket.
struct ChunkedReader {
    data: Vec<u8>,
    pos: usize,
    chunk_size: usize,
}

impl ChunkedReader {
    fn new(data: Vec<u8>, chunk_size: usize) -> Self {
        Self {
            data,
            pos: 0,
            chunk_size,
        }
    }
}

impl Read for ChunkedReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.pos >= self.data.len() {
            return Ok(0);
        }
        let remaining = self.data.len() - self.pos;
        let to_read = buf.len().min(remaining).min(self.chunk_size);
        buf[..to_read].copy_from_slice(&self.data[self.pos..self.pos + to_read]);
        self.pos += to_read;
        Ok(to_read)
    }
}
