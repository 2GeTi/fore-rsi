use super::mapper::windows_record_modifiers;
use super::pump::decode_win32_paste_payload;
use super::*;
use crate::input::WindowsKeyRecord;

#[cfg(windows)]
#[test]
fn host_default_color_replies_reach_shell_without_pane_input() {
    use crate::protocol::{
        ClientHostColor, ClientHostDefaultColorKind, ClientHostThemeUpdate, ClientMessage,
    };

    let mut translator = WindowsInputTranslator::default();
    translator
        .pump
        .framer
        .host_default_color_query_sent(std::time::Duration::from_secs(1));
    assert!(translator.translate(key_char('\x1b')).is_empty());
    for _ in 0..3 {
        assert!(translator.idle().is_empty());
    }
    assert!(matches!(
        translator
            .translate(key_vk_with_unicode(0x41, 'a', 0))
            .as_slice(),
        [crate::protocol::ClientInputEvent::Key {
            code: crate::protocol::ClientKeyCode::Char('a'),
            ..
        }]
    ));

    let events = "]10;rgb:aaaa/bbbb/cccc\x1b\\\x1b]11;rgb:1111/2222/3333\x1b\\"
        .chars()
        .map(key_char)
        .flat_map(|record| translator.translate(record))
        .collect::<Vec<_>>();
    let mut shell = crate::client::shell::ClientShellState::new(
        crate::client::shell::ClientShellConfig::from_config(&crate::config::Config::default()),
    );
    let outcome = shell.handle_client_events(&events);
    assert_eq!(
        outcome.requests,
        vec![
            ClientMessage::ClientShellHostTheme {
                update: ClientHostThemeUpdate::DefaultColor {
                    kind: ClientHostDefaultColorKind::Foreground,
                    color: ClientHostColor {
                        r: 0xaa,
                        g: 0xbb,
                        b: 0xcc,
                    },
                },
            },
            ClientMessage::ClientShellHostTheme {
                update: ClientHostThemeUpdate::DefaultColor {
                    kind: ClientHostDefaultColorKind::Background,
                    color: ClientHostColor {
                        r: 0x11,
                        g: 0x22,
                        b: 0x33,
                    },
                },
            },
        ]
    );
    assert!(outcome.actions.is_empty());
}

#[cfg(windows)]
#[test]
fn ctrl_bracket_precedes_next_key_while_host_color_reply_is_pending() {
    let mut translator = WindowsInputTranslator::default();
    translator
        .pump
        .framer
        .host_default_color_query_sent(std::time::Duration::from_secs(1));
    assert!(translator
        .translate(key_vk_with_utf16_mods(0xdb, 0x1b, 0x0008))
        .is_empty());
    let events = translator.translate(key_vk_with_unicode(0x0d, '\r', 0));
    assert!(matches!(
        events.as_slice(),
        [
            crate::protocol::ClientInputEvent::Key {
                code: crate::protocol::ClientKeyCode::Esc,
                ..
            },
            crate::protocol::ClientInputEvent::Key {
                code: crate::protocol::ClientKeyCode::Enter,
                ..
            }
        ]
    ));
}

#[cfg(windows)]
#[test]
fn ctrl_bracket_idle_does_not_cancel_later_host_color_reply() {
    let mut translator = WindowsInputTranslator::default();
    translator
        .pump
        .framer
        .host_default_color_query_sent(std::time::Duration::from_secs(1));
    assert!(translator
        .translate(key_vk_with_utf16_mods(0xdb, 0x1b, 0x0008))
        .is_empty());
    assert!(matches!(
        translator.idle().as_slice(),
        [crate::protocol::ClientInputEvent::Key {
            code: crate::protocol::ClientKeyCode::Esc,
            ..
        }]
    ));
    assert!(translator.translate(key_char('\x1b')).is_empty());
    assert!(translator.idle().is_empty());
    let events = "]10;rgb:aaaa/bbbb/cccc\x1b\\"
        .chars()
        .map(key_char)
        .flat_map(|record| translator.translate(record))
        .collect::<Vec<_>>();
    assert!(matches!(
        events.as_slice(),
        [crate::protocol::ClientInputEvent::HostDefaultColor {
            kind: crate::protocol::ClientHostDefaultColorKind::Foreground,
            ..
        }]
    ));
}

#[cfg(windows)]
#[test]
fn serialized_host_reply_escape_survives_intervening_key() {
    let mut translator = WindowsInputTranslator::default();
    translator
        .pump
        .framer
        .host_default_color_query_sent(std::time::Duration::from_secs(1));
    for record in win32_input_mode_encoded_raw_bytes(b"\x1b") {
        assert!(translator.translate(record).is_empty());
    }
    let key_events = translator.translate(key_vk_with_unicode(0x0d, '\r', 0));
    assert!(matches!(
        key_events.as_slice(),
        [crate::protocol::ClientInputEvent::Key {
            code: crate::protocol::ClientKeyCode::Enter,
            ..
        }]
    ));
    let events = "]10;rgb:aaaa/bbbb/cccc\x1b\\"
        .chars()
        .map(key_char)
        .flat_map(|record| translator.translate(record))
        .collect::<Vec<_>>();
    assert!(matches!(
        events.as_slice(),
        [crate::protocol::ClientInputEvent::HostDefaultColor {
            kind: crate::protocol::ClientHostDefaultColorKind::Foreground,
            ..
        }]
    ));
}

#[cfg(windows)]
#[test]
fn expired_host_color_reply_tail_does_not_swallow_semantic_key() {
    let mut translator = WindowsInputTranslator::default();
    translator
        .pump
        .framer
        .host_default_color_query_sent(std::time::Duration::ZERO);
    for record in "\x1b]11;rgb:1111/".chars().map(key_char) {
        assert!(translator.translate(record).is_empty());
    }
    assert!(translator.idle().is_empty());
    assert!(matches!(
        translator
            .translate(key_vk_with_unicode(0x0d, '\r', 0))
            .as_slice(),
        [crate::protocol::ClientInputEvent::Key {
            code: crate::protocol::ClientKeyCode::Enter,
            ..
        }]
    ));
    for record in "2222/3333\x1b\\".chars().map(key_char) {
        assert!(translator.translate(record).is_empty());
    }
    assert!(matches!(
        translator
            .translate(key_vk_with_unicode(0x41, 'a', 0))
            .as_slice(),
        [crate::protocol::ClientInputEvent::Key {
            code: crate::protocol::ClientKeyCode::Char('a'),
            ..
        }]
    ));
}

#[cfg(windows)]
#[test]
fn unanswered_host_color_query_stops_holding_escape() {
    let mut translator = WindowsInputTranslator::default();
    translator
        .pump
        .framer
        .host_default_color_query_sent(std::time::Duration::from_millis(1));
    std::thread::sleep(std::time::Duration::from_millis(10));
    assert!(translator.translate(key_char('\x1b')).is_empty());
    assert!(matches!(
        translator.idle().as_slice(),
        [crate::protocol::ClientInputEvent::Key {
            code: crate::protocol::ClientKeyCode::Esc,
            ..
        }]
    ));
}

fn key_char(ch: char) -> WindowsInputRecord {
    WindowsInputRecord::Key(WindowsKeyRecord {
        key_down: true,
        repeat_count: 1,
        virtual_key_code: 0,
        virtual_scan_code: 0,
        unicode: ch as u16,
        control_key_state: 0,
    })
}

fn key_vk(vk: u16, control_key_state: u32) -> WindowsInputRecord {
    key_vk_with_unicode(vk, '\0', control_key_state)
}

fn key_vk_with_unicode(vk: u16, ch: char, control_key_state: u32) -> WindowsInputRecord {
    WindowsInputRecord::Key(WindowsKeyRecord {
        key_down: true,
        repeat_count: 1,
        virtual_key_code: vk,
        virtual_scan_code: 0,
        unicode: ch as u16,
        control_key_state,
    })
}

fn key_vk_with_utf16(vk: u16, unit: u16) -> WindowsInputRecord {
    WindowsInputRecord::Key(WindowsKeyRecord {
        key_down: true,
        repeat_count: 1,
        virtual_key_code: vk,
        virtual_scan_code: 0,
        unicode: unit,
        control_key_state: 0,
    })
}

fn key_vk_with_utf16_mods(vk: u16, unit: u16, control_key_state: u32) -> WindowsInputRecord {
    WindowsInputRecord::Key(WindowsKeyRecord {
        key_down: true,
        repeat_count: 1,
        virtual_key_code: vk,
        virtual_scan_code: 0,
        unicode: unit,
        control_key_state,
    })
}

fn key_vk_with_scan_unicode(
    vk: u16,
    scan: u16,
    ch: char,
    control_key_state: u32,
) -> WindowsInputRecord {
    WindowsInputRecord::Key(WindowsKeyRecord {
        key_down: true,
        repeat_count: 1,
        virtual_key_code: vk,
        virtual_scan_code: scan,
        unicode: ch as u16,
        control_key_state,
    })
}

fn key_vk_with_repeat(vk: u16, repeat_count: u16) -> WindowsInputRecord {
    WindowsInputRecord::Key(WindowsKeyRecord {
        key_down: true,
        repeat_count,
        virtual_key_code: vk,
        virtual_scan_code: 1,
        unicode: 0,
        control_key_state: 0,
    })
}

fn key_vk_with_unicode_repeat(
    vk: u16,
    ch: char,
    control_key_state: u32,
    repeat_count: u16,
) -> WindowsInputRecord {
    WindowsInputRecord::Key(WindowsKeyRecord {
        key_down: true,
        repeat_count,
        virtual_key_code: vk,
        virtual_scan_code: 0,
        unicode: ch as u16,
        control_key_state,
    })
}

fn key_vk_up_with_unicode(vk: u16, ch: char, control_key_state: u32) -> WindowsInputRecord {
    WindowsInputRecord::Key(WindowsKeyRecord {
        key_down: false,
        repeat_count: 1,
        virtual_key_code: vk,
        virtual_scan_code: 0,
        unicode: ch as u16,
        control_key_state,
    })
}

fn key_vk_up_with_scan_unicode(
    vk: u16,
    scan: u16,
    ch: char,
    control_key_state: u32,
) -> WindowsInputRecord {
    WindowsInputRecord::Key(WindowsKeyRecord {
        key_down: false,
        repeat_count: 1,
        virtual_key_code: vk,
        virtual_scan_code: scan,
        unicode: ch as u16,
        control_key_state,
    })
}

fn translate(
    records: impl IntoIterator<Item = WindowsInputRecord>,
) -> Vec<crate::protocol::ClientInputEvent> {
    semantic_only(translate_with_provenance(records))
}

fn semantic_only(
    events: impl IntoIterator<Item = crate::protocol::ClientInputEvent>,
) -> Vec<crate::protocol::ClientInputEvent> {
    events
        .into_iter()
        .map(|event| match event {
            crate::protocol::ClientInputEvent::Key {
                code,
                modifiers,
                kind,
                repeat_count,
                generated_text,
                ..
            } => crate::protocol::ClientInputEvent::Key {
                code,
                modifiers,
                kind,
                repeat_count,
                generated_text,
                source: crate::protocol::ClientKeySource::Synthesized,
            },
            event => event,
        })
        .collect()
}

fn translate_with_provenance(
    records: impl IntoIterator<Item = WindowsInputRecord>,
) -> Vec<crate::protocol::ClientInputEvent> {
    let mut translator = WindowsInputTranslator::default();
    records
        .into_iter()
        .flat_map(|record| translator.translate(record))
        .collect()
}

fn win32_input_mode_encoded_raw_bytes(bytes: &[u8]) -> Vec<WindowsInputRecord> {
    bytes
        .iter()
        .flat_map(|byte| {
            format!("\x1b[0;0;{byte};1;0;1_")
                .chars()
                .map(key_char)
                .collect::<Vec<_>>()
        })
        .collect()
}

fn win32_input_mode_encoded_key_bytes(bytes: &[u8]) -> Vec<WindowsInputRecord> {
    bytes
        .iter()
        .flat_map(|byte| {
            let vk = match *byte {
                b'\x1b' => 0x1b,
                b'\r' => 0x0d,
                b'[' => 0xdb,
                b'~' => 0xc0,
                b'0'..=b'9' | b'A'..=b'Z' => u16::from(*byte),
                b'a'..=b'z' => u16::from(byte.to_ascii_uppercase()),
                _ => 0,
            };
            format!("\x1b[{vk};0;{byte};1;0;1_")
                .chars()
                .map(key_char)
                .collect::<Vec<_>>()
        })
        .collect()
}

fn win32_input_mode_encoded_record(record: WindowsKeyRecord) -> Vec<WindowsInputRecord> {
    format!(
        "\x1b[{};{};{};{};{};{}_",
        record.virtual_key_code,
        record.virtual_scan_code,
        record.unicode,
        u16::from(record.key_down),
        record.control_key_state,
        record.repeat_count,
    )
    .chars()
    .map(key_char)
    .collect()
}

#[test]
fn vti_ctrl_win_does_not_emit_ctrl_space() {
    // Exact host sequences captured in issue #4470: Ctrl down, Win down,
    // Ctrl up, Win up. Non-text keys must not become the Space prefix.
    let input = "\x1b[17;29;0;1;8;1_\x1b[91;91;0;1;264;1_\x1b[17;29;0;0;0;1_\x1b[91;91;0;0;256;1_";
    let mut translator = WindowsInputTranslator::default();
    let events: Vec<_> = input
        .chars()
        .flat_map(|ch| translator.translate(key_char(ch)))
        .collect();
    assert!(events.is_empty(), "unexpected input events: {events:?}");
    assert!(translator.idle().is_empty());

    // Ignoring the chord must not consume or defer the following input.
    for record in [key_char('c'), key_vk_with_utf16_mods(0x20, 0, 0x0008)] {
        assert_eq!(
            translator.translate(record),
            translate_with_provenance([record])
        );
    }
    assert!(translator.idle().is_empty());
}

#[cfg(windows)]
#[test]
fn windows_input_trace_preserves_mapped_event_groups() {
    let groups = vec![
        vec![crate::protocol::ClientInputEvent::FocusGained],
        vec![
            crate::protocol::ClientInputEvent::FocusLost,
            crate::protocol::ClientInputEvent::FocusGained,
        ],
    ];
    let mut trace = WindowsInputTraceBatch::default();
    let mut handoff = WindowsInputHandoff::default();

    for events in &groups {
        push_platform_input_events(events.clone(), &mut handoff, Some(&mut trace));
    }
    push_platform_input_events(Vec::new(), &mut handoff, Some(&mut trace));

    assert_eq!(trace.mapped_event_groups, groups);
    assert_eq!(handoff.pending, VecDeque::from(groups));
}

#[cfg(windows)]
#[test]
fn windows_input_handoff_keeps_input_while_the_client_queue_is_full() {
    use crate::protocol::{
        ClientInputEvent, ClientKeyCode, ClientKeyKind, ClientKeySource, ClientMouseButton,
        ClientMouseKind,
    };

    let mouse = |kind, column| ClientInputEvent::Mouse {
        kind,
        column,
        row: 4,
        modifiers: 0,
    };
    let down = mouse(ClientMouseKind::Down(ClientMouseButton::Left), 1);
    let last_move = mouse(ClientMouseKind::Moved, 12);
    let last_drag = mouse(ClientMouseKind::Drag(ClientMouseButton::Left), 9);
    let scroll = mouse(ClientMouseKind::ScrollDown, 9);
    let up = mouse(ClientMouseKind::Up(ClientMouseButton::Left), 9);
    let shortcut = |kind| ClientInputEvent::Key {
        code: ClientKeyCode::Char('v'),
        modifiers: crossterm::event::KeyModifiers::CONTROL.bits(),
        kind,
        repeat_count: 1,
        generated_text: None,
        source: ClientKeySource::Synthesized,
    };
    let shortcut_press = shortcut(ClientKeyKind::Press);
    let shortcut_release = shortcut(ClientKeyKind::Release);
    let text = ClientInputEvent::TextCommit("5;37;15M".into());

    let (event_tx, mut event_rx) = mpsc::channel(1);
    event_tx.try_send(ClientLoopEvent::Timer).unwrap();
    let mut handoff = WindowsInputHandoff::default();
    for event in [
        mouse(ClientMouseKind::Moved, 10),
        last_move.clone(),
        down.clone(),
        mouse(ClientMouseKind::Drag(ClientMouseButton::Left), 2),
        mouse(ClientMouseKind::Drag(ClientMouseButton::Left), 5),
        last_drag.clone(),
        scroll.clone(),
        up.clone(),
        shortcut_press.clone(),
        shortcut_release.clone(),
        text.clone(),
    ] {
        handoff.push(vec![event]);
    }

    assert!(handoff.try_flush(&event_tx));
    let expected = vec![
        last_move,
        down,
        last_drag,
        scroll,
        up,
        shortcut_press,
        shortcut_release,
        text,
    ];
    assert_eq!(
        handoff.pending,
        expected
            .iter()
            .cloned()
            .map(|event| vec![event])
            .collect::<VecDeque<_>>()
    );
    assert!(matches!(event_rx.try_recv(), Ok(ClientLoopEvent::Timer)));

    let mut delivered = Vec::new();
    let mut shortcut_preserved = false;
    while !handoff.pending.is_empty() {
        assert!(handoff.try_flush(&event_tx));
        let Ok(ClientLoopEvent::StdinEvents(events)) = event_rx.try_recv() else {
            panic!("expected retained Windows input events");
        };
        assert_eq!(events.len(), 1, "logical input batches must stay separate");
        shortcut_preserved |=
            crate::client::clipboard::images::should_bridge_clipboard_image_events(
                &events,
                true,
                Some((
                    crossterm::event::KeyCode::Char('v'),
                    crossterm::event::KeyModifiers::CONTROL,
                )),
            );
        delivered.extend(events);
    }
    assert_eq!(delivered, expected);
    assert!(shortcut_preserved);
}

#[test]
fn vti_bracketed_paste_records_emit_single_paste() {
    let records = "\x1b[200~alpha\rbravo\rcharlie\x1b[201~"
        .chars()
        .map(key_char);

    assert_eq!(
        translate(records),
        vec![crate::protocol::ClientInputEvent::Paste {
            text: "alpha\rbravo\rcharlie".into(),
        }]
    );
}

#[test]
fn vti_win32_input_mode_bracketed_paste_key_records_emit_single_paste() {
    let records = win32_input_mode_encoded_key_bytes(
        b"\x1b[200~About\ragent multiplexer that lives in your terminal.\x1b[201~",
    );

    assert_eq!(
        translate(records),
        vec![crate::protocol::ClientInputEvent::Paste {
            text: "About\ragent multiplexer that lives in your terminal.".into(),
        }]
    );
}

#[test]
fn vti_reported_wezterm_paste_preserves_clipboard_text() {
    // Exact raw Unicode fields from #4725, comments 5877227755/5877228192.
    // All records have the other fields supplied by key_char. Preserve the
    // seven paste batch boundaries and the preceding modifier records.
    let batches = [
        "\x1b[17;29;0;1;8;1_",
        "\x1b[16;42;0;1;24;1_",
        "\x1b[200~\x1b[65;30;97;1;0;1_\x1b[65;30;97;0;0;1_\x1b[76;38;108;1;0;1_\x1b[76;3",
        "8;108;0;0;1_\x1b[80;25;112;1;0;1_\x1b[80;25;112;0;0;1_\x1b[72;35;104;1;0;",
        "1_\x1b[72;35;104;0;0;1_\x1b[65;30;97;1;0;1_\x1b[65;30;97;0;0;1_\x1b[17;29;0;",
        "1;8;1_\x1b[13;28;10;1;8;1_\x1b[13;28;10;0;8;1_\x1b[17;29;0;0;0;1_\x1b[66;48;",
        "98;1;0;1_\x1b[66;48;98;0;0;1_\x1b[69;18;101;1;0;1_\x1b[69;18;101;0;0;1_\x1b[",
        "84;20;116;1;0;1_\x1b[84;20;116;0;0;1_\x1b[65;30;97;1;0;1_\x1b[65;30;97;0;",
        "0;1_\x1b[201~",
    ];
    let mut translator = WindowsInputTranslator::default();
    let mut events = Vec::new();
    for batch in batches {
        for record in batch.chars().map(key_char) {
            events.extend(translator.translate(record));
        }
    }
    assert_eq!(
        events,
        vec![crate::protocol::ClientInputEvent::Paste {
            text: "alpha\nbeta".into(),
        }]
    );
}

#[test]
fn win32_paste_payload_rejects_incomplete_or_unsupported_records() {
    const PAIR: &str = "\x1b[65;30;97;1;0;1_\x1b[65;30;97;0;0;1_";
    for payload in [
        format!("{PAIR}trailing text"),
        format!("{PAIR}\x1b[65;30;97;1;0;"),
        "\x1b[65;30;97;1;0;1_".into(),
        "\x1b[65;30;97;0;0;1_".into(),
        "\x1b[65;30;97;1;0;1_\x1b[66;48;98;0;0;1_".into(),
        PAIR.replace(";97;1;", ";97;2;"),
        PAIR.replace(";0;1_", ";0;0_"),
        PAIR.replace(";0;1_", ";0;65535_"),
        PAIR.replace(";97;", ";65536;"),
        PAIR.replace(";97;", ";+97;"),
        PAIR.replace(";97;", ";0;"),
        PAIR.replace(";97;", ";55296;"),
        "\x1b[17;29;0;1;8;1_\x1b[17;29;0;0;0;1_".into(),
    ] {
        assert_eq!(decode_win32_paste_payload(&payload), None, "{payload:?}");
    }
}

fn serialized_paste_text(text: &str) -> String {
    text.encode_utf16()
        .map(|unit| format!("\x1b[0;0;{unit};1;0;1_\x1b[0;0;{unit};0;0;1_"))
        .collect()
}

#[test]
fn vti_raw_win32_paste_keeps_decoded_controls_as_text_and_surrogates_local() {
    let text = "😀\x1b[201~\x1b[<0;1;1M";
    let high = "\x1b[0;0;55357;1;0;1_\x1b[0;0;55357;0;0;1_";
    let low = "\x1b[0;0;56832;1;0;1_\x1b[0;0;56832;0;0;1_";
    let payloads = [
        serialized_paste_text(text),
        high.into(),
        low.into(),
        "plain".into(),
    ];
    let mut translator = WindowsInputTranslator::default();
    let mut events = Vec::new();
    for payload in payloads {
        for record in format!("\x1b[200~{payload}\x1b[201~").chars().map(key_char) {
            events.extend(translator.translate(record));
        }
        events.extend(translator.idle());
    }
    assert_eq!(
        events,
        [text, high, low, "plain"]
            .into_iter()
            .map(|text| crate::protocol::ClientInputEvent::Paste { text: text.into() })
            .collect::<Vec<_>>()
    );
}

#[test]
fn vti_encoded_paste_preserves_reports_then_raw_paste_decodes() {
    let text = serialized_paste_text("a");
    let framed = format!("\x1b[200~{text}\x1b[201~");
    let mut records = win32_input_mode_encoded_key_bytes(framed.as_bytes());
    records.extend(framed.chars().map(key_char));
    assert_eq!(
        translate(records),
        vec![
            crate::protocol::ClientInputEvent::Paste { text },
            crate::protocol::ClientInputEvent::Paste { text: "a".into() },
        ]
    );
}

#[test]
fn vti_remote_bracketed_paste_decodes_reported_enter_records() {
    let records = concat!(
        "\x1b[200~ - line one",
        "\x1b[13;28;13;1;0;1_\x1b[13;28;13;0;0;1_",
        "  - line two",
        "\x1b[13;28;13;1;0;1_\x1b[13;28;13;0;0;1_",
        "  - line three\x1b[201~",
    )
    .chars()
    .map(key_char);

    assert_eq!(
        translate(records),
        vec![crate::protocol::ClientInputEvent::Paste {
            text: " - line one\r  - line two\r  - line three".into(),
        }]
    );
}

#[test]
fn vti_remote_paste_keeps_incomplete_enter_report_pairs_opaque() {
    let records = concat!(
        "\x1b[200~before",
        "\x1b[13;28;13;1;0;1_middle\x1b[13;28;13;0;0;1_",
        "after\x1b[201~",
    )
    .chars()
    .map(key_char);

    assert_eq!(
        translate(records),
        vec![crate::protocol::ClientInputEvent::Paste {
            text: concat!(
                "before",
                "\x1b[13;28;13;1;0;1_middle\x1b[13;28;13;0;0;1_",
                "after",
            )
            .into(),
        }]
    );
}

#[test]
fn vti_win32_input_mode_decoded_paste_handles_shift_repeats_and_releases() {
    let mut records = win32_input_mode_encoded_key_bytes(b"\x1b[200~");
    records.extend(win32_input_mode_encoded_record(WindowsKeyRecord {
        key_down: true,
        repeat_count: 2,
        virtual_key_code: 0x41,
        virtual_scan_code: 30,
        unicode: b'A'.into(),
        control_key_state: 0x0010,
    }));
    records.extend(win32_input_mode_encoded_record(WindowsKeyRecord {
        key_down: false,
        repeat_count: 1,
        virtual_key_code: 0x41,
        virtual_scan_code: 30,
        unicode: b'A'.into(),
        control_key_state: 0x0010,
    }));
    records.extend(win32_input_mode_encoded_key_bytes(b"\x1b[201~"));

    assert_eq!(
        translate(records),
        vec![crate::protocol::ClientInputEvent::Paste { text: "AA".into() }]
    );
}

#[test]
fn vti_win32_input_mode_marks_ime_commit_as_text() {
    for control_key_state in [0, 0x0010, 0x0008] {
        let records = win32_input_mode_encoded_record(WindowsKeyRecord {
            key_down: true,
            repeat_count: 1,
            virtual_key_code: 0,
            virtual_scan_code: 0,
            unicode: '你' as u16,
            control_key_state,
        });

        let events = translate(records);
        match events.as_slice() {
            [crate::protocol::ClientInputEvent::TextCommit(text)] => {
                assert_eq!(text, "你");
            }
            [crate::protocol::ClientInputEvent::Key {
                code: crate::protocol::ClientKeyCode::Char('你'),
                repeat_count: 1,
                generated_text: Some(text),
                source: crate::protocol::ClientKeySource::Synthesized,
                ..
            }] => assert_eq!(text, "你"),
            other => panic!("unexpected VK=0 result: {other:?}"),
        }
    }
}

#[test]
fn vti_win32_input_mode_decoded_paste_flag_clears_after_raw_completion() {
    let mut records = win32_input_mode_encoded_key_bytes(b"\x1b[200~");
    records.extend("one\x1b[201~".chars().map(key_char));
    records.extend(
        "\x1b[200~x\x1b[65;30;97;1;0;1_y\x1b[201~"
            .chars()
            .map(key_char),
    );

    assert_eq!(
        translate(records),
        vec![
            crate::protocol::ClientInputEvent::Paste { text: "one".into() },
            crate::protocol::ClientInputEvent::Paste {
                text: "x\x1b[65;30;97;1;0;1_y".into(),
            },
        ]
    );
}

#[test]
fn vti_incomplete_bracketed_paste_waits_for_terminator() {
    let mut translator = WindowsInputTranslator::default();
    for record in "\x1b[200~alpha\r".chars().map(key_char) {
        assert!(translator.translate(record).is_empty());
    }

    let mut events = Vec::new();
    for record in "bravo\x1b[201~".chars().map(key_char) {
        events.extend(translator.translate(record));
    }
    assert_eq!(
        events,
        vec![crate::protocol::ClientInputEvent::Paste {
            text: "alpha\rbravo".into(),
        }]
    );
}

#[test]
fn vti_ctrl_c_record_becomes_ctrl_c_key() {
    assert_eq!(
        translate([key_char('\u{3}')]),
        vec![crate::protocol::ClientInputEvent::Key {
            code: crate::protocol::ClientKeyCode::Char('c'),
            modifiers: crossterm::event::KeyModifiers::CONTROL.bits(),
            kind: crate::protocol::ClientKeyKind::Press,

            repeat_count: 1,
            generated_text: None,
            source: crate::protocol::ClientKeySource::Synthesized,
        }]
    );
}

#[test]
fn vti_ctrl_j_record_preserves_lf_control_key() {
    assert_eq!(
        translate([key_vk_with_unicode(0x4a, '\n', 0x0008)]),
        vec![crate::protocol::ClientInputEvent::Key {
            code: crate::protocol::ClientKeyCode::Char('j'),
            modifiers: crossterm::event::KeyModifiers::CONTROL.bits(),
            kind: crate::protocol::ClientKeyKind::Press,

            repeat_count: 1,
            generated_text: None,
            source: crate::protocol::ClientKeySource::Synthesized,
        }]
    );
}

#[test]
fn vti_modifier_only_key_records_do_not_emit_terminal_input() {
    let modifier_records = [
        key_vk_with_utf16_mods(0x11, 0, 0x0008),
        key_vk_with_utf16_mods(0xa2, 0, 0x0008),
        key_vk_with_utf16_mods(0xa3, 0, 0x0004),
        key_vk_with_repeat(0x11, 3),
    ];

    assert!(translate(modifier_records).is_empty());
}

#[test]
fn vti_win32_input_mode_modifier_only_key_records_do_not_emit_terminal_input() {
    let records = "\x1b[17;0;0;1;8;3_".chars().map(key_char);

    assert!(translate(records).is_empty());
}

#[test]
fn vti_control_records_keep_physical_digit_identity() {
    let cases = [
        (0x03, 0x00, ' '),
        (0x20, 0x00, ' '),
        (0x31, 0x00, '1'),
        (0xdc, 0x1c, '\\'),
        (0xdd, 0x1d, ']'),
        (0x36, 0x1e, '6'),
        (0xbd, 0x1f, '-'),
    ];

    for (vk, unicode, expected) in cases {
        assert_eq!(
            translate([key_vk_with_utf16_mods(vk, unicode, 0x0008)]),
            vec![crate::protocol::ClientInputEvent::Key {
                code: crate::protocol::ClientKeyCode::Char(expected),
                modifiers: crossterm::event::KeyModifiers::CONTROL.bits(),
                kind: crate::protocol::ClientKeyKind::Press,

                repeat_count: 1,
                generated_text: None,
                source: crate::protocol::ClientKeySource::Synthesized,
            }],
            "vk={vk:#x} unicode={unicode:#x}"
        );
    }
}

#[test]
fn vti_ctrl_oem_record_uses_resolved_layout_character() {
    let pressed = WindowsKeyRecord {
        key_down: true,
        repeat_count: 1,
        virtual_key_code: 0xbf,
        virtual_scan_code: 0x35,
        unicode: 0,
        control_key_state: 0x0028,
    };
    let released = WindowsKeyRecord {
        key_down: false,
        ..pressed
    };
    let mut mapper = WindowsInputMapper::default();
    let expected = |record, kind, ch| crate::protocol::ClientInputEvent::Key {
        code: crate::protocol::ClientKeyCode::Char(ch),
        modifiers: crossterm::event::KeyModifiers::CONTROL.bits(),
        kind,
        repeat_count: 1,
        generated_text: None,
        source: crate::protocol::ClientKeySource::WindowsConsole { record },
    };
    for (record, kind, ch) in [
        (pressed, crate::protocol::ClientKeyKind::Press, '/'),
        (released, crate::protocol::ClientKeyKind::Release, '/'),
        (pressed, crate::protocol::ClientKeyKind::Press, 'ß'),
    ] {
        assert_eq!(
            mapper.translate_semantic_key_events(record, Some(ch)),
            [expected(record, kind, ch)]
        );
    }
    assert!(mapper
        .translate_semantic_key_events(pressed, None)
        .is_empty());
}

#[test]
fn vti_ctrl_bracket_record_flushes_to_escape_after_idle() {
    let mut translator = WindowsInputTranslator::default();
    assert!(translator
        .translate(key_vk_with_utf16_mods(0xdb, 0x1b, 0x0008))
        .is_empty());
    assert_eq!(
        translator.idle(),
        vec![crate::protocol::ClientInputEvent::Key {
            code: crate::protocol::ClientKeyCode::Esc,
            modifiers: 0,
            kind: crate::protocol::ClientKeyKind::Press,

            repeat_count: 1,
            generated_text: None,
            source: crate::protocol::ClientKeySource::Vt { bytes: vec![0x1b] },
        }]
    );
}

#[test]
fn vti_scan_code_zero_escape_key_record_flushes_after_idle() {
    let mut translator = WindowsInputTranslator::default();
    assert!(translator
        .translate(key_vk_with_scan_unicode(0x1b, 0, '\0', 0))
        .is_empty());
    assert_eq!(
        translator.idle(),
        vec![crate::protocol::ClientInputEvent::Key {
            code: crate::protocol::ClientKeyCode::Esc,
            modifiers: 0,
            kind: crate::protocol::ClientKeyKind::Press,

            repeat_count: 1,
            generated_text: None,
            source: crate::protocol::ClientKeySource::Vt { bytes: vec![0x1b] },
        }]
    );
}

#[test]
fn vti_physical_escape_key_record_keeps_native_ownership_after_idle() {
    for record in [
        WindowsKeyRecord {
            key_down: true,
            repeat_count: 1,
            virtual_key_code: 0x1b,
            virtual_scan_code: 0x01,
            unicode: 0x1b,
            control_key_state: 0,
        },
        WindowsKeyRecord {
            key_down: true,
            repeat_count: 1,
            virtual_key_code: 0x1b,
            virtual_scan_code: 0x02,
            unicode: 0,
            control_key_state: 0,
        },
    ] {
        let mut translator = WindowsInputTranslator::default();
        #[cfg(windows)]
        translator
            .pump
            .framer
            .host_default_color_query_sent(std::time::Duration::from_secs(1));
        assert!(translator
            .translate(WindowsInputRecord::Key(record))
            .is_empty());
        assert_eq!(
            translator.idle(),
            vec![crate::protocol::ClientInputEvent::Key {
                code: crate::protocol::ClientKeyCode::Esc,
                modifiers: 0,
                kind: crate::protocol::ClientKeyKind::Press,
                repeat_count: 1,
                generated_text: None,
                source: crate::protocol::ClientKeySource::WindowsConsole { record },
            }]
        );
    }
}

#[test]
fn vti_physical_escape_flushes_older_raw_escape_first() {
    let physical_escape = key_vk_with_scan_unicode(0x1b, 0x01, '\x1b', 0);
    let mut translator = WindowsInputTranslator::default();
    assert!(translator
        .translate(key_vk_with_scan_unicode(0x1b, 0, '\0', 0))
        .is_empty());
    assert!(matches!(
        translator.translate(physical_escape).as_slice(),
        [crate::protocol::ClientInputEvent::Key {
            code: crate::protocol::ClientKeyCode::Esc,
            source: crate::protocol::ClientKeySource::Vt { .. },
            ..
        }]
    ));
    assert!(matches!(
        translator.idle().as_slice(),
        [crate::protocol::ClientInputEvent::Key {
            code: crate::protocol::ClientKeyCode::Esc,
            source: crate::protocol::ClientKeySource::WindowsConsole { .. },
            ..
        }]
    ));
}

#[test]
fn vti_grouped_escape_down_and_up_keep_native_ownership_record() {
    use crate::protocol::ClientKeyKind::{Press, Release};

    let events = translate_with_provenance([
        key_vk_with_repeat(0x1b, 3),
        key_vk_up_with_scan_unicode(0x1b, 1, '\0', 0),
    ]);

    assert_eq!(
        events
            .iter()
            .map(|event| match event {
                crate::protocol::ClientInputEvent::Key {
                    code: crate::protocol::ClientKeyCode::Esc,
                    kind,
                    repeat_count,
                    source: crate::protocol::ClientKeySource::WindowsConsole { record },
                    ..
                } => (*kind, *repeat_count, record.key_down, record.repeat_count),
                event => panic!("unexpected grouped event: {event:?}"),
            })
            .collect::<Vec<_>>(),
        [(Press, 3, true, 3), (Release, 1, false, 1)]
    );
}

#[test]
fn vti_ime_virtual_keys_keep_semantic_path() {
    for vk in [0xe5, 0xe7] {
        assert!(matches!(
            translate_with_provenance([key_vk_with_unicode(vk, 'é', 0)]).as_slice(),
            [crate::protocol::ClientInputEvent::Key {
                generated_text: Some(text),
                source: crate::protocol::ClientKeySource::Synthesized,
                ..
            }] if text == "é"
        ));
    }
}

#[test]
fn vti_modified_escape_remains_semantic() {
    assert_eq!(
        translate([key_vk_with_utf16_mods(0x1b, 0, 0x0010)]),
        vec![crate::protocol::ClientInputEvent::Key {
            code: crate::protocol::ClientKeyCode::Esc,
            modifiers: crossterm::event::KeyModifiers::SHIFT.bits(),
            kind: crate::protocol::ClientKeyKind::Press,

            repeat_count: 1,
            generated_text: None,
            source: crate::protocol::ClientKeySource::Synthesized,
        }]
    );
}

#[test]
fn vti_win32_input_mode_key_release_does_not_emit_raw_text() {
    let records = "\x1b[0;0;97;0;0;1_".chars().map(key_char);
    assert!(translate(records).is_empty());
}

#[test]
fn vti_enter_outside_paste_becomes_enter_key() {
    assert_eq!(
        translate([key_char('\r')]),
        vec![crate::protocol::ClientInputEvent::Key {
            code: crate::protocol::ClientKeyCode::Enter,
            modifiers: 0,
            kind: crate::protocol::ClientKeyKind::Press,

            repeat_count: 1,
            generated_text: None,
            source: crate::protocol::ClientKeySource::Synthesized,
        }]
    );
}

#[test]
fn vti_repeated_virtual_key_records_emit_repeats() {
    assert_eq!(
        translate([key_vk_with_repeat(0x08, 3)]),
        vec![crate::protocol::ClientInputEvent::Key {
            code: crate::protocol::ClientKeyCode::Backspace,
            modifiers: 0,
            kind: crate::protocol::ClientKeyKind::Press,
            repeat_count: 3,
            generated_text: None,
            source: crate::protocol::ClientKeySource::Synthesized,
        }]
    );
}

#[test]
fn vti_shift_enter_record_preserves_shift_modifier() {
    assert_eq!(
        translate([key_vk_with_unicode(0x0d, '\r', 0x0010)]),
        vec![crate::protocol::ClientInputEvent::Key {
            code: crate::protocol::ClientKeyCode::Enter,
            modifiers: crossterm::event::KeyModifiers::SHIFT.bits(),
            kind: crate::protocol::ClientKeyKind::Press,

            repeat_count: 1,
            generated_text: None,
            source: crate::protocol::ClientKeySource::Synthesized,
        }]
    );
}

#[test]
fn vti_key_release_record_is_preserved() {
    assert_eq!(
        translate([key_vk_up_with_unicode(0x4a, 'j', 0x0008)]),
        vec![crate::protocol::ClientInputEvent::Key {
            code: crate::protocol::ClientKeyCode::Char('j'),
            modifiers: crossterm::event::KeyModifiers::CONTROL.bits(),
            kind: crate::protocol::ClientKeyKind::Release,

            repeat_count: 1,
            generated_text: None,
            source: crate::protocol::ClientKeySource::Synthesized,
        }]
    );
}

#[test]
fn vti_synthetic_shift_enter_record_preserves_shift_modifier() {
    assert_eq!(
        translate([key_vk_with_unicode(0, '\r', 0x0010)]),
        vec![crate::protocol::ClientInputEvent::Key {
            code: crate::protocol::ClientKeyCode::Enter,
            modifiers: crossterm::event::KeyModifiers::SHIFT.bits(),
            kind: crate::protocol::ClientKeyKind::Press,

            repeat_count: 1,
            generated_text: None,
            source: crate::protocol::ClientKeySource::Synthesized,
        }]
    );
}

#[test]
fn vti_repeated_synthetic_shift_enter_emits_repeats() {
    assert_eq!(
        translate([key_vk_with_unicode_repeat(0, '\r', 0x0010, 3)]),
        vec![
            crate::protocol::ClientInputEvent::Key {
                code: crate::protocol::ClientKeyCode::Enter,
                modifiers: crossterm::event::KeyModifiers::SHIFT.bits(),
                kind: crate::protocol::ClientKeyKind::Press,

                repeat_count: 1,
                generated_text: None,
                source: crate::protocol::ClientKeySource::Synthesized,
            },
            crate::protocol::ClientInputEvent::Key {
                code: crate::protocol::ClientKeyCode::Enter,
                modifiers: crossterm::event::KeyModifiers::SHIFT.bits(),
                kind: crate::protocol::ClientKeyKind::Repeat,

                repeat_count: 1,
                generated_text: None,
                source: crate::protocol::ClientKeySource::Synthesized,
            },
            crate::protocol::ClientInputEvent::Key {
                code: crate::protocol::ClientKeyCode::Enter,
                modifiers: crossterm::event::KeyModifiers::SHIFT.bits(),
                kind: crate::protocol::ClientKeyKind::Repeat,

                repeat_count: 1,
                generated_text: None,
                source: crate::protocol::ClientKeySource::Synthesized,
            },
        ]
    );
}

#[test]
fn vti_synthetic_shift_enter_inside_paste_stays_in_paste_payload() {
    let mut records: Vec<_> = "\x1b[200~alpha".chars().map(key_char).collect();
    records.push(key_vk_with_unicode(0, '\r', 0x0010));
    records.extend("bravo\x1b[201~".chars().map(key_char));

    assert_eq!(
        translate(records),
        vec![crate::protocol::ClientInputEvent::Paste {
            text: "alpha\rbravo".into(),
        }]
    );
}

#[test]
fn vti_vk_return_inside_paste_stays_in_paste_payload() {
    let mut records: Vec<_> = "\x1b[200~alpha".chars().map(key_char).collect();
    records.push(key_vk_with_unicode(0x0d, '\r', 0));
    records.extend("bravo\x1b[201~".chars().map(key_char));

    assert_eq!(
        translate(records),
        vec![crate::protocol::ClientInputEvent::Paste {
            text: "alpha\rbravo".into(),
        }]
    );
}

#[test]
fn vti_vk_return_release_inside_paste_is_suppressed() {
    let mut records: Vec<_> = "\x1b[200~alpha".chars().map(key_char).collect();
    records.push(key_vk_up_with_unicode(0x0d, '\r', 0));
    records.extend("bravo\x1b[201~".chars().map(key_char));

    assert_eq!(
        translate(records),
        vec![crate::protocol::ClientInputEvent::Paste {
            text: "alphabravo".into(),
        }]
    );
}

#[test]
fn vti_win32_input_mode_shift_enter_preserves_shift_modifier() {
    let records =
        "\x1b[16;42;0;1;16;1_\x1b[13;28;13;1;16;1_\x1b[13;28;13;0;16;1_\x1b[16;42;0;0;0;1_"
            .chars()
            .map(key_char);

    assert_eq!(
        translate(records),
        vec![
            crate::protocol::ClientInputEvent::Key {
                code: crate::protocol::ClientKeyCode::Enter,
                modifiers: crossterm::event::KeyModifiers::SHIFT.bits(),
                kind: crate::protocol::ClientKeyKind::Press,

                repeat_count: 1,
                generated_text: None,
                source: crate::protocol::ClientKeySource::Synthesized,
            },
            crate::protocol::ClientInputEvent::Key {
                code: crate::protocol::ClientKeyCode::Enter,
                modifiers: crossterm::event::KeyModifiers::SHIFT.bits(),
                kind: crate::protocol::ClientKeyKind::Release,

                repeat_count: 1,
                generated_text: None,
                source: crate::protocol::ClientKeySource::Synthesized,
            },
        ]
    );
}

#[test]
fn vti_win32_input_mode_plain_enter_stays_plain_enter() {
    let records = "\x1b[13;28;13;1;0;1_\x1b[13;28;13;0;0;1_"
        .chars()
        .map(key_char);

    assert_eq!(
        translate(records),
        vec![
            crate::protocol::ClientInputEvent::Key {
                code: crate::protocol::ClientKeyCode::Enter,
                modifiers: 0,
                kind: crate::protocol::ClientKeyKind::Press,

                repeat_count: 1,
                generated_text: None,
                source: crate::protocol::ClientKeySource::Synthesized,
            },
            crate::protocol::ClientInputEvent::Key {
                code: crate::protocol::ClientKeyCode::Enter,
                modifiers: 0,
                kind: crate::protocol::ClientKeyKind::Release,

                repeat_count: 1,
                generated_text: None,
                source: crate::protocol::ClientKeySource::Synthesized,
            },
        ]
    );
}

#[test]
fn vti_win32_input_mode_backspace_stays_backspace() {
    let records = "\x1b[8;14;8;1;0;1_\x1b[8;14;8;0;0;1_".chars().map(key_char);

    assert_eq!(
        translate(records),
        vec![
            crate::protocol::ClientInputEvent::Key {
                code: crate::protocol::ClientKeyCode::Backspace,
                modifiers: 0,
                kind: crate::protocol::ClientKeyKind::Press,

                repeat_count: 1,
                generated_text: None,
                source: crate::protocol::ClientKeySource::Synthesized,
            },
            crate::protocol::ClientInputEvent::Key {
                code: crate::protocol::ClientKeyCode::Backspace,
                modifiers: 0,
                kind: crate::protocol::ClientKeyKind::Release,

                repeat_count: 1,
                generated_text: None,
                source: crate::protocol::ClientKeySource::Synthesized,
            },
        ]
    );
}

#[test]
fn vti_win32_input_mode_ctrl_j_preserves_lf_control_key() {
    let records = "\x1b[74;36;10;1;8;1_\x1b[74;36;10;0;8;1_"
        .chars()
        .map(key_char);

    assert_eq!(
        translate(records),
        vec![
            crate::protocol::ClientInputEvent::Key {
                code: crate::protocol::ClientKeyCode::Char('j'),
                modifiers: crossterm::event::KeyModifiers::CONTROL.bits(),
                kind: crate::protocol::ClientKeyKind::Press,

                repeat_count: 1,
                generated_text: None,
                source: crate::protocol::ClientKeySource::Synthesized,
            },
            crate::protocol::ClientInputEvent::Key {
                code: crate::protocol::ClientKeyCode::Char('j'),
                modifiers: crossterm::event::KeyModifiers::CONTROL.bits(),
                kind: crate::protocol::ClientKeyKind::Release,

                repeat_count: 1,
                generated_text: None,
                source: crate::protocol::ClientKeySource::Synthesized,
            },
        ]
    );
}

#[test]
fn vti_alacritty_ctrl_j_return_lf_record_preserves_lf_control_key() {
    assert_eq!(
        translate([
            key_vk_with_scan_unicode(0x0d, 0x24, '\n', 0x0008),
            key_vk_up_with_scan_unicode(0x0d, 0x24, '\n', 0x0008),
        ]),
        vec![
            crate::protocol::ClientInputEvent::Key {
                code: crate::protocol::ClientKeyCode::Char('j'),
                modifiers: crossterm::event::KeyModifiers::CONTROL.bits(),
                kind: crate::protocol::ClientKeyKind::Press,

                repeat_count: 1,
                generated_text: None,
                source: crate::protocol::ClientKeySource::Synthesized,
            },
            crate::protocol::ClientInputEvent::Key {
                code: crate::protocol::ClientKeyCode::Char('j'),
                modifiers: crossterm::event::KeyModifiers::CONTROL.bits(),
                kind: crate::protocol::ClientKeyKind::Release,

                repeat_count: 1,
                generated_text: None,
                source: crate::protocol::ClientKeySource::Synthesized,
            },
        ]
    );
}

#[test]
fn vti_ctrl_enter_return_lf_record_preserves_ctrl_enter() {
    assert_eq!(
        translate([
            key_vk_with_scan_unicode(0x0d, 0x1c, '\n', 0x0008),
            key_vk_up_with_scan_unicode(0x0d, 0x1c, '\n', 0x0008),
        ]),
        vec![
            crate::protocol::ClientInputEvent::Key {
                code: crate::protocol::ClientKeyCode::Enter,
                modifiers: crossterm::event::KeyModifiers::CONTROL.bits(),
                kind: crate::protocol::ClientKeyKind::Press,

                repeat_count: 1,
                generated_text: None,
                source: crate::protocol::ClientKeySource::Synthesized,
            },
            crate::protocol::ClientInputEvent::Key {
                code: crate::protocol::ClientKeyCode::Enter,
                modifiers: crossterm::event::KeyModifiers::CONTROL.bits(),
                kind: crate::protocol::ClientKeyKind::Release,

                repeat_count: 1,
                generated_text: None,
                source: crate::protocol::ClientKeySource::Synthesized,
            },
        ]
    );
}

#[test]
fn vti_special_key_does_not_emit_incidental_printable_text() {
    assert_eq!(
        translate_with_provenance([WindowsInputRecord::Key(WindowsKeyRecord {
            key_down: true,
            repeat_count: 0,
            virtual_key_code: 0x0d,
            virtual_scan_code: 0,
            unicode: b'a'.into(),
            control_key_state: 0,
        })]),
        vec![crate::protocol::ClientInputEvent::Key {
            code: crate::protocol::ClientKeyCode::Enter,
            modifiers: 0,
            kind: crate::protocol::ClientKeyKind::Press,
            repeat_count: 1,
            generated_text: None,
            source: crate::protocol::ClientKeySource::Synthesized,
        }]
    );
}

#[test]
fn vti_win32_input_mode_printable_keys_preserve_physical_records() {
    assert_eq!(
        translate(win32_input_mode_encoded_record(WindowsKeyRecord {
            key_down: true,
            repeat_count: 1,
            virtual_key_code: 0,
            virtual_scan_code: 0,
            unicode: b'a'.into(),
            control_key_state: 0,
        })),
        vec![crate::protocol::ClientInputEvent::Key {
            code: crate::protocol::ClientKeyCode::Char('a'),
            modifiers: 0,
            kind: crate::protocol::ClientKeyKind::Press,
            repeat_count: 1,
            generated_text: Some("a".into()),
            source: crate::protocol::ClientKeySource::Synthesized,
        }]
    );

    use crate::protocol::ClientKeyKind::{Press, Release};
    for repeat_count in [1, 3] {
        let mut records = win32_input_mode_encoded_record(WindowsKeyRecord {
            key_down: true,
            repeat_count,
            virtual_key_code: 0x41,
            virtual_scan_code: 30,
            unicode: b'a'.into(),
            control_key_state: 0,
        });
        records.extend(win32_input_mode_encoded_record(WindowsKeyRecord {
            key_down: false,
            repeat_count: 1,
            virtual_key_code: 0x41,
            virtual_scan_code: 30,
            unicode: b'a'.into(),
            control_key_state: 0,
        }));

        assert_eq!(
            translate_with_provenance(records)
                .iter()
                .map(|event| match event {
                    crate::protocol::ClientInputEvent::Key {
                        code: crate::protocol::ClientKeyCode::Char('a'),
                        modifiers: 0,
                        kind,
                        repeat_count: event_repeat_count,
                        generated_text: None,
                        source:
                            crate::protocol::ClientKeySource::WindowsConsole {
                                record:
                                    WindowsKeyRecord {
                                        repeat_count: record_repeat_count,
                                        virtual_key_code: 0x41,
                                        virtual_scan_code: 30,
                                        unicode,
                                        control_key_state: 0,
                                        key_down,
                                    },
                            },
                    } if *unicode == u16::from(b'a') => {
                        (*kind, *event_repeat_count, *key_down, *record_repeat_count)
                    }
                    event => panic!("unexpected printable key event: {event:?}"),
                })
                .collect::<Vec<_>>(),
            [
                (Press, repeat_count, true, repeat_count),
                (Release, 1, false, 1)
            ],
            "repeat_count={repeat_count}"
        );
    }
}

#[test]
fn altgr_is_ctrl_alt_only_on_keys_that_never_type_characters() {
    let altgr = |virtual_key_code: u16, unicode: u16| WindowsKeyRecord {
        key_down: true,
        repeat_count: 1,
        virtual_key_code,
        virtual_scan_code: 0,
        unicode,
        control_key_state: 0x0009,
    };
    let ctrl_alt = crossterm::event::KeyModifiers::CONTROL | crossterm::event::KeyModifiers::ALT;

    // PageUp and Space type nothing: the chord must not look like a plain key.
    assert_eq!(windows_record_modifiers(altgr(0x21, 0)), ctrl_alt);
    assert_eq!(windows_record_modifiers(altgr(0x20, 0)), ctrl_alt);
    // Character keys keep AltGr as a character shift, dead keys included.
    assert!(windows_record_modifiers(altgr(0x34, 0)).is_empty());
    assert!(windows_record_modifiers(altgr(0xba, 0)).is_empty());
    assert!(windows_record_modifiers(altgr(0x51, u16::from(b'@'))).is_empty());
}

#[test]
fn vti_altgr_dead_key_preserves_native_record_without_command_modifiers() {
    // AltGr+4 press captured in #3948, Spanish ISO layout.
    let record = WindowsKeyRecord {
        key_down: true,
        repeat_count: 1,
        virtual_key_code: 52,
        virtual_scan_code: 5,
        unicode: 0,
        control_key_state: 9,
    };
    let events = translate_with_provenance(win32_input_mode_encoded_record(record));
    assert_eq!(
        events,
        vec![crate::protocol::ClientInputEvent::Key {
            code: crate::protocol::ClientKeyCode::Char('4'),
            modifiers: 0,
            kind: crate::protocol::ClientKeyKind::Press,
            repeat_count: 1,
            generated_text: None,
            source: crate::protocol::ClientKeySource::WindowsConsole { record },
        }]
    );
}

#[test]
fn vti_us_international_dead_key_only_emits_composed_text() {
    fn encode_for_kitty(events: Vec<crate::protocol::ClientInputEvent>, flags: u16) -> Vec<u8> {
        events
            .into_iter()
            .flat_map(|event| match event.to_raw_input_event() {
                crate::input::raw_input::RawInputEvent::Key(key) => {
                    crate::pane::test_encode_key_for_app(format!("\x1b[>{flags}u").as_bytes(), key)
                }
                crate::input::raw_input::RawInputEvent::Text(text) => {
                    text.as_str().as_bytes().to_vec()
                }
                _ => panic!("unexpected event while encoding dead-key input"),
            })
            .collect()
    }

    let dead_press = WindowsKeyRecord {
        key_down: true,
        repeat_count: 1,
        virtual_key_code: 0x36,
        virtual_scan_code: 0x07,
        unicode: 0,
        control_key_state: 0x0030,
    };
    let dead_release = WindowsKeyRecord {
        key_down: false,
        ..dead_press
    };
    let composed_press = WindowsKeyRecord {
        key_down: true,
        repeat_count: 1,
        virtual_key_code: 0x45,
        virtual_scan_code: 0x12,
        unicode: 'ê' as u16,
        control_key_state: 0x0020,
    };
    let composed_release = WindowsKeyRecord {
        key_down: false,
        unicode: 'e' as u16,
        ..composed_press
    };

    let mut translator = WindowsInputTranslator::default();
    for (record, kind) in [
        (dead_press, crate::protocol::ClientKeyKind::Press),
        (dead_release, crate::protocol::ClientKeyKind::Release),
    ] {
        let events = translator.translate(WindowsInputRecord::Key(record));
        assert!(matches!(
            events.as_slice(),
            [crate::protocol::ClientInputEvent::Key {
                code: crate::protocol::ClientKeyCode::Char('6'),
                modifiers,
                kind: actual_kind,
                generated_text: None,
                source: crate::protocol::ClientKeySource::WindowsConsole {
                    record: actual_record,
                },
                ..
            }] if *modifiers == crossterm::event::KeyModifiers::SHIFT.bits()
                && *actual_kind == kind
                && *actual_record == record
        ));
        for flags in [1, 31] {
            assert!(encode_for_kitty(events.clone(), flags).is_empty());
        }
    }

    let events = translator.translate(WindowsInputRecord::Key(composed_press));
    assert!(matches!(
        events.as_slice(),
        [crate::protocol::ClientInputEvent::Key {
            code: crate::protocol::ClientKeyCode::Char('ê'),
            kind: crate::protocol::ClientKeyKind::Press,
            source: crate::protocol::ClientKeySource::WindowsConsole {
                record: actual_record,
            },
            ..
        }] if *actual_record == composed_press
    ));
    assert_eq!(encode_for_kitty(events, 1), "ê".as_bytes());

    let events = translator.translate(WindowsInputRecord::Key(composed_release));
    assert!(encode_for_kitty(events, 1).is_empty());
    assert!(translator.idle().is_empty());

    let ordinary_shifted = WindowsKeyRecord {
        unicode: '^' as u16,
        ..dead_press
    };
    let events =
        WindowsInputTranslator::default().translate(WindowsInputRecord::Key(ordinary_shifted));
    assert_eq!(encode_for_kitty(events, 1), b"^");
}

#[test]
fn vti_win32_input_mode_non_us_shifted_text_preserves_generated_text() {
    let pressed = WindowsKeyRecord {
        key_down: true,
        repeat_count: 1,
        virtual_key_code: 0x37,
        virtual_scan_code: 0x08,
        unicode: b'/'.into(),
        control_key_state: 0x0010,
    };
    let released = WindowsKeyRecord {
        key_down: false,
        ..pressed
    };
    let mut records = win32_input_mode_encoded_record(pressed);
    records.extend(win32_input_mode_encoded_record(released));

    let events = translate_with_provenance(records);
    assert_eq!(
        events,
        vec![
            crate::protocol::ClientInputEvent::Key {
                code: crate::protocol::ClientKeyCode::Char('/'),
                modifiers: crossterm::event::KeyModifiers::SHIFT.bits(),
                kind: crate::protocol::ClientKeyKind::Press,
                repeat_count: 1,
                generated_text: Some("/".into()),
                source: crate::protocol::ClientKeySource::WindowsConsole { record: pressed },
            },
            crate::protocol::ClientInputEvent::Key {
                code: crate::protocol::ClientKeyCode::Char('/'),
                modifiers: crossterm::event::KeyModifiers::SHIFT.bits(),
                kind: crate::protocol::ClientKeyKind::Release,
                repeat_count: 1,
                generated_text: None,
                source: crate::protocol::ClientKeySource::WindowsConsole { record: released },
            },
        ]
    );

    let crate::input::raw_input::RawInputEvent::Key(key) = events[0].to_raw_input_event() else {
        panic!("expected translated key");
    };
    assert_eq!(crate::pane::test_encode_key_for_app(b"", key.clone()), b"/");
    assert_eq!(
        crate::pane::test_encode_key_for_app(b"\x1b[>7u", key.clone()),
        b"/"
    );
    assert_eq!(
        crate::pane::test_encode_key_for_app(b"\x1b[>15u", key),
        b"\x1b[47;2u"
    );
}

#[test]
fn vti_native_layout_text_and_command_modifiers_encode_by_role() {
    let cases = [
        (
            "plain unicode",
            0x4c,
            0x26,
            'λ' as u16,
            0,
            0,
            None,
            "λ".as_bytes(),
        ),
        (
            "shifted latin",
            0x41,
            0x1e,
            'A' as u16,
            0x0010,
            crossterm::event::KeyModifiers::SHIFT.bits(),
            Some("A"),
            b"A".as_slice(),
        ),
        (
            "shifted non-ascii",
            0x4c,
            0x26,
            'Λ' as u16,
            0x0010,
            crossterm::event::KeyModifiers::SHIFT.bits(),
            Some("Λ"),
            "Λ".as_bytes(),
        ),
        (
            "altgr",
            0x45,
            0x12,
            '€' as u16,
            0x0009,
            0,
            None,
            "€".as_bytes(),
        ),
        (
            "shift altgr",
            0x37,
            0x08,
            '{' as u16,
            0x0019,
            crossterm::event::KeyModifiers::SHIFT.bits(),
            Some("{"),
            b"{".as_slice(),
        ),
        (
            "left alt command",
            0x41,
            0x1e,
            'a' as u16,
            0x0002,
            crossterm::event::KeyModifiers::ALT.bits(),
            None,
            b"\x1ba".as_slice(),
        ),
        (
            "control command",
            0x41,
            0x1e,
            0x01,
            0x0008,
            crossterm::event::KeyModifiers::CONTROL.bits(),
            None,
            b"\x01".as_slice(),
        ),
    ];

    for (name, virtual_key_code, virtual_scan_code, unicode, state, modifiers, text, expected) in
        cases
    {
        let events = translate_with_provenance(win32_input_mode_encoded_record(WindowsKeyRecord {
            key_down: true,
            repeat_count: 1,
            virtual_key_code,
            virtual_scan_code,
            unicode,
            control_key_state: state,
        }));
        let [event] = events.as_slice() else {
            panic!("{name}: expected one translated event, got {events:?}");
        };
        let crate::input::raw_input::RawInputEvent::Key(key) = event.to_raw_input_event() else {
            panic!("{name}: expected translated key");
        };

        assert_eq!(key.modifiers.bits(), modifiers, "{name}: modifiers");
        assert_eq!(key.generated_text.as_deref(), text, "{name}: text");
        assert_eq!(
            crate::pane::test_encode_key_for_app(b"", key),
            expected,
            "{name}: encoding"
        );
    }
}

#[test]
fn vti_win32_input_mode_sequence_inside_bracketed_paste_stays_payload() {
    let records = "\x1b[200~alpha\x1b[13;28;13;1;16;1_bravo\x1b[201~"
        .chars()
        .map(key_char);

    assert_eq!(
        translate(records),
        vec![crate::protocol::ClientInputEvent::Paste {
            text: "alpha\x1b[13;28;13;1;16;1_bravo".into(),
        }]
    );
}

#[test]
fn vti_win32_input_mode_raw_sequence_inside_bracketed_paste_stays_payload() {
    let records = "\x1b[200~alpha\x1b[0;0;97;1;0;1_bravo\x1b[201~"
        .chars()
        .map(key_char);

    assert_eq!(
        translate(records),
        vec![crate::protocol::ClientInputEvent::Paste {
            text: "alpha\x1b[0;0;97;1;0;1_bravo".into(),
        }]
    );
}

#[test]
fn vti_win32_input_mode_leaves_mouse_sequence_for_raw_parser() {
    let records = "\x1b[<0;3;4M".chars().map(key_char);

    assert_eq!(
        translate(records),
        vec![crate::protocol::ClientInputEvent::Mouse {
            kind: crate::protocol::ClientMouseKind::Down(crate::protocol::ClientMouseButton::Left,),
            column: 2,
            row: 3,
            modifiers: 0,
        }]
    );
}

#[test]
fn vti_ctrl_bracket_escape_starts_mouse_sequence() {
    let records = [key_vk_with_utf16_mods(0xdb, 0x1b, 0x0008)]
        .into_iter()
        .chain("[<35;48;26M".chars().map(key_char));

    assert_eq!(
        translate(records),
        vec![crate::protocol::ClientInputEvent::Mouse {
            kind: crate::protocol::ClientMouseKind::Moved,
            column: 47,
            row: 25,
            modifiers: 0,
        }]
    );
}

#[test]
fn vti_scan_code_zero_escape_starts_mouse_sequence() {
    let records = [key_vk_with_scan_unicode(0x1b, 0, '\0', 0)]
        .into_iter()
        .chain("[<35;48;26M".chars().map(key_char));

    assert_eq!(
        translate(records),
        vec![crate::protocol::ClientInputEvent::Mouse {
            kind: crate::protocol::ClientMouseKind::Moved,
            column: 47,
            row: 25,
            modifiers: 0,
        }]
    );
}

#[test]
fn vti_physical_escape_prefix_still_parses_sgr_mouse_reports() {
    let escape = key_vk_with_scan_unicode(0x1b, 0x01, '\x1b', 0);
    let records = [escape]
        .into_iter()
        .chain("[<5;36;21M".chars().map(key_char))
        .chain([escape])
        .chain("[<5;76;28M".chars().map(key_char));

    assert_eq!(
        translate(records),
        vec![
            crate::protocol::ClientInputEvent::Mouse {
                kind: crate::protocol::ClientMouseKind::Down(
                    crate::protocol::ClientMouseButton::Middle,
                ),
                column: 35,
                row: 20,
                modifiers: crossterm::event::KeyModifiers::SHIFT.bits(),
            },
            crate::protocol::ClientInputEvent::Mouse {
                kind: crate::protocol::ClientMouseKind::Down(
                    crate::protocol::ClientMouseButton::Middle,
                ),
                column: 75,
                row: 27,
                modifiers: crossterm::event::KeyModifiers::SHIFT.bits(),
            },
        ]
    );
}

#[test]
fn vti_physical_escape_and_open_bracket_remain_separate_keys() {
    let escape = key_vk_with_scan_unicode(0x1b, 0x01, '\x1b', 0);
    let mut translator = WindowsInputTranslator::default();
    assert!(translator.translate(escape).is_empty());
    assert!(translator.translate(key_char('[')).is_empty());
    let events = translator.idle();
    assert!(
        matches!(
            events.as_slice(),
            [
                crate::protocol::ClientInputEvent::Key {
                    code: crate::protocol::ClientKeyCode::Esc,
                    source: crate::protocol::ClientKeySource::WindowsConsole { .. },
                    ..
                },
                crate::protocol::ClientInputEvent::Key {
                    code: crate::protocol::ClientKeyCode::Char('['),
                    ..
                }
            ]
        ),
        "unexpected input events: {events:?}"
    );
}

#[test]
fn vti_modified_physical_escape_stays_semantic_before_sgr_tail() {
    let modified_escape = key_vk_with_scan_unicode(0x1b, 0x01, '\x1b', 0x0010);
    let mut translator = WindowsInputTranslator::default();
    let events = [modified_escape]
        .into_iter()
        .chain("[<0;20;10M".chars().map(key_char))
        .flat_map(|record| translator.translate(record))
        .collect::<Vec<_>>();
    assert!(matches!(
        events.first(),
        Some(crate::protocol::ClientInputEvent::Key {
            code: crate::protocol::ClientKeyCode::Esc,
            modifiers,
            source: crate::protocol::ClientKeySource::WindowsConsole { .. },
            ..
        }) if *modifiers == crossterm::event::KeyModifiers::SHIFT.bits()
    ));
}

#[test]
fn vti_win32_input_mode_physical_escape_keeps_native_ownership_after_idle() {
    let record = WindowsKeyRecord {
        key_down: true,
        repeat_count: 1,
        virtual_key_code: 0x1b,
        virtual_scan_code: 0x01,
        unicode: 0x1b,
        control_key_state: 0,
    };
    let records = win32_input_mode_encoded_record(record);
    let mut translator = WindowsInputTranslator::default();

    assert!(records
        .into_iter()
        .flat_map(|record| translator.translate(record))
        .collect::<Vec<_>>()
        .is_empty());
    assert_eq!(
        translator.idle(),
        vec![crate::protocol::ClientInputEvent::Key {
            code: crate::protocol::ClientKeyCode::Esc,
            modifiers: 0,
            kind: crate::protocol::ClientKeyKind::Press,
            repeat_count: 1,
            generated_text: None,
            source: crate::protocol::ClientKeySource::WindowsConsole { record },
        }]
    );
}

#[test]
fn vti_win32_input_mode_encoded_mouse_sequence() {
    assert_eq!(
        translate(win32_input_mode_encoded_raw_bytes(b"\x1b[<35;48;26M")),
        vec![crate::protocol::ClientInputEvent::Mouse {
            kind: crate::protocol::ClientMouseKind::Moved,
            column: 47,
            row: 25,
            modifiers: 0,
        }]
    );
}

#[test]
fn vti_win32_input_mode_encoded_default_mouse_sequence() {
    // Exact inner Win32-input-mode records captured from Ghostty through
    // Windows OpenSSH while moving the mouse, reported in issue #3735.
    let records = concat!(
        "\x1b[0;0;27;1;0;1_",
        "\x1b[0;0;91;1;0;1_",
        "\x1b[0;0;77;1;0;1_",
        "\x1b[16;42;0;1;16;1_",
        "\x1b[67;46;67;1;16;1_",
        "\x1b[67;46;67;0;16;1_",
        "\x1b[16;42;0;0;0;1_",
        "\x1b[16;42;0;1;16;1_",
        "\x1b[75;37;75;1;16;1_",
        "\x1b[75;37;75;0;16;1_",
        "\x1b[16;42;0;0;0;1_",
        "\x1b[16;42;0;1;16;1_",
        "\x1b[49;2;33;1;16;1_",
        "\x1b[49;2;33;0;16;1_",
        "\x1b[16;42;0;0;0;1_",
    )
    .chars()
    .map(key_char);

    let mut translator = WindowsInputTranslator::default();
    let events = records
        .flat_map(|record| translator.translate(record))
        .collect::<Vec<_>>();
    assert_eq!(
        events,
        vec![crate::protocol::ClientInputEvent::Mouse {
            kind: crate::protocol::ClientMouseKind::Moved,
            column: 42,
            row: 0,
            modifiers: 0,
        }]
    );
    assert!(translator.idle().is_empty());
    assert_eq!(
        semantic_only(translator.translate(key_vk_with_unicode(0x58, 'x', 0))),
        vec![crate::protocol::ClientInputEvent::Key {
            code: crate::protocol::ClientKeyCode::Char('x'),
            modifiers: 0,
            kind: crate::protocol::ClientKeyKind::Press,
            repeat_count: 1,
            generated_text: None,
            source: crate::protocol::ClientKeySource::Synthesized,
        }]
    );
}

#[test]
fn vti_default_mouse_prefix_does_not_capture_native_shifted_key() {
    let native_press = key_vk_with_scan_unicode(0x43, 0x2e, 'C', 0x0010);
    let native_release = key_vk_up_with_scan_unicode(0x43, 0x2e, 'C', 0x0010);
    let records = win32_input_mode_encoded_raw_bytes(b"\x1b[M")
        .into_iter()
        .chain([native_press, native_release]);

    assert_eq!(
        translate(records),
        vec![
            crate::protocol::ClientInputEvent::Key {
                code: crate::protocol::ClientKeyCode::Char('C'),
                modifiers: crossterm::event::KeyModifiers::SHIFT.bits(),
                kind: crate::protocol::ClientKeyKind::Press,
                repeat_count: 1,
                generated_text: Some("C".into()),
                source: crate::protocol::ClientKeySource::Synthesized,
            },
            crate::protocol::ClientInputEvent::Key {
                code: crate::protocol::ClientKeyCode::Char('C'),
                modifiers: crossterm::event::KeyModifiers::SHIFT.bits(),
                kind: crate::protocol::ClientKeyKind::Release,
                repeat_count: 1,
                generated_text: None,
                source: crate::protocol::ClientKeySource::Synthesized,
            },
        ]
    );
}

#[test]
fn vti_incomplete_default_mouse_restores_nested_key_on_idle() {
    let shift_down = WindowsKeyRecord {
        key_down: true,
        repeat_count: 1,
        virtual_key_code: 0x10,
        virtual_scan_code: 0x2a,
        unicode: 0,
        control_key_state: 0x0010,
    };
    let c_down = WindowsKeyRecord {
        key_down: true,
        repeat_count: 1,
        virtual_key_code: 0x43,
        virtual_scan_code: 0x2e,
        unicode: 'C' as u16,
        control_key_state: 0x0010,
    };
    let mut records = win32_input_mode_encoded_raw_bytes(b"\x1b[M");
    for record in [
        shift_down,
        c_down,
        WindowsKeyRecord {
            key_down: false,
            ..c_down
        },
    ] {
        records.extend(win32_input_mode_encoded_record(record));
    }

    let mut translator = WindowsInputTranslator::default();
    assert!(records
        .into_iter()
        .flat_map(|record| translator.translate(record))
        .collect::<Vec<_>>()
        .is_empty());
    assert_eq!(
        semantic_only(translator.idle()),
        vec![
            crate::protocol::ClientInputEvent::Key {
                code: crate::protocol::ClientKeyCode::Char('C'),
                modifiers: crossterm::event::KeyModifiers::SHIFT.bits(),
                kind: crate::protocol::ClientKeyKind::Press,
                repeat_count: 1,
                generated_text: Some("C".into()),
                source: crate::protocol::ClientKeySource::Synthesized,
            },
            crate::protocol::ClientInputEvent::Key {
                code: crate::protocol::ClientKeyCode::Char('C'),
                modifiers: crossterm::event::KeyModifiers::SHIFT.bits(),
                kind: crate::protocol::ClientKeyKind::Release,
                repeat_count: 1,
                generated_text: None,
                source: crate::protocol::ClientKeySource::Synthesized,
            },
        ]
    );
}

#[test]
fn vti_invalid_default_mouse_restores_nested_key() {
    let space_down = WindowsKeyRecord {
        key_down: true,
        repeat_count: 1,
        virtual_key_code: 0x20,
        virtual_scan_code: 0x39,
        unicode: ' ' as u16,
        control_key_state: 0,
    };
    let mut records = win32_input_mode_encoded_raw_bytes(b"\x1b[MCK");
    for record in [
        space_down,
        WindowsKeyRecord {
            key_down: false,
            ..space_down
        },
    ] {
        records.extend(win32_input_mode_encoded_record(record));
    }

    assert_eq!(
        translate(records),
        vec![
            crate::protocol::ClientInputEvent::Key {
                code: crate::protocol::ClientKeyCode::Char(' '),
                modifiers: 0,
                kind: crate::protocol::ClientKeyKind::Press,
                repeat_count: 1,
                generated_text: None,
                source: crate::protocol::ClientKeySource::Synthesized,
            },
            crate::protocol::ClientInputEvent::Key {
                code: crate::protocol::ClientKeyCode::Char(' '),
                modifiers: 0,
                kind: crate::protocol::ClientKeyKind::Release,
                repeat_count: 1,
                generated_text: None,
                source: crate::protocol::ClientKeySource::Synthesized,
            },
        ]
    );
}

#[test]
fn vti_all_zero_default_mouse_records_do_not_retain_key_identity() {
    let records = win32_input_mode_encoded_raw_bytes(b"\x1b[MCK1\x1b[MCL1");

    assert_eq!(
        translate(records),
        vec![
            crate::protocol::ClientInputEvent::Mouse {
                kind: crate::protocol::ClientMouseKind::Moved,
                column: 42,
                row: 16,
                modifiers: 0,
            },
            crate::protocol::ClientInputEvent::Mouse {
                kind: crate::protocol::ClientMouseKind::Moved,
                column: 43,
                row: 16,
                modifiers: 0,
            },
        ]
    );
}

#[test]
fn vti_scan_zero_default_mouse_payload_suppresses_nested_release() {
    let payload_down = WindowsKeyRecord {
        key_down: true,
        repeat_count: 1,
        virtual_key_code: 0x31,
        virtual_scan_code: 0,
        unicode: '1' as u16,
        control_key_state: 0,
    };
    let mut records = win32_input_mode_encoded_raw_bytes(b"\x1b[MCK");
    for record in [
        payload_down,
        WindowsKeyRecord {
            key_down: false,
            ..payload_down
        },
    ] {
        records.extend(win32_input_mode_encoded_record(record));
    }

    assert_eq!(
        translate(records),
        vec![crate::protocol::ClientInputEvent::Mouse {
            kind: crate::protocol::ClientMouseKind::Moved,
            column: 42,
            row: 16,
            modifiers: 0,
        }]
    );
}

#[test]
fn vti_missing_mouse_payload_release_does_not_consume_next_press() {
    let payload_down = WindowsKeyRecord {
        key_down: true,
        repeat_count: 1,
        virtual_key_code: 0x31,
        virtual_scan_code: 0x02,
        unicode: '!' as u16,
        control_key_state: 0x0010,
    };
    let mut records = win32_input_mode_encoded_raw_bytes(b"\x1b[MCK");
    for record in [
        payload_down,
        payload_down,
        WindowsKeyRecord {
            key_down: false,
            ..payload_down
        },
    ] {
        records.extend(win32_input_mode_encoded_record(record));
    }

    assert_eq!(
        translate(records),
        vec![
            crate::protocol::ClientInputEvent::Mouse {
                kind: crate::protocol::ClientMouseKind::Moved,
                column: 42,
                row: 0,
                modifiers: 0,
            },
            crate::protocol::ClientInputEvent::Key {
                code: crate::protocol::ClientKeyCode::Char('!'),
                modifiers: crossterm::event::KeyModifiers::SHIFT.bits(),
                kind: crate::protocol::ClientKeyKind::Press,
                repeat_count: 1,
                generated_text: Some("!".into()),
                source: crate::protocol::ClientKeySource::Synthesized,
            },
            crate::protocol::ClientInputEvent::Key {
                code: crate::protocol::ClientKeyCode::Char('!'),
                modifiers: crossterm::event::KeyModifiers::SHIFT.bits(),
                kind: crate::protocol::ClientKeyKind::Release,
                repeat_count: 1,
                generated_text: None,
                source: crate::protocol::ClientKeySource::Synthesized,
            },
        ]
    );
}

#[test]
fn vti_repeated_default_mouse_payload_tracks_one_release() {
    let payload_down = WindowsKeyRecord {
        key_down: true,
        repeat_count: 1,
        virtual_key_code: 0x43,
        virtual_scan_code: 0x2e,
        unicode: 'C' as u16,
        control_key_state: 0x0010,
    };
    let payload_up = WindowsKeyRecord {
        key_down: false,
        ..payload_down
    };
    let mut records = win32_input_mode_encoded_raw_bytes(b"\x1b[M");
    for record in [
        payload_down,
        payload_down,
        payload_down,
        payload_up,
        payload_down,
        payload_up,
    ] {
        records.extend(win32_input_mode_encoded_record(record));
    }

    assert_eq!(
        translate(records),
        vec![
            crate::protocol::ClientInputEvent::Mouse {
                kind: crate::protocol::ClientMouseKind::Moved,
                column: 34,
                row: 34,
                modifiers: 0,
            },
            crate::protocol::ClientInputEvent::Key {
                code: crate::protocol::ClientKeyCode::Char('C'),
                modifiers: crossterm::event::KeyModifiers::SHIFT.bits(),
                kind: crate::protocol::ClientKeyKind::Press,
                repeat_count: 1,
                generated_text: Some("C".into()),
                source: crate::protocol::ClientKeySource::Synthesized,
            },
            crate::protocol::ClientInputEvent::Key {
                code: crate::protocol::ClientKeyCode::Char('C'),
                modifiers: crossterm::event::KeyModifiers::SHIFT.bits(),
                kind: crate::protocol::ClientKeyKind::Release,
                repeat_count: 1,
                generated_text: None,
                source: crate::protocol::ClientKeySource::Synthesized,
            },
        ]
    );
}

#[test]
fn vti_default_mouse_release_survives_modifier_interleaving() {
    let payload_down = WindowsKeyRecord {
        key_down: true,
        repeat_count: 1,
        virtual_key_code: 0x31,
        virtual_scan_code: 0x02,
        unicode: '!' as u16,
        control_key_state: 0x0010,
    };
    let shift_up = WindowsKeyRecord {
        key_down: false,
        repeat_count: 1,
        virtual_key_code: 0x10,
        virtual_scan_code: 0x2a,
        unicode: 0,
        control_key_state: 0,
    };
    let mut records = win32_input_mode_encoded_raw_bytes(b"\x1b[MCK");
    for record in [
        payload_down,
        shift_up,
        WindowsKeyRecord {
            key_down: false,
            unicode: '1' as u16,
            control_key_state: 0,
            ..payload_down
        },
    ] {
        records.extend(win32_input_mode_encoded_record(record));
    }

    assert_eq!(
        translate(records),
        vec![crate::protocol::ClientInputEvent::Mouse {
            kind: crate::protocol::ClientMouseKind::Moved,
            column: 42,
            row: 0,
            modifiers: 0,
        }]
    );
}

#[test]
fn vti_escape_arrow_sequence_becomes_arrow_key() {
    let records = "\x1b[A".chars().map(key_char);
    assert_eq!(
        translate(records),
        vec![crate::protocol::ClientInputEvent::Key {
            code: crate::protocol::ClientKeyCode::Up,
            modifiers: 0,
            kind: crate::protocol::ClientKeyKind::Press,

            repeat_count: 1,
            generated_text: None,
            source: crate::protocol::ClientKeySource::Synthesized,
        }]
    );
}

#[test]
fn vti_mouse_recovery_survives_idle_and_split_continuations() {
    let mut translator = WindowsInputTranslator::default();
    for record in "\x1b[<3".chars().map(key_char) {
        assert!(translator.translate(record).is_empty());
    }
    assert!(translator.idle().is_empty());
    assert!(translator.idle().is_empty());
    for record in "5;28;31M".chars().map(key_char) {
        assert!(translator.translate(record).is_empty());
        assert!(translator.idle().is_empty());
    }
    assert_eq!(
        translator.translate(key_char('x')),
        translate_with_provenance([key_char('x')])
    );
}

#[test]
fn vti_ignored_modifier_record_preserves_mouse_recovery() {
    for buffered in [false, true] {
        let mut translator = WindowsInputTranslator::default();
        for record in "\x1b[<3".chars().map(key_char) {
            assert!(translator.translate(record).is_empty());
        }
        assert!(translator.idle().is_empty());
        if buffered {
            assert!(translator.translate(key_char('5')).is_empty());
        }
        // A modifier-only Win32 input record emits no semantic input.
        for record in "\x1b[17;0;0;1;8;3_".chars().map(key_char) {
            assert!(translator.translate(record).is_empty());
        }
        let tail = if buffered { ";28;31M" } else { "5;28;31M" };
        for record in tail.chars().map(key_char) {
            assert!(translator.translate(record).is_empty());
        }
        assert_eq!(
            translator.translate(key_char('x')),
            translate_with_provenance([key_char('x')])
        );
    }
}

#[test]
fn vti_semantic_input_cancels_mouse_recovery_and_preserves_order() {
    // These hit Semantic, PasteAwareKey, and physical-Escape forwarding.
    for interruption in [
        WindowsInputRecord::Focus(true),
        key_vk_with_unicode(0x41, 'a', 0),
        key_vk_with_scan_unicode(0x1b, 1, '\x1b', 0),
    ] {
        for buffered in [false, true] {
            let mut translator = WindowsInputTranslator::default();
            for record in "\x1b[<3".chars().map(key_char) {
                assert!(translator.translate(record).is_empty());
            }
            assert!(translator.idle().is_empty());
            if buffered {
                assert!(translator.translate(key_char('5')).is_empty());
            }
            let mut events = translator.translate(interruption);
            events.extend(translator.idle());
            let mut expected = if buffered {
                translate_with_provenance([key_char('5')])
            } else {
                Vec::new()
            };
            let mut baseline = WindowsInputTranslator::default();
            expected.extend(baseline.translate(interruption));
            expected.extend(baseline.idle());
            assert_eq!(events, expected);

            let mut later = Vec::new();
            for record in "5;28;31M".chars().map(key_char) {
                later.extend(translator.translate(record));
            }
            assert_eq!(
                later,
                translate_with_provenance("5;28;31M".chars().map(key_char))
            );
        }
    }
}

#[test]
fn vti_lone_escape_flushes_only_after_idle() {
    let mut translator = WindowsInputTranslator::default();
    assert!(translator.translate(key_char('\x1b')).is_empty());
    assert_eq!(
        translator.idle(),
        vec![crate::protocol::ClientInputEvent::Key {
            code: crate::protocol::ClientKeyCode::Esc,
            modifiers: 0,
            kind: crate::protocol::ClientKeyKind::Press,

            repeat_count: 1,
            generated_text: None,
            source: crate::protocol::ClientKeySource::Vt { bytes: vec![0x1b] },
        }]
    );
}

#[test]
fn vti_synthetic_shift_enter_after_lone_escape_stays_semantic() {
    let mut translator = WindowsInputTranslator::default();
    assert!(translator.translate(key_char('\x1b')).is_empty());
    assert_eq!(
        translator.translate(key_vk_with_unicode(0, '\r', 0x0010)),
        vec![
            crate::protocol::ClientInputEvent::Key {
                code: crate::protocol::ClientKeyCode::Esc,
                modifiers: 0,
                kind: crate::protocol::ClientKeyKind::Press,

                repeat_count: 1,
                generated_text: None,
                source: crate::protocol::ClientKeySource::Vt { bytes: vec![0x1b] },
            },
            crate::protocol::ClientInputEvent::Key {
                code: crate::protocol::ClientKeyCode::Enter,
                modifiers: crossterm::event::KeyModifiers::SHIFT.bits(),
                kind: crate::protocol::ClientKeyKind::Press,

                repeat_count: 1,
                generated_text: None,
                source: crate::protocol::ClientKeySource::Synthesized,
            },
        ]
    );
}

#[test]
fn vti_semantic_event_flushes_pending_raw_first() {
    let mut translator = WindowsInputTranslator::default();
    assert!(translator.translate(key_char('\x1b')).is_empty());
    assert_eq!(
        semantic_only(translator.translate(key_vk(0x26, 0))),
        vec![
            crate::protocol::ClientInputEvent::Key {
                code: crate::protocol::ClientKeyCode::Esc,
                modifiers: 0,
                kind: crate::protocol::ClientKeyKind::Press,

                repeat_count: 1,
                generated_text: None,
                source: crate::protocol::ClientKeySource::Synthesized,
            },
            crate::protocol::ClientInputEvent::Key {
                code: crate::protocol::ClientKeyCode::Up,
                modifiers: 0,
                kind: crate::protocol::ClientKeyKind::Press,

                repeat_count: 1,
                generated_text: None,
                source: crate::protocol::ClientKeySource::Synthesized,
            },
        ]
    );
}

#[test]
fn vti_real_ctrl_c_record_stays_semantic() {
    assert_eq!(
        translate([key_vk_with_unicode(0x43, '\u{3}', 0x0008)]),
        vec![crate::protocol::ClientInputEvent::Key {
            code: crate::protocol::ClientKeyCode::Char('c'),
            modifiers: crossterm::event::KeyModifiers::CONTROL.bits(),
            kind: crate::protocol::ClientKeyKind::Press,

            repeat_count: 1,
            generated_text: None,
            source: crate::protocol::ClientKeySource::Synthesized,
        }]
    );
}

#[test]
fn vti_right_alt_special_key_preserves_alt_modifier() {
    assert_eq!(
        translate([key_vk(0x26, 0x0001)]),
        vec![crate::protocol::ClientInputEvent::Key {
            code: crate::protocol::ClientKeyCode::Up,
            modifiers: crossterm::event::KeyModifiers::ALT.bits(),
            kind: crate::protocol::ClientKeyKind::Press,

            repeat_count: 1,
            generated_text: None,
            source: crate::protocol::ClientKeySource::Synthesized,
        }]
    );
}

#[test]
fn vti_altgr_printable_key_is_not_terminal_alt_prefix() {
    assert_eq!(
        translate([key_vk_with_unicode(0x32, '@', 0x0001 | 0x0008)]),
        vec![crate::protocol::ClientInputEvent::Key {
            code: crate::protocol::ClientKeyCode::Char('@'),
            modifiers: 0,
            kind: crate::protocol::ClientKeyKind::Press,

            repeat_count: 1,
            generated_text: None,
            source: crate::protocol::ClientKeySource::Synthesized,
        }]
    );
}

#[test]
fn vti_alt_code_unicode_on_alt_release_is_preserved() {
    assert_eq!(
        translate([key_vk_up_with_unicode(0x12, 'é', 0)]),
        vec![crate::protocol::ClientInputEvent::Key {
            code: crate::protocol::ClientKeyCode::Char('é'),
            modifiers: 0,
            kind: crate::protocol::ClientKeyKind::Press,
            repeat_count: 1,
            generated_text: Some("é".into()),
            source: crate::protocol::ClientKeySource::Synthesized,
        }]
    );
}

#[test]
fn vti_semantic_surrogate_pair_preserves_emoji() {
    let mut translator = WindowsInputTranslator::default();
    let high = key_vk_with_utf16(0xe7, 0xd83d);
    let low = key_vk_with_utf16(0xe7, 0xde42);

    assert!(translator.translate(high).is_empty());
    assert_eq!(
        translator.translate(low),
        vec![crate::protocol::ClientInputEvent::Key {
            code: crate::protocol::ClientKeyCode::Char('🙂'),
            modifiers: 0,
            kind: crate::protocol::ClientKeyKind::Press,

            repeat_count: 1,
            generated_text: None,
            source: crate::protocol::ClientKeySource::Synthesized,
        }]
    );
}

#[test]
fn vti_surrogate_pair_paste_preserves_emoji() {
    let mut translator = WindowsInputTranslator::default();
    let records = [
        key_char('\x1b'),
        key_char('['),
        key_char('2'),
        key_char('0'),
        key_char('0'),
        key_char('~'),
        key_vk_with_utf16(0, 0xd83d),
        key_vk_with_utf16(0, 0xde42),
        key_char('\x1b'),
        key_char('['),
        key_char('2'),
        key_char('0'),
        key_char('1'),
        key_char('~'),
    ];

    let events = records
        .into_iter()
        .flat_map(|record| translator.translate(record))
        .collect::<Vec<_>>();
    assert_eq!(
        events,
        vec![crate::protocol::ClientInputEvent::Paste {
            text: "🙂".into()
        }]
    );
}

#[test]
fn vti_nonzero_vk_surrogate_pair_inside_paste_preserves_emoji() {
    let mut translator = WindowsInputTranslator::default();
    let high = key_vk_with_utf16(0xe7, 0xd83d);
    let low = key_vk_with_utf16(0xe7, 0xde42);
    let records = "\x1b[200~"
        .chars()
        .map(key_char)
        .chain([high, low])
        .chain("\x1b[201~".chars().map(key_char));

    let events = records
        .into_iter()
        .flat_map(|record| translator.translate(record))
        .collect::<Vec<_>>();
    assert_eq!(
        events,
        vec![crate::protocol::ClientInputEvent::Paste {
            text: "🙂".into()
        }]
    );
}

#[test]
fn vti_mouse_press_release_records_are_preserved() {
    let events = translate([
        WindowsInputRecord::Mouse(WindowsMouseRecord {
            x: 3,
            y: 4,
            button_state: 0x0001,
            control_key_state: 0,
            event_flags: 0,
        }),
        WindowsInputRecord::Mouse(WindowsMouseRecord {
            x: 3,
            y: 4,
            button_state: 0,
            control_key_state: 0,
            event_flags: 0,
        }),
    ]);

    assert_eq!(
        events,
        vec![
            crate::protocol::ClientInputEvent::Mouse {
                kind: crate::protocol::ClientMouseKind::Down(
                    crate::protocol::ClientMouseButton::Left,
                ),
                column: 3,
                row: 4,
                modifiers: 0,
            },
            crate::protocol::ClientInputEvent::Mouse {
                kind: crate::protocol::ClientMouseKind::Up(
                    crate::protocol::ClientMouseButton::Left,
                ),
                column: 3,
                row: 4,
                modifiers: 0,
            },
        ]
    );
}

#[test]
fn vti_horizontal_wheel_records_match_crossterm_direction() {
    let events = translate([
        WindowsInputRecord::Mouse(WindowsMouseRecord {
            x: 3,
            y: 4,
            button_state: 0xffff_0000,
            control_key_state: 0,
            event_flags: 0x0008,
        }),
        WindowsInputRecord::Mouse(WindowsMouseRecord {
            x: 3,
            y: 4,
            button_state: 0x0001_0000,
            control_key_state: 0,
            event_flags: 0x0008,
        }),
    ]);

    assert_eq!(
        events,
        vec![
            crate::protocol::ClientInputEvent::Mouse {
                kind: crate::protocol::ClientMouseKind::ScrollLeft,
                column: 3,
                row: 4,
                modifiers: 0,
            },
            crate::protocol::ClientInputEvent::Mouse {
                kind: crate::protocol::ClientMouseKind::ScrollRight,
                column: 3,
                row: 4,
                modifiers: 0,
            },
        ]
    );
}

#[test]
fn vti_focus_records_are_preserved() {
    assert_eq!(
        translate([
            WindowsInputRecord::Focus(true),
            WindowsInputRecord::Focus(false)
        ]),
        vec![
            crate::protocol::ClientInputEvent::FocusGained,
            crate::protocol::ClientInputEvent::FocusLost,
        ]
    );
}
