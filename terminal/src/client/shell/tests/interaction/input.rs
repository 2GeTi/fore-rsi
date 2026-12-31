use crate::client::shell::tests::*;

#[test]
fn host_appearance_prefers_explicit_reports_over_background_inference() {
    let mut state = ClientShellState::new(ClientShellConfig::from_config(&Config::default()));
    state.config.theme_runtime.auto_switch = true;

    let light = crate::app::client_palette_for_appearance(
        &state.config.theme_runtime,
        crate::host_term::theme::HostAppearance::Light,
    );
    let dark = crate::app::client_palette_for_appearance(
        &state.config.theme_runtime,
        crate::host_term::theme::HostAppearance::Dark,
    );

    let inferred = state.handle_raw_events(vec![RawInputEvent::HostDefaultColor {
        kind: crate::host_term::theme::DefaultColorKind::Background,
        color: crate::host_term::theme::RgbColor {
            r: 255,
            g: 255,
            b: 255,
        },
    }]);
    assert!(inferred.repaint);
    assert!(matches!(
        inferred.requests.as_slice(),
        [ClientMessage::ClientShellHostTheme {
            update: crate::protocol::ClientHostThemeUpdate::DefaultColor {
                kind: crate::protocol::ClientHostDefaultColorKind::Background,
                ..
            }
        }]
    ));
    assert_eq!(
        state.host_appearance,
        Some(crate::host_term::theme::HostAppearance::Light)
    );
    assert!(!state.host_appearance_explicit);
    assert_eq!(state.config.palette, light);

    let explicit = state.handle_raw_events(vec![RawInputEvent::HostColorSchemeChanged(
        crate::host_term::theme::HostAppearance::Dark,
    )]);
    assert!(explicit.repaint);
    assert!(explicit.query_host_theme);
    assert!(matches!(
        explicit.requests.as_slice(),
        [ClientMessage::ClientShellHostTheme {
            update: crate::protocol::ClientHostThemeUpdate::Appearance(
                crate::protocol::ClientHostAppearance::Dark
            )
        }]
    ));
    assert_eq!(
        state.host_appearance,
        Some(crate::host_term::theme::HostAppearance::Dark)
    );
    assert!(state.host_appearance_explicit);
    assert_eq!(state.config.palette, dark);

    let ignored = state.handle_raw_events(vec![RawInputEvent::HostDefaultColor {
        kind: crate::host_term::theme::DefaultColorKind::Background,
        color: crate::host_term::theme::RgbColor {
            r: 255,
            g: 255,
            b: 255,
        },
    }]);
    assert!(!ignored.repaint);
    assert_eq!(ignored.requests.len(), 1);
    assert_eq!(
        state.host_appearance,
        Some(crate::host_term::theme::HostAppearance::Dark)
    );
    assert_eq!(state.config.palette, dark);
}

#[test]
fn full_host_palette_response_is_sent_as_one_theme_update() {
    use std::fmt::Write as _;

    let mut state = ClientShellState::new(ClientShellConfig::from_config(&Config::default()));
    let mut responses = String::new();
    for index in 0..=u8::MAX {
        let _ = write!(responses, "\x1b]4;{index};rgb:1111/2222/3333\x1b\\");
    }

    let outcome = state.handle_input_bytes(responses.as_bytes());

    let [ClientMessage::ClientShellHostTheme {
        update: crate::protocol::ClientHostThemeUpdate::PaletteColors(colors),
    }] = outcome.requests.as_slice()
    else {
        panic!(
            "expected one batched palette update, got {} requests",
            outcome.requests.len()
        );
    };
    assert_eq!(colors.len(), 256);
    assert_eq!(
        colors.iter().map(|(index, _)| *index).collect::<Vec<_>>(),
        (0..=u8::MAX).collect::<Vec<_>>()
    );
}

#[test]
fn modal_paste_shortcut_modifiers_are_platform_specific() {
    let key = |code, modifiers| crate::input::TerminalKey::new(code, modifiers);
    for macos in [false, true] {
        assert!(
            !crate::client::shell::input_handling::is_modal_paste_shortcut_for_platform(
                &key(
                    KeyCode::Char('v'),
                    KeyModifiers::CONTROL | KeyModifiers::ALT
                ),
                macos
            )
        );
    }

    assert!(
        crate::client::shell::input_handling::is_modal_paste_shortcut_for_platform(
            &key(KeyCode::Char('v'), KeyModifiers::CONTROL),
            false
        )
    );
    assert!(
        crate::client::shell::input_handling::is_modal_paste_shortcut_for_platform(
            &key(
                KeyCode::Char('V'),
                KeyModifiers::CONTROL | KeyModifiers::SHIFT
            ),
            false
        )
    );
    assert!(
        !crate::client::shell::input_handling::is_modal_paste_shortcut_for_platform(
            &key(KeyCode::Char('v'), KeyModifiers::SUPER),
            false
        )
    );
    assert!(
        crate::client::shell::input_handling::is_modal_paste_shortcut_for_platform(
            &key(KeyCode::Char('v'), KeyModifiers::CONTROL),
            true
        )
    );
    assert!(
        crate::client::shell::input_handling::is_modal_paste_shortcut_for_platform(
            &key(KeyCode::Char('v'), KeyModifiers::SUPER),
            true
        )
    );
    assert!(
        !crate::client::shell::input_handling::is_modal_paste_shortcut_for_platform(
            &key(KeyCode::Char('v'), KeyModifiers::ALT),
            true
        )
    );
}

#[test]
fn modal_paste_inserts_clipboard_text_through_overlay_text_path() {
    let mut state = ClientShellState::new(ClientShellConfig::from_config(&Config::default()));
    state.overlay = Some(ClientShellOverlay::Rename(ClientRenameOverlay {
        title: "rename pane",
        input: TextEditor::new("replace me", true),
        target: ClientRenameTarget::Pane {
            pane_id: "pane_1".into(),
        },
    }));
    let mut outcome = ClientShellInput::default();
    let key = crate::input::TerminalKey::new(KeyCode::Char('v'), KeyModifiers::CONTROL);

    assert!(
        state.handle_modal_paste_shortcut_with(&key, &mut outcome, || {
            Some("feature/pasted".into())
        })
    );
    assert!(outcome.repaint);
    assert!(matches!(
        state.overlay,
        Some(ClientShellOverlay::Rename(ClientRenameOverlay { ref input, .. }))
            if input.as_str() == "feature/pasted"
    ));
}

#[test]
fn client_shell_graphics_follow_final_shell_origin_and_local_overlay_visibility() {
    let mut state = ClientShellState::new(ClientShellConfig::from_config(&Config::default()));
    state.set_snapshot(Box::new(snapshot()));
    let mut pane_surface = surface();
    let key = crate::protocol::SurfaceGraphicsAssetKey {
        source: crate::protocol::SurfaceGraphicsSource::Terminal {
            target: crate::protocol::SurfaceGraphicsTarget::Pane {
                pane_id: "pane_1".into(),
            },
            image_id: 1,
        },
        image_width: 1,
        image_height: 1,
        format: crate::protocol::SurfaceGraphicsFormat::Rgba,
        data_len: 4,
        data_fingerprint: 17,
    };
    pane_surface.graphics = crate::protocol::SurfaceGraphicsScene {
        assets: vec![crate::protocol::SurfaceGraphicsAsset {
            key: key.clone(),
            data: vec![1, 2, 3, 4],
        }],
        placements: vec![crate::protocol::SurfaceGraphicsPlacement {
            asset: key,
            logical_placement_id: 1,
            x: 0,
            y: 0,
            cols: 1,
            rows: 1,
            source_x: 0,
            source_y: 0,
            source_width: 1,
            source_height: 1,
            x_offset: 0,
            y_offset: 0,
            z: 0,
            scrollback_offset: 0,
        }],
        retained_assets: Vec::new(),
    };
    state.set_pane_surface(pane_surface);

    let visible = state.compose(106, 20).expect("visible graphics frame");
    let visible = visible.graphics.clone().into_inline_bytes();
    let visible = String::from_utf8_lossy(&visible);
    assert!(visible.contains("a=t,t=d"));
    assert!(visible.contains("\u{1b}[2;27H"));

    state.overlay = Some(ClientShellOverlay::Onboarding);
    let uncovered = state.compose(106, 20).expect("overlay frame");
    assert!(
        !String::from_utf8_lossy(&uncovered.graphics.clone().into_inline_bytes()).contains("a=d")
    );
    assert!(
        String::from_utf8_lossy(&uncovered.graphics.clone().into_inline_bytes()).contains("a=p")
    );

    state.overlay = None;
    let restored = state.compose(106, 20).expect("restored graphics frame");
    let restored = restored.graphics.clone().into_inline_bytes();
    let restored = String::from_utf8_lossy(&restored);
    assert!(restored.contains("a=p"));
    assert!(!restored.contains("a=t,t=d"));
}

#[test]
fn delayed_link_fallback_does_not_replay_against_changed_geometry() {
    for url in [
        None,
        Some("https://example.test"),
        Some("file:///C:/Code/note.md"),
    ] {
        for changed in 0..4 {
            let mut state =
                ClientShellState::new(ClientShellConfig::from_config(&Config::default()));
            state.set_snapshot(Box::new(snapshot()));
            state.set_pane_surface(surface());
            state.compose(106, 20).expect("pane frame");
            let pane = state.hits.panes[0].clone();
            let down = MouseEvent {
                kind: MouseEventKind::Down(MouseButton::Left),
                column: pane.inner_rect.x + 2,
                row: pane.inner_rect.y + 1,
                modifiers: KeyModifiers::CONTROL,
            };
            let activate = state.handle_raw_events(vec![RawInputEvent::Mouse(down)]);
            let [ClientShellAction::Endpoint { request, .. }] = &activate.actions[..] else {
                panic!("expected link activation request");
            };
            match changed {
                0 => state.hits.panes[0].inner_rect.x += 1,
                1 => state.mode = ClientShellMode::Navigate,
                2 => state.config.mouse_capture = false,
                _ => {
                    state.overlay = Some(ClientShellOverlay::Help(ClientHelpOverlay {
                        query: TextEditor::default(),
                        search_focused: false,
                        scroll: 0,
                    }))
                }
            }
            let (_, actions) = state.handle_endpoint_result(
                "boot-1",
                &request.id,
                Ok(crate::api::types::ResponseResult::PaneLinkActivated {
                    url: url.map(str::to_owned),
                    handled: false,
                }),
            );
            assert!(
                actions.is_empty(),
                "late replies must not replay or open links"
            );
            assert!(state.url_click_consumes_until_up);
        }
    }
}

#[test]
fn invalid_experimental_reload_keeps_input_source_preference() {
    let mut shell = ClientShellConfig::from_config(&Config::default());
    shell.switch_ascii_input_source_in_prefix = true;
    let config = Config::default();
    shell.apply_live_config(&config, &[], &["experimental".to_owned()]);
    assert!(shell.switch_ascii_input_source_in_prefix);
    shell.apply_live_config(&config, &[], &[]);
    assert!(!shell.switch_ascii_input_source_in_prefix);
}

fn pane_key_events(
    outcome: &ClientShellInput,
) -> Vec<(
    crate::protocol::ClientKeyCode,
    crate::protocol::ClientKeyKind,
)> {
    outcome
        .requests
        .iter()
        .filter_map(|request| match request {
            ClientMessage::ClientShellPaneInput { events, .. } => Some(events),
            _ => None,
        })
        .flatten()
        .filter_map(|event| match event {
            ClientPaneInputEvent::Key { code, kind, .. } => Some((code.clone(), *kind)),
            _ => None,
        })
        .collect()
}

#[test]
fn text_press_release_survives_shift_released_first_and_never_becomes_a_repeat() {
    use crate::protocol::{ClientKeyCode, ClientKeyKind};

    let mut state = ClientShellState::new(ClientShellConfig::from_config(&Config::default()));
    state.set_host_reports_key_releases(true);
    state.set_snapshot(Box::new(snapshot()));
    state.set_pane_surface(surface());

    // Shift+A arrives as text; Shift is let go before A, so the release names
    // plain `a` with no shifted alternate.
    let press = state.handle_input_bytes(b"A");
    assert_eq!(
        pane_key_events(&press),
        [(ClientKeyCode::Char('A'), ClientKeyKind::Press)]
    );
    let release = state.handle_input_bytes(b"\x1b[97;1:3u");
    assert_eq!(
        pane_key_events(&release),
        [(ClientKeyCode::Char('a'), ClientKeyKind::Release)]
    );

    // A text press whose release never arrived must not turn the next press
    // into a repeat routed to the old target.
    let _ = state.handle_input_bytes(b"%");
    let again = state.handle_input_bytes(b"%");
    assert_eq!(
        pane_key_events(&again),
        [(ClientKeyCode::Char('%'), ClientKeyKind::Press)]
    );
}

#[test]
fn raw_backspace_follows_the_host_tty_erase_character() {
    use crate::protocol::{ClientKeyCode, ClientKeyKind};

    // #3244: MobaXterm sends 0x08 for Backspace and its tty says erase is ^H.
    for (erase, plain, alt) in [
        (
            Some(0x08),
            ClientKeyCode::Backspace,
            ClientKeyCode::Backspace,
        ),
        (
            Some(0x7f),
            ClientKeyCode::Char('h'),
            ClientKeyCode::Char('h'),
        ),
        (None, ClientKeyCode::Char('h'), ClientKeyCode::Char('h')),
    ] {
        let mut state = ClientShellState::new(ClientShellConfig::from_config(&Config::default()));
        state.set_host_erase_byte(erase);
        state.set_snapshot(Box::new(snapshot()));
        state.set_pane_surface(surface());

        let press = state.handle_input_bytes(b"\x08");
        assert_eq!(
            pane_key_events(&press),
            [(plain.clone(), ClientKeyKind::Press)],
            "erase {erase:?}"
        );
        let alt_press = state.handle_input_bytes(b"\x1b\x08");
        assert_eq!(
            pane_key_events(&alt_press),
            [(alt, ClientKeyKind::Press)],
            "alt, erase {erase:?}"
        );
    }
}

#[test]
fn shifted_punctuation_release_after_shift_reaches_the_pane() {
    use crate::protocol::{ClientKeyCode, ClientKeyKind};

    let mut state = ClientShellState::new(ClientShellConfig::from_config(&Config::default()));
    state.set_host_reports_key_releases(true);
    state.set_snapshot(Box::new(snapshot()));
    state.set_pane_surface(surface());

    // "?" arrives as text; with Shift let go first the release names only the
    // unshifted key, which no layout-free rule can relate to "?".
    let _ = state.handle_input_bytes(b"?");
    let release = state.handle_input_bytes(b"\x1b[47;1:3u");
    assert_eq!(
        pane_key_events(&release),
        [(ClientKeyCode::Char('/'), ClientKeyKind::Release)]
    );
    // Nothing is left to be released later as a stale "?".
    let blur = state.handle_input_bytes(b"\x1b[O");
    assert!(pane_key_events(&blur).is_empty());

    // With two text keys held the release is ambiguous and nothing is taken.
    let _ = state.handle_input_bytes(b"?");
    let _ = state.handle_input_bytes(b"!");
    let ambiguous = state.handle_input_bytes(b"\x1b[47;1:3u");
    assert!(pane_key_events(&ambiguous).is_empty());
}

#[test]
fn held_key_reports_keep_their_release_around_ime_commits_and_focus_loss() {
    use crate::protocol::{ClientKeyCode, ClientKeyKind};

    let new_state = || {
        let mut state = ClientShellState::new(ClientShellConfig::from_config(&Config::default()));
        state.set_host_reports_key_releases(true);
        state.set_snapshot(Box::new(snapshot()));
        state.set_pane_surface(surface());
        state
    };

    // A key report carrying its text (report-all host) is a real held key:
    // losing focus releases it.
    let mut state = new_state();
    let _ = state.handle_input_bytes(b"\x1b[97;;97u");
    let blur = state.handle_input_bytes(b"\x1b[O");
    assert_eq!(
        pane_key_events(&blur),
        [(ClientKeyCode::Char('a'), ClientKeyKind::Release)]
    );

    // Many IME commits while a key is held never displace that key: its
    // release still reaches the pane as the held key.
    let mut state = new_state();
    let _ = state.handle_input_bytes(b"\x1b[120;;120u");
    for ch in
        "\u{65e5}\u{672c}\u{8a9e}\u{d55c}\u{ad6d}\u{c5b4}\u{4e2d}\u{6587}\u{3042}\u{3044}\u{3046}"
            .chars()
    {
        let _ = state.handle_input_bytes(ch.to_string().as_bytes());
    }
    let release = state.handle_input_bytes(b"\x1b[120;1:3u");
    assert_eq!(
        pane_key_events(&release),
        [(ClientKeyCode::Char('x'), ClientKeyKind::Release)]
    );
}

#[test]
fn non_latin_ctrl_chord_release_matches_after_ctrl_is_let_go() {
    use crate::protocol::{ClientKeyCode, ClientKeyKind};

    let mut state = ClientShellState::new(ClientShellConfig::from_config(&Config::default()));
    state.set_host_reports_key_releases(true);
    state.set_snapshot(Box::new(snapshot()));
    state.set_pane_surface(surface());

    // Russian layout: Ctrl+\u{441} is the C key; Ctrl goes up before C.
    let press = state.handle_input_bytes(b"\x1b[1089::99;5u");
    assert_eq!(
        pane_key_events(&press),
        [(ClientKeyCode::Char('c'), ClientKeyKind::Press)]
    );
    let release = state.handle_input_bytes(b"\x1b[1089::99;1:3u");
    assert_eq!(
        pane_key_events(&release),
        [(ClientKeyCode::Char('c'), ClientKeyKind::Release)]
    );

    // Plain Cyrillic typing still releases as its own key.
    let _ = state.handle_input_bytes(b"\x1b[1089::99;;1089u");
    let release = state.handle_input_bytes(b"\x1b[1089::99;1:3u");
    assert_eq!(
        pane_key_events(&release),
        [(ClientKeyCode::Char('\u{441}'), ClientKeyKind::Release)]
    );
}

#[test]
fn unmatched_release_never_takes_a_held_key_while_herdr_owns_another_press() {
    use crate::protocol::{ClientKeyCode, ClientKeyKind};

    let mut state = ClientShellState::new(ClientShellConfig::from_config(&Config::default()));
    state.set_host_reports_key_releases(true);
    state.set_snapshot(Box::new(snapshot()));
    state.set_pane_surface(surface());

    // Hold `a` in the pane, then press the prefix: Herdr owns that press.
    let _ = state.handle_input_bytes(b"a");
    let _ = state.handle_input_bytes(b"\x1b[98;5u");
    // A release the leases cannot name must not be charged to the held `a`.
    let stray = state.handle_input_bytes(b"\x1b[47;1:3u");
    assert!(pane_key_events(&stray).is_empty());
    let release = state.handle_input_bytes(b"\x1b[97;1:3u");
    assert_eq!(
        pane_key_events(&release),
        [(ClientKeyCode::Char('a'), ClientKeyKind::Release)]
    );
}

#[test]
fn physical_release_uses_the_leased_press_code_with_current_modifiers() {
    let mut state = ClientShellState::new(ClientShellConfig::from_config(&Config::default()));
    state.set_snapshot(Box::new(snapshot()));
    state.set_pane_surface(surface());
    let press = crate::input::TerminalKey::new(KeyCode::Char('x'), KeyModifiers::empty())
        .with_windows_record(crate::input::WindowsKeyRecord {
            key_down: true,
            repeat_count: 1,
            virtual_key_code: 0x58,
            virtual_scan_code: 0x2d,
            unicode: 0,
            control_key_state: 0,
        });
    state.handle_raw_events(vec![RawInputEvent::Key(press)]);
    let release = crate::input::TerminalKey::new(KeyCode::Char('z'), KeyModifiers::SHIFT)
        .with_kind(crossterm::event::KeyEventKind::Release)
        .with_windows_record(crate::input::WindowsKeyRecord {
            key_down: false,
            repeat_count: 1,
            virtual_key_code: 0x5a,
            virtual_scan_code: 0x2d,
            unicode: 0,
            control_key_state: 0x0010,
        });

    let outcome = state.handle_raw_events(vec![RawInputEvent::Key(release)]);

    assert!(matches!(
        &outcome.requests[..],
        [ClientMessage::ClientShellPaneInput { events, .. }]
            if matches!(
                &events[..],
                [ClientPaneInputEvent::Key {
                    code: crate::protocol::ClientKeyCode::Char('x'),
                    modifiers,
                    kind: crate::protocol::ClientKeyKind::Release,
                    physical_key_id: Some(0x2d),
                    ..
                }] if *modifiers == KeyModifiers::SHIFT.bits()
            )
    ));
}

#[test]
fn highlighted_search_match_copies_after_in_flight_repeat() {
    let mut state = ClientShellState::new(ClientShellConfig::from_config(&Config::default()));
    state.set_snapshot(Box::new(snapshot()));
    let mut pane_surface = surface();
    pane_surface.panes[0].scroll = Some(crate::protocol::PaneSurfaceScrollMetrics {
        offset_from_bottom: 0,
        max_offset_from_bottom: 20,
        viewport_rows: 2,
    });
    state.set_pane_surface(pane_surface);
    state.compose(106, 20).expect("composed frame");
    let mut enter = ClientShellInput::default();
    state.record_binding(
        crate::input::KeybindMatch::Action(crate::input::KeybindAction::CopyMode),
        &mut enter,
    );
    let matches = vec![
        crate::api::types::PaneTextRange {
            start: crate::api::types::PaneTextPoint { row: 5, col: 2 },
            end: crate::api::types::PaneTextPoint { row: 5, col: 7 },
        },
        crate::api::types::PaneTextRange {
            start: crate::api::types::PaneTextPoint { row: 15, col: 1 },
            end: crate::api::types::PaneTextPoint { row: 15, col: 6 },
        },
    ];

    state.handle_raw_events(vec![RawInputEvent::Key(crate::input::TerminalKey::new(
        KeyCode::Char('/'),
        KeyModifiers::empty(),
    ))]);
    state.handle_raw_events(vec![RawInputEvent::Text(crate::input::TextCommit::new(
        "needle",
    ))]);
    let initial = state.handle_raw_events(vec![RawInputEvent::Key(
        crate::input::TerminalKey::new(KeyCode::Enter, KeyModifiers::empty()),
    )]);
    let [ClientShellAction::Endpoint { request, .. }] = &initial.actions[..] else {
        panic!("initial search request");
    };
    state.handle_endpoint_result(
        "boot-1",
        &request.id,
        Ok(copy_search_result(matches.clone(), Some(0))),
    );
    let repeat = state.handle_raw_events(vec![RawInputEvent::Key(crate::input::TerminalKey::new(
        KeyCode::Char('n'),
        KeyModifiers::empty(),
    ))]);
    let [ClientShellAction::Endpoint { request, .. }] = &repeat.actions[..] else {
        panic!("repeat search request");
    };
    let repeat_id = request.id.clone();

    let early_copy = state.handle_raw_events(vec![RawInputEvent::Key(
        crate::input::TerminalKey::new(KeyCode::Char('y'), KeyModifiers::empty()),
    )]);
    assert!(early_copy.actions.is_empty());
    assert_eq!(state.mode, ClientShellMode::Copy);

    let (_, actions) = state.handle_endpoint_result(
        "boot-1",
        &repeat_id,
        Ok(copy_search_result(matches, Some(1))),
    );
    assert_eq!(state.mode, ClientShellMode::Terminal);
    let selection_request_id = actions
        .iter()
        .find_map(|action| match action {
            ClientShellAction::Endpoint { request, .. }
                if matches!(
                    request.method,
                    crate::api::types::Method::PaneSelectionRead(_)
                ) =>
            {
                Some(request.id.clone())
            }
            _ => None,
        })
        .expect("deferred selection read");
    let (_, clipboard) = state.handle_endpoint_result(
        "boot-1",
        &selection_request_id,
        Ok(crate::api::types::ResponseResult::PaneSelection {
            pane_id: "pane_1".into(),
            text: "needle".into(),
        }),
    );
    assert!(matches!(
        &clipboard[..],
        [ClientShellAction::ClipboardWrite(bytes)] if bytes == b"needle"
    ));
}

#[test]
fn pixel_host_reports_use_cells_without_target_pixel_mode_and_release_outside() {
    let mut state = ClientShellState::new(ClientShellConfig::from_config(&Config::default()));
    state.set_snapshot(Box::new(snapshot()));
    let mut pane_surface = surface();
    pane_surface.panes[0].mouse_reporting = true;
    state.set_pane_surface(pane_surface);
    state.compose(106, 20).expect("composed frame");
    let pane = state.hits.panes[0].clone();
    let geometry =
        crate::input::mouse::HostGeometry::new(106, 20, 1060, 400).expect("host geometry");
    let x = u32::from(pane.inner_rect.x) * 10 + 21;
    let y = u32::from(pane.inner_rect.y) * 20 + 21;

    let down = state.handle_pixel_mouse(format!("\x1b[<0;{x};{y}M").as_bytes(), geometry);
    assert!(matches!(
        &down.requests[..],
        [ClientMessage::ClientShellPaneInput { events, .. }]
            if matches!(
                &events[..],
                [ClientPaneInputEvent::Mouse {
                    position: ClientMousePosition::Cell { column: 2, row: 1 },
                    ..
                }]
            )
    ));

    state.hits.panes.clear();
    let release = state.handle_pixel_mouse(b"\x1b[<0;1;1m", geometry);
    assert!(matches!(
        &release.requests[..],
        [ClientMessage::ClientShellPaneInput { pane_id, events }]
            if pane_id == "pane_1"
                && matches!(
                    &events[..],
                    [ClientPaneInputEvent::Mouse {
                        kind: crate::protocol::ClientMouseKind::Up(
                            crate::protocol::ClientMouseButton::Left
                        ),
                        position: ClientMousePosition::Cell { .. },
                        ..
                    }]
                )
    ));
    assert!(state.pane_mouse_gesture.is_none());
}

#[test]
fn shell_targets_unconsumed_input_and_keeps_prefix_local() {
    let config = ClientShellConfig::from_config(&Config::default());
    let mut state = ClientShellState::new(config);
    state.set_snapshot(Box::new(snapshot()));

    let text = state.handle_input_bytes(b"hello");
    assert_eq!(text.requests.len(), 1);
    let ClientMessage::ClientShellPaneInput { pane_id, events } = &text.requests[0] else {
        panic!("expected targeted pane input");
    };
    assert_eq!(pane_id, "pane_1");
    assert_eq!(events.len(), 5);
    assert!(matches!(
        &events[0],
        ClientPaneInputEvent::Key {
            code: crate::protocol::ClientKeyCode::Char('h'),
            generated_text: Some(text),
            ..
        } if text == "h"
    ));

    let interrupt = state.handle_input_bytes(b"\x1b[99;5u");
    assert_eq!(interrupt.requests.len(), 1);
    let ClientMessage::ClientShellPaneInput { events, .. } = &interrupt.requests[0] else {
        panic!("expected semantic interrupt");
    };
    assert!(matches!(
        &events[..],
        [ClientPaneInputEvent::Key {
            code: crate::protocol::ClientKeyCode::Char('c'),
            modifiers,
            kind: crate::protocol::ClientKeyKind::Press,
            ..
        }] if *modifiers == KeyModifiers::CONTROL.bits()
    ));

    let alt = state.handle_input_bytes(b"\x1b[120;3u");
    let ClientMessage::ClientShellPaneInput { events, .. } = &alt.requests[0] else {
        panic!("expected semantic alt key");
    };
    assert!(matches!(
        &events[..],
        [ClientPaneInputEvent::Key {
            code: crate::protocol::ClientKeyCode::Char('x'),
            modifiers,
            ..
        }] if *modifiers == KeyModifiers::ALT.bits()
    ));
    assert!(state.handle_input_bytes(&[0x02]).exit.is_none());
    let detach = state.handle_input_bytes(b"q");
    assert_eq!(detach.exit, Some(crate::client::ClientExit::Closed));
    assert!(detach.requests.is_empty());
}

#[test]
fn pane_key_release_keeps_the_press_target() {
    let mut state = ClientShellState::new(ClientShellConfig::from_config(&Config::default()));
    state.set_snapshot(Box::new(snapshot()));

    let press = state.handle_input_bytes(b"\x1b[99;5u");
    let release = state.handle_input_bytes(b"\x1b[99;5:3u");
    let ClientMessage::ClientShellPaneInput {
        pane_id: press_target,
        ..
    } = &press.requests[0]
    else {
        panic!("expected targeted press");
    };
    let ClientMessage::ClientShellPaneInput {
        pane_id: release_target,
        events,
    } = &release.requests[0]
    else {
        panic!("expected targeted release");
    };
    assert_eq!(release_target, press_target);
    assert!(matches!(
        &events[..],
        [ClientPaneInputEvent::Key {
            kind: crate::protocol::ClientKeyKind::Release,
            ..
        }]
    ));
}

#[test]
fn help_overlay_uses_live_keymap_and_owns_filter_state() {
    let mut state = ClientShellState::new(ClientShellConfig::from_config(&Config::default()));
    state.set_snapshot(Box::new(snapshot()));
    state.set_pane_surface(surface());
    let mut open = ClientShellInput::default();
    state.record_binding(
        crate::input::KeybindMatch::Action(crate::input::KeybindAction::Help),
        &mut open,
    );
    let initial = state.compose(106, 30).expect("help overlay");
    let text = initial
        .cells
        .chunks(initial.width as usize)
        .map(|row| {
            row.iter()
                .map(|cell| cell.symbol.as_str())
                .collect::<String>()
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert!(text.contains("keybinds"));
    assert!(text.contains("prefix mode"));

    assert!(state.handle_input_bytes(b"/").actions.is_empty());
    assert!(state.handle_input_bytes(b"workspace").actions.is_empty());
    let filtered = state.compose(106, 30).expect("filtered help");
    let text = filtered
        .cells
        .chunks(filtered.width as usize)
        .map(|row| {
            row.iter()
                .map(|cell| cell.symbol.as_str())
                .collect::<String>()
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert!(text.contains("workspace navigation"));
    assert!(!text.contains("prefix mode"));
    assert!(filtered
        .cursor
        .as_ref()
        .is_some_and(|cursor| cursor.visible));

    assert!(state.handle_input_bytes(b"\x1b").repaint);
    assert!(matches!(state.overlay, Some(ClientShellOverlay::Help(_))));
    assert!(state.handle_input_bytes(b"\x1b").repaint);
    assert!(state.overlay.is_none());
}

#[test]
fn rename_pane_empty_value_is_preserved_as_a_clear_request() {
    let mut snapshot = snapshot();
    snapshot.panes[0].label = Some("build".into());
    let mut state = ClientShellState::new(ClientShellConfig::from_config(&Config::default()));
    state.set_snapshot(Box::new(snapshot));
    let mut open = ClientShellInput::default();
    state.record_binding(
        crate::input::KeybindMatch::Action(crate::input::KeybindAction::RenamePane),
        &mut open,
    );
    assert!(state.handle_input_bytes(&[0x15]).actions.is_empty());
    let save = state.handle_input_bytes(b"\r");
    let [ClientShellAction::Endpoint { request, .. }] = &save.actions[..] else {
        panic!("pane rename should use endpoint API");
    };
    assert!(matches!(
        &request.method,
        crate::api::types::Method::PaneRename(params)
            if params.pane_id == "pane_1" && params.label.as_deref() == Some("")
    ));
}

#[test]
fn styled_client_composition_preserves_pane_hyperlinks() {
    for uri in [
        "https://example.test",
        "obsidian://open?vault=meta&file=note.md",
    ] {
        for draw_host_cursor in [false, true] {
            let mut state =
                ClientShellState::new(ClientShellConfig::from_config(&Config::default()));
            state.set_snapshot(Box::new(snapshot()));
            let mut pane_surface = surface();
            let linked = Buffer::with_lines(["LIVE", "PANE"]);
            pane_surface.frame = FrameData::from_ratatui_buffer_with_hyperlinks(
                &linked,
                None,
                &[((0, 0), "L".into(), uri.into())],
            );
            state.set_pane_surface(pane_surface);
            let mut selection = crate::input::selection::Selection::absolute_range(
                "pane_1".to_owned(),
                (0, 0),
                (0, 1),
            );
            assert!(selection.finish());
            state.selection = Some(selection);
            let frame = state.compose(106, 20).expect("composed frame");
            let hit = &state.hits.panes[0];
            let index = usize::from(hit.inner_rect.y) * usize::from(frame.width)
                + usize::from(hit.inner_rect.x);
            let link = frame.cells[index].hyperlink.expect("linked cell") as usize;
            assert_eq!(frame.hyperlinks[link], uri);
            let x = hit.inner_rect.x;
            let y = hit.inner_rect.y;
            let mut client = crate::client::state::ClientState::test_new();
            client.draw_host_cursor = draw_host_cursor;
            let mut terminal = crate::ghostty::Terminal::new(106, 20, 0).unwrap();
            for (phase, (capture, repaint)) in [
                (false, false),
                (true, false),
                (false, false),
                (true, true),
                (true, false),
                (false, true),
            ]
            .into_iter()
            .enumerate()
            {
                client.shell_mouse_capture_preference = capture;
                // Effective mouse reporting may still be requested by a pane app.
                client.mouse_capture_active = true;
                client.repaint_pending = repaint;
                let mut frame = state.compose(106, 20).expect("linked semantic frame");
                let link = frame.cells[index].hyperlink.expect("retained link") as usize;
                assert_eq!(frame.hyperlinks[link], uri);
                // Change the linked cell on the diff pass so it must be painted again.
                if phase == 4 {
                    frame.frame.cells[index].symbol = "D".into();
                }
                frame.frame.cursor = Some(crate::protocol::CursorState {
                    x: x + 1,
                    y,
                    visible: true,
                    shape: Default::default(),
                });
                let expected = frame.cells[index].symbol.clone();
                let mut output = Vec::new();
                assert!(client.try_present_frame_to(&mut output, frame));
                terminal.write(&output);
                assert_eq!(
                    terminal.viewport_hyperlink_uri(x, u32::from(y)).unwrap(),
                    (!capture).then_some(uri.to_owned()),
                    "host link ownership must follow configured capture for {uri}"
                );
                let (_, label) = terminal.screen_cell(x, u32::from(y)).unwrap();
                assert_eq!(label, expected.chars().map(u32::from).collect::<Vec<_>>());
            }
        }
    }
}

#[test]
fn every_configured_prefix_enters_prefix_mode() {
    let mut config = Config::default();
    config.keys.prefix =
        crate::config::BindingConfig::Many(vec!["ctrl+space".to_owned(), "ctrl+s".to_owned()]);
    let mut state = ClientShellState::new(ClientShellConfig::from_config(&config));
    state.set_snapshot(Box::new(snapshot()));

    for combo in [
        (KeyCode::Char(' '), KeyModifiers::CONTROL),
        (KeyCode::Char('s'), KeyModifiers::CONTROL),
    ] {
        let _ = state.handle_raw_events(vec![RawInputEvent::Key(crate::input::TerminalKey::new(
            combo.0, combo.1,
        ))]);
        assert_eq!(state.mode, ClientShellMode::Prefix);

        let _ = state.handle_raw_events(vec![RawInputEvent::Key(crate::input::TerminalKey::new(
            KeyCode::Esc,
            KeyModifiers::empty(),
        ))]);
        assert_eq!(state.mode, ClientShellMode::Terminal);
    }
}

fn pane_text_commits(outcome: &ClientShellInput) -> Vec<String> {
    outcome
        .requests
        .iter()
        .filter_map(|request| match request {
            ClientMessage::ClientShellPaneInput { events, .. } => Some(events),
            _ => None,
        })
        .flatten()
        .filter_map(|event| match event {
            ClientPaneInputEvent::TextCommit(text) => Some(text.clone()),
            _ => None,
        })
        .collect()
}

/// A Kitty host that Herdr switched to report-all for prefix or navigate
/// mode. Plain text can still arrive: Tern ignores report-all, IMEs commit
/// text, and Ghostty `text:` binds type their bytes (#5255).
fn report_all_kitty_host_state(snapshot: crate::protocol::ClientShellSnapshot) -> ClientShellState {
    let mut state = ClientShellState::new(ClientShellConfig::from_config(&Config::default()));
    state.set_host_reports_key_releases(true);
    state.set_host_reports_all_keys(true);
    state.set_snapshot(Box::new(snapshot));
    state.set_pane_surface(surface());
    state
}

#[test]
fn plain_text_after_the_prefix_runs_the_prefix_binding_on_a_report_all_host() {
    // Prefix as a key report, then a plain `q` (Tern, IME commit).
    let mut state = report_all_kitty_host_state(snapshot());
    let _ = state.handle_input_bytes(b"\x1b[98;5u");
    assert_eq!(state.mode, ClientShellMode::Prefix);
    let detach = state.handle_input_bytes(b"q");
    assert!(
        detach.exit == Some(crate::client::ClientExit::Closed),
        "plain q after a reported prefix must detach"
    );
    assert!(pane_text_commits(&detach).is_empty());

    // Raw prefix byte and the key in one write (Ghostty `text:` bind).
    let mut state = report_all_kitty_host_state(snapshot());
    let detach = state.handle_input_bytes(b"\x02q");
    assert!(
        detach.exit == Some(crate::client::ClientExit::Closed),
        "one-write ^B q must detach"
    );
    assert!(pane_text_commits(&detach).is_empty());
}

#[test]
fn plain_text_in_navigate_mode_runs_the_navigate_binding_on_a_report_all_host() {
    let mut snapshot = snapshot();
    let mut second = snapshot.workspaces[0].clone();
    second.workspace_id = "ws_2".into();
    second.number = 2;
    second.label = "second".into();
    second.focused = false;
    snapshot.workspaces.push(second);
    let mut state = report_all_kitty_host_state(snapshot);

    let _ = state.handle_input_bytes(b"\x1b[98;5u");
    let _ = state.handle_input_bytes(b"\x1b[119u");
    assert_eq!(state.mode, ClientShellMode::Navigate);
    let jump = state.handle_input_bytes(b"2");
    assert!(
        jump.actions.iter().any(|action| matches!(
            action,
            ClientShellAction::Endpoint { request, .. }
                if matches!(
                    &request.method,
                    crate::api::types::Method::WorkspaceFocus(target)
                        if target.workspace_id == "ws_2"
                )
        )),
        "plain 2 in navigate mode must focus workspace 2"
    );
}

#[test]
fn committed_text_still_reaches_a_report_all_pane_as_text() {
    // The #5017 behavior #5255 must keep: in a pane that asked for every key,
    // IME and compose commits arrive as text, not invented key reports.
    let mut state = report_all_kitty_host_state(snapshot());
    assert_eq!(state.mode, ClientShellMode::Terminal);
    let cjk = state.handle_input_bytes("\u{4f60}\u{597d}".as_bytes());
    assert_eq!(pane_text_commits(&cjk).concat(), "\u{4f60}\u{597d}");
    let ascii = state.handle_input_bytes(b"n");
    assert_eq!(pane_text_commits(&ascii), ["n"]);

    // And after leaving prefix mode the pane gets text commits again.
    let _ = state.handle_input_bytes(b"\x1b[98;5u");
    let _ = state.handle_input_bytes(b"\x1b");
    assert_eq!(state.mode, ClientShellMode::Terminal);
    let after = state.handle_input_bytes("\u{3042}".as_bytes());
    assert_eq!(pane_text_commits(&after).concat(), "\u{3042}");
}

// Protect live ForeRSI workflows from accidental single-chord Ctrl+C termination with a
// Claude Code-style inline second-Ctrl+C window while keeping archived exit immediate,
// native detach intact, and window topology unified.
#[test]
fn fore_rsi_confirms_live_ctrl_c_and_locks_window_topology() {
    let mut config = ClientShellConfig::from_config(&Config::default());
    config.fore_rsi = true;
    config.fore_rsi_confirm_stop = true;
    let mut snap = snapshot();
    snap.panes[0].tokens = vec![("forersi_view".into(), "progress".into())];
    let mut agent_pane = snap.panes[0].clone();
    agent_pane.pane_id = "pane_agent".into();
    agent_pane.focused = false;
    agent_pane.tokens = vec![
        ("forersi_group".into(), "global".into()),
        ("forersi_member".into(), "coordinator".into()),
        ("forersi_state".into(), "running".into()),
    ];
    snap.panes.push(agent_pane);
    snap.agents.push(crate::protocol::ClientShellAgent {
        pane_id: "pane_agent".into(),
        workspace_id: snap.workspaces[0].workspace_id.clone(),
        tab_id: snap.tabs[0].tab_id.clone(),
        name: Some("coordinator".into()),
        display_agent: Some("pi".into()),
        agent: Some("pi".into()),
        title: None,
        terminal_title: None,
        terminal_title_stripped: None,
        agent_status: crate::api::types::AgentStatus::Working,
        state_change_seq: 1,
        state_labels: Vec::new(),
        tokens: Vec::new(),
        focused: false,
    });

    let mut state = ClientShellState::new(config);
    state.set_snapshot(Box::new(snap.clone()));
    state.set_pane_surface(surface());
    state.compose(106, 24).expect("compose fore-rsi shell");

    assert!(state.hits.sidebar_new_terminal.is_empty());
    assert!(state.hits.new_workspace.is_empty());
    assert!(state.hits.new_tab.is_empty());

    let first_ctrl_c = state.handle_input_bytes(&[0x03]);
    assert!(first_ctrl_c.exit.is_none());
    assert!(first_ctrl_c.requests.is_empty());
    assert!(state.overlay.is_none());
    assert!(state.fore_rsi_stop_armed_until.is_some());
    let armed_frame = state
        .compose(106, 24)
        .expect("compose armed fore-rsi shell")
        .frame;
    let bottom_row: String = (0..armed_frame.width)
        .map(|x| {
            let idx = usize::from(armed_frame.height - 1) * usize::from(armed_frame.width)
                + usize::from(x);
            armed_frame.cells[idx].symbol.as_str()
        })
        .collect();
    assert!(bottom_row.contains("Ctrl+C"));

    // Plain Esc disarms the inline hint without forwarding Esc into the focused agent pane.
    let cancel = state.handle_input_bytes(b"\x1b");
    assert!(cancel.exit.is_none());
    assert!(cancel.requests.is_empty());
    assert!(state.fore_rsi_stop_armed_until.is_none());

    // Any normal typing disarms the inline hint and passes straight through to the focused pane,
    // and expiring the deadline also disarms without user input.
    let _ = state.handle_input_bytes(&[0x03]);
    assert!(state.fore_rsi_stop_armed_until.is_some());
    let typed = state.handle_input_bytes(b"a");
    assert!(typed.exit.is_none());
    assert!(state.fore_rsi_stop_armed_until.is_none());
    assert!(!typed.requests.is_empty());

    let _ = state.handle_input_bytes(&[0x03]);
    let expired_at = state.fore_rsi_stop_armed_until.expect("armed deadline");
    assert!(state.tick_fore_rsi_stop_arm(expired_at));
    assert!(state.fore_rsi_stop_armed_until.is_none());

    // Prefix bindings that create, split, or close individual windows are rejected,
    // while native detach (`Ctrl+B` then `q`) exits cleanly without stopping the session.
    for action in [
        crate::input::KeybindAction::NewWorkspace,
        crate::input::KeybindAction::NewTab,
        crate::input::KeybindAction::SplitVertical,
        crate::input::KeybindAction::SplitHorizontal,
        crate::input::KeybindAction::ClosePane,
        crate::input::KeybindAction::CloseTab,
        crate::input::KeybindAction::CloseWorkspace,
    ] {
        let mut rejected = ClientShellInput::default();
        state.record_binding(crate::input::KeybindMatch::Action(action), &mut rejected);
        assert!(
            rejected.actions.is_empty(),
            "{action:?} must not mutate topology"
        );
        assert!(
            state.overlay.is_none(),
            "{action:?} must not open creation/close overlays"
        );
    }

    let detach = state.handle_input_bytes(b"\x02q");
    assert_eq!(detach.exit, Some(crate::client::ClientExit::Closed));

    // Pressing Ctrl+C twice within the window stops the live session, even if the host
    // terminal reports Kitty modifier press/release events between the two chords.
    let _ = state.handle_input_bytes(&[0x03]);
    let _ = state.handle_raw_events(vec![
        RawInputEvent::Key(
            crate::input::TerminalKey::new(KeyCode::Char('c'), KeyModifiers::CONTROL)
                .with_kind(crossterm::event::KeyEventKind::Release),
        ),
        RawInputEvent::Key(crate::input::TerminalKey::new(
            KeyCode::Modifier(crossterm::event::ModifierKeyCode::LeftControl),
            KeyModifiers::CONTROL,
        )),
    ]);
    assert!(state.fore_rsi_stop_armed_until.is_some());
    let confirmed = state.handle_input_bytes(&[0x03]);
    assert_eq!(confirmed.exit, Some(crate::client::ClientExit::StopSession));

    // Standby, ready, retired, and failed states exit on a single Ctrl+C, whereas active
    // `queued` / `running` / `waiting` / `sleeping` / `pausing` states on a live agent require two presses.
    let make_progress_config = || {
        let mut progress_config = ClientShellConfig::from_config(&Config::default());
        progress_config.fore_rsi = true;
        progress_config.fore_rsi_confirm_stop = true;
        progress_config.fore_rsi_progress = true;
        progress_config
    };
    for immediate_state in ["paused", "quota_exhausted", "ready", "retired", "failed"] {
        let mut immediate_snap = snap.clone();
        immediate_snap.panes[1]
            .tokens
            .retain(|(k, _)| k != "forersi_state");
        immediate_snap.panes[1]
            .tokens
            .push(("forersi_state".into(), immediate_state.into()));
        let mut immediate_shell = ClientShellState::new(make_progress_config());
        immediate_shell.set_snapshot(Box::new(immediate_snap));
        immediate_shell.set_pane_surface(surface());
        let exit = immediate_shell.handle_input_bytes(&[0x03]);
        assert_eq!(
            exit.exit,
            Some(crate::client::ClientExit::StopSession),
            "{immediate_state} should exit on a single Ctrl+C"
        );
    }

    for active_state in ["queued", "running", "waiting", "sleeping", "pausing"] {
        let mut active_snap = snap.clone();
        active_snap.panes[1]
            .tokens
            .retain(|(k, _)| k != "forersi_state");
        active_snap.panes[1]
            .tokens
            .push(("forersi_state".into(), active_state.into()));
        let mut active_shell = ClientShellState::new(make_progress_config());
        active_shell.set_snapshot(Box::new(active_snap));
        active_shell.set_pane_surface(surface());
        let first_press = active_shell.handle_input_bytes(&[0x03]);
        assert!(
            first_press.exit.is_none(),
            "{active_state} should arm confirmation on first Ctrl+C"
        );
        assert!(active_shell.fore_rsi_stop_armed_until.is_some());
    }

    // Zero-PTY headless worker panes have no interactive `agents` entries, so active
    // `forersi_state = "running"` still arms confirmation until `forersi_workflow_status`
    // transitions to a terminal/stopped state (or all workflow agent panes close).
    let mut headless_running_snap = snap.clone();
    headless_running_snap.agents.clear();
    let mut headless_shell = ClientShellState::new(make_progress_config());
    headless_shell.set_snapshot(Box::new(headless_running_snap.clone()));
    headless_shell.set_pane_surface(surface());
    assert!(headless_shell.handle_input_bytes(&[0x03]).exit.is_none());
    assert!(headless_shell.fore_rsi_stop_armed_until.is_some());

    let mut stopped_wf_snap = headless_running_snap;
    stopped_wf_snap.panes[0]
        .tokens
        .push(("forersi_workflow_status".into(), "stopped".into()));
    state.set_snapshot(Box::new(stopped_wf_snap));
    let exited_agent_ctrl_c = state.handle_input_bytes(&[0x03]);
    assert_eq!(
        exited_agent_ctrl_c.exit,
        Some(crate::client::ClientExit::StopSession)
    );

    snap.panes.retain(|pane| pane.pane_id != "pane_agent");
    snap.agents.clear();
    state.set_snapshot(Box::new(snap));
    let finished_exit = state.handle_input_bytes(&[0x03]);
    assert_eq!(
        finished_exit.exit,
        Some(crate::client::ClientExit::StopSession)
    );
}

// Verify ForeRSI sidebar renders Work progress as a clickable shortcut without a horizontal
// rule, keeps detach + language toggle + menu non-overlapping on the footer down to minimum
// width, omits duplicate detach from the popup menu, and switches chrome between English and
// Chinese atomically via the shared ui-language file.
#[test]
fn fore_rsi_sidebar_footer_actions_and_bilingual_chrome() {
    struct TempDirCleanup(std::path::PathBuf);
    impl Drop for TempDirCleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    let temp_dir = std::env::temp_dir().join(format!(
        "fore-rsi-shell-ui-language-test-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&temp_dir);
    let _cleanup = TempDirCleanup(temp_dir.clone());
    let ui_lang_path = temp_dir.join("forersi").join("ui-language");

    let rendered_lines = |frame: &FrameData| -> Vec<String> {
        frame
            .cells
            .chunks(usize::from(frame.width))
            .map(|row| {
                let mut line = String::new();
                let mut skip = 0usize;
                for cell in row {
                    if skip > 0 {
                        skip -= 1;
                        continue;
                    }
                    skip = UnicodeWidthStr::width(cell.symbol.as_str()).saturating_sub(1);
                    line.push_str(&cell.symbol);
                }
                line
            })
            .collect()
    };
    // Row index of a sidebar member showing `name` followed by `state`, plus the terminal cell
    // where `state` starts, so assertions check the shared state column rather than spacing.
    let member_row = |rows: &[String], name: &str, state: &str| -> Option<(usize, usize)> {
        rows.iter().enumerate().find_map(|(index, row)| {
            let name_end = row.find(&format!("{name} "))? + name.len();
            let state_start = name_end + row[name_end..].find(state)?;
            row[name_end..state_start]
                .chars()
                .all(|ch| ch == ' ')
                .then(|| (index, UnicodeWidthStr::width(&row[..state_start])))
        })
    };

    crate::client::shell::tests::render::sidebar_fore_rsi::with_test_ui_language_path(
        &ui_lang_path,
        || {
            let mut config = ClientShellConfig::from_config(&Config::default());
            config.fore_rsi = true;
            let mut snap = snapshot();
            snap.focused_pane_id = Some("pane_coord".into());
            snap.panes[0].focused = false;
            snap.panes[0].tokens = vec![("forersi_view".into(), "progress".into())];

            let template_pane = snap.panes[0].clone();
            let make_member = |pane_id: &str,
                               group: &str,
                               order: &str,
                               member: &str,
                               state: &str,
                               focused: bool| {
                let mut pane = template_pane.clone();
                pane.pane_id = pane_id.into();
                pane.terminal_id = format!("term_{pane_id}");
                pane.focused = focused;
                pane.tokens = vec![
                    ("forersi_group".into(), group.into()),
                    ("forersi_group_order".into(), order.into()),
                    ("forersi_member".into(), member.into()),
                    ("forersi_state".into(), state.into()),
                ];
                pane
            };
            snap.panes.push(make_member(
                "pane_coord",
                "global",
                "0",
                "coordinator",
                "running",
                true,
            ));
            snap.panes.push(make_member(
                "pane_watchdog",
                "watchdogs",
                "1",
                "watchdog-1",
                "sleeping",
                false,
            ));
            snap.panes.push(make_member(
                "pane_experimenter_2",
                "experimenters",
                "5",
                "experimenter-2",
                "waiting",
                false,
            ));
            snap.panes.push(make_member(
                "pane_experimenter_1",
                "experimenters",
                "5",
                "experimenter-1",
                "sleeping",
                false,
            ));
            snap.panes.push(make_member(
                "pane_exp",
                "explorers",
                "3",
                "explorer-1",
                "ready",
                false,
            ));
            snap.panes.push(make_member(
                "pane_sup",
                "supervisors",
                "6",
                "supervisor-1",
                "running",
                false,
            ));
            snap.panes.push(make_member(
                "pane_des",
                "designers",
                "7",
                "designer-1",
                "waiting",
                false,
            ));

            let mut state = ClientShellState::new(config);
            state.set_snapshot(Box::new(snap.clone()));
            state.set_pane_surface(surface());

            // Check minimum sidebar width (18) with integration attention badge: footer controls must
            // never overlap each other or the collapse toggle.
            state.sidebar_width = 18;
            state.sidebar_width_manual = true;
            let mut attention_snap = snap.clone();
            attention_snap.integration_updates_available = true;
            state.set_snapshot(Box::new(attention_snap));
            let mut narrow_surface = surface();
            narrow_surface.projection_revision = snap.revision;
            state.set_pane_surface(narrow_surface);
            state.compose(106, 24).expect("compose narrow fore-rsi");
            assert!(!state.hits.language_toggle.is_empty());
            assert!(!state.hits.sidebar_detach.is_empty());
            assert!(!state.hits.global_launcher.is_empty());
            assert!(state.hits.language_toggle.right() < state.hits.sidebar_detach.x);
            assert!(state.hits.sidebar_detach.right() < state.hits.global_launcher.x);
            assert!(state.hits.global_launcher.right() <= state.hits.sidebar_toggle.x);

            // Restore default width (26) and normal snapshot.
            state.sidebar_width = 26;
            state.sidebar_width_manual = false;
            snap.revision = 2;
            let mut default_surface = surface();
            default_surface.projection_revision = 2;
            state.set_snapshot(Box::new(snap.clone()));
            state.set_pane_surface(default_surface);
            let en_frame = state
                .compose(106, 24)
                .expect("compose english fore-rsi")
                .frame;
            let en_rows = rendered_lines(&en_frame);
            let sidebar_content_w = usize::from(state.hits.sidebar_divider.x);
            let row1_sidebar: String = en_rows[1].chars().take(sidebar_content_w).collect();
            let row3_sidebar: String = en_rows[3].chars().take(sidebar_content_w).collect();
            let row4_sidebar: String = en_rows[4].chars().take(sidebar_content_w).collect();
            assert!(row1_sidebar.contains("ForeRSI"), "{row1_sidebar:?}");
            assert!(row3_sidebar.contains("◈ Work progress"), "{row3_sidebar:?}");
            assert!(!row4_sidebar.contains('─'), "{row4_sidebar:?}");
            assert!(row4_sidebar.trim().is_empty(), "{row4_sidebar:?}");

            // When Kitty graphics is active with known pixel cell size, the sidebar brand slot
            // emits the embedded PNG logo and leaves clean space cells underneath.
            state.set_kitty_graphics_enabled(true);
            state.set_graphics_cell_size(16, 34);
            let kitty_composed = state
                .compose(106, 24)
                .expect("compose kitty fore-rsi brand logo");
            let kitty_rows = rendered_lines(&kitty_composed.frame);
            let kitty_row1_sidebar: String =
                kitty_rows[1].chars().take(sidebar_content_w).collect();
            assert!(
                kitty_row1_sidebar.trim().is_empty(),
                "{kitty_row1_sidebar:?}"
            );
            let kitty_bytes = kitty_composed.graphics.into_inline_bytes();
            let kitty_str = String::from_utf8_lossy(&kitty_bytes);
            assert!(kitty_str.contains("f=100,s=1640,v=414"), "{kitty_str:?}");
            assert!(kitty_str.contains("x=16,y=16"), "{kitty_str:?}");
            let prev_sidebar_bg = state.config.palette.sidebar_bg;
            state.config.palette.sidebar_bg = ratatui::style::Color::Rgb(246, 248, 252);
            let light_composed = state
                .compose(106, 24)
                .expect("compose light kitty fore-rsi brand logo");
            let light_bytes = light_composed.graphics.into_inline_bytes();
            let light_str = String::from_utf8_lossy(&light_bytes);
            assert!(light_str.contains("f=100,s=1640,v=414"), "{light_str:?}");
            assert!(light_str.contains("a=d,d=I,"), "{light_str:?}");
            assert_ne!(light_bytes, kitty_bytes);
            state.config.palette.sidebar_bg = prev_sidebar_bg;
            // Surface invalidation on resize (`pane_surface = None`) must keep Kitty brand placement
            // without double-drawing cell half-blocks underneath, and endpoint errors must delete it.
            let saved_surface = state.pane_surface.take();
            let unavail_composed = state
                .compose(106, 24)
                .expect("compose unavailable with kitty brand logo");
            let unavail_rows = rendered_lines(&unavail_composed.frame);
            let unavail_row1_sidebar: String =
                unavail_rows[1].chars().take(sidebar_content_w).collect();
            assert!(
                unavail_row1_sidebar.trim().is_empty(),
                "{unavail_row1_sidebar:?}"
            );
            state.endpoint_error = Some("connection lost".to_owned());
            let err_composed = state
                .compose(106, 24)
                .expect("compose endpoint error clears kitty brand placement");
            let err_graphics =
                String::from_utf8_lossy(&err_composed.graphics.into_inline_bytes()).into_owned();
            assert!(err_graphics.contains("a=d,d=i,"), "{err_graphics:?}");
            state.endpoint_error = None;
            state.pane_surface = saved_surface;
            state.set_kitty_graphics_enabled(false);
            state.set_graphics_cell_size(1, 1);
            let _ = state.compose(106, 24).expect("restore cell fallback");
            assert!(state.hits.language_toggle.right() < state.hits.sidebar_detach.x);
            assert!(state.hits.sidebar_detach.right() < state.hits.global_launcher.x);
            let en_text = en_rows.join("\n");
            assert!(en_text.contains("global"));
            let (_, coordinator_state_x) =
                member_row(&en_rows, "coordinator", "running").expect("coordinator row");
            let (designer_row, designer_state_x) =
                member_row(&en_rows, "designer-1", "waiting").expect("designer-1 row");
            assert_eq!(coordinator_state_x, designer_state_x, "{en_text}");
            assert!(en_rows[designer_row].contains("○ designer-1"), "{en_text}");
            // A name too long for the space left of the state column is ellipsized preserving its seat suffix; the column holds.
            let (_, experimenter_state_x) = member_row(&en_rows, "experimen…-2", "waiting")
                .expect("truncated experimenter-2 row");
            assert_eq!(experimenter_state_x, designer_state_x, "{en_text}");
            let en_buf = en_frame.to_ratatui_buffer().expect("english buffer");
            let designer_row = designer_row as u16;
            assert_eq!(en_buf[(2, designer_row)].fg, state.config.palette.teal);
            assert!(en_text.contains("EN/中"), "{en_text}");
            assert!(en_text.contains("detach"), "{en_text}");
            assert!(en_text.contains("menu"), "{en_text}");
            assert!(!en_text.contains("[EN/"), "{en_text}");
            assert!(!en_text.contains("[detach]"), "{en_text}");
            assert!(!en_text.contains("[menu]"), "{en_text}");

            // Open global menu: ForeRSI omits duplicate "detach" from popup menu.
            let launcher = state.hits.global_launcher;
            let _ = state.handle_raw_events(vec![RawInputEvent::Mouse(MouseEvent {
                kind: MouseEventKind::Down(MouseButton::Left),
                column: launcher.x,
                row: launcher.y,
                modifiers: KeyModifiers::empty(),
            })]);
            let en_menu = state.compose(106, 24).expect("compose english menu").frame;
            assert_eq!(state.hits.global_menu_rows.len(), 3);
            let en_menu_text = rendered_lines(&en_menu).join("\n");
            assert!(en_menu_text.contains("settings"));
            assert!(en_menu_text.contains("keybinds"));
            assert!(en_menu_text.contains("reload config"));

            // Click the persistent language toggle in the footer while the menu is open:
            // persists "zh\n" with owner-only permissions and translates both sidebar and menu.
            let toggle = state.hits.language_toggle;
            let toggled = state.handle_raw_events(vec![RawInputEvent::Mouse(MouseEvent {
                kind: MouseEventKind::Down(MouseButton::Left),
                column: toggle.x,
                row: toggle.y,
                modifiers: KeyModifiers::empty(),
            })]);
            assert!(toggled.repaint);
            assert_eq!(
                std::fs::read_to_string(&ui_lang_path).expect("saved zh preference"),
                "zh\n"
            );
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt as _;
                let file_mode = std::fs::metadata(&ui_lang_path)
                    .expect("ui-language metadata")
                    .permissions()
                    .mode()
                    & 0o777;
                assert_eq!(file_mode, 0o600);
            }

            let zh_frame = state.compose(106, 30).expect("compose chinese menu").frame;
            let zh_rows = rendered_lines(&zh_frame);
            let zh_text = zh_rows.join("\n");
            let zh_buf = zh_frame.to_ratatui_buffer().expect("chinese buffer");
            // All 12 Chinese states use uniform 3-character (6-cell) words in one aligned column.
            let (watchdog_row, watchdog_state_x) =
                member_row(&zh_rows, "watchdog-1", "休眠中").expect("watchdog-1 row");
            let watchdog_row = watchdog_row as u16;
            assert_eq!(zh_buf[(2, watchdog_row)].fg, state.config.palette.mauve);
            assert_eq!(zh_buf[(5, watchdog_row)].fg, state.config.palette.mauve);
            assert!(zh_text.contains("◈ 工作进展"), "{zh_text}");
            assert!(zh_text.contains("全局"), "{zh_text}");
            assert!(zh_text.contains("巡检池"), "{zh_text}");
            assert!(zh_text.contains("监督池"), "{zh_text}");
            assert!(zh_text.contains("设计池"), "{zh_text}");
            assert!(zh_text.contains("实验池"), "{zh_text}");
            assert!(zh_text.contains("探索池"), "{zh_text}");
            let zh_members = [
                ("coordinator", "运行中"),
                ("supervisor-1", "运行中"),
                ("designer-1", "等待中"),
                ("experimenter-1", "休眠中"),
                ("experimenter-2", "等待中"),
                ("explorer-1", "已就绪"),
            ];
            let mut zh_member_rows = Vec::new();
            for (name, full_state) in zh_members {
                let (row, state_x) = member_row(&zh_rows, name, full_state)
                    .unwrap_or_else(|| panic!("{name} row:\n{zh_text}"));
                assert_eq!(state_x, watchdog_state_x, "{name}:\n{zh_text}");
                zh_member_rows.push(row);
            }
            assert!(zh_member_rows[3] < zh_member_rows[4], "{zh_text}");
            assert!(
                zh_rows[zh_member_rows[2]].contains("○ designer-1"),
                "{zh_text}"
            );
            assert!(zh_text.contains("EN/中"), "{zh_text}");
            assert!(zh_text.contains("后台运行"), "{zh_text}");
            assert!(zh_text.contains("菜单"), "{zh_text}");
            assert!(!zh_text.contains("[EN/"), "{zh_text}");
            assert!(!zh_text.contains("[菜单]"), "{zh_text}");
            assert!(zh_text.contains("设置"), "{zh_text}");
            assert!(zh_text.contains("快捷键"), "{zh_text}");
            assert!(zh_text.contains("重载配置"), "{zh_text}");
            assert!(state.hits.sidebar_resume.is_empty());

            state.sidebar_width = 29;
            state.sidebar_width_manual = true;
            let zh_wide_frame = state
                .compose(106, 30)
                .expect("compose wide chinese footer")
                .frame;
            let zh_wide_rows = rendered_lines(&zh_wide_frame);
            let zh_wide_text = zh_wide_rows.join("\n");
            assert!(zh_wide_text.contains("EN/中文"), "{zh_wide_text}");
            assert!(zh_wide_text.contains("后台运行"), "{zh_wide_text}");
            assert!(zh_wide_text.contains("菜单"), "{zh_wide_text}");
            // Once every name fits beside them, the full words return in the same aligned column.
            let (_, wide_experimenter_x) = member_row(&zh_wide_rows, "experimenter-2", "等待中")
                .expect("wide experimenter-2 row");
            let (_, wide_coordinator_x) =
                member_row(&zh_wide_rows, "coordinator", "运行中").expect("wide coordinator row");
            assert_eq!(wide_experimenter_x, wide_coordinator_x, "{zh_wide_text}");
            state.sidebar_width = 26;
            state.sidebar_width_manual = false;

            // Expired login projects `"auth_required"` (`需登录`) onto Coordinator in sidebar.
            let mut auth_snap = snap.clone();
            auth_snap.panes[1]
                .tokens
                .retain(|(k, _)| k != "forersi_state");
            auth_snap.panes[1]
                .tokens
                .push(("forersi_state".into(), "auth_required".into()));
            let mut auth_surface = surface();
            auth_surface.projection_revision = auth_snap.revision;
            state.set_snapshot(Box::new(auth_snap));
            state.set_pane_surface(auth_surface);
            let auth_frame = state
                .compose(106, 30)
                .expect("compose auth-required sidebar")
                .frame;
            let auth_rows = rendered_lines(&auth_frame);
            let auth_text = auth_rows.join("\n");
            assert!(
                member_row(&auth_rows, "coordinator", "需登录").is_some(),
                "{auth_text}"
            );

            // When `forersi_session_dir` is present (`⚙ 账号与预算` visible), `auth_required` marks
            // both the affected seat and `! 账号与预算 (需登录)`.
            state.overlay = None;
            let mut budget_auth_snap = snap.clone();
            budget_auth_snap.panes[0].tokens.push((
                "forersi_session_dir".into(),
                temp_dir
                    .join("auth-budget-session")
                    .to_string_lossy()
                    .into_owned(),
            ));
            budget_auth_snap.panes[1]
                .tokens
                .retain(|(k, _)| k != "forersi_state");
            budget_auth_snap.panes[1]
                .tokens
                .push(("forersi_state".into(), "auth_required".into()));
            let mut budget_auth_surface = surface();
            budget_auth_surface.projection_revision = budget_auth_snap.revision;
            state.set_snapshot(Box::new(budget_auth_snap));
            state.set_pane_surface(budget_auth_surface);
            let budget_auth_frame = state
                .compose(106, 30)
                .expect("compose budget-bar auth-required sidebar")
                .frame;
            let budget_auth_rows = rendered_lines(&budget_auth_frame);
            let budget_auth_text = budget_auth_rows.join("\n");
            assert!(
                budget_auth_text.contains("! 账号与预算 (需登录)")
                    && member_row(&budget_auth_rows, "coordinator", "需登录").is_some(),
                "{budget_auth_text}"
            );

            // Advertising a resumable session pins workflow status + `▶ 恢复运行` above the footer.
            let resume_session_dir = temp_dir.join("resumable-session");
            snap.panes[0].tokens.push((
                "forersi_session_dir".into(),
                resume_session_dir.to_string_lossy().into_owned(),
            ));
            snap.panes[0]
                .tokens
                .push(("forersi_workflow_status".into(), "paused".into()));
            snap.panes[0]
                .tokens
                .push(("forersi_can_resume".into(), "1".into()));

            // Focusing Work progress switches the leading shortcut badge from ◈ to ◉.
            snap.revision = 3;
            snap.focused_pane_id = Some("pane_1".into());
            snap.panes[0].focused = true;
            snap.panes[1].focused = false;
            let mut focused_progress_surface = surface();
            focused_progress_surface.projection_revision = 3;
            state.overlay = None;
            state.set_snapshot(Box::new(snap));
            state.set_pane_surface(focused_progress_surface);
            let focused_zh_frame = state
                .compose(106, 24)
                .expect("compose focused progress")
                .frame;
            let focused_zh_rows = rendered_lines(&focused_zh_frame);
            let focused_zh_text = focused_zh_rows.join("\n");
            assert!(focused_zh_text.contains("◉ 工作进展"), "{focused_zh_text}");
            assert!(
                focused_zh_rows
                    .iter()
                    .any(|row| row.contains("‖ 当前状态") && row.contains("已暂停")),
                "{focused_zh_text}"
            );
            // At 24 rows a 1-column scrollbar trims content_width to 24, so the 6-cell Chinese
            // state column (`已暂停`) stays intact while `experimenter-2` ellipsizes preserving `-2`.
            assert!(
                member_row(&focused_zh_rows, "experiment…-2", "已暂停")
                    .or_else(|| member_row(&focused_zh_rows, "experimenter-2", "已暂停"))
                    .is_some(),
                "{focused_zh_text}"
            );
            assert!(
                focused_zh_text.contains("▶ 恢复运行") && !focused_zh_text.contains("[▶ 恢复运行]"),
                "{focused_zh_text}"
            );
            assert!(
                focused_zh_text.contains("⚙ 账号与预算")
                    && focused_zh_text.contains("›")
                    && !focused_zh_text.contains("[⚙ 账号与预算]"),
                "{focused_zh_text}"
            );
            // Normal budget row stays transparent (no heavy gray brick) while remaining full-width clickable.
            let focused_zh_buf = focused_zh_frame
                .to_ratatui_buffer()
                .expect("focused zh buffer");
            let budget_cell =
                &focused_zh_buf[(state.hits.sidebar_budget.x + 2, state.hits.sidebar_budget.y)];
            assert_eq!(budget_cell.bg, state.config.palette.sidebar_bg);
            // Subtle hairline divider separates the scrollable member list from the bottom dock,
            // and a 1-row blank breathing gap separates controls from the footer.
            assert!(
                focused_zh_rows
                    .get(usize::from(state.hits.sidebar_budget.y.saturating_sub(2)))
                    .is_some_and(|row| row.contains("───────")),
                "{focused_zh_text}"
            );
            assert!(!state.hits.sidebar_budget.is_empty());
            assert!(!state.hits.sidebar_resume.is_empty());
            assert_eq!(
                state.hits.sidebar_resume.y + 2,
                state.hits.language_toggle.y,
                "expected 1 blank breathing row between control pill and footer:\n{focused_zh_text}"
            );

            let budget_hit = state.hits.sidebar_budget;
            let _ = state.handle_raw_events(vec![RawInputEvent::Mouse(MouseEvent {
                kind: MouseEventKind::Down(MouseButton::Left),
                column: budget_hit.x + 1,
                row: budget_hit.y,
                modifiers: KeyModifiers::empty(),
            })]);
            assert_eq!(
                std::fs::read_to_string(resume_session_dir.join("runtime").join(".view-request"))
                    .expect("written open_budget view request"),
                "open_budget\n"
            );

            let resume_hit = state.hits.sidebar_resume;
            let _ = state.handle_raw_events(vec![RawInputEvent::Mouse(MouseEvent {
                kind: MouseEventKind::Down(MouseButton::Left),
                column: resume_hit.x + 1,
                row: resume_hit.y,
                modifiers: KeyModifiers::empty(),
            })]);
            assert_eq!(
                std::fs::read_to_string(resume_session_dir.join("runtime").join(".resume-request"))
                    .expect("written resume request"),
                "resume\n"
            );
            let resuming_frame = state
                .compose(106, 24)
                .expect("compose optimistic resuming")
                .frame;
            let resuming_text = rendered_lines(&resuming_frame).join("\n");
            assert!(resuming_text.contains("↻ 恢复中…"), "{resuming_text}");

            // Advertising a running session pins `• 当前状态  运行中` + `‖ 暂停` + `■ 终止` (with 2-click confirmation).
            let mut running_snap = state.snapshot.as_deref().expect("snapshot").clone();
            running_snap.revision = 4;
            running_snap.panes[0]
                .tokens
                .retain(|(k, _)| !k.starts_with("forersi_can_") && k != "forersi_workflow_status");
            running_snap.panes[0]
                .tokens
                .push(("forersi_workflow_status".into(), "running".into()));
            running_snap.panes[0]
                .tokens
                .push(("forersi_can_pause".into(), "1".into()));
            running_snap.panes[0]
                .tokens
                .push(("forersi_can_finish".into(), "1".into()));
            let mut running_surface = surface();
            running_surface.projection_revision = 4;
            state.set_snapshot(Box::new(running_snap));
            state.set_pane_surface(running_surface);
            let running_frame = state
                .compose(106, 24)
                .expect("compose running controls")
                .frame;
            let running_text = rendered_lines(&running_frame).join("\n");
            assert!(
                running_text
                    .lines()
                    .any(|row| row.contains("• 当前状态") && row.contains("运行中")),
                "{running_text}"
            );
            assert!(
                running_text.contains("‖ 暂停") && !running_text.contains("[|| 暂停]"),
                "{running_text}"
            );
            assert!(
                running_text.contains("■ 终止") && !running_text.contains("[■ 终止]"),
                "{running_text}"
            );
            let prev_palette = state.config.palette.clone();
            state.config.palette = Palette::catppuccin_latte();
            state.host_appearance = Some(crate::host_term::theme::HostAppearance::Light);
            let light_running_frame = state
                .compose(106, 24)
                .expect("compose light running controls")
                .frame;
            assert_eq!(
                std::fs::read_to_string(resume_session_dir.join("runtime").join(".client-light"))
                    .expect("written .client-light signal"),
                "1\n"
            );
            let light_buf = light_running_frame
                .to_ratatui_buffer()
                .expect("light buffer");
            let pause_cell =
                &light_buf[(state.hits.sidebar_pause.x + 2, state.hits.sidebar_pause.y)];
            assert_eq!(pause_cell.fg, ratatui::style::Color::Rgb(31, 41, 55));
            assert_eq!(pause_cell.bg, ratatui::style::Color::Rgb(230, 235, 242));
            let pause_icon_cell =
                &light_buf[(state.hits.sidebar_pause.x + 3, state.hits.sidebar_pause.y)];
            assert_eq!(pause_icon_cell.symbol(), "‖");
            assert_eq!(pause_icon_cell.fg, ratatui::style::Color::Rgb(180, 105, 14));
            assert_eq!(
                pause_icon_cell.bg,
                ratatui::style::Color::Rgb(230, 235, 242)
            );
            let finish_row = state.hits.sidebar_finish.y;
            let finish_icon_cell = (state.hits.sidebar_finish.x..state.hits.sidebar_finish.right())
                .map(|x| &light_buf[(x, finish_row)])
                .find(|cell| cell.symbol() == "■")
                .expect("light terminate icon cell");
            assert_eq!(finish_icon_cell.fg, ratatui::style::Color::Rgb(190, 46, 74));
            assert_eq!(
                finish_icon_cell.bg,
                ratatui::style::Color::Rgb(230, 235, 242)
            );

            // Under `Palette::terminal()` + `HostAppearance::Light`, neutral elevated pills still
            // render cleanly while the footer keeps `Color::Reset`.
            state.config.palette = Palette::terminal();
            let ansi_light_frame = state
                .compose(106, 24)
                .expect("compose ansi light running controls")
                .frame;
            let ansi_light_buf = ansi_light_frame
                .to_ratatui_buffer()
                .expect("ansi light buffer");
            let ansi_pause_cell =
                &ansi_light_buf[(state.hits.sidebar_pause.x + 2, state.hits.sidebar_pause.y)];
            assert_eq!(ansi_pause_cell.fg, ratatui::style::Color::Rgb(31, 41, 55));
            assert_eq!(
                ansi_pause_cell.bg,
                ratatui::style::Color::Rgb(230, 235, 242)
            );
            let ansi_footer_cell =
                &ansi_light_buf[(state.hits.global_launcher.x, state.hits.global_launcher.y)];
            assert_eq!(ansi_footer_cell.bg, ratatui::style::Color::Reset);

            state.config.palette = prev_palette;
            state.host_appearance = None;
            let _ = state
                .compose(106, 24)
                .expect("restore dark running controls");
            assert_eq!(
                std::fs::read_to_string(resume_session_dir.join("runtime").join(".client-light"))
                    .expect("written dark .client-light signal"),
                "0\n"
            );
            // Across narrow sidebar widths (`18..=25`), both left and right control pills remain
            // crisp without ASCII brackets and `sidebar_finish` stays reachable before and after confirmation click.
            let prev_sidebar_w = state.config.sidebar_width;
            for narrow_w in [18_u16, 20, 22, 25] {
                state.config.sidebar_width = narrow_w;
                let narrow_frame = state
                    .compose(106, 24)
                    .expect("compose narrow running controls")
                    .frame;
                assert!(
                    !state.hits.sidebar_finish.is_empty(),
                    "missing finish hit at sidebar_width={narrow_w}"
                );
                let narrow_text = rendered_lines(&narrow_frame).join("\n");
                assert!(
                    narrow_text.contains("■ 终止") && !narrow_text.contains("[■ 终止]"),
                    "expected soft-pill terminate without brackets at width={narrow_w}:\n{narrow_text}"
                );
            }
            state.config.sidebar_width = prev_sidebar_w;
            let _ = state
                .compose(106, 24)
                .expect("restore standard width running controls");
            let finish_hit = state.hits.sidebar_finish;
            let _ = state.handle_raw_events(vec![RawInputEvent::Mouse(MouseEvent {
                kind: MouseEventKind::Down(MouseButton::Left),
                column: finish_hit.x + 1,
                row: finish_hit.y,
                modifiers: KeyModifiers::empty(),
            })]);
            let confirm_frame = state
                .compose(106, 24)
                .expect("compose confirm finish")
                .frame;
            let confirm_text = rendered_lines(&confirm_frame).join("\n");
            assert!(confirm_text.contains("‖ 暂停"), "{confirm_text}");
            assert!(
                confirm_text.contains("■ 确认终止") && !confirm_text.contains("[■ 确认终止]"),
                "{confirm_text}"
            );
            let confirm_buf = confirm_frame.to_ratatui_buffer().expect("confirm buffer");
            let confirm_cell =
                &confirm_buf[(state.hits.sidebar_finish.x + 1, state.hits.sidebar_finish.y)];
            assert_eq!(confirm_cell.bg, ratatui::style::Color::Rgb(58, 26, 36));
            assert_eq!(confirm_cell.fg, ratatui::style::Color::Rgb(255, 192, 202));
            // At standard desktop heights (>= 28 rows), controls stay crisp 1-row soft-tinted pills
            // with balanced vertical breathing room and unified horizontal dock alignment.
            let tall_confirm_frame = state
                .compose(106, 32)
                .expect("compose tall confirm finish")
                .frame;
            let tall_confirm_text = rendered_lines(&tall_confirm_frame).join("\n");
            assert!(
                tall_confirm_text.contains("‖ 暂停")
                    && tall_confirm_text.contains("■ 确认终止")
                    && !tall_confirm_text.contains("╭")
                    && !tall_confirm_text.contains("╰"),
                "{tall_confirm_text}"
            );
            assert_eq!(state.hits.sidebar_pause.height, 1);
            assert_eq!(state.hits.sidebar_finish.height, 1);
            let _ = state
                .compose(106, 24)
                .expect("restore 24-row confirm finish");
            let confirm_hit = state.hits.sidebar_finish;
            let _ = state.handle_raw_events(vec![RawInputEvent::Mouse(MouseEvent {
                kind: MouseEventKind::Down(MouseButton::Left),
                column: confirm_hit.x + 1,
                row: confirm_hit.y,
                modifiers: KeyModifiers::empty(),
            })]);
            assert_eq!(
                std::fs::read_to_string(resume_session_dir.join("runtime").join(".stop-request"))
                    .expect("written stop request"),
                "finish\n"
            );

            // Nested RSI inner sessions (`子会话`): live inner sessions expand with their own
            // `工作进展` and dormant members; historical ones start collapsed; clicking switches views.
            let mut rsi_snap = state.snapshot.as_deref().expect("snapshot").clone();
            rsi_snap.revision = 5;
            rsi_snap.panes[0].focused = true;
            rsi_snap.panes[0].tokens.push((
                "forersi_root_session_dir".into(),
                resume_session_dir.to_string_lossy().into_owned(),
            ));
            rsi_snap.panes[0].tokens.push((
                "forersi_inner_catalog".into(),
                "inner-live|#1|1;inner-old|#0|0".into(),
            ));
            let mut inner_member = make_member(
                "pane_inner_exp",
                "explorers",
                "3",
                "explorer-9",
                "waiting",
                false,
            );
            inner_member
                .tokens
                .push(("forersi_inner_session".into(), "inner-live".into()));
            inner_member
                .tokens
                .push(("forersi_wait_target".into(), "eval:#12".into()));
            let mut old_retired_6 = make_member(
                "pane_old_exp_6",
                "explorers",
                "3",
                "explorer-6",
                "retired",
                false,
            );
            old_retired_6
                .tokens
                .push(("forersi_inner_session".into(), "inner-old".into()));
            let mut old_member = make_member(
                "pane_old_exp",
                "explorers",
                "3",
                "explorer-7",
                "retired",
                false,
            );
            old_member
                .tokens
                .push(("forersi_inner_session".into(), "inner-old".into()));
            old_member
                .tokens
                .push(("forersi_tool_calls".into(), "12".into()));
            let mut old_member_8 = make_member(
                "pane_old_exp_8",
                "explorers",
                "3",
                "explorer-8",
                "quota_exhausted",
                false,
            );
            old_member_8
                .tokens
                .push(("forersi_inner_session".into(), "inner-old".into()));
            let mut old_member_7_2 = make_member(
                "pane_old_exp_7_2",
                "explorers",
                "3",
                "explorer-7-2",
                "sleeping",
                false,
            );
            old_member_7_2
                .tokens
                .push(("forersi_inner_session".into(), "inner-old".into()));
            old_member_7_2
                .tokens
                .push(("forersi_tool_calls".into(), "5".into()));
            let mut top_wd_1 = make_member(
                "pane_wd_1",
                "watchdogs",
                "1",
                "watchdog-1",
                "retired",
                false,
            );
            top_wd_1
                .tokens
                .push(("forersi_tool_calls".into(), "9".into()));
            let mut top_wd_2 = make_member(
                "pane_wd_2",
                "watchdogs",
                "1",
                "watchdog-1-2",
                "retired",
                false,
            );
            top_wd_2
                .tokens
                .push(("forersi_tool_calls".into(), "6".into()));
            let mut top_wd_3 = make_member(
                "pane_wd_3",
                "watchdogs",
                "1",
                "watchdog-1-3",
                "sleeping",
                false,
            );
            top_wd_3
                .tokens
                .push(("forersi_tool_calls".into(), "7".into()));
            for pane in &mut rsi_snap.panes {
                if pane
                    .tokens
                    .iter()
                    .any(|(k, v)| k == "forersi_member" && v == "experimenter-1")
                {
                    pane.tokens.push(("forersi_tool_calls".into(), "40".into()));
                }
                if pane
                    .tokens
                    .iter()
                    .any(|(k, v)| k == "forersi_member" && v == "experimenter-2")
                {
                    pane.tokens.push(("forersi_tool_calls".into(), "0".into()));
                }
            }
            rsi_snap.panes.push(top_wd_1);
            rsi_snap.panes.push(top_wd_2);
            rsi_snap.panes.push(top_wd_3);
            rsi_snap.panes.push(inner_member);
            rsi_snap.panes.push(old_retired_6);
            rsi_snap.panes.push(old_member);
            rsi_snap.panes.push(old_member_8);
            rsi_snap.panes.push(old_member_7_2);
            let mut rsi_surface = surface();
            rsi_surface.projection_revision = 5;
            state.set_snapshot(Box::new(rsi_snap));
            state.set_pane_surface(rsi_surface);
            let rsi_frame = state.compose(106, 40).expect("compose nested rsi").frame;
            let rsi_rows = rendered_lines(&rsi_frame);
            let rsi_text = rsi_rows.join("\n");
            assert!(rsi_text.contains("子会话"), "{rsi_text}");
            assert!(
                member_row(&rsi_rows, "watchdog-1", "休眠中").is_some(),
                "expected top-level watchdog-1..3 folded into clean row without bare step count:\n{rsi_text}"
            );
            assert!(
                !rsi_text.contains("watchdog-1 22")
                    && !rsi_text.contains("watchdog-1-2")
                    && !rsi_text.contains("watchdog-1-3"),
                "{rsi_text}"
            );
            assert!(
                member_row(&rsi_rows, "experimenter-1", "休眠中").is_some(),
                "expected full untruncated experimenter-1 without bare step count:\n{rsi_text}"
            );
            assert!(
                member_row(&rsi_rows, "experimenter-2", "等待中").is_some(),
                "expected full untruncated experimenter-2 without bare 0:\n{rsi_text}"
            );
            assert!(
                !rsi_text.contains("experimenter-1 40")
                    && !rsi_text.contains("experimenter-2 0")
                    && !rsi_text.contains("experiment…-1"),
                "{rsi_text}"
            );
            assert!(rsi_text.contains("▾ ● inner-live"), "{rsi_text}");
            assert!(rsi_text.contains("#1"), "{rsi_text}");
            assert!(
                member_row(&rsi_rows, "explorer-9", "等 #12 评测")
                    .or_else(|| member_row(&rsi_rows, "explorer-9", "等#12评测"))
                    .or_else(|| member_row(&rsi_rows, "explorer-9", "等#12测"))
                    .is_some(),
                "{rsi_text}"
            );
            assert!(rsi_text.contains("▸ ○ inner-old"), "{rsi_text}");
            assert!(!rsi_text.contains("explorer-7"), "{rsi_text}");

            // Clicking `inner-live` writes `inner:inner-live` to `.view-request` and highlights nested `◉ 工作进展`.
            let inner_switch = state
                .hits
                .fore_rsi_view_switches
                .iter()
                .find(|h| h.inner_session.as_deref() == Some("inner-live"))
                .expect("inner-live view switch")
                .rect;
            let _ = state.handle_raw_events(vec![RawInputEvent::Mouse(MouseEvent {
                kind: MouseEventKind::Down(MouseButton::Left),
                column: inner_switch.x + 1,
                row: inner_switch.y,
                modifiers: KeyModifiers::empty(),
            })]);
            assert_eq!(
                std::fs::read_to_string(resume_session_dir.join("runtime").join(".view-request"))
                    .expect("written inner view request"),
                "inner:inner-live\n"
            );
            let inner_active_frame = state.compose(106, 40).expect("compose inner active").frame;
            let inner_active_text = rendered_lines(&inner_active_frame).join("\n");
            assert!(
                inner_active_text.contains(" ◈ 工作进展"),
                "{inner_active_text}"
            );
            assert!(
                inner_active_text.contains(" │ ◉ 工作进展"),
                "{inner_active_text}"
            );

            // Clicking `▸` on `inner-old` expands its dormant members (`explorer-7`).
            let old_toggle = state
                .hits
                .fore_rsi_inner_toggles
                .iter()
                .find(|h| h.inner_session == "inner-old")
                .expect("inner-old toggle")
                .rect;
            let _ = state.handle_raw_events(vec![RawInputEvent::Mouse(MouseEvent {
                kind: MouseEventKind::Down(MouseButton::Left),
                column: old_toggle.x + 1,
                row: old_toggle.y,
                modifiers: KeyModifiers::empty(),
            })]);
            let expanded_old_frame = state
                .compose(106, 48)
                .expect("compose expanded old inner")
                .frame;
            let expanded_old_rows = rendered_lines(&expanded_old_frame);
            let expanded_old_text = expanded_old_rows.join("\n");
            let (pos_6, x_6) = member_row(&expanded_old_rows, "explorer-6", "已退役")
                .expect("explorer-6 rotated row");
            let (pos_7, x_7) = member_row(&expanded_old_rows, "explorer-7", "已暂停")
                .unwrap_or_else(|| {
                    panic!(
                        "expected folded explorer-7 clean row without bare step count:\n{expanded_old_text}"
                    )
                });
            assert!(
                !expanded_old_text.contains("explorer-7 17")
                    && !expanded_old_text.contains("explorer-7-2"),
                "expected explorer-7-2 folded into canonical explorer-7 without bare step count:\n{expanded_old_text}"
            );
            let (pos_8, x_8) = member_row(&expanded_old_rows, "explorer-8", "待配额")
                .expect("explorer-8 quota_exhausted row");
            assert!(
            pos_6 < pos_7 && pos_7 < pos_8,
            "expected explorer-7 directly below explorer-6 and above explorer-8:\n{expanded_old_text}"
        );
            assert!(x_6 == x_7 && x_7 == x_8, "{expanded_old_text}");

            // Clicking the top outer `◈ 工作进展` writes `root\n` and restores top `◉ 工作进展`.
            let root_switch = state
                .hits
                .fore_rsi_view_switches
                .iter()
                .find(|h| h.inner_session.is_none() && h.rect.height == 1)
                .expect("root view switch")
                .rect;
            let _ = state.handle_raw_events(vec![RawInputEvent::Mouse(MouseEvent {
                kind: MouseEventKind::Down(MouseButton::Left),
                column: root_switch.x + 1,
                row: root_switch.y,
                modifiers: KeyModifiers::empty(),
            })]);
            assert_eq!(
                std::fs::read_to_string(resume_session_dir.join("runtime").join(".view-request"))
                    .expect("written root view request"),
                "root\n"
            );

            // Cross-page global alert pill: hidden while `工作进展` is focused (so `#pause-bar` is never
            // duplicated), visible + 1-click actionable at top-right when viewing any agent pane.
            let mut alert_on_progress = state.snapshot.as_deref().expect("snapshot").clone();
            alert_on_progress.revision = 6;
            alert_on_progress.panes[0].focused = true;
            alert_on_progress.panes[0]
                .tokens
                .push(("forersi_alert_kind".into(), "quota_ready".into()));
            alert_on_progress.panes[0].tokens.push((
                "forersi_alert_text".into(),
                "gemini-4-neon 额度预计已重置".into(),
            ));
            let mut alert_surface_progress = surface();
            alert_surface_progress.projection_revision = 6;
            state.set_snapshot(Box::new(alert_on_progress.clone()));
            state.set_pane_surface(alert_surface_progress);
            let _ = state.compose(116, 30).expect("compose alert on progress");
            assert!(
                state.hits.fore_rsi_alert_resume.is_empty(),
                "Global alert pill must stay hidden on focused progress pane"
            );

            let mut alert_on_agent = alert_on_progress;
            alert_on_agent.revision = 7;
            alert_on_agent.panes[0].focused = false;
            if let Some(agent_pane) = alert_on_agent
                .panes
                .iter_mut()
                .find(|p| p.pane_id == "pane_inner_exp")
            {
                agent_pane.focused = true;
            }
            let mut alert_surface_agent = surface();
            alert_surface_agent.projection_revision = 7;
            state.set_snapshot(Box::new(alert_on_agent));
            state.set_pane_surface(alert_surface_agent);
            let agent_alert_frame = state
                .compose(116, 30)
                .expect("compose alert on agent pane")
                .frame;
            let agent_alert_text = rendered_lines(&agent_alert_frame).join("\n");
            assert!(
                agent_alert_text.contains("● gemini-4-neon 额度预计已重置"),
                "{agent_alert_text}"
            );
            assert!(
                agent_alert_text.contains("▶ 恢复运行"),
                "{agent_alert_text}"
            );
            assert!(
                !state.hits.fore_rsi_alert_resume.is_empty()
                    && !state.hits.fore_rsi_alert_budget.is_empty(),
                "Expected clickable alert pill buttons on focused agent pane"
            );
            let alert_resume_hit = state.hits.fore_rsi_alert_resume;
            let _ = state.handle_raw_events(vec![RawInputEvent::Mouse(MouseEvent {
                kind: MouseEventKind::Down(MouseButton::Left),
                column: alert_resume_hit.x + 1,
                row: alert_resume_hit.y,
                modifiers: KeyModifiers::empty(),
            })]);
            assert_eq!(
                std::fs::read_to_string(resume_session_dir.join("runtime").join(".view-request"))
                    .expect("written resume_alert request"),
                "resume_alert\n"
            );

            // Incremental row-0 `PaneSurfacePatch` updates from an underlying PTY console must fall
            // back to full shell composition (`Applied(None)`) while the top-right global alert pill
            // is active, rather than blitting raw pane cells directly through the alert banner.
            let base_surface = state
                .pane_surface
                .as_ref()
                .expect("active alert surface")
                .clone();
            let mut overwritten_cell = base_surface.frame.cells[0].clone();
            overwritten_cell.symbol = "X".into();
            let row0_patch = crate::protocol::PaneSurfacePatch {
                boot_id: base_surface.boot_id.clone(),
                projection_revision: base_surface.projection_revision,
                base_surface_revision: base_surface.surface_revision,
                surface_revision: base_surface.surface_revision + 1,
                panes: base_surface.panes.clone(),
                rows: vec![crate::protocol::PaneSurfacePatchRow {
                    x: 0,
                    y: 0,
                    cells: vec![overwritten_cell; usize::from(base_surface.frame.width)],
                }],
                cursor: base_surface.frame.cursor.clone(),
            };
            assert!(
                matches!(
                    state.apply_pane_surface_patch(row0_patch),
                    crate::client::shell::surface_patch::ClientPaneSurfacePatchOutcome::Applied(
                        None
                    )
                ),
                "Active global alert pill must block direct row-0 surface patch blitting"
            );
            let recomposed_alert_frame = state
                .compose(116, 30)
                .expect("recompose alert after row-0 patch")
                .frame;
            let recomposed_alert_text = rendered_lines(&recomposed_alert_frame).join("\n");
            assert!(
                recomposed_alert_text.contains("● gemini-4-neon 额度预计已重置")
                    && recomposed_alert_text.contains("↻ 恢复中…")
                    && recomposed_alert_text.contains("账号与预算")
                    && state.hits.fore_rsi_alert_resume.is_empty(),
                "{recomposed_alert_text}"
            );

            // Clearing `forersi_alert_kind` while an agent pane remains focused must immediately reset
            // `RESUMING_ALERT`, so a subsequent pause of the same kind within the 6s TTL renders a
            // clickable `▶ 恢复运行` action rather than latching stale `↻ 恢复中…`.
            let mut cleared_alert = state.snapshot.as_deref().expect("alert snapshot").clone();
            cleared_alert.revision = 8;
            for (name, value) in &mut cleared_alert.panes[0].tokens {
                if name == "forersi_alert_kind" || name == "forersi_alert_text" {
                    value.clear();
                }
            }
            let mut cleared_surface = surface();
            cleared_surface.projection_revision = 8;
            state.set_snapshot(Box::new(cleared_alert.clone()));
            state.set_pane_surface(cleared_surface);
            let _ = state.compose(116, 30).expect("compose cleared alert");

            let mut reraised_alert = cleared_alert;
            reraised_alert.revision = 9;
            for (name, value) in &mut reraised_alert.panes[0].tokens {
                if name == "forersi_alert_kind" {
                    *value = "quota_ready".into();
                } else if name == "forersi_alert_text" {
                    *value = "gemini-4-neon 额度预计已重置".into();
                }
            }
            let mut reraised_surface = surface();
            reraised_surface.projection_revision = 9;
            state.set_snapshot(Box::new(reraised_alert));
            state.set_pane_surface(reraised_surface);
            let reraised_frame = state
                .compose(116, 30)
                .expect("compose reraised alert")
                .frame;
            let reraised_text = rendered_lines(&reraised_frame).join("\n");
            assert!(
                reraised_text.contains("▶ 恢复运行")
                    && !state.hits.fore_rsi_alert_resume.is_empty(),
                "{reraised_text}"
            );

            // Legacy 80-char server token truncation recovery: when a running server truncated
            // `forersi_root_session_dir` (> 80 chars) and `forersi_inner_catalog` at 80 chars,
            // the client resolves the real sibling session directory containing `runtime/workflow.json`,
            // omits partial trailing catalog fragments, and recovers mounted `forersi_inner_session` panes.
            let _ = std::fs::remove_file(resume_session_dir.join("runtime").join(".view-request"));
            let outputs_parent = resume_session_dir.join("outputs");
            let min_leaf_pad = 86_usize.saturating_sub(
                outputs_parent
                    .to_string_lossy()
                    .chars()
                    .count()
                    .saturating_add(1),
            );
            let leaf_name = format!(
                "rsi-inference-pro6000-qwen4{}",
                "-x".repeat(min_leaf_pad.saturating_sub(27).div_ceil(2))
            );
            let full_long_session_dir = outputs_parent.join(leaf_name);
            std::fs::create_dir_all(full_long_session_dir.join("runtime"))
                .expect("create long session runtime dir");
            std::fs::write(
                full_long_session_dir.join("runtime").join("workflow.json"),
                "{\"state\": \"running\"}\n",
            )
            .expect("write long session workflow.json");
            let full_long_str = full_long_session_dir.to_string_lossy().into_owned();
            assert!(full_long_str.chars().count() > 80, "{full_long_str}");
            let truncated_dir: String = full_long_str.chars().take(80).collect();
            if std::path::Path::new(&truncated_dir) != resume_session_dir {
                let _ = std::fs::remove_dir_all(&truncated_dir);
            }
            let full_catalog =
                "inner-live|#1|1;rsi-inference-5h|#0|0;sglang-a100-5h-600|#0|0;inner-old|#0|0-----";
            let truncated_catalog: String = full_catalog.chars().take(80).collect();
            assert!(
                truncated_catalog.ends_with(";inner-") || !truncated_catalog.ends_with("|0"),
                "{truncated_catalog}"
            );
            let mut trunc_snap = state.snapshot.as_deref().expect("snapshot").clone();
            trunc_snap.revision = 10;
            trunc_snap.panes[0].focused = true;
            trunc_snap.panes[0].tokens.retain(|(k, _)| {
                !matches!(
                    k.as_str(),
                    "forersi_session_dir"
                        | "forersi_root_session_dir"
                        | "forersi_inner_catalog"
                        | "forersi_alert_kind"
                        | "forersi_alert_text"
                )
            });
            trunc_snap.panes[0]
                .tokens
                .push(("forersi_session_dir".into(), truncated_dir.clone()));
            trunc_snap.panes[0]
                .tokens
                .push(("forersi_root_session_dir".into(), truncated_dir.clone()));
            trunc_snap.panes[0]
                .tokens
                .push(("forersi_inner_catalog".into(), truncated_catalog));
            let mut trunc_surface = surface();
            trunc_surface.projection_revision = 10;
            state.set_snapshot(Box::new(trunc_snap));
            state.set_pane_surface(trunc_surface);
            let trunc_frame = state.compose(106, 44).expect("compose truncated rsi").frame;
            let trunc_text = rendered_lines(&trunc_frame).join("\n");
            // Mounted `inner-old` is recovered via `forersi_inner_session`, without any ghost partial row.
            assert!(trunc_text.contains("inner-old"), "{trunc_text}");
            let trunc_inner_switch = state
                .hits
                .fore_rsi_view_switches
                .iter()
                .find(|h| h.inner_session.as_deref() == Some("inner-live"))
                .expect("truncated inner-live view switch")
                .rect;
            let _ = state.handle_raw_events(vec![RawInputEvent::Mouse(MouseEvent {
                kind: MouseEventKind::Down(MouseButton::Left),
                column: trunc_inner_switch.x + 1,
                row: trunc_inner_switch.y,
                modifiers: KeyModifiers::empty(),
            })]);
            assert_eq!(
                std::fs::read_to_string(
                    full_long_session_dir.join("runtime").join(".view-request")
                )
                .expect("recovered long session .view-request"),
                "inner:inner-live\n"
            );
            assert!(!std::path::Path::new(&truncated_dir)
                .join("runtime")
                .join(".view-request")
                .exists());

            // Right-click context menu and Prefix mode bar also localize in Chinese.
            let pane_rect = state.hits.panes[0].rect;
            let _ = state.handle_raw_events(vec![RawInputEvent::Mouse(MouseEvent {
                kind: MouseEventKind::Down(MouseButton::Right),
                column: pane_rect.x + 1,
                row: pane_rect.y + 1,
                modifiers: KeyModifiers::empty(),
            })]);
            let ctx_frame = state.compose(106, 24).expect("chinese context menu").frame;
            let ctx_text = rendered_lines(&ctx_frame).join("\n");
            assert!(ctx_text.contains("缩放窗格"), "{ctx_text}");
            assert!(ctx_text.contains("将右键转发给窗格"), "{ctx_text}");

            // Clicking footer detach closes the open context menu and detaches cleanly.
            let detach_hit = state.hits.sidebar_detach;
            let detached = state.handle_raw_events(vec![RawInputEvent::Mouse(MouseEvent {
                kind: MouseEventKind::Down(MouseButton::Left),
                column: detach_hit.x + 1,
                row: detach_hit.y,
                modifiers: KeyModifiers::empty(),
            })]);
            assert!(state.overlay.is_none());
            assert_eq!(detached.exit, Some(crate::client::ClientExit::Closed));

            // Prefix mode bar renders Chinese hints, and clicking EN switches back to English.
            state.mode = ClientShellMode::Prefix;
            let prefix_frame = state.compose(106, 24).expect("chinese prefix bar").frame;
            let prefix_bottom = rendered_lines(&prefix_frame).pop().unwrap_or_default();
            assert!(prefix_bottom.contains("前缀"), "{prefix_bottom}");
            assert!(prefix_bottom.contains("取消"), "{prefix_bottom}");

            let toggle_en = state.hits.language_toggle;
            let _ = state.handle_raw_events(vec![RawInputEvent::Mouse(MouseEvent {
                kind: MouseEventKind::Down(MouseButton::Left),
                column: toggle_en.x,
                row: toggle_en.y,
                modifiers: KeyModifiers::empty(),
            })]);
            assert_eq!(
                std::fs::read_to_string(&ui_lang_path).expect("saved en preference"),
                "en\n"
            );
        },
    );
}

#[test]
fn passive_mouse_hover_coalesces_bursts_and_deduplicates_same_cell() {
    let mut state = ClientShellState::new(ClientShellConfig::from_config(&Config::default()));
    state.overlay = None;
    let snap = snapshot();
    let mut pane_surface = surface();
    pane_surface.panes[0].mouse_reporting = true;
    state.set_snapshot(Box::new(snap));
    state.set_pane_surface(pane_surface);
    let _ = state
        .compose(106, 24)
        .expect("compose mouse-reporting pane");
    let pane_hit = state.hits.panes[0].clone();

    let moved = |column, row| {
        RawInputEvent::Mouse(MouseEvent {
            kind: MouseEventKind::Moved,
            column,
            row,
            modifiers: KeyModifiers::empty(),
        })
    };

    // A burst of three back-to-back passive Moved packets forwards only the latest hover cell.
    let burst = state.handle_raw_events(vec![
        moved(pane_hit.inner_rect.x, pane_hit.inner_rect.y),
        moved(pane_hit.inner_rect.x + 1, pane_hit.inner_rect.y),
        moved(pane_hit.inner_rect.x + 2, pane_hit.inner_rect.y + 1),
    ]);
    assert_eq!(burst.requests.len(), 1);

    // Repeating passive hover on the exact same cell sends zero duplicate IPC traffic.
    let same_cell = state.handle_raw_events(vec![moved(
        pane_hit.inner_rect.x + 2,
        pane_hit.inner_rect.y + 1,
    )]);
    assert!(same_cell.requests.is_empty());

    // Moving onto the left sidebar clears the hover cell so returning to (2, 1) re-delivers it.
    let leave = state.handle_raw_events(vec![moved(1, 2)]);
    assert!(leave.requests.is_empty());
    let reenter = state.handle_raw_events(vec![moved(
        pane_hit.inner_rect.x + 2,
        pane_hit.inner_rect.y + 1,
    )]);
    assert_eq!(reenter.requests.len(), 1);
}
