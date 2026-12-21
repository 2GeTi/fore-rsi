use super::super::super::api_helpers::{METADATA_SOURCE_MAX_CHARS, METADATA_TTL_MAX_MS};
use super::topology::PaneMoveRecoveryContext;
use super::*;
use crate::api::schema::{
    PaneCopyMotion, PaneCopyMotionParams, PaneCopySearchDirection, PaneCopySearchParams,
    PaneDirection, PaneFocusDirectionReason, PaneMoveDestination, PaneMoveParams, PaneMoveReason,
    PaneReadParams, PaneReportMetadataParams, PaneScrollParams, PaneSelectionReadParams,
    PaneSendInputParams, PaneSendKeysParams, PaneSwapParams, PaneSwapReason, PaneTextPoint,
    PaneZoomMode, PaneZoomParams, PaneZoomReason,
};
use crate::app::Mode;
use crate::{
    api::schema::{ErrorResponse, SplitDirection, SuccessResponse},
    config::Config,
    detect::{Agent, AgentState},
    workspace::Workspace,
};

fn app_with_test_workspace() -> (App, String) {
    let (_api_tx, api_rx) = tokio::sync::mpsc::unbounded_channel();
    let mut app = App::new(
        &Config::default(),
        crate::app::AppPolicy::TEST,
        None,
        api_rx,
        crate::api::EventHub::default(),
    );
    app.state.workspaces = vec![Workspace::test_new("metadata")];
    app.state.ensure_test_terminals();
    let pane_id = app.state.workspaces[0].tabs[0].root_pane;
    let public_pane_id = app.public_pane_id(0, pane_id).unwrap();
    (app, public_pane_id)
}

#[test]
fn pane_input_set_changes_only_the_target_pane() {
    let (mut app, public_pane_id) = app_with_test_workspace();
    let target = app.state.workspaces[0].tabs[0].root_pane;
    let other = app.state.workspaces[0].test_split(ratatui::layout::Direction::Horizontal);

    let response = app.handle_pane_input_set(
        "req".into(),
        PaneInputSetParams {
            pane_id: public_pane_id,
            right_click: crate::api::schema::PaneRightClickTarget::Pane,
        },
    );

    let response: SuccessResponse = serde_json::from_str(&response).unwrap();
    assert!(matches!(response.result, ResponseResult::Ok {}));
    assert!(
        app.state.workspaces[0]
            .pane_state(target)
            .unwrap()
            .right_click_passthrough
    );
    assert!(
        !app.state.workspaces[0]
            .pane_state(other)
            .unwrap()
            .right_click_passthrough
    );
}

fn app_with_send_key_runtime(
    capacity: usize,
) -> (App, String, tokio::sync::mpsc::Receiver<bytes::Bytes>) {
    let (mut app, public_pane_id) = app_with_test_workspace();
    let pane_id = app.state.workspaces[0].tabs[0].root_pane;
    let (runtime, rx) =
        crate::terminal::TerminalRuntime::test_with_channel_capacity(80, 24, capacity);
    app.state.insert_test_runtime(pane_id, runtime);
    (app, public_pane_id, rx)
}

fn app_with_scrollback_runtime() -> (App, String, PaneId) {
    let (mut app, public_pane_id) = app_with_test_workspace();
    let pane_id = app.state.workspaces[0].tabs[0].root_pane;
    let lines = (0..20)
        .map(|line| format!("line {line:02}\n"))
        .collect::<String>();
    let runtime =
        crate::terminal::TerminalRuntime::test_with_scrollback_bytes(20, 5, 1000, lines.as_bytes());
    app.state.insert_test_runtime(pane_id, runtime);
    (app, public_pane_id, pane_id)
}

fn metadata_params(pane_id: String) -> PaneReportMetadataParams {
    PaneReportMetadataParams {
        pane_id,
        source: "user:metadata.test-1".into(),
        agent: None,
        applies_to_source: None,
        title: Some("activity".into()),
        display_agent: None,
        state_labels: std::collections::HashMap::new(),
        tokens: std::collections::HashMap::new(),
        clear_title: false,
        clear_display_agent: false,
        clear_state_labels: false,
        seq: None,
        ttl_ms: None,
    }
}

fn metadata_error_code(response: &str) -> String {
    let response: ErrorResponse = serde_json::from_str(response).unwrap();
    response.error.code
}

#[tokio::test]
async fn api_pane_send_keys_accepts_control_navigation_chords() {
    let (mut app, pane_id, mut rx) = app_with_send_key_runtime(4);

    let response = app.handle_api_request(crate::api::schema::Request {
        id: "req".into(),
        method: crate::api::schema::Method::PaneSendKeys(PaneSendKeysParams {
            pane_id,
            keys: vec![
                "ctrl+h".into(),
                "ctrl+j".into(),
                "ctrl+k".into(),
                "ctrl+l".into(),
            ],
        }),
    });

    let success: SuccessResponse = serde_json::from_str(&response).unwrap();
    assert_eq!(success.id, "req");
    assert_eq!(success.result, ResponseResult::Ok {});
    assert_eq!(rx.try_recv().unwrap(), bytes::Bytes::from(vec![0x08]));
    assert_eq!(rx.try_recv().unwrap(), bytes::Bytes::from(vec![0x0a]));
    assert_eq!(rx.try_recv().unwrap(), bytes::Bytes::from(vec![0x0b]));
    assert_eq!(rx.try_recv().unwrap(), bytes::Bytes::from(vec![0x0c]));
    assert!(rx.try_recv().is_err());
}

#[tokio::test]
async fn api_pane_send_keys_encodes_shift_tab_as_backtab() {
    let (mut app, pane_id, mut rx) = app_with_send_key_runtime(1);

    let response = app.handle_api_request(crate::api::schema::Request {
        id: "req".into(),
        method: crate::api::schema::Method::PaneSendKeys(PaneSendKeysParams {
            pane_id,
            keys: vec!["shift+tab".into()],
        }),
    });

    let success: SuccessResponse = serde_json::from_str(&response).unwrap();
    assert_eq!(success.result, ResponseResult::Ok {});
    assert_eq!(rx.try_recv().unwrap(), bytes::Bytes::from_static(b"\x1b[Z"));
    assert!(rx.try_recv().is_err());
}

#[tokio::test]
async fn api_clear_pane_mutates_endpoint_owned_history() {
    let (mut app, public_pane_id, pane_id) = app_with_scrollback_runtime();
    let request = crate::api::schema::Request {
        id: "clear".into(),
        method: crate::api::schema::Method::PaneClear(PaneTarget {
            pane_id: public_pane_id,
        }),
    };
    assert!(crate::api::request_changes_ui(&request));
    let response = app.handle_api_request(request);
    let success: SuccessResponse = serde_json::from_str(&response).unwrap();
    assert_eq!(success.result, ResponseResult::Ok {});
    let runtime = app
        .state
        .runtime_for_pane_in_workspace(&app.terminal_runtimes, 0, pane_id)
        .unwrap();
    assert_eq!(runtime.scroll_metrics().unwrap().max_offset_from_bottom, 0);
}

#[tokio::test]
async fn api_pane_get_exposes_scroll_metrics() {
    let (mut app, public_pane_id, pane_id) = app_with_scrollback_runtime();
    let runtime = app
        .state
        .runtime_for_pane_in_workspace(&app.terminal_runtimes, 0, pane_id)
        .expect("runtime");
    runtime.scroll_up(3);

    let response = app.handle_pane_get(
        "req".into(),
        PaneTarget {
            pane_id: public_pane_id,
        },
    );

    let success: SuccessResponse = serde_json::from_str(&response).unwrap();
    let ResponseResult::PaneInfo { pane } = success.result else {
        panic!("expected pane info response");
    };
    let scroll = pane.scroll.expect("scroll metrics");
    assert_eq!(scroll.offset_from_bottom, 3);
    assert!(scroll.max_offset_from_bottom >= scroll.offset_from_bottom);
    assert_eq!(scroll.viewport_rows, 5);
}

#[tokio::test]
async fn api_pane_scroll_sets_and_clamps_endpoint_owned_history() {
    let (mut app, public_pane_id, pane_id) = app_with_scrollback_runtime();
    let runtime = app
        .state
        .runtime_for_pane_in_workspace(&app.terminal_runtimes, 0, pane_id)
        .expect("runtime");
    let max_offset = runtime
        .scroll_metrics()
        .expect("scroll metrics")
        .max_offset_from_bottom;

    let response = app.handle_pane_scroll(
        "req".into(),
        PaneScrollParams {
            pane_id: public_pane_id,
            offset_from_bottom: u64::MAX,
        },
    );

    let success: SuccessResponse = serde_json::from_str(&response).unwrap();
    let ResponseResult::PaneInfo { pane } = success.result else {
        panic!("expected pane info response");
    };
    assert_eq!(
        pane.scroll.expect("scroll metrics").offset_from_bottom,
        max_offset as u64
    );
}

#[tokio::test]
async fn api_pane_selection_read_uses_endpoint_terminal_text() {
    let (mut app, public_pane_id) = app_with_test_workspace();
    let pane_id = app.state.workspaces[0].tabs[0].root_pane;
    app.state.insert_test_runtime(
        pane_id,
        crate::terminal::TerminalRuntime::test_with_scrollback_bytes(20, 5, 1000, b"hello world"),
    );

    let runtime = app
        .state
        .runtime_for_pane_in_workspace(&app.terminal_runtimes, 0, pane_id)
        .unwrap();
    let revision = runtime.content_seq();
    runtime.test_process_pty_bytes(b"\r\nagent is still working");
    assert_ne!(runtime.content_seq(), revision);
    let mut params = PaneSelectionReadParams {
        pane_id: public_pane_id.clone(),
        anchor: crate::api::schema::PaneTextPoint { row: 0, col: 0 },
        cursor: crate::api::schema::PaneTextPoint { row: 0, col: 4 },
        content_revision: Some(revision),
    };
    assert_eq!(
        app.pane_selection_text(&params).unwrap_err().0,
        "stale_content"
    );
    params.content_revision = None;
    let response = app.handle_pane_selection_read("req".into(), params);

    let success: SuccessResponse = serde_json::from_str(&response).unwrap();
    assert_eq!(
        success.result,
        ResponseResult::PaneSelection {
            pane_id: public_pane_id,
            text: "hello".into(),
        }
    );
}

#[tokio::test]
async fn api_dormant_pane_selection_motion_and_search_work_without_pty_runtime() {
    let (mut app, public_pane_id) = app_with_test_workspace();
    let pane_id = app.state.workspaces[0].tabs[0].root_pane;
    let terminal_id = app.state.workspaces[0]
        .pane_state(pane_id)
        .unwrap()
        .attached_terminal_id
        .clone();
    app.terminal_runtimes.remove(&terminal_id);
    let terminal = app.state.terminals.get_mut(&terminal_id).unwrap();
    terminal.suspend_for_dormant(Some(
        "\x1b[1;36mexperimenters/experimenter-2\x1b[0m\n\n第一行 模块验证 ok\nhttps://example.com/run\n\x1b[36m● 后台执行中\x1b[0m\n"
            .to_owned(),
    ));
    terminal.revision = 7;
    terminal.record_dormant_inner_size(40, 10);

    let cjk_resp = app.handle_pane_selection_read(
        "sel-1".into(),
        PaneSelectionReadParams {
            pane_id: public_pane_id.clone(),
            anchor: crate::api::schema::PaneTextPoint { row: 2, col: 2 },
            cursor: crate::api::schema::PaneTextPoint { row: 2, col: 19 },
            content_revision: Some(14),
        },
    );
    let cjk_ok: SuccessResponse = serde_json::from_str(&cjk_resp).unwrap();
    assert_eq!(
        cjk_ok.result,
        ResponseResult::PaneSelection {
            pane_id: public_pane_id.clone(),
            text: "第一行 模块验证 ok".into(),
        }
    );

    let motion_resp = app.handle_pane_copy_motion(
        "mot-1".into(),
        PaneCopyMotionParams {
            pane_id: public_pane_id.clone(),
            cursor: crate::api::schema::PaneTextPoint { row: 3, col: 0 },
            motion: PaneCopyMotion::LineEnd,
            content_revision: Some(14),
        },
    );
    let motion_ok: SuccessResponse = serde_json::from_str(&motion_resp).unwrap();
    assert_eq!(
        motion_ok.result,
        ResponseResult::PaneCopyMotion {
            pane_id: public_pane_id.clone(),
            cursor: crate::api::schema::PaneTextPoint { row: 3, col: 24 },
            content_revision: 14,
        }
    );

    let search_resp = app.handle_pane_copy_search(
        "srch-1".into(),
        PaneCopySearchParams {
            pane_id: public_pane_id.clone(),
            query: "模块验证".into(),
            direction: PaneCopySearchDirection::Forward,
            cursor: crate::api::schema::PaneTextPoint { row: 0, col: 0 },
            previous: None,
            content_revision: 14,
        },
    );
    let search_ok: SuccessResponse = serde_json::from_str(&search_resp).unwrap();
    assert!(matches!(
        search_ok.result,
        ResponseResult::PaneCopySearch {
            total: 1,
            current: Some(0),
            ..
        }
    ));
}

#[tokio::test]
async fn api_copy_motion_uses_endpoint_terminal_word_semantics() {
    let (mut app, public_pane_id) = app_with_test_workspace();
    let pane_id = app.state.workspaces[0].tabs[0].root_pane;
    app.state.insert_test_runtime(
        pane_id,
        crate::terminal::TerminalRuntime::test_with_scrollback_bytes(20, 5, 1000, b"hello world"),
    );

    let response = app.handle_pane_copy_motion(
        "req".into(),
        PaneCopyMotionParams {
            pane_id: public_pane_id.clone(),
            cursor: crate::api::schema::PaneTextPoint { row: 0, col: 0 },
            motion: PaneCopyMotion::NextWordStart,
            content_revision: None,
        },
    );

    let success: SuccessResponse = serde_json::from_str(&response).unwrap();
    assert_eq!(
        success.result,
        ResponseResult::PaneCopyMotion {
            pane_id: public_pane_id,
            cursor: crate::api::schema::PaneTextPoint { row: 0, col: 6 },
            content_revision: 0,
        }
    );
}

#[tokio::test]
async fn api_paragraph_motion_preserves_the_copy_cursor_column() {
    let (mut app, public_pane_id) = app_with_test_workspace();
    let pane_id = app.state.workspaces[0].tabs[0].root_pane;
    app.state.insert_test_runtime(
        pane_id,
        crate::terminal::TerminalRuntime::test_with_scrollback_bytes(
            20,
            5,
            1000,
            b"one\r\n\r\nthree",
        ),
    );
    let response = app.handle_pane_copy_motion(
        "req".into(),
        PaneCopyMotionParams {
            pane_id: public_pane_id.clone(),
            cursor: PaneTextPoint { row: 0, col: 2 },
            motion: PaneCopyMotion::NextParagraph,
            content_revision: None,
        },
    );
    let success: SuccessResponse = serde_json::from_str(&response).unwrap();
    assert_eq!(
        success.result,
        ResponseResult::PaneCopyMotion {
            pane_id: public_pane_id,
            cursor: PaneTextPoint { row: 1, col: 2 },
            content_revision: 0,
        }
    );
}

#[tokio::test]
async fn api_copy_search_uses_endpoint_terminal_matches_and_wraps() {
    let (mut app, public_pane_id) = app_with_test_workspace();
    let pane_id = app.state.workspaces[0].tabs[0].root_pane;
    app.state.insert_test_runtime(
        pane_id,
        crate::terminal::TerminalRuntime::test_with_scrollback_bytes(
            20,
            5,
            1000,
            b"alpha beta alpha",
        ),
    );

    let content_revision = app
        .state
        .runtime_for_pane_in_workspace(&app.terminal_runtimes, 0, pane_id)
        .expect("runtime")
        .content_seq();
    let response = app.handle_pane_copy_search(
        "req".into(),
        PaneCopySearchParams {
            pane_id: public_pane_id.clone(),
            query: "alpha".into(),
            direction: PaneCopySearchDirection::Forward,
            cursor: PaneTextPoint { row: 0, col: 0 },
            content_revision,
            previous: None,
        },
    );

    let success: SuccessResponse = serde_json::from_str(&response).unwrap();
    let ResponseResult::PaneCopySearch {
        pane_id,
        matches,
        current,
        total,
        current_global,
        ..
    } = success.result
    else {
        panic!("expected copy search response");
    };
    assert_eq!(pane_id, public_pane_id);
    assert_eq!(matches.len(), 2);
    assert_eq!(matches[0].start, PaneTextPoint { row: 0, col: 0 });
    assert_eq!(matches[1].start, PaneTextPoint { row: 0, col: 11 });
    assert_eq!(current, Some(1));
    assert_eq!(current_global, Some(1));
    assert_eq!(total, 2);
}

#[tokio::test]
async fn api_copy_search_bounds_returned_matches_but_keeps_exact_total() {
    let (mut app, public_pane_id) = app_with_test_workspace();
    let pane_id = app.state.workspaces[0].tabs[0].root_pane;
    let text = "a ".repeat(1500);
    app.state.insert_test_runtime(
        pane_id,
        crate::terminal::TerminalRuntime::test_with_scrollback_bytes(
            200,
            20,
            4000,
            text.as_bytes(),
        ),
    );
    let content_revision = app
        .state
        .runtime_for_pane_in_workspace(&app.terminal_runtimes, 0, pane_id)
        .expect("runtime")
        .content_seq();

    let response = app.handle_pane_copy_search(
        "req".into(),
        PaneCopySearchParams {
            pane_id: public_pane_id,
            query: "a".into(),
            direction: PaneCopySearchDirection::Forward,
            cursor: PaneTextPoint { row: 0, col: 0 },
            content_revision,
            previous: None,
        },
    );
    let success: SuccessResponse = serde_json::from_str(&response).unwrap();
    let ResponseResult::PaneCopySearch { matches, total, .. } = success.result else {
        panic!("expected copy search response");
    };
    assert_eq!(total, 1500);
    assert_eq!(matches.len(), 1024);
}

#[tokio::test]
async fn api_copy_search_rejects_stale_content_revision() {
    let (mut app, public_pane_id) = app_with_test_workspace();
    let pane_id = app.state.workspaces[0].tabs[0].root_pane;
    app.state.insert_test_runtime(
        pane_id,
        crate::terminal::TerminalRuntime::test_with_scrollback_bytes(20, 5, 1000, b"alpha beta"),
    );
    let response = app.handle_pane_copy_search(
        "req".into(),
        PaneCopySearchParams {
            pane_id: public_pane_id,
            query: "alpha".into(),
            direction: PaneCopySearchDirection::Forward,
            cursor: PaneTextPoint { row: 0, col: 0 },
            content_revision: 2,
            previous: None,
        },
    );
    assert!(response.contains("stale_content"));
}

#[tokio::test]
async fn api_edit_scrollback_rejects_a_pane_that_is_no_longer_focused() {
    let (mut app, public_pane_id, _pane_id) = app_with_scrollback_runtime();
    app.state.active = None;

    let response = app.handle_pane_edit_scrollback(
        "req".into(),
        PaneTarget {
            pane_id: public_pane_id,
        },
    );

    assert_eq!(metadata_error_code(&response), "stale_pane_target");
    assert!(app.overlay_panes.is_empty());
}

#[tokio::test]
async fn api_pane_read_reports_when_older_rows_are_omitted() {
    let (mut app, public_pane_id, _pane_id) = app_with_scrollback_runtime();

    let response = app.handle_pane_read(
        "req".into(),
        PaneReadParams {
            pane_id: public_pane_id,
            source: crate::api::schema::ReadSource::Recent,
            lines: Some(2),
            format: crate::api::schema::ReadFormat::Text,
            strip_ansi: true,
            intent: crate::api::schema::ReadIntent::Interactive,
        },
    );
    let success: SuccessResponse = serde_json::from_str(&response).unwrap();
    let ResponseResult::PaneRead { read } = success.result else {
        panic!("expected pane read response");
    };
    assert!(read.text.contains("line 19"));
    assert!(read.truncated);
}

#[tokio::test]
async fn api_pane_send_keys_preserves_legacy_control_c_aliases() {
    let (mut app, pane_id, mut rx) = app_with_send_key_runtime(3);

    let response = app.handle_api_request(crate::api::schema::Request {
        id: "req".into(),
        method: crate::api::schema::Method::PaneSendKeys(PaneSendKeysParams {
            pane_id,
            keys: vec!["C-c".into(), "c-c".into(), "ctrl+c".into()],
        }),
    });

    let success: SuccessResponse = serde_json::from_str(&response).unwrap();
    assert_eq!(success.id, "req");
    assert_eq!(success.result, ResponseResult::Ok {});
    assert_eq!(rx.try_recv().unwrap(), bytes::Bytes::from(vec![0x03]));
    assert_eq!(rx.try_recv().unwrap(), bytes::Bytes::from(vec![0x03]));
    assert_eq!(rx.try_recv().unwrap(), bytes::Bytes::from(vec![0x03]));
    assert!(rx.try_recv().is_err());
}

#[tokio::test]
async fn api_pane_send_keys_does_not_type_super_chord_into_legacy_pane() {
    let (mut app, pane_id, mut rx) = app_with_send_key_runtime(1);
    let internal_pane_id = app.state.workspaces[0].tabs[0].root_pane;
    assert_eq!(
        app.lookup_runtime_sender(0, internal_pane_id)
            .unwrap()
            .keyboard_protocol(),
        crate::input::KeyboardProtocol::Legacy
    );

    let response = app.handle_api_request(crate::api::schema::Request {
        id: "req".into(),
        method: crate::api::schema::Method::PaneSendKeys(PaneSendKeysParams {
            pane_id,
            keys: vec!["cmd+c".into()],
        }),
    });

    let success: SuccessResponse = serde_json::from_str(&response).unwrap();
    assert_eq!(success.id, "req");
    assert_eq!(success.result, ResponseResult::Ok {});
    // Neither a bare "c" (#3710) nor a Kitty report the shell prints (#4356).
    assert!(rx.try_recv().is_err());
}

#[tokio::test]
async fn api_pane_send_keys_reports_super_chord_to_kitty_pane() {
    let (mut app, pane_id) = app_with_test_workspace();
    let internal_pane_id = app.state.workspaces[0].tabs[0].root_pane;
    let (runtime, mut rx) =
        crate::terminal::TerminalRuntime::test_with_channel_and_scrollback_bytes(
            80,
            24,
            0,
            b"\x1b[>1u",
            1,
        );
    app.state.insert_test_runtime(internal_pane_id, runtime);

    let response = app.handle_api_request(crate::api::schema::Request {
        id: "req".into(),
        method: crate::api::schema::Method::PaneSendKeys(PaneSendKeysParams {
            pane_id,
            keys: vec!["cmd+c".into()],
        }),
    });

    let success: SuccessResponse = serde_json::from_str(&response).unwrap();
    assert_eq!(success.result, ResponseResult::Ok {});
    assert_eq!(
        rx.try_recv().unwrap(),
        bytes::Bytes::from_static(b"\x1b[99;9u")
    );
}

#[tokio::test]
async fn api_pane_send_keys_accepts_literal_plus() {
    let (mut app, pane_id, mut rx) = app_with_send_key_runtime(1);

    let response = app.handle_api_request(crate::api::schema::Request {
        id: "req".into(),
        method: crate::api::schema::Method::PaneSendKeys(PaneSendKeysParams {
            pane_id,
            keys: vec!["+".into()],
        }),
    });

    let success: SuccessResponse = serde_json::from_str(&response).unwrap();
    assert_eq!(success.id, "req");
    assert_eq!(success.result, ResponseResult::Ok {});
    assert_eq!(rx.try_recv().unwrap(), bytes::Bytes::from_static(b"+"));
    assert!(rx.try_recv().is_err());
}

#[tokio::test]
async fn api_pane_send_keys_sends_shifted_punctuation_as_text_in_kitty_mode() {
    let (mut app, pane_id) = app_with_test_workspace();
    let internal_pane_id = app.state.workspaces[0].tabs[0].root_pane;
    let (runtime, mut rx) =
        crate::terminal::TerminalRuntime::test_with_channel_and_scrollback_bytes(
            80,
            24,
            0,
            b"\x1b[>7u",
            1,
        );
    app.state.insert_test_runtime(internal_pane_id, runtime);

    let response = app.handle_api_request(crate::api::schema::Request {
        id: "req".into(),
        method: crate::api::schema::Method::PaneSendKeys(PaneSendKeysParams {
            pane_id,
            keys: vec!["shift+?".into()],
        }),
    });

    let success: SuccessResponse = serde_json::from_str(&response).unwrap();
    assert_eq!(success.id, "req");
    assert_eq!(success.result, ResponseResult::Ok {});
    assert_eq!(rx.try_recv().unwrap(), bytes::Bytes::from_static(b"?"));
    assert!(rx.try_recv().is_err());
}

#[tokio::test]
async fn api_pane_send_input_brackets_text_and_enter_atomically() {
    let (mut app, pane_id, mut rx) = app_with_send_key_runtime(1);
    let internal_pane_id = app.state.workspaces[0].tabs[0].root_pane;
    app.lookup_runtime_sender(0, internal_pane_id)
        .unwrap()
        .test_process_pty_bytes(b"\x1b[?2004h");

    let response = app.handle_api_request(crate::api::schema::Request {
        id: "req".into(),
        method: crate::api::schema::Method::PaneSendInput(PaneSendInputParams {
            pane_id,
            text: "A != B".into(),
            keys: vec!["Enter".into()],
        }),
    });

    let success: SuccessResponse = serde_json::from_str(&response).unwrap();
    assert_eq!(success.result, ResponseResult::Ok {});
    assert_eq!(
        rx.try_recv().unwrap(),
        bytes::Bytes::from_static(b"\x1b[200~A != B\x1b[201~\r")
    );
    assert!(rx.try_recv().is_err());
}

#[tokio::test]
async fn api_pane_send_input_keys_accept_key_combo_chords() {
    let (mut app, pane_id, mut rx) = app_with_send_key_runtime(1);

    let response = app.handle_api_request(crate::api::schema::Request {
        id: "req".into(),
        method: crate::api::schema::Method::PaneSendInput(PaneSendInputParams {
            pane_id,
            text: String::new(),
            keys: vec!["ctrl+j".into()],
        }),
    });

    let success: SuccessResponse = serde_json::from_str(&response).unwrap();
    assert_eq!(success.id, "req");
    assert_eq!(success.result, ResponseResult::Ok {});
    assert_eq!(rx.try_recv().unwrap(), bytes::Bytes::from(vec![0x0a]));
    assert!(rx.try_recv().is_err());
}

#[tokio::test]
async fn api_pane_send_keys_rejects_invalid_keys_before_writing() {
    let (mut app, pane_id, mut rx) = app_with_send_key_runtime(2);

    let response = app.handle_api_request(crate::api::schema::Request {
        id: "req".into(),
        method: crate::api::schema::Method::PaneSendKeys(PaneSendKeysParams {
            pane_id,
            keys: vec!["ctrl+h".into(), "not-a-key".into()],
        }),
    });

    let error: ErrorResponse = serde_json::from_str(&response).unwrap();
    assert_eq!(error.error.code, "invalid_key");
    assert_eq!(error.error.message, "unsupported key not-a-key");
    assert!(rx.try_recv().is_err());
}

#[tokio::test]
async fn api_pane_send_input_rejects_prefix_bindings_before_writing_text_or_keys() {
    let (mut app, pane_id, mut rx) = app_with_send_key_runtime(4);
    let raw_key = " prefix+h ".to_string();

    let response = app.handle_api_request(crate::api::schema::Request {
        id: "req".into(),
        method: crate::api::schema::Method::PaneSendInput(PaneSendInputParams {
            pane_id,
            text: "hello".into(),
            keys: vec!["ctrl+h".into(), raw_key.clone()],
        }),
    });

    let error: ErrorResponse = serde_json::from_str(&response).unwrap();
    assert_eq!(error.error.code, "invalid_key");
    assert_eq!(error.error.message, format!("unsupported key {raw_key}"));
    assert!(rx.try_recv().is_err());
}

fn app_with_linked_worktree() -> App {
    let (_api_tx, api_rx) = tokio::sync::mpsc::unbounded_channel();
    let mut app = App::new(
        &Config::default(),
        crate::app::AppPolicy::TEST,
        None,
        api_rx,
        crate::api::EventHub::default(),
    );
    app.state.workspaces = vec![Workspace::test_new("issue")];
    app.state.ensure_test_terminals();
    app.state.workspaces[0].worktree_space = Some(crate::workspace::WorktreeSpaceMembership {
        key: "repo-key".into(),
        label: "herdr".into(),
        repo_root: "/repo/herdr".into(),
        checkout_path: "/repo/herdr-issue".into(),
        is_linked_worktree: true,
    });
    app
}

fn seed_terminal_states(app: &mut App) {
    for ws in &app.state.workspaces {
        for tab in &ws.tabs {
            for pane in tab.panes.values() {
                app.state
                    .terminals
                    .entry(pane.attached_terminal_id.clone())
                    .or_insert_with(|| {
                        crate::terminal::TerminalState::new(
                            pane.attached_terminal_id.clone(),
                            std::path::PathBuf::from("/herdr-test"),
                        )
                    });
            }
        }
    }
}

#[test]
fn api_pane_close_closes_linked_worktree_workspace_only() {
    let mut app = app_with_linked_worktree();
    let pane_id = app.state.workspaces[0].tabs[0].root_pane;
    let public_pane_id = app.public_pane_id(0, pane_id).unwrap();

    let response = app.handle_pane_close(
        "req".into(),
        PaneTarget {
            pane_id: public_pane_id,
        },
    );

    let success: SuccessResponse = serde_json::from_str(&response).unwrap();
    assert_eq!(success.id, "req");
    assert!(app.state.workspaces.is_empty());
}

#[test]
fn api_pane_current_prefers_caller_pane_id() {
    let mut app = app_with_linked_worktree();
    app.state.active = Some(0);
    app.state.selected = 0;
    let root = app.state.workspaces[0].tabs[0].root_pane;
    let right = app.state.workspaces[0].test_split(ratatui::layout::Direction::Horizontal);
    app.state.ensure_test_terminals();
    app.state.workspaces[0].tabs[0].layout.focus_pane(root);
    let root_public = app.public_pane_id(0, root).unwrap();
    let right_public = app.public_pane_id(0, right).unwrap();

    let response = app.handle_pane_current(
        "req".into(),
        crate::api::schema::PaneCurrentParams {
            caller_pane_id: Some(right_public.clone()),
        },
    );

    let success: SuccessResponse = serde_json::from_str(&response).unwrap();
    let ResponseResult::PaneCurrent { pane } = success.result else {
        panic!("expected pane current response");
    };
    assert_eq!(pane.pane_id, right_public);
    assert!(!pane.focused);
    assert_eq!(app.state.workspaces[0].focused_pane_id(), Some(root));
    assert_ne!(pane.pane_id, root_public);
}

#[test]
fn api_pane_current_falls_back_to_focused_pane() {
    let mut app = app_with_linked_worktree();
    app.state.active = Some(0);
    app.state.selected = 0;
    let root = app.state.workspaces[0].tabs[0].root_pane;
    app.state.workspaces[0].tabs[0].layout.focus_pane(root);
    let root_public = app.public_pane_id(0, root).unwrap();

    let response = app.handle_pane_current(
        "req".into(),
        crate::api::schema::PaneCurrentParams::default(),
    );

    let success: SuccessResponse = serde_json::from_str(&response).unwrap();
    let ResponseResult::PaneCurrent { pane } = success.result else {
        panic!("expected pane current response");
    };
    assert_eq!(pane.pane_id, root_public);
    assert!(pane.focused);
}

#[test]
fn api_pane_current_dispatches_through_socket_request() {
    let mut app = app_with_linked_worktree();
    app.state.active = Some(0);
    app.state.selected = 0;
    let root = app.state.workspaces[0].tabs[0].root_pane;
    let root_public = app.public_pane_id(0, root).unwrap();

    let response = app.handle_api_request(crate::api::schema::Request {
        id: "req".into(),
        method: crate::api::schema::Method::PaneCurrent(
            crate::api::schema::PaneCurrentParams::default(),
        ),
    });

    let success: SuccessResponse = serde_json::from_str(&response).unwrap();
    let ResponseResult::PaneCurrent { pane } = success.result else {
        panic!("expected pane current response");
    };
    assert_eq!(pane.pane_id, root_public);
}

#[test]
fn api_pane_current_reports_invalid_caller_pane_id() {
    let mut app = app_with_linked_worktree();

    let response = app.handle_pane_current(
        "req".into(),
        crate::api::schema::PaneCurrentParams {
            caller_pane_id: Some("missing".into()),
        },
    );

    assert_eq!(metadata_error_code(&response), "pane_not_found");
}

#[test]
fn api_pane_current_reports_no_active_pane() {
    let mut app = app_with_linked_worktree();
    app.state.active = None;

    let response = app.handle_pane_current(
        "req".into(),
        crate::api::schema::PaneCurrentParams::default(),
    );

    assert_eq!(metadata_error_code(&response), "pane_not_found");
}

#[test]
fn api_pane_swap_explicit_source_and_target_preserves_focus_and_returns_layout() {
    let mut app = app_with_linked_worktree();
    let source = app.state.workspaces[0].tabs[0].root_pane;
    let target = app.state.workspaces[0].test_split(ratatui::layout::Direction::Horizontal);
    app.state.workspaces[0].tabs[0].layout.focus_pane(source);
    crate::ui::compute_view_with_runtime_registry(
        &mut app.state,
        &crate::terminal::TerminalRuntimeRegistry::new(),
        ratatui::layout::Rect::new(0, 0, 100, 20),
    );
    let source_public = app.public_pane_id(0, source).unwrap();
    let target_public = app.public_pane_id(0, target).unwrap();

    let response = app.handle_pane_swap(
        "req".into(),
        PaneSwapParams {
            source_pane_id: Some(source_public.clone()),
            target_pane_id: Some(target_public.clone()),
            ..PaneSwapParams::default()
        },
    );

    let success: SuccessResponse = serde_json::from_str(&response).unwrap();
    let ResponseResult::PaneSwap { swap } = success.result else {
        panic!("expected pane swap response");
    };
    assert!(swap.changed);
    assert_eq!(swap.reason, None);
    assert_eq!(swap.source_pane_id, source_public);
    assert_eq!(swap.target_pane_id, Some(target_public));
    assert_eq!(swap.focused_pane_id, swap.source_pane_id);
    assert_eq!(swap.layout.focused_pane_id, swap.source_pane_id);
    assert_eq!(swap.layout.panes.len(), 2);
    assert_eq!(app.state.workspaces[0].focused_pane_id(), Some(source));
}

#[test]
fn api_pane_swap_direction_no_neighbor_returns_unchanged_layout() {
    let mut app = app_with_linked_worktree();
    let source = app.state.workspaces[0].tabs[0].root_pane;
    app.state.workspaces[0].tabs[0].layout.focus_pane(source);
    crate::ui::compute_view_with_runtime_registry(
        &mut app.state,
        &crate::terminal::TerminalRuntimeRegistry::new(),
        ratatui::layout::Rect::new(0, 0, 100, 20),
    );
    let source_public = app.public_pane_id(0, source).unwrap();

    let response = app.handle_pane_swap(
        "req".into(),
        PaneSwapParams {
            pane_id: Some(source_public.clone()),
            direction: Some(PaneDirection::Left),
            ..PaneSwapParams::default()
        },
    );

    let success: SuccessResponse = serde_json::from_str(&response).unwrap();
    let ResponseResult::PaneSwap { swap } = success.result else {
        panic!("expected pane swap response");
    };
    assert!(!swap.changed);
    assert_eq!(swap.reason, Some(PaneSwapReason::NoNeighbor));
    assert_eq!(swap.source_pane_id, source_public);
    assert_eq!(swap.target_pane_id, None);
    assert_eq!(swap.layout.panes.len(), 1);
    assert!(app.event_hub.events_after(0).is_empty());
}

#[test]
fn api_pane_swap_explicit_missing_target_returns_not_found_noop() {
    let mut app = app_with_linked_worktree();
    let source = app.state.workspaces[0].tabs[0].root_pane;
    let source_public = app.public_pane_id(0, source).unwrap();

    let response = app.handle_pane_swap(
        "req".into(),
        PaneSwapParams {
            source_pane_id: Some(source_public.clone()),
            target_pane_id: Some("missing-pane".into()),
            ..PaneSwapParams::default()
        },
    );

    let success: SuccessResponse = serde_json::from_str(&response).unwrap();
    let ResponseResult::PaneSwap { swap } = success.result else {
        panic!("expected pane swap response");
    };
    assert!(!swap.changed);
    assert_eq!(swap.reason, Some(PaneSwapReason::NotFound));
    assert_eq!(swap.source_pane_id, source_public);
    assert_eq!(swap.target_pane_id, Some("missing-pane".into()));
    assert_eq!(swap.layout.panes.len(), 1);
}

#[test]
fn api_pane_swap_explicit_missing_source_returns_not_found_noop() {
    let mut app = app_with_linked_worktree();
    let target = app.state.workspaces[0].tabs[0].root_pane;
    let target_public = app.public_pane_id(0, target).unwrap();

    let response = app.handle_pane_swap(
        "req".into(),
        PaneSwapParams {
            source_pane_id: Some("missing-pane".into()),
            target_pane_id: Some(target_public.clone()),
            ..PaneSwapParams::default()
        },
    );

    let success: SuccessResponse = serde_json::from_str(&response).unwrap();
    let ResponseResult::PaneSwap { swap } = success.result else {
        panic!("expected pane swap response");
    };
    assert!(!swap.changed);
    assert_eq!(swap.reason, Some(PaneSwapReason::NotFound));
    assert_eq!(swap.source_pane_id, "missing-pane");
    assert_eq!(swap.target_pane_id, Some(target_public));
    assert_eq!(swap.layout.panes.len(), 1);
}

#[test]
fn api_pane_swap_explicit_cross_workspace_preserves_target_id() {
    let mut app = app_with_linked_worktree();
    app.state.workspaces.push(Workspace::test_new("other"));
    let source = app.state.workspaces[0].tabs[0].root_pane;
    let target = app.state.workspaces[1].tabs[0].root_pane;
    let source_public = app.public_pane_id(0, source).unwrap();
    let target_public = app.public_pane_id(1, target).unwrap();

    let response = app.handle_pane_swap(
        "req".into(),
        PaneSwapParams {
            source_pane_id: Some(source_public.clone()),
            target_pane_id: Some(target_public.clone()),
            ..PaneSwapParams::default()
        },
    );

    let success: SuccessResponse = serde_json::from_str(&response).unwrap();
    let ResponseResult::PaneSwap { swap } = success.result else {
        panic!("expected pane swap response");
    };
    assert!(!swap.changed);
    assert_eq!(swap.reason, Some(PaneSwapReason::CrossTab));
    assert_eq!(swap.source_pane_id, source_public);
    assert_eq!(swap.target_pane_id, Some(target_public));
    assert_eq!(swap.layout.workspace_id, app.public_workspace_id(0));
}

#[test]
fn api_pane_move_to_existing_tab_preserves_internal_pane_and_terminal() {
    let mut app = app_with_linked_worktree();
    let source = app.state.workspaces[0].tabs[0].root_pane;
    let source_terminal = app.state.workspaces[0].tabs[0]
        .terminal_id(source)
        .unwrap()
        .clone();
    let target_tab = app.state.workspaces[0].test_add_tab(Some("target"));
    let target = app.state.workspaces[0].tabs[target_tab].root_pane;
    seed_terminal_states(&mut app);
    let source_public = app.public_pane_id(0, source).unwrap();
    let source_tab_public = app.public_tab_id(0, 0).unwrap();
    let target_public = app.public_pane_id(0, target).unwrap();
    let target_tab_public = app.public_tab_id(0, target_tab).unwrap();

    let response = app.handle_pane_move(
        "req".into(),
        PaneMoveParams {
            pane_id: source_public.clone(),
            destination: PaneMoveDestination::Tab {
                tab_id: target_tab_public.clone(),
                target_pane_id: Some(target_public),
                split: SplitDirection::Right,
                ratio: Some(0.25),
            },
            focus: true,
        },
    );

    let success: SuccessResponse = serde_json::from_str(&response).unwrap();
    let ResponseResult::PaneMove { move_result } = success.result else {
        panic!("expected pane move response");
    };
    assert!(move_result.changed);
    assert_eq!(move_result.reason, None);
    assert_eq!(move_result.previous_pane_id, source_public);
    assert_eq!(move_result.previous_tab_id, source_tab_public);
    assert_eq!(move_result.pane.pane_id, move_result.previous_pane_id);
    assert_eq!(move_result.pane.tab_id, target_tab_public);
    assert_eq!(move_result.pane.terminal_id, source_terminal.to_string());
    assert_eq!(move_result.closed_tab_id, Some(source_tab_public));
    assert_eq!(move_result.closed_workspace_id, None);
    assert_eq!(move_result.target_layout.panes.len(), 2);
    assert_eq!(app.state.workspaces[0].tabs.len(), 1);
    assert_eq!(app.state.workspaces[0].tabs[0].layout.focused(), source);
    assert_eq!(
        app.state.workspaces[0].tabs[0].terminal_id(source),
        Some(&source_terminal)
    );
}
#[test]
fn api_pane_move_to_existing_tab_across_workspace_reassigns_public_pane_id() {
    let mut app = app_with_linked_worktree();
    app.state.workspaces.push(Workspace::test_new("other"));
    let source = app.state.workspaces[0].tabs[0].root_pane;
    let source_terminal = app.state.workspaces[0].tabs[0]
        .terminal_id(source)
        .unwrap()
        .clone();
    let target = app.state.workspaces[1].tabs[0].root_pane;
    seed_terminal_states(&mut app);
    app.state
        .terminals
        .get_mut(&source_terminal)
        .unwrap()
        .set_detected_state(Some(Agent::Pi), AgentState::Idle);
    let previous_pane_id = app.public_pane_id(0, source).unwrap();
    let previous_workspace_id = app.public_workspace_id(0);
    let target_workspace_id = app.public_workspace_id(1);
    let target_tab_id = app.public_tab_id(1, 0).unwrap();
    let target_pane_id = app.public_pane_id(1, target).unwrap();

    let response = app.handle_pane_move(
        "req".into(),
        PaneMoveParams {
            pane_id: previous_pane_id.clone(),
            destination: PaneMoveDestination::Tab {
                tab_id: target_tab_id.clone(),
                target_pane_id: Some(target_pane_id),
                split: SplitDirection::Down,
                ratio: None,
            },
            focus: false,
        },
    );

    let success: SuccessResponse = serde_json::from_str(&response).unwrap();
    let ResponseResult::PaneMove { move_result } = success.result else {
        panic!("expected pane move response");
    };
    assert!(move_result.changed);
    assert_eq!(move_result.previous_pane_id, previous_pane_id);
    assert_eq!(move_result.previous_workspace_id, previous_workspace_id);
    assert_eq!(move_result.closed_workspace_id, Some(previous_workspace_id));
    assert_ne!(move_result.pane.pane_id, move_result.previous_pane_id);
    assert!(move_result
        .pane
        .pane_id
        .starts_with(&format!("{target_workspace_id}:p")));
    assert_eq!(move_result.pane.workspace_id, target_workspace_id);
    assert_eq!(move_result.pane.tab_id, target_tab_id);
    assert_eq!(move_result.pane.terminal_id, source_terminal.to_string());
    assert_eq!(app.state.workspaces.len(), 1);
    assert_eq!(
        app.state.workspaces[0].tabs[0].terminal_id(source),
        Some(&source_terminal)
    );
    assert_eq!(app.parse_pane_id(&previous_pane_id), Some((0, source)));
    assert!(matches!(
        app.resolve_agent_target(&previous_pane_id),
        Err(crate::app::terminal_targets::TerminalTargetError::NotFound { .. })
    ));
    assert!(app.resolve_agent_target(&move_result.pane.pane_id).is_ok());
}

#[test]
fn api_pane_move_legacy_target_tab_id_survives_source_workspace_removal() {
    let mut app = app_with_linked_worktree();
    app.state.workspaces.push(Workspace::test_new("other"));
    let source = app.state.workspaces[0].tabs[0].root_pane;
    let source_terminal = app.state.workspaces[0].tabs[0]
        .terminal_id(source)
        .unwrap()
        .clone();
    let target = app.state.workspaces[1].tabs[0].root_pane;
    seed_terminal_states(&mut app);
    let source_workspace_id = app.public_workspace_id(0);
    let target_workspace_id = app.public_workspace_id(1);
    let target_tab_id = app.public_tab_id(1, 0).unwrap();
    let source_public = app.public_pane_id(0, source).unwrap();
    let target_public = app.public_pane_id(1, target).unwrap();

    let response = app.handle_pane_move(
        "req".into(),
        PaneMoveParams {
            pane_id: source_public,
            destination: PaneMoveDestination::Tab {
                tab_id: "t_2_1".into(),
                target_pane_id: Some(target_public),
                split: SplitDirection::Right,
                ratio: None,
            },
            focus: true,
        },
    );

    let success: SuccessResponse = serde_json::from_str(&response).unwrap();
    let ResponseResult::PaneMove { move_result } = success.result else {
        panic!("expected pane move response");
    };
    assert!(move_result.changed);
    assert_eq!(app.state.workspaces.len(), 1);
    assert_eq!(move_result.closed_workspace_id, Some(source_workspace_id));
    assert_eq!(move_result.pane.workspace_id, target_workspace_id);
    assert_eq!(move_result.pane.tab_id, target_tab_id);
    assert_eq!(move_result.pane.terminal_id, source_terminal.to_string());
    assert_eq!(
        app.state.workspaces[0].tabs[0].terminal_id(source),
        Some(&source_terminal)
    );
}

#[test]
fn api_pane_move_to_new_tab_creates_tab_without_spawning_terminal() {
    let mut app = app_with_linked_worktree();
    let source = app.state.workspaces[0].tabs[0].root_pane;
    let right = app.state.workspaces[0].test_split(ratatui::layout::Direction::Horizontal);
    let source_terminal = app.state.workspaces[0].tabs[0]
        .terminal_id(source)
        .unwrap()
        .clone();
    seed_terminal_states(&mut app);
    let source_public = app.public_pane_id(0, source).unwrap();

    let response = app.handle_pane_move(
        "req".into(),
        PaneMoveParams {
            pane_id: source_public.clone(),
            destination: PaneMoveDestination::NewTab {
                workspace_id: None,
                label: Some("moved".into()),
            },
            focus: true,
        },
    );

    let success: SuccessResponse = serde_json::from_str(&response).unwrap();
    let ResponseResult::PaneMove { move_result } = success.result else {
        panic!("expected pane move response");
    };
    assert!(move_result.changed);
    assert_eq!(
        move_result
            .created_tab
            .as_ref()
            .map(|tab| tab.label.as_str()),
        Some("moved")
    );
    assert_eq!(
        move_result.created_tab.as_ref().map(|tab| tab.focused),
        Some(true)
    );
    assert_eq!(move_result.closed_tab_id, None);
    assert_eq!(move_result.pane.pane_id, source_public);
    assert_eq!(move_result.pane.terminal_id, source_terminal.to_string());
    assert_eq!(app.state.workspaces[0].tabs.len(), 2);
    assert!(app.state.workspaces[0].tabs[0].terminal_id(right).is_some());
    assert_eq!(
        app.state.workspaces[0].tabs[1].terminal_id(source),
        Some(&source_terminal)
    );
    let envelopes = app.event_hub.events_after(0);
    let events: Vec<_> = envelopes
        .iter()
        .map(|(_, envelope)| envelope.event)
        .collect();
    assert_eq!(
        events,
        vec![
            EventKind::TabCreated,
            EventKind::PaneMoved,
            EventKind::LayoutUpdated,
            EventKind::LayoutUpdated,
        ]
    );
    match &envelopes[0].1.data {
        EventData::TabCreated { tab } => assert!(tab.focused),
        other => panic!("expected tab created event, got {other:?}"),
    }
    assert!(matches!(
        &envelopes[2].1.data,
        EventData::LayoutUpdated { layout }
            if layout.tab_id == app.public_tab_id(0, 0).unwrap()
    ));
    assert!(matches!(
        &envelopes[3].1.data,
        EventData::LayoutUpdated { layout }
            if layout.tab_id == app.public_tab_id(0, 1).unwrap()
    ));
}

#[test]
fn api_pane_move_only_pane_to_new_tab_uses_app_render_handles() {
    let mut app = app_with_linked_worktree();
    let source = app.state.workspaces[0].tabs[0].root_pane;
    seed_terminal_states(&mut app);
    let source_public = app.public_pane_id(0, source).unwrap();

    let response = app.handle_pane_move(
        "req".into(),
        PaneMoveParams {
            pane_id: source_public,
            destination: PaneMoveDestination::NewTab {
                workspace_id: None,
                label: Some("moved".into()),
            },
            focus: true,
        },
    );

    let success: SuccessResponse = serde_json::from_str(&response).unwrap();
    let ResponseResult::PaneMove { move_result } = success.result else {
        panic!("expected pane move response");
    };
    assert!(move_result.changed);
    assert!(std::sync::Arc::ptr_eq(
        &app.state.workspaces[0].tabs[0].render_notify,
        &app.render_notify
    ));
    assert!(std::sync::Arc::ptr_eq(
        &app.state.workspaces[0].tabs[0].render_dirty,
        &app.render_dirty
    ));
}

#[test]
fn api_pane_move_to_new_workspace_closes_empty_source_workspace() {
    let mut app = app_with_linked_worktree();
    let source = app.state.workspaces[0].tabs[0].root_pane;
    let source_terminal = app.state.workspaces[0].tabs[0]
        .terminal_id(source)
        .unwrap()
        .clone();
    seed_terminal_states(&mut app);
    let source_public = app.public_pane_id(0, source).unwrap();
    let source_workspace = app.public_workspace_id(0);

    let response = app.handle_pane_move(
        "req".into(),
        PaneMoveParams {
            pane_id: source_public.clone(),
            destination: PaneMoveDestination::NewWorkspace {
                label: Some("promoted".into()),
                tab_label: Some("main".into()),
            },
            focus: true,
        },
    );

    let success: SuccessResponse = serde_json::from_str(&response).unwrap();
    let ResponseResult::PaneMove { move_result } = success.result else {
        panic!("expected pane move response");
    };
    assert!(move_result.changed);
    assert_eq!(move_result.closed_workspace_id, Some(source_workspace));
    assert_eq!(
        move_result
            .created_workspace
            .as_ref()
            .map(|ws| ws.label.as_str()),
        Some("promoted")
    );
    assert_eq!(
        move_result.created_workspace.as_ref().map(|ws| ws.focused),
        Some(true)
    );
    assert_eq!(
        move_result
            .created_tab
            .as_ref()
            .map(|tab| tab.label.as_str()),
        Some("main")
    );
    assert_eq!(
        move_result.created_tab.as_ref().map(|tab| tab.focused),
        Some(true)
    );
    assert_ne!(move_result.pane.pane_id, source_public);
    assert_eq!(move_result.pane.terminal_id, source_terminal.to_string());
    assert_eq!(app.state.workspaces.len(), 1);
    assert_eq!(
        app.state.workspaces[0].tabs[0].terminal_id(source),
        Some(&source_terminal)
    );
    assert!(std::sync::Arc::ptr_eq(
        &app.state.workspaces[0].tabs[0].render_notify,
        &app.render_notify
    ));
    assert!(std::sync::Arc::ptr_eq(
        &app.state.workspaces[0].tabs[0].render_dirty,
        &app.render_dirty
    ));
    let envelopes = app.event_hub.events_after(0);
    let events: Vec<_> = envelopes
        .iter()
        .map(|(_, envelope)| envelope.event)
        .collect();
    assert_eq!(
        events,
        vec![
            EventKind::TabClosed,
            EventKind::WorkspaceClosed,
            EventKind::WorkspaceCreated,
            EventKind::TabCreated,
            EventKind::PaneMoved,
            EventKind::LayoutUpdated,
        ]
    );
    match &envelopes[2].1.data {
        EventData::WorkspaceCreated { workspace } => assert!(workspace.focused),
        other => panic!("expected workspace created event, got {other:?}"),
    }
    match &envelopes[3].1.data {
        EventData::TabCreated { tab } => assert!(tab.focused),
        other => panic!("expected tab created event, got {other:?}"),
    }
    match &envelopes[5].1.data {
        EventData::LayoutUpdated { layout } => assert_eq!(
            layout.tab_id,
            app.public_tab_id(0, 0)
                .expect("created workspace should have a first tab")
        ),
        other => panic!("expected layout updated event, got {other:?}"),
    }
}

#[test]
fn api_pane_move_same_tab_returns_same_tab_noop() {
    let mut app = app_with_linked_worktree();
    let source = app.state.workspaces[0].tabs[0].root_pane;
    seed_terminal_states(&mut app);
    let source_public = app.public_pane_id(0, source).unwrap();
    let source_tab = app.public_tab_id(0, 0).unwrap();

    let response = app.handle_pane_move(
        "req".into(),
        PaneMoveParams {
            pane_id: source_public,
            destination: PaneMoveDestination::Tab {
                tab_id: source_tab,
                target_pane_id: None,
                split: SplitDirection::Right,
                ratio: None,
            },
            focus: true,
        },
    );

    let success: SuccessResponse = serde_json::from_str(&response).unwrap();
    let ResponseResult::PaneMove { move_result } = success.result else {
        panic!("expected pane move response");
    };
    assert!(!move_result.changed);
    assert_eq!(move_result.reason, Some(PaneMoveReason::SameTab));
    assert_eq!(app.state.workspaces[0].tabs.len(), 1);
}

#[test]
fn api_pane_move_rejects_target_pane_outside_target_tab() {
    let mut app = app_with_linked_worktree();
    let source = app.state.workspaces[0].tabs[0].root_pane;
    let target_tab = app.state.workspaces[0].test_add_tab(Some("target"));
    let other_tab = app.state.workspaces[0].test_add_tab(Some("other"));
    seed_terminal_states(&mut app);
    let source_public = app.public_pane_id(0, source).unwrap();
    let target_tab_public = app.public_tab_id(0, target_tab).unwrap();
    let wrong_target = app
        .public_pane_id(0, app.state.workspaces[0].tabs[other_tab].root_pane)
        .unwrap();

    let response = app.handle_pane_move(
        "req".into(),
        PaneMoveParams {
            pane_id: source_public,
            destination: PaneMoveDestination::Tab {
                tab_id: target_tab_public,
                target_pane_id: Some(wrong_target),
                split: SplitDirection::Right,
                ratio: None,
            },
            focus: true,
        },
    );

    let error: crate::api::schema::ErrorResponse = serde_json::from_str(&response).unwrap();
    assert_eq!(error.error.code, "target_pane_not_found");
    assert_eq!(app.state.workspaces[0].tabs.len(), 3);
}

#[test]
fn api_pane_move_existing_tab_no_focus_preserves_previous_target_focus() {
    let mut app = app_with_linked_worktree();
    let source = app.state.workspaces[0].tabs[0].root_pane;
    let target_tab = app.state.workspaces[0].test_add_tab(Some("target"));
    let previously_focused = app.state.workspaces[0].tabs[target_tab].root_pane;
    app.state.workspaces[0].active_tab = target_tab;
    let explicit_target =
        app.state.workspaces[0].test_split(ratatui::layout::Direction::Horizontal);
    app.state.workspaces[0].tabs[target_tab]
        .layout
        .focus_pane(previously_focused);
    seed_terminal_states(&mut app);
    let source_public = app.public_pane_id(0, source).unwrap();
    let target_tab_public = app.public_tab_id(0, target_tab).unwrap();
    let explicit_target_public = app.public_pane_id(0, explicit_target).unwrap();
    let previously_focused_public = app.public_pane_id(0, previously_focused).unwrap();

    let response = app.handle_pane_move(
        "req".into(),
        PaneMoveParams {
            pane_id: source_public,
            destination: PaneMoveDestination::Tab {
                tab_id: target_tab_public,
                target_pane_id: Some(explicit_target_public),
                split: SplitDirection::Right,
                ratio: None,
            },
            focus: false,
        },
    );

    let success: SuccessResponse = serde_json::from_str(&response).unwrap();
    let ResponseResult::PaneMove { move_result } = success.result else {
        panic!("expected pane move response");
    };
    assert!(move_result.changed);
    assert_eq!(move_result.focused_pane_id, previously_focused_public);
    assert_eq!(
        app.state.workspaces[0].tabs[0].layout.focused(),
        previously_focused
    );
}

#[test]
fn api_pane_move_recovery_restores_removed_source_workspace() {
    let mut app = app_with_linked_worktree();
    let source = app.state.workspaces[0].tabs[0].root_pane;
    let source_terminal = app.state.workspaces[0].tabs[0]
        .terminal_id(source)
        .unwrap()
        .clone();
    let previous_workspace_id = app.public_workspace_id(0);
    let context = PaneMoveRecoveryContext {
        source_ws_idx: 0,
        previous_workspace_id: previous_workspace_id.clone(),
        previous_workspace_label: app.state.workspaces[0].custom_name.clone(),
        previous_tab_label: app.state.workspaces[0].tabs[0].custom_name.clone(),
        previous_worktree_space: app.state.workspaces[0].worktree_space.clone(),
        identity_cwd: app.state.workspaces[0].identity_cwd.clone(),
    };
    let taken = app.state.workspaces[0]
        .take_pane_for_move(source)
        .expect("source pane should be movable");
    app.state.workspaces.remove(0);
    app.state.active = None;
    app.state.selected = 0;

    app.recover_failed_pane_move(context, taken.moved);

    assert_eq!(app.state.workspaces.len(), 1);
    assert_eq!(app.state.workspaces[0].id, previous_workspace_id);
    assert_eq!(
        app.state.workspaces[0].tabs[0].terminal_id(source),
        Some(&source_terminal)
    );
    assert_eq!(
        app.parse_pane_id(&format!("{previous_workspace_id}:p1")),
        Some((0, source))
    );
}

#[test]
fn api_pane_move_to_zoomed_target_returns_target_layout() {
    let mut app = app_with_linked_worktree();
    let source = app.state.workspaces[0].tabs[0].root_pane;
    let target_tab = app.state.workspaces[0].test_add_tab(Some("target"));
    let target = app.state.workspaces[0].tabs[target_tab].root_pane;
    app.state.workspaces[0].tabs[target_tab].zoomed = true;
    seed_terminal_states(&mut app);
    let source_public = app.public_pane_id(0, source).unwrap();
    let target_tab_public = app.public_tab_id(0, target_tab).unwrap();
    let target_public = app.public_pane_id(0, target).unwrap();

    let response = app.handle_pane_move(
        "req".into(),
        PaneMoveParams {
            pane_id: source_public,
            destination: PaneMoveDestination::Tab {
                tab_id: target_tab_public.clone(),
                target_pane_id: Some(target_public),
                split: SplitDirection::Right,
                ratio: None,
            },
            focus: true,
        },
    );

    let success: SuccessResponse = serde_json::from_str(&response).unwrap();
    let ResponseResult::PaneMove { move_result } = success.result else {
        panic!("expected pane move response");
    };
    assert!(!move_result.changed);
    assert_eq!(move_result.reason, Some(PaneMoveReason::ZoomedTab));
    assert_eq!(move_result.target_layout.tab_id, target_tab_public);
    assert_eq!(
        move_result
            .source_layout
            .as_ref()
            .map(|layout| layout.tab_id.as_str()),
        app.public_tab_id(0, 0).as_deref()
    );
}

#[test]
fn api_pane_zoom_current_toggles_zoom() {
    let mut app = app_with_linked_worktree();
    app.state.active = Some(0);
    app.state.selected = 0;
    let root = app.state.workspaces[0].tabs[0].root_pane;
    let _right = app.state.workspaces[0].test_split(ratatui::layout::Direction::Horizontal);
    app.state.workspaces[0].tabs[0].layout.focus_pane(root);
    let root_public = app.public_pane_id(0, root).unwrap();

    let response = app.handle_pane_zoom("req".into(), PaneZoomParams::default());

    let success: SuccessResponse = serde_json::from_str(&response).unwrap();
    let ResponseResult::PaneZoom { zoom } = success.result else {
        panic!("expected pane zoom response");
    };
    assert!(zoom.changed);
    assert!(zoom.zoom_changed);
    assert!(!zoom.focus_changed);
    assert_eq!(zoom.reason, None);
    assert_eq!(zoom.pane_id, root_public);
    assert_eq!(zoom.focused_pane_id, zoom.pane_id);
    assert!(zoom.zoomed);
    assert!(zoom.layout.zoomed);
    assert!(matches!(
        &app.event_hub.events_after(0).last().expect("layout event").1.data,
        EventData::LayoutUpdated { layout }
            if layout.tab_id == app.public_tab_id(0, 0).unwrap() && layout.zoomed
    ));

    let response = app.handle_pane_zoom("req".into(), PaneZoomParams::default());
    let success: SuccessResponse = serde_json::from_str(&response).unwrap();
    let ResponseResult::PaneZoom { zoom } = success.result else {
        panic!("expected pane zoom response");
    };
    assert!(zoom.changed);
    assert!(zoom.zoom_changed);
    assert!(!zoom.focus_changed);
    assert!(!zoom.zoomed);
    assert!(!zoom.layout.zoomed);
    assert!(matches!(
        &app.event_hub.events_after(0).last().expect("layout event").1.data,
        EventData::LayoutUpdated { layout }
            if layout.tab_id == app.public_tab_id(0, 0).unwrap() && !layout.zoomed
    ));
}

#[test]
fn api_pane_zoom_single_pane_returns_noop() {
    let mut app = app_with_linked_worktree();
    app.state.active = Some(0);
    app.state.selected = 0;
    let root = app.state.workspaces[0].tabs[0].root_pane;
    let root_public = app.public_pane_id(0, root).unwrap();

    let response = app.handle_pane_zoom(
        "req".into(),
        PaneZoomParams {
            pane_id: Some(root_public.clone()),
            mode: PaneZoomMode::Toggle,
        },
    );

    let success: SuccessResponse = serde_json::from_str(&response).unwrap();
    let ResponseResult::PaneZoom { zoom } = success.result else {
        panic!("expected pane zoom response");
    };
    assert!(!zoom.changed);
    assert!(!zoom.zoom_changed);
    assert!(!zoom.focus_changed);
    assert_eq!(zoom.reason, Some(PaneZoomReason::SinglePane));
    assert_eq!(zoom.pane_id, root_public);
    assert!(!zoom.zoomed);
    assert!(!app.state.workspaces[0].tabs[0].zoomed);
}

#[test]
fn api_pane_zoom_on_and_off_are_idempotent() {
    let mut app = app_with_linked_worktree();
    app.state.active = Some(0);
    app.state.selected = 0;
    let root = app.state.workspaces[0].tabs[0].root_pane;
    let _right = app.state.workspaces[0].test_split(ratatui::layout::Direction::Horizontal);
    app.state.workspaces[0].tabs[0].layout.focus_pane(root);
    let root_public = app.public_pane_id(0, root).unwrap();

    let response = app.handle_pane_zoom(
        "req".into(),
        PaneZoomParams {
            pane_id: Some(root_public.clone()),
            mode: PaneZoomMode::On,
        },
    );
    let success: SuccessResponse = serde_json::from_str(&response).unwrap();
    let ResponseResult::PaneZoom { zoom } = success.result else {
        panic!("expected pane zoom response");
    };
    assert!(zoom.changed);
    assert!(zoom.zoom_changed);
    assert!(!zoom.focus_changed);
    assert!(zoom.zoomed);

    let response = app.handle_pane_zoom(
        "req".into(),
        PaneZoomParams {
            pane_id: Some(root_public.clone()),
            mode: PaneZoomMode::On,
        },
    );
    let success: SuccessResponse = serde_json::from_str(&response).unwrap();
    let ResponseResult::PaneZoom { zoom } = success.result else {
        panic!("expected pane zoom response");
    };
    assert!(!zoom.changed);
    assert!(!zoom.zoom_changed);
    assert!(!zoom.focus_changed);
    assert_eq!(zoom.reason, Some(PaneZoomReason::AlreadyZoomed));
    assert!(zoom.zoomed);

    let response = app.handle_pane_zoom(
        "req".into(),
        PaneZoomParams {
            pane_id: Some(root_public),
            mode: PaneZoomMode::Off,
        },
    );
    let success: SuccessResponse = serde_json::from_str(&response).unwrap();
    let ResponseResult::PaneZoom { zoom } = success.result else {
        panic!("expected pane zoom response");
    };
    assert!(zoom.changed);
    assert!(zoom.zoom_changed);
    assert!(!zoom.focus_changed);
    assert!(!zoom.zoomed);

    let response = app.handle_pane_zoom(
        "req".into(),
        PaneZoomParams {
            pane_id: None,
            mode: PaneZoomMode::Off,
        },
    );
    let success: SuccessResponse = serde_json::from_str(&response).unwrap();
    let ResponseResult::PaneZoom { zoom } = success.result else {
        panic!("expected pane zoom response");
    };
    assert!(!zoom.changed);
    assert!(!zoom.zoom_changed);
    assert!(!zoom.focus_changed);
    assert_eq!(zoom.reason, Some(PaneZoomReason::AlreadyUnzoomed));
    assert!(!zoom.zoomed);
}

#[test]
fn api_pane_zoom_idempotent_mode_reports_focus_change() {
    let mut app = app_with_linked_worktree();
    app.state.active = Some(0);
    app.state.selected = 0;
    let root = app.state.workspaces[0].tabs[0].root_pane;
    let right = app.state.workspaces[0].test_split(ratatui::layout::Direction::Horizontal);
    app.state.workspaces[0].tabs[0].layout.focus_pane(root);
    app.state.workspaces[0].tabs[0].zoomed = true;
    let right_public = app.public_pane_id(0, right).unwrap();

    let response = app.handle_pane_zoom(
        "req".into(),
        PaneZoomParams {
            pane_id: Some(right_public),
            mode: PaneZoomMode::On,
        },
    );

    let success: SuccessResponse = serde_json::from_str(&response).unwrap();
    let ResponseResult::PaneZoom { zoom } = success.result else {
        panic!("expected pane zoom response");
    };
    assert!(zoom.changed);
    assert!(!zoom.zoom_changed);
    assert!(zoom.focus_changed);
    assert_eq!(zoom.reason, Some(PaneZoomReason::AlreadyZoomed));
    assert!(zoom.zoomed);
    assert_eq!(app.state.workspaces[0].focused_pane_id(), Some(right));
    assert!(matches!(
        &app.event_hub.events_after(0).last().expect("layout event").1.data,
        EventData::LayoutUpdated { layout }
            if layout.focused_pane_id == app.public_pane_id(0, right).unwrap()
    ));
}

#[test]
fn api_pane_zoom_params_serialize_modes() {
    let request = crate::api::schema::Request {
        id: "req".into(),
        method: crate::api::schema::Method::PaneZoom(PaneZoomParams {
            pane_id: Some("issue-1".into()),
            mode: PaneZoomMode::On,
        }),
    };

    let encoded = serde_json::to_string(&request).unwrap();
    assert!(encoded.contains("\"method\":\"pane.zoom\""));
    assert!(encoded.contains("\"mode\":\"on\""));

    let decoded: crate::api::schema::Request = serde_json::from_str(&encoded).unwrap();
    let crate::api::schema::Method::PaneZoom(params) = decoded.method else {
        panic!("expected pane zoom request");
    };
    assert_eq!(params.pane_id, Some("issue-1".into()));
    assert_eq!(params.mode, PaneZoomMode::On);
}

#[test]
fn api_pane_layout_returns_public_ids_rects_and_splits() {
    let mut app = app_with_linked_worktree();
    let root = app.state.workspaces[0].tabs[0].root_pane;
    let right = app.state.workspaces[0].test_split(ratatui::layout::Direction::Horizontal);
    app.state.workspaces[0].tabs[0].layout.focus_pane(root);
    crate::ui::compute_view_with_runtime_registry(
        &mut app.state,
        &crate::terminal::TerminalRuntimeRegistry::new(),
        ratatui::layout::Rect::new(0, 0, 100, 20),
    );
    let root_public = app.public_pane_id(0, root).unwrap();
    let right_public = app.public_pane_id(0, right).unwrap();

    let response = app.handle_pane_layout(
        "req".into(),
        crate::api::schema::PaneLayoutParams {
            pane_id: Some(root_public.clone()),
        },
    );

    let success: SuccessResponse = serde_json::from_str(&response).unwrap();
    let ResponseResult::PaneLayout { layout } = success.result else {
        panic!("expected pane layout response");
    };
    assert_eq!(layout.focused_pane_id, root_public);
    assert!(layout.panes.iter().any(|pane| pane.pane_id == root_public));
    assert!(layout.panes.iter().any(|pane| pane.pane_id == right_public));
    assert_eq!(layout.splits.len(), 1);
    assert_eq!(
        layout.splits[0].direction,
        crate::api::schema::SplitDirection::Right
    );
}

#[test]
fn api_pane_neighbor_returns_directional_neighbor_public_id() {
    let mut app = app_with_linked_worktree();
    let root = app.state.workspaces[0].tabs[0].root_pane;
    let right = app.state.workspaces[0].test_split(ratatui::layout::Direction::Horizontal);
    app.state.workspaces[0].tabs[0].layout.focus_pane(root);
    crate::ui::compute_view_with_runtime_registry(
        &mut app.state,
        &crate::terminal::TerminalRuntimeRegistry::new(),
        ratatui::layout::Rect::new(0, 0, 100, 20),
    );
    let root_public = app.public_pane_id(0, root).unwrap();
    let right_public = app.public_pane_id(0, right).unwrap();

    let response = app.handle_pane_neighbor(
        "req".into(),
        crate::api::schema::PaneNeighborParams {
            pane_id: Some(root_public.clone()),
            direction: PaneDirection::Right,
        },
    );

    let success: SuccessResponse = serde_json::from_str(&response).unwrap();
    let ResponseResult::PaneNeighbor { neighbor } = success.result else {
        panic!("expected pane neighbor response");
    };
    assert_eq!(neighbor.pane_id, root_public);
    assert_eq!(neighbor.direction, PaneDirection::Right);
    assert_eq!(neighbor.neighbor_pane_id, Some(right_public));
}

#[test]
fn api_pane_edges_reports_physical_layout_edges() {
    let mut app = app_with_linked_worktree();
    let root = app.state.workspaces[0].tabs[0].root_pane;
    let right = app.state.workspaces[0].test_split(ratatui::layout::Direction::Horizontal);
    app.state.workspaces[0].tabs[0].layout.focus_pane(root);
    crate::ui::compute_view_with_runtime_registry(
        &mut app.state,
        &crate::terminal::TerminalRuntimeRegistry::new(),
        ratatui::layout::Rect::new(0, 0, 100, 20),
    );
    let right_public = app.public_pane_id(0, right).unwrap();

    let response = app.handle_pane_edges(
        "req".into(),
        crate::api::schema::PaneEdgesParams {
            pane_id: Some(right_public.clone()),
        },
    );

    let success: SuccessResponse = serde_json::from_str(&response).unwrap();
    let ResponseResult::PaneEdges { edges } = success.result else {
        panic!("expected pane edges response");
    };
    assert_eq!(edges.pane_id, right_public);
    assert!(!edges.left);
    assert!(edges.right);
    assert!(edges.up);
    assert!(edges.down);
}

#[test]
fn api_pane_resize_changes_target_ratio_without_changing_focus() {
    let mut app = app_with_linked_worktree();
    let root = app.state.workspaces[0].tabs[0].root_pane;
    let right = app.state.workspaces[0].test_split(ratatui::layout::Direction::Horizontal);
    app.state.workspaces[0].tabs[0].layout.focus_pane(right);
    crate::ui::compute_view_with_runtime_registry(
        &mut app.state,
        &crate::terminal::TerminalRuntimeRegistry::new(),
        ratatui::layout::Rect::new(0, 0, 100, 20),
    );
    let root_public = app.public_pane_id(0, root).unwrap();
    let right_public = app.public_pane_id(0, right).unwrap();

    let response = app.handle_pane_resize(
        "req".into(),
        crate::api::schema::PaneResizeParams {
            pane_id: Some(root_public.clone()),
            direction: PaneDirection::Right,
            amount: Some(0.1),
        },
    );

    let success: SuccessResponse = serde_json::from_str(&response).unwrap();
    let ResponseResult::PaneResize { resize } = success.result else {
        panic!("expected pane resize response");
    };
    assert!(resize.changed);
    assert_eq!(resize.reason, None);
    assert_eq!(resize.pane_id, root_public);
    assert_eq!(resize.focused_pane_id, right_public);
    assert_eq!(resize.layout.focused_pane_id, right_public);
    assert!((resize.layout.splits[0].ratio - 0.6).abs() < f32::EPSILON);
    assert_eq!(app.state.workspaces[0].focused_pane_id(), Some(right));
    assert!(matches!(
        &app.event_hub.events_after(0).last().expect("layout event").1.data,
        EventData::LayoutUpdated { layout }
            if layout.tab_id == app.public_tab_id(0, 0).unwrap()
                && (layout.splits[0].ratio - 0.6).abs() < f32::EPSILON
    ));
}

#[test]
fn api_pane_focus_direction_focuses_neighbor() {
    let mut app = app_with_linked_worktree();
    let root = app.state.workspaces[0].tabs[0].root_pane;
    let right = app.state.workspaces[0].test_split(ratatui::layout::Direction::Horizontal);
    app.state.workspaces[0].tabs[0].layout.focus_pane(root);
    crate::ui::compute_view_with_runtime_registry(
        &mut app.state,
        &crate::terminal::TerminalRuntimeRegistry::new(),
        ratatui::layout::Rect::new(0, 0, 100, 20),
    );
    let root_public = app.public_pane_id(0, root).unwrap();
    let right_public = app.public_pane_id(0, right).unwrap();

    let response = app.handle_pane_focus_direction(
        "req".into(),
        crate::api::schema::PaneFocusDirectionParams {
            pane_id: Some(root_public.clone()),
            direction: PaneDirection::Right,
        },
    );

    let success: SuccessResponse = serde_json::from_str(&response).unwrap();
    let ResponseResult::PaneFocusDirection { focus } = success.result else {
        panic!("expected pane focus direction response");
    };
    assert!(focus.changed);
    assert_eq!(focus.reason, None);
    assert_eq!(focus.source_pane_id, root_public);
    assert_eq!(focus.focused_pane_id, Some(right_public.clone()));
    assert_eq!(focus.layout.focused_pane_id, right_public);
    assert_eq!(app.state.workspaces[0].focused_pane_id(), Some(right));
}

#[test]
fn api_pane_focus_focuses_direct_target_across_tabs_and_workspaces() {
    let mut app = app_with_linked_worktree();
    app.state.workspaces.push(Workspace::test_new("other"));
    let target_tab_idx = app.state.workspaces[1].test_add_tab(Some("target"));
    app.state.workspaces[1].switch_tab(target_tab_idx);
    let target_pane = app.state.workspaces[1].tabs[target_tab_idx].root_pane;
    app.state.ensure_test_terminals();
    let target_public = app.public_pane_id(1, target_pane).unwrap();
    app.state.switch_workspace(0);
    assert_eq!(app.state.active, Some(0));

    let response = app.handle_pane_focus(
        "req".into(),
        crate::api::schema::PaneTarget {
            pane_id: target_public.clone(),
        },
    );

    let success: SuccessResponse = serde_json::from_str(&response).unwrap();
    let ResponseResult::PaneInfo { pane } = success.result else {
        panic!("expected pane info response");
    };
    assert_eq!(pane.pane_id, target_public);
    assert_eq!(app.state.active, Some(1));
    assert_eq!(app.state.workspaces[1].active_tab, target_tab_idx);
    assert_eq!(app.state.workspaces[1].focused_pane_id(), Some(target_pane));
    assert_eq!(app.state.mode, Mode::Terminal);
}

#[test]
fn api_pane_focus_marks_already_focused_done_pane_seen() {
    let mut app = app_with_linked_worktree();
    app.state.active = Some(0);
    app.state.selected = 0;
    app.state.outer_terminal_focus = Some(false);

    let pane_id = app.state.workspaces[0].tabs[0].root_pane;
    let terminal_id = app.state.workspaces[0].tabs[0].panes[&pane_id]
        .attached_terminal_id
        .clone();
    app.state.terminals.get_mut(&terminal_id).unwrap().state = crate::detect::AgentState::Idle;
    app.state.workspaces[0].tabs[0]
        .panes
        .get_mut(&pane_id)
        .unwrap()
        .seen = false;
    app.state.workspaces[0].tabs[0].layout.focus_pane(pane_id);

    let public_pane_id = app.public_pane_id(0, pane_id).unwrap();
    let response = app.handle_pane_focus(
        "req".into(),
        PaneTarget {
            pane_id: public_pane_id,
        },
    );

    let success: SuccessResponse = serde_json::from_str(&response).unwrap();
    let ResponseResult::PaneInfo { pane } = success.result else {
        panic!("expected pane info response");
    };
    assert_eq!(pane.agent_status, crate::api::schema::AgentStatus::Idle);
}

#[test]
fn api_pane_focus_rejects_invalid_pane_id() {
    let mut app = app_with_linked_worktree();

    let response = app.handle_pane_focus(
        "req".into(),
        crate::api::schema::PaneTarget {
            pane_id: "pane_missing".into(),
        },
    );

    let error: ErrorResponse = serde_json::from_str(&response).unwrap();
    assert_eq!(error.error.code, "pane_not_found");
}

#[test]
fn api_pane_focus_direction_no_neighbor_is_noop() {
    let mut app = app_with_linked_worktree();
    let root = app.state.workspaces[0].tabs[0].root_pane;
    app.state.workspaces[0].tabs[0].layout.focus_pane(root);
    crate::ui::compute_view_with_runtime_registry(
        &mut app.state,
        &crate::terminal::TerminalRuntimeRegistry::new(),
        ratatui::layout::Rect::new(0, 0, 100, 20),
    );
    let root_public = app.public_pane_id(0, root).unwrap();

    let response = app.handle_pane_focus_direction(
        "req".into(),
        crate::api::schema::PaneFocusDirectionParams {
            pane_id: Some(root_public.clone()),
            direction: PaneDirection::Left,
        },
    );

    let success: SuccessResponse = serde_json::from_str(&response).unwrap();
    let ResponseResult::PaneFocusDirection { focus } = success.result else {
        panic!("expected pane focus direction response");
    };
    assert!(!focus.changed);
    assert_eq!(focus.reason, Some(PaneFocusDirectionReason::NoNeighbor));
    assert_eq!(focus.source_pane_id, root_public.clone());
    assert_eq!(focus.focused_pane_id, Some(root_public));
    assert_eq!(app.state.workspaces[0].focused_pane_id(), Some(root));
}

#[test]
fn pane_metadata_tokens_patch_and_clear_through_dispatcher() {
    let (mut app, pane_id) = app_with_test_workspace();
    for (tokens, expected) in [
        (
            std::collections::HashMap::from([
                ("summary".into(), Some("reviewing auth".into())),
                ("model".into(), Some("opus".into())),
            ]),
            std::collections::HashMap::from([
                ("summary".into(), "reviewing auth".into()),
                ("model".into(), "opus".into()),
            ]),
        ),
        (
            std::collections::HashMap::from([
                ("summary".into(), Some("done".into())),
                ("model".into(), None),
            ]),
            std::collections::HashMap::from([("summary".into(), "done".into())]),
        ),
    ] {
        let mut params = metadata_params(pane_id.clone());
        params.title = None;
        params.tokens = tokens;
        let response = app.handle_api_request(crate::api::schema::Request {
            id: "set".into(),
            method: crate::api::schema::Method::PaneReportMetadata(params),
        });
        let success: SuccessResponse = serde_json::from_str(&response).unwrap();
        assert_eq!(success.result, ResponseResult::Ok {});

        let response = app.handle_api_request(crate::api::schema::Request {
            id: "get".into(),
            method: crate::api::schema::Method::PaneGet(PaneTarget {
                pane_id: pane_id.clone(),
            }),
        });
        let success: SuccessResponse = serde_json::from_str(&response).unwrap();
        let ResponseResult::PaneInfo { pane } = success.result else {
            panic!("expected pane info");
        };
        assert_eq!(pane.tokens, expected);
    }
    let (_, internal_pane_id) = app.parse_pane_id(&pane_id).unwrap();
    let terminal_id = app.state.workspaces[0]
        .pane_state(internal_pane_id)
        .unwrap()
        .attached_terminal_id
        .clone();
    assert!(app.state.terminals[&terminal_id].agent_metadata.is_empty());
}

#[test]
fn pane_tokens_are_independent_from_presentation_guards() {
    let (mut app, pane_id) = app_with_test_workspace();
    let (_, internal_pane_id) = app.parse_pane_id(&pane_id).unwrap();
    let terminal_id = app.state.workspaces[0]
        .pane_state(internal_pane_id)
        .unwrap()
        .attached_terminal_id
        .clone();
    app.state
        .terminals
        .get_mut(&terminal_id)
        .unwrap()
        .set_detected_state(Some(Agent::Claude), AgentState::Working);
    let mut params = metadata_params(pane_id);
    params.title = None;
    params.agent = Some("codex".into());
    params.tokens = std::collections::HashMap::from([("summary".into(), Some("global".into()))]);

    let response = app.handle_pane_report_metadata("guarded".into(), params);

    let _: SuccessResponse = serde_json::from_str(&response).unwrap();
    assert_eq!(
        app.state.terminals[&terminal_id].metadata_tokens.values(),
        std::collections::HashMap::from([("summary".into(), "global".into())])
    );
}

#[test]
fn pane_metadata_uses_one_sequence_for_presentation_and_tokens() {
    let (mut app, pane_id) = app_with_test_workspace();
    let mut presentation = metadata_params(pane_id.clone());
    presentation.seq = Some(10);
    let response = app.handle_pane_report_metadata("presentation".into(), presentation);
    let _: SuccessResponse = serde_json::from_str(&response).unwrap();

    let mut stale_token = metadata_params(pane_id.clone());
    stale_token.title = None;
    stale_token.tokens =
        std::collections::HashMap::from([("summary".into(), Some("stale".into()))]);
    stale_token.seq = Some(9);
    let response = app.handle_pane_report_metadata("stale".into(), stale_token);
    let _: SuccessResponse = serde_json::from_str(&response).unwrap();

    let (_, internal_pane_id) = app.parse_pane_id(&pane_id).unwrap();
    let terminal_id = app.state.workspaces[0]
        .pane_state(internal_pane_id)
        .unwrap()
        .attached_terminal_id
        .clone();
    assert!(app.state.terminals[&terminal_id]
        .metadata_tokens
        .values()
        .is_empty());
}

#[test]
fn pane_metadata_ignored_after_process_exit_does_not_poison_sequence() {
    let (mut app, pane_id) = app_with_test_workspace();
    let (_, internal_pane_id) = app.parse_pane_id(&pane_id).unwrap();
    let terminal_id = app.state.workspaces[0]
        .pane_state(internal_pane_id)
        .unwrap()
        .attached_terminal_id
        .clone();
    app.state
        .terminals
        .get_mut(&terminal_id)
        .unwrap()
        .set_detected_state(Some(Agent::Pi), AgentState::Idle);

    let mut initial = metadata_params(pane_id.clone());
    initial.source = "custom:pi-metadata".into();
    initial.agent = Some("pi".into());
    initial.seq = Some(100);
    let response = app.handle_pane_report_metadata("initial".into(), initial);
    let _: SuccessResponse = serde_json::from_str(&response).unwrap();

    let mut initial_tokens = metadata_params(pane_id.clone());
    initial_tokens.source = "custom:pi-tokens".into();
    initial_tokens.agent = Some("pi".into());
    initial_tokens.title = None;
    initial_tokens.tokens =
        std::collections::HashMap::from([("generation".into(), Some("old".into()))]);
    initial_tokens.seq = Some(100);
    let response = app.handle_pane_report_metadata("initial-tokens".into(), initial_tokens);
    let _: SuccessResponse = serde_json::from_str(&response).unwrap();

    let exit_at = std::time::Instant::now() + std::time::Duration::from_millis(1);
    app.state
        .terminals
        .get_mut(&terminal_id)
        .unwrap()
        .set_detected_state_with_screen_signals_at(
            Some(Agent::Pi),
            AgentState::Idle,
            false,
            false,
            false,
            true,
            exit_at,
        );
    app.state
        .terminals
        .get_mut(&terminal_id)
        .unwrap()
        .set_detected_state_with_screen_signals_at(
            None,
            AgentState::Unknown,
            false,
            false,
            false,
            false,
            exit_at + std::time::Duration::from_millis(1),
        );

    let mut stale = metadata_params(pane_id.clone());
    stale.source = "custom:pi-metadata".into();
    stale.agent = Some("pi".into());
    stale.title = Some("stale".into());
    stale.seq = Some(200);
    let response = app.handle_pane_report_metadata("stale".into(), stale);
    let _: SuccessResponse = serde_json::from_str(&response).unwrap();

    let mut official = metadata_params(pane_id.clone());
    official.source = "herdr:pi".into();
    official.seq = Some(200);
    let response = app.handle_pane_report_metadata("official".into(), official);
    let _: SuccessResponse = serde_json::from_str(&response).unwrap();

    let terminal = &app.state.terminals[&terminal_id];
    assert!(terminal.metadata_report_sequence_is_fresh("custom:pi-metadata", Some(1)));
    assert!(terminal.metadata_report_sequence_is_fresh("custom:pi-tokens", Some(1)));
    assert!(terminal.metadata_report_sequence_is_fresh("herdr:pi", Some(1)));

    app.state
        .terminals
        .get_mut(&terminal_id)
        .unwrap()
        .set_detected_state_with_screen_signals_at(
            Some(Agent::Pi),
            AgentState::Idle,
            false,
            false,
            false,
            false,
            exit_at + std::time::Duration::from_millis(2),
        );
    let mut fresh = metadata_params(pane_id.clone());
    fresh.source = "custom:pi-metadata".into();
    fresh.agent = Some("pi".into());
    fresh.title = Some("fresh".into());
    fresh.seq = Some(1);
    let response = app.handle_pane_report_metadata("fresh".into(), fresh);
    let _: SuccessResponse = serde_json::from_str(&response).unwrap();

    let mut fresh_tokens = metadata_params(pane_id);
    fresh_tokens.source = "custom:pi-tokens".into();
    fresh_tokens.agent = Some("pi".into());
    fresh_tokens.title = None;
    fresh_tokens.tokens =
        std::collections::HashMap::from([("generation".into(), Some("new".into()))]);
    fresh_tokens.seq = Some(1);
    let response = app.handle_pane_report_metadata("fresh-tokens".into(), fresh_tokens);
    let _: SuccessResponse = serde_json::from_str(&response).unwrap();

    let terminal = &app.state.terminals[&terminal_id];
    assert_eq!(
        terminal.agent_metadata["custom:pi-metadata"]
            .title
            .as_deref(),
        Some("fresh")
    );
    assert_eq!(
        terminal
            .metadata_tokens
            .values()
            .get("generation")
            .map(String::as_str),
        Some("new")
    );
}

#[test]
fn pane_report_metadata_accepts_documented_source_chars_and_max_ttl() {
    let (mut app, pane_id) = app_with_test_workspace();
    let mut params = metadata_params(pane_id);
    params.ttl_ms = Some(METADATA_TTL_MAX_MS);

    let response = app.handle_pane_report_metadata("req".into(), params);

    let success: SuccessResponse = serde_json::from_str(&response).unwrap();
    assert_eq!(success.id, "req");
}

#[test]
fn pane_report_metadata_rejects_invalid_source_shape() {
    let (mut app, pane_id) = app_with_test_workspace();
    for source in ["", "user metadata", "user/metadata", "user:\u{7f}metadata"] {
        let mut params = metadata_params(pane_id.clone());
        params.source = source.into();

        let response = app.handle_pane_report_metadata("req".into(), params);

        assert_eq!(metadata_error_code(&response), "invalid_metadata_source");
    }
}

#[test]
fn pane_report_metadata_rejects_long_source() {
    let (mut app, pane_id) = app_with_test_workspace();
    let mut params = metadata_params(pane_id);
    params.source = "a".repeat(METADATA_SOURCE_MAX_CHARS + 1);

    let response = app.handle_pane_report_metadata("req".into(), params);

    assert_eq!(metadata_error_code(&response), "invalid_metadata_source");
}

#[test]
fn pane_report_metadata_rejects_invalid_applies_to_source() {
    let (mut app, pane_id) = app_with_test_workspace();
    let mut params = metadata_params(pane_id);
    params.applies_to_source = Some("herdr source".into());

    let response = app.handle_pane_report_metadata("req".into(), params);

    assert_eq!(metadata_error_code(&response), "invalid_metadata_source");
}

#[test]
fn pane_report_metadata_rejects_ttl_outside_supported_range() {
    let (mut app, pane_id) = app_with_test_workspace();
    for ttl_ms in [0, METADATA_TTL_MAX_MS + 1] {
        let mut params = metadata_params(pane_id.clone());
        params.ttl_ms = Some(ttl_ms);

        let response = app.handle_pane_report_metadata("req".into(), params);

        assert_eq!(metadata_error_code(&response), "invalid_metadata_ttl");
    }
}
