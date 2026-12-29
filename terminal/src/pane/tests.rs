use super::*;
use crate::detect::AgentState;
use crate::pane::agent_detection::DetectionTextCache;
use std::ffi::OsStr;
use std::io;

#[tokio::test]
async fn unidentified_text_cache_tracks_runtime_mutations_not_viewport_scroll() {
    let runtime = PaneRuntime::test_with_scrollback_bytes(
        12,
        3,
        100_000,
        b"old\r\nold\r\nabcdefghijklmnop\r\nprompt",
    );
    let mut cache = DetectionTextCache::default();
    let reads = Cell::new(0);
    let refresh = |cache: &mut DetectionTextCache| {
        cache.refresh(None, &runtime.content_seq, || {
            reads.set(reads.get() + 1);
            runtime.terminal.detection_text_for_cache()
        })
    };
    assert!(
        refresh(&mut cache),
        "seeded history must be read at revision zero"
    );
    assert_eq!(reads.get(), 1);
    runtime.scroll_up(2);
    assert!(!refresh(&mut cache));
    assert_eq!(
        reads.get(),
        1,
        "viewport scrolling must not rebuild bottom text"
    );
    assert_eq!(cache.text, runtime.detection_text());

    // Control-only and fragmented output still invalidate the physical read,
    // but do not manufacture a text change for acquisition scheduling.
    runtime.test_process_pty_bytes(b"\x1b]0;title\x07\x1b[");
    assert!(!refresh(&mut cache));
    assert_eq!(reads.get(), 2);
    runtime.test_process_pty_bytes(b"2J\x1b[Hupdated");
    assert!(refresh(&mut cache));
    assert_eq!(reads.get(), 3);
    assert_eq!(cache.text, runtime.detection_text());

    runtime.resize(4, 8, 0, 0);
    refresh(&mut cache);
    assert_eq!(reads.get(), 4);
    assert_eq!(cache.text, runtime.detection_text());
    runtime.clear_screen().unwrap();
    refresh(&mut cache);
    assert_eq!(reads.get(), 5);
    assert_eq!(cache.text, runtime.detection_text());
    runtime.test_process_pty_bytes(b"\x1b[?1049halt");
    assert!(refresh(&mut cache));
    assert_eq!(reads.get(), 6);
    assert_eq!(cache.text, runtime.detection_text());
    assert!(!refresh(&mut cache));
    assert_eq!(reads.get(), 6);
    runtime.test_process_pty_bytes(b"\x1b[?1049l");
    assert!(refresh(&mut cache));
    assert_eq!(reads.get(), 7);
    assert_eq!(cache.text, runtime.detection_text());
    assert!(!cache.text.contains("alt"));
    assert!(!refresh(&mut cache));
    assert_eq!(reads.get(), 7);
}

#[cfg(unix)]
#[tokio::test]
async fn unidentified_text_cache_resets_with_adopted_runtime_and_recreation() {
    let mut runtime = PaneRuntime::test_with_screen_bytes(20, 4, b"first runtime");
    let _events = runtime.test_start_basic_detection();
    runtime.test_wait_for_detection_reads(1).await;
    let revision = runtime.content_seq();
    runtime.reset_agent_detection();
    runtime.test_wait_for_detection_reads(2).await;
    assert_eq!(
        runtime.content_seq(),
        revision,
        "reset does not require output"
    );
    drop(runtime);

    // A new runtime can reuse both the pane identity and revision zero. Its
    // detector must not inherit the previous runtime's text or revision.
    let mut recreated = PaneRuntime::test_with_screen_bytes(20, 4, b"second runtime");
    assert_eq!(recreated.content_seq(), revision);
    let _events = recreated.test_start_basic_detection();
    recreated.test_wait_for_detection_reads(1).await;
    assert!(recreated.visible_text().contains("second runtime"));
}

#[cfg(unix)]
#[tokio::test]
async fn unidentified_text_cache_resets_in_spawned_runtime_without_output() {
    let (events, _event_rx) = mpsc::channel(8);
    let runtime = PaneRuntime::spawn_shell_command(
        PaneId::from_raw(42),
        4,
        20,
        std::env::temp_dir(),
        "printf 'cache-ready'; exec sleep 30",
        &PaneLaunchEnv::default(),
        AgentDetection::Enabled,
        0,
        crate::host_term::theme::TerminalTheme::default(),
        None,
        events,
        Arc::new(Notify::new()),
        Arc::new(RenderSignal::new()),
    )
    .unwrap();
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        while !runtime.visible_text().contains("cache-ready") {
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("shell should populate the terminal");
    // The first reset guarantees a populated read even if the initial tick
    // preceded shell output. The second proves that a warm cache is cleared.
    let revision = {
        let _write = runtime.content_write_lock.lock().unwrap();
        runtime.content_seq()
    };
    for _ in 0..2 {
        let reads = runtime
            .terminal
            .detection_text_reads
            .load(Ordering::Relaxed);
        runtime.reset_agent_detection();
        runtime.test_wait_for_detection_reads(reads + 1).await;
    }
    assert_eq!(runtime.content_seq(), revision);
    runtime.shutdown();
}

#[tokio::test]
async fn clear_pane_preserves_wrapped_input_and_unfinished_vt_sequence() {
    let (runtime, mut rx) = PaneRuntime::test_with_channel_and_scrollback_bytes(
        10,
        5,
        100_000,
        b"old\r\nold\r\nold\r\nold\r\nold\r\n\x1b[32m$ abcdefghijklmnop\x1b[1A\x1b[4G\x1b[",
        4,
    );
    let before = runtime.content_seq();
    runtime.scroll_up(1);
    runtime.clear_screen().unwrap();
    let snapshot = runtime.collect_dirty_patch_snapshot(10, 5).unwrap();
    assert!(snapshot.content_revision > before);
    assert!(!matches!(snapshot.patch, TerminalDirtyPatchOutcome::Clean));
    let metrics = runtime.scroll_metrics().unwrap();
    assert_eq!(metrics.max_offset_from_bottom, 0);
    assert_eq!(metrics.offset_from_bottom, 0);
    let text = runtime.recent_unwrapped_text_snapshot(100).text;
    assert!(text.contains("$ abcdefghijklmnop"), "{text:?}");
    assert!(!text.contains("old"), "{text:?}");
    runtime.test_process_pty_bytes(b"5 q");
    assert!(!runtime.visible_text().contains("5 q"));
    assert!(rx.try_recv().is_err(), "clear must not send child input");
}

#[tokio::test]
async fn clear_pane_preserves_alternate_screen_and_primary_history() {
    let runtime = PaneRuntime::test_with_scrollback_bytes(
        20,
        4,
        100_000,
        b"one\r\ntwo\r\nthree\r\nfour\r\nfive\x1b[?1049halt app",
    );
    let before = runtime.visible_text();
    runtime.clear_screen().unwrap();
    assert_eq!(runtime.visible_text(), before);
    runtime.test_process_pty_bytes(b"\x1b[?1049l");
    assert!(runtime
        .recent_unwrapped_text_snapshot(100)
        .text
        .contains("one"));
    runtime.clear_screen().unwrap();
    assert!(!runtime
        .recent_unwrapped_text_snapshot(100)
        .text
        .contains("one"));
    assert!(runtime.visible_text().contains("five"));
}

#[tokio::test]
async fn dirty_patch_snapshot_keeps_clean_metadata_and_terminal_fallback() {
    let (runtime, _rx) = PaneRuntime::test_with_channel(20, 4);
    runtime
        .collect_dirty_patch_snapshot(20, 4)
        .expect("initial snapshot");
    runtime.test_process_pty_bytes(b"\x1b[?1003h\x1b[?1016h");
    let snapshot = runtime
        .collect_dirty_patch_snapshot(20, 4)
        .expect("mode snapshot");
    assert!(matches!(snapshot.patch, TerminalDirtyPatchOutcome::Clean));
    assert_eq!(snapshot.content_revision, runtime.content_seq());
    assert!(snapshot.content_revision.is_multiple_of(2));
    assert!(snapshot.mouse_reporting);
    assert!(snapshot.sgr_pixel_mouse);
    assert!(!snapshot.alternate_screen_active);

    runtime.test_process_pty_bytes(b"\x1b]8;;https://example.com\x1b\\link\x1b]8;;\x1b\\");
    assert!(runtime.collect_dirty_patch_snapshot(20, 4).is_none());
    assert!(runtime.content_write_lock.try_lock().is_ok());
}

#[tokio::test]
async fn dirty_patch_snapshot_tracks_serialized_scroll_and_resize() {
    let runtime = PaneRuntime::test_with_scrollback_bytes(
        20,
        4,
        100_000,
        b"one\r\ntwo\r\nthree\r\nfour\r\nfive\r\nsix",
    );
    runtime
        .collect_dirty_patch_snapshot(20, 4)
        .expect("live snapshot");
    runtime.scroll_up(1);
    let scrolled = runtime
        .collect_dirty_patch_snapshot(20, 4)
        .expect("scrolled snapshot");
    assert_eq!(
        scrolled.scroll_metrics.expect("metrics").offset_from_bottom,
        1
    );
    runtime.scroll_reset();
    runtime.resize(5, 24, 0, 0);
    let resized = runtime
        .collect_dirty_patch_snapshot(24, 5)
        .expect("resized snapshot");
    let metrics = resized.scroll_metrics.expect("resized metrics");
    assert_eq!(metrics.offset_from_bottom, 0);
    assert_eq!(metrics.viewport_rows, 5);
    assert!(resized.content_revision.is_multiple_of(2));
    let TerminalDirtyPatchOutcome::Patch(patch) = resized.patch else {
        panic!("resize must dirty the viewport");
    };
    assert_eq!(patch.rows.len(), 5);
    assert!(patch.rows.iter().all(|(_, cells)| cells.len() == 24));
}

#[test]
fn pane_launch_env_removes_outer_agent_identity() {
    let keys = [
        "CODEX_THREAD_ID",
        "OMPCODE",
        "CLAUDECODE",
        "CLAUDE_CODE_CHILD_SESSION",
        "CLAUDE_CODE_SESSION_ID",
        "CLAUDE_CODE_MESSAGING_TOKEN",
    ];
    let mut cmd = CommandBuilder::new("shell");
    for key in keys {
        cmd.env(key, "outer-session");
    }
    cmd.env("ANTHROPIC_API_KEY", "fake-api-key");
    cmd.env("DISPLAY", ":42");

    apply_pane_launch_env(&mut cmd, &PaneLaunchEnv::default());

    for key in keys {
        assert!(cmd.get_env(key).is_none(), "{key} must not leak into panes");
    }
    assert_eq!(
        cmd.get_env("ANTHROPIC_API_KEY"),
        Some(OsStr::new("fake-api-key"))
    );
    assert_eq!(cmd.get_env("DISPLAY"), Some(OsStr::new(":42")));
}

#[test]
fn pane_terminal_identity_removes_outer_terminal_identity() {
    let keys = [
        "ITERM_SESSION_ID",
        "LC_TERMINAL",
        "LC_TERMINAL_VERSION",
        "WEZTERM_PANE",
        "KITTY_WINDOW_ID",
        "WT_SESSION",
        "TMUX",
        "TMUX_PANE",
        "STY",
        "ZELLIJ",
        "ZELLIJ_SESSION_NAME",
        "ZELLIJ_PANE_ID",
    ];
    let mut cmd = CommandBuilder::new("shell");
    for key in keys {
        cmd.env(key, "outer-session");
    }
    cmd.env("TERM_PROGRAM", "iTerm.app");
    cmd.env("TERM_PROGRAM_VERSION", "outer-version");

    apply_pane_terminal_env(&mut cmd);

    for key in keys {
        assert!(cmd.get_env(key).is_none(), "{key} must not leak into panes");
    }
    assert_eq!(cmd.get_env("TERM_PROGRAM"), Some(OsStr::new("herdr")));
    assert_eq!(
        cmd.get_env("TERM_PROGRAM_VERSION"),
        Some(OsStr::new(&crate::build_info::version()))
    );
}

#[test]
fn pane_terminal_env_tells_fish_that_herdr_reflows() {
    let mut cmd = CommandBuilder::new("shell");
    cmd.env_remove(FISH_HANDLE_REFLOW_ENV_VAR);
    apply_pane_terminal_env(&mut cmd);
    assert_eq!(
        cmd.get_env(FISH_HANDLE_REFLOW_ENV_VAR),
        Some(OsStr::new("0"))
    );
}

#[test]
fn pane_terminal_env_keeps_existing_fish_handle_reflow_entry() {
    let mut cmd = CommandBuilder::new("shell");
    cmd.env(FISH_HANDLE_REFLOW_ENV_VAR, "1");
    apply_pane_terminal_env(&mut cmd);
    apply_pane_launch_env(&mut cmd, &PaneLaunchEnv::default());
    assert_eq!(
        cmd.get_env(FISH_HANDLE_REFLOW_ENV_VAR),
        Some(OsStr::new("1"))
    );
}

#[test]
fn pane_terminal_env_sets_lowercase_fish_handle_reflow_beside_other_casing() {
    let mut cmd = CommandBuilder::new("shell");
    cmd.env_remove(FISH_HANDLE_REFLOW_ENV_VAR);
    cmd.env("FISH_HANDLE_REFLOW", "1");
    apply_pane_terminal_env(&mut cmd);
    assert!(cmd
        .iter_full_env_as_str()
        .any(|entry| entry == (FISH_HANDLE_REFLOW_ENV_VAR, "0")));
}

#[test]
fn pane_launch_env_explicit_fish_handle_reflow_wins() {
    let mut explicit = CommandBuilder::new("shell");
    explicit.env_remove(FISH_HANDLE_REFLOW_ENV_VAR);
    apply_pane_terminal_env(&mut explicit);
    apply_pane_launch_env(
        &mut explicit,
        &PaneLaunchEnv::from_extra(vec![(FISH_HANDLE_REFLOW_ENV_VAR.into(), "1".into())]),
    );
    assert_eq!(
        explicit.get_env(FISH_HANDLE_REFLOW_ENV_VAR),
        Some(OsStr::new("1"))
    );
}

#[test]
fn pane_launch_env_allows_explicit_session_identity() {
    let extra = vec![
        ("CLAUDE_CODE_CHILD_SESSION".into(), "1".into()),
        ("CLAUDE_CODE_SESSION_ID".into(), "intentional-child".into()),
        ("CLAUDE_CODE_MESSAGING_TOKEN".into(), "fake-token".into()),
        ("ITERM_SESSION_ID".into(), "intentional-host".into()),
    ];
    let mut cmd = CommandBuilder::new("shell");
    apply_pane_terminal_env(&mut cmd);
    apply_pane_launch_env(&mut cmd, &PaneLaunchEnv::from_extra(extra.clone()));

    for (key, value) in extra {
        assert_eq!(cmd.get_env(key), Some(OsStr::new(&value)));
    }
}

#[test]
fn pane_launch_env_unsets_requested_ambient_keys() {
    let mut cmd = CommandBuilder::new("shell");
    cmd.env("ANTHROPIC_API_KEY", "sk-ambient");
    cmd.env("CLAUDE_CONFIG_DIR", "/stale/profile");
    let launch_env = PaneLaunchEnv::from_extra(vec![("SAFE_VAR".into(), "1".into())])
        .with_unset(vec!["ANTHROPIC_API_KEY".into(), "CLAUDE_CONFIG_DIR".into()]);
    apply_pane_launch_env(&mut cmd, &launch_env);
    assert_eq!(cmd.get_env("ANTHROPIC_API_KEY"), None);
    assert_eq!(cmd.get_env("CLAUDE_CONFIG_DIR"), None);
    assert_eq!(cmd.get_env("SAFE_VAR"), Some(OsStr::new("1")));
}

#[tokio::test]
async fn cwd_returns_accepted_report_without_rechecking_filesystem() {
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock should be after unix epoch")
        .as_nanos();
    let cwd = std::env::temp_dir().join(format!(
        "herdr-reported-cwd-cache-{}-{stamp}",
        std::process::id()
    ));
    std::fs::create_dir(&cwd).expect("create reported cwd");

    let (runtime, _rx) = PaneRuntime::test_with_channel(80, 24);
    let (events, _event_rx) = mpsc::channel(1);
    publish_reported_cwd(runtime.pane_id, cwd.clone(), &runtime.reported_cwd, &events);
    assert_eq!(
        runtime.reported_cwd.lock().unwrap().as_ref(),
        Some(&cwd),
        "test setup must pass cache admission"
    );

    std::fs::remove_dir(&cwd).expect("remove reported cwd after admission");

    assert_eq!(runtime.cwd(), Some(cwd));
}

#[cfg(unix)]
#[test]
fn process_cwd_does_not_require_traversing_the_directory_path() {
    use std::os::unix::fs::PermissionsExt;

    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock should be after unix epoch")
        .as_nanos();
    let base = std::env::temp_dir().join(format!(
        "herdr-process-cwd-no-stat-{}-{stamp}",
        std::process::id()
    ));
    let private = base.join("private");
    let cwd = private.join("cwd");
    std::fs::create_dir_all(&cwd).expect("create process cwd");

    let mut child = std::process::Command::new("/bin/sh")
        .args(["-c", "sleep 30"])
        .current_dir(&cwd)
        .spawn()
        .expect("spawn process in cwd");
    let expected_cwd = crate::platform::process_cwd(child.id())
        .expect("resolve process cwd before restricting traversal");
    std::fs::set_permissions(&private, std::fs::Permissions::from_mode(0o000))
        .expect("make cwd path untraversable");

    let path_is_traversable = cwd.is_dir();
    let observed = (!path_is_traversable)
        .then(|| absolute_process_cwd(child.id()))
        .flatten();

    std::fs::set_permissions(&private, std::fs::Permissions::from_mode(0o755))
        .expect("restore cwd path permissions");
    let _ = child.kill();
    let _ = child.wait();
    std::fs::remove_dir_all(&base).expect("remove process cwd");

    if path_is_traversable {
        eprintln!("skipping untraversable cwd assertion for privileged test process");
        return;
    }
    assert_eq!(observed, Some(expected_cwd));
}

#[cfg(unix)]
#[tokio::test]
async fn follow_cwd_falls_back_to_reported_pane_cwd_without_foreground_group() {
    let (runtime, _rx) = PaneRuntime::test_with_channel(80, 24);
    let cwd = std::env::temp_dir();
    *runtime.reported_cwd.lock().unwrap() = Some(cwd.clone());

    assert_eq!(runtime.follow_cwd(), Some(cwd));
}

#[test]
fn shutdown_liveness_treats_reaped_direct_child_as_gone() {
    assert!(!process_alive_for_shutdown(42, 42, true, |_| true));
}

#[test]
fn shutdown_liveness_keeps_unreaped_direct_child_alive() {
    assert!(process_alive_for_shutdown(42, 42, false, |_| true));
}

#[test]
fn shutdown_liveness_keeps_other_session_processes_alive() {
    assert!(process_alive_for_shutdown(43, 42, true, |_| true));
}

#[test]
fn shutdown_liveness_treats_missing_process_as_gone() {
    assert!(!process_alive_for_shutdown(43, 42, false, |_| false));
}

#[cfg(unix)]
fn capture_shell_output(command: &str, extra_env: &[(&str, &str)]) -> String {
    let pair = native_pty_system()
        .openpty(PtySize {
            rows: 24,
            cols: 80,
            pixel_width: 0,
            pixel_height: 0,
        })
        .unwrap();
    let output_path = std::env::temp_dir().join(format!(
        "herdr-pane-term-test-{}-{}.txt",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let mut cmd = CommandBuilder::new("/bin/sh");
    cmd.arg("-c");
    cmd.arg(format!("{command} > '{}'", output_path.display()));
    cmd.cwd(std::env::current_dir().unwrap());
    cmd.env("TERM", "xterm-ghostty");
    cmd.env("COLORTERM", "falsecolor");
    apply_pane_terminal_env(&mut cmd);
    for (key, value) in extra_env {
        cmd.env(key, value);
    }

    let mut child = pair.slave.spawn_command(cmd).unwrap();
    let status = child.wait().unwrap();
    assert!(status.success(), "shell command failed: {status:?}");

    let output = std::fs::read_to_string(&output_path).unwrap();
    let _ = std::fs::remove_file(output_path);
    output
}

#[test]
fn pane_shell_prefers_configured_shell() {
    assert_eq!(
        pane_shell_from("/usr/bin/nu", Some("/bin/bash".to_string())),
        "/usr/bin/nu"
    );
}

#[cfg(not(windows))]
#[test]
fn pane_shell_falls_back_to_shell_env() {
    assert_eq!(
        pane_shell_from("", Some("/bin/bash".to_string())),
        "/bin/bash"
    );
}

#[cfg(windows)]
#[test]
fn pane_shell_ignores_shell_env_on_windows() {
    assert_eq!(
        pane_shell_from("", Some("c:\\windows\\system32\\cmd.exe".to_string())),
        default_pane_shell()
    );
}

#[test]
fn pane_shell_ignores_empty_values() {
    assert_eq!(
        pane_shell_from("   ", Some("  ".to_string())),
        default_pane_shell()
    );
    assert_eq!(pane_shell_from("", None), default_pane_shell());
}

const TEST_EXECUTABLE_IMAGE: u16 = 0x0002;
const TEST_DLL: u16 = 0x2000;
const TEST_MACHINE_AMD64: u16 = 0x8664;

/// Structurally valid PE32+ image, with fields chosen so tests can make it
/// malformed one way at a time.
fn windows_test_pe(machine: u16, characteristics: u16, number_of_sections: u16) -> Vec<u8> {
    const PE_OFFSET: u32 = 0x80;
    const COFF_HEADER_LEN: usize = 20;
    const OPTIONAL_HEADER_LEN: u16 = 0x70;
    const SECTION_HEADER_LEN: usize = 40;

    let pe = PE_OFFSET as usize;
    let mut bytes = vec![
        0u8;
        pe + 4
            + COFF_HEADER_LEN
            + OPTIONAL_HEADER_LEN as usize
            + number_of_sections as usize * SECTION_HEADER_LEN
    ];
    bytes[..2].copy_from_slice(b"MZ");
    bytes[0x3c..0x40].copy_from_slice(&PE_OFFSET.to_le_bytes());
    bytes[pe..pe + 4].copy_from_slice(b"PE\0\0");
    bytes[pe + 4..pe + 6].copy_from_slice(&machine.to_le_bytes());
    bytes[pe + 4 + 2..pe + 4 + 4].copy_from_slice(&number_of_sections.to_le_bytes());
    bytes[pe + 4 + 16..pe + 4 + 18].copy_from_slice(&OPTIONAL_HEADER_LEN.to_le_bytes());
    bytes[pe + 4 + 18..pe + 4 + 20].copy_from_slice(&characteristics.to_le_bytes());
    bytes[pe + 24..pe + 26].copy_from_slice(&0x020bu16.to_le_bytes());
    bytes
}

#[test]
fn windows_default_pane_shell_prefers_pwsh_on_path() {
    let dir = std::env::temp_dir().join(format!(
        "herdr-windows-default-shell-pwsh-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let pwsh = dir.join("pwsh.exe");
    let image = windows_test_pe(TEST_MACHINE_AMD64, TEST_EXECUTABLE_IMAGE, 1);
    std::fs::write(&pwsh, image).unwrap();
    let path = std::env::join_paths([&dir]).unwrap();

    let resolved = default_windows_pane_shell(Some(path));
    let expected = pwsh.into_os_string().into_string().unwrap();

    let _ = std::fs::remove_dir_all(dir);
    assert_eq!(resolved, expected);
}

#[test]
fn windows_default_pane_shell_falls_back_to_inbox_powershell() {
    let dir = std::env::temp_dir().join(format!(
        "herdr-windows-default-shell-fallback-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    // A file that is not a launchable executable must not be selected.
    std::fs::write(dir.join("pwsh.exe"), b"not a PE image").unwrap();
    let path = std::env::join_paths([&dir]).unwrap();

    let invalid = default_windows_pane_shell(Some(path));

    let _ = std::fs::remove_dir_all(dir);
    assert_eq!(invalid, "powershell.exe");
    assert_eq!(default_windows_pane_shell(None), "powershell.exe");
}

#[test]
fn windows_default_pane_shell_rejects_non_executable_pe_images() {
    let dir = std::env::temp_dir().join(format!(
        "herdr-windows-default-shell-invalid-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let pwsh = dir.join("pwsh.exe");
    let path = || std::env::join_paths([&dir]).unwrap();

    let truncated_header = {
        let mut bytes = b"MZ".to_vec();
        bytes.resize(0x40, 0);
        bytes[0x3c..0x40].copy_from_slice(&0x50u32.to_le_bytes());
        bytes
    };
    // One declared section, but the file ends before its 40-byte header.
    let truncated_section_table = {
        let mut bytes = windows_test_pe(TEST_MACHINE_AMD64, TEST_EXECUTABLE_IMAGE, 1);
        bytes.truncate(bytes.len() - 1);
        bytes
    };
    let cases: [(&str, Vec<u8>); 7] = [
        ("empty", Vec::new()),
        ("dos signature only", b"MZ".to_vec()),
        ("truncated pe header", truncated_header),
        ("truncated section table", truncated_section_table),
        (
            "dll",
            windows_test_pe(TEST_MACHINE_AMD64, TEST_EXECUTABLE_IMAGE | TEST_DLL, 1),
        ),
        (
            "no executable bit",
            windows_test_pe(TEST_MACHINE_AMD64, 0, 1),
        ),
        (
            "foreign machine",
            windows_test_pe(0x0200, TEST_EXECUTABLE_IMAGE, 1),
        ),
    ];

    for (label, bytes) in cases {
        std::fs::write(&pwsh, &bytes).unwrap();
        assert_eq!(
            default_windows_pane_shell(Some(path())),
            "powershell.exe",
            "case {label:?}"
        );
    }

    std::fs::write(
        &pwsh,
        windows_test_pe(TEST_MACHINE_AMD64, TEST_EXECUTABLE_IMAGE, 0),
    )
    .unwrap();
    assert_eq!(
        default_windows_pane_shell(Some(path())),
        "powershell.exe",
        "case zero sections"
    );

    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn windows_executable_machine_compatibility_tracks_native_host() {
    const I386: u16 = 0x014c;
    const AMD64: u16 = 0x8664;
    const ARM64: u16 = 0xaa64;

    assert!(windows_executable_machine_is_compatible(I386, AMD64));
    assert!(windows_executable_machine_is_compatible(AMD64, AMD64));
    assert!(!windows_executable_machine_is_compatible(ARM64, AMD64));
    assert!(windows_executable_machine_is_compatible(I386, ARM64));
    assert!(windows_executable_machine_is_compatible(AMD64, ARM64));
    assert!(windows_executable_machine_is_compatible(ARM64, ARM64));
    assert!(windows_executable_machine_is_compatible(I386, I386));
    assert!(!windows_executable_machine_is_compatible(AMD64, I386));
    assert!(!windows_executable_machine_is_compatible(0x0200, AMD64));
}

#[test]
fn windows_executable_file_rejects_arm64_image_on_amd64_host() {
    let dir = std::env::temp_dir().join(format!(
        "herdr-windows-default-shell-arm64-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let pwsh = dir.join("pwsh.exe");
    std::fs::write(&pwsh, windows_test_pe(0xaa64, TEST_EXECUTABLE_IMAGE, 1)).unwrap();

    let on_amd64 = is_windows_executable_file_for_host(&pwsh, 0x8664);
    let on_arm64 = is_windows_executable_file_for_host(&pwsh, 0xaa64);
    let on_x86 = is_windows_executable_file_for_host(&pwsh, 0x014c);

    let _ = std::fs::remove_dir_all(dir);
    assert!(!on_amd64, "x64 Windows cannot launch a pure ARM64 image");
    assert!(on_arm64);
    assert!(!on_x86);
}

#[test]
fn windows_default_pane_shell_skips_invalid_pwsh_candidates() {
    let base = std::env::temp_dir().join(format!(
        "herdr-windows-default-shell-skip-{}",
        std::process::id()
    ));
    let invalid_dir = base.join("invalid");
    let valid_dir = base.join("valid");
    std::fs::create_dir_all(&invalid_dir).unwrap();
    std::fs::create_dir_all(&valid_dir).unwrap();
    std::fs::write(invalid_dir.join("pwsh.exe"), b"MZ").unwrap();
    let pwsh = valid_dir.join("pwsh.exe");
    std::fs::write(
        &pwsh,
        windows_test_pe(TEST_MACHINE_AMD64, TEST_EXECUTABLE_IMAGE, 1),
    )
    .unwrap();
    let path = std::env::join_paths([&invalid_dir, &valid_dir]).unwrap();

    let resolved = default_windows_pane_shell(Some(path));
    let expected = pwsh.into_os_string().into_string().unwrap();

    let _ = std::fs::remove_dir_all(base);
    assert_eq!(resolved, expected);
}

#[test]
fn shell_mode_auto_uses_login_shell_only_on_macos() {
    assert!(shell_mode_uses_login_shell(
        crate::config::ShellModeConfig::Auto,
        ShellLaunchTarget::Macos
    ));
    assert!(!shell_mode_uses_login_shell(
        crate::config::ShellModeConfig::Auto,
        ShellLaunchTarget::OtherUnix
    ));
    assert!(!shell_mode_uses_login_shell(
        crate::config::ShellModeConfig::Auto,
        ShellLaunchTarget::Windows
    ));
    assert!(shell_mode_uses_login_shell(
        crate::config::ShellModeConfig::Login,
        ShellLaunchTarget::OtherUnix
    ));
    assert!(!shell_mode_uses_login_shell(
        crate::config::ShellModeConfig::NonLogin,
        ShellLaunchTarget::Macos
    ));
}

#[cfg(unix)]
#[test]
fn login_shell_builder_uses_default_prog_with_resolved_shell_env() {
    let cmd = pane_shell_command_builder_for_target(
        PaneShellConfig::new("/bin/sh", crate::config::ShellModeConfig::Login),
        ShellLaunchTarget::OtherUnix,
    )
    .unwrap();
    assert!(cmd.is_default_prog());
    assert_eq!(
        cmd.get_env("SHELL").and_then(std::ffi::OsStr::to_str),
        Some("/bin/sh")
    );
}

#[cfg(unix)]
#[test]
fn auto_shell_builder_uses_login_shell_on_macos_target() {
    let cmd = pane_shell_command_builder_for_target(
        PaneShellConfig::new("/bin/sh", crate::config::ShellModeConfig::Auto),
        ShellLaunchTarget::Macos,
    )
    .unwrap();
    assert!(cmd.is_default_prog());
    assert_eq!(
        cmd.get_env("SHELL").and_then(std::ffi::OsStr::to_str),
        Some("/bin/sh")
    );
}

#[test]
fn windows_login_shell_builder_launches_configured_shell_with_login_flag() {
    let cmd = pane_shell_command_builder_for_target(
        PaneShellConfig::new("bash.exe", crate::config::ShellModeConfig::Login),
        ShellLaunchTarget::Windows,
    )
    .unwrap();

    assert!(
        !cmd.is_default_prog(),
        "Windows login mode must not fall back to the default program (cmd.exe)"
    );
    assert_eq!(
        cmd.get_argv(),
        &[
            std::ffi::OsString::from("bash.exe"),
            std::ffi::OsString::from("-l"),
        ]
    );
}

#[test]
fn windows_login_shell_builder_launches_native_shells_without_flag() {
    for shell in ["cmd.exe", "C:\\Windows\\System32\\cmd.exe"] {
        let cmd = pane_shell_command_builder_for_target(
            PaneShellConfig::new(shell, crate::config::ShellModeConfig::Login),
            ShellLaunchTarget::Windows,
        )
        .unwrap();

        assert!(!cmd.is_default_prog(), "shell {shell:?}");
        assert_eq!(
            cmd.get_argv(),
            &[std::ffi::OsString::from(shell)],
            "shell {shell:?}"
        );
    }
}

#[test]
fn windows_login_powershell_builder_injects_prompt_cwd_shell_integration() {
    for shell in [
        "powershell.exe",
        "pwsh.exe",
        "C:\\Program Files\\PowerShell\\7\\pwsh.exe",
    ] {
        let cmd = pane_shell_command_builder_for_target(
            PaneShellConfig::new(shell, crate::config::ShellModeConfig::Login),
            ShellLaunchTarget::Windows,
        )
        .unwrap();

        assert_eq!(
            cmd.get_argv(),
            &[
                std::ffi::OsString::from(shell),
                std::ffi::OsString::from("-NoExit"),
                std::ffi::OsString::from("-Command"),
                std::ffi::OsString::from(WINDOWS_POWERSHELL_SHELL_INTEGRATION_COMMAND),
            ],
            "shell {shell:?}"
        );
    }
}

#[test]
fn windows_login_shell_args_maps_posix_shells_to_login_flag() {
    for shell in [
        "sh",
        "sh.exe",
        "bash",
        "bash.exe",
        "BASH.EXE",
        "zsh",
        "zsh.exe",
        "ksh",
        "dash",
        "ash",
        "mksh",
        "fish",
        "fish.exe",
        "csh",
        "csh.exe",
        "tcsh",
        "tcsh.exe",
        "C:\\Program Files\\Git\\bin\\bash.exe",
    ] {
        assert_eq!(
            windows_login_shell_args(shell),
            &["-l"],
            "shell {shell:?} should get the login flag"
        );
    }
}

#[test]
fn windows_login_shell_args_omits_flag_for_shells_without_login_concept() {
    for shell in [
        "cmd",
        "cmd.exe",
        "powershell",
        "powershell.exe",
        "pwsh",
        "pwsh.exe",
        "nu",
        "nu.exe",
        "C:\\Windows\\System32\\cmd.exe",
    ] {
        assert_eq!(
            windows_login_shell_args(shell),
            &[] as &[&str],
            "shell {shell:?} must not get a login flag"
        );
    }
}

#[test]
fn auto_shell_builder_keeps_direct_shell_on_non_macos_target() {
    let cmd = pane_shell_command_builder_for_target(
        PaneShellConfig::new("/bin/sh", crate::config::ShellModeConfig::Auto),
        ShellLaunchTarget::OtherUnix,
    )
    .unwrap();
    assert!(!cmd.is_default_prog());
    assert_eq!(cmd.get_argv(), &[std::ffi::OsString::from("/bin/sh")]);
}

#[test]
fn windows_powershell_builder_injects_prompt_cwd_shell_integration() {
    for shell in [
        "powershell.exe",
        "pwsh.exe",
        "C:\\Program Files\\PowerShell\\7\\pwsh.exe",
    ] {
        let cmd = pane_shell_command_builder_for_target(
            PaneShellConfig::new(shell, crate::config::ShellModeConfig::NonLogin),
            ShellLaunchTarget::Windows,
        )
        .unwrap();

        assert_eq!(
            cmd.get_argv(),
            &[
                std::ffi::OsString::from(shell),
                std::ffi::OsString::from("-NoExit"),
                std::ffi::OsString::from("-Command"),
                std::ffi::OsString::from(WINDOWS_POWERSHELL_SHELL_INTEGRATION_COMMAND),
            ]
        );
    }

    let script = WINDOWS_POWERSHELL_SHELL_INTEGRATION_COMMAND;
    let cwd_sync = script
        .find("[Environment]::CurrentDirectory = $loc.ProviderPath")
        .expect("wrapper must synchronize the Win32 process cwd");
    let osc_report = script.find("]9;9;").expect("wrapper must emit OSC 9;9");
    assert!(cwd_sync < osc_report, "cwd sync must precede OSC report");
    assert!(
        script.contains("$global:__HerdrOriginalPrompt = $function:prompt"),
        "must wrap the profile-defined prompt: {script}"
    );
    assert!(
        script.contains("$null -eq $global:__HerdrOriginalPrompt"),
        "wrap must be idempotent for nested sessions: {script}"
    );
    assert!(
        script.contains("'FileSystem'"),
        "must not report non-filesystem provider paths: {script}"
    );
    assert!(
        !script.contains('"'),
        "double quotes corrupt the powershell.exe command-line round-trip: {script}"
    );
    let invoke_original = script
        .find("@(& $global:__HerdrOriginalPrompt)")
        .expect("wrapper must invoke the original prompt");
    let cwd_lookup = script
        .find("$loc =")
        .expect("wrapper must look up the current location");
    assert!(
        invoke_original < cwd_lookup,
        "original prompt must run first or $? is reset before a status-aware prompt reads it: {script}"
    );
}

#[test]
fn windows_non_powershell_builder_launches_plain_shell() {
    let cmd = pane_shell_command_builder_for_target(
        PaneShellConfig::new("cmd.exe", crate::config::ShellModeConfig::NonLogin),
        ShellLaunchTarget::Windows,
    )
    .unwrap();

    assert_eq!(cmd.get_argv(), &[std::ffi::OsString::from("cmd.exe")]);
}

#[test]
fn unix_powershell_builder_launches_plain_shell() {
    let cmd = pane_shell_command_builder_for_target(
        PaneShellConfig::new("pwsh", crate::config::ShellModeConfig::NonLogin),
        ShellLaunchTarget::OtherUnix,
    )
    .unwrap();

    assert_eq!(cmd.get_argv(), &[std::ffi::OsString::from("pwsh")]);
}

#[test]
fn windows_powershell_pane_shell_predicate_requires_windows_and_powershell() {
    for mode in [
        crate::config::ShellModeConfig::NonLogin,
        crate::config::ShellModeConfig::Login,
    ] {
        let pwsh = PaneShellConfig::new("pwsh.exe", mode);
        assert!(
            uses_windows_powershell_pane_shell_for_target(pwsh, ShellLaunchTarget::Windows),
            "mode {mode:?}"
        );
        assert!(!uses_windows_powershell_pane_shell_for_target(
            pwsh,
            ShellLaunchTarget::OtherUnix
        ));
        assert!(!uses_windows_powershell_pane_shell_for_target(
            pwsh,
            ShellLaunchTarget::Macos
        ));
    }
    assert!(!uses_windows_powershell_pane_shell_for_target(
        PaneShellConfig::new("cmd.exe", crate::config::ShellModeConfig::NonLogin),
        ShellLaunchTarget::Windows
    ));
    assert!(!uses_windows_powershell_pane_shell_for_target(
        PaneShellConfig::new("cmd.exe", crate::config::ShellModeConfig::Login),
        ShellLaunchTarget::Windows
    ));
}

#[test]
fn login_shell_builder_rejects_missing_shell_instead_of_falling_back() {
    let err = pane_shell_command_builder_for_target(
        PaneShellConfig::new(
            "/__herdr_missing_shell__",
            crate::config::ShellModeConfig::Login,
        ),
        ShellLaunchTarget::OtherUnix,
    )
    .unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::NotFound);
}

#[cfg(unix)]
#[test]
fn login_shell_builder_resolves_bare_shell_names_from_path() {
    let _lock = crate::integration::integration_env_lock();
    let base = std::env::temp_dir().join(format!(
        "herdr-login-shell-path-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let bin = base.join("bin");
    std::fs::create_dir_all(&bin).unwrap();
    let shell = bin.join("fake-shell");
    std::fs::write(&shell, "#!/bin/sh\nexit 0\n").unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&shell, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    let original_path = std::env::var_os("PATH");
    std::env::set_var("PATH", &bin);

    let cmd = pane_shell_command_builder_for_target(
        PaneShellConfig::new("fake-shell", crate::config::ShellModeConfig::Login),
        ShellLaunchTarget::OtherUnix,
    )
    .unwrap();

    assert!(cmd.is_default_prog());
    assert_eq!(
        cmd.get_env("SHELL").and_then(std::ffi::OsStr::to_str),
        shell.to_str()
    );
    match original_path {
        Some(path) => std::env::set_var("PATH", path),
        None => std::env::remove_var("PATH"),
    }
    let _ = std::fs::remove_dir_all(base);
}

#[cfg(unix)]
#[test]
fn login_shell_resolution_preserves_shell_paths() {
    assert_eq!(resolve_shell_for_login_mode("/bin/sh").unwrap(), "/bin/sh");
}

#[test]
fn non_login_shell_builder_execs_resolved_shell_directly() {
    let cmd = pane_shell_command_builder(PaneShellConfig::new(
        "/bin/sh",
        crate::config::ShellModeConfig::NonLogin,
    ))
    .unwrap();
    assert!(!cmd.is_default_prog());
    assert_eq!(cmd.get_argv(), &[std::ffi::OsString::from("/bin/sh")]);
}

#[cfg(unix)]
#[test]
fn pane_terminal_identity_overrides_outer_terminal_env() {
    let output = capture_shell_output("printf '%s\\n%s\\n' \"$TERM\" \"$COLORTERM\"", &[]);
    assert_eq!(output, "xterm-256color\ntruecolor\n");
}

#[cfg(unix)]
#[test]
fn pane_terminal_identity_allows_explicit_override() {
    let output = capture_shell_output(
        "printf '%s\\n%s\\n' \"$TERM\" \"$COLORTERM\"",
        &[("TERM", "vt100"), ("COLORTERM", "24bit")],
    );
    assert_eq!(output, "vt100\n24bit\n");
}

#[cfg(unix)]
#[tokio::test]
async fn handoff_history_ansi_captures_primary_screen() {
    let runtime =
        PaneRuntime::test_with_scrollback_bytes(40, 5, 4096, b"handoff-primary-history\r\n");

    let history = runtime.handoff_history_ansi().unwrap();

    assert!(history.contains("handoff-primary-history"));
}

#[cfg(unix)]
#[tokio::test]
async fn handoff_history_ansi_skips_alternate_screen() {
    let runtime =
        PaneRuntime::test_with_scrollback_bytes(40, 5, 4096, b"primary\r\n\x1b[?1049halt-screen");

    assert!(runtime.handoff_history_ansi().is_none());
}

#[cfg(unix)]
#[tokio::test]
async fn ended_handoff_keeps_persistence_cwd_when_pid_is_reused() {
    let (runtime, _rx) = PaneRuntime::test_with_channel(80, 24);
    assert!(runtime.child_wait_completed.is_none());
    let saved = std::env::temp_dir().join("saved-handoff-cwd");
    *runtime.persistence_cwd.lock().unwrap() = Some(saved.clone());
    // A different live process now owns the imported shell's numeric PID.
    runtime
        .child_pid
        .store(std::process::id(), Ordering::Release);
    runtime.cwd_process_exited.store(true, Ordering::Release);
    assert_eq!(runtime.cwd_for_persistence(), Some(saved));
    *runtime.persistence_cwd.lock().unwrap() = None;
    assert_eq!(runtime.cwd_for_persistence(), None);
}

#[cfg(unix)]
#[tokio::test]
async fn handoff_runtime_state_captures_terminal_input_and_title_state() {
    let runtime = PaneRuntime::test_with_screen_bytes(
        80,
        24,
        b"\x1b[>5u\x1b[>4;2m\x1b[?1h\x1b[?2004h\x1b[?1004h\x1b[?1002h\x1b[?1006h\x1b[?2031h",
    );

    runtime.test_process_pty_bytes("\x1b]2;✳ 修复🙂标题\x1b\\".as_bytes());
    runtime.terminal.clear_agent_osc_state();
    assert_eq!(runtime.agent_osc_title(), "");
    let pane = runtime.handoff_runtime_state(12);

    assert_eq!(pane.keyboard_protocol_flags, 5);
    assert_eq!(pane.terminal_title.as_deref(), Some("✳ 修复🙂标题"));
    assert_eq!(
        pane.input_state,
        Some(InputState {
            alternate_screen: false,
            application_cursor: true,
            bracketed_paste: true,
            focus_reporting: true,
            mouse_protocol_mode: crate::input::MouseProtocolMode::ButtonMotion,
            mouse_protocol_encoding: crate::input::MouseProtocolEncoding::Sgr,
            mouse_alternate_scroll: true,
            modify_other_keys: true,
            color_scheme_reporting: true,
        })
    );
}

#[cfg(unix)]
#[test]
fn truncate_handoff_history_keeps_recent_utf8_boundary() {
    let history = format!("old\n{}\nrecent\n", "é".repeat(8));

    let truncated = truncate_handoff_history(history, 20);

    assert_eq!(truncated, "recent\n");
    assert!(truncated.is_char_boundary(0));
}

#[cfg(unix)]
#[test]
fn truncate_handoff_history_drops_partial_long_line() {
    let history = format!("old\n{}", "x".repeat(64));

    let truncated = truncate_handoff_history(history, 12);

    assert!(truncated.is_empty());
}

#[tokio::test]
async fn compression_permit_survives_an_aborted_async_waiter() {
    let semaphore = Arc::new(tokio::sync::Semaphore::new(1));
    let permit = semaphore.clone().acquire_owned().await.unwrap();
    let (started_tx, started_rx) = tokio::sync::oneshot::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    let handle = spawn_blocking_with_compression_permit(permit, move || {
        let _ = started_tx.send(());
        let _ = release_rx.recv();
    });
    started_rx.await.unwrap();

    handle.abort();
    assert!(semaphore.clone().try_acquire_owned().is_err());

    release_tx.send(()).unwrap();
    handle.await.unwrap();
    assert!(semaphore.try_acquire_owned().is_ok());
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[tokio::test]
async fn compression_task_rechecks_history_after_a_read() {
    let suffix = "x".repeat(66);
    let history = (1..=2_000)
        .map(|line| format!("{line:05} {suffix}\r\n"))
        .collect::<String>();
    let runtime = PaneRuntime::test_with_scrollback_bytes(80, 24, 20_000_000, history.as_bytes());

    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        while runtime.compression.completed_passes() == 0 {
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
    let completed_before_read = runtime.compression.completed_passes();

    let snapshot = runtime.recent_unwrapped_text_snapshot(usize::MAX);
    assert!(snapshot.text.contains("00001 "));
    assert!(snapshot.text.contains("02000 "));

    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        while runtime.compression.completed_passes() == completed_before_read {
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[tokio::test]
async fn compressed_scrollback_survives_shrink_and_grow_resize() {
    let suffix = "x".repeat(66);
    let history = (1..=2_000)
        .map(|line| format!("{line:05} {suffix}\r\n"))
        .collect::<String>();
    let runtime = PaneRuntime::test_with_scrollback_bytes(80, 45, 20_000_000, history.as_bytes());

    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        while runtime.compression.completed_passes() == 0 {
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();

    runtime.resize(21, 80, 0, 0);
    let completed_after_shrink = runtime.compression.completed_passes();
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        while runtime.compression.completed_passes() == completed_after_shrink {
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();

    runtime.resize(45, 80, 0, 0);

    assert_eq!(runtime.current_size(), (45, 80));
    assert_eq!(runtime.terminal_dimensions(), Some((80, 45)));
    assert_eq!(runtime.scroll_metrics().unwrap().viewport_rows, 45);
    let snapshot = runtime.recent_unwrapped_text_snapshot(usize::MAX);
    assert!(snapshot.text.contains("00001 "));
    assert!(snapshot.text.contains("02000 "));
}

#[tokio::test]
async fn focus_events_are_forwarded_when_enabled() {
    let (tx, mut rx) = mpsc::channel(4);
    let (resize_tx, _resize_rx) = watch::channel((80, 24, 0, 0));
    let mut terminal = crate::ghostty::Terminal::new(80, 24, 0).unwrap();
    terminal
        .mode_set(crate::ghostty::MODE_FOCUS_EVENT, true)
        .unwrap();
    let pane_id = PaneId::from_raw(0);
    let terminal = Arc::new(GhosttyPaneTerminal::new(terminal, tx.clone()).unwrap());
    let compression = TerminalCompressionTask::spawn(pane_id, terminal.clone());
    let runtime = PaneRuntime {
        self_reported_agent_active: Arc::new(AtomicBool::new(false)),
        cwd_process_exited: Arc::new(AtomicBool::new(false)),
        persistence_cwd: Mutex::new(None),
        pane_id,
        terminal,
        io: PaneRuntimeIo::TestChannel {
            sender: tx,
            resize_tx,
        },
        current_size: Cell::new((80, 24, 0, 0)),
        child_pid: Arc::new(AtomicU32::new(0)),
        reported_cwd: Arc::new(Mutex::new(None)),
        child_wait_completed: None,
        kitty_keyboard_flags: Arc::new(AtomicU16::new(0)),
        content_seq: Arc::new(AtomicU64::new(0)),
        content_write_lock: Arc::new(Mutex::new(())),
        detection_content_seq: Arc::new(AtomicU64::new(0)),
        full_lifecycle_authority_active: Arc::new(AtomicBool::new(false)),
        detect_reset_notify: Arc::new(Notify::new()),
        pending_release: Arc::new(Mutex::new(None)),
        preserve_processes_on_drop: true,
        #[cfg(windows)]
        process_job: None,
        compression,
        detect_handle: Some(tokio::spawn(async {}).abort_handle()),
    };

    assert!(runtime.try_send_focus_event(crate::ghostty::FocusEvent::Gained));
    assert_eq!(rx.recv().await.unwrap(), Bytes::from_static(b"\x1b[I"));
}

#[tokio::test]
async fn focus_events_are_suppressed_when_disabled() {
    let (tx, mut rx) = mpsc::channel(4);
    let (resize_tx, _resize_rx) = watch::channel((80, 24, 0, 0));
    let terminal = crate::ghostty::Terminal::new(80, 24, 0).unwrap();
    let pane_id = PaneId::from_raw(0);
    let terminal = Arc::new(GhosttyPaneTerminal::new(terminal, tx.clone()).unwrap());
    let compression = TerminalCompressionTask::spawn(pane_id, terminal.clone());
    let runtime = PaneRuntime {
        self_reported_agent_active: Arc::new(AtomicBool::new(false)),
        cwd_process_exited: Arc::new(AtomicBool::new(false)),
        persistence_cwd: Mutex::new(None),
        pane_id,
        terminal,
        io: PaneRuntimeIo::TestChannel {
            sender: tx,
            resize_tx,
        },
        current_size: Cell::new((80, 24, 0, 0)),
        child_pid: Arc::new(AtomicU32::new(0)),
        reported_cwd: Arc::new(Mutex::new(None)),
        child_wait_completed: None,
        kitty_keyboard_flags: Arc::new(AtomicU16::new(0)),
        content_seq: Arc::new(AtomicU64::new(0)),
        content_write_lock: Arc::new(Mutex::new(())),
        detection_content_seq: Arc::new(AtomicU64::new(0)),
        full_lifecycle_authority_active: Arc::new(AtomicBool::new(false)),
        detect_reset_notify: Arc::new(Notify::new()),
        pending_release: Arc::new(Mutex::new(None)),
        preserve_processes_on_drop: true,
        #[cfg(windows)]
        process_job: None,
        compression,
        detect_handle: Some(tokio::spawn(async {}).abort_handle()),
    };

    assert!(!runtime.try_send_focus_event(crate::ghostty::FocusEvent::Gained));
    assert!(
        tokio::time::timeout(std::time::Duration::from_millis(10), rx.recv())
            .await
            .is_err()
    );
}

#[tokio::test]
async fn subscribed_idle_child_receives_color_scheme_transition() {
    let (runtime, mut rx) = PaneRuntime::test_with_channel(80, 24);
    runtime.apply_host_terminal_appearance(Some(crate::host_term::theme::HostAppearance::Dark));
    runtime.test_process_pty_bytes(b"\x1b[?2031h");

    runtime.apply_host_terminal_appearance(Some(crate::host_term::theme::HostAppearance::Light));

    assert_eq!(rx.recv().await, Some(Bytes::from_static(b"\x1b[?997;2n")));
}

#[test]
fn foreground_shell_reports_process_exit_before_clearing_agent() {
    assert_eq!(
        foreground_shell_agent_action(
            Some(Agent::Codex),
            None,
            true,
            false,
            AgentJobStatus::Unknown
        ),
        ForegroundShellAgentAction::ReportProcessExit
    );
    assert_eq!(
        foreground_shell_agent_action(
            Some(Agent::Codex),
            None,
            true,
            true,
            AgentJobStatus::Unknown
        ),
        ForegroundShellAgentAction::ClearAgent
    );
}

#[test]
fn same_agent_after_reported_exit_is_a_replacement_process() {
    assert_eq!(
        foreground_shell_agent_action(
            Some(Agent::Pi),
            Some(Agent::Pi),
            false,
            true,
            AgentJobStatus::Unknown
        ),
        ForegroundShellAgentAction::ReportReplacementProcess
    );
}

#[test]
fn unknown_non_shell_foreground_job_is_not_immediate_clear_signal() {
    assert_eq!(
        foreground_shell_agent_action(
            Some(Agent::Claude),
            None,
            false,
            false,
            AgentJobStatus::Unknown
        ),
        ForegroundShellAgentAction::ObserveProbe
    );
}

#[test]
fn shell_in_front_of_a_live_agent_job_holds_the_agent() {
    for foreground_is_pane_shell in [true, false] {
        assert_eq!(
            foreground_shell_agent_action(
                Some(Agent::Claude),
                None,
                foreground_is_pane_shell,
                false,
                AgentJobStatus::Background
            ),
            ForegroundShellAgentAction::HoldBackgroundAgent
        );
    }
}

#[test]
fn held_agent_job_exit_is_reported_behind_any_foreground_job() {
    for foreground_is_pane_shell in [true, false] {
        assert_eq!(
            foreground_shell_agent_action(
                Some(Agent::Pi),
                None,
                foreground_is_pane_shell,
                false,
                AgentJobStatus::ExitedInBackground
            ),
            ForegroundShellAgentAction::ReportProcessExit
        );
    }
}

/// Drives `observe_foreground_agent` the way the detection loops do, against
/// a fake process table of `pid -> (start token, process group)`.
mod held_agent {
    use super::*;
    use std::cell::RefCell;
    use std::collections::HashMap;

    pub(super) const SHELL: u32 = 10;
    pub(super) const WRAPPER_JOB: u32 = 20;
    pub(super) const AGENT_PID: u32 = 21;
    const AGENT_START: u64 = 7_000;

    #[derive(Default)]
    pub(super) struct FakeProcesses(RefCell<HashMap<u32, (u64, u32)>>);

    impl FakeProcesses {
        pub(super) fn spawn(&self, pid: u32, start_token: u64, group: u32) {
            self.0.borrow_mut().insert(pid, (start_token, group));
        }

        pub(super) fn exit(&self, pid: u32) {
            self.0.borrow_mut().remove(&pid);
        }
    }

    impl AgentProcessLiveness for FakeProcesses {
        fn start_token(&self, pid: u32) -> Option<u64> {
            self.0
                .borrow()
                .get(&pid)
                .map(|(start_token, _)| *start_token)
        }

        fn live_process_group(&self, shell_pid: u32, pid: u32, start_token: u64) -> Option<u32> {
            assert_eq!(shell_pid, SHELL);
            self.0
                .borrow()
                .get(&pid)
                .filter(|(token, _)| *token == start_token)
                .map(|(_, group)| *group)
        }
    }

    pub(super) struct Pane {
        pub(super) presence: AgentDetectionPresence,
        pub(super) job: AgentJobTracker,
        pub(super) processes: FakeProcesses,
        pending_clear: bool,
        exit_reported: bool,
    }

    impl Pane {
        /// An agent process `AGENT_PID` under a wrapper that leads its job.
        pub(super) fn with_agent(agent: Agent) -> Self {
            let processes = FakeProcesses::default();
            processes.spawn(WRAPPER_JOB, 6_000, WRAPPER_JOB);
            processes.spawn(AGENT_PID, AGENT_START, WRAPPER_JOB);
            let mut pane = Self {
                presence: AgentDetectionPresence::from_agent(None),
                job: AgentJobTracker::default(),
                processes,
                pending_clear: false,
                exit_reported: false,
            };
            let (_, acquired) = pane.probe(Some(agent), WRAPPER_JOB);
            assert!(acquired);
            pane
        }

        pub(super) fn probe(
            &mut self,
            agent: Option<Agent>,
            foreground_group: u32,
        ) -> (ForegroundShellAgentAction, bool) {
            self.probe_process(agent, AGENT_PID, foreground_group)
        }

        pub(super) fn probe_process(
            &mut self,
            agent: Option<Agent>,
            agent_pid: u32,
            foreground_group: u32,
        ) -> (ForegroundShellAgentAction, bool) {
            let result = observe_foreground_agent(
                &mut self.presence,
                &mut self.job,
                &mut self.pending_clear,
                &mut self.exit_reported,
                ForegroundAgentObservation {
                    shell_pid: SHELL,
                    agent,
                    agent_pid: agent.map(|_| agent_pid),
                    process_group_id: Some(foreground_group),
                    foreground_is_pane_shell: foreground_group == SHELL,
                },
                &self.processes,
                PaneId::from_raw(1),
            );
            // The loop publishes the pending exit before the next probe.
            if self.pending_clear {
                self.exit_reported = true;
            }
            result
        }

        pub(super) fn assert_held_while_shell_in_front(&mut self) {
            for _ in 0..(AGENT_MISS_CONFIRMATION_ATTEMPTS + 2) {
                assert_eq!(
                    self.probe(None, SHELL),
                    (ForegroundShellAgentAction::HoldBackgroundAgent, false)
                );
            }
            assert!(self.job.in_background());
        }

        pub(super) fn assert_exit_reported_then_cleared(&mut self) {
            assert_eq!(
                self.probe(None, SHELL),
                (ForegroundShellAgentAction::ReportProcessExit, false)
            );
            assert_eq!(
                self.probe(None, SHELL),
                (ForegroundShellAgentAction::ClearAgent, true)
            );
            assert_eq!(self.presence.current_agent(), None);
            assert!(!self.job.in_background());
        }
    }
}

#[test]
fn suspend_command_and_resume_publish_no_agent_transition() {
    let mut pane = held_agent::Pane::with_agent(Agent::Claude);

    // ctrl-z: the shell is in front, the stopped agent is alive.
    pane.assert_held_while_shell_in_front();
    // A plain command runs in front of the stopped agent.
    for _ in 0..(AGENT_MISS_CONFIRMATION_ATTEMPTS + 2) {
        assert_eq!(
            pane.probe(None, 30),
            (ForegroundShellAgentAction::HoldBackgroundAgent, false)
        );
    }
    // fg: the same agent is back in front.
    assert_eq!(
        pane.probe(Some(Agent::Claude), held_agent::WRAPPER_JOB),
        (ForegroundShellAgentAction::ObserveProbe, false)
    );
    assert_eq!(pane.presence.current_agent(), Some(Agent::Claude));
    assert!(!pane.job.in_background());

    // A real exit afterwards still reports and clears.
    pane.processes.exit(held_agent::AGENT_PID);
    pane.processes.exit(held_agent::WRAPPER_JOB);
    pane.assert_exit_reported_then_cleared();
}

#[test]
fn agent_killed_while_suspended_reports_its_exit() {
    let mut pane = held_agent::Pane::with_agent(Agent::Pi);
    pane.assert_held_while_shell_in_front();

    // `kill -9 %1`: the whole stopped job is gone.
    pane.processes.exit(held_agent::AGENT_PID);
    pane.processes.exit(held_agent::WRAPPER_JOB);

    pane.assert_exit_reported_then_cleared();
}

#[test]
fn held_agent_exit_is_reported_while_its_wrapper_survives() {
    let mut pane = held_agent::Pane::with_agent(Agent::Pi);
    pane.assert_held_while_shell_in_front();

    // The agent dies; the wrapper that leads its job lives on.
    pane.processes.exit(held_agent::AGENT_PID);

    pane.assert_exit_reported_then_cleared();
}

#[test]
fn held_agent_pid_reused_by_another_process_reports_exit() {
    let mut pane = held_agent::Pane::with_agent(Agent::Claude);
    pane.assert_held_while_shell_in_front();

    // The agent exits and an unrelated process in the same job gets its pid.
    pane.processes.exit(held_agent::AGENT_PID);
    pane.processes
        .spawn(held_agent::AGENT_PID, 9_000, held_agent::WRAPPER_JOB);

    pane.assert_exit_reported_then_cleared();
}

#[test]
fn same_kind_agent_started_in_front_of_a_held_one_replaces_it() {
    let mut pane = held_agent::Pane::with_agent(Agent::Claude);
    pane.assert_held_while_shell_in_front();

    // A second Claude starts in front of the suspended one.
    pane.processes.spawn(31, 9_000, 30);
    assert_eq!(
        pane.probe_process(Some(Agent::Claude), 31, 30),
        (ForegroundShellAgentAction::ReportProcessExit, false)
    );
    assert_eq!(
        pane.probe_process(Some(Agent::Claude), 31, 30),
        (ForegroundShellAgentAction::ReportReplacementProcess, true)
    );
    assert!(!pane.job.in_background());
}

#[test]
fn same_kind_agent_reusing_the_held_pid_replaces_it() {
    let mut pane = held_agent::Pane::with_agent(Agent::Claude);
    pane.assert_held_while_shell_in_front();

    pane.processes.exit(held_agent::AGENT_PID);
    pane.processes.spawn(held_agent::AGENT_PID, 9_000, 30);

    assert_eq!(
        pane.probe(Some(Agent::Claude), 30),
        (ForegroundShellAgentAction::ReportProcessExit, false)
    );
    assert_eq!(
        pane.probe(Some(Agent::Claude), 30),
        (ForegroundShellAgentAction::ReportReplacementProcess, true)
    );
}

#[test]
fn held_agent_under_hook_authority_is_reprobed_on_the_identified_cadence() {
    let mut pane = held_agent::Pane::with_agent(Agent::Pi);
    pane.assert_held_while_shell_in_front();
    pane.processes.exit(held_agent::AGENT_PID);
    pane.processes.exit(held_agent::WRAPPER_JOB);

    // Detection ticks every 300 ms; lifecycle hooks own the pane, and the
    // foreground group stays the shell's, so only the cadence can probe.
    let tick = std::time::Duration::from_millis(300);
    let mut since_check = std::time::Duration::ZERO;
    loop {
        since_check += tick;
        assert!(
            since_check <= PROCESS_RECHECK_IDENTIFIED + tick,
            "never reprobed"
        );
        let input = ProcessProbeInput {
            current_agent: pane.presence.current_agent(),
            foreground_pgid: Some(held_agent::SHELL),
            last_foreground_pgid: Some(held_agent::SHELL),
            elapsed_since_process_check: since_check,
            ..process_probe_input()
        };
        if should_check_foreground_process(true, pane.job.in_background(), input) {
            break;
        }
    }

    assert!(since_check >= PROCESS_RECHECK_IDENTIFIED);
    pane.assert_exit_reported_then_cleared();
}

#[tokio::test]
async fn first_agent_acquisition_keeps_osc_evidence_replacement_clears_it() {
    let runtime = PaneRuntime::test_with_screen_bytes(80, 24, b"");
    runtime.test_process_pty_bytes(b"\x1b]2;startup title\x1b\\\x1b]9;4;1;\x1b\\");

    clear_osc_evidence_for_agent_transition(&runtime.terminal, None);
    assert_eq!(runtime.agent_osc_title(), "startup title");
    assert_eq!(runtime.agent_osc_progress(), "4;1;");

    clear_osc_evidence_for_agent_transition(&runtime.terminal, Some(Agent::Claude));
    assert_eq!(runtime.agent_osc_title(), "");
    assert_eq!(runtime.agent_osc_progress(), "");
}

#[test]
fn reported_process_exit_clears_before_unknown_foreground_probe() {
    assert_eq!(
        foreground_shell_agent_action(
            Some(Agent::Claude),
            None,
            false,
            true,
            AgentJobStatus::Unknown
        ),
        ForegroundShellAgentAction::ClearAgent
    );
}

#[test]
fn foreground_agent_job_is_not_clear_signal() {
    assert_eq!(
        foreground_shell_agent_action(
            Some(Agent::Claude),
            Some(Agent::OpenCode),
            true,
            false,
            AgentJobStatus::Unknown
        ),
        ForegroundShellAgentAction::ObserveProbe
    );
}

fn foreground_process(pid: u32, name: &str) -> crate::platform::ForegroundProcess {
    crate::platform::ForegroundProcess {
        pid,
        name: name.to_string(),
        argv0: None,
        argv: None,
        cmdline: None,
    }
}

#[test]
fn foreground_agent_hint_accepts_pane_shell_environment() {
    let job = crate::platform::ForegroundJob {
        process_group_id: 42,
        processes: vec![foreground_process(42, "bash")],
    };

    assert_eq!(
        agent_hint_for_foreground_job_members(&job, |pid| { (pid == 42).then_some(Agent::Claude) }),
        Some((Agent::Claude, 42))
    );
}

#[test]
fn foreground_agent_hint_accepts_non_leader_foreground_process_environment() {
    let job = crate::platform::ForegroundJob {
        process_group_id: 99,
        processes: vec![
            foreground_process(99, "fence"),
            foreground_process(100, "pi"),
        ],
    };

    assert_eq!(
        agent_hint_for_foreground_job_members(&job, |pid| { (pid == 100).then_some(Agent::Codex) }),
        Some((Agent::Codex, 100))
    );
}

#[test]
fn foreground_agent_hint_wins_over_process_name_detection() {
    let job = crate::platform::ForegroundJob {
        process_group_id: 99,
        processes: vec![foreground_process(99, "codex")],
    };

    let result = probe_foreground_process_from_jobs(
        42,
        Some(99),
        Some(job),
        || None,
        |pid| (pid == 99).then_some(Agent::Claude),
    );

    assert_eq!(result.agent, Some(Agent::Claude));
    assert_eq!(result.process_name.as_deref(), Some("claude"));
}

#[test]
fn foreground_agent_hint_on_inherited_child_environment_is_authoritative() {
    let job = crate::platform::ForegroundJob {
        process_group_id: 99,
        processes: vec![foreground_process(99, "vim")],
    };

    let result = probe_foreground_process_from_jobs(
        42,
        Some(99),
        None,
        || Some(job),
        |pid| (pid == 99).then_some(Agent::Claude),
    );

    assert_eq!(result.agent, Some(Agent::Claude));
    assert_eq!(result.process_name.as_deref(), Some("claude"));
}

#[test]
fn non_leader_agent_hint_does_not_override_identifiable_leader() {
    let job = crate::platform::ForegroundJob {
        process_group_id: 99,
        processes: vec![
            foreground_process(99, "codex"),
            foreground_process(100, "vim"),
        ],
    };

    let result = probe_foreground_process_from_jobs(
        42,
        Some(99),
        None,
        || Some(job),
        |pid| (pid == 100).then_some(Agent::Claude),
    );

    assert_eq!(result.agent, Some(Agent::Codex));
    assert_eq!(result.agent_pid, Some(99));
    assert_eq!(result.process_name.as_deref(), Some("codex"));
}

#[test]
fn probe_reports_the_agent_process_behind_an_unrecognized_job_leader() {
    let job = crate::platform::ForegroundJob {
        process_group_id: 99,
        processes: vec![
            foreground_process(99, "some_wrapper"),
            foreground_process(100, "claude"),
        ],
    };

    let result = probe_foreground_process_from_jobs(42, Some(99), None, || Some(job), |_| None);

    assert_eq!(result.agent, Some(Agent::Claude));
    assert_eq!(result.agent_pid, Some(100));
    assert_eq!(result.process_group_id, Some(99));
}

#[test]
fn non_leader_agent_hint_wins_when_leader_is_unidentified() {
    let job = crate::platform::ForegroundJob {
        process_group_id: 99,
        processes: vec![
            foreground_process(99, "some_vm"),
            foreground_process(100, "vim"),
        ],
    };

    let result = probe_foreground_process_from_jobs(
        42,
        Some(99),
        None,
        || Some(job),
        |pid| (pid == 100).then_some(Agent::Claude),
    );

    assert_eq!(result.agent, Some(Agent::Claude));
    assert_eq!(result.process_name.as_deref(), Some("claude"));
}

fn process_probe_input() -> ProcessProbeInput {
    ProcessProbeInput {
        current_agent: None,
        suppressed_agent: None,
        foreground_pgid: Some(42),
        last_foreground_pgid: Some(42),
        has_process_probe: true,
        acquisition_age: None,
        pending_foreground_shell_clear: false,
        pending_restore_probe: false,
        elapsed_since_process_check: std::time::Duration::from_secs(1),
    }
}

#[test]
fn windows_foreground_observation_schedule_preserves_lifecycle_checks() {
    let quiet = ProcessProbeInput {
        current_agent: Some(Agent::Codex),
        ..process_probe_input()
    };
    let before_safety_bound = PROCESS_RECHECK_IDENTIFIED - std::time::Duration::from_millis(1);
    let content_retry = std::time::Duration::from_millis(300);
    let observe = |lifecycle, content_changed, elapsed, input| {
        should_observe_foreground_process_group(lifecycle, content_changed, elapsed, input)
    };
    let content_due = |last: Option<u64>, current, elapsed| {
        last != Some(current) && (last.is_some() || elapsed >= content_retry)
    };

    assert!(!observe(false, false, before_safety_bound, quiet));
    assert!(observe(false, true, before_safety_bound, quiet));
    assert!(observe(true, true, before_safety_bound, quiet));
    assert!(content_due(Some(0), 1, std::time::Duration::ZERO));
    assert!(!content_due(
        None,
        1,
        content_retry - std::time::Duration::from_millis(1)
    ));
    assert!(content_due(None, 1, content_retry));
    assert!(observe(
        false,
        false,
        before_safety_bound,
        ProcessProbeInput {
            elapsed_since_process_check: PROCESS_RECHECK_IDENTIFIED,
            ..quiet
        }
    ));
    assert!(observe(true, false, PROCESS_RECHECK_IDENTIFIED, quiet));

    for immediate in [
        ProcessProbeInput {
            has_process_probe: false,
            ..quiet
        },
        ProcessProbeInput {
            current_agent: None,
            acquisition_age: Some(std::time::Duration::ZERO),
            ..quiet
        },
        ProcessProbeInput {
            pending_restore_probe: true,
            ..quiet
        },
        ProcessProbeInput {
            suppressed_agent: Some(Agent::Codex),
            ..quiet
        },
        ProcessProbeInput {
            pending_foreground_shell_clear: true,
            ..quiet
        },
    ] {
        assert!(observe(false, false, std::time::Duration::ZERO, immediate));
    }
}

#[test]
fn unchanged_unidentified_foreground_group_skips_full_process_probe() {
    assert!(!should_probe_foreground_job(process_probe_input()));
}

#[test]
fn unidentified_foreground_group_change_runs_full_process_probe() {
    assert!(should_probe_foreground_job(ProcessProbeInput {
        foreground_pgid: Some(43),
        ..process_probe_input()
    }));
}

#[test]
fn unidentified_pane_gets_initial_process_probe() {
    assert!(should_probe_foreground_job(ProcessProbeInput {
        has_process_probe: false,
        ..process_probe_input()
    }));
}

#[test]
fn stable_unidentified_foreground_group_has_no_safety_process_probe() {
    assert!(!should_probe_foreground_job(ProcessProbeInput {
        elapsed_since_process_check: PROCESS_RECHECK_MISSING_FOREGROUND_GROUP,
        ..process_probe_input()
    }));
}

#[test]
fn unidentified_pane_without_foreground_group_uses_safety_process_probe() {
    assert!(!should_probe_foreground_job(ProcessProbeInput {
        foreground_pgid: None,
        last_foreground_pgid: None,
        ..process_probe_input()
    }));
    assert!(should_probe_foreground_job(ProcessProbeInput {
        foreground_pgid: None,
        last_foreground_pgid: None,
        elapsed_since_process_check: PROCESS_RECHECK_MISSING_FOREGROUND_GROUP,
        ..process_probe_input()
    }));
}

#[test]
fn unidentified_pane_probes_when_foreground_group_disappears() {
    assert!(should_probe_foreground_job(ProcessProbeInput {
        foreground_pgid: None,
        last_foreground_pgid: Some(42),
        ..process_probe_input()
    }));
}

#[test]
fn inferred_group_does_not_trigger_a_probe_on_every_tick() {
    let tracked = process_group_for_change_tracking(None, Some(300));
    assert_eq!(tracked, None);
    assert!(!should_probe_foreground_job(ProcessProbeInput {
        current_agent: Some(Agent::Claude),
        foreground_pgid: None,
        last_foreground_pgid: tracked,
        elapsed_since_process_check: std::time::Duration::from_millis(300),
        ..process_probe_input()
    }));
}

#[test]
fn pending_shell_clear_and_restore_force_process_probes() {
    assert!(should_probe_foreground_job(ProcessProbeInput {
        current_agent: Some(Agent::Codex),
        pending_foreground_shell_clear: true,
        ..process_probe_input()
    }));
    assert!(should_probe_foreground_job(ProcessProbeInput {
        current_agent: Some(Agent::Codex),
        pending_restore_probe: true,
        ..process_probe_input()
    }));
}

#[test]
fn lifecycle_authority_skips_stable_routine_process_probe() {
    assert!(should_skip_process_probe_for_lifecycle_authority(
        true,
        ProcessProbeInput {
            current_agent: Some(Agent::Pi),
            elapsed_since_process_check: PROCESS_RECHECK_IDENTIFIED,
            ..process_probe_input()
        }
    ));
    assert!(!should_skip_process_probe_for_lifecycle_authority(
        false,
        ProcessProbeInput {
            current_agent: Some(Agent::Pi),
            elapsed_since_process_check: PROCESS_RECHECK_IDENTIFIED,
            ..process_probe_input()
        }
    ));
}

#[test]
fn lifecycle_authority_keeps_periodic_probes_without_an_observed_group() {
    let input = ProcessProbeInput {
        current_agent: Some(Agent::Pi),
        foreground_pgid: None,
        last_foreground_pgid: None,
        elapsed_since_process_check: PROCESS_RECHECK_IDENTIFIED,
        ..process_probe_input()
    };
    assert!(!should_skip_process_probe_for_lifecycle_authority(
        true, input
    ));
    assert!(should_probe_foreground_job(input));
}

#[test]
fn lifecycle_authority_preserves_process_exit_and_release_probes() {
    assert!(!should_skip_process_probe_for_lifecycle_authority(
        true,
        ProcessProbeInput {
            current_agent: Some(Agent::Pi),
            pending_foreground_shell_clear: true,
            ..process_probe_input()
        }
    ));
    assert!(!should_skip_process_probe_for_lifecycle_authority(
        true,
        ProcessProbeInput {
            current_agent: Some(Agent::Pi),
            suppressed_agent: Some(Agent::Pi),
            ..process_probe_input()
        }
    ));
}

#[test]
fn lifecycle_authority_preserves_initial_and_foreground_group_change_probes() {
    assert!(!should_skip_process_probe_for_lifecycle_authority(
        true,
        ProcessProbeInput {
            current_agent: None,
            has_process_probe: false,
            ..process_probe_input()
        }
    ));
    assert!(!should_skip_process_probe_for_lifecycle_authority(
        true,
        ProcessProbeInput {
            current_agent: Some(Agent::Pi),
            foreground_pgid: Some(43),
            ..process_probe_input()
        }
    ));
}

#[test]
fn pending_release_forces_initial_process_probe() {
    assert!(should_probe_foreground_job(ProcessProbeInput {
        current_agent: Some(Agent::Codex),
        suppressed_agent: Some(Agent::Codex),
        has_process_probe: false,
        ..process_probe_input()
    }));
}

#[test]
fn pending_release_forces_process_probe_after_runtime_identity_clears() {
    assert!(should_probe_foreground_job(ProcessProbeInput {
        current_agent: None,
        suppressed_agent: Some(Agent::Codex),
        has_process_probe: false,
        ..process_probe_input()
    }));
}

#[test]
fn pending_release_skips_repeated_probe_when_foreground_group_is_stable() {
    assert!(!should_probe_foreground_job(ProcessProbeInput {
        current_agent: None,
        suppressed_agent: Some(Agent::Codex),
        ..process_probe_input()
    }));
}

#[test]
fn pending_release_probes_when_foreground_group_changes() {
    assert!(should_probe_foreground_job(ProcessProbeInput {
        current_agent: None,
        suppressed_agent: Some(Agent::Codex),
        foreground_pgid: Some(43),
        ..process_probe_input()
    }));
}

#[test]
fn acquisition_window_catches_delayed_same_group_wrapper_startup() {
    assert!(!should_probe_foreground_job(ProcessProbeInput {
        current_agent: None,
        acquisition_age: Some(std::time::Duration::from_millis(1250)),
        elapsed_since_process_check: PROCESS_ACQUISITION_FAST_RECHECK
            - std::time::Duration::from_millis(1),
        ..process_probe_input()
    }));
    assert!(should_probe_foreground_job(ProcessProbeInput {
        current_agent: None,
        acquisition_age: Some(std::time::Duration::from_millis(1250)),
        elapsed_since_process_check: PROCESS_ACQUISITION_FAST_RECHECK,
        ..process_probe_input()
    }));
    assert!(should_probe_foreground_job(ProcessProbeInput {
        current_agent: None,
        acquisition_age: Some(std::time::Duration::from_secs(5)),
        elapsed_since_process_check: PROCESS_ACQUISITION_SLOW_RECHECK,
        ..process_probe_input()
    }));
    assert!(!should_probe_foreground_job(ProcessProbeInput {
        current_agent: None,
        acquisition_age: Some(PROCESS_ACQUISITION_WINDOW + std::time::Duration::from_millis(1),),
        elapsed_since_process_check: PROCESS_ACQUISITION_SLOW_RECHECK,
        ..process_probe_input()
    }));
}

#[test]
fn content_change_starts_bounded_unidentified_acquisition_window() {
    let now = std::time::Instant::now();
    let mut acquisition_started_at = None;
    let mut last_content_change_at = None;

    sync_content_change_acquisition(
        None,
        None,
        false,
        true,
        now,
        &mut acquisition_started_at,
        &mut last_content_change_at,
    );
    assert_eq!(acquisition_started_at, Some(now));
    assert_eq!(last_content_change_at, Some(now));

    let later = now + std::time::Duration::from_secs(1);
    sync_content_change_acquisition(
        None,
        None,
        false,
        true,
        later,
        &mut acquisition_started_at,
        &mut last_content_change_at,
    );
    assert_eq!(
        acquisition_started_at,
        Some(now),
        "changed frames should not refresh the acquisition window"
    );
    assert_eq!(last_content_change_at, Some(later));

    let quiet_after_window = later + PROCESS_ACQUISITION_WINDOW + PROCESS_ACQUISITION_IDLE_RESET;
    sync_content_change_acquisition(
        None,
        None,
        false,
        false,
        quiet_after_window,
        &mut acquisition_started_at,
        &mut last_content_change_at,
    );
    assert_eq!(acquisition_started_at, None);
    assert_eq!(last_content_change_at, None);

    let next_burst = quiet_after_window + std::time::Duration::from_secs(1);
    sync_content_change_acquisition(
        None,
        None,
        false,
        true,
        next_burst,
        &mut acquisition_started_at,
        &mut last_content_change_at,
    );
    assert_eq!(acquisition_started_at, Some(next_burst));
    assert_eq!(last_content_change_at, Some(next_burst));
}

#[test]
fn content_change_does_not_start_acquisition_when_process_probe_has_other_signal() {
    let now = std::time::Instant::now();
    let mut acquisition_started_at = None;
    let mut last_content_change_at = None;

    sync_content_change_acquisition(
        Some(Agent::Codex),
        None,
        false,
        true,
        now,
        &mut acquisition_started_at,
        &mut last_content_change_at,
    );
    assert_eq!(acquisition_started_at, None);
    assert_eq!(last_content_change_at, None);

    sync_content_change_acquisition(
        None,
        Some(Agent::Codex),
        false,
        true,
        now,
        &mut acquisition_started_at,
        &mut last_content_change_at,
    );
    assert_eq!(acquisition_started_at, None);
    assert_eq!(last_content_change_at, None);

    sync_content_change_acquisition(
        None,
        None,
        true,
        true,
        now,
        &mut acquisition_started_at,
        &mut last_content_change_at,
    );
    assert_eq!(acquisition_started_at, None);
    assert_eq!(last_content_change_at, None);
}

#[test]
fn content_change_restarts_stale_process_group_acquisition_window() {
    let now = std::time::Instant::now();
    let stale_start = now - PROCESS_ACQUISITION_WINDOW - std::time::Duration::from_millis(1);
    let mut acquisition_started_at = Some(stale_start);
    let mut last_content_change_at = None;

    sync_content_change_acquisition(
        None,
        None,
        false,
        true,
        now,
        &mut acquisition_started_at,
        &mut last_content_change_at,
    );

    assert_eq!(acquisition_started_at, Some(now));
    assert_eq!(last_content_change_at, Some(now));
}

#[test]
fn release_expiry_can_force_reacquire_probe_by_resetting_probe_state() {
    assert!(should_probe_foreground_job(ProcessProbeInput {
        current_agent: None,
        has_process_probe: false,
        ..process_probe_input()
    }));
}

#[test]
fn identified_agent_uses_shorter_safety_process_probe() {
    assert!(!should_probe_foreground_job(ProcessProbeInput {
        current_agent: Some(Agent::Codex),
        elapsed_since_process_check: PROCESS_RECHECK_IDENTIFIED
            - std::time::Duration::from_millis(1),
        ..process_probe_input()
    }));
    assert!(should_probe_foreground_job(ProcessProbeInput {
        current_agent: Some(Agent::Codex),
        elapsed_since_process_check: PROCESS_RECHECK_IDENTIFIED,
        ..process_probe_input()
    }));
}

#[test]
fn identified_agent_probes_when_foreground_group_disappears() {
    assert!(should_probe_foreground_job(ProcessProbeInput {
        current_agent: Some(Agent::Codex),
        foreground_pgid: None,
        last_foreground_pgid: Some(42),
        elapsed_since_process_check: PROCESS_RECHECK_IDENTIFIED
            - std::time::Duration::from_millis(1),
        ..process_probe_input()
    }));
}

#[test]
fn stable_missing_foreground_group_uses_safety_process_probe() {
    assert!(!should_probe_foreground_job(ProcessProbeInput {
        current_agent: Some(Agent::Codex),
        foreground_pgid: None,
        last_foreground_pgid: None,
        elapsed_since_process_check: PROCESS_RECHECK_IDENTIFIED
            - std::time::Duration::from_millis(1),
        ..process_probe_input()
    }));
    assert!(should_probe_foreground_job(ProcessProbeInput {
        current_agent: Some(Agent::Codex),
        foreground_pgid: None,
        last_foreground_pgid: None,
        elapsed_since_process_check: PROCESS_RECHECK_IDENTIFIED,
        ..process_probe_input()
    }));
}

#[test]
fn transient_process_miss_keeps_current_agent_detected() {
    let mut presence = AgentDetectionPresence::from_agent(Some(Agent::Pi));

    let changed = presence.observe_process_probe(None);

    assert!(!changed, "one miss should not clear the detected agent");
    assert_eq!(presence.current_agent(), Some(Agent::Pi));
}

#[test]
fn agent_only_clears_after_confirmation_misses() {
    let mut presence = AgentDetectionPresence::from_agent(Some(Agent::Pi));

    for attempt in 1..AGENT_MISS_CONFIRMATION_ATTEMPTS {
        let changed = presence.observe_process_probe(None);
        assert!(
            !changed,
            "miss {attempt} should stay in the confirmation window"
        );
        assert_eq!(presence.current_agent(), Some(Agent::Pi));
    }

    let changed = presence.observe_process_probe(None);
    assert!(changed, "last confirmation miss should clear the agent");
    assert_eq!(presence.current_agent(), None);
}

#[tokio::test]
async fn set_full_lifecycle_authority_active_notifies_only_on_activation_transitions() {
    let runtime = PaneRuntime::test_with_screen_bytes(80, 24, b"");
    let reset_notify = runtime.agent_detection_reset_notify_for_test();

    runtime.set_full_lifecycle_authority_active(true);
    tokio::time::timeout(
        std::time::Duration::from_millis(50),
        reset_notify.notified(),
    )
    .await
    .expect("false-to-true transition should notify detection reset");

    runtime.set_full_lifecycle_authority_active(true);
    assert!(
        tokio::time::timeout(
            std::time::Duration::from_millis(20),
            reset_notify.notified()
        )
        .await
        .is_err(),
        "repeated true-to-true sync should not notify detection reset"
    );

    runtime.set_full_lifecycle_authority_active(false);
    assert!(
        tokio::time::timeout(
            std::time::Duration::from_millis(20),
            reset_notify.notified()
        )
        .await
        .is_err(),
        "true-to-false transition should not notify detection reset"
    );

    runtime.set_full_lifecycle_authority_active(true);
    tokio::time::timeout(
        std::time::Duration::from_millis(50),
        reset_notify.notified(),
    )
    .await
    .expect("re-entering active authority should notify detection reset");
}

#[cfg(unix)]
#[tokio::test]
async fn spawned_pane_process_sees_fish_handle_reflow() {
    let output_dir = std::env::temp_dir().join(format!(
        "herdr-fish-handle-reflow-test-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir(&output_dir).unwrap();
    let output_path = output_dir.join("out.txt");
    let (events, _event_rx) = mpsc::channel(8);
    // The cwd keeps the temp path out of the shell command line.
    let runtime = PaneRuntime::spawn_shell_command(
        PaneId::from_raw(42),
        24,
        80,
        output_dir.clone(),
        "printf '%s\\n' \"$fish_handle_reflow\" > out.txt",
        &PaneLaunchEnv::default(),
        AgentDetection::Disabled,
        0,
        crate::host_term::theme::TerminalTheme::default(),
        None,
        events,
        Arc::new(Notify::new()),
        Arc::new(RenderSignal::new()),
    )
    .unwrap();

    let output = tokio::time::timeout(std::time::Duration::from_secs(5), async {
        loop {
            if let Ok(output) = std::fs::read_to_string(&output_path) {
                if output.ends_with('\n') {
                    break output;
                }
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("pane process should write its env");
    runtime.shutdown();
    let _ = std::fs::remove_dir_all(&output_dir);

    let expected = std::env::var(FISH_HANDLE_REFLOW_ENV_VAR).unwrap_or_else(|_| "0".into());
    assert_eq!(output, format!("{expected}\n"));
}

#[cfg(unix)]
#[tokio::test]
async fn spawned_pty_reader_aggregates_terminal_bells() {
    let (events, mut event_rx) = mpsc::channel(8);
    let pane_id = PaneId::from_raw(42);
    let runtime = PaneRuntime::spawn_shell_command(
        pane_id,
        24,
        80,
        std::env::temp_dir(),
        "printf '\\a\\a'; sleep 0.05",
        &PaneLaunchEnv::default(),
        AgentDetection::Disabled,
        0,
        crate::host_term::theme::TerminalTheme::default(),
        None,
        events,
        Arc::new(Notify::new()),
        Arc::new(RenderSignal::new()),
    )
    .unwrap();

    let bell = tokio::time::timeout(std::time::Duration::from_secs(2), async {
        loop {
            if let Some(AppEvent::TerminalBell {
                pane_id: delivered_pane,
                count,
            }) = event_rx.recv().await
            {
                break (delivered_pane, count);
            }
        }
    })
    .await
    .expect("PTY reader should publish terminal bells");

    assert_eq!(bell, (pane_id, 2));
    runtime.shutdown();
}

#[tokio::test]
async fn state_changed_event_waits_for_queue_space_instead_of_dropping() {
    let (tx, mut rx) = mpsc::channel(1);
    let pane_id = PaneId::from_raw(42);

    tx.try_send(AppEvent::TerminalBell { pane_id, count: 1 })
        .unwrap();

    let publish = publish_state_changed_event(
        tx.clone(),
        pane_id,
        Some(Agent::Pi),
        AgentState::Idle,
        false,
        false,
        false,
        std::time::Instant::now(),
    );
    tokio::pin!(publish);

    let blocked = tokio::time::timeout(std::time::Duration::from_millis(20), async {
        (&mut publish).await;
    })
    .await;
    assert!(
        blocked.is_err(),
        "publisher should wait for queue space instead of dropping StateChanged"
    );

    let first = tokio::time::timeout(std::time::Duration::from_millis(50), rx.recv())
        .await
        .expect("queue should yield first event")
        .expect("sender still alive");
    assert!(matches!(first, AppEvent::TerminalBell { .. }));

    tokio::time::timeout(std::time::Duration::from_millis(50), async {
        (&mut publish).await;
    })
    .await
    .expect("publisher should complete once queue space is available");

    let second = tokio::time::timeout(std::time::Duration::from_millis(50), rx.recv())
        .await
        .expect("queue should yield second event")
        .expect("sender still alive");
    assert!(matches!(
        second,
        AppEvent::StateChanged {
            pane_id: delivered_pane,
            agent: Some(Agent::Pi),
            state: AgentState::Idle,
            visible_blocker: false,
            visible_working: false,
            process_exited: false,
            observed_at: _,
        } if delivered_pane == pane_id
    ));
}

#[tokio::test]
async fn codex_prompt_observation_revokes_on_working_or_skipped_screen() {
    let (tx, mut rx) = mpsc::channel(4);
    let pane_id = PaneId::from_raw(42);
    let detection = crate::detect::AgentDetection {
        state: AgentState::Unknown,
        skip_state_update: false,
        visible_idle: false,
        visible_blocker: false,
        visible_working: false,
    };
    let mut last_ready = false;
    let prompt = "› Ask Codex to do anything";
    publish_codex_prompt_observation(
        &tx,
        pane_id,
        Some(Agent::Codex),
        prompt,
        Some(&detection),
        false,
        &mut last_ready,
    )
    .await;
    assert!(matches!(
        rx.recv().await,
        Some(AppEvent::CodexPromptObserved { ready: true, .. })
    ));
    publish_codex_prompt_observation(
        &tx,
        pane_id,
        Some(Agent::Codex),
        prompt,
        Some(&detection),
        false,
        &mut last_ready,
    )
    .await;
    assert!(rx.try_recv().is_err());
    let working = crate::detect::AgentDetection {
        state: AgentState::Working,
        ..detection
    };
    publish_codex_prompt_observation(
        &tx,
        pane_id,
        Some(Agent::Codex),
        prompt,
        Some(&working),
        false,
        &mut last_ready,
    )
    .await;
    assert!(matches!(
        rx.recv().await,
        Some(AppEvent::CodexPromptObserved { ready: false, .. })
    ));
    publish_codex_prompt_observation(
        &tx,
        pane_id,
        Some(Agent::Codex),
        prompt,
        Some(&detection),
        false,
        &mut last_ready,
    )
    .await;
    assert!(matches!(
        rx.recv().await,
        Some(AppEvent::CodexPromptObserved { ready: true, .. })
    ));
    publish_codex_prompt_observation(
        &tx,
        pane_id,
        Some(Agent::Codex),
        prompt,
        None,
        false,
        &mut last_ready,
    )
    .await;
    assert!(matches!(
        rx.recv().await,
        Some(AppEvent::CodexPromptObserved { ready: false, .. })
    ));
    publish_codex_prompt_observation(
        &tx,
        pane_id,
        Some(Agent::Codex),
        prompt,
        Some(&detection),
        false,
        &mut last_ready,
    )
    .await;
    assert!(matches!(
        rx.recv().await,
        Some(AppEvent::CodexPromptObserved { ready: true, .. })
    ));
}
