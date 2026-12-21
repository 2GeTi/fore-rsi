use super::text_spans::{text_cells, url_at_byte};
use super::*;
use crate::app::state::{Mode, ToastKind};
use crate::detect::{Agent, AgentState};
use crate::events::AppEvent;
use crate::workspace::{Workspace, WorkspaceGitStatus};
use ratatui::layout::Direction;
use std::time::Instant;

fn app_with_workspaces(names: &[&str]) -> AppState {
    let mut state = AppState::test_new();
    state.toast_config.delay_seconds = 0;
    for name in names {
        let ws = Workspace::test_new(name);
        state.workspaces.push(ws);
    }
    state.ensure_test_terminals();
    if !state.workspaces.is_empty() {
        state.active = Some(0);
        state.mode = Mode::Terminal;
    }
    state
}

fn mark_linked_worktree(state: &mut AppState, ws_idx: usize) {
    state.workspaces[ws_idx].worktree_space = Some(crate::workspace::WorktreeSpaceMembership {
        key: "repo-key".into(),
        label: "herdr".into(),
        repo_root: "/repo/herdr".into(),
        checkout_path: format!("/repo/worktree-{ws_idx}").into(),
        is_linked_worktree: true,
    });
}

fn mark_parent_worktree(state: &mut AppState, ws_idx: usize) {
    state.workspaces[ws_idx].worktree_space = Some(crate::workspace::WorktreeSpaceMembership {
        key: "repo-key".into(),
        label: "herdr".into(),
        repo_root: "/repo/herdr".into(),
        checkout_path: "/repo/herdr".into(),
        is_linked_worktree: false,
    });
}

#[test]
fn notification_context_formats_resolved_workspace_label() {
    let state = app_with_workspaces(&["stale"]);
    let root = state.workspaces[0].tabs[0].root_pane;

    assert_eq!(
        notification_context(&state.workspaces[0], "__herdr_projects__", 0, root),
        "__herdr_projects__ · 1"
    );
}

fn selected_word(row: &str, col: u16) -> Option<String> {
    let (start, end) = word_bounds_at_column(row, col)?;
    Some(text_in_cell_range(row, start, end))
}

fn selected_url<'a>(row: &'a str, click: &str) -> Option<&'a str> {
    url_at_byte(row, row.find(click)?)
}

fn text_in_cell_range(row: &str, start_col: u16, end_col: u16) -> String {
    text_cells(row)
        .into_iter()
        .filter(|cell| cell.start_col >= start_col && cell.end_col <= end_col)
        .map(|cell| cell.ch)
        .collect()
}

fn col_of(row: &str, needle: &str) -> u16 {
    let byte_idx = row
        .find(needle)
        .unwrap_or_else(|| panic!("{needle:?} not found in {row:?}"));
    let prefix = &row[..byte_idx];
    prefix
        .chars()
        .map(|ch| u16::from(crate::ghostty::unicode_codepoint_width(ch as u32)))
        .sum()
}

fn assert_selects(row: &str, click: &str, expected: &str) {
    assert_eq!(
        selected_word(row, col_of(row, click)).as_deref(),
        Some(expected),
        "row={row:?}, click={click:?}"
    );
}

fn assert_selects_nothing(row: &str, click: &str) {
    assert_eq!(
        selected_word(row, col_of(row, click)),
        None,
        "row={row:?}, click={click:?}"
    );
}

#[test]
fn double_click_word_bounds_cover_terminal_text() {
    let cases = [
        (
            "see https://example.com/a-b_c?q=x@y.",
            "example.com",
            "https://example.com/a-b_c?q=x@y",
        ),
        (
            "open \"https://example.com/a,b;c?q=x\";",
            "example.com",
            "https://example.com/a,b;c?q=x",
        ),
        (
            "see https://en.wikipedia.org/wiki/Foo_(bar_(baz)),",
            "wikipedia",
            "https://en.wikipedia.org/wiki/Foo_(bar_(baz))",
        ),
        (
            "see https://example.com/a(b[c{d}e]f),",
            "example.com",
            "https://example.com/a(b[c{d}e]f)",
        ),
        (
            "see (https://example.com/a(b(c)d)))",
            "example.com",
            "https://example.com/a(b(c)d)",
        ),
        (
            "open /tmp/foo-bar/baz_qux/",
            "foo-bar",
            "/tmp/foo-bar/baz_qux/",
        ),
        (
            "open ./src/app/actions.rs:795",
            "actions",
            "./src/app/actions.rs:795",
        ),
        (
            "open ../herdr-worktrees/issue-1",
            "herdr",
            "../herdr-worktrees/issue-1",
        ),
        (
            "edit src/app/actions.rs,then",
            "actions",
            "src/app/actions.rs",
        ),
        (
            "cat \"/tmp/build output/log.txt\"",
            "output",
            "/tmp/build output/log.txt",
        ),
        (
            "cat '/Users/me/Library/Application Support/app/config.json'",
            "Support",
            "/Users/me/Library/Application Support/app/config.json",
        ),
        ("echo 你好-world done", "好", "你好-world"),
        (
            "註解已補（slice 4 5b5fcc0715）：整合原本",
            "5b5fcc0715",
            "5b5fcc0715",
        ),
        ("先跑 cargo test", "cargo", "cargo"),
        (
            "export PATH=$HOME/.cargo/bin:$PATH",
            "$HOME",
            "PATH=$HOME/.cargo/bin:$PATH",
        ),
        (
            "git checkout feature/foo-bar_baz",
            "foo",
            "feature/foo-bar_baz",
        ),
        ("refs #123 and @owner/name", "#123", "#123"),
        ("refs #123 and @owner/name", "owner", "@owner/name"),
        ("cargo test --package=herdr", "--package", "--package=herdr"),
        (
            "cargo test app::actions::tests",
            "app::",
            "app::actions::tests",
        ),
        (
            "image ghcr.io/org/app:latest",
            "ghcr",
            "ghcr.io/org/app:latest",
        ),
        ("ERROR [worker-1] request_id=abc-123", "worker", "worker-1"),
        (
            "tmux|newhoo|fixhoo|newmoo|notification|window_bell|herdr",
            "newhoo",
            "newhoo",
        ),
        (
            "render_status_line(app, area)",
            "render",
            "render_status_line",
        ),
        ("render_status_line(app, area)", "app", "app"),
        ("render_status_line(app, area)", "area", "area"),
        ("if !enabled {", "enabled", "enabled"),
        ("println!(\"hi\")", "println", "println"),
        ("( master)$", "master", "master"),
        ("regex foo$", "foo", "foo$"),
    ];

    for (row, click, expected) in cases {
        assert_selects(row, click, expected);
    }

    let row = "echo 你好-world done";
    assert_eq!(
        selected_word(row, col_of(row, "好") + 1).as_deref(),
        Some("你好-world")
    );
}

#[test]
fn double_click_word_bounds_treat_cjk_punctuation_as_delimiters() {
    for delimiter in ['（', '）', '：', '、', '。', '，'] {
        let row = format!("left{delimiter}right");
        assert_selects(&row, "left", "left");
        assert_selects(&row, "right", "right");
        assert_selects_nothing(&row, &delimiter.to_string());
        assert_eq!(
            selected_word(&row, col_of(&row, &delimiter.to_string()) + 1),
            None,
            "second display cell of {delimiter:?} should not select"
        );
    }
}

#[test]
fn double_click_word_bounds_ignore_delimiters() {
    for (row, click) in [
        (
            "tmux|newhoo|fixhoo|newmoo|notification|window_bell|herdr",
            "|",
        ),
        ("alpha,beta;gamma", ","),
        ("alpha,beta;gamma", ";"),
        ("render_status_line(app, area)", "("),
        ("render_status_line(app, area)", ")"),
        ("if !enabled {", "!"),
        ("if !enabled {", "{"),
        ("(done).", "("),
        ("(done).", "."),
    ] {
        assert_selects_nothing(row, click);
    }
}

#[test]
fn link_resolution_regions_unicode_punctuation_and_explicit_links() {
    let mut terminal = crate::ghostty::Terminal::new(80, 4, 1024).unwrap();
    terminal.write("[文档](https://example.com/路径?q=a(b)), next".as_bytes());
    let regions = terminal
        .viewport_link_regions(7, 0, url_byte_range)
        .unwrap();
    assert_eq!(
        regions
            .iter()
            .map(|r| (r.row, r.start_col, r.end_col))
            .collect::<Vec<_>>(),
        vec![(0, 7, 37)]
    );
    assert!(terminal
        .viewport_link_regions(1, 0, url_byte_range)
        .unwrap()
        .is_empty());
    terminal.resize(20, 4, 0, 0).unwrap();
    assert_eq!(
        terminal
            .viewport_link_regions(9, 1, url_byte_range)
            .unwrap()
            .iter()
            .map(|r| (r.row, r.start_col, r.end_col))
            .collect::<Vec<_>>(),
        vec![(0, 7, 19), (1, 0, 17)]
    );
    for text in [
        "file:///tmp/a",
        "javascript:alert(1)",
        "\x1b]8;;https://example.com\x1b\\https://example.com\x1b]8;;\x1b\\",
    ] {
        let mut terminal = crate::ghostty::Terminal::new(80, 4, 1024).unwrap();
        terminal.write(text.as_bytes());
        assert!(terminal
            .viewport_link_regions(0, 0, url_byte_range)
            .unwrap()
            .is_empty());
    }
    let mut terminal = crate::ghostty::Terminal::new(80, 4, 1024 * 1024).unwrap();
    terminal.write(format!("https://example.com/{}", "a".repeat(9000)).as_bytes());
    assert!(terminal
        .viewport_link_regions(0, 0, url_byte_range)
        .unwrap()
        .is_empty());
}

#[test]
fn link_resolution_regions_keep_grapheme_byte_offsets() {
    let mut terminal = crate::ghostty::Terminal::new(40, 3, 1024).unwrap();
    terminal.write("e\u{301}(https://example.com/路e\u{301}),".as_bytes());
    let expected = vec![crate::ghostty::LinkRegion {
        row: 0,
        start_col: 2,
        end_col: 24,
    }];
    for col in 2..=24 {
        assert_eq!(
            terminal
                .viewport_link_regions(col, 0, url_byte_range)
                .unwrap(),
            expected,
            "column {col}"
        );
    }
    assert!(terminal
        .viewport_link_regions(0, 0, url_byte_range)
        .unwrap()
        .is_empty());
    assert!(terminal
        .viewport_link_regions(25, 0, url_byte_range)
        .unwrap()
        .is_empty());
    terminal.resize(21, 1, 0, 0).unwrap();
    let regions = terminal
        .viewport_link_regions(1, 0, url_byte_range)
        .unwrap();
    assert_eq!(
        regions,
        vec![crate::ghostty::LinkRegion {
            row: 0,
            start_col: 0,
            end_col: 3
        }]
    );
}

#[test]
fn link_resolution_regions_clip_wraps_and_wide_padding() {
    let mut terminal = crate::ghostty::Terminal::new(21, 3, 1024).unwrap();
    terminal.write("https://example.com/路径".as_bytes());
    let regions = terminal
        .viewport_link_regions(1, 1, url_byte_range)
        .unwrap();
    assert_eq!(
        regions
            .iter()
            .map(|r| (r.row, r.start_col, r.end_col))
            .collect::<Vec<_>>(),
        vec![(0, 0, 19), (1, 0, 3)]
    );
    assert!(terminal
        .viewport_link_regions(19, 2, url_byte_range)
        .unwrap()
        .is_empty());
    let mut terminal = crate::ghostty::Terminal::new(20, 2, 1024).unwrap();
    terminal.write(b"https://example.com/abcdefghijklmnopqrstuv");
    assert_eq!(
        terminal
            .viewport_link_regions(0, 0, url_byte_range)
            .unwrap()
            .iter()
            .map(|r| (r.row, r.start_col, r.end_col))
            .collect::<Vec<_>>(),
        vec![(0, 0, 19), (1, 0, 1)]
    );
    terminal.scroll_viewport_row(0);
    assert_eq!(
        terminal
            .viewport_link_regions(0, 0, url_byte_range)
            .unwrap()
            .iter()
            .map(|r| (r.row, r.start_col, r.end_col))
            .collect::<Vec<_>>(),
        vec![(0, 0, 19), (1, 0, 19)]
    );
    assert!(terminal
        .viewport_link_regions(0, 2, url_byte_range)
        .unwrap()
        .is_empty());
}

#[test]
fn link_activation_resolves_full_url_with_either_end_offscreen() {
    let url = "https://example.com/abcdefghijklmnopqrstuv";
    let mut terminal = crate::ghostty::Terminal::new(20, 2, 1024 * 1024).unwrap();
    terminal.write(url.as_bytes());
    let target = terminal.viewport_link_target(0, 0).unwrap().unwrap();
    assert_eq!(url_from_link_target(target).as_deref(), Some(url));
    terminal.scroll_viewport_row(0);
    let target = terminal.viewport_link_target(5, 1).unwrap().unwrap();
    assert_eq!(url_from_link_target(target).as_deref(), Some(url));
}

#[test]
fn link_activation_preserves_unicode_and_click_boundaries_after_resize() {
    let mut terminal = crate::ghostty::Terminal::new(80, 5, 1024 * 1024).unwrap();
    terminal.write("[文档](https://example.com/路径?q=a(b)), next".as_bytes());
    assert!(url_from_link_target(terminal.viewport_link_target(1, 0).unwrap().unwrap()).is_none());
    assert_eq!(
        url_from_link_target(terminal.viewport_link_target(7, 0).unwrap().unwrap()).as_deref(),
        Some("https://example.com/路径?q=a(b)")
    );
    terminal.resize(20, 5, 0, 0).unwrap();
    assert_eq!(
        url_from_link_target(terminal.viewport_link_target(9, 1).unwrap().unwrap()).as_deref(),
        Some("https://example.com/路径?q=a(b)")
    );
    assert!(terminal.viewport_link_target(19, 4).unwrap().is_none());
}

#[test]
fn link_activation_skips_wide_character_wrap_padding() {
    let url = "https://example.com/路径";
    let mut terminal = crate::ghostty::Terminal::new(20, 3, 1024).unwrap();
    terminal.write(url.as_bytes());
    for col in 0..4 {
        let target = terminal.viewport_link_target(col, 1).unwrap().unwrap();
        assert_eq!(url_from_link_target(target).as_deref(), Some(url));
    }
}

#[test]
fn url_at_byte_returns_safe_visible_url_only() {
    assert_eq!(
        selected_url("see https://example.com/a(b)c.", "example"),
        Some("https://example.com/a(b)c")
    );
    assert_eq!(
        selected_url("[docs](https://example.com/docs),", "example"),
        Some("https://example.com/docs")
    );
    assert_eq!(
        selected_url("[docs](https://example.com/docs)", "docs"),
        None
    );
    assert_eq!(selected_url("open file:///tmp/report", "file"), None);
}

#[test]
fn apply_workspace_git_statuses_updates_matching_workspace() {
    let mut state = app_with_workspaces(&["one", "two"]);
    let first_id = state.workspaces[0].id.clone();
    let first_cwd = state.workspaces[0].resolved_identity_cwd().unwrap();
    let second_id = state.workspaces[1].id.clone();

    let terminal_runtimes = crate::terminal::TerminalRuntimeRegistry::new();
    let changed = state.apply_workspace_git_statuses(
        &terminal_runtimes,
        vec![WorkspaceGitStatus {
            workspace_id: first_id,
            resolved_identity_cwd: first_cwd.clone(),
            status_cache_key: first_cwd,
            demand: crate::workspace::GitStatusRefreshDemand::ALL,
            auto_label: "one".into(),
            branch: Some("main".into()),
            ahead_behind: Some((2, 1)),
            space: None,
        }],
    );

    assert!(changed);
    assert_eq!(state.workspaces[0].branch().as_deref(), Some("main"));
    assert_eq!(state.workspaces[0].git_ahead_behind(), Some((2, 1)));
    assert_eq!(state.workspaces[1].id, second_id);
    assert_eq!(state.workspaces[1].git_ahead_behind(), None);
}

#[test]
fn restored_worktree_rejection_preserves_changed_and_missing_workspaces() {
    let mut state = AppState::test_with_adversarial_identity_state();
    let workspace_id = state.workspaces[0].id.clone();
    let expected = crate::workspace::WorktreeSpaceMembership {
        key: "saved-repo".into(),
        label: "saved".into(),
        repo_root: "/repo".into(),
        checkout_path: "/checkout".into(),
        is_linked_worktree: true,
    };
    let current = crate::workspace::WorktreeSpaceMembership {
        key: "new-repo".into(),
        ..expected.clone()
    };
    state.workspaces[0].worktree_space = Some(current.clone());
    state.session_dirty = false;
    state.assert_invariants_for_test();

    for id in [workspace_id.clone(), "closed-workspace".into()] {
        state.handle_app_event(AppEvent::RestoredWorktreeSpaceChecked {
            workspace_id: id,
            expected: expected.clone(),
            valid: false,
        });
    }
    assert_eq!(state.workspaces[0].worktree_space, Some(current.clone()));
    assert!(!state.session_dirty);
    state.assert_invariants_for_test();

    state.handle_app_event(AppEvent::RestoredWorktreeSpaceChecked {
        workspace_id,
        expected: current,
        valid: false,
    });
    assert!(state.workspaces[0].worktree_space.is_none());
    assert!(state.session_dirty);
    state.assert_invariants_for_test();
}

#[test]
fn apply_workspace_git_statuses_ignores_stale_cwd() {
    let mut state = app_with_workspaces(&["one"]);
    let workspace_id = state.workspaces[0].id.clone();
    state.workspaces[0].cached_git_branch = Some("old".into());
    state.workspaces[0].cached_git_ahead_behind = Some((1, 0));

    let terminal_runtimes = crate::terminal::TerminalRuntimeRegistry::new();
    let changed = state.apply_workspace_git_statuses(
        &terminal_runtimes,
        vec![WorkspaceGitStatus {
            workspace_id,
            resolved_identity_cwd: std::path::PathBuf::from("/definitely/not/current"),
            status_cache_key: std::path::PathBuf::from("/definitely/not/current"),
            demand: crate::workspace::GitStatusRefreshDemand::ALL,
            auto_label: "stale".into(),
            branch: Some("main".into()),
            ahead_behind: Some((0, 1)),
            space: None,
        }],
    );

    assert!(!changed);
    assert_eq!(state.workspaces[0].branch().as_deref(), Some("old"));
    assert_eq!(state.workspaces[0].git_ahead_behind(), Some((1, 0)));
}

#[test]
fn apply_workspace_git_statuses_ignores_unrequested_branch_changes() {
    let mut state = app_with_workspaces(&["one"]);
    let workspace_id = state.workspaces[0].id.clone();
    let cwd = state.workspaces[0].resolved_identity_cwd().unwrap();
    state.workspaces[0].cached_auto_label = "one".into();
    state.workspaces[0].cached_git_branch = Some("old".into());

    let terminal_runtimes = crate::terminal::TerminalRuntimeRegistry::new();
    let changed = state.apply_workspace_git_statuses(
        &terminal_runtimes,
        vec![WorkspaceGitStatus {
            workspace_id,
            resolved_identity_cwd: cwd.clone(),
            status_cache_key: cwd,
            demand: crate::workspace::GitStatusRefreshDemand {
                branch: false,
                ahead_behind: true,
            },
            auto_label: "one".into(),
            branch: Some("new".into()),
            ahead_behind: None,
            space: None,
        }],
    );

    assert!(!changed);
    assert_eq!(state.workspaces[0].branch().as_deref(), Some("old"));
}

#[test]
fn apply_workspace_git_statuses_clears_missing_git_status() {
    let mut state = app_with_workspaces(&["one"]);
    let workspace_id = state.workspaces[0].id.clone();
    let cwd = state.workspaces[0].resolved_identity_cwd().unwrap();
    state.workspaces[0].cached_git_branch = Some("main".into());
    state.workspaces[0].cached_git_ahead_behind = Some((1, 2));

    let terminal_runtimes = crate::terminal::TerminalRuntimeRegistry::new();
    let changed = state.apply_workspace_git_statuses(
        &terminal_runtimes,
        vec![WorkspaceGitStatus {
            workspace_id,
            resolved_identity_cwd: cwd.clone(),
            status_cache_key: cwd,
            demand: crate::workspace::GitStatusRefreshDemand::ALL,
            auto_label: "one".into(),
            branch: None,
            ahead_behind: None,
            space: None,
        }],
    );

    assert!(changed);
    assert_eq!(state.workspaces[0].branch(), None);
    assert_eq!(state.workspaces[0].git_ahead_behind(), None);
}

#[test]
fn apply_workspace_git_statuses_does_not_change_worktree_membership() {
    let mut state = app_with_workspaces(&["one"]);
    mark_linked_worktree(&mut state, 0);
    let workspace_id = state.workspaces[0].id.clone();
    let cwd = state.workspaces[0].resolved_identity_cwd().unwrap();
    let membership = state.workspaces[0].worktree_space().cloned();

    let terminal_runtimes = crate::terminal::TerminalRuntimeRegistry::new();
    let changed = state.apply_workspace_git_statuses(
        &terminal_runtimes,
        vec![WorkspaceGitStatus {
            workspace_id,
            resolved_identity_cwd: cwd.clone(),
            status_cache_key: cwd,
            demand: crate::workspace::GitStatusRefreshDemand::ALL,
            auto_label: "other".into(),
            branch: Some("scratch".into()),
            ahead_behind: None,
            space: Some(crate::workspace::GitSpaceMetadata {
                key: "other-repo-key".into(),
                checkout_key: "/other/checkout".into(),
                repo_name: "other".into(),
                repo_root: "/other/repo".into(),
                is_linked_worktree: false,
            }),
        }],
    );

    assert!(changed);
    assert_eq!(state.workspaces[0].worktree_space().cloned(), membership);
}

#[test]
fn switch_workspace_updates_active_and_selected() {
    let mut state = app_with_workspaces(&["a", "b", "c"]);
    state.switch_workspace(2);
    assert_eq!(state.active, Some(2));
    assert_eq!(state.selected, 2);
}

#[test]
fn switch_workspace_marks_panes_seen() {
    let mut state = app_with_workspaces(&["a", "b"]);
    // Mark a pane in workspace 1 as unseen
    let id = *state.workspaces[1].panes.keys().next().unwrap();
    state.workspaces[1].panes.get_mut(&id).unwrap().seen = false;

    state.switch_workspace(1);
    assert!(state.workspaces[1].panes.get(&id).unwrap().seen);
}

#[test]
fn switch_workspace_out_of_bounds_is_noop() {
    let mut state = app_with_workspaces(&["a"]);
    state.switch_workspace(5);
    assert_eq!(state.active, Some(0));
}

#[test]
fn move_workspace_reorders_without_changing_logical_selection() {
    let mut state = app_with_workspaces(&["a", "b", "c"]);
    let active_id = state.workspaces[1].id.clone();
    let selected_id = state.workspaces[2].id.clone();
    state.active = Some(1);
    state.selected = 2;

    state.move_workspace(1, 0);

    let names: Vec<_> = state
        .workspaces
        .iter()
        .map(|ws| ws.display_name())
        .collect();
    assert_eq!(names, vec!["b", "a", "c"]);
    assert_eq!(state.active, Some(0));
    assert_eq!(state.selected, 2);
    assert_eq!(state.workspaces[state.active.unwrap()].id, active_id);
    assert_eq!(state.workspaces[state.selected].id, selected_id);
}

#[test]
fn move_workspace_accepts_insert_at_end() {
    let mut state = app_with_workspaces(&["a", "b", "c"]);

    state.move_workspace(0, state.workspaces.len());

    let names: Vec<_> = state
        .workspaces
        .iter()
        .map(|ws| ws.display_name())
        .collect();
    assert_eq!(names, vec!["b", "c", "a"]);
}

#[test]
fn move_workspace_block_collects_non_contiguous_members() {
    let mut state = app_with_workspaces(&["child-one", "normal", "parent", "child-two", "tail"]);
    let parent_id = state.workspaces[2].id.clone();
    let child_one_id = state.workspaces[0].id.clone();
    let child_two_id = state.workspaces[3].id.clone();
    let tail_id = state.workspaces[4].id.clone();
    state.active = Some(0);
    state.selected = 4;

    assert!(state.move_workspace_block(
        &[parent_id, child_one_id.clone(), child_two_id],
        Some(&tail_id),
    ));

    let names = state
        .workspaces
        .iter()
        .map(|workspace| workspace.display_name())
        .collect::<Vec<_>>();
    assert_eq!(
        names,
        ["normal", "parent", "child-one", "child-two", "tail"]
    );
    assert_eq!(state.workspaces[state.active.unwrap()].id, child_one_id);
    assert_eq!(state.workspaces[state.selected].id, tail_id);
}

#[test]
fn move_workspace_block_rejects_invalid_and_noop_orders() {
    let mut state = app_with_workspaces(&["a", "b", "c"]);
    let ids = state
        .workspaces
        .iter()
        .map(|workspace| workspace.id.clone())
        .collect::<Vec<_>>();

    assert!(!state.move_workspace_block(&[], None));
    assert!(!state.move_workspace_block(&[ids[0].clone(), ids[0].clone()], None));
    assert!(!state.move_workspace_block(&["missing".into()], None));
    assert!(!state.move_workspace_block(&[ids[0].clone()], Some(&ids[0])));
    assert!(!state.move_workspace_block(&[ids[0].clone()], Some(&ids[1])));
    assert_eq!(
        state
            .workspaces
            .iter()
            .map(|workspace| workspace.display_name())
            .collect::<Vec<_>>(),
        ["a", "b", "c"]
    );
}

#[test]
fn close_workspace_adjusts_indices() {
    let mut state = app_with_workspaces(&["a", "b", "c"]);
    state.selected = 1;
    state.active = Some(1);

    state.close_selected_workspace();

    assert_eq!(state.workspaces.len(), 2);
    assert_eq!(state.selected, 1);
    assert_eq!(state.active, Some(1));
    assert_eq!(state.workspaces[1].custom_name.as_deref(), Some("c"));
}

#[test]
fn close_parent_worktree_workspace_closes_group() {
    let mut state = app_with_workspaces(&["main", "issue", "notes"]);
    state.workspaces[0].worktree_space = Some(crate::workspace::WorktreeSpaceMembership {
        key: "repo-key".into(),
        label: "herdr".into(),
        repo_root: "/repo/herdr".into(),
        checkout_path: "/repo/herdr".into(),
        is_linked_worktree: false,
    });
    state.workspaces[1].worktree_space = Some(crate::workspace::WorktreeSpaceMembership {
        key: "repo-key".into(),
        label: "herdr".into(),
        repo_root: "/repo/herdr".into(),
        checkout_path: "/repo/herdr-issue".into(),
        is_linked_worktree: true,
    });
    state.selected = 0;
    state.active = Some(0);

    state.close_selected_workspace();

    assert_eq!(state.workspaces.len(), 1);
    assert_eq!(state.workspaces[0].display_name(), "notes");
    assert_eq!(state.active, Some(0));
    assert_eq!(state.selected, 0);
}

#[test]
fn close_last_workspace_clears_active() {
    let mut state = app_with_workspaces(&["only"]);
    state.selected = 0;
    state.close_selected_workspace();

    assert!(state.workspaces.is_empty());
    assert_eq!(state.active, None);
    assert_eq!(state.selected, 0);
}

#[test]
fn close_workspace_at_end_adjusts_selected() {
    let mut state = app_with_workspaces(&["a", "b"]);
    state.selected = 1;
    state.active = Some(1);

    state.close_selected_workspace();

    assert_eq!(state.workspaces.len(), 1);
    assert_eq!(state.selected, 0);
    assert_eq!(state.active, Some(0));
}

#[test]
fn close_non_focused_workspace_keeps_focus() {
    let mut state = app_with_workspaces(&["a", "b", "c"]);
    state.selected = 1;
    state.active = Some(0);

    state.close_selected_workspace();

    assert_eq!(state.workspaces.len(), 2);
    assert_eq!(state.workspaces[0].display_name(), "a");
    assert_eq!(state.workspaces[1].display_name(), "c");
    assert_eq!(state.selected, 0);
    assert_eq!(state.active, Some(0));
    state.assert_invariants_for_test();
}

#[test]
fn pane_died_last_pane_removes_workspace() {
    let mut state = app_with_workspaces(&["a", "b"]);
    let pane_id = *state.workspaces[0].panes.keys().next().unwrap();

    state.handle_pane_died(pane_id);

    assert_eq!(state.workspaces.len(), 1);
    assert_eq!(state.workspaces[0].custom_name.as_deref(), Some("b"));
    state.assert_invariants_for_test();
}

#[test]
fn pane_died_last_workspace_enters_navigate() {
    let mut state = app_with_workspaces(&["only"]);
    state.mode = Mode::Terminal;
    let pane_id = *state.workspaces[0].panes.keys().next().unwrap();

    state.handle_pane_died(pane_id);

    assert!(state.workspaces.is_empty());
    assert_eq!(state.mode, Mode::Navigate);
    state.assert_invariants_for_test();
}

#[test]
fn pane_died_multi_pane_keeps_workspace() {
    let mut state = app_with_workspaces(&["test"]);
    let second_id = state.workspaces[0].test_split(Direction::Horizontal);
    state.ensure_test_terminals();

    state.handle_pane_died(second_id);

    assert_eq!(state.workspaces.len(), 1);
    assert_eq!(state.workspaces[0].panes.len(), 1);
    state.assert_invariants_for_test();
}

#[test]
fn pane_died_unknown_pane_is_noop() {
    let mut state = app_with_workspaces(&["test"]);
    let fake_id = PaneId::from_raw(9999);

    state.handle_pane_died(fake_id);

    assert_eq!(state.workspaces.len(), 1);
    state.assert_invariants_for_test();
}
#[test]
fn state_changed_updates_pane() {
    let mut state = app_with_workspaces(&["test"]);
    let pane_id = *state.workspaces[0].panes.keys().next().unwrap();

    state.handle_app_event(AppEvent::StateChanged {
        pane_id,
        agent: Some(Agent::Pi),
        state: AgentState::Working,
        visible_blocker: false,
        visible_working: false,
        process_exited: false,
        observed_at: std::time::Instant::now(),
    });

    let terminal_id = state.workspaces[0]
        .panes
        .get(&pane_id)
        .unwrap()
        .attached_terminal_id
        .clone();
    let terminal = state.terminals.get(&terminal_id).unwrap();
    assert_eq!(terminal.state, AgentState::Working);
    assert_eq!(terminal.detected_agent, Some(Agent::Pi));
}

#[test]
fn state_changed_idle_in_background_marks_unseen() {
    let mut state = app_with_workspaces(&["active", "background"]);
    state.toast_config.delivery = crate::config::ToastDelivery::Herdr;
    state.active = Some(0);
    let bg_pane_id = *state.workspaces[1].panes.keys().next().unwrap();

    // First set it to Working
    let bg_terminal_id = state.workspaces[1]
        .panes
        .get(&bg_pane_id)
        .unwrap()
        .attached_terminal_id
        .clone();
    state.terminals.get_mut(&bg_terminal_id).unwrap().state = AgentState::Working;

    // Now transition to Idle while in background
    state.handle_app_event(AppEvent::StateChanged {
        pane_id: bg_pane_id,
        agent: Some(Agent::Pi),
        state: AgentState::Idle,
        visible_blocker: false,
        visible_working: false,
        process_exited: false,
        observed_at: std::time::Instant::now(),
    });

    let pane = state.workspaces[1].panes.get(&bg_pane_id).unwrap();
    assert!(!pane.seen);
    assert!(matches!(
        state.toast.as_ref().map(|toast| toast.kind),
        Some(ToastKind::Finished)
    ));
}

#[test]
fn active_tab_completion_marks_pane_seen() {
    let mut state = app_with_workspaces(&["active"]);
    state.active = Some(0);
    state.outer_terminal_focus = Some(true);
    let pane_id = *state.workspaces[0].panes.keys().next().unwrap();
    let terminal_id = state.workspaces[0]
        .panes
        .get(&pane_id)
        .unwrap()
        .attached_terminal_id
        .clone();
    state.terminals.get_mut(&terminal_id).unwrap().state = AgentState::Working;
    state.workspaces[0].panes.get_mut(&pane_id).unwrap().seen = false;

    state.handle_app_event(AppEvent::StateChanged {
        pane_id,
        agent: Some(Agent::Pi),
        state: AgentState::Idle,
        visible_blocker: false,
        visible_working: false,
        process_exited: false,
        observed_at: std::time::Instant::now(),
    });

    let terminal = state.terminals.get(&terminal_id).unwrap();
    assert_eq!(terminal.state, AgentState::Idle);
    let pane = state.workspaces[0].panes.get(&pane_id).unwrap();
    assert!(pane.seen);
}

#[test]
fn initial_idle_in_background_stays_seen() {
    let mut state = app_with_workspaces(&["active", "background"]);
    state.active = Some(0);
    let bg_pane_id = *state.workspaces[1].panes.keys().next().unwrap();

    state.handle_app_event(AppEvent::StateChanged {
        pane_id: bg_pane_id,
        agent: Some(Agent::Pi),
        state: AgentState::Idle,
        visible_blocker: false,
        visible_working: false,
        process_exited: false,
        observed_at: std::time::Instant::now(),
    });

    let pane = state.workspaces[1].panes.get(&bg_pane_id).unwrap();
    assert!(pane.seen);
}

fn assert_completion_guard_sequence(
    acquired: bool,
    states: &[AgentState],
    expect_completion: bool,
) {
    let mut app = app_with_workspaces(&["active", "background"]);
    app.active = Some(0);
    app.toast_config.delivery = crate::config::ToastDelivery::Herdr;
    app.toast_config.delay_seconds = 0;
    let pane_id = app.workspaces[1].tabs[0].root_pane;
    if acquired {
        app.handle_app_event(AppEvent::AgentProcessDetected {
            pane_id,
            agent: Agent::Pi,
            observed_at: Instant::now(),
        });
    }
    for &state in states {
        app.handle_app_event(AppEvent::StateChanged {
            pane_id,
            agent: Some(Agent::Pi),
            state,
            visible_blocker: state == AgentState::Blocked,
            visible_working: state == AgentState::Working,
            process_exited: false,
            observed_at: Instant::now(),
        });
    }
    let finished = app
        .toast
        .as_ref()
        .is_some_and(|toast| toast.kind == ToastKind::Finished);
    assert_eq!(
        finished, expect_completion,
        "completion notification: {states:?}"
    );
    assert_eq!(
        !app.workspaces[1].panes[&pane_id].seen, expect_completion,
        "unseen completion: {states:?}"
    );
    let terminal = &app.terminals[&app.workspaces[1].panes[&pane_id].attached_terminal_id];
    assert_eq!(
        terminal.last_agent_completion_seq.is_some(),
        expect_completion
    );
    if expect_completion {
        assert_eq!(
            terminal.last_agent_completion_seq,
            terminal.last_agent_state_change_seq
        );
    }
    app.assert_invariants_for_test();
}

#[test]
fn completion_guard_unknown_to_idle_is_not_completed_work() {
    assert_completion_guard_sequence(false, &[AgentState::Unknown, AgentState::Idle], false);
}

#[test]
fn completion_guard_first_work_finishes_without_prior_idle() {
    assert_completion_guard_sequence(true, &[AgentState::Working, AgentState::Idle], true);
}

#[test]
fn completion_guard_first_work_can_pause_for_permission() {
    assert_completion_guard_sequence(
        true,
        &[AgentState::Working, AgentState::Blocked, AgentState::Idle],
        true,
    );
}

#[test]
fn completion_guard_startup_trust_is_not_completed_work() {
    assert_completion_guard_sequence(true, &[AgentState::Blocked, AgentState::Idle], false);
}

#[test]
fn completion_guard_managed_launch_readiness_does_not_swallow_work() {
    for first_state in [AgentState::Blocked, AgentState::Working] {
        let mut app = app_with_workspaces(&["active", "background"]);
        app.active = Some(0);
        let pane_id = app.workspaces[1].tabs[0].root_pane;
        let terminal_id = app.workspaces[1].panes[&pane_id]
            .attached_terminal_id
            .clone();
        app.terminals
            .get_mut(&terminal_id)
            .unwrap()
            .begin_managed_agent(
                "worker".into(),
                Agent::Pi,
                Instant::now(),
                std::time::Duration::ZERO,
                std::time::Duration::from_secs(60),
            );
        for state in [first_state, AgentState::Idle] {
            app.handle_app_event(AppEvent::StateChanged {
                pane_id,
                agent: Some(Agent::Pi),
                state,
                visible_blocker: state == AgentState::Blocked,
                visible_working: state == AgentState::Working,
                process_exited: false,
                observed_at: Instant::now(),
            });
        }
        let terminal = &app.terminals[&terminal_id];
        assert!(terminal.managed_agent_interactive_ready());
        assert_eq!(
            terminal.last_agent_completion_seq.is_some(),
            first_state == AgentState::Working
        );
        assert_eq!(
            !app.workspaces[1].panes[&pane_id].seen,
            first_state == AgentState::Working
        );
    }
}

#[test]
fn codex_prompt_observation_changes_readiness_without_completing_a_turn() {
    let mut app = app_with_workspaces(&["active", "background"]);
    let pane_id = app.workspaces[1].tabs[0].root_pane;
    let terminal_id = app.workspaces[1].panes[&pane_id]
        .attached_terminal_id
        .clone();
    app.terminals
        .get_mut(&terminal_id)
        .unwrap()
        .begin_managed_agent(
            "reviewer".into(),
            Agent::Codex,
            Instant::now(),
            std::time::Duration::ZERO,
            std::time::Duration::from_secs(60),
        );
    app.handle_app_event(AppEvent::StateChanged {
        pane_id,
        agent: Some(Agent::Codex),
        state: AgentState::Unknown,
        visible_blocker: false,
        visible_working: false,
        process_exited: false,
        observed_at: Instant::now(),
    });
    app.handle_app_event(AppEvent::CodexPromptObserved {
        pane_id,
        ready: true,
    });
    let terminal = &app.terminals[&terminal_id];
    assert!(terminal.managed_agent_interactive_ready());
    assert_eq!(terminal.state, AgentState::Unknown);
    assert!(terminal.last_agent_completion_seq.is_none());
}

#[test]
fn completion_guard_same_state_agent_replacement_clears_old_work() {
    let mut app = app_with_workspaces(&["active", "background"]);
    app.active = Some(0);
    app.toast_config.delay_seconds = 5;
    let pane_id = app.workspaces[1].tabs[0].root_pane;
    for (seq, label, state) in [
        (1, "old", AgentState::Working),
        (2, "old", AgentState::Idle),
        (3, "new", AgentState::Idle),
    ] {
        app.handle_app_event(AppEvent::HookStateReported {
            pane_id,
            source: "custom:worker".into(),
            agent_label: label.into(),
            state,
            message: None,
            seq: Some(seq),
            session_ref: None,
        });
        if seq == 2 {
            assert!(!app.workspaces[1].panes[&pane_id].seen);
            assert!(app.pending_agent_notifications.contains_key(&pane_id));
        }
    }
    let terminal = &app.terminals[&app.workspaces[1].panes[&pane_id].attached_terminal_id];
    assert_eq!(terminal.effective_agent_label(), Some("new"));
    assert!(terminal.last_agent_completion_seq.is_none());
    assert!(app.workspaces[1].panes[&pane_id].seen);
    assert!(!app.pending_agent_notifications.contains_key(&pane_id));
}

#[test]
fn completion_guard_idle_session_replacement_clears_seen_and_pending_delivery() {
    let mut app = app_with_workspaces(&["active", "background"]);
    app.active = Some(0);
    app.toast_config.delay_seconds = 5;
    let pane_id = app.workspaces[1].tabs[0].root_pane;
    for (seq, session, reason) in [(1, "old-session", "startup"), (2, "new-session", "clear")] {
        let updates = app.handle_app_event(AppEvent::AgentSessionReported {
            pane_id,
            source: "herdr:claude".into(),
            agent_label: "claude".into(),
            seq: Some(seq),
            session_ref: crate::agent_resume::AgentSessionRef::id(session),
            session_start_source: Some(reason.into()),
        });
        if seq == 1 {
            for state in [AgentState::Working, AgentState::Idle] {
                app.handle_app_event(AppEvent::StateChanged {
                    pane_id,
                    agent: Some(Agent::Claude),
                    state,
                    visible_blocker: false,
                    visible_working: state == AgentState::Working,
                    process_exited: false,
                    observed_at: Instant::now(),
                });
            }
            assert!(!app.workspaces[1].panes[&pane_id].seen);
            assert!(app.pending_agent_notifications.contains_key(&pane_id));
        } else {
            assert!(
                !updates.is_empty(),
                "session replacement must publish attention reset"
            );
        }
    }
    let terminal = &app.terminals[&app.workspaces[1].panes[&pane_id].attached_terminal_id];
    assert_eq!(
        terminal
            .persisted_agent_session
            .as_ref()
            .unwrap()
            .session_ref
            .value,
        "new-session"
    );
    assert!(terminal.last_agent_completion_seq.is_none());
    assert!(app.workspaces[1].panes[&pane_id].seen);
    assert!(!app.pending_agent_notifications.contains_key(&pane_id));
}

#[test]
fn completion_guard_normal_turn_still_finishes() {
    assert_completion_guard_sequence(
        true,
        &[AgentState::Idle, AgentState::Working, AgentState::Idle],
        true,
    );
}

#[test]
fn first_idle_after_process_detection_is_not_completion() {
    let mut state = app_with_workspaces(&["active", "background"]);
    state.toast_config.delivery = crate::config::ToastDelivery::Herdr;
    state.active = Some(0);
    let pane_id = *state.workspaces[1].panes.keys().next().unwrap();

    state.handle_app_event(AppEvent::AgentProcessDetected {
        pane_id,
        agent: Agent::Pi,
        observed_at: Instant::now(),
    });
    let direct_idle = state
        .handle_app_event(AppEvent::StateChanged {
            pane_id,
            agent: Some(Agent::Pi),
            state: AgentState::Idle,
            visible_blocker: false,
            visible_working: false,
            process_exited: false,
            observed_at: Instant::now(),
        })
        .pop()
        .expect("direct idle state update");
    assert!(direct_idle.suppress_completion);

    state.handle_app_event(AppEvent::AgentProcessDetected {
        pane_id,
        agent: Agent::Pi,
        observed_at: Instant::now(),
    });
    for agent_state in [AgentState::Working, AgentState::Blocked] {
        state.handle_app_event(AppEvent::StateChanged {
            pane_id,
            agent: Some(Agent::Pi),
            state: agent_state,
            visible_blocker: agent_state == AgentState::Blocked,
            visible_working: agent_state == AgentState::Working,
            process_exited: false,
            observed_at: Instant::now(),
        });
    }
    let update = state
        .handle_app_event(AppEvent::StateChanged {
            pane_id,
            agent: Some(Agent::Pi),
            state: AgentState::Idle,
            visible_blocker: false,
            visible_working: false,
            process_exited: false,
            observed_at: Instant::now(),
        })
        .pop()
        .expect("idle state update");

    assert!(!update.suppress_completion);
    assert!(!state.workspaces[1].panes[&pane_id].seen);
    assert!(matches!(
        state.toast.as_ref().map(|toast| toast.kind),
        Some(ToastKind::Finished)
    ));

    state.handle_app_event(AppEvent::AgentProcessDetected {
        pane_id,
        agent: Agent::Codex,
        observed_at: Instant::now(),
    });
    state.handle_app_event(AppEvent::StateChanged {
        pane_id,
        agent: Some(Agent::Codex),
        state: AgentState::Working,
        visible_blocker: false,
        visible_working: true,
        process_exited: false,
        observed_at: Instant::now(),
    });
    let exit_update = state
        .handle_app_event(AppEvent::StateChanged {
            pane_id,
            agent: Some(Agent::Codex),
            state: AgentState::Idle,
            visible_blocker: false,
            visible_working: false,
            process_exited: true,
            observed_at: Instant::now(),
        })
        .pop()
        .expect("process exit update");
    assert!(!exit_update.suppress_completion);
}

#[test]
fn waiting_sound_plays_even_in_active_workspace() {
    assert_eq!(
        notification_sound_for_state_change(true, AgentState::Working, AgentState::Blocked),
        Some(crate::sound::Sound::Request)
    );
}

#[test]
fn done_sound_only_plays_in_background() {
    assert_eq!(
        notification_sound_for_state_change(false, AgentState::Working, AgentState::Idle),
        Some(crate::sound::Sound::Done)
    );
    assert_eq!(
        notification_sound_for_state_change(true, AgentState::Working, AgentState::Idle),
        None
    );
    assert_eq!(
        notification_sound_for_state_change(false, AgentState::Unknown, AgentState::Idle),
        None
    );
}

#[test]
fn background_waiting_sets_attention_toast() {
    let mut state = app_with_workspaces(&["active", "background"]);
    state.active = Some(0);
    state.toast_config.delivery = crate::config::ToastDelivery::Herdr;
    let bg_pane_id = *state.workspaces[1].panes.keys().next().unwrap();

    state.handle_app_event(AppEvent::StateChanged {
        pane_id: bg_pane_id,
        agent: Some(Agent::Pi),
        state: AgentState::Blocked,
        visible_blocker: false,
        visible_working: false,
        process_exited: false,
        observed_at: std::time::Instant::now(),
    });

    let toast = state.toast.as_ref().unwrap();
    assert_eq!(toast.kind, ToastKind::NeedsAttention);
    assert_eq!(toast.title, "pi needs attention");
    assert_eq!(toast.context, "background · 2");
}

#[test]
fn delayed_background_waiting_schedules_before_toast() {
    let mut state = app_with_workspaces(&["active", "background"]);
    state.active = Some(0);
    state.toast_config.delivery = crate::config::ToastDelivery::Herdr;
    state.toast_config.delay_seconds = 1;
    let bg_pane_id = *state.workspaces[1].panes.keys().next().unwrap();

    state.handle_app_event(AppEvent::StateChanged {
        pane_id: bg_pane_id,
        agent: Some(Agent::Pi),
        state: AgentState::Blocked,
        visible_blocker: false,
        visible_working: false,
        process_exited: false,
        observed_at: std::time::Instant::now(),
    });

    assert!(state.toast.is_none());
    assert!(state.pending_agent_notifications.contains_key(&bg_pane_id));

    let deadline = state.next_pending_agent_notification_deadline().unwrap();
    let deliveries = state.drain_due_agent_notifications(deadline);
    assert_eq!(deliveries.len(), 1);

    let toast = state.toast.as_ref().unwrap();
    assert_eq!(toast.kind, ToastKind::NeedsAttention);
    assert_eq!(toast.title, "pi needs attention");
    assert_eq!(toast.context, "background · 2");
    assert!(state.pending_agent_notifications.is_empty());
}

#[test]
fn delayed_background_waiting_cancels_when_agent_resumes_working() {
    let mut state = app_with_workspaces(&["active", "background"]);
    state.active = Some(0);
    state.toast_config.delivery = crate::config::ToastDelivery::Herdr;
    state.toast_config.delay_seconds = 1;
    let bg_pane_id = *state.workspaces[1].panes.keys().next().unwrap();

    state.handle_app_event(AppEvent::StateChanged {
        pane_id: bg_pane_id,
        agent: Some(Agent::Pi),
        state: AgentState::Blocked,
        visible_blocker: false,
        visible_working: false,
        process_exited: false,
        observed_at: std::time::Instant::now(),
    });
    let deadline = state.next_pending_agent_notification_deadline().unwrap();

    state.handle_app_event(AppEvent::StateChanged {
        pane_id: bg_pane_id,
        agent: Some(Agent::Pi),
        state: AgentState::Working,
        visible_blocker: false,
        visible_working: true,
        process_exited: false,
        observed_at: std::time::Instant::now(),
    });

    assert!(state.pending_agent_notifications.is_empty());
    assert!(state.drain_due_agent_notifications(deadline).is_empty());
    assert!(state.toast.is_none());
}

#[test]
fn delayed_background_waiting_is_suppressed_if_pane_becomes_active() {
    let mut state = app_with_workspaces(&["active", "background"]);
    state.active = Some(0);
    state.toast_config.delivery = crate::config::ToastDelivery::Herdr;
    state.toast_config.delay_seconds = 1;
    let bg_pane_id = *state.workspaces[1].panes.keys().next().unwrap();

    state.handle_app_event(AppEvent::StateChanged {
        pane_id: bg_pane_id,
        agent: Some(Agent::Pi),
        state: AgentState::Blocked,
        visible_blocker: false,
        visible_working: false,
        process_exited: false,
        observed_at: std::time::Instant::now(),
    });
    let deadline = state.next_pending_agent_notification_deadline().unwrap();
    state.active = Some(1);

    assert!(state.drain_due_agent_notifications(deadline).is_empty());
    assert!(state.toast.is_none());
}

#[test]
fn delayed_active_tab_unfocused_keeps_client_notification_available() {
    let mut state = app_with_workspaces(&["active"]);
    state.active = Some(0);
    state.outer_terminal_focus = Some(false);
    state.toast_config.delivery = crate::config::ToastDelivery::System;
    state.toast_config.delay_seconds = 1;
    let pane_id = *state.workspaces[0].panes.keys().next().unwrap();

    state.handle_app_event(AppEvent::StateChanged {
        pane_id,
        agent: Some(Agent::Pi),
        state: AgentState::Blocked,
        visible_blocker: false,
        visible_working: false,
        process_exited: false,
        observed_at: std::time::Instant::now(),
    });

    let deadline = state.next_pending_agent_notification_deadline().unwrap();
    let deliveries = state.drain_due_agent_notifications(deadline);

    assert_eq!(deliveries.len(), 1);
    assert!(deliveries[0].toast.is_none());
    assert!(deliveries[0].client_notification.is_some());
    assert!(state.toast.is_none());
}

#[test]
fn delayed_background_waiting_is_cleared_when_pane_dies() {
    let mut state = app_with_workspaces(&["active", "background"]);
    state.active = Some(0);
    state.toast_config.delivery = crate::config::ToastDelivery::Herdr;
    state.toast_config.delay_seconds = 1;
    let bg_pane_id = *state.workspaces[1].panes.keys().next().unwrap();

    state.handle_app_event(AppEvent::StateChanged {
        pane_id: bg_pane_id,
        agent: Some(Agent::Pi),
        state: AgentState::Blocked,
        visible_blocker: false,
        visible_working: false,
        process_exited: false,
        observed_at: std::time::Instant::now(),
    });
    let deadline = state.next_pending_agent_notification_deadline().unwrap();
    state.handle_app_event(AppEvent::PaneDied {
        pane_id: bg_pane_id,
        exit_reason: crate::platform::ChildExitReason::Exited,
    });

    assert!(state.pending_agent_notifications.is_empty());
    assert!(state.drain_due_agent_notifications(deadline).is_empty());
    assert!(state.toast.is_none());
}

fn report_custom_agent_with_resume(state: &mut AppState, pane_id: PaneId, argv: &[&str]) {
    state.handle_app_event(AppEvent::HookStateReported {
        pane_id,
        source: "prime-agent".into(),
        agent_label: "prime-agent".into(),
        state: AgentState::Idle,
        message: None,
        seq: Some(1),
        session_ref: None,
    });
    state.handle_app_event(AppEvent::AgentResumeReported {
        pane_id,
        source: "prime-agent".into(),
        agent_label: "prime-agent".into(),
        seq: Some(1),
        argv: argv.iter().map(|part| part.to_string()).collect(),
    });
}

fn first_pane_terminal(state: &AppState) -> (PaneId, crate::terminal::TerminalId) {
    let pane_id = *state.workspaces[0].panes.keys().next().unwrap();
    let terminal_id = state.workspaces[0].panes[&pane_id]
        .attached_terminal_id
        .clone();
    (pane_id, terminal_id)
}

#[test]
fn reported_resume_follows_the_reporting_agent_until_release() {
    let mut state = app_with_workspaces(&["one"]);
    let (pane_id, terminal_id) = first_pane_terminal(&state);
    report_custom_agent_with_resume(&mut state, pane_id, &["prime-agent", "--resume", "a"]);

    let resume = state.terminals[&terminal_id].reported_resume().unwrap();
    assert_eq!(resume.agent, "prime-agent");
    assert_eq!(resume.argv, vec!["prime-agent", "--resume", "a"]);

    state.handle_app_event(AppEvent::AgentResumeReported {
        pane_id,
        source: "someone-else".into(),
        agent_label: "other".into(),
        seq: None,
        argv: vec!["other".into()],
    });
    assert_eq!(
        state.terminals[&terminal_id]
            .reported_resume()
            .unwrap()
            .argv,
        vec!["prime-agent", "--resume", "a"]
    );

    state.handle_app_event(AppEvent::HookAgentReleased {
        pane_id,
        source: "prime-agent".into(),
        agent_label: "prime-agent".into(),
        known_agent: None,
        seq: Some(2),
    });
    assert!(state.terminals[&terminal_id].reported_resume().is_none());
}

#[test]
fn reported_resume_is_dropped_and_saved_when_another_agent_takes_the_pane() {
    let mut state = app_with_workspaces(&["one"]);
    let (pane_id, terminal_id) = first_pane_terminal(&state);
    report_custom_agent_with_resume(&mut state, pane_id, &["prime-agent", "--resume", "a"]);
    state.session_dirty = false;

    state.handle_app_event(AppEvent::HookStateReported {
        pane_id,
        source: "custom:other".into(),
        agent_label: "other".into(),
        state: AgentState::Working,
        message: None,
        seq: None,
        session_ref: None,
    });

    assert!(state.terminals[&terminal_id].reported_resume().is_none());
    assert!(state.session_dirty);
}

#[test]
fn reported_resume_of_recognized_agent_is_dropped_when_its_process_exits() {
    let mut state = app_with_workspaces(&["one"]);
    let (pane_id, terminal_id) = first_pane_terminal(&state);
    state.handle_app_event(AppEvent::AgentProcessDetected {
        pane_id,
        agent: Agent::Pi,
        observed_at: std::time::Instant::now(),
    });
    state.handle_app_event(AppEvent::AgentResumeReported {
        pane_id,
        source: "herdr:pi".into(),
        agent_label: "pi".into(),
        seq: None,
        argv: vec!["pi".into(), "--continue".into()],
    });
    assert!(state.terminals[&terminal_id].reported_resume().is_some());
    state.session_dirty = false;

    state.handle_app_event(AppEvent::StateChanged {
        pane_id,
        agent: Some(Agent::Pi),
        state: AgentState::Idle,
        visible_blocker: false,
        visible_working: false,
        process_exited: true,
        observed_at: std::time::Instant::now(),
    });

    assert!(state.terminals[&terminal_id].reported_resume().is_none());
    assert!(state.session_dirty);

    state.handle_app_event(AppEvent::AgentResumeReported {
        pane_id,
        source: "herdr:pi".into(),
        agent_label: "pi".into(),
        seq: None,
        argv: vec!["pi".into(), "--continue".into()],
    });
    assert!(
        state.terminals[&terminal_id].reported_resume().is_none(),
        "a late report must not revive an exited agent"
    );
}

#[test]
fn shell_return_drops_self_reported_agent_and_its_resume() {
    let mut state = app_with_workspaces(&["one"]);
    let (pane_id, terminal_id) = first_pane_terminal(&state);
    report_custom_agent_with_resume(&mut state, pane_id, &["prime-agent", "--resume", "a"]);
    assert!(state.terminals[&terminal_id].self_reported_agent_active());

    state.handle_app_event(AppEvent::ReportedAgentShellReturned {
        pane_id,
        observed_at: std::time::Instant::now(),
    });

    let terminal = &state.terminals[&terminal_id];
    assert_eq!(terminal.effective_agent_label(), None);
    assert!(terminal.reported_resume().is_none());
    assert!(!terminal.self_reported_agent_active());
}

#[test]
fn delayed_shell_return_keeps_an_agent_that_claimed_the_pane_afterwards() {
    let mut state = app_with_workspaces(&["one"]);
    let (pane_id, terminal_id) = first_pane_terminal(&state);
    let shell_seen_idle_at = std::time::Instant::now();
    report_custom_agent_with_resume(&mut state, pane_id, &["prime-agent", "--resume", "b"]);

    state.handle_app_event(AppEvent::ReportedAgentShellReturned {
        pane_id,
        observed_at: shell_seen_idle_at,
    });

    let terminal = &state.terminals[&terminal_id];
    assert_eq!(terminal.effective_agent_label(), Some("prime-agent"));
    assert!(terminal.reported_resume().is_some());
}

#[test]
fn shell_return_keeps_agents_herdr_recognizes_by_process() {
    let mut state = app_with_workspaces(&["one"]);
    let (pane_id, terminal_id) = first_pane_terminal(&state);
    state.handle_app_event(AppEvent::AgentProcessDetected {
        pane_id,
        agent: Agent::Pi,
        observed_at: std::time::Instant::now(),
    });
    state.handle_app_event(AppEvent::HookStateReported {
        pane_id,
        source: "herdr:pi".into(),
        agent_label: "pi".into(),
        state: AgentState::Working,
        message: None,
        seq: Some(1),
        session_ref: None,
    });
    assert!(!state.terminals[&terminal_id].self_reported_agent_active());

    state.handle_app_event(AppEvent::ReportedAgentShellReturned {
        pane_id,
        observed_at: std::time::Instant::now(),
    });

    assert_eq!(
        state.terminals[&terminal_id].effective_agent_label(),
        Some("pi")
    );
}

#[test]
fn hook_reported_unknown_agent_sets_toast_title_from_label() {
    let mut state = app_with_workspaces(&["active", "background"]);
    state.active = Some(0);
    state.toast_config.delivery = crate::config::ToastDelivery::Herdr;
    let bg_pane_id = *state.workspaces[1].panes.keys().next().unwrap();

    state.handle_app_event(AppEvent::HookStateReported {
        pane_id: bg_pane_id,
        source: "custom:hermes".into(),
        agent_label: "hermes".into(),
        state: AgentState::Blocked,
        message: None,
        seq: None,
        session_ref: None,
    });

    let toast = state.toast.as_ref().unwrap();
    assert_eq!(toast.kind, ToastKind::NeedsAttention);
    assert_eq!(toast.title, "hermes needs attention");
    assert_eq!(toast.context, "background · 2");
}

#[test]
fn visible_blocker_overrides_hook_working_and_notifies() {
    let mut state = app_with_workspaces(&["active", "background"]);
    state.active = Some(0);
    state.toast_config.delivery = crate::config::ToastDelivery::Herdr;
    let bg_pane_id = *state.workspaces[1].panes.keys().next().unwrap();
    let bg_terminal_id = state.workspaces[1]
        .panes
        .get(&bg_pane_id)
        .unwrap()
        .attached_terminal_id
        .clone();

    state.handle_app_event(AppEvent::StateChanged {
        pane_id: bg_pane_id,
        agent: Some(Agent::Codex),
        state: AgentState::Idle,
        visible_blocker: false,
        visible_working: false,
        process_exited: false,
        observed_at: std::time::Instant::now(),
    });
    state.handle_app_event(AppEvent::HookStateReported {
        pane_id: bg_pane_id,
        source: "herdr:codex".into(),
        agent_label: "codex".into(),
        state: AgentState::Working,
        message: None,
        seq: Some(1),
        session_ref: None,
    });
    state.handle_app_event(AppEvent::StateChanged {
        pane_id: bg_pane_id,
        agent: Some(Agent::Codex),
        state: AgentState::Blocked,
        visible_blocker: true,
        visible_working: false,
        process_exited: false,
        observed_at: std::time::Instant::now(),
    });

    let terminal = state.terminals.get(&bg_terminal_id).unwrap();
    assert_eq!(terminal.state, AgentState::Blocked);
    let toast = state.toast.as_ref().unwrap();
    assert_eq!(toast.kind, ToastKind::NeedsAttention);
    assert_eq!(toast.title, "codex needs attention");
}

#[test]
fn reserved_native_state_report_does_not_override_screen_state() {
    let mut state = app_with_workspaces(&["active"]);
    state.active = Some(0);
    state.toast_config.delivery = crate::config::ToastDelivery::Herdr;
    let pane_id = *state.workspaces[0].panes.keys().next().unwrap();
    let terminal_id = state.workspaces[0]
        .panes
        .get(&pane_id)
        .unwrap()
        .attached_terminal_id
        .clone();

    state.handle_app_event(AppEvent::StateChanged {
        pane_id,
        agent: Some(Agent::Claude),
        state: AgentState::Working,
        visible_blocker: false,
        visible_working: false,
        process_exited: false,
        observed_at: std::time::Instant::now(),
    });
    state.handle_app_event(AppEvent::HookStateReported {
        pane_id,
        source: "herdr:claude".into(),
        agent_label: "claude".into(),
        state: AgentState::Blocked,
        message: None,
        seq: Some(1),
        session_ref: crate::agent_resume::AgentSessionRef::id("claude-session"),
    });
    let terminal = state.terminals.get(&terminal_id).unwrap();
    assert_eq!(terminal.state, AgentState::Working);
    assert!(terminal.hook_authority.is_none());
    assert!(terminal.persisted_agent_session.is_some());

    state.handle_app_event(AppEvent::StateChanged {
        pane_id,
        agent: Some(Agent::Claude),
        state: AgentState::Idle,
        visible_blocker: false,
        visible_working: false,
        process_exited: false,
        observed_at: std::time::Instant::now(),
    });

    let terminal = state.terminals.get(&terminal_id).unwrap();
    assert_eq!(terminal.state, AgentState::Idle);
    assert!(state.toast.is_none());
}

#[test]
fn official_release_preserves_process_owned_agent_identity() {
    let mut state = app_with_workspaces(&["active"]);
    let pane_id = *state.workspaces[0].panes.keys().next().unwrap();
    let terminal_id = state.workspaces[0]
        .panes
        .get(&pane_id)
        .unwrap()
        .attached_terminal_id
        .clone();

    state.handle_app_event(AppEvent::StateChanged {
        pane_id,
        agent: Some(Agent::Pi),
        state: AgentState::Working,
        visible_blocker: false,
        visible_working: true,
        process_exited: false,
        observed_at: std::time::Instant::now(),
    });
    let terminal = state.terminals.get_mut(&terminal_id).unwrap();
    terminal.set_persisted_agent_session(crate::agent_resume::PersistedAgentSession {
        source: "herdr:pi".into(),
        agent: "pi".into(),
        session_ref: crate::agent_resume::AgentSessionRef::path(
            std::env::current_dir()
                .unwrap()
                .join("release-session.jsonl")
                .display()
                .to_string(),
        )
        .unwrap(),
    });
    terminal.set_hook_authority(
        "herdr:pi".into(),
        "pi".into(),
        AgentState::Working,
        None,
        Some(1),
    );
    terminal.set_agent_name("reviewer".into());
    state.session_dirty = false;

    let updates = state.handle_app_event(AppEvent::HookAgentReleased {
        pane_id,
        source: "herdr:pi".into(),
        agent_label: "pi".into(),
        known_agent: Some(Agent::Pi),
        seq: Some(2),
    });

    assert!(updates.is_empty());
    let terminal = &state.terminals[&terminal_id];
    assert_eq!(terminal.state, AgentState::Working);
    assert_eq!(terminal.detected_agent, Some(Agent::Pi));
    assert_eq!(terminal.agent_name.as_deref(), Some("reviewer"));
    assert!(terminal.full_lifecycle_hook_authority_active());
    assert!(!state.session_dirty);
}

#[test]
fn devin_state_report_refreshes_session_without_overriding_screen_state() {
    let mut state = app_with_workspaces(&["active"]);
    let pane_id = *state.workspaces[0].panes.keys().next().unwrap();
    let terminal_id = state.workspaces[0]
        .panes
        .get(&pane_id)
        .unwrap()
        .attached_terminal_id
        .clone();

    state.handle_app_event(AppEvent::StateChanged {
        pane_id,
        agent: Some(Agent::Devin),
        state: AgentState::Idle,
        visible_blocker: false,
        visible_working: false,
        process_exited: false,
        observed_at: std::time::Instant::now(),
    });
    state.handle_app_event(AppEvent::HookStateReported {
        pane_id,
        source: "herdr:devin".into(),
        agent_label: "devin".into(),
        state: AgentState::Working,
        message: None,
        seq: Some(1),
        session_ref: crate::agent_resume::AgentSessionRef::id("devin-session"),
    });

    let terminal = state.terminals.get(&terminal_id).unwrap();
    assert_eq!(terminal.state, AgentState::Idle);
    assert!(terminal.hook_authority.is_none());
    assert!(terminal.persisted_agent_session.is_some());
}

#[test]
fn hidden_custom_session_ref_only_update_marks_session_dirty_without_visible_update() {
    let mut state = app_with_workspaces(&["active"]);
    let pane_id = *state.workspaces[0].panes.keys().next().unwrap();
    let test_dir = std::env::current_dir().unwrap();
    let first_session = test_dir.join("one.jsonl").display().to_string();
    let second_session = test_dir.join("two.jsonl").display().to_string();

    let first_updates = state.handle_app_event(AppEvent::HookStateReported {
        pane_id,
        source: "custom:pi".into(),
        agent_label: "pi".into(),
        state: AgentState::Working,
        message: None,
        seq: Some(20),
        session_ref: crate::agent_resume::AgentSessionRef::path(first_session),
    });
    assert_eq!(first_updates.len(), 1);
    state.session_dirty = false;

    let second_updates = state.handle_app_event(AppEvent::HookStateReported {
        pane_id,
        source: "custom:pi".into(),
        agent_label: "pi".into(),
        state: AgentState::Working,
        message: None,
        seq: Some(21),
        session_ref: crate::agent_resume::AgentSessionRef::path(second_session),
    });

    assert!(second_updates.is_empty());
    assert!(state.session_dirty);
}

#[test]
fn custom_release_clears_report_owned_agent() {
    let mut state = app_with_workspaces(&["active"]);
    let pane_id = *state.workspaces[0].panes.keys().next().unwrap();
    let terminal_id = state.workspaces[0]
        .pane_state(pane_id)
        .unwrap()
        .attached_terminal_id
        .clone();
    state
        .terminals
        .get_mut(&terminal_id)
        .unwrap()
        .set_hook_authority(
            "custom:agent".into(),
            "custom-agent".into(),
            AgentState::Working,
            None,
            Some(1),
        );

    state.handle_app_event(AppEvent::HookAgentReleased {
        pane_id,
        source: "custom:agent".into(),
        agent_label: "custom-agent".into(),
        known_agent: None,
        seq: Some(2),
    });

    let terminal = &state.terminals[&terminal_id];
    assert!(terminal.hook_authority.is_none());
    assert_eq!(terminal.state, AgentState::Unknown);
}

#[test]
fn terminal_cwd_report_updates_terminal_cwd_and_marks_session_dirty() {
    let mut state = app_with_workspaces(&["active"]);
    let pane_id = *state.workspaces[0].panes.keys().next().unwrap();
    let terminal_id = state.workspaces[0]
        .pane_state(pane_id)
        .unwrap()
        .attached_terminal_id
        .clone();
    let cwd = std::env::temp_dir().join(format!("herdr-cwd-report-test-{}", std::process::id()));
    std::fs::create_dir_all(&cwd).unwrap();
    state.session_dirty = false;

    let updates = state.handle_app_event(AppEvent::TerminalCwdReported {
        pane_id,
        cwd: cwd.clone(),
    });

    assert!(updates.is_empty());
    assert_eq!(state.terminals.get(&terminal_id).unwrap().cwd, cwd);
    assert!(state.session_dirty);
    let _ = std::fs::remove_dir_all(cwd);
}

#[test]
fn background_idle_sets_finished_toast() {
    let mut state = app_with_workspaces(&["active", "background"]);
    state.active = Some(0);
    state.toast_config.delivery = crate::config::ToastDelivery::Herdr;
    let bg_pane_id = *state.workspaces[1].panes.keys().next().unwrap();
    let bg_terminal_id = state.workspaces[1]
        .panes
        .get(&bg_pane_id)
        .unwrap()
        .attached_terminal_id
        .clone();
    state.terminals.get_mut(&bg_terminal_id).unwrap().state = AgentState::Working;

    state.handle_app_event(AppEvent::StateChanged {
        pane_id: bg_pane_id,
        agent: Some(Agent::Droid),
        state: AgentState::Idle,
        visible_blocker: false,
        visible_working: false,
        process_exited: false,
        observed_at: std::time::Instant::now(),
    });

    let toast = state.toast.as_ref().unwrap();
    assert_eq!(toast.kind, ToastKind::Finished);
    assert_eq!(toast.title, "droid finished");
    assert_eq!(toast.context, "background · 2");
    let target = toast.target.as_ref().expect("toast target");
    assert_eq!(&target.workspace_id, &state.workspaces[1].id);
    assert_eq!(target.pane_id, bg_pane_id);
}

#[test]
fn background_toast_includes_tab_name_when_workspace_has_multiple_tabs() {
    let mut state = app_with_workspaces(&["active", "background"]);
    state.active = Some(0);
    state.toast_config.delivery = crate::config::ToastDelivery::Herdr;
    state.workspaces[1].tabs[0].set_custom_name("main".into());
    let second_tab = state.workspaces[1].test_add_tab(Some("logs"));
    state.ensure_test_terminals();
    let bg_pane_id = state.workspaces[1].tabs[second_tab].root_pane;

    state.handle_app_event(AppEvent::StateChanged {
        pane_id: bg_pane_id,
        agent: Some(Agent::Pi),
        state: AgentState::Blocked,
        visible_blocker: false,
        visible_working: false,
        process_exited: false,
        observed_at: std::time::Instant::now(),
    });

    let toast = state.toast.as_ref().unwrap();
    assert_eq!(toast.kind, ToastKind::NeedsAttention);
    assert_eq!(toast.title, "pi needs attention");
    assert_eq!(toast.context, "background · 2 · logs");
}

#[test]
fn background_tab_in_active_workspace_still_sets_toast() {
    let mut state = app_with_workspaces(&["active"]);
    state.active = Some(0);
    state.toast_config.delivery = crate::config::ToastDelivery::Herdr;
    state.workspaces[0].tabs[0].set_custom_name("main".into());
    let second_tab = state.workspaces[0].test_add_tab(Some("logs"));
    state.ensure_test_terminals();
    let bg_pane_id = state.workspaces[0].tabs[second_tab].root_pane;

    state.handle_app_event(AppEvent::StateChanged {
        pane_id: bg_pane_id,
        agent: Some(Agent::Pi),
        state: AgentState::Blocked,
        visible_blocker: false,
        visible_working: false,
        process_exited: false,
        observed_at: std::time::Instant::now(),
    });

    let toast = state.toast.as_ref().unwrap();
    assert_eq!(toast.kind, ToastKind::NeedsAttention);
    assert_eq!(toast.title, "pi needs attention");
    assert_eq!(toast.context, "active · 1 · logs");
}

#[test]
fn active_workspace_active_tab_does_not_set_toast() {
    let mut state = app_with_workspaces(&["active"]);
    state.active = Some(0);
    state.toast_config.delivery = crate::config::ToastDelivery::Herdr;
    let pane_id = *state.workspaces[0].panes.keys().next().unwrap();

    state.handle_app_event(AppEvent::StateChanged {
        pane_id,
        agent: Some(Agent::Pi),
        state: AgentState::Blocked,
        visible_blocker: false,
        visible_working: false,
        process_exited: false,
        observed_at: std::time::Instant::now(),
    });

    assert!(state.toast.is_none());
}

#[test]
fn active_workspace_active_tab_keeps_herdr_toast_suppressed_when_outer_terminal_is_unfocused() {
    let mut state = app_with_workspaces(&["active"]);
    state.active = Some(0);
    state.outer_terminal_focus = Some(false);
    state.toast_config.delivery = crate::config::ToastDelivery::Herdr;
    let pane_id = *state.workspaces[0].panes.keys().next().unwrap();

    state.handle_app_event(AppEvent::StateChanged {
        pane_id,
        agent: Some(Agent::Pi),
        state: AgentState::Blocked,
        visible_blocker: false,
        visible_working: false,
        process_exited: false,
        observed_at: std::time::Instant::now(),
    });

    assert!(state.toast.is_none());
}

#[test]
fn active_tab_suppression_preserves_unknown_focus_behavior() {
    assert!(active_tab_suppresses_notifications(true, None));
    assert!(active_tab_suppresses_notifications(true, Some(true)));
    assert!(!active_tab_suppresses_notifications(true, Some(false)));
    assert!(!active_tab_suppresses_notifications(false, None));
}

#[test]
fn update_ready_sets_manual_update_toast() {
    let mut state = AppState::test_new();
    state.toast_config.delivery = crate::config::ToastDelivery::Herdr;

    let updates = state.handle_app_event(AppEvent::UpdateReady {
        version: "0.5.0".into(),
        install_command: "herdr update".into(),
    });

    assert!(updates.is_empty());
    assert_eq!(state.update_available.as_deref(), Some("0.5.0"));
    assert!(state.latest_release_notes_available);
    assert!(state.update_dismissed);
    let toast = state.toast.as_ref().expect("update toast");
    assert_eq!(toast.kind, ToastKind::UpdateInstalled);
    assert_eq!(toast.title, "v0.5.0 available");
    assert_eq!(
        toast.context,
        "detach, run `herdr update`, then run Herdr again to reconnect"
    );
}

#[test]
fn update_ready_uses_event_install_command_in_toast() {
    let mut state = AppState::test_new();
    state.toast_config.delivery = crate::config::ToastDelivery::Herdr;

    state.handle_app_event(AppEvent::UpdateReady {
        version: "0.5.0".into(),
        install_command: "brew update && brew upgrade herdr".into(),
    });

    assert_eq!(
        state.update_install_command,
        "brew update && brew upgrade herdr"
    );
    let toast = state.toast.as_ref().expect("update toast");
    assert_eq!(
        toast.context,
        "detach, run `brew update && brew upgrade herdr`, then run Herdr again to reconnect"
    );
}

#[test]
fn agent_detection_manifest_update_event_updates_status_and_toast() {
    let mut state = AppState::test_new();
    state.toast_config.delivery = crate::config::ToastDelivery::Herdr;
    let status = crate::detect::manifest_update::ManifestUpdateStatus {
        last_result: Some("checked".to_string()),
        ..Default::default()
    };

    let updates = state.handle_app_event(AppEvent::AgentDetectionManifestsUpdated {
        updated: vec![crate::detect::manifest_update::ManifestUpdateCommit {
            agent: Agent::Codex,
            version: crate::detect::manifest_update::ManifestVersion::parse("2026.06.10.1")
                .unwrap(),
        }],
        activated: Vec::new(),
        status,
    });

    assert!(updates.is_empty());
    assert_eq!(
        state.agent_manifest_update_status.last_result.as_deref(),
        Some("checked")
    );
    let toast = state.toast.as_ref().expect("manifest update toast");
    assert_eq!(toast.kind, ToastKind::UpdateInstalled);
    assert_eq!(toast.title, "Agent detection rules updated");
    assert_eq!(toast.context, "codex 2026.06.10.1");
}

#[test]
fn toggle_zoom_works() {
    let mut state = app_with_workspaces(&["test"]);
    state.workspaces[0].test_split(Direction::Horizontal);

    assert!(!state.workspaces[0].zoomed);
    state.toggle_zoom();
    assert!(state.workspaces[0].zoomed);
    state.toggle_zoom();
    assert!(!state.workspaces[0].zoomed);
}

#[test]
fn toggle_zoom_single_pane_noop() {
    let mut state = app_with_workspaces(&["test"]);
    state.toggle_zoom();
    assert!(!state.workspaces[0].zoomed);
}

#[test]
fn navigate_pane_changes_focus_while_zoomed() {
    let mut state = app_with_workspaces(&["test"]);
    let root = state.workspaces[0].tabs[0].root_pane;
    let right = state.workspaces[0].test_split(Direction::Horizontal);
    state.workspaces[0].layout.focus_pane(root);
    state.workspaces[0].zoomed = true;
    crate::ui::compute_view_with_runtime_registry(
        &mut state,
        &crate::terminal::TerminalRuntimeRegistry::new(),
        ratatui::layout::Rect::new(0, 0, 100, 20),
    );

    assert_eq!(state.view.pane_infos.len(), 1);
    assert_eq!(state.view.pane_infos[0].id, root);

    state.navigate_pane(NavDirection::Right);
    crate::ui::compute_view_with_runtime_registry(
        &mut state,
        &crate::terminal::TerminalRuntimeRegistry::new(),
        ratatui::layout::Rect::new(0, 0, 100, 20),
    );

    assert!(state.workspaces[0].zoomed);
    assert_eq!(state.workspaces[0].focused_pane_id(), Some(right));
    assert_eq!(state.view.pane_infos.len(), 1);
    assert_eq!(state.view.pane_infos[0].id, right);
    assert!(state.view.pane_infos[0].inner_rect.x > state.view.pane_infos[0].rect.x);
}

#[test]
fn swap_pane_direction_preserves_focus_and_swaps_layout_cells() {
    let mut state = app_with_workspaces(&["test"]);
    let root = state.workspaces[0].tabs[0].root_pane;
    let right = state.workspaces[0].test_split(Direction::Horizontal);
    state.workspaces[0].layout.focus_pane(root);
    crate::ui::compute_view_with_runtime_registry(
        &mut state,
        &crate::terminal::TerminalRuntimeRegistry::new(),
        ratatui::layout::Rect::new(0, 0, 100, 20),
    );
    let before_root_rect = state
        .view
        .pane_infos
        .iter()
        .find(|info| info.id == root)
        .unwrap()
        .rect;
    let before_right_rect = state
        .view
        .pane_infos
        .iter()
        .find(|info| info.id == right)
        .unwrap()
        .rect;

    assert!(state.swap_pane(NavDirection::Right));
    crate::ui::compute_view_with_runtime_registry(
        &mut state,
        &crate::terminal::TerminalRuntimeRegistry::new(),
        ratatui::layout::Rect::new(0, 0, 100, 20),
    );

    assert_eq!(state.workspaces[0].focused_pane_id(), Some(root));
    assert_eq!(
        state
            .view
            .pane_infos
            .iter()
            .find(|info| info.id == root)
            .unwrap()
            .rect,
        before_right_rect
    );
    assert_eq!(
        state
            .view
            .pane_infos
            .iter()
            .find(|info| info.id == right)
            .unwrap()
            .rect,
        before_root_rect
    );
}

#[test]
fn swap_pane_direction_stays_zoomed_and_mutates_hidden_layout() {
    let mut state = app_with_workspaces(&["test"]);
    let root = state.workspaces[0].tabs[0].root_pane;
    let right = state.workspaces[0].test_split(Direction::Horizontal);
    state.workspaces[0].layout.focus_pane(root);
    state.workspaces[0].zoomed = true;
    crate::ui::compute_view_with_runtime_registry(
        &mut state,
        &crate::terminal::TerminalRuntimeRegistry::new(),
        ratatui::layout::Rect::new(0, 0, 100, 20),
    );

    assert!(state.swap_pane(NavDirection::Right));
    crate::ui::compute_view_with_runtime_registry(
        &mut state,
        &crate::terminal::TerminalRuntimeRegistry::new(),
        ratatui::layout::Rect::new(0, 0, 100, 20),
    );

    assert!(state.workspaces[0].zoomed);
    assert_eq!(state.workspaces[0].focused_pane_id(), Some(root));
    assert_eq!(state.view.pane_infos.len(), 1);
    assert_eq!(state.view.pane_infos[0].id, root);

    state.workspaces[0].zoomed = false;
    crate::ui::compute_view_with_runtime_registry(
        &mut state,
        &crate::terminal::TerminalRuntimeRegistry::new(),
        ratatui::layout::Rect::new(0, 0, 100, 20),
    );
    let root_rect = state
        .view
        .pane_infos
        .iter()
        .find(|info| info.id == root)
        .unwrap()
        .rect;
    let right_rect = state
        .view
        .pane_infos
        .iter()
        .find(|info| info.id == right)
        .unwrap()
        .rect;

    assert!(root_rect.x > right_rect.x);
}

#[test]
fn close_pane_removes_from_workspace() {
    let mut state = app_with_workspaces(&["test"]);
    let closed = state.workspaces[0].test_split(Direction::Horizontal);
    state.ensure_test_terminals();
    assert_eq!(state.workspaces[0].panes.len(), 2);
    state.plugin_panes.insert(
        closed,
        crate::app::state::PluginPaneRecord {
            plugin_id: "example.pane".into(),
            entrypoint: "board".into(),
        },
    );
    state.close_pane();
    assert_eq!(state.workspaces[0].panes.len(), 1);
    assert!(!state.plugin_panes.contains_key(&closed));
    state.assert_invariants_for_test();
}

#[test]
fn pane_process_exit_publish_marks_agent_idle_before_pane_removal() {
    let mut state = app_with_workspaces(&["active", "background"]);
    state.toast_config.delivery = crate::config::ToastDelivery::Herdr;
    state.active = Some(1);
    state.ensure_test_terminals();
    let pane_id = state.workspaces[0].tabs[0].root_pane;
    let terminal_id = state.terminal_id_for_pane(0, pane_id).unwrap();
    state
        .terminals
        .get_mut(&terminal_id)
        .unwrap()
        .set_detected_state(Some(Agent::Pi), AgentState::Working);
    assert_eq!(
        state.terminals.get(&terminal_id).unwrap().state,
        AgentState::Working
    );

    let update = state
        .publish_pane_process_exit_if_agent(pane_id, false)
        .expect("process exit update");

    assert!(!state.pane_is_in_active_tab(update.ws_idx, pane_id));
    assert_eq!(update.previous_state, AgentState::Working);
    assert_eq!(update.state, AgentState::Idle);
    assert_eq!(update.agent_label.as_deref(), Some("pi"));
    assert_eq!(update.known_agent, Some(Agent::Pi));
    assert!(update.agent_released);
    assert_eq!(
        update.agent_release_status,
        Some(crate::api::schema::AgentStatus::Done)
    );
    assert!(matches!(
        state.toast.as_ref().map(|toast| toast.kind),
        Some(ToastKind::Finished)
    ));
}

#[test]
fn close_pane_removes_unattached_terminal_state() {
    let mut state = app_with_workspaces(&["test"]);
    let pane_id = state.workspaces[0].test_split(Direction::Horizontal);
    state.ensure_test_terminals();
    let terminal_id = state.terminal_id_for_pane(0, pane_id).unwrap();

    state.close_pane();

    assert!(!state.terminals.contains_key(&terminal_id));
    state.assert_invariants_for_test();
}

#[test]
fn close_tab_removes_unattached_terminal_states() {
    let mut state = app_with_workspaces(&["test"]);
    let tab_idx = state.workspaces[0].test_add_tab(Some("logs"));
    state.ensure_test_terminals();
    state.workspaces[0].switch_tab(tab_idx);
    let pane_id = state.workspaces[0].tabs[tab_idx].root_pane;
    let terminal_id = state.terminal_id_for_pane(0, pane_id).unwrap();
    state.plugin_panes.insert(
        pane_id,
        crate::app::state::PluginPaneRecord {
            plugin_id: "example.pane".into(),
            entrypoint: "board".into(),
        },
    );
    state.close_tab();

    assert!(!state.terminals.contains_key(&terminal_id));
    assert!(!state.plugin_panes.contains_key(&pane_id));
    state.assert_invariants_for_test();
}

#[test]
fn close_workspace_removes_unattached_terminal_states() {
    let mut state = app_with_workspaces(&["one", "two"]);
    let pane_id = state.workspaces[0].tabs[0].root_pane;
    let terminal_id = state.terminal_id_for_pane(0, pane_id).unwrap();
    state.plugin_panes.insert(
        pane_id,
        crate::app::state::PluginPaneRecord {
            plugin_id: "example.pane".into(),
            entrypoint: "board".into(),
        },
    );
    state.close_selected_workspace();

    assert!(!state.terminals.contains_key(&terminal_id));
    assert!(!state.plugin_panes.contains_key(&pane_id));
    state.assert_invariants_for_test();
}

#[test]
fn close_tab_closes_active_workspace_not_selected_workspace() {
    let mut state = app_with_workspaces(&["selected", "active"]);
    let active_terminal_id = state
        .terminal_id_for_pane(1, state.workspaces[1].tabs[0].root_pane)
        .unwrap();
    state.active = Some(1);
    state.selected = 0;

    state.close_tab();

    assert_eq!(state.workspaces.len(), 1);
    assert_eq!(state.workspaces[0].display_name(), "selected");
    assert!(!state.terminals.contains_key(&active_terminal_id));
    state.assert_invariants_for_test();
}

#[test]
fn close_pane_last_pane_closes_active_workspace_not_selected_workspace() {
    let mut state = app_with_workspaces(&["selected", "active"]);
    let active_terminal_id = state
        .terminal_id_for_pane(1, state.workspaces[1].tabs[0].root_pane)
        .unwrap();
    state.active = Some(1);
    state.selected = 0;

    state.close_pane();

    assert_eq!(state.workspaces.len(), 1);
    assert_eq!(state.workspaces[0].display_name(), "selected");
    assert!(!state.terminals.contains_key(&active_terminal_id));
    state.assert_invariants_for_test();
}

#[test]
fn close_pane_last_pane_in_parent_worktree_group_prompts() {
    let mut state = app_with_workspaces(&["parent", "child"]);
    mark_parent_worktree(&mut state, 0);
    mark_linked_worktree(&mut state, 1);
    state.active = Some(0);
    state.selected = 1;

    let deferred = state.close_pane();

    assert!(deferred);
    assert_eq!(state.selected, 1);
    assert_eq!(state.workspaces.len(), 2);
}

#[test]
fn close_tab_in_linked_worktree_closes_workspace_only() {
    let mut state = app_with_workspaces(&["selected", "active"]);
    mark_linked_worktree(&mut state, 1);
    state.active = Some(1);
    state.selected = 0;

    state.close_tab();

    assert_eq!(state.workspaces.len(), 1);
    assert_eq!(state.workspaces[0].display_name(), "selected");
}

#[test]
fn close_tab_last_tab_in_parent_worktree_group_prompts() {
    let mut state = app_with_workspaces(&["parent", "child"]);
    mark_parent_worktree(&mut state, 0);
    mark_linked_worktree(&mut state, 1);
    state.active = Some(0);
    state.selected = 1;

    let deferred = state.close_tab();

    assert!(deferred);
    assert_eq!(state.selected, 1);
    assert_eq!(state.workspaces.len(), 2);
}

#[test]
fn close_pane_last_pane_in_linked_worktree_closes_workspace_only() {
    let mut state = app_with_workspaces(&["selected", "active"]);
    mark_linked_worktree(&mut state, 1);
    state.active = Some(1);
    state.selected = 0;

    state.close_pane();

    assert_eq!(state.workspaces.len(), 1);
    assert_eq!(state.workspaces[0].display_name(), "selected");
}

#[test]
fn close_pane_last_pane_in_parent_worktree_group_closes_when_confirmation_disabled() {
    let mut state = app_with_workspaces(&["parent", "child", "notes"]);
    mark_parent_worktree(&mut state, 0);
    mark_linked_worktree(&mut state, 1);
    state.confirm_close = false;
    state.active = Some(0);
    state.selected = 0;

    let deferred = state.close_pane();

    assert!(!deferred);
    assert_eq!(state.workspaces.len(), 1);
    assert_eq!(state.workspaces[0].display_name(), "notes");
}
