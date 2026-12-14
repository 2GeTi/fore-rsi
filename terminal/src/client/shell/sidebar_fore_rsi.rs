// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the Herdr and ForeRSI projects

//! Workspace, workflow-group, and pane navigation for the ForeRSI terminal.
//!
//! The workflow supplies group metadata; this client only arranges existing panes.
//! A progress view is an ordinary pane, so selecting it uses the same focus path
//! as selecting an agent.

use std::{
    borrow::Cow,
    collections::{BTreeMap, HashMap},
    sync::atomic::{AtomicU64, Ordering},
};

use super::super::agent_sidebar::ordered_agent_pane_ids;
use super::sidebar::{
    displayed_workspace_status, render_parent_group_toggle, render_workspace_rows,
    workspace_entries, workspace_rows,
};
use super::*;
use crate::protocol::{ClientShellAgent, ClientShellPane};

const GROUP_TOKEN: &str = "forersi_group";
const GROUP_ORDER_TOKEN: &str = "forersi_group_order";
const MEMBER_TOKEN: &str = "forersi_member";
const ENTRY_TOKEN: &str = "forersi_entry";
const VIEW_TOKEN: &str = "forersi_view";
const CAN_RESUME_TOKEN: &str = "forersi_can_resume";
const CAN_PAUSE_TOKEN: &str = "forersi_can_pause";
const CAN_FINISH_TOKEN: &str = "forersi_can_finish";
const WORKFLOW_STATUS_TOKEN: &str = "forersi_workflow_status";
const SESSION_DIR_TOKEN: &str = "forersi_session_dir";
const ROOT_SESSION_DIR_TOKEN: &str = "forersi_root_session_dir";
const VIEWED_INNER_SESSION_TOKEN: &str = "forersi_viewed_inner_session";
const INNER_CATALOG_TOKEN: &str = "forersi_inner_catalog";
const INNER_SESSION_TOKEN: &str = "forersi_inner_session";
const INNER_SESSIONS_GROUP_KEY: &str = "forersi_inner_sessions";
const AGENT_STATE_METADATA_KEY: &str = "forersi_state";
const WORK_PROGRESS_LABEL: &str = "Work progress";
const WORK_PROGRESS_LABEL_ZH: &str = "工作进展";
const TERMINAL_LABEL: &str = "Terminal";
const TERMINAL_LABEL_ZH: &str = "终端";
const NEW_WORKSPACE_LABEL: &str = "new";
const RESUME_LABEL: &str = "▶ Resume";
const RESUME_LABEL_ZH: &str = "▶ 恢复运行";
const RESUMING_LABEL: &str = "↻ Resuming…";
const RESUMING_LABEL_ZH: &str = "↻ 恢复中…";
const PAUSE_LABEL: &str = "|| Pause";
const PAUSE_LABEL_ZH: &str = "|| 暂停";
const PAUSING_LABEL: &str = "↻ Pausing…";
const PAUSING_LABEL_ZH: &str = "↻ 暂停中…";
const FINISH_LABEL: &str = "■ Terminate";
const FINISH_LABEL_ZH: &str = "■ 终止";
const CONFIRM_FINISH_LABEL: &str = "■ Confirm";
const CONFIRM_FINISH_LABEL_ZH: &str = "■ 确认终止";
const FINISHING_LABEL: &str = "↻ Terminating…";
const FINISHING_LABEL_ZH: &str = "↻ 终止中…";
const DETACH_LABEL: &str = "detach";
const DETACH_LABEL_ZH: &str = "后台运行";
const BRAND_HEADER_ROWS: u16 = 3;
const FORERSI_LOGO_DARK_PNG: &[u8] = include_bytes!("../../../../docs/assets/forersi-dark.png");
const FORERSI_LOGO_LIGHT_PNG: &[u8] = include_bytes!("../../../../docs/assets/forersi-light.png");
const BRAND_HEX_SUBPIXELS: [&str; 6] = [
    "..CCC..", ".CS.SC.", "CS.I.CN", ".NCCCN.", "..NNN..", ".......",
];
const DETACH_COMPACT_LABEL_ZH: &str = "后台";
const BUDGET_LABEL: &str = "⚙ Accounts & Budgets";
const BUDGET_COMPACT_LABEL: &str = "⚙ Quota & Auth";
const BUDGET_AUTH_LABEL: &str = "! Accounts & Budgets (sign in)";
const BUDGET_AUTH_COMPACT_LABEL: &str = "! Accounts (sign in)";
const BUDGET_LABEL_ZH: &str = "⚙ 账号与预算";
const BUDGET_COMPACT_LABEL_ZH: &str = "⚙ 账号与预算";
const BUDGET_AUTH_LABEL_ZH: &str = "! 账号与预算 (需登录)";
const BUDGET_AUTH_COMPACT_LABEL_ZH: &str = "! 账号 (需登录)";
const MENU_LABEL: &str = "menu";
const MENU_LABEL_ZH: &str = "菜单";
const UI_LANGUAGE_CACHE_TTL: std::time::Duration = std::time::Duration::from_millis(500);
const RESUME_OPTIMISTIC_TTL: std::time::Duration = std::time::Duration::from_secs(6);
const CONFIRM_FINISH_TTL: std::time::Duration = std::time::Duration::from_secs(4);
const LEGACY_TRUNCATED_TOKEN_VALUE_LEN: usize = 80;

static NEXT_UI_LANGUAGE_TEMP: AtomicU64 = AtomicU64::new(1);

thread_local! {
    static UI_LANGUAGE_CACHE: std::cell::Cell<Option<(std::time::Instant, bool)>> =
        const { std::cell::Cell::new(None) };
    static RESUMING_SESSION: std::cell::RefCell<Option<(String, std::time::Instant)>> =
        const { std::cell::RefCell::new(None) };
    static STOPPING_SESSION: std::cell::RefCell<Option<(String, bool, std::time::Instant)>> =
        const { std::cell::RefCell::new(None) };
    static CONFIRM_FINISH_SESSION: std::cell::RefCell<Option<(String, std::time::Instant)>> =
        const { std::cell::RefCell::new(None) };
    static OPTIMISTIC_VIEWED_INNER: std::cell::RefCell<Option<(String, String, std::time::Instant)>> =
        const { std::cell::RefCell::new(None) };
    static RESOLVED_SESSION_DIRS: std::cell::RefCell<HashMap<String, String>> =
        std::cell::RefCell::new(HashMap::new());
    #[cfg(test)]
    static TEST_UI_LANGUAGE_PATH: std::cell::RefCell<Option<std::path::PathBuf>> =
        const { std::cell::RefCell::new(None) };
}

#[derive(Clone)]
pub(in crate::client::shell) struct ForeRsiControlBar<'a> {
    pub(in crate::client::shell) session_dir: Cow<'a, str>,
    pub(in crate::client::shell) can_resume: bool,
    pub(in crate::client::shell) can_pause: bool,
    pub(in crate::client::shell) can_finish: bool,
}

/// Pane identity is available before the harness has been detected as an agent.
#[derive(Clone, Copy)]
struct Member<'a> {
    pane: &'a ClientShellPane,
    agent: Option<&'a ClientShellAgent>,
    tab_label: Option<&'a str>,
}

impl<'a> Member<'a> {
    fn token(self, key: &str) -> Option<&'a str> {
        token(&self.pane.tokens, key)
    }
}

#[derive(Default)]
struct ForeRsiGroup<'a> {
    order: Option<u64>,
    has_entry: bool,
    members: Vec<Member<'a>>,
}

/// Rows in the unified workspace → group → pane tree.
enum NavigationRow<'a> {
    Workspace {
        entry: WorkspaceEntry,
        workspace: &'a ClientShellWorkspace,
    },
    Group {
        label: &'a str,
        depth: u16,
        inner_rail: bool,
    },
    Member {
        member: Member<'a>,
        depth: u16,
        inner_rail: bool,
    },
    InnerSession {
        name: &'a str,
        node_badge: &'a str,
        live: bool,
        expanded: bool,
        default_open: bool,
        active: bool,
    },
    InnerProgress {
        session_name: &'a str,
        default_open: bool,
        focused: bool,
    },
}

enum EndpointNavigationRow<'a> {
    Endpoint {
        endpoint: &'a ClientShellEndpoint,
    },
    Content {
        endpoint: &'a ClientShellEndpoint,
        row: NavigationRow<'a>,
    },
}

/// Return whether the shared ForeRSI UI language preference is set to Chinese (`"zh"`).
///
/// Called by ForeRSI sidebar, menu, overlay, mode-bar, and confirmation renderers. Caches the
/// file check per thread for `UI_LANGUAGE_CACHE_TTL` so 60 FPS frame composition avoids per-frame
/// filesystem reads while still syncing external `Work progress` toggles within 500 ms.
pub(in crate::client::shell) fn ui_language_is_chinese() -> bool {
    let Some(path) = ui_language_path() else {
        return false;
    };
    let now = std::time::Instant::now();
    if let Some((checked_at, is_zh)) = UI_LANGUAGE_CACHE.with(|cache| cache.get()) {
        if now.saturating_duration_since(checked_at) < UI_LANGUAGE_CACHE_TTL {
            return is_zh;
        }
    }
    let is_zh = std::fs::read(path).is_ok_and(|value| value.trim_ascii() == b"zh");
    UI_LANGUAGE_CACHE.with(|cache| cache.set(Some((now, is_zh))));
    is_zh
}

/// Toggle the shared ForeRSI UI language (`"en"` <-> `"zh"`) atomically on disk and refresh cache.
///
/// Called by `ClientShellState::handle_mouse` when clicking the sidebar footer language button.
/// Writes `<config_dir>/ui-language` via a private (`0o600`) sibling staging file in a `0o700`
/// parent directory and returns whether the newly persisted preference is Chinese.
pub(in crate::client::shell) fn toggle_ui_language() -> std::io::Result<bool> {
    use std::io::Write as _;

    let path = ui_language_path().ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::NotFound,
            "ui-language path is not configured",
        )
    })?;
    let next_is_zh = !std::fs::read(&path).is_ok_and(|value| value.trim_ascii() == b"zh");
    let parent = path.parent().ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "ui-language path has no parent directory",
        )
    })?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt as _;
        let mut builder = std::fs::DirBuilder::new();
        builder.recursive(true).mode(0o700);
        builder.create(parent)?;
    }
    #[cfg(not(unix))]
    {
        std::fs::create_dir_all(parent)?;
    }
    let sequence = NEXT_UI_LANGUAGE_TEMP.fetch_add(1, Ordering::Relaxed);
    let temp_path = parent.join(format!(
        ".ui-language.tmp-{}-{sequence}",
        std::process::id()
    ));
    let write_result = (|| -> std::io::Result<()> {
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            options.mode(0o600);
        }
        let mut file = options.open(&temp_path)?;
        file.write_all(if next_is_zh { b"zh\n" } else { b"en\n" })?;
        file.flush()?;
        drop(file);
        std::fs::rename(&temp_path, &path)
    })();
    if write_result.is_err() {
        let _ = std::fs::remove_file(&temp_path);
        return write_result.map(|()| next_is_zh);
    }
    UI_LANGUAGE_CACHE.with(|cache| cache.set(Some((std::time::Instant::now(), next_is_zh))));
    Ok(next_is_zh)
}

fn token<'a>(tokens: &'a [(String, String)], key: &str) -> Option<&'a str> {
    tokens
        .iter()
        .find(|(name, _)| name == key)
        .map(|(_, value)| value.as_str())
}

/// Return whether the snapshot contains any workflow-managed agent pane (including standby).
pub(in crate::client::shell) fn has_workflow_agent_panes(snapshot: &ClientShellSnapshot) -> bool {
    snapshot.panes.iter().any(|pane| {
        token(&pane.tokens, GROUP_TOKEN).is_some() || token(&pane.tokens, MEMBER_TOKEN).is_some()
    })
}

/// Return whether any workflow-managed pane owns a live agent in an active execution state.
pub(in crate::client::shell) fn has_active_workflow_agents(snapshot: &ClientShellSnapshot) -> bool {
    match workflow_status_token(snapshot) {
        Some("running") => return true,
        Some(
            "paused" | "stopped" | "stopped_budget" | "stopped_deadline" | "stopped_condition"
            | "completed" | "failed" | "interrupted",
        ) => return false,
        _ => {}
    }
    snapshot.panes.iter().any(|pane| {
        if token(&pane.tokens, INNER_SESSION_TOKEN).is_some() {
            return false;
        }
        let is_workflow_member = token(&pane.tokens, GROUP_TOKEN).is_some()
            || token(&pane.tokens, MEMBER_TOKEN).is_some();
        let state = token(&pane.tokens, AGENT_STATE_METADATA_KEY);
        is_workflow_member && matches!(state, Some("queued" | "running" | "sleeping" | "pausing"))
    })
}

fn progress_flag(pane: &ClientShellPane, key: &str) -> bool {
    token(&pane.tokens, key) == Some("1")
}

/// Return the workflow lifecycle status token advertised by `Work progress`, if any.
pub(in crate::client::shell) fn workflow_status_token(
    snapshot: &ClientShellSnapshot,
) -> Option<&str> {
    let pane = progress_pane(snapshot)?;
    token(&pane.tokens, WORKFLOW_STATUS_TOKEN).filter(|value| !value.is_empty())
}

/// Recover a full session directory path when a legacy running terminal server clamped tokens at 80 chars.
fn resolve_session_dir_token(raw: &str) -> Cow<'_, str> {
    if raw.chars().count() != LEGACY_TRUNCATED_TOKEN_VALUE_LEN {
        return Cow::Borrowed(raw);
    }
    if let Some(cached) = RESOLVED_SESSION_DIRS.with(|slot| slot.borrow().get(raw).cloned()) {
        return Cow::Owned(cached);
    }
    let raw_path = std::path::Path::new(raw);
    if raw_path.join("runtime").join("workflow.json").is_file() {
        RESOLVED_SESSION_DIRS.with(|slot| {
            slot.borrow_mut().insert(raw.to_owned(), raw.to_owned());
        });
        return Cow::Borrowed(raw);
    }
    let mut ancestor = raw_path.parent();
    for _ in 0..8 {
        if ancestor.is_some_and(std::path::Path::is_dir) {
            break;
        }
        ancestor = ancestor.and_then(std::path::Path::parent);
    }
    let mut resolved: Option<String> = None;
    if let Some(root_anc) = ancestor.filter(|p| p.is_dir()) {
        let mut matches: Vec<(std::path::PathBuf, bool)> = Vec::new();
        collect_truncated_session_matches(root_anc, raw, 8, &mut matches);
        matches.sort_by(|a, b| a.0.cmp(&b.0));
        if matches.len() == 1 {
            resolved = Some(matches[0].0.to_string_lossy().into_owned());
        } else if matches.len() > 1 {
            let mut running = matches.iter().filter(|(_, live)| *live);
            if let (Some((only_live, _)), None) = (running.next(), running.next()) {
                resolved = Some(only_live.to_string_lossy().into_owned());
            }
        }
    }
    if let Some(found) = resolved {
        RESOLVED_SESSION_DIRS.with(|slot| {
            slot.borrow_mut().insert(raw.to_owned(), found.clone());
        });
        return Cow::Owned(found);
    }
    Cow::Borrowed(raw)
}

fn collect_truncated_session_matches(
    dir: &std::path::Path,
    raw_prefix: &str,
    remaining_depth: usize,
    out: &mut Vec<(std::path::PathBuf, bool)>,
) {
    if remaining_depth == 0 {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let candidate = entry.path();
        if !candidate.is_dir() {
            continue;
        }
        let cand_str = candidate.to_string_lossy();
        // Prune branches that already diverge from `raw_prefix`.
        if cand_str.len() <= raw_prefix.len() {
            if !raw_prefix.starts_with(cand_str.as_ref()) {
                continue;
            }
        } else if !cand_str.starts_with(raw_prefix) {
            continue;
        }
        let wf_file = candidate.join("runtime").join("workflow.json");
        if cand_str.len() > raw_prefix.len() && wf_file.is_file() {
            let is_running = std::fs::read_to_string(&wf_file).ok().is_some_and(|body| {
                body.contains("\"state\": \"running\"") || body.contains("\"state\":\"running\"")
            });
            out.push((candidate, is_running));
        } else {
            collect_truncated_session_matches(&candidate, raw_prefix, remaining_depth - 1, out);
        }
    }
}

/// Return `<session_dir>` and active control flags advertised by `Work progress`.
pub(in crate::client::shell) fn session_controls(
    snapshot: &ClientShellSnapshot,
) -> Option<ForeRsiControlBar<'_>> {
    let pane = progress_pane(snapshot)?;
    let session_dir = resolve_session_dir_token(token(&pane.tokens, SESSION_DIR_TOKEN)?);
    let can_resume = progress_flag(pane, CAN_RESUME_TOKEN);
    let can_pause = progress_flag(pane, CAN_PAUSE_TOKEN);
    let can_finish = progress_flag(pane, CAN_FINISH_TOKEN);
    if !can_resume {
        RESUMING_SESSION.with(|slot| {
            *slot.borrow_mut() = None;
        });
    }
    if !can_pause && !can_finish {
        STOPPING_SESSION.with(|slot| {
            *slot.borrow_mut() = None;
        });
    }
    if !can_finish {
        CONFIRM_FINISH_SESSION.with(|slot| {
            *slot.borrow_mut() = None;
        });
    }
    if !can_resume && !can_pause && !can_finish {
        return None;
    }
    Some(ForeRsiControlBar {
        session_dir,
        can_resume,
        can_pause,
        can_finish,
    })
}

/// Return `<session_dir>` when `Work progress` advertises a resumable stopped/failed session.
pub(in crate::client::shell) fn resumable_session_dir(
    snapshot: &ClientShellSnapshot,
) -> Option<Cow<'_, str>> {
    session_controls(snapshot)
        .filter(|ctrl| ctrl.can_resume)
        .map(|ctrl| ctrl.session_dir)
}

fn write_runtime_request(session_dir: &str, filename: &str, payload: &[u8]) -> std::io::Result<()> {
    use std::io::Write as _;

    let runtime_dir = std::path::Path::new(session_dir).join("runtime");
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt as _;
        let mut builder = std::fs::DirBuilder::new();
        builder.recursive(true).mode(0o700);
        builder.create(&runtime_dir)?;
    }
    #[cfg(not(unix))]
    {
        std::fs::create_dir_all(&runtime_dir)?;
    }
    let sequence = NEXT_UI_LANGUAGE_TEMP.fetch_add(1, Ordering::Relaxed);
    let temp_path = runtime_dir.join(format!("{filename}.tmp-{}-{sequence}", std::process::id()));
    let target_path = runtime_dir.join(filename);
    let write_result = (|| -> std::io::Result<()> {
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            options.mode(0o600);
        }
        let mut file = options.open(&temp_path)?;
        file.write_all(payload)?;
        file.flush()?;
        drop(file);
        std::fs::rename(&temp_path, &target_path)
    })();
    if write_result.is_err() {
        let _ = std::fs::remove_file(&temp_path);
    }
    write_result
}

/// Atomically write `<session_dir>/runtime/.resume-request` when `▶ Resume` is clicked.
pub(in crate::client::shell) fn request_workflow_resume(session_dir: &str) -> std::io::Result<()> {
    write_runtime_request(session_dir, ".resume-request", b"resume\n")?;
    CONFIRM_FINISH_SESSION.with(|slot| {
        *slot.borrow_mut() = None;
    });
    RESUMING_SESSION.with(|slot| {
        *slot.borrow_mut() = Some((
            session_dir.to_owned(),
            std::time::Instant::now() + RESUME_OPTIMISTIC_TTL,
        ));
    });
    Ok(())
}

/// Atomically write `<session_dir>/runtime/.stop-request` (`pause` or `finish`).
pub(in crate::client::shell) fn request_workflow_stop(
    session_dir: &str,
    finish: bool,
) -> std::io::Result<()> {
    let payload: &[u8] = if finish { b"finish\n" } else { b"pause\n" };
    write_runtime_request(session_dir, ".stop-request", payload)?;
    CONFIRM_FINISH_SESSION.with(|slot| {
        *slot.borrow_mut() = None;
    });
    STOPPING_SESSION.with(|slot| {
        *slot.borrow_mut() = Some((
            session_dir.to_owned(),
            finish,
            std::time::Instant::now() + RESUME_OPTIMISTIC_TTL,
        ));
    });
    Ok(())
}

/// Arm a 4-second inline confirmation on 1st click; return `true` on 2nd click within TTL.
pub(in crate::client::shell) fn arm_or_confirm_workflow_finish(session_dir: &str) -> bool {
    CONFIRM_FINISH_SESSION.with(|slot| {
        let now = std::time::Instant::now();
        let mut active = slot.borrow_mut();
        if let Some((dir, until)) = active.as_ref() {
            if dir == session_dir && now < *until {
                *active = None;
                return true;
            }
        }
        *active = Some((session_dir.to_owned(), now + CONFIRM_FINISH_TTL));
        false
    })
}

fn is_session_resuming(session_dir: &str) -> bool {
    RESUMING_SESSION.with(|slot| {
        let mut active = slot.borrow_mut();
        match active.as_ref() {
            Some((dir, until)) if dir == session_dir && std::time::Instant::now() < *until => true,
            Some(_) => {
                *active = None;
                false
            }
            None => false,
        }
    })
}

fn session_stopping_mode(session_dir: &str) -> Option<bool> {
    STOPPING_SESSION.with(|slot| {
        let mut active = slot.borrow_mut();
        match active.as_ref() {
            Some((dir, finish, until))
                if dir == session_dir && std::time::Instant::now() < *until =>
            {
                Some(*finish)
            }
            Some(_) => {
                *active = None;
                None
            }
            None => None,
        }
    })
}

fn is_confirming_finish(session_dir: &str) -> bool {
    CONFIRM_FINISH_SESSION.with(|slot| {
        let mut active = slot.borrow_mut();
        match active.as_ref() {
            Some((dir, until)) if dir == session_dir && std::time::Instant::now() < *until => true,
            Some(_) => {
                *active = None;
                false
            }
            None => false,
        }
    })
}

/// Return the earliest optimistic sidebar badge deadline (`Confirm`, `Resuming…`, `Pausing…`, view switch).
pub(in crate::client::shell) fn next_optimistic_deadline() -> Option<std::time::Instant> {
    let mut earliest: Option<std::time::Instant> = None;
    let mut consider = |candidate: Option<std::time::Instant>| {
        if let Some(deadline) = candidate {
            earliest = Some(earliest.map_or(deadline, |cur| cur.min(deadline)));
        }
    };
    consider(RESUMING_SESSION.with(|s| s.borrow().as_ref().map(|(_, u)| *u)));
    consider(STOPPING_SESSION.with(|s| s.borrow().as_ref().map(|(_, _, u)| *u)));
    consider(CONFIRM_FINISH_SESSION.with(|s| s.borrow().as_ref().map(|(_, u)| *u)));
    consider(OPTIMISTIC_VIEWED_INNER.with(|s| s.borrow().as_ref().map(|(_, _, u)| *u)));
    earliest
}

/// Clear expired optimistic sidebar badge deadlines and return `true` when any expired.
pub(in crate::client::shell) fn expire_optimistic_deadlines(now: std::time::Instant) -> bool {
    let mut expired = false;
    RESUMING_SESSION.with(|slot| {
        let mut guard = slot.borrow_mut();
        if guard.as_ref().is_some_and(|(_, u)| now >= *u) {
            *guard = None;
            expired = true;
        }
    });
    STOPPING_SESSION.with(|slot| {
        let mut guard = slot.borrow_mut();
        if guard.as_ref().is_some_and(|(_, _, u)| now >= *u) {
            *guard = None;
            expired = true;
        }
    });
    CONFIRM_FINISH_SESSION.with(|slot| {
        let mut guard = slot.borrow_mut();
        if guard.as_ref().is_some_and(|(_, u)| now >= *u) {
            *guard = None;
            expired = true;
        }
    });
    OPTIMISTIC_VIEWED_INNER.with(|slot| {
        let mut guard = slot.borrow_mut();
        if guard.as_ref().is_some_and(|(_, _, u)| now >= *u) {
            *guard = None;
            expired = true;
        }
    });
    expired
}

#[derive(Clone, Copy)]
struct InnerCatalogEntry<'a> {
    name: &'a str,
    node_badge: &'a str,
    live: bool,
}

fn root_session_dir_for(snapshot: &ClientShellSnapshot) -> Option<Cow<'_, str>> {
    let pane = progress_pane(snapshot)?;
    token(&pane.tokens, ROOT_SESSION_DIR_TOKEN)
        .filter(|s| !s.is_empty())
        .or_else(|| token(&pane.tokens, SESSION_DIR_TOKEN).filter(|s| !s.is_empty()))
        .map(resolve_session_dir_token)
}

fn effective_viewed_inner_session(snapshot: &ClientShellSnapshot) -> Option<String> {
    let pane = progress_pane(snapshot)?;
    let reported = token(&pane.tokens, VIEWED_INNER_SESSION_TOKEN).unwrap_or("");
    let root_dir = root_session_dir_for(snapshot).unwrap_or(Cow::Borrowed(""));
    let optimistic = OPTIMISTIC_VIEWED_INNER.with(|slot| {
        let mut guard = slot.borrow_mut();
        match guard.as_ref() {
            Some((dir, target, until))
                if dir == root_dir.as_ref() && std::time::Instant::now() < *until =>
            {
                if target == reported {
                    *guard = None;
                    None
                } else {
                    Some(target.clone())
                }
            }
            Some(_) => {
                *guard = None;
                None
            }
            None => None,
        }
    });
    let resolved = optimistic.unwrap_or_else(|| reported.to_owned());
    (!resolved.is_empty()).then_some(resolved)
}

/// Return `(progress_pane_id, root_session_dir)` for the left-sidebar `⚙ 订阅账号与预算` button.
pub(in crate::client::shell) fn budget_button_target(
    snapshot: &ClientShellSnapshot,
) -> Option<(&str, Cow<'_, str>)> {
    let pane = progress_pane(snapshot)?;
    let root_dir = root_session_dir_for(snapshot)?;
    Some((pane.pane_id.as_str(), root_dir))
}

/// Write `<root_session_dir>/runtime/.view-request` (`open_budget`) to pop open `BudgetHarnessModal`.
pub(in crate::client::shell) fn request_fore_rsi_open_budget(
    root_session_dir: &str,
) -> std::io::Result<()> {
    write_runtime_request(root_session_dir, ".view-request", b"open_budget\n")
}

/// Write `<root_session_dir>/runtime/.view-request` (`root` or `inner:<name>`) on sidebar click.
pub(in crate::client::shell) fn request_fore_rsi_view_switch(
    root_session_dir: &str,
    inner_session: Option<&str>,
) -> std::io::Result<()> {
    let payload = match inner_session {
        Some(name) if !name.is_empty() => format!("inner:{name}\n"),
        _ => "root\n".to_owned(),
    };
    write_runtime_request(root_session_dir, ".view-request", payload.as_bytes())?;
    OPTIMISTIC_VIEWED_INNER.with(|slot| {
        *slot.borrow_mut() = Some((
            root_session_dir.to_owned(),
            inner_session.unwrap_or("").to_owned(),
            std::time::Instant::now() + std::time::Duration::from_millis(2500),
        ));
    });
    Ok(())
}

fn inner_open_key(name: &str) -> String {
    format!("forersi:inner:open:{name}")
}

fn inner_closed_key(name: &str) -> String {
    format!("forersi:inner:closed:{name}")
}

pub(in crate::client::shell) fn is_inner_session_expanded(
    collapsed_groups: &HashSet<String>,
    name: &str,
    default_open: bool,
) -> bool {
    if default_open {
        !collapsed_groups.contains(&inner_closed_key(name))
    } else {
        collapsed_groups.contains(&inner_open_key(name))
    }
}

pub(in crate::client::shell) fn toggle_inner_session_expanded(
    collapsed_groups: &mut HashSet<String>,
    name: &str,
    default_open: bool,
) {
    let currently_open = is_inner_session_expanded(collapsed_groups, name, default_open);
    collapsed_groups.remove(&inner_open_key(name));
    collapsed_groups.remove(&inner_closed_key(name));
    if currently_open && default_open {
        collapsed_groups.insert(inner_closed_key(name));
    } else if !currently_open && !default_open {
        collapsed_groups.insert(inner_open_key(name));
    }
}

pub(in crate::client::shell) fn expand_inner_session(
    collapsed_groups: &mut HashSet<String>,
    name: &str,
    default_open: bool,
) {
    collapsed_groups.remove(&inner_closed_key(name));
    if !default_open {
        collapsed_groups.insert(inner_open_key(name));
    }
}

fn parse_inner_catalog(snapshot: &ClientShellSnapshot) -> Vec<InnerCatalogEntry<'_>> {
    let Some(pane) = progress_pane(snapshot) else {
        return Vec::new();
    };
    let Some(raw) = token(&pane.tokens, INNER_CATALOG_TOKEN).filter(|s| !s.is_empty()) else {
        return Vec::new();
    };
    let mut entries = Vec::new();
    for chunk in raw.split(';') {
        if chunk.is_empty() {
            continue;
        }
        let mut fields = chunk.splitn(3, '|');
        let (Some(raw_name), Some(raw_badge), Some(raw_live)) =
            (fields.next(), fields.next(), fields.next())
        else {
            continue;
        };
        let name = raw_name.trim();
        let live_flag = raw_live.trim();
        if name.is_empty() || !matches!(live_flag, "0" | "1") {
            continue;
        }
        let node_badge = raw_badge.trim();
        let live = live_flag == "1";
        entries.push(InnerCatalogEntry {
            name,
            node_badge,
            live,
        });
    }
    entries
}

/// Find the progress view independently of whether a harness is detected in its pane.
pub(in crate::client::shell) fn progress_pane(
    snapshot: &ClientShellSnapshot,
) -> Option<&ClientShellPane> {
    snapshot
        .panes
        .iter()
        .find(|pane| token(&pane.tokens, VIEW_TOKEN) == Some("progress"))
}

/// Identify the workspace hosting a ForeRSI workflow even if the progress pane is restarting.
pub(in crate::client::shell) fn workflow_workspace_id(
    snapshot: &ClientShellSnapshot,
) -> Option<&str> {
    if let Some(pane) = progress_pane(snapshot) {
        return Some(pane.workspace_id.as_str());
    }
    snapshot
        .workspaces
        .iter()
        .find(|w| token(&w.tokens, ENTRY_TOKEN).is_some())
        .map(|w| w.workspace_id.as_str())
        .or_else(|| {
            snapshot
                .panes
                .iter()
                .find(|p| {
                    token(&p.tokens, GROUP_TOKEN).is_some()
                        || token(&p.tokens, MEMBER_TOKEN).is_some()
                })
                .map(|p| p.workspace_id.as_str())
        })
}

/// Build the Kitty graphics placement descriptor for the ForeRSI sidebar brand header.
pub(in crate::client::shell) fn brand_logo_placement(
    area: Rect,
    light_theme: bool,
) -> crate::kitty_graphics::surface::ChromeGraphicPlacement {
    let (png_bytes, data_fingerprint) = if light_theme {
        (FORERSI_LOGO_LIGHT_PNG, 2)
    } else {
        (FORERSI_LOGO_DARK_PNG, 1)
    };
    crate::kitty_graphics::surface::ChromeGraphicPlacement {
        id: "forersi_brand_logo",
        png_bytes: std::sync::Arc::from(png_bytes),
        data_fingerprint,
        image_width: 1640,
        image_height: 414,
        source_x: 16,
        source_y: 16,
        source_width: 1608,
        source_height: 382,
        area: Rect::new(
            area.x.saturating_add(1),
            area.y,
            area.width.saturating_sub(2),
            area.height,
        ),
        max_rows: 2,
        center: false,
    }
}

#[derive(Clone)]
struct CachedChartPng {
    mtime: Option<std::time::SystemTime>,
    len: u64,
    bytes: std::sync::Arc<[u8]>,
    width: u32,
    height: u32,
    fingerprint: u64,
}

#[derive(serde::Deserialize)]
struct ChartsOverlaySpec {
    visible: bool,
    #[serde(default)]
    charts: Vec<ChartRectSpec>,
}

#[derive(serde::Deserialize)]
struct ChartRectSpec {
    path: String,
    x: u16,
    y: u16,
    width: u16,
    height: u16,
}

struct CachedOverlaySpec {
    path: std::path::PathBuf,
    mtime: Option<std::time::SystemTime>,
    len: u64,
    spec: Option<ChartsOverlaySpec>,
}

thread_local! {
    static LAST_KITTY_SIGNAL: std::cell::RefCell<Option<(String, bool)>> =
        const { std::cell::RefCell::new(None) };
    static CACHED_OVERLAY_JSON: std::cell::RefCell<Option<CachedOverlaySpec>> =
        const { std::cell::RefCell::new(None) };
    static CACHED_CHART_PNGS: std::cell::RefCell<std::collections::HashMap<String, CachedChartPng>> =
        std::cell::RefCell::new(std::collections::HashMap::new());
}

fn parse_png_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    const PNG_SIG: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
    if bytes.len() < 24 || &bytes[..8] != PNG_SIG || &bytes[12..16] != b"IHDR" {
        return None;
    }
    let w = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
    let h = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
    (w > 0 && h > 0).then_some((w, h))
}

fn load_cached_chart_png(path_str: &str) -> Option<CachedChartPng> {
    let meta = std::fs::metadata(path_str).ok()?;
    let mtime = meta.modified().ok();
    let len = meta.len();
    if len == 0 || len > 16 * 1024 * 1024 {
        return None;
    }
    if let Some(hit) = CACHED_CHART_PNGS.with(|cache| {
        cache
            .borrow()
            .get(path_str)
            .filter(|entry| entry.mtime == mtime && entry.len == len)
            .cloned()
    }) {
        return Some(hit);
    }
    let raw = std::fs::read(path_str).ok()?;
    let (width, height) = parse_png_dimensions(&raw)?;
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    use std::hash::{Hash, Hasher};
    path_str.hash(&mut hasher);
    len.hash(&mut hasher);
    raw[..raw.len().min(512)].hash(&mut hasher);
    raw[raw.len().saturating_sub(512)..].hash(&mut hasher);
    let entry = CachedChartPng {
        mtime,
        len,
        bytes: std::sync::Arc::from(raw),
        width,
        height,
        fingerprint: hasher.finish(),
    };
    CACHED_CHART_PNGS.with(|cache| {
        let mut map = cache.borrow_mut();
        if map.len() >= 8 {
            map.clear();
        }
        map.insert(path_str.to_owned(), entry.clone());
    });
    Some(entry)
}

/// Sync `.client-kitty` capability marker and return active `Work progress` chart PNG placements.
pub(in crate::client::shell) fn sync_and_collect_chart_placements(
    snapshot: Option<&ClientShellSnapshot>,
    pane_surface: Rect,
    kitty_active: bool,
) -> Vec<crate::kitty_graphics::surface::ChromeGraphicPlacement> {
    let Some(snap) = snapshot else {
        return Vec::new();
    };
    let Some(root_dir) = root_session_dir_for(snap) else {
        return Vec::new();
    };
    LAST_KITTY_SIGNAL.with(|slot| {
        let mut guard = slot.borrow_mut();
        let desired = (root_dir.as_ref().to_owned(), kitty_active);
        if guard.as_ref() != Some(&desired) {
            let payload = if kitty_active { b"1\n" } else { b"0\n" };
            if write_runtime_request(root_dir.as_ref(), ".client-kitty", payload).is_ok() {
                *guard = Some(desired);
            }
        }
    });
    if !kitty_active || pane_surface.is_empty() {
        return Vec::new();
    }
    let Some(progress) = progress_pane(snap) else {
        return Vec::new();
    };
    if !progress.focused {
        return Vec::new();
    }
    let overlay_path = std::path::Path::new(root_dir.as_ref())
        .join("runtime")
        .join(".charts-overlay.json");
    let Ok(meta) = std::fs::metadata(&overlay_path) else {
        return Vec::new();
    };
    let mtime = meta.modified().ok();
    let len = meta.len();
    let parsed = CACHED_OVERLAY_JSON.with(|slot| {
        let mut guard = slot.borrow_mut();
        if let Some(ref cached) = *guard {
            if cached.path == overlay_path && cached.mtime == mtime && cached.len == len {
                return cached.spec.as_ref().map(|s| {
                    (
                        s.visible,
                        s.charts
                            .iter()
                            .map(|c| (c.path.clone(), c.x, c.y, c.width, c.height))
                            .collect::<Vec<_>>(),
                    )
                });
            }
        }
        let spec: Option<ChartsOverlaySpec> = std::fs::read_to_string(&overlay_path)
            .ok()
            .and_then(|txt| serde_json::from_str(&txt).ok());
        let out = spec.as_ref().map(|s| {
            (
                s.visible,
                s.charts
                    .iter()
                    .map(|c| (c.path.clone(), c.x, c.y, c.width, c.height))
                    .collect::<Vec<_>>(),
            )
        });
        *guard = Some(CachedOverlaySpec {
            path: overlay_path.clone(),
            mtime,
            len,
            spec,
        });
        out
    });
    let Some((true, charts)) = parsed else {
        return Vec::new();
    };
    const IDS: [&str; 2] = ["forersi_chart_left", "forersi_chart_right"];
    let mut out = Vec::new();
    for (idx, (path, rx, ry, rw, rh)) in charts.into_iter().take(2).enumerate() {
        if rw == 0 || rh == 0 {
            continue;
        }
        let abs_x = pane_surface.x.saturating_add(rx);
        let abs_y = pane_surface.y.saturating_add(ry);
        if abs_x >= pane_surface.right() || abs_y >= pane_surface.bottom() {
            continue;
        }
        let clipped_w = rw.min(pane_surface.right().saturating_sub(abs_x));
        let clipped_h = rh.min(pane_surface.bottom().saturating_sub(abs_y));
        if clipped_w < 4 || clipped_h < 3 {
            continue;
        }
        let Some(png) = load_cached_chart_png(&path) else {
            continue;
        };
        out.push(crate::kitty_graphics::surface::ChromeGraphicPlacement {
            id: IDS[idx],
            png_bytes: png.bytes,
            data_fingerprint: png.fingerprint,
            image_width: png.width,
            image_height: png.height,
            source_x: 0,
            source_y: 0,
            source_width: png.width,
            source_height: png.height,
            area: Rect::new(abs_x, abs_y, clipped_w, clipped_h),
            max_rows: clipped_h,
            center: true,
        });
    }
    out
}

/// Pin the ForeRSI brand header, progress shortcut, and terminal creation above the scrollable tree.
pub(super) fn render_progress_shortcuts(
    buffer: &mut Buffer,
    mut area: Rect,
    snapshot: &ClientShellSnapshot,
    config: &ClientShellConfig,
    state: &ShellRenderState<'_>,
    hits: &mut ShellHitMap,
    workflow_sidebar: bool,
) -> Rect {
    let pane = progress_pane(snapshot);
    let viewed_inner = effective_viewed_inner_session(snapshot);
    let root_dir = root_session_dir_for(snapshot);
    if config.fore_rsi && !state.sidebar_collapsed && area.width >= 16 && area.height >= 10 {
        render_sidebar_background(
            buffer,
            Rect::new(area.x, area.y, area.width, BRAND_HEADER_ROWS),
            &config.palette,
        );
        let brand_rect = Rect::new(area.x, area.y, area.width - 1, BRAND_HEADER_ROWS);
        hits.sidebar_brand = brand_rect;
        if !state.kitty_brand_logo {
            render_brand_header_cells(buffer, brand_rect, &config.palette, state.sidebar_is_light);
        }
        if config.mouse_capture {
            if let Some(progress) = pane {
                if let Some(ref rdir) = root_dir {
                    hits.fore_rsi_view_switches.push(ForeRsiViewSwitchHit {
                        rect: brand_rect,
                        progress_pane_id: progress.pane_id.clone(),
                        root_session_dir: rdir.as_ref().to_owned(),
                        inner_session: None,
                        default_open: false,
                    });
                } else if state.endpoints.len() > 1 {
                    hits.endpoint_agents.push((
                        brand_rect,
                        state.active_endpoint_id.clone(),
                        progress.pane_id.clone(),
                    ));
                } else {
                    hits.agents.push((brand_rect, progress.pane_id.clone()));
                }
            }
        }
        area = Rect::new(
            area.x,
            area.y + BRAND_HEADER_ROWS,
            area.width,
            area.height - BRAND_HEADER_ROWS,
        );
    }
    let Some(pane) = pane else {
        return area;
    };
    if area.width <= 1 || area.height <= 1 {
        return area;
    }
    let height = if area.height >= 4 { 2 } else { 1 };
    render_sidebar_background(
        buffer,
        Rect::new(area.x, area.y, area.width, height),
        &config.palette,
    );
    let row = Rect::new(area.x, area.y, area.width - 1, 1);
    let label = if config.fore_rsi && ui_language_is_chinese() {
        WORK_PROGRESS_LABEL_ZH
    } else {
        WORK_PROGRESS_LABEL
    };
    let outer_progress_focused = pane.focused && viewed_inner.is_none();
    if outer_progress_focused {
        buffer.set_style(row, Style::default().bg(config.palette.active_row_bg));
        let marker_end = put_segment(
            buffer,
            row.x,
            row.y,
            row.right(),
            " ◉ ",
            Style::default()
                .fg(config.palette.accent)
                .add_modifier(Modifier::BOLD),
        );
        put_text(
            buffer,
            marker_end,
            row.y,
            row.right().saturating_sub(marker_end),
            label,
            Style::default()
                .fg(config.palette.text)
                .add_modifier(Modifier::BOLD),
        );
    } else {
        let shortcut_style = Style::default().fg(config.palette.accent);
        let marker_end = put_segment(buffer, row.x, row.y, row.right(), " ◈ ", shortcut_style);
        put_text(
            buffer,
            marker_end,
            row.y,
            row.right().saturating_sub(marker_end),
            label,
            shortcut_style,
        );
    }
    if workflow_sidebar && config.mouse_capture && !config.fore_rsi {
        let label = format!("+ {TERMINAL_LABEL}");
        let width = display_width(&label).min(row.width);
        hits.sidebar_new_terminal = Rect::new(row.x, row.y + 1, width, 1);
        put_text(
            buffer,
            row.x,
            row.y + 1,
            width,
            &label,
            Style::default().fg(config.palette.overlay1),
        );
    }
    if let Some(rdir) = root_dir {
        hits.fore_rsi_view_switches.push(ForeRsiViewSwitchHit {
            rect: row,
            progress_pane_id: pane.pane_id.clone(),
            root_session_dir: rdir.into_owned(),
            inner_session: None,
            default_open: false,
        });
    } else if state.endpoints.len() > 1 {
        hits.endpoint_agents
            .push((row, state.active_endpoint_id.clone(), pane.pane_id.clone()));
    } else {
        hits.agents.push((row, pane.pane_id.clone()));
    }
    Rect::new(area.x, area.y + height, area.width, area.height - height)
}

fn render_brand_header_cells(
    buffer: &mut Buffer,
    area: Rect,
    palette: &Palette,
    light_theme: bool,
) {
    use ratatui::style::Color;

    let (navy, cobalt, sky, ice, fore_fg, r_fg, s_fg, i_fg) = if light_theme {
        (
            Color::Rgb(14, 30, 62),
            Color::Rgb(34, 84, 210),
            Color::Rgb(12, 164, 232),
            Color::Rgb(148, 218, 252),
            Color::Rgb(12, 24, 48),
            Color::Rgb(28, 100, 236),
            Color::Rgb(18, 132, 232),
            Color::Rgb(8, 154, 216),
        )
    } else {
        (
            Color::Rgb(28, 56, 108),
            Color::Rgb(62, 114, 228),
            Color::Rgb(56, 189, 248),
            Color::Rgb(224, 242, 254),
            Color::Rgb(242, 245, 252),
            Color::Rgb(88, 166, 255),
            Color::Rgb(56, 189, 248),
            Color::Rgb(34, 211, 238),
        )
    };
    let map_px = |ch: u8| -> Option<Color> {
        match ch {
            b'N' => Some(navy),
            b'C' => Some(cobalt),
            b'S' => Some(sky),
            b'I' => Some(ice),
            _ => None,
        }
    };
    let base_bg = palette.sidebar_bg;
    let icon_x = area.x.saturating_add(1);
    for row_idx in 0..3u16 {
        let y = area.y.saturating_add(row_idx);
        if y >= area.bottom() {
            break;
        }
        let top = BRAND_HEX_SUBPIXELS[usize::from(row_idx) * 2].as_bytes();
        let bottom = BRAND_HEX_SUBPIXELS[usize::from(row_idx) * 2 + 1].as_bytes();
        for col_idx in 0..7u16 {
            let x = icon_x.saturating_add(col_idx);
            if x >= area.right() {
                break;
            }
            let tc = map_px(top[usize::from(col_idx)]);
            let bc = map_px(bottom[usize::from(col_idx)]);
            match (tc, bc) {
                (None, None) => {}
                (Some(fg), None) => {
                    buffer[(x, y)]
                        .set_symbol("▀")
                        .set_style(Style::default().fg(fg).bg(base_bg));
                }
                (None, Some(fg)) => {
                    buffer[(x, y)]
                        .set_symbol("▄")
                        .set_style(Style::default().fg(fg).bg(base_bg));
                }
                (Some(fg), Some(bg)) => {
                    buffer[(x, y)]
                        .set_symbol("▀")
                        .set_style(Style::default().fg(fg).bg(bg));
                }
            }
        }
    }
    let wordmark_y = area.y.saturating_add(1);
    if wordmark_y < area.bottom() {
        let mut x = icon_x.saturating_add(8);
        for (segment, fg) in [("Fore", fore_fg), ("R", r_fg), ("S", s_fg), ("I", i_fg)] {
            x = put_segment(
                buffer,
                x,
                wordmark_y,
                area.right(),
                segment,
                Style::default()
                    .fg(fg)
                    .bg(base_bg)
                    .add_modifier(Modifier::BOLD),
            );
        }
    }
}

/// Project each pane into its actual workspace and group once. The entry reference only
/// affects ordering; it never replaces the member's name or creates a second row.
fn navigation_rows<'a>(
    snapshot: &'a ClientShellSnapshot,
    config: &ClientShellConfig,
    collapsed_groups: &HashSet<String>,
    workflow_sidebar: bool,
) -> Vec<NavigationRow<'a>> {
    let agents: HashMap<_, _> = snapshot
        .agents
        .iter()
        .map(|a| (a.pane_id.as_str(), a))
        .collect();
    let ranks: HashMap<_, _> = ordered_agent_pane_ids(snapshot, config.agent_panel_sort)
        .into_iter()
        .enumerate()
        .map(|(rank, id)| (id, rank))
        .collect();
    let entries: HashSet<_> = snapshot
        .workspaces
        .iter()
        .filter_map(|w| token(&w.tokens, ENTRY_TOKEN))
        .collect();
    let workflow_workspace = workflow_workspace_id(snapshot);
    let mut by_workspace = HashMap::<&str, BTreeMap<Option<&str>, ForeRsiGroup>>::new();
    let mut by_inner = HashMap::<&str, BTreeMap<Option<&str>, ForeRsiGroup>>::new();
    let mut extra_inner_names: Vec<&str> = Vec::new();
    for pane in &snapshot.panes {
        let mut member = Member {
            pane,
            agent: agents.get(pane.pane_id.as_str()).copied(),
            tab_label: None,
        };
        if let Some(inner_name) = member.token(INNER_SESSION_TOKEN).filter(|s| !s.is_empty()) {
            if member.token(VIEW_TOKEN) == Some("progress") {
                continue;
            }
            if !extra_inner_names.contains(&inner_name) {
                extra_inner_names.push(inner_name);
            }
            let label = member.token(GROUP_TOKEN);
            let group = by_inner
                .entry(inner_name)
                .or_default()
                .entry(label)
                .or_default();
            if let Some(order) = member
                .token(GROUP_ORDER_TOKEN)
                .and_then(|s| s.parse::<u64>().ok())
            {
                group.order = Some(group.order.map_or(order, |current| current.min(order)));
            }
            group.members.push(member);
            continue;
        }
        let label = member.token(GROUP_TOKEN);
        let entry = entries.contains(pane.terminal_id.as_str());
        let declared_member = label.is_some() && snapshot.agent_view_label.is_none();
        // A workflow workspace uses this tree to switch shells as well as agents.
        let workflow_pane =
            workflow_sidebar && workflow_workspace == Some(pane.workspace_id.as_str());
        let visible =
            entry || declared_member || workflow_pane || ranks.contains_key(&pane.pane_id);
        if !visible || member.token(VIEW_TOKEN) == Some("progress") {
            continue;
        }
        // A tab name identifies an unnamed standalone shell, not an individual split.
        if workflow_pane
            && member.agent.is_none()
            && pane.label.is_none()
            && !snapshot
                .panes
                .iter()
                .any(|other| other.tab_id == pane.tab_id && other.pane_id != pane.pane_id)
        {
            member.tab_label = snapshot
                .tabs
                .iter()
                .find(|tab| tab.tab_id == pane.tab_id)
                .map(|tab| tab.label.as_str());
        }
        let group = by_workspace
            .entry(&pane.workspace_id)
            .or_default()
            .entry(label)
            .or_default();
        group.has_entry |= entry;
        if let Some(order) = member
            .token(GROUP_ORDER_TOKEN)
            .and_then(|s| s.parse::<u64>().ok())
        {
            group.order = Some(group.order.map_or(order, |current| current.min(order)));
        }
        group.members.push(member);
    }

    // In a single-workspace workflow, the progress shortcut already identifies the view.
    // Keep workspace rows for ordinary terminals and whenever there is a choice of workspaces.
    let show_workspace = snapshot.workspaces.len() != 1 || workflow_workspace.is_none();
    let mut rows = Vec::new();
    for entry in workspace_entries(snapshot, collapsed_groups) {
        let Some(workspace) = snapshot.workspaces.get(entry.index) else {
            continue;
        };
        let depth = if show_workspace {
            let depth = u16::from(entry.indented) + 1;
            rows.push(NavigationRow::Workspace { entry, workspace });
            depth
        } else {
            0
        };
        let Some(groups) = by_workspace.remove(workspace.workspace_id.as_str()) else {
            continue;
        };
        let mut groups = groups.into_iter().collect::<Vec<_>>();
        groups.sort_by_key(|(label, g)| (!g.has_entry, g.order.unwrap_or(u64::MAX), *label));
        for (label, mut group) in groups {
            if let Some(label) = label {
                rows.push(NavigationRow::Group {
                    label,
                    depth,
                    inner_rail: false,
                });
            }
            group.members.sort_by_key(|m| {
                let member_key = workflow_member_sort_key(m.token(MEMBER_TOKEN));
                (
                    !entries.contains(m.pane.terminal_id.as_str()),
                    member_key.0,
                    member_key.1,
                    member_key.2,
                    ranks.get(&m.pane.pane_id).copied().unwrap_or(usize::MAX),
                )
            });
            rows.extend(
                group
                    .members
                    .into_iter()
                    .map(|member| NavigationRow::Member {
                        member,
                        depth: depth + u16::from(label.is_some()),
                        inner_rail: false,
                    }),
            );
        }
    }

    if workflow_sidebar {
        let mut catalog = parse_inner_catalog(snapshot);
        let has_complete_catalog = progress_pane(snapshot)
            .and_then(|pane| token(&pane.tokens, INNER_CATALOG_TOKEN))
            .is_some_and(|raw| raw.chars().count() != LEGACY_TRUNCATED_TOKEN_VALUE_LEN);
        if !has_complete_catalog {
            for extra in extra_inner_names {
                if !catalog.iter().any(|entry| entry.name == extra) {
                    catalog.push(InnerCatalogEntry {
                        name: extra,
                        node_badge: "",
                        live: false,
                    });
                }
            }
        }
        if !catalog.is_empty() {
            let viewed_inner = effective_viewed_inner_session(snapshot);
            let progress_focused = progress_pane(snapshot).is_some_and(|p| p.focused);
            rows.push(NavigationRow::Group {
                label: INNER_SESSIONS_GROUP_KEY,
                depth: 0,
                inner_rail: false,
            });
            for entry in catalog {
                let default_open = entry.live || viewed_inner.as_deref() == Some(entry.name);
                let expanded =
                    is_inner_session_expanded(collapsed_groups, entry.name, default_open);
                let progress_on_this =
                    progress_focused && viewed_inner.as_deref() == Some(entry.name);
                let member_focused = snapshot.panes.iter().any(|p| {
                    p.focused && token(&p.tokens, INNER_SESSION_TOKEN) == Some(entry.name)
                });
                rows.push(NavigationRow::InnerSession {
                    name: entry.name,
                    node_badge: entry.node_badge,
                    live: entry.live,
                    expanded,
                    default_open,
                    active: progress_on_this || member_focused,
                });
                if expanded {
                    rows.push(NavigationRow::InnerProgress {
                        session_name: entry.name,
                        default_open,
                        focused: progress_on_this,
                    });
                    if let Some(groups) = by_inner.remove(entry.name) {
                        let mut groups = groups.into_iter().collect::<Vec<_>>();
                        groups.sort_by_key(|(label, g)| {
                            (!g.has_entry, g.order.unwrap_or(u64::MAX), *label)
                        });
                        for (label, mut group) in groups {
                            if let Some(label) = label {
                                rows.push(NavigationRow::Group {
                                    label,
                                    depth: 1,
                                    inner_rail: true,
                                });
                            }
                            group.members.sort_by_key(|m| {
                                let member_key = workflow_member_sort_key(m.token(MEMBER_TOKEN));
                                (
                                    member_key.0,
                                    member_key.1,
                                    member_key.2,
                                    ranks.get(&m.pane.pane_id).copied().unwrap_or(usize::MAX),
                                )
                            });
                            rows.extend(group.members.into_iter().map(|member| {
                                NavigationRow::Member {
                                    member,
                                    depth: 1 + u16::from(label.is_some()),
                                    inner_rail: true,
                                }
                            }));
                        }
                    }
                }
            }
        }
    }
    rows
}

fn endpoint_navigation_rows<'a>(
    endpoints: &'a [ClientShellEndpoint],
    collapsed_endpoints: &HashSet<ClientEndpointId>,
    collapsed_groups: &HashSet<String>,
    remote_collapsed_groups: &HashMap<ClientEndpointId, HashSet<String>>,
    config: &ClientShellConfig,
) -> Vec<EndpointNavigationRow<'a>> {
    let empty_collapsed_groups = HashSet::new();
    let mut rows = Vec::new();
    for endpoint in endpoints {
        rows.push(EndpointNavigationRow::Endpoint { endpoint });
        if collapsed_endpoints.contains(&endpoint.endpoint_id) {
            continue;
        }
        let Some(snapshot) = endpoint.snapshot.as_deref() else {
            continue;
        };
        let endpoint_groups = if endpoint.endpoint_id.is_local() {
            collapsed_groups
        } else {
            remote_collapsed_groups
                .get(&endpoint.endpoint_id)
                .unwrap_or(&empty_collapsed_groups)
        };
        rows.extend(
            navigation_rows(snapshot, config, endpoint_groups, false)
                .into_iter()
                .map(|row| EndpointNavigationRow::Content { endpoint, row }),
        );
    }
    rows
}

/// Expand the owning navigation scopes and return a pane's row in the unified tree.
///
/// Focus actions use this same projection path as rendering so a pane hidden by a
/// collapsed endpoint or worktree group becomes visible before its row is revealed.
pub(crate) fn reveal_endpoint_pane(
    endpoints: &[ClientShellEndpoint],
    collapsed_endpoints: &mut HashSet<ClientEndpointId>,
    collapsed_groups: &mut HashSet<String>,
    remote_collapsed_groups: &mut HashMap<ClientEndpointId, HashSet<String>>,
    config: &ClientShellConfig,
    endpoint_id: &ClientEndpointId,
    pane_id: &str,
) -> Option<usize> {
    collapsed_endpoints.remove(endpoint_id);
    let worktree_key = endpoints
        .iter()
        .find(|endpoint| &endpoint.endpoint_id == endpoint_id)
        .and_then(|endpoint| endpoint.snapshot.as_deref())
        .and_then(|snapshot| {
            let pane = snapshot.panes.iter().find(|pane| pane.pane_id == pane_id)?;
            let workspace = snapshot
                .workspaces
                .iter()
                .find(|workspace| workspace.workspace_id == pane.workspace_id)?;
            workspace
                .worktree
                .as_ref()
                .filter(|worktree| worktree.is_linked_worktree)
                .map(|worktree| worktree.key.clone())
        });
    if let Some(worktree_key) = worktree_key {
        if endpoint_id.is_local() {
            collapsed_groups.remove(&worktree_key);
        } else {
            remote_collapsed_groups
                .entry(endpoint_id.clone())
                .or_default()
                .remove(&worktree_key);
        }
    }
    endpoint_navigation_rows(
        endpoints,
        collapsed_endpoints,
        collapsed_groups,
        remote_collapsed_groups,
        config,
    )
    .iter()
    .position(|row| {
        matches!(
            row,
            EndpointNavigationRow::Content {
                endpoint,
                row: NavigationRow::Member { member, .. },
            } if &endpoint.endpoint_id == endpoint_id && member.pane.pane_id == pane_id
        )
    })
}

struct RowRenderContext<'a> {
    endpoint_id: &'a ClientEndpointId,
    endpoint_active: bool,
    multi_endpoint: bool,
    snapshot: &'a ClientShellSnapshot,
    config: &'a ClientShellConfig,
    collapsed_groups: &'a HashSet<String>,
    navigating: bool,
    selected_workspace: bool,
    dragged_workspace: bool,
}

/// Draw one tree row and register its existing Herdr interaction target.
fn render_row(
    buffer: &mut Buffer,
    rect: Rect,
    row: &NavigationRow<'_>,
    context: &RowRenderContext<'_>,
    hits: &mut ShellHitMap,
    palette: &Palette,
) {
    match row {
        NavigationRow::Workspace { entry, workspace } => {
            let status =
                displayed_workspace_status(context.snapshot, workspace, context.collapsed_groups);
            let workspace_rows =
                workspace_rows(workspace, status, entry.indented, &context.config.spaces);
            render_workspace_rows(
                buffer,
                rect,
                status,
                context.config.status_indicators,
                entry,
                workspace_rows,
                context.endpoint_active && workspace.focused,
                context.selected_workspace,
                context.navigating,
                context.dragged_workspace,
                palette,
            );
            let group_toggle = render_parent_group_toggle(
                buffer,
                rect,
                context.snapshot,
                entry.index,
                context.collapsed_groups,
                palette,
            );
            hits.workspaces.push(WorkspaceHit {
                rect,
                endpoint_id: context.endpoint_id.clone(),
                workspace_id: workspace.workspace_id.clone(),
                indented: entry.indented,
                group_toggle,
            });
        }
        NavigationRow::Group {
            label,
            depth,
            inner_rail,
        } => {
            let is_zh = context.config.fore_rsi && ui_language_is_chinese();
            let display_label = localized_group_label(label, is_zh);
            if *inner_rail {
                put_segment(
                    buffer,
                    rect.x,
                    rect.y,
                    rect.right(),
                    " │",
                    Style::default()
                        .fg(palette.overlay0)
                        .add_modifier(Modifier::DIM),
                );
                let x = rect.x.saturating_add(3);
                put_text(
                    buffer,
                    x,
                    rect.y,
                    rect.width.saturating_sub(x.saturating_sub(rect.x)),
                    &display_label,
                    Style::default().fg(palette.overlay1),
                );
            } else {
                let x = rect.x.saturating_add(depth.saturating_mul(2));
                put_text(
                    buffer,
                    x,
                    rect.y,
                    rect.width.saturating_sub(x.saturating_sub(rect.x)),
                    &display_label,
                    Style::default()
                        .fg(palette.overlay1)
                        .add_modifier(Modifier::BOLD),
                );
            }
        }
        NavigationRow::Member {
            member,
            depth,
            inner_rail,
        } => {
            let is_zh = context.config.fore_rsi && ui_language_is_chinese();
            let Member {
                pane,
                agent,
                tab_label,
            } = *member;
            if *inner_rail {
                put_segment(
                    buffer,
                    rect.x,
                    rect.y,
                    rect.right(),
                    " │",
                    Style::default()
                        .fg(palette.overlay0)
                        .add_modifier(Modifier::DIM),
                );
            }
            let indent = if *inner_rail {
                4
            } else if *depth <= 1 {
                depth.saturating_mul(2)
            } else {
                3 + depth.saturating_sub(2).saturating_mul(2)
            };
            let x = rect.x.saturating_add(indent);
            let content = Rect::new(
                x,
                rect.y,
                rect.width.saturating_sub(x.saturating_sub(rect.x)),
                rect.height,
            );
            let default_terminal_label = if is_zh {
                TERMINAL_LABEL_ZH
            } else {
                TERMINAL_LABEL
            };
            let label = member
                .token(MEMBER_TOKEN)
                .or_else(|| {
                    agent.and_then(|agent| {
                        agent
                            .display_agent
                            .as_deref()
                            .or(agent.name.as_deref())
                            .or(agent.agent.as_deref())
                            .or(agent.title.as_deref())
                    })
                })
                .or(pane.label.as_deref())
                .or(tab_label)
                .unwrap_or(default_terminal_label);
            let raw_agent_state = member.token(AGENT_STATE_METADATA_KEY);
            let session_wf_status = if member.token(INNER_SESSION_TOKEN).is_none() {
                workflow_status_token(context.snapshot)
            } else {
                None
            };
            let is_global_entry = member.token(GROUP_TOKEN) == Some("global");
            let has_budget_entry = budget_button_target(context.snapshot).is_some();
            let agent_state = match (raw_agent_state, session_wf_status) {
                (Some("auth_required"), _) if has_budget_entry => Some("sleeping"),
                (
                    Some("running" | "queued" | "ready" | "sleeping" | "pausing" | "paused"),
                    Some("completed" | "stopped_condition"),
                ) if !is_global_entry => Some("retired"),
                (
                    Some("running" | "queued" | "ready" | "sleeping" | "pausing"),
                    Some(
                        "paused" | "stopped" | "stopped_budget" | "stopped_deadline"
                        | "interrupted" | "failed",
                    ),
                ) if !is_global_entry => Some("paused"),
                (
                    Some("running" | "queued" | "ready" | "pausing"),
                    Some(
                        "paused" | "stopped" | "stopped_budget" | "stopped_deadline"
                        | "interrupted" | "failed" | "completed" | "stopped_condition",
                    ),
                ) if is_global_entry => {
                    if agent.is_none() || pane.terminal_id.is_empty() {
                        if matches!(session_wf_status, Some("completed" | "stopped_condition")) {
                            Some("retired")
                        } else {
                            Some("paused")
                        }
                    } else {
                        Some("ready")
                    }
                }
                (state, _) => state,
            };
            let state_color = match agent_state {
                Some("ready") => palette.blue,
                Some("running") => palette.green,
                Some("auth_required" | "queued" | "pausing") => palette.yellow,
                Some("sleeping" | "paused") => palette.overlay1,
                Some("retired") => palette.overlay0,
                Some("failed") => palette.red,
                _ => palette.subtext0,
            };
            let status = if agent_state == Some("auth_required") {
                crate::api::schema::AgentStatus::Blocked
            } else if matches!(agent_state, Some("paused" | "retired" | "sleeping")) {
                crate::api::schema::AgentStatus::Unknown
            } else {
                agent
                    .map(|agent| agent.agent_status)
                    .unwrap_or(crate::api::schema::AgentStatus::Unknown)
            };
            let status_icon = status_icon(status, context.config.status_indicators);
            let status_icon_width = display_width(status_icon);
            let avail_text_w = content
                .width
                .saturating_sub(status_icon_width.saturating_add(1));
            let label_with_state = agent_state.map(|state| {
                let full_state = localized_agent_state(state, is_zh);
                let double_spaced = format!("{label}  {full_state}");
                if display_width(&double_spaced) <= avail_text_w {
                    return double_spaced;
                }
                let single_spaced = format!("{label} {full_state}");
                if display_width(&single_spaced) <= avail_text_w {
                    return single_spaced;
                }
                format!("{label} {}", compact_agent_state(state, is_zh))
            });
            if context.endpoint_active && pane.focused {
                let hl_rect = if *inner_rail && rect.width > 2 {
                    Rect::new(rect.x + 2, rect.y, rect.width - 2, rect.height)
                } else {
                    rect
                };
                buffer.set_style(hl_rect, Style::default().bg(palette.active_row_bg));
            }
            put_text(
                buffer,
                content.x,
                content.y,
                status_icon_width,
                status_icon,
                Style::default().fg(status_color(status, palette)),
            );
            put_text(
                buffer,
                content.x.saturating_add(status_icon_width + 1),
                content.y,
                avail_text_w,
                label_with_state.as_deref().unwrap_or(label),
                Style::default().fg(state_color),
            );
            if context.multi_endpoint {
                hits.endpoint_agents.push((
                    rect,
                    context.endpoint_id.clone(),
                    pane.pane_id.clone(),
                ));
            } else {
                hits.agents.push((rect, pane.pane_id.clone()));
            }
        }
        NavigationRow::InnerSession {
            name,
            node_badge,
            live,
            expanded,
            default_open,
            active,
        } => {
            if *active && !*expanded {
                buffer.set_style(rect, Style::default().bg(palette.active_row_bg));
            }
            let chevron = if *expanded { " ▾ " } else { " ▸ " };
            let chevron_end = put_segment(
                buffer,
                rect.x,
                rect.y,
                rect.right(),
                chevron,
                Style::default().fg(palette.overlay1),
            );
            let dot_end = put_segment(
                buffer,
                chevron_end,
                rect.y,
                rect.right(),
                if *live { "● " } else { "○ " },
                Style::default().fg(if *live {
                    palette.green
                } else {
                    palette.overlay0
                }),
            );
            let badge_w = if node_badge.is_empty() {
                0
            } else {
                display_width(node_badge).saturating_add(1)
            };
            let name_pad = if badge_w > 0 {
                badge_w.saturating_add(1)
            } else {
                0
            };
            let right_limit = rect.right().saturating_sub(name_pad);
            if right_limit > dot_end {
                let name_style = if *active || *live {
                    Style::default()
                        .fg(palette.text)
                        .add_modifier(Modifier::BOLD)
                } else {
                    Style::default().fg(palette.subtext0)
                };
                put_text(
                    buffer,
                    dot_end,
                    rect.y,
                    right_limit.saturating_sub(dot_end),
                    name,
                    name_style,
                );
            }
            if !node_badge.is_empty() && rect.width > badge_w.saturating_add(6) {
                let bx = rect.right().saturating_sub(badge_w);
                put_text(
                    buffer,
                    bx,
                    rect.y,
                    display_width(node_badge),
                    node_badge,
                    Style::default().fg(if *active || *live {
                        palette.accent
                    } else {
                        palette.overlay1
                    }),
                );
            }
            let chevron_w = chevron_end.saturating_sub(rect.x);
            if chevron_w > 0 {
                hits.fore_rsi_inner_toggles.push(ForeRsiInnerToggleHit {
                    rect: Rect::new(rect.x, rect.y, chevron_w, rect.height),
                    inner_session: (*name).to_owned(),
                    default_open: *default_open,
                });
            }
            if let (Some(progress), Some(rdir)) = (
                progress_pane(context.snapshot),
                root_session_dir_for(context.snapshot),
            ) {
                let body_x = chevron_end.min(rect.right());
                if rect.right() > body_x {
                    hits.fore_rsi_view_switches.push(ForeRsiViewSwitchHit {
                        rect: Rect::new(body_x, rect.y, rect.right() - body_x, rect.height),
                        progress_pane_id: progress.pane_id.clone(),
                        root_session_dir: rdir.into_owned(),
                        inner_session: Some((*name).to_owned()),
                        default_open: *default_open,
                    });
                }
            }
        }
        NavigationRow::InnerProgress {
            session_name,
            default_open,
            focused,
        } => {
            let is_zh = context.config.fore_rsi && ui_language_is_chinese();
            let label = if is_zh {
                WORK_PROGRESS_LABEL_ZH
            } else {
                WORK_PROGRESS_LABEL
            };
            put_segment(
                buffer,
                rect.x,
                rect.y,
                rect.right(),
                " │",
                Style::default()
                    .fg(palette.overlay0)
                    .add_modifier(Modifier::DIM),
            );
            if *focused && rect.width > 2 {
                buffer.set_style(
                    Rect::new(rect.x + 2, rect.y, rect.width - 2, rect.height),
                    Style::default().bg(palette.active_row_bg),
                );
            }
            let x = rect.x.saturating_add(2);
            let marker = if *focused { " ◉ " } else { " ◈ " };
            let marker_style = if *focused {
                Style::default()
                    .fg(palette.accent)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(palette.accent)
            };
            let marker_end = put_segment(buffer, x, rect.y, rect.right(), marker, marker_style);
            let text_style = if *focused {
                Style::default()
                    .fg(palette.text)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(palette.accent)
            };
            if rect.right() > marker_end {
                put_text(
                    buffer,
                    marker_end,
                    rect.y,
                    rect.right().saturating_sub(marker_end),
                    label,
                    text_style,
                );
            }
            if let (Some(progress), Some(rdir)) = (
                progress_pane(context.snapshot),
                root_session_dir_for(context.snapshot),
            ) {
                hits.fore_rsi_view_switches.push(ForeRsiViewSwitchHit {
                    rect,
                    progress_pane_id: progress.pane_id.clone(),
                    root_session_dir: rdir.into_owned(),
                    inner_session: Some((*session_name).to_owned()),
                    default_open: *default_open,
                });
            }
        }
    }
}

/// Render the unified tree and keep Herdr's existing pane and workspace hit paths.
pub(crate) fn render_sidebar(
    buffer: &mut Buffer,
    area: Rect,
    snapshot: &ClientShellSnapshot,
    config: &ClientShellConfig,
    state: &mut ShellRenderState<'_>,
    hits: &mut ShellHitMap,
    workflow_sidebar: bool,
) {
    render_sidebar_background(buffer, area, &config.palette);
    if area.height == 0 || area.width <= 1 {
        return;
    }
    let palette = &config.palette;
    let controls = if config.fore_rsi && config.mouse_capture && area.height >= 3 {
        session_controls(snapshot)
    } else {
        None
    };
    let budget_target = if config.fore_rsi && config.mouse_capture && area.height >= 5 {
        budget_button_target(snapshot)
    } else {
        None
    };
    let workflow_status = if config.fore_rsi && area.height >= 4 {
        workflow_status_token(snapshot)
    } else {
        None
    };
    let bottom_chrome_rows = 1
        + u16::from(controls.is_some())
        + u16::from(budget_target.is_some())
        + u16::from(workflow_status.is_some());
    hits.sidebar_divider = Rect::new(area.right() - 1, area.y, 1, area.height);
    hits.sidebar_section_divider = Rect::default();
    hits.sidebar_resume = Rect::default();
    hits.sidebar_pause = Rect::default();
    hits.sidebar_finish = Rect::default();
    hits.sidebar_budget = Rect::default();
    let body = Rect::new(
        area.x,
        area.y,
        area.width - 1,
        area.height.saturating_sub(bottom_chrome_rows),
    );
    hits.workspace_body = body;
    hits.agent_body = Rect::default();
    hits.workspace_scrollbar = Rect::default();
    hits.agent_scrollbar = Rect::default();
    hits.workspace_scroll_metrics = None;
    hits.agent_scroll_metrics = None;
    hits.workspace_max_scroll = 0;

    let rows = navigation_rows(snapshot, config, state.collapsed_groups, workflow_sidebar);
    let heights = rows
        .iter()
        .map(|row| match row {
            NavigationRow::Workspace { entry, workspace } => workspace_rows(
                workspace,
                displayed_workspace_status(snapshot, workspace, state.collapsed_groups),
                entry.indented,
                &config.spaces,
            )
            .len()
            .max(1),
            NavigationRow::Group { .. }
            | NavigationRow::Member { .. }
            | NavigationRow::InnerSession { .. }
            | NavigationRow::InnerProgress { .. } => 1,
        })
        .map(|height| height.min(u16::MAX as usize) as u16)
        .collect::<Vec<_>>();
    let gaps = rows
        .iter()
        .enumerate()
        .map(|(index, cur)| {
            let cur_in_inner = matches!(
                cur,
                NavigationRow::InnerProgress { .. }
                    | NavigationRow::Group {
                        inner_rail: true,
                        ..
                    }
                    | NavigationRow::Member {
                        inner_rail: true,
                        ..
                    }
            );
            u16::from(match rows.get(index + 1) {
                Some(
                    NavigationRow::Workspace { .. }
                    | NavigationRow::Group {
                        depth: 0,
                        inner_rail: false,
                        ..
                    },
                ) => true,
                Some(NavigationRow::InnerSession { .. }) if cur_in_inner => true,
                _ => false,
            })
        })
        .collect::<Vec<_>>();
    let can_reveal = body.height > 1;
    let reveal_focused = can_reveal && std::mem::take(state.reveal_focused_workspace);
    let reveal_navigation = can_reveal && std::mem::take(state.reveal_navigation_workspace);
    if reveal_focused || reveal_navigation {
        let target = rows.iter().position(|row| match row {
            NavigationRow::Workspace { workspace, .. } => {
                if reveal_navigation {
                    state.selected_workspace_id.is_some_and(|target| {
                        target.matches(state.active_endpoint_id, &workspace.workspace_id)
                    })
                } else {
                    workspace.focused && !workflow_sidebar
                }
            }
            NavigationRow::Member { member, .. } => reveal_focused && member.pane.focused,
            NavigationRow::InnerProgress { focused, .. } => reveal_focused && *focused,
            NavigationRow::InnerSession { active, .. } => reveal_focused && *active,
            NavigationRow::Group { .. } => false,
        });
        if let Some(target) = target {
            *state.workspace_scroll = super::scroll::list_scroll_start_to_reveal(
                &heights,
                &gaps,
                body.height,
                *state.workspace_scroll,
                target,
            );
        }
    }
    let metrics =
        super::scroll::list_scroll_metrics(&heights, &gaps, body.height, *state.workspace_scroll);
    *state.workspace_scroll = metrics
        .max_offset_from_bottom
        .saturating_sub(metrics.offset_from_bottom);
    *state.agent_scroll = 0;
    hits.workspace_scroll_metrics = Some(metrics);
    hits.workspace_max_scroll = metrics.max_offset_from_bottom;
    let show_scrollbar = metrics.max_offset_from_bottom > 0 && body.width > 1;
    let content_width = body.width.saturating_sub(u16::from(show_scrollbar));
    let mut y = body.y;
    for (index, row) in rows.iter().enumerate().skip(*state.workspace_scroll) {
        let height = heights[index].min(body.height);
        if y >= body.bottom() || y.saturating_add(height) > body.bottom() {
            break;
        }
        let (selected_workspace, dragged_workspace) = match row {
            NavigationRow::Workspace { workspace, .. } => (
                state.selected_workspace_id.is_some_and(|target| {
                    target.matches(state.active_endpoint_id, &workspace.workspace_id)
                }),
                state.dragged_workspace_id == Some(workspace.workspace_id.as_str()),
            ),
            NavigationRow::Group { .. }
            | NavigationRow::Member { .. }
            | NavigationRow::InnerSession { .. }
            | NavigationRow::InnerProgress { .. } => (false, false),
        };
        let context = RowRenderContext {
            endpoint_id: &ClientEndpointId::Local,
            endpoint_active: true,
            multi_endpoint: false,
            snapshot,
            config,
            collapsed_groups: state.collapsed_groups,
            navigating: state.selected_workspace_id.is_some(),
            selected_workspace,
            dragged_workspace,
        };
        render_row(
            buffer,
            Rect::new(body.x, y, content_width, height),
            row,
            &context,
            hits,
            palette,
        );
        y = y.saturating_add(height).saturating_add(gaps[index]);
    }
    if show_scrollbar {
        hits.workspace_scrollbar = Rect::new(body.right() - 1, body.y, 1, body.height);
        super::scroll::render_list_scrollbar(buffer, hits.workspace_scrollbar, metrics, palette);
    }
    if let Some(row) = state
        .workspace_drop_indicator_row
        .filter(|row| *row >= body.y && *row < body.bottom())
    {
        put_text(
            buffer,
            body.x,
            row,
            content_width,
            &"─".repeat(content_width as usize),
            Style::default().fg(palette.accent),
        );
    }
    let footer_y = area.bottom() - 1;
    let mut next_chrome_y = footer_y;
    if let Some(ctrl) = controls {
        next_chrome_y = next_chrome_y.saturating_sub(1);
        render_fore_rsi_control_bar(
            buffer,
            Rect::new(area.x, next_chrome_y, body.width, 1),
            ctrl,
            config,
            hits,
        );
    }
    let auth_needed = matches!(workflow_status, Some("paused_auth"))
        || snapshot
            .panes
            .iter()
            .any(|p| token(&p.tokens, AGENT_STATE_METADATA_KEY) == Some("auth_required"));
    if budget_target.is_some() {
        next_chrome_y = next_chrome_y.saturating_sub(1);
        render_fore_rsi_budget_bar(
            buffer,
            Rect::new(area.x, next_chrome_y, body.width, 1),
            workflow_status,
            auth_needed,
            config,
            hits,
        );
    }
    if let Some(status) = workflow_status {
        next_chrome_y = next_chrome_y.saturating_sub(1);
        render_fore_rsi_workflow_status(
            buffer,
            Rect::new(area.x, next_chrome_y, body.width, 1),
            status,
            config,
        );
    }
    render_footer(
        buffer,
        Rect::new(area.x, footer_y, body.width.saturating_sub(1), 1),
        config,
        super::super::global_menu::global_menu_attention(snapshot),
        hits,
    );
    hits.sidebar_toggle = Rect::new(
        area.right().saturating_sub(2),
        footer_y,
        u16::from(area.width > 1),
        u16::from(area.height > 0),
    );
    put_text(
        buffer,
        hits.sidebar_toggle.x,
        hits.sidebar_toggle.y,
        hits.sidebar_toggle.width,
        "«",
        Style::default().fg(palette.overlay0),
    );
}

/// Render all endpoint roots, workspaces, workflow groups, and Agent panes in one tree.
pub(crate) fn render_endpoint_sidebar(
    buffer: &mut Buffer,
    area: Rect,
    config: &ClientShellConfig,
    state: &mut ShellRenderState<'_>,
    hits: &mut ShellHitMap,
) {
    render_sidebar_background(buffer, area, &config.palette);
    if area.height == 0 || area.width <= 1 {
        return;
    }
    let palette = &config.palette;
    let empty_collapsed_groups = HashSet::new();
    let rows = endpoint_navigation_rows(
        state.endpoints,
        state.collapsed_endpoints,
        state.collapsed_groups,
        state.remote_collapsed_groups,
        config,
    );
    let active_snapshot = state
        .endpoints
        .iter()
        .find(|endpoint| &endpoint.endpoint_id == state.active_endpoint_id)
        .and_then(|endpoint| endpoint.snapshot.as_deref());
    let controls = if config.fore_rsi && config.mouse_capture && area.height >= 3 {
        active_snapshot.and_then(session_controls)
    } else {
        None
    };
    let budget_target = if config.fore_rsi && config.mouse_capture && area.height >= 5 {
        active_snapshot.and_then(budget_button_target)
    } else {
        None
    };
    let workflow_status = if config.fore_rsi && area.height >= 4 {
        active_snapshot.and_then(workflow_status_token)
    } else {
        None
    };
    let bottom_chrome_rows = 1
        + u16::from(controls.is_some())
        + u16::from(budget_target.is_some())
        + u16::from(workflow_status.is_some());
    hits.sidebar_divider = Rect::new(area.right() - 1, area.y, 1, area.height);
    hits.sidebar_section_divider = Rect::default();
    hits.sidebar_resume = Rect::default();
    hits.sidebar_pause = Rect::default();
    hits.sidebar_finish = Rect::default();
    hits.sidebar_budget = Rect::default();
    hits.workspace_body = Rect::new(
        area.x,
        area.y,
        area.width - 1,
        area.height.saturating_sub(bottom_chrome_rows),
    );
    hits.agent_body = Rect::default();
    hits.workspace_scrollbar = Rect::default();
    hits.agent_scrollbar = Rect::default();
    hits.workspace_scroll_metrics = None;
    hits.agent_scroll_metrics = None;
    hits.workspace_max_scroll = 0;

    let heights = rows
        .iter()
        .map(|row| match row {
            EndpointNavigationRow::Endpoint { .. } => 1,
            EndpointNavigationRow::Content { endpoint, row } => match row {
                NavigationRow::Workspace { entry, workspace } => {
                    let collapsed_groups =
                        super::super::endpoint_sidebar::collapsed_groups_for_endpoint(
                            state,
                            &endpoint.endpoint_id,
                        )
                        .unwrap_or(&empty_collapsed_groups);
                    workspace_rows(
                        workspace,
                        displayed_workspace_status(
                            snapshot_for(endpoint),
                            workspace,
                            collapsed_groups,
                        ),
                        entry.indented,
                        &config.spaces,
                    )
                    .len()
                    .max(1)
                    .min(u16::MAX as usize) as u16
                }
                NavigationRow::Group { .. }
                | NavigationRow::Member { .. }
                | NavigationRow::InnerSession { .. }
                | NavigationRow::InnerProgress { .. } => 1,
            },
        })
        .collect::<Vec<_>>();
    let gaps = rows
        .iter()
        .enumerate()
        .map(|(index, row)| match (row, rows.get(index + 1)) {
            (
                EndpointNavigationRow::Content {
                    endpoint,
                    row: NavigationRow::Workspace { .. },
                },
                Some(EndpointNavigationRow::Content {
                    endpoint: next_endpoint,
                    row: NavigationRow::Workspace { entry, .. },
                }),
            ) if endpoint.endpoint_id == next_endpoint.endpoint_id => {
                u16::from(!entry.indented) * config.spaces.row_gap
            }
            _ => 0,
        })
        .collect::<Vec<_>>();
    let body = hits.workspace_body;
    let can_reveal = body.height > 1;
    let reveal_focused = can_reveal && std::mem::take(state.reveal_focused_workspace);
    let reveal_navigation = can_reveal && std::mem::take(state.reveal_navigation_workspace);
    if reveal_focused || reveal_navigation {
        let target = rows.iter().position(|row| match row {
            EndpointNavigationRow::Endpoint { .. } => false,
            EndpointNavigationRow::Content { endpoint, row } => match row {
                NavigationRow::Workspace { workspace, .. } => {
                    if reveal_navigation {
                        state.selected_workspace_id.is_some_and(|target| {
                            target.matches(&endpoint.endpoint_id, &workspace.workspace_id)
                        })
                    } else {
                        endpoint.endpoint_id == *state.active_endpoint_id && workspace.focused
                    }
                }
                NavigationRow::Group { .. }
                | NavigationRow::Member { .. }
                | NavigationRow::InnerSession { .. }
                | NavigationRow::InnerProgress { .. } => false,
            },
        });
        if let Some(target) = target {
            *state.workspace_scroll = super::scroll::list_scroll_start_to_reveal(
                &heights,
                &gaps,
                body.height,
                *state.workspace_scroll,
                target,
            );
        }
    }
    let metrics =
        super::scroll::list_scroll_metrics(&heights, &gaps, body.height, *state.workspace_scroll);
    *state.workspace_scroll = metrics
        .max_offset_from_bottom
        .saturating_sub(metrics.offset_from_bottom);
    *state.agent_scroll = 0;
    hits.workspace_scroll_metrics = Some(metrics);
    hits.workspace_max_scroll = metrics.max_offset_from_bottom;
    let show_scrollbar = metrics.max_offset_from_bottom > 0 && body.width > 1;
    let content_width = body.width.saturating_sub(u16::from(show_scrollbar));
    let mut y = body.y;
    for (index, row) in rows.iter().enumerate().skip(*state.workspace_scroll) {
        let height = heights[index].min(body.height);
        if y >= body.bottom() || y.saturating_add(height) > body.bottom() {
            break;
        }
        match row {
            EndpointNavigationRow::Endpoint { endpoint } => {
                let rect = Rect::new(body.x, y, content_width, height);
                let collapsed = state.collapsed_endpoints.contains(&endpoint.endpoint_id);
                let status_badge = super::super::endpoint_sidebar::render_endpoint_row(
                    buffer,
                    rect,
                    if collapsed { "▸" } else { "▾" },
                    endpoint,
                    &endpoint.endpoint_id == state.active_endpoint_id && collapsed,
                    state.machine_diagnostics,
                    palette,
                );
                hits.machines.push(MachineHit {
                    rect,
                    status_badge,
                    collapse_toggle: Rect::new(
                        rect.x.saturating_add(1),
                        rect.y,
                        u16::from(rect.width > 1),
                        1,
                    ),
                    endpoint_id: endpoint.endpoint_id.clone(),
                });
            }
            EndpointNavigationRow::Content { endpoint, row } => {
                let Some(snapshot) = endpoint.snapshot.as_deref() else {
                    continue;
                };
                let collapsed_groups =
                    super::super::endpoint_sidebar::collapsed_groups_for_endpoint(
                        state,
                        &endpoint.endpoint_id,
                    )
                    .unwrap_or(&empty_collapsed_groups);
                let selected = match row {
                    NavigationRow::Workspace { workspace, .. } => {
                        state.selected_workspace_id.is_some_and(|target| {
                            target.matches(&endpoint.endpoint_id, &workspace.workspace_id)
                        })
                    }
                    NavigationRow::Group { .. }
                    | NavigationRow::Member { .. }
                    | NavigationRow::InnerSession { .. }
                    | NavigationRow::InnerProgress { .. } => false,
                };
                let context = RowRenderContext {
                    endpoint_id: &endpoint.endpoint_id,
                    endpoint_active: &endpoint.endpoint_id == state.active_endpoint_id,
                    multi_endpoint: true,
                    snapshot,
                    config,
                    collapsed_groups,
                    navigating: state.selected_workspace_id.is_some(),
                    selected_workspace: selected,
                    dragged_workspace: false,
                };
                render_row(
                    buffer,
                    Rect::new(body.x, y, content_width, height),
                    row,
                    &context,
                    hits,
                    palette,
                );
                if endpoint.status != ClientEndpointStatus::Online {
                    buffer.set_style(
                        Rect::new(body.x, y, content_width, height),
                        Style::default()
                            .fg(palette.overlay0)
                            .add_modifier(Modifier::DIM),
                    );
                }
            }
        }
        y = y.saturating_add(height).saturating_add(gaps[index]);
    }
    if show_scrollbar {
        hits.workspace_scrollbar = Rect::new(body.right() - 1, body.y, 1, body.height);
        super::scroll::render_list_scrollbar(buffer, hits.workspace_scrollbar, metrics, palette);
    }
    let footer_y = area.bottom() - 1;
    let mut next_chrome_y = footer_y;
    if let Some(ctrl) = controls {
        next_chrome_y = next_chrome_y.saturating_sub(1);
        render_fore_rsi_control_bar(
            buffer,
            Rect::new(area.x, next_chrome_y, body.width, 1),
            ctrl,
            config,
            hits,
        );
    }
    let auth_needed = matches!(workflow_status, Some("paused_auth"))
        || active_snapshot.is_some_and(|snap| {
            snap.panes
                .iter()
                .any(|p| token(&p.tokens, AGENT_STATE_METADATA_KEY) == Some("auth_required"))
        });
    if budget_target.is_some() {
        next_chrome_y = next_chrome_y.saturating_sub(1);
        render_fore_rsi_budget_bar(
            buffer,
            Rect::new(area.x, next_chrome_y, body.width, 1),
            workflow_status,
            auth_needed,
            config,
            hits,
        );
    }
    if let Some(status) = workflow_status {
        next_chrome_y = next_chrome_y.saturating_sub(1);
        render_fore_rsi_workflow_status(
            buffer,
            Rect::new(area.x, next_chrome_y, body.width, 1),
            status,
            config,
        );
    }
    render_footer(
        buffer,
        Rect::new(area.x, footer_y, body.width.saturating_sub(1), 1),
        config,
        active_snapshot.is_some_and(super::super::global_menu::global_menu_attention),
        hits,
    );
    hits.sidebar_toggle = Rect::new(
        area.right().saturating_sub(2),
        footer_y,
        u16::from(area.width > 1),
        u16::from(area.height > 0),
    );
    put_text(
        buffer,
        hits.sidebar_toggle.x,
        hits.sidebar_toggle.y,
        hits.sidebar_toggle.width,
        "«",
        Style::default().fg(palette.overlay0),
    );
}

fn snapshot_for(endpoint: &ClientShellEndpoint) -> &ClientShellSnapshot {
    endpoint
        .snapshot
        .as_deref()
        .expect("endpoint navigation content requires a snapshot")
}

fn render_footer(
    buffer: &mut Buffer,
    area: Rect,
    config: &ClientShellConfig,
    attention: bool,
    hits: &mut ShellHitMap,
) {
    if area.width == 0 || !config.mouse_capture {
        return;
    }
    if config.fore_rsi {
        render_fore_rsi_footer(buffer, area, config, attention, hits);
        return;
    }
    hits.new_workspace = Rect::new(area.x, area.y, 5.min(area.width), 1);
    put_text(
        buffer,
        area.x + 1,
        area.y,
        area.width.saturating_sub(1),
        NEW_WORKSPACE_LABEL,
        Style::default().fg(config.palette.overlay0),
    );
    let menu_width = display_width(MENU_LABEL)
        .saturating_add(if attention { 4 } else { 2 })
        .min(area.width);
    hits.global_launcher = Rect::new(
        area.right().saturating_sub(menu_width),
        area.y,
        menu_width,
        1,
    );
    if attention {
        put_text(
            buffer,
            hits.global_launcher.x + 1,
            area.y,
            2.min(menu_width.saturating_sub(1)),
            "● ",
            Style::default()
                .fg(config.palette.accent)
                .add_modifier(Modifier::BOLD),
        );
        put_text(
            buffer,
            hits.global_launcher.x + 3,
            area.y,
            menu_width.saturating_sub(3),
            MENU_LABEL,
            Style::default().fg(config.palette.overlay0),
        );
    } else {
        put_text(
            buffer,
            hits.global_launcher.x + 1,
            area.y,
            menu_width.saturating_sub(1),
            MENU_LABEL,
            Style::default().fg(config.palette.overlay0),
        );
    }
}

/// Lay out `EN/中文`, `detach` (`后台运行`), and `menu` (`菜单`) on the bottom sidebar row.
fn render_fore_rsi_footer(
    buffer: &mut Buffer,
    area: Rect,
    config: &ClientShellConfig,
    attention: bool,
    hits: &mut ShellHitMap,
) {
    let is_zh = ui_language_is_chinese();
    let detach_label = if is_zh {
        if area.width >= 24 {
            DETACH_LABEL_ZH
        } else {
            DETACH_COMPACT_LABEL_ZH
        }
    } else {
        DETACH_LABEL
    };
    let menu_label = if is_zh { MENU_LABEL_ZH } else { MENU_LABEL };
    let detach_w = display_width(detach_label);
    let menu_w = display_width(menu_label).saturating_add(if attention { 2 } else { 0 });
    let zh_part = if area.width >= detach_w.saturating_add(menu_w).saturating_add(9) {
        Some("中文")
    } else if area.width >= detach_w.saturating_add(menu_w).saturating_add(7) {
        Some("中")
    } else {
        None
    };
    let lang_w = match zh_part {
        Some(zh) => 3_u16.saturating_add(display_width(zh)),
        None => 2,
    };
    let total_text = lang_w.saturating_add(detach_w).saturating_add(menu_w);
    let left_pad = u16::from(area.width >= total_text.saturating_add(3));
    let right_pad = u16::from(area.width >= total_text.saturating_add(4));
    let button_style = Style::default().fg(config.palette.subtext0);
    let active_lang_style = Style::default()
        .fg(config.palette.text)
        .add_modifier(Modifier::BOLD);
    let separator_style = Style::default().fg(config.palette.overlay0);

    let menu_slot_w = menu_w.saturating_add(right_pad).min(area.width);
    let menu_x = area.right().saturating_sub(menu_slot_w);
    hits.global_launcher = Rect::new(menu_x, area.y, menu_slot_w, 1);
    if attention {
        let dot_end = put_segment(
            buffer,
            menu_x,
            area.y,
            hits.global_launcher.right(),
            "● ",
            Style::default()
                .fg(config.palette.accent)
                .add_modifier(Modifier::BOLD),
        );
        put_text(
            buffer,
            dot_end,
            area.y,
            hits.global_launcher.right().saturating_sub(dot_end),
            menu_label,
            button_style,
        );
    } else {
        put_text(
            buffer,
            menu_x,
            area.y,
            hits.global_launcher.width,
            menu_label,
            button_style,
        );
    }

    let left_span = menu_x.saturating_sub(area.x);
    if left_span > lang_w {
        let lang_x = area
            .x
            .saturating_add(left_pad)
            .min(menu_x.saturating_sub(lang_w + 1));
        hits.language_toggle = Rect::new(
            area.x,
            area.y,
            lang_x.saturating_sub(area.x).saturating_add(lang_w),
            1,
        );
        let lang_right = lang_x.saturating_add(lang_w);
        if let Some(zh) = zh_part {
            let en_end = put_segment(
                buffer,
                lang_x,
                area.y,
                lang_right,
                "EN",
                if is_zh {
                    button_style
                } else {
                    active_lang_style
                },
            );
            let slash_end = put_segment(buffer, en_end, area.y, lang_right, "/", separator_style);
            put_text(
                buffer,
                slash_end,
                area.y,
                lang_right.saturating_sub(slash_end),
                zh,
                if is_zh {
                    active_lang_style
                } else {
                    button_style
                },
            );
        } else {
            let compact_lang = if is_zh { "EN" } else { "中" };
            put_text(buffer, lang_x, area.y, lang_w, compact_lang, button_style);
        }

        let lang_end = hits.language_toggle.right();
        let mid_span = menu_x.saturating_sub(lang_end);
        if mid_span >= detach_w.saturating_add(2) {
            let detach_x = lang_end.saturating_add((mid_span - detach_w) / 2);
            hits.sidebar_detach = Rect::new(detach_x, area.y, detach_w, 1);
            put_text(
                buffer,
                detach_x,
                area.y,
                detach_w,
                detach_label,
                button_style,
            );
        }
    }
}

/// Render the pinned workflow lifecycle row (`● Status: Running` / `● 当前状态：运行中`, etc.)
/// directly above the left-sidebar control bar.
fn render_fore_rsi_workflow_status(
    buffer: &mut Buffer,
    area: Rect,
    status: &str,
    config: &ClientShellConfig,
) {
    if area.width == 0 || area.height == 0 {
        return;
    }
    let is_zh = ui_language_is_chinese();
    let (glyph, label, color) = match status {
        "running" => (
            "●",
            if is_zh { "运行中" } else { "Running" },
            config.palette.green,
        ),
        "paused" => (
            "||",
            if is_zh { "已暂停" } else { "Paused" },
            config.palette.yellow,
        ),
        "paused_quota" => (
            "!",
            if is_zh { "额度用尽" } else { "Quota out" },
            config.palette.yellow,
        ),
        "paused_auth" => (
            "!",
            if is_zh { "需要登录" } else { "Sign in" },
            config.palette.yellow,
        ),
        "paused_fault" => (
            "!",
            if is_zh { "异常暂停" } else { "Fault pause" },
            config.palette.yellow,
        ),
        "stopped_deadline" => (
            "■",
            if is_zh { "时限已到" } else { "Time up" },
            config.palette.yellow,
        ),
        "stopped_budget" => (
            "■",
            if is_zh { "预算用尽" } else { "Budget up" },
            config.palette.yellow,
        ),
        "stopped_condition" => (
            "■",
            if is_zh { "达标停止" } else { "Goal met" },
            config.palette.green,
        ),
        "stopped" => (
            "■",
            if is_zh { "已停止" } else { "Stopped" },
            config.palette.red,
        ),
        "completed" => (
            "✓",
            if is_zh { "已完成" } else { "Completed" },
            config.palette.green,
        ),
        "failed" => (
            "✕",
            if is_zh { "运行失败" } else { "Failed" },
            config.palette.red,
        ),
        "interrupted" => (
            "!",
            if is_zh { "已中断" } else { "Interrupted" },
            config.palette.yellow,
        ),
        _ => ("·", status, config.palette.subtext0),
    };
    let prefix = if is_zh { "当前状态：" } else { "Status: " };
    let full_width = display_width(glyph)
        .saturating_add(1)
        .saturating_add(display_width(prefix))
        .saturating_add(display_width(label));
    let status_style = Style::default().fg(color).add_modifier(Modifier::BOLD);
    if area.width >= full_width {
        let pad = u16::from(area.width > full_width);
        let right = area.right();
        let glyph_prefix = format!("{glyph} ");
        let prefix_x = put_segment(
            buffer,
            area.x.saturating_add(pad),
            area.y,
            right,
            &glyph_prefix,
            status_style,
        );
        let label_x = put_segment(
            buffer,
            prefix_x,
            area.y,
            right,
            prefix,
            Style::default().fg(config.palette.subtext0),
        );
        put_text(
            buffer,
            label_x,
            area.y,
            right.saturating_sub(label_x),
            label,
            status_style,
        );
        return;
    }
    let compact = format!("{glyph} {label}");
    let pad = u16::from(area.width > display_width(&compact));
    put_text(
        buffer,
        area.x.saturating_add(pad),
        area.y,
        area.width.saturating_sub(pad),
        &compact,
        status_style,
    );
}

/// Render the pinned `⚙ 账号与预算` / `! 账号与预算（需登录）` button row in the left sidebar.
fn render_fore_rsi_budget_bar(
    buffer: &mut Buffer,
    area: Rect,
    workflow_status: Option<&str>,
    auth_needed: bool,
    config: &ClientShellConfig,
    hits: &mut ShellHitMap,
) {
    if area.width == 0 || area.height == 0 {
        return;
    }
    let is_zh = ui_language_is_chinese();
    let label = if auth_needed {
        if is_zh {
            if area.width >= display_width(BUDGET_AUTH_LABEL_ZH).saturating_add(1) {
                BUDGET_AUTH_LABEL_ZH
            } else {
                BUDGET_AUTH_COMPACT_LABEL_ZH
            }
        } else if area.width >= display_width(BUDGET_AUTH_LABEL).saturating_add(1) {
            BUDGET_AUTH_LABEL
        } else {
            BUDGET_AUTH_COMPACT_LABEL
        }
    } else if is_zh {
        if area.width >= display_width(BUDGET_LABEL_ZH).saturating_add(1) {
            BUDGET_LABEL_ZH
        } else {
            BUDGET_COMPACT_LABEL_ZH
        }
    } else if area.width >= display_width(BUDGET_LABEL).saturating_add(1) {
        BUDGET_LABEL
    } else {
        BUDGET_COMPACT_LABEL
    };
    let urgent = auth_needed
        || matches!(
            workflow_status,
            Some("paused_quota" | "paused_auth" | "stopped_budget" | "stopped_deadline")
        );
    let style = if auth_needed {
        Style::default()
            .fg(config.palette.yellow)
            .add_modifier(Modifier::BOLD)
    } else if urgent {
        Style::default()
            .fg(config.palette.accent)
            .add_modifier(Modifier::BOLD)
    } else {
        Style::default().fg(config.palette.accent)
    };
    let pad = u16::from(area.width > display_width(label).saturating_add(1));
    hits.sidebar_budget = area;
    put_text(
        buffer,
        area.x.saturating_add(pad),
        area.y,
        area.width.saturating_sub(pad),
        label,
        style,
    );
}

/// Render the pinned `▶ Resume` / `|| Pause` / `■ Terminate` row above the left-sidebar footer.
fn render_fore_rsi_control_bar(
    buffer: &mut Buffer,
    area: Rect,
    ctrl: ForeRsiControlBar<'_>,
    config: &ClientShellConfig,
    hits: &mut ShellHitMap,
) {
    if area.width == 0 || area.height == 0 {
        return;
    }
    let is_zh = ui_language_is_chinese();
    if is_session_resuming(ctrl.session_dir.as_ref()) {
        let label = if is_zh {
            RESUMING_LABEL_ZH
        } else {
            RESUMING_LABEL
        };
        let pad = u16::from(area.width > display_width(label).saturating_add(1));
        hits.sidebar_resume = area;
        put_text(
            buffer,
            area.x.saturating_add(pad),
            area.y,
            area.width.saturating_sub(pad),
            label,
            Style::default().fg(config.palette.subtext0),
        );
        return;
    }
    if let Some(finishing) = session_stopping_mode(ctrl.session_dir.as_ref()) {
        let label = match (finishing, is_zh) {
            (true, true) => FINISHING_LABEL_ZH,
            (true, false) => FINISHING_LABEL,
            (false, true) => PAUSING_LABEL_ZH,
            (false, false) => PAUSING_LABEL,
        };
        let pad = u16::from(area.width > display_width(label).saturating_add(1));
        put_text(
            buffer,
            area.x.saturating_add(pad),
            area.y,
            area.width.saturating_sub(pad),
            label,
            Style::default().fg(config.palette.subtext0),
        );
        return;
    }

    let left_btn = if ctrl.can_resume {
        Some((
            if is_zh { RESUME_LABEL_ZH } else { RESUME_LABEL },
            Style::default()
                .fg(config.palette.green)
                .add_modifier(Modifier::BOLD),
            true,
        ))
    } else if ctrl.can_pause {
        Some((
            if is_zh { PAUSE_LABEL_ZH } else { PAUSE_LABEL },
            Style::default()
                .fg(config.palette.yellow)
                .add_modifier(Modifier::BOLD),
            false,
        ))
    } else {
        None
    };

    let right_btn = if ctrl.can_finish {
        let confirming = is_confirming_finish(ctrl.session_dir.as_ref());
        let label = match (confirming, is_zh) {
            (true, true) => CONFIRM_FINISH_LABEL_ZH,
            (true, false) => CONFIRM_FINISH_LABEL,
            (false, true) => FINISH_LABEL_ZH,
            (false, false) => FINISH_LABEL,
        };
        let mut style = Style::default().fg(config.palette.red);
        if confirming {
            style = style
                .add_modifier(Modifier::BOLD)
                .add_modifier(Modifier::UNDERLINED);
        }
        Some((label, style))
    } else {
        None
    };

    match (left_btn, right_btn) {
        (Some((label, style, is_resume)), None) => {
            let pad = u16::from(area.width > display_width(label).saturating_add(1));
            if is_resume {
                hits.sidebar_resume = area;
            } else {
                hits.sidebar_pause = area;
            }
            put_text(
                buffer,
                area.x.saturating_add(pad),
                area.y,
                area.width.saturating_sub(pad),
                label,
                style,
            );
        }
        (None, Some((label, style))) => {
            let pad = u16::from(area.width > display_width(label).saturating_add(1));
            hits.sidebar_finish = area;
            put_text(
                buffer,
                area.x.saturating_add(pad),
                area.y,
                area.width.saturating_sub(pad),
                label,
                style,
            );
        }
        (Some((l_label, l_style, is_resume)), Some((r_label, r_style))) => {
            let pad = u16::from(area.width > 16);
            let l_w = display_width(l_label).min(area.width.saturating_sub(pad));
            let l_x = area.x.saturating_add(pad);
            put_text(buffer, l_x, area.y, l_w, l_label, l_style);

            let r_w = display_width(r_label);
            let avail_after_left = area
                .right()
                .saturating_sub(l_x.saturating_add(l_w).saturating_add(2));
            let mut l_hit_right = l_x.saturating_add(l_w).saturating_add(1).min(area.right());
            if avail_after_left >= r_w && r_w > 0 {
                let r_x = area
                    .right()
                    .saturating_sub(r_w.saturating_add(pad))
                    .max(l_x + l_w + 2);
                let r_hit_x = r_x.saturating_sub(1).max(l_x.saturating_add(l_w));
                l_hit_right = l_hit_right.min(r_hit_x);
                hits.sidebar_finish =
                    Rect::new(r_hit_x, area.y, area.right().saturating_sub(r_hit_x), 1);
                put_text(buffer, r_x, area.y, r_w, r_label, r_style);
            }
            let l_rect = Rect::new(area.x, area.y, l_hit_right.saturating_sub(area.x), 1);
            if is_resume {
                hits.sidebar_resume = l_rect;
            } else {
                hits.sidebar_pause = l_rect;
            }
        }
        (None, None) => {}
    }
}

fn workflow_member_sort_key(member_name: Option<&str>) -> (u8, u64, &str) {
    let Some(name) = member_name else {
        return (6, u64::MAX, "");
    };
    let (prefix, number) = match name.rsplit_once('-') {
        Some((head, tail)) => match tail.parse::<u64>() {
            Ok(parsed) => (head, parsed),
            Err(_) => (name, 0),
        },
        None => (name, 0),
    };
    let role_rank = match prefix {
        "coordinator" => 0,
        "supervisor" | "watchdog" | "auditor" => 1,
        "designer" | "explorer" | "curator" | "verifier" => 2,
        "checker" => 3,
        "experimenter" => 4,
        _ => 5,
    };
    (role_rank, number, name)
}

fn localized_group_label(label: &str, is_zh: bool) -> Cow<'_, str> {
    if label == INNER_SESSIONS_GROUP_KEY {
        return Cow::Borrowed(if is_zh { "子会话" } else { "Inner sessions" });
    }
    if !is_zh {
        return Cow::Borrowed(label);
    }
    match label {
        "global" => Cow::Borrowed("全局"),
        "watchdogs" => Cow::Borrowed("巡检池"),
        "auditors" => Cow::Borrowed("稽核池"),
        "supervisors" => Cow::Borrowed("监督池"),
        "explorers" => Cow::Borrowed("探索池"),
        "curators" => Cow::Borrowed("编纂池"),
        "verifiers" => Cow::Borrowed("核验池"),
        "designers" => Cow::Borrowed("设计池"),
        "checkers" => Cow::Borrowed("审查池"),
        "experimenters" => Cow::Borrowed("实验池"),
        _ => Cow::Borrowed(label),
    }
}

fn compact_agent_state(state: &str, is_zh: bool) -> &str {
    if !is_zh {
        return match state {
            "auth_required" => "sign in",
            _ => state,
        };
    }
    match state {
        "ready" => "就绪",
        "queued" => "排队",
        "running" => "运行",
        "auth_required" => "需登录",
        "sleeping" => "休眠",
        "pausing" | "paused" => "暂停",
        "retired" => "结束",
        "failed" => "失败",
        _ => state,
    }
}

fn localized_agent_state(state: &str, is_zh: bool) -> &str {
    if !is_zh {
        return match state {
            "auth_required" => "sign in required",
            _ => state,
        };
    }
    match state {
        "ready" => "就绪",
        "queued" => "排队中",
        "running" => "运行中",
        "auth_required" => "需登录",
        "sleeping" => "休眠",
        "pausing" => "暂停中",
        "paused" => "已暂停",
        "retired" => "已结束",
        "failed" => "失败",
        _ => state,
    }
}

fn ui_language_path() -> Option<std::path::PathBuf> {
    #[cfg(test)]
    {
        TEST_UI_LANGUAGE_PATH.with(|slot| slot.borrow().clone())
    }
    #[cfg(not(test))]
    {
        // Matches the preference written by forersi.config, not the session or daemon locale.
        Some(crate::config::config_dir().join("ui-language"))
    }
}

#[cfg(test)]
pub(in crate::client::shell) fn with_test_ui_language_path<T>(
    path: &std::path::Path,
    run: impl FnOnce() -> T,
) -> T {
    struct ResetGuard(Option<std::path::PathBuf>);
    impl Drop for ResetGuard {
        fn drop(&mut self) {
            TEST_UI_LANGUAGE_PATH.with(|slot| *slot.borrow_mut() = self.0.take());
            UI_LANGUAGE_CACHE.with(|cache| cache.set(None));
        }
    }
    let previous = TEST_UI_LANGUAGE_PATH.with(|slot| slot.borrow_mut().replace(path.to_path_buf()));
    UI_LANGUAGE_CACHE.with(|cache| cache.set(None));
    let _guard = ResetGuard(previous);
    run()
}
