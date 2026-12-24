//! `pane.*` identity queries and creation, dormant activation, split, focus, and close lifecycle.
//!
//! - `topology.rs` — spatial layout snapshots, directional navigation, resize, swap, atomic `pane.move`, and zoom
//! - `content.rs` — screen/scrollback reading, ANSI stripping, scroll, selection, copy-mode motion/search, and PTY input
//! - `reporting.rs` — agent state, session ref, resume argv, sequenced metadata tokens, and authority release

mod content;
mod reporting;
#[cfg(test)]
mod tests;
mod topology;

pub(crate) use content::strip_ansi_codes;

use super::responses::{encode_error, encode_success};
use crate::api::types::{
    EventData, EventEnvelope, EventKind, PaneCurrentParams, PaneEnsureParams, PaneInfo,
    PaneInputSetParams, PaneListParams, PaneProcessInfo, PaneProcessInfoParams,
    PaneProcessInfoProcess, PaneRemoveParams, PaneRenameParams, PaneSplitParams, PaneTarget,
    ResponseResult,
};
use crate::app::App;
use crate::layout::PaneId;

// ---------------------------------------------------------------------------
// Read-only pane identity and foreground process queries
// ---------------------------------------------------------------------------

impl App {
    pub(super) fn handle_pane_list(&mut self, id: String, params: PaneListParams) -> String {
        match self.collect_panes_for_workspace(params.workspace_id.as_deref()) {
            Ok(panes) => encode_success(id, ResponseResult::PaneList { panes }),
            Err((code, message)) => encode_error(id, &code, message),
        }
    }

    pub(super) fn handle_pane_current(&mut self, id: String, params: PaneCurrentParams) -> String {
        let target = match params.caller_pane_id.as_deref() {
            Some(caller_pane_id) => self.parse_pane_id(caller_pane_id),
            None => self.resolve_optional_pane(None),
        };
        let Some((ws_idx, pane_id)) = target else {
            return encode_error(id, "pane_not_found", "pane not found");
        };
        let Some(pane) = self.pane_info(ws_idx, pane_id) else {
            return encode_error(id, "pane_not_found", "pane not found");
        };

        encode_success(id, ResponseResult::PaneCurrent { pane })
    }

    pub(super) fn handle_pane_get(&mut self, id: String, target: PaneTarget) -> String {
        let Some((ws_idx, pane_id)) = self.parse_pane_id(&target.pane_id) else {
            return pane_not_found(id, &target.pane_id);
        };
        let Some(pane) = self.pane_info(ws_idx, pane_id) else {
            return pane_not_found(id, &target.pane_id);
        };

        encode_success(id, ResponseResult::PaneInfo { pane })
    }

    pub(super) fn handle_pane_process_info(
        &mut self,
        id: String,
        params: PaneProcessInfoParams,
    ) -> String {
        let Some((ws_idx, pane_id)) = self.resolve_optional_pane(params.pane_id.as_deref()) else {
            return encode_error(id, "pane_not_found", "pane not found");
        };
        let Some((runtime, _workspace_id)) = self.lookup_runtime(ws_idx, pane_id) else {
            return encode_error(id, "pane_not_found", "pane not found");
        };
        let Some(public_pane_id) = self.public_pane_id(ws_idx, pane_id) else {
            return encode_error(id, "pane_not_found", "pane not found");
        };
        let shell_pid = runtime.child_pid();
        let foreground_job = shell_pid.and_then(crate::detect::foreground_job);
        let foreground_process_group_id = foreground_job.as_ref().map(|job| job.process_group_id);
        let foreground_processes = foreground_job
            .map(|job| {
                job.processes
                    .into_iter()
                    .map(|process| PaneProcessInfoProcess {
                        pid: process.pid,
                        name: process.name,
                        argv0: process.argv0,
                        argv: process.argv,
                        cmdline: process.cmdline,
                        cwd: crate::platform::process_cwd(process.pid)
                            .map(|cwd| cwd.display().to_string()),
                    })
                    .collect()
            })
            .unwrap_or_default();

        encode_success(
            id,
            ResponseResult::PaneProcessInfo {
                process_info: PaneProcessInfo {
                    pane_id: public_pane_id,
                    shell_pid,
                    foreground_process_group_id,
                    tty: None,
                    foreground_processes,
                },
            },
        )
    }

    fn resolve_optional_pane(&self, pane_id: Option<&str>) -> Option<(usize, PaneId)> {
        match pane_id {
            Some(pane_id) => self.parse_pane_id(pane_id),
            None => {
                let ws_idx = self.state.active?;
                let pane_id = self.state.workspaces.get(ws_idx)?.focused_pane_id()?;
                Some((ws_idx, pane_id))
            }
        }
    }

    fn pane_terminal(
        &self,
        ws_idx: usize,
        pane_id: PaneId,
    ) -> Option<&crate::terminal::TerminalState> {
        let pane = self.state.workspaces.get(ws_idx)?.pane_state(pane_id)?;
        self.state.terminals.get(&pane.attached_terminal_id)
    }
}

// ---------------------------------------------------------------------------
// Pane creation, dormant attachment, split, focus, rename, and close lifecycle
// ---------------------------------------------------------------------------

impl App {
    /// Reconcile one session-owned pane atomically on the server event loop.
    pub(super) fn handle_pane_ensure(&mut self, id: String, params: PaneEnsureParams) -> String {
        if params.key.trim().is_empty() || params.argv.first().is_some_and(String::is_empty) {
            return encode_error(
                id,
                "invalid_params",
                "pane key and supplied executable must be nonempty",
            );
        }
        let extra_env = match super::env::normalize_launch_env(params.env.clone()) {
            Ok(env) => env,
            Err((code, message)) => return encode_error(id, &code, message),
        };
        let unset_env = match super::env::normalize_unset_env(params.unset_env.clone()) {
            Ok(keys) => keys,
            Err((code, message)) => return encode_error(id, &code, message),
        };

        // The key belongs to the terminal, so moving its pane does not change ownership.
        let mut found: Option<(usize, PaneId, crate::terminal::TerminalId)> = None;
        for (ws_idx, workspace) in self.state.workspaces.iter().enumerate() {
            for tab in &workspace.tabs {
                for (pane_id, pane) in &tab.panes {
                    let Some(terminal) = self.state.terminals.get(&pane.attached_terminal_id)
                    else {
                        continue;
                    };
                    if terminal.managed_key.as_deref() == Some(params.key.as_str()) {
                        found = Some((ws_idx, *pane_id, terminal.id.clone()));
                        break;
                    }
                }
                if found.is_some() {
                    break;
                }
            }
            if found.is_some() {
                break;
            }
        }

        if let Some((ws_idx, pane_id, terminal_id)) = found {
            if let Some(error) = self
                .state
                .terminals
                .get(&terminal_id)
                .and_then(|terminal| terminal.restore_error.as_deref())
            {
                return encode_error(id, "pane_unavailable", error);
            }
            let has_runtime = self.terminal_runtimes.get(&terminal_id).is_some();
            if params.dormant {
                if has_runtime {
                    *self
                        .pending_expected_runtime_exits
                        .entry(pane_id)
                        .or_default() += 1;
                    self.shutdown_terminal_runtime(terminal_id.clone());
                }
                if let Some(terminal) = self.state.terminals.get_mut(&terminal_id) {
                    if has_runtime || !terminal.dormant {
                        terminal.suspend_for_dormant(params.dormant_text);
                    } else if let Some(next_text) = params.dormant_text {
                        terminal.update_dormant_text(next_text);
                    }
                    if let Some(label) = params.label {
                        terminal.set_manual_label(label.clone());
                        if let Some(tab_idx) =
                            self.state.workspaces[ws_idx].find_tab_index_for_pane(pane_id)
                        {
                            self.state.workspaces[ws_idx].tabs[tab_idx].set_custom_name(label);
                        }
                    }
                }
                self.emit_pane_updated(ws_idx, pane_id);
                self.render_dirty.request_generic();
                self.render_notify.notify_one();
                let pane = self
                    .pane_runtime_info(ws_idx, pane_id)
                    .expect("managed pane should have metadata");
                return encode_success(id, ResponseResult::PaneInfo { pane });
            }

            let is_dormant = self
                .state
                .terminals
                .get(&terminal_id)
                .is_some_and(|terminal| terminal.dormant);
            let can_respawn_exited_argv = !params.argv.is_empty()
                && self
                    .state
                    .terminals
                    .get(&terminal_id)
                    .is_some_and(|terminal| terminal.pending_agent_resume_plan.is_none());
            if !has_runtime && (is_dormant || can_respawn_exited_argv) {
                if let Err(error) = self.attach_runtime_to_dormant_pane(
                    ws_idx,
                    pane_id,
                    &terminal_id,
                    &params,
                    extra_env,
                    unset_env,
                ) {
                    return encode_error(id, "pane_ensure_failed", error.to_string());
                }
                let pane = self
                    .pane_info(ws_idx, pane_id)
                    .expect("activated managed pane should have metadata");
                return encode_success(id, ResponseResult::PaneInfo { pane });
            }

            if !has_runtime
                && self
                    .state
                    .terminals
                    .get(&terminal_id)
                    .is_some_and(|terminal| terminal.pending_agent_resume_plan.is_none())
            {
                return encode_error(
                    id,
                    "pane_unavailable",
                    "managed pane has no execution runtime",
                );
            }
            let pane = self
                .pane_info(ws_idx, pane_id)
                .expect("managed pane should have metadata");
            return encode_success(id, ResponseResult::PaneInfo { pane });
        }

        let workspace = if let Some(workspace_id) = &params.workspace_id {
            let Some(index) = self.parse_workspace_id(workspace_id) else {
                return encode_error(
                    id,
                    "workspace_not_found",
                    format!("workspace {workspace_id} not found"),
                );
            };
            Some(index)
        } else if self.state.workspaces.is_empty() {
            None
        } else {
            Some(self.workspace_creation_source().unwrap_or(0))
        };
        match self.open_managed_pane(workspace, params, extra_env, unset_env) {
            Ok(mut pane) => {
                pane.created = true;
                encode_success(id, ResponseResult::PaneInfo { pane })
            }
            Err(error) => encode_error(id, "pane_ensure_failed", error.to_string()),
        }
    }

    pub(super) fn handle_pane_split(&mut self, id: String, params: PaneSplitParams) -> String {
        let target = if let Some(target_pane_id) = params.target_pane_id.as_deref() {
            self.parse_pane_id(target_pane_id)
        } else if let Some(workspace_id) = params.workspace_id.as_deref() {
            self.parse_workspace_id(workspace_id).and_then(|ws_idx| {
                let pane_id = self.state.workspaces.get(ws_idx)?.focused_pane_id()?;
                Some((ws_idx, pane_id))
            })
        } else {
            self.state.active.and_then(|ws_idx| {
                let pane_id = self.state.workspaces.get(ws_idx)?.focused_pane_id()?;
                Some((ws_idx, pane_id))
            })
        };
        let Some((ws_idx, target_pane_id)) = target else {
            return encode_error(id, "pane_not_found", "pane not found");
        };
        let extra_env = match super::env::normalize_launch_env(params.env) {
            Ok(env) => env,
            Err((code, message)) => return encode_error(id, &code, message),
        };
        let direction = match params.direction {
            crate::api::types::SplitDirection::Right => ratatui::layout::Direction::Horizontal,
            crate::api::types::SplitDirection::Down => ratatui::layout::Direction::Vertical,
        };
        let (rows, cols) = self
            .state
            .new_pane_size(crate::ui::NewPanePlacement::Split {
                ws_idx,
                target: target_pane_id,
                direction,
                ratio: params.ratio.unwrap_or(0.5),
            });
        let split_cwd = params.cwd.map(std::path::PathBuf::from).or_else(|| {
            let follow_cwd = self.launch_cwd_for_pane_in_workspace(ws_idx, target_pane_id);
            Some(self.resolve_new_terminal_cwd(follow_cwd))
        });
        let default_shell = self.state.default_shell.clone();
        let scrollback_limit_bytes = self.state.pane_scrollback_limit_bytes;
        let host_terminal_theme = self.state.host_terminal_theme;
        let host_terminal_appearance = self.pane_host_terminal_appearance();
        let previous_focus = self.state.current_pane_focus_target();
        let Some(ws) = self.state.workspaces.get_mut(ws_idx) else {
            return encode_error(id, "pane_not_found", "pane not found");
        };
        let shell_config = crate::pane::PaneShellConfig::new(&default_shell, self.state.shell_mode);
        let split_result = match params.ratio {
            Some(ratio) => ws.split_pane_with_ratio(
                target_pane_id,
                direction,
                ratio,
                rows,
                cols,
                split_cwd,
                scrollback_limit_bytes,
                host_terminal_theme,
                host_terminal_appearance,
                shell_config,
                extra_env,
                params.focus,
            ),
            None => ws.split_pane(
                target_pane_id,
                direction,
                rows,
                cols,
                split_cwd,
                scrollback_limit_bytes,
                host_terminal_theme,
                host_terminal_appearance,
                shell_config,
                extra_env,
                params.focus,
            ),
        };
        let (target_tab_idx, new_pane) = match split_result {
            Some(Ok(result)) => result,
            Some(Err(err)) => return encode_error(id, "pane_split_failed", err.to_string()),
            None => return encode_error(id, "pane_not_found", "pane not found"),
        };
        if let Some(pane) = self.state.workspaces[ws_idx].pane_state_mut(new_pane.pane_id) {
            pane.right_click_passthrough = matches!(
                params.right_click,
                crate::api::types::PaneRightClickTarget::Pane
            );
        }
        if params.focus {
            self.state.switch_workspace_tab(ws_idx, target_tab_idx);
            self.state
                .record_pane_focus_change(previous_focus, ws_idx, new_pane.pane_id);
            self.state.mode = crate::app::Mode::Terminal;
        }
        self.terminal_runtimes
            .insert(new_pane.terminal.id.clone(), new_pane.runtime);
        self.state
            .remove_alias_shadowed_by_new_pane(new_pane.pane_id);
        self.state
            .terminals
            .insert(new_pane.terminal.id.clone(), new_pane.terminal);
        self.schedule_session_save();
        let pane = self.pane_info(ws_idx, new_pane.pane_id).unwrap();
        self.emit_event(EventEnvelope {
            event: EventKind::PaneCreated,
            data: EventData::PaneCreated { pane: pane.clone() },
        });
        self.emit_layout_updated_event(ws_idx, target_tab_idx);

        encode_success(id, ResponseResult::PaneInfo { pane })
    }

    pub(super) fn handle_pane_focus(&mut self, id: String, target: PaneTarget) -> String {
        let Some((ws_idx, pane_id)) = self.parse_pane_id(&target.pane_id) else {
            return pane_not_found(id, &target.pane_id);
        };
        let Some(tab_idx) = self.state.workspaces[ws_idx].find_tab_index_for_pane(pane_id) else {
            return pane_not_found(id, &target.pane_id);
        };
        let switching_tab_or_ws = self.state.active != Some(ws_idx)
            || self.state.workspaces[ws_idx].active_tab != tab_idx;

        self.state.focus_pane_in_workspace(ws_idx, pane_id);
        if switching_tab_or_ws {
            if let Some(runtime) =
                self.state
                    .runtime_for_pane_in_workspace(&self.terminal_runtimes, ws_idx, pane_id)
            {
                runtime.set_scroll_offset_from_bottom(0);
            }
        }
        self.state.mark_active_tab_seen();
        self.state.mode = crate::app::Mode::Terminal;

        let Some(pane) = self.pane_info(ws_idx, pane_id) else {
            return pane_not_found(id, &target.pane_id);
        };
        encode_success(id, ResponseResult::PaneInfo { pane })
    }

    pub(super) fn handle_pane_input_set(
        &mut self,
        id: String,
        params: PaneInputSetParams,
    ) -> String {
        let Some((ws_idx, pane_id)) = self.parse_pane_id(&params.pane_id) else {
            return pane_not_found(id, &params.pane_id);
        };
        let Some(pane) = self
            .state
            .workspaces
            .get_mut(ws_idx)
            .and_then(|workspace| workspace.pane_state_mut(pane_id))
        else {
            return pane_not_found(id, &params.pane_id);
        };
        pane.right_click_passthrough = matches!(
            params.right_click,
            crate::api::types::PaneRightClickTarget::Pane
        );
        encode_success(id, ResponseResult::Ok {})
    }

    pub(super) fn handle_pane_rename(&mut self, id: String, params: PaneRenameParams) -> String {
        let Some((ws_idx, pane_id)) = self.parse_pane_id(&params.pane_id) else {
            return pane_not_found(id, &params.pane_id);
        };
        let Some(terminal_id) = self
            .state
            .workspaces
            .get(ws_idx)
            .and_then(|ws| ws.terminal_id(pane_id))
            .cloned()
        else {
            return pane_not_found(id, &params.pane_id);
        };
        let Some(terminal) = self.state.terminals.get_mut(&terminal_id) else {
            return pane_not_found(id, &params.pane_id);
        };
        match params.label.map(|label| label.trim().to_string()) {
            Some(label) if !label.is_empty() => terminal.set_manual_label(label),
            _ => terminal.clear_manual_label(),
        }
        self.state.mark_session_dirty();
        let pane = self.pane_info(ws_idx, pane_id).unwrap();

        encode_success(id, ResponseResult::PaneInfo { pane })
    }

    /// Release a keyed terminal without typing into its current application or closing its successor.
    pub(super) fn handle_pane_remove(&mut self, id: String, params: PaneRemoveParams) -> String {
        let Some(terminal) = self.state.terminals.get(params.terminal_id.as_str()) else {
            return encode_success(id, ResponseResult::Ok {});
        };
        if terminal.managed_key.as_deref() != Some(params.key.as_str()) {
            return encode_error(
                id,
                "pane_key_mismatch",
                "terminal does not belong to this key",
            );
        }
        let target = match self.resolve_terminal_target(&params.terminal_id) {
            Ok(target) => target,
            Err(_) => {
                return encode_error(
                    id,
                    "pane_unavailable",
                    "terminal is not attached to a unique pane",
                )
            }
        };
        let (ws, pane) = (target.ws_idx, target.pane_id);
        if self.state.close_pane_would_close_workspace(ws, pane)
            && self.state.workspace_close_indices(ws).len() > 1
        {
            return encode_error(
                id,
                "confirmation_required",
                "removing this terminal would close other workspaces",
            );
        }
        let public = self
            .public_pane_id(ws, pane)
            .expect("resolved pane has a public id");
        match self.close_resolved_pane(id.clone(), ws, pane, public) {
            Ok(()) => encode_success(id, ResponseResult::Ok {}),
            Err(response) => response,
        }
    }

    pub(super) fn handle_pane_close(&mut self, id: String, target: PaneTarget) -> String {
        match self.close_pane(id.clone(), &target) {
            Ok(()) => encode_success(id, ResponseResult::Ok {}),
            Err(response) => response,
        }
    }

    /// Close a pane; `Err` carries the encoded error response.
    pub(super) fn close_pane(&mut self, id: String, target: &PaneTarget) -> Result<(), String> {
        let Some((ws_idx, pane_id)) = self.parse_pane_id(&target.pane_id) else {
            return Err(pane_not_found(id, &target.pane_id));
        };
        let Some(public_pane_id) = self.public_pane_id(ws_idx, pane_id) else {
            return Err(pane_not_found(id, &target.pane_id));
        };
        if self.protected_close_targets().contains(&public_pane_id) {
            return Err(crate::app::workflow_panes::close_error(id));
        }
        self.close_resolved_pane(id, ws_idx, pane_id, public_pane_id)
    }

    /// Start the requested process (or zero-PTY dormant view) in a new workspace or background tab.
    fn open_managed_pane(
        &mut self,
        workspace: Option<usize>,
        params: PaneEnsureParams,
        extra_env: Vec<(String, String)>,
        unset_env: Vec<String>,
    ) -> std::io::Result<PaneInfo> {
        let cwd: std::path::PathBuf = params.cwd.into();
        let (ws_idx, tab_idx) = if params.dormant {
            if let Some(ws_idx) = workspace {
                let (tab_idx, terminal) =
                    self.state.workspaces[ws_idx].create_dormant_tab(cwd, params.dormant_text);
                self.state.terminals.insert(terminal.id.clone(), terminal);
                let pane_id = self.state.workspaces[ws_idx].tabs[tab_idx].root_pane;
                self.state.remove_alias_shadowed_by_new_pane(pane_id);
                self.schedule_session_save();
                (ws_idx, tab_idx)
            } else {
                (
                    self.create_dormant_workspace(cwd, true, params.dormant_text),
                    0,
                )
            }
        } else {
            let argv = (!params.argv.is_empty()).then_some(params.argv.as_slice());
            if let Some(ws_idx) = workspace {
                let (rows, cols) = self.state.new_pane_size(crate::ui::NewPanePlacement::Alone);
                let appearance = self.pane_host_terminal_appearance();
                let shell = crate::pane::PaneShellConfig::new(
                    &self.state.default_shell,
                    self.state.shell_mode,
                );
                let (tab_idx, terminal, runtime) = self.state.workspaces[ws_idx]
                    .create_tab_with_runtime(
                        rows,
                        cols,
                        cwd,
                        self.state.pane_scrollback_limit_bytes,
                        self.state.host_terminal_theme,
                        appearance,
                        shell,
                        argv,
                        extra_env,
                        unset_env,
                    )?;
                self.terminal_runtimes.insert(terminal.id.clone(), runtime);
                self.state.terminals.insert(terminal.id.clone(), terminal);
                let pane_id = self.state.workspaces[ws_idx].tabs[tab_idx].root_pane;
                self.state.remove_alias_shadowed_by_new_pane(pane_id);
                self.schedule_session_save();
                (ws_idx, tab_idx)
            } else {
                (
                    self.create_workspace(cwd, true, argv, extra_env, unset_env)?,
                    0,
                )
            }
        };

        let tab = &mut self.state.workspaces[ws_idx].tabs[tab_idx];
        let pane_id = tab.root_pane;
        let terminal = self
            .state
            .terminals
            .get_mut(&tab.panes[&pane_id].attached_terminal_id)
            .expect("new tab should have a registered root terminal");
        terminal.managed_key = Some(params.key);
        if let Some(label) = params.label {
            tab.set_custom_name(label.clone());
            terminal.set_manual_label(label);
        }
        // The workspace-open event sequence already includes its first tab and pane.
        if workspace.is_none() {
            self.emit_workspace_open_events(ws_idx);
        } else {
            self.emit_tab_created_events(ws_idx, tab_idx);
        }
        Ok(self
            .pane_runtime_info(ws_idx, pane_id)
            .expect("new managed pane should have metadata"))
    }

    fn attach_runtime_to_dormant_pane(
        &mut self,
        ws_idx: usize,
        pane_id: PaneId,
        terminal_id: &crate::terminal::TerminalId,
        params: &PaneEnsureParams,
        extra_env: Vec<(String, String)>,
        unset_env: Vec<String>,
    ) -> std::io::Result<()> {
        let cwd: std::path::PathBuf = params.cwd.clone().into();
        let (rows, cols) = self.state.new_pane_size(crate::ui::NewPanePlacement::Alone);
        let launch_env = self
            .pane_launch_env(ws_idx, pane_id, extra_env)
            .map(|env| env.with_unset(unset_env))
            .ok_or_else(|| std::io::Error::other("dormant pane identity is unavailable"))?;
        let appearance = self.pane_host_terminal_appearance();
        let runtime = if !params.argv.is_empty() {
            crate::terminal::TerminalRuntime::spawn_argv_command(
                pane_id,
                rows,
                cols,
                cwd.clone(),
                params.argv.as_slice(),
                &launch_env,
                crate::pane::AgentDetection::Enabled,
                self.state.pane_scrollback_limit_bytes,
                self.state.host_terminal_theme,
                appearance,
                self.event_tx.clone(),
                self.render_notify.clone(),
                self.render_dirty.clone(),
            )?
        } else {
            crate::terminal::TerminalRuntime::spawn(
                pane_id,
                rows,
                cols,
                cwd.clone(),
                self.state.pane_scrollback_limit_bytes,
                self.state.host_terminal_theme,
                appearance,
                crate::pane::PaneShellConfig::new(&self.state.default_shell, self.state.shell_mode),
                &launch_env,
                self.event_tx.clone(),
                self.render_notify.clone(),
                self.render_dirty.clone(),
            )?
        };
        self.terminal_runtimes.insert(terminal_id.clone(), runtime);
        if let Some(terminal) = self.state.terminals.get_mut(terminal_id) {
            terminal.clear_dormant_state();
            terminal.cwd = cwd;
            if !params.argv.is_empty() {
                terminal.launch_argv = Some(params.argv.clone());
                terminal.launched_with_argv = true;
            } else {
                terminal.launch_argv = None;
                terminal.launched_with_argv = false;
            }
            if let Some(label) = params.label.as_ref() {
                terminal.set_manual_label(label.clone());
                if let Some(tab_idx) =
                    self.state.workspaces[ws_idx].find_tab_index_for_pane(pane_id)
                {
                    self.state.workspaces[ws_idx].tabs[tab_idx].set_custom_name(label.clone());
                }
            }
            terminal.revision = terminal.revision.saturating_add(1);
        }
        self.schedule_session_save();
        self.emit_pane_updated(ws_idx, pane_id);
        self.render_dirty.request_generic();
        self.render_notify.notify_one();
        Ok(())
    }

    /// Remove the resolved pane and shut down the terminal runtimes detached by this layout change.
    fn close_resolved_pane(
        &mut self,
        id: String,
        ws_idx: usize,
        pane_id: PaneId,
        public_pane_id: String,
    ) -> Result<(), String> {
        let workspace_id = self.public_workspace_id(ws_idx);
        let layout_update_target = self.layout_update_target_after_pane_removal(ws_idx, pane_id);
        if self.state.close_pane_would_close_workspace(ws_idx, pane_id) {
            self.require_restored_group_close_ready(
                &id,
                &self.state.workspace_close_indices(ws_idx),
            )?;
            if self.state.confirm_implicit_worktree_group_close(ws_idx) {
                return Err(encode_error(
                    id,
                    "confirmation_required",
                    "closing this pane would close a worktree group",
                ));
            }
        }
        let workspace_snapshot = self.workspace_info(ws_idx);
        let terminal_id = self.state.terminal_id_for_pane(ws_idx, pane_id);
        let should_close_workspace = {
            let Some(ws) = self.state.workspaces.get_mut(ws_idx) else {
                return Err(pane_not_found(id, &public_pane_id));
            };
            ws.close_pane(pane_id)
        };
        self.state.clear_previous_focus_for_panes([pane_id]);
        if should_close_workspace {
            self.state.selected = ws_idx;
            self.state.close_selected_workspace();
            self.shutdown_detached_terminal_runtimes();
            self.emit_event(EventEnvelope {
                event: EventKind::PaneClosed,
                data: EventData::PaneClosed {
                    pane_id: public_pane_id,
                    workspace_id: workspace_id.clone(),
                },
            });
            self.emit_event(EventEnvelope {
                event: EventKind::WorkspaceClosed,
                data: EventData::WorkspaceClosed {
                    workspace_id,
                    workspace: Some(workspace_snapshot),
                },
            });
        } else {
            self.state.remove_unattached_terminal_ids(terminal_id);
            self.shutdown_detached_terminal_runtimes();
            self.schedule_session_save();
            self.emit_event(EventEnvelope {
                event: EventKind::PaneClosed,
                data: EventData::PaneClosed {
                    pane_id: public_pane_id,
                    workspace_id,
                },
            });
            if let Some((ws_idx, tab_idx)) = layout_update_target {
                self.emit_layout_updated_event(ws_idx, tab_idx);
            }
        }

        Ok(())
    }
}

fn pane_not_found(id: String, pane_id: &str) -> String {
    encode_error(id, "pane_not_found", format!("pane {pane_id} not found"))
}
