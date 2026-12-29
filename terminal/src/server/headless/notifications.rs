//! Client-local notification forwarding for [`HeadlessServer`].
//!
//! Single owner of forwarding terminal bells, clipboard writes, agent state
//! transition sounds/toasts, delayed deliveries, post-API state diffs, and
//! explicit `notification.show` API requests to attached clients.

use super::*;

pub(super) struct PaneAgentStateSnapshot {
    ws_idx: usize,
    pane_id: crate::layout::PaneId,
    state: crate::detect::AgentState,
    agent_label: Option<String>,
}

fn sound_notify_message(sound: crate::host_term::sound::Sound) -> &'static str {
    match sound {
        crate::host_term::sound::Sound::Done => "agent done",
        crate::host_term::sound::Sound::Request => "agent attention",
    }
}

fn notification_show_result(
    id: String,
    shown: bool,
    reason: api::types::NotificationShowReason,
) -> String {
    serde_json::to_string(&api::types::SuccessResponse {
        id,
        result: api::types::ResponseResult::NotificationShow { shown, reason },
    })
    .unwrap_or_else(|_| "{}".to_string())
}

fn non_empty_body(value: &str) -> Option<String> {
    (!value.is_empty()).then(|| value.to_owned())
}

fn sanitize_notification_text(value: &str, max_chars: usize) -> Option<String> {
    let mut sanitized = String::new();
    let mut previous_space = false;
    for ch in value.chars() {
        let replacement = if ch == '\n' || ch == '\r' || ch == '\t' {
            Some(' ')
        } else if ch.is_control() {
            None
        } else {
            Some(ch)
        };
        let Some(ch) = replacement else {
            continue;
        };
        if ch.is_whitespace() {
            if previous_space {
                continue;
            }
            previous_space = true;
            sanitized.push(' ');
        } else {
            previous_space = false;
            sanitized.push(ch);
        }
        if sanitized.chars().count() >= max_chars {
            break;
        }
    }
    let sanitized = sanitized.trim().to_string();
    (!sanitized.is_empty()).then_some(sanitized)
}

impl HeadlessServer {
    fn pane_effective_state(&self, pane_id: crate::layout::PaneId) -> crate::detect::AgentState {
        self.app
            .state
            .workspaces
            .iter()
            .find_map(|ws| {
                ws.tabs.iter().find_map(|tab| {
                    let pane = tab.panes.get(&pane_id)?;
                    self.app
                        .state
                        .terminals
                        .get(&pane.attached_terminal_id)
                        .map(|terminal| terminal.state)
                })
            })
            .unwrap_or(crate::detect::AgentState::Unknown)
    }

    pub(super) fn capture_pane_agent_states(&self) -> Vec<PaneAgentStateSnapshot> {
        let terminals = &self.app.state.terminals;
        self.app
            .state
            .workspaces
            .iter()
            .enumerate()
            .flat_map(|(ws_idx, ws)| {
                ws.tabs.iter().flat_map(move |tab| {
                    tab.panes.iter().filter_map(move |(&pane_id, pane)| {
                        terminals.get(&pane.attached_terminal_id).map(|terminal| {
                            PaneAgentStateSnapshot {
                                ws_idx,
                                pane_id,
                                state: terminal.state,
                                agent_label: terminal.effective_agent_label().map(str::to_string),
                            }
                        })
                    })
                })
            })
            .collect()
    }

    /// Forwards toast, semantic agent transition, and sound notifications
    /// resulting from an API request that mutated pane state directly.
    pub(super) fn forward_post_api_notifications(
        &mut self,
        toast_before: &Option<crate::app::state::ToastNotification>,
        pane_states_before: &[PaneAgentStateSnapshot],
    ) {
        // Forward new toast state only when a client-local delivery mode is selected.
        // Herdr delivery renders the toast in-frame and must not ask clients to
        // show a terminal or system notification.
        let toast_after = self.app.state.toast.clone();
        let forwarded_toast_from_state =
            if should_forward_toast_to_clients(self.app.state.toast_config.delivery)
                && toast_after.is_some()
                && toast_after != *toast_before
            {
                if let Some(toast) = &toast_after {
                    debug!(
                        title = %toast.title,
                        body = %toast.context,
                        "forwarding toast notification from API request"
                    );
                    self.send_notify_to_foreground_client(
                        toast_notify_kind(self.app.state.toast_config.delivery)
                            .expect("toast forwarding requires a client notification kind"),
                        &toast.title,
                        non_empty_body(&toast.context),
                    );
                    true
                } else {
                    false
                }
            } else {
                false
            };

        // Forward notifications for effective pane state changes that occurred
        // during the API request. Hook authority is already folded into
        // pane.state, so raw hook transitions must not produce separate sounds.
        for before in pane_states_before {
            let pane_after = self.app.state.workspaces.get(before.ws_idx).and_then(|ws| {
                ws.tabs
                    .iter()
                    .find_map(|tab| tab.panes.get(&before.pane_id))
            });

            let Some(pane_after) = pane_after else {
                continue;
            };
            let terminal_id = pane_after.attached_terminal_id.clone();

            let Some(terminal_after) = self.app.state.terminals.get(&terminal_id) else {
                continue;
            };

            let new_state = terminal_after.state;
            if new_state == before.state
                || (new_state == crate::detect::AgentState::Idle
                    && terminal_after.last_agent_completion_seq.is_none())
            {
                continue;
            }

            let is_active_tab = self
                .app
                .state
                .pane_is_in_active_tab(before.ws_idx, before.pane_id);
            let suppress_active_tab_notifications =
                self.active_tab_suppresses_notifications(is_active_tab);

            let agent = terminal_after.effective_known_agent();
            let agent_label = terminal_after.effective_agent_label().map(str::to_string);

            debug!(
                ws_idx = before.ws_idx,
                pane_id = before.pane_id.raw(),
                prev_state = ?before.state,
                new_state = ?new_state,
                agent = ?agent,
                "pane effective state changed during API request, checking notification"
            );
            self.forward_semantic_agent_transition(
                before.ws_idx,
                before.pane_id,
                before.state,
                new_state,
                before.agent_label.as_deref(),
                agent_label.as_deref(),
                agent,
            );

            if !forwarded_toast_from_state
                && self.app.state.toast_config.delay_seconds == 0
                && should_forward_toast_to_clients(self.app.state.toast_config.delivery)
            {
                if let Some(kind) = crate::app::actions::notification_toast_for_state_change(
                    suppress_active_tab_notifications,
                    before.state,
                    new_state,
                ) {
                    if let Some(label) = agent_label.as_deref() {
                        self.forward_state_change_toast(before.ws_idx, before.pane_id, kind, label);
                    }
                }
            }

            self.forward_state_change_sound(
                suppress_active_tab_notifications,
                agent,
                before.state,
                new_state,
            );
        }
    }

    fn forward_state_change_toast(
        &mut self,
        ws_idx: usize,
        pane_id: crate::layout::PaneId,
        kind: crate::app::state::ToastKind,
        agent_label: &str,
    ) {
        let Some(ws) = self.app.state.workspaces.get(ws_idx) else {
            return;
        };
        let event_text = match kind {
            crate::app::state::ToastKind::NeedsAttention => "needs attention",
            crate::app::state::ToastKind::Finished => "finished",
            crate::app::state::ToastKind::Info => "updated",
        };
        let workspace_label =
            ws.display_name_from(&self.app.state.terminals, &self.app.terminal_runtimes);
        let context =
            crate::app::actions::notification_context(ws, &workspace_label, ws_idx, pane_id);
        self.send_notify_to_foreground_client(
            toast_notify_kind(self.app.state.toast_config.delivery)
                .expect("toast forwarding requires a client notification kind"),
            format!("{agent_label} {event_text}"),
            non_empty_body(&context),
        );
    }

    fn forward_state_change_sound(
        &mut self,
        suppress_active_tab_notifications: bool,
        agent: Option<crate::detect::Agent>,
        prev_state: crate::detect::AgentState,
        new_state: crate::detect::AgentState,
    ) {
        if self.app.state.toast_config.delay_seconds == 0 && self.app.state.sound.allows(agent) {
            if let Some(sound) = crate::app::actions::notification_sound_for_state_change(
                suppress_active_tab_notifications,
                prev_state,
                new_state,
            ) {
                self.send_notify_to_foreground_client(
                    protocol::NotifyKind::Sound,
                    sound_notify_message(sound),
                    None,
                );
            }
        }
    }

    fn forward_semantic_agent_notification(
        &mut self,
        update: &crate::app::actions::PaneStateUpdate,
    ) -> bool {
        if update.suppress_completion {
            return false;
        }
        self.forward_semantic_agent_transition(
            update.ws_idx,
            update.pane_id,
            update.previous_state,
            update.state,
            update.previous_agent_label.as_deref(),
            update.agent_label.as_deref(),
            update.known_agent.or(update.previous_known_agent),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_semantic_agent_transition(
        &mut self,
        ws_idx: usize,
        pane_id: crate::layout::PaneId,
        previous_state: crate::detect::AgentState,
        state: crate::detect::AgentState,
        previous_agent_label: Option<&str>,
        agent_label: Option<&str>,
        known_agent: Option<crate::detect::Agent>,
    ) -> bool {
        let Some(kind) =
            crate::app::actions::notification_toast_for_state_change(false, previous_state, state)
        else {
            return false;
        };
        let Some(workspace) = self.app.state.workspaces.get(ws_idx) else {
            return false;
        };
        let Some(tab_idx) = workspace.find_tab_index_for_pane(pane_id) else {
            return false;
        };
        let Some(tab_number) = workspace.public_tab_number(tab_idx) else {
            return false;
        };
        let Some(public_pane_id) = self.app.public_pane_id(ws_idx, pane_id) else {
            return false;
        };
        let Some(agent_label) = agent_label.or(previous_agent_label) else {
            return false;
        };
        let (semantic_kind, event_text, sound) = match kind {
            crate::app::state::ToastKind::NeedsAttention => (
                protocol::SemanticNotificationKind::NeedsAttention,
                "needs attention",
                Some(protocol::SemanticNotificationSound::Request),
            ),
            crate::app::state::ToastKind::Finished => (
                protocol::SemanticNotificationKind::Finished,
                "finished",
                Some(protocol::SemanticNotificationSound::Done),
            ),
            crate::app::state::ToastKind::Info => {
                (protocol::SemanticNotificationKind::Custom, "updated", None)
            }
        };
        let workspace_id = workspace.id.clone();
        let tab_id = crate::workspace::public_tab_id_for_number(&workspace_id, tab_number);
        let workspace_label =
            workspace.display_name_from(&self.app.state.terminals, &self.app.terminal_runtimes);
        let context =
            crate::app::actions::notification_context(workspace, &workspace_label, ws_idx, pane_id);
        let agent = known_agent
            .map(crate::detect::agent_label)
            .map(str::to_owned);
        self.send_to_client_shells(ServerMessage::SemanticNotification(
            protocol::SemanticNotification {
                kind: semantic_kind,
                title: format!("{agent_label} {event_text}"),
                body: non_empty_body(&context),
                sound,
                agent,
                workspace_id: Some(workspace_id),
                tab_id: Some(tab_id),
                pane_id: Some(public_pane_id),
                position: None,
            },
        ))
    }

    fn forward_pane_state_update_notifications_to_clients(
        &mut self,
        update: &crate::app::actions::PaneStateUpdate,
    ) {
        if self.app.state.toast_config.delay_seconds != 0 {
            return;
        }

        let is_active_tab = self
            .app
            .state
            .pane_is_in_active_tab(update.ws_idx, update.pane_id);
        let suppress_active_tab_notifications =
            self.active_tab_suppresses_notifications(is_active_tab);

        if !update.suppress_completion {
            self.forward_state_change_sound(
                suppress_active_tab_notifications,
                update.known_agent,
                update.previous_state,
                update.state,
            );
        }

        if !should_forward_toast_to_clients(self.app.state.toast_config.delivery) {
            return;
        }
        let Some(kind) = crate::app::actions::notification_toast_for_pane_state_update(
            suppress_active_tab_notifications,
            update,
        ) else {
            return;
        };
        let Some(agent_label) = update.agent_label.as_deref() else {
            return;
        };
        self.forward_state_change_toast(update.ws_idx, update.pane_id, kind, agent_label);
    }

    pub(super) fn forward_agent_notification_delivery(
        &mut self,
        delivery: &crate::app::state::AgentNotificationDelivery,
    ) {
        if let Some(sound) = delivery.sound {
            self.send_notify_to_foreground_client(
                protocol::NotifyKind::Sound,
                sound_notify_message(sound),
                None,
            );
        }

        if should_forward_toast_to_clients(self.app.state.toast_config.delivery) {
            if let Some(toast) = &delivery.client_notification {
                self.send_notify_to_foreground_client(
                    toast_notify_kind(self.app.state.toast_config.delivery)
                        .expect("toast forwarding requires a client notification kind"),
                    &toast.title,
                    non_empty_body(&toast.context),
                );
            }
        }
    }

    pub(super) fn send_notify_to_foreground_client(
        &mut self,
        kind: protocol::NotifyKind,
        message: impl Into<String>,
        body: Option<String>,
    ) -> bool {
        self.send_to_foreground_client(ServerMessage::Notify {
            kind,
            message: message.into(),
            body,
        })
    }

    pub(super) fn send_flat_toast_to_foreground_client(
        &mut self,
        kind: protocol::NotifyKind,
        message: impl AsRef<str>,
    ) -> bool {
        let (title, body) = crate::host_term::notify::split_message(message.as_ref());
        self.send_notify_to_foreground_client(kind, title, body.map(str::to_string))
    }

    pub(super) fn handle_notification_show_api(
        &mut self,
        id: String,
        params: api::types::NotificationShowParams,
    ) -> String {
        use api::types::NotificationShowReason;

        let Some(title) = sanitize_notification_text(&params.title, 80) else {
            return serde_json::to_string(&api::types::ErrorResponse {
                id,
                error: api::types::ErrorBody {
                    code: "invalid_params".into(),
                    message: "notification title is empty".into(),
                },
            })
            .unwrap_or_else(|_| "{}".to_string());
        };

        let body = params
            .body
            .as_deref()
            .and_then(|body| sanitize_notification_text(body, 240));
        let has_client_shell = self.clients.values().any(ClientConnection::is_shell_client);
        if !has_client_shell {
            let reason = if self.app.state.toast_config.delivery == config::ToastDelivery::Off {
                NotificationShowReason::Disabled
            } else {
                NotificationShowReason::NoForegroundClient
            };
            return notification_show_result(id, false, reason);
        }
        if self.app.api_notification_rate_limited(Instant::now()) {
            return notification_show_result(id, false, NotificationShowReason::RateLimited);
        }
        let sound = match params.sound {
            api::types::NotificationShowSound::None => None,
            api::types::NotificationShowSound::Done => {
                Some(protocol::SemanticNotificationSound::Done)
            }
            api::types::NotificationShowSound::Request => {
                Some(protocol::SemanticNotificationSound::Request)
            }
        };
        let shown = self.send_to_client_shells(ServerMessage::SemanticNotification(
            protocol::SemanticNotification {
                kind: protocol::SemanticNotificationKind::Custom,
                title,
                body,
                sound,
                agent: None,
                workspace_id: None,
                tab_id: None,
                pane_id: None,
                position: params.position,
            },
        ));
        if shown {
            self.app.mark_api_notification_shown(Instant::now());
        }
        notification_show_result(
            id,
            shown,
            if shown {
                NotificationShowReason::Shown
            } else {
                NotificationShowReason::NoForegroundClient
            },
        )
    }

    /// Unified handler for effective agent state transitions from both
    /// `AppEvent::StateChanged` and `AppEvent::HookStateReported`.
    fn handle_pane_state_event_with_forwarding(
        &mut self,
        ev: AppEvent,
        pane_id: crate::layout::PaneId,
        agent: Option<crate::detect::Agent>,
    ) -> bool {
        let toast_before = self.app.state.toast.clone();
        // Notifications follow effective state changes, not stale or masked reports.
        let prev_state = self.pane_effective_state(pane_id);

        self.sync_foreground_client_state();
        let pane_updates = self.app.handle_internal_event_with_pane_updates(ev);
        let suppress_completion = pane_updates
            .iter()
            .any(|update| update.pane_id == pane_id && update.suppress_completion);
        for update in pane_updates
            .iter()
            .filter(|update| update.pane_id == pane_id)
        {
            self.forward_semantic_agent_notification(update);
        }

        let is_active_tab = self
            .app
            .state
            .active
            .and_then(|ws_idx| self.app.state.workspaces.get(ws_idx))
            .is_some_and(|ws| {
                ws.find_tab_index_for_pane(pane_id)
                    .is_some_and(|tab_idx| ws.active_tab_index() == tab_idx)
            });
        let suppress_active_tab_notifications =
            self.active_tab_suppresses_notifications(is_active_tab);
        let next_state = self.pane_effective_state(pane_id);

        if !suppress_completion {
            self.forward_state_change_sound(
                suppress_active_tab_notifications,
                agent,
                prev_state,
                next_state,
            );
        }

        let toast_msg = if !suppress_completion
            && self.app.state.toast_config.delay_seconds == 0
            && should_forward_toast_to_clients(self.app.state.toast_config.delivery)
        {
            if self.app.state.toast.is_some() && self.app.state.toast != toast_before {
                self.app
                    .state
                    .toast
                    .as_ref()
                    .map(|toast| format!("{}: {}", toast.title, toast.context))
            } else {
                toast_message_from_state_change(
                    &self.app.state,
                    &self.app.terminal_runtimes,
                    pane_id,
                    suppress_active_tab_notifications,
                    prev_state,
                    next_state,
                )
            }
        } else {
            None
        };

        if let Some(msg) = toast_msg {
            self.send_flat_toast_to_foreground_client(
                toast_notify_kind(self.app.state.toast_config.delivery)
                    .expect("toast forwarding requires a client notification kind"),
                msg,
            );
        }

        true
    }

    /// Handles a single internal event with forwarding logic for clipboard,
    /// sound, and toast notifications to connected clients.
    ///
    /// ALL internal events MUST be routed through this method to ensure
    /// clipboard/notify forwarding is never bypassed.
    pub(super) fn handle_internal_event_with_forwarding(&mut self, ev: AppEvent) -> bool {
        if self.host_shutdown_requested() {
            return false;
        }
        match &ev {
            AppEvent::TerminalBell { pane_id, count } => {
                if !self.send_to_foreground_client(ServerMessage::TerminalBell { count: *count }) {
                    debug!(
                        pane = pane_id.raw(),
                        count, "dropped terminal bell without a foreground client"
                    );
                }
                false
            }
            AppEvent::ClipboardWrite { content } => {
                let data = base64::engine::general_purpose::STANDARD.encode(content.as_slice());
                self.send_to_foreground_client(ServerMessage::Clipboard { data });
                false
            }
            AppEvent::StateChanged { pane_id, agent, .. } => {
                let pane_id = *pane_id;
                let agent = *agent;
                self.handle_pane_state_event_with_forwarding(ev, pane_id, agent)
            }
            AppEvent::HookStateReported {
                pane_id,
                agent_label,
                ..
            } => {
                let pane_id = *pane_id;
                let agent = crate::detect::parse_agent_label(agent_label);
                self.handle_pane_state_event_with_forwarding(ev, pane_id, agent)
            }
            AppEvent::PaneDied { pane_id, .. } => {
                let focus_before = self.shell_focus_targets();
                let focused_tabs_before = self.focused_shell_tabs();
                let pane_id_val = *pane_id;
                let terminal_id = self.app.state.workspaces.iter().find_map(|ws| {
                    ws.tabs.iter().find_map(|tab| {
                        tab.panes
                            .get(pane_id)
                            .map(|pane| pane.attached_terminal_id.to_string())
                    })
                });
                if !self
                    .app
                    .pending_expected_runtime_exits
                    .contains_key(&pane_id_val)
                {
                    if let Some(update) = self
                        .app
                        .state
                        .publish_pane_process_exit_if_agent(pane_id_val, false)
                    {
                        self.app.emit_pane_state_update(&update);
                        self.forward_semantic_agent_notification(&update);
                        self.forward_pane_state_update_notifications_to_clients(&update);
                    }
                }

                let pane_updates = self.app.handle_internal_event_with_pane_updates(ev);
                for update in &pane_updates {
                    self.forward_semantic_agent_notification(update);
                    self.forward_pane_state_update_notifications_to_clients(update);
                }
                self.reconcile_client_shell_locations();
                self.finish_shell_location_reconciliation(focus_before, &focused_tabs_before);
                self.reapply_controlled_shell_tab_geometry(false);

                if self.app.find_pane(pane_id_val).is_none() {
                    if let Some(terminal_id) = terminal_id {
                        self.shutdown_terminal_stream_clients(
                            &terminal_id,
                            format!("terminal {terminal_id} exited"),
                        );
                    }
                }

                true
            }
            _ => self.app.handle_internal_event_with_render_impact(ev),
        }
    }

    pub(super) fn drain_internal_events_with_forwarding(&mut self) -> bool {
        self.drain_internal_events_with_forwarding_up_to(crate::app::APP_EVENT_DRAIN_LIMIT)
            .1
    }

    pub(super) fn drain_all_internal_events_with_forwarding(&mut self) -> bool {
        let mut changed = false;
        loop {
            let (had_event, batch_changed) =
                self.drain_internal_events_with_forwarding_up_to(crate::app::APP_EVENT_DRAIN_LIMIT);
            changed |= batch_changed;
            if !had_event || self.should_quit.load(Ordering::Acquire) {
                break;
            }
        }
        changed
    }

    pub(super) fn drain_internal_events_with_forwarding_up_to(
        &mut self,
        limit: usize,
    ) -> (bool, bool) {
        let mut had_event = false;
        let mut changed = false;
        for _ in 0..limit {
            if self.host_shutdown_requested() {
                break;
            }
            let Ok(ev) = self.app.event_rx.try_recv() else {
                break;
            };
            had_event = true;
            changed |= self.handle_internal_event_with_forwarding(ev);
        }
        (had_event, changed)
    }
}
