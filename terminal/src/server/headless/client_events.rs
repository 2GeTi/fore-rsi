//! Client connection protocol dispatch, messaging, teardown, and input routing
//! for [`HeadlessServer`].
//!
//! Owns every [`ServerEvent`] transition, framed message delivery, client
//! teardown release symmetry (held keys/mouse, staged clipboard files, direct
//! attach locks, and outer focus), direct terminal attach/observe sessions,
//! unified client-shell pane/popup input routing, and dormant pane scrolling.

use super::*;

enum ShellTerminalInputRoute {
    Pane {
        workspace_index: usize,
        pane_id: crate::layout::PaneId,
        public_pane_id: String,
    },
    Popup {
        terminal_id: crate::terminal::TerminalId,
        pane_id: crate::layout::PaneId,
        public_terminal_id: String,
    },
}

impl ShellTerminalInputRoute {
    fn pane_id(&self) -> crate::layout::PaneId {
        match self {
            Self::Pane { pane_id, .. } | Self::Popup { pane_id, .. } => *pane_id,
        }
    }

    fn input_target(&self) -> ClientShellInputTarget {
        match self {
            Self::Pane { public_pane_id, .. } => {
                ClientShellInputTarget::Pane(public_pane_id.clone())
            }
            Self::Popup {
                public_terminal_id, ..
            } => ClientShellInputTarget::Popup(public_terminal_id.clone()),
        }
    }

    fn allow_scrollback(&self) -> bool {
        matches!(self, Self::Pane { .. })
    }

    fn resolve_runtime<'a>(
        &self,
        app: &'a app::App,
    ) -> Option<&'a crate::terminal::TerminalRuntime> {
        match self {
            Self::Pane {
                workspace_index,
                pane_id,
                ..
            } => app.state.runtime_for_pane_in_workspace(
                &app.terminal_runtimes,
                *workspace_index,
                *pane_id,
            ),
            Self::Popup { terminal_id, .. } => app.terminal_runtimes.get(terminal_id),
        }
    }

    fn apply_events(
        &self,
        runtime: &crate::terminal::TerminalRuntime,
        events: &[protocol::ClientPaneInputEvent],
    ) -> Result<bool, String> {
        match self {
            Self::Pane { .. } => apply_client_pane_input_events(runtime, events),
            Self::Popup { .. } => apply_client_popup_input_events(runtime, events),
        }
    }

    fn target_label(&self) -> (&'static str, &str) {
        match self {
            Self::Pane { public_pane_id, .. } => ("pane", public_pane_id.as_str()),
            Self::Popup {
                public_terminal_id, ..
            } => ("popup", public_terminal_id.as_str()),
        }
    }
}

impl HeadlessServer {
    /// Accepts pending client connections from the non-blocking Unix listener.
    #[cfg(unix)]
    pub(super) fn accept_client_connections(&mut self) -> io::Result<()> {
        if self.phase.is_handoff_in_progress() {
            return reject_pending_client_connections(self.client_listener.raw_listener());
        }
        accept_pending_client_connections(
            self.client_listener.raw_listener(),
            &mut self.next_client_id,
            &self.should_quit,
            &self.server_event_tx,
        )
    }

    /// Windows named-pipe clients can block in connect unless the server has a
    /// pending blocking accept. The dedicated accept thread handles that path.
    #[cfg(windows)]
    pub(super) fn accept_client_connections(&mut self) -> io::Result<()> {
        Ok(())
    }

    /// Drains a bounded batch of server events from client transport threads.
    pub(super) fn drain_server_events(&mut self) -> bool {
        let mut changed = false;
        for _ in 0..EXTERNAL_EVENT_DRAIN_LIMIT {
            if self.should_quit.load(Ordering::Acquire) {
                break;
            }
            let Ok(ev) = self.server_event_rx.try_recv() else {
                break;
            };
            changed |= self.handle_server_event_with_render_impact(ev) == RenderImpact::Full;
        }
        changed
    }

    /// Closes the event channel during shutdown and notifies late handshakes.
    pub(super) async fn reject_late_client_connections(&mut self) {
        self.server_event_rx.close();
        while let Some(event) = self.server_event_rx.recv().await {
            if let ServerEvent::ClientConnected { writer, .. }
            | ServerEvent::ClientShellConnected { writer, .. } = event
            {
                Self::send_shutdown_to_writer(&writer, "server is shutting down");
            }
        }
    }

    /// Encodes a server message into a length-prefixed frame under `MAX_FRAME_SIZE`.
    pub(super) fn frame_server_message(
        msg: &ServerMessage,
    ) -> Result<Vec<u8>, protocol::FramingError> {
        Self::frame_server_message_with_max(msg, MAX_FRAME_SIZE)
    }

    /// Encodes a server message using an explicit payload cap.
    pub(super) fn frame_server_message_with_max(
        msg: &ServerMessage,
        max_frame_size: usize,
    ) -> Result<Vec<u8>, protocol::FramingError> {
        let mut framed = Vec::new();
        protocol::write_message(&mut framed, msg)?;
        let payload_len = framed.len().saturating_sub(4);
        if payload_len > max_frame_size {
            return Err(protocol::FramingError::Oversized {
                claimed: payload_len,
                max: max_frame_size,
            });
        }
        Ok(framed)
    }

    /// Sends a best-effort `ServerShutdown` frame directly to a client writer.
    pub(super) fn send_shutdown_to_writer(writer: &ClientWriter, reason: impl Into<String>) {
        if let Ok(message) = Self::frame_server_message(&ServerMessage::ServerShutdown {
            reason: Some(reason.into()),
        }) {
            let _ = writer.control.send(message);
        }
    }

    fn broadcast_to_clients(&mut self, msg: ServerMessage, shells_only: bool) -> bool {
        let serialized = match Self::frame_server_message(&msg) {
            Ok(framed) => framed,
            Err(err) => {
                warn!(err = %err, shells_only, "failed to serialize broadcast message");
                return false;
            }
        };

        let mut sent = false;
        let mut broken_clients = Vec::new();
        for (&client_id, client) in &self.clients {
            if shells_only && !matches!(client.mode, ClientConnectionMode::ClientShell) {
                continue;
            }
            let Some(writer) = &client.writer else {
                continue;
            };
            if writer.control.send(serialized.clone()).is_ok() {
                sent = true;
            } else {
                debug!(client_id, "client writer channel closed during broadcast");
                broken_clients.push(client_id);
            }
        }

        for client_id in broken_clients {
            self.remove_client_and_resize_if_needed(client_id);
        }
        sent
    }

    /// Sends a message to all connected clients and removes broken writers.
    pub(super) fn send_to_all_clients(&mut self, msg: ServerMessage) {
        self.broadcast_to_clients(msg, false);
    }

    /// Sends an ephemeral semantic event to every connected client-rendered shell.
    pub(super) fn send_to_client_shells(&mut self, msg: ServerMessage) -> bool {
        self.broadcast_to_clients(msg, true)
    }

    /// Sends a client-local side effect to the foreground client only.
    pub(super) fn send_to_foreground_client(&mut self, msg: ServerMessage) -> bool {
        let Some(client_id) = self.foreground_client_id else {
            return false;
        };
        self.send_to_client(client_id, msg)
    }

    /// Sends a message to a specific client, removing it if the writer closed.
    pub(super) fn send_to_client(&mut self, client_id: u64, msg: ServerMessage) -> bool {
        let serialized = match Self::frame_server_message(&msg) {
            Ok(framed) => framed,
            Err(err) => {
                warn!(client_id, err = %err, "failed to serialize message for client");
                return false;
            }
        };

        if let Some(client) = self.clients.get(&client_id) {
            if let Some(writer) = &client.writer {
                if writer.control.send(serialized).is_err() {
                    debug!(
                        client_id,
                        "client writer channel closed during targeted send"
                    );
                    self.remove_client_and_resize_if_needed(client_id);
                    return false;
                }
            }
            true
        } else {
            false
        }
    }

    /// Removes a client and releases all associated resources symmetrically:
    /// native graphics, held key/mouse presses, staged clipboard files, direct
    /// attach locks, tab geometry control, and outer terminal focus.
    pub(super) fn remove_client(&mut self, client_id: u64) -> bool {
        self.disconnect_native_graphics(client_id);
        let disconnected_focus = self
            .clients
            .get(&client_id)
            .filter(|client| {
                client.is_active_shell_client() && client.outer_terminal_focus == Some(true)
            })
            .and_then(|_| self.shell_focus_target(client_id));
        let should_release_focus = disconnected_focus.as_ref().is_some_and(|target| {
            !self.clients.iter().any(|(&other_id, client)| {
                other_id != client_id
                    && client.is_active_shell_client()
                    && client.outer_terminal_focus == Some(true)
                    && self.shell_tab_id_for_client(other_id).as_deref()
                        == Some(target.tab_id.as_str())
            })
        });
        let was_foreground = self.foreground_client_id == Some(client_id);
        let removed = self.clients.remove(&client_id);
        self.tab_geometry_controllers
            .retain(|_, controller_id| *controller_id != client_id);
        if let Some(mut removed) = removed {
            let held_inputs = removed.drain_shell_held_inputs();
            self.release_client_shell_inputs(client_id, held_inputs);
            crate::server::clipboard_image::remove_files(removed.staged_clipboard_files);
            if let ClientConnectionMode::TerminalAttach { terminal_id } = removed.mode {
                self.terminal_attach_owners.remove(&terminal_id);
                if let Some(terminal_id) = self.terminal_id_by_string(&terminal_id) {
                    self.app
                        .state
                        .direct_attach_resize_locks
                        .remove(&terminal_id);
                }
            }
        }
        if should_release_focus {
            if let Some(target) = disconnected_focus.as_ref() {
                self.send_shell_focus_target(target, crate::ghostty::FocusEvent::Lost);
            }
        }
        if was_foreground {
            self.promote_latest_remaining_client()
        } else {
            self.sync_viewed_pane_state();
            false
        }
    }

    pub(super) fn release_client_shell_inputs(
        &mut self,
        client_id: u64,
        held_inputs: Vec<crate::server::client_io::clients::ClientShellHeldInput>,
    ) {
        for held in held_inputs {
            let result = match held.target {
                ClientShellInputTarget::Pane(pane_id) => {
                    let Some((workspace_index, runtime_pane_id)) = self.app.parse_pane_id(&pane_id)
                    else {
                        continue;
                    };
                    let Some(runtime) = self.app.state.runtime_for_pane_in_workspace(
                        &self.app.terminal_runtimes,
                        workspace_index,
                        runtime_pane_id,
                    ) else {
                        continue;
                    };
                    apply_client_pane_input_events(runtime, &[held.release])
                }
                ClientShellInputTarget::Popup(terminal_id) => {
                    let Some(runtime) = self.runtime_for_terminal_id_string(&terminal_id) else {
                        continue;
                    };
                    apply_client_popup_input_events(runtime, &[held.release])
                }
            };
            if let Err(err) = result {
                warn!(client_id, err = %err, "client shell teardown release failed");
            }
        }
    }

    pub(super) fn remove_client_and_resize_if_needed(&mut self, client_id: u64) {
        let restore_shell_controller = self.clients.get(&client_id).and_then(|client| {
            let ClientConnectionMode::TerminalAttach { terminal_id } = &client.mode else {
                return None;
            };
            self.shell_geometry_controller_for_terminal(terminal_id)
        });
        self.remove_client(client_id);
        if let Some((controller_id, target)) = restore_shell_controller {
            self.restore_shell_tab_geometry(controller_id, target);
        } else {
            self.resize_tabs_for_only_shell_client(true);
        }
    }

    pub(super) fn shutdown_terminal_stream_clients(&mut self, terminal_id: &str, reason: String) {
        let client_ids = terminal_stream_client_ids(&self.clients, terminal_id);

        for client_id in client_ids {
            self.send_to_client(
                client_id,
                ServerMessage::ServerShutdown {
                    reason: Some(reason.clone()),
                },
            );
            self.remove_client_and_resize_if_needed(client_id);
        }
    }

    fn send_terminal_stream_detach_shutdown(&mut self, client_id: u64) {
        if matches!(
            self.clients.get(&client_id).map(|client| &client.mode),
            Some(
                ClientConnectionMode::TerminalAttach { .. }
                    | ClientConnectionMode::TerminalObserve { .. }
            )
        ) {
            self.send_to_client(
                client_id,
                ServerMessage::ServerShutdown {
                    reason: Some("detached".to_owned()),
                },
            );
        }
    }

    #[cfg(unix)]
    pub(super) fn disconnect_all_clients_for_handoff(&mut self) {
        let client_ids = self.clients.keys().copied().collect::<Vec<_>>();
        for client_id in client_ids {
            self.send_to_client(
                client_id,
                ServerMessage::ServerShutdown {
                    reason: Some(
                        "live update in progress; reconnect after handoff completes".to_owned(),
                    ),
                },
            );
            if let Some(client) = self.clients.get_mut(&client_id) {
                client.writer = None;
            }
            let _ = self.remove_client(client_id);
        }
        self.foreground_client_id = None;
        self.sync_foreground_client_state();
        self.resize_shared_runtime_to_effective_size();
    }

    pub(super) fn terminal_id_by_string(
        &self,
        terminal_id: &str,
    ) -> Option<crate::terminal::TerminalId> {
        self.app
            .state
            .terminals
            .keys()
            .find(|id| id.to_string() == terminal_id)
            .cloned()
    }

    pub(super) fn runtime_for_terminal_id_string(
        &self,
        terminal_id: &str,
    ) -> Option<&crate::terminal::TerminalRuntime> {
        let terminal_id = self.terminal_id_by_string(terminal_id)?;
        self.app.terminal_runtimes.get(&terminal_id)
    }

    fn resolve_terminal_target_id_string(&self, target: &str) -> Option<String> {
        if self.terminal_id_by_string(target).is_some() {
            return Some(target.to_owned());
        }
        self.app
            .resolve_terminal_target(target)
            .ok()
            .map(|resolved| resolved.terminal_id)
    }

    fn client_is_pending_terminal_mode(&self, client_id: u64) -> bool {
        self.clients
            .get(&client_id)
            .is_some_and(|client| matches!(client.mode, ClientConnectionMode::TerminalPending))
    }

    fn reject_terminal_client(&mut self, client_id: u64, reason: String) {
        self.send_to_client(
            client_id,
            ServerMessage::ServerShutdown {
                reason: Some(reason),
            },
        );
        self.remove_client_and_resize_if_needed(client_id);
    }

    fn resolve_terminal_session_target(
        &mut self,
        client_id: u64,
        target: &str,
        action: &str,
    ) -> Option<String> {
        if !self.client_is_pending_terminal_mode(client_id) {
            self.reject_terminal_client(
                client_id,
                format!(
                    "terminal session {action} failed: connection is not pending terminal session"
                ),
            );
            return None;
        }

        let Some(terminal_id) = self.resolve_terminal_target_id_string(target) else {
            self.reject_terminal_client(
                client_id,
                format!("terminal session {action} failed: terminal target {target} not found"),
            );
            return None;
        };

        Some(terminal_id)
    }

    fn transition_client_to_terminal_stream(
        &mut self,
        client_id: u64,
        mode: ClientConnectionMode,
    ) -> Option<((u16, u16), crate::kitty_graphics::HostCellSize)> {
        let stamp = self.allocate_activity_stamp();
        let client = self.clients.get_mut(&client_id)?;
        let geometry = (client.terminal_size, client.cell_size);
        client.mode = mode;
        client.render_state.reset_baseline();
        client.last_activity = stamp;
        if self.foreground_client_id == Some(client_id) {
            self.promote_latest_remaining_client();
        }
        Some(geometry)
    }

    fn observe_terminal_client(&mut self, client_id: u64, target: String) -> bool {
        let Some(terminal_id) = self.resolve_terminal_session_target(client_id, &target, "observe")
        else {
            return false;
        };

        let Some(((cols, rows), _)) = self.transition_client_to_terminal_stream(
            client_id,
            ClientConnectionMode::TerminalObserve {
                terminal_id: terminal_id.clone(),
            },
        ) else {
            return false;
        };

        info!(client_id, cols, rows, terminal_id = %terminal_id, "terminal observe client connected");
        true
    }

    fn control_terminal_client(&mut self, client_id: u64, target: String, takeover: bool) -> bool {
        let Some(terminal_id) = self.resolve_terminal_session_target(client_id, &target, "control")
        else {
            return false;
        };

        self.attach_terminal_client(client_id, terminal_id, takeover)
    }

    fn attach_terminal_client(
        &mut self,
        client_id: u64,
        terminal_id: String,
        takeover: bool,
    ) -> bool {
        if !self.client_is_pending_terminal_mode(client_id) {
            self.reject_terminal_client(
                client_id,
                "terminal attach failed: connection is not pending terminal attach".to_owned(),
            );
            return false;
        }

        let Some(real_terminal_id) = self.terminal_id_by_string(&terminal_id) else {
            self.reject_terminal_client(
                client_id,
                format!("terminal attach failed: terminal {terminal_id} not found"),
            );
            return false;
        };

        if self
            .pending_alt_screen_reads
            .iter()
            .any(|pending| pending.terminal_id == real_terminal_id)
        {
            self.reject_terminal_client(
                client_id,
                format!(
                    "terminal attach failed: terminal {terminal_id} has a read in progress; retry"
                ),
            );
            return false;
        }

        if let Some(existing_owner) = self.terminal_attach_owners.get(&terminal_id).copied() {
            if existing_owner != client_id && !takeover {
                self.reject_terminal_client(
                    client_id,
                    format!(
                        "terminal attach failed: terminal {terminal_id} already has an attached client; retry with --takeover"
                    ),
                );
                return false;
            }
            if existing_owner != client_id {
                self.reject_terminal_client(
                    existing_owner,
                    "terminal attach taken over".to_owned(),
                );
            }
        }

        let Some(((cols, rows), cell_size)) = self.transition_client_to_terminal_stream(
            client_id,
            ClientConnectionMode::TerminalAttach {
                terminal_id: terminal_id.clone(),
            },
        ) else {
            return false;
        };

        info!(client_id, cols, rows, terminal_id = %terminal_id, "terminal attach client connected");
        self.terminal_attach_owners
            .insert(terminal_id.clone(), client_id);
        self.app
            .state
            .direct_attach_resize_locks
            .insert(real_terminal_id.clone());
        self.app
            .start_pending_agent_resume_for_terminal(&real_terminal_id, rows, cols, true);
        if let Some(runtime) = self.app.terminal_runtimes.get(&real_terminal_id) {
            runtime.resize(rows, cols, cell_size.width_px, cell_size.height_px);
        }
        true
    }

    fn handle_terminal_attach_scroll(
        &mut self,
        client_id: u64,
        source: AttachScrollSource,
        direction: AttachScrollDirection,
        lines: u16,
        column: Option<u16>,
        row: Option<u16>,
        modifiers: u8,
    ) -> bool {
        let Some(ClientConnection {
            mode: ClientConnectionMode::TerminalAttach { terminal_id },
            ..
        }) = self.clients.get(&client_id)
        else {
            return false;
        };
        let Some(runtime) = self.runtime_for_terminal_id_string(terminal_id) else {
            return false;
        };

        if let Err(err) =
            apply_terminal_attach_scroll(runtime, source, direction, lines, column, row, modifiers)
        {
            warn!(client_id, terminal_id = %terminal_id, err = %err, "terminal attach scroll failed");
        }
        true
    }

    fn handle_terminal_attach_mouse(
        &mut self,
        client_id: u64,
        kind: protocol::ClientMouseKind,
        position: protocol::ClientMousePosition,
        geometry: Option<protocol::ClientMouseGeometry>,
        modifiers: u8,
        lines: u16,
    ) -> bool {
        let Some(client) = self.clients.get(&client_id) else {
            return false;
        };
        let ClientConnectionMode::TerminalAttach { terminal_id } = &client.mode else {
            return false;
        };
        let terminal_id = terminal_id.clone();
        let terminal_size = client.terminal_size;
        let cell_size = client.cell_size;
        let pixel_mouse = client.pixel_mouse;
        let host_sgr_pixels_active = client.host_sgr_pixels_active == Some(true);
        let Some(runtime) = self.runtime_for_terminal_id_string(&terminal_id) else {
            return false;
        };
        let Some(position) = terminal_attach_mouse_position(
            runtime,
            terminal_size,
            cell_size,
            pixel_mouse,
            host_sgr_pixels_active,
            position,
            geometry,
        ) else {
            return false;
        };
        let event = protocol::ClientPaneInputEvent::Mouse {
            kind,
            position,
            geometry: None,
            modifiers,
            lines: lines.max(1),
        };
        if let Err(err) = apply_client_pane_input_events(runtime, &[event]) {
            warn!(client_id, terminal_id = %terminal_id, err = %err, "terminal attach mouse input failed");
        }
        true
    }

    fn client_clipboard_image_target_is_valid(
        &self,
        client_id: u64,
        target: &protocol::ClientClipboardImageTarget,
    ) -> bool {
        match target {
            protocol::ClientClipboardImageTarget::DirectTerminal => {
                self.clients.get(&client_id).is_some_and(|client| {
                    matches!(client.mode, ClientConnectionMode::TerminalAttach { .. })
                })
            }
            protocol::ClientClipboardImageTarget::Pane(pane_id) => {
                self.phase.is_running()
                    && self.app.state.popup_pane.is_none()
                    && self
                        .clients
                        .get(&client_id)
                        .is_some_and(ClientConnection::is_active_shell_client)
                    && self.app.parse_pane_id(pane_id).is_some()
            }
            protocol::ClientClipboardImageTarget::Popup(terminal_id) => {
                self.phase.is_running()
                    && self
                        .clients
                        .get(&client_id)
                        .is_some_and(ClientConnection::is_active_shell_client)
                    && self
                        .app
                        .state
                        .popup_pane
                        .as_ref()
                        .is_some_and(|popup| popup.terminal_id.as_str() == terminal_id)
            }
        }
    }

    fn stage_client_clipboard_image(
        &self,
        client_id: u64,
        extension: &str,
        data: &[u8],
    ) -> std::io::Result<crate::server::clipboard_image::StagedClipboardImage> {
        let staged = crate::server::clipboard_image::stage(client_id, extension, data)?;
        info!(client_id, bytes = data.len(), path = %staged.paste_text, "staged client clipboard image");
        Ok(staged)
    }

    pub(super) fn paste_client_clipboard_image_path(
        &mut self,
        client_id: u64,
        target: protocol::ClientClipboardImageTarget,
        path: String,
    ) -> bool {
        if let protocol::ClientClipboardImageTarget::DirectTerminal = target {
            let Some(ClientConnection {
                mode: ClientConnectionMode::TerminalAttach { terminal_id },
                ..
            }) = self.clients.get(&client_id)
            else {
                return false;
            };
            if let Some(runtime) = self.runtime_for_terminal_id_string(terminal_id) {
                let payload = paste_payload_for_runtime(runtime, &path);
                if let Err(err) = runtime.try_send_bytes(Bytes::from(payload)) {
                    warn!(client_id, terminal_id = %terminal_id, err = %err, "terminal attach clipboard image paste failed");
                }
            }
            return true;
        }

        if !self.phase.is_running()
            || !self
                .clients
                .get(&client_id)
                .is_some_and(ClientConnection::is_active_shell_client)
        {
            return false;
        }
        let route = match target {
            protocol::ClientClipboardImageTarget::Pane(pane_id) => {
                let Some((workspace_index, runtime_pane_id)) = self.app.parse_pane_id(&pane_id)
                else {
                    return false;
                };
                let popup_blocks_input = self.app.state.popup_pane.is_some()
                    && self.popup_owner_tab_id == self.shell_tab_id_for_client(client_id);
                if popup_blocks_input
                    || !self.shell_client_views_pane(client_id, workspace_index, runtime_pane_id)
                {
                    return false;
                }
                ShellTerminalInputRoute::Pane {
                    workspace_index,
                    pane_id: runtime_pane_id,
                    public_pane_id: pane_id,
                }
            }
            protocol::ClientClipboardImageTarget::Popup(terminal_id) => {
                let Some((popup_terminal_id, popup_pane_id)) = self
                    .app
                    .state
                    .popup_pane
                    .as_ref()
                    .map(|popup| (popup.terminal_id.clone(), popup.pane_id))
                else {
                    return false;
                };
                if popup_terminal_id.as_str() != terminal_id
                    || self.popup_owner_tab_id != self.shell_tab_id_for_client(client_id)
                {
                    return false;
                }
                ShellTerminalInputRoute::Popup {
                    terminal_id: popup_terminal_id,
                    pane_id: popup_pane_id,
                    public_terminal_id: terminal_id,
                }
            }
            protocol::ClientClipboardImageTarget::DirectTerminal => unreachable!(),
        };

        let foreground_changed = self.promote_client_to_foreground(client_id);
        let geometry_changed = self.claim_shell_tab_geometry(client_id, false);
        let Some(runtime) = route.resolve_runtime(&self.app) else {
            return foreground_changed | geometry_changed;
        };
        if let Err(err) =
            route.apply_events(runtime, &[protocol::ClientPaneInputEvent::Paste(path)])
        {
            let (kind, target) = route.target_label();
            warn!(client_id, kind, target, err = %err, "client shell clipboard image paste failed");
        }
        true
    }

    fn apply_dormant_pane_scroll_events(
        &mut self,
        client_id: u64,
        workspace_index: usize,
        runtime_pane_id: crate::layout::PaneId,
        public_pane_id: &str,
        events: &[protocol::ClientPaneInputEvent],
    ) -> bool {
        let Some(terminal_id) = self
            .app
            .state
            .workspaces
            .get(workspace_index)
            .and_then(|ws| ws.pane_state(runtime_pane_id))
            .map(|pane| pane.attached_terminal_id.clone())
        else {
            return false;
        };
        let pane_scrollbars = self.app.state.pane_scrollbars;
        let client_pane_area = self.clients.get(&client_id).and_then(|client| {
            client
                .render_state
                .last_pane_surface()
                .and_then(|surface| {
                    surface
                        .panes
                        .iter()
                        .find(|pane| pane.pane_id == public_pane_id)
                        .map(|pane| {
                            Rect::new(
                                pane.inner_rect.x,
                                pane.inner_rect.y,
                                pane.inner_rect
                                    .width
                                    .saturating_add(u16::from(pane.scrollbar_rect.is_some())),
                                pane.inner_rect.height,
                            )
                        })
                })
                .or_else(|| {
                    let (cols, rows) = client.terminal_size;
                    Some(Rect::new(0, 0, cols.max(1), rows.max(1)))
                })
        });
        let Some(terminal) = self
            .app
            .state
            .terminals
            .get_mut(&terminal_id)
            .filter(|t| t.dormant && t.effective_dormant_text().is_some())
        else {
            return false;
        };
        let pane_area = client_pane_area
            .or_else(|| terminal.dormant_inner_rect())
            .unwrap_or_else(|| Rect::new(0, 0, 80, 24));
        let mut mutated = false;
        for event in events {
            let Some(raw) = terminal.effective_dormant_text().map(str::to_owned) else {
                break;
            };
            let (active_inner_rect, _, metrics) = crate::ui::dormant_pane_layout_and_metrics(
                &raw,
                pane_area,
                pane_scrollbars,
                terminal.dormant_scroll_offset,
            );
            let max_offset = metrics.max_offset_from_bottom;
            let page_step = metrics.viewport_rows.saturating_sub(1).max(1);
            let mut next = metrics.offset_from_bottom;
            match event {
                protocol::ClientPaneInputEvent::Mouse {
                    kind,
                    position,
                    lines,
                    ..
                } => match kind {
                    protocol::ClientMouseKind::ScrollUp => {
                        next = next
                            .saturating_add(usize::from((*lines).max(1)))
                            .min(max_offset);
                    }
                    protocol::ClientMouseKind::ScrollDown => {
                        next = next.saturating_sub(usize::from((*lines).max(1)));
                    }
                    protocol::ClientMouseKind::Up(protocol::ClientMouseButton::Left) => {
                        let click_row = match position {
                            protocol::ClientMousePosition::Cell { row, .. }
                            | protocol::ClientMousePosition::Pixels { row, .. } => *row,
                        };
                        let old_scroll_top = max_offset.saturating_sub(next);
                        if let Some(line_idx) = crate::ui::dormant_logical_line_at_viewport_row(
                            &raw,
                            active_inner_rect,
                            next,
                            click_row,
                        ) {
                            if let Some(fold_id) = terminal.dormant_fold_id_at_line(line_idx) {
                                if terminal.toggle_dormant_fold(fold_id) {
                                    preserve_scroll_top_after_fold_toggle(
                                        terminal,
                                        pane_area,
                                        pane_scrollbars,
                                        old_scroll_top,
                                    );
                                    mutated = true;
                                }
                            }
                        }
                        continue;
                    }
                    _ => {}
                },
                _ => {
                    if let crate::input::raw_input::RawInputEvent::Key(key) =
                        event.to_raw_input_event()
                    {
                        let key_event = key.as_key_event();
                        if (key_event.modifiers.is_empty()
                            || key_event.modifiers == crossterm::event::KeyModifiers::SHIFT)
                            && matches!(
                                key_event.kind,
                                crossterm::event::KeyEventKind::Press
                                    | crossterm::event::KeyEventKind::Repeat
                            )
                        {
                            match key_event.code {
                                crossterm::event::KeyCode::PageUp
                                | crossterm::event::KeyCode::Char('u' | 'U') => {
                                    next = next.saturating_add(page_step).min(max_offset);
                                }
                                crossterm::event::KeyCode::PageDown
                                | crossterm::event::KeyCode::Char('d' | 'D') => {
                                    next = next.saturating_sub(page_step);
                                }
                                crossterm::event::KeyCode::Up
                                | crossterm::event::KeyCode::Char('k' | 'K') => {
                                    next = next.saturating_add(1).min(max_offset);
                                }
                                crossterm::event::KeyCode::Down
                                | crossterm::event::KeyCode::Char('j' | 'J') => {
                                    next = next.saturating_sub(1);
                                }
                                crossterm::event::KeyCode::Home
                                | crossterm::event::KeyCode::Char('g') => {
                                    if terminal.expand_all_dormant_history() {
                                        mutated = true;
                                    }
                                    if let Some(full_raw) = terminal.effective_dormant_text() {
                                        let (_, _, full_metrics) =
                                            crate::ui::dormant_pane_layout_and_metrics(
                                                full_raw,
                                                pane_area,
                                                pane_scrollbars,
                                                terminal.dormant_scroll_offset,
                                            );
                                        next = full_metrics.max_offset_from_bottom;
                                    } else {
                                        next = max_offset;
                                    }
                                }
                                crossterm::event::KeyCode::End
                                | crossterm::event::KeyCode::Char('G') => {
                                    next = 0;
                                }
                                crossterm::event::KeyCode::Tab
                                | crossterm::event::KeyCode::BackTab
                                | crossterm::event::KeyCode::Char(']' | '[') => {
                                    let forward = matches!(
                                        key_event.code,
                                        crossterm::event::KeyCode::Tab
                                            | crossterm::event::KeyCode::Char(']')
                                    ) && !key_event
                                        .modifiers
                                        .contains(crossterm::event::KeyModifiers::SHIFT);
                                    let visible = crate::ui::dormant_visible_line_range(
                                        &raw,
                                        active_inner_rect,
                                        next,
                                    );
                                    if let Some(target_line) =
                                        terminal.step_dormant_active_fold(forward, visible.clone())
                                    {
                                        if !visible.contains(&target_line) {
                                            if let Some(new_raw) = terminal.effective_dormant_text()
                                            {
                                                next = crate::ui::dormant_scroll_offset_for_line(
                                                    new_raw,
                                                    pane_area,
                                                    pane_scrollbars,
                                                    target_line,
                                                );
                                                terminal.dormant_scroll_offset = next;
                                            }
                                        }
                                        mutated = true;
                                    }
                                    continue;
                                }
                                crossterm::event::KeyCode::Char('e' | 'E') => {
                                    let old_scroll_top = max_offset.saturating_sub(next);
                                    if terminal.toggle_all_dormant_folds() {
                                        preserve_scroll_top_after_fold_toggle(
                                            terminal,
                                            pane_area,
                                            pane_scrollbars,
                                            old_scroll_top,
                                        );
                                        mutated = true;
                                    }
                                    continue;
                                }
                                crossterm::event::KeyCode::Enter
                                | crossterm::event::KeyCode::Char(' ') => {
                                    let old_scroll_top = max_offset.saturating_sub(next);
                                    let visible = crate::ui::dormant_visible_line_range(
                                        &raw,
                                        active_inner_rect,
                                        next,
                                    );
                                    let target_fold = terminal
                                        .dormant_active_fold
                                        .filter(|active_id| {
                                            visible.clone().any(|idx| {
                                                terminal.dormant_fold_id_at_line(idx)
                                                    == Some(*active_id)
                                            })
                                        })
                                        .or_else(|| {
                                            visible.into_iter().rev().find_map(|idx| {
                                                terminal.dormant_fold_id_at_line(idx)
                                            })
                                        });
                                    if let Some(fold_id) = target_fold {
                                        if terminal.toggle_dormant_fold(fold_id) {
                                            preserve_scroll_top_after_fold_toggle(
                                                terminal,
                                                pane_area,
                                                pane_scrollbars,
                                                old_scroll_top,
                                            );
                                            mutated = true;
                                        }
                                    }
                                    continue;
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
            if next != terminal.dormant_scroll_offset {
                terminal.dormant_scroll_offset = next;
                terminal.revision = terminal.revision.saturating_add(1);
                mutated = true;
            }
            if terminal.maybe_expand_dormant_history(next, max_offset, metrics.viewport_rows) {
                mutated = true;
            }
        }
        if mutated {
            self.app.render_dirty.request_generic();
            self.app.render_notify.notify_one();
        }
        mutated
    }

    fn register_client_shell(&mut self, client_id: u64, mut connection: ClientConnection) -> bool {
        let first_app_client = self.app_client_count() == 0;
        let surface_active = connection.shell_surface_active;
        connection.shell_projection_revision = 1;
        let config_diagnostic = if connection.shell_uses_endpoint_keybindings {
            self.server_config_diagnostic.as_deref()
        } else {
            self.server_config_diagnostic_without_keybindings.as_deref()
        };
        let (seed_snapshot, completion_projection) = client_shell_snapshot(
            &self.app,
            &self.client_shell_boot_id,
            connection.shell_projection_revision,
            config_diagnostic,
            None,
        );
        let location =
            crate::server::client_io::clients::ClientShellLocation::from_snapshot(&seed_snapshot);
        let agent_view = self.app.state.agent_view_override.clone();
        let projection_message = match agent_view.as_ref() {
            Some(view) => match crate::protocol::endpoint::agent_view_projection_message(
                &seed_snapshot.boot_id,
                seed_snapshot.revision,
                Some(view),
            ) {
                Ok(message) => Some(message),
                Err(err) => {
                    warn!(client_id, err = %err, "failed to encode endpoint agent view");
                    return false;
                }
            },
            None => None,
        };
        let snapshot_message = match crate::protocol::endpoint::snapshot_message(&seed_snapshot) {
            Ok(message) => message,
            Err(err) => {
                warn!(client_id, err = %err, "failed to encode endpoint snapshot");
                return false;
            }
        };
        let completion_message =
            match crate::protocol::endpoint::agent_completions_message(&completion_projection) {
                Ok(message) => message,
                Err(err) => {
                    warn!(client_id, err = %err, "failed to encode agent completions");
                    return false;
                }
            };
        connection.shell_location = Some(location);
        connection.shell_snapshot = Some(seed_snapshot);
        connection.shell_agent_completions = Some(completion_projection);
        connection.shell_agent_view = agent_view;
        self.clients.insert(client_id, connection);
        if self.app.state.popup_pane.is_some() && self.popup_owner_tab_id.is_none() {
            self.popup_owner_tab_id = self.shell_tab_id_for_client(client_id);
        }
        if let Some(message) = projection_message {
            self.send_to_client(client_id, message);
        }
        self.send_to_client(client_id, completion_message);
        self.send_to_client(client_id, snapshot_message);
        if surface_active {
            self.foreground_client_id = Some(client_id);
        }
        if first_app_client {
            self.app.mark_git_status_refresh_due(Instant::now());
        }
        self.sync_foreground_client_state();
        self.claim_unowned_shell_tab_geometry(client_id, true);
        self.nudge_handoff_panes_on_first_client_attach();
        true
    }

    fn handle_direct_terminal_resize(
        &mut self,
        client_id: u64,
        cols: u16,
        rows: u16,
        cell_width_px: u32,
        cell_height_px: u32,
        pixel_mouse: bool,
    ) -> bool {
        info!(
            client_id,
            cols, rows, cell_width_px, cell_height_px, pixel_mouse, "client resize"
        );
        let observed = crate::kitty_graphics::HostCellSize {
            width_px: cell_width_px,
            height_px: cell_height_px,
        };
        let pixel_mouse = pixel_mouse && observed.is_known();
        let Some(client) = self.clients.get_mut(&client_id) else {
            return false;
        };
        let attached_terminal = match &client.mode {
            ClientConnectionMode::TerminalAttach { terminal_id } => Some(terminal_id.clone()),
            ClientConnectionMode::TerminalObserve { .. }
            | ClientConnectionMode::TerminalPending => None,
            ClientConnectionMode::ClientShell => return false,
        };
        client.terminal_size = (cols, rows);
        client.cell_size = observed;
        client.pixel_mouse = pixel_mouse;
        client.render_state.request_repaint();
        if let Some(terminal_id) = attached_terminal {
            if let Some(runtime) = self.runtime_for_terminal_id_string(&terminal_id) {
                runtime.resize(rows, cols, observed.width_px, observed.height_px);
            }
        }
        true
    }

    fn handle_client_shell_resize(
        &mut self,
        client_id: u64,
        surface_cols: u16,
        surface_rows: u16,
        cell_width_px: u32,
        cell_height_px: u32,
        pixel_mouse: bool,
    ) -> bool {
        let Some(client) = self.clients.get_mut(&client_id) else {
            return false;
        };
        if !matches!(client.mode, ClientConnectionMode::ClientShell) {
            return false;
        }
        client.terminal_size = (surface_cols, surface_rows);
        let observed = crate::kitty_graphics::HostCellSize {
            width_px: cell_width_px,
            height_px: cell_height_px,
        };
        if observed.is_known() {
            client.cell_size = observed;
        }
        client.pixel_mouse = pixel_mouse && observed.is_known();
        if !client.shell_surface_active {
            return false;
        }
        client.request_repaint();
        self.promote_client_to_foreground(client_id);
        self.resize_shell_tab_if_controller(client_id, true);
        true
    }

    fn handle_client_shell_focus(&mut self, client_id: u64, focused: bool) -> bool {
        let Some(client) = self.clients.get(&client_id) else {
            return false;
        };
        if !client.is_active_shell_client() || client.outer_terminal_focus == Some(focused) {
            return false;
        }
        let tab_id = self.shell_tab_id_for_client(client_id);
        let another_focused_viewer = self.clients.iter().any(|(&other_id, client)| {
            other_id != client_id
                && client.is_active_shell_client()
                && client.outer_terminal_focus == Some(true)
                && self.shell_tab_id_for_client(other_id) == tab_id
        });
        if let Some(client) = self.clients.get_mut(&client_id) {
            client.outer_terminal_focus = Some(focused);
        }
        if focused {
            self.promote_client_to_foreground(client_id);
            self.claim_shell_tab_geometry(client_id, false);
            if !another_focused_viewer {
                if let Some(target) = self.shell_focus_target(client_id) {
                    self.send_shell_focus_target(&target, crate::ghostty::FocusEvent::Gained);
                }
            }
        } else {
            if self.foreground_client_id == Some(client_id) {
                self.app.state.outer_terminal_focus = Some(false);
            }
            if !another_focused_viewer {
                if let Some(target) = self.shell_focus_target(client_id) {
                    self.send_shell_focus_target(&target, crate::ghostty::FocusEvent::Lost);
                }
            }
        }
        true
    }

    fn handle_client_shell_pane_input(
        &mut self,
        client_id: u64,
        pane_id: String,
        events: Vec<protocol::ClientPaneInputEvent>,
    ) -> bool {
        if !self
            .clients
            .get(&client_id)
            .is_some_and(ClientConnection::is_active_shell_client)
        {
            return false;
        }
        let Some((workspace_index, runtime_pane_id)) = self.app.parse_pane_id(&pane_id) else {
            return false;
        };
        let popup_blocks_input = self.app.state.popup_pane.is_some()
            && self.popup_owner_tab_id == self.shell_tab_id_for_client(client_id);
        let blocked = popup_blocks_input
            || !self.shell_client_views_pane(client_id, workspace_index, runtime_pane_id);
        if self
            .app
            .state
            .runtime_for_pane_in_workspace(
                &self.app.terminal_runtimes,
                workspace_index,
                runtime_pane_id,
            )
            .is_none()
        {
            if blocked {
                return false;
            }
            let interaction = client_pane_input_has_interaction(&events);
            let foreground_changed = interaction && self.promote_client_to_foreground(client_id);
            let geometry_changed = interaction && self.claim_shell_tab_geometry(client_id, false);
            let scroll_changed = self.apply_dormant_pane_scroll_events(
                client_id,
                workspace_index,
                runtime_pane_id,
                &pane_id,
                &events,
            );
            return foreground_changed | geometry_changed || scroll_changed;
        }

        let route = ShellTerminalInputRoute::Pane {
            workspace_index,
            pane_id: runtime_pane_id,
            public_pane_id: pane_id,
        };
        self.route_client_shell_terminal_input(client_id, route, blocked, events)
    }

    fn handle_client_shell_popup_input(
        &mut self,
        client_id: u64,
        terminal_id: String,
        events: Vec<protocol::ClientPaneInputEvent>,
    ) -> bool {
        if !self
            .clients
            .get(&client_id)
            .is_some_and(ClientConnection::is_active_shell_client)
        {
            return false;
        }
        let Some((popup_terminal_id, popup_pane_id)) = self
            .app
            .state
            .popup_pane
            .as_ref()
            .map(|popup| (popup.terminal_id.clone(), popup.pane_id))
        else {
            return false;
        };
        if popup_terminal_id.as_str() != terminal_id {
            return false;
        }
        let blocked = self.popup_owner_tab_id != self.shell_tab_id_for_client(client_id);
        let route = ShellTerminalInputRoute::Popup {
            terminal_id: popup_terminal_id,
            pane_id: popup_pane_id,
            public_terminal_id: terminal_id,
        };
        self.route_client_shell_terminal_input(client_id, route, blocked, events)
    }

    /// Unified input path for live client-shell panes and popup terminals.
    ///
    /// When `blocked` is true (popup covers pane, client switched tabs, or
    /// another tab owns the popup), only press-release events are forwarded so
    /// held keys/buttons never stick in the PTY.
    fn route_client_shell_terminal_input(
        &mut self,
        client_id: u64,
        route: ShellTerminalInputRoute,
        blocked: bool,
        mut events: Vec<protocol::ClientPaneInputEvent>,
    ) -> bool {
        let pixel_mouse = self.clients.get(&client_id).is_some_and(|client| {
            client.pixel_mouse && client.host_sgr_pixels_active == Some(true)
        });
        let Some(runtime) = route.resolve_runtime(&self.app) else {
            return false;
        };
        crate::server::pane_input::downgrade_ineligible_pixel_mouse(
            &mut events,
            pixel_mouse,
            runtime.current_size(),
            runtime.pixel_size(),
        );
        if blocked {
            let releases = events
                .into_iter()
                .filter(client_pane_input_releases_press)
                .collect::<Vec<_>>();
            if releases.is_empty() {
                return false;
            }
            if let Some(client) = self.clients.get_mut(&client_id) {
                client.track_shell_input(route.input_target(), &releases);
            }
            let Some(runtime) = route.resolve_runtime(&self.app) else {
                return false;
            };
            let scroll_before = runtime.scroll_metrics();
            if let Err(err) = route.apply_events(runtime, &releases) {
                let (kind, target) = route.target_label();
                warn!(client_id, kind, target, err = %err, "targeted client shell release failed");
            }
            return runtime.scroll_metrics() != scroll_before;
        }

        let interaction = client_pane_input_has_interaction(&events);
        if let Some(client) = self.clients.get_mut(&client_id) {
            client.track_shell_input(route.input_target(), &events);
        }
        let foreground_changed = interaction && self.promote_client_to_foreground(client_id);
        let geometry_changed = interaction && self.claim_shell_tab_geometry(client_id, false);
        let Some(runtime) = route.resolve_runtime(&self.app) else {
            return foreground_changed | geometry_changed;
        };
        let scroll_before = runtime.scroll_metrics();
        let mut keyboard_forwarded = false;
        let input_result = apply_client_terminal_input_events(
            runtime,
            &events,
            route.allow_scrollback(),
            &mut keyboard_forwarded,
        );
        let scroll_changed = runtime.scroll_metrics() != scroll_before;
        if keyboard_forwarded {
            self.note_interactive_input(route.pane_id(), Instant::now());
        }
        if let Err(err) = input_result {
            let (kind, target) = route.target_label();
            warn!(client_id, kind, target, err = %err, "targeted client shell input failed");
        }
        foreground_changed | geometry_changed || scroll_changed
    }

    /// Dispatches a transport event and returns true if visual state changed.
    pub(super) fn handle_server_event(&mut self, ev: ServerEvent) -> bool {
        if self.phase.is_handoff_in_progress() && Self::ignore_client_event_during_handoff(&ev) {
            return false;
        }

        match ev {
            ServerEvent::ClientConnected {
                client_id,
                cols,
                rows,
                cell_width_px,
                cell_height_px,
                pixel_mouse,
                writer,
            } => {
                if self.phase.is_handoff_in_progress() {
                    Self::send_shutdown_to_writer(
                        &writer,
                        "live update in progress; reconnect after handoff completes",
                    );
                    return false;
                }
                info!(
                    client_id,
                    cols, rows, cell_width_px, cell_height_px, "direct terminal client connected"
                );
                let last_activity = self.allocate_activity_stamp();
                let observed = crate::kitty_graphics::HostCellSize {
                    width_px: cell_width_px,
                    height_px: cell_height_px,
                };
                let mut connection = ClientConnection::new_with_mode(
                    ClientConnectionMode::TerminalPending,
                    (cols, rows),
                    observed,
                    last_activity,
                    protocol::RenderEncoding::TerminalAnsi,
                    Some(writer),
                );
                connection.pixel_mouse = pixel_mouse && observed.is_known();
                self.clients.insert(client_id, connection);
                false
            }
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
                if self.phase.is_handoff_in_progress() {
                    Self::send_shutdown_to_writer(
                        &writer,
                        "live update in progress; reconnect after handoff completes",
                    );
                    return false;
                }
                info!(
                    client_id,
                    cols = surface_cols,
                    rows = surface_rows,
                    cell_width_px,
                    cell_height_px,
                    surface_active,
                    render_encoding = ?protocol::RenderEncoding::SemanticFrame,
                    "client connected"
                );
                self.app.ensure_default_workspace();
                let last_activity = self.allocate_activity_stamp();
                let observed = crate::kitty_graphics::HostCellSize {
                    width_px: cell_width_px,
                    height_px: cell_height_px,
                };
                let mut connection = ClientConnection::new_with_mode(
                    ClientConnectionMode::ClientShell,
                    (surface_cols, surface_rows),
                    observed,
                    last_activity,
                    protocol::RenderEncoding::SemanticFrame,
                    Some(writer),
                );
                connection.pixel_mouse = pixel_mouse && observed.is_known();
                connection.direct_graphics = direct_graphics;
                connection.shell_uses_endpoint_keybindings = endpoint_keybindings;
                connection.shell_mouse_capture = mouse_capture;
                connection.shell_surface_active = surface_active;
                connection.render_state.enable_surface_reuse(surface_reuse);
                connection.render_state.enable_surface_delta(surface_delta);
                connection
                    .render_state
                    .enable_surface_scroll(surface_scroll);
                self.register_client_shell(client_id, connection)
            }
            ServerEvent::GraphicsTransmissionResult {
                client_id,
                transfer_id,
                image_id,
                success,
            } => self
                .native_result(client_id, transfer_id, image_id, success)
                .unwrap_or(false),
            ServerEvent::GraphicsTransmissionStarted {
                client_id,
                transfer_id,
                image_id,
            } => {
                self.native_started(client_id, transfer_id, image_id);
                false
            }
            ServerEvent::ClientAttachTerminal {
                client_id,
                terminal_id,
                takeover,
            } => self.attach_terminal_client(client_id, terminal_id, takeover),
            ServerEvent::ClientObserveTerminal { client_id, target } => {
                self.observe_terminal_client(client_id, target)
            }
            ServerEvent::ClientControlTerminal {
                client_id,
                target,
                takeover,
            } => self.control_terminal_client(client_id, target, takeover),
            ServerEvent::ClientAttachScroll {
                client_id,
                source,
                direction,
                lines,
                column,
                row,
                modifiers,
            } => self.handle_terminal_attach_scroll(
                client_id, source, direction, lines, column, row, modifiers,
            ),
            ServerEvent::ClientAttachMouse {
                client_id,
                kind,
                position,
                geometry,
                modifiers,
                lines,
            } => self.handle_terminal_attach_mouse(
                client_id, kind, position, geometry, modifiers, lines,
            ),
            ServerEvent::ClientInput { client_id, data } => {
                let Some(ClientConnection {
                    mode: ClientConnectionMode::TerminalAttach { terminal_id },
                    ..
                }) = self.clients.get(&client_id)
                else {
                    return false;
                };
                if let Some(runtime) = self.runtime_for_terminal_id_string(terminal_id) {
                    if let Err(err) = apply_terminal_attach_input(runtime, data) {
                        warn!(client_id, terminal_id = %terminal_id, err = %err);
                    }
                }
                true
            }
            ServerEvent::TerminalAttachInputEvents { client_id, events } => {
                let Some(ClientConnection {
                    mode: ClientConnectionMode::TerminalAttach { terminal_id },
                    ..
                }) = self.clients.get(&client_id)
                else {
                    return false;
                };
                let terminal_id = terminal_id.clone();
                let Some(runtime) = self.runtime_for_terminal_id_string(&terminal_id) else {
                    return false;
                };
                let scroll_before = runtime.scroll_metrics();
                if let Err(err) = apply_client_pane_input_events(runtime, &events) {
                    warn!(client_id, terminal_id = %terminal_id, err = %err);
                }
                runtime.scroll_metrics() != scroll_before || !events.is_empty()
            }
            ServerEvent::ClientPasteRejected {
                client_id,
                size,
                max,
            } => {
                let detail = format!("Input message is {size} bytes; Herdr's limit is {max} bytes");
                let message = if matches!(
                    self.clients.get(&client_id).map(|client| &client.mode),
                    Some(ClientConnectionMode::ClientShell)
                ) {
                    ServerMessage::ClientShellError {
                        message: format!("Paste rejected: {detail}"),
                    }
                } else {
                    ServerMessage::Notify {
                        kind: protocol::NotifyKind::Toast,
                        message: "Paste rejected".to_owned(),
                        body: Some(detail),
                    }
                };
                self.send_to_client(client_id, message);
                false
            }
            ServerEvent::ClientClipboardImage {
                client_id,
                target,
                extension,
                data,
            } => {
                debug!(
                    client_id,
                    len = data.len(),
                    extension = %extension,
                    "client clipboard image received"
                );
                if !self.client_clipboard_image_target_is_valid(client_id, &target) {
                    return false;
                }
                match self.stage_client_clipboard_image(client_id, &extension, &data) {
                    Ok(staged) => {
                        let routed = self.paste_client_clipboard_image_path(
                            client_id,
                            target,
                            staged.paste_text,
                        );
                        if routed {
                            if let Some(client) = self.clients.get_mut(&client_id) {
                                client.staged_clipboard_files.push(staged.path);
                            } else {
                                crate::server::clipboard_image::remove_files(vec![staged.path]);
                                return false;
                            }
                        } else {
                            crate::server::clipboard_image::remove_files(vec![staged.path]);
                        }
                        routed
                    }
                    Err(err) => {
                        warn!(client_id, err = %err, "failed to stage client clipboard image");
                        true
                    }
                }
            }
            ServerEvent::ClientResize {
                client_id,
                cols,
                rows,
                cell_width_px,
                cell_height_px,
                pixel_mouse,
            } => self.handle_direct_terminal_resize(
                client_id,
                cols,
                rows,
                cell_width_px,
                cell_height_px,
                pixel_mouse,
            ),
            ServerEvent::ClientShellResize {
                client_id,
                surface_cols,
                surface_rows,
                cell_width_px,
                cell_height_px,
                pixel_mouse,
            } => self.handle_client_shell_resize(
                client_id,
                surface_cols,
                surface_rows,
                cell_width_px,
                cell_height_px,
                pixel_mouse,
            ),
            ServerEvent::ClientShellHostTheme { client_id, update } => {
                let Some(client) = self.clients.get_mut(&client_id) else {
                    return false;
                };
                if !matches!(client.mode, ClientConnectionMode::ClientShell) {
                    return false;
                }
                if !client.update_host_theme(&update) {
                    return false;
                }
                if !client.shell_surface_active || self.foreground_client_id != Some(client_id) {
                    return false;
                }
                let changed = self.app.set_host_terminal_state(
                    client.host_terminal_theme,
                    client.host_terminal_appearance,
                    client.host_terminal_appearance_explicit,
                );
                if changed {
                    self.resize_shared_runtime_to_effective_size_before_input();
                }
                changed
            }
            ServerEvent::ClientShellFocus { client_id, focused } => {
                self.handle_client_shell_focus(client_id, focused)
            }
            ServerEvent::ClientShellMouseCapture { client_id, enabled } => {
                let Some(client) = self.clients.get_mut(&client_id) else {
                    return false;
                };
                if !matches!(client.mode, ClientConnectionMode::ClientShell)
                    || client.shell_mouse_capture == enabled
                {
                    return false;
                }
                client.shell_mouse_capture = enabled;
                client.host_mouse_capture_active = None;
                true
            }
            ServerEvent::ClientShellPresentationSync { client_id, token } => {
                let Some(client) = self.clients.get_mut(&client_id) else {
                    return false;
                };
                if !client.is_active_shell_client() {
                    return false;
                }
                client.host_mouse_capture_active = None;
                client.host_sgr_pixels_active = None;
                client.host_keyboard_report_all_active = None;
                self.sent_window_title = None;
                self.stream_host_mouse_capture_mode();
                self.stream_direct_terminal_keyboard_mode();
                self.sync_window_title();
                self.send_to_client(
                    client_id,
                    ServerMessage::EndpointControl {
                        kind: crate::protocol::endpoint::PRESENTATION_EFFECTS_READY_KIND.into(),
                        data: token,
                    },
                )
            }
            ServerEvent::ClientShellPaneInput {
                client_id,
                pane_id,
                events,
            } => self.handle_client_shell_pane_input(client_id, pane_id, events),
            ServerEvent::ClientShellPopupInput {
                client_id,
                terminal_id,
                events,
            } => self.handle_client_shell_popup_input(client_id, terminal_id, events),
            ServerEvent::ClientShellEndpointRequestError {
                client_id,
                boot_id,
                request_id,
                code,
                message,
            } => {
                let Some(client) = self.clients.get(&client_id) else {
                    return false;
                };
                if !matches!(client.mode, ClientConnectionMode::ClientShell) {
                    self.remove_client_and_resize_if_needed(client_id);
                    return true;
                }
                let message = crate::server::client_io::commands::error_message(
                    boot_id, request_id, code, message,
                );
                self.send_to_client(client_id, message);
                false
            }
            ServerEvent::ClientShellEndpointRequest {
                client_id,
                boot_id,
                request,
            } => self.handle_client_shell_endpoint_request(client_id, boot_id, request),
            ServerEvent::ClientShellEndpointResponseChunkReady {
                client_id,
                boot_id,
                request_id,
                final_chunk,
                data,
            } => {
                let is_active_command = self.clients.get(&client_id).is_some_and(|client| {
                    matches!(client.mode, ClientConnectionMode::ClientShell)
                        && client.shell_endpoint_command_in_flight
                        && boot_id == self.client_shell_boot_id
                });
                if !is_active_command {
                    return false;
                }
                if final_chunk {
                    if let Some(client) = self.clients.get_mut(&client_id) {
                        client.shell_endpoint_command_in_flight = false;
                    }
                }
                self.send_to_client(
                    client_id,
                    ServerMessage::ClientShellEndpointResponseChunk {
                        boot_id,
                        request_id,
                        final_chunk,
                        data,
                    },
                );
                false
            }
            ServerEvent::ClientDetach { client_id } => {
                info!(client_id, "client detached");
                self.send_terminal_stream_detach_shutdown(client_id);
                self.remove_client_and_resize_if_needed(client_id);
                true
            }
            ServerEvent::ClientDisconnected { client_id } => {
                info!(client_id, "client disconnected");
                self.remove_client_and_resize_if_needed(client_id);
                true
            }
            ServerEvent::ClientWriterDrained { client_id } => {
                let Some(client) = self.clients.get_mut(&client_id) else {
                    return false;
                };
                client.take_deferred_render() != DeferredRender::None
            }
            ServerEvent::QuitSignal => {
                // The quit check at the top of the loop handles this.
                false
            }
        }
    }

    pub(super) fn handle_server_event_with_render_impact(
        &mut self,
        ev: ServerEvent,
    ) -> RenderImpact {
        if self.handle_server_event(ev) {
            RenderImpact::Full
        } else {
            RenderImpact::None
        }
    }

    fn ignore_client_event_during_handoff(ev: &ServerEvent) -> bool {
        !matches!(
            ev,
            ServerEvent::ClientConnected { .. }
                | ServerEvent::ClientShellConnected { .. }
                | ServerEvent::ClientShellEndpointResponseChunkReady { .. }
                | ServerEvent::ClientDisconnected { .. }
                | ServerEvent::ClientWriterDrained { .. }
                | ServerEvent::QuitSignal
        )
    }
}

fn preserve_scroll_top_after_fold_toggle(
    terminal: &mut crate::terminal::TerminalState,
    pane_area: Rect,
    pane_scrollbars: bool,
    old_scroll_top: usize,
) {
    if let Some(new_raw) = terminal.effective_dormant_text() {
        let (_, _, new_metrics) =
            crate::ui::dormant_pane_layout_and_metrics(new_raw, pane_area, pane_scrollbars, 0);
        terminal.dormant_scroll_offset = new_metrics
            .max_offset_from_bottom
            .saturating_sub(old_scroll_top);
    }
}

fn client_pane_input_releases_press(event: &protocol::ClientPaneInputEvent) -> bool {
    matches!(
        event,
        protocol::ClientPaneInputEvent::Key {
            kind: protocol::ClientKeyKind::Release,
            ..
        } | protocol::ClientPaneInputEvent::Mouse {
            kind: protocol::ClientMouseKind::Up(_),
            ..
        }
    )
}

fn client_pane_input_has_interaction(events: &[protocol::ClientPaneInputEvent]) -> bool {
    events
        .iter()
        .any(|event| !client_pane_input_releases_press(event))
}
