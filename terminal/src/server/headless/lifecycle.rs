use super::*;

const LIVE_HANDOFF_RESPONSE_WRITE_TIMEOUT: Duration = Duration::from_secs(6);

pub(super) fn wait_for_live_handoff_response_write(
    response_write_complete: Option<std::sync::mpsc::Receiver<()>>,
) {
    let Some(response_write_complete) = response_write_complete else {
        return;
    };

    match response_write_complete.recv_timeout(LIVE_HANDOFF_RESPONSE_WRITE_TIMEOUT) {
        Ok(()) => {}
        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
            warn!("timed out waiting for live handoff response write; old server exiting");
        }
        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
            warn!("live handoff response writer disconnected; old server exiting");
        }
    }
}

impl HeadlessServer {
    pub(super) fn perform_live_handoff(
        &mut self,
        _params: crate::api::types::ServerLiveHandoffParams,
    ) -> io::Result<()> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "live handoff is disabled in forersi-terminal",
        ))
    }

    pub(super) fn finish_live_handoff_shutdown(&mut self) {
        self.shutting_down = true;
        self.app.state.should_quit = true;
        self.app.policy.persist_session = false;
    }

    pub(super) fn nudge_handoff_panes_on_first_client_attach(&mut self) {}
    /// Initiates graceful shutdown.
    pub(super) async fn initiate_shutdown(&mut self) {
        if self.shutting_down {
            return;
        }
        let reason = if self.host_shutdown_requested.load(Ordering::Acquire) {
            ShutdownReason::HostShutdown
        } else {
            self.server_stop
                .take_reason()
                .unwrap_or(ShutdownReason::Unknown)
        };
        info!(%reason, "server shutdown initiated");
        self.shutting_down = true;

        // Clear client-local host graphics, then send ServerShutdown to all connected clients.
        let shutdown_msg = ServerMessage::ServerShutdown {
            reason: Some("server is shutting down".to_owned()),
        };
        self.send_to_all_clients(shutdown_msg);

        // Give client writer threads a moment to flush the shutdown message.
        // A short async yield ensures the message is written to the socket
        // before we close the connections without blocking the Tokio runtime.
        tokio::time::sleep(Duration::from_millis(50)).await;

        // Signal the main loop to exit.
        self.should_quit.store(true, Ordering::Release);
        self.app.state.should_quit = true;
    }

    /// Completes the shutdown sequence: send ServerShutdown to clients,
    /// close client connections, remove socket files, and clean up.
    pub(super) async fn complete_shutdown(&mut self) -> io::Result<()> {
        info!("completing server shutdown");
        self.reject_late_client_connections().await;

        // Send ServerShutdown to all remaining clients.
        if !self.clients.is_empty() {
            let shutdown_msg = ServerMessage::ServerShutdown {
                reason: Some("server is shutting down".to_owned()),
            };
            self.send_to_all_clients(shutdown_msg);

            // Give writer threads a moment to flush before closing.
            tokio::time::sleep(Duration::from_millis(50)).await;
        }

        // Reject only the requests already queued when shutdown reached cleanup.
        self.reject_queued_api_requests_for_shutdown();

        // Close all client connections.
        let staged_files = self
            .clients
            .drain()
            .flat_map(|(_, client)| client.staged_clipboard_files)
            .collect::<Vec<_>>();
        crate::server::clipboard_image::remove_files(staged_files);

        if self.app.policy.persist_session {
            self.app.save_session_on_shutdown();
            self.app.policy.persist_session = false;
        }

        // Terminate all owned pane PTY runtimes (including embedded `work-progress-runtime`
        // viewers) before unlinking public socket files so child processes never outlive
        // `herdr.sock` during session pause/stop/replacement.
        self.app.shutdown_all_terminal_runtimes_and_wait();

        // Remove socket files.
        self.cleanup_sockets()?;

        Ok(())
    }

    /// Returns whether this server still owns its public client and API socket files on disk.
    pub(super) fn owns_public_sockets(&self) -> bool {
        let client_owned = socket_file_identity(&self.client_socket_path)
            .is_ok_and(|current| current == self.client_socket_identity);
        let api_owned = self
            .api_server
            .as_ref()
            .is_none_or(api::ServerHandle::owns_socket_file);
        client_owned && api_owned
    }

    /// Removes socket files created by the server.
    pub(super) fn cleanup_sockets(&self) -> io::Result<()> {
        if let Err(err) =
            remove_socket_file_if_owned(&self.client_socket_path, &self.client_socket_identity)
        {
            if err.kind() != io::ErrorKind::NotFound {
                warn!(
                    path = %self.client_socket_path.display(),
                    err = %err,
                    "failed to remove client socket on shutdown"
                );
            }
        }
        Ok(())
    }
}
