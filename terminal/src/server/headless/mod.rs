//! Headless server runtime — drives the Herdr event loop without a host TTY.
//!
//! Owns [`HeadlessServer`] state, lifecycle phases ([`ServerPhase`]), render
//! dirty tracking ([`PendingRender`]), the persistent Unix client listener
//! reactor registration ([`ClientListener`]), and the async event loop.
//!
//! Orthogonal subsystems live in sibling modules:
//! - `bootstrap`: process startup and live-handoff import entrypoint
//! - `lifecycle`: live handoff export/rollback/commit and graceful shutdown
//! - `client_events`: transport framing, client teardown, and `ServerEvent` routing
//! - `api_dispatch`: JSON API batch draining and alternate-screen read arbitration
//! - `client_views`: per-client shell locations, tab geometry ownership, and focus sync
//! - `endpoint_requests`: client-shell endpoint command lane validation
//! - `notifications`: internal event and post-API client notification forwarding
//! - `render` / `retained_surface` / `native_graphics` / `surface_interest`: virtual rendering

use std::collections::{HashMap, HashSet};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use interprocess::local_socket::traits::Listener as _;
#[cfg(windows)]
use interprocess::local_socket::traits::Stream as _;
#[cfg(unix)]
use interprocess::local_socket::ListenerNonblockingMode;
use ratatui::layout::Rect;
use tokio::sync::mpsc;
#[cfg(windows)]
use tracing::error;
use tracing::{debug, info, warn};

use base64::Engine;
use bytes::Bytes;

use crate::api;
use crate::app;
use crate::config;
use crate::events::AppEvent;
use crate::ipc::{
    bind_local_listener, remove_socket_file_if_owned, socket_file_identity, LocalListener,
    SocketFileIdentity,
};
use crate::protocol::{
    self, AttachScrollDirection, AttachScrollSource, FrameData, ServerMessage, MAX_FRAME_SIZE,
    MAX_GRAPHICS_FRAME_SIZE,
};
#[cfg(unix)]
use crate::server::client_io::accept::{
    accept_pending_client_connections, reject_pending_client_connections,
};
use crate::server::client_io::clients::{
    latest_shell_client, render_targets, terminal_stream_client_ids, ClientConnection,
    ClientConnectionMode, ClientShellInputTarget, DeferredRender,
};
use crate::server::client_io::shell::{
    render_pane_surface as render_client_shell_pane_surface,
    snapshot_with_completions as client_shell_snapshot,
};
use crate::server::client_io::terminal_attach::paste_payload_for_runtime;
use crate::server::client_io::transport::{ClientWriter, ServerEvent};
use crate::server::keybindings::{app_keybindings, apply_keybindings};
use crate::server::notifications::{
    should_forward_toast_to_clients, toast_message_from_state_change, toast_notify_kind,
};
use crate::server::pane_input::{
    apply_client_pane_input_events, apply_client_popup_input_events,
    apply_client_terminal_input_events, apply_terminal_attach_input, apply_terminal_attach_scroll,
    terminal_attach_mouse_position,
};
use crate::server::shutdown::{ServerStop, ShutdownReason};
use crate::server::socket_paths::{
    client_socket_path, prepare_socket_path, restrict_socket_permissions,
};

mod api_dispatch;
mod bootstrap;
mod client_events;
mod client_views;
mod endpoint_requests;
mod lifecycle;
mod native_graphics;
mod notifications;
mod render;
mod retained_surface;
mod surface_interest;

pub use bootstrap::run_server;
use lifecycle::wait_for_live_handoff_response_write;
#[cfg(unix)]
use lifecycle::wait_for_old_public_sockets_to_close;

#[cfg(test)]
use crate::protocol::RenderEncoding;
#[cfg(test)]
use std::fs;

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

// Producers can refill even a bounded channel while it is being drained.
// Yield to scheduled work and rendering between batches; select! below
// immediately wakes for any messages left in either external queue.
const EXTERNAL_EVENT_DRAIN_LIMIT: usize = 64;
const SOCKET_OWNERSHIP_CHECK_INTERVAL: Duration = Duration::from_secs(2);

/// Fallback wake interval when the idle loop waits for timers or accept recovery.
const CLIENT_ACCEPT_POLL_INTERVAL: Duration = Duration::from_millis(250);

// Split shell redraws need several early updates; sustained output still coalesces.
const INTERACTIVE_RENDER_BUDGET: u8 = 16;
const INTERACTIVE_RENDER_WINDOW: Duration = Duration::from_millis(32);

// ---------------------------------------------------------------------------
// State machines and reactor-safe listener wrapper
// ---------------------------------------------------------------------------

/// Events that wake the headless server event loop.
enum LoopEvent {
    Timer,
    Internal(AppEvent),
    Api(Box<api::ApiRequestMessage>),
    ServerEvent(ServerEvent),
    RenderRequested,
}

/// Presentation work caused by a server event.
///
/// Keeping this classification separate from event delivery makes the input
/// contract explicit: events may reach a PTY without necessarily repainting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RenderImpact {
    None,
    Full,
}

/// Mutually exclusive lifecycle phase of [`HeadlessServer`].
///
/// Encoding the phase as a single enum prevents impossible dual-boolean states
/// such as an active live handoff overlapping with graceful shutdown.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ServerPhase {
    Running,
    #[cfg(unix)]
    HandoffInProgress,
    ShuttingDown,
}

impl ServerPhase {
    fn is_running(self) -> bool {
        matches!(self, Self::Running)
    }

    fn is_handoff_in_progress(self) -> bool {
        #[cfg(unix)]
        {
            matches!(self, Self::HandoffInProgress)
        }
        #[cfg(not(unix))]
        {
            false
        }
    }

    fn is_shutting_down(self) -> bool {
        matches!(self, Self::ShuttingDown)
    }
}

/// Pending render work for the next eligible render slot.
///
/// Eliminates the illegal `(needs_render = false, needs_full_render = true)`
/// combination at the type level.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PendingRender {
    None,
    Dirty,
    Full,
}

impl PendingRender {
    fn mark_dirty(&mut self) {
        if matches!(self, Self::None) {
            *self = Self::Dirty;
        }
    }

    fn mark_full(&mut self) {
        *self = Self::Full;
    }

    fn clear(&mut self) {
        *self = Self::None;
    }

    fn is_pending(self) -> bool {
        !matches!(self, Self::None)
    }

    pub(super) fn is_full(self) -> bool {
        matches!(self, Self::Full)
    }
}

/// Persistent Unix client listener paired with its Tokio reactor registration.
///
/// Keeping `async_fd` inside this wrapper avoids `epoll_ctl(ADD/DEL)` churn on
/// every event-loop tick and preserves edge-triggered readiness across
/// `tokio::select!` branch cancellations.
#[cfg(unix)]
struct ClientListener {
    // Declared before `listener` so Rust drops the Tokio epoll/kqueue
    // registration while the underlying socket file descriptor is still open.
    async_fd: Option<tokio::io::unix::AsyncFd<std::os::fd::RawFd>>,
    listener: LocalListener,
}

#[cfg(unix)]
impl ClientListener {
    fn new(listener: LocalListener) -> Self {
        Self {
            async_fd: None,
            listener,
        }
    }

    fn raw_listener(&self) -> &LocalListener {
        &self.listener
    }

    fn replace(&mut self, listener: LocalListener) {
        // Deregister the old fd before closing it so epoll/kqueue never sees
        // a closed or recycled descriptor number.
        self.async_fd = None;
        self.listener = listener;
    }

    fn ensure_async_fd(&mut self) {
        if self.async_fd.is_some() {
            return;
        }
        use std::os::fd::{AsFd as _, AsRawFd as _};
        let LocalListener::UdSocket(ref socket) = self.listener;
        self.async_fd = tokio::io::unix::AsyncFd::with_interest(
            socket.as_fd().as_raw_fd(),
            tokio::io::Interest::READABLE,
        )
        .ok();
    }

    fn clear_async_fd(&mut self) {
        self.async_fd = None;
    }

    async fn wait_readable(&self) {
        match self.async_fd.as_ref() {
            Some(async_fd) => match async_fd.readable().await {
                Ok(mut guard) => guard.clear_ready(),
                Err(_) => std::future::pending::<()>().await,
            },
            None => std::future::pending::<()>().await,
        }
    }
}

#[cfg(not(unix))]
struct ClientListener;

#[cfg(not(unix))]
impl ClientListener {
    fn ensure_async_fd(&mut self) {}

    fn clear_async_fd(&mut self) {}

    async fn wait_readable(&self) {
        std::future::pending::<()>().await
    }
}

// ---------------------------------------------------------------------------
// Headless server
// ---------------------------------------------------------------------------

/// The headless server — runs the Herdr event loop without a real terminal.
pub struct HeadlessServer {
    app: app::App,
    #[cfg(unix)]
    api_tx: Option<api::ApiRequestSender>,
    // Kept on every platform so dropping HeadlessServer owns API server shutdown.
    #[cfg_attr(windows, allow(dead_code))]
    api_server: Option<api::ServerHandle>,
    client_listener: ClientListener,
    client_socket_path: PathBuf,
    client_socket_identity: SocketFileIdentity,
    clients: HashMap<u64, ClientConnection>,
    native_graphics: native_graphics::NativeGraphics,
    interactive_input_deadlines: HashMap<crate::layout::PaneId, Instant>,
    interactive_render_budget: Option<(Instant, u8)>,
    #[cfg(unix)]
    next_client_id: u64,
    /// The client currently driving session-wide host presentation and side effects.
    foreground_client_id: Option<u64>,
    /// Ephemeral shell connection controlling PTY geometry for each stable tab id.
    tab_geometry_controllers: HashMap<String, u64>,
    /// Stable tab id whose viewers may see and interact with the one terminal popup.
    popup_owner_tab_id: Option<String>,
    /// Process-local identity used to reject shell replacements from an earlier server boot.
    client_shell_boot_id: String,
    /// Outer window title last pushed, paired with the client that received it.
    /// Keying on the client means a newly attached terminal is written to even
    /// when the title itself has not changed.
    sent_window_title: Option<(u64, Option<String>)>,
    /// Window title set through `client.window_title.set`. While present it wins
    /// over the configured `ui.window_title` until the API clears it again.
    api_window_title: Option<String>,
    /// Server-owned keybindings, restored when foreground clients use server mode.
    server_keybindings: crate::config::LiveKeybindConfig,
    /// Full server config warning shown to clients that use server keybindings.
    server_config_diagnostic: Option<String>,
    /// Server config warning with keybinding diagnostics removed for local-keybinding clients.
    server_config_diagnostic_without_keybindings: Option<String>,
    /// Writable direct attach owner per terminal id string.
    terminal_attach_owners: HashMap<String, u64>,
    /// Deferred application-history reads currently driving alternate-screen viewports.
    pending_alt_screen_reads: Vec<crate::server::alt_screen_read::PendingAltScreenRead>,
    /// Reads waiting for an alternate-screen traversal of the same terminal to finish.
    deferred_alt_screen_reads: Vec<api::ApiRequestMessage>,
    /// Monotonic activity counter used to pick the most recently active client.
    next_activity_stamp: u64,
    /// Configured virtual terminal size used when no clients are connected.
    headless_size: (u16, u16),
    /// Shared pane runtime size derived from the foreground client, or the
    /// configured headless size when no clients are connected.
    effective_size: (u16, u16),
    /// Mutually exclusive server lifecycle phase.
    phase: ServerPhase,
    /// Imported panes get one app-safe resize nudge after the first client attaches.
    #[cfg(unix)]
    pending_handoff_repaint_nudge: bool,
    /// Flag set by a stop signal or `server stop`; shares `server_stop`'s flag.
    should_quit: Arc<AtomicBool>,
    server_stop: ServerStop,
    host_shutdown_requested: Arc<AtomicBool>,
    /// An announced, still cancellable host shutdown; carried across live handoff.
    host_shutdown_intent: crate::platform::HostShutdownIntentCell,
    #[cfg(test)]
    host_shutdown_probe: fn() -> bool,
    /// Channel for receiving server events from client connection threads.
    server_event_rx: mpsc::Receiver<ServerEvent>,
    /// Sender for server events (cloned for each client thread).
    server_event_tx: mpsc::Sender<ServerEvent>,
}

impl HeadlessServer {
    /// Creates and binds the headless server listener, returning a server ready to [`run`](Self::run).
    pub fn new(
        app: app::App,
        config_diagnostics: &[String],
        api_tx: Option<api::ApiRequestSender>,
        api_server: Option<api::ServerHandle>,
        server_stop: ServerStop,
    ) -> io::Result<Self> {
        let should_quit = server_stop.flag().clone();
        let client_path = client_socket_path();
        prepare_socket_path(&client_path)?;

        let listener = bind_local_listener(&client_path)?;
        restrict_socket_permissions(&client_path)?;
        let client_socket_identity = socket_file_identity(&client_path)?;
        info!(path = %client_path.display(), "client protocol socket listening");

        // Set non-blocking on Unix so we can poll it from the event loop.
        #[cfg(unix)]
        listener.set_nonblocking(ListenerNonblockingMode::Accept)?;

        let (server_event_tx, server_event_rx) = mpsc::channel(64);
        #[cfg(windows)]
        spawn_windows_client_accept_thread(listener, should_quit.clone(), server_event_tx.clone())?;

        #[cfg(unix)]
        let client_listener = ClientListener::new(listener);
        #[cfg(not(unix))]
        let client_listener = ClientListener;

        let server_keybindings = app_keybindings(&app);
        let headless_size = app.state.headless_size;
        let (server_config_diagnostic, server_config_diagnostic_without_keybindings) =
            server_config_diagnostic_summaries(config_diagnostics);
        #[cfg(not(unix))]
        let _ = api_tx;
        Ok(Self {
            app,
            #[cfg(unix)]
            api_tx,
            api_server,
            client_listener,
            client_socket_path: client_path,
            client_socket_identity,
            clients: HashMap::new(),
            native_graphics: Default::default(),
            interactive_input_deadlines: HashMap::new(),
            interactive_render_budget: None,
            #[cfg(unix)]
            next_client_id: 1,
            foreground_client_id: None,
            tab_geometry_controllers: HashMap::new(),
            popup_owner_tab_id: None,
            client_shell_boot_id: format!(
                "{}-{}",
                std::process::id(),
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_nanos()
            ),
            sent_window_title: None,
            api_window_title: None,
            server_keybindings,
            server_config_diagnostic,
            server_config_diagnostic_without_keybindings,
            terminal_attach_owners: HashMap::new(),
            pending_alt_screen_reads: Vec::new(),
            deferred_alt_screen_reads: Vec::new(),
            next_activity_stamp: 1,
            headless_size,
            effective_size: headless_size,
            phase: ServerPhase::Running,
            host_shutdown_requested: Arc::new(AtomicBool::new(false)),
            host_shutdown_intent: Default::default(),
            #[cfg(test)]
            host_shutdown_probe: crate::platform::host_shutdown_in_progress,
            #[cfg(unix)]
            pending_handoff_repaint_nudge: false,
            should_quit,
            server_stop,
            server_event_rx,
            server_event_tx,
        })
    }

    /// Runs the headless server event loop until shutdown completes.
    ///
    /// Event-loop cycle:
    /// ```text
    /// loop:
    ///   reap detached --> [ShuttingDown] --> complete_shutdown --> exit
    ///                 +-> [host shutdown / lost socket / quit] --> initiate_shutdown
    ///                 --> drain internal events & expire metadata
    ///                 --> drain API requests --> accept clients --> drain server events
    ///                 --> scheduled tasks & alt-screen reads & native graphics expiry
    ///                 --> [render due] --> retained patch or full virtual render
    ///                 --> tokio::select!(api | internal | server_event | listener | timer | render)
    /// ```
    pub async fn run(&mut self) -> io::Result<()> {
        crate::logging::startup("server");

        let server_stop = self.server_stop.clone();
        let quit_notify = self.server_event_tx.clone();
        crate::platform::spawn_server_signal_monitor(move |signal| {
            server_stop.request(ShutdownReason::Signal(signal));
            let _ = quit_notify.try_send(ServerEvent::QuitSignal);
        });
        let quit_notify = self.server_event_tx.clone();
        let _host_shutdown = crate::platform::HostShutdownMonitor::start(
            self.host_shutdown_requested.clone(),
            self.host_shutdown_intent.clone(),
            move || {
                let _ = quit_notify.try_send(ServerEvent::QuitSignal);
            },
        );

        let mut pending_render = PendingRender::Full;
        let mut last_socket_ownership_check = Instant::now();

        loop {
            crate::ui::render_prof::event("loop.tick");
            crate::ui::render_prof::flush_if_due();
            self.app.reap_finished_detached_processes();

            if self.phase.is_shutting_down() {
                self.complete_shutdown().await?;
                break;
            }

            // Preserve the session before applying shutdown-time process exits.
            // On Linux, logind's delay lock stays held until the final session save.
            if self.host_shutdown_requested() {
                self.initiate_shutdown();
                continue;
            }

            // Exit without recreating `session.json` if the session directory or socket was removed.
            if self.phase.is_running()
                && (self.app.session_save_deadline.is_some()
                    || last_socket_ownership_check.elapsed() >= SOCKET_OWNERSHIP_CHECK_INTERVAL)
            {
                last_socket_ownership_check = Instant::now();
                if !self.owns_public_sockets() {
                    self.app.policy.persist_session = false;
                    self.server_stop.request(ShutdownReason::SocketRemoved);
                    self.initiate_shutdown();
                    continue;
                }
            }

            if self.app.state.should_quit || self.should_quit.load(Ordering::Acquire) {
                self.drain_internal_events_with_forwarding_up_to(
                    crate::app::APP_EVENT_CHANNEL_CAPACITY,
                );
                self.initiate_shutdown();
                continue;
            }

            // Stage 1: Check coalesced render signal and drain bounded internal events.
            if self.app.render_dirty.is_pending() {
                pending_render.mark_dirty();
                crate::ui::render_prof::event("render.request.signal");
            }
            if self.drain_internal_events_with_forwarding() {
                pending_render.mark_full();
                crate::ui::render_prof::event("full_render_cause.internal_events");
            }
            if self.should_quit.load(Ordering::Acquire) {
                continue;
            }
            if self.app.expire_due_metadata(Instant::now()) {
                pending_render.mark_full();
                crate::ui::render_prof::event("full_render_cause.metadata_expiry");
            }

            // Stage 2: Drain bounded API requests and sync focus/save schedules.
            if self.drain_api_requests_with_shutdown_check() {
                pending_render.mark_full();
                crate::ui::render_prof::event("full_render_cause.api_requests");
            }
            if self.should_quit.load(Ordering::Acquire) {
                continue;
            }

            self.app.sync_focus_events();
            self.app.sync_session_save_schedule();

            // Stage 3: Accept new clients and drain bounded transport events.
            self.accept_client_connections()?;
            if self.drain_server_events() {
                pending_render.mark_full();
                crate::ui::render_prof::event("full_render_cause.server_events");
            }
            if self.should_quit.load(Ordering::Acquire) {
                continue;
            }

            // Stage 4: Run scheduled tasks, alt-screen reads, and host mode updates.
            let now = Instant::now();
            if self.handle_scheduled_tasks_headless(now, pending_render.is_pending()) {
                pending_render.mark_full();
                crate::ui::render_prof::event("full_render_cause.scheduled_tasks");
            }

            self.poll_pending_alt_screen_reads(now);
            if self.process_deferred_alt_screen_reads() {
                pending_render.mark_full();
            }

            if latest_shell_client(&self.clients).is_some() && self.app.ensure_default_workspace() {
                pending_render.mark_full();
                crate::ui::render_prof::event("full_render_cause.default_workspace");
            }

            if self.expire_native_graphics(now) {
                pending_render.mark_full();
            }

            self.drain_client_config_reload_request();
            self.sync_immediate_pty_sources();
            self.stream_host_mouse_capture_mode();
            self.stream_direct_terminal_keyboard_mode();

            // Stage 5: Render virtually and stream frames when due.
            if self.try_render_and_stream(now, &mut pending_render) {
                continue;
            }

            // Stage 6: Park in `tokio::select!` until the next event or deadline.
            let next_deadline = self.next_loop_deadline(now, pending_render.is_pending());
            self.client_listener.ensure_async_fd();
            let event = tokio::select! {
                maybe_api = self.app.api_rx.recv() => match maybe_api {
                    Some(msg) => LoopEvent::Api(Box::new(msg)),
                    None => LoopEvent::Timer,
                },
                maybe_ev = self.app.event_rx.recv() => match maybe_ev {
                    Some(ev) => LoopEvent::Internal(ev),
                    None => LoopEvent::Timer,
                },
                maybe_server_ev = self.server_event_rx.recv() => match maybe_server_ev {
                    Some(ev) => LoopEvent::ServerEvent(ev),
                    None => LoopEvent::Timer,
                },
                _ = self.client_listener.wait_readable() => LoopEvent::Timer,
                _ = sleep_until_or_pending(next_deadline) => LoopEvent::Timer,
                _ = self.app.render_notify.notified() => LoopEvent::RenderRequested,
            };

            if self.should_quit.load(Ordering::Acquire) || self.host_shutdown_requested() {
                match event {
                    LoopEvent::Internal(ev) => {
                        self.handle_internal_event_with_forwarding(ev);
                    }
                    LoopEvent::ServerEvent(
                        ServerEvent::ClientConnected { writer, .. }
                        | ServerEvent::ClientShellConnected { writer, .. },
                    ) => {
                        Self::send_shutdown_to_writer(&writer, "server is shutting down");
                    }
                    _ => {}
                }
                continue;
            }

            match event {
                LoopEvent::Timer => {}
                LoopEvent::Internal(ev) => {
                    if self.handle_internal_event_with_forwarding(ev) {
                        pending_render.mark_full();
                    }
                }
                LoopEvent::Api(msg) => {
                    if self.handle_api_request_with_shutdown_check(*msg) {
                        pending_render.mark_full();
                    }
                }
                LoopEvent::ServerEvent(ev) => {
                    if self.handle_server_event_with_render_impact(ev) == RenderImpact::Full {
                        pending_render.mark_full();
                    }
                }
                LoopEvent::RenderRequested => {
                    if self.app.render_dirty.is_pending() {
                        pending_render.mark_dirty();
                    }
                }
            }
        }

        // Release the reactor registration while the Tokio runtime is still active.
        self.client_listener.clear_async_fd();

        if self.app.policy.persist_session {
            self.app.save_session_on_shutdown();
        }

        info!("headless server exiting");
        Ok(())
    }

    fn try_render_and_stream(&mut self, now: Instant, pending_render: &mut PendingRender) -> bool {
        if !pending_render.is_pending() {
            return false;
        }
        let render_cadence_due = self.app.can_render_now(now);
        let presentation_due =
            self.app.can_present_now(now) && self.has_pending_presentation_work(*pending_render);
        let interactive_due =
            !render_cadence_due && !presentation_due && self.can_render_interactive(now);
        if !(render_cadence_due || presentation_due || interactive_due) {
            return false;
        }

        crate::ui::render_prof::event("render.attempt");
        let render_request = self.app.render_dirty.take();
        let pty_dirty = !render_request.pty_sources.is_empty();
        if pty_dirty {
            crate::ui::render_prof::event("render.attempt.pty_dirty");
            crate::ui::render_prof::counter(
                "render.attempt.pty_sources",
                render_request.pty_sources.len() as u64,
            );
        }
        if render_request.generic {
            pending_render.mark_full();
            crate::ui::render_prof::event("full_render_cause.generic_dirty");
        }
        let (sidebar_title_changed, outer_title_synced) =
            self.sync_terminal_title_sources(&render_request.terminal_title_sources);
        if sidebar_title_changed {
            pending_render.mark_full();
            crate::ui::render_prof::event("full_render_cause.terminal_title_sidebar");
        }
        if pending_render.is_full() && !outer_title_synced {
            self.sync_window_title();
        }
        if !pending_render.is_full() && !pty_dirty {
            // A synchronized-output OSC title can be the only pending work.
            // Its deferred PTY repaint has its own signal; do not manufacture
            // a full UI render for this client-local side effect.
            pending_render.clear();
            return true;
        }
        let hidden_only = pty_dirty
            && !pending_render.is_full()
            && !self.pty_sources_visible_to_any_render_target(&render_request.pty_sources);
        if hidden_only {
            crate::ui::render_prof::event("render.skipped.hidden_sources");
        } else if !pending_render.is_full()
            && self.render_retained_pane_surface_and_stream(&render_request.pty_sources)
        {
            crate::ui::render_prof::event("retained_surface.invoke");
        } else {
            crate::ui::render_prof::event("full_render.invoke");
            self.render_and_stream();
        }
        self.app.record_render_attempt(now, !hidden_only);
        if interactive_due {
            self.record_interactive_render(now);
        }
        pending_render.clear();
        true
    }

    fn next_loop_deadline(&self, now: Instant, needs_render: bool) -> Option<Instant> {
        let base_deadline = self
            .app
            .next_headless_loop_deadline_with_git_refresh(
                now,
                needs_render,
                self.git_refresh_scheduled(),
            )
            .map(|deadline| deadline.min(now + CLIENT_ACCEPT_POLL_INTERVAL))
            .or(Some(now + CLIENT_ACCEPT_POLL_INTERVAL));
        self.pending_alt_screen_reads
            .iter()
            .map(|pending| pending.next_deadline())
            .fold(base_deadline, |deadline, pending| {
                Some(deadline.map_or(pending, |current| current.min(pending)))
            })
    }

    fn host_shutdown_requested(&self) -> bool {
        if self.host_shutdown_requested.load(Ordering::Acquire) {
            return true;
        }
        #[cfg(not(test))]
        let in_progress = crate::platform::host_shutdown_in_progress();
        #[cfg(test)]
        let in_progress = (self.host_shutdown_probe)();
        if in_progress {
            self.host_shutdown_requested.store(true, Ordering::Release);
            // Stop this tick before autosave or another API request can run.
            self.should_quit.store(true, Ordering::Release);
        }
        in_progress
    }

    fn allocate_activity_stamp(&mut self) -> u64 {
        let stamp = self.next_activity_stamp;
        self.next_activity_stamp = self.next_activity_stamp.saturating_add(1);
        stamp
    }

    #[cfg(unix)]
    fn resize_shared_runtime_to_effective_size(&mut self) {
        self.resize_shared_runtime_to_effective_size_with_pending_agent_resumes(true);
    }

    fn resize_shared_runtime_to_effective_size_before_input(&mut self) {
        self.resize_shared_runtime_to_effective_size_with_pending_agent_resumes(false);
    }

    fn resize_shared_runtime_to_effective_size_with_pending_agent_resumes(
        &mut self,
        start_pending_agent_resumes: bool,
    ) {
        let Some(client_id) = self.foreground_client_id else {
            return;
        };
        let Some(client) = self.clients.get(&client_id) else {
            return;
        };
        if matches!(client.mode, ClientConnectionMode::ClientShell) {
            self.resize_shell_tab_if_controller(client_id, start_pending_agent_resumes);
            return;
        }
        let cell_size = client.cell_size;
        let (cols, rows) = self.effective_size;
        let area = Rect::new(0, 0, cols, rows);
        if self.app.state.kitty_graphics_enabled && cell_size.is_known() {
            crate::ui::compute_view_with_cell_size(
                &mut self.app.state,
                &self.app.terminal_runtimes,
                area,
                cell_size,
            );
        } else {
            crate::ui::compute_view_with_runtime_registry(
                &mut self.app.state,
                &self.app.terminal_runtimes,
                area,
            );
        }

        // Shared runtime size changes affect pane wrapping and foreground-driven
        // rendering semantics. Force one fresh frame to every remaining client.
        for client in self.clients.values_mut() {
            client.request_recompute();
        }
        if !start_pending_agent_resumes {
            self.app.pending_agent_resume_deadline = None;
            return;
        }
        let now = Instant::now();
        self.app.sync_pending_agent_resume_deadline(now);
        if self
            .app
            .start_pending_agent_resumes(now, self.app.pending_agent_resume_due(now))
        {
            for client in self.clients.values_mut() {
                client.request_recompute();
            }
        }
    }

    fn sync_runtime_view_geometry(&mut self) {
        crate::ui::compute_view_without_resizing_panes(
            &mut self.app.state,
            &self.app.terminal_runtimes,
            Rect::new(0, 0, self.effective_size.0, self.effective_size.1),
        );
    }

    fn reset_foreground_to_headless_defaults(&mut self) {
        self.effective_size = self.headless_size;
        self.app.state.outer_terminal_focus = None;
        self.app.state.host_cell_size = crate::kitty_graphics::HostCellSize::default();
        self.sync_runtime_view_geometry();
        let server_keybindings = self.server_keybindings.clone();
        apply_keybindings(&mut self.app, &server_keybindings);
        self.sync_visible_server_config_diagnostic(false);
    }

    fn sync_foreground_client_state(&mut self) {
        self.sync_viewed_pane_state();
        self.app.pixel_mouse_available = self.foreground_client_id.is_some_and(|id| {
            self.clients
                .get(&id)
                .is_some_and(|client| client.pixel_mouse)
        });
        let Some(client_id) = self.foreground_client_id else {
            self.reset_foreground_to_headless_defaults();
            return;
        };
        let Some(client) = self.clients.get(&client_id) else {
            self.foreground_client_id = None;
            self.reset_foreground_to_headless_defaults();
            return;
        };

        let terminal_size = client.terminal_size;
        let host_cell_size = if self.app.state.kitty_graphics_enabled && client.cell_size.is_known()
        {
            client.cell_size
        } else {
            crate::kitty_graphics::HostCellSize::default()
        };
        let host_terminal_theme = client.host_terminal_theme;
        let host_terminal_appearance = client.host_terminal_appearance;
        let host_terminal_appearance_explicit = client.host_terminal_appearance_explicit;
        let outer_terminal_focus = client.outer_terminal_focus;

        self.effective_size = terminal_size;
        self.sync_runtime_view_geometry();
        self.app.state.outer_terminal_focus = outer_terminal_focus;
        self.app.state.host_cell_size = host_cell_size;
        let server_keybindings = self.server_keybindings.clone();
        apply_keybindings(&mut self.app, &server_keybindings);
        self.sync_visible_server_config_diagnostic(false);
        if outer_terminal_focus == Some(true) {
            self.app.state.mark_active_tab_seen();
        }
        self.app.set_host_terminal_state(
            host_terminal_theme,
            host_terminal_appearance,
            host_terminal_appearance_explicit,
        );
    }

    fn sync_visible_server_config_diagnostic(&mut self, uses_local_keybindings: bool) {
        let visible = if uses_local_keybindings {
            &self.server_config_diagnostic_without_keybindings
        } else {
            &self.server_config_diagnostic
        };
        if self.app.state.config_diagnostic == self.server_config_diagnostic
            || self.app.state.config_diagnostic == self.server_config_diagnostic_without_keybindings
        {
            self.app.state.config_diagnostic = visible.clone();
        }
    }

    fn reload_server_config(&mut self, notify_success: bool) -> crate::config::ConfigReloadReport {
        let server_keybindings = self.server_keybindings.clone();
        apply_keybindings(&mut self.app, &server_keybindings);
        let report = self.app.apply_config_from_disk(notify_success);
        self.app.take_config_reloaded_from_disk();
        self.server_keybindings = app_keybindings(&self.app);
        self.headless_size = self.app.state.headless_size;
        let (server_config_diagnostic, server_config_diagnostic_without_keybindings) =
            server_config_diagnostic_summaries(&report.diagnostics);
        self.server_config_diagnostic = server_config_diagnostic;
        self.server_config_diagnostic_without_keybindings =
            server_config_diagnostic_without_keybindings;
        self.sync_foreground_client_state();
        report
    }

    fn foreground_client_outer_focus(&self) -> Option<bool> {
        let client_id = self.foreground_client_id?;
        self.clients.get(&client_id)?.outer_terminal_focus
    }

    fn active_tab_suppresses_notifications(&self, is_active_tab: bool) -> bool {
        crate::app::actions::active_tab_suppresses_notifications(
            is_active_tab,
            self.foreground_client_outer_focus(),
        )
    }

    fn promote_client_to_foreground(&mut self, client_id: u64) -> bool {
        let stamp = self.allocate_activity_stamp();
        let Some(client) = self.clients.get_mut(&client_id) else {
            return false;
        };
        if !client.shell_surface_active {
            return false;
        }
        client.last_activity = stamp;

        let changed = self.foreground_client_id != Some(client_id);
        self.foreground_client_id = Some(client_id);
        self.sync_foreground_client_state();
        changed
    }

    fn promote_latest_remaining_client(&mut self) -> bool {
        let next_foreground = latest_shell_client(&self.clients);
        let changed = next_foreground != self.foreground_client_id;
        self.foreground_client_id = next_foreground;
        self.sync_foreground_client_state();
        changed
    }

    fn app_client_count(&self) -> usize {
        self.clients
            .values()
            .filter(|client| client.is_active_shell_client() && client.writer.is_some())
            .count()
    }

    fn client_supports_direct_graphics(&self, client_id: u64) -> bool {
        self.clients.get(&client_id).is_some_and(|client| {
            client.is_active_shell_client()
                && client.writer.is_some()
                && client.direct_graphics
                && client.pixel_mouse
        })
    }

    fn has_app_client(&self) -> bool {
        self.app_client_count() > 0
    }

    /// Resolve new workspace identities without a client, but poll Git only while attached.
    fn git_refresh_scheduled(&self) -> bool {
        self.has_app_client()
            || self.app.git_identity_refresh_requested
            || self.app.git_refresh_spawn_retry_pending
    }

    /// Pulls only titles reported dirty by the PTY parser. A focused pane title
    /// is forwarded as an independent client side effect; only sidebar title
    /// tokens require a UI render.
    fn sync_terminal_title_sources(
        &mut self,
        sources: &HashSet<crate::layout::PaneId>,
    ) -> (bool, bool) {
        let focused_source = self
            .foreground_window_title_target()
            .or_else(|| self.default_shell_target())
            .and_then(|target| {
                self.app
                    .state
                    .workspaces
                    .get(target.workspace_index)?
                    .tabs
                    .get(target.tab_index)
            })
            .map(|tab| tab.layout.focused())
            .is_some_and(|pane_id| sources.contains(&pane_id));
        let changes = self.app.sync_terminal_titles(sources);
        let outer_title_synced = focused_source && self.app.window_title_uses_terminal_title();
        if outer_title_synced {
            self.sync_window_title();
        }
        (
            self.app.terminal_title_sidebar_changed(&changes),
            outer_title_synced,
        )
    }

    fn foreground_window_title_target(&self) -> Option<crate::ui::TabSurfaceTarget> {
        self.foreground_client_id
            .filter(|client_id| {
                self.clients
                    .get(client_id)
                    .is_some_and(|client| client.is_active_shell_client())
            })
            .and_then(|client_id| self.shell_target_for_client(client_id))
    }

    /// Renders `ui.window_title` against the foreground client view. `None` means
    /// window titles are disabled or every token resolved empty, leaving the
    /// client on Herdr's default title.
    fn configured_window_title(&self) -> Option<String> {
        self.foreground_window_title_target()
            .map_or_else(
                || self.app.window_title(),
                |target| {
                    self.app
                        .window_title_for(target.workspace_index, target.tab_index)
                },
            )
            .and_then(|title| crate::config::sanitize_window_title_text(&title))
    }

    /// Pushes the configured outer window title to the foreground client when it
    /// changed so host terminal tabs and window managers follow the session.
    fn sync_window_title(&mut self) {
        let title = match &self.api_window_title {
            Some(title) => Some(title.clone()),
            None if self.app.window_title_configured() => self.configured_window_title(),
            None => return,
        };
        if let (Some(client_id), Some((sent_client_id, sent_title))) =
            (self.foreground_client_id, self.sent_window_title.as_ref())
        {
            if *sent_client_id == client_id && *sent_title == title {
                return;
            }
        }
        self.send_window_title(title);
    }

    /// Sends a window title and remembers it only when a foreground client took
    /// it, so the next client to attach is written to rather than skipped.
    fn send_window_title(&mut self, title: Option<String>) -> bool {
        let Some(client_id) = self.foreground_client_id else {
            self.sent_window_title = None;
            return false;
        };
        if self
            .clients
            .get(&client_id)
            .is_none_or(|client| client.writer.is_none())
        {
            self.sent_window_title = None;
            return false;
        }
        let sent = self.send_to_client(
            client_id,
            ServerMessage::WindowTitle {
                title: title.clone(),
            },
        );
        self.sent_window_title = sent.then_some((client_id, title));
        sent
    }

    fn handle_client_window_title_api(&mut self, id: String, title: Option<String>) -> String {
        use api::types::{ClientWindowTitleReason, ResponseResult};

        let title = match title {
            Some(title) => match crate::config::sanitize_window_title_text(&title) {
                Some(title) => Some(title),
                None => {
                    return serde_json::to_string(&api::types::ErrorResponse {
                        id,
                        error: api::types::ErrorBody {
                            code: "invalid_params".into(),
                            message: "window title is empty".into(),
                        },
                    })
                    .unwrap_or_else(|_| "{}".to_string());
                }
            },
            None => None,
        };
        let set_title = title.is_some();
        // An explicit title suppresses `ui.window_title` until it is cleared,
        // and clearing restores the configured title rather than only "herdr".
        self.api_window_title = title.clone();
        let title = title.or_else(|| self.configured_window_title());
        let changed = self.send_window_title(title);
        let reason = match (changed, set_title) {
            (true, true) => ClientWindowTitleReason::Set,
            (true, false) => ClientWindowTitleReason::Cleared,
            (false, _) => ClientWindowTitleReason::NoForegroundClient,
        };
        serde_json::to_string(&api::types::SuccessResponse {
            id,
            result: ResponseResult::ClientWindowTitle { changed, reason },
        })
        .unwrap_or_else(|_| "{}".to_string())
    }

    fn drain_client_config_reload_request(&mut self) {
        if !self.app.state.request_client_config_reload {
            return;
        }
        self.app.state.request_client_config_reload = false;
        self.send_to_all_clients(ServerMessage::ReloadSoundConfig);
    }

    /// Runs periodic timers, deferred notifications, git refresh, and session saves.
    fn handle_scheduled_tasks_headless(&mut self, now: Instant, geometry_dirty: bool) -> bool {
        if self.host_shutdown_requested() {
            return false;
        }
        let mut changed = self.app.reconcile_due_managed_agents(now);

        if self
            .app
            .config_diagnostic_deadline
            .is_some_and(|deadline| now >= deadline)
        {
            self.app.config_diagnostic_deadline = None;
            self.app.state.config_diagnostic = None;
            changed = true;
        }

        if self
            .app
            .toast_deadline
            .is_some_and(|deadline| now >= deadline)
        {
            self.app.toast_deadline = None;
            self.app.state.toast = None;
            changed = true;
        }

        if self
            .app
            .state
            .next_pending_agent_notification_deadline()
            .is_some_and(|deadline| now >= deadline)
        {
            let previous_toast = self.app.state.toast.clone();
            let mut deliveries = self.app.state.drain_due_agent_notifications(now);
            if !deliveries.is_empty() {
                self.app
                    .refresh_agent_notification_delivery_contexts(&mut deliveries);
                self.app.sync_toast_deadline(previous_toast);
                for delivery in &deliveries {
                    self.forward_agent_notification_delivery(delivery);
                }
                changed = true;
            }
        }

        if self
            .app
            .restored_worktree_validation_retry_at
            .is_some_and(|deadline| now >= deadline)
        {
            self.app.start_restored_worktree_validation(now);
        }

        if self.git_refresh_scheduled() {
            self.app.start_git_status_refresh_if_due(now);
        }

        if self
            .app
            .next_agent_manifest_update_check
            .is_some_and(|deadline| now >= deadline)
        {
            self.app.run_agent_manifest_update_check();
        }

        if self
            .app
            .session_save_deadline
            .is_some_and(|deadline| now >= deadline)
        {
            self.app.start_background_session_save();
        }

        if let Some(deadline) = self
            .app
            .agent_metadata_deadline
            .filter(|deadline| now >= *deadline)
        {
            self.app.expire_metadata_at(deadline, now);
            changed = true;
        }

        changed |= self.app.release_host_appearance_if_ready(now);
        changed |= self.app.handle_tab_bar_status_tasks(now);

        if geometry_dirty {
            self.app.pending_agent_resume_deadline = None;
        } else {
            self.app.sync_pending_agent_resume_deadline(now);
            changed |= self
                .app
                .start_pending_agent_resumes(now, self.app.pending_agent_resume_due(now));
        }
        changed
    }
}

impl Drop for HeadlessServer {
    fn drop(&mut self) {
        let staged_files = self
            .clients
            .drain()
            .flat_map(|(_, client)| client.staged_clipboard_files)
            .collect::<Vec<_>>();
        crate::server::clipboard_image::remove_files(staged_files);
        let _ = self.cleanup_sockets();
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

#[cfg(windows)]
fn spawn_windows_client_accept_thread(
    listener: LocalListener,
    should_quit: Arc<AtomicBool>,
    server_event_tx: mpsc::Sender<ServerEvent>,
) -> io::Result<std::thread::JoinHandle<()>> {
    crate::thread_spawn::spawn_named("herdr-client-accept", move || {
        let mut next_client_id = 1_u64;
        while !should_quit.load(Ordering::Acquire) {
            let stream = match listener.accept() {
                Ok(stream) => stream,
                Err(err) => {
                    if should_quit.load(Ordering::Acquire) {
                        break;
                    }
                    error!(err = %err, "client listener accept failed");
                    std::thread::sleep(Duration::from_millis(50));
                    continue;
                }
            };

            let client_id = next_client_id;
            next_client_id = next_client_id.saturating_add(1);

            if let Err(err) = stream.set_nonblocking(true) {
                warn!(err = %err, "failed to set client stream nonblocking");
                continue;
            }

            let should_quit = should_quit.clone();
            let server_event_tx = server_event_tx.clone();
            let spawned = crate::thread_spawn::spawn_named("herdr-client-conn", move || {
                if let Err(err) = crate::server::client_io::transport::handle_client_handshake(
                    stream,
                    client_id,
                    &server_event_tx,
                    &should_quit,
                ) {
                    debug!(client_id, err = %err, "client handshake failed");
                }
            });
            if let Err(err) = spawned {
                warn!(client_id, err = %err, "failed to spawn client connection thread; dropping connection");
            }
        }
    })
}

/// Sleep until a deadline, or pend forever if none.
async fn sleep_until_or_pending(deadline: Option<Instant>) {
    match deadline {
        Some(deadline) => tokio::time::sleep_until(tokio::time::Instant::from_std(deadline)).await,
        None => std::future::pending().await,
    }
}

fn server_config_diagnostic_summaries(diagnostics: &[String]) -> (Option<String>, Option<String>) {
    (
        config::config_diagnostic_summary(diagnostics),
        config::config_diagnostic_summary_without_keybindings(diagnostics),
    )
}

#[cfg(test)]
mod tests;
