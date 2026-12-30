//! Local-server reconnect supervisor for the ForeRSI terminal client.
//!
//! Remote multi-endpoint SSH bridging is disabled in ForeRSI (`--ssh` runs a local workspace).

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use interprocess::TryClone as _;

use super::{ClientEndpointId, ClientEndpointStatus, EndpointNegotiation, NativeEndpointTransport};
use crate::protocol::{ClientSurfaceSize, RenderEncoding};

const INITIAL_RETRY_DELAY: Duration = Duration::from_millis(500);
const MAX_LOCAL_RETRY_DELAY: Duration = Duration::from_secs(30);
const STABLE_CONNECTION_PERIOD: Duration = Duration::from_secs(60);

#[derive(Clone, Copy)]
pub(crate) struct EndpointConnectOptions {
    pub(crate) cols: u16,
    pub(crate) rows: u16,
    pub(crate) cell_width_px: u32,
    pub(crate) cell_height_px: u32,
    pub(crate) pixel_geometry_exact: bool,
    pub(crate) pixel_mouse: bool,
    pub(crate) surface_size: ClientSurfaceSize,
    pub(crate) endpoint_keybindings: bool,
    pub(crate) mouse_capture: bool,
}

pub(crate) enum EndpointSupervisorEvent {
    Status {
        endpoint_id: ClientEndpointId,
        generation: u64,
        status: ClientEndpointStatus,
        message: String,
    },
    Connected {
        endpoint_id: ClientEndpointId,
        generation: u64,
        reader: crate::ipc::LocalStream,
        writer: NativeEndpointTransport,
        negotiation: EndpointNegotiation,
    },
}

struct ReconnectState {
    path: PathBuf,
    attempts: u32,
    next_attempt: Option<Instant>,
    in_flight: bool,
    cancelled: Arc<AtomicBool>,
    completed: Arc<AtomicBool>,
    generation: Option<u64>,
    ready_since: Option<Instant>,
}

impl ReconnectState {
    fn new(path: PathBuf, now: Instant) -> Self {
        Self {
            path,
            attempts: 0,
            next_attempt: Some(now),
            in_flight: false,
            cancelled: Arc::new(AtomicBool::new(false)),
            completed: Arc::new(AtomicBool::new(true)),
            generation: None,
            ready_since: None,
        }
    }
}

impl Drop for ReconnectState {
    fn drop(&mut self) {
        self.cancelled.store(true, Ordering::Release);
    }
}

struct AttemptCompletion(Arc<AtomicBool>);

impl Drop for AttemptCompletion {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

pub(crate) struct EndpointSupervisors {
    endpoints: HashMap<ClientEndpointId, ReconnectState>,
    next_generation: u64,
    shutdown: Arc<AtomicBool>,
}

impl EndpointSupervisors {
    pub(crate) fn new(_profiles: &[super::SavedSshEndpoint], _now: Instant) -> Self {
        Self {
            endpoints: HashMap::new(),
            next_generation: 2,
            shutdown: Arc::new(AtomicBool::new(false)),
        }
    }

    pub(crate) fn add_local(&mut self, path: PathBuf, generation: Option<u64>, now: Instant) {
        let mut state = ReconnectState::new(path, now);
        state.generation = generation;
        if generation.is_some() {
            state.next_attempt = None;
        }
        self.endpoints.insert(ClientEndpointId::Local, state);
    }

    #[allow(dead_code)]
    pub(crate) fn reconcile_profiles(
        &mut self,
        _profiles: &[super::SavedSshEndpoint],
        _now: Instant,
    ) -> Vec<ClientEndpointId> {
        Vec::new()
    }

    pub(crate) fn spawn_due(
        &mut self,
        now: Instant,
        options: EndpointConnectOptions,
        event_tx: &tokio::sync::mpsc::Sender<EndpointSupervisorEvent>,
    ) {
        for (endpoint_id, state) in &mut self.endpoints {
            if state.cancelled.load(Ordering::Acquire) && state.completed.load(Ordering::Acquire) {
                state.in_flight = false;
            }
            if state.in_flight
                || !state.completed.load(Ordering::Acquire)
                || state.next_attempt.is_none_or(|deadline| deadline > now)
            {
                continue;
            }
            state.in_flight = true;
            state.cancelled = Arc::new(AtomicBool::new(false));
            let cancelled = Arc::clone(&state.cancelled);
            state.completed = Arc::new(AtomicBool::new(false));
            let completed = Arc::clone(&state.completed);
            state.next_attempt = None;
            let generation = self.next_generation;
            state.generation = Some(generation);
            self.next_generation = self.next_generation.saturating_add(1);

            let endpoint_id = endpoint_id.clone();
            let path = state.path.clone();
            let event_tx = event_tx.clone();
            let shutdown = self.shutdown.clone();
            tokio::spawn(async move {
                if shutdown.load(Ordering::Acquire) {
                    completed.store(true, Ordering::Release);
                    return;
                }
                let task_endpoint_id = endpoint_id.clone();
                let result = tokio::task::spawn_blocking(move || {
                    connect_local_once(
                        &path,
                        options,
                        endpoint_id,
                        generation,
                        cancelled,
                        completed,
                    )
                })
                .await;
                let event = match result {
                    Ok(Ok(event)) => event,
                    Ok(Err(error)) => EndpointSupervisorEvent::Status {
                        endpoint_id: task_endpoint_id,
                        generation,
                        status: if failure_needs_attention(&error) {
                            ClientEndpointStatus::Attention
                        } else {
                            ClientEndpointStatus::Reconnecting
                        },
                        message: error.to_string(),
                    },
                    Err(error) => EndpointSupervisorEvent::Status {
                        endpoint_id: task_endpoint_id,
                        generation,
                        status: ClientEndpointStatus::Reconnecting,
                        message: format!("endpoint connection task stopped unexpectedly: {error}"),
                    },
                };
                if !shutdown.load(Ordering::Acquire) {
                    let _ = event_tx.send(event).await;
                }
            });
        }
    }

    pub(crate) fn record_status(
        &mut self,
        endpoint_id: &ClientEndpointId,
        generation: u64,
        status: ClientEndpointStatus,
        now: Instant,
    ) -> bool {
        let Some(state) = self.endpoints.get_mut(endpoint_id) else {
            return false;
        };
        if state.generation != Some(generation) {
            return false;
        }
        state.in_flight = false;
        match status {
            ClientEndpointStatus::Online => {
                state.attempts = 0;
                state.next_attempt = None;
            }
            ClientEndpointStatus::Attention | ClientEndpointStatus::Disabled => {
                state.ready_since = None;
                state.next_attempt = None;
            }
            ClientEndpointStatus::Connecting | ClientEndpointStatus::Reconnecting => {
                if state.ready_since.take().is_some_and(|ready| {
                    now.saturating_duration_since(ready) >= STABLE_CONNECTION_PERIOD
                }) {
                    state.attempts = 0;
                }
                state.attempts = state.attempts.saturating_add(1);
                let shift = state.attempts.saturating_sub(1).min(6);
                let delay = INITIAL_RETRY_DELAY
                    .saturating_mul(1u32 << shift)
                    .min(MAX_LOCAL_RETRY_DELAY);
                state.next_attempt = Some(now + delay);
            }
        }
        true
    }

    pub(crate) fn host_power_event(
        &mut self,
        _event: crate::platform::HostPowerEvent,
        _now: Instant,
    ) -> bool {
        false
    }

    #[cfg(unix)]
    pub(crate) fn user_activity(&mut self, _now: Instant) {}

    pub(crate) fn received(&mut self, _endpoint_id: &ClientEndpointId, _generation: u64) {}

    pub(crate) fn mark_ready(
        &mut self,
        endpoint_id: &ClientEndpointId,
        generation: u64,
        now: Instant,
    ) {
        if let Some(state) = self
            .endpoints
            .get_mut(endpoint_id)
            .filter(|state| state.generation == Some(generation))
        {
            state.ready_since.get_or_insert(now);
        }
    }

    pub(crate) fn retry_now(&mut self, endpoint_id: &ClientEndpointId, now: Instant) -> bool {
        let Some(state) = self.endpoints.get_mut(endpoint_id) else {
            return false;
        };
        if state.in_flight || state.next_attempt.is_none() {
            return false;
        }
        state.attempts = 0;
        state.next_attempt = Some(now);
        true
    }

    pub(crate) fn disconnected(
        &mut self,
        endpoint_id: &ClientEndpointId,
        generation: u64,
        now: Instant,
    ) -> bool {
        self.record_status(
            endpoint_id,
            generation,
            ClientEndpointStatus::Reconnecting,
            now,
        )
    }
}

impl Drop for EndpointSupervisors {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Release);
    }
}

fn connect_local_once(
    path: &std::path::Path,
    options: EndpointConnectOptions,
    endpoint_id: ClientEndpointId,
    generation: u64,
    cancelled: Arc<AtomicBool>,
    completed: Arc<AtomicBool>,
) -> Result<EndpointSupervisorEvent, std::io::Error> {
    let completion = AttemptCompletion(completed);
    if cancelled.load(Ordering::Acquire) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::ConnectionAborted,
            "connection attempt cancelled",
        ));
    }
    let mut stream = crate::ipc::connect_local_stream_cancellable(
        path,
        &cancelled,
        Instant::now() + super::super::handshake::LOCAL_HANDSHAKE_READ_TIMEOUT,
    )
    .map_err(|error| {
        if error.kind() == std::io::ErrorKind::NotFound {
            std::io::Error::new(
                std::io::ErrorKind::ConnectionRefused,
                "Local is unavailable; start its server to reconnect",
            )
        } else {
            error
        }
    })?;
    let handshake = super::super::do_handshake(
        &mut stream,
        options.cols,
        options.rows,
        options.cell_width_px,
        options.cell_height_px,
        super::super::HandshakePixelCapabilities {
            exact_geometry: options.pixel_geometry_exact,
            sgr_mouse: options.pixel_mouse,
        },
        Some(options.surface_size),
        options.endpoint_keybindings,
        options.mouse_capture,
        false,
        true,
        &cancelled,
    )
    .map_err(handshake_error)?;
    if cancelled.load(Ordering::Acquire) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::ConnectionAborted,
            "connection attempt cancelled",
        ));
    }
    if handshake.encoding != RenderEncoding::SemanticFrame {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "endpoint did not negotiate the semantic client shell",
        ));
    }
    let negotiation = EndpointNegotiation::new(
        handshake.endpoint_methods.unwrap_or_default(),
        handshake.endpoint_capabilities.unwrap_or_default(),
    );
    let reader = stream.try_clone()?;
    let writer = NativeEndpointTransport::with_lifetime(stream, completion)?;
    Ok(EndpointSupervisorEvent::Connected {
        endpoint_id,
        generation,
        reader,
        writer,
        negotiation,
    })
}

fn failure_needs_attention(error: &std::io::Error) -> bool {
    matches!(
        error.kind(),
        std::io::ErrorKind::PermissionDenied
            | std::io::ErrorKind::InvalidInput
            | std::io::ErrorKind::Unsupported
    )
}

fn handshake_error(error: crate::client::ClientError) -> std::io::Error {
    use crate::client::ClientError;
    use crate::protocol::FramingError;
    match error {
        ClientError::ConnectionFailed(error) | ClientError::ConnectionLost(error) => error,
        ClientError::HandshakeRejected { error, .. } => {
            std::io::Error::new(std::io::ErrorKind::Unsupported, error)
        }
        ClientError::Protocol(FramingError::Io(error)) => error,
        ClientError::Protocol(error) => {
            std::io::Error::new(std::io::ErrorKind::InvalidData, error.to_string())
        }
        ClientError::ServerShutdown { reason } => std::io::Error::new(
            std::io::ErrorKind::ConnectionAborted,
            reason.unwrap_or_else(|| "server shut down during handshake".into()),
        ),
    }
}
