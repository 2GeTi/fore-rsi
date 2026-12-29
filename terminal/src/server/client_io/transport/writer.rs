//! Prioritized outbound client writer queue, backpressure lanes, and writer thread loop.
//!
//! Every connected client gets a single exclusive [`ClientWriterReceiver`] moved
//! into its writer thread and a cloneable [`ClientWriter`] held by the server:
//! - Control lane (`control`): unbounded reliable FIFO for shutdowns, snapshots,
//!   notifications, clipboard writes, and endpoint replies; always drained first.
//! - Ordered render lane (`ordered`): bounded to at most one promoted prior
//!   render plus one ordered frame so direct graphics stay serialized without
//!   unbounded buffering; drained second.
//! - Latest render slot (`render`): capacity-1 droppable slot so slow consumers
//!   cannot accumulate stale frame lag; drained last.
//!
//! Teardown symmetry:
//! - [`SenderLease`] tracks live sender handles via RAII; when the last sender
//!   drops, the writer thread wakes, drains queued items, and exits.
//! - [`ClientWriterReceiver`] closes the queue and clears queued frames in
//!   `Drop`, guaranteeing writers cannot leak or stay open across panics or
//!   failed thread spawns.

use std::collections::VecDeque;
use std::io::Write;
use std::sync::mpsc::{SendError, TrySendError};
use std::sync::{Arc, Condvar, Mutex};

use tokio::sync::mpsc;
use tracing::debug;

use crate::ipc::LocalStream;
use crate::protocol::{self, ServerMessage};

use super::ServerEvent;

/// Channels owned by the server side of a client writer thread.
#[derive(Clone, Debug)]
pub(crate) struct ClientWriter {
    /// Reliable control messages such as shutdown, notifications, and clipboard writes.
    pub(crate) control: ClientControlWriter,
    /// Droppable render messages. Capacity is one so slow clients cannot build lag.
    pub(crate) render: ClientRenderWriter,
}

impl ClientWriter {
    fn from_queue(queue: Arc<ClientWriterQueue>) -> Self {
        Self {
            control: ClientControlWriter::new(queue.clone()),
            render: ClientRenderWriter::new(queue),
        }
    }

    /// Drops render-lane work that has not yet been claimed by the writer.
    pub(crate) fn discard_pending_render(&self) {
        self.render.lease.queue.discard_pending_render();
    }

    #[cfg(all(test, unix))]
    pub(crate) fn test_paused() -> Self {
        Self::from_queue(ClientWriterQueue::new())
    }

    #[cfg(all(test, unix))]
    pub(crate) fn test_drain(&self) -> Vec<Vec<u8>> {
        let mut state = self.render.lease.queue.lock_state();
        let mut frames = state.control.drain(..).collect::<Vec<_>>();
        frames.extend(state.ordered.drain(..));
        frames.extend(state.render.take());
        frames
    }

    #[cfg(test)]
    pub(crate) fn test_fill_render(&self, data: Vec<u8>) {
        self.render.try_send(data).unwrap();
    }

    #[cfg(test)]
    pub(crate) fn test_close(&self) {
        self.render.lease.queue.close_writer();
    }

    #[cfg(test)]
    pub(crate) fn test_channel(
        control: std::sync::mpsc::Sender<Vec<u8>>,
        render: std::sync::mpsc::SyncSender<Vec<u8>>,
    ) -> Self {
        let (mut writer, receiver) = channel();
        writer.render.test_render = Some(render.clone());
        std::thread::spawn(move || {
            while let Some(item) = receiver.recv() {
                let sent = match item {
                    ClientWriteItem::Control(data) => control.send(data).is_ok(),
                    ClientWriteItem::Render(data) => render.send(data).is_ok(),
                };
                if !sent {
                    break;
                }
            }
        });
        writer
    }
}

/// Reliable control-lane handle for a client connection.
#[derive(Clone, Debug)]
pub(crate) struct ClientControlWriter {
    lease: SenderLease,
}

impl ClientControlWriter {
    fn new(queue: Arc<ClientWriterQueue>) -> Self {
        Self {
            lease: SenderLease::new(queue),
        }
    }

    pub(crate) fn send(&self, data: Vec<u8>) -> Result<(), SendError<Vec<u8>>> {
        self.lease.queue.send_control(data)
    }
}

/// Bounded render-lane handle for a client connection.
#[derive(Clone, Debug)]
pub(crate) struct ClientRenderWriter {
    lease: SenderLease,
    #[cfg(test)]
    test_render: Option<std::sync::mpsc::SyncSender<Vec<u8>>>,
}

impl ClientRenderWriter {
    fn new(queue: Arc<ClientWriterQueue>) -> Self {
        Self {
            lease: SenderLease::new(queue),
            #[cfg(test)]
            test_render: None,
        }
    }

    pub(crate) fn try_send(&self, data: Vec<u8>) -> Result<(), TrySendError<Vec<u8>>> {
        #[cfg(test)]
        if let Some(sender) = &self.test_render {
            return sender.try_send(data);
        }
        self.lease.queue.try_send_render(data)
    }

    pub(crate) fn send_ordered(&self, data: Vec<u8>) -> Result<(), TrySendError<Vec<u8>>> {
        self.lease.queue.send_ordered(data)
    }
}

/// Exclusive consumer handle owned by the client writer thread.
///
/// Dropping this handle closes the queue and releases any buffered frames so
/// producers immediately observe disconnection on every exit path.
#[derive(Debug)]
pub(super) struct ClientWriterReceiver {
    queue: Arc<ClientWriterQueue>,
}

impl ClientWriterReceiver {
    pub(super) fn recv(&self) -> Option<ClientWriteItem> {
        self.queue.recv()
    }

    #[cfg(test)]
    pub(super) fn close(&self) {
        self.queue.close_writer();
    }
}

impl Drop for ClientWriterReceiver {
    fn drop(&mut self) {
        self.queue.close_writer();
    }
}

/// Creates a paired producer [`ClientWriter`] and exclusive [`ClientWriterReceiver`].
pub(super) fn channel() -> (ClientWriter, ClientWriterReceiver) {
    let queue = ClientWriterQueue::new();
    (
        ClientWriter::from_queue(queue.clone()),
        ClientWriterReceiver { queue },
    )
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum ClientWriteItem {
    Control(Vec<u8>),
    Render(Vec<u8>),
}

/// RAII token tracking one live sender reference on a [`ClientWriterQueue`].
#[derive(Debug)]
struct SenderLease {
    queue: Arc<ClientWriterQueue>,
}

impl SenderLease {
    fn new(queue: Arc<ClientWriterQueue>) -> Self {
        queue.add_sender();
        Self { queue }
    }
}

impl Clone for SenderLease {
    fn clone(&self) -> Self {
        self.queue.add_sender();
        Self {
            queue: self.queue.clone(),
        }
    }
}

impl Drop for SenderLease {
    fn drop(&mut self) {
        self.queue.remove_sender();
    }
}

#[derive(Debug)]
enum QueueStatus {
    Open { senders: usize },
    Closed,
}

#[derive(Debug)]
struct ClientWriterQueue {
    state: Mutex<ClientWriterQueueState>,
    ready: Condvar,
}

#[derive(Debug)]
struct ClientWriterQueueState {
    control: VecDeque<Vec<u8>>,
    ordered: VecDeque<Vec<u8>>,
    render: Option<Vec<u8>>,
    status: QueueStatus,
}

impl ClientWriterQueue {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(ClientWriterQueueState {
                control: VecDeque::new(),
                ordered: VecDeque::new(),
                render: None,
                status: QueueStatus::Open { senders: 0 },
            }),
            ready: Condvar::new(),
        })
    }

    fn add_sender(&self) {
        let mut state = self.lock_state();
        if let QueueStatus::Open { senders } = &mut state.status {
            *senders = senders.saturating_add(1);
        }
    }

    fn remove_sender(&self) {
        let mut state = self.lock_state();
        if let QueueStatus::Open { senders } = &mut state.status {
            *senders = senders.saturating_sub(1);
            if *senders == 0 {
                self.ready.notify_one();
            }
        }
    }

    fn send_control(&self, data: Vec<u8>) -> Result<(), SendError<Vec<u8>>> {
        let mut state = self.lock_state();
        if matches!(state.status, QueueStatus::Closed) {
            return Err(SendError(data));
        }
        state.control.push_back(data);
        self.ready.notify_one();
        Ok(())
    }

    fn try_send_render(&self, data: Vec<u8>) -> Result<(), TrySendError<Vec<u8>>> {
        let mut state = self.lock_state();
        if matches!(state.status, QueueStatus::Closed) {
            return Err(TrySendError::Disconnected(data));
        }
        if state.render.is_some() {
            return Err(TrySendError::Full(data));
        }
        state.render = Some(data);
        self.ready.notify_one();
        Ok(())
    }

    fn discard_pending_render(&self) {
        let mut state = self.lock_state();
        state.render = None;
        state.ordered.clear();
    }

    fn send_ordered(&self, data: Vec<u8>) -> Result<(), TrySendError<Vec<u8>>> {
        let mut state = self.lock_state();
        if matches!(state.status, QueueStatus::Closed) {
            return Err(TrySendError::Disconnected(data));
        }
        if !state.ordered.is_empty() {
            return Err(TrySendError::Full(data));
        }
        if let Some(older) = state.render.take() {
            state.ordered.push_back(older);
        }
        state.ordered.push_back(data);
        self.ready.notify_one();
        Ok(())
    }

    fn recv(&self) -> Option<ClientWriteItem> {
        let mut state = self.lock_state();
        loop {
            if let Some(data) = state.control.pop_front() {
                return Some(ClientWriteItem::Control(data));
            }
            if let Some(data) = state.ordered.pop_front() {
                return Some(ClientWriteItem::Render(data));
            }
            if let Some(data) = state.render.take() {
                return Some(ClientWriteItem::Render(data));
            }
            match state.status {
                QueueStatus::Closed | QueueStatus::Open { senders: 0 } => return None,
                QueueStatus::Open { .. } => {
                    state = self
                        .ready
                        .wait(state)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                }
            }
        }
    }

    fn close_writer(&self) {
        let mut state = self.lock_state();
        state.status = QueueStatus::Closed;
        state.control.clear();
        state.ordered.clear();
        state.render = None;
        self.ready.notify_all();
    }

    fn lock_state(&self) -> std::sync::MutexGuard<'_, ClientWriterQueueState> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

/// Queues a `ServerShutdown` control frame for a client that was never registered.
pub(super) fn send_shutdown_to_unregistered_client(writer: &ClientWriter) {
    let mut framed = Vec::new();
    if protocol::write_message(
        &mut framed,
        &ServerMessage::ServerShutdown {
            reason: Some("server is shutting down".to_owned()),
        },
    )
    .is_ok()
    {
        let _ = writer.control.send(framed);
    }
}

/// Runs the blocking client writer thread, prioritizing control frames over renders.
///
/// Emits `ServerEvent::ClientWriterDrained` immediately after claiming a render
/// frame so the main loop can prepare the next frame while the socket write runs,
/// and emits `ServerEvent::ClientDisconnected` if writing or flushing fails.
/// Dropping `receiver` on exit guarantees the queue transitions to `Closed`.
pub(super) fn run_writer_loop(
    mut stream: LocalStream,
    client_id: u64,
    receiver: ClientWriterReceiver,
    server_event_tx: mpsc::Sender<ServerEvent>,
) {
    while let Some(item) = receiver.recv() {
        let written = match item {
            ClientWriteItem::Control(data) => write_framed_bytes(&mut stream, &data),
            ClientWriteItem::Render(data) => {
                let _ =
                    server_event_tx.blocking_send(ServerEvent::ClientWriterDrained { client_id });
                write_framed_bytes(&mut stream, &data)
            }
        };
        if !written {
            let _ = server_event_tx.blocking_send(ServerEvent::ClientDisconnected { client_id });
            break;
        }
    }
    drop(receiver);
    debug!("client writer thread exiting");
}

pub(super) fn write_framed_bytes(stream: &mut LocalStream, data: &[u8]) -> bool {
    #[cfg(unix)]
    let result = crate::platform::write_client_stream(stream, data);
    #[cfg(windows)]
    let result = stream.write_all(data);
    if let Err(err) = result {
        debug!(err = %err, "client write failed, closing writer");
        return false;
    }
    if let Err(err) = stream.flush() {
        debug!(err = %err, "client flush failed, closing writer");
        return false;
    }
    true
}
