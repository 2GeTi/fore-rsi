//! Disabled SSH endpoint catalog reloader (ForeRSI uses single local sessions).

use crate::client::*;

pub(in crate::client) fn watch_profiles(
    _event_tx: tokio::sync::mpsc::Sender<ClientLoopEvent>,
    _should_quit: Arc<AtomicBool>,
) {
}

pub(in crate::client) fn apply_profiles(
    _state: &mut ClientState,
    _endpoints: &mut endpoint::EndpointRegistry,
    _commands: &mut crate::client::host::endpoint_commands::EndpointCommands,
    _supervisors: &mut endpoint::EndpointSupervisors,
    _catalog: &mut endpoint::EndpointCatalog,
    _profiles: Vec<endpoint::SavedSshEndpoint>,
    _now: std::time::Instant,
) -> bool {
    false
}
