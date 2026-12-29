use crate::detect::Agent;
use crate::terminal::TerminalId;

use super::TerminalState;

mod dormant;
mod hook_arbitration;
mod managed_agent;
mod session_resume;

pub(super) fn test_terminal() -> TerminalState {
    TerminalState::new(TerminalId::alloc(), "/tmp".into())
}

pub(super) fn test_session_path(name: &str) -> String {
    std::env::current_dir()
        .unwrap()
        .join(name)
        .display()
        .to_string()
}

pub(super) fn anchor_full_lifecycle_session(
    terminal: &mut TerminalState,
    agent: Agent,
    source: &str,
    agent_label: &str,
    session_ref: crate::agent_meta::resume::AgentSessionRef,
) {
    terminal.set_detected_state(Some(agent), terminal.fallback_state);
    terminal.set_persisted_agent_session(crate::agent_meta::resume::PersistedAgentSession {
        source: source.into(),
        agent: agent_label.into(),
        session_ref,
    });
}
