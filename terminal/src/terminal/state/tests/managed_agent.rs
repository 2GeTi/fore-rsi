use std::time::{Duration, Instant};

use crate::detect::{Agent, AgentState};

use super::{anchor_full_lifecycle_session, test_session_path, test_terminal};

#[test]
fn managed_agent_readiness_tracks_detection_state() {
    let mut terminal = test_terminal();
    let now = Instant::now();
    terminal.begin_managed_agent(
        "reviewer".into(),
        Agent::Pi,
        now,
        Duration::from_millis(100),
        Duration::from_secs(1),
    );
    terminal.set_detected_state(Some(Agent::Pi), AgentState::Unknown);

    assert!(terminal.managed_agent_launch_pending());
    assert!(!terminal.managed_agent_interactive_ready());
    assert!(terminal.reconcile_managed_agent_at(now + Duration::from_millis(100), false));
    assert!(terminal.managed_agent_launch_pending());

    terminal.set_detected_state(Some(Agent::Pi), AgentState::Blocked);
    assert!(terminal.reconcile_managed_agent_at(now + Duration::from_millis(102), false));
    assert!(terminal.managed_agent_launch_pending());
    assert!(!terminal.managed_agent_interactive_ready());
    assert_eq!(terminal.next_managed_agent_deadline(), None);
    assert_eq!(terminal.agent_name.as_deref(), Some("reviewer"));
    assert!(!terminal.reconcile_managed_agent_at(now + Duration::from_secs(2), false));
    assert_eq!(terminal.agent_name.as_deref(), Some("reviewer"));

    terminal.set_detected_state(Some(Agent::Pi), AgentState::Idle);
    assert!(terminal.reconcile_managed_agent_at(now + Duration::from_secs(2), false));
    assert!(!terminal.managed_agent_launch_pending());
    assert!(terminal.managed_agent_interactive_ready());

    terminal.set_detected_state(None, AgentState::Unknown);
    assert!(terminal.managed_agent_interactive_ready());
    assert!(!terminal.reconcile_managed_agent_at(now + Duration::from_secs(2), false));
    assert_eq!(terminal.agent_name.as_deref(), Some("reviewer"));
    assert!(terminal.reconcile_managed_agent_at(now + Duration::from_secs(2), true));
    assert_eq!(terminal.agent_name, None);
}

#[test]
fn managed_agent_working_state_confirms_startup() {
    let mut terminal = test_terminal();
    let now = Instant::now();
    terminal.begin_managed_agent(
        "reviewer".into(),
        Agent::Pi,
        now,
        Duration::from_millis(100),
        Duration::from_secs(1),
    );
    terminal.set_detected_state(Some(Agent::Pi), AgentState::Working);

    assert!(terminal.reconcile_managed_agent_at(now + Duration::from_millis(100), false));
    assert!(!terminal.managed_agent_launch_pending());
    assert!(terminal.managed_agent_interactive_ready());
}

#[test]
fn codex_managed_readiness_requires_current_prompt_without_idle() {
    let now = Instant::now();
    let mut terminal = test_terminal();
    terminal.begin_managed_agent(
        "reviewer".into(),
        Agent::Codex,
        now,
        Duration::from_millis(100),
        Duration::from_secs(1),
    );
    terminal.set_detected_state(Some(Agent::Codex), AgentState::Unknown);
    terminal.observe_codex_prompt_ready(true);
    terminal.reconcile_managed_agent_at(now, false);
    assert!(!terminal.managed_agent_interactive_ready());
    terminal.observe_codex_prompt_ready(false);
    assert!(terminal.reconcile_managed_agent_at(now + Duration::from_millis(100), false));
    assert!(!terminal.managed_agent_interactive_ready());

    terminal.observe_codex_prompt_ready(true);
    assert!(terminal.reconcile_managed_agent_at(now + Duration::from_millis(101), false));
    assert!(terminal.managed_agent_interactive_ready());
    assert_eq!(terminal.state, AgentState::Unknown);
    terminal.observe_codex_prompt_ready(false);
    assert!(terminal.managed_agent_interactive_ready());

    terminal.begin_managed_agent(
        "next".into(),
        Agent::Codex,
        now,
        Duration::ZERO,
        Duration::from_secs(1),
    );
    terminal.reconcile_managed_agent_at(now, false);
    assert!(!terminal.managed_agent_interactive_ready());

    terminal.set_detected_state(Some(Agent::Codex), AgentState::Blocked);
    assert!(terminal.reconcile_managed_agent_at(now, false));
    terminal.observe_codex_prompt_ready(false);
    terminal.set_detected_state(Some(Agent::Codex), AgentState::Unknown);
    assert!(!terminal.reconcile_managed_agent_at(now, false));
    terminal.observe_codex_prompt_ready(true);
    assert!(terminal.reconcile_managed_agent_at(now, false));
    assert!(terminal.managed_agent_interactive_ready());
}

#[test]
fn managed_agent_mismatch_and_timeout_release_name() {
    let now = Instant::now();
    let mut mismatch = test_terminal();
    mismatch.begin_managed_agent(
        "reviewer".into(),
        Agent::Pi,
        now,
        Duration::ZERO,
        Duration::from_secs(1),
    );
    mismatch.set_detected_state(Some(Agent::Codex), AgentState::Idle);
    assert!(mismatch.reconcile_managed_agent_at(now, false));
    assert_eq!(mismatch.agent_name, None);
    assert_eq!(mismatch.managed_agent_kind(), None);

    let mut timed_out = test_terminal();
    timed_out.begin_managed_agent(
        "reviewer".into(),
        Agent::Pi,
        now,
        Duration::from_millis(10),
        Duration::from_millis(20),
    );
    timed_out.set_managed_agent_launch_session(crate::agent_meta::resume::PersistedAgentSession {
        source: "herdr:codex".into(),
        agent: "codex".into(),
        session_ref: crate::agent_meta::resume::AgentSessionRef::id("codex-session").unwrap(),
    });
    assert!(timed_out.reconcile_managed_agent_at(now + Duration::from_millis(20), false));
    assert_eq!(timed_out.agent_name, None);
    assert_eq!(timed_out.managed_agent_kind(), None);
    assert!(timed_out.persisted_agent_session.is_none());
}

#[test]
fn border_label_prefers_manual_label_over_agent_label() {
    let mut terminal = test_terminal();
    terminal.set_detected_state(Some(Agent::Claude), AgentState::Idle);

    assert_eq!(terminal.border_label(false), None);
    assert_eq!(terminal.border_label(true).as_deref(), Some("claude"));

    terminal.set_manual_label(" reviewer ".into());
    assert_eq!(terminal.border_label(false).as_deref(), Some("reviewer"));
    assert_eq!(terminal.border_label(true).as_deref(), Some("reviewer"));

    terminal.set_manual_label("   ".into());
    assert_eq!(terminal.border_label(true).as_deref(), Some("claude"));

    terminal.set_manual_label("reviewer".into());
    terminal.clear_manual_label();
    assert_eq!(terminal.border_label(true).as_deref(), Some("claude"));
}

#[test]
fn managed_agent_name_survives_native_session_replacement() {
    let mut terminal = test_terminal();
    let now = Instant::now();
    terminal.begin_managed_agent(
        "reviewer".into(),
        Agent::OpenCode,
        now,
        Duration::ZERO,
        Duration::from_secs(1),
    );
    terminal.set_detected_state(Some(Agent::OpenCode), AgentState::Idle);
    assert!(terminal.reconcile_managed_agent_at(now, false));

    for session in ["opencode-old", "opencode-new"] {
        terminal
            .set_agent_session_ref_for_session_start(
                "herdr:opencode".into(),
                "opencode".into(),
                crate::agent_meta::resume::AgentSessionRef::id(session),
                None,
                Some("select".into()),
            )
            .expect("managed session should be accepted");
    }

    assert_eq!(terminal.agent_name.as_deref(), Some("reviewer"));
    assert!(terminal.managed_agent_interactive_ready());
    assert_eq!(
        terminal
            .persisted_agent_session
            .as_ref()
            .map(|session| session.session_ref.value.as_str()),
        Some("opencode-new")
    );
}

#[test]
fn a_process_exit_observation_alone_does_not_free_the_name() {
    // The pane keeps reporting the same agent throughout: this models a
    // process-exit observation that is wrong (the agent is still running),
    // which is what `agent_alias_survives_detection_uncertainty_...`
    // already refuses to let destroy the name through the detection path.
    let now = Instant::now();
    let mut terminal = test_terminal();
    terminal.set_detected_state(Some(Agent::Pi), AgentState::Working);
    terminal.set_agent_name("reviewer".into());

    // Contract today: losing detection does not cost the pane its name.
    terminal.set_detected_state(None, AgentState::Unknown);
    assert_eq!(
        terminal.agent_name.as_deref(),
        Some("reviewer"),
        "detection uncertainty must not release the name"
    );
    terminal.set_detected_state(Some(Agent::Pi), AgentState::Working);

    // A single process-exit observation for that same agent destroys it.
    let exit = terminal.set_detected_state_with_screen_signals_at(
        Some(Agent::Pi),
        AgentState::Idle,
        false,
        false,
        false,
        true,
        now,
    );
    assert!(exit.agent_released);
    assert_eq!(
        terminal.agent_name.as_deref(),
        Some("reviewer"),
        "a process-exit observation for the still-detected agent must not \
         destroy a name that detection uncertainty is allowed to keep"
    );

    // And the agent proving it is alive again must not leave the pane
    // permanently unreachable by the name its owner assigned.
    terminal.set_detected_agent_process_at(Agent::Pi, now + Duration::from_secs(1));
    assert_eq!(
        terminal.agent_name.as_deref(),
        Some("reviewer"),
        "the name must still resolve once the agent is observed alive again"
    );
    assert_eq!(terminal.detected_agent, Some(Agent::Pi));
}

#[test]
fn a_confirmed_agent_exit_still_frees_the_name_for_reuse() {
    // The other side of `a_process_exit_observation_alone_does_not_free_the_name`:
    // once the agent is actually gone from the pane the name must be
    // released, so `agent start` can reuse it.
    let now = Instant::now();
    let mut terminal = test_terminal();
    terminal.set_detected_state(Some(Agent::Pi), AgentState::Working);
    terminal.set_agent_name("reviewer".into());

    terminal.set_detected_state_with_screen_signals_at(
        Some(Agent::Pi),
        AgentState::Idle,
        false,
        false,
        false,
        true,
        now,
    );
    assert_eq!(terminal.agent_name.as_deref(), Some("reviewer"));

    // The agent really is gone: the next observation finds no agent while
    // the recorded exit still stands.
    terminal.set_detected_state_with_screen_signals_at(
        None,
        AgentState::Unknown,
        false,
        false,
        false,
        false,
        now + Duration::from_secs(1),
    );
    assert_eq!(
        terminal.agent_name, None,
        "a confirmed exit must release the name"
    );
    assert!(!terminal.is_agent_terminal());
}

#[test]
fn agent_alias_survives_detection_uncertainty_and_reported_release_but_not_replacement() {
    let mut terminal = test_terminal();
    terminal.set_detected_state(Some(Agent::Pi), AgentState::Working);
    terminal.set_agent_name("reviewer".into());

    terminal.set_detected_state(None, AgentState::Unknown);
    assert_eq!(terminal.agent_name.as_deref(), Some("reviewer"));

    terminal.set_detected_state(Some(Agent::Codex), AgentState::Idle);
    assert!(terminal.agent_name.is_none());

    terminal.set_agent_name("replacement".into());
    let mutation = terminal
        .release_agent_with_mutation("herdr:codex", "codex", None)
        .expect("detected agent release should be accepted");
    assert!(!mutation.agent_released);
    assert_eq!(terminal.agent_name.as_deref(), Some("replacement"));
    assert_eq!(terminal.detected_agent, Some(Agent::Codex));
}

#[test]
fn agent_replacement_clears_alias_owned_by_hook_identity() {
    let mut terminal = test_terminal();
    terminal.set_hook_authority(
        "herdr:claude".into(),
        "claude".into(),
        AgentState::Working,
        None,
        Some(20),
    );
    terminal.set_agent_name("reviewer".into());

    terminal.set_detected_state(Some(Agent::Grok), AgentState::Idle);

    assert!(terminal.agent_name.is_none());
    assert_eq!(terminal.effective_known_agent(), Some(Agent::Grok));
}

#[test]
fn accepted_hook_replacement_clears_the_previous_agents_alias() {
    let mut terminal = test_terminal();
    terminal
        .set_hook_authority_at(
            "custom:agent".into(),
            "pi".into(),
            AgentState::Working,
            None,
            None,
            Some(20),
            Instant::now(),
        )
        .expect("initial hook should be accepted");
    terminal.set_agent_name("reviewer".into());

    terminal
        .set_hook_authority_at(
            "custom:agent".into(),
            "claude".into(),
            AgentState::Idle,
            None,
            None,
            Some(21),
            Instant::now(),
        )
        .expect("replacement hook should be accepted");

    assert!(terminal.agent_name.is_none());
    assert_eq!(terminal.effective_known_agent(), Some(Agent::Claude));
}

#[test]
fn accepted_same_kind_hook_owner_replacement_clears_the_alias() {
    let mut terminal = test_terminal();
    terminal.set_detected_state(Some(Agent::Pi), AgentState::Idle);
    anchor_full_lifecycle_session(
        &mut terminal,
        Agent::Pi,
        "herdr:pi",
        "pi",
        crate::agent_meta::resume::AgentSessionRef::path(test_session_path("first.jsonl")).unwrap(),
    );
    terminal
        .set_hook_authority_at(
            "herdr:pi".into(),
            "pi".into(),
            AgentState::Working,
            None,
            crate::agent_meta::resume::AgentSessionRef::path(test_session_path("first.jsonl")),
            Some(20),
            Instant::now(),
        )
        .expect("initial hook should be accepted");
    terminal.set_agent_name("reviewer".into());
    terminal
        .clear_hook_authority_with_mutation(Some("herdr:pi"), Some(21))
        .expect("hook clear should be accepted");
    assert_eq!(terminal.agent_name.as_deref(), Some("reviewer"));

    terminal
        .set_hook_authority_at(
            "herdr:pi".into(),
            "pi".into(),
            AgentState::Idle,
            None,
            crate::agent_meta::resume::AgentSessionRef::path(test_session_path("second.jsonl")),
            Some(22),
            Instant::now(),
        )
        .expect("replacement hook should be accepted");

    assert!(terminal.agent_name.is_none());
    assert_eq!(terminal.effective_known_agent(), Some(Agent::Pi));
}

#[test]
fn launch_command_alone_does_not_make_a_terminal_an_agent() {
    let terminal = test_terminal().with_launch_argv(vec!["just".into(), "dev".into()]);

    assert!(!terminal.is_agent_terminal());
}

#[test]
fn respawn_cleanup_resets_restored_agent_status() {
    let mut terminal = test_terminal();
    terminal.respawn_shell_on_exit = true;
    terminal.set_agent_name("codex".into());
    terminal.set_persisted_agent_session(crate::agent_meta::resume::PersistedAgentSession {
        source: "herdr:codex".into(),
        agent: "codex".into(),
        session_ref: crate::agent_meta::resume::AgentSessionRef::id("codex-session").unwrap(),
    });
    terminal.set_detected_state(Some(Agent::Codex), AgentState::Idle);
    terminal.set_detected_agent_process_at(Agent::Codex, Instant::now());

    terminal.clear_agent_runtime_identity_after_respawn();

    assert_eq!(terminal.state, AgentState::Unknown);
    assert!(terminal.detected_agent.is_none());
    assert!(terminal.agent_name.is_none());
    assert!(terminal.persisted_agent_session.is_none());
    assert!(!terminal.respawn_shell_on_exit);
    assert!(!terminal.finish_agent_process_acquisition());
}
