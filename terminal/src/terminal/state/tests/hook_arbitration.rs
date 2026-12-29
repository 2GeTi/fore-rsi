use std::time::{Duration, Instant};

use crate::detect::{Agent, AgentDetection, AgentState};
use crate::terminal::state::stabilize_agent_detection;

use super::{anchor_full_lifecycle_session, test_session_path, test_terminal};

#[test]
fn stabilization_uses_raw_policy_state() {
    let detection = AgentDetection {
        state: AgentState::Idle,
        skip_state_update: false,
        visible_idle: false,
        visible_blocker: false,
        visible_working: false,
    };

    assert_eq!(stabilize_agent_detection(detection), AgentState::Idle);
}

#[test]
fn hook_authority_overrides_fallback_for_same_agent() {
    let mut terminal = test_terminal();
    terminal.set_detected_state(Some(Agent::Pi), AgentState::Idle);
    anchor_full_lifecycle_session(
        &mut terminal,
        Agent::Pi,
        "herdr:pi",
        "pi",
        crate::agent_meta::resume::AgentSessionRef::path(test_session_path("root.jsonl")).unwrap(),
    );
    terminal.set_hook_authority(
        "herdr:pi".into(),
        "pi".into(),
        AgentState::Working,
        None,
        None,
    );

    assert_eq!(terminal.detected_agent, Some(Agent::Pi));
    assert_eq!(terminal.fallback_state, AgentState::Idle);
    assert_eq!(terminal.effective_agent_label(), Some("pi"));
    assert_eq!(terminal.state, AgentState::Working);
}

#[test]
fn hook_authority_can_override_with_unknown_agent_label() {
    let mut terminal = test_terminal();
    terminal.set_detected_state(Some(Agent::Pi), AgentState::Idle);
    terminal.set_hook_authority(
        "herdr:custom".into(),
        "custom-agent".into(),
        AgentState::Working,
        None,
        None,
    );

    assert_eq!(terminal.detected_agent, Some(Agent::Pi));
    assert_eq!(terminal.effective_agent_label(), Some("custom-agent"));
    assert_eq!(terminal.effective_known_agent(), None);
    assert_eq!(terminal.state, AgentState::Working);
}

#[test]
fn omp_hook_authority_overrides_detected_fallback() {
    let mut terminal = test_terminal();
    terminal.set_detected_state(Some(Agent::Omp), AgentState::Idle);
    anchor_full_lifecycle_session(
        &mut terminal,
        Agent::Omp,
        "herdr:omp",
        "omp",
        crate::agent_meta::resume::AgentSessionRef::id("omp-root").unwrap(),
    );
    terminal.set_hook_authority(
        "herdr:omp".into(),
        "omp".into(),
        AgentState::Working,
        None,
        None,
    );

    assert_eq!(terminal.detected_agent, Some(Agent::Omp));
    assert_eq!(terminal.effective_agent_label(), Some("omp"));
    assert_eq!(terminal.effective_known_agent(), Some(Agent::Omp));
    assert_eq!(terminal.state, AgentState::Working);

    let change = terminal.set_detected_state_with_visible_blocker(
        Some(Agent::Omp),
        AgentState::Blocked,
        true,
        false,
        false,
    );

    assert_eq!(terminal.fallback_state, AgentState::Idle);
    assert_eq!(terminal.state, AgentState::Working);
    assert!(change.is_none());
}

#[test]
fn late_full_lifecycle_hook_with_same_session_after_process_exit_does_not_reacquire_authority() {
    let now = Instant::now();
    let mut terminal = test_terminal();
    let session_path = test_session_path("pi.jsonl");
    terminal.set_detected_state(Some(Agent::Pi), AgentState::Working);
    terminal.set_hook_authority_with_session_ref(
        "herdr:pi".into(),
        "pi".into(),
        AgentState::Working,
        None,
        crate::agent_meta::resume::AgentSessionRef::path(session_path.clone()),
        Some(20),
    );

    terminal.set_detected_state_with_screen_signals_at(
        Some(Agent::Pi),
        AgentState::Idle,
        false,
        true,
        false,
        true,
        now + Duration::from_millis(1),
    );
    let late = terminal.set_hook_authority_with_session_ref(
        "herdr:pi".into(),
        "pi".into(),
        AgentState::Working,
        None,
        crate::agent_meta::resume::AgentSessionRef::path(session_path),
        Some(21),
    );

    assert!(late.is_none());
    assert!(terminal.hook_authority.is_none());
    assert_eq!(terminal.state, AgentState::Idle);
}

#[test]
fn live_full_lifecycle_hook_rejects_different_session_ref_for_same_source() {
    let mut terminal = test_terminal();
    terminal.set_detected_state(Some(Agent::Pi), AgentState::Idle);
    anchor_full_lifecycle_session(
        &mut terminal,
        Agent::Pi,
        "herdr:pi",
        "pi",
        crate::agent_meta::resume::AgentSessionRef::path(test_session_path("one.jsonl")).unwrap(),
    );
    terminal.set_hook_authority_with_session_ref(
        "herdr:pi".into(),
        "pi".into(),
        AgentState::Working,
        None,
        crate::agent_meta::resume::AgentSessionRef::path(test_session_path("one.jsonl")),
        Some(20),
    );

    let mutation = terminal.set_hook_authority_with_session_ref(
        "herdr:pi".into(),
        "pi".into(),
        AgentState::Idle,
        None,
        crate::agent_meta::resume::AgentSessionRef::path(test_session_path("two.jsonl")),
        Some(21),
    );

    assert!(mutation.is_none());
    assert_eq!(terminal.state, AgentState::Working);
    assert_eq!(
        terminal
            .hook_authority
            .as_ref()
            .and_then(|authority| authority.session_ref.as_ref())
            .map(|session_ref| session_ref.value.as_str()),
        Some(test_session_path("one.jsonl").as_str())
    );
}

#[test]
fn fresh_detected_process_keeps_old_session_suppressed_after_process_exit() {
    let mut terminal = test_terminal();
    let old_session = test_session_path("old-process-exit.jsonl");
    let new_session = test_session_path("new-process-exit.jsonl");
    terminal.set_detected_state(Some(Agent::Pi), AgentState::Idle);
    terminal.set_hook_authority_with_session_ref(
        "herdr:pi".into(),
        "pi".into(),
        AgentState::Working,
        None,
        crate::agent_meta::resume::AgentSessionRef::path(old_session.clone()),
        Some(1000),
    );
    let process_exit_seen_at = Instant::now() + Duration::from_secs(1);
    terminal.set_detected_state_with_screen_signals_at(
        Some(Agent::Pi),
        AgentState::Idle,
        false,
        true,
        false,
        true,
        process_exit_seen_at,
    );

    let fresh_process_seen_at = process_exit_seen_at + Duration::from_millis(1);
    terminal.set_detected_state_with_screen_signals_at(
        None,
        AgentState::Unknown,
        false,
        false,
        false,
        false,
        fresh_process_seen_at,
    );
    terminal.set_detected_state_with_screen_signals_at(
        Some(Agent::Pi),
        AgentState::Unknown,
        false,
        false,
        false,
        false,
        fresh_process_seen_at + Duration::from_millis(1),
    );

    let late_old = terminal.set_hook_authority_with_session_ref(
        "herdr:pi".into(),
        "pi".into(),
        AgentState::Working,
        None,
        crate::agent_meta::resume::AgentSessionRef::path(old_session),
        Some(500),
    );
    let fresh_new = terminal.set_hook_authority_with_session_ref(
        "herdr:pi".into(),
        "pi".into(),
        AgentState::Working,
        None,
        crate::agent_meta::resume::AgentSessionRef::path(new_session.clone()),
        Some(501),
    );

    assert!(late_old.is_none());
    assert!(fresh_new.is_none());
    terminal
        .set_agent_session_ref_for_session_start(
            "herdr:pi".into(),
            "pi".into(),
            crate::agent_meta::resume::AgentSessionRef::path(new_session),
            Some(400),
            Some("startup".into()),
        )
        .expect("fresh session should activate the buffered report");
    assert!(terminal.hook_authority.is_some());
    assert_eq!(terminal.state, AgentState::Working);
}

#[test]
fn rapid_restart_replays_reports_that_arrive_before_process_evidence() {
    let mut terminal = test_terminal();
    let session_path = test_session_path("reports-before-process-evidence.jsonl");
    let now = Instant::now();
    terminal.set_detected_state(Some(Agent::Pi), AgentState::Idle);
    terminal.set_hook_authority_at(
        "herdr:pi".into(),
        "pi".into(),
        AgentState::Working,
        None,
        crate::agent_meta::resume::AgentSessionRef::path(session_path.clone()),
        Some(1000),
        now,
    );
    terminal.set_detected_state_with_screen_signals_at(
        Some(Agent::Pi),
        AgentState::Idle,
        false,
        true,
        false,
        true,
        now + Duration::from_millis(1),
    );

    let lower_sequence = terminal.set_hook_authority_at(
        "herdr:pi".into(),
        "pi".into(),
        AgentState::Idle,
        None,
        crate::agent_meta::resume::AgentSessionRef::path(session_path.clone()),
        Some(1001),
        now + Duration::from_millis(2),
    );
    let missing_sequence = terminal.set_hook_authority_at(
        "herdr:pi".into(),
        "pi".into(),
        AgentState::Idle,
        None,
        crate::agent_meta::resume::AgentSessionRef::path(session_path.clone()),
        None,
        now + Duration::from_millis(3),
    );
    let buffered_working = terminal.set_hook_authority_at(
        "herdr:pi".into(),
        "pi".into(),
        AgentState::Working,
        None,
        crate::agent_meta::resume::AgentSessionRef::path(session_path.clone()),
        Some(2001),
        now + Duration::from_millis(4),
    );
    let startup = terminal.set_agent_session_ref_for_session_start(
        "herdr:pi".into(),
        "pi".into(),
        crate::agent_meta::resume::AgentSessionRef::path(session_path),
        Some(2000),
        Some("startup".into()),
    );
    assert!(startup.is_none());
    assert!(lower_sequence.is_none());
    assert!(missing_sequence.is_none());
    assert!(buffered_working.is_none());
    assert!(!terminal.full_lifecycle_hook_authority_active());

    terminal.set_detected_state_with_screen_signals_at(
        Some(Agent::Pi),
        AgentState::Idle,
        false,
        true,
        false,
        false,
        now + Duration::from_millis(5),
    );

    assert!(terminal.full_lifecycle_hook_authority_active());
    assert_eq!(terminal.state, AgentState::Working);
}

#[test]
fn process_exit_discards_unclaimed_buffered_state_from_that_generation() {
    let mut terminal = test_terminal();
    let old_session = test_session_path("buffered-exit-old.jsonl");
    let shared_session = test_session_path("buffered-exit-shared.jsonl");
    let now = Instant::now();
    anchor_full_lifecycle_session(
        &mut terminal,
        Agent::Pi,
        "herdr:pi",
        "pi",
        crate::agent_meta::resume::AgentSessionRef::path(old_session.clone()).unwrap(),
    );
    terminal.set_hook_authority_at(
        "herdr:pi".into(),
        "pi".into(),
        AgentState::Working,
        None,
        crate::agent_meta::resume::AgentSessionRef::path(old_session),
        Some(1000),
        now,
    );
    terminal.set_detected_state_with_screen_signals_at(
        Some(Agent::Pi),
        AgentState::Idle,
        false,
        true,
        false,
        true,
        now + Duration::from_millis(1),
    );
    terminal.set_detected_state_with_screen_signals_at(
        Some(Agent::Pi),
        AgentState::Idle,
        false,
        true,
        false,
        false,
        now + Duration::from_millis(2),
    );
    terminal.set_hook_authority_at(
        "herdr:pi".into(),
        "pi".into(),
        AgentState::Working,
        None,
        crate::agent_meta::resume::AgentSessionRef::path(shared_session.clone()),
        Some(500),
        now + Duration::from_millis(3),
    );

    terminal.set_detected_state_with_screen_signals_at(
        Some(Agent::Pi),
        AgentState::Idle,
        false,
        true,
        false,
        true,
        now + Duration::from_millis(4),
    );
    terminal.set_detected_state_with_screen_signals_at(
        Some(Agent::Pi),
        AgentState::Idle,
        false,
        true,
        false,
        false,
        now + Duration::from_millis(5),
    );
    terminal
        .set_agent_session_ref_for_session_start(
            "herdr:pi".into(),
            "pi".into(),
            crate::agent_meta::resume::AgentSessionRef::path(shared_session),
            Some(100),
            Some("startup".into()),
        )
        .expect("new generation session claim");

    assert!(terminal.hook_authority.is_none());
    assert_eq!(terminal.state, AgentState::Idle);
}

#[test]
fn queued_fresh_process_evidence_uses_process_exit_observation_time() {
    let mut terminal = test_terminal();
    let session_path = test_session_path("queued-after-process-exit.jsonl");
    let process_exit_at = Instant::now() - Duration::from_secs(1);
    terminal.set_detected_state(Some(Agent::Pi), AgentState::Idle);
    terminal.set_hook_authority_at(
        "herdr:pi".into(),
        "pi".into(),
        AgentState::Working,
        None,
        crate::agent_meta::resume::AgentSessionRef::path(session_path.clone()),
        Some(1000),
        process_exit_at - Duration::from_millis(1),
    );
    terminal.set_detected_state_with_screen_signals_at(
        Some(Agent::Pi),
        AgentState::Idle,
        false,
        true,
        false,
        true,
        process_exit_at,
    );

    terminal.set_detected_state_with_screen_signals_at(
        None,
        AgentState::Unknown,
        false,
        false,
        false,
        false,
        process_exit_at + Duration::from_millis(1),
    );
    terminal.set_detected_state_with_screen_signals_at(
        Some(Agent::Pi),
        AgentState::Idle,
        false,
        true,
        false,
        false,
        process_exit_at + Duration::from_millis(2),
    );
    let startup = terminal.set_agent_session_ref_for_session_start(
        "herdr:pi".into(),
        "pi".into(),
        crate::agent_meta::resume::AgentSessionRef::path(session_path),
        Some(2000),
        Some("startup".into()),
    );

    assert!(startup.is_some());
}

#[test]
fn different_session_after_process_exit_waits_for_fresh_process_evidence() {
    let mut terminal = test_terminal();
    let old_session = test_session_path("old-before-process-exit.jsonl");
    let new_session = test_session_path("new-after-process-exit.jsonl");
    let now = Instant::now();
    terminal.set_detected_state(Some(Agent::Pi), AgentState::Idle);
    terminal.set_hook_authority_at(
        "herdr:pi".into(),
        "pi".into(),
        AgentState::Working,
        None,
        crate::agent_meta::resume::AgentSessionRef::path(old_session),
        Some(1000),
        now,
    );
    terminal.set_detected_state_with_screen_signals_at(
        Some(Agent::Pi),
        AgentState::Idle,
        false,
        true,
        false,
        true,
        now + Duration::from_millis(1),
    );

    let early_new = terminal.set_hook_authority_at(
        "herdr:pi".into(),
        "pi".into(),
        AgentState::Working,
        None,
        crate::agent_meta::resume::AgentSessionRef::path(new_session.clone()),
        Some(500),
        now + Duration::from_millis(2),
    );

    assert!(early_new.is_none());
    assert!(terminal.hook_authority.is_none());

    terminal.set_detected_state_with_screen_signals_at(
        None,
        AgentState::Unknown,
        false,
        false,
        false,
        false,
        now + Duration::from_millis(3),
    );
    terminal.set_detected_state_with_screen_signals_at(
        Some(Agent::Pi),
        AgentState::Unknown,
        false,
        false,
        false,
        false,
        now + Duration::from_millis(4),
    );
    let fresh_new = terminal.set_agent_session_ref_for_session_start(
        "herdr:pi".into(),
        "pi".into(),
        crate::agent_meta::resume::AgentSessionRef::path(new_session),
        Some(400),
        Some("startup".into()),
    );

    assert!(fresh_new.is_some());
    assert!(terminal.hook_authority.is_some());
    assert_eq!(terminal.state, AgentState::Working);
}

#[test]
fn missing_session_after_process_exit_waits_for_fresh_process_evidence() {
    let mut terminal = test_terminal();
    let old_session = test_session_path("old-before-nosession-process-exit.jsonl");
    let now = Instant::now();
    terminal.set_detected_state(Some(Agent::Pi), AgentState::Idle);
    terminal.set_hook_authority_at(
        "herdr:pi".into(),
        "pi".into(),
        AgentState::Working,
        None,
        crate::agent_meta::resume::AgentSessionRef::path(old_session),
        Some(1000),
        now,
    );
    terminal.set_detected_state_with_screen_signals_at(
        Some(Agent::Pi),
        AgentState::Idle,
        false,
        true,
        false,
        true,
        now + Duration::from_millis(1),
    );

    let early_without_session = terminal.set_hook_authority_at(
        "herdr:pi".into(),
        "pi".into(),
        AgentState::Working,
        None,
        None,
        Some(500),
        now + Duration::from_millis(2),
    );

    assert!(early_without_session.is_none());
    assert!(terminal.hook_authority.is_none());

    terminal.set_detected_state_with_screen_signals_at(
        None,
        AgentState::Unknown,
        false,
        false,
        false,
        false,
        now + Duration::from_millis(3),
    );
    terminal.set_detected_state_with_screen_signals_at(
        Some(Agent::Pi),
        AgentState::Unknown,
        false,
        false,
        false,
        false,
        now + Duration::from_millis(4),
    );
    let fresh_without_session = terminal.set_hook_authority_at(
        "herdr:pi".into(),
        "pi".into(),
        AgentState::Working,
        None,
        None,
        Some(500),
        now + Duration::from_millis(5),
    );
    assert!(fresh_without_session.is_none());
    assert!(terminal.hook_authority.is_none());

    terminal
        .set_agent_session_ref_for_session_start(
            "herdr:pi".into(),
            "pi".into(),
            crate::agent_meta::resume::AgentSessionRef::path(test_session_path(
                "fresh-after-nosession-process-exit.jsonl",
            )),
            Some(600),
            Some("startup".into()),
        )
        .expect("fresh root session should claim the process generation");
    let child_update = terminal.set_hook_authority_at(
        "herdr:pi".into(),
        "pi".into(),
        AgentState::Working,
        None,
        None,
        Some(601),
        now + Duration::from_millis(6),
    );

    assert!(child_update.is_some());
    assert_eq!(terminal.state, AgentState::Working);
}

#[test]
fn omp_reacquires_full_lifecycle_hook_after_process_exit_with_fresh_process_and_session_ref() {
    let now = Instant::now();
    let mut terminal = test_terminal();
    terminal.set_detected_state(Some(Agent::Omp), AgentState::Idle);
    terminal.set_hook_authority_at(
        "herdr:omp".into(),
        "omp".into(),
        AgentState::Working,
        None,
        crate::agent_meta::resume::AgentSessionRef::id("omp-old"),
        Some(1000),
        now,
    );
    terminal.set_detected_state_with_screen_signals_at(
        Some(Agent::Omp),
        AgentState::Idle,
        false,
        true,
        false,
        true,
        now + Duration::from_millis(1),
    );

    let stale = terminal.set_hook_authority_with_session_ref(
        "herdr:omp".into(),
        "omp".into(),
        AgentState::Working,
        None,
        crate::agent_meta::resume::AgentSessionRef::id("omp-old"),
        Some(500),
    );
    assert!(stale.is_none());
    assert!(terminal.hook_authority.is_none());

    terminal.set_detected_state_with_screen_signals_at(
        None,
        AgentState::Unknown,
        false,
        false,
        false,
        false,
        now + Duration::from_millis(2),
    );
    terminal.set_detected_state_with_screen_signals_at(
        Some(Agent::Omp),
        AgentState::Unknown,
        false,
        false,
        false,
        false,
        now + Duration::from_millis(3),
    );
    terminal
        .set_agent_session_ref_for_session_start(
            "herdr:omp".into(),
            "omp".into(),
            crate::agent_meta::resume::AgentSessionRef::id("omp-new"),
            Some(400),
            Some("startup".into()),
        )
        .expect("fresh process and session should claim the pane");
    let fresh = terminal.set_hook_authority_with_session_ref(
        "herdr:omp".into(),
        "omp".into(),
        AgentState::Working,
        None,
        crate::agent_meta::resume::AgentSessionRef::id("omp-new"),
        Some(500),
    );

    assert!(fresh.is_some());
    assert!(terminal.hook_authority.is_some());
    assert_eq!(terminal.state, AgentState::Working);
}

#[test]
fn visible_blocker_overrides_non_blocked_hook_for_same_agent() {
    let mut terminal = test_terminal();
    terminal.set_detected_state(Some(Agent::Codex), AgentState::Idle);
    terminal.set_hook_authority(
        "herdr:codex".into(),
        "codex".into(),
        AgentState::Working,
        None,
        None,
    );

    let change = terminal.set_detected_state_with_visible_blocker(
        Some(Agent::Codex),
        AgentState::Blocked,
        true,
        false,
        false,
    );

    assert_eq!(terminal.fallback_state, AgentState::Blocked);
    assert_eq!(terminal.state, AgentState::Blocked);
    assert_eq!(change.unwrap().previous_state, AgentState::Working);
}

#[test]
fn visible_blocker_does_not_override_full_lifecycle_hook_authority() {
    let mut terminal = test_terminal();
    terminal.set_detected_state(Some(Agent::Pi), AgentState::Idle);
    anchor_full_lifecycle_session(
        &mut terminal,
        Agent::Pi,
        "herdr:pi",
        "pi",
        crate::agent_meta::resume::AgentSessionRef::path(test_session_path("root.jsonl")).unwrap(),
    );
    terminal.set_hook_authority(
        "herdr:pi".into(),
        "pi".into(),
        AgentState::Working,
        None,
        None,
    );

    let change = terminal.set_detected_state_with_visible_blocker(
        Some(Agent::Pi),
        AgentState::Blocked,
        true,
        false,
        false,
    );

    assert_eq!(terminal.fallback_state, AgentState::Idle);
    assert_eq!(terminal.state, AgentState::Working);
    assert!(change.is_none());
}

#[test]
fn weak_blocked_fallback_does_not_override_hook_authority() {
    let mut terminal = test_terminal();
    terminal.set_detected_state(Some(Agent::Codex), AgentState::Idle);
    terminal.set_hook_authority(
        "herdr:codex".into(),
        "codex".into(),
        AgentState::Working,
        None,
        None,
    );

    let change = terminal.set_detected_state_with_visible_blocker(
        Some(Agent::Codex),
        AgentState::Blocked,
        false,
        false,
        false,
    );

    assert_eq!(terminal.fallback_state, AgentState::Blocked);
    assert_eq!(terminal.state, AgentState::Working);
    assert!(change.is_none());
}

#[test]
fn hook_blocked_wins_over_visible_blocker() {
    let mut terminal = test_terminal();
    terminal.set_detected_state(Some(Agent::Codex), AgentState::Working);
    terminal.set_hook_authority(
        "herdr:codex".into(),
        "codex".into(),
        AgentState::Blocked,
        None,
        None,
    );

    terminal.set_detected_state_with_visible_blocker(
        Some(Agent::Codex),
        AgentState::Blocked,
        true,
        false,
        false,
    );

    assert_eq!(terminal.state, AgentState::Blocked);
    assert!(terminal.hook_authority.is_some());
}

#[test]
fn visible_blocker_does_not_override_different_agent_hook() {
    let mut terminal = test_terminal();
    terminal.set_detected_state(None, AgentState::Unknown);
    terminal.set_hook_authority(
        "custom:agent".into(),
        "custom-agent".into(),
        AgentState::Working,
        None,
        None,
    );

    terminal.set_detected_state_with_visible_blocker(
        Some(Agent::Codex),
        AgentState::Blocked,
        true,
        false,
        false,
    );

    assert_eq!(terminal.effective_agent_label(), Some("custom-agent"));
    assert_eq!(terminal.state, AgentState::Working);
}

#[test]
fn fallback_idle_does_not_override_hook_working() {
    let now = Instant::now();
    let mut terminal = test_terminal();
    terminal.set_detected_state(Some(Agent::Claude), AgentState::Working);
    terminal.set_hook_authority_at(
        "herdr:claude".into(),
        "claude".into(),
        AgentState::Working,
        None,
        None,
        None,
        now,
    );

    terminal.set_detected_state_with_screen_signals_at(
        Some(Agent::Claude),
        AgentState::Idle,
        false,
        true,
        false,
        false,
        now + Duration::from_secs(10),
    );

    assert_eq!(terminal.fallback_state, AgentState::Idle);
    assert_eq!(terminal.state, AgentState::Working);
}

#[test]
fn fallback_idle_does_not_override_full_lifecycle_hook_working() {
    let now = Instant::now();
    let mut terminal = test_terminal();
    terminal.set_detected_state(Some(Agent::OpenCode), AgentState::Working);
    anchor_full_lifecycle_session(
        &mut terminal,
        Agent::OpenCode,
        "herdr:opencode",
        "opencode",
        crate::agent_meta::resume::AgentSessionRef::id("opencode-root").unwrap(),
    );
    terminal.set_hook_authority_at(
        "herdr:opencode".into(),
        "opencode".into(),
        AgentState::Working,
        None,
        None,
        None,
        now,
    );
    terminal.set_detected_state_with_screen_signals_at(
        Some(Agent::OpenCode),
        AgentState::Idle,
        false,
        true,
        false,
        false,
        now + Duration::from_secs(10),
    );

    assert_eq!(terminal.fallback_state, AgentState::Working);
    assert_eq!(terminal.state, AgentState::Working);
}

#[test]
fn visible_working_does_not_override_hook_idle_for_same_agent() {
    let now = Instant::now();
    let mut terminal = test_terminal();
    terminal.set_detected_state(Some(Agent::Claude), AgentState::Idle);
    terminal.set_hook_authority_at(
        "herdr:claude".into(),
        "claude".into(),
        AgentState::Idle,
        None,
        None,
        None,
        now,
    );

    let change = terminal.set_detected_state_with_screen_signals_at(
        Some(Agent::Claude),
        AgentState::Working,
        false,
        false,
        true,
        false,
        now + Duration::from_millis(1),
    );

    assert_eq!(terminal.fallback_state, AgentState::Working);
    assert_eq!(terminal.state, AgentState::Idle);
    assert!(change.effective_state_change.is_none());
}

#[test]
fn visible_working_does_not_override_full_lifecycle_hook_idle() {
    let now = Instant::now();
    let mut terminal = test_terminal();
    terminal.set_detected_state(Some(Agent::Kimi), AgentState::Idle);
    anchor_full_lifecycle_session(
        &mut terminal,
        Agent::Kimi,
        "herdr:kimi",
        "kimi",
        crate::agent_meta::resume::AgentSessionRef::id("kimi-root").unwrap(),
    );
    terminal.set_hook_authority_at(
        "herdr:kimi".into(),
        "kimi".into(),
        AgentState::Idle,
        None,
        None,
        None,
        now,
    );

    let change = terminal.set_detected_state_with_screen_signals_at(
        Some(Agent::Kimi),
        AgentState::Working,
        false,
        false,
        true,
        false,
        now + Duration::from_millis(1),
    );

    assert_eq!(terminal.fallback_state, AgentState::Idle);
    assert_eq!(terminal.state, AgentState::Idle);
    assert!(change.effective_state_change.is_none());
}

#[test]
fn detected_working_fallback_is_ignored_under_full_lifecycle_hook_authority() {
    let now = Instant::now();
    let mut terminal = test_terminal();
    terminal.set_detected_state(Some(Agent::Kilo), AgentState::Idle);
    anchor_full_lifecycle_session(
        &mut terminal,
        Agent::Kilo,
        "herdr:kilo",
        "kilo",
        crate::agent_meta::resume::AgentSessionRef::id("kilo-root").unwrap(),
    );
    terminal.set_hook_authority_at(
        "herdr:kilo".into(),
        "kilo".into(),
        AgentState::Idle,
        None,
        None,
        None,
        now,
    );

    let change = terminal.set_detected_state_with_screen_signals_at(
        Some(Agent::Kilo),
        AgentState::Working,
        false,
        false,
        false,
        false,
        now + Duration::from_millis(1),
    );

    assert_eq!(terminal.fallback_state, AgentState::Idle);
    assert_eq!(terminal.state, AgentState::Idle);
    assert!(change.effective_state_change.is_none());
}

#[test]
fn visible_working_does_not_hold_against_newer_claude_hook_idle() {
    let now = Instant::now();
    let mut terminal = test_terminal();
    terminal.set_detected_state_with_screen_signals_at(
        Some(Agent::Claude),
        AgentState::Working,
        false,
        false,
        true,
        false,
        now,
    );

    let change = terminal.set_hook_authority_at(
        "herdr:claude".into(),
        "claude".into(),
        AgentState::Idle,
        None,
        None,
        None,
        now + Duration::from_millis(100),
    );

    assert_eq!(terminal.state, AgentState::Idle);
    assert_eq!(
        change
            .unwrap()
            .effective_state_change
            .unwrap()
            .previous_state,
        AgentState::Working
    );
}

#[test]
fn refreshed_visible_working_does_not_override_newer_hook_blocked() {
    let now = Instant::now();
    let mut terminal = test_terminal();
    terminal.set_detected_state_with_screen_signals_at(
        Some(Agent::Codex),
        AgentState::Working,
        false,
        false,
        true,
        false,
        now,
    );
    terminal.set_hook_authority_at(
        "herdr:codex".into(),
        "codex".into(),
        AgentState::Blocked,
        None,
        None,
        None,
        now + Duration::from_millis(1201),
    );

    assert_eq!(terminal.state, AgentState::Blocked);

    let change = terminal.set_detected_state_with_screen_signals_at(
        Some(Agent::Codex),
        AgentState::Working,
        false,
        false,
        true,
        false,
        now + Duration::from_millis(2000),
    );

    assert_eq!(terminal.fallback_state, AgentState::Working);
    assert_eq!(terminal.state, AgentState::Blocked);
    assert!(change.effective_state_change.is_none());
}

#[test]
fn fallback_idle_does_not_override_other_agent_hook_working() {
    let mut terminal = test_terminal();
    terminal.set_detected_state(Some(Agent::Codex), AgentState::Working);
    terminal.set_hook_authority(
        "herdr:codex".into(),
        "codex".into(),
        AgentState::Working,
        None,
        None,
    );

    let change = terminal.set_detected_state_with_visible_blocker(
        Some(Agent::Codex),
        AgentState::Idle,
        false,
        true,
        false,
    );

    assert_eq!(terminal.fallback_state, AgentState::Idle);
    assert_eq!(terminal.state, AgentState::Working);
    assert!(change.is_none());
}

#[test]
fn known_hook_authority_does_not_override_different_detected_agent() {
    let mut terminal = test_terminal();
    terminal.set_detected_state(Some(Agent::Grok), AgentState::Working);
    let change = terminal.set_hook_authority(
        "herdr:claude".into(),
        "claude".into(),
        AgentState::Blocked,
        None,
        None,
    );

    assert!(change.is_none());
    assert!(terminal.hook_authority.is_none());
    assert_eq!(terminal.detected_agent, Some(Agent::Grok));
    assert_eq!(terminal.effective_agent_label(), Some("grok"));
    assert_eq!(terminal.state, AgentState::Working);
}

#[test]
fn detected_agent_clears_conflicting_known_hook_authority() {
    let mut terminal = test_terminal();
    terminal.set_hook_authority(
        "herdr:claude".into(),
        "claude".into(),
        AgentState::Blocked,
        None,
        None,
    );

    terminal.set_detected_state(Some(Agent::Grok), AgentState::Working);

    assert!(terminal.hook_authority.is_none());
    assert_eq!(terminal.detected_agent, Some(Agent::Grok));
    assert_eq!(terminal.effective_agent_label(), Some("grok"));
    assert_eq!(terminal.state, AgentState::Working);
}

#[test]
fn hook_authority_survives_unrelated_detected_agent_clear() {
    let mut terminal = test_terminal();
    terminal.set_detected_state(Some(Agent::Pi), AgentState::Idle);
    terminal.set_hook_authority(
        "herdr:custom".into(),
        "custom-agent".into(),
        AgentState::Working,
        None,
        None,
    );

    terminal.set_detected_state(None, AgentState::Unknown);

    assert!(terminal.hook_authority.is_some());
    assert_eq!(terminal.detected_agent, None);
    assert_eq!(terminal.effective_agent_label(), Some("custom-agent"));
    assert_eq!(terminal.state, AgentState::Working);
}

#[test]
fn full_lifecycle_hook_authority_ignores_detected_agent_clear_without_process_exit() {
    let now = Instant::now();
    let mut terminal = test_terminal();
    terminal.set_detected_state(Some(Agent::Pi), AgentState::Idle);
    anchor_full_lifecycle_session(
        &mut terminal,
        Agent::Pi,
        "herdr:pi",
        "pi",
        crate::agent_meta::resume::AgentSessionRef::path(test_session_path("root.jsonl")).unwrap(),
    );
    terminal.set_hook_authority_at(
        "herdr:pi".into(),
        "pi".into(),
        AgentState::Working,
        None,
        None,
        None,
        now,
    );

    let change = terminal.set_detected_state_with_screen_signals_at(
        None,
        AgentState::Unknown,
        false,
        false,
        false,
        false,
        now + Duration::from_millis(1),
    );

    assert!(terminal.hook_authority.is_some());
    assert_eq!(terminal.detected_agent, Some(Agent::Pi));
    assert_eq!(terminal.fallback_state, AgentState::Idle);
    assert_eq!(terminal.state, AgentState::Working);
    assert!(change.effective_state_change.is_none());
}

#[test]
fn detected_agent_clear_clears_matching_hook_authority() {
    let mut terminal = test_terminal();
    terminal.set_detected_state(Some(Agent::Cursor), AgentState::Idle);
    terminal.set_hook_authority(
        "herdr:cursor".into(),
        "cursor".into(),
        AgentState::Idle,
        None,
        None,
    );

    terminal.set_detected_state(None, AgentState::Unknown);

    assert!(terminal.hook_authority.is_none());
    assert_eq!(terminal.detected_agent, None);
    assert_eq!(terminal.fallback_state, AgentState::Unknown);
    assert_eq!(terminal.effective_agent_label(), None);
    assert_eq!(terminal.state, AgentState::Unknown);
}

#[test]
fn detected_agent_clear_clears_matching_working_hook_authority() {
    let mut terminal = test_terminal();
    terminal.set_detected_state(Some(Agent::Codex), AgentState::Working);
    terminal.set_hook_authority(
        "herdr:codex".into(),
        "codex".into(),
        AgentState::Working,
        None,
        None,
    );

    terminal.set_detected_state(None, AgentState::Unknown);

    assert!(terminal.hook_authority.is_none());
    assert_eq!(terminal.detected_agent, None);
    assert_eq!(terminal.effective_agent_label(), None);
    assert_eq!(terminal.state, AgentState::Unknown);
}

#[test]
fn process_exit_clears_matching_hook_authority_before_reporting_idle() {
    let mut terminal = test_terminal();
    terminal.set_detected_state(Some(Agent::Codex), AgentState::Working);
    terminal.set_hook_authority(
        "herdr:codex".into(),
        "codex".into(),
        AgentState::Working,
        None,
        None,
    );

    terminal.set_detected_state_with_visible_blocker(
        Some(Agent::Codex),
        AgentState::Idle,
        false,
        false,
        true,
    );

    assert!(terminal.hook_authority.is_none());
    assert_eq!(terminal.detected_agent, Some(Agent::Codex));
    assert_eq!(terminal.effective_agent_label(), None);
    assert_eq!(terminal.state, AgentState::Idle);
}

#[test]
fn stale_visible_screen_signal_does_not_override_newer_hook_authority() {
    let mut terminal = test_terminal();
    let observed = Instant::now();
    terminal.set_detected_state_with_screen_signals_at(
        Some(Agent::Claude),
        AgentState::Working,
        false,
        false,
        true,
        false,
        observed,
    );
    terminal.set_hook_authority_at(
        "herdr:claude".into(),
        "claude".into(),
        AgentState::Working,
        None,
        None,
        Some(1),
        observed + Duration::from_secs(1),
    );

    terminal.set_detected_state_with_screen_signals_at(
        Some(Agent::Claude),
        AgentState::Idle,
        false,
        true,
        false,
        false,
        observed,
    );

    assert_eq!(terminal.state, AgentState::Working);
}

#[test]
fn stale_process_exit_preserves_newer_custom_authority() {
    let mut terminal = test_terminal();
    let observed = Instant::now();
    terminal.set_detected_state_with_screen_signals_at(
        Some(Agent::Pi),
        AgentState::Idle,
        false,
        false,
        false,
        false,
        observed,
    );
    terminal.set_hook_authority_at(
        "custom:pi".into(),
        "pi".into(),
        AgentState::Working,
        None,
        None,
        Some(100),
        observed + Duration::from_secs(1),
    );

    let mutation = terminal.set_detected_state_with_screen_signals_at(
        Some(Agent::Pi),
        AgentState::Idle,
        false,
        false,
        false,
        true,
        observed,
    );

    assert!(!mutation.agent_released);
    assert_eq!(terminal.state, AgentState::Working);
    assert_eq!(
        terminal
            .hook_authority
            .as_ref()
            .map(|hook| hook.source.as_str()),
        Some("custom:pi")
    );
}

#[test]
fn custom_authority_reanchors_sequence_after_process_restart() {
    let mut terminal = test_terminal();
    let observed = Instant::now();
    terminal.set_detected_state(Some(Agent::Pi), AgentState::Idle);
    terminal.set_hook_authority_at(
        "custom:pi".into(),
        "pi".into(),
        AgentState::Working,
        None,
        None,
        Some(100),
        observed,
    );
    terminal.set_detected_state_with_screen_signals_at(
        Some(Agent::Pi),
        AgentState::Idle,
        false,
        false,
        false,
        true,
        observed + Duration::from_millis(1),
    );
    terminal.set_detected_state_with_screen_signals_at(
        None,
        AgentState::Unknown,
        false,
        false,
        false,
        false,
        observed + Duration::from_millis(2),
    );

    assert!(terminal
        .release_agent_with_mutation("custom:pi", "pi", Some(200))
        .is_none());
    assert!(terminal
        .clear_hook_authority_with_mutation(Some("custom:pi"), Some(201))
        .is_none());
    assert!(terminal
        .set_hook_authority(
            "custom:pi".into(),
            "pi".into(),
            AgentState::Working,
            None,
            Some(1),
        )
        .is_none());
    terminal.set_detected_state_with_screen_signals_at(
        Some(Agent::Pi),
        AgentState::Idle,
        false,
        false,
        false,
        false,
        observed + Duration::from_millis(3),
    );
    assert!(terminal
        .set_hook_authority(
            "custom:pi".into(),
            "pi".into(),
            AgentState::Working,
            None,
            Some(1),
        )
        .is_some());
}

#[test]
fn process_exit_clears_newer_same_agent_hook_authority() {
    let mut terminal = test_terminal();
    let observed = Instant::now();
    terminal.set_detected_state_with_screen_signals_at(
        Some(Agent::Codex),
        AgentState::Working,
        false,
        false,
        false,
        false,
        observed,
    );
    terminal.set_hook_authority_at(
        "herdr:codex".into(),
        "codex".into(),
        AgentState::Working,
        None,
        None,
        Some(1),
        observed,
    );
    terminal.set_hook_authority_at(
        "herdr:codex".into(),
        "codex".into(),
        AgentState::Working,
        None,
        None,
        Some(2),
        observed + Duration::from_secs(1),
    );

    terminal.set_detected_state_with_screen_signals_at(
        Some(Agent::Codex),
        AgentState::Idle,
        false,
        false,
        false,
        true,
        observed,
    );

    assert!(terminal.hook_authority.is_none());
    assert_eq!(terminal.state, AgentState::Idle);
    assert_eq!(terminal.effective_agent_label(), None);
}

#[test]
fn detected_agent_change_clears_previous_matching_hook_authority() {
    let mut terminal = test_terminal();
    terminal.set_detected_state(Some(Agent::Codex), AgentState::Idle);
    terminal.set_hook_authority(
        "herdr:codex".into(),
        "codex".into(),
        AgentState::Idle,
        None,
        None,
    );

    terminal.set_detected_state(Some(Agent::OpenCode), AgentState::Working);

    assert!(terminal.hook_authority.is_none());
    assert_eq!(terminal.detected_agent, Some(Agent::OpenCode));
    assert_eq!(terminal.effective_agent_label(), Some("opencode"));
    assert_eq!(terminal.state, AgentState::Working);
}

#[test]
fn stale_hook_report_sequence_is_ignored_for_same_source() {
    let mut terminal = test_terminal();
    terminal.set_detected_state(Some(Agent::Pi), AgentState::Idle);
    anchor_full_lifecycle_session(
        &mut terminal,
        Agent::Pi,
        "herdr:pi",
        "pi",
        crate::agent_meta::resume::AgentSessionRef::path(test_session_path("root.jsonl")).unwrap(),
    );
    terminal.set_hook_authority(
        "herdr:pi".into(),
        "pi".into(),
        AgentState::Working,
        None,
        Some(20),
    );

    let change = terminal.set_hook_authority(
        "herdr:pi".into(),
        "pi".into(),
        AgentState::Idle,
        None,
        Some(19),
    );

    assert!(change.is_none());
    assert_eq!(terminal.state, AgentState::Working);
    assert_eq!(
        terminal.hook_authority.as_ref().unwrap().state,
        AgentState::Working
    );
}

#[test]
fn custom_release_preserves_process_owned_agent_state() {
    let mut terminal = test_terminal();
    terminal.set_detected_state(Some(Agent::Pi), AgentState::Idle);
    terminal
        .set_hook_authority(
            "custom:pi".into(),
            "pi".into(),
            AgentState::Working,
            None,
            Some(10),
        )
        .expect("custom state should be accepted");

    let mutation = terminal
        .release_agent_with_mutation("custom:pi", "pi", Some(11))
        .expect("custom release should be accepted");

    assert!(!mutation.agent_released);
    assert!(terminal.hook_authority.is_none());
    assert_eq!(terminal.detected_agent, Some(Agent::Pi));
    assert_eq!(terminal.effective_agent_label(), Some("pi"));
    assert_eq!(terminal.state, AgentState::Idle);
}

#[test]
fn agent_process_exit_tracks_recent_respawn_window() {
    let mut terminal = test_terminal();
    let now = std::time::Instant::now();

    terminal.set_detected_state_with_screen_signals_at(
        Some(Agent::OpenCode),
        AgentState::Idle,
        false,
        false,
        false,
        true,
        now,
    );

    assert!(terminal.agent_process_exited_within(now, Duration::from_secs(2)));
    assert!(
        !terminal.agent_process_exited_within(now + Duration::from_secs(3), Duration::from_secs(2))
    );

    terminal.set_detected_state_with_screen_signals_at(
        Some(Agent::OpenCode),
        AgentState::Working,
        false,
        false,
        true,
        false,
        now + Duration::from_secs(4),
    );

    assert!(
        !terminal.agent_process_exited_within(now + Duration::from_secs(4), Duration::from_secs(2))
    );
}

#[test]
fn unsequenced_hook_report_is_ignored_after_source_uses_sequence() {
    let mut terminal = test_terminal();
    terminal.set_detected_state(Some(Agent::Pi), AgentState::Idle);
    anchor_full_lifecycle_session(
        &mut terminal,
        Agent::Pi,
        "herdr:pi",
        "pi",
        crate::agent_meta::resume::AgentSessionRef::path(test_session_path("root.jsonl")).unwrap(),
    );
    terminal.set_hook_authority(
        "herdr:pi".into(),
        "pi".into(),
        AgentState::Working,
        None,
        Some(20),
    );

    let change =
        terminal.set_hook_authority("herdr:pi".into(), "pi".into(), AgentState::Idle, None, None);

    assert!(change.is_none());
    assert_eq!(terminal.state, AgentState::Working);
}

#[test]
fn stale_clear_all_sequence_is_checked_against_current_authority_source() {
    let mut terminal = test_terminal();
    terminal.set_detected_state(Some(Agent::Pi), AgentState::Idle);
    anchor_full_lifecycle_session(
        &mut terminal,
        Agent::Pi,
        "herdr:pi",
        "pi",
        crate::agent_meta::resume::AgentSessionRef::path(test_session_path("root.jsonl")).unwrap(),
    );
    terminal.set_hook_authority(
        "herdr:pi".into(),
        "pi".into(),
        AgentState::Working,
        None,
        Some(20),
    );

    let change = terminal.clear_hook_authority(None, Some(19));

    assert!(change.is_none());
    assert_eq!(terminal.state, AgentState::Working);
    assert!(terminal.hook_authority.is_some());
}

#[test]
fn same_sequence_from_different_sources_is_independent() {
    let mut terminal = test_terminal();
    terminal.set_detected_state(Some(Agent::Pi), AgentState::Idle);
    terminal.set_hook_authority(
        "herdr:pi".into(),
        "pi".into(),
        AgentState::Working,
        None,
        Some(20),
    );

    terminal.set_hook_authority(
        "custom:pi".into(),
        "pi".into(),
        AgentState::Idle,
        None,
        Some(19),
    );

    assert_eq!(terminal.state, AgentState::Idle);
    assert_eq!(
        terminal.hook_authority.as_ref().unwrap().source,
        "custom:pi"
    );
}
