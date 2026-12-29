use std::time::{Duration, Instant};

use crate::detect::{Agent, AgentState};
use crate::terminal::state::hook_arbitration::{
    FullLifecycleHookSuppressionReason, SuppressedFullLifecycleHookReport,
};

use super::{anchor_full_lifecycle_session, test_session_path, test_terminal};

#[test]
fn session_only_report_does_not_create_hook_authority() {
    for (agent, source, label, session_id) in [
        (Agent::Codex, "herdr:codex", "codex", "codex-session"),
        (Agent::Devin, "herdr:devin", "devin", "devin-session"),
    ] {
        let mut terminal = test_terminal();
        terminal.set_detected_state(Some(agent), AgentState::Idle);

        let mutation = terminal.set_agent_session_ref(
            source.into(),
            label.into(),
            crate::agent_meta::resume::AgentSessionRef::id(session_id),
            Some(1),
        );

        assert!(mutation.is_some());
        assert!(terminal.hook_authority.is_none());
        assert!(!terminal.full_lifecycle_hook_authority_active());
        assert_eq!(terminal.state, AgentState::Idle);

        terminal.set_detected_state_with_screen_signals_at(
            Some(agent),
            AgentState::Working,
            false,
            false,
            false,
            false,
            Instant::now(),
        );

        assert_eq!(terminal.state, AgentState::Working);
    }
}

#[test]
fn startup_session_claim_activates_full_lifecycle_integrations() {
    for (agent, source, label) in [
        (Agent::Kimi, "herdr:kimi", "kimi"),
        (Agent::Kilo, "herdr:kilo", "kilo"),
    ] {
        let mut terminal = test_terminal();
        terminal.set_detected_state(Some(agent), AgentState::Idle);
        let session_ref = crate::agent_meta::resume::AgentSessionRef::id(format!("{label}-root"));

        let session = terminal.set_agent_session_ref_for_session_start(
            source.into(),
            label.into(),
            session_ref.clone(),
            Some(10),
            Some("startup".into()),
        );
        let working = terminal.set_hook_authority_with_session_ref(
            source.into(),
            label.into(),
            AgentState::Working,
            None,
            session_ref,
            Some(11),
        );

        assert!(
            session.is_some(),
            "{label} should accept its startup session"
        );
        assert!(
            working.is_some(),
            "{label} should accept state after startup"
        );
        assert_eq!(terminal.state, AgentState::Working);
    }
}

#[test]
fn session_identity_claims_leave_state_to_detection() {
    for (source, label, agent, start_source, replacement_source) in [
        (
            "herdr:hermes",
            "hermes",
            Agent::Hermes,
            Some("startup"),
            Some("resume"),
        ),
        (
            "herdr:antigravity_cli",
            "agy",
            Agent::Antigravity,
            None,
            None,
        ),
    ] {
        let mut terminal = test_terminal();
        terminal.set_detected_state(Some(agent), AgentState::Idle);
        let first_ref =
            crate::agent_meta::resume::AgentSessionRef::id(format!("{label}-root")).unwrap();
        let first = terminal.set_agent_session_ref_for_session_start(
            source.into(),
            label.into(),
            Some(first_ref.clone()),
            Some(10),
            start_source.map(str::to_string),
        );

        assert!(first.is_some(), "{label} should accept its session");
        assert!(terminal.hook_authority.is_none());
        assert_eq!(terminal.state, AgentState::Idle);
        assert_eq!(
            terminal
                .persisted_agent_session
                .as_ref()
                .map(|session| &session.session_ref),
            Some(&first_ref)
        );

        terminal.set_detected_state(Some(agent), AgentState::Working);
        let replacement_ref =
            crate::agent_meta::resume::AgentSessionRef::id(format!("{label}-replacement")).unwrap();
        let replacement = terminal.set_agent_session_ref_for_session_start(
            source.into(),
            label.into(),
            Some(replacement_ref.clone()),
            Some(11),
            start_source.map(str::to_string),
        );

        assert!(
            replacement.is_some_and(|mutation| mutation.session_ref_changed),
            "{label} should replace its detected session"
        );
        assert!(terminal.hook_authority.is_none());
        assert_eq!(terminal.state, AgentState::Working);
        assert_eq!(
            terminal
                .persisted_agent_session
                .as_ref()
                .map(|session| &session.session_ref),
            Some(&replacement_ref)
        );

        let legacy_state = terminal.set_hook_authority_with_session_ref(
            source.into(),
            label.into(),
            AgentState::Blocked,
            None,
            Some(replacement_ref.clone()),
            Some(12),
        );
        assert!(legacy_state.is_none());
        assert!(terminal.hook_authority.is_none());
        assert_eq!(terminal.state, AgentState::Working);

        terminal.set_detected_state(None, AgentState::Unknown);
        let background_ref =
            crate::agent_meta::resume::AgentSessionRef::id(format!("{label}-background")).unwrap();
        let background_replacement = terminal.set_agent_session_ref_for_session_start(
            source.into(),
            label.into(),
            Some(background_ref.clone()),
            Some(13),
            replacement_source.map(str::to_string),
        );
        assert!(
            background_replacement.is_none(),
            "{label} should reject a background replacement"
        );
        assert_eq!(
            terminal
                .persisted_agent_session
                .as_ref()
                .map(|session| &session.session_ref),
            Some(&replacement_ref)
        );

        terminal.set_detected_state(Some(agent), AgentState::Idle);
        let retried_replacement = terminal.set_agent_session_ref_for_session_start(
            source.into(),
            label.into(),
            Some(background_ref.clone()),
            Some(14),
            replacement_source.map(str::to_string),
        );
        assert!(
            retried_replacement.is_some_and(|mutation| mutation.session_ref_changed),
            "{label} should replace the session once detected"
        );
        assert_eq!(
            terminal
                .persisted_agent_session
                .as_ref()
                .map(|session| &session.session_ref),
            Some(&background_ref)
        );
    }
}

#[test]
fn pi_session_replacement_reports_reanchor_full_lifecycle_authority() {
    for reason in ["new", "resume", "fork"] {
        let mut terminal = test_terminal();
        let old_session = test_session_path(&format!("pi-{reason}-old.jsonl"));
        let new_session = test_session_path(&format!("pi-{reason}-new.jsonl"));
        terminal.set_detected_state(Some(Agent::Pi), AgentState::Idle);
        terminal.set_hook_authority_with_session_ref(
            "herdr:pi".into(),
            "pi".into(),
            AgentState::Idle,
            None,
            crate::agent_meta::resume::AgentSessionRef::path(old_session),
            Some(10),
        );

        let session_report = terminal.set_agent_session_ref_for_session_start(
            "herdr:pi".into(),
            "pi".into(),
            crate::agent_meta::resume::AgentSessionRef::path(new_session.clone()),
            Some(11),
            Some(reason.into()),
        );

        assert!(
            session_report.is_some(),
            "{reason} should replace the previous Pi session"
        );
        assert!(terminal.hook_authority.is_none());

        let working = terminal.set_hook_authority_with_session_ref(
            "herdr:pi".into(),
            "pi".into(),
            AgentState::Working,
            None,
            crate::agent_meta::resume::AgentSessionRef::path(new_session.clone()),
            Some(12),
        );

        assert!(
            working.is_some(),
            "{reason} should accept working for the replacement session"
        );
        assert_eq!(terminal.state, AgentState::Working);
        assert_eq!(
            terminal.hook_authority.as_ref().unwrap().session_ref,
            crate::agent_meta::resume::AgentSessionRef::path(new_session)
        );
    }
}

#[test]
fn pi_resume_reactivates_a_previously_stale_session() {
    let mut terminal = test_terminal();
    let session_a = test_session_path("pi-session-a.jsonl");
    let session_b = test_session_path("pi-session-b.jsonl");
    terminal.set_detected_state(Some(Agent::Pi), AgentState::Idle);
    terminal.set_hook_authority_with_session_ref(
        "herdr:pi".into(),
        "pi".into(),
        AgentState::Idle,
        None,
        crate::agent_meta::resume::AgentSessionRef::path(session_a.clone()),
        Some(10),
    );

    terminal.set_agent_session_ref_for_session_start(
        "herdr:pi".into(),
        "pi".into(),
        crate::agent_meta::resume::AgentSessionRef::path(session_b.clone()),
        Some(11),
        Some("new".into()),
    );
    terminal.set_hook_authority_with_session_ref(
        "herdr:pi".into(),
        "pi".into(),
        AgentState::Idle,
        None,
        crate::agent_meta::resume::AgentSessionRef::path(session_b.clone()),
        Some(12),
    );

    let resumed = terminal.set_agent_session_ref_for_session_start(
        "herdr:pi".into(),
        "pi".into(),
        crate::agent_meta::resume::AgentSessionRef::path(session_a.clone()),
        Some(13),
        Some("resume".into()),
    );
    let working = terminal.set_hook_authority_with_session_ref(
        "herdr:pi".into(),
        "pi".into(),
        AgentState::Working,
        None,
        crate::agent_meta::resume::AgentSessionRef::path(session_a.clone()),
        Some(14),
    );

    assert!(resumed.is_some());
    assert!(working.is_some());
    assert_eq!(terminal.state, AgentState::Working);
    assert_eq!(
        terminal.hook_authority.as_ref().unwrap().session_ref,
        crate::agent_meta::resume::AgentSessionRef::path(session_a)
    );

    let late_session_b = terminal.set_hook_authority_with_session_ref(
        "herdr:pi".into(),
        "pi".into(),
        AgentState::Idle,
        None,
        crate::agent_meta::resume::AgentSessionRef::path(session_b),
        Some(15),
    );
    assert!(late_session_b.is_none());
    assert_eq!(terminal.state, AgentState::Working);
}

#[test]
fn pi_startup_adopts_persisted_session_without_live_authority() {
    let mut terminal = test_terminal();
    let old_session = test_session_path("pi-startup-old.jsonl");
    let new_session = test_session_path("pi-startup-new.jsonl");
    terminal.set_detected_state(Some(Agent::Pi), AgentState::Idle);
    terminal.set_persisted_agent_session(crate::agent_meta::resume::PersistedAgentSession {
        source: "herdr:pi".into(),
        agent: "pi".into(),
        session_ref: crate::agent_meta::resume::AgentSessionRef::path(old_session)
            .expect("test session path should be valid"),
    });

    let startup = terminal.set_agent_session_ref_for_session_start(
        "herdr:pi".into(),
        "pi".into(),
        crate::agent_meta::resume::AgentSessionRef::path(new_session.clone()),
        Some(11),
        Some("startup".into()),
    );

    assert!(startup.is_some());
    assert_eq!(
        terminal.current_session_identity_for_persistence(),
        Some((
            "herdr:pi".into(),
            "pi".into(),
            crate::agent_meta::resume::AgentSessionRefKind::Path,
            new_session,
        ))
    );
}

#[test]
fn pi_non_replacement_reports_preserve_full_lifecycle_authority() {
    for reason in [None, Some("reload"), Some("startup")] {
        let mut terminal = test_terminal();
        let old_session = test_session_path("pi-current.jsonl");
        let new_session = test_session_path("pi-unexpected.jsonl");
        terminal.set_detected_state(Some(Agent::Pi), AgentState::Idle);
        anchor_full_lifecycle_session(
            &mut terminal,
            Agent::Pi,
            "herdr:pi",
            "pi",
            crate::agent_meta::resume::AgentSessionRef::path(old_session.clone()).unwrap(),
        );
        terminal.set_hook_authority_with_session_ref(
            "herdr:pi".into(),
            "pi".into(),
            AgentState::Idle,
            None,
            crate::agent_meta::resume::AgentSessionRef::path(old_session.clone()),
            Some(10),
        );

        let session_report = terminal.set_agent_session_ref_for_session_start(
            "herdr:pi".into(),
            "pi".into(),
            crate::agent_meta::resume::AgentSessionRef::path(new_session.clone()),
            Some(11),
            reason.map(str::to_string),
        );
        let working = terminal.set_hook_authority_with_session_ref(
            "herdr:pi".into(),
            "pi".into(),
            AgentState::Working,
            None,
            crate::agent_meta::resume::AgentSessionRef::path(new_session),
            Some(12),
        );

        assert!(session_report.is_none());
        assert!(working.is_none());
        assert_eq!(terminal.state, AgentState::Idle);
        assert_eq!(
            terminal.hook_authority.as_ref().unwrap().session_ref,
            crate::agent_meta::resume::AgentSessionRef::path(old_session),
            "{reason:?} must not replace the current Pi session"
        );
    }
}

#[test]
fn omp_resume_session_report_reanchors_full_lifecycle_authority() {
    let mut terminal = test_terminal();
    let old_session = test_session_path("omp-old.jsonl");
    let new_session = test_session_path("omp-new.jsonl");
    terminal.set_detected_state(Some(Agent::Omp), AgentState::Idle);
    terminal.set_hook_authority_with_session_ref(
        "herdr:omp".into(),
        "omp".into(),
        AgentState::Working,
        None,
        crate::agent_meta::resume::AgentSessionRef::path(old_session.clone()),
        Some(10),
    );

    let session_report = terminal.set_agent_session_ref_for_session_start(
        "herdr:omp".into(),
        "omp".into(),
        crate::agent_meta::resume::AgentSessionRef::path(new_session.clone()),
        Some(11),
        Some("resume".into()),
    );

    assert!(session_report.is_some());
    assert!(terminal.hook_authority.is_none());
    assert_eq!(
        terminal
            .persisted_agent_session
            .as_ref()
            .unwrap()
            .session_ref,
        crate::agent_meta::resume::AgentSessionRef::path(new_session.clone()).unwrap()
    );

    let blocked = terminal.set_hook_authority_with_session_ref(
        "herdr:omp".into(),
        "omp".into(),
        AgentState::Blocked,
        Some("waiting".into()),
        crate::agent_meta::resume::AgentSessionRef::path(new_session.clone()),
        Some(12),
    );

    assert!(blocked.is_some());
    assert_eq!(terminal.state, AgentState::Blocked);
    assert_eq!(
        terminal.hook_authority.as_ref().unwrap().session_ref,
        crate::agent_meta::resume::AgentSessionRef::path(new_session)
    );

    let stale = terminal.set_hook_authority_with_session_ref(
        "herdr:omp".into(),
        "omp".into(),
        AgentState::Working,
        None,
        crate::agent_meta::resume::AgentSessionRef::path(old_session),
        Some(13),
    );

    assert!(stale.is_none());
    assert_eq!(terminal.state, AgentState::Blocked);
}

#[test]
fn mastracode_session_start_replaces_current_root_session() {
    let mut terminal = test_terminal();
    terminal.set_detected_state(Some(Agent::Mastracode), AgentState::Idle);
    terminal
        .set_agent_session_ref_for_session_start(
            "herdr:mastracode".into(),
            "mastracode".into(),
            crate::agent_meta::resume::AgentSessionRef::id("mastracode-old"),
            Some(20),
            Some("startup".into()),
        )
        .expect("initial root session");

    let replacement = terminal.set_agent_session_ref_for_session_start(
        "herdr:mastracode".into(),
        "mastracode".into(),
        crate::agent_meta::resume::AgentSessionRef::id("mastracode-new"),
        Some(21),
        Some("startup".into()),
    );

    assert!(replacement.is_some_and(|mutation| mutation.session_ref_changed));
    assert_eq!(
        terminal
            .persisted_agent_session
            .as_ref()
            .map(|session| session.session_ref.value.as_str()),
        Some("mastracode-new")
    );
}

#[test]
fn accepted_hook_report_stores_session_ref() {
    let mut terminal = test_terminal();
    let session_path = test_session_path("pi.jsonl");
    anchor_full_lifecycle_session(
        &mut terminal,
        Agent::Pi,
        "herdr:pi",
        "pi",
        crate::agent_meta::resume::AgentSessionRef::path(session_path.clone()).unwrap(),
    );
    let mutation = terminal
        .set_hook_authority_with_session_ref(
            "herdr:pi".into(),
            "pi".into(),
            AgentState::Working,
            None,
            crate::agent_meta::resume::AgentSessionRef::path(session_path.clone()),
            Some(20),
        )
        .expect("accepted report");

    assert!(!mutation.session_ref_changed);
    assert_eq!(
        terminal
            .hook_authority
            .as_ref()
            .and_then(|authority| authority.session_ref.as_ref())
            .map(|session_ref| (&session_ref.kind, session_ref.value.as_str())),
        Some((
            &crate::agent_meta::resume::AgentSessionRefKind::Path,
            session_path.as_str()
        ))
    );
}

#[test]
fn stale_hook_report_cannot_overwrite_session_ref() {
    let mut terminal = test_terminal();
    let session_path = test_session_path("pi.jsonl");
    let new_session_path = test_session_path("new.jsonl");
    anchor_full_lifecycle_session(
        &mut terminal,
        Agent::Pi,
        "herdr:pi",
        "pi",
        crate::agent_meta::resume::AgentSessionRef::path(session_path.clone()).unwrap(),
    );
    terminal.set_hook_authority_with_session_ref(
        "herdr:pi".into(),
        "pi".into(),
        AgentState::Working,
        None,
        crate::agent_meta::resume::AgentSessionRef::path(session_path.clone()),
        Some(20),
    );

    let mutation = terminal.set_hook_authority_with_session_ref(
        "herdr:pi".into(),
        "pi".into(),
        AgentState::Working,
        None,
        crate::agent_meta::resume::AgentSessionRef::path(new_session_path),
        Some(19),
    );

    assert!(mutation.is_none());
    assert_eq!(
        terminal
            .hook_authority
            .as_ref()
            .and_then(|authority| authority.session_ref.as_ref())
            .map(|session_ref| session_ref.value.as_str()),
        Some(session_path.as_str())
    );
}

#[test]
fn accepted_hook_report_without_session_ref_clears_previous_ref() {
    let mut terminal = test_terminal();
    let session_path = test_session_path("pi.jsonl");
    anchor_full_lifecycle_session(
        &mut terminal,
        Agent::Pi,
        "herdr:pi",
        "pi",
        crate::agent_meta::resume::AgentSessionRef::path(session_path.clone()).unwrap(),
    );
    terminal.set_hook_authority_with_session_ref(
        "herdr:pi".into(),
        "pi".into(),
        AgentState::Working,
        None,
        crate::agent_meta::resume::AgentSessionRef::path(session_path),
        Some(20),
    );

    let mutation = terminal
        .set_hook_authority_with_session_ref(
            "herdr:pi".into(),
            "pi".into(),
            AgentState::Working,
            None,
            None,
            Some(21),
        )
        .expect("accepted report");

    assert!(mutation.session_ref_changed);
    assert!(mutation.effective_state_change.is_none());
    assert!(terminal
        .hook_authority
        .as_ref()
        .unwrap()
        .session_ref
        .is_none());
}

#[test]
fn different_same_agent_session_ref_is_ignored_until_current_session_clears() {
    let mut terminal = test_terminal();
    terminal
        .set_agent_session_ref(
            "herdr:claude".into(),
            "claude".into(),
            crate::agent_meta::resume::AgentSessionRef::id("claude-session"),
            Some(20),
        )
        .expect("initial session should be accepted");

    let mutation = terminal.set_agent_session_ref(
        "herdr:claude".into(),
        "claude".into(),
        crate::agent_meta::resume::AgentSessionRef::id("nested-session"),
        Some(21),
    );

    assert!(mutation.is_none());
    assert_eq!(
        terminal.hook_report_sequences.get("herdr:claude"),
        Some(&21)
    );
    assert_eq!(
        terminal
            .persisted_agent_session
            .as_ref()
            .map(|session| session.session_ref.value.as_str()),
        Some("claude-session")
    );
}

#[test]
fn claude_startup_session_ref_does_not_replace_existing_session_ref() {
    let mut terminal = test_terminal();
    terminal
        .set_agent_session_ref(
            "herdr:claude".into(),
            "claude".into(),
            crate::agent_meta::resume::AgentSessionRef::id("claude-session"),
            Some(20),
        )
        .expect("initial session should be accepted");

    let mutation = terminal.set_agent_session_ref_for_session_start(
        "herdr:claude".into(),
        "claude".into(),
        crate::agent_meta::resume::AgentSessionRef::id("nested-session"),
        Some(21),
        Some("startup".into()),
    );

    assert!(mutation.is_none());
    assert_eq!(
        terminal
            .persisted_agent_session
            .as_ref()
            .map(|session| session.session_ref.value.as_str()),
        Some("claude-session")
    );
}

#[test]
fn claude_lifecycle_session_ref_replaces_existing_session_ref() {
    for session_start_source in ["clear", "resume", "compact"] {
        let mut terminal = test_terminal();
        terminal
            .set_agent_session_ref(
                "herdr:claude".into(),
                "claude".into(),
                crate::agent_meta::resume::AgentSessionRef::id("claude-session"),
                Some(20),
            )
            .expect("initial session should be accepted");

        let next_session = format!("{session_start_source}-session");
        let mutation = terminal
            .set_agent_session_ref_for_session_start(
                "herdr:claude".into(),
                "claude".into(),
                crate::agent_meta::resume::AgentSessionRef::id(&next_session),
                Some(21),
                Some(session_start_source.into()),
            )
            .unwrap_or_else(|| panic!("{session_start_source} should replace the session"));

        assert!(
            mutation.session_ref_changed,
            "{session_start_source} should mark the session changed"
        );
        assert_eq!(
            terminal
                .persisted_agent_session
                .as_ref()
                .map(|session| session.session_ref.value.as_str()),
            Some(next_session.as_str()),
            "{session_start_source} should store the replacement session"
        );
    }
}

#[test]
fn codex_lifecycle_session_ref_replaces_existing_session_ref() {
    for session_start_source in ["startup", "clear", "resume", "compact"] {
        let mut terminal = test_terminal();
        terminal
            .set_agent_session_ref(
                "herdr:codex".into(),
                "codex".into(),
                crate::agent_meta::resume::AgentSessionRef::id("codex-session"),
                Some(20),
            )
            .expect("initial session should be accepted");

        let next_session = format!("codex-{session_start_source}-session");
        let mutation = terminal
            .set_agent_session_ref_for_session_start(
                "herdr:codex".into(),
                "codex".into(),
                crate::agent_meta::resume::AgentSessionRef::id(&next_session),
                Some(21),
                Some(session_start_source.into()),
            )
            .unwrap_or_else(|| panic!("{session_start_source} should replace the session"));

        assert!(mutation.session_ref_changed);
        assert_eq!(
            terminal
                .persisted_agent_session
                .as_ref()
                .map(|session| session.session_ref.value.as_str()),
            Some(next_session.as_str())
        );
    }
}

#[test]
fn qwen_lifecycle_session_ref_replaces_existing_session_ref() {
    for session_start_source in ["startup", "clear", "resume", "compact", "branch"] {
        let mut terminal = test_terminal();
        terminal.set_detected_state(Some(Agent::Qwen), AgentState::Idle);
        terminal
            .set_agent_session_ref(
                "herdr:qwen".into(),
                "qwen".into(),
                crate::agent_meta::resume::AgentSessionRef::id("qwen-session"),
                Some(20),
            )
            .expect("initial session should be accepted");

        let next_session = format!("qwen-{session_start_source}-session");
        let mutation = terminal
            .set_agent_session_ref_for_session_start(
                "herdr:qwen".into(),
                "qwen".into(),
                crate::agent_meta::resume::AgentSessionRef::id(&next_session),
                Some(21),
                Some(session_start_source.into()),
            )
            .unwrap_or_else(|| panic!("{session_start_source} should replace the session"));

        assert!(mutation.session_ref_changed);
        assert_eq!(
            terminal
                .persisted_agent_session
                .as_ref()
                .map(|session| session.session_ref.value.as_str()),
            Some(next_session.as_str())
        );
    }
}

#[test]
fn qwen_session_ref_does_not_replace_without_foreground_qwen() {
    let mut terminal = test_terminal();
    terminal
        .set_agent_session_ref(
            "herdr:qwen".into(),
            "qwen".into(),
            crate::agent_meta::resume::AgentSessionRef::id("qwen-parent"),
            Some(20),
        )
        .expect("initial session should be accepted");

    let mutation = terminal.set_agent_session_ref_for_session_start(
        "herdr:qwen".into(),
        "qwen".into(),
        crate::agent_meta::resume::AgentSessionRef::id("qwen-branch"),
        Some(21),
        Some("branch".into()),
    );

    assert!(mutation.is_none());
    assert_eq!(
        terminal
            .persisted_agent_session
            .as_ref()
            .map(|session| session.session_ref.value.as_str()),
        Some("qwen-parent")
    );
}

#[test]
fn grok_new_session_ref_replaces_existing_session_ref() {
    let mut terminal = test_terminal();
    terminal
        .set_agent_session_ref(
            "herdr:grok".into(),
            "grok".into(),
            crate::agent_meta::resume::AgentSessionRef::id("grok-old"),
            Some(20),
        )
        .expect("initial session should be accepted");

    let mutation = terminal
        .set_agent_session_ref_for_session_start(
            "herdr:grok".into(),
            "grok".into(),
            crate::agent_meta::resume::AgentSessionRef::id("grok-new"),
            Some(21),
            Some("new".into()),
        )
        .expect("new should replace the grok session");

    assert!(mutation.session_ref_changed);
    assert_eq!(
        terminal
            .persisted_agent_session
            .as_ref()
            .map(|session| session.session_ref.value.as_str()),
        Some("grok-new")
    );
}

#[test]
fn opencode_server_new_does_not_replace_existing_session_ref() {
    let mut terminal = test_terminal();
    terminal.set_detected_state(Some(Agent::OpenCode), AgentState::Idle);
    terminal
        .set_agent_session_ref_for_session_start(
            "herdr:opencode".into(),
            "opencode".into(),
            crate::agent_meta::resume::AgentSessionRef::id("opencode-visible"),
            None,
            Some("select".into()),
        )
        .expect("local selection should be accepted");

    let mutation = terminal.set_agent_session_ref_for_session_start(
        "herdr:opencode".into(),
        "opencode".into(),
        crate::agent_meta::resume::AgentSessionRef::id("opencode-attached-client"),
        Some(21),
        Some("new".into()),
    );

    assert!(mutation.is_none());
    assert_eq!(
        terminal
            .persisted_agent_session
            .as_ref()
            .map(|session| session.session_ref.value.as_str()),
        Some("opencode-visible")
    );
}

#[test]
fn opencode_server_resume_does_not_replace_existing_session_ref() {
    let mut terminal = test_terminal();
    terminal.set_detected_state(Some(Agent::OpenCode), AgentState::Idle);
    terminal
        .set_agent_session_ref_for_session_start(
            "herdr:opencode".into(),
            "opencode".into(),
            crate::agent_meta::resume::AgentSessionRef::id("opencode-visible"),
            None,
            Some("select".into()),
        )
        .expect("local selection should be accepted");

    let mutation = terminal.set_agent_session_ref_for_session_start(
        "herdr:opencode".into(),
        "opencode".into(),
        crate::agent_meta::resume::AgentSessionRef::id("opencode-attached-client"),
        Some(21),
        Some("resume".into()),
    );

    assert!(mutation.is_none());
    assert_eq!(
        terminal
            .persisted_agent_session
            .as_ref()
            .map(|session| session.session_ref.value.as_str()),
        Some("opencode-visible")
    );
}

#[test]
fn opencode_tui_selection_anchors_after_process_detection() {
    let mut terminal = test_terminal();
    let startup_selection = terminal.set_agent_session_ref_for_session_start(
        "herdr:opencode".into(),
        "opencode".into(),
        crate::agent_meta::resume::AgentSessionRef::id("opencode-startup-selection"),
        None,
        Some("select".into()),
    );
    assert!(startup_selection.is_none());
    assert_eq!(
        terminal
            .suppressed_full_lifecycle_hook_reports
            .get("herdr:opencode")
            .and_then(|suppressed| suppressed.replacement_session_ref.as_ref())
            .map(|session| session.value.as_str()),
        Some("opencode-startup-selection")
    );

    terminal.set_detected_state(Some(Agent::OpenCode), AgentState::Idle);
    assert_eq!(
        terminal
            .persisted_agent_session
            .as_ref()
            .map(|session| session.session_ref.value.as_str()),
        Some("opencode-startup-selection")
    );
    assert!(!terminal
        .suppressed_full_lifecycle_hook_reports
        .contains_key("herdr:opencode"));

    terminal.suppressed_full_lifecycle_hook_reports.insert(
        "herdr:opencode".into(),
        SuppressedFullLifecycleHookReport {
            agent_label: "opencode".into(),
            session_ref: None,
            observed_at: Instant::now(),
            reason: FullLifecycleHookSuppressionReason::ProcessExit,
            replacement_session_ref: None,
            pending_replacement_report: None,
        },
    );
    let selected = terminal
        .set_agent_session_ref_for_session_start(
            "herdr:opencode".into(),
            "opencode".into(),
            crate::agent_meta::resume::AgentSessionRef::id("opencode-reselected"),
            None,
            Some("select".into()),
        )
        .expect("local TUI selection should reconcile generation suppression");

    assert!(selected.session_ref_changed);
    assert!(!terminal
        .suppressed_full_lifecycle_hook_reports
        .contains_key("herdr:opencode"));
    assert_eq!(
        terminal
            .persisted_agent_session
            .as_ref()
            .map(|session| session.session_ref.value.as_str()),
        Some("opencode-reselected")
    );
    assert!(!terminal
        .hook_report_sequences
        .contains_key("herdr:opencode"));
}

#[test]
fn opencode_child_prompt_reports_with_root_id_preserve_lifecycle_authority() {
    let mut terminal = test_terminal();
    let root = crate::agent_meta::resume::AgentSessionRef::id("opencode-root").unwrap();
    anchor_full_lifecycle_session(
        &mut terminal,
        Agent::OpenCode,
        "herdr:opencode",
        "opencode",
        root.clone(),
    );

    // The plugin projects child permission/question events onto their root.
    for (seq, state) in [
        (20, AgentState::Working),
        (21, AgentState::Blocked),
        (22, AgentState::Working),
        (23, AgentState::Idle),
    ] {
        let mutation = terminal
            .set_hook_authority_with_session_ref(
                "herdr:opencode".into(),
                "opencode".into(),
                state,
                None,
                Some(root.clone()),
                Some(seq),
            )
            .expect("root-scoped lifecycle report should be accepted");
        assert!(!mutation.session_ref_changed);
        assert_eq!(terminal.state, state);
        assert_eq!(
            terminal
                .hook_authority
                .as_ref()
                .unwrap()
                .session_ref
                .as_ref(),
            Some(&root)
        );
    }

    let foreign_child_prompt = terminal.set_hook_authority_with_session_ref(
        "herdr:opencode".into(),
        "opencode".into(),
        AgentState::Blocked,
        None,
        crate::agent_meta::resume::AgentSessionRef::id("opencode-other-root"),
        Some(24),
    );
    assert!(foreign_child_prompt.is_none());
    assert_eq!(terminal.state, AgentState::Idle);
}

#[test]
fn opencode_tui_selection_reanchors_full_lifecycle_authority() {
    let mut terminal = test_terminal();
    let old_session = crate::agent_meta::resume::AgentSessionRef::id("opencode-newer").unwrap();
    let selected_session =
        crate::agent_meta::resume::AgentSessionRef::id("opencode-selected-older").unwrap();
    anchor_full_lifecycle_session(
        &mut terminal,
        Agent::OpenCode,
        "herdr:opencode",
        "opencode",
        old_session.clone(),
    );
    terminal
        .set_hook_authority_with_session_ref(
            "herdr:opencode".into(),
            "opencode".into(),
            AgentState::Idle,
            None,
            Some(old_session.clone()),
            Some(20),
        )
        .expect("initial session should own lifecycle state");
    let attached_session =
        crate::agent_meta::resume::AgentSessionRef::id("opencode-attached-client").unwrap();
    let attached = terminal.set_hook_authority_with_session_ref(
        "herdr:opencode".into(),
        "opencode".into(),
        AgentState::Working,
        None,
        Some(attached_session.clone()),
        Some(21),
    );
    assert!(attached.is_none());
    assert!(!terminal
        .suppressed_full_lifecycle_hook_reports
        .contains_key("herdr:opencode"));

    let selected = terminal
        .set_agent_session_ref_for_session_start(
            "herdr:opencode".into(),
            "opencode".into(),
            Some(selected_session.clone()),
            None,
            Some("select".into()),
        )
        .expect("selected session should replace the previous session");

    assert!(selected.session_ref_changed);
    assert!(terminal.hook_authority.is_none());
    assert!(!terminal
        .suppressed_full_lifecycle_hook_reports
        .contains_key("herdr:opencode"));
    assert_eq!(
        terminal.hook_report_sequences.get("herdr:opencode"),
        Some(&20)
    );
    assert_eq!(
        terminal
            .persisted_agent_session
            .as_ref()
            .map(|session| &session.session_ref),
        Some(&selected_session)
    );

    terminal
        .set_hook_authority_with_session_ref(
            "herdr:opencode".into(),
            "opencode".into(),
            AgentState::Working,
            None,
            Some(selected_session.clone()),
            Some(21),
        )
        .expect("selected session should regain lifecycle authority");
    assert_eq!(terminal.state, AgentState::Working);
    assert_eq!(
        terminal
            .hook_authority
            .as_ref()
            .and_then(|authority| authority.session_ref.as_ref()),
        Some(&selected_session)
    );

    let late_old_session = terminal.set_hook_authority_with_session_ref(
        "herdr:opencode".into(),
        "opencode".into(),
        AgentState::Idle,
        None,
        Some(old_session),
        Some(22),
    );
    assert!(late_old_session.is_none());
    assert_eq!(terminal.state, AgentState::Working);
    assert_eq!(
        terminal
            .hook_authority
            .as_ref()
            .and_then(|authority| authority.session_ref.as_ref()),
        Some(&selected_session)
    );

    let late_attached_session = terminal.set_hook_authority_with_session_ref(
        "herdr:opencode".into(),
        "opencode".into(),
        AgentState::Blocked,
        None,
        Some(attached_session),
        Some(23),
    );
    assert!(late_attached_session.is_none());
    assert_eq!(terminal.state, AgentState::Working);

    let final_session =
        crate::agent_meta::resume::AgentSessionRef::id("opencode-final-selection").unwrap();
    terminal
        .set_agent_session_ref_for_session_start(
            "herdr:opencode".into(),
            "opencode".into(),
            Some(final_session.clone()),
            None,
            Some("select".into()),
        )
        .expect("another local selection should remain authoritative");
    assert_eq!(
        terminal
            .persisted_agent_session
            .as_ref()
            .map(|session| &session.session_ref),
        Some(&final_session)
    );
    assert!(!terminal
        .suppressed_full_lifecycle_hook_reports
        .contains_key("herdr:opencode"));
}

#[test]
fn pi_session_replacement_clears_the_previous_sessions_alias() {
    let mut terminal = test_terminal();
    terminal.set_detected_state(Some(Agent::Pi), AgentState::Idle);
    terminal
        .set_agent_session_ref_for_session_start(
            "herdr:pi".into(),
            "pi".into(),
            crate::agent_meta::resume::AgentSessionRef::id("pi-old"),
            Some(20),
            Some("new".into()),
        )
        .expect("initial session should be accepted");
    terminal.set_agent_name("reviewer".into());

    terminal
        .set_agent_session_ref_for_session_start(
            "herdr:pi".into(),
            "pi".into(),
            crate::agent_meta::resume::AgentSessionRef::id("pi-new"),
            Some(21),
            Some("new".into()),
        )
        .expect("new should replace the session");

    assert!(terminal.agent_name.is_none());
}

#[test]
fn opencode_session_ref_without_start_source_does_not_replace_existing() {
    let mut terminal = test_terminal();
    terminal.set_detected_state(Some(Agent::OpenCode), AgentState::Idle);
    terminal
        .set_agent_session_ref_for_session_start(
            "herdr:opencode".into(),
            "opencode".into(),
            crate::agent_meta::resume::AgentSessionRef::id("opencode-old"),
            None,
            Some("select".into()),
        )
        .expect("local selection should be accepted");

    // session.updated reports carry no session_start_source, so a different
    // id must not displace the established session (cross-talk guard).
    let mutation = terminal.set_agent_session_ref_for_session_start(
        "herdr:opencode".into(),
        "opencode".into(),
        crate::agent_meta::resume::AgentSessionRef::id("opencode-other"),
        Some(21),
        None,
    );

    assert!(mutation.is_none());
    assert_eq!(
        terminal
            .persisted_agent_session
            .as_ref()
            .map(|session| session.session_ref.value.as_str()),
        Some("opencode-old")
    );
}

#[test]
fn different_owner_session_ref_does_not_replace_existing_session_ref() {
    let mut terminal = test_terminal();
    terminal
        .set_agent_session_ref(
            "herdr:droid".into(),
            "droid".into(),
            crate::agent_meta::resume::AgentSessionRef::id("droid-session"),
            Some(20),
        )
        .expect("initial session should be accepted");

    let mutation = terminal.set_agent_session_ref_for_session_start(
        "herdr:claude".into(),
        "claude".into(),
        crate::agent_meta::resume::AgentSessionRef::id("claude-session"),
        Some(21),
        Some("resume".into()),
    );

    assert!(mutation.is_none());
    assert_eq!(
        terminal.persisted_agent_session.as_ref().map(|session| (
            session.source.as_str(),
            session.agent.as_str(),
            session.session_ref.value.as_str()
        )),
        Some(("herdr:droid", "droid", "droid-session"))
    );
}

#[test]
fn grok_new_session_does_not_replace_a_different_owner() {
    let mut terminal = test_terminal();
    terminal.set_persisted_agent_session(crate::agent_meta::resume::PersistedAgentSession {
        source: "herdr:claude".into(),
        agent: "claude".into(),
        session_ref: crate::agent_meta::resume::AgentSessionRef::id("claude-session").unwrap(),
    });
    terminal.set_detected_state(Some(Agent::Grok), AgentState::Idle);

    let mutation = terminal.set_agent_session_ref_for_session_start(
        "herdr:grok".into(),
        "grok".into(),
        crate::agent_meta::resume::AgentSessionRef::id("grok-session"),
        Some(21),
        Some("new".into()),
    );

    assert!(mutation.is_none());
    assert_eq!(
        terminal.persisted_agent_session.as_ref().map(|session| (
            session.source.as_str(),
            session.agent.as_str(),
            session.session_ref.value.as_str()
        )),
        Some(("herdr:claude", "claude", "claude-session"))
    );
}

#[test]
fn foreground_agent_session_replaces_stale_different_owner_session_ref() {
    for session_start_source in ["resume", "startup"] {
        let mut terminal = test_terminal();
        terminal.set_persisted_agent_session(crate::agent_meta::resume::PersistedAgentSession {
            source: "herdr:codex".into(),
            agent: "codex".into(),
            session_ref: crate::agent_meta::resume::AgentSessionRef::id("codex-session").unwrap(),
        });
        terminal.set_detected_state(Some(Agent::Claude), AgentState::Idle);

        let mutation = terminal
            .set_agent_session_ref_for_session_start(
                "herdr:claude".into(),
                "claude".into(),
                crate::agent_meta::resume::AgentSessionRef::id("claude-session"),
                Some(21),
                Some(session_start_source.into()),
            )
            .unwrap_or_else(|| panic!("{session_start_source} should replace stale codex session"));

        assert!(mutation.session_ref_changed);
        assert_eq!(
            terminal.persisted_agent_session.as_ref().map(|session| (
                session.source.as_str(),
                session.agent.as_str(),
                session.session_ref.value.as_str()
            )),
            Some(("herdr:claude", "claude", "claude-session")),
            "{session_start_source} should store claude session"
        );
    }
}

#[test]
fn foreground_agent_session_requires_lifecycle_source_to_replace_different_owner() {
    for session_start_source in [None, Some("other")] {
        let mut terminal = test_terminal();
        terminal.set_persisted_agent_session(crate::agent_meta::resume::PersistedAgentSession {
            source: "herdr:codex".into(),
            agent: "codex".into(),
            session_ref: crate::agent_meta::resume::AgentSessionRef::id("codex-session").unwrap(),
        });
        terminal.set_detected_state(Some(Agent::Claude), AgentState::Idle);

        let mutation = terminal.set_agent_session_ref_for_session_start(
            "herdr:claude".into(),
            "claude".into(),
            crate::agent_meta::resume::AgentSessionRef::id("claude-session"),
            Some(21),
            session_start_source.map(str::to_string),
        );

        assert!(
            mutation.is_none(),
            "{session_start_source:?} should not replace"
        );
        assert_eq!(
            terminal.persisted_agent_session.as_ref().map(|session| (
                session.source.as_str(),
                session.agent.as_str(),
                session.session_ref.value.as_str()
            )),
            Some(("herdr:codex", "codex", "codex-session"))
        );
    }
}

#[test]
fn different_owner_session_ref_requires_matching_detected_agent() {
    for session_start_source in ["startup", "resume"] {
        for detected_agent in [None, Some(Agent::Codex)] {
            let mut terminal = test_terminal();
            terminal.set_persisted_agent_session(
                crate::agent_meta::resume::PersistedAgentSession {
                    source: "herdr:codex".into(),
                    agent: "codex".into(),
                    session_ref: crate::agent_meta::resume::AgentSessionRef::id("codex-session")
                        .unwrap(),
                },
            );
            terminal.set_detected_state(detected_agent, AgentState::Idle);

            let mutation = terminal.set_agent_session_ref_for_session_start(
                "herdr:claude".into(),
                "claude".into(),
                crate::agent_meta::resume::AgentSessionRef::id("claude-session"),
                Some(21),
                Some(session_start_source.into()),
            );

            assert!(
                mutation.is_none(),
                "{session_start_source} with {detected_agent:?} should not replace"
            );
            assert_eq!(
                terminal.persisted_agent_session.as_ref().map(|session| (
                    session.source.as_str(),
                    session.agent.as_str(),
                    session.session_ref.value.as_str()
                )),
                Some(("herdr:codex", "codex", "codex-session"))
            );
        }
    }
}

#[test]
fn custom_session_report_does_not_replace_different_owner_session_ref() {
    let mut terminal = test_terminal();
    terminal.set_persisted_agent_session(crate::agent_meta::resume::PersistedAgentSession {
        source: "herdr:codex".into(),
        agent: "codex".into(),
        session_ref: crate::agent_meta::resume::AgentSessionRef::id("codex-session").unwrap(),
    });
    terminal.set_detected_state(Some(Agent::Claude), AgentState::Idle);

    let mutation = terminal.set_agent_session_ref_for_session_start(
        "custom:claude".into(),
        "claude".into(),
        crate::agent_meta::resume::AgentSessionRef::id("claude-session"),
        Some(21),
        Some("resume".into()),
    );

    assert!(mutation.is_none());
    assert_eq!(
        terminal.persisted_agent_session.as_ref().map(|session| (
            session.source.as_str(),
            session.agent.as_str(),
            session.session_ref.value.as_str()
        )),
        Some(("herdr:codex", "codex", "codex-session"))
    );
}

#[test]
fn foreground_agent_session_replaces_stale_different_owner_hook_authority() {
    let mut terminal = test_terminal();
    let now = std::time::Instant::now();
    anchor_full_lifecycle_session(
        &mut terminal,
        Agent::OpenCode,
        "herdr:opencode",
        "opencode",
        crate::agent_meta::resume::AgentSessionRef::id("opencode-session").unwrap(),
    );
    terminal
        .set_hook_authority_at(
            "herdr:opencode".into(),
            "opencode".into(),
            AgentState::Working,
            None,
            crate::agent_meta::resume::AgentSessionRef::id("opencode-session"),
            Some(20),
            now + Duration::from_millis(1),
        )
        .expect("initial hook authority should be accepted");
    terminal.set_detected_state_with_screen_signals_at(
        Some(Agent::Codex),
        AgentState::Idle,
        false,
        false,
        false,
        false,
        now,
    );

    let mutation = terminal
        .set_agent_session_ref_for_session_start(
            "herdr:codex".into(),
            "codex".into(),
            crate::agent_meta::resume::AgentSessionRef::id("codex-session"),
            Some(21),
            Some("startup".into()),
        )
        .expect("foreground codex should replace stale hook authority");

    assert!(mutation.session_ref_changed);
    assert!(terminal.hook_authority.is_none());
    assert_eq!(
        terminal.current_session_identity_for_persistence(),
        Some((
            "herdr:codex".into(),
            "codex".into(),
            crate::agent_meta::resume::AgentSessionRefKind::Id,
            "codex-session".into()
        ))
    );
    let late_old_session = terminal.set_hook_authority_with_session_ref(
        "herdr:opencode".into(),
        "opencode".into(),
        AgentState::Working,
        None,
        crate::agent_meta::resume::AgentSessionRef::id("opencode-session"),
        Some(22),
    );
    assert!(late_old_session.is_none());

    terminal.set_detected_state(Some(Agent::OpenCode), AgentState::Idle);
    terminal
        .set_agent_session_ref_for_session_start(
            "herdr:opencode".into(),
            "opencode".into(),
            crate::agent_meta::resume::AgentSessionRef::id("opencode-new-session"),
            None,
            Some("select".into()),
        )
        .expect("fresh local selection");
    let fresh_session = terminal.set_hook_authority_with_session_ref(
        "herdr:opencode".into(),
        "opencode".into(),
        AgentState::Working,
        None,
        crate::agent_meta::resume::AgentSessionRef::id("opencode-new-session"),
        Some(24),
    );
    assert!(fresh_session.is_some());
}

#[test]
fn different_owner_full_lifecycle_hook_does_not_replace_existing_session_ref() {
    let mut terminal = test_terminal();
    terminal
        .set_agent_session_ref(
            "herdr:droid".into(),
            "droid".into(),
            crate::agent_meta::resume::AgentSessionRef::id("droid-session"),
            Some(20),
        )
        .expect("initial session should be accepted");

    let mutation = terminal.set_hook_authority_with_session_ref(
        "herdr:pi".into(),
        "pi".into(),
        AgentState::Working,
        None,
        crate::agent_meta::resume::AgentSessionRef::path("/tmp/pi-session.jsonl"),
        Some(21),
    );

    assert!(mutation.is_none());
    assert!(terminal.hook_authority.is_none());
    assert_eq!(
        terminal.persisted_agent_session.as_ref().map(|session| (
            session.source.as_str(),
            session.agent.as_str(),
            session.session_ref.value.as_str()
        )),
        Some(("herdr:droid", "droid", "droid-session"))
    );
}

#[test]
fn repeated_same_agent_session_ref_is_accepted_without_session_change() {
    let mut terminal = test_terminal();
    terminal
        .set_agent_session_ref(
            "herdr:claude".into(),
            "claude".into(),
            crate::agent_meta::resume::AgentSessionRef::id("claude-session"),
            Some(20),
        )
        .expect("initial session should be accepted");

    let mutation = terminal
        .set_agent_session_ref(
            "herdr:claude".into(),
            "claude".into(),
            crate::agent_meta::resume::AgentSessionRef::id("claude-session"),
            Some(21),
        )
        .expect("same session should be accepted");

    assert!(!mutation.session_ref_changed);
}

#[test]
fn hook_authority_rejects_state_from_a_different_session() {
    let mut terminal = test_terminal();
    terminal.set_detected_state(Some(Agent::OpenCode), AgentState::Idle);
    anchor_full_lifecycle_session(
        &mut terminal,
        Agent::OpenCode,
        "herdr:opencode",
        "opencode",
        crate::agent_meta::resume::AgentSessionRef::id("opencode-session").unwrap(),
    );
    terminal
        .set_hook_authority_with_session_ref(
            "herdr:opencode".into(),
            "opencode".into(),
            AgentState::Working,
            None,
            crate::agent_meta::resume::AgentSessionRef::id("opencode-session"),
            Some(20),
        )
        .expect("initial session should be accepted");

    let mutation = terminal.set_hook_authority_with_session_ref(
        "herdr:opencode".into(),
        "opencode".into(),
        AgentState::Blocked,
        Some("needs approval".into()),
        crate::agent_meta::resume::AgentSessionRef::id("nested-session"),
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
        Some("opencode-session")
    );
}

#[test]
fn detected_agent_clear_does_not_clear_current_session_ref() {
    let mut terminal = test_terminal();
    terminal.set_detected_state(Some(Agent::Claude), AgentState::Working);
    terminal
        .set_agent_session_ref(
            "herdr:claude".into(),
            "claude".into(),
            crate::agent_meta::resume::AgentSessionRef::id("claude-session"),
            Some(20),
        )
        .expect("initial session should be accepted");

    let clear = terminal.set_detected_state_with_mutation(None, AgentState::Unknown);
    assert!(!clear.session_ref_changed);

    let mutation = terminal.set_agent_session_ref(
        "herdr:claude".into(),
        "claude".into(),
        crate::agent_meta::resume::AgentSessionRef::id("new-session"),
        Some(21),
    );

    assert!(mutation.is_none());
    assert_eq!(
        terminal
            .persisted_agent_session
            .as_ref()
            .map(|session| session.session_ref.value.as_str()),
        Some("claude-session")
    );
}

#[test]
fn clearing_hook_authority_clears_session_ref() {
    let mut terminal = test_terminal();
    let session_path = test_session_path("pi.jsonl");
    anchor_full_lifecycle_session(
        &mut terminal,
        Agent::Pi,
        "herdr:pi",
        "pi",
        crate::agent_meta::resume::AgentSessionRef::path(session_path.clone()).unwrap(),
    );
    terminal.set_hook_authority_with_session_ref(
        "herdr:pi".into(),
        "pi".into(),
        AgentState::Working,
        None,
        crate::agent_meta::resume::AgentSessionRef::path(session_path),
        Some(20),
    );

    let mutation = terminal
        .clear_hook_authority_with_mutation(Some("herdr:pi"), Some(21))
        .expect("accepted clear");

    assert!(mutation.session_ref_changed);
    assert!(terminal.hook_authority.is_none());
}

#[test]
fn release_agent_clears_matching_restored_session_ref_before_detection() {
    let mut terminal = test_terminal();
    terminal.set_persisted_agent_session(crate::agent_meta::resume::PersistedAgentSession {
        source: "herdr:hermes".into(),
        agent: "hermes".into(),
        session_ref: crate::agent_meta::resume::AgentSessionRef::id("hermes-session").unwrap(),
    });

    let mutation = terminal
        .release_agent_with_mutation("herdr:hermes", "hermes", Some(21))
        .expect("accepted release");

    assert!(mutation.session_ref_changed);
    assert!(mutation.effective_state_change.is_none());
    assert!(terminal.persisted_agent_session.is_none());
}

#[test]
fn release_agent_preserves_foreign_persisted_session_ref() {
    let mut terminal = test_terminal();
    terminal.set_persisted_agent_session(crate::agent_meta::resume::PersistedAgentSession {
        source: "herdr:claude".into(),
        agent: "claude".into(),
        session_ref: crate::agent_meta::resume::AgentSessionRef::id("claude-session").unwrap(),
    });
    terminal.set_detected_state(Some(Agent::Pi), AgentState::Idle);

    let mutation = terminal
        .release_agent_with_mutation("herdr:pi", "pi", Some(21))
        .expect("visible agent release should be accepted");

    assert!(!mutation.session_ref_changed);
    assert_eq!(
        terminal.persisted_agent_session.as_ref().map(|session| (
            session.source.as_str(),
            session.agent.as_str(),
            session.session_ref.value.as_str()
        )),
        Some(("herdr:claude", "claude", "claude-session"))
    );
}

#[test]
fn process_exit_clears_matching_persisted_session_ref() {
    let mut terminal = test_terminal();
    let session_ref =
        crate::agent_meta::resume::AgentSessionRef::path(test_session_path("pi.jsonl")).unwrap();
    terminal.set_persisted_agent_session(crate::agent_meta::resume::PersistedAgentSession {
        source: "herdr:pi".into(),
        agent: "pi".into(),
        session_ref: session_ref.clone(),
    });
    terminal.set_detected_state(Some(Agent::Pi), AgentState::Working);

    let mutation = terminal.set_detected_state_with_screen_signals_at(
        Some(Agent::Pi),
        AgentState::Idle,
        false,
        false,
        false,
        true,
        std::time::Instant::now(),
    );

    assert!(mutation.session_ref_changed);
    assert!(terminal.persisted_agent_session.is_none());

    let delayed =
        terminal.set_agent_session_ref("herdr:pi".into(), "pi".into(), Some(session_ref), Some(21));
    assert!(delayed.is_none());
    assert!(terminal.persisted_agent_session.is_none());
}

#[test]
fn process_exit_preserves_foreign_persisted_session_ref() {
    let mut terminal = test_terminal();
    terminal.set_persisted_agent_session(crate::agent_meta::resume::PersistedAgentSession {
        source: "herdr:claude".into(),
        agent: "claude".into(),
        session_ref: crate::agent_meta::resume::AgentSessionRef::id("claude-session").unwrap(),
    });
    terminal.set_detected_state(Some(Agent::Pi), AgentState::Working);

    let mutation = terminal.set_detected_state_with_screen_signals_at(
        Some(Agent::Pi),
        AgentState::Idle,
        false,
        false,
        false,
        true,
        std::time::Instant::now(),
    );

    assert!(!mutation.session_ref_changed);
    assert_eq!(
        terminal
            .persisted_agent_session
            .as_ref()
            .map(|session| session.session_ref.value.as_str()),
        Some("claude-session")
    );
}

#[test]
fn detected_conflict_clears_live_hook_but_preserves_session_ref() {
    let mut terminal = test_terminal();
    terminal.set_hook_authority_with_session_ref(
        "herdr:claude".into(),
        "claude".into(),
        AgentState::Working,
        None,
        crate::agent_meta::resume::AgentSessionRef::id("claude-session"),
        Some(20),
    );

    let mutation = terminal.set_detected_state_with_mutation(Some(Agent::Grok), AgentState::Idle);

    assert!(!mutation.session_ref_changed);
    assert!(terminal.hook_authority.is_none());
    assert_eq!(
        terminal.persisted_agent_session.as_ref().map(|session| (
            session.source.as_str(),
            session.agent.as_str(),
            session.session_ref.value.as_str()
        )),
        Some(("herdr:claude", "claude", "claude-session"))
    );
}

#[test]
fn detected_agent_disappearance_does_not_clear_full_lifecycle_hook_session_ref() {
    let mut terminal = test_terminal();
    terminal.set_detected_state(Some(Agent::Kimi), AgentState::Idle);
    anchor_full_lifecycle_session(
        &mut terminal,
        Agent::Kimi,
        "herdr:kimi",
        "kimi",
        crate::agent_meta::resume::AgentSessionRef::id("kimi-session").unwrap(),
    );
    terminal.set_hook_authority_with_session_ref(
        "herdr:kimi".into(),
        "kimi".into(),
        AgentState::Working,
        None,
        crate::agent_meta::resume::AgentSessionRef::id("kimi-session"),
        Some(20),
    );

    let mutation = terminal.set_detected_state_with_mutation(None, AgentState::Unknown);

    assert!(!mutation.session_ref_changed);
    assert!(terminal.hook_authority.is_some());
    assert!(terminal.persisted_agent_session.is_none());
    assert_eq!(terminal.effective_agent_label(), Some("kimi"));
}

#[test]
fn detected_agent_disappearance_preserves_matching_persisted_session_ref() {
    let mut terminal = test_terminal();
    terminal.set_persisted_agent_session(crate::agent_meta::resume::PersistedAgentSession {
        source: "herdr:opencode".into(),
        agent: "opencode".into(),
        session_ref: crate::agent_meta::resume::AgentSessionRef::id("opencode-session").unwrap(),
    });

    let first = terminal.set_detected_state_with_mutation(Some(Agent::OpenCode), AgentState::Idle);
    assert!(!first.session_ref_changed);
    assert!(terminal.persisted_agent_session.is_some());

    let second = terminal.set_detected_state_with_mutation(None, AgentState::Unknown);
    assert!(!second.session_ref_changed);
    assert!(terminal.persisted_agent_session.is_some());
}

#[test]
fn initial_unknown_detection_preserves_restored_session_ref() {
    let mut terminal = test_terminal();
    terminal.set_persisted_agent_session(crate::agent_meta::resume::PersistedAgentSession {
        source: "herdr:hermes".into(),
        agent: "hermes".into(),
        session_ref: crate::agent_meta::resume::AgentSessionRef::id("hermes-session").unwrap(),
    });

    let mutation = terminal.set_detected_state_with_mutation(None, AgentState::Unknown);
    assert!(!mutation.session_ref_changed);
    assert!(terminal.persisted_agent_session.is_some());
}
