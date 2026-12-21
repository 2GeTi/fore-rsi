//! Unix running-session/server discovery, protocol compatibility planning, interactive
//! stop/handoff confirmation, live handoff RPC orchestration, and post-update outcome reporting.

use std::io::{self, BufRead, BufReader, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use interprocess::local_socket::traits::Stream as _;

use super::manifest::ReleaseInfo;
use super::SelfUpdateOptions;

const SERVER_STOP_RESPONSE_TIMEOUT: Duration = Duration::from_secs(5);
const SERVER_HANDOFF_REQUEST_TIMEOUT: Duration = Duration::from_secs(240);
const SERVER_HANDOFF_CONFIRM_TIMEOUT: Duration = Duration::from_secs(30);
const SERVER_SHUTDOWN_POLL_INTERVAL: Duration = Duration::from_millis(100);

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct RunningUpdateTarget {
    #[allow(dead_code)]
    pub(super) name: Option<String>,
    pub(super) label: String,
    pub(super) stop_command: String,
    pub(super) attach_command: Option<String>,
    pub(super) socket_path: PathBuf,
    pub(super) client_socket_path: PathBuf,
    pub(super) must_be_running: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct RunningServerUpdatePlan {
    pub(super) target: RunningUpdateTarget,
    pub(super) server: crate::api::RuntimeStatus,
    pub(super) requires_server_restart: bool,
}

impl RunningServerUpdatePlan {
    pub(super) fn label(&self) -> &str {
        &self.target.label
    }

    pub(super) fn socket_path(&self) -> &Path {
        &self.target.socket_path
    }

    pub(super) fn stop_command(&self) -> String {
        self.target.stop_command.clone()
    }

    pub(super) fn attach_command(&self) -> Option<String> {
        self.target.attach_command.clone()
    }

    pub(super) fn target_noun(&self) -> &'static str {
        if self.target.attach_command.is_some() {
            "session"
        } else {
            "server"
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct RunningServerUpdateDecision {
    pub(super) plan: RunningServerUpdatePlan,
    pub(super) action: RunningServerUpdateAction,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum RunningServerUpdateAction {
    None,
    LiveHandoff,
    StopOldServer,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum RunningServerUpdateOutcome {
    CompatibleServerKept,
    RestartDeferred,
    Stopped,
    LiveHandoffComplete,
    FailedHandoffOldServerKept,
    FailedHandoffOldServerStopped,
    FailedHandoffNoServer,
    FailedHandoffUnknown,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct RunningSessionUpdateOutcome {
    pub(super) session_label: String,
    pub(super) target_noun: &'static str,
    pub(super) stop_command: String,
    pub(super) attach_command: Option<String>,
    pub(super) server_version: Option<String>,
    pub(super) outcome: RunningServerUpdateOutcome,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum FailedHandoffServerState {
    UpdatedServerRunning,
    OldServerRunning(crate::api::RuntimeStatus),
    NoServerResponding,
    Unknown(String),
}

pub(super) struct KeptServer<'a> {
    pub(super) label: &'a str,
    pub(super) version: &'a str,
    pub(super) stop_command: &'a str,
    pub(super) attach_command: Option<&'a str>,
}

impl KeptServer<'_> {
    pub(super) fn reconnect(&self) -> String {
        match self.attach_command {
            Some(attach) => format!("`{attach}`"),
            None => "herdr with the same socket override".to_string(),
        }
    }
}

// ---------------------------------------------------------------------------
// Read-only running server discovery, compatibility queries, and notice lines
// ---------------------------------------------------------------------------

pub(super) fn plan_running_server_updates(
    release: &ReleaseInfo,
) -> Result<Vec<RunningServerUpdatePlan>, String> {
    let targets = running_update_targets()?;
    let mut plans = Vec::new();

    for target in targets {
        let server = match crate::api::read_runtime_status_at(
            &target.socket_path,
            SERVER_STOP_RESPONSE_TIMEOUT,
        )
        .map_err(|err| {
            format!(
                "failed to read status for herdr target {} at {}: {err}. stop it with `{}` and run `herdr update` again",
                target.label,
                target.socket_path.display(),
                target.stop_command
            )
        })? {
            Some(server) => server,
            None if target.must_be_running => {
                return Err(format!(
                        "herdr target {} looked running, but its status API did not respond at {}. stop it with `{}` and run `herdr update` again",
                    target.label,
                    target.socket_path.display(),
                    target.stop_command
                ));
            }
            None if client_protocol_server_is_running_at(&target.client_socket_path) => {
                return Err(format!(
                    "herdr target {} has a client socket, but its status API did not respond at {}. stop it with `{}` and run `herdr update` again",
                    target.label,
                    target.socket_path.display(),
                    target.stop_command
                ));
            }
            None => continue,
        };

        plans.push(RunningServerUpdatePlan {
            requires_server_restart: update_requires_server_restart(&server, release),
            server,
            target,
        });
    }

    if plans.is_empty() && target_client_protocol_server_is_running()? {
        return Err(format!(
            "a herdr server is listening, but its status API is unavailable; try `{}`, or stop the old server process manually, then run `herdr update` again",
            crate::session::local_stop_command()
        ));
    }

    Ok(plans)
}

pub(super) fn running_update_targets() -> Result<Vec<RunningUpdateTarget>, String> {
    if crate::session::explicit_session_requested() {
        return Ok(vec![RunningUpdateTarget {
            name: crate::session::active_name(),
            label: crate::session::active_name()
                .unwrap_or_else(|| crate::session::DEFAULT_SESSION_NAME.to_string()),
            stop_command: crate::session::local_stop_command(),
            attach_command: Some(crate::session::local_attach_command()),
            socket_path: crate::api::socket_path(),
            client_socket_path: crate::server::socket_paths::client_socket_path(),
            must_be_running: false,
        }]);
    }

    if let Some(socket_path) = std::env::var_os(crate::api::SOCKET_PATH_ENV_VAR) {
        let socket_path = PathBuf::from(socket_path);
        return Ok(vec![RunningUpdateTarget {
            name: None,
            label: socket_path.display().to_string(),
            stop_command: format!(
                "{}={} herdr server stop",
                crate::api::SOCKET_PATH_ENV_VAR,
                socket_path.display()
            ),
            attach_command: None,
            client_socket_path: crate::server::socket_paths::client_socket_path_from_overrides(
                Some(&socket_path.to_string_lossy()),
                None,
            ),
            socket_path,
            must_be_running: false,
        }]);
    }

    let sessions = crate::session::list_sessions()
        .map_err(|err| format!("failed to list herdr sessions: {err}"))?;
    Ok(sessions
        .into_iter()
        .map(|session| RunningUpdateTarget {
            name: if session.default {
                None
            } else {
                Some(session.name.clone())
            },
            stop_command: crate::session::stop_command_for(if session.default {
                None
            } else {
                Some(&session.name)
            }),
            attach_command: Some(if session.default {
                "herdr".to_string()
            } else {
                format!("herdr session attach {}", session.name)
            }),
            label: session.name.clone(),
            client_socket_path: crate::session::client_socket_path_for(if session.default {
                None
            } else {
                Some(&session.name)
            }),
            socket_path: PathBuf::from(session.socket_path),
            must_be_running: session.running,
        })
        .collect())
}

pub(super) fn client_protocol_server_is_running_at(socket_path: &Path) -> bool {
    if !socket_path.exists() {
        return false;
    }

    crate::ipc::connect_local_stream(socket_path).is_ok()
}

pub(super) fn update_requires_server_restart(
    server: &crate::api::RuntimeStatus,
    release: &ReleaseInfo,
) -> bool {
    let Some(target_generation) = release.target_endpoint_generation else {
        return true;
    };
    server
        .capabilities
        .as_ref()
        .and_then(|capabilities| capabilities.endpoint_protocol_generation)
        != Some(target_generation)
}

pub(super) fn parse_stop_old_servers_after_update_response(
    input: &str,
    default_yes: bool,
) -> Option<bool> {
    let trimmed = input.trim().to_ascii_lowercase();
    match trimmed.as_str() {
        "" => Some(default_yes),
        "y" | "yes" => Some(true),
        "n" | "no" => Some(false),
        _ => None,
    }
}

pub(super) fn classify_failed_live_handoff_state_at(
    socket_path: &Path,
    release: &ReleaseInfo,
) -> FailedHandoffServerState {
    match crate::api::read_runtime_status_at(socket_path, SERVER_STOP_RESPONSE_TIMEOUT) {
        Ok(Some(status)) if runtime_matches_release(&status, release) => {
            FailedHandoffServerState::UpdatedServerRunning
        }
        Ok(Some(status)) => FailedHandoffServerState::OldServerRunning(status),
        Ok(None) => FailedHandoffServerState::NoServerResponding,
        Err(err) => FailedHandoffServerState::Unknown(err.to_string()),
    }
}

pub(super) fn kept_server_notice_lines(
    kept: &[KeptServer<'_>],
    release_label: &str,
) -> Vec<String> {
    match kept {
        [] => Vec::new(),
        [server] => vec![
            String::new(),
            format!(
                "your running server is still v{}. run {} to reconnect; everything keeps working.",
                server.version,
                server.reconnect()
            ),
            format!("server fixes in v{release_label} apply only after it restarts."),
            format!(
                "when your agents are idle, run `{}`, then {}.",
                server.stop_command,
                server.reconnect()
            ),
            "this closes running panes and their agents.".to_string(),
        ],
        servers => {
            let width = servers
                .iter()
                .map(|server| server.label.chars().count())
                .max()
                .unwrap_or(0);
            let mut lines = vec![
                String::new(),
                "your running servers are still older. reconnect as usual; everything keeps working."
                    .to_string(),
                format!("server fixes in v{release_label} apply only after each one restarts:"),
            ];
            lines.extend(servers.iter().map(|server| {
                format!(
                    "  {:<width$}  v{}  `{}`, then {}",
                    server.label,
                    server.version,
                    server.stop_command,
                    server.reconnect()
                )
            }));
            lines.push(
                "restart one when its agents are idle. this closes its panes and their agents."
                    .to_string(),
            );
            lines
        }
    }
}

// ---------------------------------------------------------------------------
// Confirmation prompts, live handoff execution, and outcome reporting
// ---------------------------------------------------------------------------

pub(super) fn confirm_running_server_update_action(
    plans: Vec<RunningServerUpdatePlan>,
    release: &ReleaseInfo,
    options: SelfUpdateOptions,
) -> Result<Vec<RunningServerUpdateDecision>, String> {
    if plans.is_empty() {
        return Ok(Vec::new());
    }

    print_running_session_update_summary(&plans, release, options);

    if !options.live_handoff {
        return Ok(plans
            .into_iter()
            .map(|plan| RunningServerUpdateDecision {
                plan,
                action: RunningServerUpdateAction::None,
            })
            .collect());
    }

    let handoff_unsupported_requiring_update: Vec<&RunningServerUpdatePlan> = plans
        .iter()
        .filter(|plan| !server_supports_live_handoff(&plan.server) && plan.requires_server_restart)
        .collect();

    let stop_unsupported = if handoff_unsupported_requiring_update.is_empty() {
        false
    } else {
        let owned: Vec<RunningServerUpdatePlan> = handoff_unsupported_requiring_update
            .iter()
            .map(|plan| (*plan).clone())
            .collect();
        prompt_to_stop_old_servers_before_update(&owned, release)?
    };

    let mut decisions = Vec::new();
    for plan in plans {
        let action = if server_supports_live_handoff(&plan.server) {
            RunningServerUpdateAction::LiveHandoff
        } else if !server_supports_live_handoff(&plan.server)
            && plan.requires_server_restart
            && stop_unsupported
        {
            RunningServerUpdateAction::StopOldServer
        } else {
            RunningServerUpdateAction::None
        };
        decisions.push(RunningServerUpdateDecision { plan, action });
    }

    Ok(decisions)
}

pub(super) fn prompt_to_complete_plain_update(
    decisions: &[RunningServerUpdateDecision],
    release: &ReleaseInfo,
) -> Result<bool, String> {
    let plans: Vec<&RunningServerUpdatePlan> = decisions
        .iter()
        .filter(|decision| decision.plan.requires_server_restart)
        .map(|decision| &decision.plan)
        .collect();
    if plans.is_empty() {
        return Ok(true);
    }

    if !io::stdin().is_terminal() {
        return Ok(false);
    }

    let (singular, plural) = target_group_nouns(&plans);
    let noun = if plans.len() == 1 { singular } else { plural };
    eprintln!(
        "To complete the update, Herdr must stop {} running {}.",
        plans.len(),
        noun
    );
    eprintln!("This stops active pane processes, including shells, dev servers, and tests.");
    for plan in plans {
        eprintln!(
            "  {} {}: server v{}",
            plan.target_noun(),
            plan.label(),
            version_label(plan.server.version.as_deref())
        );
    }

    loop {
        eprint!(
            "Stop running {} and install {} now? [y/N] ",
            noun,
            release.label()
        );
        io::stderr()
            .flush()
            .map_err(|e| format!("failed to flush prompt: {e}"))?;

        let mut input = String::new();
        let read = io::stdin()
            .read_line(&mut input)
            .map_err(|e| format!("failed to read prompt response: {e}"))?;
        if read == 0 {
            return Ok(false);
        }

        if let Some(answer) = parse_stop_old_servers_after_update_response(&input, false) {
            return Ok(answer);
        }
        eprintln!("please answer y or n");
    }
}

pub(super) fn mark_plain_update_stop_decisions(
    decisions: Vec<RunningServerUpdateDecision>,
) -> Vec<RunningServerUpdateDecision> {
    decisions
        .into_iter()
        .map(|mut decision| {
            if decision.plan.requires_server_restart {
                decision.action = RunningServerUpdateAction::StopOldServer;
            }
            decision
        })
        .collect()
}

pub(super) fn apply_running_session_update_decisions(
    release: &ReleaseInfo,
    updated_exe: &Path,
    decisions: Vec<RunningServerUpdateDecision>,
) -> Result<Vec<RunningSessionUpdateOutcome>, String> {
    let mut outcomes = Vec::new();

    for decision in decisions {
        let outcome = match decision.action {
            RunningServerUpdateAction::None if decision.plan.requires_server_restart => {
                RunningServerUpdateOutcome::RestartDeferred
            }
            RunningServerUpdateAction::None => RunningServerUpdateOutcome::CompatibleServerKept,
            RunningServerUpdateAction::StopOldServer => {
                stop_running_server_for_update(&decision.plan)?;
                RunningServerUpdateOutcome::Stopped
            }
            RunningServerUpdateAction::LiveHandoff => {
                match live_handoff_running_server_for_update(&decision.plan, release, updated_exe) {
                    Ok(()) => RunningServerUpdateOutcome::LiveHandoffComplete,
                    Err(err) => {
                        recover_failed_live_handoff_for_update(&decision.plan, release, &err)?
                    }
                }
            }
        };

        let stop_command = decision.plan.stop_command();
        outcomes.push(RunningSessionUpdateOutcome {
            session_label: decision.plan.label().to_string(),
            target_noun: decision.plan.target_noun(),
            stop_command,
            attach_command: decision.plan.attach_command(),
            server_version: decision.plan.server.version.clone(),
            outcome,
        });
    }

    Ok(outcomes)
}

pub(super) fn print_running_session_update_outcomes(
    outcomes: &[RunningSessionUpdateOutcome],
    release: &ReleaseInfo,
) {
    if outcomes.is_empty() {
        eprintln!("run herdr again.");
        return;
    }

    let kept: Vec<KeptServer<'_>> = outcomes
        .iter()
        .filter(|outcome| outcome.outcome == RunningServerUpdateOutcome::CompatibleServerKept)
        .map(|outcome| KeptServer {
            label: &outcome.session_label,
            version: version_label(outcome.server_version.as_deref()),
            stop_command: &outcome.stop_command,
            attach_command: outcome.attach_command.as_deref(),
        })
        .collect();
    for line in kept_server_notice_lines(&kept, release.label()) {
        eprintln!("{line}");
    }

    for outcome in outcomes {
        match outcome.outcome {
            RunningServerUpdateOutcome::CompatibleServerKept => {}
            RunningServerUpdateOutcome::LiveHandoffComplete => {
                if let Some(command) = &outcome.attach_command {
                    eprintln!(
                        "session {} was replaced; reconnect clients with `{command}`.",
                        outcome.session_label
                    );
                } else {
                    eprintln!(
                        "server {} was replaced; reconnect using the same socket override.",
                        outcome.session_label
                    );
                }
            }
            RunningServerUpdateOutcome::RestartDeferred => {
                eprintln!(
                    "{} {} kept running.",
                    outcome.target_noun, outcome.session_label
                );
                eprintln!("Stopping exits active pane processes.");
                match &outcome.attach_command {
                    Some(command) => eprintln!(
                        "Run `{}`, then run `{command}` when ready to use {}.",
                        outcome.stop_command,
                        release.label()
                    ),
                    None => eprintln!(
                        "Run `{}`, then restart Herdr with the same socket override when ready to use {}.",
                        outcome.stop_command,
                        release.label()
                    ),
                }
            }
            RunningServerUpdateOutcome::Stopped
            | RunningServerUpdateOutcome::FailedHandoffOldServerStopped
            | RunningServerUpdateOutcome::FailedHandoffNoServer => {
                if let Some(command) = &outcome.attach_command {
                    eprintln!(
                        "session {} is stopped; run `{command}` again.",
                        outcome.session_label
                    );
                } else {
                    eprintln!(
                        "server {} is stopped; restart it with the same socket override.",
                        outcome.session_label
                    );
                }
            }
            RunningServerUpdateOutcome::FailedHandoffOldServerKept => {
                eprintln!(
                    "{} {} is still running server v{}.",
                    outcome.target_noun,
                    outcome.session_label,
                    version_label(outcome.server_version.as_deref())
                );
                eprintln!(
                    "{}",
                    crate::session::restart_after_update_guidance(
                        &outcome.stop_command,
                        outcome.attach_command.as_deref()
                    )
                );
            }
            RunningServerUpdateOutcome::FailedHandoffUnknown => {
                if let Some(command) = &outcome.attach_command {
                    eprintln!(
                        "session {} state is unclear; run `{command}`, or stop the old server with `{}` if reconnect fails.",
                        outcome.session_label, outcome.stop_command
                    );
                } else {
                    eprintln!(
                        "server {} state is unclear; reconnect with the same socket override, or stop it with `{}` if reconnect fails.",
                        outcome.session_label, outcome.stop_command
                    );
                }
            }
        }
    }
}

pub(super) fn stop_server_via_api_at(socket_path: &Path, timeout: Duration) -> Result<(), String> {
    use crate::api::schema::{EmptyParams, Method};

    send_server_update_method_at(
        socket_path,
        timeout,
        "update:server:stop",
        Method::ServerStop(EmptyParams::default()),
        "server stop",
    )
}

#[cfg(all(test, unix))]
pub(super) fn live_handoff_server_via_api_at(
    socket_path: &Path,
    timeout: Duration,
) -> Result<(), String> {
    use crate::api::schema::{Method, ServerLiveHandoffParams};

    let params = ServerLiveHandoffParams::default();

    send_server_update_method_at(
        socket_path,
        timeout,
        "update:server:live-handoff",
        Method::ServerLiveHandoff(params),
        "server live handoff",
    )
}

pub(super) fn live_handoff_server_via_api_for_release_at(
    socket_path: &Path,
    timeout: Duration,
    updated_exe: &Path,
    release: &ReleaseInfo,
) -> Result<(), String> {
    use crate::api::schema::{Method, ServerLiveHandoffParams};

    let params = ServerLiveHandoffParams {
        import_exe: Some(updated_exe.display().to_string()),
        expected_protocol: release.target_protocol,
        expected_version: Some(release.label().to_string()),
    };

    send_server_update_method_at(
        socket_path,
        timeout,
        "update:server:live-handoff",
        Method::ServerLiveHandoff(params),
        "server live handoff",
    )
}

pub(super) fn wait_for_server_shutdown_at(
    socket_path: &Path,
    timeout: Duration,
) -> Result<(), String> {
    let deadline = Instant::now() + timeout;
    loop {
        if server_shutdown_confirmed_at(socket_path)? {
            return Ok(());
        }
        if Instant::now() >= deadline {
            return Err(format!(
                "shutdown was requested, but the old server is still responding on {} after {} seconds",
                socket_path.display(),
                timeout.as_secs()
            ));
        }
        std::thread::sleep(SERVER_SHUTDOWN_POLL_INTERVAL);
    }
}

fn client_protocol_server_is_running() -> bool {
    client_protocol_server_is_running_at(&crate::server::socket_paths::client_socket_path())
}

fn version_label(version: Option<&str>) -> &str {
    version.unwrap_or("unknown")
}

fn server_supports_live_handoff(server: &crate::api::RuntimeStatus) -> bool {
    server
        .capabilities
        .as_ref()
        .is_some_and(|capabilities| capabilities.live_handoff)
}

fn target_client_protocol_server_is_running() -> Result<bool, String> {
    if crate::session::explicit_session_requested()
        || std::env::var_os(crate::api::SOCKET_PATH_ENV_VAR).is_some()
    {
        return Ok(client_protocol_server_is_running());
    }

    let sessions = crate::session::list_sessions()
        .map_err(|err| format!("failed to list herdr sessions: {err}"))?;
    Ok(sessions.into_iter().any(|session| {
        let client_socket = crate::session::client_socket_path_for(if session.default {
            None
        } else {
            Some(&session.name)
        });
        client_protocol_server_is_running_at(&client_socket)
    }))
}

fn prompt_to_stop_old_servers_before_update(
    plans: &[RunningServerUpdatePlan],
    release: &ReleaseInfo,
) -> Result<bool, String> {
    if !io::stdin().is_terminal() {
        return Err(
            "one or more Herdr sessions must stop for this update. Stop running Herdr sessions when ready, then run `herdr update` again from an interactive terminal."
                .to_string(),
        );
    }

    eprintln!(
        "Running sessions that must stop to use {}:",
        release.label()
    );
    for plan in plans {
        eprintln!(
            "  {}: server v{}",
            plan.label(),
            version_label(plan.server.version.as_deref())
        );
    }
    eprintln!();
    eprintln!("If you choose no, these sessions keep using the old server until you stop them.");
    eprintln!("Stop the old server after installing? Stopping exits pane processes.");

    loop {
        eprint!("stop after installing? [y/N] ");
        io::stderr()
            .flush()
            .map_err(|e| format!("failed to flush prompt: {e}"))?;

        let mut input = String::new();
        let read = io::stdin()
            .read_line(&mut input)
            .map_err(|e| format!("failed to read prompt response: {e}"))?;
        if read == 0 {
            return Ok(false);
        }

        match input.trim().to_ascii_lowercase().as_str() {
            "y" | "yes" => return Ok(true),
            "" | "n" | "no" => return Ok(false),
            _ => eprintln!("please answer y or n"),
        }
    }
}

fn target_group_nouns(plans: &[&RunningServerUpdatePlan]) -> (&'static str, &'static str) {
    let all_sessions = plans.iter().all(|plan| plan.target_noun() == "session");
    let all_servers = plans.iter().all(|plan| plan.target_noun() == "server");
    if all_sessions {
        ("session", "sessions")
    } else if all_servers {
        ("server", "servers")
    } else {
        ("target", "targets")
    }
}

fn print_running_session_update_summary(
    plans: &[RunningServerUpdatePlan],
    release: &ReleaseInfo,
    options: SelfUpdateOptions,
) {
    eprintln!("running herdr targets:");
    for plan in plans {
        if options.live_handoff {
            let capability = if server_supports_live_handoff(&plan.server) {
                "handoff supported"
            } else {
                "too old for handoff"
            };
            eprintln!(
                "  {}: server v{} ({})",
                plan.label(),
                version_label(plan.server.version.as_deref()),
                capability
            );
        } else {
            eprintln!(
                "  {}: server v{}",
                plan.label(),
                version_label(plan.server.version.as_deref())
            );
        }
    }
    eprintln!("  update: {}", release.label());
    eprintln!();
}

fn live_handoff_running_server_for_update(
    plan: &RunningServerUpdatePlan,
    release: &ReleaseInfo,
    updated_exe: &Path,
) -> Result<(), String> {
    eprintln!(
        "asking {} {} to hand off live panes to the updated server...",
        plan.target_noun(),
        plan.label()
    );
    live_handoff_server_via_api_for_update_at(plan.socket_path(), updated_exe, release)?;
    wait_for_server_handoff_at(plan.socket_path(), SERVER_HANDOFF_CONFIRM_TIMEOUT, release)?;
    eprintln!(
        "live handoff complete for {} {}; pane processes should still be running.",
        plan.target_noun(),
        plan.label()
    );
    Ok(())
}

fn runtime_matches_release(status: &crate::api::RuntimeStatus, release: &ReleaseInfo) -> bool {
    let protocol_matches = release
        .target_protocol
        .is_none_or(|protocol| status.protocol == Some(protocol));
    let version_matches = status.version.as_deref() == Some(release.label());
    protocol_matches && version_matches
}

fn prompt_to_stop_old_server_after_failed_handoff(
    plan: &RunningServerUpdatePlan,
    release: &ReleaseInfo,
    status: &crate::api::RuntimeStatus,
) -> Result<bool, String> {
    eprintln!(
        "live handoff failed, but {} {} is still running with your panes.",
        plan.target_noun(),
        plan.label()
    );
    eprintln!("  server: v{}", version_label(status.version.as_deref()));
    eprintln!("  installed: {}", release.label());
    eprintln!(
        "you can keep using the old server, or stop it now so the next `herdr` start uses {}.",
        release.label()
    );
    eprintln!("stopping the old server will exit its pane processes.");

    if !io::stdin().is_terminal() {
        eprintln!(
            "not stopping the old server from a non-interactive update; run `{}` when you are ready.",
            plan.stop_command()
        );
        return Ok(false);
    }

    loop {
        eprint!("stop the old server now? [y/N] ");
        io::stderr()
            .flush()
            .map_err(|e| format!("failed to flush prompt: {e}"))?;

        let mut input = String::new();
        let read = io::stdin()
            .read_line(&mut input)
            .map_err(|e| format!("failed to read prompt response: {e}"))?;
        if read == 0 {
            return Ok(false);
        }

        match input.trim().to_ascii_lowercase().as_str() {
            "y" | "yes" => return Ok(true),
            "" | "n" | "no" => return Ok(false),
            _ => eprintln!("please answer y or n"),
        }
    }
}

fn recover_failed_live_handoff_for_update(
    plan: &RunningServerUpdatePlan,
    release: &ReleaseInfo,
    error: &str,
) -> Result<RunningServerUpdateOutcome, String> {
    eprintln!(
        "live handoff failed for {} {}: {error}",
        plan.target_noun(),
        plan.label()
    );

    match classify_failed_live_handoff_state_at(plan.socket_path(), release) {
        FailedHandoffServerState::UpdatedServerRunning => {
            eprintln!(
                "the updated server is running for {} {}.",
                plan.target_noun(),
                plan.label()
            );
            Ok(RunningServerUpdateOutcome::LiveHandoffComplete)
        }
        FailedHandoffServerState::OldServerRunning(status) => {
            if prompt_to_stop_old_server_after_failed_handoff(plan, release, &status)? {
                stop_running_server_for_update(plan)?;
                Ok(RunningServerUpdateOutcome::FailedHandoffOldServerStopped)
            } else {
                Ok(RunningServerUpdateOutcome::FailedHandoffOldServerKept)
            }
        }
        FailedHandoffServerState::NoServerResponding => {
            if let Some(command) = plan.attach_command() {
                eprintln!(
                    "no herdr server is responding for session {}. the binary was updated; run `{command}` to start {}.",
                    plan.label(),
                    release.label()
                );
            } else {
                eprintln!(
                    "no herdr server is responding at {}. the binary was updated; restart with the same socket override to use {}.",
                    plan.socket_path().display(),
                    release.label()
                );
            }
            Ok(RunningServerUpdateOutcome::FailedHandoffNoServer)
        }
        FailedHandoffServerState::Unknown(status_error) => {
            eprintln!(
                "herdr could not determine server state for {} {} after the failed handoff: {status_error}",
                plan.target_noun(),
                plan.label()
            );
            eprintln!("{}", reconnect_or_stop_guidance(plan));
            Ok(RunningServerUpdateOutcome::FailedHandoffUnknown)
        }
    }
}

fn reconnect_or_stop_guidance(plan: &RunningServerUpdatePlan) -> String {
    if let Some(command) = plan.attach_command() {
        format!(
            "if `{command}` does not reconnect cleanly, stop the old server with `{}` and run `{command}` again.",
            plan.stop_command()
        )
    } else {
        format!(
            "if reconnecting with the same socket override does not work, stop the old server with `{}`.",
            plan.stop_command()
        )
    }
}

fn send_server_update_method_at(
    socket_path: &Path,
    timeout: Duration,
    request_id: &str,
    method: crate::api::schema::Method,
    error_prefix: &str,
) -> Result<(), String> {
    use crate::api::schema::Request;

    let request = Request {
        id: request_id.into(),
        method,
    };

    let mut stream = crate::ipc::connect_local_stream(socket_path)
        .map_err(|e| format!("failed to connect to running server: {e}"))?;
    stream
        .set_send_timeout(Some(timeout))
        .map_err(|e| format!("failed to set {error_prefix} write timeout: {e}"))?;
    stream
        .set_recv_timeout(Some(timeout))
        .map_err(|e| format!("failed to set {error_prefix} read timeout: {e}"))?;
    stream
        .write_all(
            serde_json::to_string(&request)
                .map_err(|e| e.to_string())?
                .as_bytes(),
        )
        .map_err(|e| format!("failed to send {error_prefix} request: {e}"))?;
    stream
        .write_all(b"\n")
        .map_err(|e| format!("failed to finish {error_prefix} request: {e}"))?;
    stream
        .flush()
        .map_err(|e| format!("failed to flush {error_prefix} request: {e}"))?;

    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    let read = reader
        .read_line(&mut line)
        .map_err(|e| format!("failed to read {error_prefix} response: {e}"))?;
    if read == 0 || line.trim().is_empty() {
        return Err(format!("empty {error_prefix} response"));
    }
    let response: serde_json::Value =
        serde_json::from_str(&line).map_err(|e| format!("invalid server response: {e}"))?;
    if let Some(error) = response.get("error") {
        return Err(format!("{error_prefix} failed: {error}"));
    }

    Ok(())
}

fn live_handoff_server_via_api_for_update_at(
    socket_path: &Path,
    updated_exe: &Path,
    release: &ReleaseInfo,
) -> Result<(), String> {
    live_handoff_server_via_api_for_release_at(
        socket_path,
        SERVER_HANDOFF_REQUEST_TIMEOUT,
        updated_exe,
        release,
    )
}

fn server_shutdown_confirmed_at(socket_path: &Path) -> Result<bool, String> {
    if !socket_path.exists() {
        return Ok(true);
    }

    match crate::ipc::connect_local_stream(socket_path) {
        Ok(_) => Ok(false),
        Err(err)
            if matches!(
                err.kind(),
                io::ErrorKind::ConnectionRefused
                    | io::ErrorKind::NotFound
                    | io::ErrorKind::TimedOut
            ) =>
        {
            Ok(true)
        }
        Err(err) => Err(format!(
            "failed to confirm whether the old server stopped on {}: {err}",
            socket_path.display()
        )),
    }
}

fn stop_running_server_for_update(plan: &RunningServerUpdatePlan) -> Result<(), String> {
    eprintln!("stopping herdr {} {}...", plan.target_noun(), plan.label());
    stop_server_via_api_at(plan.socket_path(), SERVER_STOP_RESPONSE_TIMEOUT)?;
    wait_for_server_shutdown_at(plan.socket_path(), SERVER_HANDOFF_CONFIRM_TIMEOUT)?;
    Ok(())
}

fn wait_for_server_handoff_at(
    socket_path: &Path,
    timeout: Duration,
    release: &ReleaseInfo,
) -> Result<(), String> {
    wait_for_running_server_protocol_at(
        socket_path,
        timeout,
        release.target_protocol,
        Some(release.label()),
    )
}

fn wait_for_running_server_protocol_at(
    socket_path: &Path,
    timeout: Duration,
    expected_protocol: Option<u32>,
    expected_version: Option<&str>,
) -> Result<(), String> {
    let deadline = Instant::now() + timeout;
    loop {
        if let Some(status) =
            crate::api::read_runtime_status_at(socket_path, SERVER_STOP_RESPONSE_TIMEOUT)
                .map_err(|e| format!("failed to read server status after handoff: {e}"))?
        {
            let protocol_matches =
                expected_protocol.is_none_or(|protocol| status.protocol == Some(protocol));
            let version_matches =
                expected_version.is_none_or(|version| status.version.as_deref() == Some(version));
            if protocol_matches && version_matches {
                return Ok(());
            }
        }
        if Instant::now() >= deadline {
            return Err(format!(
                "live handoff was requested, but no compatible server responded on {} after {} seconds",
                socket_path.display(),
                timeout.as_secs()
            ));
        }
        std::thread::sleep(SERVER_SHUTDOWN_POLL_INTERVAL);
    }
}
