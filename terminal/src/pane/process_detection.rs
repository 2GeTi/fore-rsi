use std::sync::{
    atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering},
    Arc, Mutex,
};
use std::time::{Duration, Instant};

use tokio::sync::{mpsc, Notify};
use tracing::{info, warn};

use crate::detect::{Agent, AgentState};
use crate::events::AppEvent;
use crate::layout::PaneId;
use crate::ui::render_signal::RenderSignal;

use super::agent_detection::{
    codex_prompt_ready, decide_detection_screen_read, decide_screen_detection_publish,
    detection_update_for_publish_with_osc, DetectionPublishDecision, DetectionScreenReadDecision,
    DetectionScreenReadInput, DetectionTextCache, PendingIdleConfirmation,
    ScreenDetectionPublishInput, AGENT_PENDING_IDLE_RECHECK, AGENT_STARTUP_GRACE_WINDOW,
};
use super::background_agent::{AgentJobStatus, AgentJobTracker};
use super::terminal::GhosttyPaneTerminal;

pub(super) const RELEASE_REACQUIRE_SUPPRESSION: Duration = Duration::from_secs(1);
pub(super) const AGENT_MISS_CONFIRMATION_ATTEMPTS: u8 = 6;
const SELF_REPORTED_AGENT_SHELL_RECHECK: Duration = Duration::from_secs(1);
pub(super) const PROCESS_RECHECK_IDENTIFIED: Duration = Duration::from_secs(5);
pub(super) const PROCESS_RECHECK_MISSING_FOREGROUND_GROUP: Duration = Duration::from_secs(30);
pub(super) const PROCESS_ACQUISITION_WINDOW: Duration = Duration::from_secs(8);
pub(super) const PROCESS_ACQUISITION_FAST_WINDOW: Duration = Duration::from_millis(1500);
pub(super) const PROCESS_ACQUISITION_FAST_RECHECK: Duration = Duration::from_millis(500);
pub(super) const PROCESS_ACQUISITION_SLOW_RECHECK: Duration = Duration::from_secs(2);
pub(super) const PROCESS_ACQUISITION_IDLE_RESET: Duration = Duration::from_secs(2);

#[derive(Debug, Clone, Copy)]
pub(super) struct PendingAgentRelease {
    pub(super) agent: Agent,
    pub(super) until: Instant,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum AgentDetection {
    Enabled,
    Disabled,
}

pub(super) struct LiveDetectionTaskParams {
    pub(super) pane_id: PaneId,
    pub(super) initial_detected_agent: Option<Agent>,
    pub(super) child_pid: Arc<AtomicU32>,
    pub(super) terminal: Arc<GhosttyPaneTerminal>,
    pub(super) content_seq: Arc<AtomicU64>,
    pub(super) detection_content_seq: Arc<AtomicU64>,
    pub(super) full_lifecycle_authority_active: Arc<AtomicBool>,
    pub(super) self_reported_agent_active: Arc<AtomicBool>,
    pub(super) state_events: mpsc::Sender<AppEvent>,
    pub(super) render_notify: Arc<Notify>,
    pub(super) render_dirty: Arc<RenderSignal>,
}

pub(super) fn active_pending_release(
    pending_release: &Mutex<Option<PendingAgentRelease>>,
    now: Instant,
) -> Option<Agent> {
    let mut pending_release = pending_release.lock().ok()?;
    match *pending_release {
        Some(pending) if now < pending.until => Some(pending.agent),
        Some(_) => {
            *pending_release = None;
            None
        }
        None => None,
    }
}

pub(super) async fn publish_state_changed_event(
    state_events: mpsc::Sender<AppEvent>,
    pane_id: PaneId,
    agent: Option<Agent>,
    state: AgentState,
    visible_blocker: bool,
    visible_working: bool,
    process_exited: bool,
    observed_at: Instant,
) {
    // This runs on the async detector task, not the PTY reader thread.
    // Waiting for queue space here preserves correctness-critical state transitions
    // without blocking pane I/O.
    if let Err(e) = state_events
        .send(AppEvent::StateChanged {
            pane_id,
            agent,
            state,
            visible_blocker,
            visible_working,
            process_exited,
            observed_at,
        })
        .await
    {
        warn!(
            pane = pane_id.raw(),
            err = %e,
            "failed to deliver StateChanged event"
        );
    }
}

async fn publish_agent_process_detected_event(
    state_events: mpsc::Sender<AppEvent>,
    pane_id: PaneId,
    agent: Agent,
    observed_at: Instant,
) {
    if let Err(e) = state_events
        .send(AppEvent::AgentProcessDetected {
            pane_id,
            agent,
            observed_at,
        })
        .await
    {
        warn!(
            pane = pane_id.raw(),
            err = %e,
            "failed to deliver AgentProcessDetected event"
        );
    }
}

pub(super) async fn publish_codex_prompt_observation(
    state_events: &mpsc::Sender<AppEvent>,
    pane_id: PaneId,
    agent: Option<Agent>,
    content: &str,
    detection: Option<&crate::detect::AgentDetection>,
    process_exited: bool,
    last_ready: &mut bool,
) {
    let ready = agent == Some(Agent::Codex)
        && !process_exited
        && detection.is_some_and(|detection| detection.state == AgentState::Unknown)
        && codex_prompt_ready(content);
    if ready == *last_ready {
        return;
    }
    *last_ready = ready;
    if let Err(err) = state_events
        .send(AppEvent::CodexPromptObserved { pane_id, ready })
        .await
    {
        warn!(pane = pane_id.raw(), %err, "failed to deliver Codex prompt observation");
    }
}

#[derive(Debug, Clone, Copy)]
struct AgentDetectionPublishUpdate {
    state: AgentState,
    visible_idle: bool,
    visible_blocker: bool,
    visible_working: bool,
    process_exited: bool,
}

#[allow(clippy::too_many_arguments)]
async fn apply_agent_detection_publish_update(
    state_events: mpsc::Sender<AppEvent>,
    pane_id: PaneId,
    agent: Option<Agent>,
    update: AgentDetectionPublishUpdate,
    observed_at: Instant,
    state: &mut AgentState,
    last_visible_idle: &mut bool,
    last_visible_blocker: &mut bool,
    last_visible_working: &mut bool,
    last_visible_signal_refresh: &mut Option<Instant>,
    foreground_shell_exit_reported: &mut bool,
) {
    *state = update.state;
    *last_visible_idle = update.visible_idle;
    *last_visible_blocker = update.visible_blocker;
    *last_visible_working = update.visible_working;
    *last_visible_signal_refresh = if update.visible_blocker || update.visible_working {
        Some(observed_at)
    } else {
        None
    };
    if update.process_exited {
        *foreground_shell_exit_reported = true;
    }
    publish_state_changed_event(
        state_events,
        pane_id,
        agent,
        update.state,
        update.visible_blocker,
        update.visible_working,
        update.process_exited,
        observed_at,
    )
    .await;
}

/// Herdr cannot identify a self-reported agent's process, so the pane's shell
/// returning to an idle prompt is the only sign that the agent exited.
async fn report_self_reported_agent_shell_return(
    active: &AtomicBool,
    pid: u32,
    now: Instant,
    last_check: &mut Option<Instant>,
    state_events: &mpsc::Sender<AppEvent>,
    pane_id: PaneId,
) {
    if pid == 0 || !active.load(Ordering::Acquire) {
        *last_check = None;
        return;
    }
    if last_check.is_some_and(|last| now.duration_since(last) < SELF_REPORTED_AGENT_SHELL_RECHECK) {
        return;
    }
    *last_check = Some(now);
    if crate::detect::pane_shell_is_idle(pid) {
        let _ = state_events
            .send(AppEvent::ReportedAgentShellReturned {
                pane_id,
                observed_at: now,
            })
            .await;
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) struct AgentDetectionPresence {
    current_agent: Option<Agent>,
    consecutive_misses: u8,
}

impl AgentDetectionPresence {
    pub(super) fn from_agent(current_agent: Option<Agent>) -> Self {
        Self {
            current_agent,
            consecutive_misses: 0,
        }
    }

    pub(super) fn current_agent(&self) -> Option<Agent> {
        self.current_agent
    }

    pub(super) fn clear_current_agent(&mut self) -> bool {
        if self.current_agent.is_none() {
            self.consecutive_misses = 0;
            return false;
        }
        self.current_agent = None;
        self.consecutive_misses = 0;
        true
    }

    pub(super) fn observe_process_probe(&mut self, identified_agent: Option<Agent>) -> bool {
        match identified_agent {
            Some(agent) => {
                self.consecutive_misses = 0;
                if Some(agent) == self.current_agent {
                    return false;
                }
                self.current_agent = Some(agent);
                true
            }
            None => {
                if self.current_agent.is_none() {
                    self.consecutive_misses = 0;
                    return false;
                }
                self.consecutive_misses = self.consecutive_misses.saturating_add(1);
                if self.consecutive_misses < AGENT_MISS_CONFIRMATION_ATTEMPTS {
                    return false;
                }
                self.current_agent = None;
                self.consecutive_misses = 0;
                true
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ForegroundShellAgentAction {
    ObserveProbe,
    HoldBackgroundAgent,
    ReportProcessExit,
    ReportReplacementProcess,
    ClearAgent,
}

pub(super) fn foreground_shell_agent_action(
    previous_agent: Option<Agent>,
    new_agent: Option<Agent>,
    foreground_is_pane_shell: bool,
    process_exit_reported: bool,
    agent_job: AgentJobStatus,
) -> ForegroundShellAgentAction {
    let Some(previous_agent) = previous_agent else {
        return ForegroundShellAgentAction::ObserveProbe;
    };
    if process_exit_reported {
        return if new_agent == Some(previous_agent) {
            ForegroundShellAgentAction::ReportReplacementProcess
        } else if new_agent.is_none() {
            ForegroundShellAgentAction::ClearAgent
        } else {
            ForegroundShellAgentAction::ObserveProbe
        };
    }
    if agent_job == AgentJobStatus::ReplacedInFront {
        // The held agent's identity must not pass to the new process.
        return ForegroundShellAgentAction::ReportProcessExit;
    }
    if new_agent.is_some() {
        return ForegroundShellAgentAction::ObserveProbe;
    }
    match agent_job {
        AgentJobStatus::Background => return ForegroundShellAgentAction::HoldBackgroundAgent,
        AgentJobStatus::ExitedInBackground => return ForegroundShellAgentAction::ReportProcessExit,
        AgentJobStatus::Unknown | AgentJobStatus::ReplacedInFront => {}
    }

    if foreground_is_pane_shell {
        // Do not clear identity immediately. First publish an idle process-exit
        // transition for the previous agent so notifications and wait-agent callers
        // observe completion before the pane becomes unknown.
        return ForegroundShellAgentAction::ReportProcessExit;
    }

    ForegroundShellAgentAction::ObserveProbe
}

/// Drops retained OSC evidence when changing away from an identified agent.
/// First acquisition keeps bytes that the newly identified process may have
/// emitted before the process probe recognized it.
pub(super) fn clear_osc_evidence_for_agent_transition(
    terminal: &GhosttyPaneTerminal,
    previous_agent: Option<Agent>,
) {
    if previous_agent.is_some() {
        terminal.clear_agent_osc_state();
    }
}

pub(super) fn apply_foreground_shell_agent_action(
    agent_presence: &mut AgentDetectionPresence,
    action: ForegroundShellAgentAction,
    previous_agent: Option<Agent>,
    new_agent: Option<Agent>,
    pending_foreground_shell_clear: &mut bool,
    foreground_shell_exit_reported: &mut bool,
) -> bool {
    match action {
        ForegroundShellAgentAction::ReportReplacementProcess => {
            *pending_foreground_shell_clear = false;
            *foreground_shell_exit_reported = false;
            agent_presence.observe_process_probe(previous_agent);
            true
        }
        ForegroundShellAgentAction::HoldBackgroundAgent => {
            *pending_foreground_shell_clear = false;
            *foreground_shell_exit_reported = false;
            agent_presence.observe_process_probe(previous_agent)
        }
        ForegroundShellAgentAction::ReportProcessExit => {
            *pending_foreground_shell_clear = true;
            false
        }
        ForegroundShellAgentAction::ClearAgent => {
            *pending_foreground_shell_clear = false;
            *foreground_shell_exit_reported = false;
            agent_presence.clear_current_agent()
        }
        ForegroundShellAgentAction::ObserveProbe => {
            *pending_foreground_shell_clear = false;
            *foreground_shell_exit_reported = false;
            agent_presence.observe_process_probe(new_agent)
        }
    }
}

/// Process facts used to tell a backgrounded agent from an exited one.
pub(super) trait AgentProcessLiveness {
    fn start_token(&self, pid: u32) -> Option<u64>;
    fn live_process_group(&self, shell_pid: u32, pid: u32, start_token: u64) -> Option<u32>;
}

struct PlatformAgentProcesses;

impl AgentProcessLiveness for PlatformAgentProcesses {
    fn start_token(&self, pid: u32) -> Option<u64> {
        crate::platform::process_start_token(pid)
    }

    fn live_process_group(&self, shell_pid: u32, pid: u32, start_token: u64) -> Option<u32> {
        crate::platform::live_pane_process_group(shell_pid, pid, start_token)
    }
}

/// One foreground probe result, after a suppressed agent has been filtered out.
#[derive(Debug, Clone, Copy)]
pub(super) struct ForegroundAgentObservation {
    pub(super) shell_pid: u32,
    pub(super) agent: Option<Agent>,
    pub(super) agent_pid: Option<u32>,
    pub(super) process_group_id: Option<u32>,
    pub(super) foreground_is_pane_shell: bool,
}

/// Applies one foreground probe to the pane's agent presence. Returns the
/// chosen action and whether the current agent changed.
pub(super) fn observe_foreground_agent(
    agent_presence: &mut AgentDetectionPresence,
    agent_job: &mut AgentJobTracker,
    pending_foreground_shell_clear: &mut bool,
    foreground_shell_exit_reported: &mut bool,
    observation: ForegroundAgentObservation,
    processes: &impl AgentProcessLiveness,
    pane_id: PaneId,
) -> (ForegroundShellAgentAction, bool) {
    let previous_agent = agent_presence.current_agent();
    let same_agent_in_front = previous_agent.is_some()
        && observation.agent == previous_agent
        && !*foreground_shell_exit_reported;
    let agent_job_status = if same_agent_in_front
        && agent_job.replaced_in_front(observation.agent_pid, |pid| processes.start_token(pid))
    {
        AgentJobStatus::ReplacedInFront
    } else {
        agent_job.status(
            previous_agent.is_some()
                && observation.agent.is_none()
                && !*foreground_shell_exit_reported,
            observation.shell_pid,
            observation.process_group_id,
            |shell_pid, pid, start_token| processes.live_process_group(shell_pid, pid, start_token),
        )
    };
    let action = foreground_shell_agent_action(
        previous_agent,
        observation.agent,
        observation.foreground_is_pane_shell,
        *foreground_shell_exit_reported,
        agent_job_status,
    );
    let changed = apply_foreground_shell_agent_action(
        agent_presence,
        action,
        previous_agent,
        observation.agent,
        pending_foreground_shell_clear,
        foreground_shell_exit_reported,
    );
    let was_in_background = agent_job.in_background();
    agent_job.observe(
        agent_job_status,
        agent_presence.current_agent(),
        observation.agent,
        observation.agent_pid,
        |pid| processes.start_token(pid),
    );
    if was_in_background != agent_job.in_background() {
        info!(
            pane = pane_id.raw(),
            agent = ?agent_presence.current_agent(),
            in_background = agent_job.in_background(),
            "agent job foreground changed"
        );
    }
    (action, changed)
}

/// Lifecycle-hook authority normally skips steady-state probes, but a held
/// agent is invisible to its hooks once killed, so it keeps the probe cadence.
pub(super) fn should_check_foreground_process(
    lifecycle_authority_active: bool,
    agent_held_in_background: bool,
    input: ProcessProbeInput,
) -> bool {
    (agent_held_in_background
        || !should_skip_process_probe_for_lifecycle_authority(lifecycle_authority_active, input))
        && should_probe_foreground_job(input)
}

#[derive(Debug, Clone, Copy)]
pub(super) struct ProcessProbeInput {
    pub(super) current_agent: Option<Agent>,
    pub(super) suppressed_agent: Option<Agent>,
    pub(super) foreground_pgid: Option<u32>,
    pub(super) last_foreground_pgid: Option<u32>,
    pub(super) has_process_probe: bool,
    pub(super) acquisition_age: Option<Duration>,
    pub(super) pending_foreground_shell_clear: bool,
    pub(super) pending_restore_probe: bool,
    pub(super) elapsed_since_process_check: Duration,
}

pub(super) fn foreground_group_changed(
    foreground_pgid: Option<u32>,
    last_foreground_pgid: Option<u32>,
) -> bool {
    foreground_pgid != last_foreground_pgid
        && (foreground_pgid.is_some() || last_foreground_pgid.is_some())
}

// Only kernel-observed foreground groups drive change detection. Remembering an
// inferred group would look like a change on every tick while the kernel stays silent.
pub(super) fn process_group_for_change_tracking(
    observed_foreground_pgid: Option<u32>,
    probed_process_group_id: Option<u32>,
) -> Option<u32> {
    observed_foreground_pgid?;
    probed_process_group_id.or(observed_foreground_pgid)
}

pub(super) fn should_skip_process_probe_for_lifecycle_authority(
    full_lifecycle_authority_active: bool,
    input: ProcessProbeInput,
) -> bool {
    full_lifecycle_authority_active
        && input.foreground_pgid.is_some()
        && !input.pending_foreground_shell_clear
        && input.suppressed_agent.is_none()
        && input.has_process_probe
        && !foreground_group_changed(input.foreground_pgid, input.last_foreground_pgid)
}

#[cfg(any(windows, test))]
pub(super) fn should_observe_foreground_process_group(
    lifecycle_authority: bool,
    content_changed: bool,
    elapsed: Duration,
    input: ProcessProbeInput,
) -> bool {
    !input.has_process_probe
        || input.current_agent.is_none()
        || input.suppressed_agent.is_some()
        || input.pending_foreground_shell_clear
        || input.pending_restore_probe
        || content_changed
        || (lifecycle_authority && elapsed >= PROCESS_RECHECK_IDENTIFIED)
        || (!lifecycle_authority && input.elapsed_since_process_check >= PROCESS_RECHECK_IDENTIFIED)
}

pub(super) fn should_probe_foreground_job(input: ProcessProbeInput) -> bool {
    if input.pending_foreground_shell_clear || input.pending_restore_probe {
        return true;
    }

    let foreground_group_changed =
        foreground_group_changed(input.foreground_pgid, input.last_foreground_pgid);

    if input.suppressed_agent.is_some() {
        return !input.has_process_probe || foreground_group_changed;
    }

    if let Some(acquisition_age) = input.acquisition_age {
        let acquisition_interval = if acquisition_age <= PROCESS_ACQUISITION_FAST_WINDOW {
            PROCESS_ACQUISITION_FAST_RECHECK
        } else {
            PROCESS_ACQUISITION_SLOW_RECHECK
        };
        if acquisition_age <= PROCESS_ACQUISITION_WINDOW
            && input.elapsed_since_process_check >= acquisition_interval
        {
            return true;
        }
    }

    if input.current_agent.is_none() {
        return !input.has_process_probe
            || foreground_group_changed
            || (input.foreground_pgid.is_none()
                && input.elapsed_since_process_check >= PROCESS_RECHECK_MISSING_FOREGROUND_GROUP);
    }

    foreground_group_changed || input.elapsed_since_process_check >= PROCESS_RECHECK_IDENTIFIED
}

pub(super) fn sync_content_change_acquisition(
    current_agent: Option<Agent>,
    suppressed_agent: Option<Agent>,
    process_group_changed: bool,
    content_changed: bool,
    now: Instant,
    acquisition_started_at: &mut Option<Instant>,
    last_content_change_at: &mut Option<Instant>,
) {
    if current_agent.is_some() || suppressed_agent.is_some() || process_group_changed {
        return;
    }

    if content_changed {
        let should_start = acquisition_started_at.is_none_or(|started| {
            now.duration_since(started) > PROCESS_ACQUISITION_WINDOW
                && last_content_change_at.is_none_or(|last_change| {
                    now.duration_since(last_change) >= PROCESS_ACQUISITION_IDLE_RESET
                })
        });
        if should_start {
            *acquisition_started_at = Some(now);
        }
        *last_content_change_at = Some(now);
        return;
    }

    let Some(acquisition_started) = *acquisition_started_at else {
        return;
    };
    let Some(last_content_change) = *last_content_change_at else {
        return;
    };

    if now.duration_since(acquisition_started) > PROCESS_ACQUISITION_WINDOW
        && now.duration_since(last_content_change) >= PROCESS_ACQUISITION_IDLE_RESET
    {
        *acquisition_started_at = None;
        *last_content_change_at = None;
    }
}

#[derive(Debug, Clone)]
pub(super) struct ProcessProbeResult {
    pub(super) process_group_id: Option<u32>,
    pub(super) foreground_is_pane_shell: bool,
    pub(super) agent: Option<Agent>,
    /// The process that identified as `agent`, which need not lead its job.
    pub(super) agent_pid: Option<u32>,
    pub(super) process_name: Option<String>,
}

pub(super) fn agent_hint_for_foreground_job_members(
    job: &crate::platform::ForegroundJob,
    read_hint: impl Fn(u32) -> Option<Agent>,
) -> Option<(Agent, u32)> {
    read_hint(job.process_group_id)
        .map(|agent| (agent, job.process_group_id))
        .or_else(|| agent_hint_for_non_leader_foreground_job_members(job, read_hint))
}

fn agent_hint_for_non_leader_foreground_job_members(
    job: &crate::platform::ForegroundJob,
    read_hint: impl Fn(u32) -> Option<Agent>,
) -> Option<(Agent, u32)> {
    job.processes
        .iter()
        .filter(|process| process.pid != job.process_group_id)
        .find_map(|process| read_hint(process.pid).map(|agent| (agent, process.pid)))
}

fn identify_process_group_leader_in_job(
    job: &crate::platform::ForegroundJob,
) -> Option<(Agent, String)> {
    let leader = job
        .processes
        .iter()
        .find(|process| process.pid == job.process_group_id)?;
    let leader_job = crate::platform::ForegroundJob {
        process_group_id: job.process_group_id,
        processes: vec![leader.clone()],
    };
    crate::detect::identify_agent_in_job(&leader_job)
}

fn process_probe_result(
    job: &crate::platform::ForegroundJob,
    pid: u32,
    (agent, process_name, agent_pid): (Agent, String, u32),
) -> ProcessProbeResult {
    ProcessProbeResult {
        process_group_id: Some(job.process_group_id),
        foreground_is_pane_shell: job.processes.iter().any(|process| process.pid == pid),
        agent: Some(agent),
        agent_pid: Some(agent_pid),
        process_name: Some(process_name),
    }
}

fn hinted_process_probe_result(
    job: &crate::platform::ForegroundJob,
    pid: u32,
    (agent, agent_pid): (Agent, u32),
) -> ProcessProbeResult {
    process_probe_result(
        job,
        pid,
        (
            agent,
            crate::detect::agent_label(agent).to_string(),
            agent_pid,
        ),
    )
}

pub(super) fn probe_foreground_process_from_jobs(
    pid: u32,
    foreground_pgid: Option<u32>,
    leader_job: Option<crate::platform::ForegroundJob>,
    foreground_job: impl FnOnce() -> Option<crate::platform::ForegroundJob>,
    read_hint: impl Fn(u32) -> Option<Agent> + Copy,
) -> ProcessProbeResult {
    if let Some(job) = leader_job.as_ref() {
        if let Some(hinted) = agent_hint_for_foreground_job_members(job, read_hint) {
            return hinted_process_probe_result(job, pid, hinted);
        }
        if let Some(identified) = crate::detect::identify_agent_process_in_job(job) {
            return process_probe_result(job, pid, identified);
        }
    }

    let foreground_job = foreground_job();
    if let Some(job) = foreground_job.as_ref() {
        if let Some(agent) = read_hint(job.process_group_id) {
            return hinted_process_probe_result(job, pid, (agent, job.process_group_id));
        }
        if let Some((agent, process_name)) = identify_process_group_leader_in_job(job) {
            return process_probe_result(job, pid, (agent, process_name, job.process_group_id));
        }
        if let Some(hinted) = agent_hint_for_non_leader_foreground_job_members(job, read_hint) {
            return hinted_process_probe_result(job, pid, hinted);
        }
        if let Some(identified) = crate::detect::identify_agent_process_in_job(job) {
            return process_probe_result(job, pid, identified);
        }
        return ProcessProbeResult {
            process_group_id: Some(job.process_group_id),
            foreground_is_pane_shell: job.processes.iter().any(|process| process.pid == pid),
            agent: None,
            agent_pid: None,
            process_name: None,
        };
    }

    ProcessProbeResult {
        process_group_id: foreground_pgid,
        foreground_is_pane_shell: false,
        agent: None,
        agent_pid: None,
        process_name: None,
    }
}

fn probe_foreground_process(pid: u32, foreground_pgid: Option<u32>) -> ProcessProbeResult {
    probe_foreground_process_from_jobs(
        pid,
        foreground_pgid,
        foreground_pgid.and_then(crate::detect::foreground_group_leader_job),
        || crate::detect::foreground_job(pid),
        crate::platform::process_agent_hint,
    )
}

#[cfg(unix)]
// Handoff detection needs both the write-bracketed text revision and detection epoch.
#[allow(clippy::too_many_arguments)]
pub(super) fn spawn_basic_detection_task(
    pane_id: PaneId,
    child_pid: Arc<AtomicU32>,
    terminal: Arc<GhosttyPaneTerminal>,
    content_seq: Arc<AtomicU64>,
    detection_content_seq: Arc<AtomicU64>,
    full_lifecycle_authority_active: Arc<AtomicBool>,
    self_reported_agent_active: Arc<AtomicBool>,
    state_events: mpsc::Sender<AppEvent>,
) -> (
    tokio::task::AbortHandle,
    Arc<Notify>,
    Arc<Mutex<Option<PendingAgentRelease>>>,
) {
    let detect_reset_notify = Arc::new(Notify::new());
    let detect_reset = detect_reset_notify.clone();
    let pending_release = Arc::new(Mutex::new(None));
    let pending_release_for_task = pending_release.clone();

    let handle = tokio::spawn(async move {
        let mut agent_presence = AgentDetectionPresence::from_agent(None);
        let mut state = AgentState::Unknown;
        let mut last_visible_idle = false;
        let mut last_visible_blocker = false;
        let mut last_visible_working = false;
        let mut last_visible_signal_refresh = None;
        let mut last_process_check = Instant::now();
        let mut last_foreground_pgid = None;
        let mut has_process_probe = false;
        let mut acquisition_started_at = None;
        let mut last_content_change_at = None;
        let mut pending_foreground_shell_clear = false;
        let mut foreground_shell_exit_reported = false;
        let mut release_was_active = false;
        let mut last_detection_text = DetectionTextCache::default();
        let mut last_screen_scan_detection_content_seq = None;
        let mut agent_startup_grace_until = None;
        let mut pending_idle = PendingIdleConfirmation::default();
        let mut last_codex_prompt_ready = false;
        let mut last_self_reported_shell_check = None;
        let mut agent_job = AgentJobTracker::default();

        loop {
            let sleep_duration = if pending_idle.active() {
                AGENT_PENDING_IDLE_RECHECK
            } else {
                Duration::from_millis(300)
            };
            tokio::select! {
                _ = tokio::time::sleep(sleep_duration) => {}
                _ = detect_reset.notified() => {
                    publish_codex_prompt_observation(
                        &state_events, pane_id, Some(Agent::Codex), "", None, false,
                        &mut last_codex_prompt_ready,
                    ).await;
                    agent_presence = AgentDetectionPresence::from_agent(None);
                    state = AgentState::Unknown;
                    last_visible_idle = false;
                    last_visible_blocker = false;
                    last_visible_working = false;
                    last_visible_signal_refresh = None;
                    last_process_check = Instant::now();
                    last_foreground_pgid = None;
                    has_process_probe = false;
                    acquisition_started_at = None;
                    last_content_change_at = None;
                    pending_foreground_shell_clear = false;
                    foreground_shell_exit_reported = false;
                    release_was_active = false;
                    last_detection_text.clear();
                    last_screen_scan_detection_content_seq = None;
                    agent_startup_grace_until = None;
                    pending_idle.clear();
                    agent_job = AgentJobTracker::default();
                }
            }

            let now = Instant::now();
            let suppressed_agent = active_pending_release(&pending_release_for_task, now);
            if suppressed_agent.is_none() && release_was_active {
                has_process_probe = false;
                acquisition_started_at = None;
                last_content_change_at = None;
            }
            release_was_active = suppressed_agent.is_some();
            let pid = child_pid.load(Ordering::Acquire);
            let mut agent_changed = false;
            let mut agent = agent_presence.current_agent();
            let lifecycle_authority_active =
                full_lifecycle_authority_active.load(Ordering::Acquire);
            report_self_reported_agent_shell_return(
                &self_reported_agent_active,
                pid,
                now,
                &mut last_self_reported_shell_check,
                &state_events,
                pane_id,
            )
            .await;
            let foreground_pgid = (pid > 0)
                .then(|| crate::detect::foreground_process_group_id(pid))
                .flatten();
            let process_group_changed =
                foreground_group_changed(foreground_pgid, last_foreground_pgid);
            let should_check_process = pid > 0 && {
                let process_probe_input = ProcessProbeInput {
                    current_agent: agent,
                    suppressed_agent,
                    foreground_pgid,
                    last_foreground_pgid,
                    has_process_probe,
                    acquisition_age: acquisition_started_at
                        .map(|started| now.duration_since(started)),
                    pending_foreground_shell_clear,
                    pending_restore_probe: false,
                    elapsed_since_process_check: now.duration_since(last_process_check),
                };
                should_check_foreground_process(
                    lifecycle_authority_active,
                    agent_job.in_background(),
                    process_probe_input,
                )
            };

            if should_check_process {
                last_process_check = now;
                let had_process_probe = has_process_probe;
                has_process_probe = true;
                let probe = probe_foreground_process(pid, foreground_pgid);
                let process_group_id = probe.process_group_id;
                let tracked_process_group_id =
                    process_group_for_change_tracking(foreground_pgid, process_group_id);
                let foreground_is_pane_shell = probe.foreground_is_pane_shell;
                let mut new_agent = probe.agent;
                if let Some(suppressed_agent) = suppressed_agent {
                    if new_agent == Some(suppressed_agent) {
                        new_agent = None;
                    } else if let Ok(mut pending_release) = pending_release_for_task.lock() {
                        *pending_release = None;
                    }
                }
                let previous_agent = agent_presence.current_agent();
                let (foreground_action, changed) = observe_foreground_agent(
                    &mut agent_presence,
                    &mut agent_job,
                    &mut pending_foreground_shell_clear,
                    &mut foreground_shell_exit_reported,
                    ForegroundAgentObservation {
                        shell_pid: pid,
                        agent: new_agent,
                        agent_pid: new_agent.and(probe.agent_pid),
                        process_group_id,
                        foreground_is_pane_shell,
                    },
                    &PlatformAgentProcesses,
                    pane_id,
                );
                last_foreground_pgid = tracked_process_group_id;
                if new_agent.is_some() {
                    acquisition_started_at = None;
                    last_content_change_at = None;
                } else if agent_presence.current_agent().is_none()
                    && had_process_probe
                    && process_group_changed
                {
                    acquisition_started_at = Some(now);
                }
                if changed {
                    agent = agent_presence.current_agent();
                    agent_changed = previous_agent != agent
                        || foreground_action
                            == ForegroundShellAgentAction::ReportReplacementProcess;
                    if agent_changed {
                        pending_idle.clear();
                        last_codex_prompt_ready = false;
                        last_screen_scan_detection_content_seq = None;
                        // A replacement agent must not inherit OSC evidence
                        // from the previous process; a first acquisition keeps
                        // the evidence its own process already emitted.
                        clear_osc_evidence_for_agent_transition(&terminal, previous_agent);
                        if let Some(agent) = agent {
                            agent_startup_grace_until = Some(now + AGENT_STARTUP_GRACE_WINDOW);
                            state = AgentState::Unknown;
                            last_visible_idle = false;
                            last_visible_blocker = false;
                            last_visible_working = false;
                            last_visible_signal_refresh = None;
                            publish_agent_process_detected_event(
                                state_events.clone(),
                                pane_id,
                                agent,
                                now,
                            )
                            .await;
                        } else {
                            agent_startup_grace_until = None;
                        }
                    }
                }
            }

            let process_exited = pending_foreground_shell_clear
                && agent.is_some()
                && !foreground_shell_exit_reported;

            // The visible screen belongs to another job while the agent waits
            // in the background, so it says nothing about the agent's state.
            if (lifecycle_authority_active || agent_job.in_background()) && !process_exited {
                pending_idle.clear();
                continue;
            }

            if let Some(until) = agent_startup_grace_until {
                if process_exited {
                    agent_startup_grace_until = None;
                    pending_idle.clear();
                } else {
                    if now < until {
                        pending_idle.clear();
                        continue;
                    }
                    agent_startup_grace_until = None;
                    last_screen_scan_detection_content_seq = None;
                    pending_idle.clear();
                    continue;
                }
            }

            let current_detection_content_seq = if agent.is_some() {
                Some(detection_content_seq.load(Ordering::Relaxed))
            } else {
                None
            };
            match decide_detection_screen_read(DetectionScreenReadInput {
                state,
                agent,
                pending_idle_active: pending_idle.active(),
                agent_changed,
                process_exited,
                current_detection_content_seq,
                last_screen_scan_detection_content_seq,
            }) {
                DetectionScreenReadDecision::Read => {}
                DetectionScreenReadDecision::Skip => continue,
            }

            let content_changed = last_detection_text
                .refresh(agent, &content_seq, || terminal.detection_text_for_cache());
            let content = &last_detection_text.text;
            last_screen_scan_detection_content_seq = current_detection_content_seq;
            let osc_title = terminal.agent_osc_title();
            let osc_progress = terminal.agent_osc_progress();
            let screen_detection = detection_update_for_publish_with_osc(
                agent,
                content,
                &osc_title,
                &osc_progress,
                process_exited,
            );
            publish_codex_prompt_observation(
                &state_events,
                pane_id,
                agent,
                content,
                screen_detection.as_ref(),
                process_exited,
                &mut last_codex_prompt_ready,
            )
            .await;
            let Some(screen_detection) = screen_detection else {
                pending_idle.clear();
                continue;
            };
            sync_content_change_acquisition(
                agent_presence.current_agent(),
                suppressed_agent,
                process_group_changed,
                content_changed,
                now,
                &mut acquisition_started_at,
                &mut last_content_change_at,
            );
            match decide_screen_detection_publish(
                ScreenDetectionPublishInput {
                    screen_detection,
                    current_state: state,
                    last_visible_idle,
                    last_visible_blocker,
                    last_visible_working,
                    last_visible_signal_refresh,
                    process_exited,
                    agent_changed,
                    now,
                },
                &mut pending_idle,
            ) {
                DetectionPublishDecision::NoPublish => {}
                DetectionPublishDecision::Publish {
                    state: new_state,
                    visible_idle,
                    visible_blocker,
                    visible_working,
                    process_exited: publish_process_exited,
                } => {
                    apply_agent_detection_publish_update(
                        state_events.clone(),
                        pane_id,
                        agent,
                        AgentDetectionPublishUpdate {
                            state: new_state,
                            visible_idle,
                            visible_blocker,
                            visible_working,
                            process_exited: publish_process_exited,
                        },
                        now,
                        &mut state,
                        &mut last_visible_idle,
                        &mut last_visible_blocker,
                        &mut last_visible_working,
                        &mut last_visible_signal_refresh,
                        &mut foreground_shell_exit_reported,
                    )
                    .await;
                }
            }
        }
    });

    (handle.abort_handle(), detect_reset_notify, pending_release)
}

pub(super) fn spawn_live_detection_task(
    params: LiveDetectionTaskParams,
) -> (
    tokio::task::AbortHandle,
    Arc<Notify>,
    Arc<Mutex<Option<PendingAgentRelease>>>,
) {
    const TICK_UNIDENTIFIED: Duration = Duration::from_millis(500);
    const TICK_IDENTIFIED: Duration = Duration::from_millis(300);
    const TICK_PENDING_RELEASE: Duration = Duration::from_millis(50);

    let LiveDetectionTaskParams {
        pane_id,
        initial_detected_agent,
        child_pid,
        terminal,
        content_seq: text_content_seq,
        detection_content_seq,
        full_lifecycle_authority_active: full_lifecycle_authority_active_for_task,
        self_reported_agent_active: self_reported_agent_active_for_task,
        state_events,
        render_notify,
        render_dirty,
    } = params;

    let detect_reset_notify = Arc::new(Notify::new());
    let detect_reset = detect_reset_notify.clone();
    let pending_release = Arc::new(Mutex::new(None));
    let pending_release_for_task = pending_release.clone();

    let handle = tokio::spawn(async move {
        let mut agent_presence = AgentDetectionPresence::from_agent(initial_detected_agent);
        let mut state = AgentState::Idle;
        let mut last_visible_idle = initial_detected_agent.is_some();
        let mut last_process_check = Instant::now();
        #[cfg(windows)]
        let mut last_observation = (Instant::now(), Some(0));
        let mut last_foreground_pgid = None;
        let mut has_process_probe = false;
        let mut acquisition_started_at = None;
        let mut last_content_change_at = None;
        let mut pending_foreground_shell_clear = false;
        let mut foreground_shell_exit_reported = false;
        let mut release_was_active = false;
        let mut pending_restore_probe = initial_detected_agent.is_some();
        let mut last_visible_blocker = false;
        let mut last_visible_working = false;
        let mut last_visible_signal_refresh = None;
        let mut last_detection_text = DetectionTextCache::default();
        let mut last_screen_scan_detection_content_seq = None;
        let mut agent_startup_grace_until = None;
        let mut pending_idle = PendingIdleConfirmation::default();
        let mut last_codex_prompt_ready = false;
        let mut last_self_reported_shell_check = None;
        let mut agent_job = AgentJobTracker::default();

        tokio::time::sleep(Duration::from_millis(50)).await;

        loop {
            let now_for_tick = Instant::now();
            let tick = if active_pending_release(&pending_release_for_task, now_for_tick).is_some()
                || terminal.has_transient_default_color_override()
            {
                TICK_PENDING_RELEASE
            } else if pending_idle.active() {
                AGENT_PENDING_IDLE_RECHECK
            } else if agent_presence.current_agent().is_none() {
                TICK_UNIDENTIFIED
            } else {
                TICK_IDENTIFIED
            };
            tokio::select! {
                _ = tokio::time::sleep(tick) => {}
                _ = detect_reset.notified() => {
                    publish_codex_prompt_observation(
                        &state_events, pane_id, Some(Agent::Codex), "", None, false,
                        &mut last_codex_prompt_ready,
                    ).await;
                    agent_presence = AgentDetectionPresence::from_agent(None);
                    state = AgentState::Unknown;
                    last_visible_idle = false;
                    last_foreground_pgid = None;
                    has_process_probe = false;
                    acquisition_started_at = None;
                    last_content_change_at = None;
                    pending_foreground_shell_clear = false;
                    foreground_shell_exit_reported = false;
                    release_was_active = false;
                    pending_restore_probe = false;
                    last_visible_blocker = false;
                    last_visible_working = false;
                    last_visible_signal_refresh = None;
                    last_detection_text.clear();
                    last_screen_scan_detection_content_seq = None;
                    agent_startup_grace_until = None;
                    pending_idle.clear();
                    agent_job = AgentJobTracker::default();
                }
            }

            let now = Instant::now();
            let suppressed_agent = active_pending_release(&pending_release_for_task, now);
            if suppressed_agent.is_none() && release_was_active {
                has_process_probe = false;
                acquisition_started_at = None;
                last_content_change_at = None;
            }
            release_was_active = suppressed_agent.is_some();
            let pid = child_pid.load(Ordering::Acquire);
            let mut agent = agent_presence.current_agent();
            let lifecycle_authority_active =
                full_lifecycle_authority_active_for_task.load(Ordering::Acquire);
            report_self_reported_agent_shell_return(
                &self_reported_agent_active_for_task,
                pid,
                now,
                &mut last_self_reported_shell_check,
                &state_events,
                pane_id,
            )
            .await;
            let process_probe_input = ProcessProbeInput {
                current_agent: agent,
                suppressed_agent,
                foreground_pgid: last_foreground_pgid,
                last_foreground_pgid,
                has_process_probe,
                acquisition_age: acquisition_started_at.map(|started| now.duration_since(started)),
                pending_foreground_shell_clear,
                pending_restore_probe,
                elapsed_since_process_check: now.duration_since(last_process_check),
            };
            #[cfg(windows)]
            let content_seq = detection_content_seq.load(Ordering::Relaxed);
            #[cfg(windows)]
            let last_content_seq = last_observation.1;
            #[cfg(windows)]
            let foreground_observation_due = should_observe_foreground_process_group(
                lifecycle_authority_active,
                last_content_seq != Some(content_seq)
                    && (last_content_seq.is_some()
                        || now.duration_since(last_observation.0) >= TICK_IDENTIFIED),
                now.duration_since(last_observation.0),
                process_probe_input,
            );
            #[cfg(not(windows))]
            let foreground_observation_due = true;
            let foreground_pgid = match (pid, foreground_observation_due) {
                (0, _) => None,
                (_, true) => crate::detect::foreground_process_group_id(pid),
                _ => last_foreground_pgid,
            };
            #[cfg(windows)]
            if pid > 0 && foreground_observation_due {
                let retry = last_content_seq.is_some() && last_content_seq != Some(content_seq);
                last_observation = (now, (!retry).then_some(content_seq));
            }
            let process_group_changed =
                foreground_group_changed(foreground_pgid, last_foreground_pgid);
            let should_check_process = pid > 0 && {
                let process_probe_input = ProcessProbeInput {
                    foreground_pgid,
                    ..process_probe_input
                };
                should_check_foreground_process(
                    lifecycle_authority_active,
                    agent_job.in_background(),
                    process_probe_input,
                )
            };

            let mut agent_changed = false;
            if should_check_process {
                last_process_check = now;
                let had_process_probe = has_process_probe;
                has_process_probe = true;
                if pid > 0 {
                    let probe = probe_foreground_process(pid, foreground_pgid);
                    let process_name = probe.process_name;
                    let process_group_id = probe.process_group_id;
                    let tracked_process_group_id =
                        process_group_for_change_tracking(foreground_pgid, process_group_id);
                    let foreground_is_pane_shell = probe.foreground_is_pane_shell;
                    let mut new_agent = probe.agent;

                    if let Some(suppressed_agent) = suppressed_agent {
                        if new_agent == Some(suppressed_agent) {
                            new_agent = None;
                        } else if let Ok(mut pending_release) = pending_release_for_task.lock() {
                            *pending_release = None;
                        }
                    }

                    let previous_agent = agent_presence.current_agent();
                    let (foreground_action, changed) = observe_foreground_agent(
                        &mut agent_presence,
                        &mut agent_job,
                        &mut pending_foreground_shell_clear,
                        &mut foreground_shell_exit_reported,
                        ForegroundAgentObservation {
                            shell_pid: pid,
                            agent: new_agent,
                            agent_pid: new_agent.and(probe.agent_pid),
                            process_group_id,
                            foreground_is_pane_shell,
                        },
                        &PlatformAgentProcesses,
                        pane_id,
                    );
                    last_foreground_pgid = tracked_process_group_id;
                    if new_agent.is_some() {
                        acquisition_started_at = None;
                        last_content_change_at = None;
                    } else if agent_presence.current_agent().is_none()
                        && had_process_probe
                        && process_group_changed
                    {
                        acquisition_started_at = Some(now);
                    }
                    pending_restore_probe = false;
                    if changed {
                        agent = agent_presence.current_agent();
                        if agent != previous_agent
                            || foreground_action
                                == ForegroundShellAgentAction::ReportReplacementProcess
                        {
                            pending_idle.clear();
                            last_codex_prompt_ready = false;
                            last_screen_scan_detection_content_seq = None;
                            // A replacement agent must not inherit OSC
                            // evidence from the previous process; a first
                            // acquisition keeps the evidence its own
                            // process already emitted.
                            clear_osc_evidence_for_agent_transition(&terminal, previous_agent);
                            if let Some(agent) = agent {
                                agent_startup_grace_until = Some(now + AGENT_STARTUP_GRACE_WINDOW);
                                state = AgentState::Unknown;
                                last_visible_idle = false;
                                last_visible_blocker = false;
                                last_visible_working = false;
                                last_visible_signal_refresh = None;
                                publish_agent_process_detected_event(
                                    state_events.clone(),
                                    pane_id,
                                    agent,
                                    now,
                                )
                                .await;
                            } else {
                                agent_startup_grace_until = None;
                            }
                        }
                        if let Some(process_name) = process_name {
                            info!(
                                pane = pane_id.raw(),
                                previous_agent = ?previous_agent,
                                ?agent,
                                process = %process_name,
                                pgid = ?process_group_id,
                                "agent changed"
                            );
                        } else {
                            info!(
                                pane = pane_id.raw(),
                                previous_agent = ?previous_agent,
                                ?agent,
                                pgid = ?process_group_id,
                                "agent changed"
                            );
                        }
                        agent_changed = true;
                    }
                }
            }

            let pid = child_pid.load(Ordering::Acquire);
            // Keep the terminal restore side effect separate from render notification state.
            #[allow(clippy::collapsible_if)]
            if pid > 0 && terminal.maybe_restore_host_terminal_theme(pane_id, pid) {
                if render_dirty.request_pty(pane_id) {
                    render_notify.notify_one();
                }
            }

            let process_exited = pending_foreground_shell_clear
                && agent.is_some()
                && !foreground_shell_exit_reported;

            // The visible screen belongs to another job while the agent
            // waits in the background, so it says nothing about its state.
            if (lifecycle_authority_active || agent_job.in_background()) && !process_exited {
                pending_idle.clear();
                continue;
            }

            if let Some(until) = agent_startup_grace_until {
                if process_exited {
                    agent_startup_grace_until = None;
                    last_screen_scan_detection_content_seq = None;
                    pending_idle.clear();
                } else {
                    if now < until {
                        pending_idle.clear();
                        continue;
                    }
                    agent_startup_grace_until = None;
                    pending_idle.clear();
                    continue;
                }
            }

            let current_detection_content_seq = if agent.is_some() {
                Some(detection_content_seq.load(Ordering::Relaxed))
            } else {
                None
            };
            match decide_detection_screen_read(DetectionScreenReadInput {
                state,
                agent,
                pending_idle_active: pending_idle.active(),
                agent_changed,
                process_exited,
                current_detection_content_seq,
                last_screen_scan_detection_content_seq,
            }) {
                DetectionScreenReadDecision::Read => {}
                DetectionScreenReadDecision::Skip => continue,
            }

            let content_changed = last_detection_text.refresh(agent, &text_content_seq, || {
                terminal.detection_text_for_cache()
            });
            let content = &last_detection_text.text;
            last_screen_scan_detection_content_seq = current_detection_content_seq;
            let osc_title = terminal.agent_osc_title();
            let osc_progress = terminal.agent_osc_progress();
            let screen_detection = detection_update_for_publish_with_osc(
                agent,
                content,
                &osc_title,
                &osc_progress,
                process_exited,
            );
            publish_codex_prompt_observation(
                &state_events,
                pane_id,
                agent,
                content,
                screen_detection.as_ref(),
                process_exited,
                &mut last_codex_prompt_ready,
            )
            .await;
            let Some(screen_detection) = screen_detection else {
                pending_idle.clear();
                continue;
            };
            sync_content_change_acquisition(
                agent_presence.current_agent(),
                suppressed_agent,
                process_group_changed,
                content_changed,
                now,
                &mut acquisition_started_at,
                &mut last_content_change_at,
            );
            match decide_screen_detection_publish(
                ScreenDetectionPublishInput {
                    screen_detection,
                    current_state: state,
                    last_visible_idle,
                    last_visible_blocker,
                    last_visible_working,
                    last_visible_signal_refresh,
                    process_exited,
                    agent_changed,
                    now,
                },
                &mut pending_idle,
            ) {
                DetectionPublishDecision::NoPublish => {}
                DetectionPublishDecision::Publish {
                    state: new_state,
                    visible_idle,
                    visible_blocker,
                    visible_working,
                    process_exited: publish_process_exited,
                } => {
                    apply_agent_detection_publish_update(
                        state_events.clone(),
                        pane_id,
                        agent,
                        AgentDetectionPublishUpdate {
                            state: new_state,
                            visible_idle,
                            visible_blocker,
                            visible_working,
                            process_exited: publish_process_exited,
                        },
                        now,
                        &mut state,
                        &mut last_visible_idle,
                        &mut last_visible_blocker,
                        &mut last_visible_working,
                        &mut last_visible_signal_refresh,
                        &mut foreground_shell_exit_reported,
                    )
                    .await;
                }
            }
        }
    });

    (handle.abort_handle(), detect_reset_notify, pending_release)
}
