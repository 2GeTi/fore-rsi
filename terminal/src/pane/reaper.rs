use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex, OnceLock,
};

use tracing::{info, warn};

use crate::layout::PaneId;

fn active_pane_reapers() -> &'static Mutex<Vec<std::thread::JoinHandle<()>>> {
    static REAPERS: OnceLock<Mutex<Vec<std::thread::JoinHandle<()>>>> = OnceLock::new();
    REAPERS.get_or_init(|| Mutex::new(Vec::new()))
}

pub(super) fn spawn_background_pane_reaper(
    pane_id: PaneId,
    child_pid: u32,
    initial_pids: Vec<u32>,
    child_wait_completed: Option<Arc<AtomicBool>>,
) {
    if let Ok(mut guard) = active_pane_reapers().lock() {
        let mut remaining = Vec::with_capacity(guard.len());
        for handle in guard.drain(..) {
            if handle.is_finished() {
                let _ = handle.join();
            } else {
                remaining.push(handle);
            }
        }
        *guard = remaining;
    }
    let wait_flag = child_wait_completed.clone();
    let fallback_pids = initial_pids.clone();
    match crate::thread_spawn::spawn_named("herdr-pane-reap", move || {
        shutdown_pane_processes(pane_id, child_pid, initial_pids, wait_flag.as_deref());
    }) {
        Ok(handle) => {
            if let Ok(mut guard) = active_pane_reapers().lock() {
                guard.push(handle);
            }
        }
        Err(err) => {
            warn!(
                pane = pane_id.raw(),
                pid = child_pid,
                err = %err,
                "failed to spawn background pane reaper; falling back to synchronous reap"
            );
            shutdown_pane_processes(
                pane_id,
                child_pid,
                fallback_pids,
                child_wait_completed.as_deref(),
            );
        }
    }
}

pub(crate) fn join_pending_pane_reapers() {
    let handles = active_pane_reapers()
        .lock()
        .map(|mut guard| std::mem::take(&mut *guard))
        .unwrap_or_default();
    for handle in handles {
        let _ = handle.join();
    }
}

pub(super) fn process_alive_for_shutdown(
    pid: u32,
    child_pid: u32,
    child_wait_completed: bool,
    process_exists: impl FnOnce(u32) -> bool,
) -> bool {
    if pid == child_pid && child_wait_completed {
        return false;
    }
    process_exists(pid)
}

fn wait_for_processes_to_exit(
    pids: &[u32],
    child_pid: u32,
    child_wait_completed: Option<&AtomicBool>,
    timeout: std::time::Duration,
) -> bool {
    let deadline = std::time::Instant::now() + timeout;
    loop {
        let child_wait_completed =
            child_wait_completed.is_some_and(|flag| flag.load(Ordering::Acquire));
        if pids.iter().all(|pid| {
            !process_alive_for_shutdown(
                *pid,
                child_pid,
                child_wait_completed,
                crate::platform::process_exists,
            )
        }) {
            return true;
        }
        if std::time::Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
}

pub(super) fn shutdown_pane_processes(
    pane_id: PaneId,
    child_pid: u32,
    mut pids: Vec<u32>,
    child_wait_completed: Option<&AtomicBool>,
) {
    if child_pid == 0 {
        return;
    }

    pids.extend(crate::platform::session_processes(child_pid));
    if pids.is_empty() {
        pids.push(child_pid);
    }
    pids.sort_unstable();
    pids.dedup();

    for (signal, grace) in [
        (
            crate::platform::Signal::Hangup,
            std::time::Duration::from_millis(250),
        ),
        (
            crate::platform::Signal::Terminate,
            std::time::Duration::from_millis(250),
        ),
        (
            crate::platform::Signal::Kill,
            std::time::Duration::from_millis(250),
        ),
    ] {
        let reaped = child_wait_completed.is_some_and(|flag| flag.load(Ordering::Acquire));
        let roots = pids.clone();
        for root_pid in roots {
            if process_alive_for_shutdown(
                root_pid,
                child_pid,
                reaped,
                crate::platform::process_exists,
            ) {
                pids.extend(crate::platform::session_processes(root_pid));
            }
        }
        pids.sort_unstable();
        pids.dedup();

        let reaped = child_wait_completed.is_some_and(|flag| flag.load(Ordering::Acquire));
        let live_pids: Vec<u32> = pids
            .iter()
            .copied()
            .filter(|&pid| {
                process_alive_for_shutdown(pid, child_pid, reaped, crate::platform::process_exists)
            })
            .collect();
        if live_pids.is_empty() {
            info!(
                pane = pane_id.raw(),
                pid = child_pid,
                "pane session terminated"
            );
            return;
        }
        crate::platform::signal_processes(&live_pids, signal);
        if wait_for_processes_to_exit(&pids, child_pid, child_wait_completed, grace) {
            info!(
                pane = pane_id.raw(),
                pid = child_pid,
                ?signal,
                "pane session terminated"
            );
            return;
        }
    }

    warn!(
        pane = pane_id.raw(),
        pid = child_pid,
        pids = ?pids,
        "pane session still alive after forced shutdown"
    );
}
