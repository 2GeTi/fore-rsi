#[cfg(unix)]
mod unix;

#[cfg(unix)]
pub(crate) use unix::*;

#[cfg(windows)]
use portable_pty::{native_pty_system, Child, CommandBuilder, MasterPty, PtySize};

#[cfg(windows)]
pub(crate) struct SpawnedPty {
    pub master: Box<dyn MasterPty + Send>,
    pub child: Box<dyn Child + Send + Sync>,
    pub job_guard: Option<crate::platform::PaneJobGuard>,
}

#[cfg(windows)]
pub(crate) fn spawn_with_portable_pty(
    rows: u16,
    cols: u16,
    cmd: CommandBuilder,
) -> std::io::Result<SpawnedPty> {
    let pty_system = native_pty_system();
    let pair = pty_system
        .openpty(PtySize {
            rows,
            cols,
            pixel_width: 0,
            pixel_height: 0,
        })
        .map_err(|err| std::io::Error::other(err.to_string()))?;
    let child = pair
        .slave
        .spawn_command(cmd)
        .map_err(|err| std::io::Error::other(err.to_string()))?;
    let job_guard = child.process_id().and_then(|pid| {
        crate::platform::PaneJobGuard::assign_pid(pid)
            .inspect_err(|err| {
                tracing::warn!(
                    pid,
                    err = %err,
                    "failed to assign ConPTY child to kill-on-close Job Object"
                );
            })
            .ok()
    });

    Ok(SpawnedPty {
        master: pair.master,
        child,
        job_guard,
    })
}
