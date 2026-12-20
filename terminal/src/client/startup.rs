use super::*;

/// Initialize client diagnostics before server discovery or terminal attachment.
pub(crate) fn init_logging() {
    crate::logging::init_file_logging("herdr-client.log");
}

/// Run the thin client, recording failures through the launch path's diagnostics.
pub fn run_client() -> io::Result<()> {
    run_client_with_mode(None, None, None, "connecting to server")
        .map(|_| ())
        .inspect_err(|err| tracing::error!(err = %err, "terminal client failed"))
}

/// Attach to the workflow's terminal. Exit 130 requests its Python owner to stop
/// the session after the client has restored the host terminal; detach returns normally.
pub(crate) fn run_fore_rsi_client(progress: bool, confirm_stop: bool) -> io::Result<()> {
    let view = if progress {
        ForeRsiClientView::Progress
    } else {
        ForeRsiClientView::Current
    };
    let exit = run_client_with_mode(
        None,
        None,
        Some((view, confirm_stop)),
        "connecting to ForeRSI session",
    )
    .inspect_err(|err| tracing::error!(err = %err, "terminal client failed"))?;
    match exit {
        ClientExit::Closed => Ok(()),
        ClientExit::StopSession => std::process::exit(130),
    }
}

/// Attach to one terminal and retain failures before returning them to the CLI.
pub fn run_terminal_attach(
    terminal_id: String,
    takeover: bool,
    detach_prefix: bool,
) -> io::Result<()> {
    init_logging();
    run_client_with_mode(
        Some((terminal_id, takeover)),
        Some(AttachEscapeState::new(detach_prefix)),
        None,
        "attaching to terminal",
    )
    .map(|_| ())
    .inspect_err(|err| {
        tracing::error!(err = %err, "terminal attachment failed");
    })
}
