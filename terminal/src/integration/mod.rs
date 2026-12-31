//! Pane environment injection and integration metadata boundary.
//!
//! ForeRSI manages its own harness hooks and extensions in Python (`src/forersi/agent_runtimes/`),
//! so `forersi-terminal` retains only pane identity environment injection.

use std::io;
use std::path::PathBuf;
#[cfg(test)]
use std::sync::MutexGuard;

use portable_pty::CommandBuilder;

use crate::api::types::IntegrationTarget;

pub(crate) const HERDR_PANE_ID_ENV_VAR: &str = "HERDR_PANE_ID";
pub(crate) const HERDR_TAB_ID_ENV_VAR: &str = "HERDR_TAB_ID";
pub(crate) const HERDR_WORKSPACE_ID_ENV_VAR: &str = "HERDR_WORKSPACE_ID";
pub(crate) const EXPERIMENTAL_INTEGRATION_TARGET_LABELS: &[&str] = &[];

pub(crate) fn apply_pane_base_env(cmd: &mut CommandBuilder) {
    cmd.env(crate::api::SOCKET_PATH_ENV_VAR, crate::api::socket_path());
    if let Ok(executable) = crate::platform::launch_executable() {
        cmd.env("HERDR_BIN_PATH", executable);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum IntegrationStatusKind {
    NotInstalled,
    Outdated,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct IntegrationStatus {
    pub target: IntegrationTarget,
    pub path: PathBuf,
    pub state: IntegrationStatusKind,
    pub installed_version: Option<u32>,
    pub expected_version: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct IntegrationRecommendation {
    pub target: IntegrationTarget,
    pub label: &'static str,
    pub command: &'static str,
    pub available: bool,
    pub path: PathBuf,
    pub state: IntegrationStatusKind,
}

impl IntegrationRecommendation {
    pub fn needs_install(&self) -> bool {
        self.state == IntegrationStatusKind::Outdated
            || (self.available && self.state == IntegrationStatusKind::NotInstalled)
    }
}

pub(crate) fn integration_target_label(target: IntegrationTarget) -> &'static str {
    match target {
        IntegrationTarget::Pi => "pi",
        IntegrationTarget::Claude => "claude",
        IntegrationTarget::Codex => "codex",
        IntegrationTarget::AntigravityCli => "antigravity_cli",
    }
}

pub(crate) fn integration_recommendations() -> Vec<IntegrationRecommendation> {
    Vec::new()
}

pub(crate) fn installed_integration_statuses() -> Vec<IntegrationStatus> {
    Vec::new()
}

pub(crate) fn print_outdated_update_notice() {}

pub(crate) fn install_target(_target: IntegrationTarget) -> io::Result<Vec<String>> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "agent integrations are managed directly by ForeRSI",
    ))
}

pub(crate) fn uninstall_target(_target: IntegrationTarget) -> io::Result<Vec<String>> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "agent integrations are managed directly by ForeRSI",
    ))
}

#[cfg(test)]
pub(crate) struct IntegrationEnvLock {
    _guard: MutexGuard<'static, ()>,
    #[cfg(windows)]
    appdata: Option<std::ffi::OsString>,
}

#[cfg(all(test, windows))]
impl Drop for IntegrationEnvLock {
    fn drop(&mut self) {
        if let Some(appdata) = &self.appdata {
            std::env::set_var("APPDATA", appdata);
        } else {
            std::env::remove_var("APPDATA");
        }
    }
}

#[cfg(test)]
pub(crate) fn integration_env_lock() -> IntegrationEnvLock {
    let guard = crate::config::test_config_env_lock().lock().unwrap();
    IntegrationEnvLock {
        _guard: guard,
        #[cfg(windows)]
        appdata: std::env::var_os("APPDATA"),
    }
}
