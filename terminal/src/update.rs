//! Self-update and background update check orchestration.
//!
//! - `manifest.rs` — Stable/Preview manifest and Homebrew formula JSON schema and version selection
//! - `install.rs` — package-manager install path detection and Unix/Windows binary installation
//! - `server_handoff.rs` — Unix running-server discovery, protocol compatibility planning, and live handoff

mod install;
mod manifest;
#[cfg(not(windows))]
mod server_handoff;
#[cfg(test)]
mod tests;

pub(crate) use install::{
    is_package_manager_managed_exe_path,
    package_manager_channel_update_guidance_for_current_install,
    preview_channel_rejection_for_current_install, update_install_command,
    update_install_instruction,
};

use std::env;
use std::path::Path;
use std::process::Command;

#[cfg(not(windows))]
use install::{download_update, install_downloaded_update};
#[cfg(windows)]
use install::{
    download_windows_update, install_windows_update_with_installer,
    preserve_preview_channel_for_install, windows_installed_herdr_exe_path,
};
use install::{is_homebrew_managed_install, is_mise_managed_install, is_nix_managed_install};
use manifest::{check_homebrew_latest, check_latest, homebrew_release_notes_body, UpdateChannel};
#[cfg(not(windows))]
use server_handoff::{
    apply_running_session_update_decisions, confirm_running_server_update_action,
    mark_plain_update_stop_decisions, plan_running_server_updates,
    print_running_session_update_outcomes, prompt_to_complete_plain_update,
};

pub(crate) const WINDOWS_INSTALLER: &str = include_str!("../distribution/install.ps1");

const HERDR_UPDATE_COMMAND: &str = "herdr update";
const HOMEBREW_UPDATE_COMMAND: &str = "brew update && brew upgrade herdr";
const MISE_UPDATE_COMMAND: &str = "mise upgrade herdr";
const NIX_UPDATE_COMMAND: &str = "update through Nix";
const FORERSI_UPDATE_GUIDANCE: &str =
    "Update ForeRSI using uv or pip; the bundled terminal is updated with the application.";
const MISE_INSTALLS_DIR_ENV: &str = "MISE_INSTALLS_DIR";
const FAKE_UPDATE_VERSION_ENV: &str = "HERDR_FAKE_UPDATE_VERSION";
const FAKE_UPDATE_NOTES_VERSION_ENV: &str = "HERDR_FAKE_UPDATE_NOTES_VERSION";
const DEFAULT_FAKE_UPDATE_NOTES_VERSION: &str = "0.3.0";

/// Parsed semver version for comparison.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct Version {
    pub major: u32,
    pub minor: u32,
    pub patch: u32,
}

impl Version {
    pub fn parse(s: &str) -> Option<Self> {
        let s = s.strip_prefix('v').unwrap_or(s);
        let parts: Vec<&str> = s.split('.').collect();
        if parts.len() != 3 {
            return None;
        }
        Some(Self {
            major: parts[0].parse().ok()?,
            minor: parts[1].parse().ok()?,
            patch: parts[2].parse().ok()?,
        })
    }

    pub fn current() -> Self {
        Self::parse(crate::build_info::BASE_VERSION).expect("invalid CARGO_PKG_VERSION")
    }
}

impl std::fmt::Display for Version {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}.{}.{}", self.major, self.minor, self.patch)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct SelfUpdateOptions {
    pub(crate) live_handoff: bool,
}

pub(crate) fn parse_self_update_args(args: &[String]) -> Result<SelfUpdateOptions, String> {
    let mut options = SelfUpdateOptions::default();
    for arg in args {
        match arg.as_str() {
            "--handoff" => options.live_handoff = true,
            "--help" | "-h" => {
                return Err("usage: herdr update [--handoff]".to_string());
            }
            _ => return Err(format!("unknown update option: {arg}")),
        }
    }
    Ok(options)
}

// ---------------------------------------------------------------------------
// Public self-update and background update check entrypoints
// ---------------------------------------------------------------------------

/// Manual self-update command (`herdr update`).
pub fn self_update(options: SelfUpdateOptions) -> Result<Version, String> {
    if crate::build_info::FORERSI_VERSION.is_some() {
        return Err(FORERSI_UPDATE_GUIDANCE.into());
    }
    let channel = UpdateChannel::configured();

    if is_homebrew_managed_install() {
        if channel == UpdateChannel::Preview {
            return Err(
                "self-update is disabled for Homebrew installs; preview is only available for direct Herdr installs".into(),
            );
        }
        return Err(format!(
            "self-update is disabled for Homebrew installs; run `{HOMEBREW_UPDATE_COMMAND}`"
        ));
    }

    if is_mise_managed_install() {
        if channel == UpdateChannel::Preview {
            return Err(
                "self-update is disabled for mise installs; preview is only available for direct Herdr installs".into(),
            );
        }
        return Err(format!(
            "self-update is disabled for mise installs; run `{MISE_UPDATE_COMMAND}`"
        ));
    }

    if is_nix_managed_install() {
        if channel == UpdateChannel::Preview {
            return Err(
                "self-update is disabled for Nix installs; preview is only available for direct Herdr installs".into(),
            );
        }
        return Err(
            "self-update is disabled for Nix installs; update with `nix profile upgrade` or update the flake input that provides Herdr".into(),
        );
    }

    if running_inside_herdr() {
        return Err("run `herdr update` outside herdr after detaching from the session".into());
    }

    eprintln!("checking {} channel for updates...", channel.as_str());

    let current = Version::current();

    let release = match check_latest()? {
        Some(r) => r,
        None => {
            eprintln!("already up to date ({})", crate::build_info::version());
            return Ok(current);
        }
    };

    if let Some(commit) = &release.commit {
        tracing::info!(commit = %commit, build_id = ?release.build_id, "selected preview update build");
    }
    if let Err(e) = crate::release_notes::save_pending(release.label(), &release.notes_body) {
        tracing::warn!("failed to save pending release notes: {e}");
    }

    #[cfg(windows)]
    {
        let _ = options;

        eprintln!(
            "installing {} with the Windows installer...",
            release.label()
        );
        if let Some(sha256) = &release.sha256 {
            tracing::debug!(sha256 = %sha256, "selected Windows update asset has checksum");
        }
        eprintln!("downloading {}...", release.label());
        let downloaded_update = download_windows_update(&release)?;
        eprintln!("downloaded {}", release.label());
        preserve_preview_channel_for_install(
            &crate::config::config_path(),
            channel,
            release.channel,
        )?;
        install_windows_update_with_installer(&release, &downloaded_update)?;
        let updated_exe = windows_installed_herdr_exe_path()?;
        eprintln!("installed {}", release.label());
        print_outdated_integration_notice_with_updated_binary(&updated_exe);
        eprintln!(
            "Open a new terminal, or reconnect SSH, then start Herdr again to use the updated client. Running servers remain active; restart them later only if you need server-side changes from {}.",
            release.label()
        );
        print_saved_machine_update_notice();
    }

    #[cfg(not(windows))]
    {
        let running_server_plans = plan_running_server_updates(&release)?;
        let server_update_decisions =
            confirm_running_server_update_action(running_server_plans, &release, options)?;

        eprintln!("downloading {}...", release.label());
        let downloaded_update = download_update(&release)?;
        let updated_exe = downloaded_update.current_exe.clone();
        eprintln!("downloaded {}", release.label());
        if !options.live_handoff
            && !prompt_to_complete_plain_update(&server_update_decisions, &release)?
        {
            eprintln!("Herdr was not updated.");
            eprintln!("Stop running Herdr sessions when ready, then run `herdr update` again.");
            return Ok(current);
        }
        install_downloaded_update(downloaded_update)?;
        eprintln!("installed {}", release.label());
        let server_update_decisions = if options.live_handoff {
            server_update_decisions
        } else {
            mark_plain_update_stop_decisions(server_update_decisions)
        };
        let server_update_outcomes = apply_running_session_update_decisions(
            &release,
            &updated_exe,
            server_update_decisions,
        )?;
        print_outdated_integration_notice_with_updated_binary(&updated_exe);

        print_running_session_update_outcomes(&server_update_outcomes, &release);
        print_saved_machine_update_notice();
    }

    Ok(release.version)
}

/// Background update check: only surface availability and release notes.
/// Runs in a background thread at startup.
pub fn auto_update(events: tokio::sync::mpsc::Sender<crate::events::AppEvent>) {
    // The enclosing application owns both the installed binary and update discovery.
    if crate::build_info::FORERSI_VERSION.is_some() {
        return;
    }
    crate::logging::update_check_started();
    if let Ok(version) = env::var(FAKE_UPDATE_VERSION_ENV) {
        let version = version.trim();
        if !version.is_empty() {
            tracing::info!(
                env = FAKE_UPDATE_VERSION_ENV,
                version,
                "using fake update version for local testing"
            );
            if let Err(e) =
                crate::release_notes::save_pending(version, &fake_release_notes_body(version))
            {
                tracing::warn!("failed to save fake pending release notes: {e}");
            }
            let _ = events.blocking_send(crate::events::AppEvent::UpdateReady {
                version: version.to_string(),
                install_command: update_install_command().to_string(),
            });
        }
        return;
    }

    let configured_channel = UpdateChannel::configured();
    if is_homebrew_managed_install() {
        if configured_channel == UpdateChannel::Preview {
            crate::logging::update_check_failed(
                "preview channel is not available for Homebrew installs",
            );
            return;
        }
        auto_update_homebrew(events);
        return;
    }

    if is_mise_managed_install() && configured_channel == UpdateChannel::Preview {
        crate::logging::update_check_failed("preview channel is not available for mise installs");
        return;
    }

    let nix_managed_install = is_nix_managed_install();
    if nix_managed_install && configured_channel == UpdateChannel::Preview {
        crate::logging::update_check_failed("preview channel is not available for Nix installs");
        return;
    }

    let release = match check_latest() {
        Ok(Some(r)) => r,
        Ok(None) => return,
        Err(err) => {
            crate::logging::update_check_failed(&err);
            return;
        }
    };

    crate::logging::update_available(release.label());
    tracing::info!(
        "new {} build available at {}",
        release.channel.as_str(),
        release.download_url
    );

    if let Err(e) = crate::release_notes::save_pending(release.label(), &release.notes_body) {
        tracing::warn!("failed to save pending release notes: {e}");
    }

    tracing::info!(
        "auto-update check: {} available, waiting for explicit install",
        release.label()
    );

    // Notify the TUI — blocking_send is safe from a std::thread
    let _ = events.blocking_send(crate::events::AppEvent::UpdateReady {
        version: release.label().to_string(),
        install_command: update_install_command().to_string(),
    });
}

// ---------------------------------------------------------------------------
// Supporting environment, post-update notice, and local test-stub helpers
// ---------------------------------------------------------------------------

fn auto_update_homebrew(events: tokio::sync::mpsc::Sender<crate::events::AppEvent>) {
    let version = match check_homebrew_latest() {
        Ok(Some(version)) => version,
        Ok(None) => return,
        Err(err) => {
            crate::logging::update_check_failed(&err);
            return;
        }
    };

    crate::logging::update_available(&version.to_string());
    let notes_body = homebrew_release_notes_body(&version);
    if let Err(e) = crate::release_notes::save_pending(&version.to_string(), &notes_body) {
        tracing::warn!("failed to save pending release notes: {e}");
    }

    tracing::info!(
        "auto-update check: v{} available through Homebrew, waiting for explicit install",
        version
    );

    let _ = events.blocking_send(crate::events::AppEvent::UpdateReady {
        version: version.to_string(),
        install_command: HOMEBREW_UPDATE_COMMAND.to_string(),
    });
}

fn running_inside_herdr_env(herdr_env: Option<&str>) -> bool {
    herdr_env == Some(crate::HERDR_ENV_VALUE)
}

fn running_inside_herdr() -> bool {
    running_inside_herdr_env(env::var(crate::HERDR_ENV_VAR).ok().as_deref())
}

fn print_outdated_integration_notice_with_updated_binary(updated_exe: &Path) {
    let status = Command::new(updated_exe)
        .args(["integration", "status", "--outdated-only"])
        .status();

    if !status.is_ok_and(|status| status.success()) {
        crate::integration::print_outdated_update_notice();
    }
}

fn print_saved_machine_update_notice() {
    let profiles = match crate::client::endpoint::EndpointCatalog::load_profiles() {
        Ok(profiles) => profiles,
        Err(error) => {
            tracing::debug!(%error, "skipping saved machine update notice");
            return;
        }
    };
    for line in saved_machine_update_notice_lines(&profiles) {
        eprintln!("{line}");
    }
}

fn saved_machine_update_notice_lines(
    profiles: &[crate::client::endpoint::SavedSshEndpoint],
) -> Vec<String> {
    let mut targets: Vec<&str> = Vec::new();
    let mut labels: Vec<&str> = Vec::new();
    for profile in profiles.iter().filter(|profile| profile.enabled) {
        if !targets.contains(&profile.target.as_str()) {
            targets.push(&profile.target);
            labels.push(&profile.label);
        }
    }
    if labels.is_empty() {
        return Vec::new();
    }
    let mut lines = vec![
        String::new(),
        "your SSH machines run their own herdr and may be older:".to_string(),
    ];
    lines.extend(labels.into_iter().map(|label| format!("  {label}")));
    lines.push(
        "run `herdr update` on each one. it will tell you what to restart there.".to_string(),
    );
    lines
}

fn fake_release_notes_body(version: &str) -> String {
    let notes_version = env::var(FAKE_UPDATE_NOTES_VERSION_ENV)
        .ok()
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| DEFAULT_FAKE_UPDATE_NOTES_VERSION.to_string());

    if let Some(notes) = crate::release_notes::load_preview_from_local_changelog(&notes_version) {
        return notes.body;
    }

    format!(
        "### Changed\n- Test update v{version} for local UI validation.\n\n### Notes\n- This is stub release-notes content generated by {FAKE_UPDATE_VERSION_ENV}."
    )
}
