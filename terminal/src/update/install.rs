//! Package-manager install path detection (Homebrew, Mise, Nix) and binary download/replacement.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
#[cfg(windows)]
use std::process::Command;

use super::manifest::ReleaseInfo;
#[cfg(any(windows, test))]
use super::manifest::UpdateChannel;
#[cfg(windows)]
use super::WINDOWS_INSTALLER;
use super::{
    FORERSI_UPDATE_GUIDANCE, HERDR_UPDATE_COMMAND, HOMEBREW_UPDATE_COMMAND, MISE_INSTALLS_DIR_ENV,
    MISE_UPDATE_COMMAND, NIX_UPDATE_COMMAND,
};

#[cfg(not(windows))]
pub(super) struct DownloadedUpdate {
    pub(super) current_exe: PathBuf,
    tmp_path: Option<PathBuf>,
}

#[cfg(not(windows))]
impl Drop for DownloadedUpdate {
    fn drop(&mut self) {
        if let Some(tmp_path) = self.tmp_path.take() {
            let _ = fs::remove_file(tmp_path);
        }
    }
}

#[cfg(windows)]
pub(super) struct DownloadedWindowsUpdate {
    package_path: PathBuf,
    installer_path: PathBuf,
}

#[cfg(windows)]
impl Drop for DownloadedWindowsUpdate {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.package_path);
        let _ = fs::remove_file(&self.installer_path);
    }
}

// ---------------------------------------------------------------------------
// Read-only installation manager and update guidance queries
// ---------------------------------------------------------------------------

pub(crate) fn update_install_command() -> &'static str {
    if is_homebrew_managed_install() {
        HOMEBREW_UPDATE_COMMAND
    } else if is_mise_managed_install() {
        MISE_UPDATE_COMMAND
    } else if is_nix_managed_install() {
        NIX_UPDATE_COMMAND
    } else {
        HERDR_UPDATE_COMMAND
    }
}

pub(crate) fn update_install_instruction(install_command: &str) -> String {
    match install_command {
        HERDR_UPDATE_COMMAND => {
            "detach, run `herdr update`, then run Herdr again to reconnect".to_string()
        }
        HOMEBREW_UPDATE_COMMAND => {
            "detach, run `brew update && brew upgrade herdr`, then run Herdr again to reconnect"
                .to_string()
        }
        MISE_UPDATE_COMMAND => {
            "detach, run `mise upgrade herdr`, then run Herdr again to reconnect".to_string()
        }
        NIX_UPDATE_COMMAND => {
            "detach, update through Nix, then run Herdr again to reconnect".to_string()
        }
        command => format!("detach, run `{command}`, then run Herdr again to reconnect"),
    }
}

pub(crate) fn preview_channel_rejection_for_current_install() -> Option<&'static str> {
    if crate::build_info::FORERSI_VERSION.is_some() {
        return Some(FORERSI_UPDATE_GUIDANCE);
    }
    let Ok(current_exe) = env::current_exe() else {
        return None;
    };

    preview_channel_rejection_for_exe_path(&current_exe)
}

pub(crate) fn package_manager_channel_update_guidance_for_current_install() -> Option<&'static str>
{
    if crate::build_info::FORERSI_VERSION.is_some() {
        return Some(FORERSI_UPDATE_GUIDANCE);
    }
    if is_homebrew_managed_install() {
        Some("Use `brew update && brew upgrade herdr` to update Homebrew installs.")
    } else if is_mise_managed_install() {
        Some("Use `mise upgrade herdr` to update mise installs.")
    } else if is_nix_managed_install() {
        Some("Update through Nix to update Nix-managed Herdr installs.")
    } else {
        None
    }
}

#[cfg(unix)]
pub(crate) fn is_package_manager_managed_exe_path(path: &Path) -> bool {
    is_homebrew_managed_exe_path_following_links(path)
        || is_mise_managed_exe_path_following_links(path)
        || is_nix_store_exe_path_following_links(path)
}

#[cfg(not(unix))]
pub(crate) fn is_package_manager_managed_exe_path(_path: &Path) -> bool {
    false
}

pub(super) fn is_homebrew_managed_install() -> bool {
    let Ok(current_exe) = env::current_exe() else {
        return false;
    };

    is_homebrew_managed_exe_path_following_links(&current_exe)
}

pub(super) fn is_nix_managed_install() -> bool {
    let Ok(current_exe) = env::current_exe() else {
        return false;
    };

    is_nix_store_exe_path_following_links(&current_exe)
}

pub(super) fn is_mise_managed_install() -> bool {
    let Ok(current_exe) = env::current_exe() else {
        return false;
    };

    is_mise_managed_exe_path_following_links(&current_exe)
}

// ---------------------------------------------------------------------------
// Binary download, SHA-256 verification, and atomic / installer replacement
// ---------------------------------------------------------------------------

/// Download a release to a prepared executable temp file without touching the running server.
#[cfg(not(windows))]
pub(super) fn download_update(release: &ReleaseInfo) -> Result<DownloadedUpdate, String> {
    let current_exe = env::current_exe().map_err(|e| format!("can't find current binary: {e}"))?;

    let parent = current_exe.parent().ok_or("can't find binary directory")?;

    // Check write permissions early
    let test_path = parent.join(".herdr-write-test");
    if let Err(e) = fs::write(&test_path, b"") {
        let _ = fs::remove_file(&test_path);
        return Err(format!(
            "install directory not writable: {} ({}). Try running with appropriate permissions.",
            parent.display(),
            e
        ));
    }
    let _ = fs::remove_file(&test_path);

    // Unique temp file (avoids races with concurrent instances)
    let tmp_path = parent.join(format!(".herdr-update-{}.tmp", std::process::id()));

    // Download the exact asset URL (pinned to the release we checked)
    let status = crate::noninteractive_process::curl_command()
        .args(["-sfL", "--max-time", "120", "-o"])
        .arg(&tmp_path)
        .arg(&release.download_url)
        .status()
        .map_err(|e| format!("download failed: {e}"))?;

    if !status.success() {
        let _ = fs::remove_file(&tmp_path);
        return Err("download failed".into());
    }

    if let Some(expected) = &release.sha256 {
        if let Err(e) = crate::checksum::verify_sha256(&tmp_path, expected) {
            let _ = fs::remove_file(&tmp_path);
            return Err(format!(
                "downloaded update checksum verification failed: {e}"
            ));
        }
        tracing::info!(sha256 = %expected, "downloaded update checksum verified");
    }

    // Make executable
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Err(e) = fs::set_permissions(&tmp_path, fs::Permissions::from_mode(0o755)) {
            let _ = fs::remove_file(&tmp_path);
            return Err(format!("chmod failed: {e}"));
        }
    }

    Ok(DownloadedUpdate {
        current_exe,
        tmp_path: Some(tmp_path),
    })
}

#[cfg(not(windows))]
pub(super) fn install_downloaded_update(mut update: DownloadedUpdate) -> Result<(), String> {
    let tmp_path = update
        .tmp_path
        .take()
        .ok_or("downloaded update temp file is missing")?;

    // Atomic replace: rename over the current binary.
    // On Linux, the running process keeps its fd to the old inode.
    // Next launch picks up the new file.
    if let Err(e) = fs::rename(&tmp_path, &update.current_exe) {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!("failed to replace binary: {e}"));
    }

    Ok(())
}

#[cfg(windows)]
pub(super) fn download_windows_update(
    release: &ReleaseInfo,
) -> Result<DownloadedWindowsUpdate, String> {
    let expected_sha256 = release
        .sha256
        .as_deref()
        .ok_or("Windows update asset is missing a SHA-256 checksum")?;
    let stem = format!("herdr-update-{}", std::process::id());
    let update = DownloadedWindowsUpdate {
        package_path: env::temp_dir().join(format!("{stem}.{}", release.package_format)),
        installer_path: env::temp_dir().join(format!("{stem}.ps1")),
    };
    fs::write(&update.installer_path, WINDOWS_INSTALLER)
        .map_err(|err| format!("failed to prepare Windows installer: {err}"))?;

    let status = crate::noninteractive_process::curl_command()
        .args(["-sfL", "--max-time", "120", "-o"])
        .arg(&update.package_path)
        .arg(&release.download_url)
        .status()
        .map_err(|err| format!("download failed: {err}"))?;
    if !status.success() {
        return Err("download failed".into());
    }
    crate::checksum::verify_sha256(&update.package_path, expected_sha256)
        .map_err(|err| format!("downloaded update checksum verification failed: {err}"))?;
    tracing::info!(sha256 = %expected_sha256, "downloaded update checksum verified");

    Ok(update)
}

#[cfg(windows)]
pub(super) fn install_windows_update_with_installer(
    release: &ReleaseInfo,
    update: &DownloadedWindowsUpdate,
) -> Result<(), String> {
    let expected_sha256 = release
        .sha256
        .as_deref()
        .ok_or("Windows update asset is missing a SHA-256 checksum")?;
    let mut command = Command::new("powershell");
    command
        .args(["-NoProfile", "-ExecutionPolicy", "Bypass", "-File"])
        .arg(&update.installer_path)
        .args(["-Channel", release.channel.as_str(), "-LocalPackagePath"])
        .arg(&update.package_path)
        .args([
            "-LocalPackageFormat",
            &release.package_format,
            "-LocalPackageIdentity",
            release.label(),
            "-LocalPackageSha256",
            expected_sha256,
        ])
        // Drop any inherited PSModulePath. When herdr is launched from
        // PowerShell 7, its Core module paths come first and Windows
        // PowerShell 5.1 (this `powershell`) fails to autoload cmdlets like
        // Get-FileHash. Removing it lets 5.1 compute its own default path.
        // See PowerShell/PowerShell#8635.
        .env_remove("PSModulePath");
    let status = command
        .status()
        .map_err(|err| format!("failed to run Windows installer: {err}"))?;

    if !status.success() {
        return Err(format!("Windows installer failed with status {status}"));
    }

    Ok(())
}

#[cfg(windows)]
pub(super) fn windows_installed_herdr_exe_path() -> Result<PathBuf, String> {
    if let Some(install_dir) = env::var_os("HERDR_INSTALL_DIR").filter(|value| !value.is_empty()) {
        return Ok(PathBuf::from(install_dir).join("herdr.exe"));
    }

    let local_app_data = env::var_os("LOCALAPPDATA")
        .ok_or("LOCALAPPDATA is not set; cannot locate Herdr install")?;
    Ok(PathBuf::from(local_app_data)
        .join("Programs")
        .join("Herdr")
        .join("bin")
        .join("herdr.exe"))
}

#[cfg(any(windows, test))]
pub(super) fn preserve_preview_channel_for_install(
    config_path: &Path,
    configured_channel: UpdateChannel,
    release_channel: UpdateChannel,
) -> Result<(), String> {
    if configured_channel == UpdateChannel::Preview && release_channel == UpdateChannel::Stable {
        // Windows preview defaults would otherwise become stable with the new binary.
        crate::config::update_file_at(config_path, "update channel", |content| {
            let mut document = content
                .parse::<toml_edit::DocumentMut>()
                .map_err(|error| format!("cannot preserve update channel: {error}"))?;
            let update = document
                .entry("update")
                .or_insert(toml_edit::Item::Table(toml_edit::Table::new()))
                .as_table_like_mut()
                .ok_or("cannot preserve update channel: update must be a table")?;
            if update.contains_key("channel") {
                return Ok(content.to_owned());
            }
            update.insert("channel", toml_edit::value("preview"));
            Ok(document.to_string())
        })?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Path layout classifiers for Homebrew, Mise, and Nix installs
// ---------------------------------------------------------------------------

pub(super) fn preview_channel_rejection_for_exe_path(path: &Path) -> Option<&'static str> {
    if is_homebrew_managed_exe_path_following_links(path) {
        Some(
            "preview channel is only available for direct Herdr installs; Homebrew installs update through `brew update && brew upgrade herdr`",
        )
    } else if is_mise_managed_exe_path_following_links(path) {
        Some(
            "preview channel is only available for direct Herdr installs; mise installs update through `mise upgrade herdr`",
        )
    } else if is_nix_store_exe_path_following_links(path) {
        Some("preview channel is only available for direct Herdr installs; Nix installs update through Nix")
    } else {
        None
    }
}

pub(super) fn is_nix_store_exe_path(path: &Path) -> bool {
    path.starts_with("/nix/store")
}

pub(super) fn is_mise_managed_exe_path(path: &Path) -> bool {
    mise_install_root(path).is_some()
}

pub(super) fn mise_install_root(path: &Path) -> Option<PathBuf> {
    if let Some(root) = mise_install_root_under_configured_installs_dir(path) {
        return Some(root);
    }

    mise_install_root_under_named_installs_dir(path)
}

pub(super) fn is_homebrew_managed_exe_path(path: &Path) -> bool {
    homebrew_cellar_keg_root(path).is_some()
}

pub(super) fn homebrew_cellar_keg_root(path: &Path) -> Option<PathBuf> {
    if path.file_name()? != "herdr" {
        return None;
    }
    let bin_dir = path.parent()?;
    if bin_dir.file_name()? != "bin" {
        return None;
    }
    let version_dir = bin_dir.parent()?;
    let formula_dir = version_dir.parent()?;
    if formula_dir.file_name()? != "herdr" {
        return None;
    }
    let cellar_dir = formula_dir.parent()?;
    if cellar_dir.file_name()? != "Cellar" {
        return None;
    }
    Some(version_dir.to_path_buf())
}

fn is_homebrew_managed_exe_path_following_links(path: &Path) -> bool {
    if is_homebrew_managed_exe_path(path) {
        return true;
    }

    path.canonicalize()
        .is_ok_and(|path| is_homebrew_managed_exe_path(&path))
}

fn is_nix_store_exe_path_following_links(path: &Path) -> bool {
    if is_nix_store_exe_path(path) {
        return true;
    }

    path.canonicalize()
        .is_ok_and(|path| is_nix_store_exe_path(&path))
}

fn is_mise_managed_exe_path_following_links(path: &Path) -> bool {
    if is_mise_managed_exe_path(path) {
        return true;
    }

    path.canonicalize()
        .is_ok_and(|path| is_mise_managed_exe_path(&path))
}

fn mise_install_root_under_configured_installs_dir(path: &Path) -> Option<PathBuf> {
    let installs_dir = env::var_os(MISE_INSTALLS_DIR_ENV)
        .map(PathBuf::from)
        .filter(|path| !path.as_os_str().is_empty())?;
    let version_dir = mise_tool_version_dir(path)?;
    let tool_dir = version_dir.parent()?;
    paths_match(tool_dir.parent()?, &installs_dir).then_some(version_dir.to_path_buf())
}

fn mise_install_root_under_named_installs_dir(path: &Path) -> Option<PathBuf> {
    let version_dir = mise_tool_version_dir(path)?;
    let tool_dir = version_dir.parent()?;
    let installs_dir = tool_dir.parent()?;
    if installs_dir.file_name()? != "installs" {
        return None;
    }
    Some(version_dir.to_path_buf())
}

fn mise_tool_version_dir(path: &Path) -> Option<&Path> {
    if path.file_name()? != "herdr" {
        return None;
    }
    let bin_dir = path.parent()?;
    if bin_dir.file_name()? != "bin" {
        return None;
    }
    let version_dir = bin_dir.parent()?;
    let tool_dir = version_dir.parent()?;
    if tool_dir.file_name()? != "herdr" {
        return None;
    }
    Some(version_dir)
}

fn paths_match(left: &Path, right: &Path) -> bool {
    if left == right {
        return true;
    }

    let Ok(left) = left.canonicalize() else {
        return false;
    };
    let Ok(right) = right.canonicalize() else {
        return false;
    };
    left == right
}
