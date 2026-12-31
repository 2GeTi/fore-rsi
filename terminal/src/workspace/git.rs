//! Path-based workspace label helpers without background Git subprocesses.
//!
//! ForeRSI manages Git worktrees and repositories directly in Python; `forersi-terminal`
//! derives workspace labels purely from directory names without scanning `.git` or spawning `git`.

use std::path::Path;
#[cfg(test)]
use std::path::PathBuf;

#[cfg(test)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GitSpaceMetadata {
    pub key: String,
    pub checkout_key: String,
    pub repo_name: String,
    pub repo_root: PathBuf,
    pub is_linked_worktree: bool,
}

#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GitStatusRefreshDemand {
    pub branch: bool,
    pub ahead_behind: bool,
    pub repo_discovery: bool,
}

#[cfg(test)]
impl GitStatusRefreshDemand {
    pub const ALL: Self = Self {
        branch: true,
        ahead_behind: true,
        repo_discovery: true,
    };
}

#[cfg(test)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GitStatusCacheEntry {
    pub snapshot: super::WorkspaceGitStatusSnapshot,
}

pub fn derive_label_from_cwd(cwd: &Path) -> String {
    fallback_label_from_cwd(cwd)
}

pub fn fallback_label_from_cwd(cwd: &Path) -> String {
    if let Ok(home) = std::env::var("HOME") {
        let home = Path::new(&home);
        if cwd == home {
            return "~".to_string();
        }
    }

    cwd.file_name()
        .and_then(|n| n.to_str())
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| cwd.display().to_string())
}
