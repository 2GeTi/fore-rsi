//! Disabled background Git polling hooks on `App`.
//!
//! ForeRSI owns Git state in Python; the terminal server never spawns background `git` workers.

use std::time::Instant;

use super::App;

impl App {
    pub(crate) fn refresh_restored_workspace_git_metadata(&mut self) {}

    pub(crate) fn start_restored_worktree_validation(&mut self, _now: Instant) {
        self.restored_worktree_validation_retry_at = None;
    }

    pub(crate) fn start_git_status_refresh_if_due(&mut self, _now: Instant) {}

    pub(crate) fn request_git_identity_refresh(&mut self, _now: Instant) {}

    pub(crate) fn mark_git_status_refresh_due(&mut self, _now: Instant) {}

    pub(crate) fn git_refresh_deadline(&self) -> Option<Instant> {
        None
    }
}
