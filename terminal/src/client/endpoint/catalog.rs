//! Local-only endpoint catalog (remote SSH machine profiles are disabled in ForeRSI).

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use super::ProfileId;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct SavedSshEndpoint {
    pub(crate) id: ProfileId,
    pub(crate) label: String,
    pub(crate) target: String,
    pub(crate) session: String,
    #[serde(default = "default_enabled")]
    pub(crate) enabled: bool,
}

fn default_enabled() -> bool {
    true
}

impl SavedSshEndpoint {
    #[allow(dead_code)]
    pub(crate) fn new(
        label: impl Into<String>,
        target: impl Into<String>,
        session: impl Into<String>,
    ) -> Result<Self, String> {
        let label = label.into().trim().to_owned();
        let target = target.into().trim().to_owned();
        let session = session.into().trim().to_owned();
        if label.is_empty() || target.is_empty() || session.is_empty() {
            return Err("endpoint label, target, and session must not be empty".into());
        }
        Ok(Self {
            id: ProfileId::parse("00000000000000000000000000000000")?,
            label,
            target,
            session,
            enabled: true,
        })
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct EndpointCatalog {
    pub(crate) ssh: Vec<SavedSshEndpoint>,
    pub(crate) selected_profile: Option<ProfileId>,
}

#[allow(dead_code)]
impl EndpointCatalog {
    pub(crate) fn load() -> Result<Self, String> {
        Ok(Self::default())
    }

    pub(crate) fn load_profiles() -> Result<Vec<SavedSshEndpoint>, String> {
        Ok(Vec::new())
    }

    pub(crate) fn store_selection(&self) -> Result<(), String> {
        Ok(())
    }

    pub(crate) fn add_ssh(&mut self, profile: SavedSshEndpoint) -> Result<(), String> {
        self.ssh.push(profile);
        Ok(())
    }

    pub(crate) fn rename_ssh(&mut self, _id: &ProfileId, _label: String) -> Result<bool, String> {
        Ok(false)
    }

    pub(crate) fn remove_ssh(&mut self, id: &ProfileId) -> bool {
        let before = self.ssh.len();
        self.ssh.retain(|profile| &profile.id != id);
        before != self.ssh.len()
    }

    pub(crate) fn select_local(&mut self) {
        self.selected_profile = None;
    }

    pub(crate) fn select_endpoint(&mut self, endpoint_id: &super::ClientEndpointId) -> bool {
        match endpoint_id {
            super::ClientEndpointId::Local => {
                self.select_local();
                true
            }
            super::ClientEndpointId::Ssh(id) => self.select_ssh(id),
        }
    }

    pub(crate) fn select_ssh(&mut self, id: &ProfileId) -> bool {
        if self.ssh.iter().any(|p| &p.id == id && p.enabled) {
            self.selected_profile = Some(id.clone());
            true
        } else {
            false
        }
    }

    pub(crate) fn has_enabled_ssh(&self) -> bool {
        self.ssh.iter().any(|profile| profile.enabled)
    }

    pub(crate) fn contains_enabled_target_session(&self, _target: &str, _session: &str) -> bool {
        false
    }

    pub(crate) fn set_enabled(&mut self, _id: &ProfileId, _enabled: bool) -> bool {
        false
    }

    pub(crate) fn catalog_path() -> PathBuf {
        crate::config::config_path().with_file_name("endpoints.json")
    }
}
