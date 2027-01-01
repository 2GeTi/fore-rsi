//! Local-only endpoint catalog (remote SSH machine profiles are disabled in ForeRSI).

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

#[cfg(test)]
impl SavedSshEndpoint {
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

impl EndpointCatalog {
    pub(crate) fn load() -> Result<Self, String> {
        Ok(Self::default())
    }

    pub(crate) fn store_selection(&self) -> Result<(), String> {
        Ok(())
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
}
