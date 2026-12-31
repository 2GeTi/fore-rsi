//! Offline manifest version type and disabled remote-update boundary.
//!
//! ForeRSI ships its four harness detection manifests (`pi`, `claude`, `codex`, `agy`)
//! directly inside the binary and never contacts `herdr.dev` at runtime.

use std::{cmp::Ordering, collections::BTreeMap, fmt, path::PathBuf};

use serde::{Deserialize, Serialize};

use super::Agent;

pub(crate) const MANIFEST_ENGINE_VERSION: u32 = 3;

#[derive(Debug, Clone)]
pub(crate) struct ManifestVersion(String);

impl ManifestVersion {
    pub(crate) fn parse(value: &str) -> Result<Self, String> {
        let trimmed = value.trim();
        if trimmed.is_empty() {
            return Err("version must not be empty".to_string());
        }
        for segment in trimmed.split('.') {
            if segment.is_empty() {
                return Err(format!("version {trimmed:?} contains an empty segment"));
            }
            if !segment.chars().all(|ch| ch.is_ascii_digit()) {
                return Err(format!("version {trimmed:?} must be dotted numeric"));
            }
            segment
                .parse::<u64>()
                .map_err(|_| format!("version {trimmed:?} contains an oversized segment"))?;
        }
        Ok(Self(trimmed.to_string()))
    }
}

impl fmt::Display for ManifestVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl<'de> Deserialize<'de> for ManifestVersion {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let value = String::deserialize(deserializer)?;
        Self::parse(&value).map_err(serde::de::Error::custom)
    }
}

impl Serialize for ManifestVersion {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        serializer.serialize_str(&self.0)
    }
}

impl Ord for ManifestVersion {
    fn cmp(&self, other: &Self) -> Ordering {
        let mut left = self.0.split('.');
        let mut right = other.0.split('.');
        loop {
            match (left.next(), right.next()) {
                (Some(left), Some(right)) => {
                    let l = left.parse::<u64>().unwrap_or(0);
                    let r = right.parse::<u64>().unwrap_or(0);
                    match l.cmp(&r) {
                        Ordering::Equal => {}
                        ordering => return ordering,
                    }
                }
                (Some(left), None) => {
                    if left.parse::<u64>().unwrap_or(0) != 0 {
                        return Ordering::Greater;
                    }
                }
                (None, Some(right)) => {
                    if right.parse::<u64>().unwrap_or(0) != 0 {
                        return Ordering::Less;
                    }
                }
                (None, None) => return Ordering::Equal,
            }
        }
    }
}

impl PartialOrd for ManifestVersion {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for ManifestVersion {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for ManifestVersion {}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub(crate) struct ManifestUpdateStatus {
    #[serde(default)]
    pub last_check_unix: Option<u64>,
    #[serde(default)]
    pub last_result: Option<String>,
    #[serde(default)]
    pub last_error: Option<String>,
    #[serde(default)]
    pub agents: BTreeMap<String, AgentRemoteStatus>,
}

impl ManifestUpdateStatus {
    pub(crate) fn agent_status(&self, agent: Agent) -> Option<AgentRemoteStatus> {
        self.agents.get(super::agent_label(agent)).cloned()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub(crate) struct AgentRemoteStatus {
    #[serde(default)]
    pub last_checked_unix: Option<u64>,
    #[serde(default)]
    pub last_result: String,
    #[serde(default)]
    pub last_error: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ManifestUpdateCommit {
    pub agent: Agent,
    pub version: ManifestVersion,
}

pub(crate) fn remote_manifest_path(_agent: Agent) -> PathBuf {
    PathBuf::new()
}

pub(crate) fn load_status() -> ManifestUpdateStatus {
    ManifestUpdateStatus::default()
}

pub(crate) fn check_and_update() -> Result<Vec<ManifestUpdateCommit>, String> {
    Ok(Vec::new())
}

pub(crate) fn auto_update(
    _event_tx: tokio::sync::mpsc::Sender<crate::events::AppEvent>,
) -> std::io::Result<()> {
    Ok(())
}
