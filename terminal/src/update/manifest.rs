//! Hosted Stable/Preview update manifests, Homebrew formula parsing, and release selection.

use std::collections::BTreeMap;

use serde::{Deserialize, Deserializer};

use super::Version;

const STABLE_UPDATE_MANIFEST_URL: &str = "https://herdr.dev/latest.json";
const PREVIEW_UPDATE_MANIFEST_URL: &str = "https://herdr.dev/preview.json";
const HOMEBREW_FORMULA_API_URL: &str = "https://formulae.brew.sh/api/formula/herdr.json";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum UpdateChannel {
    Stable,
    Preview,
}

impl UpdateChannel {
    pub(super) fn configured() -> Self {
        match crate::config::Config::load().config.update.channel {
            crate::config::UpdateChannelConfig::Stable => Self::Stable,
            crate::config::UpdateChannelConfig::Preview => Self::Preview,
        }
    }

    pub(super) fn as_str(self) -> &'static str {
        match self {
            Self::Stable => "stable",
            Self::Preview => "preview",
        }
    }
}

/// Information about an available update.
#[derive(Debug, Clone)]
pub(super) struct ReleaseInfo {
    pub(super) version: Version,
    pub(super) identity: String,
    pub(super) channel: UpdateChannel,
    pub(super) build_id: Option<String>,
    pub(super) commit: Option<String>,
    #[cfg(not(windows))]
    pub(super) target_protocol: Option<u32>,
    #[cfg(not(windows))]
    pub(super) target_endpoint_generation: Option<u32>,
    pub(super) download_url: String,
    pub(super) sha256: Option<String>,
    #[cfg(windows)]
    pub(super) package_format: String,
    pub(super) notes_body: String,
}

impl ReleaseInfo {
    pub(super) fn label(&self) -> &str {
        &self.identity
    }
}

#[derive(Debug, Clone)]
pub(super) struct AssetRef {
    pub(super) url: String,
    pub(super) sha256: Option<String>,
    #[cfg(windows)]
    pub(super) format: Option<String>,
}

impl<'de> Deserialize<'de> for AssetRef {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = serde_json::Value::deserialize(deserializer)?;
        match value {
            serde_json::Value::String(url) if !url.trim().is_empty() => Ok(Self {
                url: url.trim().to_string(),
                sha256: None,
                #[cfg(windows)]
                format: None,
            }),
            serde_json::Value::Object(mut object) => {
                let url = object
                    .remove("url")
                    .and_then(|value| value.as_str().map(str::to_string))
                    .ok_or_else(|| serde::de::Error::custom("asset object is missing url"))?;
                let sha256 = object
                    .remove("sha256")
                    .and_then(|value| value.as_str().map(str::to_string));
                #[cfg(windows)]
                let format = object
                    .remove("format")
                    .and_then(|value| value.as_str().map(str::to_string));
                if url.trim().is_empty() {
                    return Err(serde::de::Error::custom("asset url must not be empty"));
                }
                Ok(Self {
                    url: url.trim().to_string(),
                    sha256: sha256.filter(|value| !value.trim().is_empty()),
                    #[cfg(windows)]
                    format: format.filter(|value| !value.trim().is_empty()),
                })
            }
            _ => Err(serde::de::Error::custom(
                "asset must be a URL string or object with url",
            )),
        }
    }
}

#[cfg(windows)]
impl AssetRef {
    fn package_format(&self) -> Result<String, String> {
        let format = self
            .format
            .clone()
            .unwrap_or_else(|| {
                if self.url.to_ascii_lowercase().ends_with(".zip") {
                    "zip"
                } else {
                    "exe"
                }
                .into()
            })
            .to_ascii_lowercase();
        match format.as_str() {
            "zip" | "exe" => Ok(format),
            _ => Err(format!(
                "update manifest asset has unsupported format '{format}'"
            )),
        }
    }
}

#[derive(Deserialize)]
pub(super) struct UpdateManifest {
    pub(super) version: String,
    #[cfg(not(windows))]
    pub(super) endpoint_generation: Option<u32>,
    /// Thin-client protocol spoken by this release, when advertised by the manifest.
    #[cfg(not(windows))]
    pub(super) protocol: Option<u32>,
    pub(super) notes: String,
    pub(super) assets: BTreeMap<String, AssetRef>,
    #[serde(default)]
    pub(super) sha256: BTreeMap<String, String>,
    pub(super) announcement: Option<serde_json::Value>,
    #[serde(default, deserialize_with = "deserialize_manifest_releases")]
    pub(super) releases: BTreeMap<String, serde_json::Value>,
}

#[derive(Deserialize)]
pub(super) struct ManifestReleaseMetadata {
    pub(super) notes: String,
    pub(super) announcement: Option<serde_json::Value>,
}

#[derive(Deserialize)]
pub(super) struct PreviewManifest {
    pub(super) channel: String,
    pub(super) base_version: String,
    pub(super) build_id: String,
    pub(super) commit: String,
    pub(super) built_at: String,
    pub(super) protocol: u32,
    pub(super) endpoint_generation: Option<u32>,
    pub(super) notes: String,
    pub(super) assets: BTreeMap<String, AssetRef>,
    #[serde(default)]
    pub(super) builds: BTreeMap<String, PreviewBuildMetadata>,
}

#[derive(Deserialize)]
pub(super) struct PreviewBuildMetadata {
    base_version: String,
    commit: String,
    built_at: String,
    protocol: u32,
    endpoint_generation: Option<u32>,
    assets: BTreeMap<String, AssetRef>,
}

#[derive(Deserialize)]
struct HomebrewFormula {
    versions: HomebrewFormulaVersions,
}

#[derive(Deserialize)]
struct HomebrewFormulaVersions {
    stable: String,
}

impl UpdateManifest {
    #[cfg(all(test, unix))]
    pub(super) fn download_url_for(&self, os: &str, arch: &str) -> Option<String> {
        self.assets
            .get(&format!("{os}-{arch}"))
            .map(|asset| asset.url.clone())
    }

    pub(super) fn metadata_for_version(
        &self,
        version: &Version,
    ) -> Option<ManifestReleaseMetadata> {
        let version = version.to_string();
        if self.version.trim_start_matches('v') == version {
            return Some(ManifestReleaseMetadata {
                notes: self.notes.clone(),
                announcement: self.announcement.clone(),
            });
        }

        self.releases.get(&version).and_then(|release| {
            let metadata =
                serde_json::from_value::<ManifestReleaseMetadata>(release.clone()).ok()?;
            (!metadata.notes_body().is_empty()).then_some(metadata)
        })
    }
}

impl ManifestReleaseMetadata {
    pub(super) fn notes_body(&self) -> String {
        self.notes.trim().to_string()
    }
}

// ---------------------------------------------------------------------------
// Hosted manifest fetching and release comparison
// ---------------------------------------------------------------------------

/// Check the hosted update manifests for the latest release. Returns release info if newer.
pub(super) fn check_latest() -> Result<Option<ReleaseInfo>, String> {
    let manifest = fetch_update_manifest()?;
    let preview = if UpdateChannel::configured() == UpdateChannel::Preview {
        Some(fetch_preview_manifest()?)
    } else {
        None
    };
    let release = release_info_from_manifests(
        &manifest,
        preview.as_ref(),
        &Version::current(),
        crate::build_info::is_preview(),
        crate::build_info::build_id(),
    )?;
    if let Some(release) = release
        .as_ref()
        .filter(|release| release.channel == UpdateChannel::Stable)
    {
        if let Some(metadata) = manifest.metadata_for_version(&release.version) {
            handle_manifest_announcement(
                &release.version.to_string(),
                metadata.announcement.as_ref(),
            );
        }
    }
    Ok(release)
}

pub(super) fn check_homebrew_latest() -> Result<Option<Version>, String> {
    let current = Version::current();

    let output = crate::noninteractive_process::curl_command()
        .args([
            "-sfL",
            "--retry",
            "2",
            "--connect-timeout",
            "5",
            "--max-time",
            "10",
            HOMEBREW_FORMULA_API_URL,
        ])
        .output()
        .map_err(|e| format!("curl failed: {e}"))?;

    if !output.status.success() {
        return Err("failed to fetch Homebrew formula JSON".into());
    }

    homebrew_update_from_formula_json(&output.stdout, &current)
}

pub(super) fn homebrew_release_notes_body(version: &Version) -> String {
    let manifest = fetch_update_manifest().ok();
    homebrew_release_notes_body_from_manifest(version, manifest.as_ref())
}

pub(super) fn homebrew_release_notes_body_from_manifest(
    version: &Version,
    manifest: Option<&UpdateManifest>,
) -> String {
    if let Some(metadata) = manifest.and_then(|manifest| manifest.metadata_for_version(version)) {
        let notes_body = metadata.notes_body();
        if !notes_body.is_empty() {
            handle_manifest_announcement(&version.to_string(), metadata.announcement.as_ref());
            return notes_body;
        }
    }

    format!("### Changed\n- v{version} is available through Homebrew.")
}

pub(super) fn release_info_from_manifests(
    stable: &UpdateManifest,
    preview: Option<&PreviewManifest>,
    current: &Version,
    installed_is_preview: bool,
    installed_build_id: Option<&str>,
) -> Result<Option<ReleaseInfo>, String> {
    if let Some(preview) = preview {
        let stable_version = Version::parse(&stable.version)
            .ok_or_else(|| format!("invalid version in update manifest: {}", stable.version))?;
        let preview_base = Version::parse(&preview.base_version).ok_or_else(|| {
            format!(
                "invalid base_version in preview manifest: {}",
                preview.base_version
            )
        })?;
        let (os, arch) = platform_target();
        // A preview is development after its base release; stable supersedes older bases.
        if stable_version > preview_base && stable.assets.contains_key(&format!("{os}-{arch}")) {
            if stable_version <= *current {
                return Ok(None);
            }
        } else {
            if preview_base < *current {
                return Ok(None);
            }
            return release_info_from_preview_manifest(
                preview,
                installed_build_id.filter(|_| installed_is_preview),
            );
        }
    }

    if first_windows_stable_is_pending(stable, cfg!(windows), installed_is_preview) {
        tracing::info!("waiting for the first stable Windows release");
        return Ok(None);
    }
    release_info_from_manifest(stable, current, installed_is_preview)
}

pub(super) fn release_info_from_manifest(
    manifest: &UpdateManifest,
    current: &Version,
    installed_is_preview: bool,
) -> Result<Option<ReleaseInfo>, String> {
    let latest = Version::parse(&manifest.version)
        .ok_or_else(|| format!("invalid version in update manifest: {}", manifest.version))?;

    if !stable_channel_should_install(&latest, current, installed_is_preview) {
        return Ok(None); // up to date
    }

    let metadata = manifest
        .metadata_for_version(&latest)
        .ok_or_else(|| format!("missing release metadata for v{latest}"))?;
    let notes_body = metadata.notes_body();
    if notes_body.is_empty() {
        return Err("update manifest notes are empty".into());
    }

    let (os, arch) = platform_target();
    let asset_key = format!("{os}-{arch}");
    let asset = manifest
        .assets
        .get(&asset_key)
        .ok_or_else(|| format!("no binary for {asset_key} in update manifest"))?;
    let download_url = asset.url.clone();
    let sha256 = asset
        .sha256
        .clone()
        .or_else(|| manifest.sha256.get(&asset_key).cloned())
        .ok_or_else(|| {
            format!("update manifest asset {asset_key} is missing a SHA-256 checksum")
        })?;

    Ok(Some(ReleaseInfo {
        identity: latest.to_string(),
        version: latest,
        channel: UpdateChannel::Stable,
        build_id: None,
        commit: None,
        #[cfg(not(windows))]
        target_protocol: manifest.protocol,
        #[cfg(not(windows))]
        target_endpoint_generation: manifest.endpoint_generation,
        download_url,
        sha256: Some(sha256),
        #[cfg(windows)]
        package_format: asset.package_format()?,
        notes_body,
    }))
}

pub(super) fn release_info_from_preview_manifest(
    manifest: &PreviewManifest,
    installed_preview_build_id: Option<&str>,
) -> Result<Option<ReleaseInfo>, String> {
    if manifest.channel != "preview" {
        return Err(format!(
            "invalid preview manifest channel: {}",
            manifest.channel
        ));
    }
    let build_id = manifest.build_id.trim();
    if build_id.is_empty() {
        return Err("preview manifest build_id is empty".into());
    }
    if installed_preview_build_id.is_some_and(|current| current == build_id) {
        return Ok(None);
    }

    let version = Version::parse(&manifest.base_version).ok_or_else(|| {
        format!(
            "invalid base_version in preview manifest: {}",
            manifest.base_version
        )
    })?;
    let notes_body = manifest.notes.trim().to_string();
    if notes_body.is_empty() {
        return Err("preview manifest notes are empty".into());
    }
    let (os, arch) = platform_target();
    let asset_key = format!("{os}-{arch}");
    if let Some(archived) = manifest.builds.get(build_id) {
        if archived.base_version != manifest.base_version
            || archived.commit != manifest.commit
            || archived.built_at != manifest.built_at
            || archived.protocol != manifest.protocol
            || archived.endpoint_generation != manifest.endpoint_generation
        {
            tracing::warn!(
                build_id,
                "preview manifest archived build metadata differs from top-level metadata"
            );
        }
    }
    let asset = manifest
        .assets
        .get(&asset_key)
        .or_else(|| {
            manifest
                .builds
                .get(build_id)
                .and_then(|build| build.assets.get(&asset_key))
        })
        .ok_or_else(|| format!("no binary for {asset_key} in preview manifest"))?;
    let download_url = asset.url.clone();

    Ok(Some(ReleaseInfo {
        identity: preview_display_version(&manifest.base_version, build_id),
        version,
        channel: UpdateChannel::Preview,
        build_id: Some(build_id.to_string()),
        commit: Some(manifest.commit.clone()),
        #[cfg(not(windows))]
        target_protocol: Some(manifest.protocol),
        #[cfg(not(windows))]
        target_endpoint_generation: manifest.endpoint_generation,
        download_url,
        sha256: asset.sha256.clone(),
        #[cfg(windows)]
        package_format: asset.package_format()?,
        notes_body,
    }))
}

pub(super) fn stable_channel_should_install(
    latest: &Version,
    current: &Version,
    installed_is_preview: bool,
) -> bool {
    installed_is_preview || latest > current
}

pub(super) fn first_windows_stable_is_pending(
    manifest: &UpdateManifest,
    is_windows: bool,
    installed_is_preview: bool,
) -> bool {
    is_windows && installed_is_preview && !manifest.assets.contains_key("windows-x86_64")
}

pub(super) fn parse_homebrew_formula_stable_version(input: &[u8]) -> Result<Version, String> {
    let formula: HomebrewFormula = serde_json::from_slice(input)
        .map_err(|e| format!("failed to parse Homebrew formula JSON: {e}"))?;
    Version::parse(&formula.versions.stable).ok_or_else(|| {
        format!(
            "invalid stable version in Homebrew formula JSON: {}",
            formula.versions.stable
        )
    })
}

pub(super) fn homebrew_update_from_formula_json(
    input: &[u8],
    current: &Version,
) -> Result<Option<Version>, String> {
    let latest = parse_homebrew_formula_stable_version(input)?;
    if &latest <= current {
        return Ok(None);
    }

    Ok(Some(latest))
}

pub(super) fn handle_manifest_announcement(version: &str, value: Option<&serde_json::Value>) {
    let announcement = match value {
        Some(value) => match serde_json::from_value::<
            crate::product_announcements::ManifestAnnouncement,
        >(value.clone())
        {
            Ok(announcement) => Some(announcement),
            Err(err) => {
                tracing::warn!("skipping invalid product announcement in update manifest: {err}");
                None
            }
        },
        None => None,
    };

    if let Err(err) =
        crate::product_announcements::save_manifest_announcement(version, announcement.as_ref())
    {
        tracing::warn!("failed to save product announcement: {err}");
    }
}

pub(super) fn platform_target() -> (&'static str, &'static str) {
    let os = if cfg!(target_os = "linux") {
        "linux"
    } else if cfg!(target_os = "macos") {
        "macos"
    } else if cfg!(target_os = "windows") {
        "windows"
    } else {
        "unknown"
    };

    let arch = if cfg!(target_arch = "x86_64") {
        "x86_64"
    } else if cfg!(target_arch = "aarch64") {
        "aarch64"
    } else {
        "unknown"
    };

    (os, arch)
}

fn fetch_update_manifest() -> Result<UpdateManifest, String> {
    fetch_json_manifest(STABLE_UPDATE_MANIFEST_URL)
}

fn fetch_preview_manifest() -> Result<PreviewManifest, String> {
    fetch_json_manifest(PREVIEW_UPDATE_MANIFEST_URL)
}

fn fetch_json_manifest<T>(url: &str) -> Result<T, String>
where
    T: serde::de::DeserializeOwned,
{
    let output = crate::noninteractive_process::curl_command()
        .args([
            "-sfL",
            "--retry",
            "3",
            "--connect-timeout",
            "10",
            "--max-time",
            "20",
            url,
        ])
        .output()
        .map_err(|e| format!("curl failed: {e}"))?;

    if !output.status.success() {
        return Err("failed to fetch update manifest".into());
    }

    serde_json::from_slice(&output.stdout)
        .map_err(|e| format!("failed to parse update manifest JSON: {e}"))
}

fn deserialize_manifest_releases<'de, D>(
    deserializer: D,
) -> Result<BTreeMap<String, serde_json::Value>, D::Error>
where
    D: Deserializer<'de>,
{
    let value = Option::<serde_json::Value>::deserialize(deserializer)?;
    Ok(match value {
        Some(serde_json::Value::Object(object)) => object.into_iter().collect(),
        _ => BTreeMap::new(),
    })
}

fn preview_display_version(base_version: &str, build_id: &str) -> String {
    format!(
        "{}-preview.{}",
        base_version.trim_start_matches('v'),
        build_id
    )
}
