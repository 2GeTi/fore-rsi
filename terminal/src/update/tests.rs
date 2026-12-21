use std::fs;

use super::install::*;
use super::manifest::*;
use super::*;

mod channel_tests {
    use super::*;

    fn manifests() -> (UpdateManifest, PreviewManifest) {
        let (os, arch) = platform_target();
        let asset_key = format!("{os}-{arch}");
        let stable = serde_json::from_value(serde_json::json!({
            "version": "0.9.5",
            "notes": "stable notes",
            "protocol": 22,
            "endpoint_generation": 1,
            "assets": { (asset_key.clone()): {
                "url": "https://example.com/stable.zip",
                "sha256": "stable-checksum",
                "format": "zip"
            }}
        }))
        .unwrap();
        let preview = serde_json::from_value(serde_json::json!({
            "channel": "preview",
            "base_version": "0.9.4",
            "build_id": "active-preview",
            "commit": "preview-commit",
            "built_at": "2026-10-14T15:27:19Z",
            "protocol": 23,
            "endpoint_generation": 1,
            "notes": "preview notes",
            "assets": { (asset_key): {
                "url": "https://example.com/preview.zip",
                "sha256": "preview-checksum",
                "format": "zip"
            }}
        }))
        .unwrap();
        (stable, preview)
    }

    #[test]
    fn preview_channel_reconciles_releases_without_downgrading_or_reinstalling() {
        use UpdateChannel::{Preview, Stable};

        for (current, installed_build, stable_version, preview_base, expected) in [
            (
                "0.9.4",
                Some("active-preview"),
                "0.9.5",
                "0.9.4",
                Some(Stable),
            ),
            ("0.9.4", None, "0.9.5", "0.9.4", Some(Stable)),
            ("0.9.5", None, "0.9.5", "0.9.4", None),
            ("0.9.5", None, "0.9.5", "0.9.5", Some(Preview)),
            ("0.9.5", Some("active-preview"), "0.9.5", "0.9.5", None),
            (
                "0.9.5",
                Some("older-preview"),
                "0.9.5",
                "0.9.5",
                Some(Preview),
            ),
            (
                "0.9.5",
                Some("older-preview"),
                "0.9.5",
                "0.9.6",
                Some(Preview),
            ),
            ("0.9.6", Some("older-preview"), "0.9.5", "0.9.4", None),
            ("0.9.6", Some("older-preview"), "0.9.4", "0.9.5", None),
            ("0.9.6", None, "0.9.5", "0.9.4", None),
            ("0.9.5", Some("older-preview"), "0.9.5", "0.9.4", None),
        ] {
            let (mut stable, mut preview) = manifests();
            stable.version = stable_version.into();
            preview.base_version = preview_base.into();
            let release = release_info_from_manifests(
                &stable,
                Some(&preview),
                &Version::parse(current).unwrap(),
                installed_build.is_some(),
                installed_build,
            )
            .unwrap();
            assert_eq!(
                release.as_ref().map(|release| release.channel),
                expected,
                "installed {current}/{installed_build:?}, stable {stable_version}, preview {preview_base}"
            );
            if let Some(release) = release {
                let source = release.channel.as_str();
                assert_eq!(
                    release.download_url,
                    format!("https://example.com/{source}.zip")
                );
                assert_eq!(release.notes_body, format!("{source} notes"));
                assert_eq!(release.sha256, Some(format!("{source}-checksum")));
                #[cfg(not(windows))]
                assert_eq!(
                    release.target_protocol,
                    Some(if source == "stable" { 22 } else { 23 })
                );
            }
        }
    }

    #[test]
    fn preview_channel_validates_assets_only_for_the_selected_release() {
        let (mut stable, mut preview) = manifests();
        let current = Version::parse("0.9.4").unwrap();
        let preview_assets = std::mem::take(&mut preview.assets);
        let release = release_info_from_manifests(
            &stable,
            Some(&preview),
            &current,
            true,
            Some("active-preview"),
        )
        .unwrap()
        .expect("stable supersedes the installed preview even without preview assets");
        assert_eq!(release.channel, UpdateChannel::Stable);

        stable.assets.clear();
        preview.assets = preview_assets;
        let release = release_info_from_manifests(
            &stable,
            Some(&preview),
            &current,
            true,
            Some("older-preview"),
        )
        .unwrap()
        .expect("preview remains available when stable has no platform asset");
        assert_eq!(release.channel, UpdateChannel::Preview);
    }

    #[test]
    fn explicit_stable_channel_still_allows_returning_from_a_newer_preview() {
        let (stable, _) = manifests();
        let release = release_info_from_manifests(
            &stable,
            None,
            &Version::parse("0.9.6").unwrap(),
            true,
            Some("newer-preview"),
        )
        .unwrap()
        .expect("explicit stable selection permits a downgrade");
        assert_eq!(release.identity, "0.9.5");
        assert_eq!(release.channel, UpdateChannel::Stable);
    }

    #[test]
    fn stable_fallback_persists_an_implicit_preview_preference() {
        let dir = std::env::temp_dir().join(format!(
            "herdr-preview-channel-install-{}",
            std::process::id()
        ));
        let path = dir.join("config.toml");
        for original in [
            None,
            Some("# keep settings\n[update]\nversion_check = false\n"),
            Some("# keep settings\n[update] # updates\nversion_check = false\n"),
            Some("# keep settings\n[\"update\"] # updates\nversion_check = false\n"),
            Some("# keep settings\nupdate = { version_check = false }\n"),
            Some("# keep settings\nupdate.version_check = false\n"),
            Some("# keep settings\n[update] # updates\nversion_check = false\n'channel' = 'preview' # keep\n"),
        ] {
            if let Some(original) = original {
                fs::write(&path, original).unwrap();
            }
            preserve_preview_channel_for_install(
                &path,
                UpdateChannel::Preview,
                UpdateChannel::Stable,
            )
            .unwrap();
            let written = fs::read_to_string(&path).unwrap();
            let config: crate::config::Config = toml::from_str(&written).unwrap();
            assert_eq!(
                config.update.channel,
                crate::config::UpdateChannelConfig::Preview
            );
            if original.is_some() {
                assert!(!config.update.version_check);
                assert!(written.starts_with("# keep settings\n"));
            }
            if original.is_some_and(|original| original.contains("'channel'")) {
                assert_eq!(written, original.unwrap());
            }
        }
        for original in ["[update", "update = 1\n"] {
            fs::write(&path, original).unwrap();
            assert!(preserve_preview_channel_for_install(
                &path,
                UpdateChannel::Preview,
                UpdateChannel::Stable,
            )
            .is_err());
            assert_eq!(fs::read_to_string(&path).unwrap(), original);
        }
        fs::remove_file(&path).unwrap();
        preserve_preview_channel_for_install(&path, UpdateChannel::Stable, UpdateChannel::Stable)
            .unwrap();
        assert!(
            !path.exists(),
            "stable updates must not create a preview preference"
        );
        fs::remove_dir(&dir).unwrap();
    }
}

#[cfg(unix)]
mod unix_tests {
    use super::super::server_handoff::*;
    use super::*;
    use serde::Deserialize;
    use std::collections::BTreeMap;
    use std::io::{self, BufRead, BufReader, IsTerminal, Write};
    use std::os::unix::net::UnixListener;
    use std::path::{Path, PathBuf};
    use std::sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex, OnceLock,
    };
    use std::thread;
    use std::time::Duration;

    fn saved_machine(
        label: &str,
        target: &str,
        enabled: bool,
    ) -> crate::client::endpoint::SavedSshEndpoint {
        let mut profile =
            crate::client::endpoint::SavedSshEndpoint::new(label, target, "default").unwrap();
        profile.enabled = enabled;
        profile
    }

    #[test]
    fn saved_machine_notice_lists_enabled_machines_once_per_target() {
        let profiles = [
            saved_machine("rohan", "rohan", true),
            saved_machine("rohan/agents", "rohan", true),
            saved_machine("off", "offbox", false),
            saved_machine("workbox", "dev@workbox", true),
        ];

        assert_eq!(
            saved_machine_update_notice_lines(&profiles),
            [
                "",
                "your SSH machines run their own herdr and may be older:",
                "  rohan",
                "  workbox",
                "run `herdr update` on each one. it will tell you what to restart there.",
            ]
        );
    }

    #[test]
    fn saved_machine_notice_is_empty_without_enabled_machines() {
        assert!(saved_machine_update_notice_lines(&[]).is_empty());
        assert!(
            saved_machine_update_notice_lines(&[saved_machine("off", "offbox", false)]).is_empty()
        );
    }

    #[test]
    fn kept_server_notice_names_the_session_restart_commands() {
        let default = KeptServer {
            label: "default",
            version: "0.9.1",
            stop_command: "herdr server stop",
            attach_command: Some("herdr"),
        };
        assert_eq!(
            kept_server_notice_lines(&[default], "0.10.0"),
            [
                "",
                "your running server is still v0.9.1. run `herdr` to reconnect; everything keeps working.",
                "server fixes in v0.10.0 apply only after it restarts.",
                "when your agents are idle, run `herdr server stop`, then `herdr`.",
                "this closes running panes and their agents.",
            ]
        );

        let work = KeptServer {
            label: "work",
            version: "0.9.0",
            stop_command: "herdr session stop work",
            attach_command: Some("herdr session attach work"),
        };
        let default = KeptServer {
            label: "default",
            version: "0.9.1",
            stop_command: "herdr server stop",
            attach_command: Some("herdr"),
        };
        assert_eq!(
            kept_server_notice_lines(&[default, work], "0.10.0"),
            [
                "",
                "your running servers are still older. reconnect as usual; everything keeps working.",
                "server fixes in v0.10.0 apply only after each one restarts:",
                "  default  v0.9.1  `herdr server stop`, then `herdr`",
                "  work     v0.9.0  `herdr session stop work`, then `herdr session attach work`",
                "restart one when its agents are idle. this closes its panes and their agents.",
            ]
        );
        assert!(kept_server_notice_lines(&[], "0.10.0").is_empty());

        let socket_override = KeptServer {
            label: "/tmp/herdr.sock",
            version: "0.9.1",
            stop_command: "herdr server stop",
            attach_command: None,
        };
        let lines = kept_server_notice_lines(&[socket_override], "0.10.0");
        assert_eq!(
            lines[3],
            "when your agents are idle, run `herdr server stop`, then herdr with the same socket override."
        );
    }

    fn env_lock() -> &'static Mutex<()> {
        static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
        LOCK.get_or_init(|| Mutex::new(()))
    }

    fn unique_test_socket_path(name: &str) -> std::path::PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::path::PathBuf::from(format!(
            "/tmp/hu-{name}-{}-{nanos}.sock",
            std::process::id()
        ))
    }

    fn spawn_accept_loop(path: &Path) -> (Arc<AtomicBool>, thread::JoinHandle<()>) {
        let listener = UnixListener::bind(path).unwrap();
        listener.set_nonblocking(true).unwrap();
        let running = Arc::new(AtomicBool::new(true));
        let running_thread = Arc::clone(&running);
        let handle = thread::spawn(move || {
            while running_thread.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((_stream, _)) => {}
                    Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(10));
                    }
                    Err(_) => break,
                }
            }
        });
        (running, handle)
    }

    fn spawn_status_server_once(
        path: &Path,
        version: &str,
        protocol: u32,
    ) -> thread::JoinHandle<()> {
        let listener = UnixListener::bind(path).unwrap();
        let version = version.to_string();
        thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut request = String::new();
            BufReader::new(stream.try_clone().unwrap())
                .read_line(&mut request)
                .unwrap();
            assert!(request.contains("\"method\":\"ping\""));
            let response = format!(
                r#"{{"id":"runtime:status","result":{{"type":"pong","version":"{version}","protocol":{protocol},"capabilities":{{"live_handoff":true}}}}}}"#
            );
            stream.write_all(response.as_bytes()).unwrap();
            stream.write_all(b"\n").unwrap();
            stream.flush().unwrap();
        })
    }

    fn fake_release(version: &str, target_protocol: Option<u32>) -> ReleaseInfo {
        ReleaseInfo {
            version: Version::parse(version).unwrap(),
            identity: version.to_string(),
            channel: UpdateChannel::Stable,
            build_id: None,
            commit: None,
            target_protocol,
            target_endpoint_generation: Some(
                crate::protocol::endpoint::ENDPOINT_PROTOCOL_GENERATION,
            ),
            download_url: "https://example.com/herdr".to_string(),
            sha256: None,
            notes_body: "### Changed\n- One".to_string(),
        }
    }

    fn set_test_config_home(name: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let short_name: String = name.chars().take(4).collect();
        let dir = PathBuf::from(format!(
            "/tmp/hu-{short_name}-{}-{nanos}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        std::env::set_var("XDG_CONFIG_HOME", &dir);
        dir
    }

    #[test]
    fn parse_version_basic() {
        assert_eq!(
            Version::parse("1.2.3"),
            Some(Version {
                major: 1,
                minor: 2,
                patch: 3
            })
        );
    }

    #[test]
    fn parse_version_with_v_prefix() {
        assert_eq!(
            Version::parse("v0.1.0"),
            Some(Version {
                major: 0,
                minor: 1,
                patch: 0
            })
        );
    }

    #[test]
    fn parse_version_invalid() {
        assert_eq!(Version::parse("1.2"), None);
        assert_eq!(Version::parse("abc"), None);
        assert_eq!(Version::parse(""), None);
    }

    #[test]
    fn homebrew_cellar_path_is_detected() {
        let path = Path::new("/opt/homebrew/Cellar/herdr/0.5.9/bin/herdr");

        assert!(is_homebrew_managed_exe_path(path));
        assert_eq!(
            homebrew_cellar_keg_root(path).unwrap(),
            PathBuf::from("/opt/homebrew/Cellar/herdr/0.5.9")
        );
    }

    #[test]
    fn homebrew_linux_cellar_path_is_detected() {
        let path = Path::new("/home/linuxbrew/.linuxbrew/Cellar/herdr/0.5.9/bin/herdr");

        assert!(is_homebrew_managed_exe_path(path));
    }

    #[test]
    fn homebrew_opt_path_requires_canonicalized_cellar_target() {
        let path = Path::new("/opt/homebrew/opt/herdr/bin/herdr");

        assert!(!is_homebrew_managed_exe_path(path));
    }

    #[test]
    fn non_homebrew_path_is_not_detected() {
        let path = Path::new("/usr/local/bin/herdr");

        assert!(!is_homebrew_managed_exe_path(path));
    }

    #[test]
    fn mise_install_path_is_detected() {
        let path = Path::new("/home/user/.local/share/mise/installs/herdr/0.6.6/bin/herdr");

        assert!(is_mise_managed_exe_path(path));
        assert_eq!(
            mise_install_root(path).unwrap(),
            PathBuf::from("/home/user/.local/share/mise/installs/herdr/0.6.6")
        );
    }

    #[test]
    fn mise_alias_install_path_is_detected() {
        let path = Path::new("/home/user/.local/share/mise/installs/herdr/latest/bin/herdr");

        assert!(is_mise_managed_exe_path(path));
    }

    #[test]
    fn mise_custom_installs_dir_path_is_detected() {
        let path = Path::new("/opt/mise-tools/installs/herdr/0.6.6/bin/herdr");

        assert!(is_mise_managed_exe_path(path));
    }

    #[test]
    fn mise_configured_installs_dir_path_is_detected() {
        let _guard = env_lock().lock().unwrap();
        let previous = std::env::var_os(MISE_INSTALLS_DIR_ENV);
        std::env::set_var(MISE_INSTALLS_DIR_ENV, "/opt/mise-tools");
        let path = Path::new("/opt/mise-tools/herdr/0.6.6/bin/herdr");

        assert!(is_mise_managed_exe_path(path));
        assert_eq!(
            mise_install_root(path).unwrap(),
            PathBuf::from("/opt/mise-tools/herdr/0.6.6")
        );

        if let Some(previous) = previous {
            std::env::set_var(MISE_INSTALLS_DIR_ENV, previous);
        } else {
            std::env::remove_var(MISE_INSTALLS_DIR_ENV);
        }
    }

    #[test]
    fn non_mise_install_path_is_not_detected() {
        let path = Path::new("/home/user/.local/bin/herdr");

        assert!(!is_mise_managed_exe_path(path));
    }

    #[test]
    fn package_manager_path_detection_follows_homebrew_symlink() {
        #[cfg(unix)]
        {
            let root = std::env::temp_dir().join(format!(
                "herdr-homebrew-symlink-test-{}",
                std::process::id()
            ));
            let cellar_bin = root.join("Cellar/herdr/0.6.2/bin");
            let opt_bin = root.join("opt/herdr/bin");
            fs::create_dir_all(&cellar_bin).unwrap();
            fs::create_dir_all(&opt_bin).unwrap();
            let cellar_binary = cellar_bin.join("herdr");
            let opt_binary = opt_bin.join("herdr");
            fs::write(&cellar_binary, b"").unwrap();
            std::os::unix::fs::symlink(&cellar_binary, &opt_binary).unwrap();

            assert!(is_package_manager_managed_exe_path(&opt_binary));

            let _ = fs::remove_dir_all(root);
        }
    }

    #[test]
    fn package_manager_path_detection_follows_mise_symlink() {
        #[cfg(unix)]
        {
            let root = std::env::temp_dir()
                .join(format!("herdr-mise-symlink-test-{}", std::process::id()));
            let version_bin = root.join("installs/herdr/0.6.2/bin");
            let latest_bin = root.join("installs/herdr/latest/bin");
            fs::create_dir_all(&version_bin).unwrap();
            fs::create_dir_all(&latest_bin).unwrap();
            let version_binary = version_bin.join("herdr");
            let latest_binary = latest_bin.join("herdr");
            fs::write(&version_binary, b"").unwrap();
            std::os::unix::fs::symlink(&version_binary, &latest_binary).unwrap();

            assert!(is_package_manager_managed_exe_path(&latest_binary));

            let _ = fs::remove_dir_all(root);
        }
    }

    #[test]
    fn nix_store_path_is_detected() {
        let path = Path::new("/nix/store/abc123-herdr-0.6.1/bin/herdr");

        assert!(is_nix_store_exe_path(path));
        assert!(is_package_manager_managed_exe_path(path));
    }

    #[test]
    fn preview_channel_is_rejected_for_package_manager_paths() {
        let homebrew = Path::new("/opt/homebrew/Cellar/herdr/0.6.6/bin/herdr");
        let mise = Path::new("/home/user/.local/share/mise/installs/herdr/0.6.6/bin/herdr");
        let nix = Path::new("/nix/store/abc123-herdr-0.6.6/bin/herdr");
        let direct = Path::new("/home/user/.local/bin/herdr");

        assert!(preview_channel_rejection_for_exe_path(homebrew)
            .is_some_and(|message| message.contains("Homebrew")));
        assert!(preview_channel_rejection_for_exe_path(mise)
            .is_some_and(|message| message.contains("mise")));
        assert!(preview_channel_rejection_for_exe_path(nix)
            .is_some_and(|message| message.contains("Nix")));
        assert!(preview_channel_rejection_for_exe_path(direct).is_none());
    }

    #[test]
    fn non_nix_store_path_is_not_detected() {
        let path = Path::new("/usr/local/bin/herdr");

        assert!(!is_nix_store_exe_path(path));
    }

    #[test]
    fn parse_homebrew_formula_stable_version_reads_versions_stable() {
        let version = parse_homebrew_formula_stable_version(
            br#"{"versions":{"stable":"0.5.10","head":"HEAD","bottle":true}}"#,
        )
        .unwrap();

        assert_eq!(version, Version::parse("0.5.10").unwrap());
    }

    #[test]
    fn homebrew_formula_update_uses_formula_stable_not_manifest_latest() {
        let current = Version::parse("0.6.1").unwrap();
        let update = homebrew_update_from_formula_json(
            br#"{"versions":{"stable":"0.6.2","head":"HEAD","bottle":true}}"#,
            &current,
        )
        .unwrap();

        assert_eq!(update, Some(Version::parse("0.6.2").unwrap()));
    }

    #[test]
    fn homebrew_formula_update_ignores_versions_that_are_not_newer() {
        let current = Version::parse("0.6.2").unwrap();
        let update = homebrew_update_from_formula_json(
            br#"{"versions":{"stable":"0.6.2","head":"HEAD","bottle":true}}"#,
            &current,
        )
        .unwrap();

        assert_eq!(update, None);
    }

    #[test]
    fn homebrew_release_notes_use_package_manager_guidance() {
        let body =
            homebrew_release_notes_body_from_manifest(&Version::parse("0.6.3").unwrap(), None);

        assert_eq!(body, "### Changed\n- v0.6.3 is available through Homebrew.");
    }

    #[test]
    fn homebrew_release_notes_can_use_manifest_metadata() {
        let manifest: UpdateManifest = serde_json::from_str(
            r####"{
                "version": "0.6.3",
                "protocol": 10,
                "notes": "### Fixed\n- Brew notes",
                "assets": {
                    "linux-x86_64": "https://example.com/herdr-linux-x86_64"
                }
            }"####,
        )
        .unwrap();
        let body = homebrew_release_notes_body_from_manifest(
            &Version::parse("0.6.3").unwrap(),
            Some(&manifest),
        );

        assert_eq!(body, "### Fixed\n- Brew notes");
    }

    #[test]
    fn update_install_instruction_distinguishes_install_from_restart() {
        assert_eq!(
            update_install_instruction(HERDR_UPDATE_COMMAND),
            "detach, run `herdr update`, then run Herdr again to reconnect"
        );
        assert_eq!(
            update_install_instruction(HOMEBREW_UPDATE_COMMAND),
            "detach, run `brew update && brew upgrade herdr`, then run Herdr again to reconnect"
        );
        assert_eq!(
            update_install_instruction(MISE_UPDATE_COMMAND),
            "detach, run `mise upgrade herdr`, then run Herdr again to reconnect"
        );
    }

    #[test]
    fn fake_release_notes_default_to_real_large_changelog_section() {
        let _guard = env_lock().lock().unwrap();
        std::env::remove_var(FAKE_UPDATE_NOTES_VERSION_ENV);

        let body = fake_release_notes_body("9.4.9");
        assert!(body.contains("### Major Changes"));
        assert!(body.contains("Added tabs within workspaces"));
    }

    #[test]
    fn fake_release_notes_fallback_include_version_and_context() {
        let _guard = env_lock().lock().unwrap();
        std::env::set_var(FAKE_UPDATE_NOTES_VERSION_ENV, "does-not-exist");

        let body = fake_release_notes_body("9.4.9");
        assert!(body.contains("v9.4.9"));
        assert!(body.contains("local UI validation"));
        assert!(body.contains(FAKE_UPDATE_VERSION_ENV));

        std::env::remove_var(FAKE_UPDATE_NOTES_VERSION_ENV);
    }

    #[test]
    fn running_inside_herdr_env_requires_marker() {
        assert!(running_inside_herdr_env(Some(crate::HERDR_ENV_VALUE)));
        assert!(!running_inside_herdr_env(None));
        assert!(!running_inside_herdr_env(Some("0")));
    }

    #[test]
    fn self_update_args_gate_live_handoff() {
        assert_eq!(
            parse_self_update_args(&[]).unwrap(),
            SelfUpdateOptions {
                live_handoff: false
            }
        );
        assert_eq!(
            parse_self_update_args(&["--handoff".to_string()]).unwrap(),
            SelfUpdateOptions { live_handoff: true }
        );
        assert_eq!(
            parse_self_update_args(&["--unknown".to_string()]).unwrap_err(),
            "unknown update option: --unknown"
        );
    }

    #[test]
    fn parse_stop_old_servers_after_update_response_uses_prompt_default_for_blank() {
        assert_eq!(
            parse_stop_old_servers_after_update_response("", true),
            Some(true)
        );
        assert_eq!(
            parse_stop_old_servers_after_update_response("\n", false),
            Some(false)
        );
        assert_eq!(
            parse_stop_old_servers_after_update_response("y", false),
            Some(true)
        );
        assert_eq!(
            parse_stop_old_servers_after_update_response("no", true),
            Some(false)
        );
        assert_eq!(
            parse_stop_old_servers_after_update_response("later", true),
            None
        );
    }

    #[test]
    fn update_requires_server_restart_only_without_the_endpoint_baseline() {
        let release = fake_release("0.5.6", Some(4));
        let compatible = crate::api::RuntimeStatus {
            version: Some("0.5.5".to_string()),
            protocol: Some(2),
            capabilities: Some(crate::api::schema::ServerCapabilities {
                live_handoff: true,
                detached_server_daemon: true,
                endpoint_protocol_generation: Some(
                    crate::protocol::endpoint::ENDPOINT_PROTOCOL_GENERATION,
                ),
                surface_interest: true,
                health_check: true,
                ssh_agent_registration: false,
            }),
        };
        let missing_baseline = crate::api::RuntimeStatus {
            capabilities: None,
            ..compatible.clone()
        };
        let incompatible_generation = crate::api::RuntimeStatus {
            capabilities: Some(crate::api::schema::ServerCapabilities {
                endpoint_protocol_generation: Some(
                    crate::protocol::endpoint::ENDPOINT_PROTOCOL_GENERATION + 1,
                ),
                ..compatible.capabilities.clone().unwrap()
            }),
            ..compatible.clone()
        };

        assert!(!update_requires_server_restart(&compatible, &release));
        assert!(update_requires_server_restart(&missing_baseline, &release));
        assert!(update_requires_server_restart(
            &incompatible_generation,
            &release
        ));

        let unknown_release = ReleaseInfo {
            target_endpoint_generation: None,
            ..release.clone()
        };
        assert!(update_requires_server_restart(
            &compatible,
            &unknown_release
        ));
        assert!(update_requires_server_restart(
            &missing_baseline,
            &unknown_release
        ));

        let future_release = ReleaseInfo {
            target_endpoint_generation: Some(
                crate::protocol::endpoint::ENDPOINT_PROTOCOL_GENERATION + 1,
            ),
            ..release
        };
        assert!(update_requires_server_restart(&compatible, &future_release));
    }

    #[test]
    fn plain_update_defers_stop_prompt_until_after_install() {
        assert!(
            !io::stdin().is_terminal(),
            "this test relies on noninteractive test stdin"
        );
        let release = fake_release("9.8.7", Some(77));
        let plan = RunningServerUpdatePlan {
            target: RunningUpdateTarget {
                name: Some("work".to_string()),
                label: "work".to_string(),
                stop_command: "herdr session stop work".to_string(),
                attach_command: Some("herdr session attach work".to_string()),
                socket_path: crate::session::api_socket_path_for(Some("work")),
                client_socket_path: crate::session::client_socket_path_for(Some("work")),
                must_be_running: true,
            },
            requires_server_restart: true,
            server: crate::api::RuntimeStatus {
                version: Some("0.6.2".to_string()),
                protocol: Some(76),
                capabilities: Some(crate::api::schema::ServerCapabilities {
                    live_handoff: true,
                    detached_server_daemon: true,
                    endpoint_protocol_generation: Some(
                        crate::protocol::endpoint::ENDPOINT_PROTOCOL_GENERATION,
                    ),
                    surface_interest: true,
                    health_check: true,
                    ssh_agent_registration: false,
                }),
            },
        };

        let decisions = confirm_running_server_update_action(
            vec![plan],
            &release,
            SelfUpdateOptions {
                live_handoff: false,
            },
        )
        .unwrap();

        assert_eq!(decisions.len(), 1);
        assert_eq!(decisions[0].action, RunningServerUpdateAction::None);
        assert!(decisions[0].plan.requires_server_restart);
    }

    #[test]
    fn plain_update_targets_all_running_sessions() {
        let _guard = env_lock().lock().unwrap();
        let config_home = set_test_config_home("all-sessions");
        std::env::remove_var(crate::api::SOCKET_PATH_ENV_VAR);
        std::env::remove_var(crate::session::SESSION_ENV_VAR);
        crate::session::clear_explicit_session_for_test();

        let default_socket = crate::session::api_socket_path_for(None);
        let work_socket = crate::session::api_socket_path_for(Some("work"));
        fs::create_dir_all(default_socket.parent().unwrap()).unwrap();
        fs::create_dir_all(work_socket.parent().unwrap()).unwrap();
        let default_listener = UnixListener::bind(&default_socket).unwrap();
        let work_listener = UnixListener::bind(&work_socket).unwrap();

        let mut targets = running_update_targets().unwrap();
        targets.sort_by(|left, right| left.label.cmp(&right.label));

        drop(default_listener);
        drop(work_listener);
        let _ = fs::remove_dir_all(config_home);
        std::env::remove_var("XDG_CONFIG_HOME");

        assert_eq!(targets.len(), 2);
        assert_eq!(targets[0].label, crate::session::DEFAULT_SESSION_NAME);
        assert_eq!(targets[0].name, None);
        assert_eq!(targets[1].label, "work");
        assert_eq!(targets[1].name.as_deref(), Some("work"));
    }

    #[test]
    fn explicit_session_update_targets_only_that_session() {
        let _guard = env_lock().lock().unwrap();
        let config_home = set_test_config_home("explicit-session");
        std::env::set_var(crate::api::SOCKET_PATH_ENV_VAR, "/tmp/ignored-herdr.sock");
        std::env::remove_var(crate::session::SESSION_ENV_VAR);
        crate::session::clear_explicit_session_for_test();
        let args = vec![
            "herdr".to_string(),
            "--session".to_string(),
            "work".to_string(),
            "update".to_string(),
        ];
        let _ = crate::session::configure_from_args(&args).unwrap();

        let targets = running_update_targets().unwrap();

        let expected_socket = crate::session::api_socket_path_for(Some("work"));
        std::env::remove_var(crate::api::SOCKET_PATH_ENV_VAR);
        std::env::remove_var(crate::session::SESSION_ENV_VAR);
        std::env::remove_var("XDG_CONFIG_HOME");
        crate::session::clear_explicit_session_for_test();
        let _ = fs::remove_dir_all(config_home);

        assert_eq!(targets.len(), 1);
        assert_eq!(targets[0].label, "work");
        assert_eq!(targets[0].name.as_deref(), Some("work"));
        assert_eq!(targets[0].socket_path, expected_socket);
    }

    #[test]
    fn socket_override_update_targets_socket_not_env_session() {
        let _guard = env_lock().lock().unwrap();
        std::env::set_var(crate::api::SOCKET_PATH_ENV_VAR, "/tmp/custom-herdr.sock");
        std::env::set_var(crate::session::SESSION_ENV_VAR, "work");
        crate::session::clear_explicit_session_for_test();

        let targets = running_update_targets().unwrap();

        std::env::remove_var(crate::api::SOCKET_PATH_ENV_VAR);
        std::env::remove_var(crate::session::SESSION_ENV_VAR);
        crate::session::clear_explicit_session_for_test();

        assert_eq!(targets.len(), 1);
        assert_eq!(targets[0].name, None);
        assert_eq!(
            targets[0].socket_path,
            PathBuf::from("/tmp/custom-herdr.sock")
        );
        assert!(targets[0]
            .stop_command
            .contains(crate::api::SOCKET_PATH_ENV_VAR));
    }

    #[test]
    fn plain_update_errors_when_named_session_has_client_socket_without_status_api() {
        let _guard = env_lock().lock().unwrap();
        let config_home = set_test_config_home("client-only-session");
        std::env::remove_var(crate::api::SOCKET_PATH_ENV_VAR);
        std::env::remove_var(crate::session::SESSION_ENV_VAR);
        crate::session::clear_explicit_session_for_test();

        let work_client_socket = crate::session::client_socket_path_for(Some("work"));
        fs::create_dir_all(work_client_socket.parent().unwrap()).unwrap();
        let work_client_listener = UnixListener::bind(&work_client_socket).unwrap();

        let err = plan_running_server_updates(&fake_release("9.8.7", Some(77))).unwrap_err();

        drop(work_client_listener);
        let _ = fs::remove_dir_all(config_home);
        std::env::remove_var("XDG_CONFIG_HOME");

        assert!(
            err.contains("work") && err.contains("status API did not respond"),
            "unexpected error: {err}"
        );
        assert!(
            err.contains("herdr session stop work"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn failed_handoff_classification_detects_updated_server() {
        let socket_path = unique_test_socket_path("handoff-updated-status");
        let handle = spawn_status_server_once(&socket_path, "9.8.7", 77);
        let release = fake_release("9.8.7", Some(77));

        let state = classify_failed_live_handoff_state_at(&socket_path, &release);

        let _ = handle.join();
        let _ = fs::remove_file(&socket_path);
        assert_eq!(state, FailedHandoffServerState::UpdatedServerRunning);
    }

    #[test]
    fn failed_handoff_classification_detects_old_server() {
        let socket_path = unique_test_socket_path("handoff-old-status");
        let handle = spawn_status_server_once(&socket_path, "0.6.2", 76);
        let release = fake_release("9.8.7", Some(77));

        let state = classify_failed_live_handoff_state_at(&socket_path, &release);

        let _ = handle.join();
        let _ = fs::remove_file(&socket_path);
        match state {
            FailedHandoffServerState::OldServerRunning(status) => {
                assert_eq!(status.version.as_deref(), Some("0.6.2"));
                assert_eq!(status.protocol, Some(76));
            }
            other => panic!("unexpected state: {other:?}"),
        }
    }

    #[test]
    fn failed_handoff_classification_detects_missing_server() {
        let socket_path = unique_test_socket_path("handoff-missing-status");
        let release = fake_release("9.8.7", Some(77));

        let state = classify_failed_live_handoff_state_at(&socket_path, &release);

        assert_eq!(state, FailedHandoffServerState::NoServerResponding);
    }

    #[test]
    fn noninteractive_plain_update_does_not_complete_with_running_server() {
        let _guard = env_lock().lock().unwrap();
        assert!(
            !io::stdin().is_terminal(),
            "this test relies on noninteractive test stdin"
        );
        std::env::set_var(crate::session::SESSION_ENV_VAR, "work");
        crate::session::clear_explicit_session_for_test();
        let server = crate::api::RuntimeStatus {
            version: Some("0.5.5".to_string()),
            protocol: Some(2),
            capabilities: None,
        };
        let release = ReleaseInfo {
            version: Version::parse("0.5.6").unwrap(),
            identity: "0.5.6".to_string(),
            channel: UpdateChannel::Stable,
            build_id: None,
            commit: None,
            target_protocol: Some(3),
            target_endpoint_generation: Some(
                crate::protocol::endpoint::ENDPOINT_PROTOCOL_GENERATION,
            ),
            download_url: "https://example.com/herdr".to_string(),
            sha256: None,
            notes_body: "### Changed\n- One".to_string(),
        };
        let plan = RunningServerUpdatePlan {
            target: RunningUpdateTarget {
                name: Some("work".to_string()),
                label: "work".to_string(),
                stop_command: "herdr session stop work".to_string(),
                attach_command: Some("herdr session attach work".to_string()),
                socket_path: crate::session::api_socket_path_for(Some("work")),
                client_socket_path: crate::session::client_socket_path_for(Some("work")),
                must_be_running: true,
            },
            requires_server_restart: true,
            server,
        };

        let decisions = confirm_running_server_update_action(
            vec![plan],
            &release,
            SelfUpdateOptions {
                live_handoff: false,
            },
        )
        .unwrap();
        let complete = prompt_to_complete_plain_update(&decisions, &release).unwrap();

        assert!(!complete);
        std::env::remove_var(crate::session::SESSION_ENV_VAR);
        crate::session::clear_explicit_session_for_test();
    }

    #[test]
    fn noninteractive_plain_update_completes_with_compatible_server() {
        assert!(
            !io::stdin().is_terminal(),
            "this test relies on noninteractive test stdin"
        );
        let release = fake_release("9.8.7", Some(77));
        let plan = RunningServerUpdatePlan {
            target: RunningUpdateTarget {
                name: Some("work".to_string()),
                label: "work".to_string(),
                stop_command: "herdr session stop work".to_string(),
                attach_command: Some("herdr session attach work".to_string()),
                socket_path: crate::session::api_socket_path_for(Some("work")),
                client_socket_path: crate::session::client_socket_path_for(Some("work")),
                must_be_running: true,
            },
            requires_server_restart: false,
            server: crate::api::RuntimeStatus {
                version: Some("9.8.6".to_string()),
                protocol: Some(76),
                capabilities: Some(crate::api::schema::ServerCapabilities {
                    live_handoff: true,
                    detached_server_daemon: true,
                    endpoint_protocol_generation: Some(
                        crate::protocol::endpoint::ENDPOINT_PROTOCOL_GENERATION,
                    ),
                    surface_interest: true,
                    health_check: true,
                    ssh_agent_registration: false,
                }),
            },
        };
        let decisions = confirm_running_server_update_action(
            vec![plan],
            &release,
            SelfUpdateOptions {
                live_handoff: false,
            },
        )
        .unwrap();

        assert!(prompt_to_complete_plain_update(&decisions, &release).unwrap());
        let decisions = mark_plain_update_stop_decisions(decisions);
        assert_eq!(decisions[0].action, RunningServerUpdateAction::None);
    }

    #[test]
    fn client_protocol_server_is_running_at_detects_live_socket() {
        let socket_path = unique_test_socket_path("client-live");
        let listener = UnixListener::bind(&socket_path).unwrap();

        assert!(client_protocol_server_is_running_at(&socket_path));

        drop(listener);
        let _ = fs::remove_file(&socket_path);
    }

    #[test]
    fn client_protocol_server_is_running_at_ignores_missing_socket() {
        let socket_path = unique_test_socket_path("client-missing");

        assert!(!client_protocol_server_is_running_at(&socket_path));
    }

    #[test]
    fn stop_server_via_api_accepts_success_response() {
        let socket_path = unique_test_socket_path("stop-ok");
        let listener = UnixListener::bind(&socket_path).unwrap();
        let handle = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut request = String::new();
            BufReader::new(stream.try_clone().unwrap())
                .read_line(&mut request)
                .unwrap();
            assert!(
                request.contains("server.stop")
                    || request.contains("ServerStop")
                    || request.contains("server_stop")
                    || request.contains("ServerStop")
            );
            stream
                .write_all(b"{\"id\":\"update:server:stop\",\"result\":{}}\n")
                .unwrap();
            stream.flush().unwrap();
        });

        let result = stop_server_via_api_at(&socket_path, Duration::from_millis(200));
        let _ = handle.join();
        let _ = fs::remove_file(&socket_path);
        assert!(
            result.is_ok(),
            "expected stop request to succeed: {result:?}"
        );
    }

    #[test]
    fn live_handoff_server_via_api_sends_handoff_request() {
        let socket_path = unique_test_socket_path("handoff-ok");
        let listener = UnixListener::bind(&socket_path).unwrap();
        let handle = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut request = String::new();
            BufReader::new(stream.try_clone().unwrap())
                .read_line(&mut request)
                .unwrap();
            assert!(request.contains("server.live_handoff"));
            stream
                .write_all(b"{\"id\":\"update:server:live-handoff\",\"result\":{}}\n")
                .unwrap();
            stream.flush().unwrap();
        });

        let result = live_handoff_server_via_api_at(&socket_path, Duration::from_millis(200));
        let _ = handle.join();
        let _ = fs::remove_file(&socket_path);
        assert!(
            result.is_ok(),
            "expected handoff request to succeed: {result:?}"
        );
    }

    #[test]
    fn update_live_handoff_request_names_import_binary_and_expected_release() {
        let socket_path = unique_test_socket_path("handoff-update-ok");
        let listener = UnixListener::bind(&socket_path).unwrap();
        let handle = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut request = String::new();
            BufReader::new(stream.try_clone().unwrap())
                .read_line(&mut request)
                .unwrap();
            let value: serde_json::Value = serde_json::from_str(&request).unwrap();
            assert_eq!(value["method"], "server.live_handoff");
            assert_eq!(value["params"]["import_exe"], "/tmp/herdr-new");
            assert_eq!(value["params"]["expected_protocol"], 77);
            assert_eq!(value["params"]["expected_version"], "9.8.7");
            stream
                .write_all(b"{\"id\":\"update:server:live-handoff\",\"result\":{}}\n")
                .unwrap();
            stream.flush().unwrap();
        });
        let release = ReleaseInfo {
            version: Version::parse("9.8.7").unwrap(),
            identity: "9.8.7".to_string(),
            channel: UpdateChannel::Stable,
            build_id: None,
            commit: None,
            target_protocol: Some(77),
            target_endpoint_generation: Some(
                crate::protocol::endpoint::ENDPOINT_PROTOCOL_GENERATION,
            ),
            download_url: "https://example.com/herdr".to_string(),
            sha256: None,
            notes_body: "### Changed\n- One".to_string(),
        };

        let result = live_handoff_server_via_api_for_release_at(
            &socket_path,
            Duration::from_millis(200),
            Path::new("/tmp/herdr-new"),
            &release,
        );
        let _ = handle.join();
        let _ = fs::remove_file(&socket_path);
        assert!(
            result.is_ok(),
            "expected handoff request to succeed: {result:?}"
        );
    }

    #[test]
    fn stop_server_via_api_times_out_when_server_never_replies() {
        let socket_path = unique_test_socket_path("stop-timeout");
        let listener = UnixListener::bind(&socket_path).unwrap();
        let handle = thread::spawn(move || {
            let (_stream, _) = listener.accept().unwrap();
            thread::sleep(Duration::from_millis(200));
        });

        let err = stop_server_via_api_at(&socket_path, Duration::from_millis(50)).unwrap_err();
        let _ = handle.join();
        let _ = fs::remove_file(&socket_path);
        assert!(
            err.contains("failed to read server stop response")
                || err.contains("empty server stop response"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn wait_for_server_shutdown_succeeds_once_socket_stops_accepting() {
        let socket_path = unique_test_socket_path("shutdown-ok");
        let (running, handle) = spawn_accept_loop(&socket_path);
        let running_for_stop = Arc::clone(&running);
        let stopper = thread::spawn(move || {
            thread::sleep(Duration::from_millis(60));
            running_for_stop.store(false, Ordering::Relaxed);
        });

        let result = wait_for_server_shutdown_at(&socket_path, Duration::from_millis(500));
        running.store(false, Ordering::Relaxed);
        let _ = stopper.join();
        let _ = handle.join();
        let _ = fs::remove_file(&socket_path);
        assert!(result.is_ok(), "expected shutdown confirmation: {result:?}");
    }

    #[test]
    fn wait_for_server_shutdown_times_out_while_socket_keeps_responding() {
        let socket_path = unique_test_socket_path("shutdown-timeout");
        let (running, handle) = spawn_accept_loop(&socket_path);

        let err =
            wait_for_server_shutdown_at(&socket_path, Duration::from_millis(120)).unwrap_err();
        running.store(false, Ordering::Relaxed);
        let _ = handle.join();
        let _ = fs::remove_file(&socket_path);
        assert!(err.contains("still responding"), "unexpected error: {err}");
    }

    #[test]
    fn version_ordering() {
        let v010 = Version::parse("0.1.0").unwrap();
        let v011 = Version::parse("0.1.1").unwrap();
        let v020 = Version::parse("0.2.0").unwrap();
        let v100 = Version::parse("1.0.0").unwrap();

        assert!(v010 < v011);
        assert!(v011 < v020);
        assert!(v020 < v100);
        assert!(v010 == Version::parse("0.1.0").unwrap());
    }

    #[test]
    fn version_display() {
        let v = Version {
            major: 0,
            minor: 1,
            patch: 0,
        };
        assert_eq!(v.to_string(), "0.1.0");
    }

    #[test]
    fn current_version_parses() {
        let v = Version::current();
        assert!(v.major < 100);
    }

    #[test]
    fn platform_target_is_known() {
        let (os, arch) = platform_target();
        assert!(os == "linux" || os == "macos", "os: {os}");
        assert!(arch == "x86_64" || arch == "aarch64", "arch: {arch}");
    }

    #[test]
    fn update_manifest_deserializes() {
        let json = "{\n\
            \"version\": \"0.2.0\",\n\
            \"protocol\": 4,\n\
            \"endpoint_generation\": 1,\n\
            \"notes\": \"### Changed\\n- One\",\n\
            \"announcement\": {\n\
                \"id\": \"keymap-v2\",\n\
                \"title\": \"Keymap changes\",\n\
                \"body\": \"### Heads up\\n- Defaults changed\"\n\
            },\n\
            \"assets\": {\n\
                \"linux-x86_64\": \"https://example.com/herdr-linux-x86_64\",\n\
                \"macos-aarch64\": \"https://example.com/herdr-macos-aarch64\"\n\
            }\n\
        }";
        let manifest: UpdateManifest = serde_json::from_str(json).unwrap();
        assert_eq!(manifest.version, "0.2.0");
        assert_eq!(manifest.protocol, Some(4));
        assert_eq!(manifest.endpoint_generation, Some(1));
        assert_eq!(manifest.assets.len(), 2);
        assert_eq!(
            manifest
                .metadata_for_version(&Version::parse("0.2.0").unwrap())
                .expect("metadata")
                .notes_body(),
            "### Changed\n- One"
        );
        assert_eq!(
            manifest
                .announcement
                .as_ref()
                .and_then(|announcement| announcement.get("id"))
                .and_then(serde_json::Value::as_str),
            Some("keymap-v2")
        );
        assert_eq!(
            manifest.download_url_for("linux", "x86_64").as_deref(),
            Some("https://example.com/herdr-linux-x86_64")
        );
    }

    #[test]
    fn update_manifest_reads_archived_release_metadata() {
        let json = r####"{
            "version": "0.3.0",
            "protocol": 4,
            "notes": "### Changed\n- Three",
            "assets": {
                "linux_x86_64": "https://example.com/unused"
            },
            "releases": {
                "0.2.0": {
                    "notes": "### Changed\n- Two",
                    "announcement": {
                        "id": "two",
                        "title": "Two",
                        "body": "### Two"
                    }
                }
            }
        }"####;
        let manifest: UpdateManifest = serde_json::from_str(json).unwrap();
        let version = Version::parse("0.2.0").unwrap();
        let metadata = manifest.metadata_for_version(&version).expect("metadata");

        assert_eq!(metadata.notes_body(), "### Changed\n- Two");
        assert_eq!(
            metadata
                .announcement
                .as_ref()
                .and_then(|announcement| announcement.get("id"))
                .and_then(serde_json::Value::as_str),
            Some("two")
        );
    }

    #[test]
    fn update_manifest_root_metadata_wins_for_latest_version() {
        let json = r####"{
            "version": "0.3.0",
            "protocol": 4,
            "notes": "### Changed\n- Root",
            "announcement": {
                "id": "root",
                "title": "Root",
                "body": "### Root"
            },
            "assets": {
                "linux_x86_64": "https://example.com/unused"
            },
            "releases": {
                "0.3.0": {
                    "notes": "### Changed\n- Stale",
                    "announcement": {
                        "id": "stale",
                        "title": "Stale",
                        "body": "### Stale"
                    }
                }
            }
        }"####;
        let manifest: UpdateManifest = serde_json::from_str(json).unwrap();
        let version = Version::parse("0.3.0").unwrap();
        let metadata = manifest.metadata_for_version(&version).expect("metadata");

        assert_eq!(metadata.notes_body(), "### Changed\n- Root");
        assert_eq!(
            metadata
                .announcement
                .as_ref()
                .and_then(|announcement| announcement.get("id"))
                .and_then(serde_json::Value::as_str),
            Some("root")
        );
    }

    #[test]
    fn update_manifest_ignores_malformed_releases_container() {
        let json = r####"{
            "version": "0.3.0",
            "protocol": 4,
            "notes": "### Changed\n- Root",
            "assets": {
                "linux_x86_64": "https://example.com/unused"
            },
            "releases": []
        }"####;
        let manifest: UpdateManifest = serde_json::from_str(json).unwrap();

        assert!(manifest.releases.is_empty());
        assert_eq!(
            manifest
                .metadata_for_version(&Version::parse("0.3.0").unwrap())
                .expect("metadata")
                .notes_body(),
            "### Changed\n- Root"
        );
    }

    #[test]
    fn update_manifest_requires_notes_field() {
        let json = r#"{
            "version": "0.2.0",
            "assets": {
                "linux-x86_64": "https://example.com/herdr-linux-x86_64"
            }
        }"#;

        assert!(serde_json::from_str::<UpdateManifest>(json).is_err());
    }

    #[test]
    fn stable_update_requires_asset_checksum() {
        let (os, arch) = platform_target();
        let asset_key = format!("{os}-{arch}");
        let json = format!(
            r####"{{
                "version": "99.99.99",
                "notes": "### Changed\n- One",
                "assets": {{
                    "{asset_key}": "https://example.com/herdr"
                }}
            }}"####
        );
        let manifest: UpdateManifest = serde_json::from_str(&json).unwrap();

        assert!(
            release_info_from_manifest(&manifest, &Version::current(), false)
                .unwrap_err()
                .contains("missing a SHA-256 checksum")
        );
    }

    #[test]
    fn invalid_manifest_announcement_does_not_block_release_info() {
        let (os, arch) = platform_target();
        let asset_key = format!("{os}-{arch}");
        let json = format!(
            r####"{{
                "version": "99.99.99",
                "protocol": 4,
                "notes": "### Changed\n- One",
                "announcement": {{
                    "id": 123,
                    "title": "Keymap changes",
                    "body": "### Heads up\n- Defaults changed"
                }},
                "assets": {{
                    "{asset_key}": {{
                        "url": "https://example.com/herdr",
                        "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
                    }}
                }}
            }}"####
        );

        let manifest: UpdateManifest = serde_json::from_str(&json).unwrap();
        handle_manifest_announcement(&manifest.version, manifest.announcement.as_ref());
        let release = release_info_from_manifest(&manifest, &Version::current(), false)
            .unwrap()
            .expect("release info");

        assert_eq!(release.version, Version::parse("99.99.99").unwrap());
        assert_eq!(release.download_url, "https://example.com/herdr");
    }

    #[test]
    fn stable_channel_installs_stable_asset_when_current_binary_is_preview() {
        let latest_stable = Version::parse("0.6.6").unwrap();
        let installed_base = Version::parse("0.6.6").unwrap();
        assert!(stable_channel_should_install(
            &latest_stable,
            &installed_base,
            true
        ));
        assert!(!stable_channel_should_install(
            &latest_stable,
            &installed_base,
            false
        ));
    }

    #[test]
    fn preview_manifest_reports_update_when_build_id_differs() {
        let (os, arch) = platform_target();
        let asset_key = format!("{os}-{arch}");
        let json = format!(
            r####"{{
                "channel": "preview",
                "base_version": "9.9.9",
                "build_id": "2026-06-02-abcdef123456",
                "commit": "abcdef1234567890",
                "built_at": "2026-06-02T03:00:00Z",
                "protocol": 77,
                "notes": "### Fixed\n- One",
                "assets": {{
                    "{asset_key}": {{
                        "url": "https://example.com/herdr-linux-x86_64",
                        "sha256": "deadbeef"
                    }}
                }},
                "builds": {{
                    "2026-06-02-abcdef123456": {{
                        "base_version": "9.9.9",
                        "commit": "abcdef1234567890",
                        "built_at": "2026-06-02T03:00:00Z",
                        "protocol": 77,
                        "assets": {{
                            "{asset_key}": {{
                                "url": "https://example.com/herdr-linux_x86_64",
                                "sha256": "deadbeef"
                            }}
                        }}
                    }}
                }}
            }}"####
        );
        let manifest: PreviewManifest = serde_json::from_str(&json).unwrap();

        let release = release_info_from_preview_manifest(&manifest, None)
            .unwrap()
            .expect("preview update");

        assert_eq!(release.channel, UpdateChannel::Preview);
        assert_eq!(release.identity, "9.9.9-preview.2026-06-02-abcdef123456");
        assert_eq!(release.target_protocol, Some(77));
        assert_eq!(release.sha256.as_deref(), Some("deadbeef"));
    }

    #[test]
    fn preview_windows_build_waits_for_first_stable_asset() {
        let without_windows: UpdateManifest = serde_json::from_str(
            r#"{"version":"9.9.9","notes":"notes","assets":{},"announcement":null}"#,
        )
        .unwrap();
        assert!(first_windows_stable_is_pending(
            &without_windows,
            true,
            true
        ));
        assert!(!first_windows_stable_is_pending(
            &without_windows,
            true,
            false
        ));
        assert!(!first_windows_stable_is_pending(
            &without_windows,
            false,
            true
        ));

        let with_windows: UpdateManifest = serde_json::from_str(
            r#"{"version":"9.9.9","notes":"notes","assets":{"windows-x86_64":"https://example.com/herdr-windows-x86_64.zip"},"announcement":null}"#,
        )
        .unwrap();
        assert!(!first_windows_stable_is_pending(&with_windows, true, true));
    }

    #[test]
    fn checked_in_distribution_manifest_matches_update_schema() {
        #[derive(Deserialize)]
        struct LegacyUpdateManifest {
            assets: BTreeMap<String, String>,
        }

        let json = include_str!("../../distribution/latest.json");
        let legacy: LegacyUpdateManifest = serde_json::from_str(json)
            .expect("distribution/latest.json should keep legacy string asset URLs");
        assert!(legacy.assets.len() >= 4);

        let manifest: UpdateManifest = serde_json::from_str(json)
            .expect("distribution/latest.json should match updater schema");

        assert!(!manifest
            .metadata_for_version(&Version::parse(&manifest.version).unwrap())
            .expect("metadata")
            .notes_body()
            .is_empty());
        // distribution/latest.json describes the latest released binaries, not the
        // current unreleased checkout. Its protocol is updated by the release
        // flow together with the release assets.
        assert!(manifest.protocol.is_some());
        assert!(manifest.assets.len() >= 4);
        assert!(manifest.releases.contains_key(&manifest.version));

        for target in [
            "linux-x86_64",
            "linux-aarch64",
            "macos-x86_64",
            "macos-aarch64",
        ] {
            let asset = manifest
                .assets
                .get(target)
                .unwrap_or_else(|| panic!("missing asset URL for {target}"));
            let url = &asset.url;
            assert_eq!(
                manifest.sha256.get(target).map(String::len),
                Some(64),
                "missing SHA-256 checksum for {target}"
            );
            assert!(
                url.contains(&format!("/releases/download/v{}/", manifest.version)),
                "unexpected release URL for {target}: {url}"
            );
            assert!(
                url.ends_with(&format!("herdr-{target}")),
                "unexpected asset name for {target}: {url}"
            );
        }

        if let Some(windows) = manifest.assets.get("windows-x86_64") {
            assert!(windows.url.ends_with("/herdr-windows-x86_64.zip"));
            assert_eq!(
                manifest.sha256.get("windows-x86_64").map(String::len),
                Some(64),
                "missing SHA-256 checksum for windows-x86_64"
            );
        }

        for (version, release) in &manifest.releases {
            let assets = release
                .get("assets")
                .and_then(serde_json::Value::as_object)
                .unwrap_or_else(|| panic!("missing assets for release {version}"));
            for target in [
                "linux-x86_64",
                "linux-aarch64",
                "macos-x86_64",
                "macos-aarch64",
            ] {
                let asset = assets
                    .get(target)
                    .cloned()
                    .unwrap_or_else(|| panic!("missing asset URL for {version} {target}"));
                let asset: AssetRef = serde_json::from_value(asset)
                    .unwrap_or_else(|_| panic!("invalid asset for {version} {target}"));
                let url = &asset.url;
                assert!(
                    url.contains(&format!("/releases/download/v{version}/")),
                    "unexpected release URL for {version} {target}: {url}"
                );
                assert!(
                    url.ends_with(&format!("herdr-{target}")),
                    "unexpected asset name for {version} {target}: {url}"
                );
            }
            if let Some(windows) = assets.get("windows-x86_64") {
                let windows: AssetRef = serde_json::from_value(windows.clone())
                    .unwrap_or_else(|_| panic!("invalid Windows asset for release {version}"));
                assert!(windows.url.ends_with("/herdr-windows-x86_64.zip"));
                let checksums = release
                    .get("sha256")
                    .and_then(serde_json::Value::as_object)
                    .unwrap_or_else(|| panic!("missing checksums for release {version}"));
                assert!(checksums
                    .get("windows-x86_64")
                    .and_then(serde_json::Value::as_str)
                    .is_some_and(|value| value.len() == 64));
            }
        }
    }
}
