//! Installed plugin registry persistence and `plugin.{list,link,unlink,enable,disable}` RPC handlers.
//!
//! - `actions.rs` — action discovery/invocation, terminal link handlers, and command execution logs
//! - `panes.rs` — plugin-backed popup, overlay, split, zoomed, and tab pane lifecycle
//! - `manifest.rs` / `env.rs` / `context.rs` / `runtime.rs` — manifest schema, env isolation, invocation context, and worker execution

mod actions;
mod context;
mod env;
mod manifest;
mod panes;
mod runtime;
#[cfg(test)]
mod tests;

use super::responses::{encode_error, encode_success};
use crate::api::schema::{
    InstalledPluginInfo, PluginLinkParams, PluginListParams, PluginSetEnabledParams,
    PluginUnlinkParams, ResponseResult,
};
use crate::app::App;
pub(crate) use manifest::load_plugin_manifest;
pub(super) use manifest::normalize_plugin_id;
use manifest::normalize_plugin_source;

impl App {
    pub(super) fn handle_plugin_list(&mut self, id: String, params: PluginListParams) -> String {
        let plugin_id = match normalize_optional_plugin_id(&id, params.plugin_id) {
            Ok(plugin_id) => plugin_id,
            Err(response) => return response,
        };
        if let Err(err) = self.refresh_installed_plugins() {
            return encode_error(id, "plugin_registry_load_failed", err.to_string());
        }
        let mut plugins = self
            .state
            .installed_plugins
            .values()
            .filter(|plugin| {
                plugin_id
                    .as_deref()
                    .is_none_or(|plugin_id| plugin.plugin_id == plugin_id)
            })
            .cloned()
            .collect::<Vec<_>>();
        plugins.sort_by(|a, b| a.plugin_id.cmp(&b.plugin_id));
        encode_success(id, ResponseResult::PluginList { plugins })
    }

    pub(super) fn handle_plugin_link(&mut self, id: String, params: PluginLinkParams) -> String {
        let mut plugin = match load_plugin_manifest(&params.path, params.enabled) {
            Ok(plugin) => plugin,
            Err((code, message)) => return encode_error(id, code, message),
        };
        if let Some(source) = params.source {
            match normalize_plugin_source(&plugin, source) {
                Ok(source) => plugin.source = source,
                Err((code, message)) => return encode_error(id, code, message),
            }
        }
        if let Err(err) = env::ensure_plugin_user_dirs(&plugin) {
            return encode_error(id, "plugin_user_dir_create_failed", err.to_string());
        }
        if let Err(err) = self.update_installed_plugins(|plugins| {
            plugins.insert(plugin.plugin_id.clone(), plugin.clone());
        }) {
            return encode_error(id, "plugin_registry_save_failed", err.to_string());
        }
        encode_success(id, ResponseResult::PluginLinked { plugin })
    }

    pub(super) fn handle_plugin_unlink(
        &mut self,
        id: String,
        params: PluginUnlinkParams,
    ) -> String {
        let Some(plugin_id) = normalize_plugin_id(&params.plugin_id) else {
            return invalid_plugin_id(id);
        };
        let removed =
            match self.update_installed_plugins(|plugins| plugins.remove(&plugin_id).is_some()) {
                Ok(removed) => removed,
                Err(err) => {
                    return encode_error(id, "plugin_registry_save_failed", err.to_string());
                }
            };
        if removed {
            // Drop plugin_panes records for this plugin (panes keep running).
            self.state
                .plugin_panes
                .retain(|_, record| record.plugin_id != plugin_id);
            self.clear_agent_view_for_source(&format!("plugin:{plugin_id}"));
        }
        encode_success(id, ResponseResult::PluginUnlinked { plugin_id, removed })
    }

    pub(super) fn handle_plugin_enable(
        &mut self,
        id: String,
        params: PluginSetEnabledParams,
    ) -> String {
        self.set_plugin_enabled(id, params.plugin_id, true)
    }

    pub(super) fn handle_plugin_disable(
        &mut self,
        id: String,
        params: PluginSetEnabledParams,
    ) -> String {
        self.set_plugin_enabled(id, params.plugin_id, false)
    }

    pub(super) fn refresh_installed_plugins(&mut self) -> std::io::Result<()> {
        if !self.policy.persist_plugin_registry {
            return Ok(());
        }
        let entries = crate::plugin_installations::load(&mut self.plugin_installation_leases)?;
        self.replace_installed_plugins(entries);
        Ok(())
    }

    fn replace_installed_plugins(&mut self, entries: Vec<InstalledPluginInfo>) {
        let entries =
            crate::persist::plugin_registry::reload_manifests(entries, |path, enabled| {
                load_plugin_manifest(path, enabled).map_err(|(_, message)| message)
            });
        self.state.installed_plugins = entries
            .into_iter()
            .map(|plugin| (plugin.plugin_id.clone(), plugin))
            .collect();
    }

    fn update_installed_plugins<T>(
        &mut self,
        mutation: impl FnOnce(&mut crate::app::state::InstalledPluginRegistry) -> T,
    ) -> std::io::Result<T> {
        if !self.policy.persist_plugin_registry {
            return Ok(mutation(&mut self.state.installed_plugins));
        }
        let (result, _) = crate::persist::plugin_registry::update(|entries| {
            let mut registry = entries
                .drain(..)
                .map(|plugin| (plugin.plugin_id.clone(), plugin))
                .collect();
            let result = mutation(&mut registry);
            *entries = registry.into_values().collect();
            result
        })?;
        self.refresh_installed_plugins()?;
        Ok(result)
    }

    fn set_plugin_enabled(&mut self, id: String, plugin_id: String, enabled: bool) -> String {
        let Some(plugin_id) = normalize_plugin_id(&plugin_id) else {
            return invalid_plugin_id(id);
        };
        let found = match self.update_installed_plugins(|plugins| {
            if let Some(plugin) = plugins.get_mut(&plugin_id) {
                plugin.enabled = enabled;
                true
            } else {
                false
            }
        }) {
            Ok(found) => found,
            Err(err) => {
                return encode_error(id, "plugin_registry_save_failed", err.to_string());
            }
        };
        if !found {
            return encode_error(id, "plugin_not_found", "plugin not found");
        }
        let Some(plugin) = self.state.installed_plugins.get(&plugin_id).cloned() else {
            return encode_error(id, "plugin_not_found", "plugin not found");
        };
        if !enabled {
            self.clear_agent_view_for_source(&format!("plugin:{plugin_id}"));
        }
        if enabled {
            encode_success(id, ResponseResult::PluginEnabled { plugin })
        } else {
            encode_success(id, ResponseResult::PluginDisabled { plugin })
        }
    }
}

pub(super) fn invalid_plugin_id(id: String) -> String {
    encode_error(
        id,
        "invalid_plugin_id",
        "plugin id must be non-empty, <= 120 characters, and contain only ASCII letters, digits, colon, dot, underscore, or hyphen",
    )
}

/// Normalize an optional plugin id filter; `Err` carries the encoded
/// `invalid_plugin_id` error response.
pub(super) fn normalize_optional_plugin_id(
    id: &str,
    plugin_id: Option<String>,
) -> Result<Option<String>, String> {
    match plugin_id {
        Some(plugin_id) => match normalize_plugin_id(&plugin_id) {
            Some(plugin_id) => Ok(Some(plugin_id)),
            None => Err(invalid_plugin_id(id.to_string())),
        },
        None => Ok(None),
    }
}

pub(super) fn plugin_manifest_available(plugin: &InstalledPluginInfo) -> bool {
    !plugin.warnings.iter().any(|warning| {
        warning.starts_with(crate::persist::plugin_registry::MANIFEST_UNAVAILABLE_WARNING_PREFIX)
    })
}
