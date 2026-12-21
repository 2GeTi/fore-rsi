//! Plugin action catalog, RPC/keybind execution, terminal link-handler resolution, and command logs.

use super::super::responses::{encode_error, encode_success};
use super::manifest::{
    effective_platforms, ensure_platform_supported, normalize_action_id, normalize_plugin_id,
};
use super::{normalize_optional_plugin_id, plugin_manifest_available};
use crate::api::schema::{
    InstalledPluginInfo, PaneLinkActivateParams, PluginActionInfo, PluginActionInvokeParams,
    PluginActionListParams, PluginLogListParams, PluginManifestAction, PluginManifestLinkHandler,
    ResponseResult,
};
use crate::app::App;

impl App {
    pub(in crate::app::api) fn handle_plugin_action_list(
        &mut self,
        id: String,
        params: PluginActionListParams,
    ) -> String {
        let plugin_id = match normalize_optional_plugin_id(&id, params.plugin_id) {
            Ok(plugin_id) => plugin_id,
            Err(response) => return response,
        };
        if let Err(err) = self.refresh_installed_plugins() {
            return encode_error(id, "plugin_registry_load_failed", err.to_string());
        }
        let mut actions = manifest_actions(&self.state.installed_plugins)
            .filter(|action| {
                plugin_id
                    .as_deref()
                    .is_none_or(|plugin_id| action.plugin_id == plugin_id)
            })
            .collect::<Vec<_>>();
        actions.sort_by_key(|action| action.qualified_id());
        encode_success(id, ResponseResult::PluginActionList { actions })
    }

    pub(in crate::app::api) fn handle_plugin_log_list(
        &mut self,
        id: String,
        params: PluginLogListParams,
    ) -> String {
        let plugin_id = match normalize_optional_plugin_id(&id, params.plugin_id) {
            Ok(plugin_id) => plugin_id,
            Err(response) => return response,
        };
        let limit = params.limit.unwrap_or(50).clamp(1, 200);
        let mut logs = self
            .state
            .plugin_command_logs
            .iter()
            .filter(|log| {
                plugin_id
                    .as_deref()
                    .is_none_or(|plugin_id| log.plugin_id == plugin_id)
            })
            .rev()
            .take(limit)
            .cloned()
            .collect::<Vec<_>>();
        logs.reverse();
        encode_success(id, ResponseResult::PluginLogList { logs })
    }

    pub(in crate::app::api) fn handle_pane_link_resolve(
        &mut self,
        id: String,
        params: PaneLinkActivateParams,
    ) -> String {
        match self.read_checked_pane_link(
            &id,
            &params,
            "resolution",
            |runtime, col, row| {
                runtime.link_regions_at(col, row, crate::app::actions::url_byte_range)
            },
            |raw, inner_rect, offset, col, row| {
                crate::ui::resolve_dormant_link_at(
                    raw,
                    inner_rect,
                    offset,
                    col,
                    row,
                    crate::app::actions::url_byte_range,
                )
                .1
            },
        ) {
            Ok((_, regions)) => encode_success(id, ResponseResult::PaneLinkResolved { regions }),
            Err(error) => error,
        }
    }

    pub(in crate::app::api) fn handle_plugin_action_invoke(
        &mut self,
        id: String,
        params: PluginActionInvokeParams,
    ) -> String {
        if let Err(err) = self.refresh_installed_plugins() {
            return encode_error(id, "plugin_registry_load_failed", err.to_string());
        }
        let (plugin, action) =
            match self.find_plugin_action(params.plugin_id.as_deref(), &params.action_id) {
                Ok(pair) => pair,
                Err((code, message)) => return encode_error(id, code, message),
            };
        if !plugin.enabled {
            return encode_error(
                id,
                "plugin_disabled",
                format!("plugin {} is disabled", plugin.plugin_id),
            );
        }
        if let Err((code, message)) = ensure_platform_supported(
            effective_platforms(&action.platforms, &plugin.platforms),
            &format!("action '{}'", action.qualified_id()),
        ) {
            return encode_error(id, code, message);
        }
        let context = self.merge_plugin_context(params.context, &id);
        let log = match self.start_plugin_command(
            &plugin,
            Some(action.action_id.clone()),
            None,
            action.command.clone(),
            &context,
            None,
        ) {
            Ok(log) => log,
            Err((code, message)) => return encode_error(id, code, message),
        };
        encode_success(
            id,
            ResponseResult::PluginActionInvoked {
                action,
                context,
                log,
            },
        )
    }

    pub(crate) fn invoke_plugin_action_from_keybind(
        &mut self,
        action_id: String,
        selected_text: Option<String>,
    ) -> Result<(), String> {
        self.refresh_installed_plugins()
            .map_err(|err| format!("failed to load plugin registry: {err}"))?;
        let (plugin, action) = self
            .find_plugin_action(None, &action_id)
            .map_err(|(_, message)| message)?;
        if !plugin.enabled {
            return Err(format!("plugin {} is disabled", plugin.plugin_id));
        }
        ensure_platform_supported(
            effective_platforms(&action.platforms, &plugin.platforms),
            &action.qualified_id(),
        )
        .map_err(|(_, message)| message)?;
        let mut context = self.current_plugin_context("keybinding");
        context.invocation_source = Some("keybinding".to_string());
        context.selected_text = selected_text;
        self.start_plugin_command(
            &plugin,
            Some(action.action_id),
            None,
            action.command,
            &context,
            None,
        )
        .map(|_| ())
        .map_err(|(_, message)| message)
    }

    pub(in crate::app::api) fn handle_pane_link_activate(
        &mut self,
        id: String,
        params: PaneLinkActivateParams,
    ) -> String {
        let (pane_id, url) = match self.read_checked_pane_link(
            &id,
            &params,
            "activation",
            |runtime, col, row| {
                runtime
                    .link_target_at(col, row)
                    .and_then(crate::app::actions::url_from_link_target)
            },
            |raw, inner_rect, offset, col, row| {
                crate::ui::resolve_dormant_link_at(
                    raw,
                    inner_rect,
                    offset,
                    col,
                    row,
                    crate::app::actions::url_byte_range,
                )
                .0
                .and_then(|u| crate::app::actions::safe_web_url(&u).map(ToOwned::to_owned))
            },
        ) {
            Ok(value) => value,
            Err(error) => return error,
        };
        let handled = match url.as_deref() {
            Some(url) => match self.invoke_plugin_link_handler_for_url(url, pane_id) {
                Ok(handled) => handled,
                Err(err) => {
                    tracing::warn!(err = %err, url = %url, "failed to invoke plugin link handler");
                    return encode_error(id, "plugin_link_failed", err);
                }
            },
            None => false,
        };
        encode_success(id, ResponseResult::PaneLinkActivated { url, handled })
    }

    pub(crate) fn invoke_plugin_link_handler_for_url(
        &mut self,
        url: &str,
        pane_id: crate::layout::PaneId,
    ) -> Result<bool, String> {
        self.refresh_installed_plugins()
            .map_err(|err| format!("failed to load plugin registry: {err}"))?;
        let Some((plugin, handler)) = self.find_plugin_link_handler(url) else {
            return Ok(false);
        };
        if ensure_platform_supported(
            &effective_platforms(&handler.platforms, &plugin.platforms).clone(),
            &handler.id,
        )
        .is_err()
        {
            return Ok(false);
        }
        let action = plugin
            .actions
            .iter()
            .find(|action| action.id == handler.action)
            .cloned()
            .ok_or_else(|| {
                format!(
                    "plugin {} link handler {} references missing action {}",
                    plugin.plugin_id, handler.id, handler.action
                )
            })?;
        ensure_platform_supported(
            &effective_platforms(&action.platforms, &plugin.platforms).clone(),
            &action.id,
        )
        .map_err(|(_, message)| message)?;
        let Some(ws_idx) = self.state.active else {
            return Ok(false);
        };
        let mut context = self.plugin_context_for_pane(ws_idx, pane_id, "link_click");
        context.invocation_source = Some("link_click".to_string());
        context.clicked_url = Some(url.to_string());
        context.link_handler_id = Some(handler.id);
        self.start_plugin_command(
            &plugin,
            Some(action.id),
            None,
            action.command,
            &context,
            None,
        )
        .map(|_| true)
        .map_err(|(_, message)| message)
    }

    pub(super) fn read_checked_pane_link<T>(
        &self,
        id: &str,
        params: &PaneLinkActivateParams,
        operation: &str,
        read: impl FnOnce(&crate::terminal::TerminalRuntime, u16, u16) -> T,
        read_dormant: impl FnOnce(&str, ratatui::layout::Rect, usize, u16, u16) -> T,
    ) -> Result<(crate::layout::PaneId, T), String> {
        let error = |code, message: &str| encode_error(id.to_owned(), code, message);
        let Some((ws_idx, pane_id)) = self.parse_pane_id(&params.pane_id) else {
            return Err(error("pane_not_found", "pane not found"));
        };
        if !self.state.pane_visible_on_active_surface(ws_idx, pane_id) {
            return Err(error("stale_target", "pane is no longer visible"));
        }
        let Some(runtime) =
            self.state
                .runtime_for_pane_in_workspace(&self.terminal_runtimes, ws_idx, pane_id)
        else {
            if let Some((terminal, raw, inner_rect)) = self.dormant_pane_snapshot(ws_idx, pane_id) {
                let (_, _, metrics) = crate::ui::dormant_pane_layout_and_metrics(
                    raw,
                    inner_rect,
                    false,
                    terminal.dormant_scroll_offset,
                );
                let current_offset = Some(metrics.offset_from_bottom as u64);
                if params
                    .offset_from_bottom
                    .is_some_and(|expected| current_offset != Some(expected))
                {
                    return Err(error(
                        "stale_content",
                        &format!("pane viewport changed before link {operation}"),
                    ));
                }
                let expected_rev = terminal.revision.saturating_mul(2);
                if params
                    .content_revision
                    .is_some_and(|expected| expected != expected_rev)
                {
                    return Err(error(
                        "stale_content",
                        &format!("pane content changed before link {operation}"),
                    ));
                }
                let value = read_dormant(
                    raw,
                    inner_rect,
                    terminal.dormant_scroll_offset,
                    params.col,
                    params.viewport_row,
                );
                return Ok((pane_id, value));
            }
            return Err(error("pane_not_found", "pane runtime not found"));
        };
        let current_offset = runtime
            .scroll_metrics()
            .map(|metrics| metrics.offset_from_bottom as u64);
        if params
            .offset_from_bottom
            .is_some_and(|expected| current_offset != Some(expected))
        {
            return Err(error(
                "stale_content",
                &format!("pane viewport changed before link {operation}"),
            ));
        }
        let content_revision = runtime.content_seq();
        if content_revision % 2 != 0
            || params
                .content_revision
                .is_some_and(|expected| expected != content_revision)
        {
            return Err(error(
                "stale_content",
                &format!("pane content changed before link {operation}"),
            ));
        }
        let value = read(runtime, params.col, params.viewport_row);
        if runtime.content_seq() != content_revision
            || runtime
                .scroll_metrics()
                .map(|metrics| metrics.offset_from_bottom as u64)
                != current_offset
        {
            return Err(error(
                "stale_content",
                &format!("pane content or viewport changed during link {operation}"),
            ));
        }
        Ok((pane_id, value))
    }

    fn find_plugin_action(
        &self,
        plugin_id: Option<&str>,
        action_id: &str,
    ) -> Result<(InstalledPluginInfo, PluginActionInfo), (&'static str, String)> {
        if let Some(plugin_id) = plugin_id {
            let plugin_id = normalize_plugin_id(plugin_id)
                .ok_or_else(|| ("invalid_plugin_id", "invalid plugin id".to_string()))?;
            let action_id = normalize_action_id(action_id)
                .ok_or_else(|| ("invalid_plugin_action_id", "invalid action id".to_string()))?;
            let plugin = self
                .state
                .installed_plugins
                .get(&plugin_id)
                .ok_or_else(|| ("plugin_not_found", "plugin not found".to_string()))?
                .clone();
            if !plugin_manifest_available(&plugin) {
                return Err((
                    "plugin_manifest_unavailable",
                    format!("plugin {plugin_id} manifest is unavailable"),
                ));
            }
            let action_info = plugin
                .actions
                .iter()
                .find(|a| a.id == action_id)
                .map(|a| manifest_action_info(&plugin_id, &plugin.platforms, a))
                .ok_or_else(|| {
                    (
                        "plugin_action_not_found",
                        "plugin action not found".to_string(),
                    )
                })?;
            return Ok((plugin, action_info));
        }

        let action_id = action_id.trim();
        let matches = manifest_actions(&self.state.installed_plugins)
            .filter(|action| action.action_id == action_id || action.qualified_id() == action_id)
            .collect::<Vec<_>>();
        match matches.as_slice() {
            [action] => {
                let plugin = self
                    .state
                    .installed_plugins
                    .get(&action.plugin_id)
                    .cloned()
                    .ok_or_else(|| ("plugin_not_found", "plugin not found".to_string()))?;
                Ok((plugin, action.clone()))
            }
            [] => Err((
                "plugin_action_not_found",
                "plugin action not found".to_string(),
            )),
            _ => Err((
                "ambiguous_plugin_action",
                "plugin action id matches more than one action; include plugin_id".to_string(),
            )),
        }
    }

    pub(super) fn find_plugin_link_handler(
        &self,
        url: &str,
    ) -> Option<(InstalledPluginInfo, PluginManifestLinkHandler)> {
        let mut plugins = self
            .state
            .installed_plugins
            .values()
            .filter(|plugin| plugin.enabled && plugin_manifest_available(plugin))
            .cloned()
            .collect::<Vec<_>>();
        plugins.sort_by(|a, b| a.plugin_id.cmp(&b.plugin_id));
        for plugin in plugins {
            for handler in &plugin.link_handlers {
                if ensure_platform_supported(
                    &effective_platforms(&handler.platforms, &plugin.platforms).clone(),
                    &handler.id,
                )
                .is_err()
                {
                    continue;
                }
                let Some(action) = plugin
                    .actions
                    .iter()
                    .find(|action| action.id == handler.action)
                else {
                    continue;
                };
                if ensure_platform_supported(
                    &effective_platforms(&action.platforms, &plugin.platforms).clone(),
                    &action.id,
                )
                .is_err()
                {
                    continue;
                }
                let Ok(regex) = regex::Regex::new(&handler.pattern) else {
                    continue;
                };
                if regex.is_match(url) {
                    return Some((plugin.clone(), handler.clone()));
                }
            }
        }
        None
    }
}

fn manifest_action_info(
    plugin_id: &str,
    plugin_platforms: &Option<Vec<crate::api::schema::PluginPlatform>>,
    action: &PluginManifestAction,
) -> PluginActionInfo {
    PluginActionInfo {
        plugin_id: plugin_id.to_string(),
        action_id: action.id.clone(),
        title: action.title.clone(),
        description: action.description.clone(),
        contexts: action.contexts.clone(),
        command: action.command.clone(),
        platforms: effective_platforms(&action.platforms, plugin_platforms).clone(),
    }
}

fn manifest_actions(
    plugins: &crate::app::state::InstalledPluginRegistry,
) -> impl Iterator<Item = PluginActionInfo> + '_ {
    plugins
        .values()
        .filter(|plugin| plugin_manifest_available(plugin))
        .flat_map(|plugin| {
            plugin
                .actions
                .iter()
                .map(|action| manifest_action_info(&plugin.plugin_id, &plugin.platforms, action))
        })
}
