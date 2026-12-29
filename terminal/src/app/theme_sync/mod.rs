//! Theme runtime resolution, client palette queries, and host-terminal appearance synchronization.

use std::time::{Duration, Instant};

use super::{state, App};
use crate::config::Config;
use crate::host_term::theme::{HostAppearance, TerminalTheme};

#[cfg(test)]
mod tests;

pub(crate) fn client_theme_runtime_from_config(config: &Config) -> state::ThemeRuntimeConfig {
    theme_runtime_config(config, true)
}

pub(crate) fn client_palette_for_theme(
    runtime: &state::ThemeRuntimeConfig,
    name: &str,
) -> state::Palette {
    resolve_palette_for_theme_name(name, "catppuccin", runtime, None)
}

pub(crate) fn client_palette_from_config(config: &Config) -> state::Palette {
    let runtime = client_theme_runtime_from_config(config);
    resolve_effective_theme(&runtime, None).0
}

pub(crate) fn client_palette_for_appearance(
    runtime: &state::ThemeRuntimeConfig,
    appearance: HostAppearance,
) -> state::Palette {
    resolve_effective_theme(runtime, Some(appearance)).0
}

pub(super) fn theme_runtime_config(
    config: &Config,
    use_legacy_ui_accent: bool,
) -> state::ThemeRuntimeConfig {
    let manual_name = config
        .theme
        .name
        .clone()
        .unwrap_or_else(|| "catppuccin".to_string());
    let (default_dark, default_light) = sibling_theme_names(&manual_name);
    state::ThemeRuntimeConfig {
        manual_name,
        dark_name: config.theme.dark_name.clone().unwrap_or(default_dark),
        light_name: config.theme.light_name.clone().unwrap_or(default_light),
        auto_switch: config
            .theme
            .auto_switch
            .unwrap_or(config.theme.name.is_none() && config.theme.custom.is_none()),
        custom: config.theme.custom.clone(),
        legacy_accent: (use_legacy_ui_accent
            && config.ui.accent != "cyan"
            && config
                .theme
                .custom
                .as_ref()
                .and_then(|c| c.accent.as_ref())
                .is_none())
        .then(|| config.ui.accent.clone()),
    }
}

pub(super) fn resolve_effective_theme(
    runtime: &state::ThemeRuntimeConfig,
    appearance: Option<HostAppearance>,
) -> (state::Palette, String) {
    let (name, fallback, mode_custom) = if runtime.auto_switch {
        match appearance.unwrap_or(HostAppearance::Dark) {
            HostAppearance::Dark => (
                &runtime.dark_name,
                "catppuccin",
                runtime
                    .custom
                    .as_ref()
                    .and_then(|custom| custom.dark.as_ref()),
            ),
            HostAppearance::Light => (
                &runtime.light_name,
                "catppuccin-latte",
                runtime
                    .custom
                    .as_ref()
                    .and_then(|custom| custom.light.as_ref()),
            ),
        }
    } else {
        (&runtime.manual_name, "catppuccin", None)
    };
    (
        resolve_palette_for_theme_name(name, fallback, runtime, mode_custom),
        name.clone(),
    )
}

impl App {
    pub(crate) fn pane_host_terminal_appearance(&self) -> Option<HostAppearance> {
        if self.pending_host_appearance_deadline.is_some() {
            // New panes must describe the background available during the hold.
            self.state
                .host_terminal_theme
                .background
                .map(|color| color.inferred_appearance())
                .or(self.pane_host_appearance)
        } else {
            self.state.host_terminal_appearance
        }
    }

    #[cfg(test)]
    pub(crate) fn set_host_terminal_appearance_state(
        &mut self,
        appearance: Option<HostAppearance>,
        explicit: bool,
    ) -> bool {
        self.set_host_terminal_state(self.state.host_terminal_theme, appearance, explicit)
    }

    #[cfg(test)]
    pub(crate) fn set_host_terminal_theme(&mut self, theme: TerminalTheme) -> bool {
        self.set_host_terminal_state(
            theme,
            self.state.host_terminal_appearance,
            self.state.host_terminal_appearance_explicit,
        )
    }

    pub(crate) fn set_host_terminal_state(
        &mut self,
        theme: TerminalTheme,
        appearance: Option<HostAppearance>,
        explicit: bool,
    ) -> bool {
        let theme_changed = theme != self.state.host_terminal_theme;
        if theme_changed {
            self.state.host_terminal_theme = theme;
            self.apply_host_terminal_theme_to_panes();
        }

        let previous = self.state.host_terminal_appearance;
        let appearance_changed =
            previous != appearance || self.state.host_terminal_appearance_explicit != explicit;
        if appearance_changed {
            self.state.host_terminal_appearance = appearance;
            self.state.host_terminal_appearance_explicit = explicit;
            if previous.is_some() && appearance.is_some() {
                if previous != appearance {
                    // The matching OSC 11 arrives after the appearance report's round trip.
                    self.pending_host_appearance_deadline
                        .get_or_insert(Instant::now() + Duration::from_millis(750));
                }
            } else {
                self.pending_host_appearance_deadline = None;
                self.apply_host_terminal_appearance_to_panes();
            }
        }

        // A foreground switch must install both facts before releasing the outgoing hold.
        let released = self.release_host_appearance_if_ready(Instant::now());
        let repainted = appearance_changed && self.refresh_effective_app_theme();
        theme_changed || released || repainted
    }

    pub(crate) fn release_host_appearance_if_ready(&mut self, now: Instant) -> bool {
        let Some(deadline) = self.pending_host_appearance_deadline else {
            return false;
        };
        let matches = self
            .state
            .host_terminal_theme
            .background
            .is_some_and(|color| {
                Some(color.inferred_appearance()) == self.state.host_terminal_appearance
            });
        if !matches && now < deadline {
            return false;
        }
        self.pending_host_appearance_deadline = None;
        self.apply_host_terminal_appearance_to_panes();
        true
    }

    pub(super) fn refresh_effective_app_theme(&mut self) -> bool {
        let (palette, theme_name) = resolve_effective_theme(
            &self.state.theme_runtime,
            self.state.host_terminal_appearance,
        );
        if self.state.theme_name == theme_name && self.state.palette == palette {
            return false;
        }
        self.state.theme_name = theme_name;
        self.state.palette = palette;
        self.render_dirty.request_generic();
        self.render_notify.notify_one();
        true
    }

    fn apply_host_terminal_appearance_to_panes(&mut self) {
        self.pane_host_appearance = self.state.host_terminal_appearance;
        for runtime in self.terminal_runtimes.values() {
            runtime.apply_host_terminal_appearance(self.state.host_terminal_appearance);
        }
    }

    fn apply_host_terminal_theme_to_panes(&self) {
        for runtime in self.terminal_runtimes.values() {
            runtime.apply_host_terminal_theme(self.state.host_terminal_theme);
        }

        self.render_dirty.request_generic();
        self.render_notify.notify_one();
    }
}

fn resolve_palette_for_theme_name(
    name: &str,
    fallback_name: &str,
    runtime: &state::ThemeRuntimeConfig,
    mode_custom: Option<&crate::config::ModeThemeColors>,
) -> state::Palette {
    let mut palette = state::Palette::from_name(name).unwrap_or_else(|| {
        tracing::warn!(
            theme = name,
            fallback = fallback_name,
            "unknown theme, falling back"
        );
        state::Palette::from_name(fallback_name).unwrap_or_else(state::Palette::catppuccin)
    });

    if let Some(custom) = &runtime.custom {
        palette = palette.with_overrides(custom);
    }
    if let Some(accent) = &runtime.legacy_accent {
        palette.accent = crate::config::parse_color(accent);
    }
    if let Some(custom) = mode_custom {
        palette = palette.with_mode_overrides(custom);
    }

    palette
}

fn sibling_theme_names(name: &str) -> (String, String) {
    match normalize_theme_name(name).as_str() {
        "catppuccin" | "catppuccin-mocha" | "catppuccin-latte" | "latte" | "light" => {
            ("catppuccin".to_string(), "catppuccin-latte".to_string())
        }
        "tokyo-night" | "tokyonight" | "tokyo-night-day" | "tokyo-day" | "tokyonight-day" => {
            ("tokyo-night".to_string(), "tokyo-night-day".to_string())
        }
        "gruvbox" | "gruvbox-dark" | "gruvbox-light" => {
            ("gruvbox".to_string(), "gruvbox-light".to_string())
        }
        "one-dark" | "onedark" | "one-light" | "onelight" => {
            ("one-dark".to_string(), "one-light".to_string())
        }
        "solarized" | "solarized-dark" | "solarized-light" => {
            ("solarized".to_string(), "solarized-light".to_string())
        }
        "kanagawa" | "kanagawa-lotus" | "lotus" => {
            ("kanagawa".to_string(), "kanagawa-lotus".to_string())
        }
        "rose-pine" | "rosepine" | "rose-pine-dawn" | "rosepine-dawn" | "dawn" => {
            ("rose-pine".to_string(), "rose-pine-dawn".to_string())
        }
        _ => (name.to_string(), name.to_string()),
    }
}

fn normalize_theme_name(name: &str) -> String {
    name.to_lowercase().replace([' ', '_'], "-")
}
