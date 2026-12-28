use crate::client::shell::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::client::shell) enum ClientGlobalMenuAction {
    Binding(crate::input::KeybindAction),
}

pub(in crate::client::shell) fn global_menu_attention(snapshot: &ClientShellSnapshot) -> bool {
    snapshot.integration_updates_available
}

pub(in crate::client::shell) fn global_menu_item_has_badge(
    snapshot: &ClientShellSnapshot,
    action: ClientGlobalMenuAction,
) -> bool {
    action == ClientGlobalMenuAction::Binding(crate::input::KeybindAction::Settings)
        && snapshot.integration_updates_available
}

pub(in crate::client::shell) fn global_menu_items(
    _snapshot: &ClientShellSnapshot,
    fore_rsi: bool,
) -> Vec<(&'static str, ClientGlobalMenuAction)> {
    let is_zh =
        fore_rsi && crate::client::shell::render::sidebar_fore_rsi::ui_language_is_chinese();
    let mut items = vec![
        (
            if is_zh { "设置" } else { "settings" },
            ClientGlobalMenuAction::Binding(crate::input::KeybindAction::Settings),
        ),
        (
            if is_zh { "快捷键" } else { "keybinds" },
            ClientGlobalMenuAction::Binding(crate::input::KeybindAction::Help),
        ),
        (
            if is_zh {
                "重载配置"
            } else {
                "reload config"
            },
            ClientGlobalMenuAction::Binding(crate::input::KeybindAction::ReloadConfig),
        ),
    ];
    if !fore_rsi {
        items.push((
            "detach",
            ClientGlobalMenuAction::Binding(crate::input::KeybindAction::Detach),
        ));
    }
    items
}

impl ClientShellState {
    pub(in crate::client::shell) fn toggle_global_menu(&mut self) {
        if matches!(self.overlay, Some(ClientShellOverlay::GlobalMenu(_))) {
            self.overlay = None;
        } else {
            self.overlay = Some(ClientShellOverlay::GlobalMenu(ClientGlobalMenuOverlay {
                highlighted: 0,
            }));
        }
    }

    pub(in crate::client::shell) fn move_global_menu_selection(&mut self, delta: isize) {
        let fore_rsi = self.config.fore_rsi;
        let item_count = self
            .snapshot
            .as_deref()
            .map(|snapshot| global_menu_items(snapshot, fore_rsi))
            .map_or(0, |items| items.len());
        let Some(ClientShellOverlay::GlobalMenu(menu)) = self.overlay.as_mut() else {
            return;
        };
        menu.highlighted = (menu.highlighted as isize + delta)
            .clamp(0, item_count.saturating_sub(1) as isize) as usize;
    }

    pub(in crate::client::shell) fn activate_global_menu_item(
        &mut self,
        index: usize,
        outcome: &mut ClientShellInput,
    ) {
        let fore_rsi = self.config.fore_rsi;
        let Some(action) = self.snapshot.as_deref().and_then(|snapshot| {
            global_menu_items(snapshot, fore_rsi)
                .get(index)
                .map(|(_, action)| *action)
        }) else {
            return;
        };
        self.overlay = None;
        match action {
            ClientGlobalMenuAction::Binding(binding) => {
                self.record_binding(crate::input::KeybindMatch::Action(binding), outcome)
            }
        }
        outcome.repaint = true;
    }
}
