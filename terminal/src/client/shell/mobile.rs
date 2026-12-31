//! Disabled mobile-phone single-column layout hooks (ForeRSI renders desktop layouts).

use super::*;

pub(super) fn render_mobile_header(
    _buffer: &mut Buffer,
    _area: Rect,
    _snapshot: &ClientShellSnapshot,
    _config: &ClientShellConfig,
    _hits: &mut ShellHitMap,
) {
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_mobile_switcher(
    _buffer: &mut Buffer,
    _area: Rect,
    _snapshot: &ClientShellSnapshot,
    _endpoints: &[ClientShellEndpoint],
    _active_endpoint_id: &ClientEndpointId,
    _config: &ClientShellConfig,
    _selected_workspace_id: Option<&WorkspaceNavigationTarget>,
    _scroll: &mut usize,
    _reveal_workspace: &mut bool,
    _hits: &mut ShellHitMap,
) {
}

impl ClientShellState {
    pub(super) fn handle_mobile_mouse(
        &mut self,
        _mouse: crossterm::event::MouseEvent,
        _outcome: &mut ClientShellInput,
    ) -> bool {
        false
    }
}
