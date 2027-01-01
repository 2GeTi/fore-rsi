use super::*;

#[cfg(unix)]
pub(crate) struct ClientGraphicsCheckpoint(crate::kitty_graphics::surface::ClientState);

impl ClientShellState {
    #[cfg(all(test, unix))]
    pub(crate) fn graphics_scope(&self) -> &str {
        self.graphics.scope()
    }

    #[cfg(unix)]
    pub(crate) fn accepts_direct_graphics_asset(
        &self,
        key: &crate::protocol::SurfaceGraphicsAssetKey,
        image_id: u32,
    ) -> bool {
        self.graphics.accepts_direct_asset(key, image_id)
    }

    #[cfg(unix)]
    pub(crate) fn direct_graphics_checkpoint(&self) -> ClientGraphicsCheckpoint {
        ClientGraphicsCheckpoint(self.graphics.clone())
    }

    #[cfg(unix)]
    pub(crate) fn restore_direct_graphics_checkpoint(
        &mut self,
        checkpoint: ClientGraphicsCheckpoint,
    ) {
        self.graphics = checkpoint.0;
    }

    #[cfg(unix)]
    pub(crate) fn trust_direct_graphics_asset(
        &mut self,
        key: &crate::protocol::SurfaceGraphicsAssetKey,
        image_id: u32,
    ) -> bool {
        self.graphics.trust_direct_asset(key, image_id)
    }

    #[cfg(unix)]
    pub(crate) fn retire_direct_graphics_image(&mut self, image_id: u32) {
        self.graphics.retire_direct_image(image_id);
    }

    pub(crate) fn take_pending_graphics_cleanup(&mut self) -> Vec<u8> {
        self.graphics.take_pending_cleanup()
    }

    pub(crate) fn set_graphics_cell_size(&mut self, width_px: u32, height_px: u32) {
        self.graphics_cell_size = crate::kitty_graphics::HostCellSize {
            width_px: width_px.max(1),
            height_px: height_px.max(1),
        };
    }

    pub(crate) fn set_kitty_graphics_enabled(&mut self, enabled: bool) {
        self.kitty_graphics_enabled = enabled;
    }

    pub(super) fn kitty_brand_logo_active(&self) -> bool {
        self.config.fore_rsi
            && self.kitty_graphics_enabled
            && !self.graphics.scope().is_empty()
            && self.graphics_cell_size.width_px >= 4
            && self.graphics_cell_size.height_px >= 8
            && self.endpoint_error.is_none()
    }

    pub(super) fn sidebar_is_light(&self) -> bool {
        use crate::host_term::theme::{HostAppearance, RgbColor};
        use ratatui::style::Color;

        if let Color::Rgb(r, g, b) = self.config.palette.sidebar_bg {
            return RgbColor { r, g, b }.inferred_appearance() == HostAppearance::Light;
        }
        if let Some(bg) = self.host_background {
            return bg.inferred_appearance() == HostAppearance::Light;
        }
        if let Some(appearance) = self.host_appearance {
            return appearance == HostAppearance::Light;
        }
        if let Color::Rgb(r, g, b) = self.config.palette.panel_bg {
            return RgbColor { r, g, b }.inferred_appearance() == HostAppearance::Light;
        }
        false
    }

    pub(super) fn compose_graphics(
        &mut self,
        layout: ClientShellLayout,
        occlusion: &crate::kitty_graphics::surface::Occlusion,
    ) -> crate::kitty_graphics::GraphicsOutput {
        let visibility = if self.endpoint_error.is_some() {
            crate::kitty_graphics::surface::Visibility::Hidden
        } else if self.hits.popup.is_some() {
            crate::kitty_graphics::surface::Visibility::Popup
        } else {
            crate::kitty_graphics::surface::Visibility::Main
        };
        let popup_origin = self
            .hits
            .popup
            .as_ref()
            .map(|popup| (popup.inner_rect.x, popup.inner_rect.y));
        let mut chrome = Vec::new();
        let kitty_active = self.kitty_brand_logo_active();
        let sidebar_light = self.sidebar_is_light();
        if kitty_active && !self.hits.sidebar_brand.is_empty() {
            chrome.push(render::sidebar_fore_rsi::brand_logo_placement(
                self.hits.sidebar_brand,
                sidebar_light,
            ));
        }
        if self.config.fore_rsi {
            chrome.extend(render::sidebar_fore_rsi::sync_and_collect_chart_placements(
                &mut self.fore_rsi_sidebar,
                self.snapshot.as_deref(),
                layout.pane_surface,
                kitty_active,
                sidebar_light,
                self.graphics_cell_size,
            ));
        }
        self.graphics.encode_output_with_chrome(
            visibility,
            (layout.pane_surface.x, layout.pane_surface.y),
            popup_origin,
            self.graphics_cell_size,
            occlusion,
            &chrome,
        )
    }
}
