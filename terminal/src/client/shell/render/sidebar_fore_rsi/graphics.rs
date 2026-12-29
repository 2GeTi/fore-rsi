// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the Herdr and ForeRSI projects

//! ForeRSI brand header graphics, subpixel fallback, and Kitty chart PNG overlay placements.

use super::super::*;
use super::controls::{progress_pane, root_session_dir_for, write_runtime_request};

pub(super) const BRAND_HEADER_ROWS: u16 = 3;
const FORERSI_LOGO_DARK_PNG: &[u8] =
    include_bytes!("../../../../../../docs/assets/forersi-dark.png");
const FORERSI_LOGO_LIGHT_PNG: &[u8] =
    include_bytes!("../../../../../../docs/assets/forersi-light.png");
const BRAND_HEX_SUBPIXELS: [&str; 6] = [
    "..CCC..", ".CS.SC.", "CS.I.CN", ".NCCCN.", "..NNN..", ".......",
];

/// Build the Kitty graphics placement descriptor for the ForeRSI sidebar brand header.
pub(in crate::client::shell) fn brand_logo_placement(
    area: Rect,
    light_theme: bool,
) -> crate::kitty_graphics::surface::ChromeGraphicPlacement {
    let (png_bytes, data_fingerprint) = if light_theme {
        (FORERSI_LOGO_LIGHT_PNG, 2)
    } else {
        (FORERSI_LOGO_DARK_PNG, 1)
    };
    crate::kitty_graphics::surface::ChromeGraphicPlacement {
        id: "forersi_brand_logo",
        png_bytes: std::sync::Arc::from(png_bytes),
        data_fingerprint,
        image_width: 1640,
        image_height: 414,
        source_x: 16,
        source_y: 16,
        source_width: 1608,
        source_height: 382,
        area: Rect::new(
            area.x.saturating_add(1),
            area.y,
            area.width.saturating_sub(2),
            area.height,
        ),
        max_rows: 2,
        center: false,
    }
}

#[derive(Clone)]
struct CachedChartPng {
    mtime: Option<std::time::SystemTime>,
    len: u64,
    bytes: std::sync::Arc<[u8]>,
    width: u32,
    height: u32,
    fingerprint: u64,
}

#[derive(serde::Deserialize)]
struct ChartsOverlaySpec {
    visible: bool,
    #[serde(default)]
    charts: Vec<ChartRectSpec>,
}

#[derive(serde::Deserialize)]
struct ChartRectSpec {
    path: String,
    x: u16,
    y: u16,
    width: u16,
    height: u16,
}

struct CachedOverlaySpec {
    path: std::path::PathBuf,
    exists: bool,
    mtime: Option<std::time::SystemTime>,
    len: u64,
    spec: Option<ChartsOverlaySpec>,
}

thread_local! {
    static LAST_KITTY_SIGNAL: std::cell::RefCell<Option<(String, bool)>> =
        const { std::cell::RefCell::new(None) };
    static LAST_SSH_SIGNAL: std::cell::RefCell<Option<(String, bool)>> =
        const { std::cell::RefCell::new(None) };
    static LAST_LIGHT_SIGNAL: std::cell::RefCell<Option<(String, bool)>> =
        const { std::cell::RefCell::new(None) };
    static LAST_CELL_SIZE_SIGNAL: std::cell::RefCell<Option<(String, u32, u32)>> =
        const { std::cell::RefCell::new(None) };
    static CACHED_OVERLAY_JSON: std::cell::RefCell<Option<CachedOverlaySpec>> =
        const { std::cell::RefCell::new(None) };
    static CACHED_CHART_PNGS: std::cell::RefCell<std::collections::HashMap<String, CachedChartPng>> =
        std::cell::RefCell::new(std::collections::HashMap::new());
}

fn charts_overlay_path(root_dir: &str) -> std::path::PathBuf {
    std::path::Path::new(root_dir)
        .join("runtime")
        .join(".charts-overlay.json")
}

/// Return `true` when `.charts-overlay.json` changed on disk while `Work progress` is focused.
pub(in crate::client::shell) fn charts_overlay_changed_on_disk(
    snapshot: Option<&ClientShellSnapshot>,
    kitty_active: bool,
) -> bool {
    if !kitty_active {
        return false;
    }
    let Some(snap) = snapshot else {
        return false;
    };
    if !progress_pane(snap).is_some_and(|pane| pane.focused) {
        return false;
    }
    let Some(root_dir) = root_session_dir_for(snap) else {
        return false;
    };
    let overlay_path = charts_overlay_path(root_dir.as_ref());
    let (exists, mtime, len) = match std::fs::metadata(&overlay_path) {
        Ok(meta) => (true, meta.modified().ok(), meta.len()),
        Err(_) => (false, None, 0),
    };
    CACHED_OVERLAY_JSON.with(|slot| {
        let guard = slot.borrow();
        let Some(ref cached) = *guard else {
            return exists;
        };
        if cached.path != overlay_path {
            return exists
                || cached
                    .spec
                    .as_ref()
                    .is_some_and(|s| s.visible && !s.charts.is_empty());
        }
        cached.exists != exists || cached.mtime != mtime || cached.len != len
    })
}

/// Return `true` when `PaneSurfacePatch` fast-path updates must fall back to full graphics composition.
pub(in crate::client::shell) fn charts_overlay_blocks_surface_patch(
    snapshot: Option<&ClientShellSnapshot>,
    kitty_active: bool,
) -> bool {
    if !kitty_active {
        return false;
    }
    let Some(snap) = snapshot else {
        return false;
    };
    if !progress_pane(snap).is_some_and(|pane| pane.focused) {
        return false;
    }
    let currently_visible = CACHED_OVERLAY_JSON.with(|slot| {
        slot.borrow()
            .as_ref()
            .and_then(|cached| cached.spec.as_ref())
            .is_some_and(|spec| spec.visible && !spec.charts.is_empty())
    });
    currently_visible || charts_overlay_changed_on_disk(snapshot, kitty_active)
}

/// Sync `.client-kitty` / `.client-ssh` / `.client-light` / `.client-cell-size` markers and return active `Work progress` chart PNG placements.
pub(in crate::client::shell) fn sync_and_collect_chart_placements(
    snapshot: Option<&ClientShellSnapshot>,
    pane_surface: Rect,
    kitty_active: bool,
    light_theme: bool,
    cell_size: crate::kitty_graphics::HostCellSize,
) -> Vec<crate::kitty_graphics::surface::ChromeGraphicPlacement> {
    let Some(snap) = snapshot else {
        return Vec::new();
    };
    let Some(root_dir) = root_session_dir_for(snap) else {
        return Vec::new();
    };
    let ssh_active = crate::client::host::terminal_setup::is_ssh_session();
    LAST_SSH_SIGNAL.with(|slot| {
        let mut guard = slot.borrow_mut();
        let desired = (root_dir.as_ref().to_owned(), ssh_active);
        if guard.as_ref() != Some(&desired) {
            let payload = if ssh_active { b"1\n" } else { b"0\n" };
            if write_runtime_request(root_dir.as_ref(), ".client-ssh", payload).is_ok() {
                *guard = Some(desired);
            }
        }
    });
    LAST_KITTY_SIGNAL.with(|slot| {
        let mut guard = slot.borrow_mut();
        let desired = (root_dir.as_ref().to_owned(), kitty_active);
        if guard.as_ref() != Some(&desired) {
            let payload = if kitty_active { b"1\n" } else { b"0\n" };
            if write_runtime_request(root_dir.as_ref(), ".client-kitty", payload).is_ok() {
                *guard = Some(desired);
            }
        }
    });
    LAST_LIGHT_SIGNAL.with(|slot| {
        let mut guard = slot.borrow_mut();
        let desired = (root_dir.as_ref().to_owned(), light_theme);
        if guard.as_ref() != Some(&desired) {
            let payload = if light_theme { b"1\n" } else { b"0\n" };
            if write_runtime_request(root_dir.as_ref(), ".client-light", payload).is_ok() {
                *guard = Some(desired);
            }
        }
    });
    if kitty_active && cell_size.width_px > 0 && cell_size.height_px > 0 {
        LAST_CELL_SIZE_SIGNAL.with(|slot| {
            let mut guard = slot.borrow_mut();
            let desired = (
                root_dir.as_ref().to_owned(),
                cell_size.width_px,
                cell_size.height_px,
            );
            if guard.as_ref() != Some(&desired) {
                let payload = format!("{}x{}\n", cell_size.width_px, cell_size.height_px);
                if write_runtime_request(root_dir.as_ref(), ".client-cell-size", payload.as_bytes())
                    .is_ok()
                {
                    *guard = Some(desired);
                }
            }
        });
    }
    if !kitty_active || pane_surface.is_empty() {
        return Vec::new();
    }
    let Some(progress) = progress_pane(snap) else {
        return Vec::new();
    };
    if !progress.focused {
        return Vec::new();
    }
    let overlay_path = charts_overlay_path(root_dir.as_ref());
    let Ok(meta) = std::fs::metadata(&overlay_path) else {
        CACHED_OVERLAY_JSON.with(|slot| {
            *slot.borrow_mut() = Some(CachedOverlaySpec {
                path: overlay_path,
                exists: false,
                mtime: None,
                len: 0,
                spec: None,
            });
        });
        return Vec::new();
    };
    let mtime = meta.modified().ok();
    let len = meta.len();
    let parsed = CACHED_OVERLAY_JSON.with(|slot| {
        let mut guard = slot.borrow_mut();
        if let Some(ref cached) = *guard {
            if cached.path == overlay_path
                && cached.exists
                && cached.mtime == mtime
                && cached.len == len
            {
                return cached.spec.as_ref().map(|s| {
                    (
                        s.visible,
                        s.charts
                            .iter()
                            .map(|c| (c.path.clone(), c.x, c.y, c.width, c.height))
                            .collect::<Vec<_>>(),
                    )
                });
            }
        }
        let spec: Option<ChartsOverlaySpec> = std::fs::read_to_string(&overlay_path)
            .ok()
            .and_then(|txt| serde_json::from_str(&txt).ok());
        let out = spec.as_ref().map(|s| {
            (
                s.visible,
                s.charts
                    .iter()
                    .map(|c| (c.path.clone(), c.x, c.y, c.width, c.height))
                    .collect::<Vec<_>>(),
            )
        });
        *guard = Some(CachedOverlaySpec {
            path: overlay_path.clone(),
            exists: true,
            mtime,
            len,
            spec,
        });
        out
    });
    let Some((true, charts)) = parsed else {
        return Vec::new();
    };
    const IDS: [&str; 2] = ["forersi_chart_left", "forersi_chart_right"];
    let mut out = Vec::new();
    for (idx, (path, rx, ry, rw, rh)) in charts.into_iter().take(2).enumerate() {
        if rw == 0 || rh == 0 {
            continue;
        }
        let abs_x = pane_surface.x.saturating_add(rx);
        let abs_y = pane_surface.y.saturating_add(ry);
        if abs_x >= pane_surface.right() || abs_y >= pane_surface.bottom() {
            continue;
        }
        let clipped_w = rw.min(pane_surface.right().saturating_sub(abs_x));
        let clipped_h = rh.min(pane_surface.bottom().saturating_sub(abs_y));
        if clipped_w < 4 || clipped_h < 3 {
            continue;
        }
        let Some(png) = load_cached_chart_png(&path) else {
            continue;
        };
        out.push(crate::kitty_graphics::surface::ChromeGraphicPlacement {
            id: IDS[idx],
            png_bytes: png.bytes,
            data_fingerprint: png.fingerprint,
            image_width: png.width,
            image_height: png.height,
            source_x: 0,
            source_y: 0,
            source_width: png.width,
            source_height: png.height,
            area: Rect::new(abs_x, abs_y, clipped_w, clipped_h),
            max_rows: clipped_h,
            center: true,
        });
    }
    out
}

pub(super) fn render_brand_header_cells(
    buffer: &mut Buffer,
    area: Rect,
    palette: &Palette,
    light_theme: bool,
) {
    use ratatui::style::Color;

    let (navy, cobalt, sky, ice, fore_fg, r_fg, s_fg, i_fg) = if light_theme {
        (
            Color::Rgb(14, 30, 62),
            Color::Rgb(34, 84, 210),
            Color::Rgb(12, 164, 232),
            Color::Rgb(148, 218, 252),
            Color::Rgb(12, 24, 48),
            Color::Rgb(28, 100, 236),
            Color::Rgb(18, 132, 232),
            Color::Rgb(8, 154, 216),
        )
    } else {
        (
            Color::Rgb(28, 56, 108),
            Color::Rgb(62, 114, 228),
            Color::Rgb(56, 189, 248),
            Color::Rgb(224, 242, 254),
            Color::Rgb(242, 245, 252),
            Color::Rgb(88, 166, 255),
            Color::Rgb(56, 189, 248),
            Color::Rgb(34, 211, 238),
        )
    };
    let map_px = |ch: u8| -> Option<Color> {
        match ch {
            b'N' => Some(navy),
            b'C' => Some(cobalt),
            b'S' => Some(sky),
            b'I' => Some(ice),
            _ => None,
        }
    };
    let base_bg = palette.sidebar_bg;
    let icon_x = area.x.saturating_add(1);
    for row_idx in 0..3u16 {
        let y = area.y.saturating_add(row_idx);
        if y >= area.bottom() {
            break;
        }
        let top = BRAND_HEX_SUBPIXELS[usize::from(row_idx) * 2].as_bytes();
        let bottom = BRAND_HEX_SUBPIXELS[usize::from(row_idx) * 2 + 1].as_bytes();
        for col_idx in 0..7u16 {
            let x = icon_x.saturating_add(col_idx);
            if x >= area.right() {
                break;
            }
            let tc = map_px(top[usize::from(col_idx)]);
            let bc = map_px(bottom[usize::from(col_idx)]);
            match (tc, bc) {
                (None, None) => {}
                (Some(fg), None) => {
                    buffer[(x, y)]
                        .set_symbol("▀")
                        .set_style(Style::default().fg(fg).bg(base_bg));
                }
                (None, Some(fg)) => {
                    buffer[(x, y)]
                        .set_symbol("▄")
                        .set_style(Style::default().fg(fg).bg(base_bg));
                }
                (Some(fg), Some(bg)) => {
                    buffer[(x, y)]
                        .set_symbol("▀")
                        .set_style(Style::default().fg(fg).bg(bg));
                }
            }
        }
    }
    let wordmark_y = area.y.saturating_add(1);
    if wordmark_y < area.bottom() {
        let mut x = icon_x.saturating_add(8);
        for (segment, fg) in [("Fore", fore_fg), ("R", r_fg), ("S", s_fg), ("I", i_fg)] {
            x = put_segment(
                buffer,
                x,
                wordmark_y,
                area.right(),
                segment,
                Style::default()
                    .fg(fg)
                    .bg(base_bg)
                    .add_modifier(Modifier::BOLD),
            );
        }
    }
}

fn parse_png_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    const PNG_SIG: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
    if bytes.len() < 24 || &bytes[..8] != PNG_SIG || &bytes[12..16] != b"IHDR" {
        return None;
    }
    let w = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
    let h = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
    (w > 0 && h > 0).then_some((w, h))
}

fn load_cached_chart_png(path_str: &str) -> Option<CachedChartPng> {
    let meta = std::fs::metadata(path_str).ok()?;
    let mtime = meta.modified().ok();
    let len = meta.len();
    if len == 0 || len > 16 * 1024 * 1024 {
        return None;
    }
    if let Some(hit) = CACHED_CHART_PNGS.with(|cache| {
        cache
            .borrow()
            .get(path_str)
            .filter(|entry| entry.mtime == mtime && entry.len == len)
            .cloned()
    }) {
        return Some(hit);
    }
    let raw = std::fs::read(path_str).ok()?;
    let (width, height) = parse_png_dimensions(&raw)?;
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    use std::hash::{Hash, Hasher};
    path_str.hash(&mut hasher);
    len.hash(&mut hasher);
    raw[..raw.len().min(512)].hash(&mut hasher);
    raw[raw.len().saturating_sub(512)..].hash(&mut hasher);
    let entry = CachedChartPng {
        mtime,
        len,
        bytes: std::sync::Arc::from(raw),
        width,
        height,
        fingerprint: hasher.finish(),
    };
    CACHED_CHART_PNGS.with(|cache| {
        let mut map = cache.borrow_mut();
        if map.len() >= 8 {
            map.clear();
        }
        map.insert(path_str.to_owned(), entry.clone());
    });
    Some(entry)
}
