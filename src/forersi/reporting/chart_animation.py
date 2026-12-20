# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Animated vector SVG and high-DPI Animated PNG (APNG) synthesis for progress charts.

Transforms Matplotlib milestone and search-trajectory figures into two synchronized direct-output
dynamic assets without duplicating series layout or callout collision math:
  1. `<stem>-{milestones,search}.svg`: Pure declarative CSS + SMIL vector animation with scoped
     `<defs>`, smooth curtain and stroke-draw reveal, staggered node callouts, a continuous
     photonic comet gliding along the frontier path, and concentric radar pulses on the peak node.
  2. `<stem>-{milestones,search}.png`: True W3C APNG (`image/png`) storing the complete 240-DPI
     final chart in the non-`fcTL` default `IDAT` poster frame (preserving instant static rendering
     in Kitty terminal inline overlays and legacy viewers) followed by sub-rectangle delta-encoded
     progressive sweep, photonic comet, and peak radar pulse frames.
"""

from __future__ import annotations

import hashlib
import io
import math
import re
from collections.abc import Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw

__all__ = [
    "encode_animated_apng",
    "enrich_animated_svg",
]

DYNAMIC_LAYER_GIDS: tuple[str, ...] = (
    "forersi-gradient-area",
    "forersi-trial-scatter",
    "forersi-frontier-glow",
    "forersi-frontier-curve",
    "forersi-frontier-tail",
    "forersi-nodes-base",
    "forersi-nodes-minor",
    "forersi-nodes-major",
    "forersi-peak-halo",
    "forersi-peak-node",
)

SVG_VIEWBOX_RE = re.compile(r'viewBox="0\s+0\s+([0-9.]+)\s+([0-9.]+)"')
CURVE_PATH_RE = re.compile(
    r'<g\s+id="forersi-frontier-curve">\s*<path\s+d="([^"]+)"',
    flags=re.DOTALL,
)


def enrich_animated_svg(
    raw_svg: str,
    *,
    scope_key: str,
    reveal_x0_pt: float,
    peak_pt: tuple[float, float] | None,
    callout_delays: Mapping[str, float] | None = None,
) -> bytes:
    """Inject scoped CSS + SMIL frontier animations, photonic comet, and peak radar rings into `raw_svg`."""
    uid = hashlib.blake2s(scope_key.encode("utf-8"), digest_size=4).hexdigest()
    vb_match = SVG_VIEWBOX_RE.search(raw_svg)
    width_pt = float(vb_match.group(1)) if vb_match else 619.2
    height_pt = float(vb_match.group(2)) if vb_match else 345.6
    x0_pt = max(0.0, min(width_pt - 8.0, reveal_x0_pt - 10.0))
    sweep_w_pt = max(12.0, width_pt - x0_pt + 4.0)

    curve_match = CURVE_PATH_RE.search(raw_svg)
    frontier_path_d = " ".join(curve_match.group(1).split()) if curve_match is not None else ""
    has_multi_point_path = "L " in frontier_path_d or "C " in frontier_path_d

    svg = raw_svg
    for curve_gid in ("forersi-frontier-curve", "forersi-frontier-glow"):
        svg = re.sub(
            rf'(<g\s+id="{curve_gid}">\s*<path\b)',
            r'\1 pathLength="1000"',
            svg,
            count=1,
        )

    callout_css_rules: list[str] = []
    for gid, delay_s in (callout_delays or {}).items():
        callout_css_rules.append(
            f"#{gid} {{ opacity: 0; animation: forersiCallout-{uid} 0.52s "
            f"cubic-bezier(0.22, 1, 0.36, 1) {delay_s:.3f}s forwards; }}"
        )

    style_and_defs = f"""  <style type="text/css">
    @keyframes forersiDraw-{uid} {{
      0% {{ stroke-dashoffset: 1000; }}
      100% {{ stroke-dashoffset: 0; }}
    }}
    @keyframes forersiGlow-{uid} {{
      0% {{ stroke-dashoffset: 1000; opacity: 0.10; }}
      65% {{ opacity: 0.34; }}
      100% {{ stroke-dashoffset: 0; opacity: 0.24; }}
    }}
    @keyframes forersiGlowPulse-{uid} {{
      0%, 100% {{ opacity: 0.20; }}
      50% {{ opacity: 0.36; }}
    }}
    @keyframes forersiAreaIn-{uid} {{
      0% {{ opacity: 0.0; }}
      35% {{ opacity: 0.65; }}
      100% {{ opacity: 1.0; }}
    }}
    @keyframes forersiTrialsIn-{uid} {{
      0% {{ opacity: 0.0; }}
      100% {{ opacity: 1.0; }}
    }}
    @keyframes forersiCallout-{uid} {{
      0% {{ opacity: 0; transform: translateY(4.5px); }}
      100% {{ opacity: 1; transform: translateY(0px); }}
    }}
    @keyframes forersiDash-{uid} {{
      0% {{ stroke-dashoffset: 0; }}
      100% {{ stroke-dashoffset: -24; }}
    }}
    @keyframes forersiPeakHalo-{uid} {{
      0%, 100% {{ opacity: 0.72; }}
      50% {{ opacity: 1.0; }}
    }}
    #forersi-frontier-curve path {{
      stroke-dasharray: 1000;
      stroke-dashoffset: 1000;
      animation: forersiDraw-{uid} 1.95s cubic-bezier(0.22, 1, 0.36, 1) 0.08s forwards;
    }}
    #forersi-frontier-glow path {{
      stroke-dasharray: 1000;
      stroke-dashoffset: 1000;
      animation:
        forersiGlow-{uid} 1.95s cubic-bezier(0.22, 1, 0.36, 1) 0.08s forwards,
        forersiGlowPulse-{uid} 3.2s ease-in-out 2.1s infinite;
    }}
    #forersi-gradient-area {{
      opacity: 0;
      animation: forersiAreaIn-{uid} 1.55s ease-out 0.12s forwards;
    }}
    #forersi-trial-scatter {{
      opacity: 0;
      animation: forersiTrialsIn-{uid} 1.25s ease-out 0.20s forwards;
    }}
    #forersi-baseline-line path {{
      animation: forersiDash-{uid} 3.6s linear infinite;
    }}
    #forersi-frontier-tail path {{
      animation: forersiDash-{uid} 2.2s linear infinite;
    }}
    #forersi-peak-halo {{
      animation: forersiPeakHalo-{uid} 2.4s ease-in-out 1.6s infinite;
    }}
    {" ".join(callout_css_rules)}
    @media (prefers-reduced-motion: reduce) {{
      #forersi-frontier-curve path,
      #forersi-frontier-glow path,
      #forersi-gradient-area,
      #forersi-trial-scatter,
      #forersi-baseline-line path,
      #forersi-frontier-tail path,
      #forersi-peak-halo,
      [id^="forersi-callout-"] {{
        animation: none !important;
        opacity: 1 !important;
        stroke-dashoffset: 0 !important;
        transform: none !important;
      }}
      .forersi-kinetic-fx-{uid} {{
        display: none !important;
      }}
    }}
  </style>
  <defs>
    <radialGradient id="forersi-comet-grad-{uid}" cx="50%" cy="50%" r="50%">
      <stop offset="0%" stop-color="#ffffff" stop-opacity="1"/>
      <stop offset="28%" stop-color="#38bdf8" stop-opacity="0.92"/>
      <stop offset="62%" stop-color="#1668dc" stop-opacity="0.42"/>
      <stop offset="100%" stop-color="#1668dc" stop-opacity="0"/>
    </radialGradient>
    <clipPath id="forersi-sweep-clip-{uid}">
      <rect x="{x0_pt:.2f}" y="0" width="{sweep_w_pt:.2f}" height="{height_pt:.2f}">
        <animate attributeName="width" from="0" to="{sweep_w_pt:.2f}" dur="1.95s" begin="0.06s" fill="freeze" calcMode="spline" keyTimes="0;1" keySplines="0.22 1 0.36 1"/>
      </rect>
    </clipPath>
  </defs>
"""

    defs_idx = svg.find("<defs>")
    if defs_idx != -1:
        svg = svg[:defs_idx] + style_and_defs + svg[defs_idx:]
    else:
        svg_open_end = svg.find(">", svg.find("<svg"))
        if svg_open_end != -1:
            svg = svg[: svg_open_end + 1] + "\n" + style_and_defs + svg[svg_open_end + 1 :]

    # Clip dynamic data groups cleanly with the animated left-to-right sweep curtain.
    target_gids = [*DYNAMIC_LAYER_GIDS, *(callout_delays or {}).keys()]
    for gid in target_gids:
        svg = re.sub(
            rf'<g\s+id="{re.escape(gid)}">',
            f'<g id="{gid}" clip-path="url(#forersi-sweep-clip-{uid})">',
            svg,
            count=1,
        )

    fx_layers: list[str] = [f'  <g class="forersi-kinetic-fx-{uid}" pointer-events="none">']
    if peak_pt is not None:
        px_pt, py_pt = peak_pt
        for begin_s, stroke_col in ((1.45, "#0ea5e9"), (2.65, "#1668dc")):
            fx_layers.append(
                f'    <circle cx="{px_pt:.3f}" cy="{py_pt:.3f}" r="4.0" fill="none" '
                f'stroke="{stroke_col}" stroke-width="1.45" opacity="0">'
                f'<animate attributeName="r" values="4.0;14.5" dur="2.4s" begin="{begin_s:.2f}s" repeatCount="indefinite"/>'
                f'<animate attributeName="opacity" values="0.76;0.28;0" keyTimes="0;0.55;1" dur="2.4s" begin="{begin_s:.2f}s" repeatCount="indefinite"/>'
                f'<animate attributeName="stroke-width" values="1.65;0.55" dur="2.4s" begin="{begin_s:.2f}s" repeatCount="indefinite"/>'
                f"</circle>"
            )

    if has_multi_point_path:
        escaped_path = frontier_path_d.replace('"', "&quot;")
        fx_layers.append(
            f'    <g opacity="0">'
            f'<animate attributeName="opacity" values="0;0.96;0.96;0" keyTimes="0;0.08;0.88;1" dur="3.6s" begin="0.18s" repeatCount="indefinite"/>'
            f'<circle r="11.5" fill="url(#forersi-comet-grad-{uid})"/>'
            f'<circle r="3.2" fill="#ffffff" stroke="#1668dc" stroke-width="1.35"/>'
            f'<animateMotion dur="3.6s" begin="0.18s" repeatCount="indefinite" '
            f'calcMode="spline" keyTimes="0;1" keySplines="0.30 0.05 0.22 1" path="{escaped_path}"/>'
            f"</g>"
        )

    fx_layers.append("  </g>\n")
    if len(fx_layers) > 2:
        close_idx = svg.rfind("</svg>")
        if close_idx != -1:
            svg = svg[:close_idx] + "\n".join(fx_layers) + svg[close_idx:]

    return svg.encode("utf-8")


def encode_animated_apng(
    rgba_base: np.ndarray,
    rgba_final: np.ndarray,
    *,
    frontier_img_pts: Sequence[tuple[float, float]],
    peak_img_pt: tuple[float, float] | None,
    reveal_bounds_px: tuple[int, int, int, int],
) -> bytes:
    """Synthesize a 240-DPI Animated PNG (APNG) with full `IDAT` static fallback and delta frames.

    `rgba_final` is stored as the non-`fcTL` default `IDAT` image (`default_image=True`) so static
    PNG decoders and terminal Kitty image overlays display the complete final figure immediately,
    while APNG viewers play the progressive sweep, photonic comet, and peak radar pulse loop.
    """
    poster_im = Image.fromarray(rgba_final, "RGBA")
    base_im = Image.fromarray(rgba_base, "RGBA")
    height, width = rgba_final.shape[:2]
    rx0, ry0, rx1, ry1 = reveal_bounds_px
    rx0 = max(0, min(width - 1, rx0))
    rx1 = max(rx0 + 1, min(width, rx1))
    ry0 = max(0, min(height - 1, ry0))
    ry1 = max(ry0 + 1, min(height, ry1))

    arc_pts, cumulative_s, total_len = build_polyline_arclength(frontier_img_pts)
    frames: list[Image.Image] = []
    durations_ms: list[int] = [0]  # Duration slot 0 corresponds to `default_image=True` poster.

    # Phase 1: Eased left-to-right frontier sweep with feathered edge and leading photonic spark.
    sweep_steps = 6
    feather_px = 28
    ramp_u16 = (
        np.round(np.linspace(256.0, 0.0, feather_px)).astype(np.uint16).reshape((1, feather_px, 1))
    )

    for step_idx in range(1, sweep_steps + 1):
        t = step_idx / sweep_steps
        eased = 1.0 - (1.0 - t) ** 2.4
        x_cut = round(rx0 + eased * (rx1 - rx0))
        frame_im = base_im.copy()
        solid_end = max(rx0, x_cut - feather_px)
        if solid_end > rx0:
            frame_im.paste(poster_im.crop((rx0, ry0, solid_end, ry1)), (rx0, ry0))
        blend_start = solid_end
        blend_end = min(width, x_cut)
        span = blend_end - blend_start
        if span > 0:
            alpha = ramp_u16[:, :span, :]
            base_strip = np.ascontiguousarray(rgba_base[ry0:ry1, blend_start:blend_end]).astype(
                np.uint16
            )
            final_strip = np.ascontiguousarray(rgba_final[ry0:ry1, blend_start:blend_end]).astype(
                np.uint16
            )
            blended = ((base_strip * (256 - alpha) + final_strip * alpha + 128) >> 8).astype(
                np.uint8
            )
            frame_im.paste(Image.fromarray(blended, "RGBA"), (blend_start, ry0))

        comet_pt, trail_pts = sample_frontier_at_x(arc_pts, float(x_cut))
        if comet_pt is not None:
            draw_photonic_comet(frame_im, comet_pt, trail_pts=trail_pts, scale=1.0)
        frames.append(frame_im)
        durations_ms.append(105)

    # Phase 2: Complete readable chart with dual expanding radar pulses on Peak & gliding comet.
    pulse_steps = 4
    for p_idx in range(pulse_steps):
        u = p_idx / max(1, pulse_steps - 1)
        frame_im = poster_im.copy()
        if peak_img_pt is not None:
            px, py = peak_img_pt
            for ring_offset, rgb in ((0.0, (14, 165, 233)), (0.45, (22, 104, 220))):
                phase = (u + ring_offset) % 1.0
                radius = 10.5 + 24.5 * phase
                alpha_f = 0.74 * ((1.0 - phase) ** 1.45)
                if alpha_f > 0.03:
                    composite_antialiased_ring(
                        frame_im,
                        (px, py),
                        radius=radius,
                        stroke_px=3.0 * (1.0 - 0.45 * phase),
                        rgb=rgb,
                        alpha=alpha_f,
                    )
        if total_len > 4.0:
            comet_s = total_len * (0.12 + 0.88 * u)
            c_pt, c_trail = sample_frontier_at_arclength(arc_pts, cumulative_s, comet_s)
            if c_pt is not None:
                draw_photonic_comet(frame_im, c_pt, trail_pts=c_trail, scale=0.88)
        frames.append(frame_im)
        durations_ms.append(210)

    # Phase 3: Crisp full-chart showcase hold before looping.
    frames.append(poster_im)
    durations_ms.append(1450)

    out = io.BytesIO()
    poster_im.save(
        out,
        format="PNG",
        save_all=True,
        default_image=True,
        append_images=frames,
        duration=durations_ms,
        loop=0,
        compress_level=1,
    )
    return out.getvalue()


def build_polyline_arclength(
    pts: Sequence[tuple[float, float]],
) -> tuple[list[tuple[float, float]], list[float], float]:
    """Return deduplicated polyline points, cumulative pixel arc-lengths, and total length."""
    cleaned: list[tuple[float, float]] = []
    cum: list[float] = []
    total = 0.0
    for x, y in pts:
        fx, fy = float(x), float(y)
        if not (math.isfinite(fx) and math.isfinite(fy)):
            continue
        if cleaned:
            dx = fx - cleaned[-1][0]
            dy = fy - cleaned[-1][1]
            seg = math.hypot(dx, dy)
            if seg < 0.25:
                continue
            total += seg
        cleaned.append((fx, fy))
        cum.append(total)
    return cleaned, cum, total


def sample_frontier_at_x(
    pts: Sequence[tuple[float, float]],
    x_target: float,
    *,
    trail_px: float = 64.0,
) -> tuple[tuple[float, float] | None, list[tuple[float, float]]]:
    """Interpolate the frontier polyline at horizontal scan position `x_target` plus trailing tail."""
    if not pts:
        return None, []
    if len(pts) == 1 or x_target <= pts[0][0]:
        return pts[0], [pts[0]]

    head: tuple[float, float] = pts[-1]
    prefix: list[tuple[float, float]] = [pts[0]]
    for idx in range(1, len(pts)):
        x0, y0 = pts[idx - 1]
        x1, y1 = pts[idx]
        if x1 < x_target - 1e-6:
            prefix.append((x1, y1))
            continue
        dx = x1 - x0
        t = ((x_target - x0) / dx) if abs(dx) > 1e-6 else 1.0
        t = max(0.0, min(1.0, t))
        head = (x0 + t * dx, y0 + t * (y1 - y0))
        prefix.append(head)
        break
    else:
        head = pts[-1]

    return head, trim_trailing_polyline(prefix, trail_px)


def sample_frontier_at_arclength(
    pts: Sequence[tuple[float, float]],
    cumulative_s: Sequence[float],
    s_target: float,
    *,
    trail_px: float = 68.0,
) -> tuple[tuple[float, float] | None, list[tuple[float, float]]]:
    """Interpolate `(x, y)` and a trailing tail segment at arc-length `s_target` along `pts`."""
    if not pts:
        return None, []
    if len(pts) == 1 or s_target <= 0.0:
        return pts[0], [pts[0]]

    prefix: list[tuple[float, float]] = [pts[0]]
    head = pts[-1]
    for idx in range(1, len(pts)):
        s0 = cumulative_s[idx - 1]
        s1 = cumulative_s[idx]
        x0, y0 = pts[idx - 1]
        x1, y1 = pts[idx]
        if s1 < s_target - 1e-6:
            prefix.append((x1, y1))
            continue
        ds = s1 - s0
        t = ((s_target - s0) / ds) if ds > 1e-6 else 1.0
        t = max(0.0, min(1.0, t))
        head = (x0 + t * (x1 - x0), y0 + t * (y1 - y0))
        prefix.append(head)
        break

    return head, trim_trailing_polyline(prefix, trail_px)


def trim_trailing_polyline(
    prefix: Sequence[tuple[float, float]],
    trail_px: float,
) -> list[tuple[float, float]]:
    """Keep the trailing `trail_px` pixels ending at `prefix[-1]` for comet streak rendering."""
    if len(prefix) <= 1:
        return list(prefix)
    rev: list[tuple[float, float]] = [prefix[-1]]
    rem = trail_px
    for idx in range(len(prefix) - 1, 0, -1):
        x1, y1 = prefix[idx]
        x0, y0 = prefix[idx - 1]
        seg = math.hypot(x1 - x0, y1 - y0)
        if seg <= rem:
            rev.append((x0, y0))
            rem -= seg
        else:
            if seg > 1e-6 and rem > 0.5:
                u = rem / seg
                rev.append((x1 - u * (x1 - x0), y1 - u * (y1 - y0)))
            break
    rev.reverse()
    return rev


def composite_antialiased_ring(
    image: Image.Image,
    center: tuple[float, float],
    *,
    radius: float,
    stroke_px: float,
    rgb: tuple[int, int, int],
    alpha: float,
) -> None:
    """Alpha-composite a smooth analytical radial ring centered at `center` without pixel staircases."""
    pad = math.ceil(radius + stroke_px + 3.0)
    cx, cy = center
    x0 = max(0, math.floor(cx) - pad)
    y0 = max(0, math.floor(cy) - pad)
    x1 = min(image.width, math.ceil(cx) + pad + 1)
    y1 = min(image.height, math.ceil(cy) + pad + 1)
    if x1 <= x0 or y1 <= y0:
        return

    yy, xx = np.ogrid[y0:y1, x0:x1]
    dist = np.hypot(xx - cx, yy - cy)
    half_w = max(0.75, stroke_px * 0.5)
    band = np.clip(1.0 - np.abs(dist - radius) / (half_w + 0.85), 0.0, 1.0)
    a_patch = (band**1.25) * float(alpha)
    patch = np.zeros((y1 - y0, x1 - x0, 4), dtype=np.uint8)
    patch[..., 0] = rgb[0]
    patch[..., 1] = rgb[1]
    patch[..., 2] = rgb[2]
    patch[..., 3] = np.clip(np.round(a_patch * 255.0), 0, 255).astype(np.uint8)
    image.alpha_composite(Image.fromarray(patch, "RGBA"), dest=(x0, y0))


def draw_photonic_comet(
    image: Image.Image,
    center: tuple[float, float],
    *,
    trail_pts: Sequence[tuple[float, float]] = (),
    scale: float = 1.0,
) -> None:
    """Composite a smooth Gaussian cyan-sapphire photonic bloom spark and tapered tail onto `image`."""
    if len(trail_pts) >= 2:
        draw = ImageDraw.Draw(image, "RGBA")
        segs = len(trail_pts) - 1
        for idx in range(segs):
            frac = (idx + 1) / segs
            alpha = round(145.0 * (frac**1.65))
            lw = max(2, round((2.2 + 4.4 * frac) * scale))
            draw.line(
                [trail_pts[idx], trail_pts[idx + 1]],
                fill=(56, 189, 248, alpha),
                width=lw,
            )

    cx, cy = center
    pad = math.ceil(30.0 * scale)
    x0 = max(0, math.floor(cx) - pad)
    y0 = max(0, math.floor(cy) - pad)
    x1 = min(image.width, math.ceil(cx) + pad + 1)
    y1 = min(image.height, math.ceil(cy) + pad + 1)
    if x1 <= x0 or y1 <= y0:
        return

    yy, xx = np.ogrid[y0:y1, x0:x1]
    r = np.hypot(xx - cx, yy - cy) / max(0.35, scale)
    outer_glow = 0.44 * np.exp(-((r / 15.5) ** 2))
    mid_sapphire = 0.72 * np.exp(-((r / 7.6) ** 2))
    white_core = np.clip(1.0 - np.maximum(0.0, r - 3.2) / 1.8, 0.0, 1.0)

    a_tot = np.clip(outer_glow + mid_sapphire * 0.65 + white_core * 0.95, 0.0, 1.0)
    w_core = white_core
    w_mid = np.clip(mid_sapphire * (1.0 - w_core), 0.0, 1.0)
    w_out = np.clip(1.0 - w_core - w_mid, 0.0, 1.0)

    red = 255.0 * w_core + 22.0 * w_mid + 56.0 * w_out
    green = 255.0 * w_core + 104.0 * w_mid + 189.0 * w_out
    blue = 255.0 * w_core + 220.0 * w_mid + 248.0 * w_out

    patch = np.zeros((y1 - y0, x1 - x0, 4), dtype=np.uint8)
    patch[..., 0] = np.clip(np.round(red), 0, 255).astype(np.uint8)
    patch[..., 1] = np.clip(np.round(green), 0, 255).astype(np.uint8)
    patch[..., 2] = np.clip(np.round(blue), 0, 255).astype(np.uint8)
    patch[..., 3] = np.clip(np.round(a_tot * 255.0), 0, 255).astype(np.uint8)
    image.alpha_composite(Image.fromarray(patch, "RGBA"), dest=(x0, y0))
