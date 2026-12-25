# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Animated vector SVG enrichment for progress charts.

Transforms Matplotlib milestone and search-trajectory figures into `<stem>-{milestones,search}.svg`
files using pure declarative CSS + SMIL vector animation with scoped `<defs>`, smooth curtain and
stroke-draw reveal, staggered node callouts, a continuous photonic comet gliding along the frontier
path, and concentric radar pulses on the peak node.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping

__all__ = [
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
    "forersi-activity-leases",
    "forersi-activity-bars",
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
    """Inject scoped CSS + SMIL frontier animations, photonic comet, and peak radar rings into `raw_svg`.

    Called outside `_CHART_RENDER_LOCK` by `progress_charts._finalize_kinetic_bundle`. Returns UTF-8
    SVG bytes with `prefers-reduced-motion: reduce` fallback and scoped `<defs>` IDs so multiple
    inline SVGs never collide on one page.
    """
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

    callout_css_rules = [
        f"#{gid} {{ opacity: 0; animation: forersiCallout-{uid} 0.52s "
        f"cubic-bezier(0.22, 1, 0.36, 1) {delay_s:.3f}s forwards; }}"
        for gid, delay_s in (callout_delays or {}).items()
    ]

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

    # Stage: clip dynamic data groups cleanly with the animated left-to-right sweep curtain.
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
