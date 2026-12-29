# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Palette hierarchy, spring-damping kinematics, perceptual camera zoom, and AABB morph layout verifier.

Verification flow:
    PaletteHierarchySpec --> audit_palette_hierarchy (WCAG contrast + tonal fill vs wireframe/neon)
    SpringSpec           --> damping_ratio & peak_overshoot + exponential_decay_step + perceptual_camera_zoom
    MorphTermTrack[]     --> resolve_morph_track_arc_lifts + staggered_arc_morph_state + audit_stage_layout
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

__all__ = [
    "BoundingBox2D",
    "LayoutAuditReport",
    "MorphTermTrack",
    "PaletteAuditReport",
    "PaletteHierarchySpec",
    "SpringSpec",
    "audit_palette_hierarchy",
    "audit_stage_layout",
    "compute_track_arc_lift_px",
    "exponential_decay_step",
    "perceptual_camera_zoom",
    "resolve_morph_track_arc_lifts",
    "staggered_arc_morph_state",
    "wcag_contrast_ratio",
]

_REMOVED_EXIT_END_P = 0.35
_CONSERVED_MOVE_START_P = 0.20
_CONSERVED_MOVE_END_P = 0.80
_ADDED_ENTRY_START_P = 0.75
_BOX_EMIT_OPACITY = 0.15


@dataclass(frozen=True, slots=True)
class PaletteHierarchySpec:
    """Color and volumetric layer specification for one programmatic animation scene."""

    background_hex: str
    primary_text_hex: str
    active_accent_hexes: tuple[str, ...]
    volumetric_fill_alphas: tuple[float, ...]
    hero_height_ratio: float
    inactive_context_opacity: float = 0.24


@dataclass(frozen=True, slots=True)
class PaletteAuditReport:
    """Audit result separating rich layered palettes from bare wireframes and neon clutter."""

    is_balanced_rich_palette: bool
    text_contrast_ratio: float
    min_accent_contrast_ratio: float
    violations: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class SpringSpec:
    """Second-order harmonic oscillator parameters `m * x'' + c * x' + k * (x - x*) = 0`."""

    mass: float
    stiffness: float
    damping: float

    def __post_init__(self) -> None:
        if self.mass <= 0.0 or not math.isfinite(self.mass):
            raise ValueError(f"mass must be finite and > 0, got {self.mass}")
        if self.stiffness <= 0.0 or not math.isfinite(self.stiffness):
            raise ValueError(f"stiffness must be finite and > 0, got {self.stiffness}")
        if self.damping < 0.0 or not math.isfinite(self.damping):
            raise ValueError(f"damping must be finite and >= 0, got {self.damping}")

    @property
    def damping_ratio(self) -> float:
        """Return dimensionless damping ratio `zeta = c / (2 * sqrt(m * k))`."""
        return self.damping / (2.0 * math.sqrt(self.mass * self.stiffness))

    @property
    def peak_overshoot(self) -> float:
        """Return analytical step-response fractional peak overshoot `M_p`."""
        zeta = self.damping_ratio
        if zeta >= 1.0:
            return 0.0
        if zeta <= 0.0:
            return 1.0
        return math.exp((-math.pi * zeta) / math.sqrt(1.0 - zeta * zeta))


@dataclass(frozen=True, slots=True)
class BoundingBox2D:
    """Axis-aligned 2D stage bounding box `(left, top, right, bottom)` in stage coordinates."""

    label: str
    left: float
    top: float
    right: float
    bottom: float
    opacity: float = 1.0

    def __post_init__(self) -> None:
        if self.right < self.left or self.bottom < self.top:
            raise ValueError(f"Invalid BoundingBox2D bounds for {self.label!r}")


@dataclass(frozen=True, slots=True)
class MorphTermTrack:
    """One equation sub-expression classified as `'removed'`, `'conserved'`, or `'added'`.

    `arc_lift_px` is signed in stage coordinates (`+x` right, `+y` down): positive values lift
    upward (`-y`) and negative values arc downward (`+y`).
    """

    key: str
    role: str
    start_center: tuple[float, float]
    end_center: tuple[float, float]
    size: tuple[float, float]
    arc_lift_px: float = 0.0


@dataclass(frozen=True, slots=True)
class LayoutAuditReport:
    """Spatial collision and safe-margin verification report for one rendered frame."""

    is_collision_free: bool
    out_of_margin_labels: tuple[str, ...]
    overlapping_pairs: tuple[tuple[str, str], ...]


def wcag_contrast_ratio(hex_a: str, hex_b: str) -> float:
    """Return WCAG 2.1 contrast ratio `(L_bright + 0.05) / (L_dark + 0.05)` in `[1, 21]`."""
    lum_a = _relative_luminance(_parse_hex_rgb(hex_a))
    lum_b = _relative_luminance(_parse_hex_rgb(hex_b))
    bright, dark = (lum_a, lum_b) if lum_a >= lum_b else (lum_b, lum_a)
    return (bright + 0.05) / (dark + 0.05)


def audit_palette_hierarchy(spec: PaletteHierarchySpec) -> PaletteAuditReport:
    """Verify five-layer tonal richness, WCAG contrast, and semantic hue restraint.

    Rejects both bare monochrome wireframes (volumetric fills `< 0.08`, undersized hero `< 0.38`,
    or `< 2` semantic accent hues) and garish neon overload (`> 3` competing accent hues, opaque
    fills `> 0.65`, pure `#FFFFFF` / `#000000` unshaded ground, `>= 2` full-saturation RGB neon
    primaries, or inactive context opacity outside `[0.15, 0.35]`).
    """
    violations: list[str] = []
    bg_rgb = _parse_hex_rgb(spec.background_hex)
    text_contrast = wcag_contrast_ratio(spec.background_hex, spec.primary_text_hex)
    if text_contrast < 4.5:
        violations.append("low_primary_text_contrast")

    if bg_rgb in ((255, 255, 255), (0, 0, 0)):
        violations.append("stark_unshaded_ground")

    if not spec.volumetric_fill_alphas or max(spec.volumetric_fill_alphas) < 0.08:
        violations.append("bare_wireframe_missing_volumetric_fill")
    if any(alpha > 0.65 for alpha in spec.volumetric_fill_alphas):
        violations.append("opaque_fill_blocks_grid_and_vectors")

    if len(spec.active_accent_hexes) < 2:
        violations.append("monochrome_lack_of_semantic_hue_separation")
    elif len(spec.active_accent_hexes) > 3:
        violations.append("multi_hue_neon_overload")

    accent_contrasts = [
        wcag_contrast_ratio(spec.background_hex, hue) for hue in spec.active_accent_hexes
    ]
    min_accent_contrast = min(accent_contrasts) if accent_contrasts else 1.0
    if min_accent_contrast < 3.0:
        violations.append("low_graphical_accent_contrast")

    neon_count = sum(
        1 for hue in spec.active_accent_hexes if _hsv_saturation(_parse_hex_rgb(hue)) > 0.94
    )
    if neon_count >= 2:
        violations.append("harsh_full_saturation_neon_primaries")

    if spec.hero_height_ratio < 0.38:
        violations.append("undersized_hero_empty_stage")
    if not (0.15 <= spec.inactive_context_opacity <= 0.35):
        violations.append("missing_focus_staging_opacity_retreat")

    return PaletteAuditReport(
        is_balanced_rich_palette=not violations,
        text_contrast_ratio=text_contrast,
        min_accent_contrast_ratio=min_accent_contrast,
        violations=tuple(violations),
    )


def exponential_decay_step(
    current: float,
    target: float,
    *,
    decay_rate: float,
    dt_seconds: float,
) -> float:
    """Advance `current` toward `target` using frame-rate-independent exponential decay."""
    if decay_rate < 0.0 or dt_seconds < 0.0:
        raise ValueError("decay_rate and dt_seconds must be >= 0.")
    return target + (current - target) * math.exp(-decay_rate * dt_seconds)


def perceptual_camera_zoom(z_start: float, z_end: float, eased_progress: float) -> float:
    """Interpolate camera zoom logarithmically `z_0 * (z_1 / z_0)^u` for uniform visual expansion."""
    if z_start <= 0.0 or z_end <= 0.0:
        raise ValueError("Camera zoom bounds must be strictly positive.")
    u = min(1.0, max(0.0, eased_progress))
    return z_start * math.pow(z_end / z_start, u)


def resolve_morph_track_arc_lifts(
    tracks: Sequence[MorphTermTrack],
    *,
    gutter_px: float = 4.0,
    visible_opacity_threshold: float = 0.18,
    safety_pad_px: float = 1.0,
    stage_height: float = 450.0,
    safe_margin_y: float = 36.0,
) -> tuple[MorphTermTrack, ...]:
    """Coordinate signed `arc_lift_px` across all conserved tracks for in-margin 2D AABB non-overlap.

    Preserves any pre-assigned `arc_lift_px != 0.0` as fixed anchors and locks un-lifted conserved
    tracks in descending travel-distance order against all concurrently visible obstacles. For each
    track, computes every obstacle's exact open forbidden lift interval `(U_j, L_j)` over `[u_x0, u_x1]`
    via convex endpoint bounds, raising `ValueError` whenever topological endpoint pins or vertical
    stage margins `[safe_margin_y, stage_height - safe_margin_y]` eliminate both bypass directions.
    """
    working = list(tracks)
    solve_indices = [
        idx
        for idx, item in enumerate(working)
        if item.role == "conserved" and abs(item.arc_lift_px) <= 1e-12
    ]
    solve_indices.sort(
        key=lambda idx: (
            -math.hypot(
                working[idx].end_center[0] - working[idx].start_center[0],
                working[idx].end_center[1] - working[idx].start_center[1],
            ),
            idx,
        )
    )

    for idx in solve_indices:
        solved_lift = _solve_single_track_lift(
            idx,
            working,
            gutter_px=gutter_px,
            visible_opacity_threshold=visible_opacity_threshold,
            safety_pad_px=safety_pad_px,
            stage_height=stage_height,
            safe_margin_y=safe_margin_y,
        )
        if solved_lift != working[idx].arc_lift_px:
            item = working[idx]
            working[idx] = MorphTermTrack(
                key=item.key,
                role=item.role,
                start_center=item.start_center,
                end_center=item.end_center,
                size=item.size,
                arc_lift_px=solved_lift,
            )
    return tuple(working)


def compute_track_arc_lift_px(
    moving_key: str,
    tracks: Sequence[MorphTermTrack],
    *,
    gutter_px: float = 4.0,
    visible_opacity_threshold: float = 0.18,
    safety_pad_px: float = 1.0,
    stage_height: float = 450.0,
    safe_margin_y: float = 36.0,
) -> float:
    """Derive coordinated signed `arc_lift_px` for `moving_key` across its horizontal-overlap component.

    Delegates to `resolve_morph_track_arc_lifts` over the connected component of tracks horizontally
    overlapping `moving_key` (resetting `moving_key`'s own lift to `0.0` before solving) so batch,
    parallel per-track, and sequential per-track invocations all yield collision-free 2D arcs.
    """
    target_idx = next(
        (idx for idx, t in enumerate(tracks) if t.key == moving_key and t.role == "conserved"),
        None,
    )
    if target_idx is None:
        raise ValueError(f"Track {moving_key!r} must exist with role='conserved'.")

    component = [target_idx]
    visited = {target_idx}
    queue = [target_idx]
    while queue:
        cur = queue.pop()
        for other_idx, other in enumerate(tracks):
            if other_idx in visited:
                continue
            if _tracks_horizontally_overlap(
                tracks[cur],
                other,
                gutter_px=gutter_px,
                visible_opacity_threshold=visible_opacity_threshold,
            ):
                visited.add(other_idx)
                component.append(other_idx)
                queue.append(other_idx)

    component.sort()
    sub_tracks: list[MorphTermTrack] = []
    local_target = 0
    for local_idx, orig_idx in enumerate(component):
        item = tracks[orig_idx]
        if orig_idx == target_idx:
            local_target = local_idx
            sub_tracks.append(
                MorphTermTrack(
                    key=item.key,
                    role=item.role,
                    start_center=item.start_center,
                    end_center=item.end_center,
                    size=item.size,
                    arc_lift_px=0.0,
                )
            )
        else:
            sub_tracks.append(item)

    resolved = resolve_morph_track_arc_lifts(
        sub_tracks,
        gutter_px=gutter_px,
        visible_opacity_threshold=visible_opacity_threshold,
        safety_pad_px=safety_pad_px,
        stage_height=stage_height,
        safe_margin_y=safe_margin_y,
    )
    return resolved[local_target].arc_lift_px


def staggered_arc_morph_state(
    tracks: Sequence[MorphTermTrack],
    progress: float,
    *,
    staggered: bool = True,
) -> tuple[BoundingBox2D, ...]:
    """Evaluate active term bounding boxes at normalized morph progress `progress in [0, 1]`.

    When `staggered=True`, runs 3-phase windows (`0..0.35` exit, `0.20..0.80` arc migration,
    `0.75..1.00` entry). When `staggered=False`, simulates naive linear `[0..1]` cross-sliding.
    """
    p = min(1.0, max(0.0, progress))
    boxes: list[BoundingBox2D] = []
    for item in tracks:
        w, h = item.size
        if item.role == "removed":
            alpha = max(0.0, 1.0 - (p / _REMOVED_EXIT_END_P if staggered else p))
            cx, cy = item.start_center
        elif item.role == "added":
            alpha = (
                min(1.0, max(0.0, (p - _ADDED_ENTRY_START_P) / (1.0 - _ADDED_ENTRY_START_P)))
                if staggered
                else p
            )
            cx, cy = item.end_center
        elif item.role == "conserved":
            u = _eased_conserved_u(p) if staggered else p
            lift = item.arc_lift_px * math.sin(math.pi * u) if staggered else 0.0
            cx = item.start_center[0] + (item.end_center[0] - item.start_center[0]) * u
            cy = item.start_center[1] + (item.end_center[1] - item.start_center[1]) * u - lift
            alpha = 1.0
        else:
            raise ValueError(f"Unknown MorphTermTrack role {item.role!r}")

        if alpha >= _BOX_EMIT_OPACITY:
            boxes.append(
                BoundingBox2D(
                    label=item.key,
                    left=cx - 0.5 * w,
                    top=cy - 0.5 * h,
                    right=cx + 0.5 * w,
                    bottom=cy + 0.5 * h,
                    opacity=alpha,
                )
            )
    return tuple(boxes)


def audit_stage_layout(
    boxes: Sequence[BoundingBox2D],
    *,
    stage_width: float = 800.0,
    stage_height: float = 450.0,
    safe_margin_x: float = 40.0,
    safe_margin_y: float = 36.0,
    min_gutter_px: float = 4.0,
    visible_opacity_threshold: float = 0.18,
) -> LayoutAuditReport:
    """Verify safe viewport margins and pairwise AABB non-overlap for visible elements."""
    visible = [b for b in boxes if b.opacity >= visible_opacity_threshold]
    out_of_margin: list[str] = []
    for box in visible:
        if (
            box.left < safe_margin_x
            or box.right > stage_width - safe_margin_x
            or box.top < safe_margin_y
            or box.bottom > stage_height - safe_margin_y
        ):
            out_of_margin.append(box.label)

    overlaps: list[tuple[str, str]] = []
    half_g = 0.5 * max(0.0, min_gutter_px)
    for i in range(len(visible)):
        a = visible[i]
        for j in range(i + 1, len(visible)):
            b = visible[j]
            ix = min(a.right + half_g, b.right + half_g) - max(a.left - half_g, b.left - half_g)
            iy = min(a.bottom + half_g, b.bottom + half_g) - max(a.top - half_g, b.top - half_g)
            if ix > 0.0 and iy > 0.0:
                overlaps.append((a.label, b.label))

    return LayoutAuditReport(
        is_collision_free=(not out_of_margin and not overlaps),
        out_of_margin_labels=tuple(out_of_margin),
        overlapping_pairs=tuple(overlaps),
    )


def _parse_hex_rgb(raw_hex: str) -> tuple[int, int, int]:
    clean = raw_hex.strip().lstrip("#")
    if len(clean) == 3:
        clean = "".join(ch * 2 for ch in clean)
    if len(clean) != 6:
        raise ValueError(f"Expected 6-digit hex color, got {raw_hex!r}")
    return int(clean[0:2], 16), int(clean[2:4], 16), int(clean[4:6], 16)


def _relative_luminance(rgb: tuple[int, int, int]) -> float:
    lin: list[float] = []
    for channel in rgb:
        s = channel / 255.0
        lin.append(s / 12.92 if s <= 0.04045 else math.pow((s + 0.055) / 1.055, 2.4))
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def _hsv_saturation(rgb: tuple[int, int, int]) -> float:
    hi = max(rgb)
    if hi == 0:
        return 0.0
    return (hi - min(rgb)) / float(hi)


def _eased_conserved_u(progress: float) -> float:
    span = _CONSERVED_MOVE_END_P - _CONSERVED_MOVE_START_P
    raw_u = min(1.0, max(0.0, (progress - _CONSERVED_MOVE_START_P) / span))
    return raw_u * raw_u * (3.0 - 2.0 * raw_u)


def _linear_abs_lt_interval(d0: float, d1: float, bound: float) -> tuple[float, float] | None:
    if bound <= 0.0:
        return None
    delta = d1 - d0
    if abs(delta) <= 1e-12:
        return (0.0, 1.0) if abs(d0) < bound else None
    u_low = (-bound - d0) / delta
    u_high = (bound - d0) / delta
    lo = max(0.0, min(u_low, u_high))
    hi = min(1.0, max(u_low, u_high))
    return (lo, hi) if lo < hi else None


def _pair_relative_kinematics(
    track_a: MorphTermTrack,
    track_b: MorphTermTrack,
    *,
    visible_opacity_threshold: float,
) -> tuple[float, float, float, float, float, float, float] | None:
    """Return `(u_vis_0, u_vis_1, dx0, dx1, dy0, dy1, b_lift)` when `track_a` and `track_b` can coexist."""
    vis_alpha = max(_BOX_EMIT_OPACITY, visible_opacity_threshold)

    def _window_and_anchors(
        item: MorphTermTrack,
    ) -> tuple[float, float, tuple[float, float], tuple[float, float], float]:
        if item.role == "conserved":
            return 0.0, 1.0, item.start_center, item.end_center, item.arc_lift_px
        if item.role == "removed":
            p_end = _REMOVED_EXIT_END_P * (1.0 - vis_alpha)
            return 0.0, _eased_conserved_u(p_end), item.start_center, item.start_center, 0.0
        if item.role == "added":
            p_start = _ADDED_ENTRY_START_P + vis_alpha * (1.0 - _ADDED_ENTRY_START_P)
            return _eased_conserved_u(p_start), 1.0, item.end_center, item.end_center, 0.0
        raise ValueError(f"Unknown MorphTermTrack role {item.role!r}")

    ua0, ua1, a_start, a_end, _a_lift = _window_and_anchors(track_a)
    ub0, ub1, b_start, b_end, b_lift = _window_and_anchors(track_b)
    u_vis_0 = max(ua0, ub0)
    u_vis_1 = min(ua1, ub1)
    if u_vis_0 > u_vis_1:
        return None
    return (
        u_vis_0,
        u_vis_1,
        a_start[0] - b_start[0],
        a_end[0] - b_end[0],
        a_start[1] - b_start[1],
        a_end[1] - b_end[1],
        b_lift,
    )


def _tracks_horizontally_overlap(
    track_a: MorphTermTrack,
    track_b: MorphTermTrack,
    *,
    gutter_px: float,
    visible_opacity_threshold: float,
) -> bool:
    kin = _pair_relative_kinematics(
        track_a, track_b, visible_opacity_threshold=visible_opacity_threshold
    )
    if kin is None:
        return False
    u_vis_0, u_vis_1, dx0, dx1, _dy0, _dy1, _b_lift = kin
    w_clear = 0.5 * (track_a.size[0] + track_b.size[0]) + max(0.0, gutter_px)
    if u_vis_0 == u_vis_1:
        return abs(dx0 + (dx1 - dx0) * u_vis_0) < w_clear
    x_overlap = _linear_abs_lt_interval(dx0, dx1, w_clear)
    if x_overlap is None:
        return False
    return max(x_overlap[0], u_vis_0) < min(x_overlap[1], u_vis_1)


def _sin_pi(u: float) -> float:
    """Evaluate `sin(pi * u)` symmetrically on `(0, 1)` without precision loss near `u = 1`."""
    if u <= 0.0 or u >= 1.0:
        return 0.0
    return math.sin(math.pi * (1.0 - u)) if u > 0.5 else math.sin(math.pi * u)


def _required_directional_relative_amp(
    sigma: float,
    u_x0: float,
    u_x1: float,
    dy0: float,
    dy1: float,
    h_clear: float,
    safety_pad_px: float,
) -> float:
    """Compute exact minimum `c_sigma = sigma * (h_A - h_B)` clearing `[u_x0, u_x1]` on side `sigma`.

    Uses the continuous affine safety margin `p(u) = (1 - u) * p0 + u * p1` (`p_i = min(pad,
    -0.5 * raw_n_i)` when `raw_n_i <= 0`, else `pad` with `inf` when the overlap touches that
    endpoint) so `N_req(u)` stays affine linear without `1 / sin(pi * u)` step singularities
    at `0 < u_x0 << 1` or `0 < 1 - u_x1 << 1`.
    """
    raw_n0 = h_clear + sigma * dy0
    raw_n1 = h_clear + sigma * dy1
    pad = max(0.0, safety_pad_px)
    if raw_n0 <= 0.0:
        p0 = min(pad, -0.5 * raw_n0)
    else:
        if u_x0 <= 0.0:
            return math.inf
        p0 = pad

    if raw_n1 <= 0.0:
        p1 = min(pad, -0.5 * raw_n1)
    else:
        if u_x1 >= 1.0:
            return math.inf
        p1 = pad

    n0 = raw_n0 + p0
    n1 = raw_n1 + p1
    slope = n1 - n0
    n_at_0 = n0 + slope * u_x0
    n_at_1 = n0 + slope * u_x1

    if max(n_at_0, n_at_1) > 0.0:
        c_req = 0.0
        if u_x0 <= 0.0 and n0 == 0.0:
            c_req = max(c_req, slope / math.pi)
        elif n_at_0 > 0.0:
            s0 = _sin_pi(u_x0)
            if s0 <= 0.0:
                return math.inf
            c_req = max(c_req, n_at_0 / s0)
        if u_x1 >= 1.0 and n1 == 0.0:
            c_req = max(c_req, -slope / math.pi)
        elif n_at_1 > 0.0:
            s1 = _sin_pi(u_x1)
            if s1 <= 0.0:
                return math.inf
            c_req = max(c_req, n_at_1 / s1)
        return c_req

    # Baseline already lies on side `sigma` (`M(u) = -N_req(u) >= 0`); find exact quasiconvex minimum.
    m_slope = -slope

    def _m_val(u: float) -> float:
        return max(0.0, -(n0 + slope * u))

    if u_x0 <= 0.0 and n0 >= -1e-15:
        return -(max(0.0, m_slope) / math.pi)
    if u_x1 >= 1.0 and n1 >= -1e-15:
        return -(max(0.0, -m_slope) / math.pi)

    lo = u_x0 if u_x0 > 0.0 else min(0.5 * u_x1, 1e-12)
    hi = u_x1 if u_x1 < 1.0 else max(1.0 - 0.5 * (1.0 - u_x0), 1.0 - 1e-12)
    if lo >= hi:
        s_lo = _sin_pi(lo)
        return -(_m_val(lo) / s_lo) if s_lo > 0.0 else -math.inf

    def _psi(u: float) -> float:
        return m_slope * _sin_pi(u) - math.pi * _m_val(u) * math.cos(math.pi * u)

    if _psi(lo) >= 0.0:
        q_min = _m_val(lo) / _sin_pi(lo)
    elif _psi(hi) <= 0.0:
        q_min = _m_val(hi) / _sin_pi(hi)
    else:
        left, right = lo, hi
        for _ in range(52):
            mid = 0.5 * (left + right)
            if _psi(mid) <= 0.0:
                left = mid
            else:
                right = mid
        u_star = 0.5 * (left + right)
        q_min = _m_val(u_star) / _sin_pi(u_star)
    return -q_min


def _pair_forbidden_lift_interval(
    moving: MorphTermTrack,
    obs: MorphTermTrack,
    *,
    gutter_px: float,
    visible_opacity_threshold: float,
    safety_pad_px: float,
) -> tuple[float, float] | None:
    """Return open forbidden interval `(U, L)` of `moving.arc_lift_px` against `obs`, or `None`."""
    kin = _pair_relative_kinematics(
        moving, obs, visible_opacity_threshold=visible_opacity_threshold
    )
    if kin is None:
        return None
    u_vis_0, u_vis_1, dx0, dx1, dy0, dy1, obs_lift = kin
    pad_g = max(0.0, gutter_px)
    w_clear = 0.5 * (moving.size[0] + obs.size[0]) + pad_g
    h_clear = 0.5 * (moving.size[1] + obs.size[1]) + pad_g

    if u_vis_0 == u_vis_1:
        dx_e = dx0 + (dx1 - dx0) * u_vis_0
        dy_e = dy0 + (dy1 - dy0) * u_vis_0
        if abs(dx_e) < w_clear and abs(dy_e) < h_clear:
            return (-math.inf, math.inf)
        return None

    x_overlap = _linear_abs_lt_interval(dx0, dx1, w_clear)
    if x_overlap is None:
        return None
    u_x0 = max(x_overlap[0], u_vis_0)
    u_x1 = min(x_overlap[1], u_vis_1)
    if u_x0 >= u_x1:
        return None

    c_pos = _required_directional_relative_amp(1.0, u_x0, u_x1, dy0, dy1, h_clear, safety_pad_px)
    c_neg = _required_directional_relative_amp(-1.0, u_x0, u_x1, dy0, dy1, h_clear, safety_pad_px)
    upper_req = (obs_lift + c_pos) if math.isfinite(c_pos) else math.inf
    lower_cap = (obs_lift - c_neg) if math.isfinite(c_neg) else -math.inf
    return (lower_cap, upper_req)


def _merge_open_intervals(
    intervals: Sequence[tuple[float, float]],
) -> list[tuple[float, float]]:
    merged: list[tuple[float, float]] = []
    for lo, hi in sorted(intervals, key=lambda item: (item[0], item[1])):
        if lo >= hi:
            continue
        if not merged or lo >= merged[-1][1]:
            merged.append((lo, hi))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
    return merged


def _arc_stays_within_vertical_margins(
    track: MorphTermTrack,
    lift_px: float,
    *,
    stage_height: float,
    safe_margin_y: float,
) -> bool:
    y0, y1 = track.start_center[1], track.end_center[1]
    half_h = 0.5 * track.size[1]
    sample_us = [0.0, 1.0]
    if abs(lift_px) > 1e-9:
        cos_arg = (y1 - y0) / (math.pi * lift_px)
        if -1.0 <= cos_arg <= 1.0:
            sample_us.append(math.acos(cos_arg) / math.pi)
    ys = [y0 + (y1 - y0) * u - lift_px * math.sin(math.pi * u) for u in sample_us]
    return (min(ys) - half_h >= safe_margin_y) and (
        max(ys) + half_h <= stage_height - safe_margin_y
    )


def _solve_single_track_lift(
    moving_idx: int,
    tracks: Sequence[MorphTermTrack],
    *,
    gutter_px: float,
    visible_opacity_threshold: float,
    safety_pad_px: float,
    stage_height: float,
    safe_margin_y: float,
) -> float:
    moving = tracks[moving_idx]
    zero_pad_forbidden: list[tuple[float, float]] = []
    for idx, obs in enumerate(tracks):
        if idx == moving_idx:
            continue
        interval = _pair_forbidden_lift_interval(
            moving,
            obs,
            gutter_px=gutter_px,
            visible_opacity_threshold=visible_opacity_threshold,
            safety_pad_px=1e-6,
        )
        if interval is not None:
            zero_pad_forbidden.append(interval)

    zero_merged = _merge_open_intervals(zero_pad_forbidden)
    if not any(lo < 0.0 < hi for lo, hi in zero_merged):
        return 0.0

    padded_forbidden: list[tuple[float, float]] = []
    for idx, obs in enumerate(tracks):
        if idx == moving_idx:
            continue
        interval = _pair_forbidden_lift_interval(
            moving,
            obs,
            gutter_px=gutter_px,
            visible_opacity_threshold=visible_opacity_threshold,
            safety_pad_px=safety_pad_px,
        )
        if interval is not None:
            padded_forbidden.append(interval)

    merged = _merge_open_intervals(padded_forbidden)
    blocking = next(((lo, hi) for lo, hi in merged if lo < 0.0 < hi), None)
    if blocking is None:
        return 0.0

    lo, hi = blocking
    in_margin_candidates = [
        cand
        for cand in (lo, hi)
        if math.isfinite(cand)
        and _arc_stays_within_vertical_margins(
            moving, cand, stage_height=stage_height, safe_margin_y=safe_margin_y
        )
    ]
    if not in_margin_candidates:
        raise ValueError(
            f"Track {moving.key!r} has no in-margin collision-free single-axis vertical arc "
            f"(blocked interval=({lo}, {hi}), safe_y=[{safe_margin_y}, {stage_height - safe_margin_y}]); "
            "use rigid group shift or camera zoom."
        )
    if len(in_margin_candidates) == 1:
        return in_margin_candidates[0]

    dx = moving.end_center[0] - moving.start_center[0]
    if abs(abs(hi) - abs(lo)) <= 1e-6:
        return hi if dx >= 0.0 else lo
    return hi if abs(hi) < abs(lo) else lo
