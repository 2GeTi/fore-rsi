# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Cross-platform Matplotlib CJK/Latin font discovery, FreeType glyph verification, and `rc_context`.

Owns process-level resolved font chains (`_RESOLVED_LATIN_FONTS`, `_RESOLVED_CJK_FONTS`), one-time
missing-CJK warning state, and narrow font-weight log filtering for headless progress charts without
importing Matplotlib or NumPy at module import time.
"""

from __future__ import annotations

import logging
import os
import sys
from collections.abc import Generator, Sequence
from contextlib import contextmanager, suppress
from pathlib import Path

from loguru import logger

from forersi.utils.math_text import contains_cjk
from forersi.utils.paths import safe_expanduser

from . import Observation
from .chart_layout import ChartSessionMeta

__all__ = [
    "chart_font_context",
]

_FONT_SUFFIXES = frozenset({".ttf", ".otf", ".ttc"})
_CJK_PROBE_CHARS = "中文基线最优实验"
_LATIN_PROBE_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789.-+%"
_PLACEHOLDER_FONT_FAMILY_SUBSTRINGS: tuple[str, ...] = (
    "last resort",
    "lastresort",
    "adobe blank",
    "notdef",
)
_PREFERRED_CJK_SANS_FONTS: tuple[str, ...] = (
    "PingFang SC",
    "Hiragino Sans GB",
    "Noto Sans CJK SC",
    "Noto Sans SC",
    "Source Han Sans SC",
    "Source Han Sans CN",
    "Microsoft YaHei",
    "Microsoft YaHei UI",
    "WenQuanYi Micro Hei",
    "WenQuanYi Zen Hei",
    "Noto Sans CJK TC",
    "Noto Sans CJK JP",
    "Heiti SC",
    "STHeiti",
    "SimHei",
    "Arial Unicode MS",
    "Droid Sans Fallback",
)
_PREFERRED_LATIN_SANS_FONTS: tuple[str, ...] = (
    "DejaVu Sans",
    "Helvetica Neue",
    "Helvetica",
    "Liberation Sans",
    "Arial",
)
_SVG_WEB_SANS_FALLBACKS: tuple[str, ...] = (
    "Noto Sans CJK SC",
    "PingFang SC",
    "Hiragino Sans GB",
    "Microsoft YaHei",
    "WenQuanYi Micro Hei",
    "DejaVu Sans",
)

_RESOLVED_LATIN_FONTS: tuple[list[str], list[str]] | None = None
_RESOLVED_CJK_FONTS: tuple[list[str], list[str], bool] | None = None
_WARNED_MISSING_CJK_FONT = False


@contextmanager
def chart_font_context(
    title: str,
    meta: ChartSessionMeta,
    observations: Sequence[Observation],
) -> Generator[None]:
    """Configure Matplotlib `rc_context` fonts and narrow weight-log filtering for one chart render.

    Called by `progress_charts._render_chart_pair` inside `_CHART_RENDER_LOCK`. Pure-Latin charts
    resolve directly from Matplotlib's in-memory `fontManager.ttflist` without disk scans; CJK
    charts progressively scan user/XDG and system font directories, verify real FreeType glyphs,
    and emit a one-time warning if no CJK font is available. Missing-glyph warnings stay enabled.
    """
    from matplotlib import rc_context

    needs_cjk = _chart_requires_cjk_fonts(title, meta, observations)
    font_families, svg_sans_stack, has_cjk_font = _resolve_chart_fonts(needs_cjk=needs_cjk)
    global _WARNED_MISSING_CJK_FONT
    if needs_cjk and not has_cjk_font and not _WARNED_MISSING_CJK_FONT:
        _WARNED_MISSING_CJK_FONT = True
        logger.warning(
            "No CJK-capable font was found in Matplotlib or user/XDG font directories; "
            "Chinese labels in progress charts may show missing-glyph boxes until a "
            "CJK sans-serif font (such as Noto Sans CJK SC) is installed."
        )
    with (
        rc_context(
            {
                "font.family": font_families,
                "font.sans-serif": svg_sans_stack,
                "axes.unicode_minus": False,
                "mathtext.fontset": "dejavusans",
                "mathtext.default": "regular",
                "svg.fonttype": "none",
            }
        ),
        _filter_matplotlib_font_weight_logs(),
    ):
        yield


# ---------------------------------------------------------------------------
# Internal font-directory discovery, FreeType coverage probing, and log filter
# ---------------------------------------------------------------------------


class _FontWeightFallbackLogFilter(logging.Filter):
    """Drop benign Matplotlib font-weight rounding notices without hiding missing-glyph warnings."""

    def filter(self, record: logging.LogRecord) -> bool:
        return "Failed to find font weight" not in record.getMessage()


@contextmanager
def _filter_matplotlib_font_weight_logs() -> Generator[None]:
    """Attach a narrow `logging.Filter` for weight-fallback spam while preserving missing-glyph alerts."""
    fm_logger = logging.getLogger("matplotlib.font_manager")
    weight_filter = _FontWeightFallbackLogFilter()
    fm_logger.addFilter(weight_filter)
    try:
        yield
    finally:
        fm_logger.removeFilter(weight_filter)


def _chart_requires_cjk_fonts(
    title: str,
    meta: ChartSessionMeta,
    observations: Sequence[Observation],
) -> bool:
    """Return `True` when this chart carries Chinese/CJK labels requiring CJK font discovery."""
    if meta.is_zh:
        return True
    if any(
        text and contains_cjk(text)
        for text in (title, meta.condition, meta.metric, meta.unit, meta.baseline_name)
    ):
        return True
    if any(contains_cjk(label) for label, _ in meta.reference_lines):
        return True
    if meta.activity_timeline is not None and any(
        (lane.label and contains_cjk(lane.label))
        or (lane.group_label and contains_cjk(lane.group_label))
        for lane in meta.activity_timeline.lanes
    ):
        return True
    return any(
        (obs.item_name and contains_cjk(obs.item_name))
        or contains_cjk(obs.measurement.condition)
        or contains_cjk(obs.measurement.metric)
        for obs in observations
    )


def _resolve_chart_fonts(*, needs_cjk: bool = True) -> tuple[list[str], list[str], bool]:
    """Resolve cached `(font_family_chain, svg_sans_stack, has_cjk_font)` under `_CHART_RENDER_LOCK`."""
    global _RESOLVED_CJK_FONTS, _RESOLVED_LATIN_FONTS
    if needs_cjk and _RESOLVED_CJK_FONTS is not None:
        return _RESOLVED_CJK_FONTS
    if not needs_cjk and _RESOLVED_LATIN_FONTS is not None:
        latin_chain, latin_svg_stack = _RESOLVED_LATIN_FONTS
        return latin_chain, latin_svg_stack, False

    from matplotlib.font_manager import findSystemFonts, fontManager

    faces_by_family = _collect_registered_family_faces()
    if not needs_cjk:
        latin_chain, latin_svg_stack = _finalize_font_chain(
            [_select_latin_primary(faces_by_family)], faces_by_family
        )
        _RESOLVED_LATIN_FONTS = (latin_chain, latin_svg_stack)
        return latin_chain, latin_svg_stack, False

    registered_paths = {
        os.path.normcase(os.path.abspath(entry.fname)) for entry in fontManager.ttflist
    }
    preferred_full_cjk = _PREFERRED_CJK_SANS_FONTS[:-1]

    def has_preferred_full_cjk(mapping: dict[str, list[tuple[str, int]]]) -> bool:
        return any(
            name in mapping and _font_covers_chars(mapping[name], _CJK_PROBE_CHARS)
            for name in preferred_full_cjk
        )

    if not has_preferred_full_cjk(faces_by_family):
        # Stage: register user/XDG font dirs often absent from a stale Matplotlib fontlist cache.
        _register_font_files(
            _collect_font_files_in_dirs(_candidate_user_font_directories()),
            registered_paths,
        )
        faces_by_family = _collect_registered_family_faces()

    if not has_preferred_full_cjk(faces_by_family):
        # Stage: fall back to `findSystemFonts()` and OS system font dirs when CJK is still missing.
        system_paths = [
            *(Path(p) for p in findSystemFonts(fontext="ttf")),
            *_collect_font_files_in_dirs(_candidate_system_font_directories()),
        ]
        _register_font_files(system_paths, registered_paths)
        faces_by_family = _collect_registered_family_faces()

    chosen_cjk, cjk_covers_latin = _select_cjk_primary(faces_by_family)
    latin_primary = _select_latin_primary(faces_by_family)
    if chosen_cjk is None:
        installed = [latin_primary]
    elif cjk_covers_latin:
        installed = list(dict.fromkeys((chosen_cjk, latin_primary)))
    else:
        installed = list(dict.fromkeys((latin_primary, chosen_cjk)))

    font_family_chain, svg_sans_stack = _finalize_font_chain(installed, faces_by_family)
    _RESOLVED_CJK_FONTS = (font_family_chain, svg_sans_stack, chosen_cjk is not None)
    return _RESOLVED_CJK_FONTS


def _finalize_font_chain(
    installed: Sequence[str],
    faces_by_family: dict[str, list[tuple[str, int]]],
) -> tuple[list[str], list[str]]:
    """Append DejaVu fallback and return `(rc_font_family_chain, svg_sans_stack)`."""
    chain = list(installed)
    if "DejaVu Sans" not in chain and "DejaVu Sans" in faces_by_family:
        chain.append("DejaVu Sans")
    return [*chain, "sans-serif"], list(dict.fromkeys((*chain, *_SVG_WEB_SANS_FALLBACKS)))


def _collect_registered_family_faces() -> dict[str, list[tuple[str, int]]]:
    """Index registered Matplotlib `fontManager.ttflist` faces as `{family: [(fname, face_idx)]}`."""
    from matplotlib.font_manager import fontManager

    mapping: dict[str, list[tuple[str, int]]] = {}
    for font_entry in fontManager.ttflist:
        face_idx = int(getattr(font_entry, "index", 0) or 0)
        mapping.setdefault(font_entry.name, []).append((font_entry.fname, face_idx))
    return mapping


def _select_latin_primary(faces_by_family: dict[str, list[tuple[str, int]]]) -> str:
    """Choose the highest-priority installed Latin sans-serif font with verified ASCII coverage."""
    return next(
        (
            name
            for name in _PREFERRED_LATIN_SANS_FONTS
            if not _is_placeholder_font_family(name)
            and (faces := faces_by_family.get(name)) is not None
            and _font_covers_chars(faces, _LATIN_PROBE_CHARS)
        ),
        "DejaVu Sans",
    )


def _select_cjk_primary(
    faces_by_family: dict[str, list[tuple[str, int]]],
) -> tuple[str | None, bool]:
    """Choose the best installed CJK font family and report whether it also covers ASCII Latin."""
    for name in _PREFERRED_CJK_SANS_FONTS:
        faces = faces_by_family.get(name)
        if faces and _font_covers_chars(faces, _CJK_PROBE_CHARS):
            return name, _font_covers_chars(faces, _LATIN_PROBE_CHARS)

    def _cjk_candidate_rank(family_name: str) -> tuple[int, str]:
        lower = family_name.lower()
        is_sans = any(
            tok in lower
            for tok in ("sans", "hei", "gothic", "pingfang", "yahei", "wqy", "cjk", "han")
        )
        is_mono_or_serif = any(tok in lower for tok in ("mono", "serif", "song", "ming", "kai"))
        return (0 if (is_sans and not is_mono_or_serif) else 1, lower)

    for name in sorted(faces_by_family, key=_cjk_candidate_rank):
        if _is_placeholder_font_family(name):
            continue
        faces = faces_by_family[name]
        if _font_covers_chars(faces, _CJK_PROBE_CHARS):
            return name, _font_covers_chars(faces, _LATIN_PROBE_CHARS)
    return None, False


def _is_placeholder_font_family(family_name: str) -> bool:
    """Return `True` for synthetic last-resort / blank placeholder fonts that draw fallback boxes."""
    lower = family_name.strip().lower()
    return any(tok in lower for tok in _PLACEHOLDER_FONT_FAMILY_SUBSTRINGS)


def _dedupe_existing_directories(candidates: Sequence[Path]) -> list[Path]:
    """Return existing directories from `candidates`, deduplicated by canonical path."""
    resolved_dirs: list[Path] = []
    seen: set[str] = set()
    for directory in candidates:
        with suppress(OSError):
            if not directory.is_dir():
                continue
            key = os.path.normcase(os.path.abspath(directory.resolve()))
            if key not in seen:
                seen.add(key)
                resolved_dirs.append(directory)
    return resolved_dirs


def _candidate_user_font_directories() -> list[Path]:
    """Return lightweight per-user / XDG font directories (`$XDG_DATA_HOME/fonts`, `~/.local/share/fonts`)."""
    candidates: list[Path] = []
    home = safe_expanduser("~")
    if sys.platform == "win32":
        for env_var in ("LOCALAPPDATA", "APPDATA"):
            if (raw := os.environ.get(env_var, "").strip()) and (
                expanded := safe_expanduser(raw)
            ) is not None:
                candidates.append(expanded / "Microsoft" / "Windows" / "Fonts")
    else:
        if (xdg_data := os.environ.get("XDG_DATA_HOME", "").strip()) and (
            expanded := safe_expanduser(xdg_data)
        ) is not None:
            candidates.append(expanded / "fonts")
        if home is not None:
            candidates.extend((home / ".local" / "share" / "fonts", home / ".fonts"))
            if sys.platform == "darwin":
                candidates.append(home / "Library" / "Fonts")
    return _dedupe_existing_directories(candidates)


def _candidate_system_font_directories() -> list[Path]:
    """Return system-wide OS / `XDG_DATA_DIRS` font directories consulted when user/cached fonts lack CJK."""
    candidates: list[Path] = []
    if sys.platform == "win32":
        if (windir := os.environ.get("WINDIR", "").strip()) and (
            expanded := safe_expanduser(windir)
        ) is not None:
            candidates.append(expanded / "Fonts")
    else:
        if xdg_dirs := os.environ.get("XDG_DATA_DIRS", "").strip():
            for raw_dir in xdg_dirs.split(os.pathsep):
                cleaned = raw_dir.strip()
                if cleaned and (expanded := safe_expanduser(cleaned)) is not None:
                    candidates.append(expanded / "fonts")
        if sys.platform == "darwin":
            candidates.extend((Path("/Library/Fonts"), Path("/System/Library/Fonts")))
    return _dedupe_existing_directories(candidates)


def _collect_font_files_in_dirs(directories: Sequence[Path]) -> list[Path]:
    """Return sorted `.ttf/.otf/.ttc` files under `directories`, skipping unreadable subtrees safely."""
    found: list[Path] = []
    for font_dir in directories:
        for root_str, dirnames, filenames in os.walk(
            font_dir, onerror=lambda _err: None, followlinks=False
        ):
            dirnames.sort()
            filenames.sort()
            root_path = Path(root_str)
            for filename in filenames:
                if Path(filename).suffix.lower() not in _FONT_SUFFIXES:
                    continue
                candidate = root_path / filename
                with suppress(OSError):
                    if candidate.is_file():
                        found.append(candidate)
    return found


def _register_font_files(font_paths: Sequence[Path], registered_paths: set[str]) -> None:
    """Register unregistered `.ttf/.otf/.ttc` font files into Matplotlib's `fontManager`."""
    from matplotlib.font_manager import fontManager

    for font_path in font_paths:
        if font_path.suffix.lower() not in _FONT_SUFFIXES:
            continue
        norm = os.path.normcase(os.path.abspath(str(font_path)))
        if norm in registered_paths:
            continue
        try:
            fontManager.addfont(str(font_path))
        except Exception:
            # Skip malformed SFNT tables or unreadable user fonts without aborting chart renders.
            continue
        registered_paths.add(norm)


def _font_covers_chars(font_faces: Sequence[tuple[str, int]], probe_chars: str) -> bool:
    """Return `True` when any `(path, face_index)` maps all `probe_chars` to distinct non-`.notdef` glyphs."""
    from matplotlib.ft2font import FT2Font

    needed = tuple(dict.fromkeys(ord(ch) for ch in probe_chars))
    if not needed:
        return True
    seen_faces: set[tuple[str, int]] = set()
    for raw_path, face_idx in font_faces:
        key = (os.path.normcase(os.path.abspath(raw_path)), int(face_idx))
        if key in seen_faces:
            continue
        seen_faces.add(key)
        try:
            charmap = FT2Font(raw_path, face_index=int(face_idx)).get_charmap()
        except Exception:
            continue
        glyph_ids = {charmap.get(code, 0) for code in needed}
        if 0 not in glyph_ids and len(glyph_ids) == len(needed):
            return True
    return False
