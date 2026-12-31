# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""macOS `ForeRSI.app` Ghostty bundle wrapper, Dock icon lookup, and `Terminal.app` plist probing."""

from __future__ import annotations

import os
import plistlib
import shutil
import subprocess
import tempfile
from collections.abc import Mapping
from pathlib import Path

from forersi.config import user_config_dir, user_state_dir

__all__ = [
    "apple_terminal_font_size",
    "calling_terminal_is_light",
    "ensure_forersi_ghostty_bundle",
    "ghostty_configured_keys",
    "resolve_forersi_macos_icon",
]

_LIGHT_TERMINAL_PROFILES = frozenset(
    {"basic", "novel", "ocean", "grass", "man page", "red sands", "clear light"}
)


def ensure_forersi_ghostty_bundle(ghostty_app: Path, icon_png: Path | None = None) -> Path:
    """Materialize a zero-copy APFS `ForeRSI.app` wrapper over `Ghostty.app` so macOS Dock says `ForeRSI`."""
    info_src = ghostty_app / "Contents" / "Info.plist"
    if not info_src.is_file():
        return ghostty_app
    resolved_icon = icon_png if (icon_png and icon_png.is_file()) else resolve_forersi_macos_icon()
    try:
        info_st = info_src.stat()
        icon_mtime = resolved_icon.stat().st_mtime_ns if resolved_icon is not None else 0
    except OSError:
        return ghostty_app

    bundle_dir = user_state_dir() / "ForeRSI.app"
    stamp_path = bundle_dir / "Contents" / ".forersi-stamp"
    stamp = f"{info_st.st_mtime_ns}:{info_st.st_size}:{icon_mtime}\n"
    try:
        if (
            (bundle_dir / "Contents" / "MacOS" / "ghostty").is_file()
            and stamp_path.is_file()
            and stamp_path.read_text(encoding="utf-8") == stamp
        ):
            return bundle_dir
    except OSError:
        pass

    tmp_bundle = bundle_dir.with_name("ForeRSI.app.tmp")
    try:
        bundle_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.rmtree(tmp_bundle, ignore_errors=True)
        if (
            subprocess.run(
                ["cp", "-cR", str(ghostty_app), str(tmp_bundle)], capture_output=True, check=False
            ).returncode
            != 0
        ):
            shutil.rmtree(tmp_bundle, ignore_errors=True)
            subprocess.run(
                ["cp", "-R", str(ghostty_app), str(tmp_bundle)], capture_output=True, check=True
            )

        tmp_info = tmp_bundle / "Contents" / "Info.plist"
        plist_data = plistlib.loads(tmp_info.read_bytes())
        if not isinstance(plist_data, dict):
            shutil.rmtree(tmp_bundle, ignore_errors=True)
            return ghostty_app
        plist_data["CFBundleName"] = plist_data["CFBundleDisplayName"] = "ForeRSI"

        if resolved_icon is not None:
            with tempfile.TemporaryDirectory() as td:
                iconset = Path(td) / "ForeRSI.iconset"
                iconset.mkdir()
                for sz in (16, 32, 128, 256, 512):
                    for mult, suf in ((1, ""), (2, "@2x")):
                        px = str(sz * mult)
                        subprocess.run(
                            [
                                "sips",
                                "-z",
                                px,
                                px,
                                str(resolved_icon),
                                "--out",
                                str(iconset / f"icon_{sz}x{sz}{suf}.png"),
                            ],
                            check=True,
                            capture_output=True,
                        )
                subprocess.run(
                    [
                        "iconutil",
                        "-c",
                        "icns",
                        str(iconset),
                        "-o",
                        str(tmp_bundle / "Contents" / "Resources" / "ForeRSI.icns"),
                    ],
                    check=True,
                    capture_output=True,
                )
            plist_data["CFBundleIconFile"] = "ForeRSI"
            plist_data.pop("CFBundleIconName", None)

        tmp_info.write_bytes(plistlib.dumps(plist_data))
        (tmp_bundle / "Contents" / ".forersi-stamp").write_text(stamp, encoding="utf-8")
        subprocess.run(["xattr", "-cr", str(tmp_bundle)], check=False, capture_output=True)
        subprocess.run(
            ["codesign", "--force", "--deep", "--sign", "-", str(tmp_bundle)],
            check=True,
            capture_output=True,
        )
        shutil.rmtree(bundle_dir, ignore_errors=True)
        tmp_bundle.rename(bundle_dir)
        return bundle_dir
    except (OSError, subprocess.SubprocessError, ValueError):
        shutil.rmtree(tmp_bundle, ignore_errors=True)
        return ghostty_app


def resolve_forersi_macos_icon() -> Path | None:
    for cand in (
        user_config_dir() / "forersi-macos-icon.png",
        Path(__file__).resolve().parent / "assets" / "forersi-macos-icon.png",
    ):
        if cand.is_file():
            return cand
    return None


def ghostty_configured_keys() -> frozenset[str]:
    app_support = Path.home() / "Library" / "Application Support" / "com.mitchellh.ghostty"
    xdg_ghostty = Path.home() / ".config" / "ghostty"
    keys: set[str] = set()
    for path in (
        app_support / "config.ghostty",
        app_support / "config",
        xdg_ghostty / "config.ghostty",
        xdg_ghostty / "config",
    ):
        if not path.is_file():
            continue
        try:
            for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                if k.strip() and v.strip():
                    keys.add(k.strip())
        except OSError:
            continue
    return frozenset(keys)


def _read_apple_terminal_plist() -> dict[str, object] | None:
    plist_path = Path.home() / "Library" / "Preferences" / "com.apple.Terminal.plist"
    if not plist_path.is_file():
        return None
    try:
        data = plistlib.loads(plist_path.read_bytes())
        return data if isinstance(data, dict) else None
    except (OSError, plistlib.InvalidFileException, ValueError):
        return None


def apple_terminal_font_size() -> float | None:
    """Read the default font point size from `com.apple.Terminal.plist` (`Basic` is `11.0`)."""
    data = _read_apple_terminal_plist()
    if data is None:
        return None
    try:
        prof_name = str(data.get("Default Window Settings") or "Basic")
        settings = data.get("Window Settings")
        prof = settings.get(prof_name) if isinstance(settings, dict) else None
        font_blob = prof.get("Font") if isinstance(prof, dict) else None
        if not isinstance(font_blob, bytes):
            return None
        archived = plistlib.loads(font_blob)
        objs = archived.get("$objects") if isinstance(archived, dict) else None
        if isinstance(objs, list):
            for obj in objs:
                if isinstance(obj, dict):
                    raw_sz = obj.get("NSSize")
                    if (
                        isinstance(raw_sz, (int, float))
                        and not isinstance(raw_sz, bool)
                        and 8.0 <= float(raw_sz) <= 28.0
                    ):
                        return float(raw_sz)
    except (OSError, plistlib.InvalidFileException, ValueError, TypeError, KeyError):
        return None
    return None


def calling_terminal_is_light(
    term_program: str = "Apple_Terminal", *, environ: Mapping[str, str] | None = None
) -> bool:
    """Detect whether the calling terminal uses a light background palette without spawning `defaults`."""
    env = os.environ if environ is None else environ
    colorfgbg = env.get("COLORFGBG", "").strip()
    if ";" in colorfgbg:
        bg = colorfgbg.rsplit(";", 1)[-1].strip()
        if bg in ("7", "15"):
            return True
        if bg in ("0", "8"):
            return False
    if term_program != "Apple_Terminal":
        return False
    data = _read_apple_terminal_plist()
    if data is None:
        return False
    return (
        str(data.get("Default Window Settings") or "").strip().lower() in _LIGHT_TERMINAL_PROFILES
    )
