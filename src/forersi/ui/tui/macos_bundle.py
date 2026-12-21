# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""macOS `ForeRSI.app` Ghostty bundle wrapper, Dock icon lookup, and `Terminal.app` theme probing."""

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
        clone_res = subprocess.run(
            ["cp", "-cR", str(ghostty_app), str(tmp_bundle)],
            capture_output=True,
            check=False,
        )
        if clone_res.returncode != 0:
            shutil.rmtree(tmp_bundle, ignore_errors=True)
            subprocess.run(
                ["cp", "-R", str(ghostty_app), str(tmp_bundle)],
                capture_output=True,
                check=True,
            )

        tmp_info_path = tmp_bundle / "Contents" / "Info.plist"
        plist_data = plistlib.loads(tmp_info_path.read_bytes())
        if not isinstance(plist_data, dict):
            shutil.rmtree(tmp_bundle, ignore_errors=True)
            return ghostty_app
        plist_data["CFBundleName"] = "ForeRSI"
        plist_data["CFBundleDisplayName"] = "ForeRSI"

        if resolved_icon is not None:
            with tempfile.TemporaryDirectory() as td:
                iconset = Path(td) / "ForeRSI.iconset"
                iconset.mkdir()
                for sz in (16, 32, 128, 256, 512):
                    subprocess.run(
                        [
                            "sips",
                            "-z",
                            str(sz),
                            str(sz),
                            str(resolved_icon),
                            "--out",
                            str(iconset / f"icon_{sz}x{sz}.png"),
                        ],
                        check=True,
                        capture_output=True,
                    )
                    sz2 = sz * 2
                    subprocess.run(
                        [
                            "sips",
                            "-z",
                            str(sz2),
                            str(sz2),
                            str(resolved_icon),
                            "--out",
                            str(iconset / f"icon_{sz}x{sz}@2x.png"),
                        ],
                        check=True,
                        capture_output=True,
                    )
                icns_out = tmp_bundle / "Contents" / "Resources" / "ForeRSI.icns"
                subprocess.run(
                    ["iconutil", "-c", "icns", str(iconset), "-o", str(icns_out)],
                    check=True,
                    capture_output=True,
                )
            plist_data["CFBundleIconFile"] = "ForeRSI"
            plist_data.pop("CFBundleIconName", None)

        tmp_info_path.write_bytes(plistlib.dumps(plist_data))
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
    """Locate the ForeRSI macOS Dock icon PNG from user config or packaged TUI assets."""
    user_override = user_config_dir() / "forersi-macos-icon.png"
    if user_override.is_file():
        return user_override
    packaged = Path(__file__).resolve().parent / "assets" / "forersi-macos-icon.png"
    if packaged.is_file():
        return packaged
    return None


def ghostty_configured_keys() -> frozenset[str]:
    """Return the set of explicitly configured keys in the user's Ghostty config files."""
    app_support = Path.home() / "Library" / "Application Support" / "com.mitchellh.ghostty"
    xdg_ghostty = Path.home() / ".config" / "ghostty"
    candidates = (
        app_support / "config.ghostty",
        app_support / "config",
        xdg_ghostty / "config.ghostty",
        xdg_ghostty / "config",
    )
    keys: set[str] = set()
    for path in candidates:
        if not path.is_file():
            continue
        try:
            for raw_line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
                stripped = raw_line.strip()
                if not stripped or stripped.startswith("#") or "=" not in stripped:
                    continue
                key, val = stripped.split("=", 1)
                if key.strip() and val.strip():
                    keys.add(key.strip())
        except OSError:
            continue
    return frozenset(keys)


def apple_terminal_font_size() -> float | None:
    """Read the default font point size from `com.apple.Terminal.plist` (`Basic` is `11.0`)."""
    plist_path = Path.home() / "Library" / "Preferences" / "com.apple.Terminal.plist"
    if not plist_path.is_file():
        return None
    try:
        data = plistlib.loads(plist_path.read_bytes())
        if not isinstance(data, dict):
            return None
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
                if isinstance(obj, dict) and isinstance(obj.get("NSSize"), int | float):
                    size = float(obj["NSSize"])
                    if 8.0 <= size <= 28.0:
                        return size
    except (OSError, plistlib.InvalidFileException, ValueError, TypeError, KeyError):
        return None
    return None


def calling_terminal_is_light(
    term_program: str = "Apple_Terminal",
    *,
    environ: Mapping[str, str] | None = None,
) -> bool:
    """Detect whether the calling terminal uses a light background palette."""
    env = os.environ if environ is None else environ
    colorfgbg = env.get("COLORFGBG", "").strip()
    if ";" in colorfgbg:
        bg_code = colorfgbg.rsplit(";", 1)[-1].strip()
        if bg_code in ("7", "15"):
            return True
        if bg_code in ("0", "8"):
            return False
    if term_program != "Apple_Terminal":
        return False
    try:
        proc = subprocess.run(
            ["defaults", "read", "com.apple.Terminal", "Default Window Settings"],
            capture_output=True,
            text=True,
            timeout=1.0,
            check=False,
        )
        profile = proc.stdout.strip().lower()
        if profile in ("basic", "novel", "ocean", "grass", "man page", "red sands", "clear light"):
            return True
    except (OSError, subprocess.SubprocessError):
        pass
    return False
