# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Lifecycle coordinator for the native terminal server, workspace pane, and foreground client."""

import asyncio
import os
import shlex
import signal
import subprocess
import sys
import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path

from forersi.config import read_ui_language, ui_language_path, user_config_dir, user_state_dir
from forersi.ui.tui.work_progress.work_progress_runner import ensure_work_progress_pane
from forersi.ui.tui.work_progress.work_progress_runtime import prepare_progress_runtime
from forersi.utils.terminal import (
    call_terminal_rpc,
    run_terminal,
    terminal_command,
    terminal_socket_path,
)

__all__ = [
    "OUTER_AGENT_HOST_ENV_PREFIX",
    "OUTER_MULTIPLEXER_ENV_VARS",
    "PREFERRED_MACOS_GPU_TERMINALS",
    "TuiRunner",
    "ensure_forersi_ghostty_bundle",
    "format_workspace_handoff_notice",
    "inside_forersi_pane",
    "maybe_handoff_to_gpu_terminal",
    "nested_forersi_blocked",
    "resolve_forersi_macos_icon",
    "sanitized_terminal_env",
]

PREFERRED_MACOS_GPU_TERMINALS: tuple[tuple[str, str], ...] = (
    ("ghostty", "Ghostty.app"),
    ("kitty", "kitty.app"),
    ("iterm", "iTerm.app"),
)

OUTER_MULTIPLEXER_ENV_VARS = (
    "HERDR_ENV",
    "HERDR_AGENT",
    "HERDR_SESSION",
    "HERDR_SOCKET_PATH",
    "HERDR_BIN_PATH",
    "HERDR_WORKSPACE_ID",
    "HERDR_TAB_ID",
    "HERDR_PANE_ID",
)
OUTER_AGENT_HOST_ENV_PREFIX = "ANTIGRAVITY_"


class TuiRunner:
    """Start the native terminal server, mount `Work progress`, and attach the foreground client.

    Instantiated by `forersi.main.main` for both newly launched workflows (`saved=False`) and
    reopened historical sessions (`saved=True`).

    Terminal startup & client attachment flow:
        start_server(saved)
            --> prepare_progress_runtime(session_name) (stages macOS `.pyz` archive when needed)
            --> `server start` (sets `FORERSI_SAVED_SESSION` when `saved=True` to skip CLI replay)
        prepare()
            --> ensure_work_progress_pane() --> returns shared `workspace_id` for workflow agents
        run(progress)
            --> spawn foreground `client --forersi [--progress]`
                +-- exit 0   (operator detached via Ctrl+B, q) --> return False (keep session running)
                +-- exit 130 (operator pressed Ctrl+C)         --> return True  (caller stops session)
    """

    def __init__(self, session_name: str) -> None:
        """Bind `session_name` without starting a terminal server or foreground client."""
        self.session_name = session_name
        self.progress_archive: Path | None = None

    async def start_server(self, *, saved: bool = False) -> None:
        """Prepare the progress runtime archive and ensure the session's terminal server is running.

        Called by `sessions.host.resume_existing_workflow` (`saved=True` for read-only attach) and
        `sessions.host.run_new_workflow` (`saved=False`). Probes `herdr.sock` directly first so
        reattaching to an already-running workspace avoids `server start` and `session info`
        subprocess forks; passing `FORERSI_SAVED_SESSION` on cold server starts suppresses
        automatic command replay when opening an archived session only to browse `Work progress`.
        """
        if await call_terminal_rpc(self.session_name, "ping") is not None:
            self.progress_archive = await prepare_progress_runtime(
                self.session_name,
                known_session_dir=terminal_socket_path(self.session_name).parent,
                server_running=True,
            )
            return

        progress_archive, _ = await asyncio.gather(
            prepare_progress_runtime(self.session_name),
            run_terminal(
                ["server", "start"],
                self.session_name,
                # A detached Windows server can inherit pipe handles; startup only needs its exit code.
                env=sanitized_terminal_env(
                    extra={"FORERSI_SAVED_SESSION": self.session_name} if saved else None,
                    strip_forersi_pane=True,
                ),
            ),
        )
        self.progress_archive = progress_archive

    async def prepare(self) -> str:
        """Ensure the `Work progress` pane exists and return its `workspace_id`.

        Called before launching the detached workflow host or attaching to a saved session so all
        agent panes join the same workspace as `Work progress`.
        """
        return await ensure_work_progress_pane(self.session_name, self.progress_archive)

    async def run(self, *, progress: bool = False, live: bool = True) -> bool:
        """Attach the interactive terminal client; return `True` on `Ctrl+C` stop, `False` on detach.

        Called by `forersi.main.main`. Passes `--archived` when reopening a finished session so
        `Ctrl+C` exits immediately without requiring a second `Ctrl+C` press. On cancellation,
        signals the native client so it restores raw TTY modes cleanly.
        """
        arguments = ["client", "--forersi"]
        if progress:
            arguments.append("--progress")
        if not live:
            arguments.append("--archived")
        command = terminal_command(arguments, self.session_name)
        creationflags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
        client = await asyncio.create_subprocess_exec(
            *command,
            env=sanitized_terminal_env(),
            creationflags=creationflags,
        )
        try:
            returncode = await client.wait()
            if returncode not in (0, 130):
                raise subprocess.CalledProcessError(returncode, command)
            return returncode == 130
        finally:
            if client.returncode is None:
                if os.name == "nt":
                    client.send_signal(signal.CTRL_BREAK_EVENT)
                else:
                    client.terminate()
            await client.wait()


def inside_forersi_pane() -> bool:
    """Return `True` when the current process runs inside a `forersi-terminal` pane.

    Called by `nested_forersi_blocked` and `sanitized_terminal_env` so standalone `herdr`
    multiplexer shells are distinguished from nested `forersi` workspace panes.
    """
    if os.environ.get("HERDR_ENV") != "1":
        return False
    socket_path = os.environ.get("HERDR_SOCKET_PATH")
    if not socket_path:
        return False
    try:
        return Path(socket_path).resolve().is_relative_to(user_state_dir().resolve())
    except OSError:
        return False


def nested_forersi_blocked() -> bool:
    """Return `True` when opening an interactive workspace inside an existing ForeRSI pane is disallowed.

    Called by `forersi.main.main` before starting terminal servers or detached workflow hosts so
    accidental nested launches fail cleanly without leaving orphan background processes.
    """
    if not inside_forersi_pane():
        return False
    config_file = user_config_dir() / "config.toml"
    if config_file.is_file():
        try:
            parsed = tomllib.loads(config_file.read_text(encoding="utf-8"))
            experimental = parsed.get("experimental")
            if isinstance(experimental, dict) and experimental.get("allow_nested") is True:
                return False
        except (OSError, tomllib.TOMLDecodeError):
            pass
    return True


def sanitized_terminal_env(
    *,
    extra: Mapping[str, str] | None = None,
    strip_forersi_pane: bool = False,
) -> dict[str, str] | None:
    """Strip outer `herdr` and host-agent markers while preserving `SSH_AUTH_SOCK` and ForeRSI state.

    Called by `TuiRunner.start_server`, `TuiRunner.run`, and `sessions.host.start_interactive_host`
    so launching `forersi` from an outer `herdr` terminal, Antigravity shell, or `--detach` child
    session neither triggers false nested-session errors nor leaks outer session/pane IDs or
    `TERM=dumb` into child panes.
    """
    inside = inside_forersi_pane()
    strip_outer_herdr = (strip_forersi_pane or not inside) and any(
        key in os.environ for key in OUTER_MULTIPLEXER_ENV_VARS
    )
    strip_outer_agent = any(key.startswith(OUTER_AGENT_HOST_ENV_PREFIX) for key in os.environ)
    dumb_term = os.environ.get("TERM") in (None, "", "dumb")
    if not strip_outer_herdr and not strip_outer_agent and not dumb_term and not extra:
        return None
    env = {
        key: value
        for key, value in os.environ.items()
        if ((inside and not strip_forersi_pane) or key not in OUTER_MULTIPLEXER_ENV_VARS)
        and not key.startswith(OUTER_AGENT_HOST_ENV_PREFIX)
    }
    if dumb_term:
        env["TERM"] = "xterm-256color"
    if extra:
        env.update(extra)
    return env


def resolve_forersi_macos_icon() -> Path | None:
    """Locate the ForeRSI macOS Dock icon PNG from user config or packaged TUI assets."""
    user_override = user_config_dir() / "forersi-macos-icon.png"
    if user_override.is_file():
        return user_override
    packaged = Path(__file__).resolve().parent / "assets" / "forersi-macos-icon.png"
    if packaged.is_file():
        return packaged
    return None


def ensure_forersi_ghostty_bundle(ghostty_app: Path, icon_png: Path | None = None) -> Path:
    """Materialize a zero-copy APFS `ForeRSI.app` wrapper over `Ghostty.app` so macOS Dock says `ForeRSI`."""
    import plistlib
    import shutil
    import tempfile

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


def resolve_macos_gpu_terminal_app(preference: str) -> tuple[str, Path] | None:
    """Locate an installed macOS GPU terminal (`Ghostty -> Kitty -> iTerm2`) matching `preference`."""
    roots = (Path("/Applications"), Path.home() / "Applications")
    for key, bundle_name in PREFERRED_MACOS_GPU_TERMINALS:
        if preference not in ("auto", key):
            continue
        for root in roots:
            app_path = root / bundle_name
            if app_path.is_dir():
                return key, app_path
    return None


def ghostty_configured_keys() -> frozenset[str]:
    """Return the set of explicitly configured keys in the user's Ghostty config files."""
    candidates = (
        Path.home()
        / "Library"
        / "Application Support"
        / "com.mitchellh.ghostty"
        / "config.ghostty",
        Path.home() / "Library" / "Application Support" / "com.mitchellh.ghostty" / "config",
        Path.home() / ".config" / "ghostty" / "config.ghostty",
        Path.home() / ".config" / "ghostty" / "config",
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
    import plistlib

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
    except Exception:
        return None
    return None


def calling_apple_terminal_is_light() -> bool:
    """Detect whether macOS `Terminal.app` uses a light profile (such as default `Basic`)."""
    colorfgbg = os.environ.get("COLORFGBG", "").strip()
    if ";" in colorfgbg:
        bg_code = colorfgbg.rsplit(";", 1)[-1].strip()
        if bg_code in ("7", "15"):
            return True
        if bg_code in ("0", "8"):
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


def maybe_handoff_to_gpu_terminal(
    session_name: str,
    arguments: Sequence[str],
) -> str | None:
    """Open `forersi` in Ghostty, Kitty, or iTerm2 when invoked from macOS `Terminal.app`.

    Controlled by `FORERSI_HOST_TERMINAL` (`auto` [default], `ghostty`, `kitty`, `iterm`, or
    `current` to remain in the calling terminal). Returns the launched terminal display name when
    handed off, or `None` when continuing in the current terminal.
    """
    if sys.platform != "darwin" or inside_forersi_pane():
        return None
    pref = os.environ.get("FORERSI_HOST_TERMINAL", "auto").strip().lower() or "auto"
    if pref in ("current", "none", "0", "false", "off"):
        return None
    term_program = os.environ.get("TERM_PROGRAM", "").strip()
    if pref == "auto" and term_program != "Apple_Terminal":
        return None

    found = resolve_macos_gpu_terminal_app(pref)
    if found is None:
        return None
    kind, app_path = found
    cwd = str(Path.cwd().resolve())
    inner_cmd = [
        "env",
        "FORERSI_HOST_TERMINAL=current",
        sys.executable,
        "-m",
        "forersi",
        *arguments,
    ]

    try:
        if kind == "ghostty":
            configured_keys = ghostty_configured_keys()
            ghostty_args = [
                f"--working-directory={cwd}",
                "--confirm-close-surface=false",
                "--auto-update=off",
            ]
            if "font-thicken" not in configured_keys:
                ghostty_args.extend(
                    [
                        "--font-thicken=true",
                        "--font-thicken-strength=85",
                    ]
                )
            if (
                "font-size" not in configured_keys
                and term_program == "Apple_Terminal"
                and (native_pt := apple_terminal_font_size()) is not None
            ):
                pt_str = (
                    str(int(native_pt))
                    if abs(native_pt - round(native_pt)) < 0.05
                    else f"{native_pt:.1f}"
                )
                ghostty_args.append(f"--font-size={pt_str}")
            custom_icon = resolve_forersi_macos_icon()
            if custom_icon is not None and "macos-custom-icon" not in configured_keys:
                ghostty_args.extend(
                    [
                        "--macos-icon=custom",
                        f"--macos-custom-icon={custom_icon}",
                    ]
                )
            launch_bundle = ensure_forersi_ghostty_bundle(app_path, custom_icon)
            if (
                term_program == "Apple_Terminal"
                and calling_apple_terminal_is_light()
                and not ({"theme", "background"} & configured_keys)
            ):
                ghostty_args.extend(
                    [
                        "--theme=Apple System Colors Light",
                        "--window-theme=light",
                        "--background=#ffffff",
                        "--foreground=#000000",
                    ]
                )
            quoted_cmd = " ".join(shlex.quote(part) for part in inner_cmd)
            guarded_shell = (
                f"{quoted_cmd}; rc=$?; "
                'if [ "$rc" -ne 0 ] && [ "$rc" -ne 130 ]; then '
                'printf "\\n[forersi exited with status %s — press Enter to close] " "$rc"; '
                "read -r _; fi; exit $rc"
            )
            subprocess.run(
                [
                    "open",
                    "-na",
                    str(launch_bundle),
                    "--args",
                    *ghostty_args,
                    "-e",
                    "/bin/sh",
                    "-c",
                    guarded_shell,
                ],
                check=True,
                capture_output=True,
            )
            display_app = "ForeRSI" if launch_bundle.name == "ForeRSI.app" else "Ghostty"
            return format_workspace_handoff_notice(display_app, session_name)
        if kind == "kitty":
            subprocess.run(
                [
                    "open",
                    "-na",
                    str(app_path),
                    "--args",
                    "--directory",
                    cwd,
                    *inner_cmd,
                ],
                check=True,
                capture_output=True,
            )
            return format_workspace_handoff_notice("Kitty", session_name)
        if kind == "iterm":
            shell_line = f"cd {shlex.quote(cwd)} && exec " + " ".join(
                shlex.quote(part) for part in inner_cmd
            )
            osa_escaped = shell_line.replace("\\", "\\\\").replace('"', '\\"')
            subprocess.run(
                [
                    "osascript",
                    "-e",
                    f'tell application "iTerm" to create window with default profile command "{osa_escaped}"',
                    "-e",
                    'tell application "iTerm" to activate',
                ],
                check=True,
                capture_output=True,
            )
            return format_workspace_handoff_notice("iTerm2", session_name)
    except (OSError, subprocess.SubprocessError):
        return None
    return None


def format_workspace_handoff_notice(display_app: str, session_name: str) -> str:
    """Format a concise localized CLI confirmation after opening a macOS workspace window."""
    if read_ui_language(ui_language_path()) == "zh":
        if display_app == "ForeRSI":
            return f"已打开 ForeRSI 工作区 · {session_name}"
        return f"已在 {display_app} 中打开 ForeRSI 工作区 · {session_name}"
    if display_app == "ForeRSI":
        return f"Opened ForeRSI workspace · {session_name}"
    return f"Opened ForeRSI workspace in {display_app} · {session_name}"
