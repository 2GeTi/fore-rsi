# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Cross-platform Kitty-PNG GPU host terminal detection and desktop window handoff."""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from forersi.ui.tui.macos_bundle import (
    apple_terminal_font_size,
    calling_terminal_is_light,
    ensure_forersi_ghostty_bundle,
    ghostty_configured_keys,
    resolve_forersi_macos_icon,
)
from forersi.ui.tui.tui_runner import inside_forersi_pane

__all__ = [
    "detect_active_host_terminal",
    "format_workspace_handoff_notice",
    "maybe_handoff_to_gpu_terminal",
    "resolve_linux_gpu_terminal",
    "resolve_macos_gpu_terminal_app",
    "resolve_windows_gpu_terminal",
]

PREFERRED_MACOS_GPU_TERMINALS: tuple[tuple[str, str], ...] = (
    ("ghostty", "Ghostty.app"),
    ("kitty", "kitty.app"),
    ("wezterm", "WezTerm.app"),
)
PREFERRED_LINUX_GPU_TERMINALS: tuple[tuple[str, tuple[str, ...], str], ...] = (
    ("ghostty", ("ghostty",), "Ghostty"),
    ("kitty", ("kitty",), "Kitty"),
    ("wezterm", ("wezterm-gui", "wezterm"), "WezTerm"),
)
KITTY_GRAPHICS_TERM_PROGRAMS: frozenset[str] = frozenset({"ghostty", "kitty", "wezterm"})
OUTER_MUX_ENV_KEYS: tuple[str, ...] = ("TMUX", "TMUX_PANE", "STY", "ZELLIJ", "ZELLIJ_SESSION_NAME")
OUTER_WRAPPER_ENV_KEYS: frozenset[str] = frozenset(
    {
        *OUTER_MUX_ENV_KEYS,
        "WT_SESSION",
        "WT_PROFILE_ID",
        "VSCODE_PID",
        "VSCODE_IPC_HOOK_CLI",
        "VSCODE_GIT_IPC_HANDLE",
        "CURSOR_TRACE_ID",
    }
)
CALLING_HOST_ENV_KEYS: frozenset[str] = frozenset(
    {
        *OUTER_WRAPPER_ENV_KEYS,
        "TERM_PROGRAM",
        "TERM_PROGRAM_VERSION",
        "TERM_SESSION_ID",
        "ITERM_SESSION_ID",
        "GHOSTTY_RESOURCES_DIR",
        "GHOSTTY_BIN_DIR",
        "KITTY_WINDOW_ID",
        "KITTY_PID",
        "WEZTERM_PANE",
        "WEZTERM_EXECUTABLE",
        "WEZTERM_UNIX_SOCKET",
    }
)
# macOS `open -na` launches GUI bundles with launchd's minimal env; forward strictly non-secret runtime vars.
_MACOS_PRESERVED_ENV_KEYS: frozenset[str] = frozenset(
    {
        "PATH",
        "VIRTUAL_ENV",
        "CONDA_PREFIX",
        "CONDA_DEFAULT_ENV",
        "PYTHONPATH",
        "SSH_AUTH_SOCK",
        "TMPDIR",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "TZ",
        "TEXTUAL_THEME",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "NO_PROXY",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "REQUESTS_CA_BUNDLE",
        "NODE_EXTRA_CA_CERTS",
        "CODEX_HOME",
        "CODEX_INSTALL_DIR",
        "CODEX_SQLITE_HOME",
        "CLAUDE_CONFIG_DIR",
        "PI_CODING_AGENT_DIR",
        "ANTIGRAVITY_APP_DATA_DIR",
    }
)
_MACOS_PRESERVED_ENV_PREFIXES: tuple[str, ...] = ("FORERSI_", "FRSI_", "XDG_", "UV_")
_MACOS_SECRET_ENV_MARKERS: tuple[str, ...] = (
    "KEY",
    "TOKEN",
    "SECRET",
    "PASSWORD",
    "PASSWD",
    "CREDENTIAL",
    "AUTH",
)


def maybe_handoff_to_gpu_terminal(
    session_name: str,
    arguments: Sequence[str],
    *,
    platform_name: str | None = None,
    allow_non_tty: bool = False,
    environ: Mapping[str, str] | None = None,
    macos_app_roots: Sequence[Path] | None = None,
    search_path: str | None = None,
) -> str | None:
    """Open `forersi` in an installed Kitty-graphics GPU terminal across macOS, Linux, and Windows.

    Controlled by `FORERSI_HOST_TERMINAL` (`auto` [default], `ghostty`, `kitty`, `wezterm`,
    `iterm` on macOS, or `current` to stay in the calling terminal).

    Handoff decision flow:
        check guards (not nested pane, interactive TTY, not incoming SSH/CI, valid `TERM`)
            --> read `FORERSI_HOST_TERMINAL` (`current`/`off` --> stay; `auto` + Kitty host --> stay)
            +-- `darwin`  --> `open -na` `ForeRSI.app` (`Ghostty`) -> `kitty.app` -> `WezTerm.app`
            +-- `linux*`  --> require `WAYLAND_DISPLAY` or `DISPLAY` --> spawn `ghostty` -> `kitty` -> `wezterm`
            +-- `win32`   --> spawn detached `wezterm-gui.exe` (`TERM` may be unset on Windows shells)
    """
    env = os.environ if environ is None else environ
    if inside_forersi_pane():
        return None
    if not allow_non_tty and not (sys.stdin.isatty() and sys.stdout.isatty()):
        return None
    if any(env.get(ssh_var, "").strip() for ssh_var in ("SSH_CONNECTION", "SSH_CLIENT", "SSH_TTY")):
        return None
    if env.get("CI", "").strip().lower() in ("1", "true", "yes"):
        return None

    target_platform = sys.platform if platform_name is None else platform_name
    term_value = env.get("TERM", "").strip().lower()
    if term_value == "dumb" or (not term_value and target_platform != "win32"):
        return None

    pref = env.get("FORERSI_HOST_TERMINAL", "auto").strip().lower() or "auto"
    if pref in ("current", "none", "0", "false", "off"):
        return None
    active_host = detect_active_host_terminal(env)
    if (pref == "auto" and active_host in KITTY_GRAPHICS_TERM_PROGRAMS) or (
        active_host is not None and pref == active_host
    ):
        return None

    cwd = str(Path.cwd().resolve())
    child_env = build_handoff_child_env(env)
    effective_path = child_env.get("PATH") if search_path is None else search_path

    if target_platform == "darwin":
        return handoff_to_macos_gpu_terminal(
            session_name=session_name,
            arguments=arguments,
            preference=pref,
            cwd=cwd,
            environ=env,
            child_env=child_env,
            app_roots=macos_app_roots,
        )
    if target_platform.startswith("linux"):
        if not (env.get("WAYLAND_DISPLAY", "").strip() or env.get("DISPLAY", "").strip()):
            return None
        return handoff_to_linux_gpu_terminal(
            session_name=session_name,
            arguments=arguments,
            preference=pref,
            cwd=cwd,
            child_env=child_env,
            search_path=effective_path,
        )
    if target_platform == "win32":
        return handoff_to_windows_gpu_terminal(
            session_name=session_name,
            arguments=arguments,
            preference=pref,
            cwd=cwd,
            child_env=child_env,
            search_path=effective_path,
        )
    return None


def build_handoff_child_env(environ: Mapping[str, str]) -> dict[str, str]:
    """Build sanitized child environment stripping outer multiplexer/IDE/host-terminal markers."""
    cleaned = {k: v for k, v in environ.items() if k not in CALLING_HOST_ENV_KEYS}
    cleaned["FORERSI_HOST_TERMINAL"] = "current"
    return cleaned


def detect_active_host_terminal(
    environ: Mapping[str, str] | None = None,
) -> str | None:
    """Return `'ghostty'`, `'kitty'`, `'wezterm'`, or `'iterm'` when directly inside that outer terminal."""
    env = os.environ if environ is None else environ
    if any(env.get(mux_var, "").strip() for mux_var in OUTER_MUX_ENV_KEYS):
        return None

    term_program = env.get("TERM_PROGRAM", "").strip().lower()
    if term_program:
        if term_program in KITTY_GRAPHICS_TERM_PROGRAMS:
            return term_program
        if term_program == "iterm.app":
            return "iterm"
        return None

    if any(
        env.get(non_kitty_var, "").strip()
        for non_kitty_var in ("WT_SESSION", "VSCODE_PID", "VSCODE_IPC_HOOK_CLI", "CURSOR_TRACE_ID")
    ):
        return None

    term = env.get("TERM", "").strip().lower()
    if term == "xterm-ghostty":
        return "ghostty"
    if term == "xterm-kitty":
        return "kitty"
    if term in ("wezterm", "xterm-wezterm"):
        return "wezterm"
    if term and term not in ("xterm-256color", "xterm", "xterm-color"):
        return None

    if env.get("GHOSTTY_RESOURCES_DIR", "").strip():
        return "ghostty"
    if env.get("KITTY_WINDOW_ID", "").strip():
        return "kitty"
    if env.get("WEZTERM_PANE", "").strip() or env.get("WEZTERM_EXECUTABLE", "").strip():
        return "wezterm"
    if env.get("ITERM_SESSION_ID", "").strip():
        return "iterm"
    return None


def resolve_macos_gpu_terminal_app(
    preference: str,
    *,
    search_roots: Sequence[Path] | None = None,
) -> tuple[str, Path] | None:
    """Locate an installed macOS GPU terminal (`Ghostty -> Kitty -> WezTerm`, or explicit `iTerm2`)."""
    roots = (
        tuple(search_roots)
        if search_roots is not None
        else (Path("/Applications"), Path.home() / "Applications")
    )
    candidates: tuple[tuple[str, str], ...] = (
        (("iterm", "iTerm.app"),) if preference == "iterm" else PREFERRED_MACOS_GPU_TERMINALS
    )
    for key, bundle_name in candidates:
        if preference not in ("auto", key):
            continue
        for root in roots:
            app_path = root / bundle_name
            if app_path.is_dir():
                return key, app_path
    return None


def resolve_linux_gpu_terminal(
    preference: str,
    *,
    search_path: str | None = None,
) -> tuple[str, str, str] | None:
    """Locate an installed Linux desktop GPU terminal (`ghostty -> kitty -> wezterm`)."""
    for key, binary_names, display_name in PREFERRED_LINUX_GPU_TERMINALS:
        if preference not in ("auto", key):
            continue
        for binary_name in binary_names:
            found = shutil.which(binary_name, path=search_path)
            if found:
                return key, found, display_name
    return None


def resolve_windows_gpu_terminal(
    preference: str,
    *,
    environ: Mapping[str, str] | None = None,
    search_path: str | None = None,
) -> tuple[str, Path, str] | None:
    """Locate an installed Windows Kitty-graphics GPU terminal (`WezTerm`)."""
    if preference not in ("auto", "wezterm"):
        return None
    env = os.environ if environ is None else environ
    for binary_name in ("wezterm-gui.exe", "wezterm-gui"):
        found = shutil.which(binary_name, path=search_path)
        if found:
            return "wezterm", Path(found), "WezTerm"
    local_app_data = env.get("LOCALAPPDATA", "").strip()
    install_roots = (
        env.get("ProgramFiles", ""),
        env.get("ProgramW6432", ""),
        str(Path(local_app_data) / "Programs") if local_app_data else "",
    )
    for root in install_roots:
        if root and (candidate := Path(root) / "WezTerm" / "wezterm-gui.exe").is_file():
            return "wezterm", candidate, "WezTerm"
    return None


def handoff_to_macos_gpu_terminal(
    *,
    session_name: str,
    arguments: Sequence[str],
    preference: str,
    cwd: str,
    environ: Mapping[str, str],
    child_env: Mapping[str, str],
    app_roots: Sequence[Path] | None = None,
) -> str | None:
    """Launch `ForeRSI.app` (`Ghostty`), `kitty.app`, `WezTerm.app`, or `iTerm.app` on macOS."""
    found = resolve_macos_gpu_terminal_app(preference, search_roots=app_roots)
    if found is None:
        return None
    kind, app_path = found
    term_program = environ.get("TERM_PROGRAM", "").strip()
    unset_args = [
        arg for key in sorted(OUTER_WRAPPER_ENV_KEYS) if key in environ for arg in ("-u", key)
    ]
    preserved_env = _macos_preserved_env_assignments(child_env)
    inner_cmd = [
        "env",
        *unset_args,
        *preserved_env,
        "FORERSI_HOST_TERMINAL=current",
        sys.executable,
        "-m",
        "forersi",
        *arguments,
    ]
    spawn_env = dict(child_env)
    try:
        if kind == "ghostty":
            configured_keys = ghostty_configured_keys()
            ghostty_args = [
                f"--working-directory={cwd}",
                "--confirm-close-surface=false",
                "--auto-update=off",
            ]
            if "font-thicken" not in configured_keys:
                ghostty_args.extend(["--font-thicken=true", "--font-thicken-strength=85"])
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
                ghostty_args.extend(["--macos-icon=custom", f"--macos-custom-icon={custom_icon}"])
            launch_bundle = ensure_forersi_ghostty_bundle(app_path, custom_icon)
            if calling_terminal_is_light(term_program, environ=environ) and not (
                {"theme", "background"} & configured_keys
            ):
                ghostty_args.extend(
                    [
                        "--theme=Apple System Colors Light",
                        "--window-theme=light",
                        "--background=#ffffff",
                        "--foreground=#000000",
                    ]
                )
            guarded_shell = build_posix_guarded_shell_command(inner_cmd)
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
                env=spawn_env,
                check=True,
                capture_output=True,
            )
            display_app = "ForeRSI" if launch_bundle.name == "ForeRSI.app" else "Ghostty"
            return format_workspace_handoff_notice(display_app, session_name)
        if kind == "kitty":
            subprocess.run(
                ["open", "-na", str(app_path), "--args", "--directory", cwd, *inner_cmd],
                env=spawn_env,
                check=True,
                capture_output=True,
            )
            return format_workspace_handoff_notice("Kitty", session_name)
        if kind == "wezterm":
            subprocess.run(
                [
                    "open",
                    "-na",
                    str(app_path),
                    "--args",
                    "start",
                    "--always-new-process",
                    "--cwd",
                    cwd,
                    "--",
                    *inner_cmd,
                ],
                env=spawn_env,
                check=True,
                capture_output=True,
            )
            return format_workspace_handoff_notice("WezTerm", session_name)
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
                env=spawn_env,
                check=True,
                capture_output=True,
            )
            return format_workspace_handoff_notice("iTerm2", session_name)
    except (OSError, subprocess.SubprocessError):
        return None
    return None


def handoff_to_linux_gpu_terminal(
    *,
    session_name: str,
    arguments: Sequence[str],
    preference: str,
    cwd: str,
    child_env: Mapping[str, str],
    search_path: str | None,
) -> str | None:
    """Spawn a detached Linux GUI `ghostty`, `kitty`, or `wezterm` window running `forersi`."""
    found = resolve_linux_gpu_terminal(preference, search_path=search_path)
    if found is None:
        return None
    kind, executable, display_name = found
    forersi_cmd = [sys.executable, "-m", "forersi", *arguments]
    if kind == "ghostty":
        command = [
            executable,
            f"--working-directory={cwd}",
            "--confirm-close-surface=false",
            "-e",
            "/bin/sh",
            "-c",
            build_posix_guarded_shell_command(forersi_cmd),
        ]
    elif kind == "kitty":
        command = [executable, "--directory", cwd, *forersi_cmd]
    else:
        command = [executable, "start", "--always-new-process", "--cwd", cwd, "--", *forersi_cmd]
    try:
        subprocess.Popen(
            command,
            cwd=cwd,
            env=dict(child_env),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=(os.name != "nt"),
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return format_workspace_handoff_notice(display_name, session_name)


def handoff_to_windows_gpu_terminal(
    *,
    session_name: str,
    arguments: Sequence[str],
    preference: str,
    cwd: str,
    child_env: Mapping[str, str],
    search_path: str | None,
) -> str | None:
    """Spawn a detached Windows `wezterm-gui.exe` window running `forersi`."""
    found = resolve_windows_gpu_terminal(
        preference,
        environ=child_env,
        search_path=search_path,
    )
    if found is None:
        return None
    _, executable_path, display_name = found
    creationflags = (
        getattr(subprocess, "DETACHED_PROCESS", 0)
        | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        if os.name == "nt"
        else 0
    )
    try:
        subprocess.Popen(
            [
                str(executable_path),
                "start",
                "--always-new-process",
                "--cwd",
                cwd,
                "--",
                sys.executable,
                "-m",
                "forersi",
                *arguments,
            ],
            cwd=cwd,
            env=dict(child_env),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creationflags,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return format_workspace_handoff_notice(display_name, session_name)


def _macos_preserved_env_assignments(child_env: Mapping[str, str]) -> list[str]:
    """Select strictly non-secret `KEY=VALUE` assignments to forward across macOS `open -na` / `osascript`."""
    assignments: list[str] = []
    for key in sorted(child_env):
        if (
            not key
            or key == "FORERSI_HOST_TERMINAL"
            or key in CALLING_HOST_ENV_KEYS
            or "=" in key
            or "\x00" in key
        ):
            continue
        upper_key = key.upper()
        if (
            key not in _MACOS_PRESERVED_ENV_KEYS
            and upper_key not in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY")
            and not key.startswith(_MACOS_PRESERVED_ENV_PREFIXES)
        ):
            continue
        if key != "SSH_AUTH_SOCK" and any(m in upper_key for m in _MACOS_SECRET_ENV_MARKERS):
            continue
        value = child_env[key]
        if "\x00" in value or "\n" in value or "\r" in value:
            continue
        # Block embedded credentials in proxy or `UV_*` index URLs (e.g. `https://user:pass@host`).
        if (upper_key.endswith("_PROXY") or upper_key.startswith("UV_")) and "@" in value:
            continue
        assignments.append(f"{key}={value}")
    return assignments


def build_posix_guarded_shell_command(command: Sequence[str]) -> str:
    """Wrap `command` so non-zero / non-130 startup errors remain readable until Enter is pressed."""
    quoted_cmd = " ".join(shlex.quote(part) for part in command)
    return (
        f"{quoted_cmd}; rc=$?; "
        'if [ "$rc" -ne 0 ] && [ "$rc" -ne 130 ]; then '
        'printf "\\n[forersi exited with status %s: press Enter to close] " "$rc"; '
        "read -r _; fi; exit $rc"
    )


def format_workspace_handoff_notice(display_app: str, session_name: str) -> str:
    """Format a concise English CLI confirmation after opening a desktop GPU terminal window."""
    if display_app == "ForeRSI":
        return f"Opened ForeRSI workspace ({session_name})"
    return f"Opened ForeRSI workspace in {display_app} ({session_name})"
