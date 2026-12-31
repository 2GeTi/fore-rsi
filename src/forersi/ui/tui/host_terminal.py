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

PREFERRED_MACOS_GPU_TERMINALS = (
    ("ghostty", "Ghostty.app"),
    ("kitty", "kitty.app"),
    ("wezterm", "WezTerm.app"),
)
PREFERRED_LINUX_GPU_TERMINALS = (
    ("ghostty", ("ghostty",), "Ghostty"),
    ("kitty", ("kitty",), "Kitty"),
    ("wezterm", ("wezterm-gui", "wezterm"), "WezTerm"),
)
KITTY_GRAPHICS_TERM_PROGRAMS = frozenset({"ghostty", "kitty", "wezterm"})
OUTER_MUX_ENV_KEYS = ("TMUX", "TMUX_PANE", "STY", "ZELLIJ", "ZELLIJ_SESSION_NAME")
OUTER_WRAPPER_ENV_KEYS = frozenset(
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
CALLING_HOST_ENV_KEYS = frozenset(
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
        if (upper_key.endswith("_PROXY") or upper_key.startswith("UV_")) and "@" in value:
            continue
        assignments.append(f"{key}={value}")
    return assignments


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
    """Open `forersi` in an installed Kitty-graphics GPU terminal across macOS, Linux, and Windows."""
    env = os.environ if environ is None else environ
    if inside_forersi_pane() or (
        not allow_non_tty and not (sys.stdin.isatty() and sys.stdout.isatty())
    ):
        return None
    if any(env.get(k, "").strip() for k in ("SSH_CONNECTION", "SSH_CLIENT", "SSH_TTY")) or env.get(
        "CI", ""
    ).strip().lower() in ("1", "true", "yes"):
        return None
    plat = sys.platform if platform_name is None else platform_name
    term = env.get("TERM", "").strip().lower()
    if term == "dumb" or (not term and plat != "win32"):
        return None
    pref = env.get("FORERSI_HOST_TERMINAL", "auto").strip().lower() or "auto"
    if pref in ("current", "none", "0", "false", "off"):
        return None
    active = detect_active_host_terminal(env)
    if (pref == "auto" and active in KITTY_GRAPHICS_TERM_PROGRAMS) or (
        active is not None and pref == active
    ):
        return None

    cwd = str(Path.cwd().resolve())
    child_env = {k: v for k, v in env.items() if k not in CALLING_HOST_ENV_KEYS}
    child_env["FORERSI_HOST_TERMINAL"] = "current"
    eff_path = child_env.get("PATH") if search_path is None else search_path

    if plat == "darwin":
        return _handoff_macos(session_name, arguments, pref, cwd, env, child_env, macos_app_roots)
    if plat.startswith("linux"):
        return (
            _handoff_linux(session_name, arguments, pref, cwd, child_env, eff_path)
            if (env.get("WAYLAND_DISPLAY", "").strip() or env.get("DISPLAY", "").strip())
            else None
        )
    if plat == "win32":
        return _handoff_windows(session_name, arguments, pref, cwd, child_env, eff_path)
    return None


def detect_active_host_terminal(environ: Mapping[str, str] | None = None) -> str | None:
    env = os.environ if environ is None else environ
    if any(env.get(k, "").strip() for k in OUTER_MUX_ENV_KEYS):
        return None
    if tp := env.get("TERM_PROGRAM", "").strip().lower():
        return (
            tp if tp in KITTY_GRAPHICS_TERM_PROGRAMS else ("iterm" if tp == "iterm.app" else None)
        )
    if any(
        env.get(k, "").strip()
        for k in ("WT_SESSION", "VSCODE_PID", "VSCODE_IPC_HOOK_CLI", "CURSOR_TRACE_ID")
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
    for env_key, kind in (
        ("GHOSTTY_RESOURCES_DIR", "ghostty"),
        ("KITTY_WINDOW_ID", "kitty"),
        ("WEZTERM_PANE", "wezterm"),
        ("WEZTERM_EXECUTABLE", "wezterm"),
        ("ITERM_SESSION_ID", "iterm"),
    ):
        if env.get(env_key, "").strip():
            return kind
    return None


def resolve_macos_gpu_terminal_app(
    preference: str, *, search_roots: Sequence[Path] | None = None
) -> tuple[str, Path] | None:
    roots = (
        tuple(search_roots)
        if search_roots is not None
        else (Path("/Applications"), Path.home() / "Applications")
    )
    cands = (("iterm", "iTerm.app"),) if preference == "iterm" else PREFERRED_MACOS_GPU_TERMINALS
    for key, bundle in cands:
        if preference in ("auto", key):
            for root in roots:
                if (p := root / bundle).is_dir():
                    return key, p
    return None


def resolve_linux_gpu_terminal(
    preference: str, *, search_path: str | None = None
) -> tuple[str, str, str] | None:
    for key, bins, name in PREFERRED_LINUX_GPU_TERMINALS:
        if preference in ("auto", key):
            for b in bins:
                if found := shutil.which(b, path=search_path):
                    return key, found, name
    return None


def resolve_windows_gpu_terminal(
    preference: str, *, environ: Mapping[str, str] | None = None, search_path: str | None = None
) -> tuple[str, Path, str] | None:
    if preference not in ("auto", "wezterm"):
        return None
    for b in ("wezterm-gui.exe", "wezterm-gui"):
        if found := shutil.which(b, path=search_path):
            return "wezterm", Path(found), "WezTerm"
    env = os.environ if environ is None else environ
    lad = env.get("LOCALAPPDATA", "").strip()
    for root in (
        env.get("ProgramFiles", ""),
        env.get("ProgramW6432", ""),
        str(Path(lad) / "Programs") if lad else "",
    ):
        if root and (c := Path(root) / "WezTerm" / "wezterm-gui.exe").is_file():
            return "wezterm", c, "WezTerm"
    return None


def _handoff_macos(
    session_name: str,
    arguments: Sequence[str],
    preference: str,
    cwd: str,
    environ: Mapping[str, str],
    child_env: Mapping[str, str],
    app_roots: Sequence[Path] | None,
) -> str | None:
    found = resolve_macos_gpu_terminal_app(preference, search_roots=app_roots)
    if found is None:
        return None
    kind, app_path = found
    tp = environ.get("TERM_PROGRAM", "").strip()
    unset = [arg for k in sorted(OUTER_WRAPPER_ENV_KEYS) if k in environ for arg in ("-u", k)]
    preserved_env = _macos_preserved_env_assignments(child_env)
    inner = [
        "env",
        *unset,
        *preserved_env,
        "FORERSI_HOST_TERMINAL=current",
        sys.executable,
        "-m",
        "forersi",
        *arguments,
    ]
    senv = dict(child_env)
    try:
        if kind == "ghostty":
            cfg = ghostty_configured_keys()
            gargs = [
                f"--working-directory={cwd}",
                "--confirm-close-surface=false",
                "--auto-update=off",
            ]
            if "font-thicken" not in cfg:
                gargs.extend(["--font-thicken=true", "--font-thicken-strength=85"])
            if (
                "font-size" not in cfg
                and tp == "Apple_Terminal"
                and (pt := apple_terminal_font_size()) is not None
            ):
                gargs.append(
                    f"--font-size={int(pt) if abs(pt - round(pt)) < 0.05 else f'{pt:.1f}'}"
                )
            icon = resolve_forersi_macos_icon()
            if icon is not None and "macos-custom-icon" not in cfg:
                gargs.extend(["--macos-icon=custom", f"--macos-custom-icon={icon}"])
            bundle = ensure_forersi_ghostty_bundle(app_path, icon)
            if calling_terminal_is_light(tp, environ=environ) and not (
                {"theme", "background"} & cfg
            ):
                gargs.extend(
                    [
                        "--theme=Apple System Colors Light",
                        "--window-theme=light",
                        "--background=#ffffff",
                        "--foreground=#000000",
                    ]
                )
            subprocess.run(
                [
                    "open",
                    "-na",
                    str(bundle),
                    "--args",
                    *gargs,
                    "-e",
                    "/bin/sh",
                    "-c",
                    _posix_guarded_cmd(inner),
                ],
                env=senv,
                check=True,
                capture_output=True,
            )
            return format_workspace_handoff_notice(
                "ForeRSI" if bundle.name == "ForeRSI.app" else "Ghostty", session_name
            )
        if kind == "kitty":
            subprocess.run(
                ["open", "-na", str(app_path), "--args", "--directory", cwd, *inner],
                env=senv,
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
                    *inner,
                ],
                env=senv,
                check=True,
                capture_output=True,
            )
            return format_workspace_handoff_notice("WezTerm", session_name)
        if kind == "iterm":
            sline = f"cd {shlex.quote(cwd)} && exec " + " ".join(shlex.quote(p) for p in inner)
            esc = sline.replace("\\", "\\\\").replace('"', '\\"')
            subprocess.run(
                [
                    "osascript",
                    "-e",
                    f'tell application "iTerm" to create window with default profile command "{esc}"',
                    "-e",
                    'tell application "iTerm" to activate',
                ],
                env=senv,
                check=True,
                capture_output=True,
            )
            return format_workspace_handoff_notice("iTerm2", session_name)
    except (OSError, subprocess.SubprocessError):
        return None
    return None


def _handoff_linux(
    session_name: str,
    arguments: Sequence[str],
    preference: str,
    cwd: str,
    child_env: Mapping[str, str],
    search_path: str | None,
) -> str | None:
    found = resolve_linux_gpu_terminal(preference, search_path=search_path)
    if found is None:
        return None
    kind, exe, name = found
    fcmd = [sys.executable, "-m", "forersi", *arguments]
    if kind == "ghostty":
        cmd = [
            exe,
            f"--working-directory={cwd}",
            "--confirm-close-surface=false",
            "-e",
            "/bin/sh",
            "-c",
            _posix_guarded_cmd(fcmd),
        ]
    elif kind == "kitty":
        cmd = [exe, "--directory", cwd, *fcmd]
    else:
        cmd = [exe, "start", "--always-new-process", "--cwd", cwd, "--", *fcmd]
    try:
        subprocess.Popen(
            cmd,
            cwd=cwd,
            env=dict(child_env),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=(os.name != "nt"),
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return format_workspace_handoff_notice(name, session_name)


def _handoff_windows(
    session_name: str,
    arguments: Sequence[str],
    preference: str,
    cwd: str,
    child_env: Mapping[str, str],
    search_path: str | None,
) -> str | None:
    found = resolve_windows_gpu_terminal(preference, environ=child_env, search_path=search_path)
    if found is None:
        return None
    _, exe_path, name = found
    flags = (
        (
            getattr(subprocess, "DETACHED_PROCESS", 0)
            | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        )
        if os.name == "nt"
        else 0
    )
    try:
        subprocess.Popen(
            [
                str(exe_path),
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
            creationflags=flags,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return format_workspace_handoff_notice(name, session_name)


def _posix_guarded_cmd(command: Sequence[str]) -> str:
    q = " ".join(shlex.quote(p) for p in command)
    return f'{q}; rc=$?; if [ "$rc" -ne 0 ] && [ "$rc" -ne 130 ]; then printf "\\n[forersi exited with status %s: press Enter to close] " "$rc"; read -r _; fi; exit $rc'


def format_workspace_handoff_notice(display_app: str, session_name: str) -> str:
    return (
        f"Opened ForeRSI workspace ({session_name})"
        if display_app == "ForeRSI"
        else f"Opened ForeRSI workspace in {display_app} ({session_name})"
    )
