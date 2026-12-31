# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Locate installed native agent CLIs or bootstrap them via their official user installers."""

import asyncio
import os
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

from loguru import logger

from forersi.utils.process import terminate_process_tree

__all__ = ["find_installed_cli", "get_or_install_cli", "resolve_cli_executable"]

WINDOWS_LAUNCHABLE_SUFFIXES = (".com", ".exe", ".bat", ".cmd")
INSTALLER_CONNECT_TIMEOUT_SECONDS = 30
INSTALLER_MAX_DOWNLOAD_SECONDS = 180


async def get_or_install_cli(
    command_name: str,
    installed_path: Path,
    installer_url: str,
    *,
    shell: str = "sh",
    environment: Mapping[str, str] | None = None,
) -> Path:
    """Resolve `command_name` on `PATH` or at `installed_path`, running `installer_url` if absent.

    Called by `AgentRuntime.ensure_installed` across all four native backends. Returns the
    resolved absolute launcher path, or raises `FileNotFoundError` / `CalledProcessError` if
    installation fails to materialize an executable.

    Resolution flow:
        find_installed_cli(command_name, installed_path)
            +-- found   --> return absolute Path immediately
            +-- missing --> download installer_url into TemporaryDirectory
                        --> execute via PowerShell (Windows) or `shell` (POSIX)
                        --> re-check PATH / installed_path --> return absolute Path
    """
    if (found := find_installed_cli(command_name, installed_path)) is not None:
        return found

    logger.info("Installing {} with its official installer", command_name)
    installer_environment = dict(os.environ)
    if environment is not None:
        installer_environment.update(environment)

    shell_name = "powershell.exe" if os.name == "nt" else shell
    env_path = installer_environment.get("PATH")
    shell_executable = shutil.which(shell_name, path=env_path)
    if shell_executable is None:
        raise FileNotFoundError(
            f"Cannot install {command_name}: required shell {shell_name!r} was not found on PATH. "
            f"Install {shell_name!r} or install {command_name} manually from {installer_url}."
        )
    curl_name = "curl.exe" if os.name == "nt" else "curl"
    curl_executable = shutil.which(curl_name, path=env_path)

    # Download to a private temporary directory before executing so partial network failures
    # never feed truncated script text into the shell interpreter.
    with TemporaryDirectory(prefix=f"forersi-{command_name}-install-") as directory:
        installer = Path(directory) / ("install.ps1" if os.name == "nt" else "install.sh")
        if curl_executable is not None:
            await _run_installation_command(
                [
                    curl_executable,
                    "--fail",
                    "--silent",
                    "--show-error",
                    "--location",
                    "--connect-timeout",
                    str(INSTALLER_CONNECT_TIMEOUT_SECONDS),
                    "--max-time",
                    str(INSTALLER_MAX_DOWNLOAD_SECONDS),
                    "--output",
                    str(installer),
                    installer_url,
                ],
                installer_environment,
            )
        else:
            await asyncio.to_thread(_download_installer_urllib, installer_url, installer)
        command = (
            [
                shell_executable,
                "-NoProfile",
                "-NonInteractive",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(installer),
            ]
            if os.name == "nt"
            else [shell_executable, str(installer)]
        )
        await _run_installation_command(command, installer_environment)

    executable = find_installed_cli(command_name, installed_path)
    if executable is None:
        raise FileNotFoundError(
            f"The {command_name} installer finished without an executable on PATH or at {installed_path}."
        )
    return executable


def find_installed_cli(command_name: str, installed_path: Path) -> Path | None:
    """Return the resolved executable path for `command_name` or `installed_path` if installed."""
    return resolve_cli_executable(command_name) or resolve_cli_executable(str(installed_path))


def resolve_cli_executable(target: str) -> Path | None:
    """Resolve `target` on `PATH` or by path, restricting Windows results to `CreateProcessW` types.

    On Windows, npm/pnpm/Cloud SDK directories place `.ps1` shims alongside `.cmd`/`.exe` launchers.
    When `PATHEXT` lists `.PS1` or `.JS` ahead of `.CMD`/`.EXE`, `shutil.which` returns a script
    that fails `asyncio.create_subprocess_exec` with `WinError 193`; this helper falls back across
    `PATHEXT`-ordered `.com`/`.exe`/`.bat`/`.cmd` candidates without mutating `os.environ`.
    """
    found = shutil.which(target)
    if os.name != "nt":
        return Path(found).absolute() if found is not None else None
    if found is not None and Path(found).suffix.lower() in WINDOWS_LAUNCHABLE_SUFFIXES:
        return Path(found).absolute()

    ordered_suffixes: list[str] = []
    for raw_ext in os.environ.get("PATHEXT", "").split(os.pathsep):
        cleaned = raw_ext.strip().rstrip(".").lower()
        if not cleaned:
            continue
        normalized = cleaned if cleaned.startswith(".") else f".{cleaned}"
        if normalized in WINDOWS_LAUNCHABLE_SUFFIXES and normalized not in ordered_suffixes:
            ordered_suffixes.append(normalized)
    for default_ext in WINDOWS_LAUNCHABLE_SUFFIXES:
        if default_ext not in ordered_suffixes:
            ordered_suffixes.append(default_ext)

    dirname, basename = os.path.split(target)
    if not basename:
        return None
    if dirname:
        search_dirs = [dirname]
    else:
        path_env = os.environ.get("PATH")
        if path_env == "":
            return None
        search_dirs = (path_env if path_env is not None else os.defpath).split(os.pathsep)

    stem_suffix = Path(basename).suffix.lower()
    candidate_names = [f"{basename}{ext}" for ext in ordered_suffixes]
    if stem_suffix in WINDOWS_LAUNCHABLE_SUFFIXES:
        candidate_names.insert(0, basename)

    seen_dirs: set[str] = set()
    for raw_dir in search_dirs:
        if not raw_dir:
            continue
        norm_dir = os.path.normcase(raw_dir)
        if norm_dir in seen_dirs:
            continue
        seen_dirs.add(norm_dir)
        dir_path = Path(raw_dir)
        for candidate_name in candidate_names:
            candidate = dir_path / candidate_name
            if candidate.is_file():
                return candidate.absolute()
    return None


def _download_installer_urllib(installer_url: str, destination: Path) -> None:
    """Download `installer_url` to `destination` via stdlib `urllib.request` when `curl` is absent."""
    request = urllib.request.Request(
        installer_url,
        headers={"User-Agent": "forersi-installer"},
    )
    try:
        with (
            urllib.request.urlopen(request, timeout=INSTALLER_CONNECT_TIMEOUT_SECONDS) as response,
            destination.open("wb") as handle,
        ):
            shutil.copyfileobj(response, handle)
    except (urllib.error.URLError, OSError) as error:
        raise RuntimeError(
            f"Failed to download installer for {installer_url} (curl is not installed on PATH): {error}"
        ) from error


async def _run_installation_command(command: Sequence[str], environment: Mapping[str, str]) -> None:
    """Run an installer command, mirror its output to `stderr`, and reap its tree if cancelled.

    Called by `get_or_install_cli`. Capturing `stdout` over a pipe (`stdout=PIPE`) makes official
    installers detect non-TTY output so they do not auto-launch an interactive CLI session at the
    end of installation while still streaming progress bytes to `sys.stderr`.
    """
    process = await asyncio.create_subprocess_exec(
        *command,
        env=environment,
        stdout=asyncio.subprocess.PIPE,
    )
    try:
        if process.stdout is None:
            raise RuntimeError("The installer process did not expose stdout.")
        while output := await process.stdout.read(65536):
            sys.stderr.buffer.write(output)
            sys.stderr.buffer.flush()
        returncode = await process.wait()
    except BaseException:
        await terminate_process_tree(process, timeout=1.5)
        raise

    if returncode != 0:
        raise subprocess.CalledProcessError(returncode, command)
