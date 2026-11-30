# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Locate installed native agent CLIs or bootstrap them via their official user installers."""

import asyncio
import os
import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory

import psutil
from loguru import logger

__all__ = ["find_installed_cli", "get_or_install_cli"]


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

    # Download to a private temporary directory before executing so partial network failures
    # never feed truncated script text into the shell interpreter.
    with TemporaryDirectory(prefix=f"fore-rsi-{command_name}-install-") as directory:
        installer = Path(directory) / ("install.ps1" if os.name == "nt" else "install.sh")
        await run_installation_command(
            [
                "curl.exe" if os.name == "nt" else "curl",
                "--fail",
                "--silent",
                "--show-error",
                "--location",
                "--output",
                str(installer),
                installer_url,
            ],
            installer_environment,
        )
        interpreter = (
            ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File"]
            if os.name == "nt"
            else [shell]
        )
        await run_installation_command([*interpreter, str(installer)], installer_environment)

    executable = shutil.which(command_name) or shutil.which(str(installed_path))
    if executable is None:
        raise FileNotFoundError(
            f"The {command_name} installer finished without an executable on PATH or at {installed_path}."
        )
    return Path(executable).absolute()


def find_installed_cli(command_name: str, installed_path: Path) -> Path | None:
    """Return the resolved executable path for `command_name` or `installed_path` if installed."""
    executable = shutil.which(command_name) or shutil.which(str(installed_path))
    return Path(executable).absolute() if executable is not None else None


async def run_installation_command(command: Sequence[str], environment: Mapping[str, str]) -> None:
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
        # Shell/PowerShell installers spawn child downloaders and unpackers; terminate the
        # entire descendant tree before reaping the parent process.
        children: list[psutil.Process] = []
        try:
            if process.returncode is None:
                with suppress(psutil.NoSuchProcess):
                    children = psutil.Process(process.pid).children(recursive=True)
            for child in children:
                with suppress(psutil.NoSuchProcess):
                    child.terminate()
        finally:
            if process.returncode is None:
                with suppress(ProcessLookupError):
                    process.terminate()
            await process.wait()
            await asyncio.to_thread(psutil.wait_procs, children)
        raise

    if returncode != 0:
        raise subprocess.CalledProcessError(returncode, command)
