# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Pre-session credential probes and foreground interactive sign-in helpers for agent CLIs."""

import asyncio
import getpass
import json
import os
import sys
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import suppress
from pathlib import Path

from forersi.agent_runtimes.installation import find_installed_cli
from forersi.config import CanonicalHarness, user_state_dir
from forersi.utils.paths import write_private_text
from forersi.utils.process import BACKGROUND_PROCESS_FLAGS

__all__ = [
    "AUTH_PROBE_CACHE_FILENAME",
    "AUTH_PROBE_CACHE_TTL_SECONDS",
    "CANCELLED_SIGN_IN",
    "STANDBY_HARNESS_MODELS",
    "cached_account_auth_probe",
    "has_fast_local_harness_credentials",
    "prompt_login_choice",
    "prompt_secret",
    "read_auth_probe_cache",
    "run_auth_probe",
    "run_interactive_login",
    "stat_mtime_ns",
    "write_auth_probe_cache",
]

CANCELLED_SIGN_IN = "forersi: Sign-in was not completed; session was not started."
AUTH_PROBE_CACHE_FILENAME = "auth_probe_cache.json"
AUTH_PROBE_CACHE_TTL_SECONDS = 1800.0
STANDBY_HARNESS_MODELS: tuple[tuple[CanonicalHarness, str, str], ...] = (
    ("codex", "gpt-5.4", "gpt-5.4"),
    ("claude", "claude-opus-4-6", "claude-sonnet-4-6"),
    ("antigravity", "gemini-4-carbon", "gemini-4-neon"),
    ("pi", "gpt-5.4", "gpt-5.4"),
)


async def cached_account_auth_probe(
    harness: str,
    executable: Path,
    watched_paths: Sequence[Path],
    probe: Callable[[], Awaitable[bool]],
) -> bool:
    """Reuse a recent verified account-auth result when binary and config file mtimes are unchanged.

    Avoids multi-second remote network checks (such as `agy models` ~2.1s or Node CLI cold starts)
    on repeat `standby` / `resume` / `run` opens while immediately re-probing whenever the CLI
    binary or local credential/settings files change on disk or the 30-minute TTL expires.
    """
    resolved_exec = executable.resolve()
    exec_mtime_ns = stat_mtime_ns(resolved_exec)
    if exec_mtime_ns < 0:
        return await probe()
    resolved_watched = tuple(path.expanduser() for path in watched_paths)
    watched_mtimes = {str(path): stat_mtime_ns(path) for path in resolved_watched}
    cache_key = f"{harness}:{resolved_exec}"
    cache_file = user_state_dir() / AUTH_PROBE_CACHE_FILENAME
    entries = read_auth_probe_cache(cache_file)
    now = time.time()
    cached = entries.get(cache_key)
    if (
        isinstance(cached, dict)
        and isinstance(verified_at := cached.get("verified_at"), (int, float))
        and 0.0 <= now - float(verified_at) <= AUTH_PROBE_CACHE_TTL_SECONDS
        and cached.get("executable_mtime_ns") == exec_mtime_ns
        and cached.get("watched_mtimes") == watched_mtimes
    ):
        return True

    ok = await probe()
    if ok:
        entries[cache_key] = {
            "verified_at": time.time(),
            "executable_mtime_ns": exec_mtime_ns,
            "watched_mtimes": watched_mtimes,
        }
        write_auth_probe_cache(cache_file, entries)
    elif cache_key in entries:
        entries.pop(cache_key, None)
        write_auth_probe_cache(cache_file, entries)
    return ok


async def run_auth_probe(
    command: Sequence[str],
    *,
    environment: Mapping[str, str] | None = None,
    timeout_seconds: float = 15.0,
) -> tuple[int, str, str]:
    """Execute a non-interactive CLI status probe and return `(returncode, stdout, stderr)`.

    Called by `AgentRuntime.ensure_authenticated` implementations before opening a workflow
    session. Detaches `stdin` (`DEVNULL`) so an unauthenticated CLI cannot hang waiting for input,
    and terminates and reaps the child process if `timeout_seconds` expires or the task is cancelled.
    """
    merged_environment = None if environment is None else {**os.environ, **environment}
    process = await asyncio.create_subprocess_exec(
        *command,
        env=merged_environment,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        creationflags=BACKGROUND_PROCESS_FLAGS,
    )
    try:
        async with asyncio.timeout(timeout_seconds):
            stdout, stderr = await process.communicate()
    except BaseException:
        if process.returncode is None:
            with suppress(ProcessLookupError):
                process.terminate()
            await process.wait()
        raise
    assert process.returncode is not None
    return (
        process.returncode,
        stdout.decode("utf-8", errors="replace"),
        stderr.decode("utf-8", errors="replace"),
    )


async def run_interactive_login(
    command: Sequence[str],
    *,
    environment: Mapping[str, str] | None = None,
    stdin_text: str | None = None,
) -> int:
    """Run a backend's native login or trust command attached to the operator's terminal.

    Called by `AgentRuntime.ensure_authenticated` implementations when `run_auth_probe` reports
    missing credentials. Inherits the foreground TTY unless `stdin_text` supplies a one-shot secret
    over a pipe (e.g., `codex login --with-api-key`), and terminates the subprocess on cancellation.
    """
    merged_environment = None if environment is None else {**os.environ, **environment}
    process = await asyncio.create_subprocess_exec(
        *command,
        env=merged_environment,
        stdin=asyncio.subprocess.PIPE if stdin_text is not None else None,
    )
    try:
        if stdin_text is not None:
            assert process.stdin is not None
            process.stdin.write(stdin_text.encode("utf-8"))
            await process.stdin.drain()
            process.stdin.close()
        return await process.wait()
    except BaseException:
        if process.returncode is None:
            with suppress(ProcessLookupError):
                process.terminate()
            await process.wait()
        raise
    finally:
        with suppress(OSError):
            (user_state_dir() / AUTH_PROBE_CACHE_FILENAME).unlink(missing_ok=True)


async def prompt_login_choice(heading: str, options: Sequence[str]) -> int:
    """Display a numbered authentication menu on `stderr` and return the zero-based selection.

    Called by `ensure_authenticated` in Codex, Claude Code, and Antigravity runtimes. Pressing
    Enter selects option `1` (`0`); `EOF` or `Ctrl+C` aborts session startup cleanly via
    `SystemExit(CANCELLED_SIGN_IN)`.
    """
    if not options:
        raise ValueError("At least one login option is required.")
    print(heading, file=sys.stderr)
    for index, label in enumerate(options, start=1):
        print(f"  {index}. {label}", file=sys.stderr)

    def read_selection() -> int:
        while True:
            sys.stderr.write(f"Select 1-{len(options)} [1]: ")
            sys.stderr.flush()
            answer = sys.stdin.readline()
            if not answer:
                raise EOFError
            stripped = answer.strip()
            if not stripped:
                return 0
            if stripped.isdigit() and 1 <= (choice := int(stripped)) <= len(options):
                return choice - 1
            print(f"Enter a number from 1 to {len(options)}.", file=sys.stderr)

    try:
        return await asyncio.to_thread(read_selection)
    except (EOFError, KeyboardInterrupt):
        print(file=sys.stderr)
        raise SystemExit(CANCELLED_SIGN_IN) from None


async def prompt_secret(prompt: str) -> str:
    """Read a non-empty API key from the operator's terminal without echoing or writing to disk.

    Called by `ensure_authenticated` in Codex and Antigravity runtimes. Empty input, `EOF`, or
    `Ctrl+C` raises `SystemExit(CANCELLED_SIGN_IN)` before any session state is created.
    """
    try:
        value = (await asyncio.to_thread(getpass.getpass, prompt, sys.stderr)).strip()
    except (EOFError, KeyboardInterrupt):
        print(file=sys.stderr)
        raise SystemExit(CANCELLED_SIGN_IN) from None
    if not value:
        raise SystemExit(CANCELLED_SIGN_IN)
    return value


def stat_mtime_ns(path: Path) -> int:
    """Return `path.stat().st_mtime_ns`, or `-1` when `path` is absent or unreadable."""
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return -1


def read_auth_probe_cache(cache_file: Path) -> dict[str, object]:
    """Read `auth_probe_cache.json`, returning an empty dict when absent or malformed."""
    if not cache_file.is_file():
        return {}
    try:
        parsed = json.loads(cache_file.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def write_auth_probe_cache(cache_file: Path, entries: Mapping[str, object]) -> None:
    """Persist `entries` privately (`0o600`) to `auth_probe_cache.json`."""
    with suppress(OSError):
        write_private_text(cache_file, json.dumps(dict(entries), separators=(",", ":")))


def has_fast_local_harness_credentials(harness_key: str) -> tuple[bool, bool]:
    """Return `(cli_installed, has_local_credentials)` in `<3ms` without spawning subprocesses."""
    home = Path.home()
    state_dir = user_state_dir()
    if harness_key in ("agy", "antigravity"):
        exe = find_installed_cli(
            "agy",
            home / ".local" / "bin" / ("agy.cmd" if os.name == "nt" else "agy"),
        )
        agy_stamp = read_auth_probe_cache(state_dir / "agy_headless_auth.json")
        probe_cache = read_auth_probe_cache(state_dir / AUTH_PROBE_CACHE_FILENAME)
        has_stamp_ok = any(
            isinstance(v, Mapping) and v.get("status") == "ok" for v in agy_stamp.values()
        )
        has_unauth = any(
            isinstance(v, Mapping) and v.get("status") == "unauthenticated"
            for v in agy_stamp.values()
        )
        has_cache_ok = any(str(k).startswith("agy:") for k in probe_cache)
        has_cli_state = (home / ".gemini" / "antigravity-cli" / "antigravity_state.pbtxt").is_file()
        has_env = bool(
            os.environ.get("AGY_ADC_AUTH", "").lower() == "true" or os.environ.get("GEMINI_API_KEY")
        )
        signed_in = has_env or ((has_stamp_ok or has_cache_ok or has_cli_state) and not has_unauth)
        return (exe is not None, exe is not None and signed_in)

    if harness_key == "codex":
        exe = find_installed_cli(
            "codex",
            home / ".local" / "bin" / ("codex.exe" if os.name == "nt" else "codex"),
        )
        codex_home = Path(os.environ.get("CODEX_HOME") or (home / ".codex")).expanduser()
        auth_data = read_auth_probe_cache(codex_home / "auth.json")
        auth_mode = str(auth_data.get("auth_mode") or "").strip().lower()
        tokens = auth_data.get("tokens")
        has_oauth = auth_mode == "chatgpt" or (isinstance(tokens, Mapping) and bool(tokens))
        has_apikey = bool(auth_data.get("OPENAI_API_KEY") or os.environ.get("OPENAI_API_KEY"))
        return (exe is not None, has_oauth or has_apikey)

    if harness_key == "claude":
        exe = find_installed_cli(
            "claude",
            home / ".local" / "bin" / ("claude.exe" if os.name == "nt" else "claude"),
        )
        cfg_dir = os.environ.get("CLAUDE_CONFIG_DIR")
        claude_cfg = (
            Path(cfg_dir).expanduser() / ".claude.json" if cfg_dir else (home / ".claude.json")
        )
        cdata = read_auth_probe_cache(claude_cfg)
        oauth = cdata.get("oauthAccount")
        has_oauth = isinstance(oauth, Mapping) and bool(
            oauth.get("accountUuid") or oauth.get("emailAddress")
        )
        has_apikey = bool(os.environ.get("ANTHROPIC_API_KEY"))
        return (exe is not None, has_oauth or has_apikey)

    from forersi.agent_runtimes.pi.runtime import has_local_pi_credentials

    exe = find_installed_cli(
        "pi",
        home / ".pi" / "agent" / "bin" / ("pi.cmd" if os.name == "nt" else "pi"),
    )
    return (exe is not None, exe is not None and has_local_pi_credentials({}))
