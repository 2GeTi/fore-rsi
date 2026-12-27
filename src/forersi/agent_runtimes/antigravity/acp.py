# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Antigravity authentication probe and transcript label formatting helpers."""

import asyncio
import json
import re
from collections.abc import Mapping
from contextlib import suppress
from importlib.metadata import version
from pathlib import Path
from typing import cast

from forersi.utils.process import BACKGROUND_PROCESS_FLAGS

__all__ = [
    "check_auth_method",
    "decode_transcript_arg",
    "extract_user_request",
    "format_tool_label",
]

USER_REQUEST_OPEN = "<USER_REQUEST>"
USER_REQUEST_CLOSE = "</USER_REQUEST>"
MCP_TOOL_PREFIX_PATTERN = re.compile(r"^(?:mcp__.+?__|mcp_(?:frsi_[0-9a-f]+|[^_]+)_)")


class AuthProbeClient:
    """No-op ACP `Client` receiver used strictly during `check_auth_method` handshakes."""

    async def session_update(self, *_args: object, **_kwargs: object) -> None:
        """Ignore telemetry notifications during auth probes."""


async def check_auth_method(
    executable: Path,
    environment: Mapping[str, str],
    *,
    method_id: str,
) -> bool:
    """Probe whether `agy acp` accepts `authenticate(method_id=...)` within 20 seconds.

    Called by `AntigravityAgentRuntime.ensure_authenticated()` and `can_open_standby()` for
    `AGY_ADC_AUTH=true` (`agent-platform`) and `GEMINI_API_KEY` (`gemini-api-key`) modes.

    Auth probe flow:
        strip `ANTIGRAVITY_*` env --> spawn windowless `agy acp --stdio --process-per-session`
            --> `connection.initialize` --> `connection.authenticate(method_id)` --> True | False
    """
    from acp import (
        PROTOCOL_VERSION,
        Client,
        RequestError,
        connect_to_agent,
        default_environment,
        schema,
    )

    clean_env = dict(default_environment())
    clean_env.update(
        {key: value for key, value in environment.items() if not key.startswith("ANTIGRAVITY_")}
    )
    clean_env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    try:
        process = await asyncio.create_subprocess_exec(
            str(executable),
            "acp",
            "--stdio",
            "--process-per-session",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            env=clean_env,
            cwd=str(Path.cwd()),
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
    except OSError:
        return False

    if process.stdin is None or process.stdout is None:
        with suppress(OSError, ProcessLookupError):
            process.kill()
        await process.wait()
        return False

    connection = connect_to_agent(
        cast(Client, AuthProbeClient()),
        process.stdin,
        process.stdout,
    )
    try:
        async with asyncio.timeout(20):
            await connection.initialize(
                protocol_version=PROTOCOL_VERSION,
                client_info=schema.Implementation(name="forersi", version=version("forersi")),
            )
            await connection.authenticate(method_id=method_id)
            return True
    except (OSError, EOFError, RequestError, TimeoutError, RuntimeError):
        return False
    finally:
        with suppress(OSError, EOFError, RequestError, TimeoutError, RuntimeError):
            await connection.close()
        with suppress(OSError, TimeoutError, RuntimeError):
            process.stdin.close()
            await asyncio.wait_for(process.stdin.wait_closed(), timeout=2.0)
        if process.returncode is None:
            with suppress(OSError, ProcessLookupError):
                process.terminate()
            try:
                await asyncio.wait_for(process.wait(), timeout=2.0)
            except TimeoutError:
                with suppress(OSError, ProcessLookupError):
                    process.kill()
                await process.wait()


def extract_user_request(content: str) -> str:
    """Extract the inner prompt from `<USER_REQUEST>...</USER_REQUEST>`, or strip `content`."""
    start = content.find(USER_REQUEST_OPEN)
    if start != -1:
        inner_start = start + len(USER_REQUEST_OPEN)
        end = content.find(USER_REQUEST_CLOSE, inner_start)
        if end != -1:
            return content[inner_start:end].strip()
    return content.strip()


def format_tool_label(raw_name: str, *, mcp_server_name: str | None = None) -> str:
    """Strip MCP server namespace prefixes (`mcp_<server>_`, `<server>:`) from `raw_name`."""
    cleaned = raw_name.strip()
    if mcp_server_name:
        for prefix in (
            f"mcp_{mcp_server_name}_",
            f"mcp__{mcp_server_name}__",
            f"{mcp_server_name}:",
            f"{mcp_server_name}/",
        ):
            if cleaned.startswith(prefix):
                return cleaned.removeprefix(prefix)
    return MCP_TOOL_PREFIX_PATTERN.sub("", cleaned)


def decode_transcript_arg(value: str) -> str:
    """Unwrap a JSON-encoded (or truncated JSON-quoted) string argument from `tool_calls[].args`."""
    stripped = value.strip()
    closed = stripped.startswith('"') and has_unescaped_closing_quote(stripped)
    if closed:
        try:
            decoded = json.loads(stripped)
            if isinstance(decoded, str):
                return decoded.strip()
        except json.JSONDecodeError:
            pass
    if stripped.startswith('"'):
        inner = stripped[1:-1] if closed else stripped[1:]
        inner = (
            inner.replace("\\r\\n", "\n")
            .replace("\\n", "\n")
            .replace("\\t", " ")
            .replace('\\"', '"')
            .replace("\\\\", "\\")
        )
        return inner.strip()
    return stripped


def has_unescaped_closing_quote(text: str) -> bool:
    """Return True when `text` has length `>= 2` and ends with an unescaped `"`."""
    if len(text) < 2 or text[-1] != '"':
        return False
    backslashes = 0
    idx = len(text) - 2
    while idx >= 1 and text[idx] == "\\":
        backslashes += 1
        idx -= 1
    return backslashes % 2 == 0
