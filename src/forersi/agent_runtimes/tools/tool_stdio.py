# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Stdlib-only MCP stdio-to-HTTP relay bridging native CLI subprocesses to `ToolMcpHost`."""

import json
import sys
from contextlib import suppress
from http.client import BadStatusLine, HTTPConnection, HTTPException
from pathlib import Path
from time import monotonic, sleep
from urllib.parse import urlsplit

__all__ = ["LOOPBACK_MCP_TIMEOUT_SECONDS", "LoopbackHttpKeepAlive", "relay_mcp_messages"]

# Match `forersi.agent_runtimes.base_runtime.LOOPBACK_MCP_TIMEOUT_SECONDS` (stdlib-only script).
LOOPBACK_MCP_TIMEOUT_SECONDS = 86_400.0
_INITIALIZE_RETRY_SECONDS = 8.0
_ROTATION_RETRY_SECONDS = 3.0
_RETRYABLE_HTTP_STATUSES = frozenset({404, 502, 503, 504})


class _HttpStatusError(HTTPException):
    """Non-2xx HTTP response from `ToolMcpHost`, preserving status code and truncated body."""

    def __init__(self, status: int, body: bytes) -> None:
        self.status = status
        detail = body.decode("utf-8", errors="replace").strip()
        if len(detail) > 300:
            detail = f"{detail[:300]}..."
        message = (
            f"Workflow tools returned HTTP {status}: {detail}"
            if detail
            else f"Workflow tools returned HTTP {status}."
        )
        super().__init__(message)


class LoopbackHttpKeepAlive:
    """Reusable HTTP/1.1 keep-alive connection to the active loopback `ToolMcpHost` port."""

    def __init__(self, *, timeout: float = LOOPBACK_MCP_TIMEOUT_SECONDS) -> None:
        """Initialize an unbound loopback HTTP keep-alive connection slot."""
        self.port: int | None = None
        self.connection: HTTPConnection | None = None
        self.timeout = timeout

    def post(self, address_file: Path, message: bytes, version: str | None) -> bytes:
        """POST `message` over a pooled keep-alive socket, reconnecting once if idle-closed."""
        address = urlsplit(address_file.read_text(encoding="utf-8").strip())
        if address.scheme != "http" or address.hostname != "127.0.0.1" or address.port is None:
            raise ValueError("ForeRSI tools require a local workflow address.")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "Connection": "keep-alive",
        }
        if version:
            headers["MCP-Protocol-Version"] = version

        for _ in range(2):
            conn, reused = self.ensure_connection(address.port)
            try:
                conn.request("POST", address.path, message, headers)
                response = conn.getresponse()
                body = response.read()
            except (OSError, HTTPException):
                self.close()
                if reused:
                    continue
                raise
            if response.will_close:
                self.close()
            if response.status not in (200, 202, 204):
                self.close()
                raise _HttpStatusError(response.status, body)
            return body
        raise HTTPException("Workflow tools connection failed.")

    def ensure_connection(self, port: int) -> tuple[HTTPConnection, bool]:
        """Return `(connection, reused)` targeting `127.0.0.1:port`."""
        if self.connection is not None and self.port != port:
            self.close()
        if self.connection is not None:
            return self.connection, True
        self.connection = HTTPConnection("127.0.0.1", port, timeout=self.timeout)
        self.port = port
        return self.connection, False

    def close(self) -> None:
        """Close the active socket if open."""
        if self.connection is not None:
            with suppress(OSError):
                self.connection.close()
            self.connection = None
            self.port = None


def _write_json_line(payload: dict[str, object]) -> bool:
    """Write a single-line JSON-RPC reply to `stdout`, returning `False` on closed pipe."""
    try:
        sys.stdout.buffer.write(json.dumps(payload).encode("utf-8") + b"\n")
        sys.stdout.buffer.flush()
    except BrokenPipeError:
        return False
    return True


def _is_retryable_relay_error(error: Exception) -> bool:
    """Return whether `error` is a transient `.mcp-url` rotation or startup connectivity error."""
    if isinstance(error, _HttpStatusError):
        return error.status in _RETRYABLE_HTTP_STATUSES
    return isinstance(error, (FileNotFoundError, ConnectionError, BadStatusLine))


def relay_mcp_messages(address_file: Path) -> None:
    """Read newline-delimited JSON-RPC requests from `stdin` and relay replies to `stdout`.

    Executed via `python -I -S tool_stdio.py <member.mcp-url>` by native agent CLIs (Codex,
    Claude Code, Antigravity) configured through `AgentRuntime.tool_stdio_server()`. Re-reads
    `address_file` on every message so resumed panes pick up rotated loopback ports while reusing
    a persistent HTTP/1.1 keep-alive TCP socket across tool calls within a session.

    Relay flow per stdin line:
        parse JSON-RPC message (guard malformed/non-object JSON)
            +-- POST over keep-alive LoopbackHttpKeepAlive with finite socket timeout
            +-- transient `.mcp-url` rotation / connect refused --> brief retry (8s init / 3s call)
            +-- initialize success --> latch string `result.protocolVersion` when present
            +-- unavailable/error  --> synthesize JSON-RPC -32603 error with HTTP status/detail
            --> if message has "id", write single-line JSON reply to stdout (exit on BrokenPipeError)
    """
    protocol_version: str | None = None
    transport = LoopbackHttpKeepAlive()
    try:
        for line in sys.stdin.buffer:
            if not line.strip():
                continue
            try:
                parsed = json.loads(line)
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                if not _write_json_line(
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {
                            "code": -32700,
                            "message": f"Invalid JSON-RPC request: {error}",
                        },
                    }
                ):
                    break
                continue
            if not isinstance(parsed, dict):
                if not _write_json_line(
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {
                            "code": -32600,
                            "message": "Invalid JSON-RPC request: expected a JSON object.",
                        },
                    }
                ):
                    break
                continue
            message = parsed
            is_initialize = message.get("method") == "initialize"
            retry_deadline = monotonic() + (
                _INITIALIZE_RETRY_SECONDS if is_initialize else _ROTATION_RETRY_SECONDS
            )
            reply: dict[str, object] | None = None
            last_error: Exception | None = None
            while True:
                try:
                    raw = transport.post(address_file, line, protocol_version)
                    if raw:
                        decoded = json.loads(raw)
                        if not isinstance(decoded, dict):
                            raise ValueError(
                                "Workflow tools returned a non-object JSON-RPC response."
                            )
                        reply = decoded
                    else:
                        reply = None
                    if is_initialize and isinstance(reply, dict):
                        result_obj = reply.get("result")
                        if isinstance(result_obj, dict):
                            raw_version = result_obj.get("protocolVersion")
                            if isinstance(raw_version, str) and raw_version:
                                protocol_version = raw_version
                    last_error = None
                    break
                except (OSError, HTTPException, ValueError) as error:
                    last_error = error
                    if _is_retryable_relay_error(error) and monotonic() < retry_deadline:
                        sleep(0.1)
                        continue
                    break
            if reply is None and ("id" in message or last_error is not None):
                detail = str(last_error).strip() if last_error is not None else ""
                err_msg = (
                    f"The ForeRSI workflow tool service is unavailable ({detail})."
                    if detail
                    else "The ForeRSI workflow tool service is unavailable."
                )
                reply = {
                    "jsonrpc": "2.0",
                    "id": message.get("id"),
                    "error": {
                        "code": -32603,
                        "message": err_msg,
                    },
                }
            if "id" in message and reply is not None and not _write_json_line(reply):
                break
    finally:
        transport.close()


if __name__ == "__main__":
    relay_mcp_messages(Path(sys.argv[1]))
