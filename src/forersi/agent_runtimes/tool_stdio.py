# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Stdlib-only MCP stdio-to-HTTP relay bridging native CLI subprocesses to `ToolMcpHost`."""

import json
import sys
from contextlib import suppress
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from time import monotonic, sleep
from urllib.parse import urlsplit

__all__ = ["LoopbackHttpKeepAlive", "relay_mcp_messages"]


class LoopbackHttpKeepAlive:
    """Reusable HTTP/1.1 keep-alive connection to the active loopback `ToolMcpHost` port."""

    def __init__(self) -> None:
        """Initialize an unbound loopback HTTP keep-alive connection slot."""
        self.port: int | None = None
        self.connection: HTTPConnection | None = None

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
                raise HTTPException(f"Workflow tools returned HTTP {response.status}.")
            return body
        raise HTTPException("Workflow tools connection failed.")

    def ensure_connection(self, port: int) -> tuple[HTTPConnection, bool]:
        """Return `(connection, reused)` targeting `127.0.0.1:port`."""
        if self.connection is not None and self.port != port:
            self.close()
        if self.connection is not None:
            return self.connection, True
        self.connection = HTTPConnection("127.0.0.1", port)
        self.port = port
        return self.connection, False

    def close(self) -> None:
        """Close the active socket if open."""
        if self.connection is not None:
            with suppress(OSError):
                self.connection.close()
            self.connection = None
            self.port = None


def relay_mcp_messages(address_file: Path) -> None:
    """Read newline-delimited JSON-RPC requests from `stdin` and relay replies to `stdout`.

    Executed via `python -I -S tool_stdio.py <member.mcp-url>` by native agent CLIs (Codex,
    Claude Code, Antigravity) configured through `AgentRuntime.tool_stdio_server()`. Re-reads
    `address_file` on every message so resumed panes pick up rotated loopback ports while reusing
    a persistent HTTP/1.1 keep-alive TCP socket across tool calls within a session.

    Relay flow per stdin line:
        parse JSON-RPC message
            +-- method == "initialize" --> retry transient FileNotFoundError/ConnectionError (<=8s)
                                       --> latch result.protocolVersion for subsequent requests
            +-- other method           --> POST over keep-alive LoopbackHttpKeepAlive
            +-- unavailable/error      --> synthesize JSON-RPC -32603 error for request `id`
            --> if message has "id", write single-line JSON reply to stdout
    """
    protocol_version: str | None = None
    transport = LoopbackHttpKeepAlive()
    try:
        for line in sys.stdin.buffer:
            if not line.strip():
                continue
            message = json.loads(line)
            is_initialize = message.get("method") == "initialize"
            retry_deadline = monotonic() + 8 if is_initialize else None
            reply: dict[str, object] | None = None
            while retry_deadline is None or monotonic() < retry_deadline:
                try:
                    raw = transport.post(address_file, line, protocol_version)
                    reply = json.loads(raw) if raw else None
                    if is_initialize and reply and "result" in reply:
                        protocol_version = reply["result"]["protocolVersion"]
                    break
                except (OSError, HTTPException, ValueError) as error:
                    retryable = isinstance(
                        error, (FileNotFoundError, ConnectionError, HTTPException)
                    )
                    if is_initialize and retryable:
                        sleep(0.1)
                        continue
                    reply = {
                        "jsonrpc": "2.0",
                        "id": message.get("id"),
                        "error": {
                            "code": -32603,
                            "message": "The ForeRSI workflow tool service is unavailable.",
                        },
                    }
                    break
            if reply is None:
                reply = {
                    "jsonrpc": "2.0",
                    "id": message.get("id"),
                    "error": {
                        "code": -32603,
                        "message": "The ForeRSI workflow tool service is unavailable.",
                    },
                }
            if "id" in message:
                sys.stdout.buffer.write(json.dumps(reply).encode("utf-8") + b"\n")
                sys.stdout.buffer.flush()
    finally:
        transport.close()


if __name__ == "__main__":
    relay_mcp_messages(Path(sys.argv[1]))
