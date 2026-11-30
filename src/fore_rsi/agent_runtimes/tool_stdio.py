# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Stdlib-only MCP stdio-to-HTTP relay bridging native CLI subprocesses to `ToolMcpHost`."""

import json
import sys
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from time import monotonic, sleep
from urllib.parse import urlsplit


def relay_mcp_messages(address_file: Path) -> None:
    """Read newline-delimited JSON-RPC requests from `stdin` and relay replies to `stdout`.

    Executed via `python -I -S tool_stdio.py <member.mcp-url>` by native agent CLIs (Codex,
    Claude Code, Antigravity) configured through `AgentRuntime.tool_stdio_server()`. Re-reads
    `address_file` on every message so resumed panes pick up rotated loopback ports without
    editing saved CLI arguments.

    Relay flow per stdin line:
        parse JSON-RPC message
            +-- method == "initialize" --> retry transient FileNotFoundError/ConnectionError (<=8s)
                                       --> latch result.protocolVersion for subsequent requests
            +-- other method           --> single POST via forward_mcp_message()
            +-- unavailable/error      --> synthesize JSON-RPC -32603 error for request `id`
            --> if message has "id", write single-line JSON reply to stdout
    """
    protocol_version: str | None = None
    for line in sys.stdin.buffer:
        if not line.strip():
            continue
        message = json.loads(line)
        is_initialize = message.get("method") == "initialize"
        # A resumed pane can start its MCP client slightly before `ToolMcpHost.publish()` finishes
        # writing `.mcp-url`; retry only the initial handshake, never side-effecting tool calls.
        retry_deadline = monotonic() + 8 if is_initialize else None
        reply: dict[str, object] | None = None
        while retry_deadline is None or monotonic() < retry_deadline:
            try:
                raw = forward_mcp_message(address_file, line, protocol_version)
                reply = json.loads(raw) if raw else None
                if is_initialize and reply and "result" in reply:
                    protocol_version = reply["result"]["protocolVersion"]
                break
            except (OSError, HTTPException, ValueError) as error:
                retryable = isinstance(error, (FileNotFoundError, ConnectionError, HTTPException))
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


def forward_mcp_message(address_file: Path, message: bytes, version: str | None) -> bytes:
    """POST one JSON-RPC payload to the `127.0.0.1` capability URL currently in `address_file`.

    Called by `relay_mcp_messages`. Validates that `address_file` points strictly to `127.0.0.1`
    over HTTP before opening a short-lived connection, and closes the socket immediately so the
    capability token is never cached in memory across turns.
    """
    address = urlsplit(address_file.read_text(encoding="utf-8").strip())
    if address.scheme != "http" or address.hostname != "127.0.0.1" or address.port is None:
        raise ValueError("ForeRSI tools require a local workflow address.")
    connection = HTTPConnection("127.0.0.1", address.port)
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }
    if version:
        headers["MCP-Protocol-Version"] = version
    try:
        connection.request("POST", address.path, message, headers)
        response = connection.getresponse()
        if response.status not in (200, 202, 204):
            raise HTTPException(f"Workflow tools returned HTTP {response.status}.")
        return response.read()
    finally:
        connection.close()


if __name__ == "__main__":
    relay_mcp_messages(Path(sys.argv[1]))
