# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Stdlib Antigravity lifecycle hook forwarding `PreInvocation`, `PreToolUse`, and `Stop` events."""

import json
import os
import sys
from contextlib import suppress
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener

__all__ = [
    "ADDRESS_FILE_ENV",
    "EPHEMERAL_DENY_REASON_ENV",
    "EPHEMERAL_ID_FILE_ENV",
    "main",
    "post_turn_event",
]

ADDRESS_FILE_ENV = "FORERSI_MCP_ADDRESS_FILE"
EPHEMERAL_ID_FILE_ENV = "FORERSI_AGY_EPHEMERAL_ID_FILE"
EPHEMERAL_DENY_REASON_ENV = "FORERSI_AGY_EPHEMERAL_DENY_REASON"


def main() -> None:
    """Forward the hook JSON payload on `stdin` to the member's `/turn` route and emit its reply.

    Configured in `<member>.workspace/.agents/hooks.json` for `PreInvocation`, `PreToolUse`, and
    `Stop` (and in ephemeral `agy --print` runs via `FORERSI_AGY_EPHEMERAL_ID_FILE` to capture
    `conversationId` for post-run cleanup while denying disabled tools). Always exits with status
    `0` and writes a JSON object to `stdout` so transient disconnects during shutdown never surface
    hook errors in the native `agy` TUI.
    """
    raw = sys.stdin.buffer.read()
    try:
        payload = json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError:
        payload = {}
    if not isinstance(payload, dict):
        payload = {}

    event_name = str(payload.get("hookEventName") or "")
    ephemeral_id_path = os.environ.get(EPHEMERAL_ID_FILE_ENV, "").strip()
    if ephemeral_id_path:
        raw_cid = payload.get("conversationId")
        if isinstance(raw_cid, str) and raw_cid.strip():
            with suppress(OSError):
                Path(ephemeral_id_path).write_text(raw_cid.strip() + "\n", encoding="utf-8")
        deny_reason = (
            os.environ.get(EPHEMERAL_DENY_REASON_ENV, "").strip()
            or "Tool is disabled in an isolated ephemeral subagent."
        )
        reply = (
            {
                "decision": "deny",
                "reason": deny_reason,
            }
            if event_name == "PreToolUse"
            else {}
        )
        sys.stdout.write(json.dumps(reply) + "\n")
        return

    fallback = {"decision": "allow"} if event_name == "PreToolUse" else {}
    address_path = os.environ.get(ADDRESS_FILE_ENV, "").strip()
    if not address_path:
        sys.stdout.write(json.dumps(fallback) + "\n")
        return

    try:
        response = post_turn_event(Path(address_path), payload)
    except (OSError, ValueError):
        response = fallback
    if not isinstance(response, dict):
        response = fallback
    if event_name == "PreToolUse" and "decision" not in response:
        response = {"decision": "allow", **response}
    sys.stdout.write(json.dumps(response) + "\n")


def post_turn_event(address_file: Path, payload: dict[str, object]) -> dict[str, object]:
    """POST `payload` to the member's loopback `/turn` endpoint bypassing ambient HTTP proxies."""
    address = urlsplit(address_file.read_text(encoding="utf-8").strip())
    if address.scheme != "http" or address.hostname != "127.0.0.1" or address.port is None:
        raise ValueError("ForeRSI turn hook requires a loopback workflow address.")
    capability_root = address.path.rsplit("/", 1)[0]
    url = f"http://127.0.0.1:{address.port}{capability_root}/turn"
    request = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with build_opener(ProxyHandler({})).open(request, timeout=5.0) as reply:
        body = reply.read()
    return json.loads(body) if body.strip() else {}


if __name__ == "__main__":
    main()
