# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Stdlib Antigravity lifecycle hook forwarding `PreInvocation`, `PreToolUse`, and `Stop` events."""

import json
import os
import sys
import time
from contextlib import suppress
from pathlib import Path
from tempfile import NamedTemporaryFile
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
                _atomic_write_private_text(Path(ephemeral_id_path), raw_cid.strip() + "\n")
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


def _atomic_write_private_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 `text` (`0o600`) via a sibling temp file using stdlib only."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False
        ) as handle:
            tmp_path = Path(handle.name)
            if os.name != "nt":
                with suppress(OSError):
                    os.chmod(tmp_path, 0o600)
            handle.write(text)
        for delay in (0.01, 0.02, 0.04, 0.08, 0.15, 0.25, None):
            try:
                tmp_path.replace(path)
                tmp_path = None
                return
            except OSError as error:
                if (
                    os.name != "nt"
                    or getattr(error, "winerror", None) not in {5, 32}
                    or delay is None
                ):
                    raise
                time.sleep(delay)
    finally:
        if tmp_path is not None:
            with suppress(OSError):
                tmp_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
