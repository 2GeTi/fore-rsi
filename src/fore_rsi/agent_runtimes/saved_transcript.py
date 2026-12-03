# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Read-only terminal panes and transcript formatting for paused or archived workflow members."""

from __future__ import annotations

import asyncio
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
from collections.abc import Collection
from collections.abc import Set as AbstractSet
from pathlib import Path

from fore_rsi.agent_runtimes import (
    HARNESS_STORAGE_DIRS,
    find_saved_member_harnesses,
    get_agent_runtime_class,
)
from fore_rsi.config import Config, WorkflowConfig
from fore_rsi.sessions.manager import get_workflow_session_directory
from fore_rsi.utils.terminal import (
    call_terminal_rpc,
    ensure_terminal_pane,
    run_terminal,
)

__all__ = [
    "format_dormant_member_transcript",
    "mount_saved_member_panes",
    "preview_pane_key",
    "remove_preview_pane",
    "render_saved_member_transcript",
    "run_saved_transcript_pane",
    "workgroup_order",
]

PREVIEW_KEY_PREFIX = "preview"


async def mount_saved_member_panes(
    terminal_session_name: str,
    session_directory: Path,
    workspace_id: str,
    *,
    archive: Path | None = None,
    paused_members: AbstractSet[tuple[str, str]] | None = None,
    skip_members: Collection[tuple[str, str]] = (),
) -> None:
    """Mount read-only transcript panes for saved workflow members in `session_directory`.

    Called by `DefaultWorkflow.run_workflow` in `standby` mode (skipping the live standby
    Coordinator) and by `sessions.host.resume_existing_workflow` when opening an offline archived
    viewer. Each preview pane displays the member's saved transcript on the primary terminal
    buffer without starting an LLM CLI process, and is automatically replaced in place by
    `AgentRuntime.get_pane()` if the member resumes later.

    Preview mount flow:
        scan `<session>/harnesses/*` for saved `(workgroup, agent)` pairs
            --> sort by `(int(workgroup_order), workgroup, agent)`
            --> skip `skip_members` (e.g. live standby Coordinator)
            --> `ensure_terminal_pane(key="preview-<group>-<agent>", tokens={group, order, member, state})`
    """
    skipped = set(skip_members)
    members = discover_saved_members(session_directory) - skipped
    if not members:
        return
    ordered = sorted(
        members,
        key=lambda pair: (int(workgroup_order(pair[0])), pair[0], agent_sort_key(pair[1])),
    )
    cwd = archive.parent if archive is not None else Path(tempfile.gettempdir())

    async def mount_member(workgroup_name: str, agent_name: str) -> None:
        tokens = {
            "fore_rsi_group": workgroup_name,
            "fore_rsi_group_order": workgroup_order(workgroup_name),
            "fore_rsi_member": agent_name,
        }
        if paused_members is not None and (workgroup_name, agent_name) in paused_members:
            tokens["fore_rsi_state"] = "paused"
        rendered = format_dormant_member_transcript(
            session_directory, workgroup_name, agent_name
        )
        pkey = preview_pane_key(workgroup_name, agent_name)
        pane = await ensure_terminal_pane(
            terminal_session_name,
            key=pkey,
            working_directory=cwd,
            workspace_id=workspace_id,
            label=f"{workgroup_name}/{agent_name}",
            tokens=tokens,
            dormant=True,
            dormant_text=rendered,
        )
        PREVIEW_TERMINAL_IDS.setdefault(terminal_session_name, {})[pkey] = pane["terminal_id"]

    await asyncio.gather(*(mount_member(wg, ag) for wg, ag in ordered))


PREVIEW_TERMINAL_IDS: dict[str, dict[str, str]] = {}
PREVIEW_SCANNED_SESSIONS: set[str] = set()


async def remove_preview_pane(
    terminal_session_name: str,
    workgroup_name: str,
    agent_name: str,
) -> None:
    """Remove any read-only standby preview pane for `(workgroup_name, agent_name)` in O(1)."""
    target_key = preview_pane_key(workgroup_name, agent_name)
    known = PREVIEW_TERMINAL_IDS.get(terminal_session_name)
    if known is None and terminal_session_name not in PREVIEW_SCANNED_SESSIONS:
        PREVIEW_SCANNED_SESSIONS.add(terminal_session_name)
        known = PREVIEW_TERMINAL_IDS.setdefault(terminal_session_name, {})
        try:
            rpc_res = await call_terminal_rpc(terminal_session_name, "pane.list", {})
            if rpc_res is not None:
                panes = rpc_res.get("panes", ())
            else:
                listing = await run_terminal(
                    ["pane", "list"], terminal_session_name, capture_output=True
                )
                panes = json.loads(listing.stdout)["result"]["panes"]
            for pane in panes:
                mkey = pane.get("managed_key")
                tid = pane.get("terminal_id")
                if isinstance(mkey, str) and mkey.startswith(f"{PREVIEW_KEY_PREFIX}-") and tid:
                    known[mkey] = str(tid)
        except (OSError, subprocess.CalledProcessError, KeyError, ValueError):
            return
    if not known:
        return
    terminal_id = known.pop(target_key, None)
    if terminal_id is None:
        return
    try:
        rpc_removed = await call_terminal_rpc(
            terminal_session_name,
            "pane.remove",
            {"key": target_key, "terminal_id": terminal_id},
        )
        if rpc_removed is None:
            await run_terminal(
                ["pane", "remove", "--key", target_key, "--terminal-id", terminal_id],
                terminal_session_name,
                capture_output=True,
            )
    except (OSError, subprocess.CalledProcessError):
        pass


def format_dormant_member_transcript(
    session_directory: Path,
    workgroup_name: str,
    agent_name: str,
) -> str:
    """Build the ANSI-styled header and saved transcript body rendered in a dormant pane."""
    header = f"\x1b[1;36m{workgroup_name}/{agent_name}\x1b[0m"
    body = render_saved_member_transcript(session_directory, workgroup_name, agent_name).strip()
    if body:
        return f"{header}\n\n{body}\n"
    return f"{header}\n\n\x1b[2m(No saved transcript)\x1b[0m\n"


def run_saved_transcript_pane(
    session_name: str,
    workgroup_name: str,
    agent_name: str,
) -> None:
    """Render `(workgroup_name, agent_name)`'s saved transcript to stdout and wait until closed."""
    os.chdir(tempfile.gettempdir())
    session_directory = get_workflow_session_directory(session_name)
    sys.stdout.write(
        format_dormant_member_transcript(session_directory, workgroup_name, agent_name)
    )
    sys.stdout.flush()
    asyncio.run(wait_until_terminated())


def render_saved_member_transcript(
    session_directory: Path,
    workgroup_name: str,
    agent_name: str,
) -> str:
    """Format the most recent saved conversation transcript for `(workgroup_name, agent_name)`."""
    harnesses = list(find_saved_member_harnesses(session_directory, workgroup_name, agent_name))
    harnesses_root = (
        session_directory / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.HARNESSES_DIR_NAME
    )
    if harnesses_root.is_dir():
        for harness_key, storage_dir in HARNESS_STORAGE_DIRS.items():
            if harness_key not in harnesses and (harnesses_root / storage_dir).is_dir():
                harnesses.append(harness_key)

    for harness in harnesses:
        runtime_cls = get_agent_runtime_class(harness)
        if runtime_cls.harness_name == "agy":
            from fore_rsi.agent_runtimes.antigravity.runtime import (
                format_native_transcript,
            )

            id_path = runtime_cls.member_file_path(
                session_directory, workgroup_name, agent_name, ".id"
            )
            candidate_ids: list[str] = []
            if id_path.is_file():
                cid = id_path.read_text(encoding="utf-8").strip()
                if cid:
                    candidate_ids.append(cid)
            history_path = runtime_cls.member_file_path(
                session_directory, workgroup_name, agent_name, ".history-ids"
            )
            if history_path.is_file():
                for line in reversed(history_path.read_text(encoding="utf-8").splitlines()):
                    if line.strip():
                        candidate_ids.append(line.strip())
            for conversation_id in candidate_ids:
                if text := format_native_transcript(conversation_id):
                    return text
        elif runtime_cls.harness_name == "pi":
            member_dir = runtime_cls.member_file_path(session_directory, workgroup_name, agent_name)
            record = member_dir / "session.jsonl"
            fork_meta = member_dir / "fork.json"
            if not record.is_file() and fork_meta.is_file():
                try:
                    rel = json.loads(fork_meta.read_text(encoding="utf-8")).get("record_file")
                    if isinstance(rel, str) and rel:
                        record = member_dir / rel
                except (OSError, ValueError):
                    pass
            if record.is_file() and (text := format_jsonl_messages(record)):
                return text
            if member_dir.is_dir():
                archives = sorted(
                    member_dir.glob("archive-*.jsonl"),
                    key=lambda p: p.stat().st_mtime if p.is_file() else 0.0,
                    reverse=True,
                )
                for archive_file in archives:
                    if text := format_jsonl_messages(archive_file):
                        return text
        elif runtime_cls.harness_name == "claude":
            session_file = runtime_cls.member_file_path(
                session_directory, workgroup_name, agent_name, ".session"
            )
            conv_ids: list[str] = []
            if session_file.is_file():
                try:
                    conv_id = json.loads(session_file.read_text(encoding="utf-8")).get("id")
                    if isinstance(conv_id, str) and conv_id:
                        conv_ids.append(conv_id)
                except (OSError, ValueError):
                    pass
            history_file = runtime_cls.member_file_path(
                session_directory, workgroup_name, agent_name, ".history-sessions"
            )
            if history_file.is_file():
                for raw_line in reversed(history_file.read_text(encoding="utf-8").splitlines()):
                    try:
                        hist_id = json.loads(raw_line).get("id")
                        if isinstance(hist_id, str) and hist_id:
                            conv_ids.append(hist_id)
                    except (OSError, ValueError):
                        continue
            for conv_id in conv_ids:
                for candidate in session_file.parent.rglob(f"{conv_id}.jsonl"):
                    if text := format_jsonl_messages(candidate):
                        return text
        elif runtime_cls.harness_name == "codex":
            from fore_rsi.agent_runtimes.codex.threads import member_record_files

            id_path = runtime_cls.member_file_path(
                session_directory, workgroup_name, agent_name, ".id"
            )
            for rollout in reversed(member_record_files(session_directory, id_path)):
                if text := format_jsonl_messages(rollout):
                    return text

    checkpoint_path = (
        session_directory
        / WorkflowConfig.RUNTIME_DIR_NAME
        / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
        / "checkpoint.json"
    )
    if checkpoint_path.is_file():
        try:
            retired = json.loads(checkpoint_path.read_text(encoding="utf-8")).get(
                "retired_records", {}
            )
            for raw in retired.get(f"{workgroup_name}/{agent_name}", ()):
                candidate = Path(raw)
                if candidate.is_file() and (text := format_jsonl_messages(candidate)):
                    return text
        except (OSError, ValueError):
            pass
    return ""


def workgroup_order(workgroup_name: str) -> str:
    """Return a zero-free numeric sort token ordering `global`, `watchdog`, `checkers`, `experiments`, and `workgroup-N`."""
    if workgroup_name == WorkflowConfig.GLOBAL_WORKGROUP_NAME:
        return "0"
    if workgroup_name == "watchdog":
        return "1"
    if workgroup_name == "checkers":
        return "2"
    if workgroup_name == "experiments":
        return "3"
    if match := re.fullmatch(r"workgroup-(\d+)", workgroup_name):
        return str(3 + int(match[1]))
    return "999999"


def preview_pane_key(workgroup_name: str, agent_name: str) -> str:
    """Return the managed pane key used for a member's read-only standby/archived preview pane."""
    return f"{PREVIEW_KEY_PREFIX}-{workgroup_name}-{agent_name}"


def discover_saved_members(session_directory: Path) -> set[tuple[str, str]]:
    """Return all `(workgroup_name, agent_name)` pairs that own saved harness conversations."""
    harnesses_root = (
        session_directory / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.HARNESSES_DIR_NAME
    )
    if not harnesses_root.is_dir():
        return set()
    pattern = re.compile(r"^member-([0-9a-f]+)-([0-9a-f]+)(?:\..+)?$")
    candidates: set[tuple[str, str]] = set()
    for subdir in harnesses_root.iterdir():
        if not subdir.is_dir():
            continue
        for entry in subdir.iterdir():
            match = pattern.match(entry.name)
            if match is None:
                continue
            try:
                group = bytes.fromhex(match[1]).decode("utf-8")
                agent = bytes.fromhex(match[2]).decode("utf-8")
            except ValueError:
                continue
            candidates.add((group, agent))
    return {
        pair
        for pair in candidates
        if find_saved_member_harnesses(session_directory, pair[0], pair[1])
    }


def agent_sort_key(agent_name: str) -> tuple[int, str, int]:
    """Order `explorer` before `checker` within a workgroup and sort numbered suffixes numerically."""
    role_rank = {"coordinator": 0, "watchdog": 1, "explorer": 2, "checker": 3, "experimenter": 4}
    if match := re.fullmatch(r"([a-z0-9_]+)-(\d+)", agent_name):
        prefix, number = match[1], int(match[2])
        return (role_rank.get(prefix, 9), prefix, number)
    return (role_rank.get(agent_name, 9), agent_name, 0)


def format_jsonl_messages(path: Path) -> str:
    """Extract readable user and assistant turns from a Pi, Claude Code, or Codex `.jsonl` file."""
    chunks: list[str] = []
    try:
        with path.open(encoding="utf-8", errors="replace") as handle:
            for raw in handle:
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    entry = json.loads(raw)
                except ValueError:
                    continue
                if not isinstance(entry, dict):
                    continue
                msg = entry.get("message") if isinstance(entry.get("message"), dict) else entry
                role = msg.get("role") or entry.get("type")
                content = msg.get("content")
                text = extract_content_text(content)
                if not text:
                    continue
                if role == "user":
                    quoted = "\n".join(f"\x1b[1;36m> {line}\x1b[0m" for line in text.splitlines())
                    chunks.append(quoted)
                elif role in ("assistant", "agent"):
                    chunks.append(text)
    except OSError:
        return ""
    return "\n\n".join(chunks)


def extract_content_text(content: object) -> str:
    """Flatten string or structured content-block arrays into plain trimmed text."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str) and item.strip():
                parts.append(item.strip())
            elif isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str) and text.strip():
                    parts.append(text.strip())
        return "\n".join(parts)
    return ""


async def wait_until_terminated() -> None:
    """Block quietly until the terminal server sends `SIGINT` or `SIGTERM`."""
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop.set)
        except (NotImplementedError, RuntimeError):
            pass
    await stop.wait()


if __name__ == "__main__":
    _, session_arg, group_arg, member_arg = sys.argv
    run_saved_transcript_pane(
        session_arg or Config.DEFAULT_SESSION_NAME,
        group_arg,
        member_arg,
    )
