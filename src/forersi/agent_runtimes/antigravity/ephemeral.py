# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Headless `agy --print` ephemeral subagent execution and native conversation cleanup."""

import json
import os
import sqlite3
import sys
from collections.abc import Iterable, Mapping, Sequence
from contextlib import closing, suppress
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID

from mcp.server.mcpserver.exceptions import ToolError

from forersi.agent_runtimes.ephemeral import (
    DEFAULT_EPHEMERAL_TIMEOUT_SECONDS,
    EphemeralSubagentResult,
    iter_jsonl_dicts,
    run_headless_cli,
)
from forersi.agent_runtimes.pricing import float_field, int_field
from forersi.sessions.manager import immediate_sqlite_transaction
from forersi.utils.paths import write_private_text
from forersi.workflow_runtimes.session_location import is_isolated_session_cwd

from .auth_gate import (
    AGY_AUTH_WAIT_TIMEOUT_SECONDS,
    ensure_agy_headless_auth,
    invalidate_agy_headless_auth,
    is_agy_session_auth_error,
)
from .native_status import agy_python_command, stage_agy_script, stage_windows_runner
from .turn_events import EPHEMERAL_DENY_REASON_ENV, EPHEMERAL_ID_FILE_ENV
from .usage import discover_agy_descendant_ids, find_agy_transcript

__all__ = [
    "READ_ONLY_DENIED_TOOLS",
    "delete_agy_conversations",
    "format_agy_stream_user_input",
    "run_agy_ephemeral_subagent",
]


def format_agy_stream_user_input(prompt: str) -> str:
    """Encode a prompt as one Antigravity `stream-json` NDJSON user-turn message."""
    return json.dumps(
        {"event": "user", "message": {"role": "user", "content": prompt}},
        ensure_ascii=False,
    )


READ_ONLY_DENIED_TOOLS: tuple[str, ...] = (
    "run_command",
    "manage_task",
    "write_file",
    "edit_file",
    "multi_edit",
    "create_file",
    "delete_file",
    "move_file",
    "notebook_edit",
    "call_mcp_tool",
    "search_web",
    "list_resources",
    "read_resource",
    "bash",
    "sh",
    "exec",
)


async def run_agy_ephemeral_subagent(
    executable: Path,
    *,
    prompt: str,
    cwd: Path,
    model: str | None,
    model_args: Sequence[str],
    environment: Mapping[str, str],
    timeout_seconds: float | None = DEFAULT_EPHEMERAL_TIMEOUT_SECONDS,
    extra_directories: Sequence[Path] = (),
    skill_directories: Sequence[Path] = (),
    read_only: bool = False,
) -> EphemeralSubagentResult:
    """Execute `agy --print --output-format json` and remove transient host conversation files.

    Called by `AntigravityAgentRuntime.run_ephemeral_subagent` for `delegate_subagent(harness="agy")`
    and `forersi check` (`read_only=True`).

    Execution & cleanup flow:
        stage `.agents/hooks.json` (`SessionStart` records `conversationId`; `PreToolUse` denies
            interactive prompt forms, nested subagent/workflow tools, and when `read_only=True`
            denies all shell/write/edit mutations or all tools when `extra_directories` is empty)
            --> `run_headless_cli` (`agy --input-format stream-json --output-format stream-json`)
            --> merge stdout JSON/NDJSON + transient `transcript.jsonl` (`model` & token counts)
            --> `finally`: `delete_agy_conversations` removes `.db`/`.pb`, `brain/<uuid>`, & SQLite rows
    """
    session_ids: set[str] = set()
    with TemporaryDirectory(prefix="forersi-agy-sub-") as tmp:
        tmp_dir = Path(tmp)
        cid_file = tmp_dir / "conversation.id"
        ephemeral_ws = tmp_dir / "workspace"
        agents_dir = ephemeral_ws / ".agents"
        agents_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        ephemeral_git_dir = ephemeral_ws / ".git"
        (ephemeral_git_dir / "objects").mkdir(mode=0o700, parents=True, exist_ok=True)
        (ephemeral_git_dir / "refs").mkdir(mode=0o700, parents=True, exist_ok=True)
        write_private_text(ephemeral_git_dir / "HEAD", "ref: refs/heads/main\n")

        staged_hook = stage_agy_script("turn_events.py")
        hook_command = agy_python_command("FORERSI_AGY_TURN_HOOK")
        denied_tools = [
            "ask_question",
            "ask_permission",
            "ask_custom_permission",
            "ask_user",
            "ask_user_question",
            "invoke_subagent",
            "define_subagent",
            "manage_subagents",
            "send_message",
            "browser_subagent",
            "swarm",
            "run_workflow",
            "schedule",
        ]
        skill_parent_dirs: list[Path] = []
        has_mounted_skills = False
        if not read_only and skill_directories:
            from forersi.workflow_runtimes.skills import build_antigravity_skills_manifest

            skills_manifest = build_antigravity_skills_manifest(skill_directories)
            if skills_manifest is not None:
                has_mounted_skills = True
                write_private_text(
                    agents_dir / "skills.json",
                    json.dumps(skills_manifest, ensure_ascii=False, indent=2) + "\n",
                )
                for skill_dir in skill_directories:
                    candidate_parent = Path(skill_dir).expanduser().resolve().parent
                    if candidate_parent.is_dir():
                        skill_parent_dirs.append(candidate_parent)

        resolved_extra_dirs = tuple(
            Path(item).expanduser().resolve()
            for item in (*extra_directories, *skill_parent_dirs)
            if Path(item).exists()
        )
        if read_only and not resolved_extra_dirs:
            tool_matcher = ".*"
        elif read_only:
            tool_matcher = "|".join((*denied_tools, *READ_ONLY_DENIED_TOOLS))
        else:
            tool_matcher = "|".join(denied_tools)
        hooks_config = {
            "forersi-ephemeral": {
                "SessionStart": [{"type": "command", "command": hook_command, "timeout": 10}],
                "PreToolUse": [
                    {
                        "matcher": tool_matcher,
                        "hooks": [{"type": "command", "command": hook_command, "timeout": 10}],
                    }
                ],
            }
        }
        write_private_text(agents_dir / "hooks.json", json.dumps(hooks_config) + "\n")

        settings: dict[str, object] = {
            "agentMode": "",
            "artifactReviewPolicy": "always-proceed",
            "allowNonWorkspaceAccess": not read_only,
        }
        if (
            environment.get("GEMINI_API_KEY")
            and environment.get("AGY_ADC_AUTH", "").lower() != "true"
        ):
            settings["modelProvider"] = "gemini"
        settings_path = tmp_dir / "settings.json"
        write_private_text(settings_path, json.dumps(settings, ensure_ascii=False) + "\n")

        env = {
            key: value
            for key, value in environment.items()
            if not key.startswith("FORERSI_AGY_") and key != "FORERSI_MCP_ADDRESS_FILE"
        }
        env["FORERSI_AGY_PYTHON"] = sys.executable
        env["FORERSI_AGY_TURN_HOOK"] = str(staged_hook)
        env[EPHEMERAL_ID_FILE_ENV] = str(cid_file)
        if read_only and not resolved_extra_dirs:
            env[EPHEMERAL_DENY_REASON_ENV] = (
                "Read-only single-turn mode: all sections, schemas, and files are already "
                "provided inline in the prompt; respond directly without calling tools."
            )
        elif read_only:
            env[EPHEMERAL_DENY_REASON_ENV] = (
                "Read-only ephemeral mode: shell commands and file modifications are disabled."
            )
        if os.name == "nt":
            runner_dir = str(stage_windows_runner(staged_hook.parent).parent)
            current_path = env.get("PATH", "")
            env["PATH"] = f"{runner_dir}{os.pathsep}{current_path}" if current_path else runner_dir

        use_ephemeral_ws_cwd = read_only or (has_mounted_skills and is_isolated_session_cwd(cwd))
        add_dir_candidates = (
            (ephemeral_ws.resolve(), cwd.resolve(), *resolved_extra_dirs)
            if (use_ephemeral_ws_cwd and not read_only and cwd.exists())
            else (ephemeral_ws.resolve(), *resolved_extra_dirs)
        )
        add_dir_args: list[str] = []
        for directory in dict.fromkeys(add_dir_candidates):
            add_dir_args.extend(["--add-dir", str(directory)])
        cmd = [
            str(executable),
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--dangerously-skip-permissions",
            *([] if has_mounted_skills else ["--disable-slash-commands"]),
            *(["--sandbox"] if read_only else []),
            *add_dir_args,
            "--settings",
            str(settings_path),
            *model_args,
        ]
        effective_cwd = ephemeral_ws.resolve() if use_ephemeral_ws_cwd else cwd

        effective_auth_wait = (
            min(AGY_AUTH_WAIT_TIMEOUT_SECONDS, max(5.0, float(timeout_seconds)))
            if timeout_seconds is not None
            else AGY_AUTH_WAIT_TIMEOUT_SECONDS
        )
        try:
            await ensure_agy_headless_auth(
                executable,
                env,
                wait_timeout_seconds=effective_auth_wait,
            )
        except RuntimeError as error:
            raise ToolError(f"Ephemeral `agy -p` failed: {error}") from error

        try:
            stdout, stderr, code, timed_out = await run_headless_cli(
                cmd,
                cwd=effective_cwd,
                stdin_text=format_agy_stream_user_input(prompt),
                env=env,
                timeout_seconds=timeout_seconds,
            )
            session_ids.update(read_hook_conversation_id(cid_file))
            parsed, json_cid, error_detail = parse_agy_ephemeral_output(
                stdout,
                stderr=stderr,
                fallback_model=model,
                hook_conversation_ids=tuple(session_ids),
            )
            if json_cid is not None:
                session_ids.add(json_cid)
        finally:
            # Stage: Remove transient `agy` `.db`, `brain/`, and summary rows even on timeout/cancel.
            session_ids.update(read_hook_conversation_id(cid_file))
            delete_agy_conversations(session_ids)

    if timed_out:
        return replace(parsed, timed_out=True)
    if error_detail is not None:
        if is_agy_session_auth_error(error_detail):
            invalidate_agy_headless_auth(executable)
        raise ToolError(f"Ephemeral `agy -p` returned an error: {error_detail}")
    if code != 0 and not parsed.output:
        detail = (stderr or stdout).strip()[-1200:] or f"exit status {code}"
        if is_agy_session_auth_error(detail):
            invalidate_agy_headless_auth(executable)
        raise ToolError(f"Ephemeral `agy -p` failed: {detail}")
    return parsed


def delete_agy_conversations(
    raw_session_ids: Iterable[str],
    *,
    agy_dir: Path | None = None,
) -> None:
    """Delete Antigravity `.db`/`.pb` files, `brain/<uuid>` links/trees, and SQLite summary rows."""
    # Break import cycle with `.record_file` -> `.usage`.
    from .record_file import remove_agy_brain_entry

    session_ids: set[str] = set()
    for raw_id in raw_session_ids:
        with suppress(ValueError):
            session_ids.add(str(UUID(str(raw_id).strip())))
    if not session_ids:
        return
    session_ids.update(discover_agy_descendant_ids(tuple(session_ids), agy_dir=agy_dir))

    native_root = Path.home() / ".gemini"
    for store in ("antigravity-cli", "antigravity"):
        store_root = native_root / store
        conv_root = store_root / "conversations"
        for session_id in session_ids:
            for suffix in (".pb", ".db", ".db-wal", ".db-shm"):
                (conv_root / f"{session_id}{suffix}").unlink(missing_ok=True)
            remove_agy_brain_entry(store_root / "brain" / session_id)
        summaries_db = store_root / "conversation_summaries.db"
        if summaries_db.is_file():
            with (
                suppress(sqlite3.Error, OSError),
                closing(sqlite3.connect(summaries_db, timeout=2.0, isolation_level=None)) as conn,
                immediate_sqlite_transaction(conn),
            ):
                placeholders = ",".join("?" for _ in session_ids)
                params = tuple(session_ids)
                for table in ("conversation_summaries", "conversations_fts"):
                    with (
                        suppress(sqlite3.Error),
                        closing(
                            conn.execute(
                                f"DELETE FROM {table} WHERE conversation_id IN ({placeholders})",
                                params,
                            )
                        ),
                    ):
                        pass
                with (
                    suppress(sqlite3.Error),
                    closing(
                        conn.execute(
                            f"DELETE FROM conversation_parents WHERE conversation_id IN ({placeholders}) "
                            f"OR parent_id IN ({placeholders})",
                            params + params,
                        )
                    ),
                ):
                    pass


def parse_agy_ephemeral_output(
    stdout: str,
    *,
    stderr: str = "",
    fallback_model: str | None = None,
    hook_conversation_ids: Sequence[str] = (),
) -> tuple[EphemeralSubagentResult, str | None, str | None]:
    """Parse `agy --print --output-format json` stdout and any transient `transcript.jsonl`."""
    raw_text = stdout.strip()
    parsed: dict[str, object] | None = None
    stream_init_model: str | None = None
    for loaded_line in iter_jsonl_dicts(raw_text):
        if (
            loaded_line.get("event") == "init"
            and isinstance(init_obj := loaded_line.get("init"), dict)
            and isinstance(raw_model := init_obj.get("model"), str)
            and raw_model.strip()
        ):
            stream_init_model = raw_model.strip()
    for candidate in (raw_text, *(reversed(raw_text.splitlines()))):
        stripped = candidate.strip()
        if not stripped.startswith("{"):
            continue
        try:
            loaded = json.loads(stripped)
        except ValueError:
            continue
        if isinstance(loaded, dict):
            if loaded.get("event") == "result" and isinstance(loaded.get("result"), dict):
                parsed = loaded["result"]
            else:
                parsed = loaded
            break

    json_cid: str | None = None
    if parsed is not None and isinstance(raw_cid := parsed.get("conversation_id"), str):
        with suppress(ValueError):
            json_cid = str(UUID(raw_cid.strip()))

    candidate_cids = tuple(dict.fromkeys(cid for cid in (json_cid, *hook_conversation_ids) if cid))
    tp_model, tp_text, tp_in, tp_cr, tp_cw, tp_out = read_agy_ephemeral_transcripts(candidate_cids)

    if parsed is None:
        fallback_out = tp_text or (raw_text or stderr.strip())
        return (
            EphemeralSubagentResult(
                harness="agy",
                model=tp_model or fallback_model,
                output=fallback_out,
                input_tokens=tp_in,
                cache_read_tokens=tp_cr,
                cache_write_tokens=tp_cw,
                output_tokens=tp_out,
            ),
            json_cid,
            None,
        )

    status_str = str(parsed.get("status") or "").strip().upper()
    error_detail: str | None = None
    if parsed.get("is_error") is True or status_str in {"ERROR", "FAILED"} or parsed.get("error"):
        error_detail = str(
            parsed.get("error") or parsed.get("response") or parsed.get("result") or raw_text
        ).strip()

    detected_model = fallback_model
    if isinstance(parsed.get("model"), str) and str(parsed["model"]).strip():
        detected_model = str(parsed["model"]).strip()
    elif tp_model:
        detected_model = tp_model
    elif stream_init_model:
        detected_model = stream_init_model

    usage = parsed.get("usage") if isinstance(parsed.get("usage"), dict) else {}
    assert isinstance(usage, dict)
    if (tp_in + tp_cr + tp_cw + tp_out) > 0:
        inp, cr, cw, out = tp_in, tp_cr, tp_cw, tp_out
    else:
        # Both `transcript.jsonl` and `agy --print` JSON report non-cached `input_tokens`
        # disjoint from `cache_read_tokens` / `cache_write_tokens`, and `output_tokens`
        # already includes `thinking_tokens`.
        inp = int_field(usage, "input_tokens")
        cr = int_field(usage, "cache_read_tokens")
        cw = int_field(usage, "cache_write_tokens")
        out = int_field(usage, "output_tokens")

    raw_cost = float_field(parsed, "total_cost_usd", float_field(usage, "cost_usd"))
    response_raw = parsed.get("response") if "response" in parsed else parsed.get("result")
    output_text = str(response_raw or "").strip() or tp_text
    return (
        EphemeralSubagentResult(
            harness="agy",
            model=detected_model,
            output=output_text,
            input_tokens=max(0, inp),
            cache_read_tokens=max(0, cr),
            cache_write_tokens=max(0, cw),
            output_tokens=max(0, out),
            provider_cost_usd=raw_cost if raw_cost > 0.0 else None,
        ),
        json_cid,
        error_detail,
    )


def read_agy_ephemeral_transcripts(
    conversation_ids: Sequence[str],
) -> tuple[str | None, str, int, int, int, int]:
    """Read model, assistant text, and summed token counts from transient `agy` transcripts."""
    detected_model: str | None = None
    texts: list[str] = []
    inp = 0
    cr = 0
    cw = 0
    out = 0
    for cid in conversation_ids:
        tp = find_agy_transcript(cid)
        if tp is None:
            continue
        try:
            raw_content = tp.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for entry in iter_jsonl_dicts(raw_content):
            if entry.get("type") != "PLANNER_RESPONSE":
                continue
            if isinstance(entry.get("model"), str) and str(entry["model"]).strip():
                detected_model = str(entry["model"]).strip()
            if isinstance(entry.get("content"), str) and str(entry["content"]).strip():
                texts.append(str(entry["content"]).strip())
            inp += max(0, int_field(entry, "input_tokens"))
            cr += max(0, int_field(entry, "cache_read_tokens"))
            cw += max(0, int_field(entry, "cache_write_tokens"))
            out += max(0, int_field(entry, "output_tokens"))
    return (detected_model, "\n\n".join(texts), inp, cr, cw, out)


def read_hook_conversation_id(cid_file: Path) -> set[str]:
    """Return normalized UUIDs written to `cid_file` by the `SessionStart` hook, if any."""
    if not cid_file.is_file():
        return set()
    with suppress(OSError, ValueError):
        return {str(UUID(cid_file.read_text(encoding="utf-8").strip()))}
    return set()
