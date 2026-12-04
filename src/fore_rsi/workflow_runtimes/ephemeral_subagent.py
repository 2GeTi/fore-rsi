# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Cross-harness headless ephemeral subagent execution and token/cost attribution.

When an agent running on one CLI backend (such as `agy`, whose built-in subagents only support
its native model catalog) needs an isolated research, review, or implementation subagent on a
model/backend hosted by another CLI (`codex`, `claude`, or `pi`), `delegate_subagent` runs a
one-shot non-interactive CLI turn without opening a TUI pane or exposing workflow submission MCP
tools, enforces the parent agent's `max_subagents` concurrency limit, and attributes consumed
tokens and USD cost to the parent member and active exploration node(s).
"""

import asyncio
import json
import os
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Literal

from mcp.server.mcpserver.exceptions import ToolError

from fore_rsi.agent_runtimes import canonical_harness_name, get_agent_runtime_class
from fore_rsi.agent_runtimes.pricing import (
    estimate_call_cost,
    float_field,
    int_field,
    load_pricing_overrides,
)
from fore_rsi.agent_runtimes.usage import (
    MemberUsage,
    SessionUsageSummary,
    TokenUsage,
    read_saved_session_usage,
    save_session_usage,
    sort_usage_map,
)
from fore_rsi.config import ReasoningEffort
from fore_rsi.utils.paths import write_private_text
from fore_rsi.utils.process import BACKGROUND_PROCESS_FLAGS
from fore_rsi.workflow_runtimes.types import RequiredText

if TYPE_CHECKING:
    from fore_rsi.workflow_runtimes.base_agent import BaseAgent

__all__ = [
    "EphemeralSubagentResult",
    "delegate_subagent",
    "parse_claude_ephemeral_json",
    "parse_codex_ephemeral_jsonl",
    "parse_pi_ephemeral_jsonl",
    "record_ephemeral_subagent_usage",
]

EPHEMERAL_DIR_NAME = "ephemeral_subagents"
SUBAGENT_SEQ = count(1)


@dataclass(frozen=True)
class EphemeralSubagentResult:
    """Normalized output text and token/cost telemetry returned by one ephemeral CLI run."""

    harness: str
    model: str | None
    output: str
    input_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0
    provider_cost_usd: float | None = None


async def delegate_subagent(
    prompt: RequiredText,
    harness: Literal["codex", "claude", "pi"] = "codex",
    model: str | None = None,
    effort: ReasoningEffort | None = None,
    working_directory: str | None = None,
    read_only: bool = False,
    *,
    caller: "BaseAgent",
) -> dict[str, object]:
    """Run an isolated one-shot ephemeral subagent on `codex`, `claude`, or `pi` and return its result.

    Prefer your own CLI's built-in subagent tool for routine same-backend delegation. Use
    `delegate_subagent` when you need a model or CLI backend outside your own harness's native
    subagent catalog (for example invoking a GPT model via `harness='codex'` while running inside
    `agy`, or getting an independent cross-model critique/spike on `claude` or `pi`). Counts
    toward your `max_subagents` concurrency limit and records token/cost usage automatically.
    """
    try:
        canonical = canonical_harness_name(harness)
    except ValueError as error:
        raise ToolError(str(error)) from error
    if canonical == "antigravity":
        raise ToolError(
            "Antigravity (`agy`) does not expose a headless ephemeral subagent mode; "
            "use native `invoke_subagent` inside `agy`, or pass `harness='codex'`, `'claude'`, or `'pi'`."
        )

    cwd = Path(working_directory).expanduser().resolve() if working_directory else Path.cwd().resolve()
    if not cwd.is_dir():
        raise ToolError(f"working_directory does not exist or is not a directory: {cwd}")

    clean_model = model.strip() if model and model.strip() else None
    runtime_class = get_agent_runtime_class(canonical)
    if not await runtime_class.can_open_standby(model=clean_model):
        raise ToolError(
            f"Target subagent harness {harness!r} is not installed or signed in on this host"
            + (f" for model {clean_model!r}." if clean_model else ".")
        )
    executable = await runtime_class.ensure_installed()

    async with caller.acquire_subagent_slot():
        if canonical == "codex":
            result = await run_ephemeral_codex(
                executable,
                prompt=prompt,
                cwd=cwd,
                model=clean_model,
                effort=effort,
                read_only=read_only,
            )
        elif canonical == "claude":
            result = await run_ephemeral_claude(
                executable,
                prompt=prompt,
                cwd=cwd,
                model=clean_model,
                effort=effort,
                read_only=read_only,
            )
        else:
            result = await run_ephemeral_pi(
                executable,
                prompt=prompt,
                cwd=cwd,
                model=clean_model,
                effort=effort,
                read_only=read_only,
            )

    transcript_path = write_ephemeral_audit_log(caller, prompt=prompt, cwd=cwd, result=result)
    call_usage = record_ephemeral_subagent_usage(caller, result)
    return {
        "harness": result.harness,
        "model": result.model,
        "output": result.output,
        "total_tokens": call_usage.total_tokens,
        "cost_usd": round(call_usage.cost_usd, 6),
        "transcript_path": str(transcript_path),
    }


# ------------------------------------------------------------------
# Per-harness headless non-interactive execution runners
# ------------------------------------------------------------------


async def run_ephemeral_codex(
    executable: Path,
    *,
    prompt: str,
    cwd: Path,
    model: str | None,
    effort: ReasoningEffort | None,
    read_only: bool,
) -> EphemeralSubagentResult:
    """Execute `codex exec --ephemeral --json` without persisting host threads."""
    from fore_rsi.agent_runtimes.codex.runtime import CodexAgentRuntime

    with TemporaryDirectory(prefix="fore-rsi-codex-sub-") as tmp:
        last_msg_file = Path(tmp) / "last_message.txt"
        cmd = [
            str(executable),
            "exec",
            "--ephemeral",
            "--json",
            "--skip-git-repo-check",
            "-C",
            str(cwd),
            "-s",
            "read-only" if read_only else "danger-full-access",
            "-o",
            str(last_msg_file),
            "-c",
            "features.multi_agent=false",
            "-c",
            "features.multi_agent_v2=false",
            *CodexAgentRuntime.NON_INTERACTIVE_SETTINGS,
        ]
        if model is not None:
            cmd.extend(["-m", model])
        if effort is not None:
            cmd.extend(["-c", f"model_reasoning_effort={json.dumps(effort)}"])
        cmd.append("-")
        stdout, stderr, code = await run_headless_cli(cmd, cwd=cwd, stdin_text=prompt)
        last_msg = (
            last_msg_file.read_text(encoding="utf-8", errors="replace").strip()
            if last_msg_file.is_file()
            else ""
        )
    parsed = parse_codex_ephemeral_jsonl(stdout, fallback_model=model, fallback_text=last_msg)
    if code != 0 and not parsed.output:
        detail = (stderr or stdout).strip()[-1200:] or f"exit status {code}"
        raise ToolError(f"Ephemeral `codex exec` failed: {detail}")
    return parsed


async def run_ephemeral_claude(
    executable: Path,
    *,
    prompt: str,
    cwd: Path,
    model: str | None,
    effort: ReasoningEffort | None,
    read_only: bool,
) -> EphemeralSubagentResult:
    """Execute `claude -p --output-format json --no-session-persistence`."""
    disallowed = ["EnterPlanMode", "ExitPlanMode", "AskUserQuestion", "Task", "Agent"]
    if read_only:
        disallowed.extend(["Edit", "Write", "NotebookEdit", "Bash"])
    cmd = [
        str(executable),
        "-p",
        "--output-format",
        "json",
        "--no-session-persistence",
        "--permission-mode",
        "dontAsk",
        f"--disallowedTools={','.join(disallowed)}",
    ]
    if model is not None:
        cmd.extend(["--model", model])
    if effort is not None:
        cmd.extend(["--effort", effort])
    env = dict(os.environ)
    stdout, stderr, code = await run_headless_cli(cmd, cwd=cwd, stdin_text=prompt, env=env)
    parsed = parse_claude_ephemeral_json(stdout, fallback_model=model)
    if code != 0 and not parsed.output:
        detail = (stderr or stdout).strip()[-1200:] or f"exit status {code}"
        raise ToolError(f"Ephemeral `claude -p` failed: {detail}")
    return parsed


async def run_ephemeral_pi(
    executable: Path,
    *,
    prompt: str,
    cwd: Path,
    model: str | None,
    effort: ReasoningEffort | None,
    read_only: bool,
) -> EphemeralSubagentResult:
    """Execute `pi -p --mode json --no-session --no-approve --no-mcp`."""
    excluded = [
        "ask_question",
        "ask_user",
        "ask_user_question",
        "question",
        "questionnaire",
        "request_user_input",
        "enter_plan_mode",
        "exit_plan_mode",
        "subagent",
    ]
    if read_only:
        excluded.extend(["write", "edit", "bash"])
    cmd = [
        str(executable),
        "-p",
        "--mode",
        "json",
        "--no-session",
        "--no-approve",
        "--no-mcp",
        "--no-extensions",
        "--exclude-tools",
        ",".join(excluded),
    ]
    if model is not None:
        cmd.extend(["--model", model])
    if effort is not None:
        cmd.extend(["--thinking", effort])
    cmd.append(prompt)
    stdout, stderr, code = await run_headless_cli(cmd, cwd=cwd, stdin_text=None)
    parsed = parse_pi_ephemeral_jsonl(stdout, fallback_model=model)
    if code != 0 and not parsed.output:
        detail = (stderr or stdout).strip()[-1200:] or f"exit status {code}"
        raise ToolError(f"Ephemeral `pi -p` failed: {detail}")
    return parsed


async def run_headless_cli(
    command: Sequence[str],
    *,
    cwd: Path,
    stdin_text: str | None,
    env: Mapping[str, str] | None = None,
) -> tuple[str, str, int]:
    """Run a non-interactive CLI subprocess and guarantee child termination on cancellation."""
    process = await asyncio.create_subprocess_exec(
        *command,
        cwd=str(cwd),
        env=dict(env) if env is not None else None,
        stdin=asyncio.subprocess.PIPE if stdin_text is not None else asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        creationflags=BACKGROUND_PROCESS_FLAGS,
    )
    try:
        raw_in = (stdin_text.encode("utf-8") + b"\n") if stdin_text is not None else None
        out_bytes, err_bytes = await process.communicate(raw_in)
    except BaseException:
        if process.returncode is None:
            with suppress(ProcessLookupError):
                process.kill()
        await process.communicate()
        raise
    return (
        out_bytes.decode("utf-8", errors="replace"),
        err_bytes.decode("utf-8", errors="replace"),
        process.returncode or 0,
    )


# ------------------------------------------------------------------
# Usage attribution, audit logs, and structured CLI output parsers
# ------------------------------------------------------------------


def record_ephemeral_subagent_usage(
    caller: "BaseAgent",
    result: EphemeralSubagentResult,
) -> TokenUsage:
    """Fold `result` into `<session>/runtime/usage.json` and `caller`'s active `by_node_usage`."""
    inp = max(0, result.input_tokens)
    cr = max(0, result.cache_read_tokens)
    cw = max(0, result.cache_write_tokens)
    out = max(0, result.output_tokens)
    total_tok = inp + cr + cw + out
    if total_tok == 0 and not (result.provider_cost_usd and result.provider_cost_usd > 0.0):
        return TokenUsage()

    overrides = load_pricing_overrides()
    clean_model = result.model.strip() if result.model and result.model.strip() else None
    model_label = clean_model or f"{result.harness}:default"
    cost_usd, is_priced = estimate_call_cost(
        clean_model,
        input_tokens=inp,
        cache_read_tokens=cr,
        cache_write_tokens=cw,
        output_tokens=out,
        provider_cost_usd=result.provider_cost_usd,
        custom_pricing=overrides,
    )
    call_usage = TokenUsage(
        turns=1,
        input_tokens=inp,
        cache_read_tokens=cr,
        cache_write_tokens=cw,
        output_tokens=out,
        cost_usd=cost_usd,
        priced_tokens=total_tok if is_priced else 0,
        unpriced_tokens=0 if is_priced else total_tok,
    )

    workflow = caller.base_workflow
    if workflow.storage_abandoned:
        return call_usage

    with suppress(OSError, ValueError):
        workflow.ensure_node_usage_loaded()
        node_ids = tuple(dict.fromkeys(nid for nid in caller.active_usage_node_ids() if nid))
        if node_ids:
            for nid, share in zip(node_ids, call_usage.split(len(node_ids))):
                workflow.by_node_usage[nid] = workflow.by_node_usage.get(nid, TokenUsage()).add(share)

        saved = read_saved_session_usage(workflow.session_directory) or SessionUsageSummary()
        eph_harness = f"ephemeral:{result.harness}"
        wg_name = caller.workgroup.workgroup_name
        ag_name = caller.agent_name
        target_key = (wg_name, ag_name, eph_harness)

        updated_members: list[MemberUsage] = []
        found_existing = False
        for member in saved.members:
            if (member.workgroup, member.agent, member.harness) == target_key:
                found_existing = True
                merged_by_model = dict(member.by_model)
                merged_by_model[model_label] = merged_by_model.get(model_label, TokenUsage()).add(
                    call_usage
                )
                merged_models = (
                    member.models
                    if model_label in member.models
                    else (*member.models, model_label)
                )
                updated_members.append(
                    replace(
                        member,
                        role=caller.role_name,
                        models=merged_models,
                        usage=member.usage.add(call_usage),
                        by_model=merged_by_model,
                    )
                )
            else:
                updated_members.append(member)

        if not found_existing:
            updated_members.append(
                MemberUsage(
                    workgroup=wg_name,
                    agent=ag_name,
                    role=caller.role_name,
                    harness=eph_harness,
                    models=(model_label,),
                    usage=call_usage,
                    by_model={model_label: call_usage},
                )
            )

        # Persist the updated ephemeral member entry first, then refresh the full session summary.
        seeded = replace(
            saved,
            total=saved.total.add(call_usage),
            by_node=sort_usage_map(workflow.by_node_usage),
            member_watermarks=dict(workflow.member_usage_watermarks),
            members=tuple(updated_members),
        )
        save_session_usage(workflow.session_directory, seeded)
        refreshed = workflow.collect_usage()
        save_session_usage(workflow.session_directory, refreshed)
        workflow.on_usage_updated(refreshed)
    return call_usage


def write_ephemeral_audit_log(
    caller: "BaseAgent",
    *,
    prompt: str,
    cwd: Path,
    result: EphemeralSubagentResult,
) -> Path:
    """Persist a readable Markdown audit record for an ephemeral subagent invocation."""
    seq = next(SUBAGENT_SEQ)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    log_dir = caller.base_workflow.runtime_directory / EPHEMERAL_DIR_NAME
    log_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = log_dir / f"{stamp}-{seq:04d}-{caller.agent_name}-{result.harness}.md"
    body = (
        f"# Ephemeral Subagent ({result.harness})\n\n"
        f"- Caller: `{caller.get_full_name()}` ({caller.role_name})\n"
        f"- Model: `{result.model or 'default'}`\n"
        f"- Working directory: `{cwd}`\n\n"
        f"## Prompt\n\n{prompt.strip()}\n\n"
        f"## Output\n\n{result.output.strip()}\n"
    )
    write_private_text(path, body)
    return path


def parse_codex_ephemeral_jsonl(
    stdout: str,
    *,
    fallback_model: str | None = None,
    fallback_text: str = "",
) -> EphemeralSubagentResult:
    """Extract final assistant text and normalized token counts from `codex exec --json` stdout."""
    detected_model = fallback_model
    messages: list[str] = []
    inp = 0
    cr = 0
    cw = 0
    out = 0
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        ev_type = event.get("type")
        if isinstance(event.get("model"), str) and event["model"]:
            detected_model = event["model"]
        if ev_type == "item.completed" and isinstance(item := event.get("item"), dict):
            if item.get("type") in ("agent_message", "message") and isinstance(
                txt := item.get("text"), str
            ):
                messages.append(txt.strip())
        elif ev_type == "turn.completed" and isinstance(usage := event.get("usage"), dict):
            raw_in = int_field(usage, "input_tokens")
            c_read = int_field(usage, "cached_input_tokens")
            c_write = int_field(usage, "cache_write_input_tokens")
            inp += max(0, raw_in - c_read - c_write)
            cr += max(0, c_read)
            cw += max(0, c_write)
            out += max(0, int_field(usage, "output_tokens"))
        elif (
            ev_type == "event_msg"
            and isinstance(payload := event.get("payload"), dict)
            and payload.get("type") == "agent_message"
            and isinstance(msg_txt := payload.get("message"), str)
        ):
            messages.append(msg_txt.strip())

    final_text = fallback_text.strip() or ("\n\n".join(m for m in messages if m) if messages else "")
    return EphemeralSubagentResult(
        harness="codex",
        model=detected_model,
        output=final_text,
        input_tokens=inp,
        cache_read_tokens=cr,
        cache_write_tokens=cw,
        output_tokens=out,
    )


def parse_claude_ephemeral_json(
    stdout: str,
    *,
    fallback_model: str | None = None,
) -> EphemeralSubagentResult:
    """Extract final result text, model, tokens, and USD cost from `claude -p --output-format json`."""
    raw_text = stdout.strip()
    parsed: dict[str, object] | None = None
    for candidate in (raw_text, *(reversed(raw_text.splitlines()))):
        stripped = candidate.strip()
        if not stripped.startswith("{"):
            continue
        try:
            loaded = json.loads(stripped)
        except ValueError:
            continue
        if isinstance(loaded, dict):
            parsed = loaded
            break
    if parsed is None:
        return EphemeralSubagentResult(harness="claude", model=fallback_model, output=raw_text)

    if parsed.get("is_error") is True:
        raise ToolError(f"Ephemeral `claude -p` returned an error: {parsed.get('result') or raw_text}")

    detected_model = fallback_model
    if isinstance(model_usage := parsed.get("modelUsage"), dict) and model_usage:
        first_model = next(iter(model_usage))
        if isinstance(first_model, str) and first_model:
            detected_model = first_model
    elif isinstance(parsed.get("model"), str) and parsed["model"]:
        detected_model = str(parsed["model"])

    usage = parsed.get("usage") if isinstance(parsed.get("usage"), dict) else {}
    assert isinstance(usage, dict)
    raw_cost = (
        float_field(parsed, "total_cost_usd")
        if isinstance(parsed.get("total_cost_usd"), (int, float))
        else None
    )
    result_text = str(parsed.get("result") or "").strip()
    return EphemeralSubagentResult(
        harness="claude",
        model=detected_model,
        output=result_text,
        input_tokens=int_field(usage, "input_tokens"),
        cache_read_tokens=int_field(usage, "cache_read_input_tokens"),
        cache_write_tokens=int_field(usage, "cache_creation_input_tokens"),
        output_tokens=int_field(usage, "output_tokens"),
        provider_cost_usd=raw_cost if raw_cost and raw_cost > 0.0 else None,
    )


def parse_pi_ephemeral_jsonl(
    stdout: str,
    *,
    fallback_model: str | None = None,
) -> EphemeralSubagentResult:
    """Extract assistant output text and usage from `pi -p --mode json` stdout."""
    detected_model = fallback_model
    texts: list[str] = []
    inp = 0
    cr = 0
    cw = 0
    out = 0
    cost_sum = 0.0
    saw_json = False
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if not line.startswith("{"):
            continue
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if not isinstance(record, dict):
            continue
        saw_json = True
        msg = record.get("message")
        if isinstance(msg, dict) and msg.get("role") == "assistant":
            if isinstance(msg.get("model"), str) and msg["model"]:
                prov = msg.get("provider")
                detected_model = (
                    f"{prov}/{msg['model']}"
                    if isinstance(prov, str) and prov and "/" not in msg["model"]
                    else str(msg["model"])
                )
            content = msg.get("content")
            if isinstance(content, str) and content.strip():
                texts.append(content.strip())
            elif isinstance(content, list):
                chunks = [
                    str(part.get("text") or "").strip()
                    for part in content
                    if isinstance(part, dict) and part.get("type") == "text"
                ]
                if any(chunks):
                    texts.append("\n".join(c for c in chunks if c))
            if isinstance(usage := msg.get("usage"), dict):
                inp += max(0, int_field(usage, "input"))
                cr += max(0, int_field(usage, "cacheRead"))
                cw += max(0, int_field(usage, "cacheWrite"))
                out += max(0, int_field(usage, "output"))
                if isinstance(cost_obj := usage.get("cost"), dict) and isinstance(
                    cost_obj.get("total"), (int, float)
                ):
                    cost_sum += max(0.0, float(cost_obj["total"]))

    final_output = texts[-1] if texts else ("" if saw_json else stdout.strip())
    return EphemeralSubagentResult(
        harness="pi",
        model=detected_model,
        output=final_output,
        input_tokens=inp,
        cache_read_tokens=cr,
        cache_write_tokens=cw,
        output_tokens=out,
        provider_cost_usd=cost_sum if cost_sum > 0.0 else None,
    )
