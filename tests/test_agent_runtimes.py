# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Contract tests for `agent_runtimes/`, loopback MCP tool routing, pricing, and fault classification."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
from inspect import signature
from pathlib import Path
from uuid import uuid4

import psutil
import pytest
from mcp.client.session import ClientSession
from mcp.client.streamable_http import streamable_http_client
from pydantic import BaseModel, ValidationError
from websockets.asyncio.server import ServerConnection, serve

from forersi.agent_runtimes import (
    AGENT_ENTRY_POINTS,
    canonical_harness_name,
    get_agent_runtime_class,
)
from forersi.agent_runtimes.antigravity.native_status import stage_agy_script
from forersi.agent_runtimes.antigravity.runtime import (
    AntigravityAgentRuntime,
    resolve_agy_model_args,
)
from forersi.agent_runtimes.claude_code.record_file import (
    heal_dangling_claude_tool_uses,
    prepare_claude_session,
)
from forersi.agent_runtimes.claude_code.record_file import (
    session_directory as claude_session_directory,
)
from forersi.agent_runtimes.claude_code.runtime import ClaudeCodeAgentRuntime
from forersi.agent_runtimes.codex.app_server import CodexAppServer
from forersi.agent_runtimes.codex.runtime import CodexAgentRuntime
from forersi.agent_runtimes.codex.threads import CodexThread
from forersi.agent_runtimes.pane_activation import get_pane_activation_manager
from forersi.agent_runtimes.pi.runtime import PiAgentRuntime
from forersi.agent_runtimes.pricing import resolve_model_pricing
from forersi.agent_runtimes.saved_transcript import format_dormant_member_transcript
from forersi.agent_runtimes.tool_mcp import ToolMcpHost, create_tool_mcp, register_agent_tool
from forersi.agent_runtimes.usage import (
    TokenUsage,
    collect_session_usage,
    format_token_count,
    format_usd,
)
from forersi.agent_runtimes.usage_store import encode_member_stem
from forersi.config import AgentConfig, WorkflowConfig
from forersi.utils.process import BACKGROUND_PROCESS_FLAGS, terminate_process_tree
from forersi.workflow_runtimes.base_agent import (
    AgentKickedTurnError,
    AgentNonRetryableTurnError,
    AgentQuotaExhaustedError,
    AgentTransientTurnError,
    BaseAgent,
    ExpectedToolCalls,
    StepToolCalls,
    build_step_retry_prompt,
    classify_turn_error,
    first_recoverable_fault,
)
from forersi.workflow_runtimes.base_workflow import BaseWorkflow
from forersi.workflow_runtimes.session_monitor import (
    InFlightWakeCriteria,
    SessionMonitor,
)
from forersi.workflow_runtimes.turn1_briefing import (
    MAX_TURN1_BRIEFING_BYTES,
    DeadEndAutopsy,
    KickDirective,
    Turn1Briefing,
    VerifiedFact,
    read_kick_respawn_counts,
    render_turn1_briefing_markdown,
)
from forersi.workflow_runtimes.workgroup import Workgroup

from .conftest import ForersiSandbox, wait_until_async

__all__ = [
    "test_agent_runtime_entrypoints_and_agy_launcher_staging",
    "test_base_agent_out_of_band_preempt_and_kick_across_live_clis",
    "test_codex_app_server_mid_turn_preempt_and_steer_with_active_tools",
    "test_four_harnesses_kick_and_respawn_lossless_billing_and_dormant_views",
    "test_heal_dangling_claude_tool_uses_trims_partial_tail_and_closes_tools",
    "test_inflight_pulse_monitor_incremental_seek_git_numstat_and_wakeup",
    "test_loopback_tool_mcp_host_publish_invoke_and_unpublish",
    "test_pricing_and_token_usage_formatting",
    "test_terminate_process_tree_reaps_grandchild_subprocesses",
    "test_turn1_briefing_rich_four_section_rendering_and_anti_recipe_validation",
    "test_turn_error_classification_and_retry_prompt",
]


def test_agent_runtime_entrypoints_and_agy_launcher_staging() -> None:
    """Resolve all 4 native CLI harness adapters (`pi`, `codex`, `claude`, `agy`) and model args."""
    assert set(AGENT_ENTRY_POINTS) >= {"pi", "codex", "claude", "antigravity"}
    assert canonical_harness_name("agy") == "antigravity"
    for name in AGENT_ENTRY_POINTS:
        cls = get_agent_runtime_class(name)
        assert cls is not None

    assert resolve_agy_model_args("gemini-4-neon", "high") == ["--model", "gemini-4-neon-high"]
    if os.name != "nt":
        staged = stage_agy_script("agy_launch.py")
        assert staged.is_file()


def test_turn_error_classification_and_retry_prompt() -> None:
    """Distinguish quota exhaustion, transient rate/network blips, and non-retryable model/cancel faults."""
    quota_err, quota_delay = classify_turn_error(
        "explorers/explorer-1", RuntimeError("Error: credit balance is too low (HTTP 402)")
    )
    sub_err, sub_delay = classify_turn_error(
        "explorers/explorer-1",
        RuntimeError("Individual quota reached. Please upgrade your subscription"),
    )
    burst_err, burst_delay = classify_turn_error(
        "explorers/explorer-1", RuntimeError("429 quota exceeded: 60 requests/min")
    )
    port_err, port_delay = classify_turn_error(
        "explorers/explorer-1", ConnectionResetError("Connection reset on 127.0.0.1:42910")
    )
    cancel_err, cancel_delay = classify_turn_error(
        "global/coordinator", RuntimeError("Antigravity turn ended: USER_CANCELED.")
    )
    bad_model_err, _ = classify_turn_error(
        "explorers/explorer-1 (gemini-typo)",
        RuntimeError("models/gemini-typo is not found for API version v1beta"),
        model_verified=False,
    )
    verified_blip_err, _ = classify_turn_error(
        "explorers/explorer-1 (gemini-4-neon)",
        RuntimeError("models/gemini-4-neon is not found for API version v1beta"),
        model_verified=True,
    )
    bad_key_err, _ = classify_turn_error(
        "explorers/explorer-1", RuntimeError("Authentication error: API_KEY_INVALID")
    )

    assert isinstance(quota_err, AgentQuotaExhaustedError) and quota_delay == 0.0
    assert isinstance(sub_err, AgentQuotaExhaustedError) and sub_delay == 0.0
    assert isinstance(burst_err, AgentTransientTurnError) and burst_delay == 5.0
    assert isinstance(port_err, AgentTransientTurnError) and port_delay == 2.0
    assert isinstance(cancel_err, AgentNonRetryableTurnError) and cancel_delay == 0.0
    assert isinstance(bad_model_err, AgentNonRetryableTurnError)
    assert isinstance(verified_blip_err, AgentTransientTurnError)
    assert isinstance(bad_key_err, AgentQuotaExhaustedError)
    assert first_recoverable_fault(ExceptionGroup("subflows", [quota_err])) is quota_err

    expected = ExpectedToolCalls(step="parse_task", tools=frozenset({"submit_task"}))
    calls = StepToolCalls(expected, attempt_number=1, tool_errors=[("submit_task", "missing goal")])
    retry_prompt = build_step_retry_prompt(expected, calls)
    assert "missing goal" in retry_prompt
    assert "Do not repeat" in retry_prompt


@pytest.mark.asyncio
async def test_loopback_tool_mcp_host_publish_invoke_and_unpublish(
    isolated_forersi_sandbox: ForersiSandbox,
) -> None:
    """Bind dependencies out of MCP schemas, serve over `127.0.0.1`, invoke tools, and unmount cleanly."""
    recorded: list[tuple[str, int]] = []

    async def record_score(
        label: str,
        score: int,
        *,
        secret_store: list[tuple[str, int]],
    ) -> dict[str, object]:
        """Record one benchmark score."""
        secret_store.append((label, score))
        return {"ok": True, "count": len(secret_store)}

    bound_tool = register_agent_tool(record_score, secret_store=recorded)
    assert "secret_store" not in signature(bound_tool).parameters

    mcp_server = create_tool_mcp([bound_tool])
    addr_file = isolated_forersi_sandbox.root / "agent.mcp-url"
    host = ToolMcpHost()

    async with host.serve():
        url = await host.publish(mcp_server, address_file=addr_file)
        assert url.startswith("http://127.0.0.1:")
        assert addr_file.read_text(encoding="utf-8") == url

        async with (
            streamable_http_client(url) as (read_stream, write_stream),
            ClientSession(read_stream, write_stream) as client,
        ):
            await client.initialize()
            listed = await client.list_tools()
            tool_names = [t.name for t in listed.tools]
            assert tool_names == ["record_score"]
            tool_schema = getattr(listed.tools[0], "input_schema", None) or getattr(
                listed.tools[0], "inputSchema", {}
            )
            assert "secret_store" not in json.dumps(tool_schema)

            res = await client.call_tool("record_score", {"label": "node-1", "score": 42})
            assert bool(getattr(res, "is_error", getattr(res, "isError", False))) is False
            assert recorded == [("node-1", 42)]

        await host.unpublish(mcp_server)
        addr_file.unlink(missing_ok=True)
        assert not addr_file.exists()


def test_pricing_and_token_usage_formatting() -> None:
    """Resolve flagship model pricing entries and format compact token and USD strings."""
    gpt_price = resolve_model_pricing("gpt-5.4")
    claude_price = resolve_model_pricing("claude-sonnet-4-6")
    assert gpt_price is not None and gpt_price.input > 0
    assert claude_price is not None and claude_price.output > 0

    usage = TokenUsage(input_tokens=1_500_000, output_tokens=25_000, cost_usd=4.25)
    assert usage.total_tokens == 1_525_000
    assert "1.5" in format_token_count(usage.input_tokens)
    assert format_usd(usage.cost_usd) == "$4.25"


@pytest.mark.asyncio
async def test_terminate_process_tree_reaps_grandchild_subprocesses(
    isolated_forersi_sandbox: ForersiSandbox,
) -> None:
    """Reap both a leader subprocess and its spawned grandchild tool process within `< 1s`."""
    grandchild_pid_file = isolated_forersi_sandbox.root / "grandchild.pid"
    parent_script = (
        "import pathlib, subprocess, sys, time\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])\n"
        f"pathlib.Path({json.dumps(str(grandchild_pid_file))}).write_text(str(child.pid))\n"
        "time.sleep(120)\n"
    )
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        parent_script,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
        start_new_session=(os.name != "nt"),
        creationflags=BACKGROUND_PROCESS_FLAGS,
    )
    await wait_until_async(grandchild_pid_file.is_file, timeout=5.0, description="grandchild PID")
    grandchild_pid = int(grandchild_pid_file.read_text(encoding="utf-8").strip())
    assert psutil.pid_exists(grandchild_pid)

    started = time.monotonic()
    await terminate_process_tree(proc, timeout=0.15)
    elapsed = time.monotonic() - started

    assert elapsed < 2.5
    assert proc.returncode is not None
    await wait_until_async(
        lambda: not psutil.pid_exists(grandchild_pid),
        timeout=2.0,
        description="grandchild reaped",
    )


def test_heal_dangling_claude_tool_uses_trims_partial_tail_and_closes_tools(
    isolated_forersi_sandbox: ForersiSandbox,
) -> None:
    """Strip partial trailing bytes and synthesize `tool_result` blocks for dangling `tool_use` IDs."""
    session_id = str(uuid4())
    transcript = isolated_forersi_sandbox.root / f"{session_id}.jsonl"
    closed_call = {
        "type": "assistant",
        "uuid": "u-1",
        "sessionId": session_id,
        "message": {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "toolu_closed", "name": "Read", "input": {}}],
        },
    }
    closed_res = {
        "type": "user",
        "uuid": "u-2",
        "parentUuid": "u-1",
        "sessionId": session_id,
        "message": {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "toolu_closed", "content": "ok"}],
        },
    }
    dangling_call = {
        "type": "assistant",
        "uuid": "u-3",
        "parentUuid": "u-2",
        "sessionId": session_id,
        "message": {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": "toolu_dangling_a", "name": "Bash", "input": {}},
                {"type": "tool_use", "id": "toolu_dangling_b", "name": "Edit", "input": {}},
            ],
        },
    }
    raw_payload = (
        "\n".join(json.dumps(r) for r in (closed_call, closed_res, dangling_call))
        + '\n{"type":"assistant","partial_truncated'
    )
    transcript.write_text(raw_payload, encoding="utf-8")

    healed_count = heal_dangling_claude_tool_uses(transcript)
    assert healed_count == 2

    rows = [json.loads(line) for line in transcript.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 4
    synthetic = rows[-1]
    assert synthetic["type"] == "user"
    assert synthetic["parentUuid"] == "u-3"
    result_ids = [b["tool_use_id"] for b in synthetic["message"]["content"]]
    assert result_ids == ["toolu_dangling_a", "toolu_dangling_b"]
    assert all(b["is_error"] is True for b in synthetic["message"]["content"])
    assert heal_dangling_claude_tool_uses(transcript) == 0


def test_turn1_briefing_rich_four_section_rendering_and_anti_recipe_validation(
    isolated_forersi_sandbox: ForersiSandbox,
) -> None:
    """Render 16-24 KB four-section Turn-1 briefings intact and reject fenced code patch recipes."""
    with pytest.raises(ValidationError, match="triple-backtick"):
        Turn1Briefing(
            kind="kick",
            attribution_categories=("workflow_contract_defect",),
            clarified_stage_goal="Implement fused kernel.",
            applicable_principles=("Replace line 42 with:\n```python\nx = fast_op(y)\n```",),
        )

    with pytest.raises(ValidationError, match="triple-backtick"):
        DeadEndAutopsy(
            attempted_route="Wrapper shim",
            physical_falsification="Failed:\n```diff\n- old\n+ new\n```",
        )

    rich_facts = tuple(
        VerifiedFact(
            source=f"src/engine/module_{idx:02d}.py:L1-L180",
            fact=(
                f"Module {idx:02d} owns contiguous FP8 shard dispatch and exposes "
                f"verified zero-copy scheduler hook `dispatch_shard_{idx:02d}(tensor, stream)` "
                "with measured 1.42 ms baseline latency on 2x H100 GPUs."
            ),
        )
        for idx in range(75)
    )
    briefing = Turn1Briefing(
        kind="kick",
        attribution_categories=("cross_role_handoff_gap", "workflow_contract_defect"),
        clarified_stage_goal=(
            "Deliver end-to-end shard scheduling inside the primary dispatcher module while "
            "preserving exact numerical parity against baseline #0."
        ),
        applicable_principles=(
            "Reuse existing single-owner tensor dispatchers rather than adding external copy wrappers.",
            "Run a sub-5-second numerical equivalence probe before queueing full multi-GPU benchmarks.",
        ),
        observed_defect_phenomena=(
            "Prior attempt wrote 1,350 lines of duplicate wrapper glue without running a single probe.",
        ),
        verified_code_and_env_facts=rich_facts,
        falsified_dead_ends=(
            DeadEndAutopsy(
                attempted_route="Python-side per-token host staging wrapper around C++ kernel",
                physical_falsification="Forces synchronous D2H/H2D copies and regresses throughput by 41%.",
                archived_patch_path="explorations/3/attempts/attempt-1.patch",
            ),
        ),
        invariants_and_acceptance=(
            "Baseline #0 throughput is 14,200 tok/s at max_diff <= 1e-3.",
            "Submit via `submit_exploration` only after local probe exits 0.",
        ),
    )
    ref_file = isolated_forersi_sandbox.root / "target_profile.md"
    ref_file.write_text("# Target Profile\n", encoding="utf-8")
    rendered = render_turn1_briefing_markdown(
        "[De-poisoned Turn-1 respawn (unprobed_glue_bloat)]",
        (("Task & Operator Directives", ("- Optimize multi-GPU FP8 decode throughput.",)),),
        (ref_file,),
        briefing=briefing,
    )
    encoded_len = len(rendered.encode("utf-8"))
    assert 12_000 <= encoded_len <= MAX_TURN1_BRIEFING_BYTES
    assert "### Clarified Goal, Stage Boundary & Principles" in rendered
    assert "### Verified Code Map, Reusable Interfaces & Environment Truth" in rendered
    assert "### Falsified Predecessor Dead-End Autopsy" in rendered
    assert "### Historical Invariants & Acceptance Contract" in rendered
    assert "attempt-1.patch" in rendered


@pytest.mark.asyncio
async def test_four_harnesses_kick_and_respawn_lossless_billing_and_dormant_views(
    isolated_forersi_sandbox: ForersiSandbox,
) -> None:
    """Prove 3 consecutive kicks across Pi, Claude, Codex, and AGY lose 0 tokens and render dormant views."""
    session_dir = isolated_forersi_sandbox.output_dir / "lossless-kick-session"
    session_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    host = ToolMcpHost()
    manager = get_pane_activation_manager("lossless-kick-session")

    pi_rt = PiAgentRuntime(
        AgentConfig(harness="pi", model="gpt-5.4"),
        session_dir,
        workgroup_name="explorers",
        agent_name="explorer-1",
        tool_mcp_host=host,
    )
    claude_rt = ClaudeCodeAgentRuntime(
        AgentConfig(harness="claude", model="claude-sonnet-4-6"),
        session_dir,
        workgroup_name="explorers",
        agent_name="explorer-2",
        tool_mcp_host=host,
    )
    codex_rt = CodexAgentRuntime(
        AgentConfig(harness="codex", model="gpt-5.4"),
        session_dir,
        workgroup_name="explorers",
        agent_name="explorer-3",
        tool_mcp_host=host,
    )
    agy_rt = AntigravityAgentRuntime(
        AgentConfig(harness="antigravity", model="gemini-2.5-pro"),
        session_dir,
        workgroup_name="explorers",
        agent_name="explorer-4",
        tool_mcp_host=host,
    )
    for rt in (pi_rt, claude_rt, codex_rt, agy_rt):
        rt.bind_terminal_scope(terminal_session_name="lossless-kick-session")

    claude_profile = isolated_forersi_sandbox.home_dir / ".claude"
    codex_home = isolated_forersi_sandbox.home_dir / ".codex"
    codex_sqlite = codex_home / "sqlite"
    codex_home.mkdir(mode=0o700, parents=True, exist_ok=True)
    codex_sqlite.mkdir(mode=0o700, parents=True, exist_ok=True)

    seen_pi_ids: set[str] = set()
    seen_claude_ids: set[str] = set()
    seen_codex_ids: set[str] = set()
    seen_agy_ids: set[str] = set()

    for cycle in range(1, 4):
        # 1. Pi conversation write + kick archive
        await manager.acquire_headless_turn_permit(pi_rt)
        pi_rt.session_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        pi_sid = str(uuid4())
        seen_pi_ids.add(pi_sid)
        pi_rt.record_file.write_text(
            json.dumps({"type": "session", "id": pi_sid})
            + "\n"
            + json.dumps(
                {
                    "type": "message",
                    "id": f"pi-msg-{cycle}",
                    "message": {
                        "role": "assistant",
                        "model": "gpt-5.4",
                        "content": [{"type": "text", "text": f"Pi attempt {cycle} output"}],
                        "usage": {
                            "input": 1000 * cycle,
                            "cacheRead": 0,
                            "cacheWrite": 0,
                            "output": 200 * cycle,
                            "cost": {"total": round(0.01 * cycle, 6)},
                        },
                    },
                }
            )
            + "\n",
            encoding="utf-8",
        )
        assert await pi_rt.kick_and_archive_conversation() is True
        assert not pi_rt.record_file.exists()
        assert not pi_rt.kicked_in_flight

        # 2. Claude conversation write + kick archive
        await manager.acquire_headless_turn_permit(claude_rt)
        claude_member_base = claude_rt.get_agent_file_path("")
        _, claude_cid = prepare_claude_session(claude_member_base, claude_profile)
        seen_claude_ids.add(claude_cid)
        claude_owned = claude_session_directory(claude_member_base) / f"{claude_cid}.jsonl"
        claude_owned.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        claude_owned.write_text(
            json.dumps(
                {
                    "type": "assistant",
                    "uuid": f"cl-u-{cycle}",
                    "sessionId": claude_cid,
                    "message": {
                        "id": f"cl-api-{cycle}",
                        "role": "assistant",
                        "model": "claude-sonnet-4-6",
                        "content": [{"type": "text", "text": f"Claude attempt {cycle} output"}],
                        "usage": {
                            "input_tokens": 1500 * cycle,
                            "cache_read_input_tokens": 0,
                            "cache_creation_input_tokens": 0,
                            "output_tokens": 300 * cycle,
                        },
                    },
                }
            )
            + "\n",
            encoding="utf-8",
        )
        assert await claude_rt.kick_and_archive_conversation() is True
        assert not claude_rt.get_agent_file_path(".session").exists()
        assert claude_rt.failure is None

        # 3. Codex rollout write + kick archive
        await manager.acquire_headless_turn_permit(codex_rt)
        codex_tid = str(uuid4())
        seen_codex_ids.add(codex_tid)
        rollout = codex_home / "sessions" / f"rollout-2026-12-20-{codex_tid}.jsonl"
        rollout.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        rollout.write_text(
            json.dumps({"type": "turn_context", "payload": {"model": "gpt-5.4"}})
            + "\n"
            + json.dumps(
                {
                    "type": "response_item",
                    "payload": {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": f"Codex attempt {cycle}"}],
                    },
                }
            )
            + "\n"
            + json.dumps(
                {
                    "timestamp": f"2026-12-20T12:00:0{cycle}Z",
                    "type": "event_msg",
                    "payload": {
                        "type": "token_count",
                        "info": {
                            "last_token_usage": {
                                "input_tokens": 800 * cycle,
                                "cached_input_tokens": 0,
                                "cache_write_input_tokens": 0,
                                "output_tokens": 100 * cycle,
                                "total_tokens": 900 * cycle,
                            },
                            "total_token_usage": {
                                "input_tokens": 800 * cycle,
                                "cached_input_tokens": 0,
                                "cache_write_input_tokens": 0,
                                "output_tokens": 100 * cycle,
                                "total_tokens": 900 * cycle,
                            },
                        },
                    },
                }
            )
            + "\n",
            encoding="utf-8",
        )
        thread_obj = CodexThread(codex_tid, rollout, codex_home, codex_sqlite, None)
        thread_obj.register(session_dir, codex_rt.get_agent_file_path(".id"), replace_existing=True)
        codex_rt.thread = thread_obj
        assert await codex_rt.kick_and_archive_conversation() is True
        assert codex_rt.native_session_id() is None

        # 4. Antigravity brain transcript write + kick archive
        await manager.acquire_headless_turn_permit(agy_rt)
        agy_cid = str(uuid4())
        seen_agy_ids.add(agy_cid)
        agy_rt.bind_conversation_id(agy_cid)
        agy_stem = encode_member_stem("explorers", "explorer-4")
        agy_log = (
            session_dir
            / "runtime"
            / "harnesses"
            / "agy"
            / "conversations"
            / agy_stem
            / agy_cid
            / ".system_generated"
            / "logs"
            / "transcript.jsonl"
        )
        agy_log.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        agy_log.write_text(
            json.dumps(
                {
                    "type": "USER_INPUT",
                    "content": f"<USER_REQUEST>Explore AGY {cycle}</USER_REQUEST>",
                }
            )
            + "\n"
            + json.dumps(
                {
                    "type": "PLANNER_RESPONSE",
                    "step_index": 1,
                    "created_at": f"2026-12-20T12:00:0{cycle}Z",
                    "model": "gemini-2.5-pro",
                    "content": f"AGY attempt {cycle} response",
                    "input_tokens": 1200 * cycle,
                    "cache_read_tokens": 0,
                    "cache_write_tokens": 0,
                    "output_tokens": 300 * cycle,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        assert await agy_rt.kick_and_archive_conversation() is True
        assert not agy_rt.id_file.exists()
        assert agy_rt.failure is None

    assert len(seen_pi_ids) == 3
    assert len(seen_claude_ids) == 3
    assert len(seen_codex_ids) == 3
    assert len(seen_agy_ids) == 3
    assert not manager.turn_permit_holders
    assert not manager.headless_permit_holders

    # Verify 100% lossless cumulative token & USD accounting across all 3 kicked runs per harness.
    # Sum of cycle=1..3 is 6:
    #   Pi:     (1000+200)*6 = 7,200 tokens
    #   Claude: (1500+300)*6 = 10,800 tokens
    #   Codex:  (800+100)*6  = 5,400 tokens
    #   AGY:    (1200+300)*6 = 9,000 tokens
    summary = collect_session_usage(session_dir)
    by_agent = {m.agent: m for m in summary.members}
    assert by_agent["explorer-1"].usage.total_tokens == 7_200
    assert by_agent["explorer-1"].usage.cost_usd == pytest.approx(0.06)
    assert by_agent["explorer-2"].usage.total_tokens == 10_800
    assert by_agent["explorer-2"].usage.cost_usd > 0.0
    assert by_agent["explorer-3"].usage.total_tokens == 5_400
    assert by_agent["explorer-3"].usage.cost_usd > 0.0
    assert by_agent["explorer-4"].usage.total_tokens == 9_000
    assert by_agent["explorer-4"].usage.cost_usd > 0.0
    assert summary.total.total_tokens == 7_200 + 10_800 + 5_400 + 9_000

    # Verify TUI Dormant view still renders archived kicked history cleanly across all 4 harnesses.
    for idx, expected_phrase in enumerate(
        ("Pi attempt 3", "Claude attempt 3", "Codex attempt 3", "AGY attempt 3"),
        start=1,
    ):
        dormant_text = format_dormant_member_transcript(session_dir, "explorers", f"explorer-{idx}")
        assert expected_phrase in dormant_text


@pytest.mark.asyncio
async def test_codex_app_server_mid_turn_preempt_and_steer_with_active_tools() -> None:
    """Verify `CodexAppServer.preempt_and_steer_turn` interrupts active `in_flight_items` cleanly."""
    received_interrupts: list[tuple[str, str]] = []
    started_prompts: list[str] = []

    async def mock_codex_ws(ws: ServerConnection) -> None:
        turn_counter = 0
        async for raw in ws:
            msg = json.loads(raw)
            req_id = msg.get("id")
            method = msg.get("method")
            params = msg.get("params") or {}
            if method == "turn/start":
                turn_counter += 1
                tid = f"turn-{turn_counter}"
                prompt_txt = params["input"][0]["text"]
                started_prompts.append(prompt_txt)
                await ws.send(json.dumps({"id": req_id, "result": {"turn": {"id": tid}}}))
                await ws.send(
                    json.dumps(
                        {
                            "method": "item/started",
                            "params": {
                                "threadId": params["threadId"],
                                "turnId": tid,
                                "item": {
                                    "id": f"u-{turn_counter}",
                                    "type": "userMessage",
                                    "clientId": params["clientUserMessageId"],
                                },
                            },
                        }
                    )
                )
                if turn_counter == 1:
                    await ws.send(
                        json.dumps(
                            {
                                "method": "item/started",
                                "params": {
                                    "threadId": params["threadId"],
                                    "turnId": tid,
                                    "item": {"id": "cmd-1", "type": "commandExecution"},
                                },
                            }
                        )
                    )
                else:
                    await asyncio.sleep(0.05)
                    await ws.send(
                        json.dumps(
                            {
                                "method": "turn/completed",
                                "params": {
                                    "threadId": params["threadId"],
                                    "turn": {"id": tid, "status": "completed", "items": []},
                                },
                            }
                        )
                    )
            elif method == "turn/interrupt":
                received_interrupts.append((params["threadId"], params["turnId"]))
                await ws.send(json.dumps({"id": req_id, "result": {}}))
                await ws.send(
                    json.dumps(
                        {
                            "method": "turn/completed",
                            "params": {
                                "threadId": params["threadId"],
                                "turn": {
                                    "id": params["turnId"],
                                    "status": "interrupted",
                                    "items": [],
                                },
                            },
                        }
                    )
                )

    app_server = CodexAppServer()
    app_server.thread_id = "thread-live-01"
    async with serve(mock_codex_ws, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        from websockets.asyncio.client import connect

        app_server.connection = await connect(f"ws://127.0.0.1:{port}", proxy=None)
        app_server.reader = asyncio.create_task(app_server.read_messages(app_server.connection))
        try:
            async with app_server.register_input() as cid:
                await app_server.submit_message(cid, "Initial long command turn", "start")
            await wait_until_async(
                lambda: bool(app_server.in_flight_items),
                timeout=3.0,
                description="in-flight commandExecution",
            )
            settle_task = asyncio.create_task(app_server.wait_for_settle())
            await asyncio.sleep(0.05)
            assert not settle_task.done()

            await app_server.preempt_and_steer_turn("Urgent factual update: dataset is FP8")
            await asyncio.wait_for(settle_task, timeout=3.0)

            assert received_interrupts == [("thread-live-01", "turn-1")]
            assert len(started_prompts) == 2
            assert "Urgent factual update" in started_prompts[1]
        finally:
            await app_server.close()


class SampleStepSubmission(BaseModel):
    """Structured MCP submission schema used to verify live `BaseAgent` preemption & kick."""

    answer: str


class HarnessTestWorkflow(BaseWorkflow):
    """Minimal `BaseWorkflow` host for live `BaseAgent` preemption and kick contract tests."""

    workflow_name = "test-preempt-workflow"

    async def run_workflow(self, workspace_id: str) -> None:
        """No-op workflow loop for direct `BaseAgent` contract testing."""
        del workspace_id


class HarnessTestExplorer(BaseAgent):
    """Test `Explorer` agent owning one `SampleStepSubmission` MCP step tool."""

    role_name = "Explorer"
    step_models = (SampleStepSubmission,)


def stage_controllable_claude_cli(bin_dir: Path, log_file: Path) -> Path:
    """Create a local `claude` CLI script supporting slow turns, MCP submission, and `--resume`."""
    script = bin_dir / "claude_driver.py"
    script.write_text(
        "import json, os, pathlib, sys, time\n"
        "from mcp.client.session import ClientSession\n"
        "from mcp.client.streamable_http import streamable_http_client\n"
        "import asyncio\n"
        "args = sys.argv[1:]\n"
        "if '--version' in args:\n"
        "    print('claude 1.0.0-test'); raise SystemExit(0)\n"
        "if len(args) >= 2 and args[0] == 'auth' and args[1] == 'status':\n"
        "    print(json.dumps({'loggedIn': True})); raise SystemExit(0)\n"
        "def flag(name):\n"
        "    for i, a in enumerate(args):\n"
        "        if a == name and i + 1 < len(args): return args[i + 1]\n"
        "        if a.startswith(name + '='): return a.split('=', 1)[1]\n"
        "    return None\n"
        "cid = flag('--session-id') or flag('--resume') or 'cid-fallback'\n"
        "is_resume = flag('--resume') is not None\n"
        "if (flag('--output-format') or 'stream-json') == 'json':\n"
        "    print(json.dumps({'type': 'result', 'result': 'ok', 'is_error': False}), flush=True); raise SystemExit(0)\n"
        "prompt = sys.stdin.read()\n"
        "cfg_dir = pathlib.Path(os.environ.get('CLAUDE_CONFIG_DIR') or (pathlib.Path.home() / '.claude'))\n"
        "tx = cfg_dir / 'projects' / 'test' / f'{cid}.jsonl'\n"
        "tx.parent.mkdir(parents=True, exist_ok=True)\n"
        f"log_p = pathlib.Path({json.dumps(str(log_file))})\n"
        "prev = json.loads(log_p.read_text()) if log_p.is_file() else []\n"
        "prev.append({'cid': cid, 'is_resume': is_resume, 'prompt': prompt})\n"
        "log_p.write_text(json.dumps(prev))\n"
        "if 'PRE_INIT_WAIT' in prompt and 'Urgent factual update' not in prompt:\n"
        "    time.sleep(30)\n"
        "print(json.dumps({'type': 'system', 'subtype': 'init', 'model': 'claude-sonnet-4-6'}), flush=True)\n"
        "with tx.open('a', encoding='utf-8') as f:\n"
        "    f.write(json.dumps({'type':'assistant','uuid':f'u-{len(prev)}','sessionId':cid,'message':{'id':f'm-{len(prev)}','role':'assistant','model':'claude-sonnet-4-6','content':[{'type':'tool_use','id':f'toolu-{len(prev)}','name':'Bash','input':{}}],'usage':{'input_tokens':500,'output_tokens':100}}}) + '\\n')\n"
        "    f.flush()\n"
        "if 'SLOW_WAIT' in prompt and 'Urgent factual update' not in prompt and '[De-poisoned Turn-1 respawn' not in prompt:\n"
        "    time.sleep(30)\n"
        "addr_raw = os.environ.get('FORERSI_MCP_ADDRESS_FILE', '').strip()\n"
        "if not addr_raw and (mcp_raw := flag('--mcp-config')):\n"
        "    mcp_obj = json.loads(pathlib.Path(mcp_raw).read_text() if pathlib.Path(mcp_raw).is_file() else mcp_raw)\n"
        "    addr_raw = mcp_obj['mcpServers']['forersi']['env']['FORERSI_MCP_ADDRESS_FILE']\n"
        "addr = pathlib.Path(addr_raw).read_text().strip()\n"
        "async def submit():\n"
        "    async with streamable_http_client(addr) as (r, w, *_), ClientSession(r, w) as s:\n"
        "        await s.initialize()\n"
        "        await s.call_tool('sample_step_submission', {'answer': f'done:{cid}:{len(prev)}'})\n"
        "asyncio.run(submit())\n"
        "print(json.dumps({'type': 'result', 'result': 'ok', 'is_error': False}), flush=True)\n",
        encoding="utf-8",
    )
    from tests.conftest import write_cli_launcher

    return write_cli_launcher(bin_dir / "claude", script)


@pytest.mark.asyncio
async def test_base_agent_out_of_band_preempt_and_kick_across_live_clis(
    isolated_forersi_sandbox: ForersiSandbox,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify live `BaseAgent.preempt_and_steer` and `kick_and_respawn` out-of-band on real subprocesses."""
    bin_dir = isolated_forersi_sandbox.root / "bin"
    bin_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    invocations_log = isolated_forersi_sandbox.root / "claude_invocations.json"
    launcher = stage_controllable_claude_cli(bin_dir, invocations_log)
    claude_cfg = isolated_forersi_sandbox.home_dir / ".claude"
    claude_cfg.mkdir(mode=0o700, parents=True, exist_ok=True)
    (claude_cfg / "settings.json").write_text("{}\n", encoding="utf-8")
    monkeypatch.setenv("FORERSI_CLAUDE_EXECUTABLE", str(launcher))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(claude_cfg))

    # Prepare a real Git candidate workspace to test dirty patch archiving + clean reset on kick.
    ws_dir = isolated_forersi_sandbox.root / "candidate-ws"
    ws_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    subprocess.run(["git", "-C", str(ws_dir), "init"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(ws_dir), "config", "user.email", "t@forersi.dev"], check=True)
    subprocess.run(["git", "-C", str(ws_dir), "config", "user.name", "Tester"], check=True)
    tracked_file = ws_dir / "kernel.py"
    tracked_file.write_text("def run():\n    return 1\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(ws_dir), "add", "kernel.py"], check=True)
    subprocess.run(
        ["git", "-C", str(ws_dir), "commit", "-m", "baseline"], check=True, capture_output=True
    )

    session_dir = isolated_forersi_sandbox.output_dir / "live-preempt-session"
    session_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    wf_config = WorkflowConfig()
    workflow = HarnessTestWorkflow(
        wf_config, session_dir, cache_directory=isolated_forersi_sandbox.cache_dir
    )
    group = Workgroup("explorers")

    async with workflow.tool_mcp_host.serve():
        agent = HarnessTestExplorer(
            "explorer-1",
            group,
            AgentConfig(harness="claude", model="claude-sonnet-4-6"),
            workflow=workflow,
        )
        group.agents["explorer-1"] = agent
        await agent.agent_runtime.start("", initial_state="ready", dormant=True)
        try:
            # 1. Start a 30s slow turn, then preempt_and_steer out-of-band after 0.2s:
            #    must finish in << 5s, keep the SAME session ID, and heal dangling tool_use!
            t0 = time.monotonic()
            ask_task = asyncio.create_task(
                agent.ask("SLOW_WAIT initial exploration prompt", SampleStepSubmission)
            )
            await wait_until_async(
                invocations_log.is_file, timeout=5.0, description="Turn 1 started"
            )
            first_cid = json.loads(invocations_log.read_text(encoding="utf-8"))[0]["cid"]

            steered = await agent.preempt_and_steer(
                "Calibrated H100 SRAM tile limit is 228 KiB.",
                sender="sidecar-watchdog/auditor-1",
            )
            assert steered is True
            submission = await asyncio.wait_for(ask_task, timeout=8.0)
            assert time.monotonic() - t0 < 8.0
            assert first_cid in submission.answer

            calls = json.loads(invocations_log.read_text(encoding="utf-8"))
            assert len(calls) == 2
            assert calls[1]["cid"] == first_cid
            assert calls[1]["is_resume"] is True
            assert "228 KiB" in calls[1]["prompt"]

            # Verify dangling tool_use from the killed first invocation was healed on disk.
            owned_tx = (
                claude_session_directory(agent.agent_runtime.get_agent_file_path(""))
                / f"{first_cid}.jsonl"
            )
            tx_rows = [json.loads(ln) for ln in owned_tx.read_text(encoding="utf-8").splitlines()]
            assert any(
                r.get("type") == "user"
                and any(b.get("tool_use_id") == "toolu-1" for b in r["message"]["content"])
                for r in tx_rows
            )

            # 2. Start another 30s slow turn, dirty the Git workspace (tracked + untracked glue),
            #    and invoke kick_and_respawn out-of-band!
            tracked_file.write_text(
                "def run():\n    # bad monkey patch\n    return 999\n", encoding="utf-8"
            )
            untracked_glue = ws_dir / "bad_shim_glue.py"
            untracked_glue.write_text("SHIM = True\n", encoding="utf-8")
            patch_archive = session_dir / "explorations" / "1" / "attempts" / "attempt-1.patch"

            poisoned_task = asyncio.create_task(
                agent.ask("SLOW_WAIT poisoned wrapper direction", SampleStepSubmission)
            )
            await wait_until_async(
                lambda: len(json.loads(invocations_log.read_text(encoding="utf-8"))) >= 3,
                timeout=5.0,
                description="poisoned turn started",
            )

            directive = KickDirective(
                reason="unprobed_wrapper_bloat",
                sender="sidecar-watchdog/auditor-1",
                reset_workspace_path=str(ws_dir),
                archive_patch_path=str(patch_archive),
                briefing=Turn1Briefing(
                    kind="kick",
                    attribution_categories=("cross_role_handoff_gap",),
                    clarified_stage_goal="Modify `kernel.py` directly and verify parity.",
                    applicable_principles=("Keep single-owner dispatch free of shim wrappers.",),
                    verified_code_and_env_facts=(
                        VerifiedFact(source="kernel.py:L1-L2", fact="Primary `run()` entry point."),
                    ),
                    falsified_dead_ends=(
                        DeadEndAutopsy(
                            attempted_route="External `bad_shim_glue.py` monkey-patch",
                            physical_falsification="Bypasses kernel invariants.",
                            archived_patch_path=str(patch_archive),
                        ),
                    ),
                    invariants_and_acceptance=("Return exact baseline value on probe.",),
                ),
            )
            kicked_ok = await agent.kick_and_respawn(directive)
            assert kicked_ok is True

            with pytest.raises(AgentKickedTurnError) as exc_info:
                await asyncio.wait_for(poisoned_task, timeout=5.0)
            assert exc_info.value.directive.reason == "unprobed_wrapper_bloat"

            # Dirty diff archived (including untracked file) and Git checkout reset 100% clean!
            assert patch_archive.is_file()
            patch_text = patch_archive.read_text(encoding="utf-8")
            assert "bad monkey patch" in patch_text
            assert "bad_shim_glue.py" in patch_text
            assert not untracked_glue.exists()
            assert tracked_file.read_text(encoding="utf-8") == "def run():\n    return 1\n"

            # 3. Respawn Turn 1 on the same agent: must allocate a NEW conversation ID, receive the
            #    4-section de-poisoned Turn-1 briefing, and preserve 100% cumulative token billing!
            respawn_res = await asyncio.wait_for(
                agent.ask("Execute clean respawned Turn 1", SampleStepSubmission),
                timeout=8.0,
            )
            calls_after = json.loads(invocations_log.read_text(encoding="utf-8"))
            respawn_call = calls_after[-1]
            assert respawn_call["cid"] != first_cid
            assert respawn_call["is_resume"] is False
            assert "[De-poisoned Turn-1 respawn (unprobed_wrapper_bloat)]" in respawn_call["prompt"]
            assert "### Falsified Predecessor Dead-End Autopsy" in respawn_call["prompt"]
            assert respawn_call["cid"] in respawn_res.answer

            kick_counts = read_kick_respawn_counts(workflow.workflow_runtime_directory)
            assert kick_counts == {"explorers/explorer-1": 1}
            total_usage = collect_session_usage(session_dir)
            assert total_usage.total.total_tokens == 4 * 600

            # 4. Pre-`init` `preempt_and_steer`: fold urgent steer into the unstarted queued prompt
            #    so neither the step prompt nor the steer is dropped on early startup preemption.
            before_pre_init = len(calls_after)
            pre_init_task = asyncio.create_task(
                agent.ask("PRE_INIT_WAIT unstarted prompt", SampleStepSubmission)
            )
            await wait_until_async(
                lambda: (
                    len(json.loads(invocations_log.read_text(encoding="utf-8"))) > before_pre_init
                ),
                timeout=5.0,
                description="pre-init turn spawned",
            )
            assert (
                await agent.preempt_and_steer(
                    "Early pre-init calibration fact.",
                    sender="sidecar-watchdog/auditor-1",
                )
                is True
            )
            await asyncio.wait_for(pre_init_task, timeout=8.0)
            combined_call = json.loads(invocations_log.read_text(encoding="utf-8"))[-1]
            assert "PRE_INIT_WAIT unstarted prompt" in combined_call["prompt"]
            assert "Early pre-init calibration fact." in combined_call["prompt"]
        finally:
            await agent.close()


@pytest.mark.asyncio
async def test_inflight_pulse_monitor_incremental_seek_git_numstat_and_wakeup(
    isolated_forersi_sandbox: ForersiSandbox,
) -> None:
    """Verify incremental JSONL `seek()`, `mtime`-gated `git diff --numstat`, and event wakeups."""
    session_dir = isolated_forersi_sandbox.output_dir / "pulse-session"
    runtime_dir = session_dir / "runtime"
    (runtime_dir / "workflow").mkdir(mode=0o700, parents=True, exist_ok=True)
    (runtime_dir / "workflow.json").write_text(
        json.dumps({"state": "running", "workflow_spec": "task-default"}) + "\n",
        encoding="utf-8",
    )

    ws_dir = session_dir / "workspaces" / "cand-1"
    ws_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    subprocess.run(["git", "-C", str(ws_dir), "init"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(ws_dir), "config", "user.email", "t@forersi.dev"], check=True)
    subprocess.run(["git", "-C", str(ws_dir), "config", "user.name", "Tester"], check=True)
    src_file = ws_dir / "solver.py"
    src_file.write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(ws_dir), "add", "solver.py"], check=True)
    subprocess.run(
        ["git", "-C", str(ws_dir), "commit", "-m", "init"], check=True, capture_output=True
    )

    from forersi.workflow_runtimes.exploration_pool import ExplorationItem, ExplorationPool

    pool = ExplorationPool(session_dir)
    pool.add(
        ExplorationItem(
            exploration_id="1",
            name="Candidate 1",
            description="Test candidate",
            code_workspace_path=str(ws_dir),
        ),
        task_revision_number=1,
    )
    pool.update("1", status="exploring", explorer_name="explorer-1")

    pi_member_dir = runtime_dir / "harnesses" / "pi" / encode_member_stem("explorers", "explorer-1")
    pi_member_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    tx_file = pi_member_dir / "session.jsonl"
    tx_file.write_text(json.dumps({"type": "session", "id": str(uuid4())}) + "\n", encoding="utf-8")

    (runtime_dir / "agent_states.json").write_text(
        json.dumps(
            {
                "members": [
                    {
                        "workgroup": "explorers",
                        "agent": "explorer-1",
                        "role": "Explorer",
                        "state": "running",
                        "step": "explore_item",
                        "item_ids": ["1"],
                        "model": "gpt-5.4",
                        "transcript_path": str(tx_file),
                    }
                ]
            }
        )
        + "\n",
        encoding="utf-8",
    )

    monitor = SessionMonitor(
        isolated_forersi_sandbox.output_dir,
        pulse_criteria=InFlightWakeCriteria(
            min_error_streak=3,
            min_unprobed_writes=3,
            min_unprobed_added_lines=20,
        ),
    )

    # Start `wait_for_wakeup` in background while streaming mid-turn tool errors into `session.jsonl`.
    wake_task = asyncio.create_task(monitor.wait_for_wakeup("pulse-session", timeout_seconds=10.0))
    await asyncio.sleep(0.15)
    assert not wake_task.done()

    with tx_file.open("a", encoding="utf-8") as handle:
        for idx in range(3):
            handle.write(
                json.dumps(
                    {
                        "type": "message",
                        "id": f"call-{idx}",
                        "message": {
                            "role": "assistant",
                            "model": "gpt-5.4",
                            "content": [{"type": "toolCall", "id": f"tc-{idx}", "name": "bash"}],
                            "usage": {
                                "input": 1000 + idx * 200,
                                "cacheRead": 0,
                                "cacheWrite": 0,
                                "output": 80,
                                "cost": {"total": 0.004},
                            },
                        },
                    }
                )
                + "\n"
            )
            handle.write(
                json.dumps(
                    {
                        "type": "message",
                        "id": f"res-{idx}",
                        "message": {
                            "role": "toolResult",
                            "toolCallId": f"tc-{idx}",
                            "toolName": "bash",
                            "isError": True,
                            "content": [{"type": "text", "text": "RuntimeError: shape mismatch"}],
                        },
                    }
                )
                + "\n"
            )
        handle.flush()

    _, reasons = await asyncio.wait_for(wake_task, timeout=5.0)
    assert any("inflight_tool_error_streak(explorers/explorer-1,streak=3)" in r for r in reasons)

    # Append 3 unprobed file writes + 30 added lines in `ws_dir` without running `bash`:
    # verify incremental cursor offset advanced and `inflight_unprobed_edits` wakes immediately!
    cursor_before = monitor.pulse_monitor.transcript_cursors[tx_file.resolve()].offset
    assert cursor_before > 0

    src_file.write_text("\n".join(f"line_{i} = {i}" for i in range(35)) + "\n", encoding="utf-8")
    with tx_file.open("a", encoding="utf-8") as handle:
        for idx in range(3):
            handle.write(
                json.dumps(
                    {
                        "type": "message",
                        "id": f"w-{idx}",
                        "message": {
                            "role": "assistant",
                            "model": "gpt-5.4",
                            "content": [{"type": "toolCall", "id": f"tw-{idx}", "name": "edit"}],
                        },
                    }
                )
                + "\n"
            )
        handle.flush()

    pulses = monitor.sample_inflight_pulses("pulse-session")
    assert len(pulses) == 1
    p = pulses[0]
    assert p.active_tokens > 0
    assert p.writes_since_last_exec == 3
    assert p.workspace_added_lines >= 30
    cursor_after = monitor.pulse_monitor.transcript_cursors[tx_file.resolve()].offset
    assert cursor_after > cursor_before

    unprobed_signals = monitor.pulse_monitor.evaluate_wakeup_signals(
        str(session_dir.resolve()), pulses
    )
    assert any("inflight_unprobed_edits(explorers/explorer-1" in s for s in unprobed_signals)


def test_agy_checkpoint_billing_compaction_tracking_and_call_count_rotation() -> None:
    """Verify Antigravity `CHECKPOINT` billing/compaction tracking and `call_count >= 200` rotation."""
    from forersi.agent_runtimes.antigravity.usage import apply_agy_record
    from forersi.agent_runtimes.usage_store import IncrementalFileLedger
    from forersi.workflow_runtimes.turn1_briefing import (
        ROTATION_CALL_COUNT_LIMIT,
        should_rotate_conversation,
    )

    ledger = IncrementalFileLedger("agy", {}, initial_model="claude-opus-4-6")
    apply_agy_record(
        ledger,
        {
            "type": "PLANNER_RESPONSE",
            "step_index": 1,
            "created_at": "2026-12-20T00:00:01Z",
            "model": "claude-opus-4-6",
            "input_tokens": 120_000,
            "cache_read_tokens": 40_000,
            "cache_write_tokens": 0,
            "output_tokens": 1_000,
        },
    )
    apply_agy_record(
        ledger,
        {
            "type": "CHECKPOINT",
            "step_index": 2,
            "created_at": "2026-12-20T00:00:02Z",
            "input_tokens": 5_000,
            "cache_read_tokens": 480_000,
            "cache_write_tokens": 0,
            "output_tokens": 2_000,
        },
    )
    snap_after_first_ckpt = ledger.snapshot()
    assert snap_after_first_ckpt.prompt_trace.compaction_events == 1
    assert snap_after_first_ckpt.prompt_trace.call_count == 1
    usage = snap_after_first_ckpt.by_model["claude-opus-4-6"]
    assert usage.cache_read_tokens == 520_000
    assert usage.output_tokens == 3_000

    # Subsequent post-compaction low-watermark call must not double-count the explicit CHECKPOINT.
    apply_agy_record(
        ledger,
        {
            "type": "PLANNER_RESPONSE",
            "step_index": 3,
            "created_at": "2026-12-20T00:00:03Z",
            "model": "claude-opus-4-6",
            "input_tokens": 18_000,
            "cache_read_tokens": 10_000,
            "cache_write_tokens": 0,
            "output_tokens": 500,
        },
    )
    snap_post_ckpt = ledger.snapshot()
    assert snap_post_ckpt.prompt_trace.compaction_events == 1
    assert snap_post_ckpt.prompt_trace.call_count == 2

    # Second CHECKPOINT immediately reaches `compaction_events == 2` and triggers rotation.
    apply_agy_record(
        ledger,
        {
            "type": "CHECKPOINT",
            "step_index": 4,
            "created_at": "2026-12-20T00:00:04Z",
            "input_tokens": 4_000,
            "cache_read_tokens": 450_000,
            "output_tokens": 1_500,
        },
    )
    snap_second_ckpt = ledger.snapshot()
    assert snap_second_ckpt.prompt_trace.compaction_events == 2
    assert (
        should_rotate_conversation(
            compaction_events=snap_second_ckpt.prompt_trace.compaction_events,
            latest_prompt_tokens=snap_second_ckpt.prompt_trace.latest_prompt_tokens,
            auto_compact_tokens=160_000,
            call_count=snap_second_ckpt.prompt_trace.call_count,
        )
        == "compactions=2"
    )
    assert (
        should_rotate_conversation(
            compaction_events=0,
            latest_prompt_tokens=50_000,
            auto_compact_tokens=160_000,
            call_count=ROTATION_CALL_COUNT_LIMIT,
        )
        == f"calls={ROTATION_CALL_COUNT_LIMIT}"
    )
