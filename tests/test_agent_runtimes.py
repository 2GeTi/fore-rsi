# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""End-to-end contract tests for `agent_runtimes/`, loopback MCP routing, and live CLI preemption."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
from collections.abc import Generator
from contextlib import contextmanager
from inspect import signature
from pathlib import Path
from uuid import uuid4

import psutil
import pytest
from mcp.client.session import ClientSession
from mcp.client.streamable_http import streamable_http_client
from pydantic import BaseModel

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
    prepare_claude_session,
)
from forersi.agent_runtimes.claude_code.record_file import (
    session_directory as claude_session_directory,
)
from forersi.agent_runtimes.claude_code.runtime import ClaudeCodeAgentRuntime
from forersi.agent_runtimes.codex.runtime import CodexAgentRuntime
from forersi.agent_runtimes.codex.threads import CodexThread
from forersi.agent_runtimes.pane_activation import get_pane_activation_manager
from forersi.agent_runtimes.pi.runtime import PiAgentRuntime
from forersi.agent_runtimes.saved_transcript import format_dormant_member_transcript
from forersi.agent_runtimes.tool_mcp import ToolMcpHost, create_tool_mcp, register_agent_tool
from forersi.agent_runtimes.usage import collect_session_usage
from forersi.agent_runtimes.usage_store import encode_member_stem
from forersi.config import AgentConfig, WorkflowConfig
from forersi.utils.process import BACKGROUND_PROCESS_FLAGS, terminate_process_tree
from forersi.workflow_runtimes.base_agent import AgentKickedTurnError, BaseAgent
from forersi.workflow_runtimes.base_workflow import BaseWorkflow
from forersi.workflow_runtimes.turn1_briefing import (
    DeadEndAutopsy,
    KickDirective,
    Turn1Briefing,
    VerifiedFact,
    read_kick_respawn_counts,
)
from forersi.workflow_runtimes.workgroup import Workgroup

from .conftest import ForersiSandbox, wait_until_async, write_cli_launcher

__all__ = [
    "test_agent_runtime_entrypoints_and_agy_launcher_staging",
    "test_base_agent_out_of_band_preempt_and_kick_across_live_clis",
    "test_four_harnesses_kick_and_respawn_lossless_billing_and_dormant_views",
    "test_loopback_tool_mcp_host_publish_invoke_and_unpublish",
    "test_terminate_process_tree_reaps_grandchild_subprocesses",
]


class SampleStepSubmission(BaseModel):
    """Structured MCP submission schema used to verify live `BaseAgent` preemption and kick."""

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
            streamable_http_client(url) as (read_stream, write_stream, *_),
            ClientSession(read_stream, write_stream) as client,
        ):
            await asyncio.wait_for(client.initialize(), timeout=5.0)
            listed = await asyncio.wait_for(client.list_tools(), timeout=5.0)
            tool_names = [tool.name for tool in listed.tools]
            assert tool_names == ["record_score"]
            tool_schema = getattr(listed.tools[0], "input_schema", None) or getattr(
                listed.tools[0], "inputSchema", {}
            )
            assert "secret_store" not in json.dumps(tool_schema)

            result = await asyncio.wait_for(
                client.call_tool("record_score", {"label": "node-1", "score": 42}),
                timeout=5.0,
            )
            assert bool(getattr(result, "is_error", getattr(result, "isError", False))) is False
            assert recorded == [("node-1", 42)]

        await host.unpublish(mcp_server)
        addr_file.unlink(missing_ok=True)
        assert not addr_file.exists()


@pytest.mark.asyncio
async def test_terminate_process_tree_reaps_grandchild_subprocesses(
    isolated_forersi_sandbox: ForersiSandbox,
) -> None:
    """Reap both a leader subprocess and its spawned grandchild tool process within `< 2.5s`."""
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

    summary = collect_session_usage(session_dir)
    by_agent = {member.agent: member for member in summary.members}
    assert by_agent["explorer-1"].usage.total_tokens == 7_200
    assert by_agent["explorer-1"].usage.cost_usd == pytest.approx(0.06)
    assert by_agent["explorer-2"].usage.total_tokens == 10_800
    assert by_agent["explorer-2"].usage.cost_usd > 0.0
    assert by_agent["explorer-3"].usage.total_tokens == 5_400
    assert by_agent["explorer-3"].usage.cost_usd > 0.0
    assert by_agent["explorer-4"].usage.total_tokens == 9_000
    assert by_agent["explorer-4"].usage.cost_usd > 0.0
    assert summary.total.total_tokens == 7_200 + 10_800 + 5_400 + 9_000

    for idx, expected_phrase in enumerate(
        ("Pi attempt 3", "Claude attempt 3", "Codex attempt 3", "AGY attempt 3"),
        start=1,
    ):
        dormant_text = format_dormant_member_transcript(session_dir, "explorers", f"explorer-{idx}")
        assert expected_phrase in dormant_text


@pytest.mark.asyncio
async def test_base_agent_out_of_band_preempt_and_kick_across_live_clis(
    isolated_forersi_sandbox: ForersiSandbox,
) -> None:
    """Verify live `BaseAgent.preempt_and_steer` and `kick_and_respawn` out-of-band on real subprocesses."""
    bin_dir = isolated_forersi_sandbox.root / "bin"
    bin_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    invocations_log = isolated_forersi_sandbox.root / "claude_invocations.json"
    launcher = stage_controllable_claude_cli(bin_dir, invocations_log)
    claude_cfg = isolated_forersi_sandbox.home_dir / ".claude"
    claude_cfg.mkdir(mode=0o700, parents=True, exist_ok=True)
    (claude_cfg / "settings.json").write_text("{}\n", encoding="utf-8")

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
    workflow = HarnessTestWorkflow(
        WorkflowConfig(), session_dir, cache_directory=isolated_forersi_sandbox.cache_dir
    )
    group = Workgroup("explorers")

    with scoped_environment(
        FORERSI_CLAUDE_EXECUTABLE=str(launcher),
        CLAUDE_CONFIG_DIR=str(claude_cfg),
    ):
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

                owned_tx = (
                    claude_session_directory(agent.agent_runtime.get_agent_file_path(""))
                    / f"{first_cid}.jsonl"
                )
                tx_rows = [
                    json.loads(line) for line in owned_tx.read_text(encoding="utf-8").splitlines()
                ]
                assert any(
                    row.get("type") == "user"
                    and any(
                        block.get("tool_use_id") == "toolu-1" for block in row["message"]["content"]
                    )
                    for row in tx_rows
                )

                tracked_file.write_text(
                    "def run():\n    # bad wrapper\n    return 999\n", encoding="utf-8"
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
                        applicable_principles=(
                            "Keep single-owner dispatch free of shim wrappers.",
                        ),
                        verified_code_and_env_facts=(
                            VerifiedFact(
                                source="kernel.py:L1-L2", fact="Primary `run()` entry point."
                            ),
                        ),
                        falsified_dead_ends=(
                            DeadEndAutopsy(
                                attempted_route="External `bad_shim_glue.py` wrapper",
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

                assert patch_archive.is_file()
                patch_text = patch_archive.read_text(encoding="utf-8")
                assert "bad wrapper" in patch_text
                assert "bad_shim_glue.py" in patch_text
                assert not untracked_glue.exists()
                assert tracked_file.read_text(encoding="utf-8") == "def run():\n    return 1\n"

                respawn_res = await asyncio.wait_for(
                    agent.ask("Execute clean respawned Turn 1", SampleStepSubmission),
                    timeout=8.0,
                )
                calls_after = json.loads(invocations_log.read_text(encoding="utf-8"))
                respawn_call = calls_after[-1]
                assert respawn_call["cid"] != first_cid
                assert respawn_call["is_resume"] is False
                assert (
                    "[De-poisoned Turn-1 respawn (unprobed_wrapper_bloat)]"
                    in respawn_call["prompt"]
                )
                assert "### Falsified Predecessor Dead-End Autopsy" in respawn_call["prompt"]
                assert respawn_call["cid"] in respawn_res.answer

                kick_counts = read_kick_respawn_counts(workflow.workflow_runtime_directory)
                assert kick_counts == {"explorers/explorer-1": 1}
                total_usage = collect_session_usage(session_dir)
                assert total_usage.total.total_tokens == 4 * 600

                before_pre_init = len(calls_after)
                pre_init_task = asyncio.create_task(
                    agent.ask("PRE_INIT_WAIT unstarted prompt", SampleStepSubmission)
                )
                await wait_until_async(
                    lambda: (
                        len(json.loads(invocations_log.read_text(encoding="utf-8")))
                        > before_pre_init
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


@contextmanager
def scoped_environment(**overrides: str) -> Generator[None]:
    """Temporarily set environment `overrides` and restore prior values unconditionally."""
    previous = {key: os.environ.get(key) for key in overrides}
    os.environ.update(overrides)
    try:
        yield
    finally:
        for key, prior_val in previous.items():
            if prior_val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = prior_val


def stage_controllable_claude_cli(bin_dir: Path, log_file: Path) -> Path:
    """Create a local `claude` CLI script supporting slow turns, MCP submission, and `--resume`."""
    script = bin_dir / "claude_driver.py"
    script.write_text(
        "import asyncio, json, os, pathlib, sys, time\n"
        "from mcp.client.session import ClientSession\n"
        "from mcp.client.streamable_http import streamable_http_client\n"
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
    return write_cli_launcher(bin_dir / "claude", script)
