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
from inspect import signature
from pathlib import Path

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
from forersi.agent_runtimes.claude_code.record_file import (
    session_directory as claude_session_directory,
)
from forersi.agent_runtimes.tools.tool_mcp import ToolMcpHost, create_tool_mcp, register_agent_tool
from forersi.agent_runtimes.usage.saved_transcript import format_dormant_member_transcript
from forersi.agent_runtimes.usage.summary import collect_session_usage
from forersi.config import AgentConfig, WorkflowConfig
from forersi.utils.paths import write_private_text
from forersi.utils.process import (
    BACKGROUND_PROCESS_FLAGS,
    is_pid_alive,
    terminate_process_tree,
)
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.base_workflow import BaseWorkflow
from forersi.workflow_runtimes.handoffs.briefing import (
    DeadEndAutopsy,
    KickDirective,
    Turn1Briefing,
    VerifiedFact,
    read_kick_respawn_counts,
)
from forersi.workflow_runtimes.handoffs.turn_errors import AgentKickedTurnError
from forersi.workflow_runtimes.workgroup import Workgroup

from .conftest import ForersiSandbox, scoped_environment, wait_until_async, write_cli_launcher

__all__ = [
    "test_agent_runtime_entrypoints_and_agy_launcher_staging",
    "test_base_agent_out_of_band_preempt_and_kick_across_live_clis",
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
        "from forersi.utils.paths import write_private_text\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])\n"
        f"write_private_text(pathlib.Path({json.dumps(str(grandchild_pid_file))}), str(child.pid))\n"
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
        lambda: not is_pid_alive(grandchild_pid),
        timeout=2.0,
        description="grandchild reaped",
    )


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
                    sender="sidecar-watchdog/watchdog-1",
                )
                assert steered is True
                submission = await asyncio.wait_for(ask_task, timeout=8.0)
                assert time.monotonic() - t0 < 8.0
                assert first_cid in submission.answer

                calls = json.loads(invocations_log.read_text(encoding="utf-8"))
                assert len(calls) == 2
                assert calls[1]["cid"] == first_cid
                assert calls[1]["pid"] == calls[0]["pid"]
                assert calls[1]["interrupted_prior"] is True
                assert calls[1]["prompt"].startswith("Calibrated H100 SRAM tile limit is 228 KiB.")
                assert "sidecar-watchdog/watchdog-1:" not in calls[1]["prompt"]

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
                    sender="sidecar-watchdog/watchdog-1",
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
                assert respawn_call["pid"] != calls[0]["pid"]
                assert respawn_call["is_resume"] is False
                assert (
                    "Fresh restart after a mid-turn reset (unprobed_wrapper_bloat):"
                    in respawn_call["prompt"]
                )
                assert "[De-poisoned Turn-1 respawn" not in respawn_call["prompt"]
                assert "### Falsified Predecessor Dead-End Autopsy" in respawn_call["prompt"]
                assert respawn_call["cid"] in respawn_res.answer

                kick_counts = read_kick_respawn_counts(workflow.workflow_runtime_directory)
                assert kick_counts == {"explorers/explorer-1": 1}
                total_usage = collect_session_usage(session_dir)
                assert total_usage.total.total_tokens == 4 * 600
                dormant_view = format_dormant_member_transcript(
                    session_dir, "explorers", "explorer-1"
                )
                assert "Bash" in dormant_view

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
                        sender="sidecar-watchdog/watchdog-1",
                    )
                    is True
                )
                await asyncio.wait_for(pre_init_task, timeout=8.0)
                combined_call = json.loads(invocations_log.read_text(encoding="utf-8"))[-1]
                assert "PRE_INIT_WAIT unstarted prompt" in combined_call["prompt"]
                assert "Early pre-init calibration fact." in combined_call["prompt"]
            finally:
                await agent.close()


def stage_controllable_claude_cli(bin_dir: Path, log_file: Path) -> Path:
    """Create a local persistent `claude --input-format stream-json` CLI supporting `interrupt` and MCP."""
    script = bin_dir / "claude_driver.py"
    write_private_text(
        script,
        "import asyncio, json, os, pathlib, queue, sys, threading\n"
        "from mcp.client.session import ClientSession\n"
        "from mcp.client.streamable_http import streamable_http_client\n"
        "from forersi.utils.paths import write_private_text\n"
        "args = sys.argv[1:]\n"
        "if '--version' in args:\n"
        "    print('claude 2.1.358-test'); raise SystemExit(0)\n"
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
        "assert flag('--input-format') == 'stream-json', args\n"
        "cfg_dir = pathlib.Path(os.environ.get('CLAUDE_CONFIG_DIR') or (pathlib.Path.home() / '.claude'))\n"
        "tx = cfg_dir / 'projects' / 'test' / f'{cid}.jsonl'\n"
        "tx.parent.mkdir(parents=True, exist_ok=True)\n"
        f"log_p = pathlib.Path({json.dumps(str(log_file))})\n"
        "addr_raw = os.environ.get('FORERSI_MCP_ADDRESS_FILE', '').strip()\n"
        "if not addr_raw and (mcp_raw := flag('--mcp-config')):\n"
        "    mcp_obj = json.loads(pathlib.Path(mcp_raw).read_text(encoding='utf-8') if pathlib.Path(mcp_raw).is_file() else mcp_raw)\n"
        "    addr_raw = mcp_obj['mcpServers']['forersi']['env']['FORERSI_MCP_ADDRESS_FILE']\n"
        "user_q: queue.Queue = queue.Queue()\n"
        "interrupt_q: queue.Queue = queue.Queue()\n"
        "interrupt_ev = threading.Event()\n"
        "def reader() -> None:\n"
        "    for raw in sys.stdin:\n"
        "        line = raw.strip()\n"
        "        if not line:\n"
        "            continue\n"
        "        try:\n"
        "            frame = json.loads(line)\n"
        "        except ValueError:\n"
        "            continue\n"
        "        if not isinstance(frame, dict):\n"
        "            continue\n"
        "        ftype = frame.get('type')\n"
        "        if ftype == 'control_request':\n"
        "            req = frame.get('request') or {}\n"
        "            if req.get('subtype') == 'interrupt':\n"
        "                interrupt_q.put(str(frame.get('request_id') or ''))\n"
        "                interrupt_ev.set()\n"
        "            continue\n"
        "        if ftype == 'user':\n"
        "            msg = frame.get('message') or {}\n"
        "            content = msg.get('content', '')\n"
        "            text = content if isinstance(content, str) else ''.join(b.get('text', '') for b in content if isinstance(b, dict))\n"
        "            user_q.put(text)\n"
        "    user_q.put(None)\n"
        "    interrupt_ev.set()\n"
        "threading.Thread(target=reader, daemon=True).start()\n"
        "async def submit(call_count: int) -> None:\n"
        "    addr = pathlib.Path(addr_raw).read_text(encoding='utf-8').strip()\n"
        "    async with streamable_http_client(addr) as (r, w, *_), ClientSession(r, w) as s:\n"
        "        await s.initialize()\n"
        "        await s.call_tool('sample_step_submission', {'answer': f'done:{cid}:{call_count}'})\n"
        "def drain_interrupt_ack() -> None:\n"
        "    while True:\n"
        "        try:\n"
        "            req_id = interrupt_q.get_nowait()\n"
        "        except queue.Empty:\n"
        "            break\n"
        "        print(json.dumps({'type': 'control_response', 'response': {'subtype': 'success', 'request_id': req_id, 'response': {'still_queued': []}}}), flush=True)\n"
        "init_sent = False\n"
        "interrupted_prior = False\n"
        "while True:\n"
        "    prompt = user_q.get()\n"
        "    if prompt is None:\n"
        "        break\n"
        "    interrupt_ev.clear()\n"
        "    drain_interrupt_ack()\n"
        "    prev = json.loads(log_p.read_text(encoding='utf-8')) if log_p.is_file() else []\n"
        "    prev.append({'cid': cid, 'pid': os.getpid(), 'is_resume': is_resume, 'interrupted_prior': interrupted_prior, 'prompt': prompt})\n"
        "    call_idx = len(prev)\n"
        "    if 'PRE_INIT_WAIT' in prompt and 'Early pre-init calibration fact.' not in prompt:\n"
        "        write_private_text(log_p, json.dumps(prev))\n"
        "        if interrupt_ev.wait(30.0):\n"
        "            drain_interrupt_ack()\n"
        "            print(json.dumps({'type': 'result', 'subtype': 'error_during_execution', 'is_error': True, 'result': 'Interrupted'}), flush=True)\n"
        "            interrupted_prior = True\n"
        "            continue\n"
        "    if not init_sent:\n"
        "        print(json.dumps({'type': 'system', 'subtype': 'init', 'model': 'claude-sonnet-4-6'}), flush=True)\n"
        "        init_sent = True\n"
        "    tool_id = f'toolu-{call_idx}'\n"
        "    assistant_row = {'type':'assistant','uuid':f'u-{call_idx}','sessionId':cid,'message':{'id':f'm-{call_idx}','role':'assistant','model':'claude-sonnet-4-6','content':[{'type':'tool_use','id':tool_id,'name':'Bash','input':{}}],'usage':{'input_tokens':500,'output_tokens':100}}}\n"
        "    with tx.open('a', encoding='utf-8') as f:\n"
        "        f.write(json.dumps(assistant_row) + '\\n')\n"
        "        f.flush()\n"
        "    print(json.dumps({'type': 'assistant', 'message': assistant_row['message']}), flush=True)\n"
        "    write_private_text(log_p, json.dumps(prev))\n"
        "    if 'SLOW_WAIT' in prompt and '228 KiB' not in prompt and 'Fresh restart after a mid-turn reset' not in prompt:\n"
        "        if interrupt_ev.wait(30.0):\n"
        "            if not interrupt_q.empty():\n"
        "                with tx.open('a', encoding='utf-8') as f:\n"
        "                    f.write(json.dumps({'type': 'user', 'uuid': f'tr-{call_idx}', 'sessionId': cid, 'message': {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': tool_id, 'is_error': True, 'content': 'Interrupted by user'}]}}) + '\\n')\n"
        "                    f.flush()\n"
        "                drain_interrupt_ack()\n"
        "                print(json.dumps({'type': 'result', 'subtype': 'error_during_execution', 'is_error': True, 'result': 'Interrupted'}), flush=True)\n"
        "                interrupted_prior = True\n"
        "                continue\n"
        "            break\n"
        "    asyncio.run(submit(call_idx))\n"
        "    print(json.dumps({'type': 'result', 'result': 'ok', 'is_error': False}), flush=True)\n"
        "    interrupted_prior = False\n",
    )
    return write_cli_launcher(bin_dir / "claude", script)
