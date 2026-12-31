# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""End-to-end lifecycle tests for built-in workflows, sidecars, `--reference`, and `.workflow-switch`."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from jinja2 import TemplateError
from mcp.server.mcpserver.exceptions import ToolError

import forersi
from forersi.config import AgentConfig, WorkflowConfig
from forersi.reporting.activity_lanes import extract_session_activity_timeline
from forersi.reporting.exploration_map import write_exploration_map
from forersi.reporting.frontier_lineage import rank_mature_frontier_nodes
from forersi.sessions.portability import rebase_relocated_session_directory
from forersi.ui.tui.work_progress.panels.node_tabs import clean_inline_record_markdown
from forersi.utils.paths import write_private_text
from forersi.utils.process import BACKGROUND_PROCESS_FLAGS
from forersi.workflow_runtimes import WorkflowRunner
from forersi.workflow_runtimes.evaluation.report import ExperimentMetricResult, MetricTarget
from forersi.workflow_runtimes.exploration_pool import (
    ExplorationItem,
    ExplorationPool,
)
from forersi.workflow_runtimes.exploration_pool.task import read_task_active_windows
from forersi.workflow_runtimes.knowledge.store import validate_knowledge_tree
from forersi.workflow_runtimes.lead_checker_workflow import load_pool_checkpoint
from forersi.workflow_runtimes.loader import (
    archive_prior_session_workflow,
    copy_workflow_tree,
    discover_builtin_workflows,
    load_workflow_class_from_directory,
)
from forersi.workflow_runtimes.monitoring.activity_log import read_activity_records
from forersi.workflow_runtimes.monitoring.session_snapshot import (
    build_status_header,
    collect_session_telemetry_metrics,
)
from forersi.workflow_runtimes.workspaces.patches import archive_retired_workspace
from forersi.workflows.rsi.default.supervision_loop import compute_remaining_sleep_seconds
from forersi.workflows.rsi.default.tools import (
    SupervisorAgent,
    validate_candidate_workflow_directory,
)
from forersi.workflows.sidecar.watchdog.checkpoint import SidecarWatchdogCheckpoint

from .conftest import ForersiSandbox, write_cli_launcher
from .test_stores_and_git_lineage import build_sample_submission, init_git_repo

__all__ = [
    "test_custom_workflow_overlay_hot_switch_rollback_and_rsi_first_lap",
    "test_reference_frontier_adoption_and_sidecar_knowledge_curation",
    "test_task_default_full_lifecycle_with_attached_checker_and_watchdog",
]

VALID_KNOWLEDGE_NOTE_BODY = (
    "# Shared-Memory Tiled Epilogue Fusion Raises SM80 c16 Throughput\n\n"
    "Fusing producer-consumer tiles into shared memory eliminates redundant global HBM round-trips "
    "on c16 workloads, reaching 168.0 tok/s (+68% over the 100.0 tok/s baseline) while preserving "
    "fp16 numerical parity.\n\n"
    "## Motivation\n"
    "On batch-16 fp16 workloads, unfused elementwise bias and activation epilogues write full "
    "intermediate tensors back to global HBM before re-reading them in a second kernel launch.\n\n"
    "## Applicability\n"
    "Applies to bandwidth-bound producer-consumer epilogues at concurrency c16 where tile working "
    "sets fit within 48 KB of CTA shared memory.\n\n"
    "## Principles and Analysis\n"
    "Keeping epilogue reductions inside CTA shared memory cuts global memory traffic by 42% and "
    "bounds DRAM bytes per token strictly to primary weight reads and final output writes.\n\n"
    "## Method and Implementation\n"
    "```python\n"
    "def select_epilogue_tile(shared_kb: int) -> int:\n"
    "    return 64 if shared_kb >= 48 else 32\n\n"
    "assert select_epilogue_tile(48) == 64\n"
    "```\n\n"
    "## Experimental Setup\n"
    "Evaluated on c16 fp16 kernel benchmark (`eval_kernel.py`) against the unmodified 100.0 tok/s "
    "unfused baseline on local test unit gpu0 [1].\n\n"
    "## Results and Boundaries\n"
    "Reaches 168.0 tok/s on c16 [1]; register pressure rises above tile size 128 and reduces occupancy.\n\n"
    "## Pitfalls and Troubleshooting\n"
    "Missing `__syncthreads()` before shared-memory epilogue reads races warp 0 against tail warps.\n\n"
    "## Related Work\n"
    "Complements CUTLASS EpilogueVisitorTree fusion patterns for dense GEMM epilogues.\n\n"
    "## References\n"
    "- [1] Session node #1 raw benchmark artifacts (`artifacts/eval.json`).\n"
)


def stage_zero_api_claude_workflow_driver(bin_dir: Path, sess_dir: Path) -> Path:
    """Write a deterministic local zero-API `claude` CLI driving all `TaskDefaultWorkflow` roles over MCP."""
    bin_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    driver_script = bin_dir / "claude_workflow_driver.py"
    write_private_text(
        driver_script,
        "import asyncio, json, os, pathlib, re, subprocess, sys, time\n"
        "from mcp.client.session import ClientSession\n"
        "from mcp.client.streamable_http import streamable_http_client\n"
        "from forersi.workflow_runtimes.exploration_pool import ExplorationPool\n\n"
        f"SESS_DIR = pathlib.Path({json.dumps(str(sess_dir))})\n"
        f"KB_BODY = {json.dumps(VALID_KNOWLEDGE_NOTE_BODY)}\n"
        "args = sys.argv[1:]\n"
        "if '--version' in args:\n"
        "    print('claude 1.0.0-e2e'); raise SystemExit(0)\n"
        "if len(args) >= 2 and args[0] == 'auth' and args[1] == 'status':\n"
        "    print(json.dumps({'loggedIn': True})); raise SystemExit(0)\n\n"
        "def flag(name):\n"
        "    for i, a in enumerate(args):\n"
        "        if a == name and i + 1 < len(args): return args[i + 1]\n"
        "        if a.startswith(name + '='): return a.split('=', 1)[1]\n"
        "    return None\n\n"
        "cid = flag('--session-id') or flag('--resume') or 'cid-e2e'\n"
        "if (flag('--output-format') or 'stream-json') == 'json':\n"
        "    print(json.dumps({'type': 'result', 'result': 'ok', 'is_error': False}), flush=True)\n"
        "    raise SystemExit(0)\n\n"
        "prompt = sys.stdin.read()\n"
        "cfg_dir = pathlib.Path(os.environ.get('CLAUDE_CONFIG_DIR') or (pathlib.Path.home() / '.claude'))\n"
        "tx = cfg_dir / 'projects' / 'e2e' / f'{cid}.jsonl'\n"
        "tx.parent.mkdir(parents=True, exist_ok=True)\n"
        "print(json.dumps({'type': 'system', 'subtype': 'init', 'model': 'claude-sonnet-4-6'}), flush=True)\n"
        "with tx.open('a', encoding='utf-8') as f:\n"
        "    f.write(json.dumps({\n"
        "        'type': 'assistant', 'uuid': f'u-{time.time_ns()}', 'sessionId': cid,\n"
        "        'message': {'id': f'm-{time.time_ns()}', 'role': 'assistant', 'model': 'claude-sonnet-4-6',\n"
        "                    'content': [{'type': 'text', 'text': 'turn ok'}],\n"
        "                    'usage': {'input_tokens': 400, 'output_tokens': 80}},\n"
        "    }) + '\\n')\n\n"
        "addr_raw = os.environ.get('FORERSI_MCP_ADDRESS_FILE', '').strip()\n"
        "if not addr_raw and (mcp_raw := flag('--mcp-config')):\n"
        "    mcp_obj = json.loads(pathlib.Path(mcp_raw).read_text(encoding='utf-8') if pathlib.Path(mcp_raw).is_file() else mcp_raw)\n"
        "    addr_raw = mcp_obj['mcpServers']['forersi']['env']['FORERSI_MCP_ADDRESS_FILE']\n\n"
        "def tool_err(res) -> bool:\n"
        "    return bool(getattr(res, 'is_error', getattr(res, 'isError', False)))\n\n"
        "async def drive_turn(url: str) -> None:\n"
        "    async with streamable_http_client(url) as (r, w, *_), ClientSession(r, w) as client:\n"
        "        await client.initialize()\n"
        "        tools = {t.name for t in (await client.list_tools()).tools}\n"
        "        if 'submit_task' in tools and 'request_exploration_direction' in tools:\n"
        "            if 'complete_closeout_verification(' in prompt and 'complete_closeout_verification' in tools:\n"
        "                intent_file = SESS_DIR / 'operator_intent.md'\n"
        "                res = await client.call_tool('complete_closeout_verification', {\n"
        "                    'approved': True,\n"
        "                    'summary': 'Verified final #1 deliverable and c16 168.0 tok/s parity on disk.',\n"
        "                    'inspected_primary_paths': [str(intent_file)],\n"
        "                })\n"
        "                assert not tool_err(res), res\n"
        "                return\n"
        "            if 'complete_checkpoint_review(' in prompt and 'complete_checkpoint_review' in tools:\n"
        "                res = await client.call_tool('complete_checkpoint_review', {\n"
        "                    'summary': 'Stage foundation and budget pacing aligned with user intent.',\n"
        "                    'aligned_with_user_intent': True,\n"
        "                })\n"
        "                assert not tool_err(res), res\n"
        "                return\n"
        "            if 'complete_escalation_arbitration(' in prompt and 'complete_escalation_arbitration' in tools:\n"
        "                res = await client.call_tool('complete_escalation_arbitration', {\n"
        "                    'summary': 'Clarified charter boundary from primary evidence.',\n"
        "                })\n"
        "                assert not tool_err(res), res\n"
        "                return\n"
        "            alloc = [{'harness': 'claude', 'model': 'claude-sonnet-4-6', 'effort': 'high', 'quota': 1}]\n"
        "            res = await client.call_tool('submit_task', {'task_submission': {\n"
        "                'goal': 'Maximize c16 kernel throughput cleanly.',\n"
        "                'constraints': {\n"
        "                    'common_constraints': {'precision': 'fp16'},\n"
        "                    'resources': {'deployment_resources': {}, 'experiment_resources': {'units': {'gpu0': 'Local test GPU'}}},\n"
        "                    'stop_conditions': ['Confirmed c16 throughput >= 160 tok/s'],\n"
        "                    'time_budget': 3600.0,\n"
        "                    'cost_budget': 25.0,\n"
        "                    'knowledge_curation_interval': 1,\n"
        "                },\n"
        "                'agent_team': {\n"
        "                    'roles': {'Explorer': alloc, 'Experimenter': alloc, 'Checker': alloc, 'Watchdog': alloc, 'Knowledge': alloc},\n"
        "                    'team_comments': [],\n"
        "                },\n"
        "                'environment_variables': {},\n"
        "                'task_comments': ['Preserve fp16 numerical parity across all batch sizes.'],\n"
        "            }})\n"
        "            assert not tool_err(res), res\n"
        "            return\n\n"
        "        if 'submit_watchdog_audit' in tools:\n"
        "            assert 'Session `' in prompt\n"
        "            if flag('--resume'):\n"
        "                assert 'Task Requirements (`operator_intent.md`)' not in prompt\n"
        "            else:\n"
        "                assert 'Task Requirements (`operator_intent.md`)' in prompt\n"
        "                assert 'Preserve fp16 numerical parity across all batch sizes.' in prompt\n"
        "            intent_file = SESS_DIR / 'operator_intent.md'\n"
        "            res = await client.call_tool('submit_watchdog_audit', {\n"
        "                'inspected_paths': [str(intent_file)],\n"
        "                'next_check_after_seconds': 900,\n"
        "            })\n"
        "            assert not tool_err(res), res\n"
        "            return\n\n"
        "        if 'complete_environment_study' in tools:\n"
        "            if 'complete_environment_study' in prompt:\n"
        "                res = await client.call_tool('complete_environment_study', {'summary': 'Verified local eval harness.'})\n"
        "                assert not tool_err(res), res\n"
        "                return\n"
        "            pool = ExplorationPool(SESS_DIR, read_only=True)\n"
        "            target = next(it for it in pool.list() if it.status in ('experimenting', 'queued_for_experiment'))\n"
        "            eid = str(target.exploration_id)\n"
        "            item_dir = pool.item_directory(eid, target.name)\n"
        "            art_dir = item_dir / 'artifacts'\n"
        "            art_dir.mkdir(parents=True, exist_ok=True)\n"
        "            val = 100.0 if eid == '0' else 168.0\n"
        "            if eid == '1' and not target.direction_committed:\n"
        "                prof_path = art_dir / 'profile.json'\n"
        "                prof_path.write_text(json.dumps({'epilogue_hbm_share': 0.42}) + '\\n', encoding='utf-8')\n"
        "                res = await client.call_tool('submit_result', {'result': {\n"
        "                    'candidate_id': eid,\n"
        "                    'label': 'profile',\n"
        "                    'checks': {'profile_ok': True},\n"
        "                    'artifacts': [str(prof_path)],\n"
        "                    'summary': 'Captured c16 epilogue HBM share (42%).',\n"
        "                    'elapsed_seconds': 2.0,\n"
        "                }})\n"
        "                assert not tool_err(res), res\n"
        "                return\n"
        "            eval_path = art_dir / 'eval.json'\n"
        "            eval_path.write_text(json.dumps({'throughput': val}) + '\\n', encoding='utf-8')\n"
        "            res = await client.call_tool('submit_result', {'result': {\n"
        "                'candidate_id': eid,\n"
        "                'label': 'c16',\n"
        "                'metrics': {'throughput': val},\n"
        "                'checks': {'fp16_parity': True},\n"
        "                'artifacts': [str(eval_path)],\n"
        "                'summary': f'Measured {val} tok/s on c16.',\n"
        "                'elapsed_seconds': 5.0,\n"
        "            }})\n"
        "            assert not tool_err(res), res\n"
        "            return\n\n"
        "        if 'submit_knowledge_turn' in tools:\n"
        "            draft_dir = SESS_DIR / 'subworkflows' / 'sidecar-knowledge-live' / 'runtime' / 'workflow' / 'draft' / 'knowledge'\n"
        "            card_file = draft_dir / 'kernels' / 'tiled-sm80-ceiling.md'\n"
        "            card_file.parent.mkdir(parents=True, exist_ok=True)\n"
        "            card_file.write_text(KB_BODY, encoding='utf-8')\n"
        "            pool = ExplorationPool(SESS_DIR, read_only=True)\n"
        "            items = pool.list()\n"
        "            target_item = next((it for it in reversed(items) if it.status == 'mature' and it.exploration_id != '0'), pool.get('0'))\n"
        "            eval_json = pool.item_directory(str(target_item.exploration_id), target_item.name) / 'artifacts' / 'eval.json'\n"
        "            res = await client.call_tool('submit_knowledge_turn', {\n"
        "                'summary': 'Distilled verified c16 shared-memory tiled epilogue card.',\n"
        "                'inspected_primary_paths': [str(eval_json)],\n"
        "            })\n"
        "            assert not tool_err(res), res\n"
        "            return\n\n"
        "        if 'submit_publication_check' in tools:\n"
        "            assert 'Session `' in prompt\n"
        "            assert 'Task Requirements (`operator_intent.md`)' in prompt\n"
        "            assert 'Preserve fp16 numerical parity across all batch sizes.' in prompt\n"
        "            cand_m = re.search(r'#### Candidate #(\\d+):', prompt)\n"
        "            eid = cand_m.group(1) if cand_m else '0'\n"
        "            outcome_map = {'0': 'mature', '1': 'reference', '2': 'retire', '3': 'mature'}\n"
        "            chosen_outcome = outcome_map.get(eid, 'mature')\n"
        "            stop_conf = (\n"
        "                {\n"
        "                    'stop_condition': 'Confirmed c16 throughput >= 160 tok/s',\n"
        "                    'reason': 'Verified 168.0 tok/s >= 160.0 tok/s on raw artifacts/eval.json.',\n"
        "                }\n"
        "                if eid == '3' else None\n"
        "            )\n"
        "            res = await client.call_tool('submit_publication_check', {\n"
        "                'verdicts': [{\n"
        "                    'exploration_item_id': eid,\n"
        "                    'next_step': 'select_direction',\n"
        "                    'outcome': chosen_outcome,\n"
        "                    'feedback': f'Candidate #{eid} settled as {chosen_outcome}.',\n"
        "                    'reason': f'Candidate #{eid} verified cleanly as {chosen_outcome}.',\n"
        "                }],\n"
        "                'stop_confirmation': stop_conf,\n"
        "            })\n"
        "            assert not tool_err(res), res\n"
        "            return\n\n"
        "        if 'complete_study' in tools:\n"
        "            step_m = re.search(r'step=`([^`]+)`', prompt)\n"
        "            step = step_m.group(1) if step_m else ''\n"
        "            ckpt_file = SESS_DIR / 'runtime' / 'workflow' / 'checkpoint.json'\n"
        "            ckpt = json.loads(ckpt_file.read_text(encoding='utf-8')) if ckpt_file.is_file() else {}\n"
        "            if step == 'study':\n"
        "                rounds = int(ckpt.get('study_rounds', 0))\n"
        "                if rounds == 0:\n"
        "                    assert 'Task Requirements (`operator_intent.md`)' in prompt\n"
        "                    assert 'Preserve fp16 numerical parity across all batch sizes.' in prompt\n"
        "                    res = await client.call_tool('complete_study', {\n"
        "                        'summary': 'Round 1 findings https://arxiv.org/abs/2502.00001',\n"
        "                        'next_step': 'study',\n"
        "                    })\n"
        "                    assert not tool_err(res), res\n"
        "                elif rounds == 1:\n"
        "                    assert 'Task Requirements (`operator_intent.md`)' not in prompt\n"
        "                    assert 'Preserve fp16 numerical parity across all batch sizes.' not in prompt\n"
        "                    tp = SESS_DIR / 'target_profile.md'\n"
        "                    tp.parent.mkdir(parents=True, exist_ok=True)\n"
        "                    tp.write_text('# Target Profile\\n- HBM roof calibrated.\\n', encoding='utf-8')\n"
        "                    res = await client.call_tool('complete_study', {\n"
        "                        'orthogonal_parallel_tracks': 1,\n"
        "                        'summary': 'Cold-start ceiling synthesized.',\n"
        "                        'no_external_benchmarks': True,\n"
        "                        'next_step': 'select_direction',\n"
        "                    })\n"
        "                    assert not tool_err(res), res\n"
        "                else:\n"
        "                    tp = SESS_DIR / 'target_profile.md'\n"
        "                    tp.write_text('# Target Profile\\n- Calibrated against #0 100 tok/s.\\n', encoding='utf-8')\n"
        "                    res = await client.call_tool('complete_study', {\n"
        "                        'summary': 'Baseline #0 calibrated.',\n"
        "                        'next_step': 'select_direction',\n"
        "                    })\n"
        "                    assert not tool_err(res), res\n"
        "                return\n"
        "            if step == 'select_direction':\n"
        "                assert 'switch_primary_parent' not in tools\n"
        "                assert 'set_parents' in tools\n"
        "                pool = ExplorationPool(SESS_DIR, read_only=True)\n"
        "                base_item = pool.get('0')\n"
        "                if not base_item.direction_committed:\n"
        "                    assert base_item.status == 'selecting'\n"
        "                    assert pathlib.Path(str(base_item.code_workspace_path)).name == '0'\n"
        "                    ws0 = SESS_DIR / 'workspaces' / '0-baseline'\n"
        "                    ws0.mkdir(parents=True, exist_ok=True)\n"
        "                    subprocess.run(['git', '-C', str(ws0), 'init', '-q'], check=True)\n"
        "                    subprocess.run(['git', '-C', str(ws0), 'config', 'user.email', 't@forersi.dev'], check=True)\n"
        "                    subprocess.run(['git', '-C', str(ws0), 'config', 'user.name', 'Tester'], check=True)\n"
        "                    (ws0 / 'kernel.py').write_text('x = 1\\n' * 30, encoding='utf-8')\n"
        "                    subprocess.run(['git', '-C', str(ws0), 'add', 'kernel.py'], check=True)\n"
        "                    subprocess.run(['git', '-C', str(ws0), 'commit', '-q', '-m', 'base'], check=True)\n"
        "                    res = await client.call_tool('submit_exploration_item', {\n"
        "                        'name': 'Baseline',\n"
        "                        'description': 'Unmodified starting baseline checkout.',\n"
        "                        'parent_exploration_ids': [],\n"
        "                        'code_workspace_path': str(ws0),\n"
        "                        'experiment_spec': 'python eval_kernel.py --condition c16',\n"
        "                        'target_metrics': [{'condition': 'c16', 'metric': 'throughput', 'unit': 'tok/s', 'direction': 'higher'}],\n"
        "                    })\n"
        "                    assert not tool_err(res), res\n"
        "                    return\n"
        "                if int(ckpt.get('study_rounds', 0)) < 3:\n"
        "                    res = await client.call_tool('enter_study', {\n"
        "                        'focus': 'Calibrate ceiling against #0 100 tok/s.',\n"
        "                    })\n"
        "                    assert not tool_err(res), res\n"
        "                    return\n"
        "                assert 'Live Working Register' in prompt\n"
        "                intent_doc = (SESS_DIR / 'operator_intent.md').resolve()\n"
        "                assert str(intent_doc) in prompt\n"
        "                assert 'Preserve fp16 numerical parity across all batch sizes.' not in prompt\n"
        "                assert 'Preserve fp16 numerical parity across all batch sizes.' in intent_doc.read_text(encoding='utf-8')\n"
        "                selecting_items = [it for it in pool.list() if it.status == 'selecting']\n"
        "                assert len(selecting_items) == 1, selecting_items\n"
        "                cur = selecting_items[0]\n"
        "                cur_ws = pathlib.Path(str(cur.code_workspace_path))\n"
        "                assert cur_ws.name == cur.exploration_id and cur_ws.is_dir()\n"
        "                if cur.exploration_id == '1':\n"
        "                    if not cur.experiment_results:\n"
        "                        sp_res = await client.call_tool('set_parents', {'parent_exploration_ids': ['0']})\n"
        "                        assert not tool_err(sp_res), sp_res\n"
        "                        # Metadata-only: must NOT auto-clone kernel.py into workspaces/1!\n"
        "                        assert not (cur_ws / 'kernel.py').exists()\n"
        "                        (cur_ws / 'profiler.py').write_text('PROFILE = True\\n', encoding='utf-8')\n"
        "                        exp_res = await client.call_tool('submit_experiment', {\n"
        "                            'evaluation_mode': 'profile',\n"
        "                            'experiment_spec': 'Run epilogue HBM share profile on c16.',\n"
        "                        })\n"
        "                        assert not tool_err(exp_res), exp_res\n"
        "                    else:\n"
        "                        # Pre-commit profiling returned cleanly to SELECT_DIRECTION in status='selecting'!\n"
        "                        assert cur.status == 'selecting' and not cur.direction_committed\n"
        "                        chk_res = await client.call_tool('submit_for_check', {\n"
        "                            'summary': 'Reusable epilogue profiler script ready for reference.',\n"
        "                            'reusable_contributions': ['profiler.py: epilogue profiler'],\n"
        "                        })\n"
        "                        assert not tool_err(chk_res), chk_res\n"
        "                    return\n"
        "                bad_res = await client.call_tool('submit_exploration_item', {\n"
        "                    'name': 'InvalidParent',\n"
        "                    'description': 'Must reject unknown parent anchor.',\n"
        "                    'parent_exploration_ids': ['999'],\n"
        "                })\n"
        "                assert tool_err(bad_res) is True\n"
        "                if cur.exploration_id == '2':\n"
        "                    sp_res = await client.call_tool('set_parents', {'parent_exploration_ids': ['0']})\n"
        "                    assert not tool_err(sp_res), sp_res\n"
        "                    res = await client.call_tool('submit_exploration_item', {\n"
        "                        'name': 'DisprovedUnroll',\n"
        "                        'description': 'Test naive register-heavy unroll expected to spill on c16.',\n"
        "                    })\n"
        "                    assert not tool_err(res), res\n"
        "                    return\n"
        "                res = await client.call_tool('submit_exploration_item', {\n"
        "                    'name': 'TiledKernel',\n"
        "                    'description': 'Shared-memory tiled fusion eliminating global HBM epilogue round-trips on c16.',\n"
        "                    'expected_outcome': 'Reach ~165 tok/s (+65% vs #0) on c16 within 5s eval.',\n"
        "                    'parent_exploration_ids': ['0', '1'],\n"
        "                    'mechanism_family': 'tiled-fusion',\n"
        "                    'experiment_spec': 'python eval_kernel.py --condition c16',\n"
        "                    'external_refs': ['https://arxiv.org/abs/2502.00001'],\n"
        "                })\n"
        "                assert not tool_err(res), res\n"
        "                return\n"
        "            if step == 'work':\n"
        "                pool = ExplorationPool(SESS_DIR, read_only=True)\n"
        "                if 'Work on node `#0`' in prompt:\n"
        "                    base_it = pool.get('0')\n"
        "                    if not base_it.measurements:\n"
        "                        res = await client.call_tool('submit_experiment', {\n"
        "                            'exploration_id': '0',\n"
        "                            'evaluation_mode': 'full',\n"
        "                            'experiment_spec': 'python eval_kernel.py --condition c16',\n"
        "                            'target_metrics': [{'condition': 'c16', 'metric': 'throughput', 'unit': 'tok/s', 'direction': 'higher'}],\n"
        "                        })\n"
        "                        assert not tool_err(res), res\n"
        "                    else:\n"
        "                        res = await client.call_tool('submit_for_check', {\n"
        "                            'exploration_id': '0',\n"
        "                            'summary': 'Baseline #0 measured at 100.0 tok/s.',\n"
        "                            'causal_notes': 'Calibrated unmodified #0 throughput floor at 100.0 tok/s.',\n"
        "                        })\n"
        "                        assert not tool_err(res), res\n"
        "                    return\n"
        "                if 'Work on node `#2`' in prompt:\n"
        "                    # Active exploring nodes can rebase parent anchors anytime before settlement.\n"
        "                    rebased_res = await client.call_tool('set_parents', {'parent_exploration_ids': ['0', '1']})\n"
        "                    assert not tool_err(rebased_res), rebased_res\n"
        "                    assert pool.get('2').parent_exploration_ids == ['0', '1']\n"
        "                    self_res = await client.call_tool('set_parents', {'parent_exploration_ids': ['2']})\n"
        "                    assert tool_err(self_res) is True\n"
        "                    restore_res = await client.call_tool('set_parents', {'parent_exploration_ids': ['0']})\n"
        "                    assert not tool_err(restore_res), restore_res\n"
        "                    assert pool.get('2').parent_exploration_ids == ['0']\n"
        "                    res = await client.call_tool('submit_for_check', {\n"
        "                        'exploration_id': '2',\n"
        "                        'summary': '0-diff disproof: register spill confirmed.',\n"
        "                    })\n"
        "                    assert not tool_err(res), res\n"
        "                    return\n"
        "                cand3 = pool.get('3')\n"
        "                if not cand3.measurements:\n"
        "                    ws3 = pathlib.Path(str(cand3.code_workspace_path))\n"
        "                    (ws3 / 'kernel.py').write_text('tile = 64\\n' * 45, encoding='utf-8')\n"
        "                    res = await client.call_tool('submit_experiment', {\n"
        "                        'exploration_id': '3',\n"
        "                        'evaluation_mode': 'full',\n"
        "                        'probe_command': 'python -c \"import pathlib; assert len(pathlib.Path(\\'kernel.py\\').read_text().splitlines()) == 45\"',\n"
        "                        'probe_summary': '64-element CTA tile passes c16 replay (+65% vs #0) and c1 edge-batch fp16 regression check.',\n"
        "                        'experiment_spec': 'python eval_kernel.py --condition c16',\n"
        "                        'causal_notes': 'Target c16 and non-target c1 parity probes passed in <1s.',\n"
        "                        'target_metrics': [{\n"
        "                            'condition': 'c16', 'metric': 'throughput', 'unit': 'tok/s',\n"
        "                            'direction': 'higher', 'expected_value': 165.0,\n"
        "                        }],\n"
        "                    })\n"
        "                    assert not tool_err(res), res\n"
        "                else:\n"
        "                    wd_ckpt = SESS_DIR / 'subworkflows' / 'sidecar-watchdog' / 'runtime' / 'workflow' / 'checkpoint.json'\n"
        "                    deadline = time.monotonic() + 8.0\n"
        "                    while time.monotonic() < deadline:\n"
        "                        if wd_ckpt.is_file() and json.loads(wd_ckpt.read_text(encoding='utf-8')).get('opening_reality_check_done'):\n"
        "                            break\n"
        "                        time.sleep(0.05)\n"
        "                    res = await client.call_tool('submit_for_check', {\n"
        "                        'exploration_id': '3',\n"
        "                        'summary': 'TiledKernel reached 168.0 tok/s (+68%) on c16.',\n"
        "                        'causal_notes': 'Measured 168.0 tok/s (+68%) matching 165.0 tok/s target; disproved knowledge/inference/naive-unroll.md above tile=64 due to register spill.',\n"
        "                    })\n"
        "                    assert not tool_err(res), res\n"
        "                return\n\n"
        "if addr_raw:\n"
        "    addr = pathlib.Path(addr_raw).read_text(encoding='utf-8').strip()\n"
        "    asyncio.run(drive_turn(addr))\n"
        "print(json.dumps({'type': 'result', 'result': 'ok', 'is_error': False}), flush=True)\n",
    )
    return write_cli_launcher(bin_dir / "claude", driver_script)


@pytest.mark.e2e
@pytest.mark.asyncio
async def test_task_default_full_lifecycle_with_attached_checker_and_watchdog(
    isolated_forersi_sandbox: ForersiSandbox,
) -> None:
    """Run `TaskDefaultWorkflow` + attached `sidecar-checker` + `sidecar-watchdog` end-to-end over loopback MCP."""
    async with asyncio.timeout(110.0):
        custom_cache = isolated_forersi_sandbox.root / "shared-cache"
        for paper_id in ("2502_00001", "2502_00002"):
            paper_dir = custom_cache / "literature" / paper_id
            paper_dir.mkdir(parents=True, exist_ok=True)
            write_private_text(paper_dir / "main.tex", "\\section{Kernel Tiling}\n")
        (custom_cache / "repos" / "sgl-project__sglang" / ".git").mkdir(parents=True, exist_ok=True)

        task_file = isolated_forersi_sandbox.root / "kernel_task.md"
        write_private_text(
            task_file,
            "# Kernel Throughput Task\n"
            "Maximize `c16` throughput (`>= 160 tok/s`) while preserving fp16 numerical parity.\n",
        )

        sess_name = "e2e-task-default"
        sess_dir = isolated_forersi_sandbox.output_dir / sess_name
        write_private_text(
            sess_dir / "runtime" / "task" / "elapsed.json",
            '{"elapsed_seconds": 120.0}\n',
        )
        claude_launcher = stage_zero_api_claude_workflow_driver(
            isolated_forersi_sandbox.root / "claude_bin",
            sess_dir,
        )
        claude_cfg = isolated_forersi_sandbox.home_dir / ".claude"
        claude_cfg.mkdir(mode=0o700, parents=True, exist_ok=True)
        write_private_text(claude_cfg / "settings.json", "{}\n")

        runner_script = isolated_forersi_sandbox.root / "run_e2e_workflow.py"
        write_private_text(
            runner_script,
            "import asyncio\n"
            "from pathlib import Path\n"
            "from forersi.config import WorkflowConfig\n"
            "from forersi.workflow_runtimes import WorkflowRunner\n"
            "from forersi.workflows.task.default.workflow import TaskDefaultWorkflow\n\n"
            "async def main() -> None:\n"
            "    cfg = WorkflowConfig(\n"
            "        workflow_name='task-default',\n"
            f"        task=Path({json.dumps(str(task_file))}),\n"
            "        harness='claude',\n"
            "        entry_model='claude-sonnet-4-6',\n"
            "    )\n"
            "    runner = WorkflowRunner(\n"
            "        TaskDefaultWorkflow,\n"
            "        cfg,\n"
            f"        {json.dumps(sess_name)},\n"
            f"        Path({json.dumps(str(isolated_forersi_sandbox.output_dir))}),\n"
            f"        cache_dir=Path({json.dumps(str(custom_cache))}),\n"
            "    )\n"
            "    await asyncio.wait_for(runner.run(''), timeout=90.0)\n\n"
            "asyncio.run(main())\n",
        )

        git_exe = shutil.which("git")
        path_parts = [str(claude_launcher.parent), str(Path(sys.executable).parent)]
        if git_exe:
            path_parts.append(str(Path(git_exe).parent))
        run_env = {
            **os.environ,
            "PATH": os.pathsep.join(dict.fromkeys(path_parts)),
            "FORERSI_CLAUDE_EXECUTABLE": str(claude_launcher),
            "CLAUDE_CONFIG_DIR": str(claude_cfg),
            "FORERSI_NETWORK_REACHABILITY": "open",
        }
        completed = await asyncio.to_thread(
            subprocess.run,
            [sys.executable, str(runner_script)],
            cwd=str(isolated_forersi_sandbox.root),
            env=run_env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=95.0,
            check=False,
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
        assert completed.returncode == 0, (
            f"STDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}"
        )

        # 1. Verify end-to-end 3-tier settled ExplorationPool (`#0`/`#3` mature, `#1` reference, `#2` retired), KB commit, and reports.
        pool = ExplorationPool(sess_dir, read_only=True)
        base_item = pool.get("0")
        ref_item = pool.get("1")
        ret_item = pool.get("2")
        win_item = pool.get("3")
        assert base_item.status == "mature"
        assert base_item.direction_committed is True
        assert ref_item.status == "reference"
        assert ref_item.direction_committed is False
        assert ref_item.name != "Node #1"
        assert ref_item.parent_exploration_ids == ["0"]
        assert ref_item.code_workspace_path and Path(ref_item.code_workspace_path).is_dir()
        assert Path(ref_item.code_workspace_path).name == "1"
        assert (Path(ref_item.code_workspace_path) / "profiler.py").is_file()
        assert ret_item.status == "retired"
        assert ret_item.parent_exploration_ids == ["0"]
        assert ret_item.code_workspace_path and not Path(ret_item.code_workspace_path).exists()
        assert win_item.status == "mature"
        assert win_item.direction_committed is True
        assert win_item.code_workspace_path and Path(win_item.code_workspace_path).name == "3"
        assert win_item.mechanism_family == "tiled-fusion"
        assert win_item.measurements[0].value == 168.0
        assert "c1 edge-batch fp16 regression check" in win_item.probe_summary
        assert "knowledge/inference/naive-unroll.md" in win_item.causal_notes
        assert not (sess_dir / "runtime" / "workflow" / "drafts").exists()
        for checked_eid, checked_item in (("0", base_item), ("1", ref_item), ("3", win_item)):
            rec_path = pool.item_file(
                checked_eid,
                "record.md",
                name=checked_item.name,
            )
            assert rec_path.is_file()
            rec_bytes = rec_path.read_bytes()
            assert 0 < len(rec_bytes) < 8192
            rec_text = rec_bytes.decode("utf-8")
            assert "**" not in rec_text
            assert "## Plan & Expectations" in rec_text
            assert "## Progress & Experiment Log" in rec_text
            assert "## Checker Official Conclusion & Expectation Reconciliation" in rec_text
        win_record_text = pool.item_file("3", "record.md", name=win_item.name).read_text(
            encoding="utf-8"
        )
        assert "Candidate #3 verified cleanly as mature." in win_record_text
        assert "knowledge/inference/naive-unroll.md" in win_record_text
        assert {
            "operator_intent.md",
            "target_profile.md",
            "report.md",
        }.issubset({p.name for p in sess_dir.glob("*.md")})
        assert (sess_dir / "report.md").is_file()
        assert (sess_dir / "explorations" / "exploration_map.md").is_file()

        kb_dir = sess_dir / "knowledge"
        assert (kb_dir / "index.md").is_file()
        assert (kb_dir / "kernels" / "index.md").is_file()
        assert (kb_dir / "kernels" / "tiled-sm80-ceiling.md").is_file()
        validate_knowledge_tree(kb_dir, source="session")

        # 1b. Verify structured `runtime/activity.jsonl`, attached `sidecar-watchdog` clock delegation,
        #     `elapsed.json` active windows, and zero-write extraction on a `0o500` read-only snapshot.
        activity_records = read_activity_records(sess_dir)
        recorded_kinds = {rec.role: rec.kind for rec in activity_records}
        assert recorded_kinds.get("Coordinator") == "coordinating"
        assert recorded_kinds.get("Explorer") == "working"
        assert recorded_kinds.get("Experimenter") == "measuring"
        assert recorded_kinds.get("Checker") == "reviewing"
        assert recorded_kinds.get("Watchdog") == "oversight"
        wd_records = [rec for rec in activity_records if rec.role == "Watchdog"]
        assert wd_records and all(rec.start_seconds >= 120.0 for rec in wd_records)
        elapsed_total, active_windows = read_task_active_windows(sess_dir)
        assert elapsed_total is not None and elapsed_total >= 120.0
        assert len(active_windows) >= 1
        timeline = extract_session_activity_timeline(sess_dir, is_zh=False)
        assert timeline.has_lanes is True
        assert {ln.kind for ln in timeline.lanes} >= {
            "working",
            "measuring",
            "reviewing",
            "oversight",
        }
        if os.name != "nt":
            ro_snapshot = isolated_forersi_sandbox.root / "ro-snapshot"
            shutil.copytree(sess_dir, ro_snapshot)
            locked_dirs: list[Path] = []
            try:
                for root_str, _, files in os.walk(ro_snapshot, topdown=False):
                    root_p = Path(root_str)
                    for fname in files:
                        (root_p / fname).chmod(0o400)
                    root_p.chmod(0o500)
                    locked_dirs.append(root_p)
                ro_timeline = extract_session_activity_timeline(ro_snapshot, is_zh=True)
                assert ro_timeline.has_lanes is True
                assert len(ro_timeline.lanes) == len(timeline.lanes)
            finally:
                for locked_p in reversed(locked_dirs):
                    locked_p.chmod(0o700)

        # 2. Verify attached `sidecar-watchdog` persisted quiet patrol state without peace-day files.
        wd_dir = sess_dir / "subworkflows" / "sidecar-watchdog"
        wd_ckpt = load_pool_checkpoint(wd_dir, SidecarWatchdogCheckpoint)
        assert wd_ckpt.opening_reality_check_done is True
        assert wd_ckpt.next_check_after_seconds == 900
        assert wd_ckpt.next_check_at_epoch is not None
        assert not (sess_dir / "watchdog" / "published.json").exists()

        # 3. Verify unified read-only snapshot metrics and factual header.
        metrics = collect_session_telemetry_metrics(sess_dir)
        assert int(metrics["nodes_total"]) >= 2
        assert int(metrics["baseline_settled"]) == 1
        telemetry_hdr = build_status_header(sess_dir)
        assert "Session `" in telemetry_hdr
        assert "Key nodes:" in telemetry_hdr

        # 4. Verify parsimonious frontier ranking (`45L` outranks `420L` within `<= 1e-4` equivalence).
        ws_bloated = sess_dir / "workspaces" / "4-bloated-tie"
        ws_bloated.mkdir(parents=True, exist_ok=True)
        write_private_text(ws_bloated / "kernel.py", "tile = 64\n" * 420)
        rw_pool = ExplorationPool(sess_dir)
        bloated_id = rw_pool.add(
            ExplorationItem(
                name="BloatedEquivalent",
                description="420-line equivalent kernel within 1e-4 relative tolerance",
                parent_exploration_ids=["3"],
                code_workspace_path=str(ws_bloated),
                status="mature",
                measurements=[
                    ExperimentMetricResult(
                        condition="c16",
                        metric="throughput",
                        value=168.01,
                        unit="tok/s",
                        direction="higher",
                        status="valid",
                        evidence="artifacts/eval.json",
                    )
                ],
            ),
            task_revision_number=1,
        )
        ranked = rank_mature_frontier_nodes(rw_pool.list())
        assert [it.exploration_id for it in ranked] == ["3", bloated_id]
        brief_text = write_exploration_map(
            rw_pool, goal="Maximize c16 kernel throughput"
        ).read_text(encoding="utf-8")
        assert "LOC: 45L" in brief_text and "LOC: 420L" in brief_text
        assert "## Reference Nodes" in brief_text and "#1" in brief_text


def test_reference_frontier_adoption_and_sidecar_knowledge_curation(
    isolated_forersi_sandbox: ForersiSandbox,
) -> None:
    """Adopt verified `--reference` frontier/reclaimed nodes cleanly and auto-bind `SidecarKnowledgeLiveWorkflow`."""
    output_dir = isolated_forersi_sandbox.output_dir
    cache_dir = isolated_forersi_sandbox.cache_dir
    cached_repo = cache_dir / "repos" / "ref-engine"
    init_git_repo(cached_repo)

    prior_name = "prior-s1"
    orig_prior_dir = isolated_forersi_sandbox.root / "orig_host_outputs" / prior_name
    prior_dir = output_dir / prior_name
    prior_wf = forersi.TaskDefaultWorkflow(
        WorkflowConfig(workflow_name="task-default"),
        orig_prior_dir,
        cache_directory=cache_dir,
    )
    sub = build_sample_submission("Optimize inference throughput.")
    prior_wf.task.publish_task(sub)

    ws0 = orig_prior_dir / "workspaces" / "0-baseline"
    ws1 = orig_prior_dir / "workspaces" / "1-frontier"
    ws2 = orig_prior_dir / "workspaces" / "2-reclaimed-retired"
    ws3 = orig_prior_dir / "workspaces" / "3-reclaimed-mature"
    ws0.parent.mkdir(parents=True, exist_ok=True)
    for target_ws in (ws0, ws1, ws2, ws3):
        subprocess.run(
            ["git", "-C", str(cached_repo), "worktree", "add", "-q", "--detach", str(target_ws)],
            check=True,
        )
    write_private_text(ws1 / "fastpath.py", "FAST = 2\n")
    write_private_text(ws2 / "reclaimed_opt.py", "BEST = 3\n")
    write_private_text(ws3 / "reclaimed_mature.py", "MATURE_BEST = 4\n")

    base_metric = ExperimentMetricResult(
        condition="c16",
        metric="throughput",
        value=100.0,
        unit="tok/s",
        direction="higher",
        status="valid",
        evidence="artifacts/base.json",
    )
    win_metric = ExperimentMetricResult(
        condition="c16",
        metric="throughput",
        value=145.0,
        unit="tok/s",
        direction="higher",
        status="valid",
        evidence="artifacts/win.json",
    )
    pool = ExplorationPool(orig_prior_dir)
    pool.add(
        ExplorationItem(
            name="Baseline",
            description="Starting baseline",
            code_workspace_path=str(ws0),
            status="mature",
            measurements=[base_metric],
        ),
        task_revision_number=1,
    )
    leaf_id = pool.add(
        ExplorationItem(
            name="FrontierWin",
            description=(
                "Adopted fastpath eliminating dispatch round-trips across c16..c96 buckets, "
                "expecting +45% c16 throughput within the 38% dispatch overhead ceiling. "
                + ("Verified across warp dispatch traces. " * 10)
            ),
            parent_exploration_ids=["0"],
            code_workspace_path=str(ws1),
            status="queued_for_experiment",
            mechanism_family="fast-dispatch",
            external_refs=[f"https://arxiv.org/abs/2502.0000{i}" for i in range(1, 6)],
            probe_command="python eval_probe.py --quick",
            probe_summary="Verified fastpath cuts dispatch overhead by 31% in <2s. " * 6,
            experiment_spec="python eval_fast.py --condition c16 --verify-parity\n" * 8,
            target_metrics=[
                MetricTarget(
                    condition=f"c{16 * idx}",
                    metric="throughput",
                    unit="tok/s",
                    direction="higher",
                    expected_value=140.0 + idx,
                )
                for idx in range(1, 6)
            ],
        ),
        task_revision_number=1,
        record_entry=(
            "### Follow-up context\n\n"
            + ("Early dispatch sweep across small and medium batch buckets held fp16 parity. " * 6)
        ),
    )
    reclaimed_retired_id = pool.add(
        ExplorationItem(
            name="ReclaimedRetired",
            description="Measured retired node whose checkout was reclaimed",
            parent_exploration_ids=["0"],
            code_workspace_path=str(ws2),
            status="retired",
            target_metrics=[
                MetricTarget(
                    condition="c16",
                    metric="throughput",
                    unit="tok/s",
                    direction="higher",
                    expected_value=150.0,
                )
            ],
            measurements=[win_metric],
        ),
        task_revision_number=1,
    )
    reclaimed_mature_id = pool.add(
        ExplorationItem(
            name="ReclaimedMature",
            description="Mature node whose live checkout was archived to workspace.patch",
            parent_exploration_ids=["0"],
            code_workspace_path=str(ws3),
            status="mature",
            measurements=[win_metric],
        ),
        task_revision_number=1,
    )
    pool.add(
        ExplorationItem(
            name="UnmeasuredRetired",
            description="Retired without valid measurement",
            parent_exploration_ids=["0"],
            status="retired",
        ),
        task_revision_number=1,
    )

    archive_retired_workspace(
        ws2,
        pool.item_file(reclaimed_retired_id, "workspace.patch", name="ReclaimedRetired"),
    )
    shutil.rmtree(ws2)
    archive_retired_workspace(
        ws3,
        pool.item_file(reclaimed_mature_id, "workspace.patch", name="ReclaimedMature"),
    )
    shutil.rmtree(ws3)
    prior_wf.shared_cache.prune_worktrees()
    write_private_text(
        orig_prior_dir / "target_profile.md",
        "# Target Profile\n- Fast probe: `python eval_probe.py --quick`\n",
    )
    write_private_text(
        orig_prior_dir / "runtime" / "messages" / "global.md",
        "Old team broadcast chatter\n",
    )
    (orig_prior_dir / "runtime").mkdir(mode=0o700, parents=True, exist_ok=True)
    write_private_text(
        orig_prior_dir / "runtime" / "workflow.json",
        json.dumps(
            {
                "session_name": prior_name,
                "workflow_name": "task-default",
                "workflow_spec": "task-default",
                "state": "stopped",
            }
        )
        + "\n",
    )

    # Relocate `prior-s1` across directories, rebase workspaces, and settle in-flight `#1`:
    # structured `record.md` must refresh status, rebased path, measurements, commands,
    # contributions, and causal notes rather than freezing as misclassified legacy prose.
    shutil.move(str(orig_prior_dir), str(prior_dir))
    assert (
        rebase_relocated_session_directory(
            prior_dir,
            output_dir=output_dir,
            cache_dir=cache_dir,
            force=True,
        )
        is True
    )
    relocated_pool = ExplorationPool(prior_dir)
    relocated_pool.update(
        leaf_id,
        status="mature",
        experiment_commands=["python eval_fast.py --condition c16"],
        measurements=[win_metric],
        analysis_summary="Fastpath reached 145.0 tok/s (+45%) on c16.",
        causal_notes=(
            "Confirmed +45% c16 gain with c1 parity intact; disproved "
            "knowledge/inference/old-dispatch.md above c16."
        ),
        reusable_contributions=["eval_probe.py: fast dispatch probe"],
    )
    relocated_rec1_text = relocated_pool.item_file(
        leaf_id, "record.md", name="FrontierWin"
    ).read_text(encoding="utf-8")
    assert "- Status: `mature`" in relocated_rec1_text
    assert str((prior_dir / "workspaces" / "1-frontier").resolve()) in relocated_rec1_text
    assert "orig_host_outputs" not in relocated_rec1_text
    assert "145 tok/s" in relocated_rec1_text
    assert "python eval_fast.py --condition c16" in relocated_rec1_text
    assert "knowledge/inference/old-dispatch.md" in relocated_rec1_text
    assert "eval_probe.py: fast dispatch probe" in relocated_rec1_text
    assert "### Follow-up context" in relocated_rec1_text

    # Copy `prior-s1` to a moved read-only reference directory (`0o555` / `0o444` on POSIX) so
    # `--reference` exercises both shrunk `<2,900`-byte structured headers and un-rebased on-disk
    # read-only paths simultaneously without duplicating headers below `---`.
    ro_ref_dir = isolated_forersi_sandbox.root / "moved_readonly_refs" / prior_name
    ro_ref_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(prior_dir, ro_ref_dir)
    locked_ro_dirs: list[Path] = []
    if os.name != "nt":
        for root_str, _, filenames in os.walk(ro_ref_dir, topdown=False):
            dp = Path(root_str)
            for fname in filenames:
                (dp / fname).chmod(0o444)
            dp.chmod(0o555)
            locked_ro_dirs.append(dp)

    try:
        next_runner = WorkflowRunner(
            forersi.TaskInferenceWorkflow,
            WorkflowConfig(workflow_name="task-inference", references=(str(ro_ref_dir),)),
            "next-s2",
            output_dir,
            cache_dir=cache_dir,
        )
        next_wf = next_runner.workflow
        assert isinstance(next_wf, forersi.TaskDefaultWorkflow)
        next_wf.task.publish_task(sub)
        assert any(
            ref.directory.resolve() == ro_ref_dir.resolve() for ref in next_wf.reference_sessions
        )
        inline_supplement = clean_inline_record_markdown(
            relocated_rec1_text, item=relocated_pool.get(leaf_id)
        )
        assert "# #1: FrontierWin" not in inline_supplement
        assert "- Status:" not in inline_supplement
        assert "### Follow-up context" in inline_supplement
    finally:
        for locked_p in reversed(locked_ro_dirs):
            locked_p.chmod(0o755)
            for child in locked_p.iterdir():
                if child.is_file() and not child.is_symlink():
                    child.chmod(0o644)


@pytest.mark.asyncio
async def test_custom_workflow_overlay_hot_switch_rollback_and_rsi_first_lap(
    isolated_forersi_sandbox: ForersiSandbox,
) -> None:
    """Verify directory workflow copy/load, `RsiDefaultWorkflow` anchors & first-lap slots, and `<1ms` rollback."""
    async with asyncio.timeout(30.0):
        builtin_decl = discover_builtin_workflows()["task-default"]
        custom_dir = isolated_forersi_sandbox.root / "custom-task-wf"
        copy_workflow_tree(builtin_decl.package_dir, custom_dir)
        loaded_cls = load_workflow_class_from_directory(custom_dir)
        assert loaded_cls.workflow_name == "task-default"

        sess_dir = isolated_forersi_sandbox.output_dir / "overlay-hot-switch"
        wf = forersi.TaskDefaultWorkflow(
            WorkflowConfig(workflow_name="task-default"),
            sess_dir,
            cache_directory=isolated_forersi_sandbox.cache_dir,
        )
        wf.task.publish_task(
            build_sample_submission("Verify live overlay hot-switch and rollback.")
        )
        write_private_text(wf.operator_intent_path, "# Operator Intent\n")
        write_private_text(
            sess_dir / "runtime" / "workflow.json",
            json.dumps(
                {
                    "session_name": "overlay-hot-switch",
                    "workflow_name": "task-default",
                    "workflow_spec": str(custom_dir / "workflow.py"),
                    "state": "running",
                }
            )
            + "\n",
        )
        archived_entry = archive_prior_session_workflow(
            sess_dir,
            "task-default",
            action="switch",
            switched_at_elapsed_seconds=42.5,
        )
        assert archived_entry is not None
        assert Path(str(archived_entry["archived_workflow_dir"])).is_dir()

        bad_j2_dir = isolated_forersi_sandbox.root / "bad-j2-wf"
        (bad_j2_dir / "prompts" / "explorer").mkdir(parents=True)
        write_private_text(
            bad_j2_dir / "workflow.py",
            "from pathlib import Path\n"
            "from typing import ClassVar\n"
            "from forersi.workflows.task.default.workflow import TaskDefaultWorkflow\n\n"
            "class BadOverlayWorkflow(TaskDefaultWorkflow):\n"
            '    workflow_name = "task-default"\n'
            '    prompts_dirs: ClassVar[tuple[Path, ...]] = (Path(__file__).resolve().parent / "prompts", *TaskDefaultWorkflow.prompts_dirs)\n',
        )
        write_private_text(
            bad_j2_dir / "prompts" / "explorer" / "broken.j2",
            '{% include "nonexistent_missing_partial.j2" %}\n',
        )
        bad_wf = load_workflow_class_from_directory(bad_j2_dir)(
            WorkflowConfig(workflow_name="task-default"),
            sess_dir / "bad-sub",
        )
        assert isinstance(bad_wf, forersi.TaskDefaultWorkflow)
        with pytest.raises(TemplateError):
            bad_wf.render_role_prompt("explorer/broken.j2")

        write_private_text(wf.target_profile_path, "# Target Profile\n")
        wf.save_checkpoint()
        assert "experimenter_checkins" in json.loads(
            (sess_dir / "runtime" / "workflow" / "checkpoint.json").read_text(encoding="utf-8")
        )
        assert {"explorer_slots", "queued_experiment_ids", "control_pools"}.issubset(
            wf.team_graph_metadata()
        )

        repaired = await wf.execute_watchdog_pool_repair(
            invalidate_node_ids=[],
            demote_mature_node_ids=[],
            role_quotas={"Explorer": 2},
            reason="Rebalance Explorer quota",
        )
        assert repaired["updated_role_quotas"] == {"Explorer": 2}
        assert wf.authorized_explorer_slots() == 2
        assert wf.explorer_quota_cap is None
        assert wf.task.current_task is not None
        expanded_sub = wf.task.current_task.task_submission.model_copy(
            update={
                "agent_team": wf.task.current_task.task_submission.agent_team.model_copy(
                    update={
                        "roles": {
                            **wf.task.current_task.task_submission.agent_team.roles,
                            "Explorer": [
                                wf.task.current_task.task_submission.agent_team.roles["Explorer"][
                                    0
                                ].model_copy(update={"quota": 4})
                            ],
                        }
                    }
                )
            }
        )
        expanded_rev = wf.task.publish_task(expanded_sub)
        await wf.on_external_task_revision(expanded_rev)
        assert wf.authorized_explorer_slots() == 4

        good_overlay = isolated_forersi_sandbox.root / "good_overlay"
        good_overlay.mkdir(mode=0o700, parents=True, exist_ok=True)
        write_private_text(good_overlay / "README.md", "# Evolved Overlay\n")
        write_private_text(
            good_overlay / "workflow.py",
            "from forersi import TaskDefaultWorkflow, WorkflowValidationError\n"
            "from forersi.workflow_runtimes.exploration_pool import ExplorationSubmission\n"
            "__all__ = ['EvolvedTaskDefaultWorkflow']\n"
            "class EvolvedTaskDefaultWorkflow(TaskDefaultWorkflow):\n"
            "    workflow_name = 'task-default'\n"
            "    def validate_direction_submission(self, submission: ExplorationSubmission, record_markdown: str) -> None:\n"
            "        super().validate_direction_submission(submission, record_markdown)\n"
            "        if len(record_markdown.strip()) < 16:\n"
            "            raise WorkflowValidationError('Provide a concise causal hypothesis in record.md.')\n",
        )
        broken_overlay = isolated_forersi_sandbox.root / "broken_overlay"
        broken_overlay.mkdir(mode=0o700, parents=True, exist_ok=True)
        write_private_text(broken_overlay / "README.md", "# Broken Overlay\n")
        write_private_text(
            broken_overlay / "workflow.py",
            "import json\n"
            "from forersi import TaskDefaultWorkflow\n"
            "__all__ = ['BrokenOverlayWorkflow']\n"
            "class BrokenOverlayWorkflow(TaskDefaultWorkflow):\n"
            "    workflow_name = 'task-default'\n"
            "    def validate_direction_submission(self, submission, record_markdown):\n"
            "        json.loads('{accidental_json_decode_error')\n",
        )

        rsi_dir = isolated_forersi_sandbox.output_dir / "rsi-evolve"
        rsi_wf = forersi.RsiDefaultWorkflow(
            WorkflowConfig(workflow_name="rsi-default"),
            rsi_dir,
            cache_directory=isolated_forersi_sandbox.cache_dir,
        )
        rsi_wf.task.publish_task(build_sample_submission("Evolve task workflow."))
        try:
            # Verify immutable workflow directory validation (syntax, import, templates) and clean rejection.
            validate_candidate_workflow_directory(good_overlay, label="GoodWorkflow")
            bad_tpl_dir = isolated_forersi_sandbox.root / "bad_tpl_overlay"
            (bad_tpl_dir / "prompts" / "explorer").mkdir(mode=0o700, parents=True, exist_ok=True)
            write_private_text(bad_tpl_dir / "README.md", "# Bad Template\n")
            write_private_text(
                bad_tpl_dir / "prompts" / "explorer" / "broken_syntax.j2",
                "{% if unclosed_if %}oops\n",
            )
            write_private_text(
                bad_tpl_dir / "workflow.py",
                "from pathlib import Path\n"
                "from typing import ClassVar\n"
                "from forersi.workflows.task.default.workflow import TaskDefaultWorkflow\n"
                "__all__ = ['BadTemplateWorkflow']\n"
                "WORKFLOW_DIR = Path(__file__).resolve().parent\n"
                "class BadTemplateWorkflow(TaskDefaultWorkflow):\n"
                "    workflow_name = 'task-default'\n"
                "    prompts_dirs: ClassVar[tuple[Path, ...]] = (WORKFLOW_DIR / 'prompts', *TaskDefaultWorkflow.prompts_dirs)\n",
            )
            with pytest.raises(ToolError, match="syntax"):
                validate_candidate_workflow_directory(bad_tpl_dir, label="BadTemplateWorkflow")

            # Verify `#55`: sidecar `common/system.j2` stays sidecar-owned while parent
            # domain overrides (`task-inference` `checker/system.j2` and `watchdog/system.j2`) still apply.
            inf_dir = isolated_forersi_sandbox.output_dir / "inf-parent"
            inf_wf = forersi.TaskInferenceWorkflow(
                WorkflowConfig(workflow_name="task-inference"),
                inf_dir,
                cache_directory=isolated_forersi_sandbox.cache_dir,
            )
            sidecar_checker = forersi.SidecarCheckerWorkflow(
                WorkflowConfig(workflow_name="sidecar-checker"),
                inf_dir / "subworkflows" / "sidecar-checker",
                cache_directory=isolated_forersi_sandbox.cache_dir,
            )
            sidecar_checker.attached_parent = inf_wf
            rendered_checker_common = sidecar_checker.render_role_prompt(
                "common/system.j2", {"role_name": "Checker"}
            )
            assert "sidecar-checker" in rendered_checker_common
            assert "task-inference" not in rendered_checker_common
            rendered_checker_system = sidecar_checker.render_role_prompt(
                "checker/system.j2", {"role_name": "Checker"}
            )
            assert "Inference verification" in rendered_checker_system

            sidecar_watchdog = forersi.SidecarWatchdogWorkflow(
                WorkflowConfig(workflow_name="sidecar-watchdog"),
                inf_dir / "subworkflows" / "sidecar-watchdog",
                cache_directory=isolated_forersi_sandbox.cache_dir,
            )
            sidecar_watchdog.attached_parent = inf_wf
            rendered_watchdog_common = sidecar_watchdog.render_role_prompt(
                "common/system.j2", {"role_name": "Watchdog"}
            )
            assert "sidecar-watchdog" in rendered_watchdog_common
            assert "task-inference" not in rendered_watchdog_common
            rendered_watchdog_system = sidecar_watchdog.render_role_prompt(
                "watchdog/system.j2", {"role_name": "Watchdog"}
            )
            assert "Inference serving supervision" in rendered_watchdog_system

            # Verify upstream single-Watchdog guard: managed inner sessions pointing to an outer
            # `rsi-default` session never spawn a second inner Watchdog sidecar.
            from forersi.workflow_runtimes.monitoring.budget_pacing import (
                write_parent_outer_session_pointer,
            )
            from forersi.workflows.sidecar.watchdog.attach import build_watchdog_sidecar_submission

            rsi_wf.save_checkpoint()
            write_parent_outer_session_pointer(inf_dir, rsi_dir)
            inf_rev = inf_wf.task.publish_task(build_sample_submission("Managed inner inference."))
            assert build_watchdog_sidecar_submission(inf_wf, inf_rev) is None
            await inf_wf.close_workflow()

            # Verify `RsiDefaultWorkflow` parent-anchor contract, root `upstream_issues.md` (no `shared/`), and pause-safe timer (#70).
            sup = SupervisorAgent(
                "supervisor-1",
                rsi_wf.workgroups.ensure("supervisors"),
                AgentConfig(harness="pi"),
                workflow=rsi_wf,
            )
            await sup.create_workflow_candidate(
                name="BaseWorkflow",
                description="Seeded workflow baseline",
                source_workflow="task-default",
            )
            ret_cand = await sup.create_workflow_candidate(
                name="RetiredVariant",
                description="Retired immutable workflow",
                parent_exploration_ids=["0"],
            )
            rsi_wf.exploration_pool.update(str(ret_cand["candidate_id"]), status="retired")
            with pytest.raises(ToolError, match="mature"):
                await sup.create_workflow_candidate(
                    name="UnanchoredVariant",
                    description="Must reject retired-only parent",
                    parent_exploration_ids=[str(ret_cand["candidate_id"])],
                )
            anchored_cand = await sup.create_workflow_candidate(
                name="AnchoredVariant",
                description="Valid anchored immutable workflow",
                parent_exploration_ids=[str(ret_cand["candidate_id"]), "0"],
            )
            assert (
                rsi_wf.exploration_pool.get(
                    str(anchored_cand["candidate_id"])
                ).provisioned_from_parent_id
                == "0"
            )
            issues_res = await sup.record_upstream_issue(
                location="src/forersi/workflow_runtimes/subworkflows.py:1",
                summary="Verify root upstream_issues.md plain Markdown logging.",
            )
            issues_file = Path(issues_res["upstream_issues_path"])
            assert issues_file == (rsi_dir / "upstream_issues.md").resolve()
            assert issues_file.is_file()
            assert not (rsi_dir / "shared").exists()

            rsi_wf.checkpoint.next_check_after_seconds = 600
            rsi_wf.checkpoint.sleep_started_elapsed_seconds = 100.0
            rsi_wf.task.base_elapsed_seconds = 350.0
            rsi_wf.task.active_since = None
            assert compute_remaining_sleep_seconds(rsi_wf) == pytest.approx(350.0)

            # Verify decoupled Layer-1 / Layer-2 adoption (`--attach-inner`) & single-owner re-parenting:
            # adopting a mid-run Layer-1 session transfers ownership cleanly from a stopped prior outer
            # session to a fresh outer `rsi-default`, re-anchors `--pause-after-cost` above pre-existing
            # inner spend, stops any running standalone inner Watchdog, and blocks hijacking while live.
            import psutil

            from forersi.ui.tui.work_progress.session.subworkflows import summarize_inner_sessions
            from forersi.utils.process import process_create_time
            from forersi.workflow_runtimes.monitoring.budget_pacing import (
                arm_operator_pause_after_cost,
                ensure_inner_session_attachable,
                find_managed_inner_directories,
                read_operator_pause_state,
                read_parent_outer_session_dir,
            )
            from forersi.workflows.rsi.default.supervision_loop import _bootstrap_inner_zero_token

            self_proc_created_at = process_create_time(psutil.Process(os.getpid()))

            midrun_inner_dir = isolated_forersi_sandbox.output_dir / "midrun-inner"
            midrun_inner_wf = forersi.TaskDefaultWorkflow(
                WorkflowConfig(workflow_name="task-default"),
                midrun_inner_dir,
                cache_directory=isolated_forersi_sandbox.cache_dir,
            )
            midrun_inner_wf.task.publish_task(build_sample_submission("Mid-run Layer-1 task."))
            midrun_inner_wf.exploration_pool.add(
                ExplorationItem(
                    name="Baseline #0",
                    description="Existing mid-run baseline",
                    status="mature",
                    experiment_result="succeeded",
                ),
                task_revision_number=1,
            )
            write_private_text(
                midrun_inner_dir / "runtime" / "workflow.json",
                json.dumps(
                    {
                        "session_name": "midrun-inner",
                        "workflow_name": "task-default",
                        "workflow_spec": "task-default",
                        "state": "running",
                        "pid": os.getpid(),
                        "process_created_at": self_proc_created_at,
                    }
                )
                + "\n",
            )
            write_private_text(
                midrun_inner_dir / "runtime" / "usage.json",
                json.dumps(
                    {
                        "total": {
                            "input_tokens": 1000,
                            "output_tokens": 500,
                            "total_tokens": 1500,
                            "cost_usd": 12.5,
                        },
                        "by_role": {},
                        "by_harness": {},
                    }
                )
                + "\n",
            )
            inner_wd = forersi.SidecarWatchdogWorkflow(
                WorkflowConfig(workflow_name="sidecar-watchdog"),
                midrun_inner_dir / "subworkflows" / "sidecar-watchdog",
                cache_directory=isolated_forersi_sandbox.cache_dir,
            )
            inner_wd.attached_parent = midrun_inner_wf

            # Old stopped outer session previously owned `midrun-inner`.
            rsi_wf.register_managed_inner_session("midrun-inner", make_active=True)
            rsi_wf.save_checkpoint()
            write_private_text(
                rsi_dir / "runtime" / "workflow.json",
                json.dumps(
                    {
                        "session_name": rsi_dir.name,
                        "workflow_name": "rsi-default",
                        "workflow_spec": "rsi-default",
                        "state": "stopped",
                    }
                )
                + "\n",
            )
            assert midrun_inner_dir.resolve() in find_managed_inner_directories(rsi_dir)

            fresh_outer_dir = isolated_forersi_sandbox.output_dir / "fresh-rsi-outer"
            fresh_outer_wf = forersi.RsiDefaultWorkflow(
                WorkflowConfig(
                    workflow_name="rsi-default",
                    attach_inner=str(midrun_inner_dir.resolve()),
                ),
                fresh_outer_dir,
                cache_directory=isolated_forersi_sandbox.cache_dir,
            )
            try:
                fresh_outer_wf.task.publish_task(
                    build_sample_submission("Fresh Layer-2 supervising mid-run Layer-1.")
                )
                arm_operator_pause_after_cost(fresh_outer_dir, 25.0, current_cost_usd=0.0)
                mode = await _bootstrap_inner_zero_token(fresh_outer_wf)
                assert mode == "supervise"
                assert "attached_existing_inner_session" in fresh_outer_wf.checkpoint.pending_wake_reasons
                assert fresh_outer_wf.checkpoint.active_inner_session == "midrun-inner"
                assert read_parent_outer_session_dir(midrun_inner_dir) == fresh_outer_dir.resolve()
                assert not (isolated_forersi_sandbox.output_dir / "fresh-rsi-outer-inner").exists()

                # Live standalone inner Watchdog yields automatically on next parent sync once outer adopts it.
                await inner_wd.sync_from_attached_parent()
                assert inner_wd.attached_close_event.is_set()

                reanchored = read_operator_pause_state(fresh_outer_dir)
                assert reanchored is not None
                assert reanchored.baseline_cost_usd == pytest.approx(12.5)
                assert reanchored.target_cost_usd == pytest.approx(37.5)

                # Prior stopped outer session no longer owns `midrun-inner` across budget, cleanup, or UI.
                assert midrun_inner_dir.resolve() not in find_managed_inner_directories(rsi_dir)
                assert midrun_inner_dir.resolve() not in rsi_wf.list_existing_managed_inner_directories()
                old_ckpt = json.loads(
                    (rsi_dir / "runtime" / "workflow" / "checkpoint.json").read_text(encoding="utf-8")
                )
                old_ui_names = {s.name for s in summarize_inner_sessions(rsi_dir, [], old_ckpt, {})}
                assert "midrun-inner" not in old_ui_names

                # Live new outer session blocks a third outer session from hijacking `midrun-inner`.
                write_private_text(
                    fresh_outer_dir / "runtime" / "workflow.json",
                    json.dumps(
                        {
                            "session_name": fresh_outer_dir.name,
                            "workflow_name": "rsi-default",
                            "workflow_spec": "rsi-default",
                            "state": "running",
                            "pid": os.getpid(),
                            "process_created_at": self_proc_created_at,
                        }
                    )
                    + "\n",
                )
                third_outer_dir = isolated_forersi_sandbox.output_dir / "third-rsi-outer"
                with pytest.raises(ValueError, match="currently managed by running outer"):
                    ensure_inner_session_attachable(midrun_inner_dir, third_outer_dir)
            finally:
                await inner_wd.close_workflow()
                await fresh_outer_wf.close_workflow()
                await midrun_inner_wf.close_workflow()
        finally:
            await wf.close_workflow()
            await rsi_wf.close_workflow()
