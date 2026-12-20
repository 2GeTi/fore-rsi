# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Scriptable zero-network wind-tunnel playbook driving unmodified ForeRSI workflows over MCP.

Invoked inside external `pi` and `claude` OS subprocesses (`wind_tunnel_cli.py`). Connects as a
real MCP client (`streamable_http_client` for `pi`, `stdio_client` over `forersi.agent_runtimes.tool_stdio`
for `claude`) to ForeRSI's live `ToolMcpHost`, reads real rendered Jinja2 prompts, writes real code
and artifacts inside CoW Git worktrees, and drives unmodified `TaskDefaultWorkflow`,
`SidecarCheckerWorkflow`, `SidecarWatchdogWorkflow`, and `RsiDefaultWorkflow` end to end.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import sys
import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager, contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.client.streamable_http import streamable_http_client

import forersi.agent_runtimes.tool_stdio as tool_stdio_module
from forersi.workflow_runtimes.exploration_pool import ExplorationPool

__all__ = [
    "SCENARIO_ENV",
    "TurnOutcome",
    "execute_wind_tunnel_turn",
    "read_wind_tunnel_state",
    "write_wind_tunnel_scenario",
]

SCENARIO_ENV = "FORERSI_WIND_TUNNEL_SCENARIO"
STOP_CONDITION_TASK = "Achieve throughput >= 160.0 tok/s under c16 with verified parity"
STOP_CONDITION_RSI = "Verified delta overlay promoted to mature on inner session"

RECORD_DRAFT_PATTERNS = (
    re.compile(r"Write baseline `record` Markdown to `([^`]+)`"),
    re.compile(r"Write a concise brief to `([^`]+)`"),
    re.compile(r"Write crisp notes to `([^`]+)`"),
    re.compile(r"Write causal diagnostics to `([^`]+)`"),
)
SPEC_DRAFT_PATTERNS = (
    re.compile(r"If an evaluation applies, write `([^`]+)`"),
    re.compile(r"If measurement is needed, write `([^`]+)`"),
)


@dataclass(frozen=True)
class TurnOutcome:
    """Simulated CLI turn outcome controlling native JSONL token usage and error reporting."""

    prompt_tokens: int = 2_400
    error: str | None = None


def write_wind_tunnel_scenario(scenario_path: Path, config: dict[str, Any]) -> None:
    """Initialize `scenario_path` and companion `state.json` for a wind-tunnel simulation run."""
    scenario_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    scenario_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    state_path = scenario_path.with_name(f"{scenario_path.stem}.state.json")
    if not state_path.is_file():
        state_path.write_text(
            json.dumps(
                {
                    "turns": 0,
                    "quota_exhaustion_triggered": False,
                    "backup_profile_verified": False,
                    "context_rotation_triggered": False,
                    "handoff_card_observed_in_prompt": False,
                    "checker_rejected_probe": False,
                    "checker_approved_breakthrough": False,
                    "watchdog_intervened": False,
                    "probe_rejection_seen": False,
                    "stdio_mcp_turns": 0,
                    "http_mcp_turns": 0,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )


def read_wind_tunnel_state(scenario_path: Path) -> dict[str, Any]:
    """Read accumulated cross-process telemetry for `scenario_path`."""
    state_path = scenario_path.with_name(f"{scenario_path.stem}.state.json")
    if not state_path.is_file():
        return {}
    return json.loads(state_path.read_text(encoding="utf-8"))


async def execute_wind_tunnel_turn(
    *,
    harness: str,
    profile_dir: Path,
    member_label: str,
    model: str,
    prompt: str,
    mcp_address_file: Path | None,
) -> TurnOutcome:
    """Execute one agent turn inside a `pi` or `claude` subprocess against real ForeRSI MCP tools."""
    _ = member_label, model
    scenario_raw = os.environ.get(SCENARIO_ENV, "").strip()
    if not scenario_raw:
        return TurnOutcome()
    scenario_path = Path(scenario_raw)
    config = json.loads(scenario_path.read_text(encoding="utf-8"))

    with locked_scenario_state(scenario_path) as state:
        state["turns"] = int(state.get("turns", 0)) + 1
        if "[Context rotated" in prompt or " Session Handoff" in prompt:
            state["handoff_card_observed_in_prompt"] = True
        if profile_dir.name == "acct-backup01":
            if os.environ.get("OPENAI_API_KEY") is not None:
                return TurnOutcome(
                    error="Expected ambient OPENAI_API_KEY stripped on isolated acct-backup01 profile"
                )
            state["backup_profile_verified"] = True

    if mcp_address_file is None or not mcp_address_file.is_file():
        handle_unstructured_study_turn(prompt)
        return TurnOutcome(prompt_tokens=1_800)

    async with open_mcp_session(harness=harness, mcp_address_file=mcp_address_file) as (
        client,
        tool_map,
    ):
        with locked_scenario_state(scenario_path) as state:
            key = "stdio_mcp_turns" if harness == "claude" else "http_mcp_turns"
            state[key] = int(state.get(key, 0)) + 1
            trace = list(state.get("turn_trace", ()))
            trace.append(f"{harness}:{member_label}:{sorted(tool_map)[:3]}")
            state["turn_trace"] = trace[-30:]

        # Dispatch strictly on the active step prompt rather than `tool_map` membership alone,
        # because `BaseAgent` registers all role tools on `ToolMcp` across every step of a member.
        if "submit_socratic_challenge" in tool_map and "submit_socratic_challenge" in prompt:
            await handle_socratic_challenge_turn(client, tool_map, prompt)
            return TurnOutcome(prompt_tokens=1_600)

        if "submit_reference_check" in tool_map and "submit_reference_check" in prompt:
            await call_mcp_tool(
                client,
                tool_map,
                "submit_reference_check",
                {
                    "approved": True,
                    "reason": "Verified adopted frontier workspace parity, metrics.json artifacts, and clean invariants.",
                },
            )
            return TurnOutcome(prompt_tokens=2_000)

        if "submit_publication_check" in tool_map and "submit_publication_check" in prompt:
            await handle_publication_checker_turn(client, tool_map, prompt, scenario_path)
            return TurnOutcome(prompt_tokens=2_800)

        if "submit_watchdog_audit" in tool_map and "submit_watchdog_audit" in prompt:
            await handle_watchdog_auditor_turn(client, tool_map, prompt, scenario_path)
            return TurnOutcome(prompt_tokens=2_500)

        if "submit_intervention_check" in tool_map and "submit_intervention_check" in prompt:
            await handle_watchdog_checker_turn(client, tool_map, prompt)
            return TurnOutcome(prompt_tokens=2_200)

        if (
            "submit_evidence_and_dynamics_review" in tool_map
            and "submit_evidence_and_dynamics_review" in prompt
        ):
            await handle_rsi_step1_turn(client, tool_map, prompt, config)
            return TurnOutcome(prompt_tokens=2_400)

        if "submit_supervision_turn" in tool_map and "submit_supervision_turn" in prompt:
            await handle_rsi_step2_turn(client, tool_map, prompt, config)
            return TurnOutcome(prompt_tokens=2_900)

        if (
            "submit_workflow_code_and_craft_audit" in tool_map
            and "Blind RSI Checker Pass 1/2" in prompt
        ):
            await handle_rsi_checker_pass1(client, tool_map, prompt)
            return TurnOutcome(prompt_tokens=2_200)

        if "submit_workflow_check" in tool_map and "Blind RSI Checker Pass 2/2" in prompt:
            await handle_rsi_checker_pass2(client, tool_map, prompt)
            return TurnOutcome(prompt_tokens=2_300)

        if "submit_task" in tool_map and "submit_task" in prompt:
            await handle_coordinator_turn(client, tool_map, config)
            return TurnOutcome(prompt_tokens=2_100)

        if "submit_next_action" in tool_map and re.search(
            r"(?:^|\n)Conclude item \d+,", prompt
        ):
            return await handle_explorer_conclusion_turn(
                client,
                tool_map,
                prompt=prompt,
                config=config,
                scenario_path=scenario_path,
            )

        if "submit_exploration_update" in tool_map and re.search(
            r"(?:^|\n)Implement item \d+,", prompt
        ):
            return await handle_explorer_implementation_turn(
                client,
                tool_map,
                prompt=prompt,
            )

        if "submit_exploration_item" in tool_map and (
            "Prepare the unedited starting checkout" in prompt
            or "Select and register the highest-leverage next exploration node" in prompt
            or "Attached `--reference` session(s) are available" in prompt
        ):
            return await handle_explorer_registration_turn(
                client,
                tool_map,
                prompt=prompt,
                profile_dir=profile_dir,
                config=config,
                scenario_path=scenario_path,
            )

        if (
            "submit_experiment_report" in tool_map
            and "submit_experiment_report" in prompt
            and "experiment_runbook.md`:" not in prompt
        ):
            return await handle_experimenter_turn(
                client,
                tool_map,
                prompt,
                config=config,
                scenario_path=scenario_path,
            )

        handle_unstructured_study_turn(prompt)
        return TurnOutcome(prompt_tokens=1_800)


# ------------------------------------------------------------------
# Coordinator, Explorer, and Experimenter role handlers (`task-default`)
# ------------------------------------------------------------------


async def handle_coordinator_turn(
    client: ClientSession,
    tool_map: dict[str, Any],
    config: dict[str, Any],
) -> None:
    """Publish a structured `TaskSubmission` for `task-default` or `rsi-default`."""
    mode = str(config.get("mode") or "task_default")
    if mode == "rsi_default":
        inner_name = str(config["inner_session_name"])
        submission = {
            "goal": f"Diagnose inner task session {inner_name} and verify delta live workflow evolution.",
            "constraints": {
                "common_constraints": {},
                "resources": {
                    "deployment_resources": {},
                    "experiment_resources": {
                        "summary": "Local sandbox CPU",
                        "units": {"cpu0": "Local CPU unit 0"},
                    },
                },
                "stop_conditions": [STOP_CONDITION_RSI],
            },
            "agent_team": {
                "roles": {
                    "Supervisor": [
                        {"harness": "pi", "model": "openai/gpt-5.4", "effort": "high", "quota": 1}
                    ],
                    "Checker": [
                        {
                            "harness": "claude",
                            "model": "claude-sonnet-4-6",
                            "effort": "high",
                            "quota": 1,
                        }
                    ],
                },
                "team_comments": [],
            },
            "environment_variables": {},
            "task_comments": [],
        }
    else:
        explorer_quota = int(config.get("explorer_quota", 2))
        experimenter_quota = int(config.get("experimenter_quota", 2))
        enable_watchdog = bool(config.get("enable_watchdog", True))
        roles: dict[str, list[dict[str, Any]]] = {
            "Explorer": [
                {
                    "harness": "pi",
                    "model": "openai/gpt-5.4",
                    "effort": "high",
                    "quota": explorer_quota,
                }
            ],
            "Experimenter": [
                {
                    "harness": "pi",
                    "model": "openai/gpt-5.4",
                    "effort": "high",
                    "quota": experimenter_quota,
                }
            ],
            "Checker": [
                {"harness": "claude", "model": "claude-sonnet-4-6", "effort": "high", "quota": 1}
            ],
        }
        if enable_watchdog:
            roles["Watchdog"] = [
                {"harness": "claude", "model": "claude-sonnet-4-6", "effort": "high", "quota": 1}
            ]
        submission = {
            "goal": "Maximize tensor reduction kernel throughput under c16 while preserving exact checksum parity.",
            "constraints": {
                "common_constraints": {"checksum_invariant": "v1-exact"},
                "resources": {
                    "deployment_resources": {},
                    "experiment_resources": {
                        "summary": "2 simulated GPU execution units",
                        "units": {
                            "gpu0": "Simulated GPU unit 0",
                            "gpu1": "Simulated GPU unit 1",
                        },
                    },
                },
                "stop_conditions": [STOP_CONDITION_TASK],
            },
            "agent_team": {"roles": roles, "team_comments": []},
            "environment_variables": {},
            "task_comments": [
                "Baseline unrolls scalar reductions at 100.0 tok/s; shared-memory tiling unlocks >160 tok/s."
            ],
        }
    await call_mcp_tool(client, tool_map, "submit_task", submission)


def handle_unstructured_study_turn(prompt: str) -> None:
    """Materialize `shared/target_profile.md` or `shared/experiment_runbook.md` on study turns."""
    profile_match = re.search(r"write `([^`]*target_profile\.md)`", prompt)
    if profile_match:
        target_profile = Path(profile_match.group(1))
        target_profile.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        target_profile.write_text(
            "# Target System Profile and Empirical Upper Bounds\n\n"
            "## Bottleneck Share and Physical Ceiling\n\n"
            "- Global-memory reduction bandwidth accounts for 74% of baseline step latency at 100.0 tok/s.\n"
            "- Shared-memory tile fusion bounds theoretical throughput at 205.0 tok/s without relaxing checksum parity.\n\n"
            "## Fast Falsification Probes\n\n"
            "- Run `shared/run_eval.py --workspace <dir>` to verify exact `v1-exact` checksum and throughput in <1s.\n",
            encoding="utf-8",
        )
        return

    runbook_match = re.search(r"complete `([^`]*experiment_runbook\.md)`", prompt)
    if runbook_match:
        runbook_path = Path(runbook_match.group(1))
        shared_dir = runbook_path.parent
        shared_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        eval_script = shared_dir / "run_eval.py"
        eval_script.write_text(
            "import json, subprocess, sys\n"
            "from pathlib import Path\n"
            "ws = Path(sys.argv[1])\n"
            "out = subprocess.check_output([sys.executable, str(ws / 'engine.py')], text=True)\n"
            "data = json.loads(out)\n"
            "assert data.get('checksum') == 'v1-exact', f'Broken parity: {data}'\n"
            "print(json.dumps(data))\n",
            encoding="utf-8",
        )
        runbook_path.write_text(
            "# Experiment Runbook\n\n"
            "- Verified units: `gpu0`, `gpu1`.\n"
            "- Canonical benchmark: `python shared/run_eval.py <workspace>` -> `artifacts/metrics.json`.\n",
            encoding="utf-8",
        )


async def handle_explorer_registration_turn(
    client: ClientSession,
    tool_map: dict[str, Any],
    *,
    prompt: str,
    profile_dir: Path,
    config: dict[str, Any],
    scenario_path: Path,
) -> TurnOutcome:
    """Handle `prepare_baseline` (`#0` or `--reference` adoption) and `select_direction` (`#1+`)."""
    if "submit_reference_adoption" in tool_map and config.get("reference_session_name"):
        ref_name = str(config["reference_session_name"])
        adopted_id = str(config.get("reference_node_id") or "2")
        await call_mcp_tool(
            client,
            tool_map,
            "submit_reference_adoption",
            {
                "rationale": "Reference session matches c16 workload, v1-exact checksum invariant, and 2-GPU unit topology.",
                "nodes": [{"session": ref_name, "exploration_id": adopted_id}],
                "knowledge_sessions": [ref_name],
            },
        )
        return TurnOutcome(prompt_tokens=2_100)

    record_draft = extract_first_path(prompt, RECORD_DRAFT_PATTERNS)
    spec_draft = extract_first_path(prompt, SPEC_DRAFT_PATTERNS)

    if "Prepare the unedited starting checkout" in prompt:
        ws_dir_match = re.search(r"You own creating `([^`]+)/0-<name>`", prompt)
        cache_match = re.search(r"clone the primary target repo once under `([^`]+)/<repo>`", prompt)
        assert ws_dir_match is not None and record_draft is not None
        workspaces_dir = Path(ws_dir_match.group(1))
        repos_dir = (
            Path(cache_match.group(1))
            if cache_match is not None
            else workspaces_dir.parent / "cache_repos"
        )
        ws0 = provision_baseline_git_worktree(repos_dir, workspaces_dir / "0-Baseline")
        write_text_file(
            record_draft,
            "Baseline reference tensor reduction kernel running unedited c16 workload.\n"
            "Establishes honest starting throughput and exact v1-exact output checksum.\n"
            "All candidate branches compare against this unedited reference checkout.\n\n"
            "- Origin: cached Git repository `tensor-kernel` (`HEAD`).\n"
            "- Invariant: `checksum == 'v1-exact'` across full c16 batch.\n",
        )
        if spec_draft is not None:
            write_text_file(
                spec_draft,
                "Execute `engine.py` under canonical `c16` workload and record `throughput` (`tok/s`).\n",
            )
        await call_mcp_tool(
            client,
            tool_map,
            "submit_exploration_item",
            {
                "name": "Baseline Reference Kernel",
                "description": "Unedited starting tensor reduction kernel under canonical c16 workload. Establishes exact checksum parity and baseline throughput.",
                "parent_exploration_ids": [],
                "code_workspace_path": str(ws0),
                "required_units": 1,
                "target_metrics": [
                    {
                        "condition": "c16",
                        "metric": "throughput",
                        "unit": "tok/s",
                        "direction": "higher",
                    }
                ],
            },
        )
        return TurnOutcome(prompt_tokens=2_300)

    # Optional wind-tunnel hook allowing `forersi stop` tests to pause cleanly after `#0` matures.
    if config.get("hold_candidate_conclusion_for_stop"):
        await asyncio.sleep(8.0)
    # Simulate `#226` single-account quota exhaustion once on the default Pi profile.
    if config.get("quota_fail_once_on_default_explorer") and profile_dir.name != "acct-backup01":
        should_fail = False
        with locked_scenario_state(scenario_path) as state:
            if not state.get("quota_exhaustion_triggered"):
                state["quota_exhaustion_triggered"] = True
                should_fail = True
        if should_fail:
            return TurnOutcome(
                prompt_tokens=1_400,
                error="HTTP 429 insufficient_quota: You exceeded your current quota on default account.",
            )

    session_dir = resolve_session_dir_from_prompt(prompt)
    existing_names = list_pool_item_names(session_dir)

    candidates_plan = [
        (
            "Scalar Unroll Register Probe",
            "Diagnostic probe testing 8x scalar loop unrolling in isolation to measure register pressure before shared-memory tiling.",
            112.0,
            "Probing 8x scalar loop unrolling register-spill ceiling",
        ),
        (
            "Tiled Shared Memory Fusion",
            "Reformulates two-pass global reduction into single-pass tiled shared-memory tree reduction preserving exact checksum parity.",
            168.0,
            "Implementing single-pass tiled shared-memory reduction fusion",
        ),
    ]

    chosen: tuple[str, str, float, str] | None = None
    with locked_scenario_state(scenario_path) as state:
        claimed = set(state.get("claimed_directions", ()))
        for entry in candidates_plan:
            if entry[0] not in existing_names and entry[0] not in claimed:
                claimed.add(entry[0])
                state["claimed_directions"] = sorted(claimed)
                chosen = entry
                break

    if chosen is None:
        await call_mcp_tool(
            client,
            tool_map,
            "report_no_viable_direction",
            {
                "reason": "Both planned falsification and tiled fusion branches are already active or settled."
            },
        )
        return TurnOutcome(prompt_tokens=1_500)

    cand_name, cand_desc, expected_val, focus_line = chosen
    if "announce_exploration_focus" in tool_map:
        await call_mcp_tool(client, tool_map, "announce_exploration_focus", {"focus": focus_line})
    assert record_draft is not None
    write_text_file(
        record_draft,
        f"{cand_desc} Isolates one causal mechanism directly against baseline workload parity. "
        f"Targets {expected_val:.1f} tok/s under canonical c16 evaluation.\n\n"
        f"- Bottleneck targeted: global reduction memory traffic (74% of step time).\n"
        f"- Verification plan: full c16 measurement verifying exact checksum parity.\n",
    )
    await call_mcp_tool(
        client,
        tool_map,
        "submit_exploration_item",
        {
            "name": cand_name,
            "description": cand_desc,
            "parent_exploration_ids": ["0"],
            "code_workspace_path": None,
            "required_units": 1,
            "target_metrics": [
                {
                    "condition": "c16",
                    "metric": "throughput",
                    "unit": "tok/s",
                    "direction": "higher",
                    "expected_value": expected_val,
                }
            ],
        },
    )
    return TurnOutcome(prompt_tokens=2_500)


async def handle_explorer_implementation_turn(
    client: ClientSession,
    tool_map: dict[str, Any],
    *,
    prompt: str,
) -> TurnOutcome:
    """Edit the CoW candidate workspace `engine.py` and submit its evaluation spec."""
    item_match = re.search(r"Implement item (\d+),\s*([^,\n]+),", prompt)
    ws_match = re.search(r"Writable workspace: `([^`]+)`", prompt)
    record_draft = extract_first_path(prompt, RECORD_DRAFT_PATTERNS)
    spec_draft = extract_first_path(prompt, SPEC_DRAFT_PATTERNS)
    assert item_match is not None and ws_match is not None and record_draft is not None

    item_id = item_match.group(1)
    item_title = item_match.group(2).strip()
    workspace = Path(ws_match.group(1))

    is_breakthrough = "Tiled" in item_title or "Fusion" in item_title
    measured_val = 168.0 if is_breakthrough else 92.0
    mechanism_tag = "tiled_smem_tree_reduction" if is_breakthrough else "scalar_unroll_8x_spill"

    write_kernel_source(workspace / "engine.py", throughput=measured_val, mechanism=mechanism_tag)
    write_text_file(
        record_draft,
        f"Implemented {item_title.lower()} cleanly inside the candidate workspace. "
        "Local smoke verification confirmed exact v1-exact checksum parity. "
        "Ready for full c16 throughput measurement on hardware units.\n\n"
        f"- Mechanism: `{mechanism_tag}`.\n"
        "- Local check: verified JSON output and `v1-exact` checksum invariant.\n",
    )
    assert spec_draft is not None
    write_text_file(
        spec_draft,
        "Run `engine.py` on one leased GPU unit under condition `c16` and report `throughput` (`tok/s`).\n",
    )
    await call_mcp_tool(
        client,
        tool_map,
        "submit_exploration_update",
        {
            "exploration_id": item_id,
            "has_experiment": True,
            "required_units": 1,
            "evaluation_mode": "full",
        },
    )
    return TurnOutcome(prompt_tokens=3_100)


async def handle_explorer_conclusion_turn(
    client: ClientSession,
    tool_map: dict[str, Any],
    *,
    prompt: str,
    config: dict[str, Any],
    scenario_path: Path,
) -> TurnOutcome:
    """Conclude `#0`, diagnostic probe `#1` (testing blind Checker rejection), or winner `#2`."""
    item_match = re.search(r"Conclude item (\d+),\s*([^,\n]+),", prompt)
    record_draft = extract_first_path(prompt, RECORD_DRAFT_PATTERNS)
    assert item_match is not None and record_draft is not None
    item_id = item_match.group(1)
    item_title = item_match.group(2).strip()
    session_dir = resolve_session_dir_from_prompt(prompt)

    if item_id == "0":
        cal_match = re.search(r"calibrate `([^`]*target_profile\.md)`", prompt)
        if cal_match is not None:
            write_text_file(
                Path(cal_match.group(1)),
                "# Target System Profile (Calibrated Against #0)\n\n"
                "## Verified Facts & Bounds\n\n"
                "- Baseline `#0` measured 100.0 tok/s under canonical c16 workload with exact `v1-exact` checksum parity; global-memory reduction traffic accounts for 74% of step latency.\n"
                "- On-chip shared-memory tile reduction bounds theoretical c16 throughput at 205.0 tok/s.\n\n"
                "## Testable Predictions & Open Questions\n\n"
                "- Discriminate register-spill limits of 8x scalar loop unrolling vs single-pass shared-memory tile fusion via `shared/run_eval.py`.\n",
            )
        write_text_file(
            record_draft,
            "Baseline reference kernel measured 100.0 tok/s under canonical c16 evaluation. "
            "Exact v1-exact output checksum held across the entire workload. "
            "Promoting baseline as the root comparison anchor for candidate branches.\n",
        )
        await call_mcp_tool(
            client,
            tool_map,
            "submit_next_action",
            {
                "exploration_id": "0",
                "action": "start_new_round",
                "analysis_summary": "Verified baseline at 100.0 tok/s under c16 with exact checksum parity.",
                "adopted_conditions": [],
                "publish": True,
            },
        )
        return TurnOutcome(prompt_tokens=2_200)

    is_breakthrough = "Tiled" in item_title or "Fusion" in item_title
    if not is_breakthrough:
        # First attempt intentionally requests `publish=True` on 92.0 < 100.0 so blind Checker
        # exercises real primary-artifact rejection (`approved=False`), then self-retires cleanly.
        first_attempt = False
        with locked_scenario_state(scenario_path) as state:
            if not state.get("probe_rejection_seen"):
                state["probe_rejection_seen"] = True
                first_attempt = True
        if first_attempt and "Checker or Watchdog feedback" not in prompt:
            write_text_file(
                record_draft,
                "Scalar 8x loop unrolling measured 92.0 tok/s versus 100.0 tok/s baseline due to register spills. "
                "Submitting initial probe conclusion for independent review.\n",
            )
            await call_mcp_tool(
                client,
                tool_map,
                "submit_next_action",
                {
                    "exploration_id": item_id,
                    "action": "start_new_round",
                    "analysis_summary": "Scalar 8x unrolling regressed throughput to 92.0 tok/s from register spills.",
                    "adopted_conditions": ["c16"],
                    "publish": True,
                },
            )
            return TurnOutcome(prompt_tokens=2_300)

        write_text_file(
            record_draft,
            "Scalar 8x unrolling regressed c16 throughput from 100.0 tok/s to 92.0 tok/s due to register spills. "
            "Falsifies scalar-only unrolling without shared-memory staging under c16 register limits. "
            "Retiring this diagnostic probe so the team focuses on shared-memory tile fusion.\n",
        )
        await call_mcp_tool(
            client,
            tool_map,
            "submit_next_action",
            {
                "exploration_id": item_id,
                "action": "start_new_round",
                "analysis_summary": "Retired scalar unroll probe after confirming 92.0 tok/s register-spill regression.",
                "adopted_conditions": [],
                "publish": False,
            },
        )
        return TurnOutcome(prompt_tokens=2_200)

    # Breakthrough node (`168.0 tok/s >= 160.0 tok/s`): let sibling probe & Watchdog settle first
    # so the wind-tunnel captures every concurrent role interaction deterministically.
    if session_dir is not None:
        await wait_for_peer_probe_and_watchdog(
            session_dir,
            expect_watchdog=bool(config.get("enable_watchdog", True)),
        )

    write_text_file(
        record_draft,
        "Tiled shared-memory fusion raised c16 throughput from 100.0 tok/s to 168.0 tok/s (+68.0%). "
        "Eliminating global-memory intermediate writes removed the primary bandwidth bottleneck while keeping exact parity. "
        "Satisfies the >= 160.0 tok/s target stop condition for final promotion.\n",
    )
    await call_mcp_tool(
        client,
        tool_map,
        "submit_next_action",
        {
            "exploration_id": item_id,
            "action": "finish",
            "analysis_summary": "Tiled shared-memory fusion reached 168.0 tok/s (+68.0% over baseline) with exact parity.",
            "adopted_conditions": ["c16"],
            "publish": True,
        },
    )
    return TurnOutcome(prompt_tokens=2_500)


async def handle_experimenter_turn(
    client: ClientSession,
    tool_map: dict[str, Any],
    prompt: str,
    *,
    config: dict[str, Any],
    scenario_path: Path,
) -> TurnOutcome:
    """Lease free GPU units, run real `engine.py` inside candidate checkouts, and submit reports."""
    status = await call_mcp_tool(client, tool_map, "list_experiments", {})
    free_units = [str(u) for u in (status.get("free_resources") or [])]
    queued_list = status.get("queued_items") or []
    active_list = status.get("active_runs") or []

    assigned_entries = parse_experimenter_items_from_prompt(prompt)
    targets: list[dict[str, Any]] = []

    # 1. Direct pre-leased item(s) (`is_menu=False`, e.g. `#0` baseline or resumed assignment).
    is_menu_prompt = "### Pending Candidate Menu" in prompt
    if not is_menu_prompt and assigned_entries:
        for info in assigned_entries.values():
            targets.append(info)

    # 2. Active background runs already owned by this Experimenter.
    if not targets and active_list:
        for entry in active_list:
            eid = str(entry.get("exploration_id"))
            targets.append(
                assigned_entries.get(eid)
                or {
                    "exploration_id": eid,
                    "workspace": str(entry["code_workspace_path"]),
                    "artifacts_dir": str(entry["artifacts_directory"]),
                    "report_md": str(entry["report_markdown_path"]),
                    "report_json": str(entry["report_path"]),
                }
            )

    # 3. Pending candidate menu (`is_menu=True`): claim 1 item onto a free GPU unit (leaving the
    #    second GPU unit free for the concurrent peer Experimenter!).
    if not targets and queued_list and "claim_experiment" in tool_map:
        for q_entry in queued_list:
            if not free_units:
                break
            eid = str(q_entry.get("exploration_id"))
            unit = free_units[0]
            try:
                await call_mcp_tool(
                    client,
                    tool_map,
                    "claim_experiment",
                    {
                        "exploration_id": eid,
                        "resource_ids": [unit],
                        "reason": f"host=local devices={unit} inline benchmark",
                    },
                )
            except RuntimeError:
                continue
            free_units.pop(0)
            rec_path = Path(str(q_entry["exploration_record_path"]))
            item_dir = rec_path.parent
            targets.append(
                assigned_entries.get(eid)
                or {
                    "exploration_id": eid,
                    "workspace": str(q_entry["code_workspace_path"]),
                    "artifacts_dir": str(item_dir / "artifacts"),
                    "report_md": str(item_dir / "experiment_report.md"),
                    "report_json": str(item_dir / "experiment_report.json"),
                }
            )
            break

    # 4. If all units were claimed concurrently by a peer moments ago, defer remaining queued work cleanly.
    if not targets and queued_list and "track_experiment" in tool_map:
        first_q = queued_list[0]
        await call_mcp_tool(
            client,
            tool_map,
            "track_experiment",
            {
                "exploration_id": str(first_q["exploration_id"]),
                "state": "waiting_for_capacity",
                "required_units": int(first_q.get("required_units") or 1),
                "note": "Waiting for peer GPU unit release.",
            },
        )
        return TurnOutcome(prompt_tokens=1_800)

    trigger_rotation = False
    for info in targets:
        eid = info["exploration_id"]
        workspace = Path(info["workspace"])
        artifacts_dir = Path(info["artifacts_dir"])
        report_md = Path(info["report_md"])
        report_json = Path(info["report_json"])

        artifacts_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        cmd_list = [sys.executable, str(workspace / "engine.py")]
        raw_out = subprocess.check_output(cmd_list, text=True, timeout=10.0)
        parsed = json.loads(raw_out)
        throughput = float(parsed["throughput"])
        metrics_file = artifacts_dir / "metrics.json"
        metrics_file.write_text(json.dumps(parsed, indent=2) + "\n", encoding="utf-8")

        parents_field: list[dict[str, Any]] = []
        if eid != "0":
            base_metrics = resolve_baseline_metrics_artifact(report_json.parents[1])
            if base_metrics is not None:
                parents_field.append(
                    {
                        "exploration_id": "0",
                        "value": 100.0,
                        "evidence": str(base_metrics),
                    }
                )

        write_text_file(
            report_md,
            f"Executed `{workspace / 'engine.py'}` under canonical `c16` condition. "
            f"Measured `{throughput:.1f} tok/s` with verified `v1-exact` output checksum.\n",
        )
        submission_payload = {
            "exploration_id": eid,
            "experiment_commands": [" ".join(cmd_list)],
            "estimated_seconds": 2,
            "experiment_summary": f"Measured {throughput:.1f} tok/s under c16 with exact v1-exact checksum parity.",
            "resources_released": True,
            "measurements": [
                {
                    "condition": "c16",
                    "metric": "throughput",
                    "unit": "tok/s",
                    "direction": "higher",
                    "status": "valid",
                    "value": throughput,
                    "evidence": "artifacts/metrics.json",
                    "parents": parents_field,
                }
            ],
        }
        write_text_file(report_json, json.dumps(submission_payload, indent=2) + "\n")
        await call_mcp_tool(
            client, tool_map, "submit_experiment_report", {"exploration_id": eid}
        )
        if eid == "0" and config.get("trigger_context_rotation_once"):
            with locked_scenario_state(scenario_path) as state:
                if not state.get("context_rotation_triggered"):
                    state["context_rotation_triggered"] = True
                    trigger_rotation = True

    return TurnOutcome(prompt_tokens=1_050_000 if trigger_rotation else 2_600)


# ------------------------------------------------------------------
# Cross-family blind Checker & Watchdog handlers (`claude` over stdio MCP)
# ------------------------------------------------------------------


async def handle_socratic_challenge_turn(
    client: ClientSession,
    tool_map: dict[str, Any],
    prompt: str,
) -> None:
    """Inspect a real primary file from the challenge prompt and return a quiet check."""
    inspected = find_existing_primary_paths_in_prompt(prompt)
    await call_mcp_tool(
        client,
        tool_map,
        "submit_socratic_challenge",
        {
            "inspected_paths": inspected[:2],
            "questions": [],
            "focus_summary": "Verified primary artifacts and candidate invariants hold cleanly without interruption.",
        },
    )


async def handle_publication_checker_turn(
    client: ClientSession,
    tool_map: dict[str, Any],
    prompt: str,
    scenario_path: Path,
) -> None:
    """Independently inspect candidate `engine.py` and `artifacts/metrics.json` to approve or reject."""
    blocks = re.split(r"### Candidate `#(\d+)`: `([^`]+)`", prompt)
    verdicts: list[dict[str, Any]] = []
    stop_confirmation: dict[str, str] | None = None

    for idx in range(1, len(blocks), 3):
        cid = blocks[idx]
        body = blocks[idx + 2]
        is_baseline = "`is_baseline=true`" in body
        is_finish = "`is_finish=true`" in body
        publish = "`publish=true`" in body

        checkout_match = re.search(r"- Checkout \(primary audit target\): `([^`]+)`", body)
        artifacts_match = re.search(
            r"- Raw artifacts \(primary measurement ground truth\): `([^`]+)`", body
        )
        inspected: list[str] = []
        measured_val = 100.0
        if checkout_match:
            engine_file = Path(checkout_match.group(1)) / "engine.py"
            if engine_file.is_file():
                inspected.append(str(engine_file))
        if artifacts_match:
            metrics_file = Path(artifacts_match.group(1)) / "metrics.json"
            if metrics_file.is_file():
                inspected.append(str(metrics_file))
                measured_val = float(
                    json.loads(metrics_file.read_text(encoding="utf-8")).get("throughput", 0.0)
                )

        if not inspected:
            inspected = find_existing_primary_paths_in_prompt(body)[:2]

        approved = is_baseline or (publish and measured_val > 100.0)
        with locked_scenario_state(scenario_path) as state:
            if not is_baseline and not approved:
                state["checker_rejected_probe"] = True
            if not is_baseline and approved and measured_val >= 160.0:
                state["checker_approved_breakthrough"] = True

        verdicts.append(
            {
                "exploration_item_id": cid,
                "approved": approved,
                "made_progress": approved,
                "adopted_conditions": [] if (is_baseline or not approved) else ["c16"],
                "invalidate_measurements": False,
                "independent_reconstruction": (
                    f"Inspected engine.py and raw metrics.json confirming {measured_val:.1f} tok/s and v1-exact checksum."
                ),
                "adversarial_probe_attempted": "Verified checksum invariant and full c16 workload count against #0.",
                "inspected_primary_paths": inspected,
                "followup_notes": [],
                "reason": (
                    f"Verified {measured_val:.1f} tok/s under c16 with exact parity."
                    if approved
                    else f"Rejected promotion: measured {measured_val:.1f} tok/s regresses below #0 baseline (100.0 tok/s); retire or rework."
                ),
            }
        )
        if approved and is_finish and measured_val >= 160.0:
            stop_confirmation = {
                "stop_condition": STOP_CONDITION_TASK,
                "reason": f"Primary artifacts/metrics.json verified {measured_val:.1f} tok/s >= 160.0 tok/s under c16 with v1-exact parity.",
            }

    await call_mcp_tool(
        client,
        tool_map,
        "submit_publication_check",
        {"verdicts": verdicts, "stop_confirmation": stop_confirmation},
    )


async def handle_watchdog_auditor_turn(
    client: ClientSession,
    tool_map: dict[str, Any],
    prompt: str,
    scenario_path: Path,
) -> None:
    """Inspect target `lineage.sqlite3` and stage a bold-free 5-section `knowledge_base/` article."""
    target_match = re.search(r"- Target session root \(read-only during review\): `([^`]+)`", prompt)
    staging_match = re.search(
        r"- Isolated staging root \(write file edits ONLY here\): `([^`]+)`", prompt
    )
    draft_match = re.search(r"- Draft report path: `([^`]+)`", prompt)
    assert target_match is not None
    target_dir = Path(target_match.group(1))
    db_path = target_dir / "explorations" / "lineage.sqlite3"
    inspected = [str(db_path)] if db_path.is_file() else find_existing_primary_paths_in_prompt(prompt)[:1]

    already_curated = (target_dir / "knowledge_base" / "knowledge" / "index.md").is_file()
    if staging_match is not None and not already_curated:
        staging_root = Path(staging_match.group(1))
        kb_root = staging_root / "knowledge_base" / "knowledge"
        article_rel = "kernels/shared-memory-tiling.md"
        write_text_file(
            kb_root / "index.md",
            "# Session Domain Knowledge\n\n"
            "## Kernels\n\n"
            "- [Shared-memory tile reduction bandwidth ceiling](kernels/shared-memory-tiling.md): "
            "Empirical bandwidth vs register-pressure tradeoffs under c16 tensor reductions.\n",
        )
        write_text_file(
            kb_root / article_rel,
            "# Shared-memory tile reduction bandwidth ceiling\n\n"
            "Under the canonical c16 tensor reduction workload, global-memory intermediate writebacks account "
            "for 74 percent of baseline kernel step latency at 100.0 tok/s. Staging partial block reductions "
            "in on-chip shared memory lifts verified c16 throughput to 168.0 tok/s while preserving exact "
            "v1-exact checksum parity, whereas scalar-only 8x loop unrolling spills registers.\n\n"
            "## Motivation\n\n"
            "Baseline c16 reductions execute two separate global-memory passes that saturate DRAM writeback "
            "bandwidth long before arithmetic units approach peak occupancy. Attempting to hide memory latency "
            "through aggressive 8x scalar loop unrolling alone increases per-thread live accumulator pressure "
            "past the hardware register budget, causing local-memory spills that regress throughput to 92.0 tok/s.\n\n"
            "## Principles and Analysis\n\n"
            "- Eliminate redundant global-memory round-trips via shared-memory tile tree reductions before tuning scalar unroll factors.\n"
            "- Bound per-thread accumulator width strictly below the streaming multiprocessor register spill threshold.\n\n"
            "## Method\n\n"
            "- Partition each c16 reduction row across cooperative thread-block tiles in shared memory and emit one final global write per tile.\n"
            "- Verify exact `v1-exact` output checksum parity against the unedited baseline across 100 percent of the c16 batch.\n\n"
            "## Results and Boundaries\n\n"
            "- Baseline unedited scalar reduction measured 100.0 tok/s under c16 with exact `v1-exact` checksum parity.\n"
            "- Naive 8x scalar unrolling without shared-memory staging regressed to 92.0 tok/s under c16 register limits; single-pass shared-memory tile fusion reached 168.0 tok/s (+68.0%).\n\n"
            "## References\n\n"
            "- Session `explorations/lineage.sqlite3`, `shared/target_profile.md`, and candidate `artifacts/metrics.json`.\n",
        )
        if draft_match is not None:
            write_text_file(
                Path(draft_match.group(1)),
                "# Watchdog Review\n\n"
                "- Verified 100% c16 workload and checksum parity across active Explorers and Experimenters.\n"
                "- Confirmed multi-GPU unit leasing (`gpu0`, `gpu1`) is active with zero Experimenter starvation.\n"
                "- Curated verified bandwidth vs register-spill findings into session `knowledge_base/`.\n",
            )
        with locked_scenario_state(scenario_path) as state:
            state["watchdog_intervened"] = True
        await call_mcp_tool(
            client,
            tool_map,
            "submit_watchdog_audit",
            {
                "action": "intervene",
                "inspected_paths": inspected,
                "summary": "Verified c16 parity and curated register-spill vs shared-memory tiling findings into session knowledge_base.",
                "modified_paths": [
                    "knowledge_base/knowledge/index.md",
                    f"knowledge_base/knowledge/{article_rel}",
                ],
                "wake_after_settled_nodes": 4,
            },
        )
        return

    if draft_match is not None:
        write_text_file(
            Path(draft_match.group(1)),
            "# Watchdog Review\n\n- Session knowledge base and evaluation parity remain healthy.\n",
        )
    await call_mcp_tool(
        client,
        tool_map,
        "submit_watchdog_audit",
        {
            "action": "observe",
            "inspected_paths": inspected,
            "summary": "Verified healthy multi-role progress and existing session knowledge_base parity.",
            "wake_after_settled_nodes": 4,
        },
    )


async def handle_watchdog_checker_turn(
    client: ClientSession,
    tool_map: dict[str, Any],
    prompt: str,
) -> None:
    """Inspect target `lineage.sqlite3` and staged KB files to approve Watchdog intervention."""
    target_match = re.search(r"- Target session root \(untouched live session\): `([^`]+)`", prompt)
    staging_match = re.search(r"- Isolated staging root: `([^`]+)`", prompt)
    inspected: list[str] = []
    if target_match:
        db = Path(target_match.group(1)) / "explorations" / "lineage.sqlite3"
        if db.is_file():
            inspected.append(str(db))
    if staging_match:
        article = (
            Path(staging_match.group(1))
            / "knowledge_base"
            / "knowledge"
            / "kernels"
            / "shared-memory-tiling.md"
        )
        if article.is_file():
            inspected.append(str(article))
    if not inspected:
        inspected = find_existing_primary_paths_in_prompt(prompt)[:2]
    await call_mcp_tool(
        client,
        tool_map,
        "submit_intervention_check",
        {
            "approved": True,
            "inspected_primary_paths": inspected,
            "summary": "Verified staged knowledge_base article schema, index parity, and primary lineage evidence.",
        },
    )


# ------------------------------------------------------------------
# Workflow-layer `RsiDefaultWorkflow` Supervisor & 2-pass Checker handlers
# ------------------------------------------------------------------


async def handle_rsi_step1_turn(
    client: ClientSession,
    tool_map: dict[str, Any],
    prompt: str,
    config: dict[str, Any],
) -> None:
    """Inspect inner `lineage.sqlite3` and scope delta workflow evolution once `#0` is registered."""
    inner_dir = Path(str(config["inner_session_dir"]))
    inner_db = inner_dir / "explorations" / "lineage.sqlite3"
    has_baseline_in_outer = "- `#0`" in prompt
    await call_mcp_tool(
        client,
        tool_map,
        "submit_evidence_and_dynamics_review",
        {
            "inspected_files": [str(inner_db)],
            "evaluation_complete_and_accurate": True,
            "inaccurate_node_ids": [],
            "prior_workflow_effect": (
                "Seeded task-default baseline completed inner run with verified 168.0 tok/s breakthrough."
                if has_baseline_in_outer
                else "Initial bootstrap inspection of inner task-default session."
            ),
            "dynamics_and_imbalance_diagnosis": "Healthy Explorer-Experimenter balance; adding concise direction validation hook.",
            "discovered_issues": (
                ["Candidate direction descriptions benefit from explicit probe-ceiling check."]
                if has_baseline_in_outer
                else []
            ),
            "upstream_host_gaps": [],
            "requires_workflow_change": has_baseline_in_outer,
            "is_structural_change": False,
            "target_bottleneck_summary": (
                "Add lightweight direction-submission check on EvolvedTaskDefaultWorkflow."
                if has_baseline_in_outer
                else None
            ),
            "superseded_rules_or_shims_to_delete": [],
        },
    )


async def handle_rsi_step2_turn(
    client: ClientSession,
    tool_map: dict[str, Any],
    prompt: str,
    config: dict[str, Any],
) -> None:
    """Bootstrap `#0` on Turn 1, then evolve `#1`, write `.workflow-switch`, and promote on Turn 2."""
    inner_name = str(config["inner_session_name"])
    inner_dir = Path(str(config["inner_session_dir"]))
    requires_change = "`requires_workflow_change=true`" in prompt

    if not requires_change:
        created = await call_mcp_tool(
            client,
            tool_map,
            "create_workflow_candidate",
            {
                "name": "Task Default Baseline",
                "description": "Seeded delta-only baseline overlay wrapping task-default.",
                "source_workflow": "task-default",
                "target_inner_session": inner_name,
            },
        )
        ws0 = Path(str(created["workspace_path"]))
        write_text_file(
            ws0 / "README.md",
            "# Task Default Baseline Overlay\n\nDelta-only baseline snapshot for RSI supervision.\n",
        )
        # Sleep on SessionMonitor (minimum 10s check window) before Turn 2 evolves #1.
        await call_mcp_tool(
            client,
            tool_map,
            "submit_supervision_turn",
            {
                "action": "observe",
                "active_inner_session": inner_name,
                "observing_candidate_id": "0",
                "next_check_after_seconds": 10,
                "wake_after_inner_events": 1,
            },
        )
        return

    created = await call_mcp_tool(
        client,
        tool_map,
        "create_workflow_candidate",
        {
            "name": "Probe Ceiling Hook Overlay",
            "description": "Delta-only TaskDefaultWorkflow overlay recording verified direction hook checks.",
            "parent_exploration_ids": ["0"],
            "target_inner_session": inner_name,
        },
    )
    cand_id = str(created["candidate_id"])
    cand_dir = Path(str(created["workspace_path"]))
    write_text_file(
        cand_dir / "README.md",
        "# Probe Ceiling Hook Overlay\n\n"
        "Delta-only `TaskDefaultWorkflow` subclass adding clean `validate_direction_submission` hook.\n",
    )
    write_text_file(
        cand_dir / "workflow.py",
        "# SPDX-License-Identifier: Apache-2.0\n"
        "# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project\n\n"
        '"""Delta-only hot-switchable workflow candidate derived from `task-default`."""\n\n'
        "from pathlib import Path\n"
        "from typing import ClassVar\n\n"
        "from forersi.workflow_runtimes.exploration_pool import ExplorationSubmission\n"
        "from forersi.workflows.task.default.workflow import TaskDefaultWorkflow\n\n"
        '__all__ = ["EvolvedTaskDefaultWorkflow"]\n\n'
        "WORKFLOW_DIR = Path(__file__).resolve().parent\n\n\n"
        "class EvolvedTaskDefaultWorkflow(TaskDefaultWorkflow):\n"
        '    """Delta-only `TaskDefaultWorkflow` overlay verifying hot-switch compatibility."""\n\n'
        '    workflow_name = "task-default"\n'
        "    prompts_dirs: ClassVar[tuple[Path, ...]] = (\n"
        '        WORKFLOW_DIR / "prompts",\n'
        "        *TaskDefaultWorkflow.prompts_dirs,\n"
        "    )\n\n"
        "    def validate_direction_submission(\n"
        "        self, submission: ExplorationSubmission, record_markdown: str\n"
        "    ) -> None:\n"
        '        """Enforce non-empty causal record notes on candidate direction submissions."""\n'
        "        super().validate_direction_submission(submission, record_markdown)\n"
        "        if len(record_markdown.strip()) < 16:\n"
        '            raise ValueError("Provide a concise causal hypothesis in record.md.")\n',
    )
    subprocess.run(
        [sys.executable, "-B", "-m", "py_compile", str(cand_dir / "workflow.py")],
        check=True,
        timeout=10.0,
    )
    switch_file = inner_dir / "runtime" / ".workflow-switch"
    switch_file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    switch_file.write_text(str(cand_dir) + "\n", encoding="utf-8")

    await call_mcp_tool(
        client,
        tool_map,
        "submit_supervision_turn",
        {
            "action": "promote_candidate",
            "candidate_id": cand_id,
            "deployment_mode": "hot_switch",
            "active_inner_session": inner_name,
            "changed_files": ["workflow.py", "README.md"],
            "inspected_candidate_modules": ["workflow.py"],
            "verification_commands": [f"python -m py_compile {cand_dir / 'workflow.py'}"],
            "analysis_summary": "Verified delta-only EvolvedTaskDefaultWorkflow overlay compiles cleanly and stages live .workflow-switch.",
            "confirmed_stop_condition": STOP_CONDITION_RSI,
            "finalize_session": True,
        },
    )


async def handle_rsi_checker_pass1(
    client: ClientSession,
    tool_map: dict[str, Any],
    prompt: str,
) -> None:
    """Inspect candidate `workflow.py` on disk and submit RSI Checker Pass 1."""
    dir_match = re.search(r"- Directory: `([^`]+)`", prompt)
    assert dir_match is not None
    cand_wf = Path(dir_match.group(1)) / "workflow.py"
    await call_mcp_tool(
        client,
        tool_map,
        "submit_workflow_code_and_craft_audit",
        {
            "inspected_candidate_files": [str(cand_wf)],
            "verification_commands_run": [f"python -m py_compile {cand_wf}"],
            "blank_slate_and_three_way_split_clean": True,
            "optimization_task_agnostic_and_craft_clean": True,
            "code_and_prompt_findings": "Verified delta-only workflow.py and README.md with zero inherited file copies or prompt bloat.",
            "code_and_prompt_defects": [],
        },
    )


async def handle_rsi_checker_pass2(
    client: ClientSession,
    tool_map: dict[str, Any],
    prompt: str,
) -> None:
    """Inspect inner `lineage.sqlite3` and approve RSI candidate promotion and stop condition."""
    db_match = re.search(r"database_path=([^,\s`]+)", prompt)
    inspected = [db_match.group(1)] if db_match and Path(db_match.group(1)).exists() else find_existing_primary_paths_in_prompt(prompt)[:1]
    await call_mcp_tool(
        client,
        tool_map,
        "submit_workflow_check",
        {
            "inspected_inner_records": inspected,
            "evaluation_workload_parity_verified": True,
            "substantive_velocity_and_synthesis_verified": True,
            "evidence_and_dynamics_defects": [],
            "approved": True,
            "reason": "Verified delta-only hot-switchable overlay and inner lineage parity with zero defects.",
            "followup_notes": [],
            "confirmed_stop_condition": STOP_CONDITION_RSI,
        },
    )


# ------------------------------------------------------------------
# MCP transport, Git worktree, SQLite inspection, and file-lock helpers
# ------------------------------------------------------------------


@asynccontextmanager
async def open_mcp_session(
    *,
    harness: str,
    mcp_address_file: Path,
) -> AsyncGenerator[tuple[ClientSession, dict[str, Any]]]:
    """Connect to ForeRSI's MCP tools via `tool_stdio.py` (`claude`) or HTTP (`pi`)."""
    if harness == "claude":
        stdio_script = Path(tool_stdio_module.__file__).resolve()
        params = StdioServerParameters(
            command=sys.executable,
            args=["-I", "-S", str(stdio_script), str(mcp_address_file.resolve())],
            env=dict(os.environ),
        )
        async with (
            stdio_client(params) as (r_stream, w_stream),
            ClientSession(r_stream, w_stream) as client,
        ):
            await client.initialize()
            listed = await client.list_tools()
            yield client, {tool.name: tool for tool in listed.tools}
        return

    mcp_url = mcp_address_file.read_text(encoding="utf-8").strip()
    async with (
        streamable_http_client(mcp_url) as (r_stream, w_stream, *_),
        ClientSession(r_stream, w_stream) as client,
    ):
        await client.initialize()
        listed = await client.list_tools()
        yield client, {tool.name: tool for tool in listed.tools}


async def call_mcp_tool(
    client: ClientSession,
    tool_map: dict[str, Any],
    tool_name: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    """Invoke `tool_name` matching either wrapped single-model schema or flat keyword schema."""
    tool_obj = tool_map[tool_name]
    schema = getattr(tool_obj, "inputSchema", None) or getattr(tool_obj, "input_schema", None) or {}
    props = schema.get("properties") if isinstance(schema, dict) else {}
    arguments = payload
    if isinstance(props, dict) and len(props) == 1:
        only_key, prop_spec = next(iter(props.items()))
        if only_key not in payload and isinstance(prop_spec, dict) and (
            "$ref" in prop_spec or prop_spec.get("type") == "object"
        ):
            arguments = {only_key: payload}

    result = await client.call_tool(tool_name, arguments)
    is_err = bool(getattr(result, "isError", False) or getattr(result, "is_error", False))
    texts = [
        str(getattr(block, "text", ""))
        for block in (result.content or ())
        if getattr(block, "text", None)
    ]
    joined = "\n".join(texts).strip()
    if is_err:
        raise RuntimeError(f"MCP tool `{tool_name}` failed: {joined}")
    if joined.startswith("{"):
        with suppress(ValueError):
            parsed = json.loads(joined)
            if isinstance(parsed, dict):
                return parsed
    return {"raw": joined}


def provision_baseline_git_worktree(repos_dir: Path, checkout_dir: Path) -> Path:
    """Create a real cached Git repo and detached `git worktree` at `checkout_dir`."""
    repos_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    origin_repo = repos_dir / "tensor-kernel"
    if not (origin_repo / ".git").exists():
        origin_repo.mkdir(mode=0o700, parents=True, exist_ok=True)
        write_kernel_source(origin_repo / "engine.py", throughput=100.0, mechanism="baseline_scalar")
        subprocess.run(["git", "init"], cwd=origin_repo, check=True, capture_output=True)
        subprocess.run(
            ["git", "config", "user.email", "windtunnel@forersi.local"],
            cwd=origin_repo,
            check=True,
            capture_output=True,
        )
        subprocess.run(
            ["git", "config", "user.name", "ForeRSI Wind Tunnel"],
            cwd=origin_repo,
            check=True,
            capture_output=True,
        )
        subprocess.run(["git", "add", "engine.py"], cwd=origin_repo, check=True, capture_output=True)
        subprocess.run(
            ["git", "commit", "-m", "Initial baseline tensor reduction kernel"],
            cwd=origin_repo,
            check=True,
            capture_output=True,
        )

    if not checkout_dir.exists():
        checkout_dir.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        subprocess.run(
            ["git", "worktree", "add", "--detach", str(checkout_dir), "HEAD"],
            cwd=origin_repo,
            check=True,
            capture_output=True,
        )
    return checkout_dir.resolve()


def write_kernel_source(target: Path, *, throughput: float, mechanism: str) -> None:
    """Write deterministic runnable `engine.py` producing JSON metrics and exact checksum."""
    write_text_file(
        target,
        "import json\n"
        f'RESULT = {{"throughput": {throughput:.1f}, "checksum": "v1-exact", "mechanism": {mechanism!r}}}\n'
        "if __name__ == '__main__':\n"
        "    print(json.dumps(RESULT))\n",
    )


def parse_experimenter_items_from_prompt(prompt: str) -> dict[str, dict[str, str]]:
    """Extract `(workspace, artifacts_dir, report_md, report_json)` per item from `run_experiment.j2`."""
    entries: dict[str, dict[str, str]] = {}
    menu_pattern = re.compile(
        r"- `#(\d+)`[^\n]*\n(?:  [^\n]*\n)*?"
        r"  Workspace \(read-only\): `([^`]+)` \| Record & spec: `[^`]+` \| "
        r"Artifacts: `([^`]+)` \| Report: `([^`]+)` / `([^`]+)`"
    )
    for match in menu_pattern.finditer(prompt):
        eid = match.group(1)
        entries[eid] = {
            "exploration_id": eid,
            "workspace": match.group(2),
            "artifacts_dir": match.group(3),
            "report_md": match.group(4),
            "report_json": match.group(5),
        }

    direct_pattern = re.compile(
        r"### Item (\d+) \([^\n]+\)\n"
        r"- Workspace \(read-only\): `([^`]+)` \| Artifacts: `([^`]+)`\n"
        r"- Record: `[^`]+` \| Report Markdown: `([^`]+)` \| Report JSON: `([^`]+)`"
    )
    for match in direct_pattern.finditer(prompt):
        eid = match.group(1)
        entries[eid] = {
            "exploration_id": eid,
            "workspace": match.group(2),
            "artifacts_dir": match.group(3),
            "report_md": match.group(4),
            "report_json": match.group(5),
        }
    return entries


def extract_first_path(prompt: str, patterns: tuple[re.Pattern[str], ...]) -> Path | None:
    """Return the first `Path` captured by any regex in `patterns`."""
    for pattern in patterns:
        match = pattern.search(prompt)
        if match is not None:
            return Path(match.group(1))
    return None


def resolve_session_dir_from_prompt(prompt: str) -> Path | None:
    """Infer `<session_dir>` from backticked `runtime/task` or `frontier_brief.md` paths in `prompt`."""
    for raw in re.findall(r"`([^`\n]+)`", prompt):
        candidate = Path(raw)
        if candidate.name == "frontier_brief.md" and candidate.parent.is_dir():
            return candidate.parent
        for parent in candidate.parents:
            if (parent / "explorations").is_dir() or (parent / "runtime" / "task").is_dir():
                return parent
    return None


def list_pool_item_names(session_dir: Path | None) -> set[str]:
    """Read registered exploration item names via read-only `ExplorationPool`."""
    if session_dir is None or not (session_dir / "explorations" / "lineage.sqlite3").is_file():
        return set()
    with suppress(Exception):
        return {item.name for item in ExplorationPool(session_dir, read_only=True).list()}
    return set()


async def wait_for_peer_probe_and_watchdog(
    session_dir: Path,
    *,
    expect_watchdog: bool,
    timeout: float = 12.0,
) -> None:
    """Allow concurrent diagnostic probe `#1` and attached Watchdog to settle before `#2` finishes."""
    db_path = session_dir / "explorations" / "lineage.sqlite3"
    kb_index = session_dir / "knowledge_base" / "knowledge" / "index.md"
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        probe_settled = True
        if db_path.is_file():
            with suppress(Exception):
                items = ExplorationPool(session_dir, read_only=True).list()
                if len(items) < 3:
                    probe_settled = False
                for item in items:
                    if "Probe" in item.name and item.status not in ("retired", "mature"):
                        probe_settled = False
        watchdog_done = (not expect_watchdog) or kb_index.is_file()
        if probe_settled and watchdog_done:
            return
        await asyncio.sleep(0.1)


def resolve_baseline_metrics_artifact(explorations_dir: Path) -> Path | None:
    """Locate `#0`'s `artifacts/metrics.json` inside `explorations_dir`."""
    for child in sorted(explorations_dir.glob("0-*")):
        candidate = child / "artifacts" / "metrics.json"
        if candidate.is_file():
            return candidate.resolve()
    return None


def find_existing_primary_paths_in_prompt(prompt: str) -> list[str]:
    """Return existing non-report primary files referenced inside backticks in `prompt`."""
    banned = {"report.md", "frontier_brief.md", "record.md", "experiment_report.md"}
    found: list[str] = []
    for raw in re.findall(r"`([^`\n]+)`", prompt):
        cleaned = raw.strip()
        if not cleaned or ("/" not in cleaned and "\\" not in cleaned):
            continue
        path = Path(cleaned)
        if path.is_file() and path.name not in banned:
            resolved = str(path.resolve())
            if resolved not in found:
                found.append(resolved)
    return found


def write_text_file(path: Path, content: str) -> None:
    """Create parent directories and write UTF-8 `content` to `path`."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


@contextmanager
def locked_scenario_state(scenario_path: Path):
    """Mutate `<scenario>.state.json` atomically across concurrent CLI subprocesses."""
    state_path = scenario_path.with_name(f"{scenario_path.stem}.state.json")
    lock_path = scenario_path.with_name(f"{scenario_path.stem}.lock")
    lock_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with lock_path.open("a+b") as lock_handle:
        if os.name == "nt":
            import msvcrt

            lock_handle.seek(0)
            msvcrt.locking(lock_handle.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        try:
            state = (
                json.loads(state_path.read_text(encoding="utf-8"))
                if state_path.is_file()
                else {}
            )
            yield state
            tmp_path = state_path.with_suffix(".tmp")
            tmp_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
            tmp_path.replace(state_path)
        finally:
            if os.name == "nt":
                import msvcrt

                lock_handle.seek(0)
                msvcrt.locking(lock_handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
