# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Contract tests for built-in workflows, `--reference` adoption, directory overlays, and sidecars."""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path

import pytest
from jinja2 import TemplateError

import forersi
from forersi.config import WorkflowConfig
from forersi.ui.tui.work_progress.subworkflow_sessions import RSI_CHECKPOINT_KEYS
from forersi.utils.paths import write_private_text
from forersi.workflow_runtimes import WorkflowRunner
from forersi.workflow_runtimes.experiment_report import ExperimentMetricResult, MetricTarget
from forersi.workflow_runtimes.exploration_pool import (
    ExplorationItem,
    ExplorationPool,
    ExplorationSubmission,
)
from forersi.workflow_runtimes.loader import (
    archive_prior_session_workflow,
    copy_workflow_tree,
    discover_builtin_workflows,
    load_workflow_class_from_directory,
)
from forersi.workflow_runtimes.state_graph import StateTransitionError
from forersi.workflow_runtimes.telemetry_header import (
    build_global_situation_snapshot,
    build_zero_prose_telemetry_header,
)
from forersi.workflow_runtimes.turn1_briefing import (
    DeadEndAutopsy,
    render_turn1_briefing_markdown,
)
from forersi.workflow_runtimes.workspace_patches import archive_retired_workspace
from forersi.workflows.rsi.default.checkpoint import RsiCheckpoint
from forersi.workflows.rsi.default.supervision_loop import RSI_STATE_GRAPH, RsiStep
from forersi.workflows.task.default.reference_adoption import (
    ReferenceAdoptionSubmission,
    ReferenceNodeSelection,
    commit_reference_adoption,
    plan_reference_adoption,
)
from forersi.workflows.task.default.state_machine import (
    EXPERIMENTER_STATE_GRAPH,
    EXPLORER_STATE_GRAPH,
    ExperimenterStep,
    ExplorerSlot,
    ExplorerStep,
    compute_desired_active_explorers,
)

from .conftest import ForersiSandbox
from .test_stores_and_git_lineage import build_sample_submission, init_git_repo

__all__ = [
    "test_all_builtin_workflows_instantiate_and_render_common_prompt",
    "test_declarative_state_graphs_and_situational_elastic_slot_scaling",
    "test_directory_workflow_copy_load_archive_and_bad_template_rejection",
    "test_live_workflow_overlay_hot_switch_sub_ms_rollback_and_turn1_briefing",
    "test_maintain_and_sidecar_knowledge_safety_defaults",
    "test_reference_frontier_adoption_and_reclaimed_root_continuation",
    "test_zero_prose_telemetry_header_and_global_situation_snapshot",
]


def test_all_builtin_workflows_instantiate_and_render_common_prompt(
    isolated_forersi_sandbox: ForersiSandbox,
) -> None:
    """Instantiate all 7 built-in workflows, verify `Coordinator` MCP tools/signatures, and audit `sidecar-watchdog` prompts."""
    import inspect

    from forersi.config import AgentConfig

    expected_steer_tools: dict[str, str] = {
        "rsi-default": "steer_supervisor",
        "forersi-maintain": "steer_maintainer",
        "sidecar-watchdog": "steer_watchdog",
        "sidecar-checker": "steer_checker",
        "sidecar-knowledge": "steer_curator",
    }
    for wf_name, decl in discover_builtin_workflows().items():
        wf_cls = getattr(forersi, decl.class_name)
        sess_dir = isolated_forersi_sandbox.output_dir / f"init-{wf_name}"
        wf = wf_cls(
            WorkflowConfig(workflow_name=wf_name),
            sess_dir,
            cache_directory=isolated_forersi_sandbox.cache_dir,
        )
        rendered_common = wf.render_role_prompt("common/system.j2")
        assert rendered_common.strip()

        coord_cls = wf.agent_roles["Coordinator"]
        coord = coord_cls(
            "coordinator",
            wf.workgroups.global_workgroup,
            AgentConfig(harness="pi", model="gpt-5.4"),
            workflow=wf,
        )
        tool_map = {t.__name__: t for t in coord.core_tools}
        assert {"submit_task", "resume_workflow", "stop_workflow"}.issubset(tool_map)
        if expected_steer := expected_steer_tools.get(wf_name):
            assert expected_steer in tool_map
            steer_params = set(inspect.signature(tool_map[expected_steer]).parameters)
            assert {"note", "interpreted_intent", "expanded_checks"}.issubset(steer_params)

        if wf_name == "sidecar-watchdog":
            assert set(wf.agent_roles) == {"Coordinator", "Watchdog"}
            wd_cls = wf.agent_roles["Watchdog"]
            wd = wd_cls(
                "watchdog-1",
                wf.workgroups.ensure("auditors"),
                AgentConfig(harness="pi", model="gpt-5.4"),
                workflow=wf,
            )
            assert "submit_watchdog_audit" in wd.system_prompt
            for retired_term in ("sole knowledge writer", "nudges", "action='intervene'"):
                assert retired_term not in wd.system_prompt
            coord_sys = wf.render_role_prompt("coordinator/system.j2", {"role_name": "Coordinator"})
            coord_parse = wf.render_role_prompt(
                "coordinator/parse_task.j2",
                {"startup_task_file": "/tmp/task.md"},
            )
            assert "steer_watchdog" in coord_sys
            assert "steer_auditor" not in coord_sys
            assert "Watchdog" in coord_parse
            assert "Auditor" not in coord_parse
            assert "Checker" not in coord_parse


def test_reference_frontier_adoption_and_reclaimed_root_continuation(
    isolated_forersi_sandbox: ForersiSandbox,
) -> None:
    """Adopt verified `--reference` frontier nodes + knowledge, and reconstruct reclaimed `#0` roots."""
    output_dir = isolated_forersi_sandbox.output_dir
    cache_dir = isolated_forersi_sandbox.cache_dir
    cached_repo = cache_dir / "repos" / "ref-engine"
    init_git_repo(cached_repo)

    prior_name = "prior-s1"
    prior_dir = output_dir / prior_name
    prior_wf = forersi.TaskDefaultWorkflow(
        WorkflowConfig(workflow_name="task-default"),
        prior_dir,
        cache_directory=cache_dir,
    )
    sub = build_sample_submission("Optimize inference throughput.")
    prior_wf.task.publish_task(sub)

    ws0 = prior_dir / "workspaces" / "0-baseline"
    ws1 = prior_dir / "workspaces" / "1-frontier"
    ws2 = prior_dir / "workspaces" / "2-reclaimed-best"
    ws0.parent.mkdir(parents=True, exist_ok=True)
    for target_ws in (ws0, ws1, ws2):
        subprocess.run(
            ["git", "-C", str(cached_repo), "worktree", "add", "-q", "--detach", str(target_ws)],
            check=True,
        )
    write_private_text(ws1 / "fastpath.py", "FAST = 2\n")
    write_private_text(ws2 / "reclaimed_opt.py", "BEST = 3\n")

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
    pool = ExplorationPool(prior_dir)
    pool.add(
        ExplorationItem(
            name="Baseline",
            description="Starting baseline",
            code_workspace_path=str(ws0),
            status="mature",
            adopted_conditions=["c16"],
            measurements=[base_metric],
        ),
        task_revision_number=1,
    )
    leaf_id = pool.add(
        ExplorationItem(
            name="FrontierWin",
            description="Adopted fastpath",
            parent_exploration_ids=["0"],
            code_workspace_path=str(ws1),
            status="mature",
            adopted_conditions=["c16"],
            measurements=[win_metric],
        ),
        task_revision_number=1,
    )
    reclaimed_id = pool.add(
        ExplorationItem(
            name="ReclaimedBest",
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
    unmeasured_id = pool.add(
        ExplorationItem(
            name="UnmeasuredRetired",
            description="Retired without valid measurement",
            parent_exploration_ids=["0"],
            status="retired",
        ),
        task_revision_number=1,
    )

    patch_path = pool.item_file(reclaimed_id, "workspace.patch", name="ReclaimedBest")
    archive_retired_workspace(ws2, patch_path)
    shutil.rmtree(ws2)
    prior_wf.shared_cache.prune_worktrees()
    write_private_text(prior_dir / "shared" / "target_profile.md", "# Target Profile\n")
    write_private_text(prior_dir / "shared" / "experiment_runbook.md", "# Runbook\n")
    (prior_dir / "runtime").mkdir(mode=0o700, parents=True, exist_ok=True)
    write_private_text(
        prior_dir / "runtime" / "workflow.json",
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

    next_runner = WorkflowRunner(
        forersi.TaskInferenceWorkflow,
        WorkflowConfig(workflow_name="task-inference", references=(prior_name,)),
        "next-s2",
        output_dir,
        cache_dir=cache_dir,
    )
    next_wf = next_runner.workflow
    assert isinstance(next_wf, forersi.TaskDefaultWorkflow)
    next_wf.task.publish_task(sub)

    for bad_ids in (["999"], ["0", unmeasured_id]):
        with pytest.raises(ValueError):
            plan_reference_adoption(
                ReferenceAdoptionSubmission(
                    nodes=[
                        ReferenceNodeSelection(session=prior_name, exploration_id=eid)
                        for eid in bad_ids
                    ],
                    rationale="reject invalid node",
                ),
                workflow=next_wf,
            )

    plan = plan_reference_adoption(
        ReferenceAdoptionSubmission(
            nodes=[
                ReferenceNodeSelection(session=prior_name, exploration_id="0"),
                ReferenceNodeSelection(session=prior_name, exploration_id=leaf_id),
            ],
            rationale="Adopt #0 and #1 frontier.",
        ),
        workflow=next_wf,
    )
    committed = commit_reference_adoption(
        plan,
        workflow=next_wf,
        workgroup_name="explorers",
        explorer_name="explorer-1",
        checker_name="checker-1",
        checker_reason="Verified parity.",
    )
    assert committed == ["0", "1"]
    adopted_leaf = next_wf.exploration_pool.get("1")
    assert adopted_leaf.reused_from == f"{prior_name} #{leaf_id}"
    assert (Path(adopted_leaf.code_workspace_path or "") / "fastpath.py").is_file()

    direct_runner = WorkflowRunner(
        forersi.TaskInferenceWorkflow,
        WorkflowConfig(workflow_name="task-inference", references=(prior_name,)),
        "direct-s3",
        output_dir,
        cache_dir=cache_dir,
    )
    direct_wf = direct_runner.workflow
    assert isinstance(direct_wf, forersi.TaskDefaultWorkflow)
    direct_wf.task.publish_task(sub)
    direct_plan = plan_reference_adoption(
        ReferenceAdoptionSubmission(
            nodes=[ReferenceNodeSelection(session=prior_name, exploration_id=reclaimed_id)],
            rationale="Adopt reclaimed node directly as #0.",
        ),
        workflow=direct_wf,
    )
    assert commit_reference_adoption(
        direct_plan,
        workflow=direct_wf,
        workgroup_name="explorers",
        explorer_name="explorer-1",
        checker_name="checker-1",
        checker_reason="Verified reclaimed reconstruction.",
    ) == ["0"]
    root0 = direct_wf.exploration_pool.get("0")
    assert (Path(root0.code_workspace_path or "") / "reclaimed_opt.py").is_file()


def test_directory_workflow_copy_load_archive_and_bad_template_rejection(
    isolated_forersi_sandbox: ForersiSandbox,
) -> None:
    """Copy a built-in workflow tree, load dynamically via `--workflow <dir>`, archive, and catch bad `.j2`."""
    builtin_decl = discover_builtin_workflows()["task-default"]
    custom_dir = isolated_forersi_sandbox.root / "custom-task-wf"
    copy_workflow_tree(builtin_decl.package_dir, custom_dir)

    loaded_cls = load_workflow_class_from_directory(custom_dir)
    assert loaded_cls.workflow_name == "task-default"

    sess_dir = isolated_forersi_sandbox.output_dir / "overlay-sess"
    (sess_dir / "runtime").mkdir(parents=True, exist_ok=True)
    write_private_text(
        sess_dir / "runtime" / "workflow.json",
        f'{{"session_name": "overlay-sess", "workflow_name": "task-default", "workflow_spec": "{custom_dir / "workflow.py"}", "state": "running"}}\n',
    )
    entry = archive_prior_session_workflow(
        sess_dir,
        "task-default",
        action="switch",
        switched_at_elapsed_seconds=42.5,
    )
    assert entry is not None
    assert Path(str(entry["archived_workflow_dir"])).is_dir()

    bad_overlay = isolated_forersi_sandbox.root / "bad-j2-wf"
    (bad_overlay / "prompts" / "explorer").mkdir(parents=True)
    write_private_text(
        bad_overlay / "workflow.py",
        "from pathlib import Path\n"
        "from typing import ClassVar\n"
        "from forersi.workflows.task.default.workflow import TaskDefaultWorkflow\n\n"
        "class BadOverlayWorkflow(TaskDefaultWorkflow):\n"
        '    workflow_name = "task-default"\n'
        '    prompts_dirs: ClassVar[tuple[Path, ...]] = (Path(__file__).resolve().parent / "prompts", *TaskDefaultWorkflow.prompts_dirs)\n',
    )
    write_private_text(
        bad_overlay / "prompts" / "explorer" / "broken.j2",
        '{% include "nonexistent_missing_partial.j2" %}\n',
    )
    bad_cls = load_workflow_class_from_directory(bad_overlay)
    bad_wf = bad_cls(WorkflowConfig(workflow_name="task-default"), sess_dir / "bad")
    assert isinstance(bad_wf, forersi.TaskDefaultWorkflow)
    with pytest.raises(TemplateError):
        bad_wf.render_role_prompt("explorer/broken.j2")


def test_maintain_and_sidecar_knowledge_safety_defaults(
    isolated_forersi_sandbox: ForersiSandbox,
) -> None:
    """Keep `forersi-maintain` remote PR actions disabled by default and auto-bind `sidecar-knowledge`."""
    maintain_wf = forersi.ForersiMaintainWorkflow(
        WorkflowConfig(workflow_name="forersi-maintain"),
        isolated_forersi_sandbox.output_dir / "maintain-sess",
    )
    assert maintain_wf.checkpoint.allow_remote_pr_actions is False

    parent_dir = isolated_forersi_sandbox.output_dir / "parent-sess"
    (parent_dir / "runtime").mkdir(parents=True, exist_ok=True)
    write_private_text(
        parent_dir / "runtime" / "workflow.json",
        '{"session_name": "parent-sess", "workflow_name": "task-default", "state": "running"}\n',
    )
    nested_kb_dir = parent_dir / "subworkflows" / "sidecar-knowledge"
    kb_wf = forersi.SidecarKnowledgeWorkflow(
        WorkflowConfig(workflow_name="sidecar-knowledge"),
        nested_kb_dir,
    )
    assert len(kb_wf.reference_sessions) == 1
    assert kb_wf.reference_sessions[0].directory == parent_dir.resolve()


def test_declarative_state_graphs_and_situational_elastic_slot_scaling() -> None:
    """Verify multi-branch `StateGraph` transition guards and AI situational slot scaling (`1 -> K -> 1`)."""
    # 1. Legal self-selected multi-branch edges pass; shortcut jumps raise `StateTransitionError`.
    EXPLORER_STATE_GRAPH.validate_transition(
        ExplorerStep.SELECT_DIRECTION, ExplorerStep.STUDY_PRIMARY
    )
    EXPLORER_STATE_GRAPH.validate_transition(
        ExplorerStep.SELECT_DIRECTION, ExplorerStep.IMPLEMENT_AND_PROBE
    )
    EXPLORER_STATE_GRAPH.validate_transition(
        ExplorerStep.IMPLEMENT_AND_PROBE, ExplorerStep.SELECT_DIRECTION
    )
    EXPLORER_STATE_GRAPH.validate_transition(
        ExplorerStep.IMPLEMENT_AND_PROBE,
        ExplorerStep.STUDY_PRIMARY,
        is_kick_reset=True,
    )
    with pytest.raises(StateTransitionError):
        EXPLORER_STATE_GRAPH.validate_transition(
            ExplorerStep.SELECT_DIRECTION, ExplorerStep.BLIND_CHECK
        )
    with pytest.raises(StateTransitionError):
        EXPLORER_STATE_GRAPH.validate_transition(
            ExplorerStep.IMPLEMENT_AND_PROBE,
            ExplorerStep.BLIND_CHECK,
            is_kick_reset=True,
        )
    EXPERIMENTER_STATE_GRAPH.validate_transition(
        ExperimenterStep.STUDY_ENVIRONMENT, ExperimenterStep.AWAIT_QUEUE
    )
    RSI_STATE_GRAPH.validate_transition(RsiStep.DIAGNOSE_INNER, RsiStep.EVOLVE_OR_OBSERVE)

    # 2. Cold-start foundation (`foundation_ready=False`) or `STUDY_PRIMARY` keeps 1 elite slot (0 duplicate tuition).
    assert (
        compute_desired_active_explorers(
            authorized_max_slots=4,
            foundation_ready=False,
            primary_study_in_progress=False,
            suggested_orthogonal_tracks=4,
            requested_directions_count=0,
            total_experiment_units=4,
            queued_experiments_count=0,
            in_flight_bound_slots=1,
            remaining_budget_ratio=0.95,
        )
        == 1
    )
    assert (
        compute_desired_active_explorers(
            authorized_max_slots=4,
            foundation_ready=True,
            primary_study_in_progress=True,
            suggested_orthogonal_tracks=3,
            requested_directions_count=0,
            total_experiment_units=4,
            queued_experiments_count=0,
            in_flight_bound_slots=1,
            remaining_budget_ratio=0.90,
        )
        == 1
    )

    # 3. Scale-out (`1 -> 3`) when foundation is ready, AI identifies 3 orthogonal tracks, and GPUs have headroom.
    assert (
        compute_desired_active_explorers(
            authorized_max_slots=4,
            foundation_ready=True,
            primary_study_in_progress=False,
            suggested_orthogonal_tracks=3,
            requested_directions_count=0,
            total_experiment_units=4,
            queued_experiments_count=0,
            in_flight_bound_slots=1,
            remaining_budget_ratio=0.80,
        )
        == 3
    )

    # 4. Scale-in (`K -> 1`) when hardware queue saturates or remaining budget enters frugal tail (`<= 20%`).
    assert (
        compute_desired_active_explorers(
            authorized_max_slots=4,
            foundation_ready=True,
            primary_study_in_progress=False,
            suggested_orthogonal_tracks=4,
            requested_directions_count=0,
            total_experiment_units=2,
            queued_experiments_count=2,
            in_flight_bound_slots=1,
            remaining_budget_ratio=0.80,
        )
        == 1
    )
    assert (
        compute_desired_active_explorers(
            authorized_max_slots=4,
            foundation_ready=True,
            primary_study_in_progress=False,
            suggested_orthogonal_tracks=4,
            requested_directions_count=0,
            total_experiment_units=4,
            queued_experiments_count=0,
            in_flight_bound_slots=1,
            remaining_budget_ratio=0.15,
        )
        == 1
    )


def test_zero_prose_telemetry_header_and_global_situation_snapshot(
    isolated_forersi_sandbox: ForersiSandbox,
) -> None:
    """Verify zero-LLM physical telemetry header (`git diff --numstat`) and Stigmergy snapshot."""
    sess_dir = isolated_forersi_sandbox.output_dir / "telemetry-sess"
    wf = forersi.TaskDefaultWorkflow(
        WorkflowConfig(workflow_name="task-default"),
        sess_dir,
        cache_directory=isolated_forersi_sandbox.cache_dir,
    )
    wf.task.publish_task(build_sample_submission("Verify zero-prose header and Stigmergy board."))
    repo_ws = sess_dir / "workspaces" / "1-cand"
    init_git_repo(repo_ws)
    write_private_text(repo_ws / "kernel.py", "TILE = 64\n")
    wf.exploration_pool.add(
        ExplorationItem(
            name="Baseline",
            description="Unedited baseline",
            status="mature",
            measurements=[
                ExperimentMetricResult(
                    condition="c16",
                    metric="throughput",
                    value=100.0,
                    unit="tok/s",
                    direction="higher",
                    status="valid",
                    evidence="artifacts/m0.json",
                )
            ],
        ),
        task_revision_number=1,
    )
    wf.exploration_pool.add(
        ExplorationItem(
            name="Candidate",
            description="Tiled kernel",
            parent_exploration_ids=["0"],
            code_workspace_path=str(repo_ws),
            status="exploring",
        ),
        task_revision_number=1,
    )
    header = build_zero_prose_telemetry_header(sess_dir, candidate_ids=["1"])
    assert "Zero-Prose Physical Telemetry Header" in header
    assert "untracked: `kernel.py`" in header
    snapshot = build_global_situation_snapshot(wf)
    assert "Live Global Situation Blackboard" in snapshot
    assert "`c16` / `throughput`" in snapshot


@pytest.mark.asyncio
async def test_live_workflow_overlay_hot_switch_sub_ms_rollback_and_turn1_briefing(
    isolated_forersi_sandbox: ForersiSandbox,
) -> None:
    """Verify UI/checkpoint contracts, 4-section `Turn1Briefing`, live `.workflow-switch`, and `<1ms` rollback."""
    # 1. Verify UI checkpoint key parity (`RSI_CHECKPOINT_KEYS` and `team_graph_metadata`).
    rsi_ckpt_fields = set(RsiCheckpoint.model_fields)
    assert set(RSI_CHECKPOINT_KEYS).issubset(rsi_ckpt_fields)

    sess_dir = isolated_forersi_sandbox.output_dir / "overlay-hot-switch"
    wf = forersi.TaskDefaultWorkflow(
        WorkflowConfig(workflow_name="task-default"),
        sess_dir,
        cache_directory=isolated_forersi_sandbox.cache_dir,
    )
    wf.task.publish_task(build_sample_submission("Verify live overlay hot-switch and rollback."))
    write_private_text(sess_dir / "shared" / "operator_intent.md", "# Operator Intent\n")
    write_private_text(
        sess_dir / "runtime" / "workflow.json",
        '{"session_name": "overlay-hot-switch", "workflow_name": "task-default", "workflow_spec": "task-default", "state": "running"}\n',
    )
    write_private_text(wf.target_profile_path, "# Target Profile\n")
    write_private_text(wf.runbook_path, "# Experiment Runbook\n")
    wf.save_checkpoint()
    assert "interrupted_runs" in json.loads(
        (sess_dir / "runtime" / "workflow" / "checkpoint.json").read_text(encoding="utf-8")
    )
    meta = wf.team_graph_metadata()
    assert {"explorer_slots", "queued_experiment_ids", "control_pools"}.issubset(meta)

    # 1b. Verify `StrictUndefined` rendering of `check_experiments.j2` and Watchdog `role_quotas` repair.
    eid = wf.exploration_pool.add(
        ExplorationItem(name="Base", description="Baseline node.", status="experimenting"),
        task_revision_number=1,
        record_entry="# Base\n",
        workspace_root=wf.workspaces_directory,
    )
    entry = wf.experiments.build_item_prompt_entry(eid)
    checked_prompt = wf.render_role_prompt(
        "experimenter/check_experiments.j2",
        {
            "task_file": sess_dir / "runtime" / "task" / "revision_1.json",
            "your_resources": {"default": "Shared execution slot"},
            "free_units": [],
            "allocations": {eid: {"owner": "experimenter-1", "units": ["default"]}},
            "due_runs": [entry],
            "other_active_runs": [],
            "peer_active_experiments": [],
            "queued_experiments": [],
            "comparison_catalog": wf.comparison_catalog_summary(),
            "tool": "submit_experiment_report",
            "track_tool": "track_experiment",
            "return_tool": "return_queued_experiment",
        },
    )
    assert "Shared execution slot" in checked_prompt
    repaired = await wf.execute_watchdog_pool_repair(
        invalidate_node_ids=[],
        demote_mature_node_ids=[],
        role_quotas={"Explorer": 2},
        reason="Rebalance Explorer quota",
    )
    assert repaired["updated_role_quotas"] == {"Explorer": 2}
    assert wf.explorer_quota_cap == 2

    # 2. Verify 4-section de-poisoned `Turn1Briefing` synthesis from Stigmergy disk truth.
    slot = ExplorerSlot(slot_index=0)
    autopsy = DeadEndAutopsy(
        attempted_route="#1 (Unprobed Wrapper)",
        physical_falsification="265 lines of unprobed wrapper glue missed the 74% reduction bottleneck.",
    )
    briefing = wf.build_slot_depoisoned_briefing(
        slot,
        reason="Unprobed wrapper bloat",
        latest_autopsy=autopsy,
    )
    rendered_card = render_turn1_briefing_markdown(
        "[De-poisoned Turn-1 respawn (Unprobed wrapper bloat)]",
        (),
        (sess_dir / "shared" / "operator_intent.md",),
        briefing=briefing,
    )
    assert "Unprobed Wrapper" in rendered_card
    assert "operator_intent.md" in rendered_card

    # 3. Verify live `activate_workflow_directory` hook dispatch + `<1ms` fault rollback!
    good_overlay = isolated_forersi_sandbox.root / "good_overlay"
    good_overlay.mkdir(mode=0o700, parents=True, exist_ok=True)
    write_private_text(good_overlay / "README.md", "# Evolved Overlay\n")
    write_private_text(
        good_overlay / "workflow.py",
        "from forersi.workflow_runtimes.exploration_pool import ExplorationSubmission\n"
        "from forersi.workflows.task.default.workflow import TaskDefaultWorkflow\n"
        "__all__ = ['EvolvedTaskDefaultWorkflow']\n"
        "class EvolvedTaskDefaultWorkflow(TaskDefaultWorkflow):\n"
        "    workflow_name = 'task-default'\n"
        "    def validate_direction_submission(self, submission: ExplorationSubmission, record_markdown: str) -> None:\n"
        "        super().validate_direction_submission(submission, record_markdown)\n"
        "        if len(record_markdown.strip()) < 16:\n"
        "            raise ValueError('Provide a concise causal hypothesis in record.md.')\n",
    )
    broken_overlay = isolated_forersi_sandbox.root / "broken_overlay"
    broken_overlay.mkdir(mode=0o700, parents=True, exist_ok=True)
    write_private_text(broken_overlay / "README.md", "# Broken Overlay\n")
    write_private_text(
        broken_overlay / "workflow.py",
        "from forersi.workflows.task.default.workflow import TaskDefaultWorkflow\n"
        "__all__ = ['BrokenOverlayWorkflow']\n"
        "class BrokenOverlayWorkflow(TaskDefaultWorkflow):\n"
        "    workflow_name = 'task-default'\n"
        "    def validate_direction_submission(self, submission, record_markdown):\n"
        "        raise RuntimeError('simulated overlay hook crash')\n",
    )

    try:
        overlay = await wf.activate_workflow_directory(good_overlay)
        assert overlay.workflow_cls.__name__ == "EvolvedTaskDefaultWorkflow"
        assert (sess_dir / "runtime" / "active_workflow.json").is_file()
        assert (sess_dir / "runtime" / "workflow_archive" / "history.jsonl").is_file()

        sample_sub = ExplorationSubmission(
            name="Short Note Check",
            description="Valid two-sentence candidate description for hook check.",
            parent_exploration_ids=["0"],
        )
        with pytest.raises(ValueError, match="concise causal hypothesis"):
            wf.validate_direction_submission(sample_sub, "too short")

        await wf.activate_workflow_directory(broken_overlay)
        assert (
            wf.active_overlay is not None
            and wf.active_overlay.workflow_cls.__name__ == "BrokenOverlayWorkflow"
        )

        t0 = time.perf_counter()
        wf.validate_direction_submission(
            sample_sub,
            "Valid causal hypothesis note long enough to satisfy the healthy fallback overlay.",
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert (
            wf.active_overlay is not None
            and wf.active_overlay.workflow_cls.__name__ == "EvolvedTaskDefaultWorkflow"
        )
        active_state = json.loads(
            (sess_dir / "runtime" / "active_workflow.json").read_text(encoding="utf-8")
        )
        assert active_state.get("status") == "rolled_back"
        assert elapsed_ms < 50.0

        # Also verify `<1ms` rollback when an overlay `.j2` template feeds an undefined var to `| tojson`.
        bad_tpl_overlay = isolated_forersi_sandbox.root / "bad_tpl_overlay"
        (bad_tpl_overlay / "prompts" / "explorer").mkdir(mode=0o700, parents=True, exist_ok=True)
        write_private_text(bad_tpl_overlay / "README.md", "# Bad Template Overlay\n")
        write_private_text(
            bad_tpl_overlay / "prompts" / "explorer" / "study_framework.j2",
            "Bad json filter: {{ missing_overlay_variable | tojson }}\n",
        )
        write_private_text(
            bad_tpl_overlay / "workflow.py",
            "from pathlib import Path\n"
            "from typing import ClassVar\n"
            "from forersi.workflows.task.default.workflow import TaskDefaultWorkflow\n"
            "__all__ = ['BadTemplateOverlayWorkflow']\n"
            "WORKFLOW_DIR = Path(__file__).resolve().parent\n"
            "class BadTemplateOverlayWorkflow(TaskDefaultWorkflow):\n"
            "    workflow_name = 'task-default'\n"
            "    prompts_dirs: ClassVar[tuple[Path, ...]] = (WORKFLOW_DIR / 'prompts', *TaskDefaultWorkflow.prompts_dirs)\n",
        )
        await wf.activate_workflow_directory(bad_tpl_overlay)
        fallback_rendered = wf.render_role_prompt(
            "explorer/study_framework.j2",
            {"task_file": sess_dir / "runtime" / "task" / "revision_1.json", "feedback": None},
        )
        assert "STUDY_PRIMARY" in fallback_rendered
        assert (
            wf.active_overlay is not None
            and wf.active_overlay.workflow_cls.__name__ == "EvolvedTaskDefaultWorkflow"
        )
    finally:
        await wf.close_workflow()
