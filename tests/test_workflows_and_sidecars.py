# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Contract tests for built-in workflows, `--reference` adoption, directory overlays, and sidecars."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from jinja2 import TemplateError

import forersi
from forersi.config import WorkflowConfig
from forersi.utils.paths import write_private_text
from forersi.workflow_runtimes import WorkflowRunner
from forersi.workflow_runtimes.experiment_report import ExperimentMetricResult, MetricTarget
from forersi.workflow_runtimes.exploration_pool import ExplorationItem, ExplorationPool
from forersi.workflow_runtimes.loader import (
    archive_prior_session_workflow,
    copy_workflow_tree,
    discover_builtin_workflows,
    load_workflow_class_from_directory,
)
from forersi.workflow_runtimes.workspace_patches import archive_retired_workspace
from forersi.workflows.task.default.reference_adoption import (
    ReferenceAdoptionSubmission,
    ReferenceNodeSelection,
    commit_reference_adoption,
    plan_reference_adoption,
)

from .conftest import ForersiSandbox
from .test_stores_and_git_lineage import build_sample_submission, init_git_repo

__all__ = [
    "test_all_builtin_workflows_instantiate_and_render_common_prompt",
    "test_directory_workflow_copy_load_archive_and_bad_template_rejection",
    "test_maintain_and_sidecar_knowledge_safety_defaults",
    "test_reference_frontier_adoption_and_reclaimed_root_continuation",
]


def test_all_builtin_workflows_instantiate_and_render_common_prompt(
    isolated_forersi_sandbox: ForersiSandbox,
) -> None:
    """Instantiate all 7 built-in workflows and render `common/system.j2` cleanly."""
    for wf_name, decl in discover_builtin_workflows().items():
        wf_cls = getattr(forersi, decl.class_name)
        sess_dir = isolated_forersi_sandbox.output_dir / f"init-{wf_name}"
        wf = wf_cls(
            WorkflowConfig(workflow_name=wf_name),
            sess_dir,
            cache_directory=isolated_forersi_sandbox.cache_dir,
        )
        rendered = wf.render_role_prompt("common/system.j2")
        assert rendered.strip()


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
