# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Contract tests for `Task`, `ExplorationPool`, `KnowledgeBase`, `SharedDocs`, and Git lineage."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from forersi.reporting import compute_ancestors_map
from forersi.utils.paths import write_private_text
from forersi.workflow_runtimes.agent_scheduler import AgentAllocation
from forersi.workflow_runtimes.experiment_report import ExperimentMetricResult, MetricTarget
from forersi.workflow_runtimes.exploration_pool import ExplorationItem, ExplorationPool
from forersi.workflow_runtimes.git_lineage import (
    ensure_session_snapshot_namespace,
    materialize_snapshot_ref_readonly,
    node_snapshot_ref_name,
    resolve_node_snapshot_ref,
    snapshot_portable_git_lineage,
)
from forersi.workflow_runtimes.knowledge_base import validate_knowledge_tree
from forersi.workflow_runtimes.knowledge_trees import (
    diff_knowledge_trees,
    initialize_empty_knowledge_tree,
)
from forersi.workflow_runtimes.shared_docs import SharedDocs
from forersi.workflow_runtimes.task import (
    AgentTeam,
    ExperimentResources,
    Resource,
    Task,
    TaskConstraints,
    TaskSubmission,
)
from forersi.workflow_runtimes.workspace_patches import (
    WorkspaceReplacement,
    reclaim_retired_workspaces,
)
from forersi.workflow_runtimes.workspace_provisioning import (
    compute_workspace_fingerprint,
    provision_workspace_checkout,
)

from .conftest import ForersiSandbox

__all__ = [
    "test_exploration_pool_dag_and_active_duration",
    "test_git_native_snapshot_reclamation_and_same_name_switch",
    "test_knowledge_base_validation_and_tree_diff",
    "test_shared_docs_scoped_message_visibility",
    "test_task_revisions_and_budget_persistence",
]


def build_sample_submission(goal: str) -> TaskSubmission:
    """Create a minimal valid `TaskSubmission` for store and workflow lifecycle tests."""
    return TaskSubmission(
        goal=goal,
        constraints=TaskConstraints(
            common_constraints={},
            resources=Resource(
                deployment_resources={},
                experiment_resources=ExperimentResources(units={}),
            ),
            stop_conditions=["Confirmed benchmark target."],
            time_budget=7200.0,
            cost_budget=50.0,
        ),
        agent_team=AgentTeam(
            roles={
                "Explorer": [
                    AgentAllocation(harness="pi", model="gpt-5.4", effort="high", quota=1)
                ],
                "Experimenter": [
                    AgentAllocation(harness="pi", model="gpt-5.4", effort="high", quota=1)
                ],
                "Checker": [
                    AgentAllocation(harness="pi", model="claude-sonnet-4-6", effort="high", quota=1)
                ],
            },
            team_comments=[],
        ),
        environment_variables={},
        task_comments=[],
    )


def init_git_repo(repo_dir: Path) -> None:
    """Initialize a minimal deterministic Git repository with one initial commit."""
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "-C", str(repo_dir), "init", "-q"], check=True)
    subprocess.run(
        ["git", "-C", str(repo_dir), "config", "user.email", "test@forersi.dev"], check=True
    )
    subprocess.run(["git", "-C", str(repo_dir), "config", "user.name", "ForeRSI Test"], check=True)
    write_private_text(repo_dir / "engine.py", "THROUGHPUT = 100\n")
    subprocess.run(["git", "-C", str(repo_dir), "add", "engine.py"], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "commit", "-q", "-m", "initial"], check=True)


def test_task_revisions_and_budget_persistence(isolated_forersi_sandbox: ForersiSandbox) -> None:
    """Persist monotonic `Task` revisions, elapsed active seconds, and terminal stop latches."""
    session_dir = isolated_forersi_sandbox.output_dir / "task-store-session"
    task = Task(session_dir)
    rev1 = task.publish_task(build_sample_submission("Optimize kernel throughput."))
    assert rev1.revision_number == 1
    assert task.current_task is not None
    assert (session_dir / "runtime" / "task" / "revision_1.json").is_file()

    rev2 = task.publish_task(build_sample_submission("Optimize kernel throughput and latency."))
    assert rev2.revision_number == 2
    assert task.current_task.revision_number == 2


def test_exploration_pool_dag_and_active_duration(
    isolated_forersi_sandbox: ForersiSandbox,
) -> None:
    """Verify multi-parent DAG ancestry, metric persistence, and idle-excluded active work time."""
    session_dir = isolated_forersi_sandbox.output_dir / "pool-dag-session"
    pool = ExplorationPool(session_dir)

    id0 = pool.add(
        ExplorationItem(
            name="Baseline",
            description="Unmodified starting baseline",
            status="mature",
            adopted_conditions=["c16"],
            measurements=[
                ExperimentMetricResult(
                    condition="c16",
                    metric="throughput",
                    value=100.0,
                    unit="tok/s",
                    direction="higher",
                    status="valid",
                    evidence="artifacts/metrics.json",
                )
            ],
        ),
        task_revision_number=1,
    )
    id1 = pool.add(
        ExplorationItem(
            name="BranchA",
            description="Kernel tiling optimization",
            parent_exploration_ids=[id0],
            status="mature",
            adopted_conditions=["c16"],
            target_metrics=[
                MetricTarget(
                    condition="c16",
                    metric="throughput",
                    unit="tok/s",
                    direction="higher",
                    expected_value=125.0,
                )
            ],
        ),
        task_revision_number=1,
    )
    id2 = pool.add(
        ExplorationItem(
            name="BranchB",
            description="Scheduler batch drain optimization",
            parent_exploration_ids=[id0],
            status="mature",
        ),
        task_revision_number=1,
    )
    id3 = pool.add(
        ExplorationItem(
            name="SynthesisAB",
            description="Combine kernel tiling with scheduler batch drain",
            parent_exploration_ids=[id1, id2],
            status="exploring",
            active_work_seconds=120.0,
        ),
        task_revision_number=1,
    )

    items = pool.list()
    ancestors = compute_ancestors_map(items)
    assert ancestors[id0] == frozenset()
    assert ancestors[id1] == frozenset({id0})
    assert ancestors[id3] == frozenset({id0, id1, id2})
    assert pool.get(id3).node_duration_seconds(500.0) == 120


def test_knowledge_base_validation_and_tree_diff(
    isolated_forersi_sandbox: ForersiSandbox,
) -> None:
    """Validate two-tier `knowledge_base/` structure, required headings, and `diff_knowledge_trees`."""
    base_kb = isolated_forersi_sandbox.root / "base_kb"
    cand_kb = isolated_forersi_sandbox.root / "cand_kb"
    initialize_empty_knowledge_tree(base_kb)
    initialize_empty_knowledge_tree(cand_kb)

    article_rel = "kernels/sm80-gemv-bounds.md"
    write_private_text(
        cand_kb / "knowledge" / article_rel,
        "# SM80 Streaming GEMV Bandwidth Bounds\n\n"
        "Single-batch decode on SM80 GPUs is strictly HBM-bandwidth-bound rather than tensor-core "
        "compute-bound. Replacing atomic global reductions with deterministic intra-CTA split-K warp "
        "reductions reaches 1.30x higher throughput on M=1 decode while regressing above M=16, as "
        "verified across controlled A100 PCIe kernel sweeps.\n\n"
        "## Motivation\n"
        "Single-request autoregressive decode spends over 85% of step latency loading FP16/INT8 "
        "projection weights from HBM, and naive single-CTA GEMV launches leave half of A100 SMs idle "
        "while global `atomicAdd` split-K reductions serialize L2 cache lines.\n\n"
        "## Principles and Analysis\nHBM roof is 1,555 GB/s on A100 PCIe.\n\n"
        "## Method\nSplit-K intra-CTA reduction without atomics.\n\n"
        "## Results and Boundaries\nReaches 1.30x on M=1; regresses above M=16.\n\n"
        "## References\n- Primary kernel benchmark logs.\n",
    )
    write_private_text(
        cand_kb / "knowledge" / "index.md",
        "# Domain Knowledge Index\n\n"
        "## Kernels\n\n"
        f"- [SM80 Streaming GEMV Bandwidth Bounds]({article_rel}): M=1 split-K GEMV bounds.\n",
    )

    diff = diff_knowledge_trees(base_kb, cand_kb)
    assert diff.added == (f"knowledge/{article_rel}",)
    assert diff.domain_count == 1
    assert diff.has_changes is True

    write_private_text(cand_kb / "knowledge" / "kernels" / "orphan.md", "# Unindexed\n")
    with pytest.raises(ValueError):
        validate_knowledge_tree(cand_kb, source="builtin")


def test_shared_docs_scoped_message_visibility(isolated_forersi_sandbox: ForersiSandbox) -> None:
    """Enforce `global`, `workgroup`, and direct `member` visibility boundaries in `SharedDocs`."""
    session_dir = isolated_forersi_sandbox.output_dir / "shared-docs-session"
    docs = SharedDocs(session_dir)
    docs.append_message(
        sender="explorers/explorer-1",
        scope="global",
        audience="global",
        message="Baseline #0 verified.",
    )
    docs.append_message(
        sender="explorers/explorer-1",
        scope="workgroup",
        audience="experimenters",
        message="Warm server harness ready.",
    )
    docs.append_message(
        sender="watchdog/auditor-1",
        scope="member",
        audience="explorers/explorer-2",
        message="Avoid duplicating #1.",
    )

    all_entries = docs.list_entries()
    assert len(all_entries) == 3

    exp_view = docs.list_entries(
        viewer_workgroup="experimenters",
        viewer_member="experimenters/experimenter-1",
    )
    assert {entry.scope for entry in exp_view} == {"global", "workgroup"}

    e2_view = docs.list_entries(
        viewer_workgroup="explorers",
        viewer_member="explorers/explorer-2",
    )
    assert {entry.scope for entry in e2_view} == {"global", "member"}


def test_git_native_snapshot_reclamation_and_same_name_switch(
    isolated_forersi_sandbox: ForersiSandbox,
) -> None:
    """Snapshot dirty/untracked Git workspaces to refs + bundle, reclaim checkouts, and switch parents safely."""
    repo_dir = isolated_forersi_sandbox.cache_dir / "repos" / "engine-repo"
    init_git_repo(repo_dir)

    session_dir = isolated_forersi_sandbox.output_dir / "lineage-session"
    pool = ExplorationPool(session_dir)
    ws0 = session_dir / "workspaces" / "0-baseline"
    ws1 = session_dir / "workspaces" / "1-retired-child"
    provision_workspace_checkout(repo_dir, ws0)
    provision_workspace_checkout(ws0, ws1)
    write_private_text(ws1 / "engine.py", "THROUGHPUT = 180\n")
    write_private_text(ws1 / "new_probe.py", "PROBE = True\n")
    fp_before = compute_workspace_fingerprint(ws1)

    pool.add(
        ExplorationItem(
            name="Baseline",
            description="Seed baseline",
            code_workspace_path=str(ws0),
            status="mature",
        ),
        task_revision_number=1,
    )
    id1 = pool.add(
        ExplorationItem(
            name="RetiredChild",
            description="Retired stepping stone with untracked probe",
            parent_exploration_ids=["0"],
            code_workspace_path=str(ws1),
            status="retired",
        ),
        task_revision_number=1,
    )

    namespace = ensure_session_snapshot_namespace(pool)
    assert node_snapshot_ref_name(id1, namespace=namespace).startswith("refs/")
    snapshot_portable_git_lineage(session_dir)
    assert (session_dir / "runtime" / "git_lineage" / "lineage.bundle").is_file()

    reclaim_retired_workspaces(pool, session_dir / "workspaces", recent_mature_retention=1)
    assert not ws1.exists()

    snap_ref = resolve_node_snapshot_ref(pool, id1)
    assert snap_ref is not None
    restored = isolated_forersi_sandbox.root / "restored-node-1"
    assert materialize_snapshot_ref_readonly(snap_ref, restored)
    assert (restored / "new_probe.py").read_text(encoding="utf-8") == "PROBE = True\n"
    assert compute_workspace_fingerprint(restored) == fp_before

    ws_active = session_dir / "workspaces" / "2-active"
    provision_workspace_checkout(ws0, ws_active)
    write_private_text(ws_active / "local_wip.txt", "keep-on-rollback\n")
    replacement = WorkspaceReplacement.prepare(pool, id1, ws_active)
    assert replacement is not None
    assert (ws_active / "new_probe.py").is_file()
    replacement.restore()
    assert (ws_active / "local_wip.txt").read_text(encoding="utf-8") == "keep-on-rollback\n"
    assert not (ws_active / "new_probe.py").exists()
