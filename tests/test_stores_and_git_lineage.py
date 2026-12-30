# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""End-to-end closed-loop tests for session stores (`Task`, `ExplorationPool`, `SharedDocs`, `KnowledgeStore`) and Git lineage."""

from __future__ import annotations

import subprocess
from pathlib import Path

from forersi.utils.paths import write_private_text
from forersi.workflow_runtimes.agent_scheduler import AgentAllocation
from forersi.workflow_runtimes.evaluation.report import ExperimentMetricResult, MetricTarget
from forersi.workflow_runtimes.exploration_pool import ExplorationItem, ExplorationPool
from forersi.workflow_runtimes.exploration_pool.git_lineage import (
    materialize_snapshot_ref_readonly,
    resolve_node_snapshot_ref,
    snapshot_portable_git_lineage,
)
from forersi.workflow_runtimes.exploration_pool.task import (
    AgentTeam,
    ExperimentResources,
    Resource,
    Task,
    TaskConstraints,
    TaskSubmission,
)
from forersi.workflow_runtimes.knowledge.shared_docs import SharedDocs
from forersi.workflow_runtimes.workspaces.provisioning import (
    compute_workspace_fingerprint,
    provision_workspace_checkout,
)
from forersi.workflow_runtimes.workspaces.reclamation import (
    WorkspaceReplacement,
    reclaim_retired_workspaces,
)

from .conftest import ForersiSandbox

__all__ = [
    "build_sample_submission",
    "init_git_repo",
    "test_session_stores_and_git_lineage_lifecycle",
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


def test_session_stores_and_git_lineage_lifecycle(
    isolated_forersi_sandbox: ForersiSandbox,
) -> None:
    """Exercise `Task`, `SharedDocs`, `ExplorationPool` SQLite DAG, Git bundle reclamation, and switch rollback."""
    repo_dir = isolated_forersi_sandbox.cache_dir / "repos" / "engine-repo"
    init_git_repo(repo_dir)

    session_dir = isolated_forersi_sandbox.output_dir / "lineage-session"
    task = Task(session_dir)
    rev1 = task.publish_task(build_sample_submission("Optimize kernel throughput."))
    rev2 = task.publish_task(build_sample_submission("Optimize kernel throughput and latency."))
    assert (rev1.revision_number, rev2.revision_number) == (1, 2)
    assert task.current_task is not None and task.current_task.revision_number == 2
    assert (session_dir / "runtime" / "task" / "revision_2.json").is_file()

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
        sender="watchdogs/watchdog-1",
        scope="member",
        audience="explorers/explorer-2",
        message="Avoid duplicating #1.",
    )
    assert len(docs.list_entries()) == 3
    assert {
        entry.scope
        for entry in docs.list_entries(
            viewer_workgroup="experimenters",
            viewer_member="experimenters/experimenter-1",
        )
    } == {"global", "workgroup"}
    assert {
        entry.scope
        for entry in docs.list_entries(
            viewer_workgroup="explorers",
            viewer_member="explorers/explorer-2",
        )
    } == {"global", "member"}

    pool = ExplorationPool(session_dir)
    ws0 = session_dir / "workspaces" / "0-baseline"
    ws1 = session_dir / "workspaces" / "1-retired-child"
    provision_workspace_checkout(repo_dir, ws0)
    provision_workspace_checkout(ws0, ws1)
    write_private_text(ws1 / "engine.py", "THROUGHPUT = 180\n")
    write_private_text(ws1 / "new_probe.py", "PROBE = True\n")
    fp_before = compute_workspace_fingerprint(ws1)

    id0 = pool.add(
        ExplorationItem(
            name="Baseline",
            description="Unmodified starting baseline",
            code_workspace_path=str(ws0),
            status="mature",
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
        task_revision_number=2,
    )
    id1 = pool.add(
        ExplorationItem(
            name="RetiredChild",
            description="Retired branch with untracked probe",
            parent_exploration_ids=[id0],
            code_workspace_path=str(ws1),
            status="retired",
        ),
        task_revision_number=2,
    )
    ws_ref = session_dir / "workspaces" / "2-reference-tool"
    provision_workspace_checkout(ws0, ws_ref)
    write_private_text(ws_ref / "fast_verifier.py", "VERIFIER = True\n")
    id_ref = pool.add(
        ExplorationItem(
            name="ReferenceVerifier",
            description="Verified reusable fast verifier preserved as reference node",
            parent_exploration_ids=[id0],
            code_workspace_path=str(ws_ref),
            status="reference",
        ),
        task_revision_number=2,
    )
    id2 = pool.add(
        ExplorationItem(
            name="MatureBranch",
            description="Kernel tiling optimization",
            parent_exploration_ids=[id0],
            status="mature",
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
        task_revision_number=2,
    )
    id3 = pool.add(
        ExplorationItem(
            name="Synthesis",
            description="Combine retired probe insight with kernel tiling and reference verifier",
            parent_exploration_ids=[id1, id_ref, id2],
            status="exploring",
            active_work_seconds=120.0,
        ),
        task_revision_number=2,
    )
    assert pool.ancestor_ids(id3) == {id0, id1, id_ref, id2}
    assert pool.get(id3).node_duration_seconds(500.0) == 120

    assert snapshot_portable_git_lineage(session_dir) is True
    assert (session_dir / "runtime" / "git_lineage" / "lineage.bundle").is_file()

    # In-flight child `id3` (`status="exploring"`) keeps parent checkout `ws1` pinned until settled.
    reclaim_retired_workspaces(pool, session_dir / "workspaces", recent_mature_retention=1)
    assert ws1.is_dir()
    assert ws_ref.is_dir()

    pool.update(id3, status="mature")
    reclaim_retired_workspaces(pool, session_dir / "workspaces", recent_mature_retention=1)
    assert not ws1.exists()
    # Reference node workspace must remain preserved intact across reclamation!
    assert ws_ref.is_dir()
    assert (ws_ref / "fast_verifier.py").read_text(encoding="utf-8") == "VERIFIER = True\n"
    assert resolve_node_snapshot_ref(pool, id_ref) is not None

    snap_ref = resolve_node_snapshot_ref(pool, id1)
    assert snap_ref is not None
    restored = isolated_forersi_sandbox.root / "restored-node-1"
    assert materialize_snapshot_ref_readonly(snap_ref, restored)
    assert (restored / "new_probe.py").read_text(encoding="utf-8") == "PROBE = True\n"
    assert compute_workspace_fingerprint(restored) == fp_before

    ws_active = session_dir / "workspaces" / "3-active"
    provision_workspace_checkout(ws0, ws_active)
    write_private_text(ws_active / "local_wip.txt", "keep-on-rollback\n")
    replacement = WorkspaceReplacement.prepare(pool, id1, ws_active)
    assert replacement is not None
    assert (ws_active / "new_probe.py").is_file()
    replacement.restore()
    assert (ws_active / "local_wip.txt").read_text(encoding="utf-8") == "keep-on-rollback\n"
    assert not (ws_active / "new_probe.py").exists()
