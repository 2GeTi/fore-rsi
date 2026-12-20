# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Continuous warm `AuditorAgent` running a single-step oversight turn with isolated staging."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING

from forersi.config import AgentConfig
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.exploration_pool import (
    EXPLORATION_DB_FILENAME,
    EXPLORATIONS_DIR_NAME,
    ExplorationPool,
)
from forersi.workflow_runtimes.knowledge_base import (
    KNOWLEDGE_KIND,
    META_KNOWLEDGE_KIND,
    knowledge_template_path,
)
from forersi.workflow_runtimes.session_monitor import (
    SessionSnapshot,
    build_monitored_session_context,
    write_and_summarize_monitored_context,
)
from forersi.workflow_runtimes.task import TaskRevision
from forersi.workflow_runtimes.task_pool_workflow import (
    operator_intent_digest,
    operator_intent_file_path,
)
from forersi.workflow_runtimes.workgroup import Workgroup
from forersi.workflow_runtimes.workspace_provisioning import resolve_git_common_dir
from forersi.workflows.principles import resolve_principle_paths

from .staging import (
    StagedDiffSummary,
    WatchdogStagingArea,
    collect_staged_changes,
    prepare_watchdog_staging,
)
from .tools import (
    WatchdogAuditDecision,
    commit_watchdog_audit,
    is_urgent_watchdog_incident,
    session_role_quotas,
)

if TYPE_CHECKING:
    from ...workflow import SidecarWatchdogWorkflow

__all__ = [
    "AuditorAgent",
    "build_watchdog_coverage_cursor",
    "collect_watchdog_telemetry",
]


class AuditorAgent(BaseAgent):
    """Stateful single-step session overseer coordinating teammate nudges and staged repairs."""

    role_name = "Auditor"
    step_models = (WatchdogAuditDecision,)

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: SidecarWatchdogWorkflow,
    ) -> None:
        """Initialize single-step `Auditor` submission model without global filesystem escape."""
        self.workflow = workflow
        self.review_number = workflow.checkpoint.review_number
        self.current_draft_report_path: Path | None = None
        self.current_staging: WatchdogStagingArea | None = None
        self.last_audited_cursor_update: dict[str, object] | None = None
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow)
        self.refresh_system_prompt()

    def refresh_system_prompt(self) -> None:
        """Render or refresh `Auditor` system instructions against active prompt directories."""
        self.update_system_prompt(
            merge_prompts(
                [
                    self.workflow.render_role_prompt("common/system.j2"),
                    self.workflow.render_role_prompt(
                        "auditor/system.j2",
                        {
                            "role_name": self.role_name,
                            "domain_template_path": knowledge_template_path(
                                KNOWLEDGE_KIND, language="en"
                            ),
                            "meta_template_path": knowledge_template_path(
                                META_KNOWLEDGE_KIND, language="en"
                            ),
                        },
                    ),
                ]
            )
        )

    async def run_audit_turn(
        self,
        revision: TaskRevision,
        *,
        target_session_dir: Path,
        wake_reasons: tuple[str, ...],
        target_snapshot: SessionSnapshot | None,
        feedback: str | None = None,
    ) -> tuple[
        WatchdogAuditDecision,
        Path,
        dict[str, object],
        WatchdogStagingArea,
        StagedDiffSummary,
    ]:
        """Execute one direct single-step `Auditor` turn with isolated staging for file edits."""
        sidecar_intent = operator_intent_file_path(self.workflow.session_directory)
        target_intent = operator_intent_file_path(target_session_dir)
        intent_digest = operator_intent_digest(sidecar_intent, target_intent)
        started_steering_revision = int(self.workflow.checkpoint.steering_revision)
        target_signature: list[object] | None = (
            [
                target_snapshot.session_name,
                target_snapshot.state,
                target_snapshot.settled_items,
                target_snapshot.mature_items,
                target_snapshot.failed_attempts,
            ]
            if target_snapshot is not None
            else None
        )
        target_identity = (
            "attached"
            if self.workflow.attached_parent is not None
            else target_session_dir.resolve().name
        )
        cycle_signature: list[object] = [
            int(revision.revision_number),
            target_identity,
            feedback or "",
            intent_digest,
            started_steering_revision,
            target_signature,
        ]
        cycle = self.workflow.start_resumable_cycle(
            self,
            revision_number=int(revision.revision_number),
            cycle_signature=cycle_signature,
            next_review_number=self.workflow.checkpoint.review_number + 1,
            path_key="draft_report_path",
        )
        self.review_number = cycle.review_number
        draft_report_path = cycle.review_path
        self.current_draft_report_path = draft_report_path
        self.current_staging = None

        parent = self.workflow.attached_parent
        target_context = (
            build_monitored_session_context(
                target_session_dir.parent,
                str(target_session_dir),
                live_task=getattr(parent, "task", None) if parent is not None else None,
            )
            or {}
        )
        coverage_cursor, cursor_snapshot = build_watchdog_coverage_cursor(
            self.workflow.checkpoint,
            target_context,
        )
        snapshot_path, compact_target_context = write_and_summarize_monitored_context(
            self.workflow.session_directory,
            target_context,
            coverage_cursor=coverage_cursor,
        )
        has_target_records = bool(
            target_context.get("all_transcript_paths")
            or target_context.get("nodes_summary")
            or (target_session_dir / "explorations" / "lineage.sqlite3").is_file()
        )
        target_task_file = self.workflow.resolve_target_task_file(target_session_dir, revision)
        live_queues: dict[str, object] = {}
        if parent is not None:
            experiment_subflow = getattr(parent, "experiments", None)
            if experiment_subflow is not None and hasattr(experiment_subflow, "entries"):
                live_queues["experiment_entries"] = [
                    {
                        "item_id": item_id,
                        "phase": entry.phase,
                        "leased_units": list(entry.leased_units),
                    }
                    for item_id, entry in experiment_subflow.entries.items()
                ]
            exploration_subflow = getattr(parent, "exploration", None)
            if exploration_subflow is not None:
                live_queues["settled_candidates_total"] = getattr(
                    exploration_subflow, "settled_candidates_total", 0
                )
                live_queues["unpromoted_settled_streak"] = getattr(
                    exploration_subflow, "unpromoted_settled_streak", 0
                )
                live_queues["ready_to_conclude"] = list(
                    getattr(exploration_subflow, "ready_to_conclude", ())
                )

        watchdog_telemetry = collect_watchdog_telemetry(
            target_context,
            live_queues=live_queues,
            target_session_dir=target_session_dir,
            shared_repos_dir=self.workflow.shared_cache.repos_dir,
            attached_parent=parent,
        )
        urgent_incident_mode = is_urgent_watchdog_incident(wake_reasons)
        principle_paths = [
            str(path) for path in resolve_principle_paths(("oversight", "eval", "ui_copy"))
        ]
        try:
            staging = prepare_watchdog_staging(
                self.workflow.session_directory,
                target_session_dir,
                review_number=self.review_number,
            )
            self.current_staging = staging
            self.workflow.checkpoint.current_stage = "review"
            decision = await cycle.run_step(
                None,
                WatchdogAuditDecision,
                template="auditor/review.j2",
                context={
                    "revision": revision.revision_number,
                    "task_file": target_task_file,
                    "review_number": self.review_number,
                    "draft_report_path": draft_report_path.resolve(),
                    "target_session_dir": target_session_dir.resolve(),
                    "is_attached": parent is not None,
                    "urgent_incident_mode": urgent_incident_mode,
                    "wake_reasons": wake_reasons,
                    "principle_paths": principle_paths,
                    "state_card_path": str(cycle.state_card_path),
                    "target_context_snapshot_path": (
                        str(snapshot_path) if snapshot_path is not None else None
                    ),
                    "coverage_cursor": coverage_cursor,
                    "watchdog_telemetry": watchdog_telemetry,
                    "target_snapshot": target_snapshot.to_dict() if target_snapshot else None,
                    "target_context": compact_target_context,
                    "live_queues": live_queues,
                    "staging_root": staging.staging_root,
                    "staged_shared_dir": staging.shared_dir,
                    "staged_knowledge_base_dir": staging.knowledge_base_dir,
                    "feedback": feedback,
                    "tool": WatchdogAuditDecision.tool_name,
                },
                step=f"watchdog_review_{self.review_number}",
                validate=lambda item: commit_watchdog_audit(
                    self,
                    item,
                    has_target_records=has_target_records,
                ),
                retry_prompt=(
                    "Inspect primary target files directly (recording them in `inspected_paths`), "
                    f"write your review to `{draft_report_path}` (staging any `shared/` or "
                    f"`knowledge_base/` edits strictly under `{staging.staging_root}`), and submit "
                    f"`{WatchdogAuditDecision.tool_name}`."
                ),
            )
            carryover_open = [
                *(f"demoted #{d.exploration_item_id}" for d in decision.demote_mature_nodes),
                *(
                    f"invalidated #{inv.exploration_item_id}"
                    for inv in decision.invalidate_measurements
                ),
                *decision.requested_directions[:4],
            ]
            cycle.write_state_card(
                [
                    f"# Watchdog Cycle #{self.review_number} State Card",
                    f"- Target: `{target_session_dir.resolve()}` (`attached={parent is not None}`, `urgent={urgent_incident_mode}`)",
                    f"- Wake reasons: {', '.join(wake_reasons)}",
                    f"- Action: `{decision.action}` | summary: {decision.summary[:320]}",
                ],
                carryover_items=carryover_open or None,
            )
            self.last_audited_cursor_update = {
                **cursor_snapshot,
                "review_number": self.review_number,
            }
            staged_diff = collect_staged_changes(staging)
            return decision, draft_report_path, compact_target_context or {}, staging, staged_diff
        finally:
            self.current_staging = None


def build_watchdog_coverage_cursor(
    checkpoint: object,
    target_context: Mapping[str, object],
) -> tuple[dict[str, object], dict[str, object]]:
    """Compute Watchdog coverage cursor (node delta and turn/USD spend delta since last review)."""
    last_node_raw = getattr(checkpoint, "last_audited_node_id", None)
    last_node_id = str(last_node_raw) if isinstance(last_node_raw, str) and last_node_raw else None
    last_node_num = int(last_node_id) if last_node_id and last_node_id.isdigit() else -1
    last_turns = int(getattr(checkpoint, "last_audited_total_turns", 0) or 0)
    last_cost = float(getattr(checkpoint, "last_audited_cost_usd", 0.0) or 0.0)

    raw_nodes = target_context.get("nodes_summary")
    nodes = (
        [row for row in raw_nodes if isinstance(row, Mapping)]
        if isinstance(raw_nodes, list)
        else []
    )
    newest_node_id: str | None = last_node_id
    newest_node_num = last_node_num
    new_node_ids: list[str] = []
    for row in nodes:
        node_id = str(row.get("id") or "").strip()
        if not node_id:
            continue
        if node_id.isdigit():
            num = int(node_id)
            if num > newest_node_num:
                newest_node_num = num
                newest_node_id = node_id
            if last_node_id is None or num > last_node_num:
                new_node_ids.append(node_id)
        elif last_node_id is None or node_id != last_node_id:
            newest_node_id = node_id
            new_node_ids.append(node_id)

    raw_usage = target_context.get("usage")
    usage_map = raw_usage if isinstance(raw_usage, Mapping) else {}
    current_turns = int(usage_map.get("total_turns") or 0)
    current_cost = float(usage_map.get("cost_usd") or 0.0)
    delta_turns = max(0, current_turns - last_turns)
    delta_cost = round(max(0.0, current_cost - last_cost), 4)

    cursor_for_prompt: dict[str, object] = {
        "last_audited_node_id": last_node_id,
        "new_nodes_since_last_audit": len(new_node_ids),
        "new_node_ids_sample": new_node_ids[-8:],
        "delta_turns": delta_turns,
        "delta_cost_usd": delta_cost,
    }
    return cursor_for_prompt, {
        "last_audited_node_id": newest_node_id,
        "last_audited_total_turns": current_turns,
        "last_audited_cost_usd": round(current_cost, 4),
    }


def collect_watchdog_telemetry(
    target_context: Mapping[str, object],
    *,
    live_queues: Mapping[str, object] | None = None,
    target_session_dir: Path | None = None,
    shared_repos_dir: Path | None = None,
    attached_parent: object | None = None,
) -> dict[str, object]:
    """Collect compact factual role-spend, queue/settlement, and external-repo telemetry for `Auditor`."""
    raw_usage = target_context.get("usage")
    usage_map = raw_usage if isinstance(raw_usage, Mapping) else {}
    raw_by_role = usage_map.get("by_role")
    by_role = raw_by_role if isinstance(raw_by_role, Mapping) else {}
    turns_by_role = {
        str(role_key): int(entry.get("turns") or 0)
        for role_key, entry in by_role.items()
        if isinstance(entry, Mapping)
    }
    configured_roles = sorted(
        session_role_quotas(attached_parent=attached_parent, target_session_dir=target_session_dir)
    )

    raw_entries = live_queues.get("experiment_entries") if isinstance(live_queues, Mapping) else ()
    live_entry_count = len(raw_entries) if isinstance(raw_entries, list) else 0
    raw_unpromoted = (
        live_queues.get("unpromoted_settled_streak") if isinstance(live_queues, Mapping) else 0
    )
    unpromoted_streak = raw_unpromoted if isinstance(raw_unpromoted, int) else 0
    max_settled_since_best = 0
    raw_progress = target_context.get("metric_progress")
    if isinstance(raw_progress, list):
        for row in raw_progress:
            if isinstance(row, Mapping) and isinstance(row.get("settled_since_best"), int):
                max_settled_since_best = max(max_settled_since_best, int(row["settled_since_best"]))

    trailing_retired_streak = 0
    settled_non_baseline = 0
    experimented_non_baseline = 0
    pool_in_flight = 0
    baseline_workspace: Path | None = None
    raw_nodes = target_context.get("nodes_summary")
    if isinstance(raw_nodes, list):
        for row in raw_nodes:
            if not isinstance(row, Mapping):
                continue
            node_id = str(row.get("id") or "")
            if node_id == "0":
                raw_workspace = str(row.get("workspace_or_patch_path") or "").strip()
                if raw_workspace and Path(raw_workspace).is_dir():
                    baseline_workspace = Path(raw_workspace).resolve()
                continue
            if row.get("reused_from"):
                continue
            if row.get("status") in ("experimenting", "queued_for_experiment"):
                pool_in_flight += 1
            if (
                row.get("measured_at_seconds") is not None
                or int(row.get("stages") or 0) > 0
                or int(row.get("measurements_count") or 0) > 0
                or float(row.get("experiment_seconds") or 0) > 0
                or bool(row.get("experimenter"))
            ):
                experimented_non_baseline += 1
            if row.get("status") in ("mature", "retired"):
                settled_non_baseline += 1
                trailing_retired_streak = (
                    trailing_retired_streak + 1 if row.get("status") == "retired" else 0
                )

    if baseline_workspace is None and attached_parent is not None:
        with suppress(Exception):
            pool = getattr(attached_parent, "exploration_pool", None)
            if (
                pool is not None
                and (baseline_path := pool.get("0").code_workspace_path)
                and Path(baseline_path).is_dir()
            ):
                baseline_workspace = Path(baseline_path).resolve()
    if (
        baseline_workspace is None
        and target_session_dir is not None
        and (target_session_dir / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME).is_file()
    ):
        with suppress(Exception):
            baseline_path = (
                ExplorationPool(target_session_dir, read_only=True).get("0").code_workspace_path
            )
            if baseline_path and Path(baseline_path).is_dir():
                baseline_workspace = Path(baseline_path).resolve()

    excluded_repos: set[Path] = set()
    if baseline_workspace is not None:
        excluded_repos.add(baseline_workspace)
        if (common_git := resolve_git_common_dir(baseline_workspace)) is not None:
            resolved_git = common_git.resolve()
            excluded_repos.add(resolved_git)
            if resolved_git.name == ".git":
                excluded_repos.add(resolved_git.parent.resolve())

    def list_external_repo_names(repos_root: Path | None) -> list[str]:
        if repos_root is None or not repos_root.is_dir():
            return []
        names: list[str] = []
        with suppress(OSError):
            for child in sorted(repos_root.iterdir(), key=lambda entry: entry.name):
                if not child.is_dir() or child.name.startswith("."):
                    continue
                resolved_child = child.resolve()
                if resolved_child in excluded_repos:
                    continue
                child_git = resolve_git_common_dir(resolved_child)
                if child_git is not None and (
                    child_git.resolve() in excluded_repos
                    or (child_git.name == ".git" and child_git.parent.resolve() in excluded_repos)
                ):
                    continue
                names.append(child.name)
        return names

    session_repos_root = (
        target_session_dir / "shared" / "repos" if target_session_dir is not None else None
    )
    session_repos = list_external_repo_names(session_repos_root)
    shared_cache_repos = (
        []
        if (
            shared_repos_dir is not None
            and session_repos_root is not None
            and session_repos_root.exists()
            and shared_repos_dir.resolve() == session_repos_root.resolve()
        )
        else list_external_repo_names(shared_repos_dir)
    )
    return {
        "configured_roles": configured_roles,
        "turns_by_role": turns_by_role,
        "settled_non_baseline_nodes": settled_non_baseline,
        "experimented_non_baseline_nodes": experimented_non_baseline,
        "in_flight_experiment_nodes": max(live_entry_count, pool_in_flight),
        "unpromoted_settled_streak": max(unpromoted_streak, trailing_retired_streak),
        "max_settled_since_best": max_settled_since_best,
        "session_repos": session_repos[:16],
        "shared_cache_repos": shared_cache_repos[:16],
    }
