# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Experimenter role owning execution-host environments, shared harnesses, and leased measurements.

During Wave 0 (when `shared/experiment_runbook.md` is absent or inherited from `--reference`),
the lead `ExperimenterAgent` verifies execution-host environments, shared caches/harnesses, and
`experiment_runbook.md` once, then joins the resident pool to execute candidate waves, background
status checks, and targeted teammate or Watchdog infrastructure requests.
"""

from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager, suppress
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING

from forersi.agent_runtimes.base_runtime import MessageDeliveryMode
from forersi.agent_runtimes.tool_mcp import register_agent_tool
from forersi.config import AgentConfig
from forersi.reporting import BASELINE_ID
from forersi.utils.prompt_renderer import merge_prompts
from forersi.workflow_runtimes.base_agent import (
    BaseAgent,
    ExpectedToolCalls,
    InboxMessage,
    coalesce_inbox_messages,
)
from forersi.workflow_runtimes.experiment_report import (
    EXPERIMENT_REPORT_FILENAME,
    EXPERIMENT_REPORT_MARKDOWN_FILENAME,
    ExperimentReport,
)
from forersi.workflow_runtimes.exploration_pool import ExplorationItem
from forersi.workflow_runtimes.workgroup import Workgroup

from .tools import (
    assess_queued_experiment,
    claim_experiment,
    confirm_experiment_cleanup,
    list_experiments,
    return_queued_experiment,
    set_experiment_capacity,
    set_experiment_resources,
    submit_experiment_report,
    track_experiment,
)

if TYPE_CHECKING:
    from ...checkpoint import ExperimentQueueHint
    from ...workflow import TaskDefaultWorkflow

__all__ = ["ExperimenterAgent", "is_actionable_experimenter_notice"]

WORKGROUP_EXPERIMENTERS_PREFIX = "[Team message · workgroup:experimenters "
ACTIONABLE_INBOX_PREFIXES = (
    "[Watchdog #",
    WORKGROUP_EXPERIMENTERS_PREFIX,
    "[Team message · direct ",
)


def is_external_workgroup_request(entry: Mapping[str, object]) -> bool:
    """Return True when `entry` is a non-peer `workgroup:experimenters` request claimed by one member."""
    message = str(entry.get("message", ""))
    sender = str(entry.get("sender", ""))
    return not sender.startswith(("workflow", "experimenters/")) and message.startswith(
        WORKGROUP_EXPERIMENTERS_PREFIX
    )


def is_actionable_experimenter_notice(entry: Mapping[str, object]) -> bool:
    """Return True when `entry` is a non-peer Watchdog nudge or targeted `experimenters` request."""
    message = str(entry.get("message", ""))
    sender = str(entry.get("sender", ""))
    return not sender.startswith(("workflow", "experimenters/")) and message.startswith(
        ACTIONABLE_INBOX_PREFIXES
    )


class ExperimenterAgent(BaseAgent):
    """Own execution-host evaluation infrastructure and run measurements under dynamic pool leases.

    Lifecycle managed by `ExperimentSubflow`:
        [Wave 0 / `--reference`] `study_framework` (`shared/experiment_runbook.md`) --> joins resident pool
        [resident Experimenter]  [loop: `run_experiments` | `check_experiments` | `study_framework("inbox_request")`]
    """

    role_name = "Experimenter"
    settlement_tool_names = frozenset(
        {
            track_experiment.__name__,
            submit_experiment_report.__name__,
            return_queued_experiment.__name__,
        }
    )
    dispatch_tools = ExpectedToolCalls(
        step="run_experiment",
        tools=settlement_tool_names,
        require_all=False,
    )
    triage_tools = ExpectedToolCalls(
        step="triage_queue",
        tools=frozenset(
            {
                assess_queued_experiment.__name__,
                return_queued_experiment.__name__,
            }
        ),
        require_all=False,
    )
    check_tools = ExpectedToolCalls(
        step="check_experiments",
        tools=settlement_tool_names,
        require_all=False,
    )
    settle_tools = ExpectedToolCalls(
        step="settle_experiments",
        tools=settlement_tool_names,
        require_all=False,
    )
    cleanup_tools = ExpectedToolCalls(
        step="confirm_cleanup",
        tools=frozenset({confirm_experiment_cleanup.__name__}),
        require_all=False,
    )

    def __init__(
        self,
        agent_name: str,
        workgroup: Workgroup,
        agent_config: AgentConfig,
        *,
        workflow: "TaskDefaultWorkflow",
    ) -> None:
        """Bind menu-claim, queue-return, lease, tracking, cleanup, query, and report MCP tools to `self`."""
        self.workflow = workflow
        self.turn_settled_ids: set[str] = set()
        self.turn_claimed_ids: set[str] = set()
        self.turn_assessed_ids: set[str] = set()
        self.triage_only_turn: bool = False
        self.tracking_experiment_turn: bool = False
        self.workgroup_claim_armed: bool = False
        self.initial_prompt_sent: bool = False
        self.initial_prompt_accepted: bool = False
        self.accepting_workgroup_notices: bool = False
        self.in_flight_workgroup_notices: list[InboxMessage] = []
        self.deferred_workgroup_notices: list[InboxMessage] = []
        self.turn_initial_target_ids: tuple[str, ...] = ()
        self.current_usage_node_ids: tuple[str, ...] = ()
        tools = [
            register_agent_tool(tool, experimenter=self)
            for tool in (
                assess_queued_experiment,
                claim_experiment,
                return_queued_experiment,
                set_experiment_resources,
                set_experiment_capacity,
                track_experiment,
                list_experiments,
                confirm_experiment_cleanup,
                submit_experiment_report,
            )
        ]
        super().__init__(agent_name, workgroup, agent_config, workflow=workflow, tools=tools)
        self.system_prompt = merge_prompts(
            [
                workflow.render_role_prompt("common/system.j2"),
                workflow.render_role_prompt("experimenter/system.j2"),
            ]
        )

    # ------------------------------------------------------------------
    # Bring-up / infrastructure maintenance, menu launch, and check turns
    # ------------------------------------------------------------------

    async def study_framework(self, task_file: Path, *, maintenance_mode: str = "") -> None:
        """Prepare or update execution-host environments, shared harnesses, and `experiment_runbook.md`.

        Modes:
            `""`                --> Wave-0 / `--reference` bring-up before Wave-1 launches
            `"inbox_request"`   --> Fulfill a targeted teammate or Watchdog infrastructure request
        """
        if maintenance_mode and not self.has_actionable_inbox_request():
            return
        self.turn_settled_ids.clear()
        self.turn_claimed_ids.clear()
        self.turn_assessed_ids.clear()
        self.turn_initial_target_ids = ()
        self.current_usage_node_ids = ()
        from ...subflows.experiment_leases import free_units, resource_assignments

        team = self.workflow.experiments
        refresh_existing = not maintenance_mode and self.workflow.has_experiment_runbook()
        base_item: ExplorationItem | None = None
        with suppress(FileNotFoundError, KeyError):
            base_item = self.workflow.exploration_pool.get(BASELINE_ID)
        prompt = self.render_turn_prompt(
            "experimenter/study_framework.j2",
            {
                "task_file": task_file,
                "runbook_path": self.workflow.runbook_path,
                "shared_cache": self.workflow.shared_cache,
                "maintenance_mode": maintenance_mode,
                "refresh_existing": refresh_existing,
                "baseline_registered": base_item is not None,
                "baseline_workspace_path": base_item.code_workspace_path if base_item else None,
                "baseline_experiment_spec": base_item.experiment_spec if base_item else None,
                "baseline_experiment_commands": (
                    list(base_item.experiment_commands) if base_item else []
                ),
                "resource_units": dict(team.resource_units),
                "free_units": list(free_units(team)),
                "allocations": resource_assignments(team),
            },
        )
        claim_workgroup_requests = (
            bool(maintenance_mode) or self.should_piggyback_workgroup_notices()
        )
        with self.claim_workgroup_notices(enabled=claim_workgroup_requests):
            await self.run_unstructured_turn(prompt, step="study_framework")
            self.workgroup_claim_armed = False
            self.accepting_workgroup_notices = False
            if (
                not self.is_workflow_stopping()
                and not maintenance_mode
                and not self.workflow.has_experiment_runbook()
            ):
                await self.run_unstructured_turn(
                    f"Write the experiment runbook directly to `{self.workflow.runbook_path}` now.",
                    step="study_framework",
                )
        if not self.is_workflow_stopping():
            self.workflow.request_report_refresh()

    async def run_experiments(
        self,
        assignments: Sequence[tuple[str, str]] = (),
        *,
        menu_item_ids: Sequence[str] = (),
        wave_index: int = 1,
        wave_size: int = 1,
        wave_peers: Sequence[str] = (),
    ) -> str | None:
        """Execute mandatory `#0`/resumed assignments or self-select candidates from `menu_item_ids`.

        Submission flow (`measure_exploration_items` / `select_and_measure_menu`):
            `run_experiment.j2` --> `claim_experiment` + (`submit_experiment_report` | `track_experiment`)
                                +-- `return_queued_experiment` | `assess_queued_experiment`
                                +-- [unsettled claim] retry settles claimed items ONLY (never reruns)
        """
        if not assignments and not menu_item_ids:
            return None
        from forersi.workflow_runtimes.workspace_provisioning import (
            frontier_leader_exploration_ids,
        )

        from ...subflows.experiment_leases import (
            describe_member_runs,
            describe_member_warm_state,
            describe_peer_runs,
            describe_warm_units,
            free_units,
            queued_experiment_summaries,
            resource_assignments,
            retired_non_leader_ancestors,
            unit_warm_level,
        )

        team = self.workflow.experiments
        self.turn_settled_ids = set()
        self.turn_claimed_ids = set()
        self.turn_assessed_ids = set()
        # Stage: Wait for any in-flight reactive background-task wakeup on this member before
        # snapshotting free leases, active runs, pending menu, and comparison catalog.
        await self.agent_runtime.wait_for_operator_turn()
        report_tool = submit_experiment_report.__name__
        track_tool = track_experiment.__name__
        claim_tool = claim_experiment.__name__
        return_tool = return_queued_experiment.__name__
        assess_tool = assess_queued_experiment.__name__
        exploration_pool = self.workflow.exploration_pool
        assigned_id_set = {eid for eid, _ in assignments}

        def build_item_paths(item_id: str, item: ExplorationItem) -> dict[str, object]:
            return {
                "exploration_item": item,
                "exploration_record_path": exploration_pool.exploration_record_path(
                    item_id, name=item.name
                ),
                "artifacts_directory": (
                    exploration_pool.item_directory(item_id, item.name) / "artifacts"
                ).resolve(),
                "report_path": exploration_pool.item_file(
                    item_id, EXPERIMENT_REPORT_FILENAME, name=item.name
                ),
                "report_markdown_path": exploration_pool.item_file(
                    item_id, EXPERIMENT_REPORT_MARKDOWN_FILENAME, name=item.name
                ),
                "node_spend": self.workflow.node_spend_telemetry(item_id),
            }

        batch_entries: list[dict[str, object]] = []
        for exploration_item_id, resource_grant in assignments:
            exploration_item = exploration_pool.get(exploration_item_id)
            entry = team.entries.get(exploration_item_id)
            ancestors = sorted(
                exploration_pool.ancestor_ids(exploration_item_id),
                key=lambda key: (0, int(key)) if key.isdecimal() else (1, key),
            )
            resume_pin = entry.resume_pin if entry is not None else None
            batch_entries.append(
                {
                    **build_item_paths(exploration_item_id, exploration_item),
                    "ancestor_ids": ancestors,
                    "resource_grant": resource_grant,
                    "leased_units": list(entry.leased_units) if entry is not None else [],
                    "resumed_interrupted": resume_pin is not None,
                    "interrupted_note": (
                        resume_pin.note if resume_pin is not None and resume_pin.note else None
                    ),
                }
            )

        now = monotonic()
        free_now = free_units(team)
        free_set = set(free_now)
        all_items_by_id = (
            {
                it.exploration_id: it
                for it in exploration_pool.list()
                if it.exploration_id is not None
            }
            if menu_item_ids
            else {}
        )
        leader_ids = frontier_leader_exploration_ids(exploration_pool) if menu_item_ids else set()
        calibration_ledger = build_experimenter_calibration_ledger(self.workflow)
        ranked_menu: list[tuple[tuple[int, int, float, int], dict[str, object]]] = []
        for arrival_idx, candidate_id in enumerate(menu_item_ids):
            if candidate_id in assigned_id_set:
                continue
            entry = team.entries.get(candidate_id)
            if entry is None or not entry.is_team_waiting:
                continue
            cand_item = all_items_by_id.get(candidate_id) or exploration_pool.get(candidate_id)
            retired_ancs = retired_non_leader_ancestors(
                exploration_pool,
                candidate_id,
                items_by_id=all_items_by_id,
                leader_ids=leader_ids,
            )
            warm_units = sorted(
                (
                    -lvl,
                    unit,
                    st.last_item_id
                    if (st := team.unit_warm_states.get(unit)) is not None
                    else None,
                )
                for unit in free_now
                if (lvl := unit_warm_level(team, cand_item, unit, free_set, now)) >= 1
            )
            is_requested = entry.hint.priority == "high"
            assess_bucket, neg_assessed_gain = experimenter_assessment_sort_key(entry.hint)
            sort_key = (0 if is_requested else 1, assess_bucket, neg_assessed_gain, arrival_idx)
            ranked_menu.append(
                (
                    sort_key,
                    {
                        **build_item_paths(candidate_id, cand_item),
                        "retired_ancestors": retired_ancs,
                        "evaluation_mode": entry.hint.evaluation_mode,
                        "requested_direction": is_requested,
                        "deferred": entry.hint.deferred,
                        "coalescing_capacity": bool(entry.deferred_by),
                        "assessed_gain_pct": entry.hint.assessed_gain_pct,
                        "assessed_rationale": entry.hint.assessed_rationale,
                        "assessed_by": entry.hint.assessed_by,
                        "warm_free_units": [
                            {"unit": u, "warm_level": -neg_lvl, "last_exploration_id": last_id}
                            for neg_lvl, u, last_id in warm_units
                        ],
                    },
                )
            )
        ranked_menu.sort(key=lambda pair: pair[0])
        menu_entries: list[dict[str, object]] = [item_dict for _, item_dict in ranked_menu]

        menu_mode = not bool(batch_entries)
        triage_only = menu_mode and self.triage_only_turn
        if menu_mode and (
            not menu_entries or (not triage_only and not team.has_actionable_menu_capacity(self))
        ):
            return None
        triage_target_ids = tuple(
            str(item.exploration_id)
            for m in menu_entries
            if isinstance(item := m["exploration_item"], ExplorationItem)
            and item.exploration_id is not None
            and m.get("assessed_gain_pct") is None
            and not m.get("deferred")
        )
        if triage_only and not triage_target_ids:
            return None

        primary = batch_entries[0] if batch_entries else menu_entries[0]
        menu_id_set = {
            str(item.exploration_id)
            for m in menu_entries
            if isinstance(item := m["exploration_item"], ExplorationItem)
        }
        current_prompt = self.render_turn_prompt(
            "experimenter/run_experiment.j2",
            {
                "task_file": self.workflow.task.current_revision_file,
                "runbook_path": self.workflow.runbook_path,
                "shared_cache": self.workflow.shared_cache,
                "menu_mode": menu_mode,
                "triage_only": triage_only,
                "menu_entries": menu_entries,
                "calibration_ledger": calibration_ledger,
                "wave_index": wave_index,
                "wave_size": wave_size,
                "wave_peers": list(wave_peers),
                "artifacts_directory": primary["artifacts_directory"],
                "exploration_item": primary["exploration_item"],
                "ancestor_ids": primary.get("ancestor_ids", []),
                "exploration_record_path": primary["exploration_record_path"],
                "report_path": primary["report_path"],
                "report_markdown_path": primary["report_markdown_path"],
                "resource_grant": primary.get("resource_grant", ""),
                "leased_units": primary.get("leased_units", []),
                "node_spend": primary.get("node_spend"),
                "resumed_interrupted": primary.get("resumed_interrupted", False),
                "interrupted_note": primary.get("interrupted_note"),
                "batch_assignments": batch_entries if len(batch_entries) > 1 else [],
                "inventory": team.resource_units,
                "free_units": list(free_now),
                "allocations": resource_assignments(team),
                "warm_context": describe_member_warm_state(team, self),
                "warm_resources": describe_warm_units(team),
                "active_experiments": [
                    run
                    for run in describe_member_runs(team, self)
                    if str(run["exploration_id"]) not in assigned_id_set
                ],
                "peer_active_experiments": describe_peer_runs(team, self),
                "queued_experiments": [
                    q
                    for q in queued_experiment_summaries(team, self)
                    if str(q["exploration_id"]) not in (assigned_id_set | menu_id_set)
                ],
                "comparison_catalog": exploration_pool.comparison_catalog(),
                "tool": report_tool,
                "track_tool": track_tool,
                "claim_tool": claim_tool,
                "return_tool": return_tool,
                "assess_tool": assess_tool,
            },
        )

        def unsettled_ids() -> list[str]:
            owned_targets = [
                *dict.fromkeys((*(eid for eid, _ in assignments), *self.turn_claimed_ids))
            ]
            return [
                eid
                for eid in owned_targets
                if (entry := team.entries.get(eid)) is not None
                and entry.is_active_assignment
                and entry.owner is self
                and eid not in self.turn_settled_ids
            ]

        def pending_triage_ids() -> list[str]:
            return [
                cid
                for cid in triage_target_ids
                if (entry := team.entries.get(cid)) is not None
                and entry.is_team_waiting
                and entry.hint.assessed_gain_pct is None
                and not entry.hint.deferred
            ]

        def is_turn_complete() -> bool:
            if unsettled_ids():
                return False
            if not menu_mode:
                return True
            if triage_only:
                return not pending_triage_ids()
            return bool(self.turn_settled_ids) or not team.has_actionable_menu_capacity(self)

        def build_settle_prompt(remaining_ids: list[str]) -> str:
            if not remaining_ids and triage_only:
                unassessed = pending_triage_ids()
                return (
                    f"Finish pre-experiment queue triage for remaining unassessed candidate(s) {unassessed}: "
                    f"inspect each candidate's workspace diff, `record.md` probe evidence, and bottleneck ceiling "
                    f"(never trusting an Explorer's unverified self-claim blindly), then retire duplicates/low-ceiling ideas via "
                    f"`{return_tool}(exploration_id=..., reason=..., retire=True)`, fast-bounce fixable pre-measurement "
                    f"defects via `{return_tool}(exploration_id=..., reason=..., retire=False)`, or record your "
                    f"independent expected frontier gain via `{assess_tool}(exploration_id=..., expected_gain_pct=..., rationale=...)`."
                )
            if not remaining_ids and menu_mode:
                return (
                    f"Act on the pending experiment menu now: call `{claim_tool}(exploration_id=..., resource_ids=[...], reason=...)` "
                    f"on your chosen high-value candidate(s) and settle each claimed item via `{track_tool}` or `{report_tool}`, "
                    f"return duplicate or already-falsified queued items via `{return_tool}(exploration_id=..., reason=..., retire=...)` "
                    f"(recording pre-run expectations on unlaunched survivors via `{assess_tool}` when helpful), "
                    f"or defer on occupied/multi-unit capacity via `{track_tool}(exploration_id=..., state='waiting_for_capacity', required_units=..., note=...)`."
                )
            return (
                f"Settle remaining claimed/assigned item(s) {remaining_ids} without starting duplicate commands: "
                f"for each unsettled item, if its job is running in the background, register it with "
                f"`{track_tool}(exploration_id=..., state='running', experiment_commands=[...], estimated_seconds=..., note=..., pid=...)`; "
                f"if not started and active team runs occupy the needed capacity, defer it with "
                f"`{track_tool}(exploration_id=..., state='waiting_for_capacity', required_units=..., note=...)`; "
                f"if not started and pre-launch inspection found a duplicate or fixable defect, call `{return_tool}(exploration_id=..., reason=..., retire=...)`; "
                f"otherwise write its `experiment_report.md` and `experiment_report.json` from existing artifacts only and call "
                f"`{report_tool}(exploration_id=...)`. Set resources_released only if reuse is confirmed safe."
            )

        claim_workgroup_requests = not triage_only and self.should_piggyback_workgroup_notices()
        with (
            self.track_turn_targets((eid for eid, _ in assignments), preserve_claims=True),
            self.claim_workgroup_notices(enabled=claim_workgroup_requests),
        ):
            settled = await self.submit_until_settled(
                current_prompt,
                unsettled_ids,
                build_settle_prompt,
                select_expected=lambda first_attempt, remaining: (
                    self.triage_tools
                    if (triage_only and not remaining)
                    else (
                        self.dispatch_tools
                        if (first_attempt or (menu_mode and not remaining))
                        else self.settle_tools
                    )
                ),
                is_complete=is_turn_complete,
                extra_progress=lambda prior_settled, prior_assessed: (
                    len(self.turn_settled_ids) > prior_settled
                    or (triage_only and len(self.turn_assessed_ids) > prior_assessed)
                ),
            )
        return None if settled else "Report or tracking submission attempts exhausted."

    async def check_experiments(self, due_ids: tuple[str, ...]) -> str | None:
        """Inspect due or exited background experiments (`check_member_experiments`) and settle or refresh each:
        wait for reactive wakeup --> skip settled runs --> `check_experiments.j2` --> report | track | bounce.
        """
        from ...subflows.experiment_leases import (
            describe_member_runs,
            describe_peer_runs,
            free_units,
            member_leased_units,
            queued_experiment_summaries,
            resource_assignments,
        )

        team = self.workflow.experiments
        self.turn_settled_ids = set()
        self.turn_claimed_ids = set()
        # Stage: Let any concurrent reactive wakeup finish first so runs reported or rescheduled
        # out of band are skipped without firing a duplicate `check_experiments` prompt.
        await self.agent_runtime.wait_for_operator_turn()
        now = monotonic()
        for item_id in due_ids:
            entry = team.entries.get(item_id)
            run = entry.running if entry is not None and entry.phase == "running" else None
            backed_off = (
                entry is not None and entry.retry_not_before > 0.0 and now < entry.retry_not_before
            )
            if run is None or backed_off or (not run.pid_exited and now < run.next_check_at):
                self.turn_settled_ids.add(item_id)
        all_runs = describe_member_runs(team, self)
        due_set = {item_id for item_id in due_ids if item_id not in self.turn_settled_ids}
        due_runs = [entry for entry in all_runs if str(entry["exploration_id"]) in due_set]
        if not due_runs:
            return None
        other_active_runs = [
            entry for entry in all_runs if str(entry["exploration_id"]) not in due_set
        ]
        report_tool = submit_experiment_report.__name__
        track_tool = track_experiment.__name__
        return_tool = return_queued_experiment.__name__
        current_prompt = self.workflow.render_role_prompt(
            "experimenter/check_experiments.j2",
            {
                "task_file": self.workflow.task.current_revision_file,
                "due_runs": due_runs,
                "other_active_runs": other_active_runs,
                "peer_active_experiments": describe_peer_runs(team, self),
                "your_resources": list(member_leased_units(team, self)),
                "free_units": list(free_units(team)),
                "allocations": resource_assignments(team),
                "queued_experiments": queued_experiment_summaries(team, self),
                # Omit full pool catalog on routine status polls (keep empty tuple for StrictUndefined).
                "comparison_catalog": (),
                "tool": report_tool,
                "track_tool": track_tool,
                "return_tool": return_tool,
            },
        )

        def unsettled_due_ids() -> list[str]:
            return [
                item_id
                for item_id in due_ids
                if (entry := team.entries.get(item_id)) is not None
                and entry.phase == "running"
                and item_id not in self.turn_settled_ids
            ]

        with (
            self.track_turn_targets(due_ids, preserve_claims=True),
            self.claim_workgroup_notices(enabled=self.should_piggyback_workgroup_notices()),
        ):
            settled = await self.submit_until_settled(
                current_prompt,
                unsettled_due_ids,
                lambda remaining: (
                    f"Account for due experiment(s) {remaining} without starting duplicate jobs: "
                    f"for each item, if it crashed during pre-measurement build/import/startup preflight after processes exited cleanly, "
                    f"fast-bounce it to its Explorer via `{return_tool}(exploration_id=..., reason=..., retire=False, resources_released=True)`; "
                    f"otherwise either write its `experiment_report.md` and `experiment_report.json` after verifying cleanup and call "
                    f"`{report_tool}(exploration_id=...)`, or refresh its live progress and next reminder with "
                    f"`{track_tool}(exploration_id=..., state='running', note=..., pid=..., check_after_seconds=...)`."
                ),
                select_expected=lambda first_attempt, remaining: (
                    self.check_tools if first_attempt else self.settle_tools
                ),
            )
        return None if settled else "Experiment status-check attempts exhausted."

    async def reclaim_cleanup_holds(self, cleanup_ids: tuple[str, ...]) -> None:
        """Verify host resource cleanup and call `confirm_experiment_cleanup` for `cleanup_pending` holds."""
        team = self.workflow.experiments
        await self.agent_runtime.wait_for_operator_turn()

        def remaining_holds() -> list[str]:
            return [
                item_id
                for item_id in cleanup_ids
                if (entry := team.entries.get(item_id)) is not None
                and entry.mode == "team"
                and entry.phase == "cleanup_pending"
            ]

        pending = remaining_holds()
        if not pending:
            return
        cleanup_tool = confirm_experiment_cleanup.__name__
        lines = [
            (
                "Re-anchor on whole-session iteration velocity and clean resource hygiene: "
                "interrupted experiment(s) are holding shared resource leases in `cleanup_pending` state. "
                "Do NOT touch active peer runs; for each item below, verify its prior processes/locks "
                "are stopped and cleaned up cleanly, then call "
                f"`{cleanup_tool}(exploration_id=..., evidence=...)` immediately so free capacity returns to the team:"
            ),
            f"Runbook: `{self.workflow.runbook_path}`",
        ]
        for item_id in pending:
            entry = team.entries[item_id]
            item = self.workflow.exploration_pool.get(item_id)
            record_path = self.workflow.exploration_pool.exploration_record_path(
                item_id, name=item.name
            )
            lines.append(
                f"- Item {item_id} ({item.name}): held_units={list(entry.leased_units)}, "
                f"commands={list(item.experiment_commands)}, record=`{record_path}`"
            )
        with self.track_turn_targets(pending):
            await self.submit_until_settled(
                "\n".join(lines),
                remaining_holds,
                lambda still_pending: (
                    f"Call `{cleanup_tool}(exploration_id=..., evidence=...)` for each verified clean item "
                    f"among {still_pending} after confirming its processes and resources are released."
                ),
                select_expected=lambda first_attempt, remaining: self.cleanup_tools,
            )

    # ------------------------------------------------------------------
    # Turn tracking, inbox wakeup, prompt rendering, and fallback helpers
    # ------------------------------------------------------------------

    def is_workflow_stopping(self) -> bool:
        """Return True when the parent task stopped or a resumable pause was requested."""
        return self.workflow.task.should_stop or self.workflow.stop_requested.is_set()

    def active_usage_node_ids(self) -> tuple[str, ...]:
        """Attribute Experimenter turns to the exploration item(s) being claimed, dispatched, or checked."""
        return self.current_usage_node_ids

    def active_work_node_ids(self) -> tuple[str, ...]:
        """Return currently unsettled exploration ID(s) actively being worked on in this turn."""
        if not self.tracking_experiment_turn:
            return ()
        candidates = dict.fromkeys((*self.turn_initial_target_ids, *self.turn_claimed_ids))
        return tuple(eid for eid in candidates if eid and eid not in self.turn_settled_ids)

    def record_turn_node_id(self, exploration_id: str) -> None:
        """Append `exploration_id` onto `current_usage_node_ids` when claimed or settled mid-turn."""
        if exploration_id and exploration_id not in self.current_usage_node_ids:
            self.current_usage_node_ids = (*self.current_usage_node_ids, exploration_id)

    def handoff_state_lines(self) -> tuple[str, ...]:
        """Summarize background tracked experiments, held resource leases, and warm unit state."""
        # Break import cycle with experiment_leases -> experimenter.
        from ...subflows.experiment_leases import (
            describe_member_runs,
            describe_member_warm_state,
        )

        team = self.workflow.experiments
        lines: list[str] = []
        for run in describe_member_runs(team, self):
            note = " ".join(str(run.get("note") or "").split())[:140]
            lines.append(
                f"- Running experiment #{run['exploration_id']} "
                f"(pid={run.get('pid')}, units={run.get('units')}, "
                f"elapsed={run.get('elapsed_seconds')}s): {note}"
            )
        for snap in describe_member_warm_state(team, self) or ():
            note = " ".join(str(snap.get("note") or "").split())[:100]
            suffix = f" ({note})" if note else ""
            lines.append(
                f"- Warm unit {snap.get('unit')}: last=#{snap.get('last_exploration_id')}, "
                f"age={snap.get('age_seconds')}s{suffix}"
            )
        return tuple(lines)

    def sibling_in_flight_workgroup_messages(self) -> set[str]:
        """Return external `workgroup:experimenters` message bodies currently claimed by an active peer."""
        return {
            str(entry.get("message", ""))
            for peer in self.workgroup.agents.values()
            if peer is not self and isinstance(peer, ExperimenterAgent)
            for entry in peer.in_flight_workgroup_notices
            if is_external_workgroup_request(entry) and entry.get("message")
        }

    def should_piggyback_workgroup_notices(self) -> bool:
        """Return True when no dedicated `inbox_request` turn or idle peer can serve workgroup notices."""
        team = self.workflow.experiments
        if team.infra_turn_in_progress:
            return False
        retiring = team.planned_retiring_members()
        return not any(
            peer is not self
            and peer not in team.busy_members
            and peer not in retiring
            and peer.state not in (self.state.RETIRED, self.state.FAILED)
            for peer in team.members
        )

    def has_actionable_inbox_request(self) -> bool:
        """Return True when unread `self.inbox` holds an unclaimed Watchdog or targeted request."""
        claimed_by_peers = self.sibling_in_flight_workgroup_messages()
        return any(
            is_actionable_experimenter_notice(entry)
            and not (
                is_external_workgroup_request(entry)
                and str(entry.get("message", "")) in claimed_by_peers
            )
            for entry in (*self.deferred_workgroup_notices, *self.inbox)
        )

    def on_inbox_message(self, *, sender: BaseAgent | None) -> None:
        """Wake `ExperimentSubflow` when a runnable teammate request or Watchdog nudge arrives."""
        del sender
        if (
            self.has_actionable_inbox_request()
            and self.workflow.experiments.has_runnable_team_work()
        ):
            self.workflow.experiments.dispatch_requested.set()

    @contextmanager
    def claim_workgroup_notices(self, *, enabled: bool = True) -> Generator[None]:
        """Claim external `workgroup:experimenters` requests on initial dispatch and prune peers on settle."""
        prior_state = (
            self.workgroup_claim_armed,
            self.initial_prompt_sent,
            self.initial_prompt_accepted,
            self.accepting_workgroup_notices,
        )
        self.workgroup_claim_armed = enabled
        self.initial_prompt_sent = False
        self.initial_prompt_accepted = False
        self.accepting_workgroup_notices = enabled
        settled_cleanly = False
        try:
            yield
            settled_cleanly = not self.is_workflow_stopping()
        finally:
            (
                self.workgroup_claim_armed,
                self.initial_prompt_sent,
                self.initial_prompt_accepted,
                self.accepting_workgroup_notices,
            ) = prior_state
            if claimed := tuple(self.in_flight_workgroup_notices):
                self.in_flight_workgroup_notices.clear()
                if settled_cleanly:
                    self.deduplicate_workgroup_notices(claimed)
                else:
                    self.inbox = coalesce_inbox_messages(
                        [*claimed, *self.inbox], max_messages=self.MAX_INBOX_MESSAGES
                    )

    async def reset_conversation(self) -> bool:
        """Reset native conversation and re-enable initial-turn workgroup claiming on overflow rotation."""
        reset = await super().reset_conversation()
        if reset and self.workgroup_claim_armed:
            self.initial_prompt_sent = False
            self.initial_prompt_accepted = False
            self.accepting_workgroup_notices = True
        return reset

    async def send_message(
        self,
        message: str,
        mode: MessageDeliveryMode = "queue",
        *,
        sender: BaseAgent | str | None = None,
        expected_tool_calls: ExpectedToolCalls | None = None,
        completion_check: Callable[[], bool] | None = None,
    ) -> bool:
        """Defer actionable notices on narrow/peer-claimed turns and reserve active claims."""
        deferred_requests: list[InboxMessage] = []
        claiming_now: list[InboxMessage] = []
        if mode == "steer":
            steer_entry: InboxMessage = {"sender": self.sender_label(sender), "message": message}
            if is_external_workgroup_request(steer_entry) or (
                not self.workgroup_claim_armed and is_actionable_experimenter_notice(steer_entry)
            ):
                return False
            if self.workgroup_claim_armed and is_actionable_experimenter_notice(steer_entry):
                claiming_now.append(steer_entry)
        elif mode == "queue":
            self.sync_accessible_directories()
            await self.refresh_tools_if_needed()
            await self.agent_runtime.wait_for_operator_turn()
            if self.agent_runtime.has_pending_prompt:
                await self.agent_runtime.wait_for_settle()
            if self.initial_prompt_sent:
                if self.agent_runtime.last_prompt_accepted:
                    self.initial_prompt_accepted = True
                    self.workgroup_claim_armed = False
                elif self.workgroup_claim_armed and not self.initial_prompt_accepted:
                    self.accepting_workgroup_notices = True
            self.collect_undelivered_messages()
            if self.inbox:
                peer_claimed = self.sibling_in_flight_workgroup_messages()
                self_claimed = {
                    (str(item.get("sender", "")), str(item.get("message", "")))
                    for item in self.in_flight_workgroup_notices
                }
                kept_now: list[InboxMessage] = []
                for entry in self.inbox:
                    message_text = str(entry.get("message", ""))
                    is_external_workgroup = is_external_workgroup_request(entry)
                    if is_actionable_experimenter_notice(entry):
                        if not self.accepting_workgroup_notices or (
                            is_external_workgroup and message_text in peer_claimed
                        ):
                            deferred_requests.append(entry)
                            continue
                        entry_key = (str(entry.get("sender", "")), message_text)
                        if entry_key not in self_claimed:
                            claiming_now.append(entry)
                    kept_now.append(entry)
                if deferred_requests:
                    self.deferred_workgroup_notices.extend(deferred_requests)
                    self.inbox = kept_now
        prior_claim_count = len(self.in_flight_workgroup_notices)
        if claiming_now:
            self.in_flight_workgroup_notices.extend(claiming_now)
        accepted = False
        try:
            accepted = await super().send_message(
                message,
                mode,
                sender=sender,
                expected_tool_calls=expected_tool_calls,
                completion_check=completion_check,
            )
            if accepted and mode == "queue":
                self.initial_prompt_sent = True
                self.accepting_workgroup_notices = False
        finally:
            if claiming_now and not accepted:
                del self.in_flight_workgroup_notices[prior_claim_count:]
            if self.deferred_workgroup_notices:
                restored_requests = list(self.deferred_workgroup_notices)
                self.deferred_workgroup_notices.clear()
                self.inbox = coalesce_inbox_messages(
                    [*restored_requests, *self.inbox], max_messages=self.MAX_INBOX_MESSAGES
                )
        return accepted

    def deduplicate_workgroup_notices(self, dispatched: Sequence[InboxMessage]) -> None:
        """Prune external `workgroup:experimenters` requests consumed by `self` from sibling and saved inboxes."""
        consumed = {
            str(entry.get("message", ""))
            for entry in dispatched
            if is_external_workgroup_request(entry) and entry.get("message")
        }
        if not consumed:
            return

        def keep_unconsumed(entries: Sequence[InboxMessage]) -> list[InboxMessage]:
            return [
                entry
                for entry in entries
                if not (
                    is_external_workgroup_request(entry)
                    and str(entry.get("message", "")) in consumed
                )
            ]

        changed = False
        for peer in tuple(self.workgroup.agents.values()):
            if peer is not self and isinstance(peer, ExperimenterAgent):
                kept = keep_unconsumed(peer.inbox)
                if len(kept) != len(peer.inbox):
                    peer.inbox = kept
                    changed = True
                if peer.deferred_workgroup_notices:
                    kept_deferred = keep_unconsumed(peer.deferred_workgroup_notices)
                    if len(kept_deferred) != len(peer.deferred_workgroup_notices):
                        peer.deferred_workgroup_notices = kept_deferred
                        changed = True
        for slot_name, saved_entries in tuple(self.workgroup.saved_inboxes.items()):
            kept = keep_unconsumed(saved_entries)
            if len(kept) != len(saved_entries):
                changed = True
                if kept:
                    self.workgroup.saved_inboxes[slot_name] = kept
                else:
                    self.workgroup.saved_inboxes.pop(slot_name, None)
        if changed:
            self.workflow.save_checkpoint()

    def render_turn_prompt(self, template_name: str, context: Mapping[str, object]) -> str:
        """Render `common/user.j2` followed by `template_name` for this Experimenter member."""
        user_header = self.workflow.render_role_prompt(
            "common/user.j2",
            {
                "viewer_workgroup": self.workgroup.workgroup_name,
                "viewer_member": self.get_full_name(),
            },
        )
        return merge_prompts(
            [user_header, self.workflow.render_role_prompt(template_name, context)]
        )

    @contextmanager
    def track_turn_targets(
        self, target_ids: Iterable[str], *, preserve_claims: bool = False
    ) -> Generator[None]:
        """Bind `turn_initial_target_ids` and `tracking_experiment_turn` for the duration of a turn."""
        if not preserve_claims:
            self.turn_settled_ids = set()
            self.turn_claimed_ids = set()
        initial_targets = tuple(dict.fromkeys(target_ids))
        self.turn_initial_target_ids = initial_targets
        self.current_usage_node_ids = initial_targets
        self.tracking_experiment_turn = True
        try:
            yield
        finally:
            self.tracking_experiment_turn = False
            self.turn_initial_target_ids = ()
            self.current_usage_node_ids = ()

    async def submit_until_settled(
        self,
        initial_prompt: str,
        remaining_ids: Callable[[], list[str]],
        build_retry_prompt: Callable[[list[str]], str],
        *,
        select_expected: Callable[[bool, list[str]], ExpectedToolCalls],
        is_complete: Callable[[], bool] | None = None,
        extra_progress: Callable[[int, int], bool] | None = None,
    ) -> bool:
        """Drive bounded retry submissions until `is_complete()` holds or attempts exhaust."""
        done = is_complete or (lambda: not remaining_ids())
        limit = max(1, self.workflow_config.max_attempts)
        attempts_used, first_turn, current_prompt = 0, True, initial_prompt
        while attempts_used < limit:
            if done():
                return True
            remaining = remaining_ids()
            prior_settled, prior_assessed = len(self.turn_settled_ids), len(self.turn_assessed_ids)
            was_first_turn = first_turn
            expected = select_expected(first_turn, remaining)
            first_turn = False
            retry_prompt = build_retry_prompt(remaining)
            submitted = await self.request_submission(
                current_prompt,
                expected,
                max_attempts=limit - attempts_used,
                retry_prompt=retry_prompt,
                is_step_complete=done,
            )
            if was_first_turn:
                self.workgroup_claim_armed = False
                self.accepting_workgroup_notices = False
            if done():
                return True
            after = remaining_ids()
            made_progress = (bool(remaining) and len(after) < len(remaining)) or (
                extra_progress is not None and extra_progress(prior_settled, prior_assessed)
            )
            if made_progress:
                attempts_used = 0
            else:
                attempts_used += self.step_tool_calls.attempt_number if self.step_tool_calls else 1
                if not submitted:
                    break
            current_prompt = build_retry_prompt(after)
        return done()

    def unsettled_report(self, reason: str) -> ExperimentReport:
        """Return an `ExperimentReport` with `resources_released=False` for an unsettled measurement."""
        return ExperimentReport(
            f"No experiment report was received.\n\n{reason}\nResource cleanup is unconfirmed.",
            "No report",
            resources_released=False,
        )


def experimenter_assessment_sort_key(hint: "ExperimentQueueHint") -> tuple[int, float]:
    """Order candidates strictly by Experimenter `assessed_gain_pct` (never Explorer self-claims).

    Returns `(rank_bucket, neg_assessed_gain_pct)`:
        - bucket `0`: Experimenter-verified positive expected gain (`assessed_gain_pct > 0`, descending)
        - bucket `1`: unassessed new arrivals (`assessed_gain_pct is None`, arrival FIFO preserved)
        - bucket `2`: Experimenter-assessed dominated items (`assessed_gain_pct <= 0`, descending)
        - bucket `3`: explicitly deferred low-priority items (`deferred=True`)
    """
    if hint.deferred:
        return 3, -(hint.assessed_gain_pct or 0.0)
    gain = hint.assessed_gain_pct
    if gain is None:
        return 1, 0.0
    if gain > 0.0:
        return 0, -gain
    return 2, -gain


def build_experimenter_calibration_ledger(
    workflow: "TaskDefaultWorkflow",
    *,
    limit: int = 8,
) -> list[dict[str, object]]:
    """Return recent `(predicted_pct vs actual_vs_frontier_pct)` calibration rows to curb estimate inflation."""
    team = workflow.experiments
    history = getattr(team, "calibration_history", ())
    if not history:
        return []
    return [dict(entry) for entry in history[-limit:]]
