# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Declarative 6-step small-step state graphs and slot scaling for `TaskDefaultWorkflow`.

All legal cognitive steps, Jinja2 templates, mandatory MCP exit tools, and outgoing transitions
for `Explorer` and `Experimenter` live in `EXPLORER_STATE_GRAPH` and `EXPERIMENTER_STATE_GRAPH`.

Explorer nonlinear 6-step graph:
    STUDY <--> REFLECT <--> SELECT_DIRECTION <--> WORK <--> AWAIT_EXPERIMENT
      ^          ^                                  |
      |          +----------------------------------+
      |          +-------- BLIND_CHECK <------------+
      +-------------------------|
                                +--> SELECT_DIRECTION (accepted cleanly)
                                +--> REFLECT          (Checker-routed expectation/assumption check)
                                +--> WORK             (revise / fix bug / keep attacking)
                                +--> STUDY            (deepen research before continuing)
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from forersi.workflow_runtimes.exploration_pool import (
    ACTIVE_EXPLORATION_STATUSES,
    ExplorationItem,
)
from forersi.workflow_runtimes.state_graph import StateGraph, StepSpec

if TYPE_CHECKING:
    from .tools import ExplorerAgent

__all__ = [
    "EXPERIMENTER_STATE_GRAPH",
    "EXPLORER_STATE_GRAPH",
    "ExperimenterStep",
    "ExplorerSlot",
    "ExplorerStep",
    "PendingCheckSubmission",
    "collect_peer_slot_activities",
    "compute_desired_active_explorers",
]


class ExplorerStep(StrEnum):
    """Explicit 6-step nonlinear cognitive states for each autonomous `ExplorerSlot`."""

    STUDY = "study"
    REFLECT = "reflect"
    SELECT_DIRECTION = "select_direction"
    WORK = "work"
    AWAIT_EXPERIMENT = "await_experiment"
    BLIND_CHECK = "blind_check"

    @property
    def is_external_wait(self) -> bool:
        """Return `True` for zero-token passive waits on `Experimenter` or blind `Checker`."""
        return self in (ExplorerStep.AWAIT_EXPERIMENT, ExplorerStep.BLIND_CHECK)


class ExperimenterStep(StrEnum):
    """Explicit small-step cognitive states for each `Experimenter` worker."""

    STUDY_ENVIRONMENT = "study_environment"
    AWAIT_QUEUE = "await_queue"
    RUN_EXPERIMENT = "run_experiment"


EXPLORER_STATE_GRAPH: StateGraph[ExplorerStep] = StateGraph(
    "task-default/explorer",
    (
        StepSpec(
            state=ExplorerStep.STUDY,
            purpose=(
                "Lightweight lock-free study carrying the slot's active `#N` workspace: map "
                "bottlenecks and ceilings, survey primary docs/repos/papers, optionally run "
                "pre-commit profiling or disproof checks, and update target_profile.md or landmarks."
            ),
            template="explorer/study.j2",
            exit_tools=frozenset({"complete_study", "submit_experiment", "submit_for_check"}),
            allowed_next=frozenset(
                {
                    ExplorerStep.STUDY,
                    ExplorerStep.SELECT_DIRECTION,
                    ExplorerStep.WORK,
                    ExplorerStep.AWAIT_EXPERIMENT,
                    ExplorerStep.BLIND_CHECK,
                }
            ),
        ),
        StepSpec(
            state=ExplorerStep.REFLECT,
            purpose=(
                "Lock-free focused reflection (on-demand via Explorer or routed by Checker): "
                "reconcile expectation vs reality, update assumptions, notify peers or "
                "knowledge-1 if useful, then route to SELECT_DIRECTION, WORK, or STUDY."
            ),
            template="explorer/reflect.j2",
            exit_tools=frozenset({"complete_reflection"}),
            allowed_next=frozenset(
                {
                    ExplorerStep.SELECT_DIRECTION,
                    ExplorerStep.WORK,
                    ExplorerStep.STUDY,
                }
            ),
        ),
        StepSpec(
            state=ExplorerStep.SELECT_DIRECTION,
            purpose=(
                "Inspect frontier and peer directions, coordinate directly if overlapping, "
                "optionally record parent metadata (`set_parents`) or run pre-commit profiling "
                "(`submit_experiment` / `submit_for_check`), and commit `#N` into `WORK` via "
                "`submit_exploration_item`."
            ),
            template="explorer/select_direction.j2",
            exit_tools=frozenset(
                {
                    "enter_study",
                    "enter_reflect",
                    "submit_exploration_item",
                    "submit_experiment",
                    "submit_for_check",
                }
            ),
            allowed_next=frozenset(
                {
                    ExplorerStep.STUDY,
                    ExplorerStep.REFLECT,
                    ExplorerStep.WORK,
                    ExplorerStep.AWAIT_EXPERIMENT,
                    ExplorerStep.BLIND_CHECK,
                }
            ),
        ),
        StepSpec(
            state=ExplorerStep.WORK,
            purpose=(
                "Implement, run local diagnostics, optionally update parent metadata "
                "(`set_parents`), inspect raw experiment results, then enter STUDY or REFLECT, "
                "queue an experiment (AWAIT_EXPERIMENT), or submit to BLIND_CHECK."
            ),
            template="explorer/work.j2",
            exit_tools=frozenset(
                {
                    "enter_study",
                    "enter_reflect",
                    "submit_experiment",
                    "submit_for_check",
                }
            ),
            allowed_next=frozenset(
                {
                    ExplorerStep.STUDY,
                    ExplorerStep.REFLECT,
                    ExplorerStep.AWAIT_EXPERIMENT,
                    ExplorerStep.BLIND_CHECK,
                }
            ),
        ),
        StepSpec(
            state=ExplorerStep.AWAIT_EXPERIMENT,
            purpose="Zero-token wait until Experimenter submits objective results or returns a crash.",
            template=None,
            exit_tools=frozenset(),
            allowed_next=frozenset(
                {
                    ExplorerStep.WORK,
                    ExplorerStep.SELECT_DIRECTION,
                    ExplorerStep.STUDY,
                }
            ),
        ),
        StepSpec(
            state=ExplorerStep.BLIND_CHECK,
            purpose=(
                "Unique settlement/exit gate: independent blind Checker verifies firsthand code "
                "and artifacts and decides next step (SELECT_DIRECTION, REFLECT, WORK, or STUDY)."
            ),
            template=None,
            exit_tools=frozenset(),
            allowed_next=frozenset(
                {
                    ExplorerStep.SELECT_DIRECTION,
                    ExplorerStep.REFLECT,
                    ExplorerStep.WORK,
                    ExplorerStep.STUDY,
                }
            ),
        ),
    ),
    reset_origins=frozenset({ExplorerStep.STUDY, ExplorerStep.SELECT_DIRECTION}),
)


EXPERIMENTER_STATE_GRAPH: StateGraph[ExperimenterStep] = StateGraph(
    "task-default/experimenter",
    (
        StepSpec(
            state=ExperimenterStep.STUDY_ENVIRONMENT,
            purpose="Prepare runtime/eval/workers/<seat>/, check machines and dependencies, and unblock #0.",
            template="experimenter/study_framework.j2",
            exit_tools=frozenset({"complete_environment_study"}),
            allowed_next=frozenset({ExperimenterStep.AWAIT_QUEUE}),
        ),
        StepSpec(
            state=ExperimenterStep.AWAIT_QUEUE,
            purpose="Zero-token sleep until queued experiments, peer messages, or a self-scheduled check-in timer arrives.",
            template=None,
            exit_tools=frozenset(),
            allowed_next=frozenset(
                {
                    ExperimenterStep.STUDY_ENVIRONMENT,
                    ExperimenterStep.RUN_EXPERIMENT,
                }
            ),
        ),
        StepSpec(
            state=ExperimenterStep.RUN_EXPERIMENT,
            purpose="Run single, batched, tiered, or ad-hoc evaluations, check background jobs, and submit objective results.",
            template="experimenter/run_experiment.j2",
            exit_tools=frozenset(
                {
                    "submit_result",
                    "schedule_checkin",
                    "return_experiment",
                }
            ),
            allowed_next=frozenset(
                {
                    ExperimenterStep.AWAIT_QUEUE,
                    ExperimenterStep.RUN_EXPERIMENT,
                }
            ),
        ),
    ),
    reset_origins=frozenset({ExperimenterStep.AWAIT_QUEUE, ExperimenterStep.STUDY_ENVIRONMENT}),
)


@dataclass(frozen=True, slots=True)
class PendingCheckSubmission:
    """In-memory submission payload passed from `WORK` into `BLIND_CHECK`."""

    exploration_id: str
    summary: str = ""
    reusable_contributions: tuple[str, ...] | None = None
    submission_token: str = ""


@dataclass(slots=True)
class ExplorerSlot:
    """Single natural in-memory state owner for one concurrent `Explorer` worker slot."""

    slot_index: int
    saved_agent_name: str | None = None
    agent: ExplorerAgent | None = None
    state: ExplorerStep = ExplorerStep.STUDY
    active_item_id: str | None = None
    experiment_return_step: ExplorerStep | None = None
    suggested_direction: str | None = None
    feedback: str | None = None
    kick_reset_target: ExplorerStep | None = None
    kick_preserve_node: bool = False
    preferred_settings: Any = None
    preferred_profile: tuple[str, tuple[str, ...], tuple[str, ...]] | None = None
    pending_check: PendingCheckSubmission | None = None

    def is_waiting_externally_at(self, step: ExplorerStep | None = None) -> bool:
        """Return `True` when bound to an in-flight candidate at an external wait `step`."""
        active_step = self.state if step is None else step
        return self.active_item_id is not None and active_step.is_external_wait

    @property
    def is_waiting_externally(self) -> bool:
        """Return `True` when bound to an in-flight candidate in `AWAIT_EXPERIMENT` or `BLIND_CHECK`."""
        return self.is_waiting_externally_at()


def compute_desired_active_explorers(
    *,
    authorized_max_slots: int,
    baseline_ready: bool,
    suggested_orthogonal_tracks: int,
    requested_directions_count: int,
    in_flight_bound_slots: int,
    greenfield_baseline_pending: bool = False,
    base_role_quota: int | None = None,
    passive_waiting_slots: int = 0,
    elastic_slots: bool = False,
) -> int:
    """Compute the live desired active `Explorer` slot count (`1..authorized_max_slots`).

    Scaling rules:
      1. Never exceed `authorized_max_slots` (or `base_role_quota` when `elastic_slots=False`).
      2. Greenfield `#0`: keep 1 active Explorer (`Explorer-1`) until `#0` builds, runs, and
         settles; once `#0` stands up, fan out all configured slots.
      3. Steady state: honor `base_role_quota`, expanding onto passive waiting headroom strictly
         when `elastic_slots=True`.
    """
    cap = max(1, int(authorized_max_slots))
    quota_floor = max(0, int(base_role_quota)) if base_role_quota is not None else 0
    if not elastic_slots and base_role_quota is not None:
        cap = min(cap, max(1, quota_floor))
    if cap == 1 or greenfield_baseline_pending:
        return 1
    base_cap = min(cap, max(1, quota_floor)) if quota_floor > 0 else cap
    default_parallel = min(base_cap, max(2, quota_floor))
    if not baseline_ready:
        return min(cap, max(default_parallel, int(in_flight_bound_slots)))
    passive_waiting = (
        max(0, min(int(in_flight_bound_slots), int(passive_waiting_slots))) if elastic_slots else 0
    )
    ai_tracks = (
        max(default_parallel, int(suggested_orthogonal_tracks))
        if suggested_orthogonal_tracks > 0
        else default_parallel
    )
    active_coding_target = min(base_cap, max(ai_tracks, int(requested_directions_count)))
    return min(
        cap,
        max(
            1,
            active_coding_target + passive_waiting,
            int(in_flight_bound_slots),
        ),
    )


def collect_peer_slot_activities(
    slots: Sequence[ExplorerSlot],
    items: Sequence[ExplorationItem],
    *,
    viewer_slot_index: int,
) -> list[str]:
    """List sibling Explorer seats and their current SQLite directions for direct coordination."""
    by_id = {it.exploration_id: it for it in items if it.exploration_id}
    activities: list[str] = []
    for peer in slots:
        if peer.slot_index == viewer_slot_index:
            continue
        label = (
            peer.agent.agent_name
            if peer.agent is not None
            else (peer.saved_agent_name or f"explorer-{peer.slot_index + 1}")
        )
        focus_snippet = (
            " ".join(peer.feedback.split())[:140]
            if (peer.feedback and peer.state in (ExplorerStep.STUDY, ExplorerStep.REFLECT))
            else ""
        )
        if (active_it := by_id.get(peer.active_item_id or "")) is not None:
            if active_it.status not in ACTIVE_EXPLORATION_STATUSES:
                continue
            fam = f", family `{active_it.mechanism_family}`" if active_it.mechanism_family else ""
            parents = (
                ", ".join(f"#{pid}" for pid in dict.fromkeys(active_it.parent_exploration_ids))
                or ("unset" if not active_it.direction_committed else "root")
            )
            focus_part = f", focus: {focus_snippet}" if focus_snippet else ""
            status_part = (
                "selecting"
                if (active_it.status == "selecting" and not active_it.direction_committed)
                else ""
            )
            title_part = (
                f"{active_it.name}{fam}, {status_part}"
                if status_part
                else f"{active_it.name}{fam}"
            )
            activities.append(
                f"`explorers/{label}` on `#{peer.active_item_id}` ({title_part}, "
                f"parents: {parents}, step `{peer.state}`{focus_part})"
            )
        elif peer.state == ExplorerStep.STUDY and (peer.agent or peer.saved_agent_name):
            hint = f": {focus_snippet}" if focus_snippet else ""
            activities.append(f"`explorers/{label}` in `study`{hint}")
        elif peer.state == ExplorerStep.REFLECT and (peer.agent or peer.saved_agent_name):
            hint = f": {focus_snippet}" if focus_snippet else ""
            activities.append(f"`explorers/{label}` in `reflect`{hint}")
        elif (
            peer.state == ExplorerStep.SELECT_DIRECTION
            and (peer.agent or peer.suggested_direction)
        ):
            hint = f": {peer.suggested_direction[:120]}" if peer.suggested_direction else ""
            activities.append(f"`explorers/{label}` selecting direction{hint}")
    return activities
