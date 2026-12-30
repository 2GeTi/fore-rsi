# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Declarative small-step state graphs and dynamic slot scaling for `TaskDefaultWorkflow`.

All legal cognitive steps, Jinja2 templates, mandatory MCP exit tools, and outgoing transitions
for `Explorer` and `Experimenter` live in `EXPLORER_STATE_GRAPH` and `EXPERIMENTER_STATE_GRAPH`.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from forersi.workflow_runtimes.state_graph import StateGraph, StepSpec

from .checkpoint import NextAction, TargetProfileStudyMode

if TYPE_CHECKING:
    from .tools import ExplorerAgent

__all__ = [
    "EXPERIMENTER_STATE_GRAPH",
    "EXPLORER_STATE_GRAPH",
    "ExperimenterStep",
    "ExplorerSlot",
    "ExplorerStep",
    "PendingConclusionSubmission",
    "compute_desired_active_explorers",
]


class ExplorerStep(StrEnum):
    """Explicit small-step cognitive states for each autonomous `ExplorerSlot`."""

    STUDY_PRIMARY = "study_primary"
    ADOPT_REFERENCE = "adopt_reference"
    PREPARE_BASELINE = "prepare_baseline"
    SELECT_DIRECTION = "select_direction"
    IMPLEMENT_AND_PROBE = "implement_and_probe"
    AWAIT_EXPERIMENT = "await_experiment"
    CONCLUDE_EXPLORATION = "conclude_exploration"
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
            state=ExplorerStep.STUDY_PRIMARY,
            purpose="Study primary codebase and external open-source SOTA/papers; single-writer update of target_profile.md.",
            template="explorer/study_framework.j2",
            exit_tools=frozenset({"complete_primary_study"}),
            allowed_next=frozenset(
                {
                    ExplorerStep.STUDY_PRIMARY,
                    ExplorerStep.ADOPT_REFERENCE,
                    ExplorerStep.PREPARE_BASELINE,
                    ExplorerStep.SELECT_DIRECTION,
                }
            ),
        ),
        StepSpec(
            state=ExplorerStep.ADOPT_REFERENCE,
            purpose="Evaluate attached --reference sessions and adopt compatible verified frontier nodes or decline cleanly.",
            template="explorer/prepare_baseline.j2",
            exit_tools=frozenset({"submit_reference_adoption", "submit_exploration_item"}),
            allowed_next=frozenset(
                {
                    ExplorerStep.STUDY_PRIMARY,
                    ExplorerStep.PREPARE_BASELINE,
                    ExplorerStep.AWAIT_EXPERIMENT,
                    ExplorerStep.CONCLUDE_EXPLORATION,
                    ExplorerStep.SELECT_DIRECTION,
                }
            ),
        ),
        StepSpec(
            state=ExplorerStep.PREPARE_BASELINE,
            purpose="Establish #0 baseline checkout (unedited brownfield repo or minimal runnable greenfield #0).",
            template="explorer/prepare_baseline.j2",
            exit_tools=frozenset({"submit_exploration_item", "submit_reference_adoption"}),
            allowed_next=frozenset(
                {
                    ExplorerStep.STUDY_PRIMARY,
                    ExplorerStep.PREPARE_BASELINE,
                    ExplorerStep.AWAIT_EXPERIMENT,
                    ExplorerStep.CONCLUDE_EXPLORATION,
                    ExplorerStep.SELECT_DIRECTION,
                }
            ),
        ),
        StepSpec(
            state=ExplorerStep.SELECT_DIRECTION,
            purpose="Scope one cohesive falsifiable hypothesis, stepping stone, or synthesis node #k.",
            template="explorer/select_direction.j2",
            exit_tools=frozenset(
                {
                    "submit_exploration_item",
                    "request_primary_study",
                    "report_no_viable_direction",
                }
            ),
            allowed_next=frozenset(
                {
                    ExplorerStep.STUDY_PRIMARY,
                    ExplorerStep.IMPLEMENT_AND_PROBE,
                    ExplorerStep.SELECT_DIRECTION,
                }
            ),
        ),
        StepSpec(
            state=ExplorerStep.IMPLEMENT_AND_PROBE,
            purpose="Implement the node cleanly and verify gain and regression boundaries via a quick local probe before queueing.",
            template="explorer/exploration.j2",
            exit_tools=frozenset({"submit_exploration_update"}),
            allowed_next=frozenset(
                {
                    ExplorerStep.STUDY_PRIMARY,
                    ExplorerStep.AWAIT_EXPERIMENT,
                    ExplorerStep.CONCLUDE_EXPLORATION,
                    ExplorerStep.SELECT_DIRECTION,
                }
            ),
        ),
        StepSpec(
            state=ExplorerStep.AWAIT_EXPERIMENT,
            purpose="Zero-token host wait until Experimenter submits objective results.",
            template=None,
            exit_tools=frozenset(),
            allowed_next=frozenset(
                {
                    ExplorerStep.CONCLUDE_EXPLORATION,
                    ExplorerStep.IMPLEMENT_AND_PROBE,
                    ExplorerStep.SELECT_DIRECTION,
                }
            ),
        ),
        StepSpec(
            state=ExplorerStep.CONCLUDE_EXPLORATION,
            purpose="Reconcile raw artifacts against pre-run targets and advance, promote, or retire.",
            template="explorer/conclude_exploration.j2",
            exit_tools=frozenset({"submit_next_action"}),
            allowed_next=frozenset(
                {
                    ExplorerStep.IMPLEMENT_AND_PROBE,
                    ExplorerStep.AWAIT_EXPERIMENT,
                    ExplorerStep.BLIND_CHECK,
                    ExplorerStep.SELECT_DIRECTION,
                    ExplorerStep.STUDY_PRIMARY,
                }
            ),
        ),
        StepSpec(
            state=ExplorerStep.BLIND_CHECK,
            purpose="Fresh cross-family blind Checker verification of code, parity, and stop condition.",
            template=None,
            exit_tools=frozenset(),
            allowed_next=frozenset(
                {
                    ExplorerStep.STUDY_PRIMARY,
                    ExplorerStep.SELECT_DIRECTION,
                    ExplorerStep.CONCLUDE_EXPLORATION,
                }
            ),
        ),
    ),
    reset_origins=frozenset({ExplorerStep.STUDY_PRIMARY, ExplorerStep.SELECT_DIRECTION}),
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
class PendingConclusionSubmission:
    """Typed conclusion payload captured during `CONCLUDE_EXPLORATION` for `BLIND_CHECK`."""

    exploration_id: str
    action: NextAction
    analysis_summary: str
    adopted_conditions: tuple[str, ...]
    publish: bool
    reusable_contributions: tuple[str, ...] | None = None


@dataclass(slots=True)
class ExplorerSlot:
    """Single natural state owner for one concurrent `Explorer` worker slot."""

    slot_index: int
    saved_agent_name: str | None = None
    agent: ExplorerAgent | None = None
    state: ExplorerStep = ExplorerStep.SELECT_DIRECTION
    study_mode: TargetProfileStudyMode | None = None
    active_item_id: str | None = None
    continuation_parent_id: str | None = None
    scratch_workspace_path: str | None = None
    scratch_parent_id: str | None = None
    suggested_direction: str | None = None
    feedback: str | None = None
    prose_fix_used: bool = False
    no_viable_direction_parked: bool = False
    prenode_settled_at_elapsed: float = 0.0
    kick_reset_target: ExplorerStep | None = None
    kick_preserve_node: bool = False
    preferred_settings: Any = None
    preferred_profile: tuple[str, tuple[str, ...], tuple[str, ...]] | None = None
    pending_conclusion: PendingConclusionSubmission | None = None

    def mark_prenode_settled(self, elapsed_seconds: float) -> None:
        """Advance the deterministic watermark marking completion of a pre-node cycle."""
        self.prenode_settled_at_elapsed = max(
            float(self.prenode_settled_at_elapsed),
            round(float(elapsed_seconds), 3),
        )

    def is_waiting_externally_at(self, step: ExplorerStep | None = None) -> bool:
        """Return `True` when bound to an in-flight candidate at an external wait `step`."""
        active_step = self.state if step is None else step
        return self.active_item_id is not None and active_step.is_external_wait

    @property
    def is_waiting_externally(self) -> bool:
        """Return `True` when bound to an in-flight candidate in `AWAIT_EXPERIMENT` or `BLIND_CHECK`."""
        return self.is_waiting_externally_at()

    @staticmethod
    def is_checkpoint_waiting_externally(step_state: str, item_id: str | None) -> bool:
        """Return `True` when a serialized `(step_state, item_id)` checkpoint row is waiting externally."""
        if item_id is None:
            return False
        try:
            return ExplorerStep(step_state).is_external_wait
        except ValueError:
            return False


def compute_desired_active_explorers(
    *,
    authorized_max_slots: int,
    foundation_ready: bool,
    primary_study_in_progress: bool,
    suggested_orthogonal_tracks: int,
    requested_directions_count: int,
    in_flight_bound_slots: int,
    parallel_cold_start_baseline: bool = False,
    greenfield_baseline_pending: bool = False,
    mid_run_study_slots: int = 0,
    base_role_quota: int | None = None,
    passive_waiting_slots: int = 0,
    elastic_slots: bool = False,
) -> int:
    """Compute the live desired active `Explorer` slot count (`1..authorized_max_slots`).

    Scaling rules:
      1. Never exceed `authorized_max_slots` (or `base_role_quota` when `elastic_slots=False`).
      2. Greenfield `#0`: keep 1 active Explorer (`Explorer-1`) until `#0` builds, runs, and
         settles; once `#0` stands up, fan out all configured slots.
      3. Brownfield cold start: overlap `STUDY_PRIMARY` and `#0` bring-up when `slots >= 2`.
      4. Steady state: honor `base_role_quota`, expanding onto passive waiting headroom strictly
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
    if not foundation_ready or primary_study_in_progress:
        floor_slots = default_parallel if parallel_cold_start_baseline else 1
        study_headroom = 1 if (parallel_cold_start_baseline and primary_study_in_progress) else 0
        return min(cap, max(floor_slots, int(in_flight_bound_slots) + study_headroom))

    study_extra = max(0, int(mid_run_study_slots))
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
            active_coding_target + passive_waiting + study_extra,
            int(in_flight_bound_slots) + study_extra,
        ),
    )
