# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Centralized declarative multi-branch small-step state graphs and dynamic elastic slot scaling.

All legal cognitive steps, single-purpose Jinja2 templates, mandatory MCP exit tools, and outgoing
transitions for `Explorer` and `Experimenter` live in `EXPLORER_STATE_GRAPH` and
`EXPERIMENTER_STATE_GRAPH` below so the entire workflow control topology is readable in one screen.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from forersi.workflow_runtimes.state_graph import StateGraph, StepSpec
from forersi.workflow_runtimes.turn1_briefing import DeadEndAutopsy

from .checkpoint import EvaluationMode, NextAction, TargetProfileStudyMode

if TYPE_CHECKING:
    from .tools import ExplorerAgent

__all__ = [
    "EXPERIMENTER_STATE_GRAPH",
    "EXPLORER_STATE_GRAPH",
    "ActiveExperimentLease",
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


class ExperimenterStep(StrEnum):
    """Explicit small-step cognitive states for each `Experimenter` worker."""

    STUDY_ENVIRONMENT = "study_environment"
    AWAIT_QUEUE = "await_queue"
    RUN_EXPERIMENT = "run_experiment"
    CHECK_EXPERIMENTS = "check_experiments"


EXPLORER_STATE_GRAPH: StateGraph[ExplorerStep] = StateGraph(
    "task-default/explorer",
    (
        StepSpec(
            state=ExplorerStep.STUDY_PRIMARY,
            purpose="Study primary codebase and external open-source SOTA/papers; single-writer update of shared/target_profile.md.",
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
            purpose="Establish unedited #0 baseline checkout and fast evaluation specification.",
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
            purpose="Autonomously route into primary study or register one causally attributable hypothesis, paradigm pivot, stepping stone, or synthesis node #k.",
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
            purpose="Implement the candidate hypothesis cleanly on the chosen workspace base and verify via a <5-15s local capability probe before queueing.",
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
            purpose="Zero-token host wait until Experimenter publishes ExperimentReport.",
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
            purpose="Reconcile pre-run predictions against raw artifacts and choose upgrade, promotion, or retirement.",
            template="explorer/conclude_exploration.j2",
            exit_tools=frozenset({"submit_next_action"}),
            allowed_next=frozenset(
                {
                    ExplorerStep.IMPLEMENT_AND_PROBE,
                    ExplorerStep.BLIND_CHECK,
                    ExplorerStep.SELECT_DIRECTION,
                    ExplorerStep.STUDY_PRIMARY,
                }
            ),
        ),
        StepSpec(
            state=ExplorerStep.BLIND_CHECK,
            purpose="Fresh cross-family blind Checker verification of code, parity, stop condition, and optional KnowledgeNote.",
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
            purpose="Survey execution hosts/units, verify locks and caches, and write shared/experiment_runbook.md.",
            template="experimenter/study_framework.j2",
            exit_tools=frozenset({"complete_environment_study"}),
            allowed_next=frozenset({ExperimenterStep.AWAIT_QUEUE}),
        ),
        StepSpec(
            state=ExperimenterStep.AWAIT_QUEUE,
            purpose="Zero-token host wait until a queued candidate and free hardware unit are available.",
            template=None,
            exit_tools=frozenset(),
            allowed_next=frozenset(
                {
                    ExperimenterStep.STUDY_ENVIRONMENT,
                    ExperimenterStep.RUN_EXPERIMENT,
                    ExperimenterStep.CHECK_EXPERIMENTS,
                }
            ),
        ),
        StepSpec(
            state=ExperimenterStep.RUN_EXPERIMENT,
            purpose="Claim queued experiment(s) onto free hardware units, run isolated benchmarks, and publish ExperimentReport.",
            template="experimenter/run_experiment.j2",
            exit_tools=frozenset(
                {
                    "submit_experiment_report",
                    "track_experiment",
                    "return_queued_experiment",
                    "release_interrupted_lease",
                }
            ),
            allowed_next=frozenset(
                {
                    ExperimenterStep.AWAIT_QUEUE,
                    ExperimenterStep.CHECK_EXPERIMENTS,
                }
            ),
        ),
        StepSpec(
            state=ExperimenterStep.CHECK_EXPERIMENTS,
            purpose="Monitor detached background experiment PIDs, recover interrupted leases, and publish settled ExperimentReport.",
            template="experimenter/check_experiments.j2",
            exit_tools=frozenset(
                {
                    "submit_experiment_report",
                    "track_experiment",
                    "return_queued_experiment",
                    "release_interrupted_lease",
                }
            ),
            allowed_next=frozenset(
                {
                    ExperimenterStep.AWAIT_QUEUE,
                    ExperimenterStep.RUN_EXPERIMENT,
                    ExperimenterStep.CHECK_EXPERIMENTS,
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
    knowledge_note: Any = None
    working_mode_reflection: str = ""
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
    suggested_direction: str | None = None
    live_focus: str | None = None
    feedback: str | None = None
    prose_fix_used: bool = False
    no_viable_direction_parked: bool = False
    kick_reset_target: ExplorerStep | None = None
    kick_preserve_node: bool = False
    preserve_existing_drafts_once: bool = False
    pending_failover_briefing_member: str | None = None
    pending_conclusion: PendingConclusionSubmission | None = None
    latest_working_mode_reflection: str = ""
    dead_ends: list[DeadEndAutopsy] = field(default_factory=list)


@dataclass(slots=True)
class ActiveExperimentLease:
    """Single active, detached, or interrupted hardware-unit lease owned by one `Experimenter`."""

    item_id: str
    owner: str
    units: tuple[str, ...]
    evaluation_mode: EvaluationMode = "full"
    pid: int | None = None
    note: str = ""
    cleanup_command: str = ""
    interrupted: bool = False
    last_cleanup_status: str = ""
    check_after_seconds: float = 15.0
    due_at_monotonic: float = 0.0
    experiment_commands: tuple[str, ...] = ()
    estimated_seconds: int | None = None


def compute_desired_active_explorers(
    *,
    authorized_max_slots: int,
    foundation_ready: bool,
    primary_study_in_progress: bool,
    suggested_orthogonal_tracks: int,
    requested_directions_count: int,
    total_experiment_units: int,
    queued_experiments_count: int,
    in_flight_bound_slots: int,
    parallel_cold_start_baseline: bool = False,
    mid_run_study_slots: int = 0,
) -> int:
    """Compute the live desired active `Explorer` slot count (`1..authorized_max_slots`).

    Scaling rules (`Effectiveness x Efficiency / Cost`):
      1. Respect user ceiling: never exceed `authorized_max_slots` (`>= 1`).
      2. Foundation bring-up: on fresh multi-slot runs (`parallel_cold_start_baseline=True`),
         allow 2 slots so `STUDY_PRIMARY(cold_start)` and unedited `PREPARE_BASELINE(#0)` overlap;
         keep `--reference` ceiling refresh and fallback `#0` calibration single-slot until
         `foundation_ready` holds. Mid-run single-writer restudy (`mid_run_study_slots`) never
         freezes healthy peer exploration slots.
      3. Hardware queue saturation throttle: when `queued_for_experiment` already fills all
         `total_experiment_units`, avoid waking new uncommitted slots to pile up unmeasured code.
      4. Dynamic scale-out (`1 -> 2..K`) with 1-slot lookahead pipeline headroom: when foundation
         is solid and `queued_experiments_count < total_experiment_units`, allow 1 lookahead
         coding slot beyond free execution units so single-GPU multi-slot runs double-buffer
         direction selection and implementation without a startup bubble.
    """
    cap = max(1, int(authorized_max_slots))
    if cap == 1:
        return 1
    if not foundation_ready or primary_study_in_progress:
        floor_slots = 2 if parallel_cold_start_baseline else 1
        return min(cap, max(floor_slots, in_flight_bound_slots))

    study_extra = max(0, int(mid_run_study_slots))
    unit_cap = max(1, int(total_experiment_units))
    if queued_experiments_count >= unit_cap:
        return min(cap, max(1, in_flight_bound_slots + study_extra))

    default_parallel = min(cap, max(2, unit_cap))
    ai_tracks = (
        max(default_parallel, suggested_orthogonal_tracks)
        if suggested_orthogonal_tracks > 0
        else default_parallel
    )
    demand = max(
        1,
        ai_tracks + study_extra,
        requested_directions_count + in_flight_bound_slots + study_extra,
    )
    hardware_headroom = max(
        1,
        unit_cap + 1 - queued_experiments_count + in_flight_bound_slots + study_extra,
    )
    return max(1, min(cap, demand, hardware_headroom))
