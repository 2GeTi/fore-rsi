# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-owner member state snapshot assembly and `runtime/agent_states.json` publishing."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from collections.abc import Collection, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger

from forersi.agent_runtimes.account_profiles import (
    ISOLATED_PROFILE_HARNESSES,
    SIGNED_OUT_PROFILE_ID,
    describe_session_auth,
    describe_session_oauth_pool,
    is_member_mid_conversation,
    list_account_profiles,
    normalize_member_base_seat,
    resolve_member_session_oauth_profile_id,
    select_member_session_api_key,
    summarize_session_oauth_pool_health,
)
from forersi.agent_runtimes.lifecycle.cache_lifecycle import evaluate_window_lifecycle
from forersi.agent_runtimes.pane_state import (
    PAUSED_PANE_STATES,
    PRESERVED_PAUSE_MEMBER_STATES,
    TERMINAL_PANE_STATES,
)
from forersi.agent_runtimes.quota_monitor import is_profile_quota_healthy
from forersi.agent_runtimes.usage.store import parse_member_seat_and_generation
from forersi.config import AgentConfig
from forersi.sessions.location import owns_native_harness_storage
from forersi.utils.paths import read_json_object, write_private_text
from forersi.workflow_runtimes.exploration_pool.task_state import normalize_budget_harness_key

if TYPE_CHECKING:
    from forersi.agent_runtimes.base_runtime import AgentRuntime
    from forersi.agent_runtimes.usage.store import MemberUsage
    from forersi.workflow_runtimes.base_agent import BaseAgent
    from forersi.workflow_runtimes.base_workflow import BaseWorkflow

__all__ = [
    "PRESERVED_PAUSE_MEMBER_STATES",
    "AgentStatesSnapshot",
    "SavedMemberSpec",
    "build_live_member_state_entry",
    "build_member_state_entry",
    "build_saved_member_state_entry",
    "capture_workflow_agent_states_snapshot",
    "list_workflow_team_members",
    "materialize_saved_member_specs",
    "read_preserved_pause_member_states",
    "resolve_effective_member_state",
    "write_workflow_agent_states_snapshot",
]


@dataclass(frozen=True, slots=True)
class SavedMemberSpec:
    """Pure in-memory descriptor for one uninstantiated checkpointed or retired member."""

    workgroup: str
    agent_name: str
    role_name: str
    state: str
    step: str | None = None
    item_ids: tuple[str, ...] = ()
    require_saved_history: bool = False


@dataclass(frozen=True, slots=True)
class _CapturedLiveMember:
    """Pure in-memory live member entry plus minimal handles needed for off-loop path/account fill."""

    entry: dict[str, object]
    runtime: AgentRuntime
    turn_active: bool
    launched_profile_id: str | None
    inactive_all: bool


@dataclass(frozen=True, slots=True)
class AgentStatesSnapshot:
    """Immutable event-loop capture materialized and written off-loop to `runtime/agent_states.json`."""

    effective_paused: bool
    effective_completed: bool
    inactive_all: bool
    standby: bool
    live_members: tuple[_CapturedLiveMember, ...]
    uninstantiated_specs: tuple[SavedMemberSpec, ...]
    retired_records: tuple[tuple[str, tuple[tuple[str, tuple[Path, ...]], ...]], ...]
    active_paused_pairs: frozenset[tuple[str, str]]
    member_tool_call_counts: dict[str, int]
    cached_member_usages: dict[tuple[str, str, str], MemberUsage]
    role_activity_kinds: dict[str, str]
    auth_required_harnesses: tuple[str, ...]
    quota_notices: tuple[dict[str, object], ...]
    team_graph_metadata: dict[str, object]


def read_preserved_pause_member_states(
    runtime_directory: Path,
    *,
    active_paused_members: Collection[tuple[str, str]] = (),
) -> dict[tuple[str, str], str]:
    """Read member states (`quota_exhausted`, `auth_required`, `failed`, `retired`) preserved across pause/standby."""
    states_file = runtime_directory / "agent_states.json"
    if not states_file.is_file():
        return {}
    active_set = set(active_paused_members)
    preserved: dict[tuple[str, str], str] = {}
    with suppress(OSError, UnicodeError, json.JSONDecodeError):
        raw_states = json.loads(states_file.read_text(encoding="utf-8"))
        for entry in (raw_states.get("members") if isinstance(raw_states, dict) else None) or ():
            if not isinstance(entry, dict):
                continue
            wg, ag, st = (
                str(entry.get("workgroup") or "").strip(),
                str(entry.get("agent") or "").strip(),
                str(entry.get("state") or "").strip(),
            )
            if not wg or not ag or st not in PRESERVED_PAUSE_MEMBER_STATES:
                continue
            if st == "retired" and (wg, ag) in active_set:
                continue
            preserved[wg, ag] = st
    return preserved


def resolve_effective_member_state(workflow: BaseWorkflow, agent: BaseAgent) -> str:
    """Return `agent`'s published state, reflecting live resting wait/sleep and auth requirements."""
    raw = agent.state.value
    if workflow.shutting_down or raw in TERMINAL_PANE_STATES or raw == "quota_exhausted":
        return raw
    is_entry_or_coord = agent.agent_runtime.is_entry_pane or agent.role_name == "Coordinator"
    if workflow.auth_required_harnesses and is_entry_or_coord:
        return "auth_required"
    if raw in PAUSED_PANE_STATES:
        return raw
    if is_entry_or_coord:
        return "ready" if raw in ("sleeping", "waiting") else raw
    if agent.active_step_name is not None:
        return "running" if raw == "ready" else raw
    if raw in ("sleeping", "waiting") or (raw == "ready" and agent.has_inflight_external_wait()):
        return agent.idle_state.value
    return raw


def build_member_state_entry(
    *,
    workgroup: str,
    agent_name: str,
    role_name: str,
    activity_kind: str,
    harness_name: str,
    state: str,
    step: str | None = None,
    turn_started_at_seconds: float | None = None,
    item_ids: Sequence[str] = (),
    model: str | None = None,
    effort: str | None = None,
    specialty: str | None = None,
    skills: Sequence[str] = (),
    knowledge: Sequence[str] = (),
    active_subagents: int = 0,
    max_subagents: int = AgentConfig.DEFAULT_MAX_SUBAGENTS,
    native_session_id: str | None = None,
    transcript_path: str | None = None,
    tool_calls: int = 0,
    account_profile: str | None = None,
    account_label: str | None = None,
    compaction_events: int = 0,
    rotation_recommended: bool = False,
    paused_all: bool = False,
    completed_all: bool = False,
) -> dict[str, object]:
    """Construct one canonical `agent_states.json` member entry dictionary."""
    inactive_all = paused_all or completed_all
    if completed_all:
        effective_state = "failed" if state == "failed" else "retired"
    elif paused_all and state not in PRESERVED_PAUSE_MEMBER_STATES:
        effective_state = "paused"
    else:
        effective_state = state
    clean_specialty = (
        specialty.strip() if isinstance(specialty, str) and specialty.strip() else None
    )
    clean_skills = list(dict.fromkeys(str(s).strip() for s in skills if str(s).strip()))
    clean_kbs = list(dict.fromkeys(str(kb).strip() for kb in knowledge if str(kb).strip()))
    return {
        "workgroup": workgroup,
        "agent": agent_name,
        "role": role_name,
        "activity_kind": activity_kind,
        "harness": harness_name,
        "state": effective_state,
        "step": None if completed_all else step,
        "turn_started_at_seconds": (
            turn_started_at_seconds if (not inactive_all and effective_state == "running") else None
        ),
        "item_ids": [] if completed_all else [nid for nid in item_ids if nid],
        "model": model,
        "effort": effort,
        "specialty": clean_specialty,
        "skills": clean_skills,
        "knowledge": clean_kbs,
        "active_subagents": 0 if inactive_all else active_subagents,
        "max_subagents": max_subagents,
        "native_session_id": native_session_id,
        "transcript_path": transcript_path,
        "tool_calls": max(0, int(tool_calls)),
        "account_profile": account_profile,
        "account_label": account_label,
        "compaction_events": compaction_events,
        "rotation_recommended": False if inactive_all else rotation_recommended,
    }


def _capture_live_member(
    workflow: BaseWorkflow,
    agent: BaseAgent,
    *,
    paused_all: bool,
    completed_all: bool,
    tool_counts: Mapping[str, int],
) -> _CapturedLiveMember:
    """Capture a live `BaseAgent`'s pure in-memory entry without disk or ledger mutations."""
    inactive_all = paused_all or completed_all
    runtime = agent.agent_runtime
    model, effort = runtime.model_selection()
    workgroup = agent.workgroup.workgroup_name
    tracker = agent.active_turn_work
    turn_started = (
        round(float(tracker.activity_slice_start), 3)
        if (not inactive_all and tracker is not None and tracker.attempt_active)
        else None
    )
    entry = build_member_state_entry(
        workgroup=workgroup,
        agent_name=agent.agent_name,
        role_name=agent.role_name,
        activity_kind=agent.activity_kind,
        harness_name=runtime.harness_name,
        state=resolve_effective_member_state(workflow, agent),
        step=agent.active_step_name,
        turn_started_at_seconds=turn_started,
        item_ids=tuple(agent.active_usage_node_ids()),
        model=model,
        effort=effort,
        specialty=agent.specialty or None,
        skills=[s.slug for s in agent.mounted_skills()],
        knowledge=list(agent.mounted_knowledge_specs()),
        active_subagents=agent.active_subagent_count(),
        max_subagents=agent.effective_max_subagents(),
        native_session_id=runtime.native_session_id(),
        tool_calls=max(
            0,
            tool_counts.get(f"{workgroup}/{agent.agent_name}", runtime.desired_pane_tool_calls),
        ),
        compaction_events=agent.observed_compaction_events,
        rotation_recommended=_is_live_member_rotation_recommended(
            workflow,
            agent,
            inactive_all=inactive_all,
        ),
        paused_all=paused_all,
        completed_all=completed_all,
    )
    return _CapturedLiveMember(
        entry=entry,
        runtime=runtime,
        turn_active=runtime.turn_active,
        launched_profile_id=(
            runtime.launched_profile_stamp[0]
            if runtime.launched_profile_stamp is not None
            else None
        ),
        inactive_all=inactive_all,
    )


def build_live_member_state_entry(
    workflow: BaseWorkflow,
    agent: BaseAgent,
    *,
    paused_all: bool = False,
    completed_all: bool = False,
) -> dict[str, object]:
    """Build one canonical `agent_states.json` member entry from a live `BaseAgent`."""
    return _materialize_captured_live_member(
        workflow,
        _capture_live_member(
            workflow,
            agent,
            paused_all=paused_all,
            completed_all=completed_all,
            tool_counts=workflow.member_tool_call_counts,
        ),
    )


def materialize_saved_member_specs(
    workflow: BaseWorkflow,
    specs: Sequence[SavedMemberSpec],
    *,
    paused_all: bool = False,
    skip_keys: Collection[tuple[str, str]] = (),
    cached_member_usages: Mapping[tuple[str, str, str], MemberUsage] | None = None,
    member_tool_call_counts: Mapping[str, int] | None = None,
) -> list[dict[str, object]]:
    """Materialize pure `SavedMemberSpec` items into disk-backed `agent_states.json` entries."""
    from forersi.agent_runtimes import find_saved_member_harnesses
    from forersi.agent_runtimes.usage.saved_transcript import list_saved_member_transcript_files

    seen = set(skip_keys)
    entries: list[dict[str, object]] = []
    for spec in specs:
        key = (spec.workgroup, spec.agent_name)
        if key in seen:
            continue
        if spec.require_saved_history and not (
            find_saved_member_harnesses(workflow.session_directory, spec.workgroup, spec.agent_name)
            or list_saved_member_transcript_files(
                workflow.session_directory, spec.workgroup, spec.agent_name
            )
        ):
            continue
        seen.add(key)
        entries.append(
            build_saved_member_state_entry(
                workflow,
                workgroup=spec.workgroup,
                agent_name=spec.agent_name,
                role_name=spec.role_name,
                state=spec.state,
                step=spec.step,
                item_ids=spec.item_ids,
                paused_all=paused_all,
                cached_member_usages=cached_member_usages,
                member_tool_call_counts=member_tool_call_counts,
            )
        )
    return entries


def build_saved_member_state_entry(
    workflow: BaseWorkflow,
    *,
    workgroup: str,
    agent_name: str,
    role_name: str,
    state: str,
    step: str | None = None,
    item_ids: Sequence[str] = (),
    paused_all: bool = False,
    completed_all: bool = False,
    cached_member_usages: Mapping[tuple[str, str, str], MemberUsage] | None = None,
    member_tool_call_counts: Mapping[str, int] | None = None,
) -> dict[str, object]:
    """Build one canonical `agent_states.json` member entry for an uninstantiated saved member.

    Resolves `(harness, model, effort)` atomically so retired historical generations keep the
    exact backend and model from their own recorded transcript/usage while unspawned successor
    seats reflect their target allocation without cross-harness chimera badges.
    """
    from forersi.agent_runtimes import (
        canonical_harness_name,
        find_saved_member_harnesses,
        get_agent_runtime_class,
    )
    from forersi.agent_runtimes.usage.saved_transcript import (
        list_saved_member_transcript_files,
        normalize_model_and_effort,
    )

    usages_map = (
        cached_member_usages
        if cached_member_usages is not None
        else workflow.usage_ledger.cached_member_usages
    )
    tool_counts_map = (
        member_tool_call_counts
        if member_tool_call_counts is not None
        else workflow.member_tool_call_counts
    )
    own_harnesses = find_saved_member_harnesses(
        workflow.session_directory,
        workgroup,
        agent_name,
        include_seat_lineage=False,
    )
    if not own_harnesses:
        usage_harnesses = [
            canonical_harness_name(h_key)
            for (wg_k, ag_k, h_key), u_entry in tuple(usages_map.items())
            if wg_k == workgroup and ag_k == agent_name and u_entry.usage.turns > 0
        ]
        own_harnesses = tuple(dict.fromkeys(usage_harnesses))
    if own_harnesses:
        raw_harness = own_harnesses[0]
        harness_name = get_agent_runtime_class(raw_harness).harness_name
        role_cfg = workflow.resolve_saved_member_agent_config(
            role_name,
            agent_name,
            preferred_harness=raw_harness,
        )
        recorded_usage = usages_map.get((workgroup, agent_name, harness_name))
        if recorded_usage is not None and recorded_usage.models:
            resolved_model, resolved_effort = normalize_model_and_effort(
                recorded_usage.models[-1],
                role_cfg.effort if role_cfg is not None else None,
            )
            model_val: str | None = resolved_model or None
            effort_val: str | None = resolved_effort or (
                role_cfg.effort if role_cfg is not None else None
            )
        elif role_cfg is not None and canonical_harness_name(
            role_cfg.harness
        ) == canonical_harness_name(raw_harness):
            model_val = role_cfg.model
            effort_val = role_cfg.effort
        else:
            model_val = None
            effort_val = None
    else:
        lineage_harnesses = (
            find_saved_member_harnesses(
                workflow.session_directory,
                workgroup,
                agent_name,
                include_seat_lineage=True,
            )
            if state == "retired"
            else ()
        )
        preferred_h = lineage_harnesses[0] if lineage_harnesses else None
        role_cfg = workflow.resolve_saved_member_agent_config(
            role_name,
            agent_name,
            preferred_harness=preferred_h,
        )
        if role_cfg is None and preferred_h is None:
            from forersi.workflow_runtimes.runtime.quota_lifecycle import (
                resolve_saved_standby_role_configs,
            )

            role_cfg = resolve_saved_standby_role_configs(workflow).get(role_name)
        raw_harness = (
            preferred_h
            if preferred_h is not None
            else (
                (role_cfg.harness if role_cfg is not None else None)
                or workflow.default_agent_config.harness
            )
        )
        harness_name = get_agent_runtime_class(raw_harness).harness_name
        if role_cfg is not None and canonical_harness_name(
            role_cfg.harness
        ) == canonical_harness_name(raw_harness):
            model_val = role_cfg.model
            effort_val = role_cfg.effort
        else:
            model_val = None
            effort_val = None

    generic_role_cfg = role_cfg or workflow.resolve_saved_member_agent_config(role_name, agent_name)
    role_cls = workflow.agent_roles.get(role_name)
    activity_kind = (
        role_cls.activity_kind
        if role_cls is not None
        else workflow.declared_role_activity_kinds().get(role_name, "execution")
    )
    mounts_skills = (
        role_cls.mounts_session_skills if role_cls is not None else (role_name != "Checker")
    )
    saved_skills: list[str] = []
    if mounts_skills and workflow.session_skills:
        requested = (
            set(generic_role_cfg.skills)
            if (generic_role_cfg is not None and generic_role_cfg.skills)
            else set()
        )
        if not any(tok.strip().lower() == "none" for tok in requested):
            saved_skills = [
                skill.slug
                for skill in workflow.session_skills
                if not requested or skill.slug in requested or skill.name in requested
            ]
    mounts_kbs = (
        role_cls.mounts_session_knowledge if role_cls is not None else (role_name != "Checker")
    )
    saved_kbs: list[str] = []
    if mounts_kbs and workflow.session_knowledge:
        if generic_role_cfg is not None and generic_role_cfg.knowledge:
            if not any(tok.strip().lower() == "none" for tok in generic_role_cfg.knowledge):
                saved_kbs = list(generic_role_cfg.knowledge)
        else:
            saved_kbs = [kb.slug for kb in workflow.session_knowledge]
    transcript_files = list_saved_member_transcript_files(
        workflow.session_directory, workgroup, agent_name
    )
    tool_calls = max(
        0,
        tool_counts_map.get(f"{workgroup}/{agent_name}", 0),
    )
    max_subagents = (
        generic_role_cfg.max_subagents
        if (generic_role_cfg is not None and generic_role_cfg.max_subagents is not None)
        else AgentConfig.DEFAULT_MAX_SUBAGENTS
    )
    preserved_acct = (
        _read_preserved_member_account(workflow.runtime_directory, workgroup, agent_name)
        if state in ("retired", "failed")
        else None
    )
    if preserved_acct is not None:
        acct_profile, acct_label = preserved_acct
    else:
        acct_profile, acct_label = _describe_member_bound_account(
            harness_name,
            workflow.session_directory,
            workgroup,
            agent_name,
            default_model=model_val,
        )
    return build_member_state_entry(
        workgroup=workgroup,
        agent_name=agent_name,
        role_name=role_name,
        activity_kind=activity_kind,
        harness_name=harness_name,
        state=state,
        step=step,
        item_ids=item_ids,
        model=model_val,
        effort=effort_val,
        specialty=generic_role_cfg.specialty if generic_role_cfg is not None else None,
        skills=saved_skills,
        knowledge=saved_kbs,
        max_subagents=max_subagents,
        transcript_path=str(transcript_files[-1]) if transcript_files else None,
        tool_calls=tool_calls,
        account_profile=acct_profile,
        account_label=acct_label,
        paused_all=paused_all,
        completed_all=completed_all,
    )


def list_workflow_team_members(
    workflow: BaseWorkflow,
    *,
    caller: BaseAgent | None = None,
    role: str | None = None,
    workgroup: str | None = None,
    node_id: str | None = None,
    include_retired: bool = False,
) -> list[dict[str, object]]:
    """Project live and uninstantiated saved members into `list_team_members` entries."""
    role_filter = role.strip().lower() if role and role.strip() else None
    workgroup_filter = workgroup.strip() if workgroup and workgroup.strip() else None
    node_filter = node_id.strip() if node_id and node_id.strip() else None
    include_self = caller is not None
    listed_members: list[dict[str, object]] = []
    seen_pairs: set[tuple[str, str]] = set()
    team_workflows = workflow.iter_team_workflows()
    root_wf = team_workflows[0]

    for owner_wf in team_workflows:
        is_subworkflow = owner_wf is not root_wf
        for group in tuple(owner_wf.workgroups.values()):
            if workgroup_filter is not None and group.workgroup_name != workgroup_filter:
                continue
            if is_subworkflow and group.workgroup_name in (
                owner_wf.config.GLOBAL_WORKGROUP_NAME,
                "checkers",
            ):
                continue
            for agent in tuple(group.agents.values()):
                if is_subworkflow and agent.role_name in ("Coordinator", "Checker"):
                    continue
                live_entry = build_live_member_state_entry(owner_wf, agent)
                if live_entry.get("state") == "auth_required":
                    live_entry["state"] = agent.state.value
                projected = _project_team_member_listing(
                    live_entry,
                    role_filter=role_filter,
                    workgroup_filter=workgroup_filter,
                    node_filter=node_filter,
                    include_retired=include_retired,
                    include_self=include_self,
                    is_self=(agent is caller),
                )
                if (
                    projected is not None
                    and (group.workgroup_name, agent.agent_name) not in seen_pairs
                ):
                    seen_pairs.add((group.workgroup_name, agent.agent_name))
                    listed_members.append(projected)

        is_completed_standby = (
            owner_wf.standby
            and owner_wf.prior_state is not None
            and owner_wf.prior_state.value == "completed"
        )
        preserved_standby = (
            read_preserved_pause_member_states(owner_wf.runtime_directory)
            if owner_wf.standby
            else {}
        )
        for saved_entry in materialize_saved_member_specs(
            owner_wf,
            owner_wf.uninstantiated_member_state_specs(),
            paused_all=owner_wf.standby and not is_completed_standby,
        ):
            wg_val = str(saved_entry.get("workgroup") or "")
            ag_val = str(saved_entry.get("agent") or "")
            role_val = str(saved_entry.get("role") or "")
            if not wg_val or not ag_val or (wg_val, ag_val) in seen_pairs:
                continue
            prior_state = preserved_standby.get((wg_val, ag_val))
            if is_completed_standby:
                saved_entry = {
                    **saved_entry,
                    "state": "failed" if prior_state == "failed" else "retired",
                }
            elif prior_state in ("quota_exhausted", "auth_required", "failed"):
                saved_entry = {**saved_entry, "state": prior_state}
            if is_subworkflow and (
                wg_val in (owner_wf.config.GLOBAL_WORKGROUP_NAME, "checkers")
                or role_val in ("Coordinator", "Checker")
            ):
                continue
            projected = _project_team_member_listing(
                saved_entry,
                role_filter=role_filter,
                workgroup_filter=workgroup_filter,
                node_filter=node_filter,
                include_retired=include_retired,
                include_self=include_self,
                is_self=False,
            )
            if projected is not None:
                seen_pairs.add((wg_val, ag_val))
                listed_members.append(projected)

    return listed_members


def _is_live_member_rotation_recommended(
    workflow: BaseWorkflow,
    agent: BaseAgent,
    *,
    inactive_all: bool,
) -> bool:
    """Compute pure in-memory `rotation_recommended` on the event loop without disk or ledger mutations."""
    if inactive_all:
        return False
    runtime = agent.agent_runtime
    if not runtime.operator_chat_owned and (
        agent.role_name == "Checker"
        or runtime.is_entry_pane
        or runtime.closed
        or workflow.shutting_down
        or agent.state.value in ("retired", "failed")
    ):
        return False
    return evaluate_window_lifecycle(
        latest_prompt_tokens=agent.last_observed_prompt_tokens,
        compaction_events=agent.observed_compaction_events,
        auto_compact_tokens=runtime.effective_auto_compact_tokens(),
    ).should_recycle


def capture_workflow_agent_states_snapshot(
    workflow: BaseWorkflow,
    *,
    paused_all: bool = False,
    completed_all: bool = False,
) -> AgentStatesSnapshot | None:
    """Capture pure in-memory member and metadata state on the event loop for off-loop publishing."""
    shutdown_inactive = paused_all or completed_all
    is_completed_standby = (
        workflow.standby
        and workflow.prior_state is not None
        and workflow.prior_state.value == "completed"
    )
    effective_completed = completed_all or is_completed_standby
    effective_paused = (paused_all or workflow.standby) and not effective_completed
    inactive_all = effective_paused or effective_completed
    if workflow.storage_abandoned or (workflow.shutting_down and not inactive_all):
        return None
    from forersi.workflow_runtimes.base_agent import AgentState

    active_paused_pairs = (
        frozenset(workflow.paused_checkpoint_members())
        if ((inactive_all or workflow.standby) and not effective_completed)
        else frozenset()
    )
    tool_counts_copy = dict(workflow.member_tool_call_counts)
    usages_copy = dict(workflow.usage_ledger.cached_member_usages)
    live_captures: list[_CapturedLiveMember] = []
    pane_badge_updates: list[tuple[BaseAgent, str]] = []
    retired_groups: list[tuple[str, tuple[tuple[str, tuple[Path, ...]], ...]]] = []

    for group in tuple(workflow.workgroups.values()):
        retired_groups.append(
            (
                group.workgroup_name,
                tuple((k, tuple(v)) for k, v in tuple(group.retired_records.items())),
            )
        )
        for agent in tuple(group.agents.values()):
            runtime = agent.agent_runtime
            is_entry_or_coord = runtime.is_entry_pane or agent.role_name == "Coordinator"
            if not inactive_all and not workflow.shutting_down:
                is_resting_worker = (
                    not is_entry_or_coord
                    and agent.active_step_name is None
                    and not agent.foreground_turn_lock.locked()
                    and not runtime.turn_active
                )
                if is_resting_worker and (
                    agent.state in (AgentState.SLEEPING, AgentState.WAITING)
                    or (agent.state == AgentState.READY and agent.has_inflight_external_wait())
                ):
                    desired_idle = agent.idle_state
                    if agent.state != desired_idle:
                        agent.state = desired_idle
                        effective_now = resolve_effective_member_state(workflow, agent)
                        if (
                            not runtime.closed
                            and runtime.pane_id is not None
                            and runtime.current_pane_state != effective_now
                        ):
                            pane_badge_updates.append((agent, effective_now))
            is_woken_standby_entry = (
                not shutdown_inactive
                and not workflow.shutting_down
                and is_entry_or_coord
                and (
                    not runtime.dormant
                    or agent.state in (AgentState.READY, AgentState.RUNNING, AgentState.QUEUED)
                )
            )
            live_captures.append(
                _capture_live_member(
                    workflow,
                    agent,
                    paused_all=False if is_woken_standby_entry else effective_paused,
                    completed_all=False if is_woken_standby_entry else effective_completed,
                    tool_counts=tool_counts_copy,
                )
            )

    if pane_badge_updates and not workflow.shutting_down:
        _schedule_pane_badge_updates(workflow, pane_badge_updates)

    quota_notices: tuple[dict[str, object], ...] = ()
    team_meta: dict[str, object] = {}
    if not inactive_all:
        quota_notices = tuple(
            dict(entry) for entry in workflow.agent_scheduler.quota_notices_snapshot()
        )
        with suppress(OSError, sqlite3.Error, ValueError, RuntimeError):
            team_meta = dict(workflow.team_graph_metadata())

    return AgentStatesSnapshot(
        effective_paused=effective_paused,
        effective_completed=effective_completed,
        inactive_all=inactive_all,
        standby=workflow.standby,
        live_members=tuple(live_captures),
        uninstantiated_specs=tuple(workflow.uninstantiated_member_state_specs()),
        retired_records=tuple(retired_groups),
        active_paused_pairs=active_paused_pairs,
        member_tool_call_counts=tool_counts_copy,
        cached_member_usages=usages_copy,
        role_activity_kinds=dict(workflow.declared_role_activity_kinds()),
        auth_required_harnesses=(
            tuple(sorted(workflow.auth_required_harnesses)) if not shutdown_inactive else ()
        ),
        quota_notices=quota_notices,
        team_graph_metadata=team_meta,
    )


def _materialize_captured_live_member(
    workflow: BaseWorkflow,
    cap: _CapturedLiveMember,
) -> dict[str, object]:
    """Fill disk-backed transcript and bound-account fields onto a captured live member off-loop."""
    entry = dict(cap.entry)
    state_val = str(entry.get("state") or "")
    raw_items = entry.get("item_ids")
    item_ids = tuple(str(nid) for nid in raw_items) if isinstance(raw_items, list) else ()
    files = cap.runtime.conversation_files()
    mid_conv = is_member_mid_conversation(
        member_state=state_val,
        active_item_ids=item_ids,
        has_saved_conversation=cap.runtime.has_saved_conversation(),
        turn_active=cap.turn_active,
        inactive_all=cap.inactive_all,
    )
    actively_executing = not cap.inactive_all and (
        cap.turn_active or state_val in ("running", "queued")
    )
    raw_model = entry.get("model")
    acct_profile, acct_label = _describe_member_bound_account(
        str(entry.get("harness") or ""),
        workflow.session_directory,
        str(entry.get("workgroup") or ""),
        str(entry.get("agent") or ""),
        default_model=raw_model if isinstance(raw_model, str) else None,
        launched_profile_id=cap.launched_profile_id if mid_conv else None,
        actively_executing=actively_executing,
    )
    entry["transcript_path"] = str(files[-1]) if files else None
    entry["account_profile"] = acct_profile
    entry["account_label"] = acct_label
    return entry


def _normalize_inactive_member_entry(
    entry: dict[str, object],
    *,
    effective_completed: bool,
    mark_paused: bool,
    inactive_all: bool,
    tool_counts: Mapping[str, int],
) -> tuple[str, str]:
    """Normalize a preserved on-disk `agent_states.json` member entry for paused/completed state."""
    if effective_completed:
        if entry.get("state") != "failed":
            entry["state"] = "retired"
        entry["step"] = None
        entry["item_ids"] = []
    elif mark_paused and entry.get("state") not in PRESERVED_PAUSE_MEMBER_STATES:
        entry["state"] = "paused"
    if inactive_all:
        entry["turn_started_at_seconds"] = None
        entry["active_subagents"] = 0
        entry["rotation_recommended"] = False
    entry_wg = str(entry.get("workgroup") or "")
    entry_ag = str(entry.get("agent") or "")
    cached_tc = tool_counts.get(f"{entry_wg}/{entry_ag}")
    raw_tc = entry.get("tool_calls")
    if cached_tc is not None:
        entry["tool_calls"] = max(0, int(cached_tc))
    elif not isinstance(raw_tc, int) or isinstance(raw_tc, bool):
        entry["tool_calls"] = 0
    return entry_wg, entry_ag


def write_workflow_agent_states_snapshot(
    workflow: BaseWorkflow,
    snapshot: AgentStatesSnapshot,
) -> None:
    """Materialize OAuth/account details and atomically persist `runtime/agent_states.json` off-loop."""
    if workflow.storage_abandoned or (workflow.shutting_down and not snapshot.inactive_all):
        return

    states_file = workflow.runtime_directory / "agent_states.json"
    effective_paused = snapshot.effective_paused
    effective_completed = snapshot.effective_completed
    inactive_all = snapshot.inactive_all

    preserved_on_disk = (
        read_preserved_pause_member_states(
            workflow.runtime_directory,
            active_paused_members=snapshot.active_paused_pairs,
        )
        if (inactive_all or snapshot.standby)
        else {}
    )
    if effective_completed:
        preserved_on_disk = {k: v for k, v in preserved_on_disk.items() if v == "failed"}

    members: list[dict[str, object]] = [
        _materialize_captured_live_member(workflow, cap) for cap in snapshot.live_members
    ]
    live_keys = {(str(m["workgroup"]), str(m["agent"])) for m in members}

    from forersi.agent_runtimes import find_saved_member_harnesses

    uninstantiated_paused = (effective_paused or snapshot.standby) and not effective_completed
    for extra_entry in materialize_saved_member_specs(
        workflow,
        snapshot.uninstantiated_specs,
        paused_all=uninstantiated_paused,
        skip_keys=live_keys,
        cached_member_usages=snapshot.cached_member_usages,
        member_tool_call_counts=snapshot.member_tool_call_counts,
    ):
        extra_key = (
            str(extra_entry.get("workgroup") or ""),
            str(extra_entry.get("agent") or ""),
        )
        if extra_key[0] and extra_key[1] and extra_key not in live_keys:
            prior_preserved = preserved_on_disk.get(extra_key)
            if effective_completed:
                extra_entry = {
                    **extra_entry,
                    "state": "failed" if prior_preserved == "failed" else "retired",
                }
            elif prior_preserved in PRESERVED_PAUSE_MEMBER_STATES and not (
                prior_preserved == "retired" and extra_entry.get("state") != "retired"
            ):
                extra_entry = {**extra_entry, "state": prior_preserved}
            live_keys.add(extra_key)
            members.append(extra_entry)

    role_by_prefix = {role_name.lower(): role_name for role_name in workflow.agent_roles}
    for comp_name in getattr(workflow, "companion_role_names", ()):
        role_by_prefix.setdefault(str(comp_name).lower(), str(comp_name))
    for group_name, retired_items in snapshot.retired_records:
        for full_key, paths in retired_items:
            wg_part, sep, ag_part = full_key.partition("/")
            wg_name = wg_part.strip() if sep and wg_part.strip() else group_name
            ag_name = ag_part.strip() if sep else full_key.strip()
            if not wg_name or not ag_name or (wg_name, ag_name) in live_keys:
                continue
            if not paths and not find_saved_member_harnesses(
                workflow.session_directory,
                wg_name,
                ag_name,
            ):
                continue
            stem = parse_member_seat_and_generation(ag_name)[0].lower()
            role_name = role_by_prefix.get(stem)
            if role_name is None:
                singular_wg = wg_name.removesuffix("s").lower()
                role_name = role_by_prefix.get(singular_wg, stem.capitalize() or "Explorer")
            live_keys.add((wg_name, ag_name))
            prior_retired_state = preserved_on_disk.get((wg_name, ag_name))
            members.append(
                build_saved_member_state_entry(
                    workflow,
                    workgroup=wg_name,
                    agent_name=ag_name,
                    role_name=role_name,
                    state="failed" if prior_retired_state == "failed" else "retired",
                    paused_all=effective_paused,
                    completed_all=effective_completed,
                    cached_member_usages=snapshot.cached_member_usages,
                    member_tool_call_counts=snapshot.member_tool_call_counts,
                )
            )

    if (snapshot.standby or effective_completed) and states_file.is_file():
        with suppress(OSError, UnicodeError, json.JSONDecodeError):
            existing = json.loads(states_file.read_text(encoding="utf-8"))
            raw_members = existing.get("members") if isinstance(existing, dict) else None
            if isinstance(raw_members, list):
                for entry in raw_members:
                    if (
                        isinstance(entry, dict)
                        and (entry.get("workgroup"), entry.get("agent")) not in live_keys
                    ):
                        entry_key = _normalize_inactive_member_entry(
                            entry,
                            effective_completed=effective_completed,
                            mark_paused=effective_paused or snapshot.standby,
                            inactive_all=inactive_all,
                            tool_counts=snapshot.member_tool_call_counts,
                        )
                        live_keys.add(entry_key)
                        members.append(entry)

    if inactive_all and not members:
        if not states_file.is_file():
            return
        existing = read_json_object(states_file)
        if not isinstance(existing, dict):
            return
        raw_members = existing.get("members")
        if isinstance(raw_members, list) and raw_members:
            for entry in raw_members:
                if isinstance(entry, dict):
                    _normalize_inactive_member_entry(
                        entry,
                        effective_completed=effective_completed,
                        mark_paused=True,
                        inactive_all=True,
                        tool_counts=snapshot.member_tool_call_counts,
                    )
            paused_obj: dict[str, object] = {
                "members": raw_members,
                "role_activity_kinds": snapshot.role_activity_kinds,
            }
            preserved_pools = (
                _collect_session_oauth_pools_summary(
                    workflow.session_directory,
                    raw_members,
                )
                if owns_native_harness_storage(workflow.session_directory)
                else {}
            )
            if preserved_pools:
                paused_obj["oauth_pools"] = preserved_pools
            elif isinstance(existing.get("oauth_pools"), dict) and existing["oauth_pools"]:
                paused_obj["oauth_pools"] = existing["oauth_pools"]
            paused_payload = json.dumps(paused_obj, ensure_ascii=False) + "\n"
            try:
                write_private_text(states_file, paused_payload)
                st = states_file.stat()
                workflow.last_published_states_entry = (
                    (st.st_mtime_ns, st.st_size),
                    paused_payload,
                )
            except OSError as error:
                logger.warning(
                    "Failed to persist paused agent_states snapshot {}: {}",
                    states_file,
                    error,
                )
        return

    payload_obj: dict[str, object] = {
        "members": members,
        "role_activity_kinds": snapshot.role_activity_kinds,
    }
    if snapshot.auth_required_harnesses:
        payload_obj["auth_required_harnesses"] = list(snapshot.auth_required_harnesses)
    oauth_pools_summary = (
        _collect_session_oauth_pools_summary(
            workflow.session_directory,
            members,
        )
        if owns_native_harness_storage(workflow.session_directory)
        else {}
    )
    if not oauth_pools_summary and states_file.is_file():
        with suppress(OSError, UnicodeError, json.JSONDecodeError):
            prior_disk = json.loads(states_file.read_text(encoding="utf-8"))
            if isinstance(prior_disk, dict) and isinstance(prior_disk.get("oauth_pools"), dict):
                oauth_pools_summary = prior_disk["oauth_pools"]
    if oauth_pools_summary:
        payload_obj["oauth_pools"] = oauth_pools_summary
    if not inactive_all:
        if snapshot.quota_notices:
            payload_obj["quota_notices"] = list(snapshot.quota_notices)
        for key, val in snapshot.team_graph_metadata.items():
            if key != "members" and val is not None:
                payload_obj[key] = val

    payload = json.dumps(payload_obj, ensure_ascii=False) + "\n"
    try:
        current_stat = states_file.stat()
        current_signature: tuple[int, int] | None = (
            current_stat.st_mtime_ns,
            current_stat.st_size,
        )
    except OSError:
        current_signature = None
    if (
        not inactive_all
        and workflow.last_published_states_entry is not None
        and current_signature is not None
        and workflow.last_published_states_entry == (current_signature, payload)
    ):
        return
    try:
        write_private_text(states_file, payload)
        new_st = states_file.stat()
        workflow.last_published_states_entry = ((new_st.st_mtime_ns, new_st.st_size), payload)
    except OSError as error:
        logger.warning("Failed to persist agent_states snapshot {}: {}", states_file, error)


def _project_team_member_listing(
    entry: Mapping[str, object],
    *,
    role_filter: str | None,
    workgroup_filter: str | None,
    node_filter: str | None,
    include_retired: bool,
    include_self: bool,
    is_self: bool,
) -> dict[str, object] | None:
    """Filter and project one canonical member-state entry into `list_team_members` schema."""
    wg_val = str(entry.get("workgroup") or "")
    ag_val = str(entry.get("agent") or "")
    role_val = str(entry.get("role") or "")
    state_val = str(entry.get("state") or "")
    if not wg_val or not ag_val:
        return None
    if not include_retired and state_val == "retired":
        return None
    if workgroup_filter is not None and wg_val != workgroup_filter:
        return None
    if role_filter is not None and role_val.lower() != role_filter:
        return None
    raw_nodes = entry.get("item_ids")
    active_nodes = [str(nid) for nid in raw_nodes if nid] if isinstance(raw_nodes, list) else []
    if node_filter is not None and node_filter not in active_nodes:
        return None
    raw_skills = entry.get("skills")
    mounted_skills = (
        [str(s) for s in raw_skills if str(s).strip()] if isinstance(raw_skills, list) else []
    )
    raw_kbs = entry.get("knowledge")
    mounted_kbs = (
        [str(kb) for kb in raw_kbs if str(kb).strip()] if isinstance(raw_kbs, list) else []
    )
    projected: dict[str, object] = {
        "member": f"{wg_val}/{ag_val}",
        "workgroup": wg_val,
        "agent": ag_val,
        "role": role_val,
        "harness": entry.get("harness"),
        "model": entry.get("model"),
        "specialty": entry.get("specialty"),
        "skills": mounted_skills,
        "knowledge": mounted_kbs,
        "state": state_val,
        "active_step": entry.get("step"),
        "active_node_ids": active_nodes,
        "active_subagents": entry.get("active_subagents", 0),
        "max_subagents": entry.get("max_subagents"),
        "native_session_id": entry.get("native_session_id"),
        "transcript_path": entry.get("transcript_path"),
        "tool_calls": (
            max(0, int(raw_tc))
            if isinstance(raw_tc := entry.get("tool_calls"), int) and not isinstance(raw_tc, bool)
            else 0
        ),
        "account_profile": entry.get("account_profile"),
        "account_label": entry.get("account_label"),
    }
    if include_self:
        projected["is_self"] = is_self
    return projected


def _schedule_pane_badge_updates(
    workflow: BaseWorkflow,
    updates: Sequence[tuple[BaseAgent, str]],
) -> None:
    """Push changed resting sidebar badges on the running loop without blocking synchronous callers."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return

    async def _apply() -> None:
        for agent, desired_state in updates:
            if workflow.shutting_down or agent.agent_runtime.closed:
                continue
            if agent.agent_runtime.pane_id is None:
                continue
            if agent.active_step_name is not None or agent.agent_runtime.turn_active:
                continue
            await agent.agent_runtime.publish_agent_state_to_pane(
                desired_state,
                wait_target=workflow.effective_sidebar_wait_target(agent, desired_state),
            )

    task = loop.create_task(_apply())
    workflow.auth_badge_sync_tasks.add(task)
    task.add_done_callback(workflow.auth_badge_sync_tasks.discard)


def _read_preserved_member_account(
    runtime_directory: Path,
    workgroup_name: str,
    agent_name: str,
) -> tuple[str, str | None] | None:
    """Read `(account_profile, account_label)` recorded on disk before a member retired."""
    states_file = runtime_directory / "agent_states.json"
    if not states_file.is_file():
        return None
    with suppress(OSError, UnicodeError, json.JSONDecodeError):
        loaded = json.loads(states_file.read_text(encoding="utf-8"))
        raw_members = loaded.get("members") if isinstance(loaded, dict) else None
        if isinstance(raw_members, list):
            for entry in raw_members:
                if (
                    isinstance(entry, dict)
                    and entry.get("workgroup") == workgroup_name
                    and entry.get("agent") == agent_name
                    and isinstance(entry.get("account_profile"), str)
                    and entry["account_profile"].strip()
                ):
                    lbl = (
                        entry["account_label"].strip()
                        if isinstance(entry.get("account_label"), str)
                        and entry["account_label"].strip()
                        else None
                    )
                    return (entry["account_profile"].strip(), lbl)
    return None


def _describe_member_bound_account(
    harness_key: str,
    workflow_directory: Path | None,
    workgroup_name: str,
    agent_name: str,
    *,
    default_model: str | None = None,
    launched_profile_id: str | None = None,
    actively_executing: bool = False,
) -> tuple[str | None, str | None]:
    """Return non-secret `(account_profile_id, display_label)` for `agent_states.json` and TUI."""
    if workflow_directory is not None and not owns_native_harness_storage(workflow_directory):
        return (None, None)
    normalized = normalize_budget_harness_key(harness_key)
    auth_snap = describe_session_auth(normalized, workflow_directory, default_model=default_model)
    if auth_snap.mode == "api_key" and auth_snap.healthy_keys:
        entry = select_member_session_api_key(
            normalized,
            workflow_directory,
            workgroup_name,
            agent_name,
            default_model=default_model,
        )
        if entry is not None:
            return (f"api_key:{entry.fingerprint[:8]}", f"API {entry.masked_tail}")
        return ("api_key:exhausted", "API key")
    if normalized not in ISOLATED_PROFILE_HARNESSES:
        return ("default", None)

    all_profiles = list_account_profiles(normalized)
    profiles_by_id = {p.profile_id: p for p in all_profiles}
    resolved_id: str | None = None
    if launched_profile_id and launched_profile_id != SIGNED_OUT_PROFILE_ID:
        if actively_executing:
            resolved_id = launched_profile_id
        else:
            pool = describe_session_oauth_pool(normalized, workflow_directory)
            enabled_ids = {p.profile_id for p in pool.enabled_profiles}
            launched_prof = profiles_by_id.get(launched_profile_id)
            if (
                launched_prof is not None
                and launched_profile_id in enabled_ids
                and is_profile_quota_healthy(
                    normalized,
                    launched_prof,
                    model=default_model,
                )
            ):
                resolved_id = launched_profile_id

    if not resolved_id:
        resolved_id = resolve_member_session_oauth_profile_id(
            normalized,
            workflow_directory,
            workgroup_name,
            agent_name,
            default_model=default_model,
        )
    if not resolved_id or resolved_id == SIGNED_OUT_PROFILE_ID:
        return (None, None)
    matched = profiles_by_id.get(resolved_id)
    label = matched.label if (matched is not None and matched.label) else resolved_id
    return (resolved_id, label)


def _collect_session_oauth_pools_summary(
    session_directory: Path,
    members: Sequence[Mapping[str, object]],
) -> dict[str, dict[str, object]]:
    """Summarize non-secret enabled OAuth profiles and active seat bindings for `agent_states.json`."""
    summary: dict[str, dict[str, object]] = {}
    active_harnesses = {
        normalize_budget_harness_key(raw)
        for m in members
        if (raw := str(m.get("harness") or "").strip())
    }
    for harness in sorted(ISOLATED_PROFILE_HARNESSES):
        if harness not in active_harnesses:
            continue
        if describe_session_auth(harness, session_directory).mode == "api_key":
            continue
        pool = describe_session_oauth_pool(harness, session_directory)
        if not pool.enabled_profiles:
            continue
        health = summarize_session_oauth_pool_health(
            harness,
            session_directory,
            live_members=members,
        )
        enabled_by_fp = {
            p.fingerprint: p.profile_id for p in pool.enabled_profiles if p.fingerprint
        }
        seat_bindings: dict[str, str] = {}
        for seat_key, lease in pool.seat_leases.items():
            resolved_lease_pid = (
                enabled_by_fp.get(lease.fingerprint, lease.profile_id)
                if lease.fingerprint
                else lease.profile_id
            )
            if resolved_lease_pid:
                seat_bindings[seat_key] = resolved_lease_pid
        for include_terminal in (False, True):
            for m in members:
                raw_member_harness = str(m.get("harness") or "").strip()
                if (
                    not raw_member_harness
                    or normalize_budget_harness_key(raw_member_harness) != harness
                ):
                    continue
                is_term = str(m.get("state") or "") in TERMINAL_PANE_STATES
                if is_term != include_terminal:
                    continue
                pid_raw = m.get("account_profile")
                if (
                    not isinstance(pid_raw, str)
                    or not pid_raw.strip()
                    or pid_raw.startswith("api_key:")
                ):
                    continue
                pid_clean = pid_raw.strip()
                wg = str(m.get("workgroup") or "").strip()
                ag = str(m.get("agent") or "").strip()
                if not ag:
                    continue
                key = f"{wg}/{ag}".lower() if wg else ag.lower()
                _, _, _, base_full = normalize_member_base_seat(wg, ag)
                if not include_terminal:
                    seat_bindings[key] = pid_clean
                    seat_bindings[base_full] = pid_clean
                else:
                    seat_bindings.setdefault(key, pid_clean)
                    seat_bindings.setdefault(base_full, pid_clean)
        summary[harness] = {
            "restrict_profiles": pool.restrict_profiles,
            "enabled_count": health.enabled_count,
            "total_saved_count": health.total_saved_count,
            "healthy_count": health.healthy_count,
            "cooling_count": health.cooling_count,
            "earliest_reset_eta": health.earliest_reset_eta,
            "family_pools": [
                {
                    "family": fp.family,
                    "enabled_count": fp.enabled_count,
                    "healthy_count": fp.healthy_count,
                    "cooling_count": fp.cooling_count,
                    "earliest_reset_eta": fp.earliest_reset_eta,
                }
                for fp in health.family_pools
            ],
            "enabled_profiles": [
                {"profile_id": p.profile_id, "label": p.label} for p in pool.enabled_profiles
            ],
            "assignments": dict(pool.assignments),
            "seat_bindings": seat_bindings,
        }
    return summary
