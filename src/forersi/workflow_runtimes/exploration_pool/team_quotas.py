# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-owner team quota rebalancing, standby harness failover, and cadence override policies.

Owns `TeamQuotaController` (standby failover target discovery/caching, Watchdog same-revision
quota overrides, and lock-serialized `Task.update_team_roles_atomic` rebalancing) together with
the stateless checkpoint cadence-override sync helpers shared across Task, RSI, and Maintain
workflows.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import Collection, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

from forersi.agent_runtimes import canonical_harness_name, get_agent_runtime_class
from forersi.agent_runtimes.authentication import (
    STANDBY_HARNESS_MODELS,
    default_effort_for_harness_model,
    default_harness_allocation_model,
    has_fast_local_harness_credentials,
)
from forersi.agent_runtimes.usage.pricing import resolve_model_pricing
from forersi.config import CanonicalHarness
from forersi.workflow_runtimes.exploration_pool.task import TaskConstraints, TaskRevision
from forersi.workflow_runtimes.exploration_pool.task_state import (
    is_cadence_override_superseded,
    read_task_cadence_revisions,
)
from forersi.workflow_runtimes.runtime.agent_scheduler import AgentAllocation

if TYPE_CHECKING:
    from forersi.workflow_runtimes.exploration_pool.task_pool_workflow import TaskPoolWorkflow

__all__ = [
    "TeamQuotaController",
    "apply_watchdog_cadence_overrides",
    "sync_checkpoint_cadence_overrides",
]

_LEAD_STANDBY_ROLE_NAMES: frozenset[str] = frozenset(
    {"Supervisor", "Maintainer", "Checker", "Watchdog", "Auditor", "Knowledge"}
)


class TeamQuotaController:
    """Single-owner controller for role quotas, standby harness failover, and Watchdog overrides."""

    def __init__(self, workflow: TaskPoolWorkflow) -> None:
        """Initialize cached standby harness targets and same-revision Watchdog quota overrides."""
        self._workflow = workflow
        self.cached_standby_targets: tuple[tuple[CanonicalHarness, str, str], ...] | None = None
        self._watchdog_quota_overrides: tuple[int, dict[str, int | Literal["unlimited"]]] = (0, {})

    def clear_watchdog_overrides(self) -> None:
        """Reset any Watchdog-applied role quota overrides when a new task revision takes effect."""
        self._watchdog_quota_overrides = (0, {})

    def effective_revision_roles(
        self,
        revision: TaskRevision | None = None,
    ) -> dict[str, list[AgentAllocation]]:
        """Return `effective_team_roles` for `revision` with same-revision Watchdog overrides applied."""
        wf = self._workflow
        active_rev = revision or wf.task.current_task
        if active_rev is None:
            return {}
        roles_map = wf.effective_team_roles(active_rev.task_submission.agent_team.roles)
        override_rev, overrides = self._watchdog_quota_overrides
        if overrides and override_rev == active_rev.revision_number:
            allowed_roles = {*wf.agent_roles, *wf.companion_role_names} - {"Coordinator"}
            for role_name, target_quota in overrides.items():
                if role_name in allowed_roles:
                    self._repair_role_quota(roles_map, role_name, target_quota)
        return roles_map

    async def resolve_standby_harness_targets(
        self,
    ) -> tuple[tuple[CanonicalHarness, str, str], ...]:
        """Discover locally installed and authenticated standby `(harness, lead_model, pool_model)` targets.

        Cached per workflow process so multi-hour runs automatically fail over across other
        locally signed-in backends (`codex`, `claude`, `antigravity`, `pi`) without pausing or
        dropping warm compute reservations when one harness hits a rolling quota window.
        """
        if self.cached_standby_targets is not None:
            return self.cached_standby_targets
        if os.environ.get("FORERSI_ENABLE_STANDBY_FAILOVER") != "1":
            self.cached_standby_targets = ()
            return ()

        wf = self._workflow
        fast_candidates: list[tuple[CanonicalHarness, str, str]] = []
        for hk, lead_m, _pool_m in STANDBY_HARNESS_MODELS:
            installed, has_creds = has_fast_local_harness_credentials(hk)
            if hk == "antigravity" and installed and not has_creds:
                from forersi.agent_runtimes.antigravity.runtime import AntigravityAgentRuntime

                has_creds = bool(
                    AntigravityAgentRuntime.session_gemini_api_keys(wf.session_directory)
                )
            if installed and has_creds:
                resolved_pool = default_harness_allocation_model(
                    hk,
                    session_directory=wf.session_directory,
                )
                resolved_lead = lead_m if hk == "claude" else resolved_pool
                fast_candidates.append((hk, resolved_lead, resolved_pool))

        async def verify_candidate(
            candidate: tuple[CanonicalHarness, str, str],
        ) -> tuple[CanonicalHarness, str, str] | None:
            hk, lead_m, pool_m = candidate
            rt_cls = get_agent_runtime_class(hk)
            try:
                async with asyncio.timeout(5.0):
                    lead_ok = await rt_cls.can_open_standby(
                        model=lead_m,
                        session_dir=wf.session_directory,
                    )
                    pool_ok = (
                        lead_ok
                        if pool_m == lead_m
                        else await rt_cls.can_open_standby(
                            model=pool_m,
                            session_dir=wf.session_directory,
                        )
                    )
                if lead_ok and pool_ok:
                    return candidate
            except (TimeoutError, OSError, ValueError, RuntimeError):
                return None
            return None

        verified = (
            await asyncio.gather(*(verify_candidate(cand) for cand in fast_candidates))
            if fast_candidates
            else ()
        )
        self.cached_standby_targets = tuple(item for item in verified if item is not None)
        return self.cached_standby_targets

    async def with_standby_harness_allocations(
        self,
        effective_roles: Mapping[str, Sequence[AgentAllocation]],
        *,
        constraints: TaskConstraints | None = None,
    ) -> dict[str, list[AgentAllocation]]:
        """Append `quota=0` standby allocations for verified signed-in fallback harnesses onto active roles."""
        wf = self._workflow
        normalized: dict[str, list[AgentAllocation]] = {
            role_name: list(allocs) for role_name, allocs in effective_roles.items()
        }
        targets = await self.resolve_standby_harness_targets()
        if not targets:
            return normalized

        require_priced = constraints is not None and constraints.cost_budget is not None
        blocked_harnesses: set[str] = set(wf.agent_scheduler.exhausted_harnesses)
        blocked_harnesses.update(wf.task.exhausted_harness_budgets())
        if constraints is not None:
            for harness_key, harness_budget in constraints.normalized_harness_budgets().items():
                if harness_budget.token_budget == 0 or (
                    harness_budget.cost_budget is not None and harness_budget.cost_budget <= 0.0
                ):
                    blocked_harnesses.add(harness_key)

        default_harness = canonical_harness_name(wf.default_agent_config.harness)
        for role_name, allocs in normalized.items():
            if role_name == "Coordinator" or not any(item.quota != 0 for item in allocs):
                continue
            present = {
                canonical_harness_name(item.harness)
                if item.harness is not None
                else default_harness
                for item in allocs
            }
            is_lead_role = role_name in _LEAD_STANDBY_ROLE_NAMES
            for hk, lead_m, pool_m in targets:
                if hk in present or hk in blocked_harnesses:
                    continue
                chosen_model = lead_m if is_lead_role else pool_m
                if require_priced and resolve_model_pricing(chosen_model) is None:
                    continue
                allocs.append(
                    AgentAllocation(
                        harness=hk,
                        model=chosen_model,
                        effort=default_effort_for_harness_model(
                            hk,
                            chosen_model,
                            session_directory=wf.session_directory,
                        ),
                        quota=0,
                    )
                )
                present.add(hk)
        return normalized

    async def rebalance(
        self,
        role_quotas: Mapping[str, int | Literal["unlimited"]],
        *,
        required_role_names: Collection[str] = (),
        persist_revision: bool = True,
    ) -> dict[str, int | Literal["unlimited"]]:
        """Atomically update role quotas on the active revision.

        Called by Coordinator adaptive ratio rebalancing (`persist_revision=True`, publishing a
        scheduling-only `TaskRevision` so `same_task_requirements` stays `True` with full
        pause/resume persistence) and Watchdog same-revision pool repair (`persist_revision=False`,
        updating the in-memory revision override table and refreshing `AgentScheduler` live).
        """
        wf = self._workflow
        rev = wf.task.current_task
        if not role_quotas or rev is None:
            return {}
        allowed_roles = {*wf.agent_roles, *wf.companion_role_names} - {"Coordinator"}
        required_set = set(required_role_names)
        prior_rev, prior_overrides = self._watchdog_quota_overrides
        merged_overrides: dict[str, int | Literal["unlimited"]] = (
            dict(prior_overrides) if prior_rev == rev.revision_number else {}
        )
        updated_quotas: dict[str, int | Literal["unlimited"]] = {}
        for raw_role, raw_quota in role_quotas.items():
            role_name = str(raw_role).strip()
            if role_name not in allowed_roles:
                continue
            min_quota = 1 if role_name in required_set else 0
            norm_quota: int | Literal["unlimited"] = (
                "unlimited" if raw_quota == "unlimited" else max(min_quota, int(raw_quota))
            )
            merged_overrides[role_name] = norm_quota
            updated_quotas[role_name] = norm_quota
        if not updated_quotas:
            return {}

        if persist_revision:

            def _apply_role_quotas(
                latest_rev: TaskRevision,
            ) -> dict[str, list[AgentAllocation]]:
                roles_map = self.effective_revision_roles(latest_rev)
                for role_name, target_quota in updated_quotas.items():
                    self._repair_role_quota(roles_map, role_name, target_quota)
                return roles_map

            new_rev = wf.task.update_team_roles_atomic(_apply_role_quotas)
            if new_rev is None:
                return {}
            updated_team = new_rev.task_submission.agent_team
            effective = await self.with_standby_harness_allocations(
                updated_team.roles,
                constraints=new_rev.task_submission.constraints,
            )
            async with wf.agent_scheduler.role_quota_update(
                effective,
                auto_compact_tokens=updated_team.effective_auto_compact_tokens,
                elastic_slots=updated_team.elastic_slots,
            ):
                self._watchdog_quota_overrides = (0, {})
            return updated_quotas

        self._watchdog_quota_overrides = (rev.revision_number, merged_overrides)
        roles_map = self.effective_revision_roles(rev)
        team = rev.task_submission.agent_team
        effective = await self.with_standby_harness_allocations(
            roles_map,
            constraints=rev.task_submission.constraints,
        )
        async with wf.agent_scheduler.role_quota_update(
            effective,
            auto_compact_tokens=team.effective_auto_compact_tokens,
            elastic_slots=team.elastic_slots,
        ):
            pass
        return updated_quotas

    async def apply_saved_task_quotas(self, revision: TaskRevision) -> None:
        """Restore `AgentScheduler` role quotas and context thresholds from `revision`."""
        wf = self._workflow
        self.clear_watchdog_overrides()
        sub = revision.task_submission
        team = sub.agent_team
        if sub.constraints.auto_resume_on_quota_reset is not None:
            wf.config.auto_resume_on_quota_reset = bool(sub.constraints.auto_resume_on_quota_reset)
        if team.elastic_slots is not None:
            wf.config.elastic_slots = bool(team.elastic_slots)
        effective = await self.with_standby_harness_allocations(
            wf.effective_team_roles(team.roles),
            constraints=sub.constraints,
        )
        async with wf.agent_scheduler.role_quota_update(
            effective,
            auto_compact_tokens=team.effective_auto_compact_tokens,
            elastic_slots=team.elastic_slots,
        ):
            pass

    def _repair_role_quota(
        self,
        roles: dict[str, list[AgentAllocation]],
        role: str,
        quota: int | Literal["unlimited"],
    ) -> None:
        """Apply one total quota across the role's ordered model allocations.

        Shrinks from the tail and grows the last active allocation, matching the budget UI while
        keeping standby rows and their specialties available for backend failover.
        """
        wf = self._workflow
        allocations = roles.get(role)
        if not allocations:
            donor = next((a for group in roles.values() for a in group if a.quota != 0), None)
            if donor is not None:
                fallback_alloc = donor.model_copy(
                    update={"quota": quota, "specialty": "", "skills": (), "knowledge": ()}
                )
            else:
                fallback_model = wf.config.entry_model or default_harness_allocation_model(
                    wf.config.harness_or_default,
                    session_directory=wf.session_directory,
                )
                fallback_alloc = AgentAllocation(
                    model=fallback_model,
                    effort=wf.config.entry_effort
                    or default_effort_for_harness_model(
                        wf.config.harness_or_default,
                        fallback_model,
                        session_directory=wf.session_directory,
                    ),
                    quota=quota,
                )
            roles[role] = [fallback_alloc]
            return

        updated = list(allocations)
        last_active = 0
        remaining = quota
        for index, allocation in enumerate(allocations):
            current = allocation.quota
            if current == 0:
                continue
            last_active = index
            if remaining == "unlimited":
                if current == "unlimited":
                    return
                continue
            assigned = remaining if current == "unlimited" else min(remaining, current)
            remaining -= assigned
            if assigned != current:
                updated[index] = allocation.model_copy(update={"quota": assigned})
        if remaining:
            target = updated[last_active]
            total = "unlimited" if remaining == "unlimited" else int(target.quota) + remaining
            updated[last_active] = target.model_copy(update={"quota": total})
        roles[role] = updated


def apply_watchdog_cadence_overrides(
    workflow: TaskPoolWorkflow,
    *,
    max_inflight_syntheses: int | None = None,
    min_non_merge_nodes_between_syntheses: int | None = None,
    impasse_restudy_streak: int | None = None,
    knowledge_curation_interval: int | None = None,
    watchdog_reflection_interval: int | None = None,
    persist_synthesis_fields: bool = False,
) -> dict[str, int]:
    """Validate Watchdog cadence values and persist supported `*_override` fields onto `workflow.checkpoint`."""
    specs: tuple[tuple[str, int | None, int, bool], ...] = (
        ("max_inflight_syntheses", max_inflight_syntheses, 0, persist_synthesis_fields),
        (
            "min_non_merge_nodes_between_syntheses",
            min_non_merge_nodes_between_syntheses,
            0,
            persist_synthesis_fields,
        ),
        ("impasse_restudy_streak", impasse_restudy_streak, 1, persist_synthesis_fields),
        ("knowledge_curation_interval", knowledge_curation_interval, 0, True),
        ("watchdog_reflection_interval", watchdog_reflection_interval, 0, True),
    )
    applied: dict[str, int] = {}
    persisted_any = False
    ckpt: Any = getattr(workflow, "checkpoint", None)
    for field_name, raw_val, floor, should_persist in specs:
        if raw_val is None:
            continue
        cleaned = max(floor, int(raw_val))
        applied[field_name] = cleaned
        if should_persist and ckpt is not None and hasattr(ckpt, f"{field_name}_override"):
            setattr(ckpt, f"{field_name}_override", cleaned)
            persisted_any = True
    if persisted_any and ckpt is not None:
        rev = workflow.task.current_task
        ckpt.exploration_policy_revision = rev.revision_number if rev is not None else 1
        workflow.save_checkpoint()
    if "knowledge_curation_interval" in applied:
        workflow.notify_knowledge_curation_progress()
    return applied


def sync_checkpoint_cadence_overrides(
    workflow: TaskPoolWorkflow,
    fields: Sequence[str],
    *,
    previous: TaskRevision | None = None,
    current: TaskRevision | None = None,
) -> TaskRevision | None:
    """Yield Watchdog cadence overrides on `workflow.checkpoint` when superseded by `TaskConstraints`."""
    rev = current or workflow.task.current_task
    ckpt: Any = getattr(workflow, "checkpoint", None)
    if rev is None or ckpt is None:
        return rev
    tracked = [f for f in fields if hasattr(ckpt, f"{f}_override")]
    if not tracked:
        return rev
    if not any(getattr(ckpt, f"{f}_override", None) is not None for f in tracked):
        if hasattr(ckpt, "exploration_policy_revision"):
            ckpt.exploration_policy_revision = 0
        return rev
    policy_rev = int(getattr(ckpt, "exploration_policy_revision", 0) or 0)
    recorded_rev = (
        next(
            (cand for cand in workflow.task.task_revisions if cand.revision_number == policy_rev),
            previous,
        )
        if policy_rev > 0
        else previous
    )
    recorded_c = recorded_rev.task_submission.constraints if recorded_rev is not None else None
    curr_c = rev.task_submission.constraints
    explicit_revs = read_task_cadence_revisions(workflow.session_directory)
    eff_policy_rev = (
        policy_rev if policy_rev > 0 else (previous.revision_number if previous is not None else 0)
    )
    for field_name in tracked:
        if is_cadence_override_superseded(
            field_name,
            policy_revision=eff_policy_rev,
            latest_revision=rev.revision_number,
            current_value=getattr(curr_c, field_name),
            recorded_value=(getattr(recorded_c, field_name) if recorded_c is not None else None),
            explicit_cadence_revisions=explicit_revs,
            has_recorded_revision=(
                recorded_c is not None if field_name == "knowledge_curation_interval" else True
            ),
        ):
            setattr(ckpt, f"{field_name}_override", None)
    if hasattr(ckpt, "exploration_policy_revision"):
        still_has = any(getattr(ckpt, f"{f}_override", None) is not None for f in tracked)
        ckpt.exploration_policy_revision = rev.revision_number if still_has else 0
    return rev
