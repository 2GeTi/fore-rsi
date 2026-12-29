# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-owner quota plans, boundary allocation parsing, exhaustion ledger, and notice snapshots.

Owns the deterministic quota data model and pure transformations behind `AgentScheduler`:
  - Boundary parsing (`compile_quota_plan`): validates roles, skills, knowledge slices, canonical
    harnesses, default efforts, and elastic slot ceilings once into immutable `QuotaPlan` records
    (`SlotSpec` per `(role, ModelSettings)`).
  - Single-owner exhaustion ledger (`ExhaustionLedger`): binds model/harness exhaustion, reasons,
    account-pool tracking, and parent-sync provenance in one entry per key so recovery or failover
    clears stale reasons atomically.
  - Pure projection & notice formatting (`project_effective_quota_plan`,
    `build_quota_notices_snapshot`, `infer_model_family`).
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Annotated, Literal

from loguru import logger
from pydantic import BaseModel, Field, NonNegativeInt

from forersi.agent_runtimes import canonical_harness_name
from forersi.agent_runtimes.account_profiles import (
    ISOLATED_PROFILE_HARNESSES,
    extract_quota_reset_hint,
    has_healthy_session_oauth_profile,
    inspect_local_harness_account,
    is_profile_model_exhausted,
)
from forersi.agent_runtimes.authentication import default_effort_for_harness_model
from forersi.config import AgentHarness, CanonicalHarness, ReasoningEffort
from forersi.workflow_runtimes.knowledge.resolver import parse_knowledge_slice_spec
from forersi.workflow_runtimes.types import RequiredText

if TYPE_CHECKING:
    from forersi.workflow_runtimes.base_agent import BaseAgent

__all__ = [
    "AgentAllocation",
    "AllocationProfileTuple",
    "ExhaustionLedger",
    "ExhaustionSnapshot",
    "HarnessExhaustionEntry",
    "HarnessModelPair",
    "ModelExhaustionEntry",
    "ModelSettings",
    "Quota",
    "QuotaPlan",
    "RoleAllocationProfile",
    "Slot",
    "SlotSpec",
    "add_quota",
    "build_quota_notices_snapshot",
    "compile_quota_plan",
    "infer_model_family",
    "project_effective_quota_plan",
]

type Quota = int | Literal["unlimited"]
type ModelSettings = tuple[CanonicalHarness, str | None, ReasoningEffort | None]
type Slot = tuple[type[BaseAgent], ModelSettings]
type AllocationProfileTuple = tuple[str, tuple[str, ...], tuple[str, ...]]
type HarnessModelPair = tuple[CanonicalHarness, str | None]
type ExhaustionPredicate = Callable[[CanonicalHarness, str | None], bool]


class AgentAllocation(BaseModel):
    """Declared backend harness, model, reasoning effort, subagent cap, and concurrency quota for one role."""

    harness: AgentHarness | None = Field(
        default=None,
        description=(
            "Optional native agent CLI backend ('pi', 'codex', 'claude', or 'agy'). "
            "Omit or use null when no role-specific backend was requested so the role inherits "
            "the session's default --harness."
        ),
    )
    model: RequiredText
    effort: ReasoningEffort | None = Field(
        default=None,
        description=(
            "Optional reasoning effort level for this role allocation. Omit or use null to "
            "inherit the session's --effort or backend default ('high' for Antigravity, "
            "'medium' for other backends) unless the user explicitly requested a different tier."
        ),
    )
    quota: NonNegativeInt | Literal["unlimited"]
    max_subagents: NonNegativeInt | None = Field(
        default=None,
        description=(
            "Optional maximum number of concurrent subagents each member of this allocation may run "
            "(defaults to 5 when omitted or null; 0 disables subagents)."
        ),
    )
    elastic_slots: Annotated[bool, Field(strict=True)] | None = Field(
        default=None,
        description=(
            "Optional per-role override enabling (`true`) or disabling (`false`) elastic `2 * quota` "
            "slot expansion while members of this role passively await downstream work."
        ),
    )
    specialty: str = Field(
        default="",
        description=(
            "Optional specialization focus for members of this slot allocation (for example a "
            "specific bottleneck or diagnostic subsystem); leave empty for general slots."
        ),
    )
    skills: tuple[str, ...] = Field(
        default=(),
        description=(
            "Optional subset of session skill slugs or names mounted specifically onto members "
            "of this allocation; leave empty to mount all session skills."
        ),
    )
    knowledge: tuple[str, ...] = Field(
        default=(),
        description=(
            "Optional subset of session or discoverable knowledge package names or "
            "`<package>/<category>` subtopic slices mounted onto members of this allocation "
            "(alongside `<session>/knowledge/`); leave empty to mount all session knowledge."
        ),
    )


@dataclass(frozen=True, slots=True)
class RoleAllocationProfile:
    """Per-allocation `(quota, specialty, skills, knowledge)` shard metadata within a `(role, settings)` slot."""

    quota: Quota
    specialty: str = ""
    skills: tuple[str, ...] = ()
    knowledge: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class SlotSpec:
    """Unified quota, elastic ceiling, subagent cap, and shard profiles for one `(role, ModelSettings)`."""

    quota: Quota
    max_capacity: Quota
    max_subagents: int | None = None
    profiles: tuple[RoleAllocationProfile, ...] = ()


@dataclass(frozen=True, slots=True)
class ModelExhaustionEntry:
    """Single-owner exhaustion record for one `(harness, model)` pair."""

    reason: str = ""
    quota_tracked: bool = False
    synced_from_parent: bool = False


@dataclass(frozen=True, slots=True)
class HarnessExhaustionEntry:
    """Single-owner exhaustion record for an entire backend harness."""

    reason: str = ""
    synced_from_parent: bool = False


@dataclass(frozen=True, slots=True)
class ExhaustionSnapshot:
    """Immutable snapshot of exhausted models and harnesses for lock-free sync and status reporting."""

    models: Mapping[HarnessModelPair, ModelExhaustionEntry]
    harnesses: Mapping[CanonicalHarness, HarnessExhaustionEntry]


@dataclass(frozen=True, slots=True)
class QuotaPlan:
    """Immutable role-quota table unifying per-slot limits, elastic caps, subagent caps, and profiles.

    Replaces the former 8 parallel mutable scheduler dictionaries so declared and effective
    quotas transition atomically without partial-update drift.
    """

    role_slots: Mapping[type[BaseAgent], Mapping[ModelSettings, SlotSpec]]
    companion_allocations: Mapping[str, tuple[AgentAllocation, ...]]
    role_elastic_slots: Mapping[type[BaseAgent], bool]
    team_elastic_slots: bool | None
    default_elastic_slots: bool
    quotas_view: Mapping[type[BaseAgent], Mapping[ModelSettings, Quota]]

    @classmethod
    def build(
        cls,
        role_slots: Mapping[type[BaseAgent], Mapping[ModelSettings, SlotSpec]],
        *,
        companion_allocations: Mapping[str, tuple[AgentAllocation, ...]],
        role_elastic_slots: Mapping[type[BaseAgent], bool],
        team_elastic_slots: bool | None,
        default_elastic_slots: bool,
    ) -> QuotaPlan:
        """Construct an immutable `QuotaPlan` with pre-frozen `role_slots` and read-only `quotas_view`."""
        frozen_slots = {role: MappingProxyType(dict(slots)) for role, slots in role_slots.items()}
        frozen_quotas = {
            role: MappingProxyType({settings: spec.quota for settings, spec in slots.items()})
            for role, slots in role_slots.items()
        }
        return cls(
            role_slots=MappingProxyType(frozen_slots),
            companion_allocations=MappingProxyType(dict(companion_allocations)),
            role_elastic_slots=MappingProxyType(dict(role_elastic_slots)),
            team_elastic_slots=team_elastic_slots,
            default_elastic_slots=default_elastic_slots,
            quotas_view=MappingProxyType(frozen_quotas),
        )

    @classmethod
    def initial(
        cls,
        role_classes: Mapping[str, type[BaseAgent]],
        *,
        default_harness: CanonicalHarness,
        companion_role_names: Collection[str],
        default_elastic_slots: bool,
    ) -> QuotaPlan:
        """Build the default startup plan granting each registered role 1 native-model slot."""
        default_slot: ModelSettings = (default_harness, None, None)
        initial_cap: Quota = 2 if default_elastic_slots else 1
        role_slots = {
            role: {default_slot: SlotSpec(quota=1, max_capacity=initial_cap)}
            for role in role_classes.values()
        }
        return cls.build(
            role_slots,
            companion_allocations={name: () for name in companion_role_names},
            role_elastic_slots={},
            team_elastic_slots=None,
            default_elastic_slots=default_elastic_slots,
        )

    def with_role_slots(
        self,
        role: type[BaseAgent],
        slots: Mapping[ModelSettings, SlotSpec],
    ) -> QuotaPlan:
        """Return a new `QuotaPlan` with `role`'s slot mapping replaced atomically."""
        updated = {
            existing_role: dict(spec_map) for existing_role, spec_map in self.role_slots.items()
        }
        updated[role] = dict(slots)
        return QuotaPlan.build(
            updated,
            companion_allocations=self.companion_allocations,
            role_elastic_slots=self.role_elastic_slots,
            team_elastic_slots=self.team_elastic_slots,
            default_elastic_slots=self.default_elastic_slots,
        )

    def slots_for_role(self, role: type[BaseAgent]) -> Mapping[ModelSettings, SlotSpec]:
        """Return the immutable `ModelSettings -> SlotSpec` table for `role` (empty if absent)."""
        return self.role_slots.get(role, _EMPTY_SLOT_MAP)

    def slot_spec(self, role: type[BaseAgent], settings: ModelSettings) -> SlotSpec | None:
        """Return the `SlotSpec` for `(role, settings)` if present."""
        return self.slots_for_role(role).get(settings)


class ExhaustionLedger:
    """Single-owner ledger for model and harness quota exhaustion, reasons, and parent-sync provenance.

    Replaces the former 6 parallel sets/dicts (`exhausted_models`, `quota_tracked_pairs`,
    `exhausted_reasons`, `exhausted_harnesses`, `_synced_parent_models`, `_synced_parent_harnesses`)
    so clearing a recovered or failed-over model removes its tracking flag and reason atomically.
    """

    def __init__(self) -> None:
        self._models: dict[HarnessModelPair, ModelExhaustionEntry] = {}
        self._harnesses: dict[CanonicalHarness, HarnessExhaustionEntry] = {}

    @property
    def has_exhausted_models(self) -> bool:
        """Return whether any `(harness, model)` pair is currently marked exhausted."""
        return bool(self._models)

    @property
    def has_any_exhaustion(self) -> bool:
        """Return whether any harness or `(harness, model)` pair is currently marked exhausted."""
        return bool(self._harnesses or self._models)

    @property
    def has_synced_parent_entries(self) -> bool:
        """Return whether any entry originated from parent-scheduler synchronization."""
        return any(e.synced_from_parent for e in tuple(self._models.values())) or any(
            e.synced_from_parent for e in tuple(self._harnesses.values())
        )

    @property
    def harnesses_view(self) -> Mapping[CanonicalHarness, str]:
        """Return a snapshot mapping of exhausted harnesses to their recorded reasons."""
        return MappingProxyType(
            {harness: entry.reason for harness, entry in tuple(self._harnesses.items())}
        )

    def is_pair_exhausted(
        self,
        harness: CanonicalHarness,
        model: str | None,
        *,
        session_directory: Path | None,
    ) -> bool:
        """Return whether `harness` or `(harness, model)` is exhausted, auto-clearing recovered accounts."""
        if harness in self._harnesses:
            return True
        pair: HarnessModelPair = (harness, model)
        entry = self._models.get(pair)
        if entry is None:
            return False
        if entry.quota_tracked:
            if harness in ISOLATED_PROFILE_HARNESSES:
                recovered = has_healthy_session_oauth_profile(
                    harness,
                    session_directory,
                    model=model,
                )
            else:
                recovered = (
                    not is_profile_model_exhausted(harness, "default", model)
                    and inspect_local_harness_account(harness, profile_id="default").signed_in
                )
            if recovered:
                self._models.pop(pair, None)
                return False
        return True

    def sweep_recovered(self, *, session_directory: Path | None) -> bool:
        """Probe all quota-tracked model entries and return `True` if any entry auto-recovered."""
        recovered_any = False
        for pair in tuple(self._models):
            if not self.is_pair_exhausted(pair[0], pair[1], session_directory=session_directory):
                recovered_any = True
        return recovered_any

    def mark_model_exhausted(
        self,
        pair: HarnessModelPair,
        *,
        reason: str = "",
        quota_tracked: bool = False,
        preserve_existing_reason: bool = False,
    ) -> bool:
        """Mark `(harness, model)` exhausted and return `True` when it was not previously exhausted."""
        existing = self._models.get(pair)
        clean_reason = reason.strip()
        if existing is None:
            self._models[pair] = ModelExhaustionEntry(
                reason=clean_reason,
                quota_tracked=quota_tracked,
                synced_from_parent=False,
            )
            return True
        resolved_reason = (
            existing.reason
            if (preserve_existing_reason and existing.reason)
            else (clean_reason or existing.reason)
        )
        self._models[pair] = ModelExhaustionEntry(
            reason=resolved_reason,
            quota_tracked=existing.quota_tracked or quota_tracked,
            synced_from_parent=existing.synced_from_parent,
        )
        return False

    def clear_model(self, pair: HarnessModelPair) -> bool:
        """Clear exhaustion, tracking, and reason for `pair` atomically; return `True` if present."""
        return self._models.pop(pair, None) is not None

    def mark_harness_exhausted(self, harness: CanonicalHarness, reason: str) -> bool:
        """Mark `harness` budget-exhausted and return `True` when newly added."""
        existing = self._harnesses.get(harness)
        self._harnesses[harness] = HarnessExhaustionEntry(
            reason=reason,
            synced_from_parent=existing.synced_from_parent if existing is not None else False,
        )
        return existing is None

    def clear_refreshed_and_removed(
        self,
        *,
        refreshed_models: Collection[HarnessModelPair],
        configured_models: Collection[HarnessModelPair],
        configured_harnesses: Collection[CanonicalHarness],
    ) -> bool:
        """Clear entries whose models were explicitly refreshed or dropped by `role_quota_update`."""
        changed = False
        refreshed_set = set(refreshed_models)
        configured_model_set = set(configured_models)
        configured_harness_set = set(configured_harnesses)
        for pair in tuple(self._models):
            if pair in refreshed_set or pair not in configured_model_set:
                self._models.pop(pair, None)
                changed = True
        for harness in tuple(self._harnesses):
            if any(h == harness for h, _ in refreshed_set) or harness not in configured_harness_set:
                self._harnesses.pop(harness, None)
                changed = True
        return changed

    def snapshot(self, *, session_directory: Path | None) -> ExhaustionSnapshot:
        """Take an immutable snapshot of active exhaustion entries (pruning recovered tracked pairs)."""
        active_models = {
            pair: entry
            for pair, entry in tuple(self._models.items())
            if self.is_pair_exhausted(pair[0], pair[1], session_directory=session_directory)
        }
        return ExhaustionSnapshot(
            models=MappingProxyType(active_models),
            harnesses=MappingProxyType(dict(tuple(self._harnesses.items()))),
        )

    def reconcile_from_parent_snapshot(self, source: ExhaustionSnapshot) -> bool:
        """Reconcile parent-synced entries against `source`, clearing recovered parent flags."""
        prior_models = dict(self._models)
        prior_harnesses = dict(self._harnesses)
        for pair, entry in tuple(self._models.items()):
            if entry.synced_from_parent and pair not in source.models:
                self._models.pop(pair, None)
        for harness, entry in tuple(self._harnesses.items()):
            if entry.synced_from_parent and harness not in source.harnesses:
                self._harnesses.pop(harness, None)
        for pair, src_entry in source.models.items():
            existing = self._models.get(pair)
            self._models[pair] = ModelExhaustionEntry(
                reason=src_entry.reason or (existing.reason if existing is not None else ""),
                quota_tracked=src_entry.quota_tracked
                or (existing.quota_tracked if existing is not None else False),
                synced_from_parent=True,
            )
        for harness, src_entry in source.harnesses.items():
            self._harnesses[harness] = HarnessExhaustionEntry(
                reason=src_entry.reason,
                synced_from_parent=True,
            )
        return self._models != prior_models or self._harnesses != prior_harnesses

    def describe_role_exhaustion(
        self,
        *,
        declared_plan: QuotaPlan,
        effective_plan: QuotaPlan,
        role: type[BaseAgent],
        pinned_settings: ModelSettings | None = None,
        required_family: str | None = None,
    ) -> str:
        """Format recorded exhaustion causes for `role` (or `pinned_settings` / `required_family`)."""
        base_slots = declared_plan.slots_for_role(role) or effective_plan.slots_for_role(role)
        if pinned_settings is not None:
            pairs: list[HarnessModelPair] = [(pinned_settings[0], pinned_settings[1])]
        elif required_family is not None:
            pairs = [
                (settings[0], settings[1])
                for settings in base_slots
                if infer_model_family(settings[0], settings[1]) == required_family
            ]
        else:
            pairs = [(settings[0], settings[1]) for settings in base_slots]
        details: list[str] = []
        for hk, mk in pairs:
            label = _format_slot_label(hk, mk)
            model_entry = self._models.get((hk, mk))
            harness_entry = self._harnesses.get(hk)
            reason = (model_entry.reason if model_entry is not None else "") or (
                harness_entry.reason if harness_entry is not None else ""
            )
            details.append(f"{label} ({reason})" if reason else label)
        return "; ".join(dict.fromkeys(details)) or role.role_name


def compile_quota_plan(
    role_allocations: Mapping[str, Sequence[AgentAllocation]],
    *,
    role_classes: Mapping[str, type[BaseAgent]],
    companion_role_names: Collection[str],
    entry_roles: Collection[type[BaseAgent]],
    prior_declared_plan: QuotaPlan,
    default_harness: CanonicalHarness,
    default_elastic_slots: bool,
    elastic_slots: bool | None,
    available_session_skill_names: Collection[str],
    available_session_knowledge_names: Collection[str],
    available_session_knowledge_categories: Mapping[str, Collection[str]],
    session_directory: Path | None,
) -> tuple[QuotaPlan, frozenset[HarnessModelPair]]:
    """Parse and validate `role_allocations` once at the boundary into an immutable `QuotaPlan`.

    Called by `AgentScheduler.role_quota_update` before acquiring `scheduler_condition` so invalid
    roles, skills, or knowledge slices fail loudly without mutating live scheduler state.
    """
    companion_set = frozenset(companion_role_names)
    for role_name in role_allocations:
        if role_name not in role_classes and role_name not in companion_set:
            available = ", ".join(sorted({*role_classes, *companion_set}))
            raise ValueError(f"Unknown agent role {role_name!r}. Available roles: {available}.")

    refreshed_models: set[HarnessModelPair] = set()
    updated_companions: dict[str, tuple[AgentAllocation, ...]] = {}
    for comp_name in companion_role_names:
        comp_allocs = tuple(role_allocations.get(comp_name, ()))
        for allocation in comp_allocs:
            norm_harness = (
                canonical_harness_name(allocation.harness)
                if allocation.harness is not None
                else default_harness
            )
            refreshed_models.add((norm_harness, allocation.model))
        updated_companions[comp_name] = comp_allocs

    updated_role_slots: dict[type[BaseAgent], dict[ModelSettings, SlotSpec]] = {}
    updated_role_elastic: dict[type[BaseAgent], bool] = {}

    for name, role in role_classes.items():
        if name not in role_allocations and role in entry_roles:
            updated_role_slots[role] = dict(prior_declared_plan.slots_for_role(role))
            if role in prior_declared_plan.role_elastic_slots:
                updated_role_elastic[role] = prior_declared_plan.role_elastic_slots[role]
            continue

        merged_slots: dict[ModelSettings, SlotSpec] = {}
        any_elastic_alloc = False
        saw_explicit_elastic = False
        for allocation in role_allocations.get(name, ()):
            clean_skills = _validate_allocation_skills(
                role_name=name,
                raw_skills=allocation.skills,
                available_skill_names=available_session_skill_names,
            )
            clean_kbs = _validate_allocation_knowledge(
                role_name=name,
                raw_knowledge=allocation.knowledge,
                available_knowledge_names=available_session_knowledge_names,
                available_knowledge_categories=available_session_knowledge_categories,
            )
            if allocation.elastic_slots is not None:
                saw_explicit_elastic = True
                alloc_elastic = bool(allocation.elastic_slots)
            elif elastic_slots is not None:
                alloc_elastic = bool(elastic_slots)
            else:
                alloc_elastic = bool(default_elastic_slots)
            if alloc_elastic and (allocation.quota == "unlimited" or allocation.quota > 0):
                any_elastic_alloc = True

            norm_harness = (
                canonical_harness_name(allocation.harness)
                if allocation.harness is not None
                else default_harness
            )
            refreshed_models.add((norm_harness, allocation.model))
            effort = allocation.effort or default_effort_for_harness_model(
                norm_harness,
                allocation.model,
                session_directory=session_directory,
            )
            key: ModelSettings = (norm_harness, allocation.model, effort)
            alloc_cap: Quota = (
                "unlimited"
                if allocation.quota == "unlimited"
                else (int(allocation.quota) * 2 if alloc_elastic else int(allocation.quota))
            )
            added_profiles: tuple[RoleAllocationProfile, ...] = (
                (
                    RoleAllocationProfile(
                        quota=allocation.quota,
                        specialty=allocation.specialty.strip(),
                        skills=clean_skills,
                        knowledge=clean_kbs,
                    ),
                )
                if (allocation.quota == "unlimited" or allocation.quota > 0)
                else ()
            )
            existing = merged_slots.get(key)
            if existing is None:
                merged_slots[key] = SlotSpec(
                    quota=allocation.quota,
                    max_capacity=alloc_cap,
                    max_subagents=allocation.max_subagents,
                    profiles=added_profiles,
                )
            else:
                merged_subagents = existing.max_subagents
                if allocation.max_subagents is not None:
                    merged_subagents = (
                        max(merged_subagents, allocation.max_subagents)
                        if merged_subagents is not None
                        else allocation.max_subagents
                    )
                merged_slots[key] = SlotSpec(
                    quota=add_quota(existing.quota, allocation.quota),
                    max_capacity=add_quota(existing.max_capacity, alloc_cap),
                    max_subagents=merged_subagents,
                    profiles=(*existing.profiles, *added_profiles),
                )

        if merged_slots:
            if saw_explicit_elastic:
                updated_role_elastic[role] = any_elastic_alloc
            updated_role_slots[role] = merged_slots
        else:
            default_key: ModelSettings = (default_harness, None, None)
            fallback_elastic = (
                bool(elastic_slots) if elastic_slots is not None else bool(default_elastic_slots)
            )
            updated_role_slots[role] = {
                default_key: SlotSpec(quota=1, max_capacity=2 if fallback_elastic else 1)
            }

    compiled = QuotaPlan.build(
        updated_role_slots,
        companion_allocations=updated_companions,
        role_elastic_slots=updated_role_elastic,
        team_elastic_slots=elastic_slots,
        default_elastic_slots=default_elastic_slots,
    )
    return compiled, frozenset(refreshed_models)


def project_effective_quota_plan(
    declared_plan: QuotaPlan,
    *,
    entry_roles: Collection[type[BaseAgent]],
    default_harness: CanonicalHarness,
    session_directory: Path | None,
    is_exhausted: ExhaustionPredicate,
    prior_effective_plan: QuotaPlan | None = None,
) -> QuotaPlan:
    """Project effective quotas from `declared_plan`, shifting depleted slots onto healthy fallbacks.

    Reversible by construction: once an exhausted primary model recovers, re-projecting from
    `declared_plan` restores the original quotas, elastic caps, subagent limits, and profiles.
    """
    projected_slots: dict[type[BaseAgent], dict[ModelSettings, SlotSpec]] = {
        role: dict(slot_map) for role, slot_map in declared_plan.role_slots.items()
    }
    session_donors = _collect_healthy_session_donors(
        declared_plan,
        entry_roles=entry_roles,
        default_harness=default_harness,
        session_directory=session_directory,
        is_exhausted=is_exhausted,
    )

    for role, role_slots in projected_slots.items():
        if role in entry_roles:
            continue
        if not any(
            is_exhausted(settings[0], settings[1]) and spec.quota != 0
            for settings, spec in role_slots.items()
        ):
            continue

        healthy_settings = [
            settings for settings in role_slots if not is_exhausted(settings[0], settings[1])
        ]
        if not healthy_settings and session_donors:
            for donor in session_donors:
                role_slots.setdefault(donor, SlotSpec(quota=0, max_capacity=0))
            healthy_settings = list(session_donors)
            prior_slots = (
                prior_effective_plan.slots_for_role(role)
                if prior_effective_plan is not None
                else _EMPTY_SLOT_MAP
            )
            if healthy_settings[0] not in prior_slots:
                logger.info(
                    "Adopted session-authorized healthy fallback model {} for depleted role {}",
                    f"{healthy_settings[0][0]}/{healthy_settings[0][1]}",
                    role.role_name,
                )
        if not healthy_settings:
            continue

        for settings, spec in list(role_slots.items()):
            if not is_exhausted(settings[0], settings[1]) or spec.quota == 0:
                continue
            same_family = [
                cand
                for cand in healthy_settings
                if infer_model_family(cand[0], cand[1])
                == infer_model_family(settings[0], settings[1])
            ]
            candidates = same_family or healthy_settings
            fallback = next(
                (cand for cand in candidates if role_slots[cand].quota != 0),
                candidates[0],
            )
            fb_spec = role_slots[fallback]
            role_slots[settings] = replace(spec, quota=0, max_capacity=0, profiles=())
            role_slots[fallback] = SlotSpec(
                quota=add_quota(fb_spec.quota, spec.quota),
                max_capacity=add_quota(fb_spec.max_capacity, spec.max_capacity),
                max_subagents=(
                    fb_spec.max_subagents
                    if fb_spec.max_subagents is not None
                    else spec.max_subagents
                ),
                profiles=(*fb_spec.profiles, *spec.profiles) if spec.profiles else fb_spec.profiles,
            )

    return QuotaPlan.build(
        projected_slots,
        companion_allocations=declared_plan.companion_allocations,
        role_elastic_slots=declared_plan.role_elastic_slots,
        team_elastic_slots=declared_plan.team_elastic_slots,
        default_elastic_slots=declared_plan.default_elastic_slots,
    )


def build_quota_notices_snapshot(
    *,
    declared_plan: QuotaPlan,
    effective_plan: QuotaPlan,
    exhaustion: ExhaustionSnapshot,
    entry_roles: Collection[type[BaseAgent]],
    default_harness: CanonicalHarness,
    is_exhausted: ExhaustionPredicate,
) -> list[dict[str, object]]:
    """Summarize partial or full harness/model quota depletion and active failover targets."""
    if not exhaustion.harnesses and not exhaustion.models:
        return []

    exhausted_models_set = set(exhaustion.models)
    affected_harnesses = list(
        dict.fromkeys(
            [
                *exhaustion.harnesses.keys(),
                *(
                    harness
                    for harness, _ in sorted(
                        exhaustion.models,
                        key=lambda pair: (pair[0], pair[1] or ""),
                    )
                ),
            ]
        )
    )

    notices: list[dict[str, object]] = []
    for hk in affected_harnesses:
        hk_whole = hk in exhaustion.harnesses
        affected_role_count = 0
        any_affected_role_starved = False
        role_fallbacks: list[str] = []
        seen_fallbacks: set[str] = set()

        for role, eff_slots in effective_plan.role_slots.items():
            if role in entry_roles:
                continue
            decl_slots = declared_plan.slots_for_role(role) or eff_slots
            if not any(
                spec.quota != 0
                and s[0] == hk
                and (hk_whole or (s[0], s[1]) in exhausted_models_set)
                for s, spec in decl_slots.items()
            ):
                continue
            affected_role_count += 1
            healthy_for_role = [
                _format_slot_label(s[0], s[1])
                for s, spec in eff_slots.items()
                if spec.quota != 0 and not is_exhausted(s[0], s[1])
            ]
            if not healthy_for_role:
                any_affected_role_starved = True
            else:
                for label in healthy_for_role:
                    if label not in seen_fallbacks:
                        seen_fallbacks.add(label)
                        role_fallbacks.append(label)

        for comp_allocs in declared_plan.companion_allocations.values():
            normalized_comp = [
                (
                    alloc,
                    canonical_harness_name(alloc.harness)
                    if alloc.harness is not None
                    else default_harness,
                )
                for alloc in comp_allocs
            ]
            if not any(
                alloc.quota != 0
                and norm_h == hk
                and (hk_whole or (norm_h, alloc.model) in exhausted_models_set)
                for alloc, norm_h in normalized_comp
            ):
                continue
            affected_role_count += 1
            healthy_for_comp = [
                _format_slot_label(norm_h, alloc.model)
                for alloc, norm_h in normalized_comp
                if not is_exhausted(norm_h, alloc.model)
            ]
            if not healthy_for_comp:
                any_affected_role_starved = True
            else:
                for label in healthy_for_comp:
                    if label not in seen_fallbacks:
                        seen_fallbacks.add(label)
                        role_fallbacks.append(label)

        active_fallbacks = (
            role_fallbacks if (affected_role_count > 0 and not any_affected_role_starved) else []
        )
        models = sorted({m for h, m in exhaustion.models if h == hk and m})
        reasons = [
            *(
                [exhaustion.harnesses[hk].reason]
                if hk_whole and exhaustion.harnesses[hk].reason
                else []
            ),
            *(
                entry.reason
                for (h, _), entry in exhaustion.models.items()
                if h == hk and entry.reason
            ),
        ]
        reset_hint = next(
            (hint for txt in reasons if (hint := extract_quota_reset_hint(txt)) is not None),
            None,
        )
        notices.append(
            {
                "harness": hk,
                "whole_harness": hk_whole,
                "models": models,
                "reset_hint": reset_hint,
                "active_fallbacks": active_fallbacks,
                "reason": reasons[0] if reasons else "",
            }
        )
    return notices


def infer_model_family(harness: str, model: str | None) -> str:
    """Classify `(harness, model)` into a coarse provider/architecture family for cross-model review."""
    slug = (model or "").strip().lower()
    if "/" in slug:
        slug = slug.rpartition("/")[2]
    if slug.startswith(("gpt-", "o1", "o3", "o4", "codex")):
        return "openai"
    if slug.startswith("claude"):
        return "anthropic"
    if slug.startswith(("gemini", "gemma")):
        return "google"
    if slug.startswith("qwen"):
        return "qwen"
    if slug.startswith("deepseek"):
        return "deepseek"
    if slug.startswith(("kimi", "moonshot")):
        return "moonshot"
    if slug.startswith(("glm", "chatglm")):
        return "zhipu"
    if slug.startswith("llama"):
        return "meta"
    norm = "antigravity" if harness == "agy" else harness.strip().lower()
    return {"codex": "openai", "claude": "anthropic", "antigravity": "google"}.get(
        norm, norm or "unknown"
    )


def add_quota(left: Quota, right: Quota) -> Quota:
    """Add two `Quota` values, propagating `'unlimited'`."""
    if left == "unlimited" or right == "unlimited":
        return "unlimited"
    return int(left) + int(right)


# ------------------------------------------------------------------
# Module-private validation, formatting, and donor-collection helpers
# ------------------------------------------------------------------

_EMPTY_SLOT_MAP: Mapping[ModelSettings, SlotSpec] = MappingProxyType({})


def _format_slot_label(slot_harness: str, slot_model: str | None) -> str:
    badge = "agy" if slot_harness == "antigravity" else slot_harness
    return f"{badge}/{slot_model}" if slot_model else badge


def _validate_allocation_skills(
    *,
    role_name: str,
    raw_skills: Sequence[str],
    available_skill_names: Collection[str],
) -> tuple[str, ...]:
    clean_skills = tuple(dict.fromkeys(s.strip() for s in raw_skills if s and s.strip()))
    if not clean_skills:
        return ()
    if any(s.lower() == "none" for s in clean_skills):
        if len(clean_skills) > 1:
            raise ValueError(
                f"Role {role_name!r} allocation cannot combine 'none' with other "
                f"skills: {list(clean_skills)}."
            )
        return ("none",)
    if not available_skill_names:
        raise ValueError(
            f"Role {role_name!r} allocation requested skills {list(clean_skills)}, "
            "but no session skills are mounted (pass --skill, use ['none'], "
            "or leave skills empty)."
        )
    unknown_skills = [s for s in clean_skills if s not in available_skill_names]
    if unknown_skills:
        raise ValueError(
            f"Unknown skill(s) {unknown_skills} in role {role_name!r} allocation; "
            f"available session skills: {sorted(available_skill_names)}."
        )
    return clean_skills


def _validate_allocation_knowledge(
    *,
    role_name: str,
    raw_knowledge: Sequence[str],
    available_knowledge_names: Collection[str],
    available_knowledge_categories: Mapping[str, Collection[str]],
) -> tuple[str, ...]:
    clean_kbs = tuple(dict.fromkeys(kb.strip() for kb in raw_knowledge if kb and kb.strip()))
    if not clean_kbs:
        return ()
    if any(kb.lower() == "none" for kb in clean_kbs):
        if len(clean_kbs) > 1:
            raise ValueError(
                f"Role {role_name!r} allocation cannot combine 'none' with other "
                f"knowledge packages: {list(clean_kbs)}."
            )
        return ("none",)
    available_kbs_lower = {item.lower() for item in available_knowledge_names}
    if not available_kbs_lower:
        raise ValueError(
            f"Role {role_name!r} allocation requested knowledge {list(clean_kbs)}, "
            "but no session knowledge packages are mounted (pass --knowledge, "
            "extra_knowledge, use ['none'], or leave knowledge empty)."
        )
    unknown_kbs: list[str] = []
    for kb in clean_kbs:
        pkg_tok, sub_tok = parse_knowledge_slice_spec(kb)
        if pkg_tok not in available_knowledge_names and pkg_tok.lower() not in available_kbs_lower:
            unknown_kbs.append(kb)
            continue
        if sub_tok is not None:
            avail_cats = available_knowledge_categories.get(pkg_tok.lower(), frozenset())
            if sub_tok not in avail_cats:
                raise ValueError(
                    f"Unknown knowledge subtopic {kb!r} in role {role_name!r} allocation; "
                    f"available categories under {pkg_tok!r}: {sorted(avail_cats)}."
                )
    if unknown_kbs:
        raise ValueError(
            f"Unknown knowledge package(s) {unknown_kbs} in role {role_name!r} allocation; "
            f"available session knowledge: {sorted(available_knowledge_names)}."
        )
    return clean_kbs


def _collect_healthy_session_donors(
    declared_plan: QuotaPlan,
    *,
    entry_roles: Collection[type[BaseAgent]],
    default_harness: CanonicalHarness,
    session_directory: Path | None,
    is_exhausted: ExhaustionPredicate,
) -> list[ModelSettings]:
    active_donors: list[ModelSettings] = []
    standby_donors: list[ModelSettings] = []
    seen: set[ModelSettings] = set()
    for donor_role, donor_slots in declared_plan.role_slots.items():
        if donor_role in entry_roles:
            continue
        for settings, spec in donor_slots.items():
            if settings[1] is None or settings in seen or is_exhausted(settings[0], settings[1]):
                continue
            seen.add(settings)
            (active_donors if spec.quota != 0 else standby_donors).append(settings)
    for allocs in declared_plan.companion_allocations.values():
        for alloc in allocs:
            norm_harness = (
                canonical_harness_name(alloc.harness)
                if alloc.harness is not None
                else default_harness
            )
            effort = alloc.effort or default_effort_for_harness_model(
                norm_harness,
                alloc.model,
                session_directory=session_directory,
            )
            settings: ModelSettings = (norm_harness, alloc.model, effort)
            if settings in seen or is_exhausted(norm_harness, alloc.model):
                continue
            seen.add(settings)
            (active_donors if alloc.quota != 0 else standby_donors).append(settings)
    return [*active_donors, *standby_donors]
