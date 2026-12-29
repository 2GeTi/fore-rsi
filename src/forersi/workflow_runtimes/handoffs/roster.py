# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-owner checkpoint seat roster reconciliation and persisted role quota cap derivation."""

from __future__ import annotations

import json
from collections.abc import Collection, Mapping, Sequence
from collections.abc import Set as AbstractSet
from contextlib import suppress
from pathlib import Path

from pydantic import ValidationError

from forersi.agent_runtimes import canonical_harness_name
from forersi.agent_runtimes.pane_state import (
    COMPLETED_WORKFLOW_TOKENS,
    RESUMABLE_PAUSED_WORKFLOW_TOKENS,
    resolve_inactive_member_state,
)
from forersi.agent_runtimes.usage.saved_transcript import (
    agent_sort_key,
    discover_saved_members,
    normalize_transcript_model_label,
    workgroup_order,
)
from forersi.agent_runtimes.usage.store import (
    parse_member_seat_and_generation,
    split_member_reference,
)
from forersi.config import WorkflowConfig
from forersi.workflow_runtimes.exploration_pool.task_state import read_task_stop
from forersi.workflow_runtimes.monitoring.member_tool_counts import count_member_tool_calls
from forersi.workflow_runtimes.runtime.agent_scheduler import AgentAllocation, infer_model_family

__all__ = [
    "KERNEL_INFERENCE_OR_RSI_KEYWORDS",
    "MAX_ON_DEMAND_PARALLEL_CHECKERS",
    "derive_checker_sidecar_allocations",
    "is_kernel_inference_or_rsi_task",
    "is_opus_model",
    "read_saved_role_quota_caps",
    "reconcile_checkpoint_seat_rosters",
    "resolve_external_session_member_roster",
]

MAX_ON_DEMAND_PARALLEL_CHECKERS = 4

KERNEL_INFERENCE_OR_RSI_KEYWORDS: tuple[str, ...] = (
    "sglang",
    "vllm",
    "tensorrt",
    "triton",
    "cuda",
    "rocm",
    "maca",
    "cutlass",
    "flashinfer",
    "tilelang",
    "speculative decoding",
    "kv cache",
    "kv-cache",
    "kernel",
    "recursive self-improvement",
    "算子",
    "推理引擎",
    "投机解码",
)


def is_opus_model(model: str | None) -> bool:
    """Return `True` when `model` selects an Anthropic Claude Opus variant."""
    return "opus" in (model or "").strip().lower()


def is_kernel_inference_or_rsi_task(
    *,
    workflow_name: str | None = None,
    knowledge: Sequence[str | Path] = (),
    skills: Sequence[str | Path] = (),
    goal: str = "",
    task_comments: Sequence[str] = (),
) -> bool:
    """Return `True` when a workflow or task targets kernels, LLM serving, or RSI evolution."""
    wf_low = (workflow_name or "").strip().lower()
    if "inference" in wf_low or "rsi" in wf_low:
        return True
    mounted_tokens = {str(entry).strip().lower() for entry in (*knowledge, *skills)}
    if any("inference" in tok or "rsi" in tok for tok in mounted_tokens):
        return True
    haystack = " ".join((goal, *task_comments)).lower()
    return any(keyword in haystack for keyword in KERNEL_INFERENCE_OR_RSI_KEYWORDS)


def derive_checker_sidecar_allocations(
    effective_roles: Mapping[str, Sequence[AgentAllocation]],
    *,
    default_harness: str,
    checker_required: bool = True,
    avoid_opus: bool = False,
    max_parallel_checkers: int = MAX_ON_DEMAND_PARALLEL_CHECKERS,
) -> list[AgentAllocation]:
    """Derive `SidecarCheckerWorkflow` `Checker` allocations from parent `effective_roles`.

    Shared between live `build_checker_sidecar_submission` and offline/standby
    `read_saved_role_quota_caps` so attached `sidecar-checker` seat caps never diverge from
    runtime concurrency scaling (`min(4, max(1, parallel_explorers))`).
    """
    canon_default = canonical_harness_name(default_harness)
    source_checker = list(effective_roles.get("Checker", ()))
    had_nonzero_source_checker = any(a.quota != 0 for a in source_checker)
    explicitly_disabled_checker = (
        bool(source_checker) and not had_nonzero_source_checker and not checker_required
    )
    checker_allocs = [
        a.model_copy(update={"specialty": "", "skills": (), "knowledge": ()})
        for a in source_checker
        if a.quota != 0
    ]

    def alloc_family(alloc: AgentAllocation) -> str:
        return infer_model_family(
            canonical_harness_name(alloc.harness) if alloc.harness is not None else canon_default,
            alloc.model,
        )

    explorer_allocs = [a for a in effective_roles.get("Explorer", ()) if a.quota != 0]
    target_parallel = 1
    if explorer_allocs:
        parallel_explorers = (
            max_parallel_checkers
            if any(a.quota == "unlimited" for a in explorer_allocs)
            else sum(int(a.quota) for a in explorer_allocs)
        )
        target_parallel = min(max_parallel_checkers, max(1, parallel_explorers))

    author_allocs = [
        a
        for author_role in ("Explorer", "Supervisor", "Maintainer", "Knowledge")
        for a in effective_roles.get(author_role, ())
        if a.quota != 0
    ]
    authorized_donors = [
        a
        for donor_role in (
            "Explorer",
            "Supervisor",
            "Maintainer",
            "Knowledge",
            "Watchdog",
            "Experimenter",
        )
        for a in effective_roles.get(donor_role, ())
        if a.quota != 0
    ]

    if avoid_opus and checker_allocs:
        non_opus_checkers = [a for a in checker_allocs if not is_opus_model(a.model)]
        has_non_opus_donor = any(not is_opus_model(a.model) for a in authorized_donors)
        if non_opus_checkers:
            checker_allocs = non_opus_checkers
        elif has_non_opus_donor:
            checker_allocs = []

    eligible_donors = [
        a for a in authorized_donors if not (avoid_opus and is_opus_model(a.model))
    ] or authorized_donors
    author_families = list(
        dict.fromkeys(alloc_family(a) for a in (author_allocs or eligible_donors))
    )

    if not checker_allocs:
        if not explicitly_disabled_checker and eligible_donors:
            primary_family = (
                author_families[0] if author_families else alloc_family(eligible_donors[0])
            )
            cross_seeds: list[AgentAllocation] = []
            same_seed: list[AgentAllocation] = []
            seen_families: set[str] = set()
            for cand in eligible_donors:
                fam = alloc_family(cand)
                if fam in seen_families:
                    continue
                seen_families.add(fam)
                seed = cand.model_copy(
                    update={"quota": 1, "specialty": "", "skills": (), "knowledge": ()}
                )
                if fam != primary_family:
                    cross_seeds.append(seed)
                else:
                    same_seed.append(seed)
            ordered_seeds = cross_seeds or same_seed
            checker_allocs = ordered_seeds[: max(1, target_parallel)]
    elif author_families:
        checker_families = list(dict.fromkeys(alloc_family(a) for a in checker_allocs))
        if len(author_families) == 1 and set(checker_families) <= {author_families[0]}:
            only_author_family = author_families[0]
            cross_seeds = []
            seen_cross_families: set[str] = set()
            for cand in eligible_donors:
                fam = alloc_family(cand)
                if fam == only_author_family or fam in seen_cross_families:
                    continue
                seen_cross_families.add(fam)
                cross_seeds.append(
                    cand.model_copy(
                        update={"quota": 1, "specialty": "", "skills": (), "knowledge": ()}
                    )
                )
            if cross_seeds:
                preserved_total = (
                    target_parallel
                    if any(a.quota == "unlimited" for a in checker_allocs)
                    else max(sum(int(a.quota) for a in checker_allocs), 1)
                )
                chosen = cross_seeds[: max(1, min(len(cross_seeds), preserved_total))]
                quotas = [1] * len(chosen)
                for idx in range(max(0, preserved_total - len(chosen))):
                    quotas[idx % len(quotas)] += 1
                checker_allocs = [
                    seed.model_copy(update={"quota": q})
                    for seed, q in zip(chosen, quotas, strict=True)
                ]
        elif len(author_families) >= 2 and len(checker_families) == 1:
            sole_checker_family = checker_families[0]
            extra_cross = next(
                (cand for cand in eligible_donors if alloc_family(cand) != sole_checker_family),
                None,
            )
            if extra_cross is not None:
                checker_allocs.append(
                    extra_cross.model_copy(
                        update={"quota": 1, "specialty": "", "skills": (), "knowledge": ()}
                    )
                )
                target_parallel = max(
                    target_parallel,
                    min(max_parallel_checkers, len(checker_allocs)),
                )

    allow_auto_expand_checker = (not had_nonzero_source_checker) or any(
        a.elastic_slots is True for a in checker_allocs
    )
    if (
        explorer_allocs
        and checker_allocs
        and allow_auto_expand_checker
        and not all(a.elastic_slots is False for a in checker_allocs)
        and not any(a.quota == "unlimited" for a in checker_allocs)
    ):
        current_total = sum(int(a.quota) for a in checker_allocs)
        if 0 < current_total < target_parallel:
            extra = target_parallel - current_total
            quotas = [int(a.quota) for a in checker_allocs]
            for idx in range(extra):
                quotas[idx % len(quotas)] += 1
            checker_allocs = [
                alloc.model_copy(update={"quota": q})
                for alloc, q in zip(checker_allocs, quotas, strict=True)
            ]

    seen_models = {
        (
            canonical_harness_name(a.harness) if a.harness is not None else canon_default,
            a.model,
            a.effort,
        )
        for a in checker_allocs
    }
    ordered_donors = sorted(
        (
            donor
            for donor in (
                *source_checker,
                *(
                    d
                    for donor_role, donor_allocs in effective_roles.items()
                    if donor_role not in ("Coordinator", "Checker")
                    for d in donor_allocs
                ),
            )
        ),
        key=lambda d: 0 if d.quota != 0 else 1,
    )
    for donor in ordered_donors:
        donor_key = (
            canonical_harness_name(donor.harness) if donor.harness is not None else canon_default,
            donor.model,
            donor.effort,
        )
        if donor_key in seen_models:
            continue
        seen_models.add(donor_key)
        checker_allocs.append(
            donor.model_copy(update={"quota": 0, "specialty": "", "skills": (), "knowledge": ()})
        )
    return checker_allocs


def read_saved_role_quota_caps(session_directory: Path) -> dict[str, int | None]:
    """Read effective persisted role quota caps (`None` for `'unlimited'`) for `session_directory`."""
    own = _read_latest_revision_payload(session_directory)
    if session_directory.parent.name == WorkflowConfig.SUBWORKFLOWS_DIR_NAME:
        parent_dir = session_directory.parent.parent
        parent = _read_latest_revision_payload(parent_dir)
        if parent is not None:
            if not _is_companion_sidecar_directory(session_directory):
                return (
                    _role_caps_from_revision_payload(own[2])
                    if own is not None
                    else _role_caps_from_revision_payload(parent[2])
                )
            if own is not None and own[1] > parent[1]:
                return _role_caps_from_revision_payload(own[2])
            sidecar_wf = _resolve_workflow_name(session_directory)
            derived = _derive_companion_caps_from_parent(
                parent_dir,
                parent[2],
                sidecar_workflow_name=sidecar_wf,
            )
            if derived:
                base_own = _role_caps_from_revision_payload(own[2]) if own is not None else {}
                return {**base_own, **derived}
    return _role_caps_from_revision_payload(own[2]) if own is not None else {}


def reconcile_checkpoint_seat_rosters(
    raw_checkpoint: Mapping[str, object] | None,
    *,
    discovered_pairs: Collection[tuple[str, str]] = (),
    recorded_state_pairs: Collection[tuple[str, str]] = (),
    role_quota_caps: Mapping[str, int | None] | None = None,
    synthesize_from_counters: bool = False,
) -> tuple[set[tuple[str, str]], set[tuple[str, str]]]:
    """Reconcile `(active_pairs, retired_pairs)` across modern and legacy `checkpoint.json` formats."""
    if not isinstance(raw_checkpoint, Mapping):
        return (set(), set())

    retired_pairs: set[tuple[str, str]] = set()
    raw_retired = raw_checkpoint.get("retired_records")
    if isinstance(raw_retired, Mapping):
        for raw_key in raw_retired:
            wg_part, sep, ag_part = str(raw_key or "").partition("/")
            if sep and wg_part.strip() and ag_part.strip():
                retired_pairs.add((wg_part.strip(), ag_part.strip()))

    active_pairs: set[tuple[str, str]] = set()
    raw_coord = raw_checkpoint.get("coordinator_name")
    if isinstance(raw_coord, str) and raw_coord.strip():
        _, bare_coord = split_member_reference(raw_coord)
        coord_pair = ("global", bare_coord or raw_coord.strip())
        if coord_pair not in retired_pairs:
            active_pairs.add(coord_pair)

    has_task_pools = isinstance(raw_checkpoint.get("explorer_pool_slots"), list) or isinstance(
        raw_checkpoint.get("experimenter_pool_agents"), (list, Mapping)
    )
    if has_task_pools:
        if isinstance(expl_slots := raw_checkpoint.get("explorer_pool_slots"), list):
            explorer_cap = (
                role_quota_caps["explorer"]
                if (role_quota_caps is not None and "explorer" in role_quota_caps)
                else None
            )
            slot_rows: list[tuple[str, bool, bool]] = []
            for entry in expl_slots:
                if not isinstance(entry, Mapping):
                    continue
                ex_name = str(entry.get("explorer_name") or "").strip()
                is_dormant = entry.get("dormant") is True
                has_item = (
                    entry.get("item_id") is not None
                    or entry.get("awaiting_experiment_id") is not None
                )
                slot_rows.append((ex_name, is_dormant, has_item))
            if explorer_cap is not None:
                effective_exp_cap = max(1, int(explorer_cap)) if explorer_cap > 0 else 0
                while len(slot_rows) > effective_exp_cap:
                    tail_name, _, tail_has_item = slot_rows[-1]
                    if tail_has_item:
                        break
                    slot_rows.pop()
                    if tail_name:
                        retired_pairs.add(("explorers", tail_name))
            for ex_name, is_dormant, has_item in slot_rows:
                if not ex_name:
                    continue
                if (not is_dormant or has_item) and ("explorers", ex_name) not in retired_pairs:
                    active_pairs.add(("explorers", ex_name))

        leased_owners: set[str] = set()
        if isinstance(raw_runs := raw_checkpoint.get("interrupted_runs"), Mapping):
            for run_entry in raw_runs.values():
                if isinstance(run_entry, Mapping):
                    raw_owner = str(run_entry.get("owner") or "").strip()
                    if raw_owner:
                        _, bare_owner = split_member_reference(raw_owner)
                        leased_owners.add(bare_owner or raw_owner)
        unit_cap: int | None = None
        if (
            isinstance(raw_units := raw_checkpoint.get("experiment_resource_units"), Mapping)
            and raw_units
        ):
            unit_cap = max(1, len(raw_units))

        for ck_key, ck_val in raw_checkpoint.items():
            if not ck_key.endswith("_pool_agents"):
                continue
            role_stem = ck_key.removesuffix("_pool_agents")
            wg_name, role_prefix = _stem_to_workgroup_and_prefix(role_stem)
            role_cap = (
                role_quota_caps[role_prefix]
                if (role_quota_caps is not None and role_prefix in role_quota_caps)
                else None
            )
            desired_cap: int | None = None
            if role_cap is not None:
                desired_cap = (
                    min(int(role_cap), unit_cap)
                    if (role_prefix == "experimenter" and role_cap > 0 and unit_cap is not None)
                    else max(0, int(role_cap))
                )
            names = (
                list(ck_val.keys())
                if isinstance(ck_val, Mapping)
                else (ck_val if isinstance(ck_val, list) else [])
            )
            for idx, raw_ag in enumerate(names):
                clean_ag = str(raw_ag or "").strip()
                if not clean_ag or (wg_name, clean_ag) in retired_pairs:
                    continue
                if desired_cap is not None and idx >= desired_cap and clean_ag not in leased_owners:
                    retired_pairs.add((wg_name, clean_ag))
                else:
                    active_pairs.add((wg_name, clean_ag))
        return (active_pairs, retired_pairs)

    raw_wg_members = raw_checkpoint.get("workgroup_members")
    if isinstance(raw_wg_members, Mapping):
        explicit_by_wg_role = {
            key: val
            for key, val in _extract_checkpoint_scalar_role_names(raw_checkpoint).items()
            if (key[0], val) not in retired_pairs
        }

        grouped_wg_members: dict[tuple[str, str], list[str]] = {}
        for wg_key, ag_list in raw_wg_members.items():
            wg_clean = str(wg_key or "").strip()
            if not wg_clean or not isinstance(ag_list, list):
                continue
            for raw_ag in ag_list:
                ag_clean = str(raw_ag or "").strip()
                if not ag_clean or (wg_clean, ag_clean) in retired_pairs:
                    continue
                role_prefix = (
                    parse_member_seat_and_generation(ag_clean)[0]
                    or wg_clean.removesuffix("s").lower()
                )
                bucket = grouped_wg_members.setdefault((wg_clean, role_prefix), [])
                if ag_clean not in bucket:
                    bucket.append(ag_clean)
        for (wg_clean, role_prefix), scalar_ag in explicit_by_wg_role.items():
            bucket = grouped_wg_members.setdefault((wg_clean, role_prefix), [])
            if scalar_ag not in bucket:
                bucket.append(scalar_ag)

        for (wg_clean, role_prefix), candidates_list in grouped_wg_members.items():
            _reconcile_workgroup_role_candidates(
                wg_clean,
                role_prefix,
                candidates_list,
                explicit_scalar=explicit_by_wg_role.get((wg_clean, role_prefix)),
                role_quota_caps=role_quota_caps,
                active_pairs=active_pairs,
                retired_pairs=retired_pairs,
            )
        return (active_pairs, retired_pairs)

    explicit_scalars: dict[tuple[str, str], str | None] = dict(
        _extract_checkpoint_scalar_role_names(raw_checkpoint)
    )

    for disc_wg, disc_ag in (*discovered_pairs, *recorded_state_pairs):
        if not disc_wg or disc_wg == "global" or not disc_ag:
            continue
        prefix, seat_num, _ = parse_member_seat_and_generation(disc_ag)
        if prefix and seat_num >= 1:
            explicit_scalars.setdefault((disc_wg, prefix), None)

    counters = raw_checkpoint.get("agent_name_counters")
    if synthesize_from_counters and not discovered_pairs and isinstance(counters, Mapping):
        for raw_prefix, raw_cnt in counters.items():
            clean_pref = str(raw_prefix or "").strip().lower()
            if (
                clean_pref
                and clean_pref != "coordinator"
                and isinstance(raw_cnt, int)
                and not isinstance(raw_cnt, bool)
                and raw_cnt >= 1
            ):
                wg_name, role_prefix = _stem_to_workgroup_and_prefix(clean_pref)
                explicit_scalars.setdefault((wg_name, role_prefix), None)

    for (wg_name, role_prefix), explicit_scalar in explicit_scalars.items():
        candidates: set[str] = set()
        if explicit_scalar and (wg_name, explicit_scalar) not in retired_pairs:
            candidates.add(explicit_scalar)
        for disc_wg, disc_ag in (*discovered_pairs, *recorded_state_pairs):
            if disc_wg != wg_name or (wg_name, disc_ag) in retired_pairs:
                continue
            if parse_member_seat_and_generation(disc_ag)[0] == role_prefix:
                candidates.add(disc_ag)
        if synthesize_from_counters and not discovered_pairs and isinstance(counters, Mapping):
            raw_cnt = counters.get(role_prefix, 0)
            if isinstance(raw_cnt, int) and not isinstance(raw_cnt, bool) and 1 <= raw_cnt <= 32:
                known_seats = {parse_member_seat_and_generation(c)[1] for c in candidates} | {
                    parse_member_seat_and_generation(ret_ag)[1]
                    for ret_wg, ret_ag in retired_pairs
                    if ret_wg == wg_name
                    and parse_member_seat_and_generation(ret_ag)[0] == role_prefix
                }
                for seat_idx in range(1, raw_cnt + 1):
                    if seat_idx not in known_seats:
                        candidates.add(f"{role_prefix}-{seat_idx}")
        _reconcile_workgroup_role_candidates(
            wg_name,
            role_prefix,
            candidates,
            explicit_scalar=explicit_scalar,
            role_quota_caps=role_quota_caps,
            active_pairs=active_pairs,
            retired_pairs=retired_pairs,
        )

    return (active_pairs, retired_pairs)


def resolve_external_session_member_roster(
    session_directory: Path,
    *,
    workflow_state: str,
    session_live: bool,
    saved_pairs: AbstractSet[tuple[str, str]] | None = None,
) -> list[tuple[str, str, str, str, str, int]]:
    """Hydrate `(workgroup, agent, state, model_badge, transcript_path, tool_calls)` across `agent_states.json`, `checkpoint.json`, and saved transcripts."""
    resolved_session_root = session_directory.resolve()
    normalized_wf = workflow_state.strip().lower()
    is_completed_run = normalized_wf in COMPLETED_WORKFLOW_TOKENS or (
        normalized_wf == "stopped" and _session_reached_stop_condition(resolved_session_root)
    )
    inactive_fallback_state = (
        "paused"
        if (not is_completed_run and normalized_wf in RESUMABLE_PAUSED_WORKFLOW_TOKENS)
        else "retired"
    )
    is_ssh_mirror = False
    workflow_record = _read_workflow_record(resolved_session_root)
    if workflow_record:
        is_ssh_mirror = bool(str(workflow_record.get("remote_ssh_target") or "").strip())
    discovered_pairs = (
        set(saved_pairs) if saved_pairs is not None else discover_saved_members(session_directory)
    )
    member_metadata: dict[tuple[str, str], tuple[str, str, str, int]] = {}
    states_path = resolved_session_root / WorkflowConfig.RUNTIME_DIR_NAME / "agent_states.json"
    if states_path.is_file():
        try:
            raw_states = json.loads(states_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            raw_states = None
        if isinstance(raw_states, Mapping):
            for entry in raw_states.get("members", ()) or ():
                if not isinstance(entry, Mapping):
                    continue
                workgroup_name = str(entry.get("workgroup") or "").strip()
                agent_name = str(entry.get("agent") or "").strip()
                if not workgroup_name or not agent_name:
                    continue
                member_state = str(entry.get("state") or "").strip().lower()
                if not session_live:
                    member_state = resolve_inactive_member_state(
                        member_state,
                        completed=is_completed_run,
                        fallback=inactive_fallback_state,
                    )
                elif (
                    workgroup_name == "global"
                    and agent_name == "coordinator"
                    and member_state in ("", "waiting", "sleeping")
                ):
                    member_state = "ready"
                model_name = str(entry.get("model") or "").strip()
                effort_name = str(entry.get("effort") or "").strip()
                model_badge = (
                    normalize_transcript_model_label(model_name, effort_name)
                    if (model_name or effort_name)
                    else ""
                )
                transcript_path = str(entry.get("transcript_path") or "").strip()
                if is_ssh_mirror and transcript_path:
                    try:
                        if (
                            not Path(transcript_path)
                            .resolve()
                            .is_relative_to(resolved_session_root)
                        ):
                            transcript_path = ""
                    except OSError:
                        transcript_path = ""
                raw_tc = entry.get("tool_calls")
                has_recorded_tc = isinstance(raw_tc, int) and not isinstance(raw_tc, bool)
                recorded_tc = max(0, int(raw_tc)) if has_recorded_tc else 0
                if not has_recorded_tc or (
                    not session_live
                    and recorded_tc == 0
                    and (workgroup_name, agent_name) in discovered_pairs
                ):
                    recorded_tc = max(
                        recorded_tc,
                        count_member_tool_calls(resolved_session_root, workgroup_name, agent_name),
                    )
                default_state = (
                    (
                        "ready"
                        if (workgroup_name == "global" and agent_name == "coordinator")
                        else "sleeping"
                    )
                    if session_live
                    else inactive_fallback_state
                )
                member_metadata[workgroup_name, agent_name] = (
                    member_state or default_state,
                    model_badge,
                    transcript_path,
                    recorded_tc,
                )

    checkpoint_path = (
        resolved_session_root
        / WorkflowConfig.RUNTIME_DIR_NAME
        / WorkflowConfig.WORKFLOW_RUNTIME_DIR_NAME
        / "checkpoint.json"
    )
    raw_checkpoint: Mapping[str, object] | None = None
    if not is_completed_run and checkpoint_path.is_file():
        with suppress(OSError, UnicodeError, json.JSONDecodeError):
            parsed_ckpt = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            if isinstance(parsed_ckpt, Mapping):
                raw_checkpoint = parsed_ckpt
    active_ckpt_pairs, retired_ckpt_pairs = (
        reconcile_checkpoint_seat_rosters(
            raw_checkpoint,
            discovered_pairs=discovered_pairs,
            recorded_state_pairs=set(member_metadata),
            role_quota_caps=read_saved_role_quota_caps(resolved_session_root),
        )
        if raw_checkpoint is not None
        else (set(), set())
    )
    if not is_completed_run and (active_ckpt_pairs or retired_ckpt_pairs):
        for pair, (m_state, badge, t_path, tc) in list(member_metadata.items()):
            if (
                m_state == "retired"
                and pair in active_ckpt_pairs
                and pair not in retired_ckpt_pairs
            ):
                healed_state = (
                    ("ready" if pair == ("global", "coordinator") else "sleeping")
                    if session_live
                    else inactive_fallback_state
                )
                member_metadata[pair] = (healed_state, badge, t_path, tc)
            elif not session_live and pair in retired_ckpt_pairs and m_state != "failed":
                member_metadata[pair] = ("retired", badge, t_path, tc)

    unspawned_active_pairs = (
        (active_ckpt_pairs - retired_ckpt_pairs) if not is_completed_run else set()
    )
    all_pairs = sorted(
        discovered_pairs | set(member_metadata) | unspawned_active_pairs,
        key=lambda pair: (int(workgroup_order(pair[0])), pair[0], agent_sort_key(pair[1])),
    )
    roster: list[tuple[str, str, str, str, str, int]] = []
    for workgroup_name, agent_name in all_pairs:
        pair = (workgroup_name, agent_name)
        if workgroup_name == "global" and agent_name == "coordinator":
            fallback_state = "ready" if session_live else inactive_fallback_state
        elif not is_completed_run and pair in active_ckpt_pairs and pair not in retired_ckpt_pairs:
            fallback_state = "sleeping" if session_live else inactive_fallback_state
        elif pair in retired_ckpt_pairs or bool(member_metadata) or bool(active_ckpt_pairs):
            fallback_state = "retired"
        elif not session_live:
            fallback_state = inactive_fallback_state
        else:
            fallback_state = "sleeping"
        existing_meta = member_metadata.get((workgroup_name, agent_name))
        if existing_meta is not None:
            member_state, model_badge, transcript_path, tool_calls = existing_meta
        else:
            member_state, model_badge, transcript_path = (fallback_state, "", "")
            tool_calls = count_member_tool_calls(resolved_session_root, workgroup_name, agent_name)
        roster.append(
            (workgroup_name, agent_name, member_state, model_badge, transcript_path, tool_calls)
        )
    return roster


def _session_reached_stop_condition(session_directory: Path) -> bool:
    """Return `True` when `<session>/runtime/task/stop.json` records a natural completion."""
    with suppress(OSError, ValueError):
        stop = read_task_stop(session_directory)
        return stop is not None and stop.is_natural_completion
    return False


def _reconcile_workgroup_role_candidates(
    wg_name: str,
    role_prefix: str,
    candidates: Collection[str],
    *,
    explicit_scalar: str | None,
    role_quota_caps: Mapping[str, int | None] | None,
    active_pairs: set[tuple[str, str]],
    retired_pairs: set[tuple[str, str]],
) -> None:
    """Select active latest-generation seat members within `role_quota_caps` and retire excess/superseded ones."""
    role_cap = (
        role_quota_caps[role_prefix]
        if (role_quota_caps is not None and role_prefix in role_quota_caps)
        else None
    )
    if role_cap == 0:
        for cand in candidates:
            retired_pairs.add((wg_name, cand))
        return

    by_seat: dict[int, list[tuple[int, str]]] = {}
    for cand in candidates:
        _, seat_num, gen_num = parse_member_seat_and_generation(cand)
        by_seat.setdefault(seat_num, []).append((gen_num, cand))

    latest_by_seat: list[tuple[int, str]] = []
    for seat_num in sorted(by_seat):
        gens = sorted(by_seat[seat_num], key=lambda item: (item[0], item[1]))
        for _, superseded in gens[:-1]:
            retired_pairs.add((wg_name, superseded))
        latest_by_seat.append((seat_num, gens[-1][1]))

    kept_count = 0
    for _, cand_name in sorted(
        latest_by_seat,
        key=lambda item: (0 if item[1] == explicit_scalar else 1, item[0]),
    ):
        is_explicit_stateful = role_prefix != "checker" and cand_name == explicit_scalar
        if not is_explicit_stateful and role_cap is not None and kept_count >= role_cap:
            retired_pairs.add((wg_name, cand_name))
            continue
        active_pairs.add((wg_name, cand_name))
        kept_count += 1


def _extract_checkpoint_scalar_role_names(
    raw_checkpoint: Mapping[str, object],
) -> dict[tuple[str, str], str]:
    """Extract `(workgroup, role_prefix) -> agent_name` from non-coordinator `*_name` checkpoint fields."""
    extracted: dict[tuple[str, str], str] = {}
    for ck_key, ck_val in raw_checkpoint.items():
        if not (ck_key.endswith("_name") and isinstance(ck_val, str) and ck_val.strip()):
            continue
        role_stem = ck_key.removesuffix("_name")
        if role_stem == "coordinator":
            continue
        wg_hint, bare_ag = split_member_reference(ck_val)
        default_wg, default_prefix = _stem_to_workgroup_and_prefix(role_stem)
        ag_clean = bare_ag or ck_val.strip()
        parsed_prefix = parse_member_seat_and_generation(ag_clean)[0]
        if not wg_hint and parsed_prefix and parsed_prefix != default_prefix:
            wg_clean, role_prefix = _stem_to_workgroup_and_prefix(parsed_prefix)
        else:
            wg_clean = wg_hint or default_wg
            role_prefix = parsed_prefix or default_prefix
        extracted[wg_clean, role_prefix] = ag_clean
    return extracted


def _stem_to_workgroup_and_prefix(role_stem: str) -> tuple[str, str]:
    """Map a checkpoint role stem (`auditor`, `checker`, `knowledge`, ...) to `(workgroup, prefix)`."""
    clean = role_stem.strip().lower()
    if clean == "coordinator":
        return ("global", "coordinator")
    if clean in ("auditor", "watchdog"):
        return ("watchdogs", "watchdog")
    if clean == "knowledge":
        return ("knowledge", "knowledge")
    return (f"{clean}s", clean)


def _read_workflow_record(root_dir: Path) -> Mapping[str, object]:
    """Read `<root_dir>/runtime/workflow.json` if present."""
    wf_record = root_dir / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
    if wf_record.is_file():
        with suppress(OSError, UnicodeError, json.JSONDecodeError):
            parsed = json.loads(wf_record.read_text(encoding="utf-8"))
            if isinstance(parsed, Mapping):
                return parsed
    return {}


def _resolve_workflow_name(session_directory: Path) -> str:
    """Resolve lowercase workflow name for `session_directory`."""
    record = _read_workflow_record(session_directory)
    wf_name = str(record.get("workflow_name") or "").strip().lower()
    return wf_name or session_directory.name.strip().lower()


def _is_companion_sidecar_directory(session_directory: Path) -> bool:
    """Return `True` when `session_directory` is an attached `sidecar-*` subworkflow directory."""
    if session_directory.name.strip().lower().startswith("sidecar-"):
        return True
    return _resolve_workflow_name(session_directory).startswith("sidecar-")


def _read_latest_revision_payload(
    root_dir: Path,
) -> tuple[int, int, Mapping[str, object]] | None:
    """Return `(revision_number, mtime_ns, payload)` from `<root_dir>/runtime/task/revision_<N>.json`."""
    task_dir = root_dir / WorkflowConfig.RUNTIME_DIR_NAME / "task"
    if not task_dir.is_dir():
        return None
    rev_num = 1
    latest_file: Path | None = None
    latest_rev = 0
    while (probe := task_dir / f"revision_{rev_num}.json").is_file():
        latest_file = probe
        latest_rev = rev_num
        rev_num += 1
    if latest_file is None:
        return None
    with suppress(OSError, UnicodeError, json.JSONDecodeError):
        st_mtime_ns = latest_file.stat().st_mtime_ns
        payload = json.loads(latest_file.read_text(encoding="utf-8"))
        if isinstance(payload, Mapping):
            return (latest_rev, st_mtime_ns, payload)
    return None


def _role_caps_from_revision_payload(payload: Mapping[str, object]) -> dict[str, int | None]:
    """Extract raw lowercase role quota caps (`None` for `'unlimited'`) from a revision payload."""
    agent_team = payload.get("agent_team")
    roles = agent_team.get("roles") if isinstance(agent_team, Mapping) else None
    if not isinstance(roles, Mapping):
        return {}
    caps: dict[str, int | None] = {}
    for raw_role, allocs in roles.items():
        role_key = str(raw_role or "").strip().lower()
        if not role_key or not isinstance(allocs, list):
            continue
        if any(isinstance(a, Mapping) and a.get("quota") == "unlimited" for a in allocs):
            caps[role_key] = None
        else:
            caps[role_key] = sum(
                max(0, int(q))
                for a in allocs
                if isinstance(a, Mapping)
                and isinstance(q := a.get("quota"), int)
                and not isinstance(q, bool)
            )
    if "auditor" in caps and "watchdog" not in caps:
        caps["watchdog"] = caps["auditor"]
    return caps


def _parse_parent_effective_roles(
    parent_payload: Mapping[str, object],
) -> dict[str, list[AgentAllocation]]:
    """Parse non-Coordinator `AgentAllocation` entries from a parent `revision_<N>.json` payload."""
    agent_team = parent_payload.get("agent_team")
    raw_roles = agent_team.get("roles") if isinstance(agent_team, Mapping) else None
    if not isinstance(raw_roles, Mapping):
        return {}
    parsed: dict[str, list[AgentAllocation]] = {}
    for raw_role, raw_list in raw_roles.items():
        role_name = str(raw_role or "").strip()
        if not role_name or role_name == "Coordinator" or not isinstance(raw_list, list):
            continue
        allocs: list[AgentAllocation] = []
        for entry in raw_list:
            if not isinstance(entry, Mapping):
                continue
            with suppress(ValidationError, TypeError, ValueError):
                allocs.append(AgentAllocation.model_validate(dict(entry)))
        parsed[role_name] = allocs
    return parsed


def _is_kernel_inference_or_rsi_payload(
    parent_record: Mapping[str, object],
    parent_payload: Mapping[str, object],
) -> bool:
    """Return `True` when persisted parent workflow metadata/goal targets kernels, serving, or RSI."""
    wf_low = str(parent_record.get("workflow_name") or "").strip().lower()
    if "inference" in wf_low or "rsi" in wf_low:
        return True
    raw_kb = parent_record.get("knowledge")
    raw_sk = parent_record.get("skills")
    mounted_tokens = {
        str(entry).strip().lower()
        for seq in (raw_kb, raw_sk)
        if isinstance(seq, Sequence) and not isinstance(seq, (str, bytes))
        for entry in seq
    }
    if any("inference" in tok or "rsi" in tok for tok in mounted_tokens):
        return True
    goal = str(parent_payload.get("goal") or "")
    raw_comments = parent_payload.get("task_comments")
    comments = (
        [str(c) for c in raw_comments if isinstance(c, str)]
        if isinstance(raw_comments, list)
        else []
    )
    haystack = " ".join((goal, *comments)).lower()
    return any(keyword in haystack for keyword in KERNEL_INFERENCE_OR_RSI_KEYWORDS)


def _derive_companion_caps_from_parent(
    parent_dir: Path,
    parent_payload: Mapping[str, object],
    *,
    sidecar_workflow_name: str,
) -> dict[str, int | None]:
    """Derive effective companion sidecar role caps from parent `revision_<N>.json`."""
    effective_roles = _parse_parent_effective_roles(parent_payload)
    if not effective_roles:
        return {}
    parent_record = _read_workflow_record(parent_dir)
    raw_harness = str(
        parent_record.get("default_harness") or parent_record.get("harness") or "codex"
    ).strip()
    default_harness = canonical_harness_name(raw_harness or "codex")
    parent_wf = str(parent_record.get("workflow_name") or "").strip().lower()
    checker_required = (
        (not parent_wf)
        or parent_wf.startswith("task-")
        or parent_wf
        in (
            "rsi-default",
            "forersi-maintain",
            "sidecar-checker",
        )
    )
    avoid_opus = _is_kernel_inference_or_rsi_payload(parent_record, parent_payload)

    if sidecar_workflow_name == "sidecar-watchdog":
        wd_cap = sum(1 for a in effective_roles.get("Watchdog", ()) if a.quota != 0)
        return {"watchdog": wd_cap, "auditor": wd_cap}

    checker_allocs = derive_checker_sidecar_allocations(
        effective_roles,
        default_harness=default_harness,
        checker_required=checker_required,
        avoid_opus=avoid_opus,
    )
    if sidecar_workflow_name == "sidecar-checker":
        if any(a.quota == "unlimited" for a in checker_allocs):
            return {"checker": None}
        return {
            "checker": sum(max(0, int(a.quota)) for a in checker_allocs if isinstance(a.quota, int))
        }

    if sidecar_workflow_name == "sidecar-knowledge-live":
        raw_kb = effective_roles.get("Knowledge")
        if raw_kb is not None:
            kb_cap = sum(1 for a in raw_kb if a.quota != 0)
        else:
            has_donor = any(
                a.quota != 0
                for donor_role in (
                    "Explorer",
                    "Supervisor",
                    "Maintainer",
                    "Experimenter",
                    "Watchdog",
                )
                for a in effective_roles.get(donor_role, ())
            )
            kb_cap = 1 if has_donor else 0
        if kb_cap == 0:
            ck_cap: int | None = 0
        elif any(a.quota == "unlimited" for a in checker_allocs):
            ck_cap = None
        else:
            ck_cap = sum(max(0, int(a.quota)) for a in checker_allocs if isinstance(a.quota, int))
        return {"knowledge": kb_cap, "checker": ck_cap}

    return {}
