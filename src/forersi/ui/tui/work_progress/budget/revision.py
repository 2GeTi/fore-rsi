# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Pure session snapshot loading, boundary form parsing, and revision persistence for the budget modal."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from rich.text import Text

from forersi.agent_runtimes.account_profiles import (
    REMOTE_ACCOUNT_POOLS_FILENAME,
    describe_session_auth,
)
from forersi.agent_runtimes.authentication import (
    default_effort_for_harness_model,
    default_harness_allocation_model,
)
from forersi.agent_runtimes.usage.summary import SessionUsageSummary, format_usd
from forersi.config import AgentConfig, UiLanguage, WorkflowConfig
from forersi.sessions.location import owns_native_harness_storage, resolve_remote_ssh_mirror
from forersi.ui.tui.work_progress.budget.account_model import (
    HarnessAccountStatus,
    probe_harness_account_status,
    resolve_paused_quota_harnesses,
)
from forersi.ui.tui.work_progress.budget.specs import (
    ALL_HARNESS_KEYS,
    format_allocation_spec,
    parse_duration_input,
    parse_role_allocations_spec,
    parse_token_input,
    parse_usd_input,
    resolve_migrated_entry_harness_updates,
)
from forersi.ui.tui.work_progress.i18n import (
    COLOR_AMBER,
    COLOR_ROSE,
    COLOR_SKY,
    PauseDiagnostic,
    display_harness_badge,
)
from forersi.ui.tui.work_progress.session.pause_recovery import sync_task_store_usage
from forersi.ui.tui.work_progress.session.team_snapshot import QuotaNoticeSnapshot
from forersi.utils.paths import read_json_object
from forersi.workflow_runtimes.exploration_pool.task import (
    HarnessBudget,
    Task,
    TaskRevision,
    TaskSubmission,
)
from forersi.workflow_runtimes.handoffs.quota_recovery import (
    effective_quota_auto_resume_enabled,
    read_saved_paused_at_epoch,
    spawn_detached_host_guardian,
    spawn_detached_quota_resume_watcher,
    stop_detached_recovery_helpers,
)
from forersi.workflow_runtimes.monitoring.budget_pacing import (
    EffectiveSessionBudgetSnapshot,
    collect_richer_session_usage,
    resolve_effective_session_budget_and_usage,
)
from forersi.workflow_runtimes.runtime.agent_scheduler import AgentAllocation
from forersi.workflow_runtimes.runtime.operator_pause import (
    read_operator_pause_state,
    write_operator_pause_state,
)
from forersi.workflow_runtimes.runtime.session_records import (
    runtime_directory,
    update_session_record_fields,
)
from forersi.workflow_runtimes.runtime.subworkflows import (
    resolve_enclosing_parent_session_dir,
    resolve_root_owning_session_dir,
)
from forersi.workflow_runtimes.types import WorkflowState

__all__ = [
    "BackendPresetKind",
    "BackendPresetSpec",
    "BudgetFormInput",
    "BudgetSessionSnapshot",
    "BudgetStorageMode",
    "ParsedBudgetRevision",
    "format_pause_after_hint",
    "format_pause_banner",
    "load_budget_session_snapshot",
    "parse_budget_form_submission",
    "persist_budget_modal_revision",
    "probe_all_harness_statuses",
    "read_remote_pools_mtime_ns",
    "resolve_backend_preset",
]

type BudgetStorageMode = Literal["local", "remote_ssh", "offline_snapshot"]
type BackendPresetKind = Literal["switch_agy", "switch_codex", "switch_claude"]


@dataclass(frozen=True, slots=True)
class BudgetSessionSnapshot:
    """Immutable session context parsed once when `BudgetHarnessModal` opens."""

    session_directory: Path
    root_session_directory: Path
    alternate_session_directory: Path | None
    output_dir: Path
    language: UiLanguage
    storage_mode: BudgetStorageMode
    remote_ssh_target: str | None
    default_harness: str
    stop_reason: str | None
    latest_revision: TaskRevision | None
    usage_summary: SessionUsageSummary
    effective_usage_summary: SessionUsageSummary
    effective_elapsed_seconds: float
    is_coupled_session: bool
    initial_auto_resume_on_quota: bool
    initial_pause_at_cost_usd: float | None
    initial_pause_after_input: str
    initial_expanded_key_harnesses: frozenset[str]

    @property
    def is_zh(self) -> bool:
        return self.language == "zh"

    @property
    def owns_local_storage(self) -> bool:
        return self.storage_mode == "local"

    @property
    def is_remote_ssh(self) -> bool:
        return self.storage_mode == "remote_ssh"

    @property
    def shows_live_pool(self) -> bool:
        return self.storage_mode in ("local", "remote_ssh")

    @property
    def effective_spent_usd(self) -> float:
        return self.effective_usage_summary.total.cost_usd

    @property
    def role_keys(self) -> tuple[str, ...]:
        if self.latest_revision is None:
            return ()
        return tuple(self.latest_revision.task_submission.agent_team.roles.keys())

    @property
    def initial_caps_expanded(self) -> bool:
        return bool(
            self.latest_revision is not None
            and self.latest_revision.task_submission.constraints.harness_budgets
        )


@dataclass(frozen=True, slots=True)
class BackendPresetSpec:
    """Typed model and reasoning-effort parameters for a one-click backend preset."""

    harness_alias: str
    lead_model: str
    pool_model: str
    lead_effort: str | None = None
    pool_effort: str | None = None


@dataclass(frozen=True, slots=True)
class BudgetFormInput:
    """Raw editable text values collected once from the modal form before boundary parsing."""

    time_budget_raw: str
    cost_budget_raw: str
    token_budget_raw: str
    pause_after_cost_raw: str
    harness_caps_raw: Mapping[str, tuple[str, str]]
    role_specs_raw: Mapping[str, str]
    auto_resume_on_quota: bool


@dataclass(frozen=True, slots=True)
class ParsedBudgetRevision:
    """Validated, ready-to-persist budget revision produced by `parse_budget_form_submission`."""

    updated_submission: TaskSubmission
    record_updates: dict[str, object]
    pause_after_changed: bool
    pause_after_delta_usd: float | None


def load_budget_session_snapshot(
    *,
    session_directory: Path,
    output_dir: Path,
    language: UiLanguage,
    usage_summary: SessionUsageSummary,
    root_session_directory: Path | None = None,
    child_session_directories: Sequence[Path] = (),
    fallback_auto_resume: bool = False,
    effective_budget: EffectiveSessionBudgetSnapshot | None = None,
) -> BudgetSessionSnapshot:
    """Read session metadata, task revision, budgets, and storage ownership once at modal entry."""
    resolved_session = resolve_root_owning_session_dir(session_directory)
    resolved_root = resolve_root_owning_session_dir(root_session_directory or resolved_session)
    resolved_children = tuple(
        resolved_child
        for path in child_session_directories
        if resolve_enclosing_parent_session_dir(resolved_child := path.resolve()) is None
    )
    alternate = _resolve_alternate_session(resolved_session, resolved_root, resolved_children)

    task_store = Task(resolved_session, auto_start_clock=False)
    resolved_budget = (
        effective_budget
        if effective_budget is not None
        else resolve_effective_session_budget_and_usage(
            resolved_session,
            own_usage=usage_summary,
            active_seconds=task_store.elapsed_seconds,
        )
    )
    effective_usage = (
        resolved_budget.combined_usage if resolved_budget.is_coupled else usage_summary
    )
    effective_elapsed = (
        resolved_budget.effective_elapsed_seconds
        if resolved_budget.is_coupled
        else task_store.elapsed_seconds
    )

    initial_pause_at_cost = read_operator_pause_state(resolved_session).pause_at_cost_usd
    workflow_record = _read_workflow_record(resolved_session)
    remote_ssh_target = _resolve_remote_ssh_target(resolved_session, resolved_root)
    if remote_ssh_target is not None:
        storage_mode: BudgetStorageMode = "remote_ssh"
    elif owns_native_harness_storage(resolved_session):
        storage_mode = "local"
    else:
        storage_mode = "offline_snapshot"

    expanded_keys = (
        frozenset(
            hk
            for hk in ALL_HARNESS_KEYS
            if describe_session_auth(hk, resolved_session).mode == "api_key"
        )
        if storage_mode == "local"
        else frozenset()
    )
    return BudgetSessionSnapshot(
        session_directory=resolved_session,
        root_session_directory=resolved_root,
        alternate_session_directory=alternate,
        output_dir=output_dir,
        language=language,
        storage_mode=storage_mode,
        remote_ssh_target=remote_ssh_target,
        default_harness=str(workflow_record.get("harness") or AgentConfig.harness),
        stop_reason=str(workflow_record.get("stop_reason") or "").strip() or None,
        latest_revision=task_store.current_task,
        usage_summary=usage_summary,
        effective_usage_summary=effective_usage,
        effective_elapsed_seconds=effective_elapsed,
        is_coupled_session=resolved_budget.is_coupled,
        initial_auto_resume_on_quota=effective_quota_auto_resume_enabled(
            resolved_session,
            fallback_enabled=fallback_auto_resume,
        ),
        initial_pause_at_cost_usd=initial_pause_at_cost,
        initial_pause_after_input=_format_initial_pause_after_input(
            initial_pause_at_cost,
            effective_usage.total.cost_usd,
        ),
        initial_expanded_key_harnesses=expanded_keys,
    )


def probe_all_harness_statuses(
    snapshot: BudgetSessionSnapshot,
    *,
    quota_notices: Sequence[QuotaNoticeSnapshot],
    pause_diag: PauseDiagnostic | None,
    refresh_stop_reason: bool = False,
) -> dict[str, HarnessAccountStatus]:
    """Probe account and pool statuses for every backend harness using one shared implementation."""
    recorded_pool_counts = _read_recorded_pool_counts(snapshot.session_directory)
    paused_harnesses: set[str] = set()
    if snapshot.owns_local_storage:
        stop_reason = (
            str(_read_workflow_record(snapshot.session_directory).get("stop_reason") or "").strip()
            or None
            if refresh_stop_reason
            else snapshot.stop_reason
        )
        paused_harnesses = resolve_paused_quota_harnesses(
            pause_diag=pause_diag,
            session_directory=snapshot.session_directory,
            paused_at=read_saved_paused_at_epoch(snapshot.session_directory),
            latest_revision=snapshot.latest_revision,
            default_harness=snapshot.default_harness,
            stop_reason=stop_reason,
        )
    notice_by_harness = {notice.harness: notice for notice in quota_notices}
    return {
        harness_key: probe_harness_account_status(
            harness_key,
            is_zh=snapshot.is_zh,
            quota_notice=notice_by_harness.get(harness_key),
            pause_diag=pause_diag,
            paused_on_quota=(harness_key in paused_harnesses),
            session_directory=snapshot.session_directory,
            remote_ssh=snapshot.is_remote_ssh,
            owns_local_storage=snapshot.owns_local_storage,
            recorded_pool_count=recorded_pool_counts.get(harness_key, 0),
        )
        for harness_key in ALL_HARNESS_KEYS
    }


def read_remote_pools_mtime_ns(root_session_directory: Path, session_directory: Path) -> int:
    """Return the latest mtime_ns for `remote_account_pools.json` across root and viewed sessions."""
    for candidate_dir in (root_session_directory, session_directory):
        snap_file = candidate_dir / WorkflowConfig.RUNTIME_DIR_NAME / REMOTE_ACCOUNT_POOLS_FILENAME
        with suppress(OSError):
            return snap_file.stat().st_mtime_ns
    return 0


def format_pause_banner(pause_diag: PauseDiagnostic | None, *, is_zh: bool) -> Text | None:
    """Build the styled fault, deadline, budget, or spend-pause banner `Text`, or `None`."""
    if pause_diag is None or pause_diag.kind not in ("fault", "deadline", "budget", "spend_pause"):
        return None
    banner_color = (
        COLOR_ROSE
        if pause_diag.kind == "fault"
        else (COLOR_SKY if pause_diag.kind == "spend_pause" else COLOR_AMBER)
    )
    banner = Text()
    if pause_diag.kind == "fault" and pause_diag.detail:
        banner.append(f"! {pause_diag.title}", style=f"bold {banner_color}")
        detail_text = pause_diag.detail.strip()
        if is_zh and detail_text.startswith(("异常原因：", "异常原因:")):
            detail_text = detail_text[5:].strip()
        if detail_text and detail_text.rstrip(".。") != pause_diag.title.rstrip(".。"):
            banner.append(f"{'：' if is_zh else ': '}{detail_text}")
    else:
        headline = pause_diag.short_masthead or pause_diag.title
        banner.append(f"{pause_diag.glyph} {headline}", style=f"bold {banner_color}")
    return banner


def format_pause_after_hint(raw_value: str, snapshot: BudgetSessionSnapshot) -> str:
    """Build a 1-line preview of the one-shot `--pause-after-cost` watermark without mutating budgets."""
    is_zh = snapshot.is_zh
    cleaned = raw_value.strip()
    scope_zh = "当前内外合并累计" if snapshot.is_coupled_session else "当前累计"
    scope_en = "combined now" if snapshot.is_coupled_session else "now"
    now_str = format_usd(snapshot.effective_spent_usd)
    if (
        cleaned == snapshot.initial_pause_after_input
        and snapshot.initial_pause_at_cost_usd is not None
    ):
        target_str = format_usd(snapshot.initial_pause_at_cost_usd)
        return (
            f"单次生效：{scope_zh} {now_str}，达 {target_str} 时自动暂停并清零（对场内智能体完全不可见）"
            if is_zh
            else f"One-shot: {scope_en} {now_str}, pauses and clears at {target_str} total (hidden from agents)"
        )
    try:
        delta = parse_usd_input(cleaned)
    except ValueError:
        return (
            "请输入正数美元金额，或留空表示不自动暂停"
            if is_zh
            else "Enter a positive USD amount, or leave blank to disable"
        )
    if delta is None:
        return (
            "单次生效：仅宿主运行时花满自动暂停复盘，不改总预算且对智能体完全不可见"
            if is_zh
            else "One-shot host pause for review; leaves total budgets unchanged and hidden from agents"
        )
    target_str = format_usd(snapshot.effective_spent_usd + delta)
    delta_str = format_usd(delta)
    return (
        f"单次生效：{scope_zh} {now_str}，再花 {delta_str} 后于 {target_str} 自动暂停并清零（对智能体不可见）"
        if is_zh
        else f"One-shot: {scope_en} {now_str}, pauses and clears after +{delta_str} at {target_str} total (hidden from agents)"
    )


def resolve_backend_preset(
    preset_kind: BackendPresetKind,
    *,
    session_directory: Path,
) -> BackendPresetSpec:
    """Resolve one-click backend preset models and default reasoning efforts."""
    if preset_kind == "switch_agy":
        agy_model = default_harness_allocation_model(
            "antigravity",
            session_directory=session_directory,
        )
        agy_effort = default_effort_for_harness_model(
            "antigravity",
            agy_model,
            session_directory=session_directory,
        )
        return BackendPresetSpec("antigravity", agy_model, agy_model, agy_effort, agy_effort)
    if preset_kind == "switch_codex":
        return BackendPresetSpec("codex", "gpt-5.4", "gpt-5.4")
    return BackendPresetSpec("claude", "claude-opus-4-6", "claude-sonnet-4-6")


def parse_budget_form_submission(
    form: BudgetFormInput,
    snapshot: BudgetSessionSnapshot,
    *,
    workflow_state: WorkflowState | None,
) -> ParsedBudgetRevision:
    """Parse raw budget form strings once at the boundary into a validated `ParsedBudgetRevision`."""
    if snapshot.latest_revision is None:
        raise ValueError("Cannot save budget changes before a task revision exists.")

    new_time = parse_duration_input(form.time_budget_raw)
    new_cost = parse_usd_input(form.cost_budget_raw)
    new_tokens = parse_token_input(form.token_budget_raw)
    pause_after_changed = form.pause_after_cost_raw.strip() != snapshot.initial_pause_after_input
    new_pause_after = parse_usd_input(form.pause_after_cost_raw) if pause_after_changed else None

    new_harness_budgets: dict[str, HarnessBudget] = {}
    for harness_key in ALL_HARNESS_KEYS:
        cost_raw, token_raw = form.harness_caps_raw.get(harness_key, ("", ""))
        harness_cost = parse_usd_input(cost_raw)
        harness_tokens = parse_token_input(token_raw)
        if harness_cost is not None or harness_tokens is not None:
            new_harness_budgets[display_harness_badge(harness_key)] = HarnessBudget(
                token_budget=harness_tokens,
                cost_budget=harness_cost,
            )

    submission = snapshot.latest_revision.task_submission
    new_roles: dict[str, list[AgentAllocation]] = {}
    for role_name in snapshot.role_keys:
        prior = submission.agent_team.roles[role_name]
        raw_spec = form.role_specs_raw.get(role_name, "")
        unchanged_zero_role = bool(
            prior
            and all(allocation.quota == 0 for allocation in prior)
            and raw_spec.strip()
            == format_allocation_spec(prior, default_harness=snapshot.default_harness)
        )
        if unchanged_zero_role:
            new_roles[role_name] = list(prior)
        else:
            new_roles[role_name] = parse_role_allocations_spec(
                raw_spec,
                default_harness=snapshot.default_harness,
                prior_allocations=prior,
                session_directory=snapshot.session_directory,
            )
    updated_constraints = submission.constraints.model_copy(
        update={
            "time_budget": new_time,
            "cost_budget": new_cost,
            "token_budget": new_tokens,
            "harness_budgets": new_harness_budgets,
            "auto_resume_on_quota_reset": form.auto_resume_on_quota,
        }
    )
    updated_submission = submission.model_copy(
        update={
            "constraints": updated_constraints,
            "agent_team": submission.agent_team.model_copy(update={"roles": new_roles}),
        }
    )
    record_updates: dict[str, object] = {
        "auto_resume_on_quota_reset": form.auto_resume_on_quota,
        "auto_resume_configured": True,
        **resolve_migrated_entry_harness_updates(
            new_roles,
            default_harness=snapshot.default_harness,
            is_running=(workflow_state == WorkflowState.RUNNING),
        ),
    }
    return ParsedBudgetRevision(
        updated_submission=updated_submission,
        record_updates=record_updates,
        pause_after_changed=pause_after_changed,
        pause_after_delta_usd=new_pause_after,
    )


def persist_budget_modal_revision(
    parsed: ParsedBudgetRevision,
    snapshot: BudgetSessionSnapshot,
    *,
    workflow_state: WorkflowState | None,
    resume_after: bool,
    pause_diag: PauseDiagnostic | None,
) -> TaskRevision:
    """Sync usage, atomically merge/publish `parsed.updated_submission`, and update sidecars.

    Commit flow:
        load fresh Task & richer usage --> sync_task_store_usage
        --> publish_task(allow_clear_stop=True, expected_revision_number=..., merge_on_concurrent=...)
            [under .task-revision.lock: preserve external goal/stop/cadence updates or raise on field conflict]
        --> update workflow.json fields against merged roles/auto-resume
        --> [pause_after_changed] update operator_pause.json against fresh combined spend
        --> [local storage] spawn/stop detached host guardian or quota-resume watcher
    """
    session_dir = snapshot.session_directory
    fresh_task = Task(session_dir, auto_start_clock=False)
    fresh_usage = collect_richer_session_usage(session_dir)
    sync_task_store_usage(fresh_task, fresh_usage)
    expected_rev = (
        snapshot.latest_revision.revision_number if snapshot.latest_revision is not None else None
    )
    revision = fresh_task.publish_task(
        parsed.updated_submission,
        allow_clear_stop=True,
        expected_revision_number=expected_rev,
        merge_on_concurrent=(
            (lambda current: _merge_concurrent_budget_revision(current, parsed, snapshot))
            if expected_rev is not None
            else None
        ),
    )
    merged_auto_resume = bool(revision.task_submission.constraints.auto_resume_on_quota_reset)
    record_updates: dict[str, object] = {
        **parsed.record_updates,
        "auto_resume_on_quota_reset": merged_auto_resume,
        **resolve_migrated_entry_harness_updates(
            revision.task_submission.agent_team.roles,
            default_harness=snapshot.default_harness,
            is_running=(workflow_state == WorkflowState.RUNNING),
        ),
    }
    update_session_record_fields(
        session_dir,
        record_updates,
        output_dir=snapshot.output_dir,
    )
    if parsed.pause_after_changed:
        armed_while_paused = workflow_state != WorkflowState.RUNNING
        if parsed.pause_after_delta_usd is None:
            write_operator_pause_state(
                session_dir,
                pause_at_cost_usd=None,
                armed_for_next_resume=False,
                preserve_triggered=(not resume_after),
            )
        else:
            effective_spent = resolve_effective_session_budget_and_usage(
                session_dir,
                own_usage=fresh_usage,
            ).combined_usage.total.cost_usd
            write_operator_pause_state(
                session_dir,
                pause_at_cost_usd=round(
                    max(0.0, effective_spent) + parsed.pause_after_delta_usd, 6
                ),
                armed_for_next_resume=armed_while_paused,
                preserve_triggered=(not resume_after),
            )
    if snapshot.owns_local_storage:
        if merged_auto_resume:
            if workflow_state == WorkflowState.RUNNING:
                spawn_detached_host_guardian(session_dir.name, session_dir)
            elif not resume_after and pause_diag is not None and pause_diag.kind == "quota":
                spawn_detached_quota_resume_watcher(session_dir.name, session_dir)
        else:
            stop_detached_recovery_helpers(session_dir)
    return revision


def _merge_concurrent_budget_revision(
    current: TaskRevision,
    parsed: ParsedBudgetRevision,
    snapshot: BudgetSessionSnapshot,
) -> TaskSubmission:
    """Three-way merge modal-only edits onto a concurrently published `TaskRevision` or raise on conflict."""
    if snapshot.latest_revision is None:
        return parsed.updated_submission
    base_sub = snapshot.latest_revision.task_submission
    local_sub = parsed.updated_submission
    cur_sub = current.task_submission

    conflicts: list[str] = []
    constraint_updates: dict[str, object] = {}

    for field_name in ("time_budget", "cost_budget", "token_budget"):
        base_val = getattr(base_sub.constraints, field_name)
        local_val = getattr(local_sub.constraints, field_name)
        cur_val = getattr(cur_sub.constraints, field_name)
        if local_val != base_val:
            if cur_val in (base_val, local_val):
                constraint_updates[field_name] = local_val
            else:
                conflicts.append(field_name)

    base_auto = bool(snapshot.initial_auto_resume_on_quota)
    local_auto = bool(local_sub.constraints.auto_resume_on_quota_reset)
    cur_auto = cur_sub.constraints.auto_resume_on_quota_reset
    if local_auto != base_auto:
        if cur_auto is None or bool(cur_auto) == base_auto or bool(cur_auto) == local_auto:
            constraint_updates["auto_resume_on_quota_reset"] = local_auto
        else:
            conflicts.append("auto_resume_on_quota_reset")

    base_hb = base_sub.constraints.normalized_harness_budgets()
    local_hb = local_sub.constraints.normalized_harness_budgets()
    cur_hb = cur_sub.constraints.normalized_harness_budgets()
    if local_hb != base_hb:
        if cur_hb in (base_hb, local_hb):
            constraint_updates["harness_budgets"] = local_sub.constraints.harness_budgets
        else:
            conflicts.append("harness_budgets")

    merged_roles: dict[str, list[AgentAllocation]] = {
        role_name: list(allocs) for role_name, allocs in cur_sub.agent_team.roles.items()
    }
    roles_changed = False
    for role_name in snapshot.role_keys:
        base_allocs = base_sub.agent_team.roles[role_name]
        local_allocs = local_sub.agent_team.roles[role_name]
        cur_allocs = cur_sub.agent_team.roles.get(role_name)
        if local_allocs != base_allocs:
            if cur_allocs in (base_allocs, local_allocs):
                merged_roles[role_name] = list(local_allocs)
                roles_changed = True
            else:
                conflicts.append(f"role:{role_name}")

    if conflicts:
        joined = ", ".join(conflicts)
        base_rev = snapshot.latest_revision.revision_number
        if snapshot.is_zh:
            raise ValueError(
                f"并发修订冲突：打开弹窗期间外部已发布第 {current.revision_number} 版"
                f"（原第 {base_rev} 版）并修改了 {joined}，请关闭并重开弹窗刷新后再保存。"
            )
        raise ValueError(
            f"Concurrent revision conflict: revision advanced from r{base_rev} to "
            f"r{current.revision_number} and modified {joined}. Close and reopen the modal to retry."
        )

    updates: dict[str, object] = {}
    if constraint_updates:
        updates["constraints"] = cur_sub.constraints.model_copy(update=constraint_updates)
    if roles_changed:
        updates["agent_team"] = cur_sub.agent_team.model_copy(update={"roles": merged_roles})
    return cur_sub.model_copy(update=updates) if updates else cur_sub


def _read_workflow_record(session_directory: Path) -> dict[str, object]:
    return (
        read_json_object(
            runtime_directory(session_directory) / WorkflowConfig.SESSION_RECORD_NAME
        )
        or {}
    )


def _read_recorded_pool_counts(session_directory: Path) -> dict[str, int]:
    states = read_json_object(runtime_directory(session_directory) / "agent_states.json") or {}
    raw_pools = states.get("oauth_pools")
    if not isinstance(raw_pools, dict):
        return {}
    counts: dict[str, int] = {}
    for harness_key, entry in raw_pools.items():
        if isinstance(harness_key, str) and isinstance(entry, dict):
            raw_count = entry.get("enabled_count")
            if isinstance(raw_count, int) and not isinstance(raw_count, bool) and raw_count > 0:
                counts[harness_key] = raw_count
    return counts


def _resolve_remote_ssh_target(session_directory: Path, root_session_directory: Path) -> str | None:
    for directory in (session_directory, root_session_directory):
        target, _ = resolve_remote_ssh_mirror(directory)
        if target is not None:
            return target
    return None


def _resolve_alternate_session(
    session_directory: Path,
    root_session_directory: Path,
    child_session_directories: Sequence[Path],
) -> Path | None:
    if session_directory != root_session_directory:
        return root_session_directory
    for child_directory in child_session_directories:
        if child_directory != session_directory and child_directory.is_dir():
            return child_directory
    return None


def _format_initial_pause_after_input(
    initial_pause_at_cost_usd: float | None,
    effective_spent_usd: float,
) -> str:
    if initial_pause_at_cost_usd is None:
        return ""
    remaining = round(max(0.0, initial_pause_at_cost_usd - effective_spent_usd), 2)
    return f"{remaining:g}" if remaining > 0.0 else ""
