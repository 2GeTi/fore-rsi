# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Clean-slate `RsiDefaultWorkflow` supervising and live-evolving inner task workflows."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from time import monotonic
from typing import ClassVar, cast

from forersi.agent_runtimes.usage import (
    SessionUsageSummary,
    TokenUsage,
    collect_session_usage,
    normalize_harness_usage_map,
    read_saved_session_usage,
)
from forersi.config import WorkflowConfig
from forersi.reporting import BASELINE_ID
from forersi.sessions.manager import stop_session
from forersi.utils.paths import prune_covered_directories, write_private_text
from forersi.workflow_runtimes.base_agent import BaseAgent
from forersi.workflow_runtimes.exploration_pool import ExplorationItem
from forersi.workflow_runtimes.lead_checker_workflow import LeadCheckerPoolWorkflow
from forersi.workflow_runtimes.loader import collect_workflow_files
from forersi.workflow_runtimes.quota_recovery import (
    is_quota_auto_resume_enabled,
    quota_auto_resume_due_signature,
    spawn_detached_session_resume,
)
from forersi.workflow_runtimes.run_state import WorkflowState
from forersi.workflow_runtimes.session_monitor import (
    SessionMonitor,
    collect_target_accessible_directories,
    resolve_monitored_session_target,
)
from forersi.workflow_runtimes.subworkflows import discover_session_subworkflows
from forersi.workflow_runtimes.task_pool_workflow import decision_ledger_file_path

from . import KNOWLEDGE_BASE_DIR, PROMPTS_DIR
from .checkpoint import (
    CHECKERS_WORKGROUP_NAME,
    CHECKPOINT_FILENAME,
    SUPERVISORS_WORKGROUP_NAME,
    RsiCheckpoint,
    load_rsi_checkpoint,
    rsi_checkpoint_path,
    save_rsi_checkpoint,
)
from .supervision_loop import run_supervision_subflow
from .tools import CheckerAgent, CoordinatorAgent, SupervisorAgent

__all__ = [
    "CHECKERS_WORKGROUP_NAME",
    "CHECKPOINT_FILENAME",
    "SUPERVISORS_WORKGROUP_NAME",
    "RsiCheckpoint",
    "RsiDefaultWorkflow",
    "load_rsi_checkpoint",
    "rsi_checkpoint_path",
    "save_rsi_checkpoint",
]


class RsiDefaultWorkflow(LeadCheckerPoolWorkflow[RsiCheckpoint]):
    """Orchestrate reactive `Supervisor` workflow evolution and 2-pass blind `Checker` verification."""

    workflow_name = "rsi-default"
    prompts_dirs: ClassVar[tuple[Path, ...]] = (PROMPTS_DIR,)
    knowledge_base_dirs: ClassVar[tuple[Path, ...]] = (KNOWLEDGE_BASE_DIR,)
    agent_roles: ClassVar[Mapping[str, type[BaseAgent]]] = {
        CoordinatorAgent.role_name: CoordinatorAgent,
        SupervisorAgent.role_name: SupervisorAgent,
        CheckerAgent.role_name: CheckerAgent,
    }
    checkpoint_cls = RsiCheckpoint
    coordinator_role_cls = CoordinatorAgent
    lead_role_cls = SupervisorAgent
    checker_role_cls = CheckerAgent
    lead_workgroup_name = SUPERVISORS_WORKGROUP_NAME
    checker_workgroup_name = CHECKERS_WORKGROUP_NAME
    lead_checkpoint_field = "supervisor_name"
    session_concluded_reason = "RSI workflow session concluded."
    supports_progress_charts: ClassVar[bool] = True

    def __init__(
        self,
        config: WorkflowConfig,
        session_directory: Path,
        *,
        cache_directory: Path | None = None,
    ) -> None:
        super().__init__(config, session_directory, cache_directory=cache_directory)
        self.inner_monitor = SessionMonitor(self.session_directory.parent.resolve())
        self.lead_subflow_concluded = False
        self.last_combined_budget_refresh_at = 0.0
        self.auto_resumed_inner_quota_signatures: set[tuple[str, tuple[int, int]]] = set()

    async def run_lead_subflow(self, workspace_id: str) -> None:
        """Drive the declarative `RSI_STATE_GRAPH` supervision and blind verification loop."""
        self.lead_subflow_concluded = False
        self.lead_subflow_concluded = await run_supervision_subflow(self, workspace_id)

    async def after_lead_subflow(self) -> None:
        """Stop managed detached inner sessions on terminal conclusion and write graduation handoff."""
        if self.lead_subflow_concluded or self.task.should_stop or self.stop_requested.is_set():
            await self.stop_managed_inner_sessions()
        if not self.storage_abandoned and not self.exploration_pool.is_empty():
            self.write_upstream_graduation_handoff()

    @classmethod
    def extra_paused_checkpoint_reset(cls) -> dict[str, object]:
        """Clear `observing_candidate_id` when finalized offline."""
        return {"observing_candidate_id": None}

    def recover_interrupted_confirmation_status(self, item: ExplorationItem) -> str:
        """Restore `observing_candidate_id` back to `'experimenting'`, else `'exploring'`."""
        return (
            "experimenting"
            if self.checkpoint.observing_candidate_id == item.exploration_id
            else "exploring"
        )

    def after_checkpoint_restored(self) -> None:
        """Refresh combined outer + inner budget accounting after checkpoint restore."""
        self.refresh_combined_budget_usage()

    def extra_retire_cleanup(self) -> None:
        """Clear `observing_candidate_id` when retiring active candidates."""
        self.checkpoint.observing_candidate_id = None

    def active_workflow_source(self) -> str:
        """Return canonical workflow spec governing this RSI session."""
        return str(self.config.workflow_name)

    def baseline_workspace_path(self) -> Path | None:
        """Return `#0`'s resolved workflow snapshot directory when registered."""
        try:
            baseline = self.exploration_pool.get(BASELINE_ID)
        except FileNotFoundError:
            return None
        if baseline.code_workspace_path and Path(baseline.code_workspace_path).is_dir():
            return Path(baseline.code_workspace_path).resolve()
        return None

    def workflow_accessible_directories(self) -> tuple[Path, ...]:
        """Grant read access to managed and active inner session directories."""
        base_dirs = list(super().workflow_accessible_directories())
        output_root = self.session_directory.parent.resolve()
        for raw_inner in (
            self.checkpoint.active_inner_session or "",
            *self.checkpoint.managed_inner_sessions,
        ):
            cleaned = raw_inner.strip()
            if not cleaned:
                continue
            _, _, inner_dir = resolve_monitored_session_target(output_root, cleaned)
            if inner_dir.is_dir():
                for extra in collect_target_accessible_directories(inner_dir):
                    if extra not in base_dirs:
                        base_dirs.append(extra)
        return prune_covered_directories(base_dirs)

    def canonical_inner_session_key(self, session_ref: str | None) -> str | None:
        """Normalize `session_ref` to `<session_name>` under `output_root` or a resolved path."""
        cleaned = (session_ref or "").strip()
        if not cleaned:
            return None
        output_root = self.session_directory.parent.resolve()
        with suppress(OSError, ValueError):
            name, _, target_dir = resolve_monitored_session_target(output_root, cleaned)
            resolved = target_dir.resolve()
            if resolved == self.session_directory.resolve():
                return None
            return str(resolved) if resolved.parent != output_root else name
        return cleaned

    def bind_active_inner_session(self, session_ref: str) -> None:
        """Set `checkpoint.active_inner_session`."""
        if (canonical := self.canonical_inner_session_key(session_ref)) is not None:
            self.checkpoint.active_inner_session = canonical

    def register_managed_inner_session(self, session_ref: str, *, make_active: bool = True) -> None:
        """Register `session_ref` in `managed_inner_sessions`."""
        if (canonical := self.canonical_inner_session_key(session_ref)) is None:
            return
        if canonical not in self.checkpoint.managed_inner_sessions:
            self.checkpoint.managed_inner_sessions.append(canonical)
        if make_active:
            self.checkpoint.active_inner_session = canonical

    def record_candidate_inner_session(
        self,
        candidate_id: str | None,
        session_ref: str | None,
        *,
        register_managed: bool = False,
    ) -> None:
        """Associate `session_ref` with `candidate_id` in `checkpoint.candidate_inner_sessions`."""
        cid = (candidate_id or "").strip()
        canonical = self.canonical_inner_session_key(session_ref)
        if not cid or canonical is None:
            return
        if register_managed:
            self.register_managed_inner_session(canonical, make_active=False)
        existing = self.checkpoint.candidate_inner_sessions.setdefault(cid, [])
        if canonical not in existing:
            existing.append(canonical)

    def record_upstream_host_gaps(self, gaps: Sequence[Mapping[str, str]]) -> None:
        """Persist verified host read-only layer `file:line` gaps and update `upstream_graduation.md`."""
        existing = {
            str(e.get("host_file_line") or "").strip() for e in self.checkpoint.upstream_host_gaps
        }
        for raw_gap in gaps:
            loc = str(raw_gap.get("host_file_line") or "").strip()
            summary = str(raw_gap.get("summary") or "").strip()
            if loc and summary and loc not in existing:
                self.checkpoint.upstream_host_gaps.append(
                    {
                        "host_file_line": loc,
                        "evidence_path": str(raw_gap.get("evidence_path") or "").strip(),
                        "summary": summary,
                    }
                )
                existing.add(loc)
        self.save_checkpoint()
        self.write_upstream_graduation_handoff()

    def write_upstream_graduation_handoff(self) -> Path:
        """Publish `<session>/shared/upstream_graduation.md` for Infrastructure-layer graduation."""
        handoff_path = (self.session_directory / "shared" / "upstream_graduation.md").resolve()
        handoff_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        pool_items = self.exploration_pool.list()
        mature = [
            it
            for it in pool_items
            if it.status == "mature"
            and (it.exploration_id != BASELINE_ID or self.checkpoint.cold_start_baseline)
        ]
        baseline_dir = self.baseline_workspace_path()
        baseline_files = (
            collect_workflow_files(baseline_dir)
            if baseline_dir is not None and baseline_dir.is_dir()
            else {}
        )
        changed_labels: list[str] = []
        for item in mature:
            if not item.code_workspace_path or not Path(item.code_workspace_path).is_dir():
                continue
            cand_dir = Path(item.code_workspace_path).resolve()
            for rel_path, content in sorted(collect_workflow_files(cand_dir).items()):
                if baseline_files.get(rel_path) != content:
                    changed_labels.append(
                        f"- `#{item.exploration_id}` `{rel_path}` (`{cand_dir / rel_path}`)"
                    )

        spend = self.combined_spend_telemetry()
        lines = [
            "# Upstream Graduation Handoff",
            "",
            f"- Outer RSI session: `{self.session_directory.resolve()}`",
            f"- Decision rationale ledger: `{decision_ledger_file_path(self.session_directory)}`",
            f"- Active inner session: `{self.checkpoint.active_inner_session or 'none'}`",
            f"- Combined usage: {spend['combined_tokens']} tokens (${spend['combined_cost_usd']})",
            "",
            "## Verified Mature Delta Files",
            *(changed_labels or ["- None promoted beyond baseline #0 yet."]),
            "",
            "## Verified Host Read-Only Layer Gaps",
            *(
                [
                    f"- `{g.get('host_file_line')}`: {g.get('summary')} (`{g.get('evidence_path')}`)"
                    for g in self.checkpoint.upstream_host_gaps
                ]
                or ["- None recorded."]
            ),
        ]
        write_private_text(handoff_path, "\n".join(lines).rstrip() + "\n")
        return handoff_path

    def collect_managed_inner_usages(
        self,
    ) -> tuple[TokenUsage, dict[str, TokenUsage], dict[Path, SessionUsageSummary]]:
        """Collect `TokenUsage` totals across detached managed inner sessions."""
        if not self.checkpoint.managed_inner_sessions:
            return TokenUsage(), {}, {}
        subworkflow_dirs = {
            b.directory.resolve() for b in discover_session_subworkflows(self.session_directory)
        }
        seen: set[Path] = set()
        usage_by_dir: dict[Path, SessionUsageSummary] = {}
        extra_total = TokenUsage()
        extra_by_harness: dict[str, TokenUsage] = {}
        output_root = self.session_directory.parent.resolve()
        for ref in self.checkpoint.managed_inner_sessions:
            with suppress(OSError, ValueError):
                _, _, target_dir = resolve_monitored_session_target(output_root, ref)
                resolved = target_dir.resolve()
                if (
                    resolved == self.session_directory.resolve()
                    or resolved in subworkflow_dirs
                    or resolved in seen
                ):
                    continue
                seen.add(resolved)
                live = collect_session_usage(resolved)
                saved = read_saved_session_usage(resolved)
                chosen = (
                    saved
                    if saved is not None and saved.total.total_tokens > live.total.total_tokens
                    else live
                )
                usage_by_dir[resolved] = chosen
                extra_total = extra_total.add(chosen.total)
                for hk, hu in normalize_harness_usage_map(chosen.by_harness).items():
                    extra_by_harness[hk] = extra_by_harness.get(hk, TokenUsage()).add(hu)
        return extra_total, extra_by_harness, usage_by_dir

    def combined_spend_telemetry(self) -> dict[str, object]:
        """Return outer, managed-inner, and combined token/cost telemetry."""
        outer = self.cached_usage_summary or self.collect_usage()
        inner_total, _, _ = self.collect_managed_inner_usages()
        return {
            "outer_active_seconds": round(self.task.elapsed_seconds, 1),
            "outer_turns": outer.total.turns,
            "outer_tokens": outer.total.total_tokens,
            "outer_cost_usd": round(outer.total.cost_usd, 4),
            "managed_inner_tokens": inner_total.total_tokens,
            "managed_inner_cost_usd": round(inner_total.cost_usd, 4),
            "combined_tokens": outer.total.total_tokens + inner_total.total_tokens,
            "combined_cost_usd": round(outer.total.cost_usd + inner_total.cost_usd, 4),
        }

    def on_usage_updated(
        self,
        summary: SessionUsageSummary,
        *,
        precomputed_inner: tuple[TokenUsage, dict[str, TokenUsage]] | None = None,
    ) -> None:
        """Enforce outer `token_budget` / `cost_budget` against outer plus managed inner spend."""
        if self.shutting_down:
            return
        inner_total, inner_by_harness = (
            precomputed_inner
            if precomputed_inner is not None
            else self.collect_managed_inner_usages()[:2]
        )
        merged_by_harness = normalize_harness_usage_map(summary.by_harness)
        for hk, hu in inner_by_harness.items():
            merged_by_harness[hk] = merged_by_harness.get(hk, TokenUsage()).add(hu)
        self.task.record_usage(
            total_tokens=summary.total.total_tokens + inner_total.total_tokens,
            cost_usd=summary.total.cost_usd + inner_total.cost_usd,
            by_harness=merged_by_harness,
            priced_tokens=summary.total.priced_tokens + inner_total.priced_tokens,
            unpriced_tokens=summary.total.unpriced_tokens + inner_total.unpriced_tokens,
        )
        for hk, reason in self.task.exhausted_harness_budgets().items():
            if hk not in self.agent_scheduler.exhausted_harnesses:
                self.subflow_tasks.create_task(self.handle_harness_budget_exhausted(hk, reason))

    def refresh_combined_budget_usage(self) -> None:
        """Poll managed inner `usage.json` during zero-token monitor sleeps."""
        if self.shutting_down or not self.checkpoint.managed_inner_sessions:
            return
        now = monotonic()
        if (now - self.last_combined_budget_refresh_at) < 2.5:
            return
        self.last_combined_budget_refresh_at = now
        inner_total, inner_by_harness, _ = self.collect_managed_inner_usages()
        summary = self.cached_usage_summary or self.collect_usage()
        self.on_usage_updated(summary, precomputed_inner=(inner_total, inner_by_harness))
        if self.task.should_stop:
            self.operator_interrupt.set()
            return

        outer_auto_resume = bool(
            self.config.auto_resume_on_quota_reset
            or is_quota_auto_resume_enabled(self.session_directory)
        )
        for ref in tuple(self.checkpoint.managed_inner_sessions):
            with suppress(Exception):
                snap = self.inner_monitor.snapshot(ref)
                if snap is not None and snap.exists and snap.state == WorkflowState.RUNNING.value:
                    return
        for ref in (
            (self.checkpoint.active_inner_session,) if self.checkpoint.active_inner_session else ()
        ):
            with suppress(Exception):
                snap = self.inner_monitor.snapshot(ref)
                if snap is None or not snap.exists or snap.state != WorkflowState.STOPPED.value:
                    continue
                inner_dir = Path(snap.session_directory).resolve()
                due_sig = quota_auto_resume_due_signature(
                    inner_dir, fallback_enabled=outer_auto_resume
                )
                if (
                    due_sig is not None
                    and (snap.session_name, due_sig) not in self.auto_resumed_inner_quota_signatures
                ):
                    self.auto_resumed_inner_quota_signatures.add((snap.session_name, due_sig))
                    spawn_detached_session_resume(snap.session_name, inner_dir.parent)

    async def stop_managed_inner_sessions(self) -> None:
        """Stop still-running detached inner sessions when outer RSI concludes or stops."""
        for ref in tuple(self.checkpoint.managed_inner_sessions):
            with suppress(Exception):
                snap = self.inner_monitor.snapshot(ref)
                if snap is not None and snap.exists and snap.state == WorkflowState.RUNNING.value:
                    await stop_session(
                        snap.session_name, Path(snap.session_directory).resolve().parent
                    )

    async def ensure_supervisor_member(self, workspace_id: str) -> SupervisorAgent:
        """Ensure one live quota-eligible `SupervisorAgent` in `supervisors`."""
        return cast("SupervisorAgent", await self.ensure_lead_member(workspace_id))
