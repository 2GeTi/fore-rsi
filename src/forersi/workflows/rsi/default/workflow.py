# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Built-in `rsi-default` workflow for supervising and evolving ForeRSI task workflows (`Coordinator`, `Supervisor`, `Checker`)."""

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
from forersi.workflow_runtimes.knowledge_base import KNOWLEDGE_BASE_DIR_NAME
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
    SessionSnapshot,
    collect_target_accessible_directories,
    resolve_monitored_session_target,
)
from forersi.workflow_runtimes.subworkflows import discover_session_subworkflows
from forersi.workflow_runtimes.task_pool_workflow import decision_ledger_file_path

from . import KNOWLEDGE_BASE_DIR, PROMPTS_DIR
from .agents import CheckerAgent, CoordinatorAgent, SupervisorAgent
from .checkpoint import (
    CHECKERS_WORKGROUP_NAME,
    CHECKPOINT_FILENAME,
    SUPERVISORS_WORKGROUP_NAME,
    RsiCheckpoint,
    load_rsi_checkpoint,
    rsi_checkpoint_path,
    save_rsi_checkpoint,
)
from .inner_active_work import InnerSessionActiveWorkSync
from .inner_sessions import (
    OuterAttemptOverlapState,
    OuterOverlapLedger,
    active_candidate_id_for_snapshot,
)
from .inner_sessions import canonical_inner_session_key as resolve_canonical_inner_session_key
from .inner_sessions import (
    match_candidate_id_for_workflow_path as resolve_candidate_id_for_workflow_path,
)
from .subflows import run_supervision_subflow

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
    """Orchestrate 2-step reactive `Supervisor` workflow evolution and 2-pass blind `Checker` verification."""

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
        """Initialize shared session stores and reactive `SessionMonitor`."""
        super().__init__(config, session_directory, cache_directory=cache_directory)
        self.inner_monitor = SessionMonitor(self.session_directory.parent.resolve())
        self.lead_subflow_concluded = False
        self.last_combined_budget_refresh_at = 0.0
        self.auto_resumed_inner_quota_signatures: set[tuple[str, tuple[int, int]]] = set()
        self.overlap_ledger = OuterOverlapLedger(
            session_directory=self.session_directory,
            workspaces_directory=self.workspaces_directory,
            exploration_pool=self.exploration_pool,
            inner_monitor=self.inner_monitor,
        )
        self.inner_active_work = InnerSessionActiveWorkSync(self.overlap_ledger)

    async def run_lead_subflow(self, workspace_id: str) -> None:
        """Drive the reactive `Supervisor` + blind `Checker` workflow evolution loop."""
        self.lead_subflow_concluded = False
        self.lead_subflow_concluded = await run_supervision_subflow(self, workspace_id)

    def workflow_accessible_directories(self) -> tuple[Path, ...]:
        """Include managed and active inner sessions so outer roles can inspect external inner roots."""
        base_dirs = list(super().workflow_accessible_directories())
        output_root = self.session_directory.parent.resolve()
        inner_refs = (
            self.checkpoint.active_inner_session or "",
            *self.checkpoint.managed_inner_sessions,
        )
        for raw_inner in inner_refs:
            cleaned = raw_inner.strip()
            if not cleaned:
                continue
            _, _, inner_directory = resolve_monitored_session_target(output_root, cleaned)
            if inner_directory.is_dir():
                for inner_dir in collect_target_accessible_directories(inner_directory):
                    if inner_dir not in base_dirs:
                        base_dirs.append(inner_dir)
        return prune_covered_directories(base_dirs)

    async def after_lead_subflow(self) -> None:
        """Stop still-running detached inner sessions when the outer RSI session stops or concludes.

        When the outer RSI session pauses temporarily on a rolling provider/model quota window
        (`lead_subflow_concluded=False`, `task.should_stop=False`, `stop_requested=False`), leave
        managed detached inner sessions running uninterrupted on their own quotas.
        """
        if self.lead_subflow_concluded or self.task.should_stop or self.stop_requested.is_set():
            await self.stop_managed_inner_sessions()
        if not self.storage_abandoned:
            self.sync_candidate_inner_active_work(notify=False)
            if not self.exploration_pool.is_empty():
                self.write_upstream_graduation_handoff()

    @classmethod
    def extra_paused_checkpoint_reset(cls) -> dict[str, object]:
        """Clear `observing_candidate_id` when a paused RSI session is finalized offline."""
        return {"observing_candidate_id": None}

    def recover_interrupted_confirmation_status(self, item: ExplorationItem) -> str:
        """Restore `observing_candidate_id` back to `'experimenting'`, otherwise `'exploring'`."""
        return (
            "experimenting"
            if self.checkpoint.observing_candidate_id == item.exploration_id
            else "exploring"
        )

    def after_checkpoint_restored(self) -> None:
        """Re-bind managed inner sessions and enforce combined budgets after restore."""
        self.sync_inner_session_candidate_bindings()
        self.refresh_combined_budget_usage()

    def extra_retire_cleanup(self) -> None:
        """Clear `observing_candidate_id` when retiring unfinished workflow candidates."""
        self.checkpoint.observing_candidate_id = None

    def active_workflow_source(self) -> str:
        """Return the canonical workflow spec governing this RSI workflow session."""
        return str(self.config.workflow_name)

    def baseline_workspace_path(self) -> Path | None:
        """Return `#0`'s resolved workflow snapshot directory when registered, else `None`."""
        try:
            baseline_item = self.exploration_pool.get(BASELINE_ID)
        except FileNotFoundError:
            return None
        if baseline_item.code_workspace_path and Path(baseline_item.code_workspace_path).is_dir():
            return Path(baseline_item.code_workspace_path).resolve()
        return None

    # ------------------------------------------------------------------
    # Managed detached inner-session tracking and combined budget accounting
    # ------------------------------------------------------------------

    def canonical_inner_session_key(self, session_ref: str | None) -> str | None:
        """Return canonical inner-session key (`session_name` under `output_root`, else resolved path)."""
        return resolve_canonical_inner_session_key(self.session_directory, session_ref)

    def bind_active_inner_session(self, session_ref: str) -> None:
        """Set `active_inner_session` in memory so `SessionMonitor` tracks it."""
        if (canonical := self.canonical_inner_session_key(session_ref)) is not None:
            self.checkpoint.active_inner_session = canonical

    def register_managed_inner_session(self, session_ref: str, *, make_active: bool = True) -> None:
        """Record a detached inner session started or switched by this outer evolution session."""
        if (canonical := self.canonical_inner_session_key(session_ref)) is None:
            return
        is_new = canonical not in self.checkpoint.managed_inner_sessions
        if is_new:
            self.checkpoint.managed_inner_sessions.append(canonical)
        if make_active:
            self.checkpoint.active_inner_session = canonical
        if is_new:
            self.sync_candidate_inner_active_work(notify=False)

    def record_upstream_host_gaps(self, gaps: Sequence[Mapping[str, str]]) -> None:
        """Persist verified host read-only layer `file:line` gaps and refresh `upstream_graduation.md`."""
        existing = {
            str(e.get("host_file_line") or "").strip() for e in self.checkpoint.upstream_host_gaps
        }
        changed = False
        for raw_gap in gaps:
            host_loc = str(raw_gap.get("host_file_line") or "").strip()
            summary = str(raw_gap.get("summary") or "").strip()
            if host_loc and summary and host_loc not in existing:
                self.checkpoint.upstream_host_gaps.append(
                    {
                        "host_file_line": host_loc,
                        "evidence_path": str(raw_gap.get("evidence_path") or "").strip(),
                        "summary": summary,
                    }
                )
                existing.add(host_loc)
                changed = True
        if changed:
            self.save_checkpoint()
        self.write_upstream_graduation_handoff()

    def write_upstream_graduation_handoff(self) -> Path:
        """Publish structured `<session>/shared/upstream_graduation.md` for Infrastructure-layer `--reference` absorption."""
        handoff_path = (self.session_directory / "shared" / "upstream_graduation.md").resolve()
        handoff_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        pool_items = self.exploration_pool.list()
        mature_candidates = [
            item
            for item in pool_items
            if item.status == "mature"
            and (item.exploration_id != BASELINE_ID or self.checkpoint.cold_start_baseline)
        ]
        retired_candidates = [
            item
            for item in pool_items
            if item.exploration_id != BASELINE_ID and item.status == "retired"
        ]
        baseline_dir = self.baseline_workspace_path()
        baseline_files = (
            collect_workflow_files(baseline_dir)
            if baseline_dir is not None and baseline_dir.is_dir()
            else {}
        )
        runtime_fixes: list[str] = []
        prompt_upgrades: list[str] = []
        kb_promotions: list[str] = []
        for item in mature_candidates:
            if not item.code_workspace_path or not Path(item.code_workspace_path).is_dir():
                continue
            cand_dir = Path(item.code_workspace_path).resolve()
            for rel_path, content in sorted(collect_workflow_files(cand_dir).items()):
                if baseline_files.get(rel_path) == content:
                    continue
                label = f"`#{item.exploration_id}` `{rel_path}` (`{cand_dir / rel_path}`)"
                if rel_path.startswith(f"{KNOWLEDGE_BASE_DIR_NAME}/"):
                    kb_promotions.append(label)
                elif rel_path.endswith(".j2"):
                    prompt_upgrades.append(label)
                elif rel_path.endswith(".py"):
                    runtime_fixes.append(label)
        session_kb_dir = self.session_directory / KNOWLEDGE_BASE_DIR_NAME
        if session_kb_dir.is_dir():
            for md_file in sorted(session_kb_dir.rglob("*.md")):
                if md_file.is_file() and md_file.name != "index.md":
                    rel_kb = md_file.relative_to(self.session_directory).as_posix()
                    kb_promotions.append(f"session `{rel_kb}` (`{md_file.resolve()}`)")

        spend = self.combined_spend_telemetry()
        inner_snap = self.inner_monitor.snapshot(self.checkpoint.active_inner_session)
        lines = [
            "# Upstream Graduation Handoff",
            "",
            f"- Outer RSI session: `{self.session_directory.resolve()}`",
            f"- Decision rationale ledger: `{decision_ledger_file_path(self.session_directory)}`",
            f"- Active inner session: `{self.checkpoint.active_inner_session or 'none'}`",
        ]
        if baseline_dir is not None:
            lines.append(f"- Baseline workflow (`#0`): `{baseline_dir.resolve()}`")
        if self.checkpoint.managed_inner_sessions:
            managed = ", ".join(f"`{ref}`" for ref in self.checkpoint.managed_inner_sessions)
            lines.append(f"- Managed inner sessions: {managed}")
        lines.extend(
            [
                "",
                "## Measured Velocity Summary",
                "",
                f"- Mature workflow candidates: {len(mature_candidates)} (retired: {len(retired_candidates)})",
                f"- Outer active runtime: {spend['outer_active_seconds']}s | combined tokens: {spend['combined_tokens']} | combined cost: ${spend['combined_cost_usd']}",
            ]
        )
        if inner_snap is not None and inner_snap.exists:
            lines.append(
                f"- Inner session `{inner_snap.session_name}` (`{inner_snap.state}`): "
                f"settled={inner_snap.settled_items}, mature={inner_snap.mature_items}, failed={inner_snap.failed_attempts}"
            )
        for title, items, empty_msg in (
            ("## Runtime Fixes", runtime_fixes, "- None recorded in mature candidates yet."),
            (
                "## Workflow Prompt Upgrades",
                prompt_upgrades,
                "- None recorded in mature candidates yet.",
            ),
            ("## Knowledge Base Promotions", kb_promotions, "- None recorded yet."),
        ):
            lines.extend(
                ["", title, "", *([f"- {e}" for e in items[:20]] if items else [empty_msg])]
            )

        lines.extend(["", "## Verified Mature Workflow Candidates", ""])
        if not mature_candidates:
            lines.append("- None promoted yet.")
        for item in mature_candidates:
            item_id = item.exploration_id or ""
            patch_path = (
                self.exploration_pool.item_directory(item_id, item.name) / "workspace.patch"
            )
            kb_dir = (
                Path(item.code_workspace_path) / KNOWLEDGE_BASE_DIR_NAME
                if item.code_workspace_path
                else None
            )
            details = [f"dir=`{item.code_workspace_path}`"]
            if patch_path.is_file():
                details.append(f"patch=`{patch_path}`")
            if kb_dir is not None and kb_dir.is_dir():
                details.append(f"knowledge_base=`{kb_dir.resolve()}`")
            lines.append(f"- `#{item_id}` {item.name}: {', '.join(details)}")
            if item.measurements:
                metrics = ", ".join(
                    f"{m.condition}/{m.metric}={m.value}{m.unit or ''} ({m.status})"
                    for m in item.measurements[:8]
                )
                lines.append(f"  - Measurements: {metrics}")
            if item.analysis_summary:
                lines.append(f"  - Summary: {' '.join(item.analysis_summary.split())[:320]}")
        if retired_candidates:
            lines.extend(["", "## Retired Candidates (Falsified or Superseded)", ""])
            for item in retired_candidates:
                reason = " ".join((item.analysis_summary or item.experiment_summary or "").split())[
                    :240
                ]
                lines.append(
                    f"- `#{item.exploration_id}` {item.name}" + (f": {reason}" if reason else "")
                )
        lines.extend(["", "## Verified Host Read-Only Layer Gaps", ""])
        if not self.checkpoint.upstream_host_gaps:
            lines.append("- None recorded.")
        for gap in self.checkpoint.upstream_host_gaps:
            ev = f" (evidence: `{gap['evidence_path']}`)" if gap.get("evidence_path") else ""
            summary = " ".join(str(gap.get("summary", "")).split())[:280]
            lines.append(f"- `{gap.get('host_file_line', '')}`: {summary}{ev}")
        write_private_text(handoff_path, "\n".join(lines).rstrip() + "\n")
        return handoff_path

    def record_candidate_inner_session(
        self,
        candidate_id: str | None,
        session_ref: str | None,
        *,
        register_managed: bool = False,
    ) -> None:
        """Associate `session_ref` with workflow node `candidate_id` in `checkpoint.candidate_inner_sessions`."""
        clean_candidate_id = (candidate_id or "").strip()
        canonical = self.canonical_inner_session_key(session_ref)
        if not clean_candidate_id or canonical is None:
            return
        if register_managed:
            self.register_managed_inner_session(canonical, make_active=False)
        existing = self.checkpoint.candidate_inner_sessions.setdefault(clean_candidate_id, [])
        if canonical not in existing:
            existing.append(canonical)

    def match_candidate_id_for_workflow_path(self, raw_path: str | None) -> str | None:
        """Return the exploration `#ID` whose `workspaces/<id>-<name>` contains `raw_path`, or `None`."""
        return resolve_candidate_id_for_workflow_path(
            raw_path,
            session_directory=self.session_directory,
            workspaces_directory=self.workspaces_directory,
            pool_items=self.exploration_pool.list(),
        )

    def active_candidate_id_for_inner_snapshot(self, snapshot: SessionSnapshot) -> str | None:
        """Resolve the currently executing workflow candidate `#ID` for an inner `SessionSnapshot`."""
        return active_candidate_id_for_snapshot(
            snapshot,
            session_directory=self.session_directory,
            workspaces_directory=self.workspaces_directory,
            pool_items=self.exploration_pool.list(),
        )

    def sync_inner_session_candidate_bindings(self) -> None:
        """Bind explicitly tracked active or managed inner sessions running `<session>/workspaces/<id>-*` to `#ID`."""
        session_refs: list[str] = []
        if self.checkpoint.active_inner_session:
            session_refs.append(self.checkpoint.active_inner_session)
        for managed_ref in self.checkpoint.managed_inner_sessions:
            if managed_ref not in session_refs:
                session_refs.append(managed_ref)
        output_root = self.session_directory.parent.resolve()
        for session_ref in session_refs:
            snapshot = self.inner_monitor.snapshot(session_ref)
            if snapshot is None or not snapshot.exists:
                continue
            resolved_snapshot_dir = Path(snapshot.session_directory).resolve()
            canonical_ref = (
                str(resolved_snapshot_dir)
                if resolved_snapshot_dir.parent != output_root
                else snapshot.session_name
            )
            active_cid = self.active_candidate_id_for_inner_snapshot(snapshot)
            spec_cid = self.match_candidate_id_for_workflow_path(snapshot.workflow_spec)
            matched_candidate_id: str | None = None
            for cid in dict.fromkeys(c for c in (active_cid, spec_cid) if c is not None):
                matched_candidate_id = matched_candidate_id or cid
                self.record_candidate_inner_session(
                    cid,
                    canonical_ref,
                    register_managed=True,
                )
            if matched_candidate_id is not None and not self.checkpoint.active_inner_session:
                self.checkpoint.active_inner_session = canonical_ref
        self.sync_candidate_inner_active_work()

    def begin_member_active_work(
        self,
        node_ids: Sequence[str],
        *,
        started_at_elapsed: float | None = None,
    ) -> tuple[str, ...]:
        """Allow outer `Supervisor` observation turns on seeded `"mature"` `#0` to open live 1D spans."""
        pool = self.active_work_pool()
        clean_ids = tuple(dict.fromkeys(nid for nid in node_ids if nid))
        if pool is None or self.storage_abandoned or not clean_ids:
            return ()
        if len(clean_ids) == 1:
            pool.begin_active_work_span(
                clean_ids[0],
                started_at_elapsed=started_at_elapsed,
                allow_settled=(clean_ids[0] == BASELINE_ID),
            )
        return clean_ids

    @staticmethod
    def agent_overlap_key(agent: BaseAgent | None) -> str:
        """Return a stable per-agent key isolating concurrent outer agent attempts."""
        if agent is None:
            return "__workflow__"
        if hasattr(agent, "get_full_name"):
            return agent.get_full_name()
        return f"agent:{id(agent)}"

    def on_member_turn_attempt_started(self, agent: BaseAgent | None = None) -> None:
        """Flush pre-step inner active work and snapshot running inner sessions for `agent`."""
        if agent is not None and not agent.participates_in_node_active_work():
            return
        agent_key = self.agent_overlap_key(agent)
        if self.overlap_ledger.has_attempt(agent_key):
            return
        if self.checkpoint.managed_inner_sessions and not self.storage_abandoned:
            self.sync_candidate_inner_active_work(notify=False)
        if not self.storage_abandoned:
            self.overlap_ledger.begin_attempt(
                agent_key,
                managed_sessions=self.checkpoint.managed_inner_sessions,
                watermarks=self.checkpoint.inner_session_active_watermarks,
            )

    def on_member_step_active_work_finished(
        self,
        agent: BaseAgent | None = None,
        *,
        unsynced_credited_by_node: Mapping[str, float] | None = None,
    ) -> None:
        """Release `agent`'s outer-attempt snapshot and flush any deferred inner active work."""
        if agent is not None and not agent.participates_in_node_active_work():
            return
        clean_overlap, popped_state = self.overlap_ledger.consume_attempt(
            self.agent_overlap_key(agent),
            unsynced_credited_by_node,
        )
        if (
            (popped_state is not None or clean_overlap)
            and self.checkpoint.managed_inner_sessions
            and not self.storage_abandoned
        ):
            self.sync_candidate_inner_active_work(
                overlap_by_candidate=clean_overlap or None,
                notify=False,
                attempt_state=popped_state,
            )

    def flush_inner_active_work_before_handoff(self) -> None:
        """Flush managed inner active work before branching or redeploying a candidate mid-turn."""
        now = self.sample_active_work_clock()
        inflight_by_agent: dict[str, dict[str, float]] = {}
        inflight_candidates: set[str] = set()
        for group in self.workgroups.values():
            for agent in group.agents.values():
                by_node = agent.inflight_active_work_by_node(now)
                if by_node:
                    inflight_by_agent[self.agent_overlap_key(agent)] = by_node
                    inflight_candidates.update(by_node)
        delta_overlap, active_state = self.overlap_ledger.record_handoff_deduction(
            inflight_by_agent
        )
        self.sync_candidate_inner_active_work(
            overlap_by_candidate=delta_overlap or None,
            notify=False,
            ignore_pending_for=frozenset(inflight_candidates),
            attempt_state=active_state,
        )

    def has_pending_outer_turn_work(
        self,
        candidate_id: str | None,
        *,
        ignore_candidates: frozenset[str] = frozenset(),
    ) -> bool:
        """Return whether an outer non-Coordinator agent holds open/unbound work on `candidate_id`."""
        if not candidate_id or candidate_id in ignore_candidates:
            return False
        if self.exploration_pool.active_work_span_counts.get(candidate_id, 0) > 0:
            return True
        for group in self.workgroups.values():
            for agent in group.agents.values():
                already_deducted = self.overlap_ledger.deducted_for_agent(
                    self.agent_overlap_key(agent),
                    candidate_id,
                )
                if agent.has_pending_active_work_for_node(
                    candidate_id,
                    already_deducted=already_deducted,
                ):
                    return True
        return False

    def on_member_turn_attempt_finished(
        self,
        agent: BaseAgent | None = None,
        *,
        credited_by_node: Mapping[str, float],
        started_clock: float,
        ended_clock: float,
    ) -> None:
        """Advance inner watermarks strictly by `agent`'s own overlapping outer turn seconds."""
        super().on_member_turn_attempt_finished(
            agent,
            credited_by_node=credited_by_node,
            started_clock=started_clock,
            ended_clock=ended_clock,
        )
        if agent is not None and not agent.participates_in_node_active_work():
            return
        if agent is not None and agent.has_unbound_active_work():
            return
        clean_overlap, popped_state = self.overlap_ledger.consume_attempt(
            self.agent_overlap_key(agent),
            credited_by_node,
        )
        if clean_overlap or popped_state is not None:
            self.sync_candidate_inner_active_work(
                overlap_by_candidate=clean_overlap or None,
                notify=False,
                attempt_state=popped_state,
            )

    def sync_candidate_inner_active_work(
        self,
        candidate_id: str | None = None,
        *,
        usage_by_directory: Mapping[Path, SessionUsageSummary] | None = None,
        notify: bool = True,
        min_delta_seconds: float = 0.0,
        overlap_by_candidate: Mapping[str, float] | None = None,
        ignore_pending_for: frozenset[str] = frozenset(),
        attempt_state: OuterAttemptOverlapState | None = None,
    ) -> None:
        """Credit per-inner-session `active_seconds` deltas strictly onto each session's live candidate."""
        self.inner_active_work.sync(
            managed_sessions=self.checkpoint.managed_inner_sessions,
            watermarks=self.checkpoint.inner_session_active_watermarks,
            candidate_sessions=self.checkpoint.candidate_inner_sessions,
            has_pending_outer_work=lambda cid: self.has_pending_outer_turn_work(
                cid,
                ignore_candidates=ignore_pending_for,
            ),
            save_checkpoint=self.save_checkpoint,
            storage_abandoned=self.storage_abandoned,
            candidate_id=candidate_id,
            usage_by_directory=usage_by_directory,
            notify=notify,
            min_delta_seconds=min_delta_seconds,
            overlap_by_candidate=overlap_by_candidate,
            attempt_state=attempt_state,
        )

    def collect_managed_inner_usages(
        self,
    ) -> tuple[TokenUsage, dict[str, TokenUsage], dict[Path, SessionUsageSummary]]:
        """Collect per-directory usage summaries and `TokenUsage` totals across detached inner sessions."""
        if not self.checkpoint.managed_inner_sessions:
            return TokenUsage(), {}, {}
        subworkflow_directories = {
            binding.directory.resolve()
            for binding in discover_session_subworkflows(self.session_directory)
        }
        seen_directories: set[Path] = set()
        usage_by_directory: dict[Path, SessionUsageSummary] = {}
        extra_total = TokenUsage()
        extra_by_harness: dict[str, TokenUsage] = {}
        output_root = self.session_directory.parent.resolve()
        for session_ref in self.checkpoint.managed_inner_sessions:
            with suppress(OSError, ValueError):
                _, _, target_directory = resolve_monitored_session_target(output_root, session_ref)
                resolved = target_directory.resolve()
                if (
                    resolved == self.session_directory.resolve()
                    or resolved in subworkflow_directories
                    or resolved in seen_directories
                ):
                    continue
                seen_directories.add(resolved)
                live_usage = collect_session_usage(resolved)
                saved_usage = read_saved_session_usage(resolved)
                chosen_usage = (
                    saved_usage
                    if saved_usage is not None
                    and saved_usage.total.total_tokens > live_usage.total.total_tokens
                    else live_usage
                )
                usage_by_directory[resolved] = chosen_usage
                extra_total = extra_total.add(chosen_usage.total)
                for harness_key, harness_usage in normalize_harness_usage_map(
                    chosen_usage.by_harness
                ).items():
                    extra_by_harness[harness_key] = extra_by_harness.get(
                        harness_key, TokenUsage()
                    ).add(harness_usage)
        return extra_total, extra_by_harness, usage_by_directory

    def combined_spend_telemetry(self) -> dict[str, object]:
        """Return outer, managed-inner, and combined token/cost/turn telemetry for prompts."""
        outer_usage = self.cached_usage_summary or self.collect_usage()
        inner_total, _, _ = self.collect_managed_inner_usages()
        return {
            "outer_active_seconds": round(self.task.elapsed_seconds, 1),
            "outer_turns": outer_usage.total.turns,
            "outer_tokens": outer_usage.total.total_tokens,
            "outer_cost_usd": round(outer_usage.total.cost_usd, 4),
            "managed_inner_tokens": inner_total.total_tokens,
            "managed_inner_cost_usd": round(inner_total.cost_usd, 4),
            "combined_tokens": outer_usage.total.total_tokens + inner_total.total_tokens,
            "combined_cost_usd": round(outer_usage.total.cost_usd + inner_total.cost_usd, 4),
        }

    def on_usage_updated(
        self,
        summary: SessionUsageSummary,
        *,
        precomputed_inner: tuple[TokenUsage, dict[str, TokenUsage]] | None = None,
    ) -> None:
        """Enforce outer `token_budget` and `cost_budget` against outer plus managed inner spend."""
        if not self.shutting_down:
            inner_total, inner_by_harness = (
                precomputed_inner
                if precomputed_inner is not None
                else self.collect_managed_inner_usages()[:2]
            )
            merged_by_harness = normalize_harness_usage_map(summary.by_harness)
            for harness_key, harness_usage in inner_by_harness.items():
                merged_by_harness[harness_key] = merged_by_harness.get(
                    harness_key, TokenUsage()
                ).add(harness_usage)
            self.task.record_usage(
                total_tokens=summary.total.total_tokens + inner_total.total_tokens,
                cost_usd=summary.total.cost_usd + inner_total.cost_usd,
                by_harness=merged_by_harness,
                priced_tokens=summary.total.priced_tokens + inner_total.priced_tokens,
                unpriced_tokens=summary.total.unpriced_tokens + inner_total.unpriced_tokens,
            )
            for harness_key, reason in self.task.exhausted_harness_budgets().items():
                if harness_key not in self.agent_scheduler.exhausted_harnesses:
                    self.subflow_tasks.create_task(
                        self.handle_harness_budget_exhausted(harness_key, reason)
                    )

    def refresh_combined_budget_usage(self) -> None:
        """Poll managed inner `usage.json` updates during zero-token monitor waits to enforce budgets."""
        if self.shutting_down or not self.checkpoint.managed_inner_sessions:
            return
        now = monotonic()
        if (now - self.last_combined_budget_refresh_at) < 2.5:
            return
        self.last_combined_budget_refresh_at = now
        inner_total, inner_by_harness, usage_by_dir = self.collect_managed_inner_usages()
        self.sync_candidate_inner_active_work(
            usage_by_directory=usage_by_dir,
            notify=False,
            min_delta_seconds=30.0,
        )
        summary = self.cached_usage_summary or self.collect_usage()
        self.on_usage_updated(
            summary,
            precomputed_inner=(inner_total, inner_by_harness),
        )
        if self.task.should_stop:
            self.operator_interrupt.set()
            return

        outer_auto_resume = bool(
            self.config.auto_resume_on_quota_reset
            or is_quota_auto_resume_enabled(self.session_directory)
        )
        for existing_ref in tuple(self.checkpoint.managed_inner_sessions):
            with suppress(Exception):
                existing_snap = self.inner_monitor.snapshot(existing_ref)
                if (
                    existing_snap is not None
                    and existing_snap.exists
                    and existing_snap.state == WorkflowState.RUNNING.value
                ):
                    return
        resumable_refs = (
            (self.checkpoint.active_inner_session,)
            if self.checkpoint.active_inner_session
            else (
                (self.checkpoint.managed_inner_sessions[-1],)
                if self.checkpoint.managed_inner_sessions
                else ()
            )
        )
        for session_ref in resumable_refs:
            with suppress(Exception):
                snapshot = self.inner_monitor.snapshot(session_ref)
                if (
                    snapshot is None
                    or not snapshot.exists
                    or snapshot.state != WorkflowState.STOPPED.value
                ):
                    continue
                inner_directory = Path(snapshot.session_directory).resolve()
                due_signature = quota_auto_resume_due_signature(
                    inner_directory,
                    fallback_enabled=outer_auto_resume,
                )
                if (
                    due_signature is not None
                    and (snapshot.session_name, due_signature)
                    not in self.auto_resumed_inner_quota_signatures
                ):
                    self.auto_resumed_inner_quota_signatures.add(
                        (snapshot.session_name, due_signature)
                    )
                    spawn_detached_session_resume(snapshot.session_name, inner_directory.parent)

    async def stop_managed_inner_sessions(self) -> None:
        """Stop still-running detached inner sessions when the outer RSI session stops or concludes."""
        if not self.checkpoint.managed_inner_sessions:
            return

        for session_ref in tuple(self.checkpoint.managed_inner_sessions):
            with suppress(Exception):
                snapshot = self.inner_monitor.snapshot(session_ref)
                if (
                    snapshot is not None
                    and snapshot.exists
                    and snapshot.state == WorkflowState.RUNNING.value
                ):
                    target_output_root = Path(snapshot.session_directory).resolve().parent
                    await stop_session(snapshot.session_name, target_output_root)

    # ------------------------------------------------------------------
    # Role-typed member and steering accessors
    # ------------------------------------------------------------------

    async def ensure_supervisor_member(self, workspace_id: str) -> SupervisorAgent:
        """Ensure one live quota-eligible `SupervisorAgent` in `supervisors` (preferring cross-family)."""
        return cast("SupervisorAgent", await self.ensure_lead_member(workspace_id))

    async def ensure_checker_member(self, workspace_id: str) -> CheckerAgent:
        """Ensure one live quota-eligible `CheckerAgent` in `checkers` (preferring cross-family)."""
        return cast("CheckerAgent", await super().ensure_checker_member(workspace_id))
