# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Built-in `sidecar-checker` workflow for fresh-context cross-family blind verification."""

from __future__ import annotations

import asyncio
import json
import re
import subprocess
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from loguru import logger
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import ValidationError

from forersi.agent_runtimes import canonical_harness_name
from forersi.config import WorkflowConfig
from forersi.reporting import BASELINE_ID
from forersi.utils.paths import prune_covered_directories, safe_expanduser
from forersi.workflow_runtimes.base_agent import AgentState, BaseAgent
from forersi.workflow_runtimes.exploration_pool import (
    ACTIVE_EXPLORATION_STATUSES,
    EXPLORATION_DB_FILENAME,
    EXPLORATIONS_DIR_NAME,
    ExplorationItem,
    ExplorationPool,
)
from forersi.workflow_runtimes.exploration_pool.lead_checker_workflow import LeadCheckerPoolWorkflow
from forersi.workflow_runtimes.exploration_pool.operator_intent import (
    format_operator_steering_directive,
    operator_intent_file_path,
    record_operator_intent,
)
from forersi.workflow_runtimes.exploration_pool.task_pool_workflow import stop_pool_workflow
from forersi.workflow_runtimes.exploration_pool.task_state import read_latest_task_revision
from forersi.workflow_runtimes.exploration_pool.task_submission import (
    SubmissionFileInput,
    TaskSubmissionInput,
)
from forersi.workflow_runtimes.handoffs.turn_errors import AgentQuotaExhaustedError
from forersi.workflow_runtimes.monitoring.session_monitor import (
    collect_target_accessible_directories,
    resolve_monitored_session_target,
)
from forersi.workflow_runtimes.monitoring.watchdog_reports import WatchdogReports
from forersi.workflow_runtimes.runtime.agent_scheduler import infer_model_family
from forersi.workflow_runtimes.runtime.subworkflows import (
    resolve_enclosing_parent_session_dir,
    resolve_sidecar_target_session_dir,
)
from forersi.workflow_runtimes.workspaces.provisioning import remove_provisioned_workspace

from . import PROMPTS_DIR
from .checker import (
    CheckerAgent,
    CoordinatorAgent,
    PublicationCandidateSpec,
    PublicationVerdict,
    provision_verification_workspace,
)
from .checkpoint import (
    CHECKERS_WORKGROUP_NAME,
    CHECKPOINT_FILENAME,
    SidecarCheckerCheckpoint,
)

if TYPE_CHECKING:
    from forersi.agent_runtimes.tools.tool_mcp import AgentTool

__all__ = [
    "CHECKERS_WORKGROUP_NAME",
    "CHECKPOINT_FILENAME",
    "REVIEW_DURATIONS_FILENAME",
    "SidecarCheckerCheckpoint",
    "SidecarCheckerWorkflow",
]

REVIEW_DURATIONS_FILENAME = "review_durations.jsonl"
_EXPLICIT_CANDIDATE_ID_RE = re.compile(r"(?<![A-Za-z0-9_/&])#([A-Za-z0-9][A-Za-z0-9._-]*)")
_PATH_TOKEN_RE = re.compile(r"(?:~|/|\.\.?/)[A-Za-z0-9._/@:-]+|[A-Za-z0-9][A-Za-z0-9._-]{2,}")
_STANDALONE_VERIFICATION_BATCH_SIZE = 4
_MAX_STANDALONE_PARALLEL_CHECKERS = 4


class SidecarCheckerWorkflow(
    LeadCheckerPoolWorkflow[SidecarCheckerCheckpoint, CheckerAgent, CheckerAgent]
):
    """Orchestrate fresh-context cross-family blind `Checker` verification (attached or standalone)."""

    workflow_name = "sidecar-checker"
    prompts_dirs: ClassVar[tuple[Path, ...]] = (PROMPTS_DIR,)
    agent_roles: ClassVar[Mapping[str, type[BaseAgent]]] = {
        CoordinatorAgent.role_name: CoordinatorAgent,
        CheckerAgent.role_name: CheckerAgent,
    }
    checkpoint_cls = SidecarCheckerCheckpoint
    coordinator_role_cls = CoordinatorAgent
    lead_role_cls = CheckerAgent
    checker_role_cls = CheckerAgent
    lead_workgroup_name = CHECKERS_WORKGROUP_NAME
    checker_workgroup_name = CHECKERS_WORKGROUP_NAME
    lead_checkpoint_field = "checker_name"
    session_concluded_reason = "Checker sidecar session concluded."
    owns_exploration_pool: ClassVar[bool] = False

    def __init__(
        self,
        config: WorkflowConfig,
        session_directory: Path,
        *,
        cache_directory: Path | None = None,
    ) -> None:
        super().__init__(config, session_directory, cache_directory=cache_directory)
        self.active_workspace_id: str = ""
        self.attached_ready = asyncio.Event()
        self.attached_close_event = asyncio.Event()
        self._steering_lock = asyncio.Lock()
        self._pool_condition = asyncio.Condition()
        self._busy_checkers: set[CheckerAgent] = set()
        self._spawning_checkers: int = 0
        self._preempted_in_turn: dict[str, list[str]] = {}
        self._active_review_count: int = 0
        self._resident_started_monotonic: float = monotonic()

    def resident_seconds(self) -> float:
        """Return wall-clock seconds since this sidecar instance started (distinct from active review time)."""
        return round(max(0.0, monotonic() - self._resident_started_monotonic), 3)

    def begin_active_review(self) -> None:
        """Start accumulating active review `task.elapsed_seconds` when an attached Checker starts work."""
        self._active_review_count += 1
        if self.attached_parent is not None and self._active_review_count == 1:
            self.task.start_clock()

    def end_active_review(self) -> None:
        """Pause `task.elapsed_seconds` once all concurrent attached blind reviews finish."""
        self._active_review_count = max(0, self._active_review_count - 1)
        if self.attached_parent is not None and self._active_review_count == 0:
            self.task.auto_start_clock = False
            self.task.pause_clock()

    def append_review_duration_record(
        self,
        *,
        review_kind: Literal["publication", "reference", "knowledge"],
        checker: CheckerAgent,
        active_seconds: float,
        approved: bool,
        candidates: Sequence[str] = (),
        queue_wait_seconds: float = 0.0,
        extra_fields: Mapping[str, object] | None = None,
    ) -> None:
        """Append one structured telemetry row for `publication`, `reference`, or `knowledge` reviews."""
        clean_active = round(max(0.0, float(active_seconds)), 3)
        row: dict[str, object] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "review_kind": review_kind,
            "checker": checker.get_full_name(),
            "model": checker.agent_runtime.agent_config.model,
            "candidates": list(candidates),
            "active_seconds": clean_active,
            "elapsed_seconds": clean_active,
            "sidecar_resident_seconds": self.resident_seconds(),
            "queue_wait_seconds": round(max(0.0, float(queue_wait_seconds)), 3),
            "all_approved": bool(approved),
        }
        if extra_fields:
            row.update(extra_fields)
        log_path = self.workflow_runtime_directory / REVIEW_DURATIONS_FILENAME
        try:
            log_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        except OSError as error:
            logger.warning(
                "Failed to append Checker review duration to {}: {}",
                log_path,
                error,
            )

    async def run_lead_subflow(self, workspace_id: str) -> None:
        """Serve resident attached parent reviews, or run standalone `--reference` blind verification."""
        self.active_workspace_id = workspace_id
        if self.attached_parent is not None:
            # Pause the sidecar's active task clock while idle between reviews so `active_seconds`
            # tracks true blind-review work rather than parent-session wall-clock residency, and
            # disable `auto_start_clock` so parent `Task.submit()` syncs do not restart it while idle.
            if self._active_review_count == 0:
                self.task.auto_start_clock = False
                self.task.pause_clock()
            self.attached_ready.set()
            await self.wait_for_first_signal(
                self.attached_close_event.wait(),
                self.stop_requested.wait(),
                self.task.wait_for_stop(),
            )
            return

        target_dir = self.resolve_target_session_dir()
        db_path = target_dir / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME
        if target_dir == self.session_directory.resolve() or not db_path.is_file():
            await self._pause_on_missing_standalone_target(
                f"Standalone `sidecar-checker` target `{target_dir}` has no "
                f"`{EXPLORATIONS_DIR_NAME}/{EXPLORATION_DB_FILENAME}`. Supply `--reference <session>` "
                "or pass `target_session` via `submit_task`, then resume."
            )
            return
        pool_items = await asyncio.to_thread(
            lambda td: ExplorationPool(td, read_only=True).list(),
            target_dir,
        )
        directive_texts = await self._collect_standalone_directive_texts(target_dir)
        candidates = _select_standalone_verification_candidates(pool_items, directive_texts)
        if not candidates:
            await self._pause_on_missing_standalone_target(
                f"Standalone `sidecar-checker` target `{target_dir}` contains zero verifiable "
                "`ExplorationPool` candidates."
            )
            return

        reports = WatchdogReports(self.session_directory)
        published_count = len(await asyncio.to_thread(reports.published_names))
        base_review_number = max(self.checkpoint.verification_number + 1, published_count + 1)

        settled_by_id: dict[str, PublicationVerdict] = {}
        async with self._steering_lock:
            for cid, raw_verdict in list(self.checkpoint.pending_batch_verdicts.items()):
                with suppress(ValidationError, TypeError, ValueError):
                    settled_by_id[cid] = PublicationVerdict.model_validate(raw_verdict)
        pending_candidates = [
            item
            for item in candidates
            if item.exploration_id and item.exploration_id not in settled_by_id
        ]
        batches: list[tuple[int, list[ExplorationItem]]] = [
            (
                batch_start,
                pending_candidates[batch_start : batch_start + _STANDALONE_VERIFICATION_BATCH_SIZE],
            )
            for batch_start in range(
                0,
                len(pending_candidates),
                _STANDALONE_VERIFICATION_BATCH_SIZE,
            )
        ]

        last_checker_holder: list[CheckerAgent] = []
        if batches:
            raw_cap = self.agent_scheduler.max_concurrent_role(CheckerAgent)
            cap_int = (
                _MAX_STANDALONE_PARALLEL_CHECKERS
                if raw_cap == "unlimited"
                else max(1, min(_MAX_STANDALONE_PARALLEL_CHECKERS, int(raw_cap)))
            )
            worker_count = min(len(batches), cap_int)
            batch_queue: asyncio.Queue[tuple[int, list[ExplorationItem]]] = asyncio.Queue()
            for entry in batches:
                batch_queue.put_nowait(entry)

            async def _run_batch_worker() -> None:
                while not self.shutting_down and not self.task.should_stop:
                    try:
                        batch_start, batch_items = batch_queue.get_nowait()
                    except asyncio.QueueEmpty:
                        return
                    provisioned_dirs: list[Path] = []
                    specs: list[PublicationCandidateSpec] = []
                    try:
                        for offset, item in enumerate(batch_items, start=1):
                            assert item.exploration_id is not None
                            seq_idx = batch_start + offset
                            verify_ws = (
                                await asyncio.to_thread(
                                    provision_verification_workspace,
                                    self.workspaces_directory,
                                    Path(item.code_workspace_path),
                                    sequence_number=base_review_number * 100 + seq_idx,
                                    exploration_id=item.exploration_id,
                                )
                                if item.code_workspace_path
                                and Path(item.code_workspace_path).is_dir()
                                else None
                            )
                            if verify_ws is not None:
                                provisioned_dirs.append(verify_ws)
                            specs.append(
                                PublicationCandidateSpec(
                                    exploration_id=item.exploration_id,
                                    is_baseline=(item.exploration_id == BASELINE_ID),
                                    publish=True,
                                    is_finish=False,
                                    requested_adopted_conditions=tuple(item.adopted_conditions),
                                    author_claim_headline=item.description,
                                    verification_workspace=verify_ws,
                                )
                            )
                        batch_t0 = monotonic()
                        checker, result = await self.run_resilient_checker_turn(
                            workspace_id,
                            lambda c, batch_specs=specs: c.verify_publication_batch(batch_specs),
                            acquire_checker=lambda: self.acquire_checker_seat(
                                workspace_id=workspace_id,
                                infer_default_author_family=True,
                                max_parallel_cap=_MAX_STANDALONE_PARALLEL_CHECKERS,
                                allow_quota_failover=True,
                            ),
                            release_checker=self.release_checker_seat,
                        )
                        batch_active_s = round(max(0.0, monotonic() - batch_t0), 3)
                        self.append_review_duration_record(
                            review_kind="publication",
                            checker=checker,
                            active_seconds=batch_active_s,
                            approved=all(v.approved for v in result.verdicts),
                            candidates=[s.exploration_id for s in specs],
                        )
                        async with self._steering_lock:
                            last_checker_holder.append(checker)
                            for verdict in result.verdicts:
                                settled_by_id[verdict.exploration_item_id] = verdict
                                self.checkpoint.pending_batch_verdicts[
                                    verdict.exploration_item_id
                                ] = verdict.model_dump(mode="json")
                            snapshot = self.snapshot_checkpoint_for_save()
                            if snapshot is not None:
                                await asyncio.to_thread(self.flush_checkpoint_snapshot, snapshot)
                    finally:
                        for verify_dir in provisioned_dirs:
                            with suppress(OSError, subprocess.SubprocessError):
                                await asyncio.to_thread(remove_provisioned_workspace, verify_dir)

            await asyncio.gather(*(_run_batch_worker() for _ in range(worker_count)))

        if self.shutting_down or self.task.should_stop:
            return
        all_verdicts = [
            settled_by_id[item.exploration_id]
            for item in candidates
            if item.exploration_id and item.exploration_id in settled_by_id
        ]
        if not all_verdicts:
            return
        checker_name = (
            last_checker_holder[-1].agent_name
            if last_checker_holder
            else (self.checkpoint.checker_name or "checker-1")
        )

        def _publish_standalone_report() -> int:
            review_num = reports.next_available_review_number(checker_name, base_review_number)
            lines = [
                f"# Standalone Blind Checker Verification #{review_num} (`{target_dir.name}`)",
                "",
            ]
            for v in all_verdicts:
                status = "APPROVED" if v.approved else f"REJECTED ({v.rejection_kind})"
                lines.append(f"## Node `#{v.exploration_item_id}` ({status})")
                lines.append(f"- Independent reconstruction: {v.independent_reconstruction}")
                lines.append(f"- Adversarial probe: {v.adversarial_probe_attempted}")
                lines.append(f"- Verdict reason: {v.reason}\n")
            draft = reports.start_review(checker_name, review_num)
            draft.write_text("\n".join(lines), encoding="utf-8")
            reports.publish(draft, draft, is_intervention=False)
            return review_num

        published_review_number = await asyncio.to_thread(_publish_standalone_report)
        async with self._steering_lock:
            self.checkpoint.verification_number = max(
                self.checkpoint.verification_number,
                published_review_number,
            )
            self.checkpoint.pending_batch_verdicts.clear()
            snapshot = self.snapshot_checkpoint_for_save()
            if snapshot is not None:
                await asyncio.to_thread(self.flush_checkpoint_snapshot, snapshot)

    # ------------------------------------------------------------------
    # Read-only target pool, directory access, and prompt context queries
    # ------------------------------------------------------------------

    def effective_target_pool(self) -> ExplorationPool | None:
        """Return attached parent's live `ExplorationPool` when mounted in-process."""
        if (
            self.attached_parent is not None
            and not self.storage_abandoned
            and not self.attached_parent.storage_abandoned
        ):
            return self.attached_parent.exploration_pool
        return None

    def active_work_pool(self) -> ExplorationPool | None:
        """Attribute active verification spans onto the attached parent pool when mounted."""
        return self.effective_target_pool()

    def extra_role_tools(self, agent: BaseAgent) -> Sequence[AgentTool]:
        """Forward custom inspection tools from `attached_parent.extra_role_tools` onto `Checker`."""
        if self.attached_parent is not None and isinstance(agent, CheckerAgent):
            return self.attached_parent.extra_role_tools(agent)
        return super().extra_role_tools(agent)

    def workflow_accessible_directories(self) -> tuple[Path, ...]:
        """Grant read access to `<session>`, attached parent roots, `<target_session>`, and checkouts."""
        dirs: list[Path] = [*super().workflow_accessible_directories()]
        if self.attached_parent is not None:
            dirs.extend(self.attached_parent.workflow_accessible_directories())
        dirs.extend(
            collect_target_accessible_directories(
                self.resolve_target_session_dir(),
                pool=self.effective_target_pool(),
            )
        )
        checker_group = self.workgroups.workgroups_by_name.get(self.checker_workgroup_name)
        if checker_group is not None:
            for checker in checker_group.members_of_role(CheckerAgent):
                active_kb_req = checker._active_knowledge_request
                if active_kb_req is not None:
                    kb_dir = active_kb_req.spec.target_knowledge_dir
                    dirs.append(kb_dir if kb_dir.is_dir() else kb_dir.parent)
                    pub_dir = active_kb_req.spec.published_target_knowledge_dir
                    if pub_dir is not None and (pub_dir.is_dir() or pub_dir.parent.is_dir()):
                        dirs.append(pub_dir if pub_dir.is_dir() else pub_dir.parent)
                    ov_dir = active_kb_req.spec.overlay_knowledge_dir
                    if ov_dir is not None and (ov_dir.is_dir() or ov_dir.parent.is_dir()):
                        dirs.append(ov_dir if ov_dir.is_dir() else ov_dir.parent)
        return prune_covered_directories(dirs)

    def extra_prompt_context(self) -> dict[str, Any]:
        """Expose target-session paths and inherited parent overlay prompt variables."""
        parent = self.attached_parent
        inherited: dict[str, Any] = {}
        if parent is not None:
            hook = getattr(parent, "active_prompt_context", None)
            raw = hook() if callable(hook) else parent.extra_prompt_context()
            if isinstance(raw, Mapping):
                inherited.update(raw)
        target_root = self.resolve_target_session_dir()
        return {
            **inherited,
            "session_directory": self.session_directory,
            "workspaces_directory": (target_root / "workspaces").resolve(),
            "target_session_directory": target_root,
            "shared_directory": (target_root / "shared").resolve(),
            "shared_docs": self.target_shared_docs(),
            "target_profile_path": (target_root / "shared" / "target_profile.md").resolve(),
            "runbook_path": (target_root / "shared" / "experiment_runbook.md").resolve(),
            "frontier_brief_path": (target_root / "explorations" / "frontier_brief.md").resolve(),
        }

    def preferred_peer_family(
        self,
        peer_group_name: str,
        peer_cls: type[BaseAgent],
    ) -> str | None:
        """Infer the `--reference` target session's primary author model family in standalone mode."""
        if self.attached_parent is not None:
            return super().preferred_peer_family(peer_group_name, peer_cls)
        target_dir = self.resolve_target_session_dir()
        if target_dir == self.session_directory.resolve() or not target_dir.is_dir():
            return None
        target_rev = read_latest_task_revision(target_dir)
        if isinstance(target_rev, Mapping):
            sub_map = target_rev.get("task_submission")
            team_map = sub_map.get("agent_team") if isinstance(sub_map, Mapping) else None
            roles_map = team_map.get("roles") if isinstance(team_map, Mapping) else None
            if isinstance(roles_map, Mapping):
                for author_role in ("Explorer", "Supervisor", "Maintainer", "Knowledge"):
                    raw_allocs = roles_map.get(author_role)
                    if not isinstance(raw_allocs, Sequence) or isinstance(raw_allocs, str | bytes):
                        continue
                    for alloc in raw_allocs:
                        if not isinstance(alloc, Mapping):
                            continue
                        raw_quota = alloc.get("quota", 1)
                        if raw_quota == 0:
                            continue
                        raw_model = str(alloc.get("model") or "").strip()
                        raw_harness = str(
                            alloc.get("harness") or self.config.harness_or_default
                        ).strip()
                        if raw_model:
                            return infer_model_family(
                                canonical_harness_name(raw_harness),
                                raw_model,
                            )
        usage_file = target_dir / WorkflowConfig.RUNTIME_DIR_NAME / "usage.json"
        if usage_file.is_file():
            with suppress(OSError, UnicodeError, json.JSONDecodeError):
                payload = json.loads(usage_file.read_text(encoding="utf-8"))
                members = payload.get("members") if isinstance(payload, dict) else None
                if isinstance(members, dict):
                    for key, rec in members.items():
                        if not isinstance(rec, dict) or str(key).startswith(
                            ("checkers/", "watchdogs/", "global/")
                        ):
                            continue
                        raw_model = str(rec.get("model") or "").strip()
                        raw_harness = str(
                            rec.get("harness") or self.config.harness_or_default
                        ).strip()
                        if raw_model:
                            return infer_model_family(
                                canonical_harness_name(raw_harness),
                                raw_model,
                            )
        return None

    def validate_standalone_target_session(
        self,
        *,
        explicit_target: str | None = None,
        task_submission: TaskSubmissionInput = None,
        submission_file: SubmissionFileInput = None,
    ) -> Path | None:
        """Resolve and validate standalone `target_session` at `submit_task` time."""
        if self.attached_parent is not None:
            return None
        enclosing = resolve_enclosing_parent_session_dir(self.session_directory)
        sibling_root = enclosing.parent if enclosing is not None else self.session_directory.parent
        extra_texts: list[str] = []
        if explicit_target and explicit_target.strip():
            _, _, candidate = resolve_monitored_session_target(
                sibling_root,
                explicit_target.strip(),
            )
            db_file = candidate / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME
            if candidate == self.session_directory.resolve() or not db_file.is_file():
                raise ToolError(
                    f"`target_session` `{explicit_target}` resolved to `{candidate}`, which has no "
                    f"`{EXPLORATIONS_DIR_NAME}/{EXPLORATION_DB_FILENAME}`."
                )
            self.checkpoint.target_session = str(candidate)
            return candidate
        if task_submission is not None:
            raw_goal = (
                task_submission.get("goal")
                if isinstance(task_submission, Mapping)
                else getattr(task_submission, "goal", None)
            )
            if isinstance(raw_goal, str) and raw_goal.strip():
                extra_texts.append(raw_goal)
            raw_comments = (
                task_submission.get("task_comments")
                if isinstance(task_submission, Mapping)
                else getattr(task_submission, "task_comments", None)
            )
            if isinstance(raw_comments, Sequence) and not isinstance(raw_comments, str):
                extra_texts.extend(str(c) for c in raw_comments if c)
        if submission_file:
            raw_file = safe_expanduser(submission_file.strip())
            if raw_file is not None:
                file_path = (
                    raw_file.resolve()
                    if raw_file.is_absolute()
                    else (self.session_directory.resolve() / raw_file).resolve()
                )
                if file_path.is_file():
                    with suppress(OSError, UnicodeError, json.JSONDecodeError):
                        parsed = json.loads(file_path.read_text(encoding="utf-8"))
                        if isinstance(parsed, Mapping):
                            if isinstance(parsed.get("goal"), str):
                                extra_texts.append(parsed["goal"])
                            comments = parsed.get("task_comments")
                            if isinstance(comments, Sequence) and not isinstance(comments, str):
                                extra_texts.extend(str(c) for c in comments if c)
        resolved = self.resolve_target_session_dir(extra_texts=extra_texts)
        db_file = resolved / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME
        if resolved == self.session_directory.resolve() or not db_file.is_file():
            raise ToolError(
                "Standalone `sidecar-checker` requires a valid target session containing "
                f"`{EXPLORATIONS_DIR_NAME}/{EXPLORATION_DB_FILENAME}`. Pass "
                "`target_session='<session-name-or-path>'` to `submit_task` (or ask the user "
                "which session directory to verify before submitting)."
            )
        self.checkpoint.target_session = str(resolved)
        return resolved

    async def _pause_on_missing_standalone_target(self, reason: str) -> None:
        """Pause resumably and notify `Coordinator` instead of silently concluding 0 Checker turns."""
        logger.warning("{}", reason)
        if self.coordinator is not None and not self.coordinator.agent_runtime.closed:
            with suppress(Exception):
                await self.coordinator.send_message(reason, mode="queue")
        stop_pool_workflow(self, reason, finish_task=False)

    def has_active_checker_leases(self) -> bool:
        """Return `True` when any `CheckerAgent` is currently leased or mid-spawn."""
        return bool(self._busy_checkers or self._spawning_checkers > 0)

    async def notify_checker_pool_waiters(self) -> None:
        """Wake all waiters blocked on `_pool_condition` during shutdown or quota sync."""
        async with self._pool_condition:
            self._pool_condition.notify_all()

    async def retire_over_quota_idle_checkers(self, *, sync_tools: bool = False) -> bool:
        """Retire over-quota idle/unspawned `CheckerAgent` seats without touching leased checkers."""
        if self.workgroups.workgroups_by_name.get(self.checker_workgroup_name) is None:
            return False
        async with self._pool_condition:
            busy_snapshot = frozenset(self._busy_checkers)
        mutated = await self.retire_over_quota_workgroup_seats(
            self.checker_workgroup_name,
            CheckerAgent,
            exclude_members=busy_snapshot,
            sync_extra_tools=sync_tools,
            persist_checkpoint=False,
        )
        if mutated:
            await self.record_active_checker_seats()
        return mutated

    async def retire_faulted_checker_seat(
        self,
        checker: CheckerAgent,
        *,
        release_oauth_lease: bool = False,
    ) -> None:
        """Archive `checker`'s usage/transcript and rotate its seat name onto a fresh successor."""
        with suppress(OSError, ValueError):
            await self.record_member_turn_usage_async(checker)
        prior_name = checker.agent_name
        checker_group = checker.workgroup
        next_name = checker_group.allocate_successor_member_name(prior_name)
        if prior_name in checker_group.agents:
            await checker_group.discard_member(
                checker,
                forget_saved_name=True,
                release_oauth_lease=release_oauth_lease,
            )
        if next_name not in checker_group.saved_member_names:
            checker_group.saved_member_names.append(next_name)
        if self.checkpoint.checker_name in (None, prior_name):
            self.checkpoint.checker_name = next_name
        await self.record_active_checker_seats()

    async def acquire_checker_seat(
        self,
        *,
        workspace_id: str | None = None,
        author_family: str | None = None,
        infer_default_author_family: bool = False,
        max_parallel_cap: int | None = None,
        allow_quota_failover: bool = False,
        is_stopping: Callable[[], bool] | None = None,
    ) -> CheckerAgent:
        """Single-owner cross-family `CheckerAgent` lease pool shared by attached and standalone flows."""
        group = self.workgroups.ensure(self.checker_workgroup_name)
        eff_author_family = (
            self.preferred_peer_family(self.lead_workgroup_name, self.lead_role_cls)
            if author_family is None and infer_default_author_family
            else author_family
        )
        eff_workspace = self.active_workspace_id if workspace_id is None else workspace_id

        def _seat_stopping() -> bool:
            return (
                bool(is_stopping and is_stopping())
                or self.shutting_down
                or self.stop_requested.is_set()
                or self.attached_close_event.is_set()
                or self.is_operator_host_stopping()
            )

        while True:
            if _seat_stopping():
                raise asyncio.CancelledError(
                    "`sidecar-checker` is stopping while acquiring a Checker seat."
                )
            await group.reactivate_members(self)
            await self.retire_over_quota_idle_checkers()
            evict_same_family: CheckerAgent | None = None
            async with self._pool_condition:
                if _seat_stopping():
                    raise asyncio.CancelledError(
                        "`sidecar-checker` is stopping while acquiring a Checker seat."
                    )
                idle = [
                    m
                    for m in group.members_of_role(CheckerAgent)
                    if m not in self._busy_checkers
                    and not m.is_starting
                    and not m.agent_runtime.closed
                    and m.state.is_dispatchable_idle
                ]
                chosen = (
                    next(
                        (
                            m
                            for m in idle
                            if infer_model_family(
                                canonical_harness_name(m.agent_runtime.agent_config.harness),
                                m.agent_runtime.agent_config.model,
                            )
                            != eff_author_family
                        ),
                        None,
                    )
                    if eff_author_family is not None
                    else (idle[0] if idle else None)
                )
                if chosen is not None:
                    self._busy_checkers.add(chosen)
                    return chosen

                raw_cap = self.agent_scheduler.max_role_slots(CheckerAgent)
                if raw_cap is None:
                    can_spawn = max_parallel_cap is None or (
                        sum(
                            1
                            for m in group.members_of_role(CheckerAgent)
                            if not m.agent_runtime.closed and not m.state.is_terminal
                        )
                        + self._spawning_checkers
                        < max_parallel_cap
                    )
                else:
                    eff_cap = max(1, int(raw_cap))
                    if max_parallel_cap is not None:
                        eff_cap = min(max_parallel_cap, eff_cap)
                    live_count = (
                        sum(
                            1
                            for m in group.members_of_role(CheckerAgent)
                            if not m.agent_runtime.closed and not m.state.is_terminal
                        )
                        + self._spawning_checkers
                    )
                    can_spawn = live_count < eff_cap

                live_members = [
                    m
                    for m in group.members_of_role(CheckerAgent)
                    if not m.agent_runtime.closed and not m.state.is_terminal
                ]
                if eff_author_family is not None:
                    sched = self.agent_scheduler
                    has_cross_slot = sched.has_healthy_cross_family_slot(
                        CheckerAgent,
                        eff_author_family,
                    )
                    if can_spawn and sched.has_free_cross_family_slot(
                        CheckerAgent,
                        eff_author_family,
                    ):
                        self._spawning_checkers += 1
                    else:
                        has_live_cross = any(
                            infer_model_family(
                                canonical_harness_name(m.agent_runtime.agent_config.harness),
                                m.agent_runtime.agent_config.model,
                            )
                            != eff_author_family
                            for m in live_members
                        )
                        if has_live_cross or (self._spawning_checkers > 0 and has_cross_slot):
                            await self._pool_condition.wait()
                            continue
                        if not can_spawn and idle and has_cross_slot:
                            evict_same_family = idle[0]
                            self._busy_checkers.add(evict_same_family)
                        elif idle:
                            fallback = idle[0]
                            self._busy_checkers.add(fallback)
                            return fallback
                        elif not can_spawn:
                            await self._pool_condition.wait()
                            continue
                        else:
                            self._spawning_checkers += 1
                else:
                    if not can_spawn:
                        if idle:
                            fallback = idle[0]
                            self._busy_checkers.add(fallback)
                            return fallback
                        await self._pool_condition.wait()
                        continue
                    self._spawning_checkers += 1

            if evict_same_family is not None:
                try:
                    await self.retire_faulted_checker_seat(
                        evict_same_family,
                        release_oauth_lease=True,
                    )
                finally:
                    async with self._pool_condition:
                        self._busy_checkers.discard(evict_same_family)
                        self._pool_condition.notify_all()
                continue

            constructed_holder: list[CheckerAgent] = []
            unconstructed_claimed = False

            def _claim_constructed(
                member: CheckerAgent,
                holder: list[CheckerAgent] = constructed_holder,
            ) -> None:
                nonlocal unconstructed_claimed
                holder.append(member)
                self._busy_checkers.add(member)
                if not unconstructed_claimed:
                    unconstructed_claimed = True
                    self._spawning_checkers = max(0, self._spawning_checkers - 1)

            spawned: CheckerAgent | None = None
            try:
                while spawned is None:
                    try:
                        spawned = await self.agent_scheduler.create_agent(
                            agent_class=CheckerAgent,
                            workgroup=group,
                            workflow=self,
                            workspace_id=eff_workspace,
                            is_entry_agent=False,
                            preferred_exclude_family=eff_author_family,
                            on_constructed=_claim_constructed,
                        )
                    except AgentQuotaExhaustedError as quota_error:
                        if not allow_quota_failover:
                            raise
                        async with self._pool_condition:
                            for stale_member in constructed_holder:
                                self._busy_checkers.discard(stale_member)
                            constructed_holder.clear()
                        if await self.failover_exhausted_agent(
                            quota_error,
                            required_roles=(CheckerAgent,),
                        ):
                            continue
                        raise
            except BaseException:
                async with self._pool_condition:
                    for stale_member in constructed_holder:
                        self._busy_checkers.discard(stale_member)
                    self._pool_condition.notify_all()
                raise
            finally:
                async with self._pool_condition:
                    if not unconstructed_claimed:
                        self._spawning_checkers = max(0, self._spawning_checkers - 1)
                    if spawned is not None:
                        self._busy_checkers.add(spawned)
                        self.checkpoint.checker_name = spawned.agent_name
                    self._pool_condition.notify_all()
                if spawned is not None and self.attached_parent is not None:
                    await self.record_active_checker_seats()
            assert spawned is not None
            return spawned

    async def release_checker_seat(self, checker: CheckerAgent) -> bool:
        """Release a leased `CheckerAgent` seat; returns `True` when the pool becomes completely idle."""
        async with self._pool_condition:
            self._busy_checkers.discard(checker)
            became_idle = not self._busy_checkers and self._spawning_checkers == 0
            self._pool_condition.notify_all()
        return became_idle

    # ------------------------------------------------------------------
    # Target-session binding and `<1ms` fault-rollback prompt rendering
    # ------------------------------------------------------------------

    def resolve_target_session_dir(self, *, extra_texts: Sequence[str] = ()) -> Path:
        """Resolve attached parent, `--reference` target, directive session path, or `session_directory`."""
        direct = resolve_sidecar_target_session_dir(
            self,
            persist_checkpoint=True,
            fallback_own_session=False,
        )
        if direct is not None:
            return direct
        enclosing = resolve_enclosing_parent_session_dir(self.session_directory)
        sibling_root = enclosing.parent if enclosing is not None else self.session_directory.parent
        search_texts = list(extra_texts)
        if self.task.current_task is not None:
            sub = self.task.current_task.task_submission
            if sub.goal:
                search_texts.append(sub.goal)
            if sub.task_comments:
                search_texts.extend(sub.task_comments)
        own_resolved = self.session_directory.resolve()
        for text in search_texts:
            for token in _PATH_TOKEN_RE.findall(text or ""):
                cleaned_tok = token.strip("`'\".,;:()[]{}")
                if not cleaned_tok:
                    continue
                _, _, cand = resolve_monitored_session_target(sibling_root, cleaned_tok)
                if (
                    cand != own_resolved
                    and (cand / EXPLORATIONS_DIR_NAME / EXPLORATION_DB_FILENAME).is_file()
                ):
                    self.checkpoint.target_session = str(cand)
                    return cand
        return own_resolved

    def render_role_prompt(
        self,
        template: str,
        context: Mapping[str, Any] | None = None,
        *,
        exploration_id: str | None = None,
    ) -> str:
        """Render `template`, propagating parent/overlay `checker/system.j2` overrides with `<1ms` rollback."""
        return self.render_attached_sidecar_prompt(
            template,
            context,
            allowed_prefixes=("common/", "checker/"),
            exploration_id=exploration_id,
            shared_docs=self.target_shared_docs(),
            inherit_parent_node_context=True,
        )

    # ------------------------------------------------------------------
    # Event-loop steering & checkpoint synchronization
    # ------------------------------------------------------------------

    async def wake_lead_member(
        self,
        wake_reason: str,
        message: str | None = None,
        *,
        steer: bool = False,
    ) -> None:
        """Stage shared `Checker` notices under `_steering_lock` and steer all running `Checker` slots."""
        async with self._steering_lock:
            if message:
                cleaned_msg = message.strip()
                checker_group = self.workgroups.workgroups_by_name.get(self.checker_workgroup_name)
                checkers = (
                    checker_group.members_of_role(CheckerAgent) if checker_group is not None else []
                )
                if steer:
                    for member in checkers:
                        if member.state == AgentState.RUNNING and await member.preempt_and_steer(
                            cleaned_msg,
                            sender=self.coordinator,
                        ):
                            self._preempted_in_turn.setdefault(member.agent_name, []).append(
                                cleaned_msg
                            )
                if cleaned_msg and cleaned_msg not in self.checkpoint.operator_directives:
                    existing = (self.checkpoint.pending_feedback or "").strip()
                    existing_blocks = {blk.strip() for blk in existing.split("\n\n") if blk.strip()}
                    if cleaned_msg not in existing_blocks:
                        self.checkpoint.pending_feedback = (
                            f"{existing}\n\n{cleaned_msg}" if existing else cleaned_msg
                        )
            if wake_reason not in self.checkpoint.pending_wake_reasons:
                self.checkpoint.pending_wake_reasons.append(wake_reason)
            snapshot = self.snapshot_checkpoint_for_save()
            if snapshot is not None:
                await asyncio.to_thread(self.flush_checkpoint_snapshot, snapshot)
        self.notify_operator_interrupt()

    async def deliver_lead_steering(
        self,
        note: str,
        *,
        interpreted_intent: str | None = None,
        expanded_checks: list[str] | None = None,
        urgent: bool = False,
    ) -> None:
        """Persist durable `steer_checker` directives across zero-history blind resets and wake active slots."""
        cleaned = note.strip()
        merged_directive = format_operator_steering_directive(
            cleaned,
            interpreted_intent=interpreted_intent,
            expanded_checks=expanded_checks,
        )
        async with self._steering_lock:
            self.checkpoint.steering_revision += 1
            self.checkpoint.pending_cycle_state.clear()
            self.checkpoint.pending_batch_verdicts.clear()
            if merged_directive and merged_directive not in self.checkpoint.operator_directives:
                self.checkpoint.operator_directives.append(merged_directive)
            await asyncio.to_thread(
                record_operator_intent,
                self.session_directory,
                source="User note (`Coordinator`)",
                note=cleaned,
                interpreted_intent=interpreted_intent,
                expanded_checks=expanded_checks,
            )
        await self.wake_lead_member(
            "operator_steering",
            merged_directive,
            steer=urgent,
        )

    async def record_active_checker_seats(self) -> None:
        """Persist all active and reserved `checkers` workgroup seats atomically under `_steering_lock`."""
        async with self._steering_lock:
            snapshot = self.snapshot_checkpoint_for_save()
            if snapshot is not None:
                await asyncio.to_thread(self.flush_checkpoint_snapshot, snapshot)
        self.publish_agent_states()

    async def acquire_steering_context(
        self,
        checker: CheckerAgent,
        target_dir: Path,
    ) -> tuple[Path | None, str | None]:
        """Stage `checker.inbox` into `checkpoint.pending_feedback` on the event loop under `_steering_lock`."""
        async with self._steering_lock:
            self._preempted_in_turn.pop(checker.agent_name, None)
            durable_directives = [
                d.strip() for d in self.checkpoint.operator_directives if d and d.strip()
            ]
            feedback_parts: list[str] = []
            if self.checkpoint.pending_feedback:
                cleaned_pending = self.checkpoint.pending_feedback.strip()
                if cleaned_pending and cleaned_pending not in durable_directives:
                    feedback_parts.append(cleaned_pending)
            drained_inbox = False
            checker_group = self.workgroups.workgroups_by_name.get(self.checker_workgroup_name)
            inbox_owners = (
                checker_group.members_of_role(CheckerAgent)
                if checker_group is not None
                else [checker]
            )
            if checker not in inbox_owners:
                inbox_owners = [checker, *inbox_owners]
            for member in inbox_owners:
                for entry in member.pending_inbox():
                    msg = str(entry.get("message") or "").strip()
                    if msg and msg not in feedback_parts and msg not in durable_directives:
                        feedback_parts.append(msg)
                    drained_inbox = True
                if member.inbox:
                    member.inbox.clear()
                    drained_inbox = True
            transient_feedback = "\n\n".join(feedback_parts) if feedback_parts else None
            needs_save = drained_inbox
            if self.checkpoint.pending_feedback != transient_feedback:
                self.checkpoint.pending_feedback = transient_feedback
                needs_save = True
            if needs_save:
                snapshot = self.snapshot_checkpoint_for_save()
                if snapshot is not None:
                    await asyncio.to_thread(self.flush_checkpoint_snapshot, snapshot)
            combined_parts = [*durable_directives, *feedback_parts]
            merged_feedback = "\n\n".join(combined_parts) if combined_parts else None

        local_intent = operator_intent_file_path(self.session_directory)
        has_local_intent = (
            self.session_directory.resolve() != target_dir.resolve()
            and await asyncio.to_thread(local_intent.is_file)
        )
        return (local_intent if has_local_intent else None), merged_feedback

    async def commit_consumed_steering_feedback(
        self,
        consumed_feedback: str | None,
        *,
        checker: CheckerAgent | None = None,
    ) -> None:
        """Clear `consumed_feedback` and completed mid-turn preempted blocks under `_steering_lock`."""
        async with self._steering_lock:
            consumed_blocks = {
                part.strip() for part in (consumed_feedback or "").split("\n\n") if part.strip()
            }
            if checker is not None:
                for mid_msg in self._preempted_in_turn.pop(checker.agent_name, ()):
                    for part in mid_msg.split("\n\n"):
                        if part.strip():
                            consumed_blocks.add(part.strip())
            if not consumed_blocks:
                return
            current = (self.checkpoint.pending_feedback or "").strip()
            if not current:
                return
            remaining_blocks = [
                part.strip()
                for part in current.split("\n\n")
                if part.strip() and part.strip() not in consumed_blocks
            ]
            next_feedback = "\n\n".join(remaining_blocks) or None
            if next_feedback == self.checkpoint.pending_feedback:
                return
            self.checkpoint.pending_feedback = next_feedback
            snapshot = self.snapshot_checkpoint_for_save()
            if snapshot is not None:
                await asyncio.to_thread(self.flush_checkpoint_snapshot, snapshot)

    async def _collect_standalone_directive_texts(self, target_dir: Path) -> tuple[str, ...]:
        """Gather standalone `--task`, local `operator_intent.md`, and `pending_feedback` texts."""
        texts: list[str] = []
        revision = self.task.current_task
        if revision is not None:
            sub = revision.task_submission
            if sub.goal:
                texts.append(sub.goal)
            if sub.task_comments:
                texts.extend(sub.task_comments)
        async with self._steering_lock:
            if self.checkpoint.operator_directives:
                texts.extend(self.checkpoint.operator_directives)
            if self.checkpoint.pending_feedback:
                texts.append(self.checkpoint.pending_feedback)
        if self.session_directory.resolve() != target_dir.resolve():
            local_intent = operator_intent_file_path(self.session_directory)
            intent_text = await asyncio.to_thread(_read_optional_utf8, local_intent)
            if intent_text:
                texts.append(intent_text)
        return tuple(texts)


def _read_optional_utf8(path: Path) -> str:
    """Read UTF-8 text from `path` if it exists, returning `''` on missing or unreadable files."""
    if not path.is_file():
        return ""
    with suppress(OSError, UnicodeError):
        return path.read_text(encoding="utf-8")
    return ""


def _select_standalone_verification_candidates(
    pool_items: Sequence[ExplorationItem],
    directive_texts: Sequence[str],
) -> list[ExplorationItem]:
    """Resolve target candidates for standalone `--reference` blind verification.

    Honors explicit `#<id>` candidate targets in `--task` (`goal`, `task_comments`), local
    `shared/operator_intent.md`, or `steer_checker` feedback; otherwise covers all unsettled
    `pending_confirmation` candidates and `mature` candidates (falling back to active derived
    items or the latest recorded node). When `#0` is the sole matched `#<id>` in prose (such as
    `verify parity against #0`), includes `#0` alongside default derived candidates so promoted
    branches are never skipped.
    """
    valid_items = [it for it in pool_items if it.exploration_id]
    if not valid_items:
        return []
    items_by_id = {it.exploration_id: it for it in valid_items if it.exploration_id}

    default_candidates = [
        it
        for it in valid_items
        if it.exploration_id != BASELINE_ID and it.status in ("pending_confirmation", "mature")
    ]
    if not default_candidates:
        default_candidates = [
            it
            for it in valid_items
            if it.exploration_id != BASELINE_ID and it.status in ACTIVE_EXPLORATION_STATUSES
        ]
    if not default_candidates:
        default_candidates = valid_items[-1:]

    explicit_ids: list[str] = []
    for raw_text in directive_texts:
        if not raw_text:
            continue
        for match in _EXPLICIT_CANDIDATE_ID_RE.finditer(raw_text):
            cid = match.group(1)
            if cid in items_by_id and cid not in explicit_ids:
                explicit_ids.append(cid)

    if not explicit_ids:
        return default_candidates
    if explicit_ids == [BASELINE_ID] and any(
        it.exploration_id != BASELINE_ID for it in default_candidates
    ):
        return [items_by_id[BASELINE_ID], *default_candidates]
    return [items_by_id[cid] for cid in explicit_ids]
