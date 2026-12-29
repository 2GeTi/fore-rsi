# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Single-owner post-`BLIND_CHECK` `mature` deliverable promotion hook runner and fault broadcaster.

Owns background vs synchronous execution, FIFO lock serialization, `.workflow-switch` overlay
dispatch with `<1ms` fault rollback, causal hard timeouts, process-tree reaping, atomic hook log
persistence (`<session>/runtime/hooks/on_mature_promoted-<id>.log`), and Screen-1 alerts:

    BLIND_CHECK commits status='mature' in lineage.sqlite3
        --> MaturePromotionHookRunner.schedule_or_await(item, prior_status=..., wait=...)
            +-- [mid-run: wait=False] --> persist pending ID + spawn FIFO-serialized background Task (<1ms return)
            +-- [finish:  wait=True]  --> await FIFO queue + hook completion before Task.record_stop
    forersi resume activates TaskDefaultWorkflow
        --> MaturePromotionHookRunner.schedule_pending_resume_hooks()
            --> replay unfinished, non-superseded mature hooks in FIFO order (idempotent)
            +-> invoke_overlay_or_workflow_hook(item)
                --> TaskDefaultWorkflow.on_mature_promoted(item)
                    --> execute_default_mature_promotion_hook(workflow, item)
                        --> python shared/on_mature_promoted.py (--session-dir, --exploration-id, --workspace + FRSI_* env)
                        --> write runtime/hooks/on_mature_promoted-<id>.log + non-rollback Screen-1 alerts
"""

from __future__ import annotations

import asyncio
import inspect
import math
import os
import re
import shlex
import sys
from collections.abc import Iterable, Sequence
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger

from forersi.reporting import BASELINE_ID
from forersi.utils.paths import safe_expanduser, write_private_text
from forersi.utils.process import BACKGROUND_PROCESS_FLAGS, terminate_process_tree
from forersi.workflow_runtimes.evaluation.ladder import private_eval_directory_for_item
from forersi.workflow_runtimes.exploration_pool import (
    canonical_valid_conditions,
    item_settlement_order_key,
)
from forersi.workflow_runtimes.runtime.run_settlement import drain_tasks_uncancelled

from .overlay import OVERLAY_HOOK_RUNTIME_ERRORS

if TYPE_CHECKING:
    from forersi.workflow_runtimes.exploration_pool import ExplorationItem

    from .workflow import TaskDefaultWorkflow

__all__ = [
    "DEFAULT_MATURE_PROMOTION_HOOK_TIMEOUT_SECONDS",
    "HOOKS_DIR_NAME",
    "MATURE_PROMOTION_HOOK_CLI_FLAGS",
    "MATURE_PROMOTION_HOOK_ENV_VARS",
    "MATURE_PROMOTION_HOOK_FILENAME",
    "MATURE_PROMOTION_HOOK_TIMEOUT_ENV_VAR",
    "MAX_MATURE_PROMOTION_HOOK_TIMEOUT_SECONDS",
    "MaturePromotionHookRunner",
    "execute_default_mature_promotion_hook",
    "format_mature_promotion_hook_contract",
    "publish_runtime_hook_alert",
]

HOOKS_DIR_NAME = "hooks"
MATURE_PROMOTION_HOOK_FILENAME = "on_mature_promoted.py"
MATURE_PROMOTION_HOOK_CLI_FLAGS: tuple[str, ...] = (
    "--session-dir",
    "--exploration-id",
    "--workspace",
)
MATURE_PROMOTION_HOOK_ENV_VARS: tuple[str, ...] = (
    "FRSI_SESSION_DIR",
    "FRSI_EXPLORATION_ID",
    "FRSI_WORKSPACE",
    "FRSI_ITEM_DIR",
    "FRSI_ARTIFACTS_DIR",
    "FRSI_PRIVATE_EVAL_DIR",
)
MATURE_PROMOTION_HOOK_TIMEOUT_ENV_VAR = "FRSI_MATURE_HOOK_TIMEOUT_SECONDS"
# Post-promotion hooks such as `shared/on_mature_promoted.py` may wait up to ~10 min
# (`--slot-wait-seconds 600`) for a contended evaluation slot and then execute a clean-room full
# multi-benchmark rebuild + global deliverable commit (~15-20 min), so the default hard timeout is
# 30 min (1800s) and scales up to 45 min (2700s) for long full-evaluation nodes.
DEFAULT_MATURE_PROMOTION_HOOK_TIMEOUT_SECONDS = 1800.0
MAX_MATURE_PROMOTION_HOOK_TIMEOUT_SECONDS = 2700.0
_PYTHON_BIN_PATH_RE = re.compile(
    r"""(?:"(?P<dq>(?:[A-Za-z]:)?[^"\r\n;&|><()]+(?:[/\\](?:bin|Scripts)[/\\]python(?:\d+(?:\.\d+)*)?(?:\.exe)?))"|'(?P<sq>(?:[A-Za-z]:)?[^'\r\n;&|><()]+(?:[/\\](?:bin|Scripts)[/\\]python(?:\d+(?:\.\d+)*)?(?:\.exe)?))'|(?P<plain>(?:[A-Za-z]:)?[^\s'"`;&|><()]+(?:[/\\](?:bin|Scripts)[/\\]python(?:\d+(?:\.\d+)*)?(?:\.exe)?)))""",
    re.IGNORECASE,
)
_VENV_ASSIGN_RE = re.compile(
    r"""VIRTUAL_ENV=(?:"(?P<dq>[^"\r\n;&|><()]+)"|'(?P<sq>[^'\r\n;&|><()]+)'|(?P<plain>[^\s'"`;&|><()]+))"""
)


def format_mature_promotion_hook_contract() -> str:
    """Format the single-source CLI flags and `FRSI_*` environment contract for `on_mature_promoted.py`."""
    flag_placeholders = {
        "--session-dir": "<dir>",
        "--exploration-id": "<id>",
        "--workspace": "<dir>",
    }
    cli_spec = " ".join(
        f"{flag} {flag_placeholders.get(flag, '<value>')}"
        for flag in MATURE_PROMOTION_HOOK_CLI_FLAGS
    )
    env_spec = ", ".join(MATURE_PROMOTION_HOOK_ENV_VARS)
    return f"CLI `{cli_spec}` (no other required CLI args) + env `{env_spec}`"


def _canonical_mature_scores(item: ExplorationItem) -> dict[tuple[str, str, str, str], float]:
    """Return oriented canonical global `status='valid'` scores for `item`."""
    valid_conds = set(canonical_valid_conditions(item.measurements))
    if not valid_conds:
        return {}
    scores: dict[tuple[str, str, str, str], float] = {}
    for measurement in item.measurements:
        if (
            measurement.status != "valid"
            or measurement.value is None
            or measurement.condition not in valid_conds
            or (measurement.scope and measurement.scope.strip().lower() != "global")
        ):
            continue
        key = (
            measurement.condition,
            measurement.metric,
            measurement.unit,
            measurement.direction,
        )
        oriented = (
            float(measurement.value)
            if measurement.direction == "higher"
            else -float(measurement.value)
        )
        prev = scores.get(key)
        if prev is None or oriented > prev:
            scores[key] = oriented
    return scores


def _item_qualifies_for_global_export(
    item: ExplorationItem,
    pool_items: Sequence[ExplorationItem],
) -> bool:
    """Return True when `item` should trigger global deliverable export without regressing leaders.

    Qualifies when:
      - the pool has zero canonical `valid` `mature` nodes yet (milestone/non-metric pools), OR
      - `item` meets or sets the canonical `mature` high on at least one canonical metric, OR
      - `item` lies on the canonical `mature` Pareto frontier (not strictly dominated by any
        single peer `mature` node covering all of `item`'s canonical keys).
    """
    mature_scores_by_id: dict[str, dict[tuple[str, str, str, str], float]] = {}
    for other in pool_items:
        if (
            other.status == "mature"
            and other.exploration_id
            and (sc := _canonical_mature_scores(other))
        ):
            mature_scores_by_id[other.exploration_id.strip()] = sc
    if not mature_scores_by_id:
        return True
    item_scores = _canonical_mature_scores(item)
    if not item_scores:
        return False
    eid = (item.exploration_id or "").strip()
    peer_scores = [sc for mid, sc in mature_scores_by_id.items() if mid != eid]
    if not peer_scores:
        return True
    for key, val in item_scores.items():
        peer_vals = [sc[key] for sc in peer_scores if key in sc]
        if not peer_vals or val >= max(peer_vals) - 1e-12:
            return True
    dominated = any(
        peer.keys() >= item_scores.keys()
        and all(peer[k] >= item_scores[k] - 1e-12 for k in item_scores)
        and any(peer[k] > item_scores[k] + 1e-12 for k in item_scores)
        for peer in peer_scores
    )
    return not dominated


def _is_usable_python_executable(candidate: Path) -> bool:
    """Return `True` when `candidate` is an existing executable Python binary on disk."""
    if not candidate.is_file():
        return False
    name_low = candidate.name.lower()
    if not name_low.startswith("python"):
        return False
    return os.name == "nt" or os.access(candidate, os.X_OK)


def _abspath_preserve_symlink(path: Path) -> Path:
    """Return an absolute normalized path WITHOUT dereferencing a virtualenv `bin/python` symlink."""
    return Path(os.path.abspath(path))


def _is_isolated_env_python(python_exe: Path, envs_dir: Path | None = None) -> bool:
    """Return `True` when `python_exe` belongs to a virtualenv, conda env, or `<shared_cache>/envs/`."""
    bin_dir = python_exe.parent
    env_root = bin_dir.parent
    if bin_dir.name.lower() in ("bin", "scripts") and (
        (env_root / "pyvenv.cfg").is_file() or (env_root / "conda-meta").is_dir()
    ):
        return True
    if envs_dir is not None:
        with suppress(OSError, ValueError):
            if python_exe.is_relative_to(_abspath_preserve_symlink(envs_dir)):
                return True
    return False


def _is_same_executable(candidate: Path, host_python: Path) -> bool:
    """Return `True` when `candidate` points to the exact same path as ForeRSI's own interpreter."""
    return os.path.normcase(str(_abspath_preserve_symlink(candidate))) == os.path.normcase(
        str(_abspath_preserve_symlink(host_python))
    )


def _venv_python_in_dir(env_dir: Path) -> Path | None:
    """Return the Python executable inside virtual environment directory `env_dir`, if present."""
    candidates = (
        (env_dir / "Scripts" / "python.exe", env_dir / "bin" / "python3", env_dir / "bin" / "python")
        if os.name == "nt"
        else (env_dir / "bin" / "python3", env_dir / "bin" / "python", env_dir / "Scripts" / "python.exe")
    )
    for cand in candidates:
        if _is_usable_python_executable(cand):
            return _abspath_preserve_symlink(cand)
    return None


def _strip_matching_quotes(raw: str) -> str:
    """Strip one pair of matching surrounding single or double quotes when present."""
    cleaned = raw.strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in ("'", '"'):
        return cleaned[1:-1]
    return cleaned


def _python_from_shebang(script_path: Path) -> Path | None:
    """Extract an explicit concrete Python executable from line 1 `#!` of `script_path`."""
    with suppress(OSError, UnicodeError):
        with script_path.open("rb") as fh:
            first_line = fh.readline(512).decode("utf-8", errors="ignore").strip()
        if not first_line.startswith("#!"):
            return None
        body = first_line[2:].strip()
        if not body:
            return None
        # Check the whole unquoted shebang line first so unquoted paths with spaces work.
        direct = safe_expanduser(_strip_matching_quotes(body))
        if (
            direct is not None
            and direct.name.lower() != "env"
            and direct.is_absolute()
            and _is_usable_python_executable(direct)
        ):
            return _abspath_preserve_symlink(direct)
        try:
            parts = shlex.split(body, posix=(os.name != "nt"))
        except ValueError:
            parts = body.split()
        if not parts:
            return None
        head = safe_expanduser(_strip_matching_quotes(parts[0]))
        if head is None or head.name.lower() == "env":
            return None
        if head.is_absolute() and _is_usable_python_executable(head):
            return _abspath_preserve_symlink(head)
    return None


def _python_from_command_strings(
    commands: Iterable[str],
    *,
    envs_dir: Path | None = None,
    prefer_isolated_only: bool = False,
) -> Path | None:
    """Find the best existing task-environment Python executable referenced in `commands`.

    Always prefers task virtualenvs / conda envs (excluding ForeRSI's own `sys.executable`) ahead
    of bare system interpreters so prose mentioning `/usr/bin/python3` never shadows a task venv.
    """
    host_python = Path(sys.executable)
    fallback_system: Path | None = None
    for raw_cmd in commands:
        if not raw_cmd or not raw_cmd.strip():
            continue
        for match in _PYTHON_BIN_PATH_RE.finditer(raw_cmd):
            raw_path = match.group("dq") or match.group("sq") or match.group("plain") or ""
            if not raw_path:
                continue
            cand = safe_expanduser(raw_path)
            if cand is None or not cand.is_absolute() or not _is_usable_python_executable(cand):
                continue
            normalized = _abspath_preserve_symlink(cand)
            if _is_same_executable(normalized, host_python):
                continue
            if _is_isolated_env_python(normalized, envs_dir=envs_dir):
                return normalized
            if fallback_system is None and not prefer_isolated_only:
                fallback_system = normalized
        for match in _VENV_ASSIGN_RE.finditer(raw_cmd):
            raw_dir = match.group("dq") or match.group("sq") or match.group("plain") or ""
            if not raw_dir:
                continue
            venv_dir = safe_expanduser(raw_dir)
            if (
                venv_dir is not None
                and venv_dir.is_absolute()
                and (found := _venv_python_in_dir(venv_dir)) is not None
                and not _is_same_executable(found, host_python)
            ):
                return found
    return fallback_system


def _resolve_promotion_hook_python(
    workflow: TaskDefaultWorkflow,
    item: ExplorationItem,
    script_path: Path,
) -> Path:
    """Resolve the task-environment Python interpreter for `shared/on_mature_promoted.py`.

    Resolution order (single deterministic chain, cross-platform):
      1. Explicit concrete `#!` Python shebang on `script_path`.
      2. Python binary observed in `item.experiment_commands`, baseline `#0`'s `experiment_commands`,
         or the active `DeterministicEvalContract` commands (preferring isolated task venvs).
      3. Task virtualenv/conda Python referenced in `shared/experiment_runbook.md` or an
         unambiguous single virtualenv under `<shared_cache>/envs/`.
      4. `sys.executable` fallback.
    """
    if shebang_py := _python_from_shebang(script_path):
        return shebang_py

    raw_envs_dir = getattr(getattr(workflow, "shared_cache", None), "envs_dir", None)
    envs_dir = raw_envs_dir if isinstance(raw_envs_dir, Path) else None

    command_sources: list[str] = list(item.experiment_commands)
    if (item.exploration_id or "").strip() != BASELINE_ID:
        with suppress(FileNotFoundError, OSError, ValueError):
            baseline_item = workflow.exploration_pool.get(BASELINE_ID)
            command_sources.extend(baseline_item.experiment_commands)
    contract = getattr(getattr(workflow, "experiments", None), "deterministic", None)
    active_contract = getattr(contract, "contract", None)
    if active_contract is not None:
        for attr in ("command", "precheck_command"):
            if isinstance(cmd := getattr(active_contract, attr, None), str) and cmd.strip():
                command_sources.append(cmd)
        if (ladder := getattr(active_contract, "ladder", None)) is not None:
            for rung in getattr(ladder, "rungs", ()) or ():
                if isinstance(cmd := getattr(rung, "command", None), str) and cmd.strip():
                    command_sources.append(cmd)
    if cmd_py := _python_from_command_strings(command_sources, envs_dir=envs_dir):
        return cmd_py

    runbook_path = getattr(workflow, "runbook_path", None)
    if isinstance(runbook_path, Path) and runbook_path.is_file():
        with suppress(OSError, UnicodeError):
            runbook_text = runbook_path.read_text(encoding="utf-8", errors="ignore")[:65_536]
            if rb_py := _python_from_command_strings(
                (runbook_text,),
                envs_dir=envs_dir,
                prefer_isolated_only=True,
            ):
                return rb_py

    if envs_dir is not None and envs_dir.is_dir():
        found_envs: list[Path] = []
        with suppress(OSError):
            for entry in sorted(envs_dir.iterdir()):
                if entry.is_dir() and (env_py := _venv_python_in_dir(entry)) is not None:
                    found_envs.append(env_py)
        if len(found_envs) == 1:
            return found_envs[0]

    return Path(sys.executable)


def _apply_venv_environment(env: dict[str, str], python_exe: Path) -> None:
    """Propagate `VIRTUAL_ENV` and prepend the virtualenv bin dir to `PATH` when `python_exe` is in a venv."""
    bin_dir = python_exe.parent
    venv_root = bin_dir.parent
    if bin_dir.name.lower() in ("bin", "scripts") and (venv_root / "pyvenv.cfg").is_file():
        env["VIRTUAL_ENV"] = str(venv_root)
        existing_path = env.get("PATH", "")
        bin_str = str(bin_dir)
        parts = existing_path.split(os.pathsep) if existing_path else []
        if bin_str not in parts:
            env["PATH"] = f"{bin_str}{os.pathsep}{existing_path}" if existing_path else bin_str


class MaturePromotionHookRunner:
    """Single owner of FIFO-serialized background and synchronous `on_mature_promoted` executions."""

    def __init__(self, workflow: TaskDefaultWorkflow) -> None:
        self.workflow = workflow
        self.execution_lock = asyncio.Lock()
        self.in_flight_tasks: dict[str, asyncio.Task[Path | None]] = {}
        self._pending_ids: list[str] = []

    def restore_from_checkpoint(self) -> None:
        """Restore persisted unfinished `on_mature_promoted` exploration IDs from `checkpoint.json`."""
        saved = getattr(self.workflow.checkpoint, "pending_promotion_hook_ids", ())
        self._pending_ids = list(
            dict.fromkeys(str(raw_id).strip() for raw_id in saved if str(raw_id).strip())
        )

    def snapshot_pending_ids(self) -> list[str]:
        """Return FIFO-ordered unfinished `on_mature_promoted` exploration IDs for `checkpoint.json`."""
        return list(self._pending_ids)

    def _mark_pending(self, exploration_id: str) -> None:
        if exploration_id and exploration_id not in self._pending_ids:
            self._pending_ids.append(exploration_id)
            self.workflow.save_checkpoint()

    def _clear_pending(self, exploration_id: str) -> None:
        if exploration_id in self._pending_ids:
            self._pending_ids = [eid for eid in self._pending_ids if eid != exploration_id]
            if not self.workflow.standby and not self.workflow.storage_abandoned:
                self.workflow.save_checkpoint()

    def _should_clear_pending_after_run(self, exploration_id: str, *, succeeded: bool) -> bool:
        if not succeeded:
            return False
        if self.script_path().is_file() and not self._has_custom_override(exploration_id):
            return _is_completed_promotion_hook_log(self.log_path(exploration_id))
        return True

    def _enqueue_hook_task(self, item: ExplorationItem) -> asyncio.Task[Path | None]:
        eid = (item.exploration_id or "").strip()
        if existing := self.in_flight_tasks.get(eid):
            return existing
        self._mark_pending(eid)

        async def execute_serialized() -> Path | None:
            try:
                async with self.execution_lock:
                    result, succeeded = await self.invoke_overlay_or_workflow_hook(item)
                if self._should_clear_pending_after_run(eid, succeeded=succeeded):
                    self._clear_pending(eid)
                return result
            finally:
                self.in_flight_tasks.pop(eid, None)

        hook_task = asyncio.create_task(
            execute_serialized(),
            name=f"on-mature-promoted-{eid}",
        )
        self.in_flight_tasks[eid] = hook_task
        return hook_task

    async def schedule_or_await(
        self,
        item: ExplorationItem,
        *,
        prior_status: str,
        wait: bool,
    ) -> Path | None:
        """Schedule `on_mature_promoted` in the background on mid-run promotions, or await synchronously on `finish`.

        Serializes executions across `self.execution_lock` in exact `BLIND_CHECK` approval order so
        an earlier slow clean-room rebuild never overwrites a newer promoted node's global
        deliverable, while `wait=True` drains queued and active promotion hooks before
        `Task.record_stop` latches session completion. Screen-only (`reference`), unmeasured, or
        dominated lower-scoring `mature` nodes skip global deliverable export once the pool already
        contains a higher-scoring canonical `status="valid"` `mature` leader.
        """
        eid = (item.exploration_id or "").strip()
        eligible = (
            bool(eid)
            and prior_status != "mature"
            and item.status == "mature"
            and item.reused_from is None
            and not self._should_suppress_global_export(item)
        )
        if not eligible:
            if wait:
                await self.drain()
            return None

        if existing := self.in_flight_tasks.get(eid):
            return await existing if wait else None

        if not self._has_configured_hook(eid):
            if wait:
                await self.drain()
            return None

        hook_task = self._enqueue_hook_task(item)
        if wait:
            return await hook_task
        return None

    def schedule_pending_resume_hooks(self) -> tuple[str, ...]:
        """Re-enqueue unfinished, non-superseded `mature` promotion hooks after `forersi resume`.

        Called by `TaskDefaultWorkflow.run_workflow` right after activation so hooks interrupted by
        pause/`SIGTERM`/`SIGKILL` (including pre-upgrade paused sessions without
        `pending_promotion_hook_ids`) always finish idempotently in FIFO order without allowing an
        older superseded node to overwrite a newer leader's global deliverable.
        """
        wf = self.workflow
        if wf.standby or wf.storage_abandoned or wf.should_stop_execution():
            return ()
        deferred_closeout_id = (
            (wf.checkpoint.pending_closeout_candidate_id or "").strip()
            if wf.checkpoint.pending_closeout_hook_due
            else ""
        )
        pool_items = wf.exploration_pool.list()
        ordered_pool_items = [
            item
            for _, item in sorted(
                enumerate(pool_items),
                key=lambda entry: item_settlement_order_key(entry[0], entry[1]),
            )
        ]
        # Include `deferred_closeout_id` in the supersession set so older nodes covered by a
        # pending closeout candidate do not replay prematurely, while skipping scheduling it itself.
        mature_leaders: list[ExplorationItem] = []
        for item in ordered_pool_items:
            eid = (item.exploration_id or "").strip()
            if not eid or item.status != "mature" or item.reused_from is not None:
                continue
            if not _item_qualifies_for_global_export(item, ordered_pool_items):
                continue
            mature_leaders.append(item)

        if not mature_leaders:
            if self._pending_ids:
                self._pending_ids.clear()
                wf.save_checkpoint()
            return ()

        # Stage: filter out older nodes superseded by later settled `mature` leaders whose canonical
        # scores match or beat the older node on every one of its canonical conditions/metrics.
        non_superseded: list[ExplorationItem] = []
        leader_scores = [_canonical_mature_scores(leader) for leader in mature_leaders]
        for idx, item in enumerate(mature_leaders):
            later_score_maps = leader_scores[idx + 1 :]
            item_scores = leader_scores[idx]
            if item_scores:
                if later_score_maps and all(
                    any(
                        (later_val := later_map.get(key)) is not None and later_val >= val - 1e-12
                        for later_map in later_score_maps
                    )
                    for key, val in item_scores.items()
                ):
                    continue
            elif later_score_maps:
                continue
            non_superseded.append(item)

        pending_set = set(self._pending_ids)
        has_default_script = self.script_path().is_file()
        to_schedule: list[ExplorationItem] = []
        for item in non_superseded:
            eid = (item.exploration_id or "").strip()
            if eid == deferred_closeout_id or eid in self.in_flight_tasks:
                continue
            if not self._has_configured_hook(eid):
                continue
            if self._has_custom_override(eid):
                if eid in pending_set:
                    to_schedule.append(item)
            elif has_default_script and not _is_completed_promotion_hook_log(self.log_path(eid)):
                to_schedule.append(item)

        retained_ids = [
            (item.exploration_id or "").strip()
            for item in non_superseded
            if (item.exploration_id or "").strip() != deferred_closeout_id
            and (item.exploration_id or "").strip() in self.in_flight_tasks
        ]
        for item in to_schedule:
            eid = (item.exploration_id or "").strip()
            if eid not in retained_ids:
                retained_ids.append(eid)
        if retained_ids != self._pending_ids:
            self._pending_ids = retained_ids
            wf.save_checkpoint()

        scheduled_ids: list[str] = []
        for item in to_schedule:
            eid = (item.exploration_id or "").strip()
            self._enqueue_hook_task(item)
            scheduled_ids.append(eid)
        if scheduled_ids:
            ids_str = ", ".join(f"#{eid}" for eid in scheduled_ids)
            logger.info(
                "Resuming {} unfinished `on_mature_promoted` hook(s) on startup: {}",
                len(scheduled_ids),
                ids_str,
            )
        return tuple(scheduled_ids)

    async def execute_confirmed_closeout_hook(
        self,
        item: ExplorationItem,
    ) -> Path | None:
        """Execute `on_mature_promoted` synchronously after `VERIFY_CLOSEOUT` approval (safe across `forersi resume`)."""
        eid = (item.exploration_id or "").strip()
        if (
            not eid
            or item.status != "mature"
            or item.reused_from is not None
            or self._should_suppress_global_export(item)
        ):
            await self.drain()
            return None

        if existing := self.in_flight_tasks.get(eid):
            return await existing

        if not self._has_configured_hook(eid):
            await self.drain()
            return None

        await self.drain()
        return await self._enqueue_hook_task(item)

    async def drain(self, *, force_cancel: bool = False) -> None:
        """Wait for background `on_mature_promoted` hooks on session exit, or reap subprocess trees on abort."""
        pending = [task for task in self.in_flight_tasks.values() if not task.done()]
        if not pending:
            return
        abort_hooks = (
            force_cancel
            or self.workflow.stop_requested.is_set()
            or self.workflow.is_operator_host_stopping()
            or (self.workflow.shutting_down and not self.workflow.is_concluding_as_completed())
        )
        if abort_hooks:
            if await drain_tasks_uncancelled(pending, cancel=True):
                raise asyncio.CancelledError()
            return

        gather_task = asyncio.ensure_future(asyncio.gather(*pending, return_exceptions=True))
        stop_task = asyncio.create_task(self.workflow.stop_requested.wait())
        try:
            done, _ = await asyncio.wait(
                {gather_task, stop_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if stop_task in done and not gather_task.done():
                for task_handle in pending:
                    if not task_handle.done():
                        task_handle.cancel()
                await gather_task
        finally:
            stop_task.cancel()
            await asyncio.gather(stop_task, return_exceptions=True)

    # ------------------------------------------------------------------
    # Read-only script, log path, and causal timeout queries
    # ------------------------------------------------------------------

    def script_path(self) -> Path:
        """Return `<session>/shared/on_mature_promoted.py`."""
        filename = getattr(
            self.workflow,
            "MATURE_PROMOTION_HOOK_FILENAME",
            MATURE_PROMOTION_HOOK_FILENAME,
        )
        return (self.workflow.shared_directory / filename).resolve()

    def _should_suppress_global_export(self, item: ExplorationItem) -> bool:
        """Return True when `item` is dominated by or lacks canonical metrics vs current `mature` leaders."""
        return not _item_qualifies_for_global_export(item, self.workflow.exploration_pool.list())

    def _has_custom_override(self, exploration_id: str) -> bool:
        """Return True when a workflow subclass or active node overlay overrides `on_mature_promoted`."""
        from .workflow import TaskDefaultWorkflow

        overlay = self.workflow.overlay_for_node(exploration_id)
        return type(self.workflow).on_mature_promoted is not TaskDefaultWorkflow.on_mature_promoted or (
            overlay is not None
            and getattr(overlay.workflow_cls, "on_mature_promoted", None)
            not in (
                None,
                TaskDefaultWorkflow.on_mature_promoted,
                type(self.workflow).on_mature_promoted,
            )
        )

    def _has_configured_hook(self, exploration_id: str) -> bool:
        """Return True when `<session>/shared/on_mature_promoted.py` or a custom subclass/overlay hook exists."""
        return self._has_custom_override(exploration_id) or self.script_path().is_file()

    def log_path(self, exploration_id: str) -> Path:
        """Return `<session>/runtime/hooks/on_mature_promoted-<id>.log` (written only on clean completion)."""
        return (
            self.workflow.runtime_directory
            / HOOKS_DIR_NAME
            / f"on_mature_promoted-{exploration_id.strip()}.log"
        ).resolve()

    def next_failed_attempt_log_path(self, exploration_id: str) -> Path:
        """Return the next unused `<session>/runtime/hooks/on_mature_promoted-<id>.attempt-<N>.log` path."""
        hooks_dir = (self.workflow.runtime_directory / HOOKS_DIR_NAME).resolve()
        clean_id = exploration_id.strip()
        attempt = 1
        while (candidate := hooks_dir / f"on_mature_promoted-{clean_id}.attempt-{attempt}.log").exists():
            attempt += 1
        return candidate

    def timeout_seconds(self, item: ExplorationItem) -> float:
        """Return the causal hard timeout (in seconds) for `on_mature_promoted` on `item`.

        Respects `FRSI_MATURE_HOOK_TIMEOUT_SECONDS` when set; otherwise budgets `600s` for shared
        evaluation-slot acquisition (`--slot-wait-seconds 600`) plus `1.5x` the node's own measured
        or estimated evaluation runtime for clean-room full rebuild and global artifact verification,
        bounded between `mature_promotion_hook_default_timeout_seconds` (1800s = 30 min) and
        `mature_promotion_hook_max_timeout_seconds` (2700s = 45 min).
        """
        raw_env = os.environ.get(MATURE_PROMOTION_HOOK_TIMEOUT_ENV_VAR, "").strip()
        if raw_env:
            with suppress(ValueError):
                parsed = float(raw_env)
                if math.isfinite(parsed) and parsed >= 1.0:
                    return parsed
        default_floor = float(
            getattr(
                self.workflow,
                "mature_promotion_hook_default_timeout_seconds",
                DEFAULT_MATURE_PROMOTION_HOOK_TIMEOUT_SECONDS,
            )
        )
        max_ceiling = float(
            getattr(
                self.workflow,
                "mature_promotion_hook_max_timeout_seconds",
                MAX_MATURE_PROMOTION_HOOK_TIMEOUT_SECONDS,
            )
        )
        measured_eval_seconds = max(
            float(item.total_experiment_seconds()),
            float(item.estimated_seconds or 0),
        )
        return min(max_ceiling, max(default_floor, 600.0 + 1.5 * measured_eval_seconds))

    # ------------------------------------------------------------------
    # Overlay-aware hook dispatch with `<1ms` fault rollback
    # ------------------------------------------------------------------

    async def invoke_overlay_or_workflow_hook(
        self,
        item: ExplorationItem,
    ) -> tuple[Path | None, bool]:
        """Dispatch `on_mature_promoted` across node overlays or `workflow`, returning `(result, succeeded)`."""
        from .workflow import TaskDefaultWorkflow

        eid = (item.exploration_id or "").strip()
        target = self.workflow.overlay_for_node(eid)
        if target is not None:
            candidate_fn = getattr(target.workflow_cls, "on_mature_promoted", None)
            root_fn = getattr(type(self.workflow), "on_mature_promoted", None)
            base_fn = getattr(TaskDefaultWorkflow, "on_mature_promoted", None)
            if (
                callable(candidate_fn)
                and candidate_fn is not root_fn
                and candidate_fn is not base_fn
            ):
                try:
                    raw = candidate_fn(target.delegate, item)
                    resolved = await raw if inspect.isawaitable(raw) else raw
                    return (resolved if isinstance(resolved, Path) else None), True
                except (*OVERLAY_HOOK_RUNTIME_ERRORS, ValueError) as error:
                    self.workflow.rollback_overlay(target, "on_mature_promoted", error)

        try:
            return await self.workflow.on_mature_promoted(item), True
        except (*OVERLAY_HOOK_RUNTIME_ERRORS, ValueError) as error:
            alert = f"on_mature_promoted hook raised {type(error).__name__} on #{eid}: {error}"
            logger.warning("{}", alert)
            publish_runtime_hook_alert(self.workflow, alert)
            return None, False


def _is_completed_promotion_hook_log(log_path: Path) -> bool:
    """Return `True` only when `log_path` records a clean `exit_code: 0` non-cancelled completion."""
    if not log_path.is_file():
        return False
    try:
        raw_text = log_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    header_fields: dict[str, str] = {}
    for line in raw_text.splitlines():
        if line.strip() == "--- output ---":
            break
        if ":" in line:
            key, _, val = line.partition(":")
            header_fields[key.strip().lower()] = val.strip()
    if header_fields.get("cancelled", "").lower() == "true":
        return False
    if header_fields.get("timed_out", "").lower() == "true":
        return False
    if header_fields.get("launch_error", ""):
        return False
    if header_fields.get("status", "").lower() in ("failed", "cancelled", "timed_out"):
        return False
    return header_fields.get("exit_code") == "0"


async def execute_default_mature_promotion_hook(
    workflow: TaskDefaultWorkflow,
    item: ExplorationItem,
) -> Path | None:
    """Execute `<session>/shared/on_mature_promoted.py` idempotently with bounded timeout and process-tree cleanup.

    Completion invariant:
        Only writes the canonical `<session>/runtime/hooks/on_mature_promoted-<id>.log` atomically
        after `exit_code == 0` with no timeout, cancellation, or launch error. Interrupted or failed
        attempts persist diagnostics under `on_mature_promoted-<id>.attempt-<N>.log` so `forersi
        resume` and `VERIFY_CLOSEOUT` always retry unfinished deliverable publication.
    """
    eid = (item.exploration_id or "").strip()
    if not eid:
        return None
    runner = workflow.promotion_hooks
    script_path = runner.script_path()
    if not script_path.is_file():
        return None
    log_path = runner.log_path(eid)
    if _is_completed_promotion_hook_log(log_path):
        return log_path

    session_dir_str = str(workflow.session_directory.resolve())
    workspace_str = (
        str(Path(item.code_workspace_path).resolve()) if item.code_workspace_path else ""
    )
    item_dir_str = str(workflow.exploration_pool.item_directory(eid, item.name).resolve())
    artifacts_dir_str = str((Path(item_dir_str) / "artifacts").resolve())
    private_eval_dir_str = str(
        private_eval_directory_for_item(workflow.session_directory, eid)
    )
    timeout_seconds = runner.timeout_seconds(item)
    python_executable = _resolve_promotion_hook_python(workflow, item, script_path)
    cli_values = {
        "--session-dir": session_dir_str,
        "--exploration-id": eid,
        "--workspace": workspace_str,
    }
    argv = [str(python_executable), str(script_path)]
    for flag in MATURE_PROMOTION_HOOK_CLI_FLAGS:
        argv.extend((flag, cli_values[flag]))
    env_values = {
        "FRSI_SESSION_DIR": session_dir_str,
        "FRSI_EXPLORATION_ID": eid,
        "FRSI_WORKSPACE": workspace_str,
        "FRSI_ITEM_DIR": item_dir_str,
        "FRSI_ARTIFACTS_DIR": artifacts_dir_str,
        "FRSI_PRIVATE_EVAL_DIR": private_eval_dir_str,
    }
    hook_env = {
        **os.environ,
        "PYTHONUTF8": "1",
        **{key: env_values[key] for key in MATURE_PROMOTION_HOOK_ENV_VARS},
    }
    _apply_venv_environment(hook_env, python_executable)

    timed_out = False
    exit_code: int | None = None
    output_text = ""
    launch_error = ""
    proc: asyncio.subprocess.Process | None = None

    try:
        proc = await asyncio.create_subprocess_exec(
            *argv,
            cwd=session_dir_str,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            env=hook_env,
            start_new_session=(sys.platform != "win32"),
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
        try:
            async with asyncio.timeout(timeout_seconds):
                raw_out, _ = await proc.communicate()
            output_text = raw_out.decode("utf-8", errors="replace")
            exit_code = proc.returncode
        except TimeoutError:
            timed_out = True
            await terminate_process_tree(proc, timeout=1.0)
            if proc.stdout is not None:
                with suppress(OSError, RuntimeError, TimeoutError):
                    async with asyncio.timeout(0.5):
                        partial = await proc.stdout.read()
                    output_text = partial.decode("utf-8", errors="replace")
            exit_code = proc.returncode
    except asyncio.CancelledError:
        if proc is not None:
            await terminate_process_tree(proc, timeout=1.0)
            exit_code = proc.returncode
        attempt_log_path = runner.next_failed_attempt_log_path(eid)
        cancel_lines = [
            "status: cancelled",
            f"exploration_id: {eid}",
            f"script_path: {script_path}",
            f"python_executable: {python_executable}",
            f"session_dir: {session_dir_str}",
            f"item_dir: {item_dir_str}",
            f"artifacts_dir: {artifacts_dir_str}",
            f"private_eval_dir: {private_eval_dir_str}",
            f"workspace: {workspace_str}",
            f"timeout_seconds: {timeout_seconds}",
            "cancelled: True",
            f"exit_code: {exit_code}",
            "--- output ---",
            output_text.rstrip(),
        ]
        write_private_text(attempt_log_path, "\n".join(cancel_lines).rstrip() + "\n")
        raise
    except OSError as error:
        launch_error = str(error)

    succeeded = not launch_error and not timed_out and exit_code == 0
    target_log_path = log_path if succeeded else runner.next_failed_attempt_log_path(eid)
    log_lines = [
        f"status: {'completed' if succeeded else ('timed_out' if timed_out else 'failed')}",
        f"exploration_id: {eid}",
        f"script_path: {script_path}",
        f"python_executable: {python_executable}",
        f"session_dir: {session_dir_str}",
        f"item_dir: {item_dir_str}",
        f"artifacts_dir: {artifacts_dir_str}",
        f"private_eval_dir: {private_eval_dir_str}",
        f"workspace: {workspace_str}",
        f"timeout_seconds: {timeout_seconds}",
        f"timed_out: {timed_out}",
        f"exit_code: {exit_code}",
    ]
    if launch_error:
        log_lines.append(f"launch_error: {launch_error}")
    log_lines.append("--- output ---")
    log_lines.append(output_text.rstrip())
    write_private_text(target_log_path, "\n".join(log_lines).rstrip() + "\n")

    if not succeeded:
        failure_reason = (
            f"launch_error={launch_error}"
            if launch_error
            else (
                f"timed_out after {timeout_seconds:.0f}s" if timed_out else f"exit_code={exit_code}"
            )
        )
        alert = (
            f"Post-promotion hook `{script_path.name}` failed on mature node #{eid} "
            f"({failure_reason}; log: `{target_log_path}`; expected {format_mature_promotion_hook_contract()})."
        )
        logger.warning("{}", alert)
        publish_runtime_hook_alert(workflow, alert)
    return target_log_path


def publish_runtime_hook_alert(workflow: TaskDefaultWorkflow, message: str) -> None:
    """Wake `Watchdog` (`Trigger signals`) and post a Screen-1 `Workflow notices` / inbox alert."""
    cleaned = message.strip()
    if not cleaned:
        return
    workflow.request_watchdog_review(cleaned, urgent=True)
    workflow.shared_docs.append_message(
        sender="workflow",
        scope="global",
        audience="global",
        message=cleaned,
    )
    delivered_experimenter = False
    for member in tuple(workflow.agent_scheduler.active_agents):
        if member.role_name in ("Experimenter", "Watchdog"):
            member.add_to_inbox(cleaned, sender="workflow")
            if member.role_name == "Experimenter":
                delivered_experimenter = True
    if delivered_experimenter:
        workflow.experiments.notify_queue()
