# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Immutable evaluation ladder contracts, parameterized command rendering, and `$FRSI_*` env validation.

Owns the workflow- and domain-neutral evaluation contract schema (`EvaluationRung`,
`EvaluationLadder`, `DeterministicEvalContract`), the shared 18-variable `EvalCommandContext`
renderer (`render_deterministic_command`), single-owner private evaluation path helpers
(`private_eval_root`, `private_eval_directory_for_item`), and registration-time shell `$FRSI_*`
environment variable validation (`validate_contract_env_references`).

Orthogonal execution, integrity, and batch-planning responsibilities live in sibling modules:
  - `readonly_integrity.py`: `ReadonlyIntegrityManifest`, SHA-256 sealing, OS read-only locking,
    and session-relocation rebasing.
  - `wave_planning.py`: off-lease workspace pre-checks and topology-affinity wave ordering.
  - `deterministic_runner.py`: 0-token subprocess execution, milestone early-stop, and report synthesis.
"""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import sys
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

from forersi.workflow_runtimes.evaluation.report import (
    EXPERIMENT_REPORT_FILENAME,
    ExecutionMode,
)

__all__ = [
    "AUTO_EVAL_AGENT_NAME",
    "DEFAULT_MILESTONES_RELPATH",
    "DETERMINISTIC_ENV_VAR_NAMES",
    "DETERMINISTIC_EVAL_LOG_RELPATH",
    "MAX_INLINE_FAST_SCREEN_SECONDS",
    "PRIVATE_EVAL_SUBDIR",
    "DeterministicEvalContract",
    "EvalCommandContext",
    "EvaluationLadder",
    "EvaluationRung",
    "private_eval_directory_for_item",
    "private_eval_root",
    "render_deterministic_command",
    "validate_contract_env_references",
]

AUTO_EVAL_AGENT_NAME = "auto-eval"
DEFAULT_MILESTONES_RELPATH = "artifacts/milestones.jsonl"
DETERMINISTIC_EVAL_LOG_RELPATH = "artifacts/deterministic_eval.log"
MAX_INLINE_FAST_SCREEN_SECONDS = 300.0
PRIVATE_EVAL_SUBDIR = "private_eval"

_MAX_INLINE_SCREEN_TIMEOUT_SECONDS = 450.0
_PLACEHOLDER_TOKEN_RE = re.compile(
    r"\{(workspace|parent_workspace|resident_topology|expected_execution_mode|topology_key|"
    r"artifacts_dir|private_eval_dir|report_json|milestones_file|item_dir|"
    r"exploration_id|evaluation_mode|rung_id|evaluation_scope|session_dir|shared_dir|units|unit_count)\}"
)

DETERMINISTIC_ENV_VAR_NAMES: frozenset[str] = frozenset(
    {
        "FRSI_SESSION_DIR",
        "FRSI_SHARED_DIR",
        "FRSI_ITEM_DIR",
        "FRSI_ARTIFACTS_DIR",
        "FRSI_PRIVATE_EVAL_DIR",
        "FRSI_REPORT_JSON",
        "FRSI_MILESTONES_FILE",
        "FRSI_WORKSPACE",
        "FRSI_PARENT_WORKSPACE",
        "FRSI_RESIDENT_TOPOLOGY",
        "FRSI_EXPECTED_EXECUTION_MODE",
        "FRSI_TOPOLOGY_KEY",
        "FRSI_EXPLORATION_ID",
        "FRSI_EVALUATION_MODE",
        "FRSI_EVALUATION_RUNG",
        "FRSI_EVALUATION_SCOPE",
        "FRSI_LEASED_UNITS",
        "FRSI_UNIT_COUNT",
    }
)
_COMMON_FRSI_ENV_TYPOS: Mapping[str, tuple[str, str]] = {
    "FRSI_WS": ("FRSI_WORKSPACE", "{workspace}"),
    "FRSI_WORK_DIR": ("FRSI_WORKSPACE", "{workspace}"),
    "FRSI_WORKDIR": ("FRSI_WORKSPACE", "{workspace}"),
    "FRSI_RESOURCE_UNIT": ("FRSI_LEASED_UNITS", "{units}"),
    "FRSI_RESOURCE_UNITS": ("FRSI_LEASED_UNITS", "{units}"),
    "FRSI_UNIT": ("FRSI_LEASED_UNITS", "{units}"),
    "FRSI_UNITS": ("FRSI_LEASED_UNITS", "{units}"),
    "FRSI_UNIT_ID": ("FRSI_LEASED_UNITS", "{units}"),
    "FRSI_SLOT": ("FRSI_LEASED_UNITS", "{units}"),
    "FRSI_SLOTS": ("FRSI_LEASED_UNITS", "{units}"),
    "FRSI_REPORT_PATH": ("FRSI_REPORT_JSON", "{report_json}"),
    "FRSI_REPORT": ("FRSI_REPORT_JSON", "{report_json}"),
    "FRSI_ARTIFACTS": ("FRSI_ARTIFACTS_DIR", "{artifacts_dir}"),
    "FRSI_ARTIFACT_DIR": ("FRSI_ARTIFACTS_DIR", "{artifacts_dir}"),
    "FRSI_PRIVATE_EVAL": ("FRSI_PRIVATE_EVAL_DIR", "{private_eval_dir}"),
    "FRSI_PRIVATE_DIR": ("FRSI_PRIVATE_EVAL_DIR", "{private_eval_dir}"),
    "FRSI_PRIVATE_ARTIFACTS_DIR": ("FRSI_PRIVATE_EVAL_DIR", "{private_eval_dir}"),
    "FRSI_HOLDOUT_DIR": ("FRSI_PRIVATE_EVAL_DIR", "{private_eval_dir}"),
    "FRSI_EXP_ID": ("FRSI_EXPLORATION_ID", "{exploration_id}"),
    "FRSI_NODE_ID": ("FRSI_EXPLORATION_ID", "{exploration_id}"),
    "FRSI_RUNG": ("FRSI_EVALUATION_RUNG", "{rung_id}"),
    "FRSI_MODE": ("FRSI_EVALUATION_MODE", "{evaluation_mode}"),
    "FRSI_SCOPE": ("FRSI_EVALUATION_SCOPE", "{evaluation_scope}"),
}
_FRSI_ENV_ASSIGN_RE = re.compile(
    r"""(?:^|[\s;&|()'"`])(?:(?:export|local|readonly|declare|typeset)(?:\s+-[A-Za-z]+)*\s+)?(FRSI_[A-Za-z0-9_]+)\+?="""
)
_FRSI_FOR_SELECT_BIND_RE = re.compile(
    r"""(?:^|[\s;&|()'"`])(?:for|select)\s+(FRSI_[A-Za-z0-9_]+)\b"""
)
_FRSI_PRINTF_V_BIND_RE = re.compile(r"""\bprintf\s+-v\s+(FRSI_[A-Za-z0-9_]+)\b""")
_FRSI_READ_CMD_RE = re.compile(r"""(?:^|[\s;&|()'"`])read\b((?:"[^"]*"|'[^']*'|[^;&|\n)`'"])+)""")
_FRSI_DEFAULT_ASSIGN_RE = re.compile(r"""\$\{(FRSI_[A-Za-z0-9_]+):?=""")
_FRSI_IDENT_RE = re.compile(r"FRSI_[A-Za-z0-9_]+")
_READ_FLAGS_WITH_VALUE = frozenset({"d", "i", "n", "N", "p", "t", "u"})


# ------------------------------------------------------------------
# Immutable boundary models for EvaluationLadder and DeterministicEvalContract
# ------------------------------------------------------------------


class EvaluationRung(BaseModel):
    """One immutable progressive or scoped tier inside an `EvaluationLadder`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    rung_id: str = Field(
        description=(
            "Unique rung identifier (for example `'probe'`, `'screen'`, `'screen:dqi'`, "
            "`'screen:prefill'`, or `'full'`)."
        ),
    )
    tier: int = Field(
        default=100,
        ge=0,
        le=100,
        description=(
            "Progressive fidelity tier: `0` for `<15s` micro-probes/algebraic checks, `1..99` "
            "for scoped or fast-screen proxy rungs, and `100` for canonical formal evaluation."
        ),
    )
    scope: str = Field(
        default="global",
        description=(
            "Explicit applicability scope (`'global'` for whole-task canonical evaluation, or "
            "a sub-problem/stage name such as `'invsqrt'`, `'dqi'`, `'prefill'`, `'fold-0'`)."
        ),
    )
    is_canonical: bool | None = Field(
        default=None,
        description=(
            "Whether this rung produces canonical global `status='valid'` measurements "
            "(defaults to `True` when `tier == 100` or `rung_id in ('full', 'canonical')` "
            "with `scope == 'global'`)."
        ),
    )
    derives_from_canonical: bool = Field(
        default=False,
        description=(
            "Set `True` when `#0`'s canonical run already covers this rung's baseline metrics "
            "so `#0` never runs a redundant second calibration pass."
        ),
    )
    command: str = Field(
        description="Parameterized shell command template executed at 0 LLM tokens for this rung.",
    )
    declared_seconds: FiniteFloat | None = Field(default=None, gt=0)
    timeout_seconds: FiniteFloat | None = Field(default=None, ge=1.0)
    early_stop_max_regression_pct: FiniteFloat | None = Field(
        default=None,
        gt=0,
        description="Optional per-rung regression early-stop threshold (overrides contract default).",
    )
    early_stop_max_regression_by_metric: dict[str, FiniteFloat] = Field(
        default_factory=dict,
        description=(
            "Optional per-metric regression early-stop overrides on this rung "
            "(e.g. `{'accuracy': 0.01, 'throughput': 5.0}`)."
        ),
    )
    metrics: tuple[str, ...] = Field(
        default=(),
        description="Optional subset of metric names evaluated by this rung.",
    )

    @model_validator(mode="after")
    def _normalize_rung(self) -> Self:
        clean_id = self.rung_id.strip()
        if not clean_id:
            raise ValueError("`EvaluationRung.rung_id` must be non-empty.")
        clean_cmd = self.command.strip()
        if not clean_cmd:
            raise ValueError(f"`EvaluationRung.command` for `{clean_id}` must be non-empty.")
        clean_scope = " ".join(self.scope.split()).strip() or "global"

        resolved_tier = self.tier
        if clean_id in ("full", "canonical") and "tier" not in self.model_fields_set:
            resolved_tier = 100
        elif clean_id == "probe" and "tier" not in self.model_fields_set:
            resolved_tier = 0
        elif (
            clean_id != "full"
            and "tier" not in self.model_fields_set
            and self.is_canonical is not True
        ):
            resolved_tier = 10

        resolved_canonical = (
            bool(self.is_canonical)
            if self.is_canonical is not None
            else (resolved_tier == 100 and clean_scope.lower() == "global")
        )
        resolved_timeout = self.timeout_seconds
        if resolved_timeout is None:
            if resolved_canonical:
                resolved_timeout = 7200.0
            else:
                declared_cap = (
                    float(self.declared_seconds) * 2.5 if self.declared_seconds is not None else 0.0
                )
                resolved_timeout = max(_MAX_INLINE_SCREEN_TIMEOUT_SECONDS, declared_cap)

        normalized_metrics = tuple(dict.fromkeys(m.strip() for m in self.metrics if str(m).strip()))
        normalized_by_metric = {
            k.strip().lower(): float(v)
            for k, v in self.early_stop_max_regression_by_metric.items()
            if str(k).strip() and float(v) > 0.0
        }
        object.__setattr__(self, "rung_id", clean_id)
        object.__setattr__(self, "tier", resolved_tier)
        object.__setattr__(self, "command", clean_cmd)
        object.__setattr__(self, "scope", clean_scope)
        object.__setattr__(self, "is_canonical", resolved_canonical)
        object.__setattr__(self, "timeout_seconds", resolved_timeout)
        object.__setattr__(self, "metrics", normalized_metrics)
        object.__setattr__(self, "early_stop_max_regression_by_metric", normalized_by_metric)
        return self


class EvaluationLadder(BaseModel):
    """Immutable multi-tier, scoped `EvaluationLadder` unifying probes, screens, and canonical eval."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    rungs: tuple[EvaluationRung, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_unique_rungs(self) -> Self:
        seen: set[str] = set()
        ordered: list[EvaluationRung] = []
        for rung in self.rungs:
            key = rung.rung_id.lower()
            if key in seen:
                raise ValueError(f"Duplicate `rung_id` {rung.rung_id!r} in `EvaluationLadder`.")
            seen.add(key)
            ordered.append(rung)
        ordered.sort(key=lambda r: (1 if r.is_canonical else 0, r.tier, r.rung_id))
        object.__setattr__(self, "rungs", tuple(ordered))
        return self

    def canonical_rungs(self) -> tuple[EvaluationRung, ...]:
        """Return all top-level canonical rungs (`is_canonical=True`)."""
        return tuple(r for r in self.rungs if r.is_canonical)

    def non_canonical_rungs(self) -> tuple[EvaluationRung, ...]:
        """Return all optional micro-probe or scoped/fast-screen rungs (`is_canonical=False`)."""
        return tuple(r for r in self.rungs if not r.is_canonical)

    def resolve_rung(self, mode: str) -> EvaluationRung | None:
        """Resolve an `EvaluationRung` by exact `rung_id`, `'full'`/`'canonical'`, `'screen'`, or `scope`."""
        lowered = (mode or "").strip().lower() or "full"
        for rung in self.rungs:
            if rung.rung_id.lower() == lowered:
                return rung
        if lowered in ("full", "canonical"):
            canon = self.canonical_rungs()
            return canon[-1] if canon else None
        if lowered == "screen":
            non_canon = [r for r in self.rungs if not r.is_canonical and r.tier > 0]
            if non_canon:
                global_non_canon = [r for r in non_canon if r.scope.lower() == "global"]
                return global_non_canon[0] if global_non_canon else non_canon[0]
            probes = [r for r in self.rungs if not r.is_canonical]
            return probes[0] if probes else None
        if lowered.startswith("screen:"):
            target_scope = lowered.removeprefix("screen:").strip()
            for rung in self.rungs:
                if not rung.is_canonical and rung.scope.lower() == target_scope:
                    return rung
        for rung in self.rungs:
            if not rung.is_canonical and rung.scope.lower() == lowered:
                return rung
        return None


class DeterministicEvalContract(BaseModel):
    """Immutable parameterized 0-token evaluation ladder, pre-check, affinity, and read-only contract."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    ladder: EvaluationLadder = Field(
        description=(
            "Single-owner `EvaluationLadder` (`rungs=[...]`). Supports canonical-only single-tier "
            "setups (zero forced `#0` double-run) as well as progressive or scoped rungs."
        ),
    )
    precheck_command: str | None = Field(
        default=None,
        description=(
            "Optional `<0.1s` off-lease pre-check command. May exit `65` or emit JSON "
            "`{'ok': false, 'bounce_reason': '...'}` to bounce candidates, or emit "
            "`{'ok': true, 'topology_key': '...', 'hot_reload_compatible': true, "
            "'warm_reuse_compatible': true, 'execution_mode': 'hot_reload'}`."
        ),
    )
    precheck_timeout_seconds: FiniteFloat = Field(default=15.0, ge=0.5)
    readonly_paths: tuple[str, ...] = Field(
        default=(),
        description=(
            "Evaluator scripts and reference truth files/directories sealed against tampering. "
            "Session-level paths (`shared/...`, `{shared_dir}/...`, `{session_dir}/...`) resolve "
            "under `<session>` and are OS-locked read-only in `shared/`; session-private frozen "
            "holdout splits (`runtime/private_eval/splits/...`) and absolute external paths are "
            "hash-verified in place without mutating permissions; workspace-relative paths "
            "(`{workspace}/...`, `$FRSI_WORKSPACE/...`, or bare relative paths present in the "
            "baseline workspace such as `verifiers`) are hash-verified against each candidate "
            "checkout before and after evaluation without mutating source permissions."
        ),
    )
    topology_paths: tuple[str, ...] = Field(
        default=(),
        description="Workspace-relative POSIX globs whose modification or deletion changes `topology_key`.",
    )
    topology_spec_patterns: tuple[str, ...] = Field(
        default=(),
        description="Optional regex patterns extracting launch topology tokens from `experiment_spec`.",
    )
    hot_reload_paths: tuple[str, ...] = Field(
        default=(),
        description="Workspace-relative POSIX globs eligible for `hot_reload` when `supports_hot_reload=True`.",
    )
    exclusive_service: bool = False
    supports_hot_reload: bool = False
    supports_warm_reuse: bool = False
    requires_warm_state_hygiene: bool | None = Field(
        default=None,
        description=(
            "Whether completed non-`#0` `warm_reuse`/`hot_reload` evaluations require a structured "
            "`warm_state_hygiene` receipt (`True` enforces stateful cache-flush & workload parity, "
            "`False` explicitly opts out for stateless resident workers, `None` inherits the "
            "workflow default)."
        ),
    )
    stall_timeout_seconds: FiniteFloat | None = Field(default=None, ge=1.0)
    early_stop_max_regression_pct: FiniteFloat | None = Field(default=None, gt=0)
    early_stop_max_regression_by_metric: dict[str, FiniteFloat] = Field(
        default_factory=dict,
        description="Optional contract-wide per-metric regression early-stop thresholds (`{metric_name: pct}`).",
    )
    milestone_file: str = Field(default=DEFAULT_MILESTONES_RELPATH)
    cleanup_command: str = ""

    @model_validator(mode="before")
    @classmethod
    def _normalize_ladder_rungs_input(cls, data: object) -> object:
        if not isinstance(data, Mapping):
            return data
        copied = dict(data)
        raw_rungs = copied.pop("rungs", None)
        if copied.get("ladder") is None and raw_rungs is not None:
            rungs_list = (
                list(raw_rungs)
                if isinstance(raw_rungs, Sequence) and not isinstance(raw_rungs, str | bytes)
                else [raw_rungs]
            )
            copied["ladder"] = {"rungs": rungs_list}
        return copied

    @model_validator(mode="after")
    def _validate_commands_and_paths(self) -> Self:
        errors: list[str] = []
        clean_precheck = (self.precheck_command or "").strip() or None
        clean_milestone = self.milestone_file.strip().replace("\\", "/").lstrip("/")
        if not clean_milestone or ".." in Path(clean_milestone).parts:
            errors.append(
                "`milestone_file` must be a non-empty relative path inside `<item_dir>/` without `..`."
            )
        clean_specs: list[str] = []
        for raw_pat in self.topology_spec_patterns:
            if pat := str(raw_pat).strip():
                try:
                    re.compile(pat)
                except re.error as err:
                    errors.append(f"Invalid regex in `topology_spec_patterns` ({pat!r}): {err}")
                else:
                    if pat not in clean_specs:
                        clean_specs.append(pat)

        if errors:
            raise ValueError(
                errors[0]
                if len(errors) == 1
                else "Multiple `DeterministicEvalContract` validation errors:\n- "
                + "\n- ".join(errors)
            )

        def _norm_globs(items: Sequence[str]) -> tuple[str, ...]:
            return tuple(
                dict.fromkeys(
                    g for raw in items if (g := str(raw).strip().replace("\\", "/").lstrip("/"))
                )
            )

        normalized_readonly = tuple(
            dict.fromkeys(p.strip() for p in self.readonly_paths if str(p).strip())
        )
        normalized_by_metric = {
            k.strip().lower(): float(v)
            for k, v in self.early_stop_max_regression_by_metric.items()
            if str(k).strip() and float(v) > 0.0
        }
        object.__setattr__(self, "precheck_command", clean_precheck)
        object.__setattr__(self, "readonly_paths", normalized_readonly)
        object.__setattr__(self, "topology_paths", _norm_globs(self.topology_paths))
        object.__setattr__(self, "topology_spec_patterns", tuple(clean_specs))
        object.__setattr__(self, "hot_reload_paths", _norm_globs(self.hot_reload_paths))
        object.__setattr__(self, "early_stop_max_regression_by_metric", normalized_by_metric)
        object.__setattr__(self, "milestone_file", clean_milestone)
        object.__setattr__(self, "cleanup_command", self.cleanup_command.strip())
        return self

    def resolve_rung(self, mode: str) -> EvaluationRung | None:
        """Return the `EvaluationRung` matching `mode` (`rung_id`, `'full'`, `'screen'`, or `scope`)."""
        return self.ladder.resolve_rung(mode)

    def is_canonical_mode(self, mode: str) -> bool:
        """Return `True` when `mode` resolves to a canonical formal evaluation rung."""
        if (rung := self.ladder.resolve_rung(mode)) is not None:
            return bool(rung.is_canonical)
        return (mode or "").strip().lower() in ("", "full", "canonical")

    def scope_for(self, mode: str) -> str:
        """Return the explicit applicability `scope` configured for `mode` (default `'global'`)."""
        if (rung := self.ladder.resolve_rung(mode)) is not None:
            return rung.scope
        cleaned = (mode or "").strip()
        return (
            (cleaned.split(":", 1)[1].strip() or "global")
            if cleaned.lower().startswith("screen:")
            else "global"
        )

    def declared_seconds_for(self, mode: str) -> float | None:
        """Return declared wall-clock seconds for `mode`, if configured."""
        rung = self.ladder.resolve_rung(mode)
        return float(rung.declared_seconds) if rung and rung.declared_seconds is not None else None

    def calibration_rungs_for_baseline(self) -> tuple[EvaluationRung, ...]:
        """Return non-canonical rungs requiring a separate `#0` reference baseline calibration run."""
        canon_cmds = {r.command for r in self.ladder.canonical_rungs()}
        return tuple(
            rung
            for rung in self.ladder.non_canonical_rungs()
            if rung.tier > 0
            and not rung.derives_from_canonical
            and not (
                rung.command in canon_cmds
                and rung.declared_seconds is None
                and not _command_varies_by_rung(rung.command)
            )
        )

    def all_commands(self) -> tuple[str, ...]:
        """Return all distinct shell command templates across `ladder` and `precheck_command`."""
        cmds = [r.command for r in self.ladder.rungs if r.command]
        if self.precheck_command:
            cmds.append(self.precheck_command)
        return tuple(dict.fromkeys(cmds))

    def command_for(self, mode: str) -> str | None:
        """Return the configured shell command template for `mode`, or `None` if unconfigured."""
        rung = self.ladder.resolve_rung(mode)
        return rung.command if rung is not None else None

    def timeout_for(self, mode: str, *, inline: bool = False) -> float:
        """Return the bounded monotonic wall-clock timeout in seconds for `mode`."""
        rung = self.ladder.resolve_rung(mode)
        limit = (
            float(rung.timeout_seconds)
            if rung is not None and rung.timeout_seconds is not None
            else (7200.0 if self.is_canonical_mode(mode) else _MAX_INLINE_SCREEN_TIMEOUT_SECONDS)
        )
        if not inline:
            return limit
        declared_cap = (
            float(rung.declared_seconds) * 2.5
            if rung is not None and rung.declared_seconds is not None
            else 0.0
        )
        return min(limit, max(_MAX_INLINE_SCREEN_TIMEOUT_SECONDS, declared_cap))

    def resolve_early_stop_max_regression_pct(
        self,
        mode: str,
        *,
        metric: str | None = None,
    ) -> float | None:
        """Resolve early-stop regression threshold: rung+metric -> rung -> contract+metric -> contract."""
        metric_low = (metric or "").strip().lower()
        rung = self.ladder.resolve_rung(mode)
        if rung is not None:
            if metric_low and metric_low in rung.early_stop_max_regression_by_metric:
                return float(rung.early_stop_max_regression_by_metric[metric_low])
            if rung.early_stop_max_regression_pct is not None:
                return float(rung.early_stop_max_regression_pct)
        if metric_low and metric_low in self.early_stop_max_regression_by_metric:
            return float(self.early_stop_max_regression_by_metric[metric_low])
        if self.early_stop_max_regression_pct is not None:
            return float(self.early_stop_max_regression_pct)
        return None


def private_eval_root(session_directory: Path) -> Path:
    """Return `<session>/runtime/private_eval` for evaluator/reviewer/Watchdog private assets.

    Purpose: give evaluators, blind `Checker`, and `Watchdog` one portable session-scoped home
        for blind/unseen holdout splits (`splits/`) and per-candidate blind traces (`<id>/`) that
        is never advertised to `Explorer`.
    Caller: `private_eval_directory_for_item` (and exported for workflow/sidecar callers needing
        the shared private evaluation root).
    Output and side effects: pure path resolution with zero filesystem mutation.
    Failure invariants: always resolves inside `<session>/runtime/private_eval`.
    """
    return (session_directory.resolve() / "runtime" / PRIVATE_EVAL_SUBDIR).resolve()


def private_eval_directory_for_item(
    session_directory: Path,
    exploration_id: str,
    *,
    item_directory: Path | None = None,
) -> Path:
    """Return the per-node private evaluation output directory for `exploration_id`.

    Purpose: map normal exploration runs to `<session>/runtime/private_eval/<exploration_id>`
        while isolating ephemeral `<session>/runtime/eval_tmp/<run>/...` calibration runs under
        `<item_directory>/private_eval` so `#0` screen calibration never overwrites `#0`'s
        canonical private evaluation traces.
    Caller: `EvalCommandContext.for_item`, `render_deterministic_command`, `lease_teardown`,
        `promotion_hooks`, `baseline_calibration`, `experimenter_agent`, `experimenter_prompts`,
        and `checker`.
    Output and side effects: pure path resolution with zero filesystem mutation.
    Failure invariants: sanitizes `exploration_id` (stripping leading/trailing dots to prevent
        `.`/`..` traversal and Windows trailing-dot collisions), reserves `splits`
        (case-insensitively) for frozen holdout data, requires `item_directory` to be a strict
        subpath of `<session>/runtime/eval_tmp`, and verifies the resolved path stays strictly
        under `<session>/runtime/private_eval`.
    """
    session_root = session_directory.resolve()
    eval_tmp_root = (session_root / "runtime" / "eval_tmp").resolve()
    if item_directory is not None:
        resolved_item = item_directory.resolve()
        if resolved_item != eval_tmp_root and resolved_item.is_relative_to(eval_tmp_root):
            return (resolved_item / PRIVATE_EVAL_SUBDIR).resolve()
    clean_id = exploration_id.strip()
    safe_id = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in clean_id).strip(".")
    if not safe_id:
        safe_id = "unknown"
    elif safe_id.lower() == "splits":
        safe_id = f"node_{safe_id}"
    root = private_eval_root(session_root)
    candidate = (root / safe_id).resolve()
    if candidate == root or not candidate.is_relative_to(root):
        raise ValueError(
            f"Private evaluation directory for exploration {exploration_id!r} escapes `{root}`."
        )
    return candidate


@dataclass(frozen=True, slots=True)
class EvalCommandContext:
    """Immutable template substitution and `FRSI_*` environment context for one deterministic run."""

    session_directory: Path
    shared_directory: Path
    item_directory: Path
    artifacts_directory: Path
    report_json_path: Path
    milestones_path: Path
    workspace_path: Path | None
    exploration_id: str
    evaluation_mode: str
    leased_units: tuple[str, ...] = ()
    parent_workspace_path: Path | None = None
    resident_topology: str | None = None
    expected_execution_mode: ExecutionMode | None = None
    topology_key: str = "default"
    rung_id: str | None = None
    evaluation_scope: str = "global"
    private_eval_directory: Path | None = None

    @classmethod
    def for_item(
        cls,
        *,
        session_directory: Path,
        shared_directory: Path,
        item_directory: Path,
        workspace_path: Path | None,
        exploration_id: str,
        evaluation_mode: str,
        leased_units: Sequence[str] = (),
        parent_workspace_path: Path | None = None,
        resident_topology: str | None = None,
        expected_execution_mode: ExecutionMode | None = None,
        topology_key: str = "default",
        milestone_file: str = DEFAULT_MILESTONES_RELPATH,
        rung_id: str | None = None,
        evaluation_scope: str = "global",
        private_eval_directory: Path | None = None,
    ) -> Self:
        """Build an `EvalCommandContext` deriving `artifacts/`, `private_eval/`, `report_json`, and `milestones_file`."""
        resolved_private_eval = (
            private_eval_directory.resolve()
            if private_eval_directory is not None
            else private_eval_directory_for_item(
                session_directory,
                exploration_id,
                item_directory=item_directory,
            )
        )
        return cls(
            session_directory=session_directory,
            shared_directory=shared_directory,
            item_directory=item_directory,
            artifacts_directory=(item_directory / "artifacts").resolve(),
            private_eval_directory=resolved_private_eval,
            report_json_path=(item_directory / EXPERIMENT_REPORT_FILENAME).resolve(),
            milestones_path=(item_directory / milestone_file).resolve(),
            workspace_path=workspace_path,
            parent_workspace_path=parent_workspace_path,
            exploration_id=exploration_id,
            evaluation_mode=evaluation_mode,
            leased_units=tuple(str(u).strip() for u in leased_units if str(u).strip()),
            resident_topology=resident_topology,
            expected_execution_mode=expected_execution_mode,
            topology_key=topology_key,
            rung_id=rung_id or evaluation_mode,
            evaluation_scope=evaluation_scope,
        )


# ------------------------------------------------------------------
# Parameterized command rendering and static `$FRSI_*` env validation
# ------------------------------------------------------------------


def render_deterministic_command(
    template: str,
    context: EvalCommandContext,
) -> tuple[str, dict[str, str]]:
    """Substitute known placeholders safely and build the isolated `FRSI_*` environment mapping.

    Purpose: expand contract shell placeholders (`{workspace}`, `{report_json}`, `{units}`, etc.)
        with OS-appropriate shell quoting while injecting all 18 `DETERMINISTIC_ENV_VAR_NAMES`
        plus `PYTHONUTF8=1` and `PYTHONDONTWRITEBYTECODE=1`.
    Caller: `wave_planning.run_candidate_wave_precheck`,
        `deterministic_runner.execute_deterministic_evaluation`, and
        `DeterministicEvalScheduler`.
    Output and side effects: pure transformation returning `(rendered_shell_command, env_dict)`.
    Failure invariants: never executes shell commands or mutates `os.environ`.
    """
    session_str = str(context.session_directory.resolve())
    shared_str = str(context.shared_directory.resolve())
    item_str = str(context.item_directory.resolve())
    artifacts_str = str(context.artifacts_directory.resolve())
    private_eval_path = (
        context.private_eval_directory.resolve()
        if context.private_eval_directory is not None
        else private_eval_directory_for_item(
            context.session_directory,
            context.exploration_id,
            item_directory=context.item_directory,
        )
    )
    private_eval_str = str(private_eval_path)
    report_str = str(context.report_json_path.resolve())
    milestones_str = str(context.milestones_path.resolve())
    workspace_str = (
        str(context.workspace_path.resolve()) if context.workspace_path is not None else ""
    )
    parent_ws_str = (
        str(context.parent_workspace_path.resolve())
        if context.parent_workspace_path is not None
        else ""
    )
    resident_topo_str = (context.resident_topology or "").strip()
    expected_mode_str = context.expected_execution_mode or "cold_start"
    clean_topo_key = context.topology_key.strip() or "default"
    clean_rung_id = (context.rung_id or context.evaluation_mode or "full").strip() or "full"
    clean_scope = (context.evaluation_scope or "global").strip() or "global"
    units_csv = ",".join(context.leased_units)
    unit_count_str = str(max(1, len(context.leased_units))) if context.leased_units else "0"

    values: dict[str, str] = {
        "workspace": workspace_str,
        "parent_workspace": parent_ws_str,
        "resident_topology": resident_topo_str,
        "expected_execution_mode": expected_mode_str,
        "topology_key": clean_topo_key,
        "artifacts_dir": artifacts_str,
        "private_eval_dir": private_eval_str,
        "report_json": report_str,
        "milestones_file": milestones_str,
        "item_dir": item_str,
        "exploration_id": context.exploration_id,
        "evaluation_mode": context.evaluation_mode,
        "rung_id": clean_rung_id,
        "evaluation_scope": clean_scope,
        "session_dir": session_str,
        "shared_dir": shared_str,
        "units": units_csv,
        "unit_count": unit_count_str,
    }

    def _quote(val: str) -> str:
        return subprocess.list2cmdline([val]) if sys.platform == "win32" else shlex.quote(val)

    def _replace(match: re.Match[str]) -> str:
        key = match.group(1)
        start, end = match.span()
        quoted = (
            start > 0
            and end < len(template)
            and template[start - 1] in ("'", '"')
            and template[end] == template[start - 1]
        )
        return values[key] if quoted else _quote(values[key])

    env = {
        **os.environ,
        "PYTHONUTF8": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "ARTIFACTS_DIR": artifacts_str,
        "FRSI_SESSION_DIR": session_str,
        "FRSI_SHARED_DIR": shared_str,
        "FRSI_ITEM_DIR": item_str,
        "FRSI_ARTIFACTS_DIR": artifacts_str,
        "FRSI_PRIVATE_EVAL_DIR": private_eval_str,
        "FRSI_REPORT_JSON": report_str,
        "FRSI_MILESTONES_FILE": milestones_str,
        "FRSI_WORKSPACE": workspace_str,
        "FRSI_PARENT_WORKSPACE": parent_ws_str,
        "FRSI_RESIDENT_TOPOLOGY": resident_topo_str,
        "FRSI_EXPECTED_EXECUTION_MODE": expected_mode_str,
        "FRSI_TOPOLOGY_KEY": clean_topo_key,
        "FRSI_EXPLORATION_ID": context.exploration_id,
        "FRSI_EVALUATION_MODE": context.evaluation_mode,
        "FRSI_EVALUATION_RUNG": clean_rung_id,
        "FRSI_EVALUATION_SCOPE": clean_scope,
        "FRSI_LEASED_UNITS": units_csv,
        "FRSI_UNIT_COUNT": unit_count_str,
    }
    return _PLACEHOLDER_TOKEN_RE.sub(_replace, template), env


def validate_contract_env_references(
    contract: DeterministicEvalContract,
    *,
    allowed_env_vars: Collection[str] | None = None,
) -> list[str]:
    """Return validation errors for unknown `$FRSI_*` variable references in `contract` commands.

    Purpose: catch typos and undefined `$FRSI_*` shell variables upfront at contract registration
        time (never during Pydantic `checkpoint.json` deserialization) so persisted sessions reload
        independently of ambient shell environment differences.
    Caller: `harness_rw_lock.validate_contract_registration`.
    Output and side effects: pure static scan returning a list of human-readable error strings.
    Failure invariants: respects single-quoted literals, backslash escapes (`\\$`), POSIX
        default/conditional expansions (`:-`, `:=`, `:+`, `-`, `=`, `+`), and inline shell bindings
        (`=`, `+=`, `for`, `select`, `read`, `printf -v`), while flagging known typos even when
        defaulted unless bound inline.
    """
    labeled_commands: list[tuple[str, str]] = [
        (f"ladder.rungs[{rung.rung_id!r}].command", rung.command) for rung in contract.ladder.rungs
    ]
    if contract.precheck_command:
        labeled_commands.append(("precheck_command", contract.precheck_command))
    if contract.cleanup_command:
        labeled_commands.append(("cleanup_command", contract.cleanup_command))

    ambient_allowed = frozenset(allowed_env_vars or ()) - _COMMON_FRSI_ENV_TYPOS.keys()
    errors: list[str] = []
    valid_list = ", ".join(sorted(DETERMINISTIC_ENV_VAR_NAMES))
    for label, cmd in labeled_commands:
        inline_defined = _collect_inline_defined_frsi_vars(cmd)
        allowed = DETERMINISTIC_ENV_VAR_NAMES | inline_defined | ambient_allowed
        unknown = _find_unknown_frsi_env_refs(
            cmd,
            allowed_names=allowed,
            inline_defined=inline_defined,
        )
        if unknown:
            bad_list = ", ".join(
                f"`${name}` (use `${hint[0]}` or `{hint[1]}`)"
                if (hint := _COMMON_FRSI_ENV_TYPOS.get(name)) is not None
                else f"`${name}`"
                for name in unknown
            )
            errors.append(
                f"`{label}` references unknown `FRSI_*` environment variable(s) {bad_list} "
                f"(supported contract variables: {valid_list})."
            )
    return errors


# ------------------------------------------------------------------
# Private rung-variance and shell `$FRSI_*` lexical helpers
# ------------------------------------------------------------------


def _command_varies_by_rung(command: str) -> bool:
    return any(
        tok in command
        for tok in (
            "FRSI_EVALUATION_MODE",
            "FRSI_EVALUATION_RUNG",
            "FRSI_EVALUATION_SCOPE",
            "{evaluation_mode}",
            "{rung_id}",
            "{evaluation_scope}",
        )
    )


def _collect_inline_defined_frsi_vars(cmd: str) -> set[str]:
    """Collect `FRSI_*` names bound inline via assignment, `for`, `select`, `read`, or `printf -v`."""
    defined: set[str] = set()
    for pattern in (
        _FRSI_ENV_ASSIGN_RE,
        _FRSI_FOR_SELECT_BIND_RE,
        _FRSI_PRINTF_V_BIND_RE,
        _FRSI_DEFAULT_ASSIGN_RE,
    ):
        for match in pattern.finditer(cmd):
            defined.add(match.group(1))
    for read_match in _FRSI_READ_CMD_RE.finditer(cmd):
        tail = read_match.group(1)
        try:
            tokens = shlex.split(tail)
        except ValueError:
            tokens = tail.split()
        skip_next = False
        for tok in tokens:
            if skip_next:
                skip_next = False
                continue
            if tok == "--":
                continue
            if tok.startswith("-") and len(tok) > 1:
                if tok[-1] in _READ_FLAGS_WITH_VALUE:
                    skip_next = True
                continue
            if _FRSI_IDENT_RE.fullmatch(tok):
                defined.add(tok)
    return defined


def _find_unknown_frsi_env_refs(
    cmd: str,
    *,
    allowed_names: Collection[str],
    inline_defined: Collection[str] = (),
) -> list[str]:
    """Scan unquoted and double-quoted shell text for active `$FRSI_*` references outside `allowed_names`."""
    unknown: set[str] = set()
    in_single = False
    in_double = False
    i = 0
    n = len(cmd)
    while i < n:
        ch = cmd[i]
        if in_single:
            if ch == "'":
                in_single = False
            i += 1
            continue
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if not in_double and ch == "'":
            in_single = True
            i += 1
            continue
        if ch == '"':
            in_double = not in_double
            i += 1
            continue
        if ch == "$" and i + 1 < n:
            if cmd[i + 1] == "{":
                pos = i + 2
                while pos < n and cmd[pos].isspace():
                    pos += 1
                if pos < n and cmd[pos] in ("#", "!"):
                    pos += 1
                match = _FRSI_IDENT_RE.match(cmd, pos)
                if match is not None:
                    var_name = match.group(0)
                    end_idx = match.end()
                    rest = cmd[end_idx:]
                    is_defaulted = rest.startswith((":-", ":=", ":+", "-", "=", "+"))
                    is_known_typo = (
                        var_name in _COMMON_FRSI_ENV_TYPOS and var_name not in inline_defined
                    )
                    if (not is_defaulted or is_known_typo) and var_name not in allowed_names:
                        unknown.add(var_name)
                    i = end_idx
                    continue
            else:
                match = _FRSI_IDENT_RE.match(cmd, i + 1)
                if match is not None:
                    var_name = match.group(0)
                    if var_name not in allowed_names:
                        unknown.add(var_name)
                    i = match.end()
                    continue
        i += 1
    return sorted(unknown)
