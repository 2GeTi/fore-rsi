# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Workflow- and domain-neutral 0-token evaluation supervisor, affinity planner, and integrity guard.

Owns `DeterministicEvalContract`, `ReadonlyIntegrityManifest` (session-relative paths for in-session
`shared/` assets plus SHA-256 and read-only permission enforcement), `<0.1s` off-lease bidirectional
workspace pre-checks (conflict-marker, syntax, deleted-file, and contract-driven topology/hot-reload
classification plus optional `precheck_command`), batch affinity wave ordering, progressive
`milestones.jsonl` early-stop synthesis, and cross-platform subprocess execution/reattachment.
"""

from __future__ import annotations

import ast
import asyncio
import hashlib
import json
import os
import re
import shlex
import shutil
import sqlite3
import stat
import subprocess
import sys
import time
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator

from forersi.utils.paths import safe_expanduser, write_private_text
from forersi.utils.process import (
    BACKGROUND_PROCESS_FLAGS,
    is_pid_alive,
    terminate_local_pid_tree,
    terminate_process_tree,
)
from forersi.workflow_runtimes.evaluation.report import (
    EXPERIMENT_REPORT_FILENAME,
    ExecutionMode,
    ExperimentMetricResult,
    ExperimentReportSubmission,
    MetricTarget,
    ParentMetricValue,
)
from forersi.workflow_runtimes.types import BASELINE_ID

__all__ = [
    "AUTO_EVAL_AGENT_NAME",
    "DETERMINISTIC_ENV_VAR_NAMES",
    "DETERMINISTIC_EVAL_LOG_RELPATH",
    "MAX_AFFINITY_BYPASS_COUNT",
    "MAX_INLINE_FAST_SCREEN_SECONDS",
    "CandidatePrecheckOutcome",
    "DeterministicEvalContract",
    "DeterministicEvalResult",
    "EvaluationLadder",
    "EvaluationRung",
    "PlannedWaveRun",
    "ReadonlyIntegrityManifest",
    "WaveCandidateDescriptor",
    "cleanup_orphan_eval_tmp_dirs",
    "execute_deterministic_evaluation",
    "order_wave_candidates_by_affinity",
    "rebase_readonly_manifest_dict",
    "relock_shared_readonly_paths",
    "render_contract_cleanup_command",
    "run_candidate_wave_precheck",
    "seal_readonly_integrity_manifest",
    "unlock_shared_readonly_paths",
    "validate_contract_env_references",
]

AUTO_EVAL_AGENT_NAME = "auto-eval"
DETERMINISTIC_EVAL_LOG_RELPATH = "artifacts/deterministic_eval.log"
MAX_INLINE_FAST_SCREEN_SECONDS = 300.0
MAX_AFFINITY_BYPASS_COUNT = 4

_CANDIDATE_BOUNCE_EXIT_CODE = 65

_DEFAULT_MILESTONES_RELPATH = "artifacts/milestones.jsonl"
_MAX_INLINE_SCREEN_TIMEOUT_SECONDS = 450.0
_LARGE_EXTERNAL_FILE_BYTES = 64 * 1024 * 1024
_EXTERNAL_SAMPLE_CHUNK_BYTES = 1024 * 1024
_MAX_PRECHECK_FILE_BYTES = 2 * 1024 * 1024
_EXCLUDED_SHARED_STIGMERGY_NAMES = frozenset(
    {
        "operator_intent.md",
        "target_profile.md",
        "reference_landmarks.json",
        "upstream_graduation.md",
        "codebase_hotspots.md",
    }
)
_IGNORED_WORKSPACE_DIRS = frozenset(
    {
        ".git",
        "__pycache__",
        ".venv",
        "venv",
        "node_modules",
        ".mypy_cache",
        ".ruff_cache",
        ".pytest_cache",
        "build",
        "dist",
        "artifacts",
    }
)
_PLACEHOLDER_TOKEN_RE = re.compile(
    r"\{(workspace|parent_workspace|resident_topology|expected_execution_mode|topology_key|"
    r"artifacts_dir|report_json|milestones_file|item_dir|"
    r"exploration_id|evaluation_mode|rung_id|evaluation_scope|session_dir|shared_dir|units|unit_count)\}"
)
DETERMINISTIC_ENV_VAR_NAMES: frozenset[str] = frozenset(
    {
        "FRSI_SESSION_DIR",
        "FRSI_SHARED_DIR",
        "FRSI_ITEM_DIR",
        "FRSI_ARTIFACTS_DIR",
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
_IGNORED_BYTECODE_DIR_NAMES = frozenset({"__pycache__"})
_IGNORED_BYTECODE_SUFFIXES = frozenset({".pyc", ".pyo"})
_SHARED_SCRIPT_REF_RE = re.compile(
    r"""(?:(?:\{shared_dir\}|\$\{?FRSI_SHARED_DIR\}?|\{session_dir\}/shared|\$\{?FRSI_SESSION_DIR\}?/shared)/|(?:^|[\s"'`=])(?:\./)?shared/)([A-Za-z0-9._/-]+)"""
)
_SESSION_SCRIPT_REF_RE = re.compile(
    r"""(?:\{session_dir\}|\$\{?FRSI_SESSION_DIR\}?)/([A-Za-z0-9._/-]+)"""
)
_MUTABLE_SESSION_TOP_DIRS = frozenset(
    {
        "runtime",
        "workspaces",
        "explorations",
        "subworkflows",
        "knowledge",
        "cache",
        "report_assets",
    }
)
_SPEC_EXPLICIT_TOPOLOGY_RE = re.compile(
    r"(?:^|\n)\s*(?:[-*]\s*)?(?:topology|topology_key|service_topology)\s*[:=]\s*`?([A-Za-z0-9._:/-]+)`?",
    re.IGNORECASE,
)
_CONFLICT_MARKER_RE = re.compile(r"^(?:<<<<<<< |=======$|>>>>>>> )", re.MULTILINE)
_UNAMBIGUOUS_INFRA_STDERR_SIGNATURES = (
    "no space left on device",
    "address already in use",
    "eaddrinuse",
    "host key verification failed",
    "all predefined address pools have been fully subnetted",
    "could not find an available, non-overlapping ipv4 address pool",
)
_TAIL_INFRA_STDERR_SIGNATURES = (
    "connection refused",
    "connection timed out",
    "broken pipe",
    "network is unreachable",
)

type _DeterministicEvalMode = str
type _DeterministicOutcomeKind = Literal[
    "settled",
    "candidate_bounced",
    "candidate_crashed",
    "tamper_detected",
    "infra_fault",
    "cancelled",
]


class EvaluationRung(BaseModel):
    """One optional progressive or scoped tier inside an `EvaluationLadder`."""

    model_config = ConfigDict(extra="forbid")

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
            "Whether this rung produces canonical `status='valid'` measurements eligible for "
            "global condition-adopting `mature` promotion (defaults to `True` when `tier == 100` "
            "or `rung_id in ('full', 'canonical')` with `scope == 'global'`)."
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
        if clean_id in ("full", "canonical") and "tier" not in self.model_fields_set:
            self.tier = 100
        elif clean_id == "probe" and "tier" not in self.model_fields_set:
            self.tier = 0
        elif (
            clean_id != "full"
            and "tier" not in self.model_fields_set
            and self.is_canonical is not True
        ):
            self.tier = 10
        resolved_canonical = (
            bool(self.is_canonical)
            if self.is_canonical is not None
            else (self.tier == 100 and clean_scope.lower() == "global")
        )
        if self.timeout_seconds is None:
            if resolved_canonical:
                self.timeout_seconds = 7200.0
            else:
                declared_cap = (
                    float(self.declared_seconds) * 2.5
                    if self.declared_seconds is not None
                    else 0.0
                )
                self.timeout_seconds = max(_MAX_INLINE_SCREEN_TIMEOUT_SECONDS, declared_cap)
        self.rung_id = clean_id
        self.command = clean_cmd
        self.scope = clean_scope
        self.is_canonical = resolved_canonical
        self.metrics = tuple(dict.fromkeys(m.strip() for m in self.metrics if str(m).strip()))
        self.early_stop_max_regression_by_metric = {
            k.strip().lower(): float(v)
            for k, v in self.early_stop_max_regression_by_metric.items()
            if str(k).strip() and float(v) > 0.0
        }
        return self


class EvaluationLadder(BaseModel):
    """Optional multi-tier, scoped `EvaluationLadder` unifying micro-probes, scoped screens, and canonical eval."""

    model_config = ConfigDict(extra="forbid")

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
        self.rungs = tuple(ordered)
        return self

    def canonical_rungs(self) -> tuple[EvaluationRung, ...]:
        """Return all top-level canonical rungs (`is_canonical=True`)."""
        return tuple(r for r in self.rungs if r.is_canonical)

    def non_canonical_rungs(self) -> tuple[EvaluationRung, ...]:
        """Return all optional micro-probe or scoped/fast-screen rungs (`is_canonical=False`)."""
        return tuple(r for r in self.rungs if not r.is_canonical)

    def resolve_rung(self, mode: str) -> EvaluationRung | None:
        """Resolve an `EvaluationRung` by exact `rung_id`, `'full'`/`'canonical'`, `'screen'`, or `scope`."""
        cleaned = (mode or "").strip()
        lowered = cleaned.lower()
        if not lowered:
            lowered = "full"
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


class DeterministicEvalContract(BaseModel):
    """Domain-neutral parameterized 0-token evaluation ladder, pre-check, affinity, and read-only contract."""

    model_config = ConfigDict(extra="forbid")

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
    readonly_paths: list[str] = Field(
        default_factory=list,
        description=(
            "Evaluator scripts and reference truth files/directories sealed against tampering. "
            "Session-level paths (`shared/...`, `{shared_dir}/...`, `{session_dir}/...`) resolve "
            "under `<session>` and are OS-locked read-only in `shared/`; absolute external paths "
            "are hash-verified in place; workspace-relative paths (`{workspace}/...`, "
            "`$FRSI_WORKSPACE/...`, or bare relative paths present in the baseline workspace such "
            "as `verifiers`) are hash-verified against each candidate checkout before and after "
            "evaluation without mutating source permissions."
        ),
    )
    topology_paths: list[str] = Field(
        default_factory=list,
        description="Workspace-relative POSIX globs whose modification or deletion changes `topology_key`.",
    )
    topology_spec_patterns: list[str] = Field(
        default_factory=list,
        description="Optional regex patterns extracting launch topology tokens from `experiment_spec`.",
    )
    hot_reload_paths: list[str] = Field(
        default_factory=list,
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
    milestone_file: str = Field(default=_DEFAULT_MILESTONES_RELPATH)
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
        self.precheck_command = (self.precheck_command or "").strip() or None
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

        def _norm_globs(items: Sequence[str]) -> list[str]:
            return list(
                dict.fromkeys(
                    g for raw in items if (g := str(raw).strip().replace("\\", "/").lstrip("/"))
                )
            )

        self.readonly_paths = list(
            dict.fromkeys(p.strip() for p in self.readonly_paths if str(p).strip())
        )
        self.topology_paths = _norm_globs(self.topology_paths)
        self.topology_spec_patterns = clean_specs
        self.early_stop_max_regression_by_metric = {
            k.strip().lower(): float(v)
            for k, v in self.early_stop_max_regression_by_metric.items()
            if str(k).strip() and float(v) > 0.0
        }
        self.hot_reload_paths = _norm_globs(self.hot_reload_paths)
        self.milestone_file = clean_milestone
        self.cleanup_command = self.cleanup_command.strip()
        return self

    def resolve_rung(self, mode: _DeterministicEvalMode) -> EvaluationRung | None:
        """Return the `EvaluationRung` matching `mode` (`rung_id`, `'full'`, `'screen'`, or `scope`)."""
        return self.ladder.resolve_rung(mode)

    def is_canonical_mode(self, mode: _DeterministicEvalMode) -> bool:
        """Return `True` when `mode` resolves to a canonical formal evaluation rung."""
        if (rung := self.ladder.resolve_rung(mode)) is not None:
            return bool(rung.is_canonical)
        return (mode or "").strip().lower() in ("", "full", "canonical")

    def scope_for(self, mode: _DeterministicEvalMode) -> str:
        """Return the explicit applicability `scope` configured for `mode` (default `'global'`)."""
        if (rung := self.ladder.resolve_rung(mode)) is not None:
            return rung.scope
        cleaned = (mode or "").strip()
        return (
            (cleaned.split(":", 1)[1].strip() or "global")
            if cleaned.lower().startswith("screen:")
            else "global"
        )

    def declared_seconds_for(self, mode: _DeterministicEvalMode) -> float | None:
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

    def command_for(self, mode: _DeterministicEvalMode) -> str | None:
        """Return the configured shell command template for `mode`, or `None` if unconfigured."""
        rung = self.ladder.resolve_rung(mode)
        return rung.command if rung is not None else None

    def timeout_for(self, mode: _DeterministicEvalMode, *, inline: bool = False) -> float:
        """Return the bounded monotonic wall-clock timeout in seconds for `mode`."""
        rung = self.ladder.resolve_rung(mode)
        limit = (
            float(rung.timeout_seconds)
            if rung is not None and rung.timeout_seconds is not None
            else (
                7200.0
                if self.is_canonical_mode(mode)
                else _MAX_INLINE_SCREEN_TIMEOUT_SECONDS
            )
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
        mode: _DeterministicEvalMode,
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


class _ReadonlyFileEntry(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    path: str
    in_session_shared: bool = False
    size_bytes: int = Field(ge=0)
    sha256: str
    is_executable: bool = False


class ReadonlyIntegrityManifest(BaseModel):
    """Sealed read-only baseline storing portable session-relative and workspace-relative paths."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    declared_roots: list[str] = Field(default_factory=list)
    locked_shared_dirs: list[str] = Field(default_factory=list)
    entries: list[_ReadonlyFileEntry] = Field(default_factory=list)
    workspace_readonly_roots: list[str] = Field(default_factory=list)
    workspace_entries: list[_ReadonlyFileEntry] = Field(default_factory=list)


@dataclass(frozen=True, slots=True)
class CandidatePrecheckOutcome:
    ok: bool
    topology_key: str = "default"
    hot_reload_compatible: bool = False
    warm_reuse_compatible: bool = False
    explicit_execution_mode: ExecutionMode | None = None
    bounce_reason: str = ""
    is_infra_fault: bool = False


@dataclass(frozen=True, slots=True)
class WaveCandidateDescriptor:
    exploration_id: str
    priority_tier: int
    estimated_seconds: int
    topology_key: str = "default"
    hot_reload_compatible: bool = False
    warm_reuse_compatible: bool = False
    explicit_execution_mode: ExecutionMode | None = None
    affinity_bypasses: int = 0
    arrival_order: int = 0


@dataclass(frozen=True, slots=True)
class PlannedWaveRun:
    exploration_id: str
    planned_execution_mode: ExecutionMode
    topology_key: str
    bypassed_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class DeterministicEvalResult:
    kind: _DeterministicOutcomeKind
    executed_command: str
    reason: str = ""
    exit_code: int | None = None
    wall_seconds: float = 0.0
    early_stopped: bool = False
    cleanup_ran: bool = False
    cleanup_ok: bool = True
    cleanup_detail: str = ""
    rendered_cleanup_command: str = ""
    log_path: Path | None = None
    settled_topology_key: str = ""


# ------------------------------------------------------------------
# Read-only wave affinity ordering, workspace diff pre-check, and command rendering
# ------------------------------------------------------------------


def order_wave_candidates_by_affinity(
    candidates: Sequence[WaveCandidateDescriptor],
    *,
    resident_topology: str | None = None,
    max_affinity_bypasses: int = MAX_AFFINITY_BYPASS_COUNT,
) -> list[PlannedWaveRun]:
    """Order a co-leased candidate batch to amortize warm topologies without starving cold starts."""
    if not candidates:
        return []

    remaining = list(candidates)
    planned: list[PlannedWaveRun] = []
    cur_topology: str | None = (resident_topology or "").strip() or None
    bypass_cap = max(1, int(max_affinity_bypasses))

    def _reuse_mode(cand: WaveCandidateDescriptor) -> ExecutionMode | None:
        if cur_topology is None or cand.topology_key != cur_topology:
            return None
        if cand.explicit_execution_mode == "cold_start":
            return None
        if cand.explicit_execution_mode in ("hot_reload", "warm_reuse"):
            return cand.explicit_execution_mode
        if cand.hot_reload_compatible:
            return "hot_reload"
        return "warm_reuse" if cand.warm_reuse_compatible else None

    def _emit(chosen: WaveCandidateDescriptor, mode: ExecutionMode, *, jumped: bool) -> None:
        nonlocal cur_topology
        remaining.remove(chosen)
        bypassed = (
            tuple(
                other.exploration_id
                for other in remaining
                if other.exploration_id != BASELINE_ID
                and other.arrival_order < chosen.arrival_order
            )
            if jumped
            else ()
        )
        planned.append(
            PlannedWaveRun(
                exploration_id=chosen.exploration_id,
                planned_execution_mode=mode,
                topology_key=chosen.topology_key,
                bypassed_ids=bypassed,
            )
        )
        cur_topology = chosen.topology_key

    for base_cand in sorted(
        (c for c in remaining if c.exploration_id == BASELINE_ID or c.priority_tier == 0),
        key=lambda c: c.arrival_order,
    ):
        _emit(base_cand, base_cand.explicit_execution_mode or "cold_start", jumped=False)

    while remaining:
        if starved := [c for c in remaining if c.affinity_bypasses >= bypass_cap]:
            lead = min(
                starved, key=lambda c: (c.priority_tier, c.arrival_order, c.estimated_seconds)
            )
            starved_explicit = (
                lead.explicit_execution_mode
                if (cur_topology is None or cur_topology == lead.topology_key)
                else None
            )
            _emit(
                lead,
                _reuse_mode(lead) or starved_explicit or "cold_start",
                jumped=False,
            )
            continue

        if warm_matches := [(rm, c) for c in remaining if (rm := _reuse_mode(c)) is not None]:
            chosen_mode, chosen_cand = min(
                warm_matches,
                key=lambda p: (
                    0 if p[0] == "hot_reload" else 1,
                    p[1].priority_tier,
                    p[1].estimated_seconds,
                    p[1].arrival_order,
                ),
            )
            earliest = min(c.arrival_order for c in remaining)
            _emit(chosen_cand, chosen_mode, jumped=(chosen_cand.arrival_order > earliest))
            continue

        clusters: dict[str, list[WaveCandidateDescriptor]] = {}
        for cand in remaining:
            clusters.setdefault(cand.topology_key, []).append(cand)
        best_topo = min(
            clusters,
            key=lambda tkey: (
                min(c.priority_tier for c in clusters[tkey]),
                -sum(
                    1
                    for c in clusters[tkey]
                    if c.hot_reload_compatible
                    or c.warm_reuse_compatible
                    or c.explicit_execution_mode in ("hot_reload", "warm_reuse")
                ),
                min(c.estimated_seconds for c in clusters[tkey]),
                min(c.arrival_order for c in clusters[tkey]),
            ),
        )
        lead = min(
            clusters[best_topo],
            key=lambda c: (
                c.priority_tier,
                0 if c.explicit_execution_mode == "cold_start" else 1,
                c.estimated_seconds,
                c.arrival_order,
            ),
        )
        lead_mode: ExecutionMode = (
            lead.explicit_execution_mode
            if lead.explicit_execution_mode is not None
            and (cur_topology is None or cur_topology == best_topo)
            else "cold_start"
        )
        earliest = min(c.arrival_order for c in remaining)
        _emit(lead, lead_mode, jumped=(lead.arrival_order > earliest))

    return planned


async def run_candidate_wave_precheck(
    *,
    contract: DeterministicEvalContract,
    session_directory: Path,
    shared_directory: Path,
    item_directory: Path,
    workspace_path: Path | None,
    parent_workspace_path: Path | None,
    exploration_id: str,
    evaluation_mode: _DeterministicEvalMode,
    experiment_spec: str | None,
    resident_topology: str | None,
) -> CandidatePrecheckOutcome:
    """Execute `<0.1s` bidirectional workspace pre-check plus optional `contract.precheck_command`."""
    if exploration_id == BASELINE_ID:
        return CandidatePrecheckOutcome(
            ok=True,
            topology_key=_extract_spec_topology_key(
                experiment_spec, contract.topology_spec_patterns
            ),
            hot_reload_compatible=False,
            warm_reuse_compatible=contract.supports_warm_reuse,
            explicit_execution_mode="cold_start",
        )

    static_outcome = await asyncio.to_thread(
        _inspect_workspace_changes_and_topology,
        workspace_path,
        parent_workspace_path=parent_workspace_path,
        experiment_spec=experiment_spec,
        contract=contract,
    )
    if not static_outcome.ok or not contract.precheck_command:
        return static_outcome

    rendered_cmd, env = _render_deterministic_command(
        contract.precheck_command,
        session_directory=session_directory,
        shared_directory=shared_directory,
        item_directory=item_directory,
        artifacts_directory=(item_directory / "artifacts").resolve(),
        report_json_path=(item_directory / EXPERIMENT_REPORT_FILENAME).resolve(),
        milestones_path=(item_directory / contract.milestone_file).resolve(),
        workspace_path=workspace_path,
        parent_workspace_path=parent_workspace_path,
        exploration_id=exploration_id,
        evaluation_mode=evaluation_mode,
        rung_id=(
            resolved_rung.rung_id
            if (resolved_rung := contract.resolve_rung(evaluation_mode)) is not None
            else evaluation_mode
        ),
        evaluation_scope=contract.scope_for(evaluation_mode),
        leased_units=(),
        resident_topology=resident_topology,
        topology_key=static_outcome.topology_key,
    )
    try:
        proc = await asyncio.create_subprocess_shell(
            rendered_cmd,
            cwd=str(session_directory.resolve()),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            env=env,
            start_new_session=(sys.platform != "win32"),
            creationflags=BACKGROUND_PROCESS_FLAGS,
        )
        try:
            async with asyncio.timeout(float(contract.precheck_timeout_seconds)):
                raw_out, _ = await proc.communicate()
        except TimeoutError:
            await terminate_process_tree(proc, timeout=0.5)
            return CandidatePrecheckOutcome(
                ok=False,
                bounce_reason=(
                    f"`precheck_command` timed out after {float(contract.precheck_timeout_seconds):g}s."
                ),
            )
        finally:
            if proc.returncode is None:
                await terminate_process_tree(proc, timeout=1.0)
    except OSError as launch_err:
        return CandidatePrecheckOutcome(
            ok=False,
            bounce_reason=f"Failed to launch `precheck_command`: {launch_err}",
            is_infra_fault=True,
        )

    out_text = raw_out.decode("utf-8", errors="replace").strip()
    for line in reversed(out_text.splitlines()):
        cand_line = line.strip()
        if cand_line.startswith("{") and cand_line.endswith("}"):
            with suppress(ValueError):
                if isinstance(obj := json.loads(cand_line), dict):
                    if infra_msg := str(obj.get("infra_fault") or "").strip():
                        return CandidatePrecheckOutcome(
                            ok=False,
                            bounce_reason=infra_msg,
                            is_infra_fault=True,
                        )
                    bounce_msg = str(obj.get("bounce_reason") or "").strip()
                    if obj.get("ok") is False or bounce_msg:
                        return CandidatePrecheckOutcome(
                            ok=False,
                            bounce_reason=bounce_msg or "Rejected by `precheck_command`.",
                        )
                    raw_mode = obj.get("execution_mode")
                    exp_mode: ExecutionMode | None = (
                        raw_mode if raw_mode in ("hot_reload", "warm_reuse", "cold_start") else None
                    )
                    return CandidatePrecheckOutcome(
                        ok=True,
                        topology_key=str(obj.get("topology_key") or "").strip()
                        or static_outcome.topology_key,
                        hot_reload_compatible=(
                            bool(obj["hot_reload_compatible"])
                            if "hot_reload_compatible" in obj
                            else (exp_mode == "hot_reload" or static_outcome.hot_reload_compatible)
                        ),
                        warm_reuse_compatible=(
                            bool(obj["warm_reuse_compatible"])
                            if "warm_reuse_compatible" in obj
                            else (
                                exp_mode in ("hot_reload", "warm_reuse")
                                or static_outcome.warm_reuse_compatible
                            )
                        ),
                        explicit_execution_mode=exp_mode,
                    )

    if proc.returncode is not None and proc.returncode != 0:
        tail = " | ".join(ln.strip() for ln in out_text.splitlines() if ln.strip())[-360:]
        return CandidatePrecheckOutcome(
            ok=False,
            bounce_reason=tail or f"`precheck_command` exited with code {proc.returncode}.",
            is_infra_fault=proc.returncode in (126, 127, 255),
        )
    return static_outcome


def render_contract_cleanup_command(
    template: str,
    *,
    session_directory: Path,
    shared_directory: Path,
    item_directory: Path,
    workspace_path: Path | None,
    exploration_id: str,
    evaluation_mode: _DeterministicEvalMode,
    leased_units: Sequence[str],
    parent_workspace_path: Path | None = None,
    resident_topology: str | None = None,
    expected_execution_mode: ExecutionMode | None = None,
    topology_key: str = "default",
    milestone_file: str = _DEFAULT_MILESTONES_RELPATH,
    rung_id: str | None = None,
    evaluation_scope: str = "global",
) -> str:
    """Render a contract `cleanup_command` template so persisted leases hold executable shell text."""
    cleaned = template.strip()
    if not cleaned:
        return ""
    return _render_deterministic_command(
        cleaned,
        session_directory=session_directory,
        shared_directory=shared_directory,
        item_directory=item_directory,
        artifacts_directory=(item_directory / "artifacts").resolve(),
        report_json_path=(item_directory / EXPERIMENT_REPORT_FILENAME).resolve(),
        milestones_path=(item_directory / milestone_file).resolve(),
        workspace_path=workspace_path,
        parent_workspace_path=parent_workspace_path,
        exploration_id=exploration_id,
        evaluation_mode=evaluation_mode,
        rung_id=rung_id or evaluation_mode,
        evaluation_scope=evaluation_scope,
        leased_units=leased_units,
        resident_topology=resident_topology,
        expected_execution_mode=expected_execution_mode,
        topology_key=topology_key,
    )[0]


def _render_deterministic_command(
    template: str,
    *,
    session_directory: Path,
    shared_directory: Path,
    item_directory: Path,
    artifacts_directory: Path,
    report_json_path: Path,
    milestones_path: Path,
    workspace_path: Path | None,
    exploration_id: str,
    evaluation_mode: _DeterministicEvalMode,
    leased_units: Sequence[str],
    parent_workspace_path: Path | None = None,
    resident_topology: str | None = None,
    expected_execution_mode: ExecutionMode | None = None,
    topology_key: str = "default",
    rung_id: str | None = None,
    evaluation_scope: str = "global",
) -> tuple[str, dict[str, str]]:
    """Substitute known placeholders safely and build the isolated `FRSI_*` environment mapping."""
    session_str = str(session_directory.resolve())
    shared_str = str(shared_directory.resolve())
    item_str = str(item_directory.resolve())
    artifacts_str = str(artifacts_directory.resolve())
    report_str = str(report_json_path.resolve())
    milestones_str = str(milestones_path.resolve())
    workspace_str = str(workspace_path.resolve()) if workspace_path is not None else ""
    parent_ws_str = (
        str(parent_workspace_path.resolve()) if parent_workspace_path is not None else ""
    )
    resident_topo_str = (resident_topology or "").strip()
    expected_mode_str = expected_execution_mode or "cold_start"
    clean_topo_key = topology_key.strip() or "default"
    clean_rung_id = (rung_id or evaluation_mode or "full").strip() or "full"
    clean_scope = (evaluation_scope or "global").strip() or "global"
    units_csv = ",".join(str(u).strip() for u in leased_units if str(u).strip())
    unit_count_str = str(max(1, len(leased_units))) if leased_units else "0"

    values: dict[str, str] = {
        "workspace": workspace_str,
        "parent_workspace": parent_ws_str,
        "resident_topology": resident_topo_str,
        "expected_execution_mode": expected_mode_str,
        "topology_key": clean_topo_key,
        "artifacts_dir": artifacts_str,
        "report_json": report_str,
        "milestones_file": milestones_str,
        "item_dir": item_str,
        "exploration_id": exploration_id,
        "evaluation_mode": evaluation_mode,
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
        s, e = match.span()
        quoted = (
            s > 0
            and e < len(template)
            and template[s - 1] in ("'", '"')
            and template[e] == template[s - 1]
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
        "FRSI_REPORT_JSON": report_str,
        "FRSI_MILESTONES_FILE": milestones_str,
        "FRSI_WORKSPACE": workspace_str,
        "FRSI_PARENT_WORKSPACE": parent_ws_str,
        "FRSI_RESIDENT_TOPOLOGY": resident_topo_str,
        "FRSI_EXPECTED_EXECUTION_MODE": expected_mode_str,
        "FRSI_TOPOLOGY_KEY": clean_topo_key,
        "FRSI_EXPLORATION_ID": exploration_id,
        "FRSI_EVALUATION_MODE": evaluation_mode,
        "FRSI_EVALUATION_RUNG": clean_rung_id,
        "FRSI_EVALUATION_SCOPE": clean_scope,
        "FRSI_LEASED_UNITS": units_csv,
        "FRSI_UNIT_COUNT": unit_count_str,
    }
    return _PLACEHOLDER_TOKEN_RE.sub(_replace, template), env


# ------------------------------------------------------------------
# Read-only sealing, relocation rebasing, permission locking, and 0-token execution
# ------------------------------------------------------------------


def _verify_readonly_integrity_manifest(
    session_directory: Path,
    manifest: ReadonlyIntegrityManifest | None,
    *,
    check_shared_mode_bits: bool = True,
    workspace_path: Path | None = None,
) -> str | None:
    """Verify SHA-256, file-set, symlink, and read-only permission parity against `manifest`."""
    if manifest is None:
        return None
    session_root = session_directory.resolve()
    shared_root = (session_root / "shared").resolve()
    expected_paths: set[Path] = set()

    for entry in manifest.entries:
        if _is_python_bytecode_path(Path(entry.path)):
            continue
        path = _resolve_manifest_path(
            session_root, entry.path, in_session_shared=entry.in_session_shared
        )
        try:
            st = os.lstat(path)
        except OSError:
            return f"Protected read-only file is missing on disk: `{path}`."
        if stat.S_ISLNK(st.st_mode):
            return f"Protected read-only file was replaced by a symlink: `{path}`."
        if not stat.S_ISREG(st.st_mode):
            return f"Protected read-only path is no longer a regular file: `{path}`."
        expected_paths.add(path.resolve())
        if (
            check_shared_mode_bits
            and os.name != "nt"
            and entry.in_session_shared
            and (st.st_mode & 0o222) != 0
        ):
            return (
                f"Protected session read-only file had write permissions re-enabled "
                f"(mode `{oct(st.st_mode & 0o777)}`): `{path}`."
            )
        if st.st_size != entry.size_bytes:
            return f"Protected read-only file size changed ({entry.size_bytes} -> {st.st_size} bytes): `{path}`."
        digest = _compute_file_digest(
            path,
            size_bytes=st.st_size,
            mtime_ns=st.st_mtime_ns,
            full_hash=entry.in_session_shared or not entry.sha256.startswith("chunked:"),
        )
        if digest != entry.sha256:
            return f"Protected read-only file content SHA-256 mismatch: `{path}`."

    for raw_root in manifest.declared_roots:
        root_path = _resolve_manifest_path(session_root, raw_root)
        if not root_path.exists():
            return f"Protected read-only root is missing on disk: `{root_path}`."
        if root_path.is_symlink():
            return f"Protected read-only root was replaced by a symlink: `{root_path}`."
        if root_path.is_dir():
            resolved_root = root_path.resolve()
            if (
                check_shared_mode_bits
                and os.name != "nt"
                and resolved_root != shared_root
                and resolved_root.is_relative_to(shared_root)
            ):
                with suppress(OSError):
                    dmode = os.lstat(resolved_root).st_mode
                    if (dmode & 0o222) != 0:
                        return (
                            f"Protected `shared/` directory had write permissions re-enabled "
                            f"(mode `{oct(dmode & 0o777)}`): `{resolved_root}`."
                        )
            try:
                cur_files = _walk_protected_files(
                    resolved_root, session_root=session_root, shared_root=shared_root
                )
            except ValueError as walk_err:
                return str(walk_err)
            for disc in cur_files:
                if disc not in expected_paths:
                    return f"Unexpected unsealed file added inside protected read-only directory `{resolved_root}`: `{disc}`."

    if (
        workspace_path is not None
        and workspace_path.is_dir()
        and (manifest.workspace_entries or manifest.workspace_readonly_roots)
    ):
        ws_root = workspace_path.resolve()
        expected_ws_paths: set[Path] = set()
        for entry in manifest.workspace_entries:
            if _is_python_bytecode_path(Path(entry.path)):
                continue
            rel = entry.path.strip().replace("\\", "/").lstrip("/")
            if not rel or ".." in Path(rel).parts:
                return f"Invalid workspace-relative read-only path in manifest: `{entry.path}`."
            path = ws_root / rel
            try:
                st = os.lstat(path)
            except OSError:
                return f"Protected workspace read-only file is missing in checkout: `{rel}` (`{path}`)."
            if stat.S_ISLNK(st.st_mode):
                return f"Protected workspace read-only file was replaced by a symlink: `{rel}` (`{path}`)."
            if not stat.S_ISREG(st.st_mode):
                return f"Protected workspace read-only path is no longer a regular file: `{rel}` (`{path}`)."
            resolved_file = path.resolve()
            if not resolved_file.is_relative_to(ws_root):
                return f"Protected workspace read-only file escapes checkout root: `{rel}` (`{path}`)."
            expected_ws_paths.add(resolved_file)
            if st.st_size != entry.size_bytes:
                return (
                    f"Protected workspace read-only file `{rel}` size changed "
                    f"({entry.size_bytes} -> {st.st_size} bytes)."
                )
            digest = _compute_file_digest(
                path,
                size_bytes=st.st_size,
                mtime_ns=st.st_mtime_ns,
                full_hash=not entry.sha256.startswith("chunked:"),
            )
            if digest != entry.sha256:
                return f"Protected workspace read-only file `{rel}` content SHA-256 mismatch."

        for raw_ws_root in manifest.workspace_readonly_roots:
            rel_root = raw_ws_root.strip().replace("\\", "/").lstrip("/")
            if not rel_root or ".." in Path(rel_root).parts:
                return f"Invalid workspace-relative read-only root in manifest: `{raw_ws_root}`."
            ws_target = ws_root / rel_root
            if not ws_target.exists():
                return f"Protected workspace read-only root is missing in checkout: `{rel_root}` (`{ws_target}`)."
            if ws_target.is_symlink():
                return f"Protected workspace read-only root was replaced by a symlink: `{rel_root}` (`{ws_target}`)."
            resolved_ws_target = ws_target.resolve()
            if not resolved_ws_target.is_relative_to(ws_root):
                return f"Protected workspace read-only root escapes checkout root: `{rel_root}` (`{ws_target}`)."
            if resolved_ws_target.is_dir():
                try:
                    cur_ws_files = _walk_protected_files(
                        resolved_ws_target,
                        session_root=session_root,
                        shared_root=shared_root,
                        workspace_readonly=True,
                    )
                except ValueError as walk_err:
                    return str(walk_err)
                for disc in cur_ws_files:
                    if disc not in expected_ws_paths:
                        rel_disc = disc.relative_to(ws_root).as_posix()
                        return (
                            f"Unexpected unsealed file added inside protected workspace read-only "
                            f"directory `{rel_root}`: `{rel_disc}`."
                        )
    return None


def _is_abs_posix_or_drive(norm_path: str) -> bool:
    return norm_path.startswith("/") or (
        len(norm_path) >= 2 and norm_path[0].isalpha() and norm_path[1] == ":"
    )


def _split_shared_tail(norm_path: str) -> tuple[str, str] | None:
    trimmed = norm_path.rstrip("/")
    if trimmed.endswith("/shared"):
        return trimmed[: -len("/shared")], "shared"
    if "/shared/" in trimmed:
        prefix, tail = trimmed.rsplit("/shared/", 1)
        clean_tail = tail.lstrip("/")
        return prefix, (f"shared/{clean_tail}" if clean_tail else "shared")
    return None


def rebase_readonly_manifest_dict(
    raw_manifest: Mapping[str, object],
    session_root: Path,
) -> tuple[dict[str, object], bool]:
    """Normalize session-internal `ReadonlyIntegrityManifest` paths to portable session-relative POSIX paths."""
    resolved_session = session_root.resolve()
    updated = dict(raw_manifest)
    changed = False
    old_prefixes: set[str] = set()
    known_rels: set[str] = set()

    def _seed_shared(raw_item: str) -> None:
        norm = raw_item.strip().replace("\\", "/")
        if not norm:
            return
        if not _is_abs_posix_or_drive(norm):
            rel = norm.rstrip("/")
            if rel == "shared" or rel.startswith("shared/"):
                known_rels.add(rel)
        elif (pair := _split_shared_tail(norm)) is not None:
            if pair[0]:
                old_prefixes.add(pair[0])
            known_rels.add(pair[1])

    if isinstance(raw_locked := updated.get("locked_shared_dirs"), list):
        for item in raw_locked:
            if isinstance(item, str):
                _seed_shared(item)
    if isinstance(raw_entries := updated.get("entries"), list):
        for entry in raw_entries:
            if (
                isinstance(entry, Mapping)
                and entry.get("in_session_shared")
                and isinstance(entry.get("path"), str)
            ):
                _seed_shared(str(entry["path"]))

    def _rebase_one(raw_path: str, *, force_shared: bool = False) -> str:
        cleaned = raw_path.strip()
        norm = cleaned.replace("\\", "/")
        if not cleaned or not _is_abs_posix_or_drive(norm):
            return norm or raw_path
        cand = Path(cleaned)
        with suppress(OSError):
            resolved = cand.resolve()
            if resolved.is_relative_to(resolved_session):
                return resolved.relative_to(resolved_session).as_posix()
        if (pair := _split_shared_tail(norm)) is not None:
            prefix, target_rel = pair
            if (
                force_shared
                or (bool(prefix) and prefix in old_prefixes)
                or any(r == target_rel or r.startswith(f"{target_rel}/") for r in known_rels)
                or ((resolved_session / target_rel).exists() and not cand.exists())
            ):
                return target_rel
        return raw_path

    for key in ("declared_roots", "locked_shared_dirs"):
        if isinstance(raw_list := updated.get(key), list):
            new_list = [
                _rebase_one(it, force_shared=(key == "locked_shared_dirs"))
                if isinstance(it, str)
                else it
                for it in raw_list
            ]
            if new_list != raw_list:
                updated[key] = new_list
                changed = True

    if isinstance(raw_entries := updated.get("entries"), list):
        new_entries = [
            {**e, "path": new_p}
            if isinstance(e, Mapping)
            and isinstance(e.get("path"), str)
            and (new_p := _rebase_one(str(e["path"]), force_shared=bool(e.get("in_session_shared")))) != e["path"]
            else e
            for e in raw_entries
        ]
        if new_entries != raw_entries:
            updated["entries"] = new_entries
            changed = True
    return updated, changed


def seal_readonly_integrity_manifest(
    session_directory: Path,
    contract: DeterministicEvalContract,
) -> ReadonlyIntegrityManifest:
    """Hash protected read-only files (session/external + workspace-relative) and lock `shared/`."""
    session_root = session_directory.resolve()
    shared_root = (session_root / "shared").resolve()
    roots, workspace_roots = _collect_contract_readonly_roots(session_root, contract)

    files_to_seal: list[Path] = []
    seen_files: set[Path] = set()
    locked_dirs: list[Path] = []
    seen_dirs: set[Path] = set()

    for root in roots:
        if root.is_file() and not _is_python_bytecode_path(root) and root not in seen_files:
            seen_files.add(root)
            files_to_seal.append(root)
        elif root.is_dir():
            for fpath in _walk_protected_files(
                root, session_root=session_root, shared_root=shared_root
            ):
                if fpath not in seen_files:
                    seen_files.add(fpath)
                    files_to_seal.append(fpath)
            if root.is_relative_to(shared_root):
                for dirpath_str, _, _ in os.walk(root, topdown=False, followlinks=False):
                    dpath = Path(dirpath_str).resolve()
                    if (
                        dpath != shared_root
                        and dpath.is_relative_to(shared_root)
                        and not _is_excluded_shared_entry(dpath, shared_root)
                        and dpath not in seen_dirs
                    ):
                        seen_dirs.add(dpath)
                        locked_dirs.append(dpath)

    def _encode(target: Path) -> str:
        return (
            target.relative_to(session_root).as_posix()
            if target.is_relative_to(session_root)
            else str(target)
        )

    entries: list[_ReadonlyFileEntry] = []
    for fpath in sorted(files_to_seal, key=str):
        st = os.lstat(fpath)
        in_session = fpath.is_relative_to(shared_root)
        entries.append(
            _ReadonlyFileEntry(
                path=_encode(fpath),
                in_session_shared=in_session,
                size_bytes=st.st_size,
                sha256=_compute_file_digest(
                    fpath,
                    size_bytes=st.st_size,
                    mtime_ns=st.st_mtime_ns,
                    full_hash=in_session or st.st_size <= _LARGE_EXTERNAL_FILE_BYTES,
                ),
                is_executable=bool(st.st_mode & 0o111),
            )
        )

    ws_declared_roots: list[str] = []
    ws_files_to_seal: list[tuple[str, Path]] = []
    seen_ws_rel_files: set[str] = set()
    for rel_root, canonical_target, ws_root in workspace_roots:
        if rel_root not in ws_declared_roots:
            ws_declared_roots.append(rel_root)
        if canonical_target.is_file():
            rel_file = canonical_target.relative_to(ws_root).as_posix()
            if rel_file not in seen_ws_rel_files:
                seen_ws_rel_files.add(rel_file)
                ws_files_to_seal.append((rel_file, canonical_target))
        elif canonical_target.is_dir():
            for fpath in _walk_protected_files(
                canonical_target,
                session_root=session_root,
                shared_root=shared_root,
                workspace_readonly=True,
            ):
                rel_file = fpath.relative_to(ws_root).as_posix()
                if rel_file not in seen_ws_rel_files:
                    seen_ws_rel_files.add(rel_file)
                    ws_files_to_seal.append((rel_file, fpath))

    ws_entries: list[_ReadonlyFileEntry] = []
    for rel_file, fpath in sorted(ws_files_to_seal, key=lambda pair: pair[0]):
        st = os.lstat(fpath)
        ws_entries.append(
            _ReadonlyFileEntry(
                path=rel_file,
                in_session_shared=False,
                size_bytes=st.st_size,
                sha256=_compute_file_digest(
                    fpath,
                    size_bytes=st.st_size,
                    mtime_ns=st.st_mtime_ns,
                    full_hash=st.st_size <= _LARGE_EXTERNAL_FILE_BYTES,
                ),
                is_executable=bool(st.st_mode & 0o111),
            )
        )

    manifest = ReadonlyIntegrityManifest(
        declared_roots=[_encode(r) for r in roots],
        locked_shared_dirs=[_encode(d) for d in locked_dirs],
        entries=entries,
        workspace_readonly_roots=ws_declared_roots,
        workspace_entries=ws_entries,
    )
    relock_shared_readonly_paths(session_root, manifest)
    return manifest


def relock_shared_readonly_paths(
    session_directory: Path,
    manifest: ReadonlyIntegrityManifest | None,
) -> None:
    """Apply read-only OS permission bits (`0o444` / `0o555`) to `<session>/shared/` entries."""
    _set_shared_permissions(session_directory, manifest, writable=False)


def unlock_shared_readonly_paths(
    session_directory: Path,
    manifest: ReadonlyIntegrityManifest | None,
) -> None:
    """Restore owner write bits on `<session>/shared/` entries under the exclusive `shared/` write lock."""
    _set_shared_permissions(session_directory, manifest, writable=True)


def _set_shared_permissions(
    session_directory: Path,
    manifest: ReadonlyIntegrityManifest | None,
    *,
    writable: bool,
) -> None:
    if manifest is None:
        return
    session_root = session_directory.resolve()
    shared_root = (session_root / "shared").resolve()
    dirs = sorted(manifest.locked_shared_dirs, key=len, reverse=not writable)
    if writable:
        for raw_dir in dirs:
            dpath = _resolve_manifest_path(session_root, raw_dir, in_session_shared=True)
            if (
                not dpath.is_symlink()
                and dpath.is_dir()
                and dpath.resolve() != shared_root
                and dpath.resolve().is_relative_to(shared_root)
            ):
                with suppress(OSError):
                    os.chmod(dpath, 0o700)
    for entry in manifest.entries:
        if entry.in_session_shared:
            fpath = _resolve_manifest_path(session_root, entry.path, in_session_shared=True)
            if (
                not fpath.is_symlink()
                and fpath.is_file()
                and fpath.resolve().is_relative_to(session_root)
            ):
                with suppress(OSError):
                    os.chmod(
                        fpath,
                        (0o700 if entry.is_executable else 0o600)
                        if writable
                        else (0o555 if entry.is_executable else 0o444),
                    )
    if not writable:
        for raw_dir in dirs:
            dpath = _resolve_manifest_path(session_root, raw_dir, in_session_shared=True)
            if (
                not dpath.is_symlink()
                and dpath.is_dir()
                and dpath.resolve() != shared_root
                and dpath.resolve().is_relative_to(shared_root)
            ):
                with suppress(OSError):
                    os.chmod(dpath, 0o555)


def cleanup_orphan_eval_tmp_dirs(
    runtime_directory: Path,
    preserved_active_ids: frozenset[str] | set[str] = frozenset(),
) -> None:
    """Remove `runtime/eval_tmp/*` scratch directories not owned by a live preserved PID."""
    eval_tmp_root = (runtime_directory / "eval_tmp").resolve()
    if not eval_tmp_root.is_dir():
        return
    keep_names = {f"eval-{eid}" for eid in preserved_active_ids}
    if BASELINE_ID in preserved_active_ids:
        keep_names.add("baseline_screen_cal")
    with suppress(OSError):
        for child in eval_tmp_root.iterdir():
            if child.name in keep_names:
                continue
            if child.name.startswith("eval-"):
                tail = child.name.removeprefix("eval-")
                if (tail.rsplit("-", 1)[0] if "-" in tail else tail) in preserved_active_ids:
                    continue
            shutil.rmtree(child, ignore_errors=True)


async def execute_deterministic_evaluation(
    *,
    contract: DeterministicEvalContract,
    manifest: ReadonlyIntegrityManifest | None,
    session_directory: Path,
    shared_directory: Path,
    runtime_directory: Path,
    item_directory: Path,
    workspace_path: Path | None,
    parent_workspace_path: Path | None = None,
    exploration_id: str,
    evaluation_mode: _DeterministicEvalMode,
    leased_units: Sequence[str],
    planned_execution_mode: ExecutionMode = "cold_start",
    resident_topology: str | None = None,
    topology_key: str = "default",
    target_metrics: Sequence[MetricTarget] = (),
    ancestor_baselines: Mapping[tuple[str, str, str], tuple[ParentMetricValue, ...]] | None = None,
    inline: bool = False,
    reattach_pid: int | None = None,
    prior_elapsed_seconds: float = 0.0,
    on_pid_started: Callable[[int], None] | None = None,
    should_abort: Callable[[], bool] | None = None,
    preserve_process_on_cancel: Callable[[], bool] | None = None,
    run_cleanup_fn: Callable[[str, str], Awaitable[tuple[bool, str]]] | None = None,
    on_cleanup_result: Callable[[bool, str, str], None] | None = None,
) -> DeterministicEvalResult:
    """Spawn or reattach a parameterized 0-token evaluation with read-only tamper guards and early-stop."""
    command_template = contract.command_for(evaluation_mode)
    if not command_template:
        return DeterministicEvalResult(
            kind="infra_fault",
            executed_command="",
            reason=f"No `{evaluation_mode}` command configured in `DeterministicEvalContract`.",
        )

    if reattach_pid is None:
        pre_tamper = await asyncio.to_thread(
            _verify_readonly_integrity_manifest,
            session_directory,
            manifest,
            check_shared_mode_bits=True,
            workspace_path=workspace_path,
        )
        if pre_tamper is not None:
            await asyncio.to_thread(relock_shared_readonly_paths, session_directory, manifest)
            return DeterministicEvalResult(
                kind="tamper_detected",
                executed_command=command_template,
                reason=f"Pre-evaluation read-only integrity violation: {pre_tamper}",
            )

    artifacts_dir = (item_directory / "artifacts").resolve()
    report_json_path = (item_directory / EXPERIMENT_REPORT_FILENAME).resolve()
    milestones_path = (item_directory / contract.milestone_file).resolve()
    log_path = (item_directory / DETERMINISTIC_EVAL_LOG_RELPATH).resolve()
    run_tmp_dir = (runtime_directory / "eval_tmp" / f"eval-{exploration_id}").resolve()

    resolved_rung = contract.resolve_rung(evaluation_mode)
    effective_rung_id = resolved_rung.rung_id if resolved_rung is not None else evaluation_mode
    effective_scope = contract.scope_for(evaluation_mode)
    is_canonical_rung = contract.is_canonical_mode(evaluation_mode)

    def _render(tmpl: str) -> tuple[str, dict[str, str]]:
        return _render_deterministic_command(
            tmpl,
            session_directory=session_directory,
            shared_directory=shared_directory,
            item_directory=item_directory,
            artifacts_directory=artifacts_dir,
            report_json_path=report_json_path,
            milestones_path=milestones_path,
            workspace_path=workspace_path,
            parent_workspace_path=parent_workspace_path,
            exploration_id=exploration_id,
            evaluation_mode=evaluation_mode,
            rung_id=effective_rung_id,
            evaluation_scope=effective_scope,
            leased_units=leased_units,
            resident_topology=resident_topology,
            expected_execution_mode=planned_execution_mode,
            topology_key=topology_key,
        )

    rendered_cmd, env = _render(command_template)
    rendered_cleanup = _render(contract.cleanup_command)[0] if contract.cleanup_command else ""

    proc: asyncio.subprocess.Process | None = None
    if reattach_pid is None:

        def _prepare_dirs() -> None:
            artifacts_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            log_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            milestones_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            shutil.rmtree(run_tmp_dir, ignore_errors=True)
            run_tmp_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            report_json_path.unlink(missing_ok=True)
            milestones_path.unlink(missing_ok=True)
            _purge_workspace_readonly_bytecode(workspace_path, manifest)

        await asyncio.to_thread(_prepare_dirs)
        env["TMPDIR"] = env["TMP"] = env["TEMP"] = str(run_tmp_dir)
        with log_path.open("wb") as log_handle:
            try:
                proc = await asyncio.create_subprocess_shell(
                    rendered_cmd,
                    cwd=str(session_directory.resolve()),
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=log_handle,
                    stderr=asyncio.subprocess.STDOUT,
                    env=env,
                    start_new_session=(sys.platform != "win32"),
                    creationflags=BACKGROUND_PROCESS_FLAGS,
                )
            except OSError as launch_err:
                await asyncio.to_thread(shutil.rmtree, run_tmp_dir, True)
                return DeterministicEvalResult(
                    kind="infra_fault",
                    executed_command=rendered_cmd,
                    reason=f"Failed to launch evaluation subprocess: {launch_err}",
                    log_path=log_path,
                )
        if on_pid_started is not None and proc.pid is not None:
            on_pid_started(proc.pid)

    baselines = ancestor_baselines or {}
    prior_elapsed = max(0.0, float(prior_elapsed_seconds)) if reattach_pid is not None else 0.0
    timeout_seconds = contract.timeout_for(evaluation_mode, inline=inline)
    stall_limit = float(contract.stall_timeout_seconds) if contract.stall_timeout_seconds else None
    started_mono = time.monotonic()
    deadline_mono = started_mono + max(1.0, timeout_seconds - prior_elapsed)
    last_progress_mono = started_mono
    last_progress_sig: tuple[int, int] = (0, 0)

    milestone_offset = 0
    collected_milestones: dict[tuple[str, str], ExperimentMetricResult] = {}
    early_stop_reason: str | None = None
    timed_out = stalled = aborted = preserve_live_proc = cleanup_ran = False
    target_terminated = is_clean_bounce_confirmed = cleanup_notified = False
    cleanup_ok = True
    cleanup_detail = ""
    exit_code: int | None = None
    wait_task: asyncio.Task[int] | None = (
        asyncio.create_task(proc.wait()) if proc is not None else None
    )

    def _notify_cleanup(ok: bool, detail: str) -> None:
        nonlocal cleanup_notified
        if not cleanup_notified:
            cleanup_notified = True
            if on_cleanup_result is not None:
                on_cleanup_result(ok, detail, rendered_cleanup)

    def _is_running() -> bool:
        return (not wait_task.done()) if wait_task is not None else is_pid_alive(reattach_pid)

    async def _terminate_target() -> None:
        nonlocal target_terminated
        target_terminated = True
        if proc is not None:
            await terminate_process_tree(proc, timeout=1.0)
            if wait_task is not None:
                with suppress(BaseException):
                    await wait_task
        elif reattach_pid is not None:
            await terminate_local_pid_tree(reattach_pid, grace_seconds=0.8)

    try:
        while _is_running():
            now_mono = time.monotonic()
            remaining = deadline_mono - now_mono
            if remaining <= 0.0:
                timed_out = True
                break
            if should_abort is not None and should_abort():
                aborted = True
                break

            if wait_task is not None:
                with suppress(TimeoutError):
                    await asyncio.wait_for(asyncio.shield(wait_task), timeout=min(0.5, remaining))
                if wait_task.done():
                    break
            else:
                await asyncio.sleep(min(0.5, remaining))
                if not is_pid_alive(reattach_pid):
                    break

            milestone_offset, stop_note = await asyncio.to_thread(
                _poll_milestones_file,
                milestones_path,
                milestone_offset,
                collected_milestones,
                evaluation_mode=evaluation_mode,
                is_canonical_rung=is_canonical_rung,
                rung_id=effective_rung_id,
                evaluation_scope=effective_scope,
                exploration_id=exploration_id,
                max_regression_pct=contract.early_stop_max_regression_pct,
                contract=contract,
                ancestor_baselines=baselines,
            )
            if stop_note:
                early_stop_reason = stop_note
                break

            if stall_limit is not None:
                cur_sig = await asyncio.to_thread(
                    _sample_artifacts_progress_signature,
                    artifacts_dir,
                    report_json_path,
                )
                if cur_sig != last_progress_sig:
                    last_progress_sig = cur_sig
                    last_progress_mono = time.monotonic()
                elif (time.monotonic() - last_progress_mono) >= stall_limit:
                    stalled = True
                    break

        if _is_running():
            await _terminate_target()
        exit_code = (
            proc.returncode if proc is not None else (0 if report_json_path.is_file() else None)
        )

        if early_stop_reason is None and milestones_path.is_file():
            _, stop_note = await asyncio.to_thread(
                _poll_milestones_file,
                milestones_path,
                milestone_offset,
                collected_milestones,
                evaluation_mode=evaluation_mode,
                is_canonical_rung=is_canonical_rung,
                rung_id=effective_rung_id,
                evaluation_scope=effective_scope,
                exploration_id=exploration_id,
                max_regression_pct=contract.early_stop_max_regression_pct,
                contract=contract,
                ancestor_baselines=baselines,
            )
            if stop_note:
                early_stop_reason = stop_note

        is_clean_exit = await asyncio.to_thread(
            _is_non_destructive_clean_exit,
            exploration_id=exploration_id,
            evaluation_mode=evaluation_mode,
            is_canonical_rung=is_canonical_rung,
            rung_id=effective_rung_id,
            evaluation_scope=effective_scope,
            executed_command=rendered_cmd,
            default_execution_mode=planned_execution_mode,
            wall_seconds=max(0.001, prior_elapsed + (time.monotonic() - started_mono)),
            exit_code=exit_code,
            report_json_path=report_json_path,
            timed_out=timed_out,
            stalled=stalled,
            aborted=aborted,
            early_stopped=(early_stop_reason is not None),
            target_terminated=target_terminated,
            ancestor_baselines=baselines,
        )
        is_clean_bounce_confirmed = is_clean_exit
        if (
            rendered_cleanup
            and run_cleanup_fn is not None
            and not is_clean_exit
            and (
                timed_out
                or stalled
                or aborted
                or early_stop_reason is not None
                or target_terminated
                or (exit_code is not None and exit_code != 0)
                or (proc is None and reattach_pid is not None and exit_code is None)
            )
        ):
            cleanup_ran = True
            reason_tag = (
                f"early_stop ({early_stop_reason})"
                if early_stop_reason
                else (
                    f"timeout ({timeout_seconds:.0f}s)"
                    if timed_out
                    else (
                        f"stall ({stall_limit:.0f}s)"
                        if stalled and stall_limit is not None
                        else ("aborted" if aborted else f"exit_{exit_code}")
                    )
                )
            )
            cleanup_ok, cleanup_detail = await run_cleanup_fn(rendered_cleanup, reason_tag)
            _notify_cleanup(cleanup_ok, cleanup_detail)

    except asyncio.CancelledError:
        still_alive = (proc is not None and proc.returncode is None) or (
            proc is None and is_pid_alive(reattach_pid)
        )
        preserve_live_proc = bool(
            not inline
            and not timed_out
            and not stalled
            and not aborted
            and early_stop_reason is None
            and not target_terminated
            and preserve_process_on_cancel is not None
            and preserve_process_on_cancel()
            and still_alive
        )
        if not preserve_live_proc:
            need_cancel_cleanup = bool(rendered_cleanup) and (
                still_alive
                or target_terminated
                or timed_out
                or stalled
                or aborted
                or early_stop_reason is not None
                or cleanup_ran
                or (
                    not is_clean_bounce_confirmed
                    and (
                        (proc is not None and proc.returncode not in (None, 0))
                        or (
                            proc is None
                            and reattach_pid is not None
                            and not report_json_path.is_file()
                        )
                    )
                )
            )
            try:
                if still_alive:
                    await _terminate_target()
                if (
                    need_cancel_cleanup
                    and not cleanup_ran
                    and not cleanup_notified
                    and run_cleanup_fn is not None
                ):
                    cleanup_ran = True
                    cancel_ok, cancel_detail = await run_cleanup_fn(
                        rendered_cleanup,
                        "cancelled",
                    )
                    _notify_cleanup(cancel_ok, cancel_detail)
            finally:
                if need_cancel_cleanup and not cleanup_notified:
                    _notify_cleanup(
                        False,
                        "cleanup_command interrupted by task cancellation",
                    )
        raise
    finally:
        if wait_task is not None and not wait_task.done():
            wait_task.cancel()
            with suppress(BaseException):
                await wait_task
        if not preserve_live_proc:
            await asyncio.to_thread(shutil.rmtree, run_tmp_dir, True)
            with suppress(OSError):
                if run_tmp_dir.parent.is_dir() and not any(run_tmp_dir.parent.iterdir()):
                    run_tmp_dir.parent.rmdir()

    wall_seconds = max(0.001, prior_elapsed + (time.monotonic() - started_mono))

    def _outcome(
        kind: _DeterministicOutcomeKind,
        reason: str,
        *,
        early: bool = False,
        topo: str = "",
    ) -> DeterministicEvalResult:
        return DeterministicEvalResult(
            kind=kind,
            executed_command=rendered_cmd,
            reason=reason,
            exit_code=exit_code,
            wall_seconds=wall_seconds,
            early_stopped=early,
            cleanup_ran=cleanup_ran,
            cleanup_ok=cleanup_ok,
            cleanup_detail=cleanup_detail,
            rendered_cleanup_command=rendered_cleanup,
            log_path=log_path,
            settled_topology_key=topo,
        )

    post_tamper = await asyncio.to_thread(
        _verify_readonly_integrity_manifest,
        session_directory,
        manifest,
        check_shared_mode_bits=True,
        workspace_path=workspace_path,
    )
    if post_tamper is not None:
        await asyncio.to_thread(report_json_path.unlink, True)
        await asyncio.to_thread(relock_shared_readonly_paths, session_directory, manifest)
        return _outcome(
            "tamper_detected",
            f"Post-evaluation read-only integrity violation: {post_tamper}",
        )
    if not cleanup_ok:
        return _outcome("infra_fault", f"Cleanup command failed after run ({cleanup_detail}).")
    if aborted:
        return _outcome("cancelled", "Evaluation aborted on lease teardown or session stop.")

    if early_stop_reason is not None:
        err = await asyncio.to_thread(
            _write_early_stopped_report,
            report_json_path=report_json_path,
            exploration_id=exploration_id,
            executed_command=rendered_cmd,
            default_execution_mode=planned_execution_mode,
            wall_seconds=wall_seconds,
            early_stop_reason=early_stop_reason,
            completed_milestones=collected_milestones,
            target_metrics=target_metrics,
            ancestor_baselines=baselines,
        )
        if err is not None:
            return _outcome(
                "infra_fault",
                f"Failed to synthesize early-stop report: {err}",
                early=True,
            )
        return _outcome(
            "settled",
            early_stop_reason,
            early=True,
            topo=topology_key if not cleanup_ran else "",
        )

    if report_json_path.is_file() or (exit_code == 0 and collected_milestones):
        outcome_kind, detail, resident_kept = await asyncio.to_thread(
            _normalize_and_validate_report_file,
            report_json_path=report_json_path,
            exploration_id=exploration_id,
            evaluation_mode=evaluation_mode,
            is_canonical_rung=is_canonical_rung,
            rung_id=effective_rung_id,
            evaluation_scope=effective_scope,
            executed_command=rendered_cmd,
            default_execution_mode=planned_execution_mode,
            wall_seconds=wall_seconds,
            exit_code=exit_code,
            completed_milestones=collected_milestones,
            ancestor_baselines=baselines,
        )
        if cleanup_ran or not resident_kept:
            kept_topo = ""
        elif outcome_kind == "settled":
            if exit_code in (0, None):
                kept_topo = topology_key
            elif resident_topology and topology_key == resident_topology:
                kept_topo = resident_topology
            else:
                kept_topo = ""
        elif outcome_kind == "candidate_bounced":
            kept_topo = resident_topology or ""
        else:
            kept_topo = ""
        return _outcome(outcome_kind, detail, topo=kept_topo)

    log_tail, matched_infra_line = await asyncio.to_thread(_read_log_tail_and_infra_match, log_path)
    if exploration_id != BASELINE_ID and exit_code == _CANDIDATE_BOUNCE_EXIT_CODE:
        return _outcome(
            "candidate_bounced",
            log_tail or f"Evaluator exited with bounce code {_CANDIDATE_BOUNCE_EXIT_CODE}.",
            topo="" if cleanup_ran else (resident_topology or ""),
        )

    missing_report_on_exit_zero = not timed_out and not stalled and exit_code == 0
    failure_summary = (
        f"Evaluation timed out after {timeout_seconds:.0f}s"
        if timed_out
        else (
            f"Evaluation stalled with zero artifact/log progress for {stall_limit:.0f}s"
            if stalled and stall_limit is not None
            else (
                f"Evaluator exited with code 0 without writing `{EXPERIMENT_REPORT_FILENAME}` "
                "at `$FRSI_REPORT_JSON` (contract harness must atomically write JSON to "
                "`$FRSI_REPORT_JSON` / `{report_json}` rather than stdout)"
                if missing_report_on_exit_zero
                else f"Evaluator exited with code {exit_code} without writing `{EXPERIMENT_REPORT_FILENAME}`"
            )
        )
    )
    if matched_infra_line and matched_infra_line not in log_tail:
        failure_summary = f"{failure_summary}: {matched_infra_line}"
    if log_tail:
        failure_summary = f"{failure_summary}: {log_tail}"

    is_infra = (
        exploration_id == BASELINE_ID
        or missing_report_on_exit_zero
        or exit_code in (126, 127, 255)
        or bool(matched_infra_line)
    )
    return _outcome("infra_fault" if is_infra else "candidate_crashed", failure_summary)


# ------------------------------------------------------------------
# Private domain-neutral workspace diffing, path resolution, and report helpers
# ------------------------------------------------------------------


def _is_non_destructive_clean_exit(
    *,
    exploration_id: str,
    evaluation_mode: _DeterministicEvalMode,
    is_canonical_rung: bool,
    rung_id: str | None,
    evaluation_scope: str,
    executed_command: str,
    default_execution_mode: ExecutionMode,
    wall_seconds: float,
    exit_code: int | None,
    report_json_path: Path,
    timed_out: bool,
    stalled: bool,
    aborted: bool,
    early_stopped: bool,
    target_terminated: bool,
    ancestor_baselines: Mapping[tuple[str, str, str], tuple[ParentMetricValue, ...]],
) -> bool:
    """Return `True` when a self-exited run bounced cleanly or already wrote a valid released report.

    Prevents redundant SSH `cleanup_command` teardowns and resident-topology wipes when a business-
    side evaluation failure exits non-zero after writing a schema-valid `$FRSI_REPORT_JSON` that
    explicitly confirms `resources_released=true` without stopping the resident service.
    """
    if timed_out or stalled or aborted or early_stopped or target_terminated:
        return False
    # Signal kills (`< 0` or `>= 128`), shell command-not-found/permission faults (`126`/`127`),
    # and SSH transport aborts (`255`) must always trigger `cleanup_command`.
    if exit_code is not None and (exit_code < 0 or exit_code >= 126):
        return False
    if report_json_path.is_file():
        with suppress(OSError, UnicodeError, json.JSONDecodeError):
            obj = json.loads(report_json_path.read_text(encoding="utf-8"))
            if isinstance(obj, dict):
                if str(obj.get("infra_fault") or "").strip():
                    return False
                if exploration_id != BASELINE_ID and str(obj.get("bounce_reason") or "").strip():
                    return not bool(obj.get("resident_service_stopped", False))
                if (
                    obj.get("resources_released") is True
                    and not bool(obj.get("resident_service_stopped", False))
                ):
                    validated, _ = _validate_report_payload_dict(
                        dict(obj),
                        exploration_id=exploration_id,
                        evaluation_mode=evaluation_mode,
                        is_canonical_rung=is_canonical_rung,
                        rung_id=rung_id,
                        evaluation_scope=evaluation_scope,
                        executed_command=executed_command,
                        default_execution_mode=default_execution_mode,
                        wall_seconds=wall_seconds,
                        exit_code=exit_code,
                        ancestor_baselines=ancestor_baselines,
                    )
                    if validated is not None and validated.resources_released:
                        return True
    return exploration_id != BASELINE_ID and exit_code == _CANDIDATE_BOUNCE_EXIT_CODE


def _matches_any_glob(rel_posix: str, patterns: Sequence[str]) -> bool:
    target = PurePosixPath(rel_posix)
    return any(target.full_match(pat) for pat in patterns)


def _walk_workspace_files(
    root: Path,
    *,
    explicit_globs: Sequence[str] = (),
) -> dict[str, tuple[Path, os.stat_result]]:
    """Collect regular workspace files without size truncation, honoring explicit dotfile globs."""
    allow_dot_entries = any(
        seg.startswith(".") and seg not in (".", "..")
        for pat in explicit_globs
        for seg in pat.split("/")
    )
    discovered: dict[str, tuple[Path, os.stat_result]] = {}
    for dirpath_str, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        dirnames[:] = [
            d
            for d in sorted(dirnames)
            if d not in _IGNORED_WORKSPACE_DIRS and (allow_dot_entries or not d.startswith("."))
        ]
        cur_dir = Path(dirpath_str)
        for fname in sorted(filenames):
            fpath = cur_dir / fname
            rel_posix = fpath.relative_to(root).as_posix()
            has_dot_part = fname.startswith(".") or any(
                part.startswith(".") for part in rel_posix.split("/")
            )
            if has_dot_part and not (
                allow_dot_entries and _matches_any_glob(rel_posix, explicit_globs)
            ):
                continue
            with suppress(OSError):
                st = os.lstat(fpath)
                if stat.S_ISREG(st.st_mode):
                    discovered[rel_posix] = (fpath, st)
    return discovered


def _compare_and_hash_large_file(
    cand_file: Path,
    cand_st: os.stat_result,
    parent_entry: tuple[Path, os.stat_result] | None,
    *,
    need_digest: bool,
) -> tuple[bool, bytes]:
    """Compare a `> 2 MiB` file by size and streaming 256 KiB chunks, hashing only when needed."""
    if parent_entry is not None:
        parent_file, parent_st = parent_entry
        if parent_st.st_size == cand_st.st_size:
            if cand_st.st_ino != 0 and (cand_st.st_dev, cand_st.st_ino) == (
                parent_st.st_dev,
                parent_st.st_ino,
            ):
                return False, b""
            hasher = hashlib.sha256() if need_digest else None
            with cand_file.open("rb") as c_stream, parent_file.open("rb") as p_stream:
                while True:
                    c_chunk = c_stream.read(262_144)
                    p_chunk = p_stream.read(262_144)
                    if hasher is not None and c_chunk:
                        hasher.update(c_chunk)
                    if c_chunk != p_chunk:
                        if hasher is not None:
                            while rest := c_stream.read(262_144):
                                hasher.update(rest)
                            return True, hasher.digest()
                        return True, b""
                    if not c_chunk:
                        return False, b""
    if not need_digest:
        return True, b""
    hasher = hashlib.sha256()
    with cand_file.open("rb") as c_stream:
        while chunk := c_stream.read(262_144):
            hasher.update(chunk)
    return True, hasher.digest()


def _inspect_workspace_changes_and_topology(
    workspace_path: Path | None,
    *,
    parent_workspace_path: Path | None,
    experiment_spec: str | None,
    contract: DeterministicEvalContract,
) -> CandidatePrecheckOutcome:
    """Bidirectionally diff candidate vs parent workspace and classify topology purely from `contract`."""
    base_topo = _extract_spec_topology_key(experiment_spec, contract.topology_spec_patterns)
    if workspace_path is None or not workspace_path.is_dir():
        return CandidatePrecheckOutcome(
            ok=True,
            topology_key=base_topo,
            hot_reload_compatible=False,
            warm_reuse_compatible=contract.supports_warm_reuse,
        )

    explicit_globs = (*contract.topology_paths, *contract.hot_reload_paths)
    cand_map = _walk_workspace_files(workspace_path.resolve(), explicit_globs=explicit_globs)
    parent_map = (
        _walk_workspace_files(parent_workspace_path.resolve(), explicit_globs=explicit_globs)
        if parent_workspace_path is not None and parent_workspace_path.is_dir()
        else {}
    )
    deleted_rels = sorted(set(parent_map) - set(cand_map))
    changed_rels: list[str] = []
    changed_digests: dict[str, bytes] = {}

    for rel_posix, (cand_file, cand_st) in sorted(cand_map.items()):
        is_topo_path = bool(
            contract.topology_paths and _matches_any_glob(rel_posix, contract.topology_paths)
        )
        parent_entry = parent_map.get(rel_posix)
        if cand_st.st_size > _MAX_PRECHECK_FILE_BYTES:
            try:
                changed, large_digest = _compare_and_hash_large_file(
                    cand_file,
                    cand_st,
                    parent_entry,
                    need_digest=is_topo_path,
                )
            except OSError:
                continue
            if changed:
                changed_rels.append(rel_posix)
                if is_topo_path:
                    changed_digests[rel_posix] = large_digest
            continue

        try:
            cand_bytes = cand_file.read_bytes()
        except OSError:
            continue
        if parent_entry is not None:
            parent_file, parent_st = parent_entry
            if parent_st.st_size == len(cand_bytes):
                with suppress(OSError):
                    if (
                        cand_st.st_ino != 0
                        and (cand_st.st_dev, cand_st.st_ino) == (parent_st.st_dev, parent_st.st_ino)
                    ) or parent_file.read_bytes() == cand_bytes:
                        continue

        changed_rels.append(rel_posix)
        if is_topo_path:
            changed_digests[rel_posix] = hashlib.sha256(cand_bytes).digest()
        suffix = cand_file.suffix.lower()

        try:
            text_body = cand_bytes.decode("utf-8")
        except UnicodeDecodeError as enc_err:
            if suffix in (".py", ".json"):
                return CandidatePrecheckOutcome(
                    ok=False,
                    bounce_reason=f"Invalid UTF-8 in `{rel_posix}`: {enc_err}",
                )
            continue

        if _CONFLICT_MARKER_RE.search(text_body):
            return CandidatePrecheckOutcome(
                ok=False,
                bounce_reason=f"Unresolved merge conflict marker in `{rel_posix}`.",
            )
        if suffix == ".py":
            try:
                ast.parse(text_body, filename=rel_posix)
            except SyntaxError as syn_err:
                return CandidatePrecheckOutcome(
                    ok=False,
                    bounce_reason=f"Python SyntaxError in `{rel_posix}` line {syn_err.lineno}: {syn_err.msg}",
                )
        elif suffix == ".json":
            try:
                json.loads(text_body)
            except json.JSONDecodeError as json_err:
                return CandidatePrecheckOutcome(
                    ok=False,
                    bounce_reason=f"Invalid JSON in `{rel_posix}` line {json_err.lineno}: {json_err.msg}",
                )

    topo_hasher = hashlib.sha256()
    has_topology_diff = False
    if contract.topology_paths:
        for rel_posix in changed_rels:
            if _matches_any_glob(rel_posix, contract.topology_paths):
                has_topology_diff = True
                topo_hasher.update(f"M:{rel_posix}:".encode())
                topo_hasher.update(changed_digests[rel_posix])
        for rel_posix in deleted_rels:
            if _matches_any_glob(rel_posix, contract.topology_paths):
                has_topology_diff = True
                topo_hasher.update(f"D:{rel_posix}".encode())

    topo_key = (
        f"{base_topo}:topo-{topo_hasher.hexdigest()[:10]}" if has_topology_diff else base_topo
    )
    can_hot_reload = bool(
        contract.supports_hot_reload
        and contract.hot_reload_paths
        and not has_topology_diff
        and not deleted_rels
        and changed_rels
        and all(_matches_any_glob(r, contract.hot_reload_paths) for r in changed_rels)
    )
    can_warm_reuse = bool(contract.supports_warm_reuse and not has_topology_diff)
    return CandidatePrecheckOutcome(
        ok=True,
        topology_key=topo_key,
        hot_reload_compatible=can_hot_reload,
        warm_reuse_compatible=can_warm_reuse,
    )


def _extract_spec_topology_key(experiment_spec: str | None, spec_patterns: Sequence[str]) -> str:
    text = (experiment_spec or "").strip()
    if not text:
        return "default"
    if explicit := _SPEC_EXPLICIT_TOPOLOGY_RE.search(text):
        return explicit.group(1).strip() or "default"
    if not spec_patterns:
        return "default"
    tokens = {
        tok
        for pat in spec_patterns
        for m in re.finditer(pat, text)
        if (tok := " ".join((m.group(1) if m.lastindex else m.group(0)).split()))
    }
    if not tokens:
        return "default"
    return f"spec-{hashlib.sha256('|'.join(sorted(tokens)).encode('utf-8')).hexdigest()[:10]}"


def _resolve_manifest_path(
    session_root: Path,
    raw_path: str,
    *,
    in_session_shared: bool = False,
) -> Path:
    cleaned = raw_path.strip()
    norm = cleaned.replace("\\", "/")
    if not _is_abs_posix_or_drive(norm):
        return session_root / norm
    cand = Path(cleaned)
    if (pair := _split_shared_tail(norm)) is not None:
        rebased = session_root / pair[1]
        if in_session_shared:
            with suppress(OSError):
                if cand.exists() and cand.resolve().is_relative_to(session_root):
                    return cand
            return rebased
        if not cand.exists() and rebased.exists():
            return rebased
    return cand


def _expand_contract_session_tokens(
    raw: str,
    *,
    session_root: Path,
    shared_root: Path,
) -> str:
    """Expand `{shared_dir}`, `{session_dir}`, `$FRSI_SHARED_DIR`, and `$FRSI_SESSION_DIR` tokens."""
    shared_str = str(shared_root)
    session_str = str(session_root)
    return (
        raw.replace("{shared_dir}", shared_str)
        .replace("${FRSI_SHARED_DIR}", shared_str)
        .replace("$FRSI_SHARED_DIR", shared_str)
        .replace("{session_dir}", session_str)
        .replace("${FRSI_SESSION_DIR}", session_str)
        .replace("$FRSI_SESSION_DIR", session_str)
    )


def _is_sealable_session_path(target: Path, *, session_root: Path, shared_root: Path) -> bool:
    """Return `True` when `target` is inside `shared/` or a non-mutable top-level `<session>/` file."""
    if target == shared_root or target.is_relative_to(shared_root):
        return True
    if not target.is_relative_to(session_root) or target == session_root:
        return False
    rel_parts = target.relative_to(session_root).parts
    return bool(rel_parts and rel_parts[0] not in _MUTABLE_SESSION_TOP_DIRS)


_WORKSPACE_READONLY_TOKEN_PREFIXES: tuple[str, ...] = (
    "{workspace}/",
    "${FRSI_WORKSPACE}/",
    "$FRSI_WORKSPACE/",
)
_READONLY_CACHE_DIRS: frozenset[str] = frozenset(
    {
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
    }
)


def _extract_explicit_workspace_readonly_relpath(raw_entry: str) -> str | None:
    """Return the normalized workspace-relative path when `raw_entry` uses `{workspace}/...` or `$FRSI_WORKSPACE/...`."""
    norm = raw_entry.strip().replace("\\", "/")
    if norm in ("{workspace}", "${FRSI_WORKSPACE}", "$FRSI_WORKSPACE"):
        raise ValueError(
            f"Declared `readonly_paths` entry `{raw_entry}` must name a specific file or "
            "subdirectory inside `{workspace}/...` rather than the entire mutable workspace root."
        )
    for prefix in _WORKSPACE_READONLY_TOKEN_PREFIXES:
        if norm.startswith(prefix):
            raw_rel = norm[len(prefix) :].strip("/")
            rel = PurePosixPath(raw_rel).as_posix() if raw_rel else ""
            if not rel or rel == "." or ".." in PurePosixPath(rel).parts or _is_abs_posix_or_drive(rel):
                raise ValueError(
                    f"Declared `readonly_paths` entry `{raw_entry}` must be a clean relative path "
                    "inside `{workspace}/` without `..`."
                )
            return rel
    return None


def _resolve_reference_workspace_candidates(session_root: Path) -> tuple[Path, ...]:
    """Return prioritized baseline/source workspace roots (`#0` checkout -> `workspaces/0-*` -> `working_directory`)."""
    candidates: list[Path] = []
    seen: set[Path] = set()

    def _push(raw: str | Path | None) -> None:
        if not raw:
            return
        expanded = safe_expanduser(raw)
        if expanded is None:
            return
        with suppress(OSError, ValueError):
            p = expanded.resolve()
            if p.is_dir() and p != session_root and p not in seen:
                seen.add(p)
                candidates.append(p)

    db_path = session_root / "explorations" / "lineage.sqlite3"
    if db_path.is_file():
        with suppress(OSError, sqlite3.Error):
            conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=1.0)
            try:
                row = conn.execute(
                    "SELECT code_workspace_path FROM explorations WHERE exploration_id = ? LIMIT 1",
                    (BASELINE_ID,),
                ).fetchone()
                if row and isinstance(row[0], str) and row[0].strip():
                    _push(row[0].strip())
            finally:
                conn.close()

    workspaces_dir = session_root / "workspaces"
    if workspaces_dir.is_dir():
        with suppress(OSError):
            for child in sorted(workspaces_dir.iterdir()):
                if child.is_dir() and (
                    child.name == BASELINE_ID or child.name.startswith(f"{BASELINE_ID}-")
                ):
                    _push(child)

    wf_record = session_root / "runtime" / "workflow.json"
    if wf_record.is_file():
        with suppress(OSError, UnicodeError, json.JSONDecodeError):
            payload = json.loads(wf_record.read_text(encoding="utf-8"))
            if isinstance(payload, Mapping):
                for key in ("working_directory", "agent_working_directory"):
                    raw_dir = payload.get(key)
                    if isinstance(raw_dir, str) and raw_dir.strip():
                        _push(raw_dir.strip())
    return tuple(candidates)


def _collect_contract_readonly_roots(
    session_root: Path,
    contract: DeterministicEvalContract,
) -> tuple[list[Path], list[tuple[str, Path, Path]]]:
    shared_root = (session_root / "shared").resolve()
    resolved_roots: list[Path] = []
    seen: set[Path] = set()
    workspace_roots: list[tuple[str, Path, Path]] = []
    seen_ws_rels: set[str] = set()
    ref_workspaces: tuple[Path, ...] | None = None

    def _get_ref_workspaces() -> tuple[Path, ...]:
        nonlocal ref_workspaces
        if ref_workspaces is None:
            ref_workspaces = _resolve_reference_workspace_candidates(session_root)
        return ref_workspaces

    def _add(raw_path: Path, *, explicit: bool) -> None:
        if raw_path.is_symlink():
            target = raw_path.resolve()
            if raw_path.parent.resolve().is_relative_to(session_root) and not target.is_relative_to(
                session_root
            ):
                raise ValueError(
                    f"Read-only path `{raw_path}` is a symlink escaping `{session_root}`."
                )
        if not raw_path.exists():
            if explicit:
                raise ValueError(f"Declared `readonly_paths` entry does not exist: `{raw_path}`.")
            return
        canonical = raw_path.resolve()
        if canonical == shared_root:
            for child in sorted(shared_root.iterdir()):
                if not _is_excluded_shared_entry(child, shared_root):
                    _add(child, explicit=False)
            return
        if canonical.is_relative_to(shared_root) and _is_excluded_shared_entry(
            canonical, shared_root
        ):
            return
        if canonical not in seen:
            seen.add(canonical)
            resolved_roots.append(canonical)

    def _first_symlink_component(target: Path, stop_root: Path) -> Path | None:
        cur = target
        while cur != stop_root and cur != cur.parent:
            if cur.is_symlink():
                return cur
            cur = cur.parent
        return None

    def _try_add_workspace_rel(rel_posix: str, *, raw_entry: str) -> bool:
        for ws_root in _get_ref_workspaces():
            cand = ws_root / rel_posix
            sym_component = _first_symlink_component(cand, ws_root)
            if not cand.exists() and sym_component is None:
                continue
            if sym_component is not None:
                if not cand.exists():
                    raise ValueError(
                        f"Workspace read-only path `{raw_entry}` (`{cand}`) is a broken symlink."
                    )
                target = cand.resolve()
                if not target.is_relative_to(ws_root):
                    raise ValueError(
                        f"Workspace read-only path `{raw_entry}` (`{cand}`) is a symlink escaping `{ws_root}`."
                    )
                resolved_rel = target.relative_to(ws_root).as_posix()
                sym_rel = sym_component.relative_to(ws_root).as_posix()
                raise ValueError(
                    f"Workspace read-only path `{raw_entry}` traverses symlink `{sym_rel}`; "
                    f"list the resolved relative target path `{resolved_rel}` directly in `readonly_paths`."
                )
            canonical = cand.resolve()
            if not canonical.is_relative_to(ws_root):
                raise ValueError(
                    f"Workspace read-only path `{raw_entry}` (`{cand}`) escapes `{ws_root}`."
                )
            if rel_posix not in seen_ws_rels:
                seen_ws_rels.add(rel_posix)
                workspace_roots.append((rel_posix, canonical, ws_root))
            return True
        return False

    readonly_errors: list[str] = []
    for raw_entry in contract.readonly_paths:
        try:
            explicit_ws_rel = _extract_explicit_workspace_readonly_relpath(raw_entry)
            if explicit_ws_rel is not None:
                if not _try_add_workspace_rel(explicit_ws_rel, raw_entry=raw_entry):
                    checked = (
                        ", ".join(f"`{w}`" for w in _get_ref_workspaces())
                        or "(no baseline workspace provisioned yet)"
                    )
                    readonly_errors.append(
                        f"Declared workspace `readonly_paths` entry `{raw_entry}` does not exist under "
                        f"reference workspace(s): {checked}."
                    )
                continue

            expanded_entry = _expand_contract_session_tokens(
                raw_entry,
                session_root=session_root,
                shared_root=shared_root,
            )
            p = safe_expanduser(expanded_entry)
            if p is None:
                readonly_errors.append(
                    f"Declared `readonly_paths` entry `{raw_entry}` could not be expanded as a valid path."
                )
                continue
            if p.is_absolute():
                _add(p, explicit=True)
                continue

            raw_rel = expanded_entry.replace("\\", "/").strip("/")
            rel_posix = PurePosixPath(raw_rel).as_posix() if raw_rel else ""
            if not rel_posix or rel_posix == "." or ".." in PurePosixPath(rel_posix).parts:
                readonly_errors.append(
                    f"Declared relative `readonly_paths` entry `{raw_entry}` must not be empty or contain `..`."
                )
                continue
            session_cand = session_root / rel_posix
            if session_cand.exists() or rel_posix == "shared" or rel_posix.startswith("shared/"):
                _add(session_cand, explicit=True)
                continue
            if _try_add_workspace_rel(rel_posix, raw_entry=raw_entry):
                continue
            checked_ws = ", ".join(f"`{w / rel_posix}`" for w in _get_ref_workspaces())
            ws_clause = f" or baseline workspace ({checked_ws})" if checked_ws else ""
            readonly_errors.append(
                f"Declared `readonly_paths` entry `{raw_entry}` does not exist under session root "
                f"(`{session_cand}`){ws_clause}. Use `shared/...` / `{{shared_dir}}/...` for session "
                "assets, `{workspace}/...` (or a path present in `#0`'s workspace) for per-candidate "
                "read-only paths, or an absolute host path for external truth files."
            )
        except ValueError as err:
            readonly_errors.append(str(err))

    if readonly_errors:
        raise ValueError(
            readonly_errors[0]
            if len(readonly_errors) == 1
            else "Multiple `readonly_paths` resolution errors:\n- " + "\n- ".join(readonly_errors)
        )

    for cmd in contract.all_commands():
        if not cmd:
            continue
        for match in _SHARED_SCRIPT_REF_RE.finditer(cmd):
            rel = match.group(1).strip().rstrip("'\";,)")
            if rel and ".." not in Path(rel).parts:
                _add(shared_root / rel, explicit=False)
        for match in _SESSION_SCRIPT_REF_RE.finditer(cmd):
            rel = match.group(1).strip().rstrip("'\";,)")
            if rel and ".." not in Path(rel).parts:
                cand_sess_path = session_root / rel
                if cand_sess_path.exists() and _is_sealable_session_path(
                    cand_sess_path.resolve(),
                    session_root=session_root,
                    shared_root=shared_root,
                ):
                    _add(cand_sess_path, explicit=False)
        expanded_cmd = _expand_contract_session_tokens(
            cmd,
            session_root=session_root,
            shared_root=shared_root,
        )
        with suppress(ValueError):
            for tok in shlex.split(expanded_cmd, posix=(sys.platform != "win32")):
                candidates = (tok, tok.split("=", 1)[1]) if "=" in tok else (tok,)
                for raw_cand in candidates:
                    clean_tok = raw_cand.strip().strip("'\"").rstrip(";,)")
                    if not clean_tok or "{" in clean_tok or "$" in clean_tok:
                        continue
                    with suppress(OSError):
                        tp = Path(clean_tok)
                        resolved_tp = (tp if tp.is_absolute() else (session_root / tp)).resolve()
                        if resolved_tp.exists() and _is_sealable_session_path(
                            resolved_tp,
                            session_root=session_root,
                            shared_root=shared_root,
                        ):
                            _add(resolved_tp, explicit=False)
    return resolved_roots, workspace_roots


def validate_contract_env_references(
    contract: DeterministicEvalContract,
    *,
    allowed_env_vars: Collection[str] | None = None,
) -> list[str]:
    """Return validation errors for unknown `$FRSI_*` variable references in `contract` commands.

    Called at contract registration time (never during Pydantic `checkpoint.json` deserialization)
    so persisted sessions never fail to reload across ambient shell environment differences.
    Respects single-quoted literals, backslash-escaped `\\$`, POSIX defaulted/conditional expansions
    (`${FRSI_X:-...}`, `:=`, `:+`, `-`, `=`, `+`), and inline shell bindings (`=`, `+=`, `for`,
    `select`, `read`, `printf -v`).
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


def _collect_inline_defined_frsi_vars(cmd: str) -> set[str]:
    """Collect `FRSI_*` variable names bound inline via shell assignment, `for`, `select`, `read`, or `printf -v`."""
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


def _is_python_bytecode_path(path: Path) -> bool:
    """Return `True` for `__pycache__` directories or `.pyc`/`.pyo` bytecode artifacts."""
    return path.suffix.lower() in _IGNORED_BYTECODE_SUFFIXES or any(
        part in _IGNORED_BYTECODE_DIR_NAMES for part in path.parts
    )


def _purge_workspace_readonly_bytecode(
    workspace_path: Path | None,
    manifest: ReadonlyIntegrityManifest | None,
) -> None:
    """Purge pre-existing `.pyc`/`.pyo`/`__pycache__` inside writable workspace read-only paths before eval."""
    if (
        workspace_path is None
        or manifest is None
        or not manifest.workspace_readonly_roots
        or not workspace_path.is_dir()
    ):
        return
    ws_root = workspace_path.resolve()
    for raw_ws_root in manifest.workspace_readonly_roots:
        rel_root = raw_ws_root.strip().replace("\\", "/").lstrip("/")
        if not rel_root or ".." in Path(rel_root).parts:
            continue
        ws_target = ws_root / rel_root
        if ws_target.is_symlink() or not ws_target.exists():
            continue
        resolved_target = ws_target.resolve()
        if not resolved_target.is_relative_to(ws_root):
            continue
        if resolved_target.is_file():
            pycache_dir = resolved_target.parent / "__pycache__"
            if pycache_dir.is_dir() and not pycache_dir.is_symlink():
                stem = resolved_target.stem
                for suffix in (".pyc", ".pyo"):
                    for cached in pycache_dir.glob(f"{stem}.*{suffix}"):
                        if cached.is_file() and not cached.is_symlink():
                            with suppress(OSError):
                                cached.unlink(missing_ok=True)
            for suffix in (".pyc", ".pyo"):
                direct = resolved_target.with_suffix(suffix)
                if direct != resolved_target and direct.is_file() and not direct.is_symlink():
                    with suppress(OSError):
                        direct.unlink(missing_ok=True)
        elif resolved_target.is_dir():
            for dirpath_str, dirnames, filenames in os.walk(
                resolved_target, topdown=True, followlinks=False
            ):
                cur_dir = Path(dirpath_str)
                for dname in list(dirnames):
                    if dname == "__pycache__":
                        cdir = cur_dir / dname
                        if not cdir.is_symlink():
                            shutil.rmtree(cdir, ignore_errors=True)
                        dirnames.remove(dname)
                for fname in filenames:
                    if fname.lower().endswith((".pyc", ".pyo")):
                        cfile = cur_dir / fname
                        if not cfile.is_symlink():
                            with suppress(OSError):
                                cfile.unlink(missing_ok=True)


def _is_ephemeral_readonly_cache_entry(path: Path, root: Path) -> bool:
    """Skip ephemeral bytecode/tooling caches created inside any protected read-only directory."""
    try:
        rel_parts = path.relative_to(root).parts
    except ValueError:
        return False
    if not rel_parts:
        return False
    if any(p in _READONLY_CACHE_DIRS or ".tmp-" in p for p in rel_parts):
        return True
    return path.suffix.lower() in (".pyc", ".pyo")


def _is_excluded_shared_entry(path: Path, shared_root: Path) -> bool:
    try:
        rel_parts = path.relative_to(shared_root).parts
    except ValueError:
        return False
    if not rel_parts or rel_parts[0] == "messages":
        return True
    if len(rel_parts) == 1 and rel_parts[0] in _EXCLUDED_SHARED_STIGMERGY_NAMES:
        return True
    return any(p == "__pycache__" or p.startswith(".") or ".tmp-" in p for p in rel_parts)


def _walk_protected_files(
    root: Path,
    *,
    session_root: Path,
    shared_root: Path,
    workspace_readonly: bool = False,
) -> list[Path]:
    in_shared = (not workspace_readonly) and (
        root == shared_root or root.is_relative_to(shared_root)
    )
    collected: list[Path] = []
    for dirpath_str, dirnames, filenames in os.walk(root, topdown=True, followlinks=False):
        cur_dir = Path(dirpath_str)
        kept: list[str] = []
        for dname in sorted(dirnames):
            cdir = cur_dir / dname
            if _is_ephemeral_readonly_cache_entry(cdir, root):
                continue
            if in_shared and _is_excluded_shared_entry(cdir, shared_root):
                continue
            if cdir.is_symlink():
                raise ValueError(
                    f"Symlink directory `{cdir}` is not permitted inside protected `{root}`."
                )
            kept.append(dname)
        dirnames[:] = kept
        for fname in sorted(filenames):
            cfile = cur_dir / fname
            if _is_ephemeral_readonly_cache_entry(cfile, root):
                continue
            if in_shared and _is_excluded_shared_entry(cfile, shared_root):
                continue
            if cfile.is_symlink() and (in_shared or not cfile.resolve().is_relative_to(root)):
                raise ValueError(f"Symlink `{cfile}` is not permitted inside protected `{root}`.")
            if stat.S_ISREG(os.lstat(cfile).st_mode):
                collected.append(cfile.resolve())
    return collected


def _compute_file_digest(path: Path, *, size_bytes: int, mtime_ns: int, full_hash: bool) -> str:
    if full_hash or size_bytes <= _LARGE_EXTERNAL_FILE_BYTES:
        hasher = hashlib.sha256()
        with path.open("rb") as stream:
            while chunk := stream.read(262_144):
                hasher.update(chunk)
        return hasher.hexdigest()
    head, tail = hashlib.sha256(), hashlib.sha256()
    with path.open("rb") as stream:
        head.update(stream.read(_EXTERNAL_SAMPLE_CHUNK_BYTES))
        stream.seek(max(0, size_bytes - _EXTERNAL_SAMPLE_CHUNK_BYTES))
        tail.update(stream.read(_EXTERNAL_SAMPLE_CHUNK_BYTES))
    return f"chunked:{head.hexdigest()[:24]}:{tail.hexdigest()[:24]}:{mtime_ns}"


def _sample_artifacts_progress_signature(
    artifacts_dir: Path, report_json_path: Path
) -> tuple[int, int]:
    total_bytes = latest_mtime = 0
    if report_json_path.is_file():
        with suppress(OSError):
            st = report_json_path.stat()
            total_bytes += st.st_size
            latest_mtime = max(latest_mtime, st.st_mtime_ns)
    if artifacts_dir.is_dir():
        with suppress(OSError):
            for entry in artifacts_dir.rglob("*"):
                with suppress(OSError):
                    if entry.is_file():
                        st = entry.stat()
                        total_bytes += st.st_size
                        latest_mtime = max(latest_mtime, st.st_mtime_ns)
    return total_bytes, latest_mtime


def _poll_milestones_file(
    milestones_path: Path,
    offset: int,
    collected: dict[tuple[str, str], ExperimentMetricResult],
    *,
    evaluation_mode: _DeterministicEvalMode,
    is_canonical_rung: bool = False,
    rung_id: str | None = None,
    evaluation_scope: str = "global",
    exploration_id: str,
    max_regression_pct: float | None,
    contract: DeterministicEvalContract | None = None,
    ancestor_baselines: Mapping[tuple[str, str, str], tuple[ParentMetricValue, ...]],
) -> tuple[int, str | None]:
    if not milestones_path.is_file():
        return offset, None
    try:
        with milestones_path.open("rb") as handle:
            handle.seek(offset)
            chunk = handle.read()
    except OSError:
        return offset, None
    if not chunk or (last_nl := chunk.rfind(b"\n")) < 0:
        return offset, None

    complete_bytes = chunk[: last_nl + 1]
    new_offset = offset + len(complete_bytes)
    for raw_line in complete_bytes.decode("utf-8", errors="replace").splitlines():
        if not (stripped := raw_line.strip()):
            continue
        with suppress(ValueError):
            payload = json.loads(stripped)
            if not isinstance(payload, dict):
                continue
            if payload.get("early_stop") is True or payload.get("abort_remaining") is True:
                return new_offset, str(
                    payload.get("reason")
                    or payload.get("early_stop_reason")
                    or "Evaluator milestone requested early stop."
                ).strip()
            m_obj = payload.get("measurement") if "measurement" in payload else payload
            if not isinstance(m_obj, dict) or "metric" not in m_obj:
                continue
            parsed = ExperimentMetricResult.model_validate(
                _normalize_raw_measurement_dict(
                    m_obj,
                    evaluation_mode=evaluation_mode,
                    is_canonical_rung=is_canonical_rung,
                    rung_id=rung_id,
                    evaluation_scope=evaluation_scope,
                    exploration_id=exploration_id,
                    ancestor_baselines=ancestor_baselines,
                )
            )
            collected[parsed.condition, parsed.metric] = parsed
            effective_max_reg = (
                contract.resolve_early_stop_max_regression_pct(
                    rung_id or evaluation_mode,
                    metric=parsed.metric,
                )
                if contract is not None
                else max_regression_pct
            )
            if (
                effective_max_reg is not None
                and exploration_id != BASELINE_ID
                and parsed.value is not None
                and parsed.status in ("valid", "reference")
                and (anc := ancestor_baselines.get((parsed.condition, parsed.metric, parsed.unit)))
            ):
                ref_val = max(
                    (a.value for a in anc),
                    key=lambda v: v if parsed.direction == "higher" else -v,
                )
                if abs(ref_val) > 1e-12:
                    reg_pct = (
                        (
                            (ref_val - parsed.value)
                            if parsed.direction == "higher"
                            else (parsed.value - ref_val)
                        )
                        / abs(ref_val)
                        * 100.0
                    )
                    if reg_pct > float(effective_max_reg):
                        return (
                            new_offset,
                            f"Milestone `{parsed.condition} / {parsed.metric}`={parsed.value} "
                            f"{parsed.unit} regressed {reg_pct:.2f}% (> "
                            f"{float(effective_max_reg):g}%) vs ancestor baseline {ref_val}.",
                        )
    return new_offset, None


def _normalize_raw_measurement_dict(
    raw: Mapping[str, object],
    *,
    evaluation_mode: _DeterministicEvalMode,
    is_canonical_rung: bool = False,
    rung_id: str | None = None,
    evaluation_scope: str = "global",
    exploration_id: str,
    ancestor_baselines: Mapping[tuple[str, str, str], tuple[ParentMetricValue, ...]],
) -> dict[str, object]:
    row = dict(raw)
    if (
        not is_canonical_rung
        and evaluation_mode not in ("full", "canonical")
        and exploration_id != BASELINE_ID
        and row.get("status") == "valid"
    ):
        row["status"] = "reference"
    clean_rung = (rung_id or "").strip()
    if clean_rung and clean_rung not in ("full", "canonical") and not row.get("rung_id"):
        row["rung_id"] = clean_rung
    clean_scope = (evaluation_scope or "").strip()
    if clean_scope and clean_scope.lower() != "global" and not row.get("scope"):
        row["scope"] = clean_scope
    if not row.get("parents") and exploration_id != BASELINE_ID:
        key = (
            str(row.get("condition") or "").strip(),
            str(row.get("metric") or "").strip(),
            str(row.get("unit") or "").strip(),
        )
        if anc := ancestor_baselines.get(key):
            row["parents"] = [p.model_dump(mode="json") for p in anc]
    return row


def _write_early_stopped_report(
    *,
    report_json_path: Path,
    exploration_id: str,
    executed_command: str,
    default_execution_mode: ExecutionMode,
    wall_seconds: float,
    early_stop_reason: str,
    completed_milestones: Mapping[tuple[str, str], ExperimentMetricResult],
    target_metrics: Sequence[MetricTarget],
    ancestor_baselines: Mapping[tuple[str, str, str], tuple[ParentMetricValue, ...]],
) -> str | None:
    measurements = list(completed_milestones.values())
    seen = set(completed_milestones.keys())
    for t in target_metrics:
        if (t.condition, t.metric) not in seen:
            seen.add((t.condition, t.metric))
            measurements.append(
                ExperimentMetricResult(
                    condition=t.condition,
                    metric=t.metric,
                    unit=t.unit,
                    direction=t.direction,
                    status="failed",
                    value=None,
                    evidence=DETERMINISTIC_EVAL_LOG_RELPATH,
                    parents=list(ancestor_baselines.get((t.condition, t.metric, t.unit), ())),
                )
            )
    try:
        validated = ExperimentReportSubmission.model_validate(
            {
                "exploration_id": exploration_id,
                "experiment_commands": [executed_command]
                if executed_command
                else ["early_stopped_run"],
                "execution_mode": default_execution_mode,
                "startup_load_seconds": 0.0,
                "active_eval_seconds": round(wall_seconds, 2),
                "experiment_summary": " ".join(f"Early-stopped: {early_stop_reason}".split())[:240],
                "resources_released": True,
                "measurements": [m.model_dump(mode="json") for m in measurements],
            }
        )
    except ValueError as err:
        return str(err)
    write_private_text(report_json_path, validated.model_dump_json(indent=2) + "\n")
    return None


def _validate_report_payload_dict(
    raw_obj: dict[str, object],
    *,
    exploration_id: str,
    evaluation_mode: _DeterministicEvalMode,
    is_canonical_rung: bool = False,
    rung_id: str | None = None,
    evaluation_scope: str = "global",
    executed_command: str,
    default_execution_mode: ExecutionMode,
    wall_seconds: float,
    exit_code: int | None,
    ancestor_baselines: Mapping[tuple[str, str, str], tuple[ParentMetricValue, ...]],
) -> tuple[ExperimentReportSubmission | None, str]:
    """Normalize and validate an in-memory report dict into `ExperimentReportSubmission`."""
    payload = dict(raw_obj)
    payload.pop("resident_service_stopped", None)
    declared_eid = payload.get("exploration_id")
    if declared_eid is None or not str(declared_eid).strip():
        payload["exploration_id"] = exploration_id
    elif str(declared_eid).strip() != exploration_id:
        return (
            None,
            f"`{EXPERIMENT_REPORT_FILENAME}` exploration_id {declared_eid!r} mismatches {exploration_id!r}.",
        )

    if not payload.get("experiment_commands"):
        payload["experiment_commands"] = [executed_command] if executed_command else []
    payload.setdefault("resources_released", True)
    if payload.get("execution_mode") is None:
        payload["execution_mode"] = default_execution_mode
    if payload.get("startup_load_seconds") is None and payload.get("active_eval_seconds") is None:
        payload["startup_load_seconds"] = 0.0
        payload["active_eval_seconds"] = round(wall_seconds, 2)
    elif payload.get("active_eval_seconds") is None:
        raw_load = payload.get("startup_load_seconds")
        load_s = (
            float(raw_load)
            if isinstance(raw_load, int | float) and not isinstance(raw_load, bool)
            else 0.0
        )
        payload["active_eval_seconds"] = round(max(0.0, wall_seconds - load_s), 2)

    if isinstance(raw_rows := payload.get("measurements"), list):
        payload["measurements"] = [
            _normalize_raw_measurement_dict(
                r,
                evaluation_mode=evaluation_mode,
                is_canonical_rung=is_canonical_rung,
                rung_id=rung_id,
                evaluation_scope=evaluation_scope,
                exploration_id=exploration_id,
                ancestor_baselines=ancestor_baselines,
            )
            if isinstance(r, Mapping)
            else r
            for r in raw_rows
        ]

    payload["experiment_summary"] = " ".join(
        str(payload.get("experiment_summary") or "").split()
    ) or (
        f"Deterministic `{evaluation_mode}` evaluation completed in {wall_seconds:.1f}s."
        if exit_code in (0, None)
        else f"Deterministic `{evaluation_mode}` evaluation exited with code {exit_code}."
    )
    try:
        validated = ExperimentReportSubmission.model_validate(payload)
    except ValueError as err:
        return (None, f"`{EXPERIMENT_REPORT_FILENAME}` failed schema validation: {err}")
    if not validated.resources_released:
        return (None, f"`{EXPERIMENT_REPORT_FILENAME}` reported `resources_released=false`.")
    return (validated, "")


def _normalize_and_validate_report_file(
    *,
    report_json_path: Path,
    exploration_id: str,
    evaluation_mode: _DeterministicEvalMode,
    is_canonical_rung: bool = False,
    rung_id: str | None = None,
    evaluation_scope: str = "global",
    executed_command: str,
    default_execution_mode: ExecutionMode,
    wall_seconds: float,
    exit_code: int | None,
    completed_milestones: Mapping[tuple[str, str], ExperimentMetricResult],
    ancestor_baselines: Mapping[tuple[str, str, str], tuple[ParentMetricValue, ...]],
) -> tuple[_DeterministicOutcomeKind, str, bool]:
    raw_obj: dict[str, object]
    if report_json_path.is_file():
        try:
            loaded = json.loads(report_json_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as err:
            return ("infra_fault", f"Invalid JSON in `{EXPERIMENT_REPORT_FILENAME}`: {err}", False)
        if not isinstance(loaded, dict):
            return (
                "infra_fault",
                f"`{EXPERIMENT_REPORT_FILENAME}` must contain a JSON object.",
                False,
            )
        raw_obj = dict(loaded)
    else:
        raw_obj = {
            "experiment_summary": f"Completed {len(completed_milestones)} `{evaluation_mode}` milestone(s).",
            "measurements": [m.model_dump(mode="json") for m in completed_milestones.values()],
        }

    resident_stopped = bool(raw_obj.pop("resident_service_stopped", False))
    explicit_resources_released = raw_obj.get("resources_released") is True
    if infra_msg := str(raw_obj.get("infra_fault") or "").strip():
        report_json_path.unlink(missing_ok=True)
        return ("infra_fault", infra_msg, False)
    if bounce_reason := str(raw_obj.get("bounce_reason") or "").strip():
        report_json_path.unlink(missing_ok=True)
        if exploration_id == BASELINE_ID:
            return ("infra_fault", f"Baseline `#0` reported bounce_reason: {bounce_reason}", False)
        return ("candidate_bounced", bounce_reason, not resident_stopped)

    validated, validation_err = _validate_report_payload_dict(
        raw_obj,
        exploration_id=exploration_id,
        evaluation_mode=evaluation_mode,
        is_canonical_rung=is_canonical_rung,
        rung_id=rung_id,
        evaluation_scope=evaluation_scope,
        executed_command=executed_command,
        default_execution_mode=default_execution_mode,
        wall_seconds=wall_seconds,
        exit_code=exit_code,
        ancestor_baselines=ancestor_baselines,
    )
    if validated is None:
        return ("infra_fault", validation_err, False)

    write_private_text(report_json_path, validated.model_dump_json(indent=2) + "\n")
    exit_is_signal_or_transport = exit_code is not None and (exit_code < 0 or exit_code >= 126)
    has_valid_or_ref = any(
        m.status in ("valid", "reference") and m.value is not None
        for m in validated.measurements
    )
    confirmed_resident_alive = (
        explicit_resources_released
        and not resident_stopped
        and (has_valid_or_ref or validated.execution_mode in ("warm_reuse", "hot_reload"))
    )
    resident_kept = (
        not exit_is_signal_or_transport
        and not resident_stopped
        and (exit_code in (0, None) or confirmed_resident_alive)
    )
    return (
        "settled",
        validated.experiment_summary,
        resident_kept,
    )


def _read_log_tail_and_infra_match(log_path: Path, *, max_chars: int = 420) -> tuple[str, str]:
    """Return `(concise_tail, matched_infra_line)` scanning the tail and unambiguous 8 KiB host faults."""
    if not log_path.is_file():
        return "", ""
    try:
        size = log_path.stat().st_size
        with log_path.open("rb") as stream:
            if size > 8192:
                stream.seek(size - 8192)
            raw = stream.read().decode("utf-8", errors="replace")
    except OSError:
        return "", ""
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    if not lines:
        return "", ""
    tail_lines = lines[-4:]
    tail = (" | ".join(tail_lines))[-max_chars:]
    matched_line = ""
    all_tail_sigs = (*_UNAMBIGUOUS_INFRA_STDERR_SIGNATURES, *_TAIL_INFRA_STDERR_SIGNATURES)
    for line in reversed(tail_lines):
        low = line.lower()
        if any(sig in low for sig in all_tail_sigs):
            matched_line = line[-max_chars:]
            break
    if not matched_line:
        for line in reversed(lines[:-4]):
            low = line.lower()
            if any(sig in low for sig in _UNAMBIGUOUS_INFRA_STDERR_SIGNATURES):
                matched_line = line[-max_chars:]
                break
    return tail, matched_line
