# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Boundary parsing into frozen domain records, structural Protocol decoupling, and frame atomicity.

Parsing flow:
    raw mapping / NDJSON stream --> parse_job_spec (forbids unknown keys, preserves 0.0)
                                --> frozen JobSpec --> JobExecutorProtocol consumer
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol

__all__ = [
    "BoundaryParseError",
    "JobExecutorProtocol",
    "JobSpec",
    "dispatch_verified_batch",
    "parse_atomic_ndjson_batch",
    "parse_job_spec",
]

_ALLOWED_JOB_KEYS = frozenset({"job_id", "learning_rate", "timeout_ms", "dry_run"})


class BoundaryParseError(ValueError):
    """Raised at the ingress boundary with exact field path and actionable fix."""


@dataclass(frozen=True, slots=True)
class JobSpec:
    """Validated, canonicalized job specification safe for branch-free interior execution."""

    job_id: str
    learning_rate: float
    timeout_s: float
    dry_run: bool


class JobExecutorProtocol(Protocol):
    """Structural contract declared by the scheduler; concrete runners need not inherit from it."""

    def execute_job(self, spec: JobSpec) -> float: ...


def parse_job_spec(raw: Mapping[str, Any]) -> JobSpec:
    """Parse an untrusted mapping into `JobSpec`, rejecting unknown keys and silent coercions.

    Called at CLI, RPC, or file ingress boundaries. Preserves legitimate `0.0` floats,
    rejects Python `bool <: int` scalar traps, and converts milliseconds to canonical seconds.
    """
    if not isinstance(raw, Mapping):
        raise BoundaryParseError(f"Expected mapping for job spec, got {type(raw).__name__}.")

    unknown = sorted(set(raw.keys()) - _ALLOWED_JOB_KEYS)
    if unknown:
        raise BoundaryParseError(
            f"Unknown configuration keys {unknown}; allowed: {sorted(_ALLOWED_JOB_KEYS)}."
        )

    missing = sorted(_ALLOWED_JOB_KEYS - set(raw.keys()))
    if missing:
        raise BoundaryParseError(f"Missing required configuration keys {missing}.")

    raw_id = raw["job_id"]
    if not isinstance(raw_id, str) or not raw_id.strip():
        raise BoundaryParseError("Field 'job_id' must be a non-empty string.")

    raw_lr = raw["learning_rate"]
    if (
        isinstance(raw_lr, bool)
        or not isinstance(raw_lr, (int, float))
        or not math.isfinite(float(raw_lr))
        or float(raw_lr) < 0.0
    ):
        raise BoundaryParseError(
            f"Field 'learning_rate' must be a finite float >= 0.0, got {raw_lr!r}."
        )

    raw_timeout = raw["timeout_ms"]
    if (
        isinstance(raw_timeout, bool)
        or not isinstance(raw_timeout, (int, float))
        or float(raw_timeout) <= 0.0
    ):
        raise BoundaryParseError(f"Field 'timeout_ms' must be > 0, got {raw_timeout!r}.")

    raw_dry = raw["dry_run"]
    if not isinstance(raw_dry, bool):
        raise BoundaryParseError(f"Field 'dry_run' must be an exact boolean, got {raw_dry!r}.")

    return JobSpec(
        job_id=raw_id.strip(),
        learning_rate=float(raw_lr),
        timeout_s=float(raw_timeout) / 1000.0,
        dry_run=raw_dry,
    )


def parse_atomic_ndjson_batch(raw_stream: str) -> tuple[JobSpec, ...]:
    """Parse an NDJSON batch atomically so truncated frames mutate zero interior state."""
    if not raw_stream.endswith("\n"):
        raise BoundaryParseError("Truncated NDJSON stream missing trailing newline delimiter.")
    parsed: list[JobSpec] = []
    for line_no, line in enumerate(raw_stream.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise BoundaryParseError(f"Line {line_no}: malformed JSON frame ({exc.msg}).") from exc
        parsed.append(parse_job_spec(payload))
    return tuple(parsed)


def dispatch_verified_batch(raw_stream: str, executor: JobExecutorProtocol) -> list[float]:
    """Parse full batch at ingress before invoking structural `executor` on any item."""
    specs = parse_atomic_ndjson_batch(raw_stream)
    return [executor.execute_job(spec) for spec in specs]
