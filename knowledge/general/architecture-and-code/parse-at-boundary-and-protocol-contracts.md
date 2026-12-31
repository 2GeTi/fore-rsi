<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Boundary Parsing and Structural Protocols Eliminate Defensive Interior Checks and Circular Imports

Passing raw untyped dictionaries, magic strings, or nullable option bags deep into core modules forces every interior function to re-check keys, guess default fallbacks, or catch broad exceptions that mask real data corruption. Parsing untrusted inputs once at the ingress boundary into immutable domain value objects and decoupling cross-layer dependencies through structural `typing.Protocol` interfaces keeps interior logic branch-free, loud on genuine faults, and immune to circular import tangles.

## Background and Motivation

Two boundary failures repeatedly turn simple codebases brittle. First, defensive validation without type narrowing checks an input dictionary (`if "timeout" in cfg`) and then passes the same untyped dictionary forward. Downstream functions cannot tell whether upstream callers already validated the payload, so they either add redundant type checks and triple fallback chains on every line, or silently coerce malformed strings like `"false"` into truthy `True`.

Second, nominal inheritance hierarchies (`class BaseAdapter(ABC)`) often force low-level domain modules and high-level plugin implementations to import a shared central registry, creating circular imports and rigid coupling when testing or swapping adapters. Structural protocols (`typing.Protocol` [2]) invert that dependency cleanly: the consumer declares only the exact two or three method signatures it requires, and any concrete implementation satisfies the contract structurally without inheriting from a shared base class.

## Applicability

Apply boundary parsing and structural protocol contracts at every external trust seam (CLI flags, JSON/YAML files, HTTP/RPC payloads, environment variables, database rows, and plugin interfaces):

```text
Untrusted dict / CLI / wire bytes --> parse_*() at ingress (fail fast with field context)
                                  --> Frozen domain dataclass --> Interior functions via typing.Protocol
```

Keep interior domain functions strictly free of stringly-typed dictionary probing and broad exception suppression. Once data crosses the boundary parser into a frozen dataclass with canonical units (for example `timeout_s: float` in seconds rather than ambiguous `"30s"` or raw millisecond integers), interior arithmetic operates directly on guaranteed invariants.

## Principles and Analysis

### Parse, Don't Validate: Strengthening Postconditions in the Type Signature

Compare validation against parsing on an input domain $\mathcal{X}_{\text{raw}}$ whose valid subset is $\mathcal{X}_{\text{valid}} \subsetneq \mathcal{X}_{\text{raw}}$ [1]:

$$
\text{validate}: \mathcal{X}_{\text{raw}} \to \text{None} \text{ (or raises)}, \qquad \text{parse}: \mathcal{X}_{\text{raw}} \to \mathcal{T}_{\text{valid}} \text{ (or raises } \mathcal{E}_{\text{boundary}}\text{)}
$$

A `validate(raw)` function returns `None`, discarding the witness that the input belonged to $\mathcal{X}_{\text{valid}}$ and forcing every downstream callee $f(\text{raw}: \mathcal{X}_{\text{raw}})$ either to trust an invisible temporal ordering or to re-validate defensively. By contrast, `parse(raw)` constructs an immutable value in $\mathcal{T}_{\text{valid}}$ whose constructor invariants make invalid combinations unrepresentable, such as a non-empty slug, a positive duration in seconds, or a discriminated union over mutually exclusive schedule modes.

### Error-Kernel Narrowing Versus Silent Triple-Fallback Masking

Chaining silent fallbacks inside interior logic (`val = d.get("lr") or d.get("learning_rate") or 1e-3`) creates two severe operational bugs:

1. Valid zero falsiness: when a caller explicitly passes zero learning rate during a frozen-layer probe, Python's truthiness operator `0.0 or 1e-3` silently overwrites zero with 0.001.
2. Typo masking: passing a misspelled key like `learnig_rate` silently runs a 6-hour job at default 0.001 instead of failing in 1 millisecond at startup.

Reject unknown keys (`extra="forbid"` in Pydantic v2 [4] or explicit key-difference checks in pure Python) and separate expected domain outcomes from unexpected programming bugs. Represent expected domain errors through narrow `BoundaryParseError` exceptions at ingress while letting unexpected runtime bugs propagate loudly without broad exception suppression [3].

### Cross-Boundary Frame Atomicity

When data crosses a transport or process seam in chunks or batches (such as newline-delimited JSON RPC frames over a pipe or multi-shard checkpoint metadata), partial frames must never leak half-parsed mutations into interior state. Buffer raw bytes until the complete frame delimiter or length prefix arrives, parse the entire batch into a tuple of frozen records, and commit the batch atomically only if 100% of records parse cleanly.

## Method and Implementation

The companion directory packages the strict ingress parser, NDJSON frame-atomic batch dispatcher, and structural protocol seam in [boundary_parser.py](./parse-at-boundary-and-protocol-contracts/boundary_parser.py) alongside its three-failure falsification probe in [verify_probe.py](./parse-at-boundary-and-protocol-contracts/verify_probe.py). The boundary contract below parses untrusted mappings into an immutable `JobSpec` once at ingress and dispatches strictly through a structural `Protocol` [1, 2]:

```python
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol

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
    """Structural contract declared by the scheduler without shared ABC inheritance."""

    def execute_job(self, spec: JobSpec) -> float: ...


def parse_job_spec(raw: Mapping[str, Any]) -> JobSpec:
    """Parse an untrusted mapping into `JobSpec`, rejecting unknown keys and `bool <: int`."""
    unknown = sorted(set(raw.keys()) - _ALLOWED_JOB_KEYS)
    missing = sorted(_ALLOWED_JOB_KEYS - set(raw.keys()))
    if unknown or missing:
        raise BoundaryParseError(f"Invalid keys: unknown={unknown}, missing={missing}.")
    raw_id, raw_lr = raw["job_id"], raw["learning_rate"]
    raw_timeout, raw_dry = raw["timeout_ms"], raw["dry_run"]
    if not isinstance(raw_id, str) or not raw_id.strip():
        raise BoundaryParseError("Field 'job_id' must be a non-empty string.")
    if isinstance(raw_lr, bool) or not isinstance(raw_lr, (int, float)) or float(raw_lr) < 0.0:
        raise BoundaryParseError(f"Invalid 'learning_rate': {raw_lr!r}.")
    if not math.isfinite(float(raw_lr)):
        raise BoundaryParseError("Field 'learning_rate' must be finite.")
    if isinstance(raw_timeout, bool) or not isinstance(raw_timeout, (int, float)):
        raise BoundaryParseError(f"Invalid 'timeout_ms': {raw_timeout!r}.")
    if float(raw_timeout) <= 0.0 or not isinstance(raw_dry, bool):
        raise BoundaryParseError("Require timeout_ms > 0 and exact bool dry_run.")
    return JobSpec(raw_id.strip(), float(raw_lr), float(raw_timeout) / 1000.0, raw_dry)
```

Run the standalone falsification probe to confirm that boundary parsing preserves legitimate zero floats, blocks `"false"` and `True` numeric coercions, and aborts truncated NDJSON streams before executing a single job:

```bash
python3 knowledge/general/architecture-and-code/parse-at-boundary-and-protocol-contracts/verify_probe.py
```

## Experimental Setup

Alexis King's type-driven boundary design [1], Python PEP 544 structural subtyping [2], and Pydantic v2's strict schema validator [4] establish the standard for typed Python and systems boundaries. Empirical failure analyses of production distributed systems by Yuan et al. [3] found that a majority of catastrophic production outages stemmed from trivial or empty exception handlers swallowing configuration and boundary errors into half-initialized states.

### Baseline Credibility and Conditional Premises

Strict `extra="forbid"` rejection is ideal for internal configs, CLI arguments, and RPC schemas owned by the same repository, where unknown keys virtually always indicate user typos or version skew. Conversely, when consuming third-party webhook payloads from an external SaaS provider that adds new optional JSON fields without bumping API versions, setting `extra="forbid"` on the raw external response causes unnecessary breakage; at third-party ingress, extract and strictly parse the required subset of fields while ignoring unrecognized vendor extension keys.

## Results and Boundaries

Concentrating parsing at ingress while using structural `Protocol` seams simplifies both interior code and test harnesses:

| Failure / Maintenance Mode | Interior `dict.get` + `ABC` Base Classes | Ingress `parse_*` + `typing.Protocol` | Concrete Engineering Gain |
| --- | --- | --- | --- |
| `learning_rate=0.0` passed to `or` chain | Silently overwritten with default 0.001 | Preserved bit-for-bit as 0.0 | Eliminates falsy-zero bug class |
| `isinstance(True, int)` trap in Python | `True` treated as 1 (1 ms timeout) | `isinstance(x, bool)` rejected explicitly | Prevents Python `bool <: int` coercion |
| Config key typo (`learnig_rate`) | Runs silently with wrong parameter | Fails in under 1 ms naming exact key | Zero wasted compute on bad configs |
| Swapping runner implementation | Requires importing shared `ABC` module | Structural duck-typed `Protocol` match | Zero circular imports across packages |

### Crossover Against Per-Element Allocation Overhead on Hot Inner Loops

Constructing a Python `@dataclass` per row is negligible up to roughly 50,000 control records per second (under 0.5 microseconds per `slots=True` instance), yet becomes a bottleneck if called inside a 50-million-row numerical array loop. At bulk tensor or tabular boundaries, parse the batch schema, dtype, shape, and finiteness once at the array boundary and pass contiguous typed NumPy or Arrow buffers inside.

## Pitfalls and Troubleshooting

### Forgetting That `bool` Subclasses `int` in Python

In Python's type hierarchy, `bool` subclasses `int`; calling `isinstance(True, (int, float))` evaluates to true while converting `True` to float silently yields 1.0. Always check `not isinstance(val, bool)` before numeric type checks in custom Python boundary parsers, or use strict scalar validators.

### Using `val or default` Instead of `default if val is None else val`

Any legitimate falsy input such as zero, an empty string, an empty list, or `False` triggers the right-hand branch of Python's `or` operator. Test optional presence strictly via `is None`.

### Catching Broad `Exception` Inside Interior Calculations

Wrapping interior business logic in `try: ... except Exception: return None` converts deterministic type, division, and attribute bugs into silent `None` values that crash ten stack frames later far from the cause. Catch narrow, expected I/O or parse exceptions strictly at the boundary where actionable recovery or error reporting occurs.

### Reopening `runtime_checkable` Protocols Sparingly

Adding `@runtime_checkable` to a `typing.Protocol` [2] permits runtime instance checks, but Python verifies only method attribute presence at runtime without checking parameter signatures or return types. Rely on static type checkers (`ty` or `pyright`) to enforce structural protocol signatures rather than runtime type checks.

## Related Work

Bertrand Meyer's Design by Contract formalized precondition enforcement at module boundaries, Gary Bernhardt's Functional Core, Imperative Shell [5] separated pure interior value transformations from boundary I/O, and Alexis King [1] connected boundary parsing directly to type-system witnesses.

Within `knowledge/general/`, pair ingress parsing directly with [single-owner-deep-modules](../architecture-and-code/single-owner-deep-modules.md) so deep owners receive clean value objects, persist parsed mutations transactionally using [structured-concurrency-and-transactional-persistence](../architecture-and-code/structured-concurrency-and-transactional-persistence.md), and keep configuration examples synchronized with live schemas via [honest-quantitative-figures-and-executable-docs](../technical-writing/honest-quantitative-figures-and-executable-docs.md).

## References

- [1] Alexis King, "Parse, don't validate" (2019), type-driven boundary design essay. [lexi-lambda.github.io/blog/2019/11/05/parse-don-t-validate](https://lexi-lambda.github.io/blog/2019/11/05/parse-don-t-validate/)
- [2] Ivan Levkivskyi, Jukka Lehtosalo, and Łukasz Langa, "PEP 544: Protocols: Structural subtyping (static duck typing)," Python Enhancement Proposals (2017). [PEP 544](https://peps.python.org/pep-0544/)
- [3] Ding Yuan, Yu Luo, Xin Zhuang, Guilherme Renna Rodrigues, Xu Zhao, Yongle Zhang, Pranay U. Jain, and Michael Stumm, "Simple Testing Can Prevent Most Critical Failures: An Analysis of Production Failures in Distributed Data-Intensive Systems," Proceedings of USENIX OSDI, pp. 249-265 (2014). [USENIX OSDI 14 Paper](https://www.usenix.org/conference/osdi14/technical-sessions/presentation/yuan)
- [4] Pydantic V2 Strict Mode and Unknown-Field Rejection Documentation (`ConfigDict(strict=True, extra="forbid")`). [Pydantic V2 Strict Mode](https://docs.pydantic.dev/latest/concepts/strict_mode/)
- [5] Gary Bernhardt, "Boundaries," Strange Loop Conference (2012), functional core and imperative shell architecture. [Destroy All Software: Boundaries](https://www.destroyallsoftware.com/talks/boundaries)
