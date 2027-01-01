<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Real-Data Ephemeral Probes and Active-Path E2E Loops Outperform Mock-Heavy Unit-Test Suites

Isolated unit tests built on `unittest.mock.MagicMock`, synthetic 2-row toy fixtures, or `Path.read_text()` source-code regexes routinely pass 100% green while the real production binary fails on schema drift, SQLite lock contention, or CLI wiring errors. Verifying edits through ephemeral sub-3-second real-data probes during development, one bounded clean-room end-to-end main-path loop in CI, and full-module call-chain inspection catches cross-boundary defects without accumulating thousands of lines of brittle mock maintenance debt.

## Background and Motivation

Many codebases accumulate `tests/` directories two to three times larger than `src/`, stuffed with mocked internal helper calls and grep-style tests asserting that a source file contains a literal string. Those suites suffer from two simultaneous failures:

1. False confidence under contract drift: when a storage method renames a return key from `"ok"` to `"healthy"` or changes a parameter to keyword-only, the mocked consumer test keeps feeding its own hardcoded stub dictionary and passes green, leaving the broken caller undetected until production.
2. Refactoring paralysis: every clean internal simplification that deletes two redundant private helpers breaks dozens of mock-wiring assertions (`assert_called_once_with`), punishing net-subtractive refactoring even when externally observable behavior improved.

Testing real components on small, representative real-data slices eliminates mock divergence while running faster than bloated mock discovery suites.

## Applicability

Use the three-tier real-path verification pyramid across all library, CLI, compiler, data-pipeline, and service repositories:

```text
1. During edit (<3s, deleted before commit): Ephemeral real-data capability probe on actual files/DB/tensors
2. In repo CI (zero mocks, zero paid APIs): Clean-room main-path E2E closed loop with hard timeouts
3. Before sign-off: Full-module & `rg` upstream/downstream call-chain causal inspection
```

Reserve deterministic local loopback stubs strictly for irreversible or metered external network boundaries (such as paid cloud LLM billing endpoints or third-party email gateways in CI), and validate those stubs against real wire schemas rather than mocking internal Python methods.

## Principles and Analysis

### Why Internal Mocks Guarantee Contract-Drift Blindness

Model a two-module pipeline $C \circ P$ where producer $P: \mathcal{X} \to \mathcal{S}_v$ emits schema version $\mathcal{S}_v$ and consumer $C: \mathcal{S}_v \to \mathcal{Y}$ ingests it. When $P$ and $C$ are tested solely in isolation using hand-written mock value $m \in \mathcal{S}_1$:

$$
\text{Test}_P: P(x) \in \mathcal{S}_2 \quad (\text{PASS}), \qquad \text{Test}_C: C(m \in \mathcal{S}_1) \in \mathcal{Y} \quad (\text{PASS}), \qquad (C \circ P)(x) \implies \text{Runtime Failure}
$$

Whenever producer $P$ evolves from $\mathcal{S}_1 \to \mathcal{S}_2$ while mock $m$ stays frozen at $\mathcal{S}_1$ (or when `MagicMock()` auto-fabricates arbitrary attributes without checking `autospec=True`), isolated unit tests confirm only that each mock agrees with itself, testing zero edges of the real composition $C \circ P$.

| Verification Strategy | Catches Producer-Consumer Schema Drift? | Survives Clean Internal Refactoring? | Catches Packaging / Entry-Point Missing Files? |
| --- | --- | --- | --- |
| `MagicMock` internal unit tests | No (mock hardcodes stale schema) | Breaks whenever `_helper` signatures change | No (imports editable workspace directly) |
| `read_text()` source-regex tests | No (checks string presence, not execution) | Freezes exact formatting and identifier names | No |
| Sub-3s real-data probe + clean-room wheel E2E | Yes (executes real $C \circ P$ on real SQLite/tensors) | Yes (asserts external invariants & outputs only) | Yes (installs built wheel in isolated temp dir) |

### Anatomy of a High-Signal Sub-3-Second Capability Probe

An effective development probe differs fundamentally from a syntax-only import smoke check:

1. Real storage and real shapes: mount an actual temporary SQLite `WAL` database, Git worktree, or production-shaped tensor/circuit, exercising the exact serialization, transaction, and dtype code paths active in production.
2. Positive invariant + negative boundary assertion: assert both that valid input satisfies the mathematical conservation or equivalence law ($U_{\text{orig}}^\dagger U_{\text{opt}} \propto I$, exact row count, bit-exact replay) and that a malformed or boundary input triggers the intended rejection cleanly.
3. Ephemeral hygiene: run the probe in under 3 seconds inside a `tempfile.TemporaryDirectory()` (or clean up temporary scratch scripts before committing) so `tests/` never bloats into an append-only graveyard of one-off bug reproducers.

### Clean-Room Wheel E2E Verification and Full-Chain Audit

Editable workspace runs (`PYTHONPATH=src`) frequently hide missing `pyproject.toml` package-data globs (such as Jinja2 templates, stylesheets, SQL migrations, or compiled binaries) that exist in the Git checkout yet were omitted from the wheel archive. Building a wheel, installing it into an isolated temporary virtual environment outside the repo root, and driving the real CLI entry point through one end-to-end closed loop catches packaging omissions, CLI parser wiring, persistence, and reporting in a single high-value test. Pair that runtime loop with reading every modified module and `rg` caller/consumer end to end to verify rare error branches causally.

## Method and Implementation

The companion directory packages the real SQLite `WAL` producer-consumer active-path harness in [active_path_probe.py](./real-data-probes-and-active-path-verification/active_path_probe.py) alongside its `MagicMock` false-green falsification script in [verify_probe.py](./real-data-probes-and-active-path-verification/verify_probe.py). Driving the real producer and consumer across a temporary on-disk SQLite connection catches unit and column-name migrations immediately without mocking internal methods [1, 3]:

```python
from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class LatencySummary:
    """Aggregated tail latency snapshot computed across real persisted events."""

    service: str
    sample_count: int
    p95_ms: float
    breached_slo: bool


class TelemetryStore:
    """Single-owner SQLite WAL store persisting microsecond `duration_us` rows."""

    __slots__ = ("_conn",)

    def __init__(self, db_path: Path) -> None:
        self._conn = sqlite3.connect(str(db_path), isolation_level=None)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute(
            "CREATE TABLE events (service TEXT NOT NULL, duration_us INTEGER NOT NULL)"
        )

    def record_batch(self, service: str, *, durations_ms: Sequence[float]) -> None:
        rows = [(service, round(ms * 1000.0)) for ms in durations_ms]
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            self._conn.executemany("INSERT INTO events VALUES (?, ?)", rows)
            self._conn.execute("COMMIT")
        except BaseException:
            self._conn.execute("ROLLBACK")
            raise

    def fetch_recent_events(self, *, service: str, limit: int = 100) -> list[dict[str, int]]:
        rows = self._conn.execute(
            "SELECT duration_us FROM events WHERE service = ? ORDER BY rowid DESC LIMIT ?",
            (service, limit),
        ).fetchall()
        return [{"duration_us": int(r[0])} for r in rows]
```

Run the standalone falsification probe to confirm that a `MagicMock` unit test passes green on a broken stale consumer while the sub-50-millisecond real SQLite probe catches `KeyError` immediately:

```bash
python3 knowledge/general/architecture-and-code/real-data-probes-and-active-path-verification/verify_probe.py
```

## Experimental Setup

Empirical analyses of test-suite effectiveness across large open-source Python and Java systems by Spadini et al. [2] and Google's testing guidelines [1, 4] document how heavy internal mocking correlates with high test-maintenance churn and cross-component integration escapes, whereas hermetic real-storage fidelity tests (`SQLite`, temporary filesystems, loopback sockets) maintain stability across internal refactorings.

### Baseline Credibility and Conditional Premises

Eliminating mock-heavy isolated unit tests does not mean skipping automated verification or running slow 30-minute cloud integration suites on every commit. The premise holds because modern in-memory or `tmpfs` real resources (such as an on-disk SQLite WAL database, a local `git init` repository, a loopback socket, or a $32 \times 64$ real tensor or circuit) initialize and run end-to-end in 1 to 50 ms with zero network flakiness and zero paid API calls [1, 4]. Whenever a real component itself takes minutes (for example training 10,000 steps of a 70B model), verify the exact active code path on a tiny real model config (2 layers, hidden dimension 32, 3 steps) with real weights and real gradients rather than mocking out PyTorch tensors.

## Results and Boundaries

Replacing internal mocks and source-regex tests with real-data capability probes plus one clean-room E2E loop improves defect detection and halves maintenance drag:

| Defect Class | Mocked Unit Suite + Source Regex | Sub-3s Real Probe + Clean-Room Wheel E2E | Root Cause of Difference |
| --- | --- | --- | --- |
| Caller passes positional arg to keyword-only method | Missed (`MagicMock` accepts `*args, **kwargs`) | Caught immediately (`TypeError`) | Real Python call binding executes |
| SQLite unit mismatch (`duration_us` vs `ms`) | Missed (mock returns `[10.0, 12.0]`) | Caught immediately (1000x P95 error) | Exercises real SQL round-trip |
| `.j2` template omitted from `pyproject.toml` wheel | Missed (editable repo has file on disk) | Caught in clean-room wheel install | Tests installed distribution artifact |
| Deleting 3 obsolete `_private` helper functions | Breaks 15 `patch("pkg._helper")` tests | 0 test breakage | Asserts external contract only |

### Crossover Where Deterministic Fault Injection Requires a Thin Seam

Pure happy-path real probes cannot naturally trigger rare hardware or kernel faults (such as `ENOSPC` disk-full halfway through a write, HTTP 429 retry headers, or clock rollover). Rather than patching private functions by string path, inject narrow boundary parameters such as a `now_s` monotonic clock callback or a local loopback HTTP test server through the public `Protocol` boundary ([parse-at-boundary-and-protocol-contracts](../architecture-and-code/parse-at-boundary-and-protocol-contracts.md)).

## Pitfalls and Troubleshooting

### Writing `Path("src/foo.py").read_text()` Regex Tests

Asserting `"BEGIN IMMEDIATE" in Path("store.py").read_text()` passes even if that string sits inside a dead comment or unreachable branch, and fails the moment `store.py` extracts a shared transaction context manager. Delete source-text regex tests and verify the actual concurrent write behavior against a real database.

### Leaving Live External Network or Paid API Calls in Automated Suites

A test that hits a live external URL or metered LLM API fails randomly on airplane Wi-Fi or DNS blips and leaks API spend on every CI push. Enforce hard socket and environment isolation in CI (`OPENAI_API_KEY=""`, loopback-only localhost servers, and explicit `timeout_s <= 30`) so every automated E2E loop is 100% deterministic and offline.

### Letting Ephemeral Reproduction Scripts Accumulate in `tests/`

Adding a new 150-line `test_issue_412_edge_case.py` file for every ticket balloons CI duration from 10 seconds to 20 minutes over a year. Run sub-3-second probes in temporary directories during debugging, fold any genuinely new domain invariant as a 5-line assertion into the single cohesive E2E flow if needed, and delete one-off scratch scripts before committing.

### Reopening Property-Based Fuzzing (`Hypothesis`) on Algebraic Parsers and Compilers

When testing pure parsers, serializers, or compiler passes with subtle corner cases (Unicode grapheme boundaries, floating-point NaN/subnormal edge cases, or random quantum circuits), pair deterministic boundary probes with bounded-seed property-based random generation (25 to 100 random round-trip inputs checking `parse(format(x)) == x` or $U_{\text{orig}}^\dagger U_{\text{opt}} \propto I$ in under 0.5 seconds).

## Related Work

Kent Beck distinguished sociable state-based tests from solitary interaction mocks, Martin Fowler [3] warned against coupling tests to internal call choreography, and Winters, Manshreck, and Wright [1] documented why real fakes and hermetic fidelity environments scale better across multi-year codebases than mock-heavy tests [2, 4].

Within `knowledge/general/`, use sub-3-second real-data probes to falsify external priors in [conditional-priors-and-falsification-probes](../research-and-learning/conditional-priors-and-falsification-probes.md), design clean structural seams for deterministic clock/loopback testing via [parse-at-boundary-and-protocol-contracts](../architecture-and-code/parse-at-boundary-and-protocol-contracts.md), keep stateful owners self-contained with [single-owner-deep-modules](../architecture-and-code/single-owner-deep-modules.md), and test crash-recovery invariants from [structured-concurrency-and-transactional-persistence](../architecture-and-code/structured-concurrency-and-transactional-persistence.md).

## References

- [1] Titus Winters, Tom Manshreck, and Hyrum Wright, "Software Engineering at Google," O'Reilly Media (2020), Chapter 12 Unit Testing and Chapter 13 Test Doubles. [abseil.io/resources/swe-book](https://abseil.io/resources/swe-book/html/toc.html)
- [2] Davide Spadini, Maurício Aniche, Magiel Bruntink, and Alberto Bacchelli, "To Mock or Not To Mock? An Empirical Study on Mocking Practices," Proceedings of IEEE/ACM MSR, pp. 402-412 (2018). [DOI: 10.1145/3196398.3196409](https://doi.org/10.1145/3196398.3196409)
- [3] Martin Fowler, "Mocks Aren't Stubs" (2007), classical state verification versus mockist interaction testing. [martinfowler.com/articles/mocksArentStubs.html](https://martinfowler.com/articles/mocksArentStubs.html)
- [4] Andrew Trenk, "Testing on the Toilet: Know Your Test Doubles," Google Testing Blog (2013). [testing.googleblog.com (Know Your Test Doubles)](https://testing.googleblog.com/2013/07/testing-on-toilet-know-your-test-doubles.html)
