<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Single-Owner Deep Modules Eliminate Parallel-State Drift and Pass-Through Glue

Software complexity compounds whenever one logical entity is scattered across parallel mutable dictionaries, 1-line forwarding wrappers, and callers that reach into raw storage internals. Assigning each domain state invariant to a single deep module with a narrow, self-enforcing public contract (ordered top-down from exported types and orchestrators down to PEP 8 `_private` helpers [3]) eliminates desynchronization bugs while shrinking surface area for every caller.

## Background and Motivation

Two structural anti-patterns degrade fast-growing codebases even when every function passes local lint and type checks. First, parallel state ownership tracks one lifecycle across three separate dictionaries or modules (such as `active_jobs[id]`, `lease_deadlines[id]`, and per-worker counters), requiring every caller and every exception handler to mutate all three structures in lockstep. The first timeout or partial cancellation path that updates two dictionaries while forgetting the third leaves ghost leases or leaked slots that stall the system hours later.

Second, shallow pass-through decomposition splits one cohesive 200-line workflow across six tiny files and a dozen 3-line wrapper methods that merely forward parameters unchanged down a call chain. As John Ousterhout showed in A Philosophy of Software Design [2], a shallow wrapper whose interface is as complex as its body adds cognitive load without hiding a single design decision, forcing every schema change to touch five files instead of one.

## Applicability

Apply single-owner deep module partitioning whenever designing a new subsystem, refactoring a bloated monolith (>800-1,000 lines mixing unrelated concerns), or fixing recurring state-drift bugs across multiple callers:

```text
Scattered dicts + pass-through wrappers --> Identify true state invariant
                                        --> One owner class/store + narrow atomic methods + PEP 8 _private internals
```

Use top-down file ordering and single-owner boundaries across state machines, schedulers, persistence stores, caches, and UI state controllers. Keep pure stateless transformations (such as mathematical array kernels or Markdown parsers) separate from stateful I/O owners so neither drags the other's dependencies along.

## Principles and Analysis

### Interface-to-Functionality Depth Ratio and Information Hiding

David Parnas [1] demonstrated that decomposing a system by execution flowchart stages leaks shared data representations across every module, whereas decomposing around hidden design secrets isolates representation changes inside a single file. Quantify module depth conceptually by comparing hidden implementation decisions against exposed interface obligations:

$$
\text{Depth}(M) = \frac{\text{Invariants Enforced} + \text{Edge Cases Absorbed Internally}}{\text{Public Symbols} + \text{Caller Preconditions} + \text{Cross-Module Coupled Mutations}}
$$

A deep module maximizes the numerator while driving caller preconditions and coupled mutations toward zero:

| Structural Dimension | Shallow / Leaky Anti-Pattern | Single-Owner Deep Module |
| --- | --- | --- |
| State representation | 3 parallel dicts (`status_by_id`, `lease_by_id`, `owner_by_id`) mutated across callers | 1 canonical table or record map owned exclusively by one store |
| Call-chain shape | `a() -> _b() -> _c()` forwarding identical kwargs | Public entry point orchestrates distinct `_private` phase helpers |
| Public vs private boundary | Everything unprefixed or mechanical ban on `_name` | Minimal `__all__` exports; PEP 8 `_helper` / `self._state` for internals |
| File reading order | Bottom-up utility soup burying the main class at line 900 | Top-down: docstring + ASCII flow $\to$ types $\to$ public API $\to$ `_helpers` |
| Error recovery | Callers manually roll back partial dict edits in `except` blocks | Owner executes state transitions atomically (SQLite transaction or copy-swap) |

### Why Parallel Mutable Maps Guarantee State-Space Explosion

Suppose a job lifecycle has $S$ valid states, yet its fields are stored across $k$ independent mutable maps updated without a single transactional owner. The physical product state space grows to $\ge S^k$ combinations, of which $S^k - S$ are unrepresentable corrupt states (for instance a job marked completed in the status table while still holding a live GPU slot and an active expiry timer). Pushing all mutations through one owner backed by either a single canonical record structure or an ACID SQLite `BEGIN IMMEDIATE` transaction collapses the physical state space back to $S$, making illegal combinations unrepresentable by construction.

### Top-Down Layout and AST Detection of Pass-Through Glue

Within each cohesive module, order code top-down so a cold-start reader grasps the contract in 10 seconds without scrolling to the bottom:

1. Module docstring stating responsibility + 3-to-5 line ASCII data/state flow.
2. Imports, `__all__`, public constants, and frozen `@dataclass(frozen=True, slots=True)` data records.
3. Primary owner class or top-level orchestration functions (public reads separated cleanly from state mutations).
4. Module-private `_helper` functions ordered in call sequence, avoiding single-caller 2-line micro-wrappers unless isolating a non-trivial invariant.

Pass-through wrapper debt is measurable mechanically on Python ASTs: any function or method whose body consists solely of `return target(<same parameter names>)` without transforming types, acquiring a lock, or enforcing a boundary invariant has zero information-hiding value and should be deleted in favor of calling the real owner directly.

## Method and Implementation

The companion directory packages the single-owner transactional `TaskLeaseStore` and Python `ast` pass-through wrapper detector in [task_lease_store.py](./single-owner-deep-modules/task_lease_store.py) alongside its fault-injection and zombie-worker falsification probe in [verify_probe.py](./single-owner-deep-modules/verify_probe.py). Owning queue state, lease deadlines, and capacity checks inside one transactional SQLite table makes ghost slots and zombie completions unrepresentable [1, 2]:

```python
from __future__ import annotations

import sqlite3
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ClaimedLease:
    """Immutable lease snapshot returned to a worker upon atomic claim."""

    task_id: str
    worker_id: str
    lease_expires_at: float


class TaskLeaseStore:
    """Single-owner deep module managing task queueing and self-healing expiring leases."""

    __slots__ = ("_conn", "_lease_ttl_s")

    def __init__(self, *, lease_ttl_s: float = 30.0) -> None:
        self._lease_ttl_s = lease_ttl_s
        self._conn = sqlite3.connect(":memory:", isolation_level=None)
        self._conn.execute(
            "CREATE TABLE tasks (task_id TEXT PRIMARY KEY, state TEXT NOT NULL, "
            "worker_id TEXT, expires_at REAL)"
        )

    def complete(self, task_id: str, *, worker_id: str, now_s: float) -> bool:
        """Complete `task_id` only if `worker_id` still holds an unexpired lease."""
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            self._reclaim_expired_locked(now_s=now_s)
            cur = self._conn.execute(
                "UPDATE tasks SET state = 'completed', worker_id = NULL, expires_at = NULL "
                "WHERE task_id = ? AND state = 'leased' AND worker_id = ?",
                (task_id, worker_id),
            )
            self._conn.execute("COMMIT")
            return cur.rowcount == 1
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def _reclaim_expired_locked(self, *, now_s: float) -> None:
        self._conn.execute(
            "UPDATE tasks SET state = 'queued', worker_id = NULL, expires_at = NULL "
            "WHERE state = 'leased' AND expires_at <= ?",
            (now_s,),
        )
```

Run the standalone falsification probe to verify parallel-dictionary desynchronization under partial exceptions, expired-lease reclamation with zombie-worker write rejection, and AST pass-through wrapper detection:

```bash
python3 knowledge/general/architecture-and-code/single-owner-deep-modules/verify_probe.py
```

## Experimental Setup

Empirical foundation comes from Parnas's KWIC modularization comparison [1], Ousterhout's analysis of deep versus shallow interfaces across UNIX file descriptors, Sprite, and RAMCloud [2], and PEP 8's explicit `_single_leading_underscore` and `__all__` public-contract specification [3]. Longitudinal repository maintenance studies by Nagappan and Ball and D'Ambros et al. [4] consistently find that change-coupling across scattered files predicts post-release defects more strongly than per-file line count alone.

### Baseline Credibility and Conditional Premises

"Deep module" never excuses a 3,500-line God Object that mixes HTTP parsing, SQL persistence, subprocess management, and terminal rendering in one class. A deep module is deep along one cohesive secret: UNIX file descriptors hide inode tables, block caching, and device drivers behind four calls, yet delegate process scheduling and network sockets to separate single-owner subsystems. Split a module as soon as two subgroups of methods operate on disjoint state attributes and change for independent reasons.

## Results and Boundaries

Replacing parallel mutable maps and forwarding layers with single-owner deep modules cuts both defect modes and edit blast radius:

| Maintenance Scenario | Parallel Maps + Pass-Through Layers | Single-Owner Deep Module | Measurable Impact |
| --- | --- | --- | --- |
| Worker timeout + zombie completion race | Zombie overwrites new owner or leaks slot | Atomic `WHERE state='leased' AND worker_id=?` rejects stale write | Zero ghost slots under crash/timeout |
| Adding a new task field or state rule | Touch 4-6 wrapper files + 3 dict sync sites | Touch 1 table schema + 1 owner file | Blast radius drops from $O(k)$ files to 1 |
| Cold-start newcomer comprehension | Jump across 8 files of 15-line wrappers | Read 1 top-down file (types $\to$ public API $\to$ `_helpers`) | Full contract visible on Page 1 |

### Crossover When Two Stateful Domains Require Cross-Module Coordination

When a single user operation genuinely spans two distinct stateful owners (for example, committing a database record in `SessionStore` and spawning an OS process in `ProcessSupervisor`), neither owner should swallow the other into a monolith. Instead, connect them through an explicit narrow coordinator using an outbox/intent state (`'starting' -> spawn -> 'running'`, reconciled on startup) as detailed in [structured-concurrency-and-transactional-persistence](../architecture-and-code/structured-concurrency-and-transactional-persistence.md).

## Pitfalls and Troubleshooting

### Mechanical Line-Cap Splitting That Manufactures Shallow Files

Enforcing an arbitrary rule like "no file may exceed 250 lines" or "no function may exceed 25 lines" forces engineers to chop one coherent 400-line state machine into three mutually importing files full of exported private state. Judge module boundaries by state ownership and independent change axes (800 to 1,000 lines is completely healthy when owning one cohesive domain), never by fixed line quotas.

### Banning PEP 8 `_private` Names and Polluting Public Completions

Omitting leading underscores on module-internal helpers and internal attributes (writing `self.cache` instead of `self._cache`, or leaving private parser helpers unprefixed) blurs which functions external callers are allowed to depend on, causing downstream code to bind tightly to internal mechanics. Prefix genuinely module-private helpers and state attributes with `_` and declare explicit `__all__` on SDK packages.

### Keeping Compatibility Shims After Internal Refactoring

Leaving old forwarding aliases, dual dictionary keys, or silent fallback branches `"just in case"` preserves 100% of the old complexity plus the new code. Grep all callers across the repository with `rg`, migrate every caller and doc reference in the same commit, and delete the superseded path completely.

### Reopening Thin Adapter Boundaries at True External Runtime Seams

Not every small module is a shallow pass-through bug: when isolating 4 distinct external CLI harnesses or database drivers behind a shared 3-method `Protocol`, a 120-line adapter per external vendor encapsulates genuine third-party CLI flag and wire-protocol secrets, as shown in [parse-at-boundary-and-protocol-contracts](../architecture-and-code/parse-at-boundary-and-protocol-contracts.md). Keep adapters that hide external vendor quirks; delete wrappers that merely forward internal calls inside your own codebase.

## Related Work

David Parnas [1] established information hiding as the criterion for modular decomposition, Fred Brooks [6] emphasized conceptual integrity and representation primacy, and John Ousterhout [2] unified deep modules, defining errors out of existence, and pass-through elimination. Longitudinal defect studies by Nagappan and Ball [4] and D'Ambros et al. [5] confirmed that scattered cross-file change coupling predicts post-release defects.

Within `knowledge/general/`, validate external inputs entering deep modules at the edge via [parse-at-boundary-and-protocol-contracts](../architecture-and-code/parse-at-boundary-and-protocol-contracts.md), protect multi-step I/O lifecycles inside owners with [structured-concurrency-and-transactional-persistence](../architecture-and-code/structured-concurrency-and-transactional-persistence.md), verify refactored owners without brittle mock suites via [real-data-probes-and-active-path-verification](../architecture-and-code/real-data-probes-and-active-path-verification.md), and check commit history before deleting unfamiliar guards with [primary-source-triangulation-and-git-archaeology](../research-and-learning/primary-source-triangulation-and-git-archaeology.md).

## References

- [1] David L. Parnas, "On the Criteria To Be Used in Decomposing Systems into Modules," Communications of the ACM, Vol. 15, No. 12, pp. 1053-1058 (1972). [DOI: 10.1145/361598.361623](https://doi.org/10.1145/361598.361623)
- [2] John Ousterhout, "A Philosophy of Software Design," 2nd ed., Yaknyam Press (2021), Chapter 4 Modules Should Be Deep and Chapter 7 Different Layer, Different Abstraction. [web.stanford.edu/~ouster/cgi-bin/book.php](https://web.stanford.edu/~ouster/cgi-bin/book.php)
- [3] Guido van Rossum, Barry Warsaw, and Alyssa Coghlan, "PEP 8: Style Guide for Python Code," Naming Conventions (`_single_leading_underscore` and `__all__`). [PEP 8](https://peps.python.org/pep-0008/#descriptive-naming-styles)
- [4] Nachiappan Nagappan and Thomas Ball, "Use of Relative Code Churn Measures to Predict System Defect Density," Proceedings of ACM/IEEE ICSE, pp. 284-292 (2005). [DOI: 10.1145/1062455.1062514](https://doi.org/10.1145/1062455.1062514)
- [5] Marco D'Ambros, Michele Lanza, and Romain Robbes, "Evaluating Defect Prediction Approaches: A Benchmark and an Extensive Comparison," Empirical Software Engineering, Vol. 17, No. 4-5, pp. 531-577 (2012). [DOI: 10.1007/s10664-011-9173-9](https://doi.org/10.1007/s10664-011-9173-9)
- [6] Frederick P. Brooks Jr., "The Mythical Man-Month: Essays on Software Engineering," Addison-Wesley (1975), Chapter 9 Representation Is the Essence of Programming. [DOI: 10.1145/800027.808439](https://doi.org/10.1145/800027.808439)
