<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Structured Concurrency and Crash-Atomic Persistence Prevent Orphan Tasks and Torn State

Spawning detached background tasks without a lexical scope owner or overwriting state files in place leaves lingering subprocesses, double-billed retries, and half-written JSON files whenever a timeout, cancellation, or power loss interrupts execution. Binding concurrent child tasks to a single lexical `TaskGroup` scope with monotonic deadlines while committing disk mutations through immediate write-ahead SQLite transactions, `os.replace` atomic renames, and idempotency keys guarantees clean teardown and intact state across crashes.

## Background and Motivation

Systems that appear stable on happy-path tests fail dramatically under cancellation and partial crashes for three mechanical reasons:

1. Unscoped fire-and-forget concurrency: calling `asyncio.create_task` or spawning a child process without process-group teardown lets child tasks outlive the parent request after a timeout, continuing to mutate shared files or hold GPU memory while the caller assumes the job stopped.
2. Torn in-place file writes: opening `config.json` in write mode truncates the existing file to zero bytes immediately; if the process receives `SIGTERM` or runs out of disk mid-write, both the old and new state are lost.
3. Non-idempotent retry loops: when a client times out waiting for an acknowledgment after the server already applied a side effect, blindly retrying without an idempotency token executes the mutation twice.

Solving all three requires pairing structured concurrency in memory with atomic, idempotent durability on disk.

## Applicability

Use structured concurrency and crash-atomic persistence across every multi-task runner, job scheduler, artifact writer, local database store, and RPC client/server boundary:

```text
Parent TaskGroup (monotonic deadline) --> Scoped workers + process-group cleanup in finally
Disk / DB commit                      --> temp-file fsync + os.replace() & SQLite WAL BEGIN IMMEDIATE + idempotency_key
```

Apply `fsync` plus `os.replace` to every persistent JSON, Markdown, or checkpoint metadata file, and use SQLite write-ahead logging (WAL) with immediate write locks whenever two threads or local processes coordinate shared state. Only purely ephemeral scratch caches that are rebuilt from scratch on startup may skip `fsync`.

## Principles and Analysis

### Lexical Task Lifetimes and Monotonic Deadline Propagation

Nathaniel J. Smith [1] observed that naked `create_task` breaks function abstraction in the exact way `goto` broke control flow: a function returns while invisible background tasks are still executing inside its logical frame. Structured concurrency (adopted into Python 3.11+ `asyncio.TaskGroup` via PEP 654 [2]) enforces one strict tree invariant:

$$
\forall \text{ child } c \text{ spawned inside parent scope } P,\qquad [t_{\text{start}}(c),\, t_{\text{exit}}(c)] \subseteq [t_{\text{enter}}(P),\, t_{\text{exit}}(P)]
$$

If any child task raises an unhandled exception or the parent scope exceeds its monotonic deadline $t_{\text{deadline}} = \text{time.monotonic}() + \Delta_{\text{budget}}$, the scope cancels all sibling tasks, awaits their `finally` cleanup handlers, and re-raises an `ExceptionGroup` only after zero live tasks remain. Always compute timeouts from `time.monotonic()` rather than wall-clock `time.time()`, which can jump backward or forward during NTP adjustments and premature-expire or hang active waits.

Crucially, remember that cancelling a local RPC future when waiting on a remote worker or external subprocess does not automatically stop the remote work unless an explicit cancellation signal (`os.killpg` on a dedicated POSIX process group, or a server-side lease revocation) is delivered and confirmed.

### POSIX Crash-Atomic File Replacement (`temp -> flush -> fsync -> os.replace`)

Writing $B$ bytes in place (`open(target, "w")`) exposes a vulnerability window $[t_{\text{truncate}}, t_{\text{close}}]$ during which readers and crash recoveries observe 0 to $B - 1$ truncated bytes [3]. Instead, create a sibling temporary file `.target.<uuid>.tmp` in the exact same parent directory (guaranteeing both paths reside on the same mounted filesystem so `rename(2)` is an atomic metadata operation rather than a cross-device copy):

1. Write full payload bytes to the temporary file descriptor `fd`, flush buffers, and call `os.fsync(fd)` so data blocks reach non-volatile storage before directory entry update.
2. Call `os.replace(tmp_path, target_path)`, which maps to POSIX atomic `rename(2)` and works atomically across existing destinations on Windows and POSIX alike in Python 3.3+, ensuring any concurrent reader opening the destination path sees either 100% of the old file or 100% of the new file, never a half-written tear.
3. On `BaseException`, unlink the temporary path inside the exception handler so failed writes leave zero orphan `.tmp` clutter.

### SQLite `WAL` + `BEGIN IMMEDIATE` and Idempotent Intent Ledgers

Default Python `sqlite3` connections issue deferred transactions that acquire only a shared read lock on initial queries and later attempt to upgrade to a write lock on mutation. When two writers interleave reads and writes, SQLite aborts one immediately with `SQLITE_BUSY` despite any configured busy timeout [4]. Configuring SQLite in Write-Ahead Logging (`WAL`) mode with normal synchronous durability, enforced foreign keys, a 5-second busy timeout, and explicit `BEGIN IMMEDIATE` write transactions acquires the single writer lock upfront so concurrent writers queue cleanly while readers proceed without blocking [4].

To make retries safe across network drops, attach a deterministic `idempotency_key` [5] to every logical mutation and record its payload hash and cached result inside the same `BEGIN IMMEDIATE` transaction as the domain table update:

| Retry Arrival Case | Ledger Lookup Result | Exact Transactional Response |
| --- | --- | --- |
| First execution | Key absent | Apply domain update + insert `(key, hash, result)` atomically |
| Duplicate retry of identical request | Key present, `hash == incoming_hash` | Skip domain mutation; return stored `result_json` idempotently |
| Key reuse with altered parameters | Key present, `hash != incoming_hash` | Reject loudly (`IdempotencyConflictError`) |

## Method and Implementation

The companion directory packages the crash-atomic file writer, SQLite `WAL` idempotent ledger store, and `TaskGroup` scoped runner in [atomic_persistence.py](./structured-concurrency-and-transactional-persistence/atomic_persistence.py) alongside its mid-write fault, retry-deduplication, and sibling-cancellation probe in [verify_probe.py](./structured-concurrency-and-transactional-persistence/verify_probe.py). The core atomic replacement and lexical `TaskGroup` primitives below eliminate torn files and orphan tasks [1, 2, 3]:

```python
from __future__ import annotations

import asyncio
import os
import tempfile
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path


def atomic_write_text(target_path: Path, content: str) -> None:
    """Atomically replace `target_path` via same-directory temp file, fsync, and os.replace."""
    parent = target_path.parent
    parent.mkdir(parents=True, exist_ok=True)
    fd, raw_tmp = tempfile.mkstemp(prefix=f".{target_path.name}.", suffix=".tmp", dir=str(parent))
    tmp_path = Path(raw_tmp)
    try:
        os.write(fd, content.encode("utf-8"))
        os.fsync(fd)
        os.close(fd)
        fd = -1
        os.replace(tmp_path, target_path)
    except BaseException:
        if fd != -1:
            os.close(fd)
        tmp_path.unlink(missing_ok=True)
        raise


async def run_scoped_workers(
    jobs: Sequence[Callable[[], Awaitable[str]]],
    *,
    timeout_s: float,
) -> list[str]:
    """Run all `jobs` inside one lexical TaskGroup bounded by a monotonic timeout."""
    results: list[str] = [""] * len(jobs)

    async def _run_indexed(idx: int, fn: Callable[[], Awaitable[str]]) -> None:
        results[idx] = await fn()

    async with asyncio.timeout(timeout_s), asyncio.TaskGroup() as group:
        for idx, job_fn in enumerate(jobs):
            group.create_task(_run_indexed(idx, job_fn))
    return results
```

Run the standalone falsification probe to confirm intact JSON survival across mid-write exceptions (versus torn `open(..., "w")` files), exact-once SQLite `WAL` retry replay, and zero surviving child tasks after sibling failure:

```bash
python3 knowledge/general/architecture-and-code/structured-concurrency-and-transactional-persistence/verify_probe.py
```

## Experimental Setup

Structured concurrency semantics follow Nathaniel J. Smith's Trio design [1] and Python 3.11 PEP 654 `asyncio.TaskGroup` [2]. Crash-consistency mechanics follow Pillai et al. [3] and SQLite's official Write-Ahead Logging and transaction lock-upgrade specification [4]. Our probe tests mid-write fault injection on a real POSIX directory, duplicate and conflicting idempotency replays on a real on-disk SQLite `WAL` database, and sibling task cancellation teardown under `ExceptionGroup`.

### Baseline Credibility and Conditional Premises

Two OS-level nuances govern crash atomicity beyond normal process crashes. First, `os.fsync(tmp_fd)` followed by `os.replace(tmp, dst)` guarantees intact survival across process crashes, forced termination signals, and unhandled exceptions on all POSIX filesystems; surviving a sudden hardware power cut before the kernel flushes the parent directory entry strictly requires an additional `os.fsync` on the parent directory descriptor (`O_RDONLY` on UNIX). Second, SQLite `WAL` mode relies on shared-memory `-shm` mmap coordination on the local kernel and must never be placed on network filesystems such as NFS, SMB, or Lustre, where broken distributed lock coherence corrupts databases; use single-host local NVMe/tmpfs for SQLite or switch to a networked RDBMS (`PostgreSQL`) across hosts.

## Results and Boundaries

Combining scoped `TaskGroup` lifetimes with `os.replace` and immediate SQLite write-ahead transactions closes three major classes of operational incidents:

| Fault Scenario | Unscoped `create_task` + `open("w")` + Deferred SQL | `TaskGroup` + `fsync/os.replace` + `WAL IMMEDIATE` | Verified Post-Fault State |
| --- | --- | --- | --- |
| Sibling worker raises after 2 ms | Slow sibling keeps running in background | Cancelled and `finally` awaited before scope exit | `live_children == 0` guaranteed |
| Process terminated halfway through JSON save | 0-byte or truncated invalid JSON file | Previous complete file preserved intact; `.tmp` unlinked | 100% parseable JSON at all instants |
| Network timeout triggers client RPC retry | Double debit (100 to 65 to 30) | Replays stored 65 balance from `applied_intents` | Exact-once logical state transition |
| Two local processes write SQLite concurrently | Immediate `OperationalError: database is locked` on upgrade | Writers queue cleanly up to `busy_timeout`; readers never block | Zero spurious lock-upgrade aborts |

### Crossover When High-Frequency Streaming Writes Outgrow Per-Event File Replacement

Calling `mkstemp + fsync + os.replace` rewrites the entire file and forces a storage flush (0.3 to 2.0 ms on NVMe), which handles checkpoints and session state effortlessly at 1 to 100 Hz yet bottlenecks 10,000 Hz telemetry event streams. For high-rate append streams, write length-prefixed/CRC-checked or newline-delimited `.jsonl` records sequentially (ignoring any incomplete trailing line without a trailing newline on crash recovery) or batch events into SQLite `WAL` transactions committed at fixed intervals.

## Pitfalls and Troubleshooting

### Creating the Temp File in `/tmp` Instead of `target_path.parent`

Calling `tempfile.mkstemp()` without specifying a directory defaults to the system temporary folder, which often sits on an in-memory mount separate from the target disk partition and causes `os.replace` to fail with a cross-device link error. Always create the temporary file inside `target_path.parent`.

### Swallowing `asyncio.CancelledError` Inside Broad `except Exception`

In Python 3.8 and later, `asyncio.CancelledError` inherits from `BaseException` rather than standard exceptions so generic handlers do not swallow cancellation; writing a bare `except:` without re-raising traps the task during `TaskGroup` teardown and deadlocks scope exit. Always clean up resources in `finally:` and let `CancelledError` propagate immediately.

### Orphan Child Subprocesses Surviving Python `Process.kill()`

When launching a shell or multi-process pipeline via `subprocess.Popen`, calling `proc.terminate()` signals only the immediate child PID while its grandchildren continue running on GPUs or ports. Spawn subprocess trees in their own session (`start_new_session=True` on POSIX) and signal the entire process group via `os.killpg(proc.pid, signal.SIGTERM)` during teardown.

### Reopening Outbox Reconciliation Across Dual External Stores

When a mutation must update both SQLite and an external HTTP/cloud service that cannot share one ACID transaction, do not attempt two-phase distributed locking in application glue. Record an intent row `status='pending_dispatch'` in SQLite first. Call the external service passing the row's `idempotency_key`; once it returns, update the row to `status='dispatched'` so a startup reconciler safely replays any leftover pending intents.

## Related Work

Nathaniel J. Smith [1] coined and popularized structured concurrency in Trio, inspiring Kotlin coroutines, Swift structured concurrency, Java Project Loom `StructuredTaskScope`, and Python 3.11 `TaskGroup` [2]. Pillai et al. [3] audited POSIX `fsync` and `rename` crash consistency across mainstream applications, and Pat Helland [5] formalized idempotent messaging over unreliable networks.

Within `knowledge/general/`, encapsulate these transactional and lifecycle guarantees inside [single-owner-deep-modules](../architecture-and-code/single-owner-deep-modules.md), parse incoming RPC/file frames cleanly before transaction entry with [parse-at-boundary-and-protocol-contracts](../architecture-and-code/parse-at-boundary-and-protocol-contracts.md), and verify crash/recovery paths directly on real temporary files and SQLite databases via [real-data-probes-and-active-path-verification](../architecture-and-code/real-data-probes-and-active-path-verification.md).

## References

- [1] Nathaniel J. Smith, "Notes on structured concurrency, or: Go statement considered harmful" (2018), lexical task lifetime invariant. [vorpus.org/blog (Structured Concurrency)](https://vorpus.org/blog/notes-on-structured-concurrency-or-go-statement-considered-harmful/)
- [2] Irit Katriel, Yury Selivanov, and Guido van Rossum, "PEP 654: Exception Groups and except*," Python Enhancement Proposals (2021), foundation for `asyncio.TaskGroup`. [PEP 654](https://peps.python.org/pep-0654/); [Python asyncio.TaskGroup Documentation](https://docs.python.org/3/library/asyncio-task.html#task-groups)
- [3] Thanumalayan Sankaranarayana Pillai, Vijay Chidambaram, Ramnatthan Alagappan, Samer Al-Kiswany, Andrea C. Arpaci-Dusseau, and Remzi H. Arpaci-Dusseau, "All File Systems Are Not Created Equal: On the Complexity of Crafting Crash-Consistent Applications," Proceedings of USENIX OSDI, pp. 433-448 (2014). [USENIX OSDI 14 Paper](https://www.usenix.org/conference/osdi14/technical-sessions/presentation/pillai)
- [4] SQLite Official Documentation, "Write-Ahead Logging" and "Transaction BEGIN IMMEDIATE Behavior." [sqlite.org/wal.html](https://www.sqlite.org/wal.html); [sqlite.org/lang_transaction.html](https://www.sqlite.org/lang_transaction.html)
- [5] Pat Helland, "Idempotence Is Not a Medical Condition," ACM Queue, Vol. 10, No. 4, pp. 30-46 (2012). [DOI: 10.1145/2187836.2187842](https://doi.org/10.1145/2187836.2187842)
