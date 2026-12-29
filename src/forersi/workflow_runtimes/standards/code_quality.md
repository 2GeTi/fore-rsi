<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Code Quality, Historical Invariants, and Real End-to-End Verification

Wheel-packaged engineering standard for tasks, reference implementations, `knowledge/` code blocks, and workflows (inside the ForeRSI repository checkout, also read `docs/code-style.md`).

## 1. Official Tutorials, Verified Premises, and Historical Invariants

- Study the current major version's official tutorial and native idioms before writing, refactoring, or reviewing code (Python 3.13, Textual 8, Pydantic v2, Jinja2, SQLite, PyTorch/Triton, Matplotlib, Tokio, Serde, or the task stack). Prefer native declaratives over private dialects or monkey-patching private framework methods, and probe external models, CLIs, or APIs with minimal live requests instead of trusting stale comments.
- Start from zero-based necessity and overcome self-protective hesitation: ask whether a wrapper, check script, or module needs to exist at all, and delete zero-value abstractions all the way to zero lines instead of timidly keeping thin shims just in case. Verify the premise upfront (`git log -S/-L`, recent Issues/PRs, complete modules, raw logs) and trace every caller, schema, CLI flag, UI reader, and recovery path via `rg`. Write zero new code when the issue is absent or upstream. Compare Route A (upstream state simplification), Route B (primary context and causal judgment), and Route C (deterministic code strictly for physical contracts). Apply minimal admission to Agent Skills (study official tutorials first, prefer minimal edits to mature upstream skills, and author new skills only when genuinely needed).
- Reconcile every evolution or code reduction against the prior strongest version across stability, knowledge compounding, and real deliverable output so nothing regresses.
- Preserve hard-won physical invariants inside cleaner designs: transaction boundaries, releasing DB connections before long streams or external calls, CLI protocol and compaction-billing details, process-tree and socket cleanup, CoW link isolation, Windows handle/encoding safety, `< 1 ms` fault rollback, and symmetric session modes (`run`, attach/standby/resume, `--reference`).

## 2. Deep Modules, Top-Down Layout, Typing, and Concurrency

- Design cohesive deep modules (Parnas information hiding and Ousterhout narrow interfaces): hide real complexity behind obvious public APIs, keep protocol adapters (CLI, HTTP/MCP, harness wrappers) thin and free of domain state, and enforce strict one-way layering with zero lateral cross-imports across peer feature modules.
- Scale structure proportionally to the real problem: never wrap a direct command or small fix in multi-hundred-line scaffolding before a working baseline runs end to end. Never slice sequential steps by line-count caps into shallow single-caller helpers or one-line forwarding shells; when a file becomes a multi-responsibility monolith, split it along orthogonal boundaries in a net subtraction.
- Order every source file top-down across four zones so readers meet the main flow on Screen 1:
  1. License header (where applicable) and concise module docstring naming the single owned state or boundary.
  2. Imports (`collections.abc` protocols), constants, and typed immutable data structures.
  3. Primary state-owning classes and public entry functions (`__init__` and main orchestration first), separating read-only queries from state mutations.
  4. Internal stage helpers, SQL/serialization routines, rollback cleanup, and pure computation helpers.
- Enforce clear naming, typing, and error boundaries:
  - Use unabbreviated domain names, explicit `__all__` public contracts, and PEP 8 `_name` for module-private internals and state attributes, with zero cross-module `_private` imports or orphan `.pyc` files. Replace positional boolean traps and flag bags with keyword-only arguments or orthogonal enums.
  - Parse external inputs once at boundaries into `dataclass(frozen=True, slots=True)`, Pydantic models, or discriminated unions. Decouple consumers via structural `typing.Protocol` and covariant `Sequence[T]` instead of deep single-consumer ABC trees, parallel mutable dicts, reverse host callbacks, untyped return dicts, or type-ignore comments.
  - Keep an explicit Error Kernel for must-not-fail state and raise actionable errors with entity context (`401`, `402`, `403`, `409`, `429`; `ToolError` on self-correctable MCP inputs) instead of broad `except` blocks or silent empty defaults.
- Guarantee structured concurrency and short transactions:
  - Acquire and release subprocess trees, locks, temporary worktrees, and connections in the same lexical scope (shielding cleanup from cancellation). Bind every wait or retry loop to a monotonic deadline and a cancellation flag. Never run blocking I/O or heavy CPU directly inside `async def` coroutines, never hold a sync lock across `await`, and read multiplexed streams into persistent buffers verifying live socket identity before unlinking stale endpoints.
  - Configure SQLite connections outside transactions with `WAL`, `synchronous=NORMAL`, busy timeouts, and foreign keys. Use `BEGIN IMMEDIATE` on mutating transactions, close read cursors promptly, release connections before long streams or external calls, let borrowed-session helpers `flush` without committing across caller boundaries, advance cache versions strictly after commit (TTL shorter than signed URLs), bind idempotent retry keys at one layer with jittered backoff, and pass `strict=True` to `zip()`.
- Document non-obvious contracts: write a four-point docstring (purpose, caller, output/side effects, failure/rollback invariants) on every public entry and stage helper owning a handshake, transaction, or lock; add compact ASCII flows (`-->`, `+--`, `+->`) on multi-stage orchestration and rollback loops; use `# Stage:` comments only where ordering or recovery is hidden.

## 3. One-Cut Subtraction and Real Verification Without Unit-Test Bloat

- Migrate callers, configs, tests, and paired docs together in one cut, daring to delete superseded code, compatibility shims, fallback stacks, unused `__all__` exports, and empty `__pycache__`-only directories completely to zero lines rather than leaving safe-looking dead layers behind.
- Conciseness is not compression: cut redundant layers and dead branches, never readability or invariant docstrings.
- Never add isolated unit tests, fake fixtures, source-text regex checks, or internal mocks to `tests/`. Run `< 2-3 s` ephemeral real-data probes under `./tmp/` and delete them before commit. Inside Section 4 of `knowledge/` articles, pair complete typed core code with self-contained `< 15 s` falsification probes covering boundary counterexamples.
- Verify repository work via two pillars: one practical real end-to-end closed loop (hard deadlines, zero paid APIs in regression) plus full-module causal logic checks reading modified modules and upstream/downstream call chains end to end.
