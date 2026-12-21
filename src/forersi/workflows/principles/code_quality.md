<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Code Quality, Historical Invariants, and Real End-to-End Verification

Wheel-packaged engineering standard for tasks and workflows running inside or outside the ForeRSI repository checkout (inside the ForeRSI repository, also read `docs/code-style.md`).

## 1. Respect History Before Cutting (`git log -S/-L` and Downstream Sweep)

- Distinguish genuine physical protections from historical patch clutter before deleting or rewriting code: inspect `git log -S/-L` and trace every caller, persisted schema, CLI flag, UI reader, and recovery path via `rg`.
- Preserve real physical invariants intact inside the cleaner architecture: transaction boundaries, releasing database connections before long streams or external calls, process-tree and socket cleanup, CoW link isolation, Windows handle/encoding safety, and `<1ms` fault rollback.
- Never break public contracts, persisted SQLite/JSON schemas, or symmetric session lifecycle modes (`run`, attach/standby/resume, and `--reference`) during a refactor.

## 2. Deep Modules, Single Natural State Ownership, and Clean Boundaries

- Expose a minimal, obvious public interface on domain modules that absorbs substantive complexity internally, while keeping protocol boundary adapters (CLI entry points, HTTP/MCP handlers, external harness adapters) thin and free of domain state. Never slice sequential steps by arbitrary line-count caps into shallow single-caller fragments.
- Evaluate existing structure from a blank sheet before touching legacy modules or optimization baselines: verify whether friction comes from an isolated bug or from a multi-responsibility monolith, shallow wrapper chain, or low-ceiling design. When the underlying skeleton is at fault, reorganize around clean information-hiding boundaries or adopt a fundamentally stronger design instead of applying minimal-resistance in-place edits such as renaming helpers or adding surface guards while leaving core coupling untouched.
- Assign each piece of mutable state to one natural owner, ordered top-down from primary state and orchestration to pure helpers, separating read queries from state mutations:
    - Avoid scattering one state machine across parallel mutable dicts, reverse host callbacks, positional boolean traps, or `_foo` single-caller wrappers.
    - Parse external inputs once at the entry boundary into typed data structures or structural protocols, keep an explicit minimal Error Kernel for must-not-fail state, and fail loudly with actionable context on broken internal invariants.
- Guarantee cancellation safety and bounded waits: hold locks and resources in the same lexical scope that acquired them, never hold a synchronous lock across `await`, buffer multiplexed stream reads persistently across `select`, and enforce monotonic deadlines on every wait loop.

## 3. One-Cut Subtraction and Verification Without Unit-Test Bloat

- Migrate all callers, configs, tests, and documentation in one cut: delete superseded code, compatibility shims, triple-fallback stacks, unused `__all__` exports, and empty `__pycache__`-only directories immediately. Never hardcode test-case keywords, arbitrary magic numbers, or brittle regex bans, and never code-golf multiple unrelated statements onto one line to fake compactness.
- Do not add isolated unit tests, hand-crafted fake inputs, or internal mocks to `tests/`: during development, run `<2s` ephemeral diagnostic probes directly against real on-disk corpora, real databases, or real processes and delete those probes before committing.
- Verify deliverables via two pillars: one simple, practical real end-to-end main-path closed loop (with hard overall timeouts and zero paid API calls in automated regression) plus a thorough causal logic check reading every modified module and its upstream/downstream call chain end to end on disk.
