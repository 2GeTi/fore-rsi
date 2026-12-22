<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Code Quality, Historical Invariants, and Real End-to-End Verification

Wheel-packaged engineering standard for tasks and workflows running inside or outside the ForeRSI repository checkout (inside the ForeRSI repository, also read `docs/code-style.md`).

## 1. Study Official Framework Tutorials and Cherish Proven History Before Cutting

- Before writing, refactoring, or reviewing code, study the current major version's official tutorial, architecture guide, and flagship ecosystem idioms for the language standard library and frameworks touched (such as Python 3.13, Textual 8, Pydantic v2, Jinja2, SQLite, Matplotlib, Tokio, Serde, or the task domain's stack). Prefer native declarative mechanisms over vague memory, hand-rolled imperative dialects, or monkey-patching private framework methods, and run minimal-cost firsthand capability probes on external models, CLIs, or APIs rather than trusting stale comments.
- Distinguish hard-won architectural strengths and genuine physical protections from historical patch clutter before deleting or rewriting code: inspect `git log -S/-L` and trace every caller, persisted schema, CLI flag, UI reader, and recovery path via `rg` so proven designs and edge-case protections are cherished and never accidentally discarded.
- Preserve real physical invariants intact inside the cleaner architecture: transaction boundaries, releasing database connections before long streams or external calls, native CLI protocol and compaction-billing details, process-tree and socket cleanup, CoW link isolation, Windows handle/encoding safety, and `<1ms` fault rollback.
- Never break public contracts, persisted SQLite/JSON schemas, or symmetric session lifecycle modes (`run`, attach/standby/resume, and `--reference`) during a refactor.

## 2. Deep Modules, Single Natural State Ownership, and PEP 8 Private Boundaries

- Expose a minimal, obvious public interface on domain modules that absorbs substantive complexity internally, while keeping protocol boundary adapters (CLI entry points, HTTP/MCP handlers, external harness adapters) thin and free of domain state. Never slice sequential steps by arbitrary line-count caps into shallow single-caller micro-helpers.
- Evaluate the surrounding subsystem as a whole from a blank sheet before touching legacy modules or optimization baselines: verify whether friction comes from an isolated bug or from a multi-responsibility monolith, overlapping wrapper stack, or low-ceiling design. When the underlying skeleton is at fault, reorganize around clean information-hiding boundaries and native framework primitives in a net subtraction instead of pasting another patch onto a crowded thousand-line file or cleaning surface lint tokens while leaving core coupling untouched.
- Assign each piece of mutable state to one natural owner, ordered top-down from primary state and public `__all__` orchestration to internal helpers, separating read queries from state mutations:
    - Follow Python PEP 8 single-leading-underscore `_name` for genuinely module-private helpers, constants, and internal class state attributes so public SDK interfaces in `__all__` stay unmistakably distinct from internal implementation details, while avoiding shallow single-caller wrappers regardless of naming.
    - Avoid scattering one state machine across parallel mutable dicts, reverse host callbacks, or positional boolean traps.
    - Parse external inputs once at the entry boundary into typed data structures or structural protocols, keep an explicit minimal Error Kernel for must-not-fail state, and fail loudly with actionable context on broken internal invariants.
- Guarantee cancellation safety and bounded waits: hold locks and resources in the same lexical scope that acquired them, never hold a synchronous lock across `await`, buffer multiplexed stream reads persistently across `select`, and enforce monotonic deadlines on every wait loop.

## 3. One-Cut Subtraction, Code-and-Docs Co-Polishing, and Verification Without Unit-Test Bloat

- Polish code and reader-facing documentation together in one cut: migrate all callers, configs, tests, and paired documentation pages simultaneously, walking updated docs from a newcomer's perspective so every page reads clearly in 10 seconds with runnable commands and zero concept lag. Delete superseded code, compatibility shims, triple-fallback stacks, unused `__all__` exports, and empty `__pycache__`-only directories immediately. Never hardcode test-case keywords, arbitrary magic numbers, or brittle regex bans, and never code-golf multiple unrelated statements onto one line to fake compactness.
- Do not add isolated unit tests, hand-crafted fake inputs, or internal mocks to `tests/`: during development, run `<2s` ephemeral diagnostic probes directly against real on-disk corpora, real databases, or real processes and delete those probes before committing.
- Verify deliverables via two pillars: one simple, practical real end-to-end main-path closed loop (with hard overall timeouts and zero paid API calls in automated regression) plus a thorough causal logic check reading every modified module and its upstream/downstream call chain end to end on disk.
