<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Code Quality, Historical Invariants, and Deep-Module Subtraction

Wheel-packaged engineering standard for tasks running outside the ForeRSI repository checkout (inside the ForeRSI repository, read `docs/code-style.md`).

## 1. Respect History Before Cutting (`git log -S/-L` and Downstream Sweep)

- Distinguish physical protections from historical patch clutter before deleting or rewriting code: inspect `git log -S/-L` and trace every caller, serialized schema, CLI flag, UI reader, and recovery path via `rg`.
- Preserve genuine physical protections (transaction boundaries, connection-pool release before long streams, process-tree cleanup, CoW link isolation, Windows handle/encoding safety, `<1ms` fault rollback) intact inside the cleaner architecture.
- Never break public contracts, persisted SQLite/JSON schemas, or symmetric lifecycle modes (`run`, `attach`, `standby`, `resume`, `--reference`) during a refactor.

## 2. Deep Modules and Single Natural State Ownership

- Follow Parnas information hiding and Ousterhout's deep-module principle: expose a minimal, obvious public interface that absorbs substantive domain complexity internally, rather than splitting sequential steps across shallow pass-through files whose interfaces are thicker than their bodies.
- Assign each piece of mutable state to exactly one natural owner:
  - Bad: scattering one state machine across eight files, parallel mutable dicts (`pending_*`, `deferred_*`, `fast_fix_*`), reverse host callbacks, and dozens of `_foo` single-caller boolean wrappers.
  - Good: declaring explicit states and legal transitions in one centralized table (`StateGraph`) backed by one typed slot/lease dataclass per owner, ordered top-down from primary state and orchestration to pure helpers, separating read queries from state mutations.

## 3. Clean-Slate One-Cut Subtraction (Zero Shims, Zero Triple-Fallback Bloat)

- Never solve uncertainty by piling three parallel fallback stacks (for example, shipping three redundant audio/transport/parser pipelines "just in case") or wrapping broken state in defensive `try/except` glue; make the single primary mechanism rock-solid and surface genuine contract violations clearly.
- Never hardcode test-case keywords, arbitrary magic numbers (`30s`, `25 chars`, `135-215 lines`), or brittle regex bans to paper over structural representation flaws.
- Migrate all callers, configs, tests, and documentation in one cut: delete superseded code, compatibility shims, unused exports, and empty `__pycache__`-only directories immediately, and verify via real coarse-grained end-to-end execution rather than synthetic business mocks.
