<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Code and Pull Request Review Guide

English | [简体中文](code-review_zh.md)

This guide sets the review bar for both self-review before committing and incoming pull request review across human contributors and coding agents.

Every developer and reviewer (`Checker`, `Watchdog`, outer `Supervisor`, and human or agent PR reviewers) answers directly to the real end user and whole-system simplicity, never to ticket closure or checklist rituals. Review runs top-down from subsystem scope to local verification so nobody spends an hour polishing variable names inside code that should not exist:

- Reason aloud from primary evidence: explain causal root causes in your own plain words before editing, at key pivots, and during reviews rather than parroting rule wording or appending after-the-fact summaries. Inspect firsthand transcripts alongside complete modules, callers, and raw outputs.
- Stress-test generic layers cross-domain: check any generic runtime, workflow, or principle edit against an unrelated domain (such as a CPU compiler, database, or web task) and different chat wording so single-task jargon, magic thresholds, or incident regexes never leak in.
- Measure net user and architectural gain: ask whether real user experience and output quality improved, whether bilingual docs stayed polished alongside code, and whether overlapping concepts shrank while mature architectural strengths stayed intact.
- Clean up inherited subsystem debt retroactively: one-sided special cases, missing symmetric surfaces, parallel wrappers, or isolated unit tests left by earlier commits belong to whoever touches that subsystem or reviews a closeout. Delete them in a net subtraction instead of excusing them as outside `git diff`.

## Pass 0: check premise, subsystem net subtraction, and framework idioms first

Before reading line-by-line diffs, answer three questions from primary code and session logs.

### 1. Problem existence, historical causality, and layer

Inspect primary code, `git log -S/-L`, recent Issues/PRs, and run records upfront rather than judging from a static snapshot or taking an issue summary at face value. Separate deliberate physical safeguards and already-landed fixes from genuine historical debt.

Verify that the change physically blocks the main failure mode without creating maintenance liability or defensive branches for hypothetical edge cases. If the root cause sits upstream in a prompt, external protocol, or environment setup, or no longer reproduces on `main`, stop with zero added code.

### 2. Expected working logic, simplest state ownership, and official framework idioms

Before editing or approving code, state transitions, or `.j2` prompts, write down the expected end-to-end working logic in plain words: what each step and role should do on the happy path, what must hold across pause/resume, compaction/rotation, retries, and concurrent peers, and where responsibilities divide across stages. Verify that the implementation and rendered prompts fulfill that expected logic cleanly without hidden step resets, seat mismatches, busy-polling loops, or contradictory rules fighting each other.

Before adding new code or wrappers, verify whether simplifying the single upstream state owner removes the inconsistency outright, and sweep every downstream reader and writer together so no half-migrated state or conflicting layer remains.

Check the current major version's official tutorial and architecture guide for every touched stack (see [docs/code-style.md](code-style.md)). Reject at Pass 0 any candidate that adds parallel state dicts, hand-rolls imperative glue that the framework solves declaratively, or monkey-patches private framework methods.

For major structural changes, study external specs and flagship open-source references, weigh bidirectional trade-offs, and trace two steps ahead across unattended runs and unrelated domains.

### 3. Subsystem-wide net subtraction and blank-slate structure

Inspect the surrounding subsystem as a whole rather than only the local diff. Reject directly at Pass 0 any change that pastes another patch onto an already bloated module or overlapping wrapper stack, or polishes surface lint tokens while leaving an outdated doc skeleton, broken cross-page path, or split-ownership monolith intact.

Require net subtraction that cleans up inherited redundancy in the same cut while checking `git log -S/-L` to protect hard-won safeguards. When reviewing a PR whose scope or ownership is off, explain the simpler blank-slate direction calmly upfront instead of leaving minor style nitpicks or proposing rigid mechanical regex bans.

## Four focused review passes

Once Pass 0 holds, inspect the change in four separate passes, setting aside earlier notes between passes so each angle gets fresh attention.

### Pass 1: full-module causal logic and related paths

- Read complete modified files along with their callers and readers on disk rather than diff hunks alone, tracing startup, concurrency locks and cancellation safety, SQLite transaction boundaries, timeouts, rollback recovery, and cleanup end to end.
- When changing `.j2` prompts, tool schemas, or step transitions, read the rendered template alongside `base_agent.py` turn-start inbox delivery and step guards, asking what a model with zero outside context will do first.
- Sweep related symmetric surfaces and every consumer of a changed rule in the same cut: whenever a lifecycle transition, status meaning, or data contract changes (such as retiring a node, pausing/stopping a run, or deprecating a field), search every producer, writer, reader, UI/report renderer, and cleanup hook that touches that state or field and align or delete them together so partial edits never leave conflicting residue fighting each other (for example, telling one role to ignore retired self-reported outputs while other layers still persist, display, or pin workspaces for them). Also sweep symmetric surfaces: lifecycle commands, live panes vs offline replay, all 4 CLI backends, 3 workflow layers plus sidecars, all roles, Linux/macOS/Windows, packaging manifests, `1440px`/`375px` visual originals, and paired EN/ZH docs. Close asymmetric gaps left by prior patches and report only reachable bugs with concrete triggers.

### Pass 2: Git history, single ownership, and dead-code deletion

- Check `git log -S/-L` and related GitHub Issues or PRs on touched files so hard-won architectural strengths and previously fixed physical edge cases stay intact.
- Confirm single-owner boundaries with explicit `__all__` public contracts and PEP 8 `_name` private internals, without shallow single-caller micro-helpers, parallel mutable dicts, one-line forwarding shims, silent fallbacks, or cross-module writes into another module's storage files.
- Search the repository for every touched or retired symbol and delete dead helpers, write-only fields, unused exports, shims, zero-caller new modules, and outdated prompt or doc lines in the same change.
- Audit the whole subsystem when continuing a `--reference` worktree, touching a hotfixed module, or editing an oversized multi-responsibility file. Clean up legacy one-sided special cases, split mixed responsibilities, and delete dead branches instead of appending patches.
- Keep `tests/` free of isolated unit-test bloat: never add function/class unit tests, fake fixtures, `read_text()` regex assertions, or internal mocks, never fault a PR for lacking unit tests, and prune legacy unit-test blocks alongside newly added ones so `tests/` stays a simple real end-to-end lifecycle loop with hard overall timeouts.
- Reconcile the delivered diff 100% item-by-item against the original goal and frozen slices, rejecting any half-finished tail pushed off to "future work".

### Pass 3: readability, visual inspection, and documentation

- Check top-down module ordering, clear unabbreviated names, PEP 8 `_name` private boundaries, function docstrings, and ASCII flow diagrams against [docs/code-style.md](code-style.md).
- Confirm terminal panes, modals, charts, and web pages read cleanly at a glance without duplicate banners or defensive micro-print. Inspect live rendered images at both `1440px` desktop and `375px` mobile viewports firsthand whenever UI or visuals change.
- Polish code and reader-facing documentation in the same turn: read updated docs outside `git diff` as a newcomer ([docs/doc-style.md](doc-style.md) for English, [docs/doc-style_zh.md](doc-style_zh.md) for Chinese) across `README`, guides, CLI reference, component READMEs, and task examples so every page reads in 10 seconds and matches source code.
- Treat lagging docs, component READMEs listing internal source files, or conflicting defaults across pages as blocking defects even when lint checks pass.

### Pass 4: local verification and single blind review

- Run `uv run --no-sync python scripts/verify_local.py` (see [docs/ci-cd.md](ci-cd.md)), read the raw output, and confirm no temporary build folders remain. Never treat green lint or exit codes alone as proof without verifying the full design and end-to-end journey directly.
- For pull requests going to an independent reviewer or PR maintainer, Pass 0 through Pass 4 self-review plus `verify_local.py` is enough; do not spawn a duplicate blind-review subagent. Run one fresh read-only blind reviewer (with only the verbatim request, workspace path, base Git ref, and principle paths) only before delivering a major cross-module refactor directly without PR review.

## Realistic blind behavioral checks for prompt and workflow edits

When editing `.j2` templates, role principles, step routing, or oversight signals, verify the rendered prompts against realistic zero-context blind role-play (including multi-turn sunk-cost noise and post-compaction re-anchoring) using the per-role guides and 76 cross-domain check scenarios in [docs/role-expectations/](role-expectations/README.md).

## Pull request workflow

### Before opening or updating your PR

- Re-read primary standards from disk against your full `git diff origin/main` after context compactions or long debugging stretches, then run Pass 0 through Pass 4 as if reading an unfamiliar submission.
- Keep one coherent responsibility per pull request, deleting any older code path that your change replaces.
- Complete all four required sections in `.github/PULL_REQUEST_TEMPLATE.md` (`TLDR`, `Purpose`, `Design`, and `Validation`), stating the upstream root cause, single state owner, core flow and trade-offs, and deleted legacy paths under `Design`, and listing only verification commands you actually ran under `Validation`.

### Reviewing and merging incoming PRs

- Inspect in an isolated worktree: fetch `origin/main` and the PR head into a dedicated `git worktree` outside the main checkout so local branches stay untouched, and remove the worktree when finished. Wait on CI or new commits with zero-token OS-level event scripts instead of polling timers.
- Keep feedback calm and direct: state the root cause and cleanest fix clearly, and check in kindly on quiet pull requests without pressure.
- Merge cleanly: merge only when Pass 0 through Pass 4 pass with zero open defects and CI is green on the head commit (running combined verification when concurrent PRs touch interacting modules). Keep squash commit titles and bodies accurate and free of AI attribution trailers.
