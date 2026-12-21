<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Code and Pull Request Review Guide

English | [简体中文](code-review_zh.md)

This guide sets the review bar for both self-review before committing and incoming pull request review across human contributors and coding agents.

Every review runs top-down from problem scope to local tests so nobody spends an hour polishing variable names inside code that should not exist.

## Pass 0: check premise, ownership, and scope first

Before reading line-by-line diffs, answer three questions from primary code and session logs:

1. Problem existence and layer: Check real code and run records rather than taking a draft or PR summary for granted, and verify whether the change physically blocks the primary failure mode without creating maintenance liability. If the root cause sits upstream in a workflow prompt, external protocol, or environment setup, or no longer reproduces on `main`, stop there and keep zero added code.
2. Simplest state ownership: Compare three options before accepting new plumbing: simplifying upstream state ownership so extra wrappers vanish, giving agents primary context and tools to judge directly instead of adding hardcoded thresholds, or writing deterministic code strictly for locks, persistence, auth, and exact syntax. For major structural changes, study external primary specs/open-source references, evaluate bidirectional drawbacks and hedging per candidate route, and check two steps ahead across long unattended runs and unrelated task domains.
3. Blank-slate structure and scope before line review: Before polishing details, judge from a blank sheet whether the existing document skeleton, module boundary, or baseline approach is itself the bottleneck. Reject minimal-resistance in-place patching that cleans up surface lint tokens, renames private helpers, or tweaks local parameters while leaving an outdated doc structure, broken cross-page reader path, or split-ownership monolith intact. During self-review, delete over-built layers and rebuild around the minimal design before writing tests or docs, freezing per-module slices with `<3s` probes. When reviewing a pull request whose structure, scope, or ownership is off, explain the simpler blank-slate direction calmly upfront rather than leaving dozens of minor style nitpicks, and avoid proposing rigid mechanical rules or regex bans in place of causal reasoning.

## Four focused review passes

Once Pass 0 holds, inspect the change in four separate passes, setting aside earlier notes between passes so each angle gets fresh attention.

### Pass 1: full-module causal logic and related paths

- Read complete modified files along with their callers and readers on disk rather than diff hunks alone, tracing startup, concurrency locks and cancellation safety, SQLite transaction boundaries, timeouts, rollback recovery, and cleanup end to end.
- When changing `.j2` prompts, tool schemas, or step transitions, read the rendered template alongside `base_agent.py` turn-start inbox delivery and step guards, asking what a model with zero outside context will do first.
- Check related entry paths in the same sweep (lifecycle commands, live versus dormant views, all four CLI backends, Linux/macOS/Windows, packaging manifests, and paired EN/ZH docs). Report only reachable bugs with concrete triggers.

### Pass 2: Git history, single ownership, and dead-code deletion

- Check `git log -S/-L` and related GitHub Issues or PRs on touched files so previously fixed edge cases stay intact.
- Confirm single-owner boundaries without parallel mutable dicts across files, one-line forwarding shims, silent fallback branches, or cross-module writes into another module's storage files.
- Search the repository for every touched or retired symbol and delete dead helpers, write-only fields, unused exports, shims, zero-caller new modules, and outdated prompt or doc lines in the same change. When continuing a `--reference` worktree or modifying an already oversized multi-responsibility module, audit the whole module beyond the single-step delta, splitting bloated responsibilities and deleting inherited dead branches instead of appending patches to crowded files. Never add isolated unit tests, hand-crafted fake fixtures, `read_text()` source/prompt regex assertions, or internal mocks for helper functions or single classes; never fault a change for lacking unit tests, require deleting newly added unit-test bloat, and keep `tests/` strictly focused on the simple practical real end-to-end lifecycle closed loop (with an overall timeout on every wait loop and obsolete assertions pruned alongside deleted code).
- Reconcile the delivered diff 100% item-by-item against the original goal and frozen slices, rejecting any half-finished tail pushed off to "future work".

### Pass 3: readability, UI, and documentation

- Check top-down module ordering, clear unabbreviated names, function docstrings, and ASCII flow diagrams against [docs/code-style.md](code-style.md).
- Confirm terminal panes, modals, and status messages read cleanly at a glance without duplicate banners or defensive micro-print.
- Read updated docs outside `git diff` from a newcomer's perspective ([docs/doc-style.md](doc-style.md) for English, [docs/doc-style_zh.md](doc-style_zh.md) for Chinese), walking the complete cross-page journey from entry `README` through guides, CLI reference, component READMEs, and task examples while verifying every flag, default, and command against source code. Treat component READMEs that still list internal source files or conflicting defaults left across pages as blocking defects even when lint checks pass.

### Pass 4: local verification and single blind review

- Run `uv run --no-sync python scripts/verify_local.py` (see [docs/ci-cd.md](ci-cd.md)), read the raw output, and confirm no temporary build folders remain. Never treat clean lint or verify exit codes alone as sufficient completion without walking the full structural design and end-to-end reader or runtime journey directly.
- When submitting a pull request that an independent reviewer or standing PR maintainer will review, Pass 0 through Pass 4 self-review plus `verify_local.py` is enough, so do not spawn a duplicate blind-review subagent beforehand. Run one fresh read-only blind reviewer (passing only the verbatim user request, workspace path, base Git ref, and principle file paths) only when delivering a major cross-module refactor directly without independent PR review.

## Pull request workflow

### Before opening or updating your PR

- Re-read primary standards from disk against your full `git diff origin/main` after context compactions or long debugging stretches, then run Pass 0 through Pass 4 as if reading an unfamiliar submission.
- Keep one coherent responsibility per pull request, deleting any older code path that your change replaces.
- Record only verification commands and results that you actually ran.

### Reviewing and merging incoming PRs

- Inspect in a disposable worktree: fetch `origin/main` and the PR head into a temporary `/tmp` `git worktree` so local branches stay untouched, and remove the worktree when finished. Wait on CI runs or new commits with zero-token OS-level event scripts instead of polling timers.
- Keep feedback calm and direct: state the root cause and cleanest fix clearly, and check in kindly on quiet pull requests without pressure.
- Merge cleanly: merge only when Pass 0 through Pass 4 pass with zero open defects and CI is green on the head commit (running combined verification first when concurrent PRs touch interacting modules). Keep squash commit titles and bodies accurate and free of AI attribution trailers.
