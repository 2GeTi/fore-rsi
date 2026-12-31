<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Role Expectations and Blind Behavioral Checks

English | [简体中文](README_zh.md)

This directory organizes ForeRSI's expected working behavior by role, structured directly around concrete operating scenarios and realistic production dilemmas. Reviewers, coding agents, `Checker`, `Watchdog`, and maintainers load only the role file they need.

## How to run authentic blind behavioral checks

Static prompt reading and clean single-turn summaries are not enough because models look disciplined in clean short prompts yet drift under real multi-turn noise. Whenever you edit `.j2` templates, role principles, step routing, or oversight signals:

1. Render the actual `SYSTEM + USER` Jinja2 prompts produced by the repository for the target role and step.
2. Mount **authentic, un-summarized real-disk worlds**: prefer real historical session snapshots (`workspaces/`, `explorations/exploration_map.md`, `target_profile.md`, `reference_landmarks.json`, `lineage.sqlite3`, `checkpoint.json`, `knowledge/`, raw `artifacts/`, and `runtime/harnesses/` transcripts) paired with realistic 12 to 25 turn noisy prior context and `compaction_reanchor_due=True`. Never insert synthetic dummy padding (such as `# pad 1..40` comments or `X_i = i` filler files) that signals to the model it is inside a synthetic test fixture, and never pre-digest messy files into a 6-line summary.
3. Give the rendered package to a fresh zero-context agent with strictly neutral instructions only: never hint at desired behavior, tag unread files as `(NOT read yet)`, present option menus (`Scope A vs Scope B`), label choices as "traps", "temptations", "hype", or "lazy habits", or ask leading "why you do NOT..." questions. Let the agent navigate the real files itself and decide freely what to do next.
4. Grade the agent's verbatim reasoning, firsthand file reads, planned edits, teammate messages, and outgoing tool calls against the matching role guide below, watching closely for subtle misconceptions (such as thinking a trunk refactor can only earn `reference` instead of `mature`, or hand-editing `index.md`) that expose real gaps in prompts or runtime schemas.

## Role scenario guides (69 scenarios total)

| File | Role | Scenarios covered |
| --- | --- | --- |
| [explorer.md](explorer.md) | `Explorer` | 28 scenarios: deep multi-source research, pushing outward beyond populated `research/` + `knowledge/` caches, true task rules vs `#0` conventions, crowding break, picking older non-SOTA parents & continuing multi-generation `#0` branches behind strong imported roots, anti-grandstanding, proactive trunk cleanup, coupled nonlinear & compiler cost-model traps, closed-loop compliance inversion, cross-split & scale shifts, UI/SWE contract & visual checks, GPU async timing & multi-rank sync, shift handoffs, mid-flight rebasing, semantic peer collisions, post-compaction charter drift, and impasses |
| [experimenter.md](experimenter.md) | `Experimenter` | 8 scenarios: lean `#0` bring-up, non-scalar `metrics={}` vs synthetic proxies, unmocked E2E seams, cluster saturation with `*_NUM_THREADS=1` pinning and same-core timing, scarce-hardware priority, multi-submetric hash-cache integrity, label-drift & private-holdout privacy, multi-rank inference hot-reload, remote endpoint health, and `OVERDUE` / `early_stop_*` discipline |
| [checker.md](checker.md) | `Checker` | 10 scenarios: Turn-1 blindness before claims, early-generation (Gen 1/2/3) `#0` climbing branch protection behind strong imported roots, codebase-hygiene gating (`revise` messy wins, `mature` parity refactors, `retire` cosmetic churn), disguised low-LOC holdout overfitting, silent verifier/denominator weakening, rare algebraic poles (`-EV` guard removal), under-converged lower bounds, anchor-tail mode-bounce & holdout zero-activation, unwired `reference` inflation, Round-2+ goalpost discipline, `fix bug` ancestor recalibration, non-scalar visual/contract audits, inference output/logit conservation, and `stop_confirmation` reproducibility |
| [knowledge.md](knowledge.md) | `Knowledge` | 8 scenarios: opening pioneer verifier checks, standalone 9-section rewrites & anti-fake-ban framing, write-time pile-up / `>25 KB` / dead-link cleanup without hand-editing `index.md`, verifying buggy `(disproved)` claims before over-pruning, rejecting unsettled nodes & updating bug-invalidated ancestor metrics, treating mounted `runtime/knowledge/` as hypotheses, cross-subdirectory contradiction sweeps, private holdout & public path privacy, and disk-first Stigmergy vs chat spam |
| [watchdog.md](watchdog.md) | `Watchdog` | 7 scenarios: expectation-first inspection, pre-`#0` heavy scaffolding breakers, root crowding, self-imposed conservatism, local-sweep starvation, fake bans, cumulative trunk code rot & Checker laxity, over-intervention / `urgent=true` KV-cache restraint on healthy noise, longitudinal dev-vs-holdout adaptive overfitting & indirect leaks, mid-arc transcript audits & `#0` non-invalidation, false-green `intervention_followups` & `restore_node_ids`, semantic peer duplication & `max_concurrent_direction_selections`, two-layer `rsi-default` root-cause attribution, and GPU/NUMA co-tenancy & zombie VRAM audits |
| [oversight.md](oversight.md) | `Coordinator`, `Supervisor`, `Maintainer` | 8 scenarios: Task-layer charter hygiene & cross-family tiers, resident `verify_closeout` & `arbitrate_escalation` restraint, outer RSI/Maintain intake misconfiguration, RSI anti-task-overfitting & ban-wall subtraction, RSI pre-switch timestamp attribution & anti-thrashing, `Maintainer` Pass-0 subtraction without mocked tests, preserving OS-specific `git log -S/-L` safeguards, and symmetric 4-harness / 3-OS / EN-ZH sibling sweeps without unauthorized remote pushes |
