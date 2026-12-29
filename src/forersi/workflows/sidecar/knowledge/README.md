<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `sidecar/knowledge`: Three-Mode Knowledge Sidecars

ForeRSI's three knowledge workflows share one `Knowledge` (`knowledge-1`) role and flat nine-section Markdown packages with no YAML frontmatter or OS symlinks. Across standalone and attached runs, `knowledge-1` mounts `general/research-and-learning` by default alongside any domain packages snapshotted on the host or `--reference` session, keeping read-only reference inputs separate from the writable target tree.

Each article keeps `<category>/<slug>.md` purely cognitive while placing `code_refs.md` coordinates and optional 15-second `verify_probe.py` scripts in its sibling `<category>/<slug>/` folder (supporting zero-fork private overlays under `local/knowledge/`). Section 5 records bounded measurement provenance while Sections 2 and 6 state host-parameterized three-tier cross-platform applicability bounds.

Across all three modes, `knowledge-1` authors strictly inside private `staging_knowledge/` with single-source task Python (`FORERSI_PROBE_PYTHON`, prioritizing non-baseline `mature` checkouts ahead of `#0`), `PYTHONPATH`, and `LD_LIBRARY_PATH` pre-injected into both `knowledge-1` and `checker-1` shells. Calling `submit_knowledge_turn` cleans bytecode residue, runs deterministic nine-section schema, relative-link, citation-range (`1..N`), public path-leak, and 15-second `verify_probe.py` pre-checks with full-tree error aggregation, and latches `staging_state.json` (`pending_review`) immediately. Substantive changes route through unified `sidecar-checker` blind review (supporting whole-batch or per-card `approved_cards` approval with one rework round and automatic delinking of deferred cross-references on partial publish) and publish atomically via `mirror_knowledge_tree()`, physically pruning superseded mounted copies from `runtime/knowledge/<pkg>/` so live readers never see unreviewed drafts or stale overrides (spending zero `Checker` tokens when no files changed). Because all authoritative state lives on disk (`checkpoint.json`, `knowledge/index.md`, and incremental dossiers), `sidecar-knowledge-live` and `sidecar-knowledge-survey` reset `knowledge-1`'s conversation in place at clean settled boundaries via `reset_conversation(preserve_heritage=False)` (never during active staging, blind review, rework, or pending operator steering) once periodic turn cadence or light-to-medium prompt watermarks are reached, keeping token cost low and card judgment fresh without losing archived billing or TUI transcript history:

| Workflow | Guide | Mode and target output |
| --- | --- | --- |
| `sidecar-knowledge-live` | [live/README.md](live/README.md) | Non-blocking background sidecar attached across `task-*`, `rsi-default`, and `forersi-maintain` (or standalone with `--reference`) combining horizon-scaled empirical curation (`2` to `max(6, explorer_slots)`), write-time belief revision, and bounded blind-spot scouting into `<session>/knowledge/` |
| `sidecar-knowledge-distill` | [distill/README.md](distill/README.md) | One-shot post-session distillation merging transferable mechanisms and failure boundaries from `--reference` sessions into an explicit `output_dir` package |
| `sidecar-knowledge-survey` | [survey/README.md](survey/README.md) | One-shot two-stage survey (`SURVEY_AND_SCREEN` then `AUTHOR_KNOWLEDGE`) synthesizing official specs, cloned repos, full-text papers, and 15-second verification probes into a target package |
