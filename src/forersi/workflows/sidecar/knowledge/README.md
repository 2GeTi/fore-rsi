<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `sidecar/knowledge`: Three-Mode Knowledge Sidecars

ForeRSI's three knowledge workflows share one `Knowledge` (`knowledge-1`) role and flat nine-section Markdown packages with no YAML frontmatter or OS symlinks. Across standalone and attached runs, `knowledge-1` mounts `general/research-and-learning` by default alongside any domain packages snapshotted on the host or `--reference` session, keeping read-only reference inputs separate from the writable target tree.

Each article keeps `<category>/<slug>.md` purely cognitive while placing `code_refs.md` coordinates and optional 15-second `verify_probe.py` scripts in its sibling `<category>/<slug>/` folder (supporting zero-fork private overlays under `local/knowledge/`). Section 5 records bounded measurement provenance while Sections 2 and 6 state host-parameterized three-tier cross-platform applicability bounds. Across all three modes, `submit_knowledge_turn` automatically cleans bytecode residue and runs deterministic nine-section schema, relative-link, citation-range (`1..N`), public path-leak, and 15-second `verify_probe.py` pre-checks (with full-tree error aggregation and task Python resolution via `FORERSI_PROBE_PYTHON`) in the same turn, then routes substantive file additions, edits, or deletions through `sidecar-checker` blind review (reusing verified SHA-256 content digests) with sub-millisecond in-memory rollback on rejection and `pending_draft/` preservation across interruptions (spending zero `Checker` tokens when no files changed):

| Workflow | Guide | Mode and target output |
| --- | --- | --- |
| `sidecar-knowledge-live` | [live/README.md](live/README.md) | Non-blocking background sidecar attached across `task-*`, `rsi-default`, and `forersi-maintain` (or standalone with `--reference`) combining horizon-scaled empirical curation (`2` to `max(6, explorer_slots)`), write-time belief revision, and bounded blind-spot scouting into `<session>/knowledge/` |
| `sidecar-knowledge-distill` | [distill/README.md](distill/README.md) | One-shot post-session distillation merging transferable mechanisms and failure boundaries from `--reference` sessions into an explicit `output_dir` package |
| `sidecar-knowledge-survey` | [survey/README.md](survey/README.md) | One-shot two-stage survey (`SURVEY_AND_SCREEN` then `AUTHOR_KNOWLEDGE`) synthesizing official specs, cloned repos, full-text papers, and 15-second verification probes into a target package |
