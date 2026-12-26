<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `sidecar/knowledge`: Three-Mode Knowledge Sidecars

ForeRSI's three knowledge workflows share one `Knowledge` (`knowledge-1`) role and flat nine-section Markdown packages without YAML frontmatter or OS symlinks. Across standalone and attached runs, `knowledge-1` mounts built-in `general/research-and-learning` meta-knowledge by default alongside any domain packages snapshotted on the host or `--reference` session, keeping reference inputs isolated from the writable target tree. Each card keeps `<category>/<slug>.md` purely cognitive while placing `code_refs.md` coordinates and 15-second probes or kernels in its companion folder (with zero-fork private companion overlays supported under `local/knowledge/`), separates bounded Section-5 measurement provenance from host-parameterized invariants and three-tier cross-platform applicability bounds in Sections 2 and 6, rebuilds `index.md` and `explorations/frontier_brief.md` automatically, checks links and public path hygiene in under 3 ms, and passes the combined diff through `sidecar-checker` with sub-millisecond memory-snapshot rollback:

| Workflow | Guide | Mode and target output |
| --- | --- | --- |
| `sidecar-knowledge-live` | [live/README.md](live/README.md) | Non-blocking background sidecar attached across `task-*`, `rsi-default`, and `forersi-maintain` (or standalone with `--reference`) combining empirical batch curation and write-time belief revision with bounded proactive blind-spot scouting into `<session>/knowledge/` |
| `sidecar-knowledge-distill` | [distill/README.md](distill/README.md) | One-shot post-session distillation merging transferable primary mechanisms and failure boundaries from `--reference` sessions into an explicit `output_dir` package |
| `sidecar-knowledge-survey` | [survey/README.md](survey/README.md) | One-shot two-stage survey (`SURVEY_AND_SCREEN` then `AUTHOR_KNOWLEDGE`) synthesizing official specs, cloned repos, unpacked full-text papers, and 15-second verification probes into a target package |
