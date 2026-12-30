<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `sidecar/knowledge`: Three-Mode Living Wiki Sidecars

ForeRSI's three knowledge workflows share one sole writer (`knowledge-1`) and pure-Markdown nine-section knowledge packages without YAML frontmatter or OS symlinks. Each package uses a two-level hierarchical index built automatically by `rebuild_knowledge_index()` (top-level `index.md` lists only categories with one-line summaries and card counts, staying a few KB even at thousands of cards, and each `<category>/index.md` lists that category's cards for fast browsing and native `rg` search) while keeping public `knowledge/<pkg>/` and private `local/knowledge/<pkg>/` overlays cleanly isolated (and never auto-injecting a session's `<session>/knowledge/` into new tasks).

`knowledge-1` edits strictly inside a private draft workspace (`runtime/workflow/draft/`), preserving unfinished drafts across restarts and atomically swapping the validated tree into the target directory on `submit_knowledge_turn` (clearing deleted/merged cards and stale overlay shadow files with zero dirty reads). Disk validation enforces strictly path safety and relative link existence, while `Watchdog` spot-checks published cards asynchronously against primary evidence.

| Workflow | Guide | Mode and target output |
| --- | --- | --- |
| `sidecar-knowledge-live` | [live/README.md](live/README.md) | Non-blocking background living-wiki sidecar attached across `task-*`, `rsi-default`, and `forersi-maintain` (or standalone with `--reference`): runs an async opening pioneer pass once `#0` settles, then wakes gently on a periodic timer or direct teammate/`Watchdog` messages |
| `sidecar-knowledge-distill` | [distill/README.md](distill/README.md) | One-shot post-session distillation consolidating transferable primary mechanisms and conditioned failure boundaries from `--reference` sessions into an explicit 5-tier `output_dir` package |
| `sidecar-knowledge-survey` | [survey/README.md](survey/README.md) | One-shot two-stage survey (`SURVEY_AND_SCREEN` then `AUTHOR_KNOWLEDGE`) synthesizing official specs, cloned repos, and unpacked full-text papers into a target package |
