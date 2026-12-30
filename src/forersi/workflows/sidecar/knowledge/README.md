<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `sidecar/knowledge`: Three-Mode Living Wiki Sidecars

ForeRSI's three knowledge workflows share one sole writer (`knowledge-1`) and pure-Markdown nine-section knowledge packages without YAML frontmatter, binary files, or OS symlinks. Each package supports an arbitrary-depth recursive directory tree (`<category>/<slug>.md` or `<domain>/<subdomain>/<topic>/<slug>.md`, with sibling `<slug>/` treated as a companion directory that never receives an `index.md`). `rebuild_knowledge_index()` maintains a compact `index.md` in every non-companion directory (listing only direct subdirectories with recursive card counts and one-line summaries plus direct cards, staying 2 to 5 KB per file even at 100,000 cards when directories split into subtopics past roughly 30 to 50 cards) while keeping public `knowledge/<pkg>/` and private `local/knowledge/<pkg>/` overlays cleanly isolated (and never auto-injecting a session's `<session>/knowledge/` into new tasks).

`knowledge-1` edits strictly inside a private draft workspace (`runtime/workflow/draft/`), keeping warm drafts synced incrementally across turns (preserving unfinished drafts across restarts without copying untouched files) and publishing changed cards plus their ancestor `index.md` chain atomically via temp-file replacement on `submit_knowledge_turn`. A local derived SQLite FTS5 + BM25 cache stored outside Git (`<session>/runtime/cache/knowledge_fts.sqlite3` or `<XDG_CACHE_HOME>/forersi/knowledge-fts/`) powers the read-only `search_knowledge` MCP tool for millisecond pre-write deduplication and ranked card lookup. Disk validation enforces path safety and relative link existence incrementally on changed paths or across full trees, while `Watchdog` spot-checks published cards asynchronously against primary evidence.

| Workflow | Guide | Mode and target output |
| --- | --- | --- |
| `sidecar-knowledge-live` | [live/README.md](live/README.md) | Non-blocking background living-wiki sidecar attached across `task-*`, `rsi-default`, and `forersi-maintain` (or standalone with `--reference`): runs an async opening pioneer pass once `#0` settles, then wakes gently on a periodic timer or direct teammate/`Watchdog` messages |
| `sidecar-knowledge-distill` | [distill/README.md](distill/README.md) | One-shot post-session distillation consolidating transferable primary mechanisms and conditioned failure boundaries from `--reference` sessions into an explicit 5-tier `output_dir` package |
| `sidecar-knowledge-survey` | [survey/README.md](survey/README.md) | One-shot two-stage survey (`SURVEY_AND_SCREEN` then `AUTHOR_KNOWLEDGE`) synthesizing official specs, cloned repos, and unpacked full-text papers into a target package |
