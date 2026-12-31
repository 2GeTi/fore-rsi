<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `sidecar/knowledge`

ForeRSI's three knowledge sidecars share one sole writer (`knowledge-1`) and pure-Markdown nine-section packages without YAML frontmatter, binary files, or OS symlinks.

## Modes

| Workflow | Guide | Purpose |
| --- | --- | --- |
| `sidecar-knowledge-live` | [live/README.md](live/README.md) | Background living-wiki sidecar for active runs or read-only `--reference` sessions; runs an opening pass after `#0` settles, then wakes on a gentle timer or direct messages |
| `sidecar-knowledge-distill` | [distill/README.md](distill/README.md) | One-shot post-session distillation consolidating reusable mechanisms and conditioned failure boundaries from `--reference` sessions into a target package |
| `sidecar-knowledge-survey` | [survey/README.md](survey/README.md) | One-shot two-stage survey synthesizing official specifications, cloned repositories, and full-text papers into a target package |

## Shared storage and publishing

- Recursive directory tree: Packages store cards at any topic depth (`<category>/<slug>.md` or deeper subdirectories) with optional `<slug>/` companion folders. `rebuild_knowledge_index()` maintains a compact `index.md` in every non-companion directory, splitting topics cleanly past 30 to 50 cards.
- Public and private isolation: Public `knowledge/<pkg>/` packages and private `local/knowledge/<pkg>/` overlays stay cleanly separated. Session outputs under `<session>/knowledge/` never auto-inject into new tasks.
- Private draft publishing: `knowledge-1` edits inside `runtime/workflow/draft/` across turns and calls `submit_knowledge_turn` to rebuild affected ancestor `index.md` files, verify path and relative-link safety, and publish atomically.
- Local search and oversight: A derived SQLite FTS5 cache outside Git powers the read-only `search_knowledge` tool for fast deduplication and lookup. `Watchdog` spot-checks published cards asynchronously against primary evidence.
