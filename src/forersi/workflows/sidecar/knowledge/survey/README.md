<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `sidecar-knowledge-survey`

`sidecar-knowledge-survey` runs a one-shot two-stage deep survey that synthesizes external specifications, repositories, and full-text papers into a nine-section knowledge package and exits `COMPLETED`.

## Quick start

Survey external sources into a local knowledge package:

```bash
forersi run --workflow sidecar-knowledge-survey \
  --task path/to/survey-task.md
```

Omit `--task` to give the survey scope in Coordinator chat. In structured YAML or JSON task files, set `output_dir: local/knowledge/inference` so target package resolution stays deterministic.

## Two-stage pipeline

`knowledge-1` mounts `general/research-and-learning` by default and rotates cleanly at the two-compaction 55% context watermark:

1. `SURVEY_AND_SCREEN`: Pulls official tutorials, specifications, and full-text papers into session-scoped `runtime/research/literature/` alongside shallow-cloned repositories and failure-boundary issues in `runtime/research/repos/`. Audits weak-baseline inflation and paper-versus-code discrepancies.
2. `AUTHOR_KNOWLEDGE`: Queries `search_knowledge` to merge, revise, retire, or author nine-section cards inside the private draft workspace, splitting directories past 30 to 50 cards into subtopics. Rebuilds recursive `index.md` files, verifies path and relative-link safety, and publishes atomically.
