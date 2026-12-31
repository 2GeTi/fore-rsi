<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `sidecar-knowledge-distill`

`sidecar-knowledge-distill` runs a one-shot pass over one or more `--reference` sessions, consolidates reusable mechanisms and conditioned failure boundaries into a target knowledge package, and exits `COMPLETED`.

## Quick start

Distill findings from a completed session into a local package:

```bash
forersi run --workflow sidecar-knowledge-distill \
  --reference my-inference-session \
  --task path/to/distill-task.md
```

Omit `--task` to specify the target package and distillation scope in Coordinator chat.

## How it works

- Primary evidence first: Mounts `general/research-and-learning` plus domain packages snapshotted on the reference sessions. `knowledge-1` inspects workspace modules, patches, raw `artifacts/`, transcripts, and cached papers before reading prior cards or `record.md`.
- Deduplication and structure: Inside `runtime/workflow/draft/`, it queries `search_knowledge` to merge overlapping cards, retire obsolete entries, overwrite `code_refs.md` in place, and split directories past 30 to 50 cards into topic subdirectories.
- Scoped atomic publishing: Targets the package declared via `submit_task(output_dir=...)`, blocks machine-local path leaks in public packages while supporting `local/knowledge/` companion overlays, rebuilds recursive `index.md` files, verifies path and relative-link safety, and publishes atomically.
