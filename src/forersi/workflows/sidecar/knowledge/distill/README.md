<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `sidecar-knowledge-distill`

`sidecar-knowledge-distill` runs a one-shot distillation pass over one or more `--reference` sessions, merging generalizable primary mechanisms and conditioned failure boundaries into a target 5-tier knowledge package and exiting `COMPLETED`.

## Launch

```bash
forersi run --workflow sidecar-knowledge-distill \
  --reference my-inference-session \
  --task "Distill reusable KV-cache and kernel mechanisms into local/knowledge/inference"
```

## Responsibilities

- Primary-source synthesis: Mounts `general/research-and-learning` meta-knowledge plus any domain packages snapshotted on `--reference` sessions, inspecting workspace source modules, patches, raw `artifacts/`, `experiment_report.json`, raw transcripts, and cached repos/papers first before cross-checking `<ref>/knowledge/` cards or `record.md` summaries.
- Private-draft incremental publishing and recursive indexing: Edits inside `runtime/workflow/draft/` targeting the 5-tier directory declared via `submit_task(output_dir=...)`, queries `search_knowledge` to merge/rewrite overlapping cards and delete obsolete/disproved ones (overwriting `code_refs.md` in place), splits crowded directories past roughly 30 to 50 cards into topic subdirectories, blocks machine-local path leaks on public packages while supporting `local/knowledge/<pkg>/<dir/...>/<slug>/` companion overlays, incrementally rebuilds recursive `index.md` files, verifies path safety and relative link existence, and publishes atomically into the target package.
