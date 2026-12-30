<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `sidecar-knowledge-survey`

`sidecar-knowledge-survey` runs a one-shot two-stage deep survey to synthesize multi-source external research into a 9-section knowledge package and exit `COMPLETED`.

## Launch

```bash
forersi run --workflow sidecar-knowledge-survey \
  --task "Survey speculative decoding and paged KV-cache kernels into local/knowledge/inference"
```

In structured YAML or JSON task files, set explicit `output_dir: local/knowledge/inference` so target package resolution stays deterministic without free-text path parsing.

## Two-stage pipeline

`knowledge-1` mounts `general/research-and-learning` meta-knowledge by default and shares the two-compaction 55% lossless rotation policy:

1. `SURVEY_AND_SCREEN` pulls official tutorials, specs, and full-text papers under `cache/literature/` alongside shallow-cloned open-source repositories and failure-boundary Issues or PRs under `cache/repos/`, auditing weak-baseline inflation and paper-vs-code discrepancies.
2. `AUTHOR_KNOWLEDGE` queries `search_knowledge` and merges, rewrites, retires, or authors crisp 9-section `<dir/...>/<slug>.md` cards inside the private draft workspace (splitting directories past roughly 30 to 50 cards into topic subdirectories, using optional `./<slug>/` folders for real long code examples or overwritten-in-place `code_refs.md`, with `local/knowledge/` companion overlays supported), incrementally rebuilds recursive `index.md` files, verifies path safety and relative link existence, and publishes atomically into the target package.
