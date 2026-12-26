<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `sidecar-knowledge-survey`

`sidecar-knowledge-survey` runs a one-shot two-stage deep survey to synthesize multi-source external research into a verified 9-section knowledge package and exit `COMPLETED`.

## Launch

```bash
forersi run --workflow sidecar-knowledge-survey \
  --task "Survey speculative decoding and paged KV-cache kernels into local/knowledge/inference"
```

In structured YAML or JSON task files, set explicit `output_dir: local/knowledge/inference` so target package resolution stays deterministic without free-text path parsing.

## Two-stage pipeline

`knowledge-1` mounts `general/research-and-learning` meta-knowledge by default to anchor domain learning on conservation-law shelves, cross-disciplinary mathematical isomorphisms, and high-severity falsification probes:

1. `SURVEY_AND_SCREEN` pulls official architecture manuals and full-text papers under `cache/literature/` alongside shallow-cloned open-source repositories and failure-boundary Issues or PRs under `cache/repos/`, auditing weak-baseline inflation and planning local verification probes under 15 seconds.
2. `AUTHOR_KNOWLEDGE` executes those local verification probes (`python3 -B`, pairing asymmetric forward checks with boundary counterexamples), authors pure-cognitive atomic nine-section `<category>/<slug>.md` cards in place inside the target 5-tier knowledge directory (placing source coordinates in `code_refs.md` and companion modules or `verify_probe.py` probes in `./<slug>/`, with zero-fork `local/knowledge/` overlays supported) while revising or removing disproved cards at write time, runs deterministic nine-section, link, citation-range, zero-bytecode, and `< 15 s` `verify_probe.py` pre-checks in-turn, and passes substantive file changes (including card deletions) through `sidecar-checker` with sub-millisecond memory rollback on rejection.
