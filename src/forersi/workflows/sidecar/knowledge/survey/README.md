<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `sidecar-knowledge-survey`

`sidecar-knowledge-survey` runs a one-shot two-stage deep survey to synthesize multi-source external research into a verified nine-section knowledge package and exit `COMPLETED`.

## Launch

```bash
forersi run --workflow sidecar-knowledge-survey \
  --task "Survey speculative decoding and paged KV-cache kernels into local/knowledge/inference"
```

In structured YAML or JSON task files, set `output_dir: local/knowledge/inference` explicitly so target package resolution stays deterministic without free-text path parsing.

## Two-stage pipeline

`knowledge-1` mounts `general/research-and-learning` by default to anchor domain study on conservation-law mental models, cross-disciplinary isomorphisms, and severe falsification probes:

1. `SURVEY_AND_SCREEN`: Pulls official manuals and full-text papers under `cache/literature/` alongside shallow-cloned open-source repositories and failure-boundary Issues or PRs under `cache/repos/`, auditing weak-baseline inflation and planning local verification probes under 15 seconds. Once screening results persist to `checkpoint.json`, `knowledge-1` resets its conversation in place via `reset_conversation(preserve_heritage=False)` only if context already reached 85% of the compaction ceiling (or compacted), preserving the warm KV cache across screening and authoring otherwise.
2. `AUTHOR_KNOWLEDGE`: Runs value-driven local verification probes (`"$FORERSI_PROBE_PYTHON" -B`, pairing forward checks with boundary counterexamples against real library or task imports whenever executable verification adds reuse value) and authors atomic nine-section `<category>/<slug>.md` cards inside private `staging_knowledge/`, placing source coordinates in `code_refs.md` and companion modules or optional `verify_probe.py` probes in `./<slug>/` (with zero-fork `local/knowledge/` overlays supported). Consolidates revisions in place or deletes disproved cards at write time, cleans bytecode residue, runs deterministic nine-section, link, citation-range, and optional 15-second probe pre-checks, and latches `staging_state.json`. Substantive file changes route through unified `sidecar-checker` blind review (whole-batch or per-card approval with instant verdict persistence, automatic delinking of deferred cross-references on partial publish, and one rework round) before publishing approved cards atomically via `mirror_knowledge_tree()`.
