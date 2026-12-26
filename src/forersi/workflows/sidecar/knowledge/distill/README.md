<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `sidecar-knowledge-distill`

`sidecar-knowledge-distill` runs a one-shot distillation pass over one or more `--reference` sessions, merging generalizable mechanisms and verified failure boundaries into a target 5-tier knowledge package and exiting `COMPLETED`.

## Launch

```bash
forersi run --workflow sidecar-knowledge-distill \
  --reference my-inference-session \
  --task "Distill reusable KV-cache and kernel mechanisms into local/knowledge/inference"
```

## Responsibilities

- Deep primary-source synthesis: Mounts `general/research-and-learning` meta-knowledge plus any domain packages snapshotted on `--reference` sessions, inspecting full-lifecycle trajectories across `Explorer`, `Experimenter`, `Checker`, and `Watchdog` alongside complete owning workspace modules, official specifications, cached papers or repositories, and raw `artifacts/` rather than summarizing `record.md` prose, while stripping single-session hyperparameter constants and chronological node diaries.
- Write-time belief revision and verified package updates: Edits the target knowledge directory declared via `submit_task(output_dir=...)` across private, public, user-level, or session scopes (including evolving meta-knowledge packages when targeted). It keeps `<category>/<slug>.md` purely cognitive while placing `code_refs.md` coordinates and optional 15-second `verify_probe.py` probes in companion folders, blocks machine-local path leaks on public packages, supports split `local/knowledge/<pkg>/<cat>/<slug>/` private companion overlays, revises or deletes disproved cards in place while updating dependent links, runs deterministic nine-section, link, citation-range, zero-bytecode, and `< 15 s` `verify_probe.py` pre-checks in-turn, and verifies atomically with any paired local overlay through `sidecar-checker` with sub-millisecond memory rollback on rejection.
