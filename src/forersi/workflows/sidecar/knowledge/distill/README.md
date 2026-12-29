<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `sidecar-knowledge-distill`

`sidecar-knowledge-distill` runs a one-shot distillation pass over one or more `--reference` sessions, merging generalizable mechanisms and verified failure boundaries into a target nine-section knowledge package and exiting `COMPLETED`.

## Launch

```bash
forersi run --workflow sidecar-knowledge-distill \
  --reference my-inference-session \
  --task "Distill reusable KV-cache and kernel mechanisms into local/knowledge/inference"
```

## Responsibilities

- Primary-source synthesis: Mounts `general/research-and-learning` plus any domain packages snapshotted on `--reference` sessions. Inspects full-lifecycle trajectories across `Explorer`, `Experimenter`, `Checker`, and `Watchdog` alongside complete owning workspace modules, official specs, cached papers or repos, and raw `artifacts/` rather than paraphrasing `record.md`, stripping single-session constants and chronological node diaries.
- Write-time belief revision and verified updates: Authors inside private `staging_knowledge/` and publishes atomically via `mirror_knowledge_tree()` to the target directory declared via `submit_task(output_dir=...)` across private (`local/knowledge/`), public (`knowledge/`), user-level, or session scopes (including meta-knowledge packages when targeted). Keeps `<category>/<slug>.md` purely cognitive, stores `code_refs.md` and optional value-driven 15-second `verify_probe.py` scripts in companion folders, blocks machine-local path leaks on public packages, supports split `local/knowledge/` companion overlays, and consolidates updated cards cleanly in place (without append-only bloat) or deletes disproved cards at write time. Cleans bytecode residue, runs deterministic nine-section, link, citation-range, and optional 15-second `"$FORERSI_PROBE_PYTHON" -B` probe pre-checks, and verifies via unified `sidecar-checker` blind review with full integrity gating across whole-batch and per-card approval, atomic verdict persistence across resumes, automatic delinking of deferred cross-references on partial publish, physical shadow pruning on session targets, and one rework round.
