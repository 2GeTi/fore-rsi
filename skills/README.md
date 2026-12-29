<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Optional Skills

English | [简体中文](README_zh.md)

ForeRSI isolates workflow seats from unrelated host personal skills across all four CLI backends (`pi`, `codex`, `claude`, and `agy`) and mounts only the optional Agent Skills explicitly configured for that session or seat (without modifying your host CLI files). Any folder containing a `SKILL.md` file counts as a leaf skill, and you can organize skills under nested category directories of any depth.

## Public and private skill directories

ForeRSI searches five locations in priority order when resolving `--skill` or `BaseWorkflow.skills`:

1. Explicit local directory or `SKILL.md` file path (`./my-skill` or `/abs/path/to/my-skill`)
2. Workspace or repository private skills under `local/skills/` (ignored by Git)
3. Workspace or repository public skills under `skills/`
4. User-level private skills under `~/.config/forersi/skills/` (or `%APPDATA%\forersi\skills` on Windows)
5. Public packaged skills bundled with ForeRSI under `skills/` (installed into `share/forersi/skills/`)

## Authoring and minimal admission

Treat every new skill as a long-term maintenance commitment and admit new skills sparingly:

1. Study official tutorials and primary documentation first: read the current major version's official tutorial, CLI manual, and reference implementation before encoding any workflow into a skill.
2. Reuse mature upstream skills with minimal edits first: check bundled `skills/`, `local/skills/`, and proven upstream open-source skills before creating a new directory, preferring a small surgical adaptation over writing a parallel copy.
3. Author a new skill only when genuinely necessary: create a new skill only for a recurring multi-session operational procedure that native CLI tools, existing skills, or a 9-section `knowledge/` card cannot handle cleanly. Keep `SKILL.md` concise and self-verifying, and delete obsolete or thin wrapper skills instead of letting them accumulate.

## Skill layout

Place `SKILL.md` with YAML frontmatter (`name` and `description`) at the root of each leaf skill directory alongside any helper scripts or reference notes. Keep one `SKILL.md` at the root of a cohesive multi-module toolkit so ForeRSI snapshots the entire package atomically as a single skill, and reference bundled files using paths relative to `SKILL.md` (`scripts/...` and `references/...`):

```text
local/skills/
└── inference/
    └── profiling/
        └── torch-profiler/
            ├── SKILL.md
            └── scripts/
                └── trace_summary.py
```

Minimal `SKILL.md` example:

```markdown
---
name: torch-profiler
description: Capture matched-load PyTorch execution traces and reconcile GPU kernel time against host launch stalls.
---

# PyTorch profiler guide

Run `scripts/trace_summary.py` against a warmed steady-state window and compare before and after traces under identical concurrency.
```

## Mount skills from the CLI or Python SDK

Pass `--skill` on the command line (or declare `BaseWorkflow.skills` in Python) by bare name, relative category path, or filesystem path, or target a parent category folder to mount every leaf skill inside it. You can also list discoverable skill names from `local/skills/` or `skills/` on role allocations in your task file so the Coordinator snapshots them automatically:

```bash
forersi --session sglang-opt --task tasks/inference/sglang-throughput.md --skill torch-profiler
forersi --session sglang-opt --task tasks/inference/sglang-throughput.md --skill inference/profiling
forersi resume --session sglang-opt --skill ./custom-kernel-skill
```

Each session snapshots mounted skills into `<session>/runtime/skills/` and inherits snapshotted skills automatically on `--reference` continuations and managed inner runs, keeping detached runs, `forersi resume`, and relocated session folders self-contained. Inside your `--task` file, roles or `Explorer` groups with no skill filter mount all session skills, whereas listing specific skill slugs on an `Explorer` group or `Experimenter` restricts those slots to only that subset (see [Differentiate skills across roles and Explorer groups](../docs/guide.md#differentiate-skills-across-roles-and-explorer-groups)). Blind `Checker` reviews and read-only `forersi check` walkthroughs never mount optional task skills.

## Packaged inference acceleration skills

ForeRSI ships five zero-dependency inference experiment-acceleration skills under `skills/inference/`, mounted automatically by `--workflow task-inference`. You can also mount them in other workflows with `--skill inference` or by individual skill name:

| Skill | Purpose | Bundled Assets |
| --- | --- | --- |
| `inference/cache-compile-and-warm-load` | Bind per-host persistent compiler/JIT caches across restarts, verify `safetensors` shard indices, pre-warm Host-RAM PageCache, and manage GPU IPC weight daemons. | `scripts/warm_weights.py` |
| `inference/profile-stage-bottlenecks` | Capture and parse stage-separated prefill/decode PyTorch traces across CUDA, ROCm, MetaX MACA, and Ascend NPU, print three-table fusion/overlap triage, scan real env gates, and compute GEMM Roofline floors. | `scripts/stage_trace_inventory.py`, `scripts/analyze_llm_torch_profile.py`, `scripts/scan_env_gates.py`, `scripts/diff_inventory.py`, `references/` |
| `inference/replay-layer-in-seconds` | Snapshot Rank-0 target and draft sublayer activations, physical strides, and live sparse routing indices, check kernel correctness rules, and replay candidate kernels on 1 accelerator in under 5 seconds. | `scripts/layer_capture_replay.py` |
| `inference/hot-reload-live-server` | Hot-rebind modified Python, Triton, TileLang, and precompiled C++ callables across live SGLang and vLLM/vLLM-Ascend worker ranks in 2-8 seconds with process-state guards and atomic rollback. | `scripts/sglang_hot_hook.py`, `scripts/vllm_hot_extension.py`, `scripts/ast_hot_rebind.py` |
| `inference/fast-screen-and-kl-verify` | Run 2-second greedy, teacher-forced probability, and `k3` KL parity checks across flushed and prefix-cached states, stop clear losers early via confidence sequences, and run remote SSH sweeps in detached `tmux` sessions. | `scripts/fast_eval_gates.py` |
