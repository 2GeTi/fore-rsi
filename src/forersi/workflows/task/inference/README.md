<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `task-inference`

`TaskInferenceWorkflow` (`--workflow task-inference`) extends [task-default](../default/README.md) to optimize LLM and deep-learning serving engines around a fixed model architecture, accelerator chip, and cluster workload state. It pairs the packaged `knowledge/general/` and `knowledge/inference/` packages (`knowledge = ("general", "inference")`, snapshotted into `<session>/runtime/knowledge/`) with the five packaged `skills/inference/` experiment-acceleration skills (`skills = ("inference",)`, snapshotted into `<session>/runtime/skills/`) so parallel branches optimize kernels, CUDA/HIP/MACA/ACL graphs, KV scheduling, speculative drafters, and collective paths while preserving output parity.

Pass `--workflow task-inference` when launching a direct single-layer serving optimization session, or specify it inside a task passed to default `rsi-default` when you want outer workflow supervision over the inference run.

## Launch and customization

Launch a direct multi-GPU inference optimization session:

```bash
forersi --session sglang-throughput \
  --workflow task-inference \
  --model gpt-5.4 \
  --task tasks/inference/sglang-throughput.md
```

Subclass `TaskInferenceWorkflow` instead of `TaskDefaultWorkflow` when building custom serving workflows that need the built-in inference prompt overlays, `general` and `inference` knowledge packages, default `skills/inference/` acceleration toolkit, and `inference_cache_dir` template variable.

## Inputs and startup discovery

- Task specification: Target model ID, precision and context-window constraints, concurrency regimes (`c=1` interactivity vs high-concurrency throughput), hardware unit limits, and server plus benchmark commands (see [SGLang Throughput Optimization](../../../../../tasks/inference/sglang-throughput.md)).
- Startup profiles and worker setup: Before multi-branch iteration, `Explorer` maps model dimensions, hybrid/MoE layer layout, stage-split `EXTEND` and `DECODE` source hotspots, fusion/overlap catalog matches, and Roofline bounds into `<session>/target_profile.md`. In parallel, `Experimenter` verifies accelerator SKUs (`nvidia-smi`, `rocm-smi`, MetaX `mx-smi`, or `npu-smi`), interconnects, persistent host compiler-cache mounts, and Rank-0 sublayer captures inside its own `runtime/eval/workers/<seat>/` directory and evaluates `#0`.
- Reference reuse: Compatible `--reference` sessions can seed `#0` directly or share verified profiles when hardware capacity and constraints match.

## Outputs and caches

- Customized serving codebase: Verified kernel, scheduler, graph, speculative-decoding, and runtime changes isolated under `workspaces/<id>-<slug>/` and summarized in `report.md` and `explorations/exploration_map.md`.
- Persistent compiler and sublayer caches: Shared per-workflow directory at `<cache-dir>/workflows/task-inference/` preserving host-mounted JIT/FX/TileLang/Triton/FlashInfer compiler caches (isolated per `<hostname>` and build slot when shared across NFS/Lustre nodes, sharing only read-only weights and captures), pre-warmed PageCache or IPC weight helpers, stage trace inventories, and Rank-0 sublayer `.pt` snapshots across `forersi delete`.
- Snapshotted acceleration skills and knowledge: Flat 9-section pure-Markdown `general` and `inference` knowledge packages snapshotted under `<session>/runtime/knowledge/` (shardable per `Explorer` seat via `<pkg>` or `<pkg>/<category>` slices on `AgentAllocation.knowledge`) paired with the five zero-dependency skills snapshotted under `<session>/runtime/skills/` (`cache-compile-and-warm-load`, `profile-stage-bottlenecks`, `replay-layer-in-seconds`, `hot-reload-live-server`, and `fast-screen-and-kl-verify`).

## Operating boundaries

- Fixed constraints and 5-step nonlinear branches: Declared precision limits, context windows, lossless attention or recurrent-state semantics, and quality benchmarks such as GSM8K or teacher-forced token parity hold end to end, while `#0`'s internal module boundaries, synchronous waits, graph capture splits, and launch flags remain open to cross-module redesign. Each serving branch writes a clear plain-human plan and expectation in `SELECT_DIRECTION` to claim an isolated CoW checkout and enters `WORK`, checks dispatch reachability, Roofline share, or single-device sublayer replay locally when practical (without a rigid mandatory pre-coding slice ritual), queues verification questions via `submit_experiment`, inspects complete raw logs and `artifacts/` on return, and settles both accept and retire requests through `WORK -> BLIND_CHECK` (`submit_for_check`) so independent `Checker` writes the official conclusion and reconciliation into `record.md` and `explorations/exploration_map.md`.
- Plain-code `Experimenter` serving runs and pause safety: `Experimenter` manages server startup, warm reuse, hot reloads, fast stage screens (`label="prefill"`, `label="decode"`), and full multi-concurrency sweeps directly via plain scripts in `runtime/eval/workers/<seat>/`. Multiple `Experimenter` seats read peer directories freely and coordinate GPU devices directly via `send_team_message`. During long server benchmarks, `Experimenter` wakes on its own `wake_after_seconds` check-ins to monitor GPU utilization and logs, early-stopping broken or hung runs immediately, and submits objective `ExperimentResultRecord` facts via `submit_result(...)` without deciding promotion. Pausing pauses LLM agents only and leaves warm serving processes or active benchmarks running; explicit `stop` runs optional `cleanup.sh` scripts and reaps local process groups. Global `mature` leaders require aligned full-sweep evaluation anchored on `#0` plus cross-family blind review.
