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
- Startup profiles: Before multi-branch iteration, `Explorer` maps model dimensions, hybrid/MoE layer layout, stage-split `EXTEND` and `DECODE` source hotspots, fusion/overlap catalog matches, and Roofline bounds into `shared/target_profile.md`, while `Experimenter` verifies accelerator SKUs (`nvidia-smi`, `rocm-smi`, MetaX `mx-smi`, or `npu-smi`), interconnects, dynamic device leases, persistent host compiler-cache mounts, and Rank-0 sublayer captures in `shared/experiment_runbook.md`.
- Reference reuse: Compatible `--reference` sessions can seed `#0` directly or share verified profiles and runbooks when hardware capacity and constraints match.

## Outputs and caches

- Customized serving codebase: Verified kernel, scheduler, graph, speculative-decoding, and runtime changes isolated under `workspaces/<id>-<slug>/` and summarized in `report.md` and `explorations/frontier_brief.md`.
- Persistent compiler and sublayer caches: Shared per-workflow directory at `<cache-dir>/workflows/task-inference/` preserving host-mounted JIT/FX/TileLang/Triton/FlashInfer compiler caches (isolated per `<hostname>` and build slot when shared across NFS/Lustre nodes, sharing only read-only weights and captures), pre-warmed PageCache or IPC weight helpers, stage trace inventories, and Rank-0 sublayer `.pt` snapshots across `forersi delete`.
- Snapshotted acceleration skills and knowledge: Flat 9-section pure-Markdown `general` and `inference` knowledge packages snapshotted under `<session>/runtime/knowledge/` (shardable per `Explorer` seat via `<pkg>` or `<pkg>/<category>` slices on `AgentAllocation.knowledge`) paired with the five zero-dependency skills snapshotted under `<session>/runtime/skills/` (`cache-compile-and-warm-load`, `profile-stage-bottlenecks`, `replay-layer-in-seconds`, `hot-reload-live-server`, and `fast-screen-and-kl-verify`).

## Operating boundaries

- Fixed constraints and probe-first branches: Declared precision limits, context windows, lossless attention or recurrent-state semantics, and quality benchmarks such as GSM8K or teacher-forced token parity hold end to end, while `#0`'s internal module boundaries, synchronous waits, graph capture splits, and launch flags remain open to cross-module redesign. Each non-`synthesis` serving branch verifies active dispatch reachability and sink share with an under-15-second read-only probe before locking in one cohesive kernel, graph, scheduler, or drafter mechanism, checks both target concurrency gains and non-target shape or bucket boundaries locally before queueing benchmarks, and records structured outcomes in an under-3-KB `record.md`.
- Warm/cold affinity waves and promotion parity: Once the experimenter verifies the parameterized serving harness and registers an exclusive-service `DeterministicEvalContract`, the runtime pre-checks queued batches off-lease via contract path rules and `precheck_command` to bounce broken builds in milliseconds. Co-leased waves run candidates matching the resident server topology first via live reload or warm reuse (after flushing KV, prefix, and recurrent state and verifying dual-state KL parity), and cluster topology or launch-flag changes back-to-back into zero-gap cold restarts. Each finished node settles its `experiment_report.json` in the background while accelerators start the next wave sibling without pause. Fast single-device sublayer replays and early-stopped streaming screens record reference baselines anchored on `#0`, and unchanged winners advance to full canonical sweeps and cross-family blind review before reaching `mature`.
