<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `task-inference`

`TaskInferenceWorkflow` (`--workflow task-inference`) extends [task-default](../default/README.md) to optimize LLM and deep-learning serving engines for a fixed model architecture, accelerator chip, and cluster workload. It pre-mounts the packaged `general` and `inference` knowledge packages alongside the five packaged `skills/inference/` acceleration tools so parallel branches optimize kernels, CUDA/HIP/MACA/ACL graphs, KV scheduling, speculative drafters, and collectives while preserving output parity.

Pass `--workflow task-inference` for a direct single-layer serving optimization session, or name it in a task passed to default `rsi-default` when you want outer workflow supervision over the run.

## Launch and customization

Launch a direct multi-GPU inference optimization session:

```bash
forersi --session sglang-throughput \
  --workflow task-inference \
  --model gpt-5.4 \
  --task tasks/inference/sglang-throughput.md
```

Subclass `TaskInferenceWorkflow` instead of `TaskDefaultWorkflow` when building custom serving workflows that need the built-in inference prompt overlays, `general` and `inference` knowledge packages, default `skills/inference/` toolkit, and `inference_cache_dir` template variable.

## Inputs and startup discovery

- Task specification: Target model ID, precision and context-window limits, concurrency regimes (such as c=1 interactivity versus high-concurrency throughput), hardware unit limits, and server plus benchmark commands (see [SGLang Throughput Optimization](../../../../../tasks/inference/sglang-throughput.md)).
- Startup profiles: Before multi-branch iteration, `Explorer` maps model dimensions, hybrid or MoE layer layout, stage-split `EXTEND` and `DECODE` source hotspots, fusion and overlap matches, and Roofline bounds into `shared/target_profile.md`. In parallel, `Experimenter` verifies accelerator SKUs (`nvidia-smi`, `rocm-smi`, `mx-smi`, or `npu-smi`), interconnects, device leases, persistent compiler-cache mounts, and Rank-0 sublayer captures in `shared/experiment_runbook.md`.
- Reference reuse: Compatible `--reference` sessions can seed `#0` directly or share verified profiles and runbooks when hardware capacity and constraints match.

## Outputs and caches

| Output | Path and contents |
| --- | --- |
| Candidate serving code | Verified kernel, scheduler, graph, speculative-decoding, and runtime changes isolated under `workspaces/<id>-<slug>/`, summarized in `report.md` and `explorations/frontier_brief.md` |
| Persistent compiler cache | `<cache-dir>/workflows/task-inference/` preserving host-mounted JIT/FX/TileLang/Triton/FlashInfer caches (isolated per `<hostname>` and build slot on shared NFS/Lustre), pre-warmed weight helpers, trace inventories, and Rank-0 `.pt` captures across `forersi delete` |
| Snapshotted knowledge and skills | Nine-section `general` and `inference` packages under `runtime/knowledge/` (shardable per `Explorer` seat) plus five zero-dependency tools under `runtime/skills/`: `cache-compile-and-warm-load`, `profile-stage-bottlenecks`, `replay-layer-in-seconds`, `hot-reload-live-server`, and `fast-screen-and-kl-verify` |

## Operating boundaries

- Fixed constraints and probe-first branches: Declared precision limits, context windows, lossless attention or recurrent-state semantics, and quality benchmarks (such as GSM8K or teacher-forced token parity) hold end to end, while `#0`'s internal module boundaries, synchronous waits, graph capture splits, and launch flags remain open to redesign. Each non-synthesis branch registers one cohesive hypothesis quickly in `SELECT_DIRECTION`, runs a sub-15-second compile check or sub-5-second single-device sublayer replay as Step 1, verifies both target concurrency gains and non-target shape boundaries locally, and records outcomes in `record.md`.
- Scoped evaluation waves and promotion parity: Once the serving harness registers an exclusive-service `DeterministicEvalContract`, ForeRSI validates contract commands statically against the 17 `FRSI_*` environment variables and exports them into isolated cleanup runs. Optional `prefill` or `decode` screening rungs feed canonical multi-concurrency sweeps with `WarmStateHygieneReceipt` verification on warm reuses. The scheduler pre-checks queued batches off-lease to bounce broken builds in milliseconds, orders live hot reloads and warm reuses ahead of cold restarts, guards co-leased standby slots against overlapping active runners, pins fault repair to the authoring `contract_owner` seat when idle, and settles `experiment_report.json` asynchronously while accelerators run back to back. Global `mature` leaders always require aligned canonical measurements plus cross-family blind review.
