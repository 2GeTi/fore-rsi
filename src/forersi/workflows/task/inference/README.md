<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `task-inference`

`TaskInferenceWorkflow` (`--workflow task-inference`) extends [task-default](../default/README.md) to optimize LLM and deep-learning serving engines around a fixed model architecture, accelerator chip, and cluster workload state. It pairs a built-in inference `knowledge_base/` with startup profiling so parallel branches optimize kernels, CUDA/ACL graphs, KV scheduling, and collective paths while preserving output parity.

Pass `--workflow task-inference` when launching a direct single-layer serving optimization session, or specify it inside a task passed to default `rsi-default` when you want outer workflow supervision over the inference run.

## Launch and customization

Launch a direct multi-GPU inference optimization session:

```bash
forersi --session sglang-throughput \
  --workflow task-inference \
  --model gpt-5.4 \
  --task tasks/inference/sglang-throughput.md
```

Subclass `TaskInferenceWorkflow` instead of `TaskDefaultWorkflow` when building custom serving workflows that need the built-in inference prompt overlays, serving `knowledge_base/` index, and `inference_cache_dir` template variable.

## Inputs and startup discovery

- Task specification: Target model ID, precision and context-window constraints, concurrency regimes (`c=1` interactivity vs high-concurrency throughput), hardware unit limits, and server plus benchmark commands (see [SGLang Throughput Optimization](../../../../../tasks/inference/sglang-throughput.md)).
- Startup profiles: Before multi-branch iteration, `Explorer` maps model dimensions, hybrid/MoE layer layout, KV capacity, and roofline bounds into `shared/target_profile.md`, while `Experimenter` verifies GPU SKUs, interconnects, dynamic device leases, and warm-server startup in `shared/experiment_runbook.md`.
- Reference reuse: Compatible `--reference` sessions can seed `#0` directly or share verified profiles and runbooks when hardware capacity and constraints match.

## Outputs and caches

- Customized serving codebase: Verified kernel, scheduler, graph, and runtime changes isolated under `workspaces/<id>-<slug>/` and summarized in `report.md` and `explorations/frontier_brief.md`.
- Persistent compiler and weight caches: Shared per-workflow directory at `<cache-dir>/workflows/task-inference/` (`HF_HOME`, Triton, TorchInductor, FlashInfer, and pre-warmed page-cache/IPC weight helpers) preserved across `forersi delete`.
- Serving knowledge: Topic-indexed `knowledge_base/` articles covering attention/recurrent state, MoE execution, speculative decoding, quantization, graph runtimes, collectives, KV storage, and steady-state evaluation.

## Operating boundaries

- Fixed constraints hold end to end: Declared precision/quantization limits, context lengths, lossless attention/state semantics, and quality checks (such as `GSM8K` or teacher-forced token parity) cannot be relaxed for speed.
- Screening vs promotion parity: Standalone 1-GPU kernel probes, dummy-weight dry runs, and trimmed CUDA Graph screening runs record `status="reference"` only; `status="valid"` promotion requires a clean cached server run completing 100% of the `#0` workload with zero errors, zero grace-period cancellations, and flushed caches between concurrencies.
