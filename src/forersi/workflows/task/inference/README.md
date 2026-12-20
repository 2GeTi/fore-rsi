<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `task-inference`

`TaskInferenceWorkflow` (`--workflow task-inference`) extends [task-default](../default/README.md) to optimize LLM and deep-learning serving engines for a concrete model, GPU topology, and request workload.

## Run it

```bash
forersi --session sglang-throughput \
  --workflow task-inference \
  --model gpt-5.4 \
  --task tasks/inference/sglang-throughput.md
```

## What it adds over `task-default`

### Model and hardware roofline profiling

During startup, `Explorer` records model architecture shapes, KV-cache memory budgets, and compute versus bandwidth limits in `shared/target_profile.md`. `Experimenter` verifies GPU topology, NUMA affinity, dynamic device locks, and warm server startup times in `shared/experiment_runbook.md`.

### Built-in serving knowledge base

The `knowledge_base/` directory ships 18 categories of serving references covering attention kernels, MoE routing, speculative decoding, quantization, kernel fusion, CUDA Graphs, NCCL collectives, disaggregated prefill/decode, and KV scheduling.

### Two-speed GPU evaluation

Candidates reuse shared Hugging Face weight caches and Triton/TorchInductor/FlashInfer compiler caches across branches. `Experimenter` screens kernel or graph edits in seconds (`status: "reference"`) before running full multi-concurrency workload and output-quality parity checks (`status: "valid"`) for promotion.
