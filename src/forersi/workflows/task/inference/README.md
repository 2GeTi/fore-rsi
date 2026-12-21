<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `task-inference`

`TaskInferenceWorkflow` (`--workflow task-inference`) extends [task-default](../default/README.md) to optimize LLM and deep-learning serving engines for a concrete model architecture, GPU topology, and request workload, running either as a direct single-layer session or as the inner workflow managed by the default two-layer `rsi-default` loop. During startup, `Explorer` maps model shapes, KV-cache capacity, and roofline bounds into `shared/target_profile.md` while `Experimenter` verifies GPU interconnects, dynamic device locks, and warm server startup in `shared/experiment_runbook.md`. Candidates reuse persistent weight and compiler caches across branches, screening kernel or graph edits in seconds before running full multi-concurrency parity benchmarks.

## Run it

```bash
forersi --session sglang-throughput \
  --workflow task-inference \
  --model gpt-5.4 \
  --task tasks/inference/sglang-throughput.md
```

## Package layout

| Path | Responsibility |
| --- | --- |
| `workflow.py` | `TaskInferenceWorkflow` subclass wiring serving prompts, serving knowledge roots, and persistent compiler cache paths onto `TaskDefaultWorkflow` |
| `prompts/` | Domain prompt overrides for roofline profiling, warm-server evaluation, and orthogonal kernel synthesis |
| `knowledge_base/` | Serving reference articles covering attention kernels, MoE routing, speculative decoding, quantization, CUDA Graphs, collectives, and KV scheduling |
