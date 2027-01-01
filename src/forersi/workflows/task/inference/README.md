<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `task-inference`

`TaskInferenceWorkflow` (`--workflow task-inference`) extends [task-default](../default/README.md) to optimize LLM serving engines for a fixed model, chip, and workload. It pairs the `general` and `inference` knowledge packages with five serving skills while preserving output parity.

## Quick start

Launch a direct multi-GPU inference optimization run:

```bash
forersi --session sglang-throughput \
  --workflow task-inference \
  --model gpt-5.4 \
  --task tasks/inference/sglang-throughput.md
```

Specify `task-inference` inside a task file passed to `rsi-default` when you want outer workflow supervision over the serving run.

## Startup discovery and caches

- Task specification: Define the target model ID, precision and context limits, interactivity and throughput concurrency tiers, hardware limits, and server plus benchmark commands (see [SGLang Throughput Optimization](../../../../../tasks/inference/sglang-throughput.md)).
- Startup profiling: `Explorer` maps layer layout, prefill and decode hotspots, and Roofline bounds into `<session>/target_profile.md`. In parallel, `Experimenter` checks accelerator SKUs, interconnects, compiler caches, and Rank-0 sublayer captures while evaluating `#0`.
- Reference reuse: Compatible `--reference` sessions can seed `#0` directly or share verified profiles when hardware and task constraints match.
- Session research and captures: `<session>/runtime/research/` (`research_dir`) stores session-scoped literature and reference repos, and `<session>/runtime/captures/` (`inference_captures_dir`) stores session-scoped Rank-0 `.pt` sublayer captures.
- Persistent caches: `<cache-dir>/workflows/task-inference/` (`inference_cache_dir`) preserves compiler/JIT caches (isolated per host and build slot on shared filesystems) and warm weight caches across `forersi delete`.

### Packaged skills and knowledge

Active sessions snapshot `knowledge/general/` and `knowledge/inference/` into `<session>/runtime/knowledge/` alongside five zero-dependency serving skills under `<session>/runtime/skills/`:

| Skill | Purpose |
| --- | --- |
| `cache-compile-and-warm-load` | Reuse host compiler caches and warm weight loaders across runs |
| `profile-stage-bottlenecks` | Separate prefill and decode bottlenecks and map Roofline bounds |
| `replay-layer-in-seconds` | Replay captured Rank-0 sublayers locally before full serving sweeps |
| `hot-reload-live-server` | Swap serving code in a live worker without reloading full checkpoints |
| `fast-screen-and-kl-verify` | Run fast stage screens and teacher-forced KL parity checks |

## Operating rules

- Fixed serving invariants: Precision limits, context windows, lossless attention or recurrent-state semantics, and accuracy checks hold end to end. Internal module boundaries, graph splits, synchronous waits, and launch flags stay open to cross-module redesign.
- Branch verification: Explorers claim isolated checkouts with a plain-English plan and expected gain, check dispatch reachability or sublayer replays locally when helpful, queue benchmarks via `submit_experiment`, and settle promotions and retirements through blind `Checker` review.
- Serving evaluation and pause safety: `Experimenter` manages server startup, warm reuse, hot reloads, fast prefill or decode screens, and full sweeps via scripts in `runtime/eval/workers/<seat>/`. Pausing stops LLM seats without killing warm servers or active benchmarks until an explicit `stop`.
- Promotion bar: Global promotions require a full multi-concurrency sweep anchored against `#0` and cross-family blind verification.

## Customization

Subclass `TaskInferenceWorkflow` when building custom serving workflows that inherit the inference prompt overlays, default serving knowledge and skills, and the `inference_cache_dir` and `inference_captures_dir` template variables.
