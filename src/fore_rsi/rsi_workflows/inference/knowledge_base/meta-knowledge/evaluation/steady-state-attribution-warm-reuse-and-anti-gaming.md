<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Attribute Steady-State Regimes, Reuse Warm Servers, and Enforce Output Parity

Inference optimization requires fast, distortion-free feedback loops paired with strict result integrity: separate cold startup compilation from steady-state prefill and decode attribution, share persistent compiler caches and warm server instances across sequential concurrencies with explicit cache resets, and verify zero request errors, output token length parity, and numerical accuracy on every claimed speedup.

## Motivation

Two failure modes routinely derail multi-hour GPU inference runs. First, evaluation overhead swamps actual measurement: branches spin up containers, re-download or reload tens of gigabytes of weights per concurrency level, recompile Triton/Inductor/FlashInfer kernels from cold caches (`10–15` minutes per branch), or run full multi-concurrency suites only to discover a Triton syntax or BF16 NaN bug that a 10-second standalone script would expose immediately. Even worse, teams sometimes profile with `CUDA_LAUNCH_BLOCKING=1` or `--disable-cuda-graph`, misattributing eager launch latency as kernel compute cost—or forget to remove profiling hooks before benchmarking.

Second, subtle evaluation artifacts masquerade as dramatic speedups: running `C=16` immediately after `C=1` on a warm server without calling `/flush_cache` inflates `C=16` throughput via leftover prefix-cache hits; broken RoPE/recurrent state or stop-token handling triggers premature EOS so responses shrink from 400 tokens to 40 tokens and inflate request throughput; or failed/timed-out requests (`error_request_count > 0`) reduce effective load and make surviving requests appear low-latency.

## Principles and Judgment

1. Cold startup versus steady state are distinct optimization domains. Cut startup wall-clock via shared host virtualenvs, persistent `HF_HOME` / `TRITON_CACHE_DIR` / `TORCHINDUCTOR_CACHE_DIR` / `FLASHINFER_WORKSPACE_BASE` / `CUDA_CACHE_PATH`, and trimmed CUDA Graph bucket lists to accelerate experiment turnaround; optimize steady-state prefill and decode hot paths (with CUDA Graphs active) to improve serving throughput, TTFT, and ITL/TPOT.
2. Attribution must preserve asynchronous CPU-GPU overlap and CUDA Graph replay. Server-side PyTorch Profiler traces over 10–30 steady-state steps, timed Nsight Systems (`nsys`) attaches, or coarse CUDA event pairs synchronized once at window end expose GPU idle launch gaps versus HBM-bound kernels versus Tensor Core GEMMs versus NCCL collectives without serializing streams.
3. Warm server reuse across sequential conditions (`C=1`, `C=16`, accuracy evals) eliminates redundant weight loads and graph captures, provided KV/radix/recurrent caches are explicitly flushed (`/flush_cache`) and verified (`HTTP 200`) between conditions whenever runs must start from a clean cache state.
4. No throughput or latency gain is valid unless completion count, error rate (`0`), generated output token distribution, fixed precision/context ceiling, and task accuracy match baseline `#0`.

## Practice

1. Prepare warm native host infrastructure once in `Experimenter.study_framework`: configure persistent cache exports under `<cache-dir>/workflows/inference/` (seeding per-worker hardlink copies `cp -al` if concurrent JIT writes contend), overlay candidate checkouts via `PYTHONPATH="<candidate>/python:$PYTHONPATH"`, and record startup/warmup/window durations in `runtime/workflow/experiment_runbook.md` for accurate `estimated_seconds`.
2. Verify hardware cleanliness before and after every run: bind `CUDA_VISIBLE_DEVICES` strictly to leased GPU units with unique HTTP/NCCL/ZMQ ports, confirm zero foreign GPU processes via `nvidia-smi` before launch, poll `/health` readiness instead of fixed `sleep`, and terminate the entire worker process group (`sglang::scheduler`, `VLLM::EngineCore`, spawn children) before setting `resources_released: true`.
3. Match evaluation scale to risk: run a 5–20s 1-GPU standalone shape-locked kernel benchmark + `torch.testing.assert_close` check (`reference` status) before starting a full server for kernel edits; use single-concurrency short slices (`reference` status) when screening risky scheduler changes; and run full warm-server multi-concurrency evaluations (`valid` status) with `/flush_cache` between concurrencies for `#0`, promoted stages, and frontier syntheses.
4. Audit raw evaluator artifacts (`artifacts/*.json`) on every run: verify `error_request_count == 0`, compare total and mean generated output tokens against `#0` on matching seeds, check greedy token agreement at `temperature == 0`, and run task accuracy suites (such as GSM8K) whenever math order, caching, or speculation changes.

## Boundaries and Exceptions

Do not reuse a warm server instance across two conditions that require different launch-time engine flags, static memory fractions, or environment variables—restart cleanly when static server configuration changes. When diagnosing per-kernel eager timings requires temporarily disabling CUDA Graphs, record findings strictly as diagnostic notes or `reference` telemetry and re-enable CUDA Graphs before any candidate comparison.

## Examples and References

On a two-concurrency (`C=1` and `C=16`, 90s timed window + 30s grace each) SGLang evaluation where cold weight load + Triton JIT + CUDA Graph capture takes 210 seconds, cold-restarting per concurrency with unshared caches costs ~11 minutes per candidate; persisting `TRITON_CACHE_DIR` / `FLASHINFER_WORKSPACE_BASE` and running `C=1 -> POST /flush_cache -> C=16` on one warm server cuts wall-clock turnaround under 5 minutes while preventing cross-concurrency prefix-cache contamination. Meanwhile, checking mean output tokens in raw `profile_export_aiperf.json` immediately catches a buggy custom recurrent kernel whose silent NaN caused early stop-token emission and an illusory `2.4x` request rate.
