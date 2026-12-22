---
name: fast-screen-and-kl-verify
description: Screen candidate serving builds in 2 seconds for token-probability and KL consistency across flushed and prefix-cached states, apply short-plus-long context and SLA-first goodput evaluation rules, and abort trailing multi-minute traffic sweeps early without statistical false rejections.
---

# Two-Second KL and State Parity Gates, Multi-Context Screening, and Early Stopping

Use `scripts/fast_eval_gates.py` right after `hot-reload-live-server` (or a trimmed-bucket screening boot) and during long traffic sweeps so broken state reuse, low-precision logit drift, and clear throughput regressions get caught in seconds rather than burning 20 minutes of multi-device time.

## 1. Separate batch-invariance noise from state-reuse bugs in 2 seconds

Task accuracy suites such as `GSM8K` are insensitive to a handful of corrupted tokens and take minutes to run; teacher-forced logprob and `k3` KL checks (`exp(logr) - 1 - logr`) catch state bugs in `~2 s`. Two independent conditions govern whether prefill and decode (or baseline and candidate) match:

1. Condition 1 (operator batch-invariance): a token's output must not drift excessively when GEMM tile sizes, attention splits, or collective trees switch between `M=N` prefill/verify batches and `M=1` decode steps. Note MoE discrete amplification: Top-K routing over near-tied gate scores turns a `1e-5` gate GEMM tile difference into a flipped expert selection and a `0.1+` KL spike on individual tokens even when every expert kernel is sound. Do not apply dense-model `1e-4` KL cutoffs blindly to production MoE numerics; self-calibrate against the unmodified `#0` binary's single-vs-batched concurrency noise floor (`calibrate`).
2. Condition 2 (functional state equivalence): decode or restored prefix state at position `t` must compute the exact same function as a fresh recomputed prefill (identical KV blocks, Mamba/KDA/GDN conv and recurrent checkpoints, and SWA eviction windows). Float noise never picks a code path: if `--cache-mode flush` passes cleanly while `--cache-mode prefill_hit` diverges, the fault is 100% in prefix/state restoration rather than kernel arithmetic.

Speculative decoding rule (`DFlash2`, `DSpine2`, `EAGLE`, `MTP`): block verification runs `M = block_size` target tokens per step instead of `M = 1`, so deterministic greedy token hashes can legitimately flip at near-tie positions relative to a non-speculative baseline. Never auto-reject speculative decoding on a greedy hash mismatch alone; verify lossless target distribution alignment via `--mode kernel` (`mean_dp`, `p95_dp`, `k3_kl_max`) plus reference accuracy gates (`NIAH`, `GSM8K`, or `GPQA`).

## 2. Two-second fidelity gate and anytime-valid stream early stopping

```bash
GATE_SCRIPT="<session>/runtime/skills/skills/fast-screen-and-kl-verify/scripts/fast_eval_gates.py"

# 1) Once on unmodified #0 server: lock short+long prompt golden IDs & concurrency noise floor (~3s)
python3 "$GATE_SCRIPT" calibrate --engine sglang --url http://127.0.0.1:30000 \
  --model-path "$MODEL_PATH" --prompt-lengths 128,1024,4096 \
  --out /path/to/shared/golden_ref.json

# 2) Screen every candidate in ~2s before starting traffic benchmarks:
#    Use --mode exact for scheduler/routing/host edits; --mode kernel for low-precision/speculative edits
python3 "$GATE_SCRIPT" verify --engine sglang --url http://127.0.0.1:30000 \
  --golden /path/to/shared/golden_ref.json --mode kernel --cache-mode flush

#    Also probe --cache-mode prefill_hit whenever touching RadixCache, KDA/GDN/Mamba state, or speculative KV:
python3 "$GATE_SCRIPT" verify --engine sglang --url http://127.0.0.1:30000 \
  --golden /path/to/shared/golden_ref.json --mode kernel --cache-mode prefill_hit

# 3) Mid-benchmark paired early stopping (Ville's inequality BettingConfidenceSequence):
python3 "$GATE_SCRIPT" check-stream \
  --candidate "191.2,193.0,190.4,192.1,191.6" \
  --reference "242.5,243.1,241.8,242.9,242.2" \
  --horizon 12 --min-gain-ratio 1.0 --alpha 0.05
# Exit code 2 (verdict == "ABORT_LOSER") -> terminate trailing run immediately and free accelerators!
```

## 3. Multi-context L2 screening and SLA-first goodput discipline

1. Cover both short and long input contexts in screening probes (for example `1k` and `8k-16k`, or the task's short and long buckets) with enough generated tokens to reach steady-state decode and cross any sliding-window boundary. Never select or prune a candidate from a single short-context probe alone.
2. Flush prefix caches (`POST /flush_cache` on SGLang, `POST /reset_prefix_cache` on vLLM) before every concurrency and context-length sweep so prior trials never leak cache hits into the next measurement.
3. Apply SLA / goodput gates before raw peak throughput: retain and formally test a candidate (such as an admission cap or speculative block width) that brings TTFT and TPOT inside the binding SLA even if its unconstrained concurrency or raw peak tok/s is lower than a parent that violates the SLA.
4. Keep fast screens (`status="reference"`) strictly separate from final promotions (`status="valid"`): confirm every winning configuration on a clean cached server start running 100% of `#0`'s workload with zero failed or truncated requests.

## Engine and platform notes

- Works identically across NVIDIA CUDA, AMD ROCm, MetaX MACA, Huawei Ascend NPU, and CPU servers exposing SGLang (`/generate` + `/flush_cache`) or vLLM (`/v1/completions` with `return_tokens_as_token_ids` + `/reset_prefix_cache`).
- When chasing a subtle state-restoration bug that hides beneath floating-point batch noise, boot a diagnostic check with `--enable-deterministic-inference` (expecting `k3_kl_max < 1e-9` on batch-invariant paths), then switch back to production numerics for throughput measurement.

## Attribution

Adapted from Apache-2.0 KL consistency diagnostics, multi-regime serving gates, and anytime-valid sequential testing in `sgl-project/sglang` (`kl-consistency-test`), `Truth-Ke/InferRSI-Serving` (`serving-optimization`), `InferMatrixLab/InferRSI` (`inference-benchmark-design`), and `OpenRSI-Foundation/OpenRSI-AI-Infra-Bench`.
