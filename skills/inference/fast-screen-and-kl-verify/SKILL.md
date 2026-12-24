---
name: fast-screen-and-kl-verify
description: Screen candidate serving builds in 2 seconds for token-probability and KL consistency across flushed and prefix-cached states, eliminate non-improving variants early via anytime-valid confidence sequences, and decouple remote SSH multi-stage benchmarks inside detached tmux or setsid sessions.
---

# Two-Second KL Parity Gates, Progressive Fast Screening, and Detached Remote `tmux` Execution

Use `scripts/fast_eval_gates.py` alongside `replay-layer-in-seconds` and `hot-reload-live-server` so candidate verification runs in seconds rather than multi-minute cold restarts, and host remote SSH multi-stage benchmarks inside detached `tmux` or `setsid` sessions decoupled from local polling.

## 1. Separate batch-invariance noise from state-reuse bugs in 2 seconds

Task accuracy suites such as `GSM8K` are insensitive to a handful of corrupted tokens and take minutes to run; teacher-forced logprob and `k3` KL checks (`exp(logr) - 1 - logr`) catch state bugs in `~2 s`. Two independent conditions govern whether prefill and decode (or baseline and candidate) match:

1. Condition 1 (operator batch-invariance): a token's output must not drift excessively when GEMM tile sizes, attention splits, or collective trees switch between `M=N` prefill/verify batches and `M = 1` decode steps. Note MoE discrete amplification: Top-K routing over near-tied gate scores turns a `1e-5` gate GEMM tile difference into a flipped expert selection and a `0.1+` KL spike on individual tokens even when every expert kernel is sound. Do not apply dense-model `1e-4` KL cutoffs blindly to production MoE numerics; self-calibrate against the unmodified `#0` binary's single-vs-batched concurrency noise floor (`calibrate`).
2. Condition 2 (functional state equivalence): decode or restored prefix state at position `t` must compute the exact same function as a fresh recomputed prefill (identical KV blocks, Mamba/KDA/GDN conv and recurrent checkpoints, and SWA eviction windows). Float noise never picks a code path: if `--cache-mode flush` passes cleanly while `--cache-mode prefill_hit` diverges, the fault is 100% in prefix/state restoration rather than kernel arithmetic.

Speculative decoding rule (`DFlash2`, `DSpine2`, `EAGLE`, `MTP`, `NextN`): block verification runs `M = block_size` target tokens per step instead of `M = 1`, so deterministic greedy token hashes can legitimately flip at near-tie positions relative to a non-speculative baseline. Never auto-reject speculative decoding on a greedy hash mismatch alone; verify lossless target distribution alignment via `--mode kernel` (`mean_dp`, `p95_dp`, `k3_kl_max`) plus reference accuracy gates (`NIAH`, `GSM8K`, or `GPQA`).

## 2. Two-second fidelity gate and anytime-valid early-stopping screen

```bash
GATE_SCRIPT="<session>/runtime/skills/skills/fast-screen-and-kl-verify/scripts/fast_eval_gates.py"

# 1) Once on unmodified #0 server: lock short+long prompt golden IDs & concurrency noise floor (~3s)
python3 "$GATE_SCRIPT" calibrate --engine sglang --url http://127.0.0.1:30000 \
  --model-path "$MODEL_PATH" --prompt-lengths 128,1024,4096 \
  --out /path/to/shared/golden_ref.json

# 2) Screen every hot-reloaded candidate in ~2s before sending benchmark traffic:
#    Use --mode exact for scheduler/routing/host edits; --mode kernel for low-precision/speculative edits
python3 "$GATE_SCRIPT" verify --engine sglang --url http://127.0.0.1:30000 \
  --golden /path/to/shared/golden_ref.json --mode kernel --cache-mode flush

#    Also probe --cache-mode prefill_hit whenever touching RadixCache, KDA/GDN/Mamba state, or speculative KV:
python3 "$GATE_SCRIPT" verify --engine sglang --url http://127.0.0.1:30000 \
  --golden /path/to/shared/golden_ref.json --mode kernel --cache-mode prefill_hit

# 3) Stream 5s steady-state throughput/TPOT blocks and abort non-improving candidates early:
python3 "$GATE_SCRIPT" check-stream \
  --candidate "191.2,193.0,190.4,192.1,191.6" \
  --reference "242.5,243.1,241.8,242.9,242.2" \
  --horizon 12 --min-gain-ratio 1.0 --alpha 0.05
# Exit code 2 (verdict == "ABORT_LOSER") -> stop client immediately, hot-rollback server, and free cards!
```

## 3. Decouple remote SSH multi-stage runs in native `tmux` / `setsid` sessions

Direct `ssh host "run_eval.sh"` pipes die with `rc=255` whenever local Wi-Fi, VPN, or SSH multiplex sockets blip mid-sweep. Run remote multi-stage drivers inside a detached named `tmux` (or `setsid`) session that writes an atomic `status.json`, and let your local tracker poll and reconnect on `rc=255`:

```bash
# 1) Launch detached on remote host (atomic status.json + run.log survives any SSH drop):
ssh -o BatchMode=yes user@gpu-head "mkdir -p /tmp/frsi_node7 && rm -f /tmp/frsi_node7/status.json && \
  tmux new-session -d -s frsi-node7 'bash -c \"trap '\''rc=\$?; printf \"{\\\"state\\\":\\\"done\\\",\\\"rc\\\":%d}\\n\" \$rc > /tmp/frsi_node7/status.json.tmp && mv -f /tmp/frsi_node7/status.json.tmp /tmp/frsi_node7/status.json'\'' EXIT; \
  echo \$\$ > /tmp/frsi_node7/pid; /path/to/run_screen.sh --workspace /path/to/ws7 > /tmp/frsi_node7/run.log 2>&1\"'"

# 2) Local polling loop ignores transient ssh rc=255 blips and reads status.json on reconnect:
while true; do
  st="$(ssh -o ConnectTimeout=8 user@gpu-head 'cat /tmp/frsi_node7/status.json 2>/dev/null' || true)"
  [[ "$st" == *'"state":"done"'* ]] && break
  sleep 5
done

# 3) Pass explicit remote tmux + process-group teardown as `track_experiment`'s `cleanup_command`
#    (scoped to the per-trial driver/client so healthy resident warm servers stay alive):
# ssh -o BatchMode=yes user@gpu-head 'tmux kill-session -t frsi-node7 2>/dev/null || true'
```

## 4. Reference-baseline alignment, multi-context screening, and SLA-first goodput

1. Anchor every fast-screen condition on `#0` under an identical condition key: whenever you introduce a reduced-request or steady-state `status="reference"` screen condition, run that exact screen once on `#0` (`record_baseline_reference_measurements`) and reuse the identical condition name across all candidates.
2. Cover both short and long input contexts in multi-stage screens with enough generated tokens to reach steady-state decode and cross any sliding-window boundary, and flush prefix caches (`POST /flush_cache` on SGLang, `POST /reset_prefix_cache` on vLLM) before every concurrency and context sweep.
3. Pre-capture active device-graph batch buckets during server warmup before starting timed traffic so lazy mid-benchmark graph capture never injects multi-second spikes into steady-state TPOT/TTFT windows.
4. Apply SLA / goodput gates before raw peak throughput, keep reduced-workload fast screens (`status="reference"`) separate from full-workload promotions (`status="valid"`, running 100% of `#0`'s workload with zero failed or truncated requests), and choose `valid` execution mode by physical compatibility rather than forcing blanket cold restarts: when a `screen` winner needs zero code edits (`queue_full_directly=true`), flush KV, prefix-cache, and recurrent state and run the full `valid` sweep directly via `execution_mode="warm_reuse"`; when launch flags and static buffer topologies are unchanged and `ProcessStateGuard` (`state_drift == []` with zero weight-pointer, stream, or precision drift, `dead_symbols == []`, and non-empty recaptured device graphs) plus dual-state (`flush` and `prefill_hit`) KL parity checks pass cleanly, run the full `valid` sweep directly via `execution_mode="hot_reload"`; use `execution_mode="cold_start"` cached restart only when `cold_restart_required: true` triggers, after multi-swap allocator fragmentation warnings or sticky device faults, or when launch topology, communicator groups, non-resizable static pools, or `torch.compile` FX-inlined subgraphs changed.

## Engine and platform notes

- Works identically across NVIDIA CUDA, AMD ROCm, MetaX MACA, Huawei Ascend NPU, and CPU servers exposing SGLang (`/generate` + `/flush_cache`) or vLLM (`/v1/completions` with `return_tokens_as_token_ids` + `/reset_prefix_cache`).
- When chasing a subtle state-restoration bug that hides beneath floating-point batch noise, boot a diagnostic check with `--enable-deterministic-inference` (expecting `k3_kl_max < 1e-9` on batch-invariant paths), then switch back to production numerics for throughput measurement.

## Attribution

Adapted from Apache-2.0 KL consistency diagnostics, multi-regime serving gates, and anytime-valid sequential testing in `sgl-project/sglang` (`kl-consistency-test`), `Truth-Ke/InferRSI-Serving` (`serving-optimization`), `InferMatrixLab/InferRSI` (`inference-benchmark-design`), and `OpenRSI-Foundation/OpenRSI-AI-Infra-Bench`.
