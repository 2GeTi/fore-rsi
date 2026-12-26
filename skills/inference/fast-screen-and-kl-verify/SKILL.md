---
name: fast-screen-and-kl-verify
description: Verify SGLang or vLLM numerical fidelity in 2 seconds across flushed and prefix-cached states using greedy token parity, teacher-forced probability drift, and k3 KL divergence, abort clear benchmark losers early with anytime-valid confidence sequences, and run remote SSH sweeps inside detached tmux sessions.
---

# Two-Second KL Parity Gates, Sequential Early Stopping, and Detached `tmux` Runs

Resolve `scripts/fast_eval_gates.py` relative to this `SKILL.md` directory. All subcommands run on Python 3.10+ with zero third-party packages.

## 1. Two independent parity conditions: batch invariance vs state equivalence

End-to-end QA benchmarks (`GSM8K`, `GPQA`) take minutes and tolerate localized token corruption. Teacher-forced logprobs and `k3` KL divergence (`exp(logr) - 1 - logr`) isolate numerical and state bugs in ~2 seconds across two orthogonal dimensions:

1. Operator batch invariance: outputs drift slightly when GEMM tile sizes, attention splits, or reduction trees switch between `M = N` prefill/verify batches and `M = 1` decode steps. On MoE models, Top-K routing over near-tied gate scores amplifies a `1e-5` tile difference into a flipped expert selection (`0.1+` single-token KL spike) even when every kernel is sound. Always self-calibrate tolerances (`calibrate`) against the unmodified baseline binary's single-vs-batched concurrency noise floor rather than hardcoding dense `1e-4` cutoffs.
2. Functional state equivalence: decode or restored prefix state at position `t` must compute the exact same function as fresh prefill (KV pages, Mamba/KDA/GDN conv and recurrent states, and sliding-window eviction bounds). Floating-point noise never selects a wrong cache block.

| `--cache-mode flush` | `--cache-mode prefill_hit` | Diagnosis |
| --- | --- | --- |
| Pass | Pass | Both kernel arithmetic and prefix/state restoration are consistent |
| Pass | Fail | Prefix cache (`RadixCache`), recurrent/conv state snapshot, or SWA restore bug |
| Fail (`--mode exact`) | Any | Non-lossless drift in host, scheduler, routing, or cache logic |
| Greedy flip, `verify --mode kernel` Pass | Pass | Benign floating-point or speculative `M = block_size` near-tie flip; confirm on reference accuracy task |

When chasing a subtle state bug masked by batch floating-point noise, run a diagnostic pass with `--enable-deterministic-inference` (expecting `k3_kl_max < 1e-9` on batch-invariant paths), then restore production flags before timing throughput.

## 2. Calibrate baseline once, verify candidates in 2 s, and stop losers early

```bash
# 1) Lock short+long prompt golden token IDs and single-vs-batched noise floor on unmodified baseline (~3 s)
python3 scripts/fast_eval_gates.py calibrate --engine sglang --url http://127.0.0.1:30000 \
  --model-path "$MODEL_PATH" --prompt-lengths 128,1024,4096 \
  --out runs/golden_ref.json

# 2) Screen candidate server in ~2 s (--mode exact for scheduler/host/cache edits; --mode kernel for kernels/speculative)
python3 scripts/fast_eval_gates.py verify --engine sglang --url http://127.0.0.1:30000 \
  --golden runs/golden_ref.json --mode kernel --cache-mode flush

#    Probe prefix/recurrent state restoration whenever touching KV cache, RadixCache, KDA/GDN/Mamba, or speculative draft KV:
python3 scripts/fast_eval_gates.py verify --engine sglang --url http://127.0.0.1:30000 \
  --golden runs/golden_ref.json --mode kernel --cache-mode prefill_hit

# 3) Compare paired steady-state throughput or latency blocks via Ville's inequality confidence sequences:
python3 scripts/fast_eval_gates.py check-stream \
  --candidate "191.2,193.0,190.4,192.1,191.6" \
  --reference "242.5,243.1,241.8,242.9,242.2" \
  --horizon 12 --min-gain-ratio 1.0 --alpha 0.05
# Exit code 2 (verdict == "ABORT_LOSER"): stop benchmark traffic early and roll back candidate
```

Before timed sweeps, pre-capture target device-graph batch buckets during warmup and flush prefix caches (`POST /flush_cache` on SGLang, `POST /reset_prefix_cache` on vLLM) between concurrency or context points. Cover at least one short and one long input context, and apply TTFT/TPOT SLA gates before ranking output throughput.

## 3. Decouple remote SSH sweeps inside detached `tmux` sessions

Foreground `ssh host "run_bench.sh"` pipes abort with `rc=255` on transient network or multiplex drops. Launch remote sweeps inside a detached `tmux` (or `setsid`) session that writes an atomic `status.json` on exit, and poll `status.json` across reconnects:

```bash
ssh -o BatchMode=yes user@gpu-host "mkdir -p /tmp/eval_run && rm -f /tmp/eval_run/status.json && \
  tmux new-session -d -s eval-run 'bash -c \"trap '\''rc=\$?; printf \"{\\\"state\\\":\\\"done\\\",\\\"rc\\\":%d}\\n\" \$rc > /tmp/eval_run/status.json.tmp && mv -f /tmp/eval_run/status.json.tmp /tmp/eval_run/status.json'\'' EXIT; \
  echo \$\$ > /tmp/eval_run/pid; /path/to/run_bench.sh > /tmp/eval_run/run.log 2>&1\"'"

while true; do
  st="$(ssh -o ConnectTimeout=8 user@gpu-host 'cat /tmp/eval_run/status.json 2>/dev/null' || true)"
  [[ "$st" == *'"state":"done"'* ]] && break
  sleep 5
done
```

Scope per-run teardown strictly to the benchmark client session (`tmux kill-session -t eval-run`) so healthy resident warm servers stay alive across trials.

## Attribution

Adapted from Apache-2.0 KL consistency diagnostics, multi-regime SLA serving gates, and anytime-valid sequential testing in `sgl-project/sglang` (`kl-consistency-test`), `Truth-Ke/InferRSI-Serving` (`serving-optimization`), and `InferMatrixLab/InferRSI`.
