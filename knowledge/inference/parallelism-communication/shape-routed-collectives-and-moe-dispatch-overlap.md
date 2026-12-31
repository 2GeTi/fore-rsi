<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Payload-Routed P2P Collectives and Non-Cooperative Dual-Stream MoE Overlap Hide Multi-GPU Latency

Routing small decode tensor-parallel or head-island collectives through multi-hop ring kernels pays tens of microseconds of barrier overhead, while oversubscribing cross-GPU P2P push blocks, starving batched RDMA doorbells, or running synchronous AllToAll expert dispatch stalls GPU matrix engines across dozens of layers per token step. Combining payload-routed P2P IPC collectives that cap cross-GPU non-temporal push CTAs separately from wide local cached reductions with non-cooperative single-pass dual-stream MoE overlap, immediate or warp-batched IBGDA doorbells, single-reader counter zero-fill, and tiered graph-pool lifetime management removes up to 80% of exposed multi-GPU communication time.

## Background and Motivation

Multi-GPU LLM inference executes 60 to 120 tensor-parallel (TP), head-island, or expert-parallel (EP) communication steps inside every speculative decode cycle. Three physical bottlenecks govern communication latency and compute overlap once single-GPU kernels are tuned:

- Small-payload ring vs P2P snoop limits: ring collectives spend 18 to 35 $\mu$s in $2(R - 1)$ hops at $S \le 128\text{ KiB}$ [3, 4], whereas scaling remote P2P push CTAs to 32+ on multi-hundred-kilobyte island commits floods cross-die coherence directories.
- Exposed EP drains and doorbell starvation: across 47 MoE calls per speculative cycle (42 target layers plus 5 draft steps [1, 2]), leaving `cudaLaunchAttributeCooperative` active drains concurrent streams, batching RDMA doorbells by 4 starves sparse peers, and oversized communication grids steal GEMM CUs.
- Cross-stream graph memory-pool hazards: unrecorded cross-stream metadata corrupts 0.37 MiB per-token quantization scales (`0x3e7f302e` float garbage), whereas calling `record_stream` on 91.125 MiB receive activation slabs across 42 layers leaks 3.65 GiB of HBM per rank.

## Applicability

Deploy $\alpha$-$\beta$ payload-routed P2P IPC collectives [3] with decoupled remote-push versus local-pull CTA caps on intra-node peer-mapped GPU islands ($R \in \{2, 4, 8\}$), paired with non-cooperative dual-stream pre-quantized EP AllToAll overlap [1, 2] across intra-node and multi-node RDMA clusters:

```text
Intra-Island / TP P2P Collectives (per-rank payload S)
  |-- S <= 4 KiB              --> 1-CTA inline P2P push+pull (0 cross-CTA arrival atomics)
  |-- 4 KiB < S < 192 KiB     --> 8-CTA inline P2P push+pull (or 2-stage RS+AG up to ~2 MiB)
  |-- 192 KiB <= S < 384 KiB  --> 8-CTA non-temporal remote push + (N_CU/4 = 26) local pull
  +-- S >= 384 KiB            --> 8-CTA non-temporal remote push + (N_CU/2 = 52) local pull

MoE Dual-Stream EP Layer (47 layers/cycle: 42 verify + 5 draft)
  |-- Main Stream (>= 53% CUs)--> Stage-1 shared expert (|| dispatch) -> Routed GEMMs -> Stage-2 shared (|| combine)
  +-- Comm Stream (<= 47% CUs)--> Non-coop 37/49-CTA INT8/FP8 dispatch (immediate doorbell + buffers[0] 0-fill)
                                  + 18-CTA lossless zero-copy combine_send (warp-batched WQE, async flag drain)
```

### Three-Tier Cross-Platform Applicability Scope

- Tier 1 universal core: $\alpha$-$\beta$ P2P crossovers [3], decoupled 8-CTA remote-push vs wide local-pull CTAs, `__threadfence_system()` flag ordering, 1-CTA/expert receive rows, non-cooperative `comm_stream` CU caps, immediate/warp-batched IBGDA doorbells, reader-asymmetric dispatch-count zeroing, lossless BF16 zero-copy combine, and tiered graph-pool tracking hold across CUDA, ROCm, MACA, SGLang, vLLM, and TensorRT-LLM.
- Tier 2 recalibrated parameters: probe peer bandwidth $\text{BW}_{\text{peer}}$ and barrier latency $\alpha_{\text{ipc}}$ for the 4 KiB, 192 KiB, and 384 KiB per-rank CTA cutoffs (1, 8, 8+26, and 8+52 CTAs on 104-CU GPUs), compute-unit count $N_{\text{CU}}$ for the $\le 0.47 \, N_{\text{CU}}$ `comm_stream` ceiling, cacheline width (64 B vs 128 B), and phase-constant low-latency buffer strides of 72 verify and 16 draft rows.
- Tier 3 transport and loader specifics: strip spurious `cudaLaunchAttributeCooperative = 1` flags from 1-stage RDMA kernels, and allocate `num_rc_per_pe >= E_local` exclusive RC Queue Pairs when removing warp QP locks. Key prebuilt C++ shared objects by `.cuh.sha256` content digests to avoid multi-rank compile-lock stalls, and use copy-in IPC buffers during hot graph recapture.

## Principles and Analysis

### $\alpha$-$\beta$ P2P AllReduce Crossover and Snoop-Free Split Push-Pull Scaling

Across $R$ peer-mapped GPUs with unidirectional peer bandwidth $\text{BW}_{\text{peer}}$, IPC flag latency $\alpha_{\text{ipc}}$, and ring startup latency $\alpha_{\text{ring}} \gg 2 \alpha_{\text{ipc}}$ [3, 4]:

$$
T_{\text{1s}}(S) = \alpha_{\text{ipc}} + \frac{(R - 1) S}{\text{BW}_{\text{peer}}}, \qquad T_{\text{2s}}(S) = 2 \alpha_{\text{ipc}} + \frac{2 (R - 1) S}{R \, \text{BW}_{\text{peer}}}, \qquad S_1^\star = \frac{R}{(R - 1)(R - 2)} \, \alpha_{\text{ipc}} \, \text{BW}_{\text{peer}}
$$

For $R = 2$, $(R - 1) = 2(R - 1)/R = 1$, so 1-stage IPC moves identical byte volume in half the barriers and strictly dominates 2-stage IPC. Within a direct 4-GPU P2P island ($R = 4$), CTA topology itself routes across three payload regimes keyed by per-rank payload size $S_{\text{rank}}$ (identical thresholds for both 4-way gather and 4-way reduce-scatter):

- Micro payloads up to 4 KiB per rank: for $S_{\text{rank}} \le 4\text{ KiB}$ (at most 256 128-bit words, such as sharded `topk1` partial-key gathers), a 1-CTA inline push-pull kernel removes cross-CTA arrival atomics (`gridDim.x == 1`), and omitting optional slot-ring index inputs disables per-rank slot-ring writes and extra fences.
- Medium payloads from 4 KiB to 192 KiB per rank: for $4\text{ KiB} < S_{\text{rank}} < 192\text{ KiB}$ (under 12,288 128-bit words, covering 5-step draft and low-batch verify), an 8-CTA inline push-pull kernel tracks arrivals in one 64-byte L2-cached local sync-state cache line and reserves extended mailbox slots via `atomicAdd < 64` before clearing counters so bursts above 64 pulls or 512 slots fall back safely.
- Large payloads at or above 192 KiB per rank: cap cross-GPU non-temporal push strictly at 8 CTAs to prevent coherence-snoop thrashing, while fanning pure-local cached receive-ring gather or rank-ordered 0-ULP reduction across $N_{\text{CU}} / 4$ (26 CTAs) for $192\text{ KiB} \le S_{\text{rank}} < 384\text{ KiB}$ and $N_{\text{CU}} / 2$ (52 CTAs) for $S_{\text{rank}} \ge 384\text{ KiB}$ (24,576+ 128-bit words), producing the exact 1 / 8 / 8+26 / 8+52 CTA schedule under `__threadfence_system()` visibility. Pair this C++ island communicator with 416-CTA 128-bit `uint4` vectorized Layer-0 remote state commits (holding all 18 kernels at 103 VGPRs or fewer with zero spill) and `.cuh.sha256` content-hashed prebuilt shared-object caching (2.65 ms warm open versus 228 s 8-rank compile-lock serialization).

### Non-Cooperative Dual-Stream CU Budgets, Immediate IBGDA Doorbells, and Lossless Zero-Copy Combine

Pre-quantizing activations to 128-channel INT8 or FP8 prior to dispatch cuts wire bytes by 48.4% ($1.03125 d$ versus $2 d$ bytes/token) [1, 2]. Overlapping `comm_stream` transfers behind two-stage shared-expert MLPs across all 47 MoE calls per speculative cycle (42 target layers plus 5 draft steps) yields per-layer latency:

$$
T_{\text{MoE}} = \max\!\big(T_{\text{dispatch}}^{\text{INT8/FP8}},\, T_{\text{shared,stage1}}\big) + T_{\text{routed}}(M k) + \max\!\big(T_{\text{combine}}^{\text{BF16}},\, T_{\text{shared,stage2}}\big) + \tau_{\text{event}}
$$

Removing `cudaLaunchAttributeCooperative` enables true dual-stream concurrency when adaptive single-pass send grids keep `comm_stream` at or below $0.47 \, N_{\text{CU}}$ during normal decode ($M \le 48$) so at least 53% of chip CUs serve main-stream shared-expert GEMMs. Concretely, dispatch scales across 37 CTAs at $M \le 36$, 49 CTAs at $M \in [37, 48]$, and 73 CTAs at $M \in [49, 72]$, paired with 18 combine-send CTAs. Three verified failure boundaries lock this design envelope tightly:

- Lossy combine compression breaks zero-copy first-packet injection: compressing combine payloads with 32-channel group INT8 quantization cuts wire bytes by 46.9% (8,192 B to 4,352 B), yet destroys `zero_copy=True` direct GEMM-to-RDMA injection and halves receive loads from 128-bit to 64-bit, spiking flushed `k3_kl_max` to 14.20 and regressing concurrency-32 throughput by -3.55% (`1.66×` down to `1.60×` vs `#0`).
- Oversubscribing `comm_stream` to 72 or 96 CTAs steals GEMM CUs: even after repairing 96-CTA rank-major fence and row-order bugs, expanding lock-free per-expert dispatch and combine-send to 72 CTAs (69.2% of 104 CUs) alongside 2-D multi-block `combine_recv_fused` regresses every concurrency tier relative to lean 37/49-CTA dual-stream overlap (`1.67× / 1.59× / 1.76×` vs `1.68× / 1.60× / 1.77×` over `#0`).
- Front-loading stage-2 shared-expert `down_proj` (12.5 MiB weights/layer) into dispatch or splitting $M \ge 12$ routed projections into two serial 9+9 halves adds 84 launches per step and contends with 1.41 to 1.52 TB/s HBM weight reads, dropping batch-8 decode throughput by -9.3% (`0.91×` vs baseline).

On the RDMA wire path, default `kNumRequestInBatch = 4` doorbell batching stalls 90.9% to 99.8% of active remote channels during low-batch decode because most peer queues carry fewer than 4 tokens. Pre-counting routed tokens in `dispatch_unified` with hardware `__syncthreads()` instead of a 15-warp shared-memory spinlock and issuing immediate per-packet IBGDA doorbells eliminates tail starvation. In `combine_send`, reserving all lossless BF16 zero-copy RDMA Write WQEs plus the trailing atomic completion flag WQE in one warp collective per exclusive RC QP (`num_rc_per_pe >= E_local`) and ringing a single lock-free BlueFlame doorbell cuts global atomics by 78.9% to 85.6% and fences by 25.1% to 57.1%.

### Reader-Asymmetric `buffers[0]` Counter Zeroing and Tiered $O(1)$ Graph-Pool Reuse

Keeping one CTA per local expert in dispatch receive preserves bit-deterministic token arrival order into Grouped GEMM, whereas cross-CTA `atomicAdd` row packing reorders tokens non-deterministically and spikes dual-state `k3_kl_max` to 11.40 / 28.68 while collapsing GSM8K to 93.33%. Because `dispatch_recv` is the sole reader of the `buffers[0]` dispatch-count flag array, zeroing that slot in place right after the acquire load eliminates single-block serial cleanup in combine-send and 288-warp global flag-clean spin contention across 47 layers per cycle. By contrast, `buffers[1]` is read concurrently across dual streams, so its reset stays in the next layer's `dispatch_unified` to maintain zero-race isolation. Draining the combine flag buffer asynchronously on `comm_stream` and joining pending flag drains idempotently before closing CUDA Graph capture removes the remaining 47 foreground clean launches while locking dual-state `k3_kl_max = 3.3503`.

For cross-stream CUDA Graph memory pools, calling `record_stream(comm_stream)` strictly on small 0.37 MiB metadata and scale tensors prevents mid-flight aliasing. Holding C++ strong references on large 91.125 MiB receive activation slabs until the communication completion event fires without stream recording allows all 42 layers to reuse a single slab, saving 3.65 GiB of HBM per GPU.

## Method and Implementation

Upstream module and CUDA kernel coordinates appear in [code_refs.md](./shape-routed-collectives-and-moe-dispatch-overlap/code_refs.md). The companion module [collectives_and_overlap.py](./shape-routed-collectives-and-moe-dispatch-overlap/collectives_and_overlap.py) and sub-second probe [verify_probe.py](./shape-routed-collectives-and-moe-dispatch-overlap/verify_probe.py) model $\alpha$-$\beta$ AllReduce protocol routing, 3-regime snoop-free P2P island CTA sizing, non-cooperative 37/49/73 dual-stream CU partitioning versus 72-CTA oversubscription, single-reader 47-call counter zero-fill, and tiered $O(1)$ graph-pool HBM reuse:

```python
from __future__ import annotations

from typing import Literal

AllReduceProtocol = Literal["ipc_1stage", "ipc_2stage", "ring_or_switch"]


def plan_p2p_island_push_pull_ctas(
    payload_bytes_per_rank: int,
    *,
    total_cus: int = 104,
) -> tuple[int, int]:
    """Return `(remote_push_ctas, local_pull_ctas)` matching `1 / 8 / 8+26 / 8+52` snoop-free regimes."""
    if payload_bytes_per_rank <= 4096:
        return 1, 1  # <= 4 KiB/rank: 1-CTA inline push+pull, zero cross-CTA arrival atomics
    if payload_bytes_per_rank < 192 * 1024:
        return 8, 8  # 4..192 KiB/rank: 8-CTA inline push+pull
    # >= 192 KiB/rank: cap cross-GPU non-temporal push at 8 CTAs; scale local pull to N_CU/4 or N_CU/2
    local_ctas = (total_cus // 2) if payload_bytes_per_rank >= 384 * 1024 else (total_cus // 4)
    return 8, max(8, local_ctas)


def plan_noncoop_dispatch_ctas_and_shared_overlap(
    num_tokens_m: int,
    *,
    total_cus: int = 104,
    force_constant_72_ctas: bool = False,
) -> tuple[int, int]:
    """Return `(comm_stream_ctas, remaining_main_stream_cus)` for single-pass non-coop dispatch."""
    if force_constant_72_ctas:
        return 72, total_cus - 72
    if num_tokens_m <= 36:
        comm_ctas = 37
    elif num_tokens_m <= 48:
        comm_ctas = 49
    else:
        comm_ctas = 73
    return comm_ctas, total_cus - comm_ctas
```

Run the standalone falsification probe in under 1 second:

```bash
python3 -B knowledge/inference/parallelism-communication/shape-routed-collectives-and-moe-dispatch-overlap/verify_probe.py
```

Expected output verifies 8-rank and TP=2 protocol routing, snoop-free 8-push plus 26-to-52-pull scaling, dual-stream CU budgeting across 47 MoE layers per cycle, and 3.65 GiB tiered graph-pool HBM savings:

```text
Shape-routed P2P collectives & non-cooperative dual-stream MoE overlap probe passed
```

## Experimental Setup

Pre-quantized AllToAll overlap and `IBGDA` warp-specialized RDMA kernels were introduced in DeepSeek-V3 [1] and DeepEP [2], alongside 1-stage and 2-stage custom P2P IPC AllReduce in SGLang [3]. Three-regime snoop-free 4-GPU P2P island scaling (1, 8, 8+26, and 8+52 CTAs), vectorized Layer-0 remote state commits, `.cuh.sha256` extension caching, non-cooperative 37/49/73 single-pass dual-stream overlap, immediate and warp-batched IBGDA doorbells on exclusive RC QPs, reader-asymmetric `buffers[0]` dispatch-count zeroing across 47 MoE calls/cycle, phase-constant 72/16 low-latency buffer strides under a 12-request per-rank decode cap, and tiered stream-recording graph-pool management were validated on a 24x MetaX C500X (64 GiB, 104 CUs) MACA 1P2D serving cluster running SGLang. Two 8-GPU decode nodes ran TP16/EP16/DP16 across dual 4-GPU direct P2P islands and four 200 Gbps RoCEv2 NICs per node, serving W8A8 GLM-5.3-Flash (42 MoE layers) with 5-step NextN speculative decoding on 30-problem 5-shot GSM8K and 1,792 single-turn 3,072-input / 1,024-output requests.

## Results and Boundaries

Matching P2P CTA topology to per-rank payload size and keeping non-cooperative `comm_stream` RDMA kernels lossless, lean, and doorbell-immediate push interactive decode TPOT below 9 milliseconds while locking dual-state `k3_kl_max = 3.3503`:

| Multi-GPU Collective / EP Mechanism | Default or Uncalibrated Baseline | Calibrated Design | Verified Net Gain & Boundary |
| --- | --- | --- | --- |
| TP=8 P2P IPC AllReduce (64 KiB / 512 KiB) [3] | Ring 20..24 us [4]; TP=2 2-stage waste | 1-stage 3.6 us (-82%); 2-stage 9.0 us (-59%) | Exact $\alpha$-$\beta$ crossover; 1-stage dominates TP=2 |
| 3-regime 4-GPU P2P island (`1 / 8 / 8+26 / 8+52`) + `uint4` commit + `.cuh.sha256` | Fixed 8 CTAs, 32-bit remote commit, 228 s compile lock | 8 push + 26/52 local pull (`192/384 KiB/rank`) + 2.65 ms cached `.so` | c=32/64/128 `1.67× / 1.58× / 1.77×` vs `#0`; mean TPOT `-40.3% / -40.3% / -53.2%` vs `#0` (`-2.8%` at c=128); `k3_kl_max` 3.3503 |
| Lossless non-coop 37/49 dual-stream + immediate/batched IBGDA + `buffers[0]` 0-fill | Coop flag + `kNumRequestInBatch=4` + 94 clean kernels | 47 MoE calls/cycle overlapped, `buffers[0]` in-place reset, `buffers[1]` next-layer reset | c=32 `1.68×` (TPOT `-40.1%`), c=64 `1.60×` (TPOT `-39.7%`), c=128 `1.77×` (TPOT `-51.8%`) vs `#0`, dual-state `k3_kl_max` 3.3503 |
| Tiered `record_stream` (0.37 MiB) + C++ ref (91.1 MiB) | Unrecorded (`0x3e7f302e` scale fault) or full `record_stream` (+3.65 GiB) | Metadata recorded; receive activation slab held until comm event completes | 0 scale corruption, saves 3.65 GiB HBM/GPU across 42 layers |
| Lossy 32-ch INT8 combine compression (falsified) | Lossless BF16 `zero_copy=True` + 128-bit recv loads | Breaks `zero_copy` first-packet injection, halves recv to 64-bit | `flush k3_kl_max` 14.20; c=32 regresses -3.55% (`1.66×` down to `1.60×` vs `#0`, TPOT `-37.1%`) |
| 96-CTA rank-major RDMA + device fence + `atomicAdd` recv (falsified) | `__threadfence_system()` + 1-CTA/expert deterministic row order | Downgraded acquire fence + non-deterministic row packing | Dual-state `k3_kl_max` 11.40 / 28.68, GSM8K drops to 93.33% (28/30), accept collapses to 3.32..3.84 |
| Lock-free 72-CTA dispatch/combine + 2-D `combine_recv` (falsified) | 37/49 `comm_stream` + 1-D `combine_recv` | 72 CTAs (69.2% of 104 CUs) steal GEMM CUs; 2-D poll overhead | Regresses all 3 tiers vs lean dual-stream (`1.67× / 1.59× / 1.76×` vs `#0`; `k3_kl_max` 8.26 / 3.83) |

### Three-Tier Boundary Summary

- Tier 1 universal crossovers: reserve two-microbatch ping-pong [1] for $B_{\text{rank}} \ge 48$; at interactive decode ($B_{\text{rank}} \le 16$), overlap stage-1/2 shared experts across dispatch and combine with `comm_stream` below $0.5 \, N_{\text{CU}}$, `__threadfence_system()` flag polls, and 1-CTA/expert receive ordering.
- Tier 2 hardware recalibration: cap cross-GPU peer-write CTAs at the snoop-saturation ceiling (8 CTAs per 4-GPU island) while scaling local HBM pull CTAs to $N_{\text{CU}} / 4$..$N_{\text{CU}} / 2$, and bind 72/16 low-latency buffer strides to a 12-request per-rank decode cap.
- Tier 3 graph capture bounds: join any pending combine-flag drain idempotently on the main stream before `cudaStreamEndCapture` so trailing flag-drain kernels never orphan outside captured CUDA Graphs.

## Pitfalls and Troubleshooting

### Leaving `cudaLaunchAttributeCooperative` on Single-Stage Dual-Stream Kernels

Setting `cudaLaunchAttributeCooperative = 1` on dispatch or combine kernels that never invoke `this_grid().sync()` forces the GPU driver to drain all active compute blocks chip-wide before launch, silently turning a dual-stream overlap graph into 100% serial execution. Remove the cooperative attribute from all 1-stage communication kernels.

### Downgrading PCIe/RDMA Poll Fences to `__threadfence()` or Using `atomicAdd` Row Packing

Replacing `__threadfence_system()` with device-scope `__threadfence()` inside RDMA or cross-GPU P2P spin loops allows cached reads to observe stale payload lines written over PCIe. Packing dispatch-receive tokens across multiple CTAs per expert via `atomicAdd` likewise randomizes Grouped-GEMM accumulation order; both shortcuts spike 3-step KL above 11 and degrade multi-step speculative acceptance.

### Zeroing Dual-Stream `buffers[1]` In Place Instead of Sole-Reader `buffers[0]`

In-place zeroing of dispatch receive counts is race-free strictly on `buffers[0]`, where `dispatch_recv` is the unique consumer of each flag slot. Extending in-place zeroing naively to `buffers[1]` (which dual streams inspect concurrently across overlapping layers) introduces cross-stream flag races; keep that cleanup on the next layer's `dispatch_unified` and verify zero races under multi-rank skewed traffic.

### Oversubscribing `comm_stream` to 72 CTAs, Compressing Zero-Copy Combine, or Front-Loading Stage-2 Shared Experts

Expanding `comm_stream` to 72 CTAs on a 104-CU GPU leaves only 32 CUs for concurrent shared-expert GEMMs and wastes 78% to 94% of wavefronts spinning on empty draft slots, regressing all concurrencies even when memory fences and 1-CTA/expert ordering are fixed. Compressing combine outputs to 32-channel INT8 likewise sacrifices `zero_copy=True` direct RDMA injection and halves receive load width from 128-bit to 64-bit (-3.55% at concurrency 32, flushed `k3_kl_max` 14.20). Moving stage-2 shared-expert `down_proj` into the dispatch window saturates HBM bandwidth against incoming RDMA writes and leaves the combine wire window idle; keep `comm_stream` shape-adaptive (37 or 49 CTAs), retain lossless BF16 zero-copy combine, and split shared-expert stages 1 and 2 across dispatch and combine.

### Freezing Host Barrier Integers or Leaking Large Receive Slabs Across Graph Pools

Incrementing Python host barrier counters during graph capture deadlocks on the second replay [3], while calling `record_stream(comm_stream)` on 91.125 MiB receive activation slabs prevents pool reuse across layers (+3.65 GiB). Keep barrier counters in device IPC memory and restrict stream recording to sub-megabyte metadata tensors paired with C++ event-bounded strong references on large receive buffers.

## Related Work

Patarasuk and Yuan [4] proved bandwidth optimality of Ring AllReduce; SGLang and vLLM [3] introduced 1-stage and 2-stage P2P IPC AllReduce for small-batch LLM decode; and DeepSeek-V3 [1] and DeepEP [2] co-designed `IBGDA` low-latency RDMA AllToAll kernels with dual-stream overlap.

Within `knowledge/inference/`, pair dual-stream EP overlap with three-fence cross-island P2P mailbox visibility, reserve-before-clear extended admission rings, and symmetric `LowLatencyLayout` offset/capacity guards in [lockfree-island-mailboxes-symmetric-ep-guards-and-recurrent-state-bounds](./lockfree-island-mailboxes-symmetric-ep-guards-and-recurrent-state-bounds.md), BF16-parity fused quantization and Roofline-gated EPLB in [fused-grouped-gemm-and-online-expert-load-balancing](../moe-execution/fused-grouped-gemm-and-online-expert-load-balancing.md), drive multi-layer recurrent head-island commits from [chunked-linear-attention-and-hybrid-prefix-checkpoints](../attention-state/chunked-linear-attention-and-hybrid-prefix-checkpoints.md), align cross-stream graph memory pools with [workload-aligned-cuda-graph-bucketing-and-pool-lifetimes](../compiler-runtime/workload-aligned-cuda-graph-bucketing-and-pool-lifetimes.md), and stripe disaggregated KV handoffs in [sync-free-cp-prefill-overlap-and-pci-affine-late-binding](../disaggregated-serving/sync-free-cp-prefill-overlap-and-pci-affine-late-binding.md).

## References

- [1] DeepSeek-AI, "DeepSeek-V3 Technical Report" (2024), Section 3.2 DualPipe and cross-node AllToAll communication overlap. [arXiv:2412.19437](https://arxiv.org/abs/2412.19437)
- [2] DeepSeek-AI DeepEP Expert-Parallel Intranode NVLink and Internode Low-Latency IBGDA RDMA Communication Library (`dispatch.cuh` and `combine.cuh`). [deepseek-ai/DeepEP@009ee50a (dispatch.cuh)](https://github.com/deepseek-ai/DeepEP/blob/009ee50a/deep_ep/include/deep_ep/impls/ep/dispatch.cuh); [deepseek-ai/DeepEP@009ee50a (combine.cuh)](https://github.com/deepseek-ai/DeepEP/blob/009ee50a/deep_ep/include/deep_ep/impls/ep/combine.cuh)
- [3] SGLang 1-Stage and 2-Stage Custom P2P IPC AllReduce and MoE DeepEP Token Dispatcher (`custom_all_reduce.cuh`, `deepep.py`). [sgl-project/sglang@75fada63 (custom_all_reduce.cuh)](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/kernels/aot/csrc/allreduce/custom_all_reduce.cuh); [sgl-project/sglang@75fada63 (deepep.py)](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/srt/layers/moe/token_dispatcher/deepep.py)
- [4] Pitch Patarasuk and Xin Yuan, "Bandwidth optimal all-reduce algorithms for clusters of workstations," Journal of Parallel and Distributed Computing, Vol. 69, No. 2, pp. 117-124 (2009). [DOI: 10.1016/j.jpdc.2008.09.002](https://doi.org/10.1016/j.jpdc.2008.09.002)
