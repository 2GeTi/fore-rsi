<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Lock-Free Cross-Island P2P Mailboxes, Symmetric Low-Latency EP Buffer Guards, and Hybrid Recurrent State Bounds Prevent Distributed Silent Corruption

Scaling disaggregated MoE and hybrid linear-attention serving across multi-root PCIe islands and multi-host RDMA fabrics exposes three classes of silent distributed failure: hung or dropped cross-island P2P mailbox handoffs, asymmetric ping-pong RDMA offset corruption when heterogeneous DP batch buckets replay low-latency Expert Parallelism (EP) graphs, and long-horizon `bfloat16` precision drift on weak-decay recurrent state channels. Enforcing three-fence write-combining P2P visibility with reserve-before-clear extended mailboxes, phase-constant symmetric `LowLatencyLayout` strides with `per_ep_rank_max_reqs` capacity guards, and horizon-bounded recurrent state precision eliminates deadlocks, dropped requests, and silent state corruption.

## Background and Motivation

Multi-GPU and multi-node serving clusters combine three tight coupling paths during low-latency decode:

1. Cross-island non-coherent P2P mailboxes and burst handoff queues: on dual-root or multi-switch servers where GPUs split across separate PCIe root complexes (or CPU sockets) with non-coherent device L2 caches and outbound PCIe write-combining (WC) buffers, lock-free custom P2P `AllReduce` and disaggregated admission mailboxes inside captured device graphs hang indefinitely if a sender CTA exits without flushing its WC buffer. They also read stale L2 lines if side-stream staging publishes ahead of layer-0 compute, or silently drop admitted requests forever when burst handoffs exceed a 64-pull step cap or 512-entry static slot table and clear pending flags before reserving pull capacity.
2. Multi-host low-latency RDMA EP buffer asymmetry and capacity under-sizing: DeepEP-style `LowLatencyLayout` kernels [1] write expert tokens directly over RDMA into odd/even ping-pong buffers whose receiver memory layout is parameterized by the call's `num_max_dispatch_tokens_per_rank` ($M_{\text{call}}$). When rank 0 replays a batch-1 graph captured with $M_{\text{call}} = 8$ while rank 4 replays a batch-12 graph captured with $M_{\text{call}} = 72$ in the same MoE layer, sender RDMA writes land at wrong receiver offsets and silently corrupt activations. Sizing buffers by `max_reqs / ep_size` instead of `ceil(max_reqs / attn_dp_size)` likewise overflows buffers whenever attention DP width is smaller than EP width or maximum running requests scale up.
3. Hybrid recurrent / linear-attention state pool HBM footprint versus 32K..64K precision drift: hybrid models interleaving Gated DeltaNet, Mamba-2, or KDA linear-attention layers [3, 4] with sparse/full attention allocate hundreds of megabytes per concurrent sequence for recurrent matrix state $S_t$. Switching the state pool from `float32` to `bfloat16` halves state HBM and disaggregated RDMA state-transfer bytes and doubles slot concurrency (while bounding pure-decode KV allocations when radix caching is disabled), yet accumulates autoregressive rounding variance across 32K to 64K+ steps on near-unit-decay memory channels ($\gamma \to 1$).

## Applicability

Scope cross-island lock-free P2P mailbox guards, symmetric low-latency RDMA EP invariants, and hybrid recurrent state precision/capacity rules across three explicit tiers:

- Universal mechanism invariants: across any weakly ordered or non-coherent multi-device memory hierarchy, lock-free producer-consumer P2P mailboxes require a pre-flag payload release fence, a post-flag outbound write-combining flush when the producer CTA exits immediately, and a single post-spin acquire fence before intra-CTA consumer reads; multi-pass admission queues must reserve pull capacity before clearing pending bits (`reserve-before-clear`); one-sided RDMA `Write` ping-pong rings require identical stride $M_{\text{phase}}$ across every participating rank on a given collective step [1]; and linear recurrence $S_t = \gamma S_{t-1} + u_t$ accumulates rounding standard deviation scaling as $\epsilon_{\text{dtype}} / \sqrt{1 - \gamma^2}$.
- Cross-architecture and fabric recalibration: on fully coherent NVLink/NVSwitch or xGMI domains with hardware cache coherence, system-scope PCIe WC flushes collapse to device/fabric scope. By contrast, dual-root PCIe Gen5 islands (4 + 4 GPUs across two root complexes) require `__threadfence_system()` barriers and non-temporal direct global loads/stores on extended 65,535-slot rings without mixing L2-cached `atomicCAS` on non-temporal PCIe flag words. Use per-user JIT build locks under `~/.cache` rather than world-shared `/tmp/.build.lock`. Size EP buffers via `per_ep_rank_max_reqs = ceil(max_running_requests / attn_dp_size)`, and raise a loud `RuntimeError` whenever per-call token demand exceeds allocated symmetric buffer capacity.
- Workload provenance and bounded empirical scope: validated across single-node 8-GPU dual-island (4 + 4 PCIe root complexes) and 2-node 16-GPU (1P1D and 2D multi-NIC RoCE RDMA, DP 8..16, EP 16) deployments of hybrid linear-attention + sparse-MLA MoE models [1, 2, 4]. Storing recurrent state pools in `bfloat16` expands slots per GPU by $2\times$ to $3.5\times$ (reclaiming ~9.3 GiB of unreachable pure-decode KV HBM/GPU when paired with `--disable-radix-cache` on pure decode) and holds 4K teacher-forced mean KL at 0.020..0.0265. By contrast, 32K..64K+ long-horizon retention on weak-decay channels ($\gamma \ge 0.9995$) requires `--mamba-ssm-dtype float32`.

```text
Cross-island P2P step --> Producer: store payload -> fence_sys -> store seq_flag -> fence_sys (WC flush!)
                      --> Consumer: volatile spin on seq_flag -> single fence_sys -> syncthreads -> read
Burst PD admission    --> Reserve pull_idx < max_pulls BEFORE clearing pending bit; 1..65535 NT slot ring
Multi-host RDMA EP    --> Phase-constant M_verify / M_draft across all buckets + handle[3] 0-copy combine
                      --> Guard: req_tokens <= ceil(max_reqs / attn_dp_size) * s_q (loud RuntimeError)
Hybrid state pool     --> BF16 state doubles slots & caps pure-decode KV <=4K..16K; FP32 at 32K..64K+
```

## Principles and Analysis

### Three-Fence P2P Mailbox Visibility and Reserve-Before-Clear Extended Admission

Consider two GPU islands connected across dual PCIe root complexes where GPU $a$'s L2 cache is non-coherent with GPU $b$'s peer BAR writes. Inside a captured graph, a lock-free P2P mailbox packet carries payload words followed by a monotonically increasing 32-bit epoch flag (`seq_flag == epoch`):

1. Pre-flag release (`__threadfence_system()`): drains payload writes ahead of the epoch flag so a peer never observes `seq_flag == epoch` while payload bytes are still in flight.
2. Post-flag write-combining flush (`__threadfence_system()`): when `store_release(seq_flag, epoch)` is the final instruction before the producer threadblock exits, outbound PCIe write-combining hardware can hold the 4-byte flag waiting for adjacent coalesced stores, stalling peer receivers indefinitely inside a captured graph deadlock. Issuing a second post-flag system fence flushes the WC buffer immediately.
3. Single post-spin consumer acquire (`__threadfence_system()`): placing a system fence inside every failed volatile spin iteration floods the PCIe root complex with barrier traffic. Spin purely on volatile/bypass-L2 loads, then execute one `__threadfence_system()` immediately after the spin exits and right before `__syncthreads()` so every thread in the CTA reads fresh peer payload lines; pair this with side-stream local scratch staging and layer-0 main-stream lockstep slot publication (plus a 16-word L2-cached active-slot bitmap and in-kernel 128-bit tail zero-padding) so reused slots never alias stale L2 lines.

For disaggregated burst handoff queues draining at most 64 requests per step across an extended `1..65535` non-temporal slot ring, an atomic `exchange(pending[slot], 0)` executed before checking step pull capacity silently orphans every request arriving 65th or beyond in a burst (and wrapping modulo a 512-entry static array overwrites live slots). Testing and reserving `atomicAdd(&pull_count, 1) < max_pd_pulls` before clearing `pending[slot]` leaves excess burst arrivals intact in the pending ring for step $t + 1$, guaranteeing 100% lossless multi-pass draining.

### Symmetric RDMA `LowLatencyLayout` Offset Equation, 5-Tuple Zero-Copy Combine, and Capacity Guards

In low-latency RDMA MoE dispatch [1], buffer bank $b \in \{0, 1\}$ partitions each receiver rank's symmetric RDMA window by the call's `num_max_dispatch_tokens_per_rank` ($M_{\text{call}}$). Sender rank $s \in \{0, \dots, R_{\text{EP}} - 1\}$ writes tokens destined for local expert $e$ on receiver rank $r$ directly to remote byte offset:

$$
O_{\text{recv}}(b, s, e; M_{\text{call}}) = b \cdot B_{\text{bank}}(M_{\text{call}}) + \big(e \cdot R_{\text{EP}} + s\big) \cdot M_{\text{call}} \cdot S_{\text{row}}
$$

Receiver rank $r$'s combine/consume kernel reads incoming tokens using its own local $M_{\text{call}}^{(r)}$. Whenever $M_{\text{call}}^{(s)} \ne M_{\text{call}}^{(r)}$ across heterogeneous DP batch buckets (for example, rank $s$ running batch 2 with $M = 12$ while rank $r$ runs batch 12 with $M = 72$), $O_{\text{recv}}(b, s, e; M_{\text{call}}^{(s)}) \ne O_{\text{recv}}(b, s, e; M_{\text{call}}^{(r)})$ for every $(b, e, s) \ne (0, 0, 0)$. Holding $M_{\text{call}} \equiv M_{\text{phase}}$ constant across all captured buckets within each execution phase ($M_{\text{verify}}$ across every verify graph bucket, and $M_{\text{draft}}$ across every draft bucket) guarantees exact symmetric RDMA alignment under arbitrary per-rank batch skew.

Additionally, when low-latency dispatch packs quantized FP8/INT8 hidden states plus scales into a narrower BF16 carrier tensor (`carrier.shape[-1] < hidden_dim`) and records true hidden width at index 3 of the 5-tuple dispatch handle, downstream zero-copy combine checks must match `combine_out.shape[-1] == handle[3]` instead of the packed carrier width, eliminating 47-layer redundant output allocations. Size `num_max_dispatch_tokens_per_rank` from `ceil(max_running_requests / attn_dp_size)` (adding chunked prefill allowance whenever prefill or mixed mode is active, omitting it strictly on dedicated pure-decode instances without prefill graphs) and raise an immediate runtime exception if live step token count ever exceeds allocated capacity.

### Recurrent State Pool Capacity-Precision Tradeoff Across 4K Versus 32K..64K Horizons

In a hybrid architecture with $L_{\text{lin}}$ linear-attention layers each holding state $S^{(l)} \in \mathbb{R}^{H_r \times d_k \times d_v}$ [3, 4], per-slot memory equals $M_{\text{slot}}(\text{dtype}) = L_{\text{lin}} H_r d_k d_v \cdot \mathrm{sizeof}(\text{dtype})$. Switching state storage from `float32` (4 B) to `bfloat16` (2 B) doubles maximum concurrent recurrent slots $N_{\text{slots}}$ within fixed HBM and halves disaggregated prefill-to-decode state RDMA payload [2]. On a pure-decode replica with radix prefix caching disabled (`--disable-radix-cache`), unreachable KV pages beyond `N_slots * max_seq_len` can never be referenced by any running request, bounding useful KV pool size to:

$$
N_{\text{KV\_cap}}^{\text{pure\_decode}} = N_{\text{slots}} \cdot L_{\max\_\text{seq}}
$$

Along generation horizon $T$, scalar state coordinate $s_t = \gamma s_{t-1} + u_t$ perturbed at each step by rounding noise $\varepsilon_t$ with $|\varepsilon_t| \le \frac{1}{2}\epsilon_{\text{dtype}} |s_t|$ ($\epsilon_{\text{BF16}} = 2^{-7}, \epsilon_{\text{FP32}} = 2^{-23}$) accumulates relative root-mean-square drift:

$$
\sigma_{\text{drift}}(T, \gamma) \approx \frac{\epsilon_{\text{dtype}}}{\sqrt{12}} \sqrt{\frac{1 - \gamma^{2 T}}{1 - \gamma^2}}
$$

For fast-decay local heads ($\gamma \le 0.95$), $\sqrt{1 / (1 - \gamma^2)} \le 3.2$, so BF16 drift saturates harmlessly within 50 tokens. For ultra-slow long-memory channels ($\gamma = 0.9998$) across $T = 65\,536$ tokens, $\sqrt{(1 - \gamma^{2 T}) / (1 - \gamma^2)} \approx 50.0$, amplifying BF16 unit-roundoff by $50\times$ ($\sigma_{\text{drift}} \approx 0.11$, enough to blur needle retrieval at 64K while remaining mild at 4K where `mean_kl` stays 0.020..0.0265), whereas FP32 stays below $2 \times 10^{-6}$ at 64K.

## Method and Implementation

The companion directory packages the 3-fence cross-island P2P mailbox and reserve-before-clear extended admission simulator, symmetric `LowLatencyLayout` RDMA offset and 5-tuple combine plus capacity guard verifier, and BF16 versus FP32 recurrent state capacity-drift analyzer in [code_refs.md](./lockfree-island-mailboxes-symmetric-ep-guards-and-recurrent-state-bounds/code_refs.md), [island_mailbox_ep_and_state_guards.py](./lockfree-island-mailboxes-symmetric-ep-guards-and-recurrent-state-bounds/island_mailbox_ep_and_state_guards.py), and [verify_probe.py](./lockfree-island-mailboxes-symmetric-ep-guards-and-recurrent-state-bounds/verify_probe.py). The reserve-before-clear drain and symmetric RDMA offset computation are shown below:

```python
from __future__ import annotations

import numpy as np


def drain_extended_admission_mailbox(
    pending_slots: np.ndarray,
    *,
    max_pulls_per_step: int = 64,
    buggy_clear_before_reserve: bool = False,
) -> tuple[list[int], int]:
    """Drain `pending_slots` in multi-pass steps of `max_pulls_per_step`; return `(admitted, lost)`."""
    initial_total = int(np.sum(pending_slots > 0))
    admitted: list[int] = []
    while np.any(pending_slots > 0):
        pulled_this_step = 0
        for slot_id in range(1, int(pending_slots.shape[0])):
            if pending_slots[slot_id] == 0:
                continue
            if buggy_clear_before_reserve:
                req_id = int(pending_slots[slot_id])
                pending_slots[slot_id] = 0
                if pulled_this_step < max_pulls_per_step:
                    admitted.append(req_id)
                    pulled_this_step += 1
            else:
                if pulled_this_step >= max_pulls_per_step:
                    break
                admitted.append(int(pending_slots[slot_id]))
                pending_slots[slot_id] = 0
                pulled_this_step += 1
    return admitted, initial_total - len(admitted)


def compute_low_latency_rdma_offset(
    *,
    bank_parity: int,
    sender_rank: int,
    local_expert: int,
    num_ep_ranks: int,
    num_local_experts: int,
    max_tokens_per_rank_arg: int,
    row_bytes: int = 7296,
) -> int:
    """Compute symmetric `LowLatencyLayout` remote RDMA byte offset parameterized by `M_call`."""
    bank_bytes = num_local_experts * num_ep_ranks * max_tokens_per_rank_arg * row_bytes
    return (
        bank_parity * bank_bytes
        + (local_expert * num_ep_ranks + sender_rank) * max_tokens_per_rank_arg * row_bytes
    )
```

Run the standalone falsification probe to verify 3-fence WC-flush deadlock prevention, zero dropped requests across 1,200-burst extended admission (versus 1,136 lost under clear-before-reserve or 512-slot wrap), symmetric RDMA offset parity under heterogeneous DP buckets, 5-tuple `handle[3]` zero-copy combine, `per_ep_rank_max_reqs` overflow exception handling, and 4K versus 64K BF16/FP32 recurrent state drift:

```bash
python3 -B knowledge/inference/parallelism-communication/lockfree-island-mailboxes-symmetric-ep-guards-and-recurrent-state-bounds/verify_probe.py
```

## Experimental Setup

These distributed invariants were characterized across 8-GPU dual-root PCIe Gen5 servers (4 + 4 GPU islands per host) and 2-node 16-GPU multi-NIC RoCE RDMA clusters running DeepEP low-latency dispatch/combine [1], Mooncake disaggregated KV/state handoff [2], and SGLang hybrid linear-attention + sparse-MLA MoE serving [4] (`DP = 8..16`, `EP = 16`, $s_q = 4\text{ to }6$, 64 GiB HBM per GPU).

### Baseline Credibility and Conditional Premises

Two deployment boundaries govern EP buffer sizing and state precision tuning. First, zeroing `chunked_prefill_size` inside EP dispatch capacity calculation is valid strictly on dedicated pure-decode instances where prefill never runs; colocated or mixed prefill-decode workers must retain `chunked_prefill_size` in EP buffer sizing or fall back to normal high-throughput `AllToAll` during prefill steps [1]. Second, pure-decode KV pool capping (`N_slots * max_seq_len`) requires `--disable-radix-cache` on the decode tier; if radix caching remains active on decode, retained inactive prefix trees legitimately occupy additional KV pages beyond active recurrent slots.

## Results and Boundaries

Pairing 3-fence extended P2P mailboxes, phase-constant symmetric RDMA EP layouts with explicit capacity exceptions, and horizon-aware recurrent state precision prevents silent hangs and data loss across three boundary tiers:

| Subsystem & Guard | Unprotected Failure Mode | Guarded Production Invariant | Verified Outcome |
| --- | --- | --- | --- |
| 3-fence WC-flush P2P mailbox | Missing post-flag fence hangs 4+4 island graphs | Pre-flag + post-flag WC flush + 1 post-spin fence | Zero cross-island graph deadlocks or stale L2 reads |
| Reserve-before-clear `1..65535` ring | `>64` burst or `>512` slots silently drops requests | Reserve pull index before clear; NT `65535` ring | 0 dropped requests across 1,200+ burst arrivals |
| Phase-constant `LowLatencyLayout` | Per-bucket $M_{\text{call}}$ skews RDMA offsets across ranks | Constant $M_{\text{verify}}$ & $M_{\text{draft}}$ + `handle[3]` dim | Exact RDMA offsets across arbitrary DP batch skew |
| `per_ep_rank_max_reqs` guard | Dividing by `ep_size` or `max_reqs=256` overflows RDMA | `ceil(max_reqs / attn_dp_size)` + loud `RuntimeError` | Zero silent RDMA buffer overrun on scaling |
| BF16 vs FP32 recurrent state pool | FP32 caps slots (`14/GPU`); BF16 drifts at `64K` ($\gamma \to 1$) | BF16 $\le 16\text{K}$ (`28` slots, -9.3 GiB KV); FP32 at `32K..64K+` | $2\times..3.5\times$ slot capacity at 4K..16K; exact 64K recall in FP32 |

### Universal, Cross-Architecture, and Workload Boundaries

- Universal invariant boundaries: never mix L2-cached `atomicCAS` operations with non-temporal bypass-L2 PCIe system loads/stores on the same cross-island flag word, and never lock custom JIT extension builds on a fixed `/tmp/.build.lock` path shared across Unix UIDs (which raises permission errors for non-owner workers; lock inside per-user cache directories instead).
- Cross-architecture and fabric boundaries: on dual-rail or quad-rail RoCE/InfiniBand hosts, bind each GPU island to its PCIe-root-affine NIC (`PIX` or PXB distance) before allocating symmetric RDMA `LowLatencyLayout` windows ([sync-free-cp-prefill-overlap-and-pci-affine-late-binding](../disaggregated-serving/sync-free-cp-prefill-overlap-and-pci-affine-late-binding.md)) so odd/even RDMA writes never hairpin across host QPI/UPI links.
- Observed workload regimes: on 4K-context reasoning benchmarks, `bfloat16` recurrent state pools hold teacher-forced `mean_kl` at 0.020 to 0.0265 (0.0045 on cold-flushed starts and 0.0265 on warm prefix hits) with full downstream task parity while raising decode batch capacity up to 28 slots per GPU; once target workloads extend to 32K..64K needle-in-a-haystack or multi-file repository state tracking, switch recurrent state storage back to `float32`.

## Pitfalls and Troubleshooting

### Placing `__threadfence_system()` Inside Every Failed Spin-Loop Iteration

Calling `__threadfence_system()` inside the body of `while (flag != expected)` floods the PCIe root complex with system-wide memory barrier packets from every waiting SM/CU and starves inbound peer DMA writes of PCIe bandwidth. Spin strictly on volatile/non-temporal loads and execute `__threadfence_system()` once after the spin condition is satisfied and before `__syncthreads()`.

### Sizing Low-Latency EP Buffers Per Captured CUDA Graph Bucket `bs`

Passing `num_max_dispatch_tokens_per_rank = bucket_bs * s_q` during graph capture works only when every rank in the cluster replays the exact same `bucket_bs` on every step, which breaks immediately under DP continuous batching where Rank 0 has 2 active requests and Rank 3 has 12. Always pass the phase-wide ceiling $M_{\text{verify}} = \text{per\_ep\_rank\_max\_reqs} \times s_q$ (and $M_{\text{draft}} = \text{per\_ep\_rank\_max\_reqs}$ for 1-token draft steps) across all captured buckets of that phase [1].

### Assuming 4K Teacher-Forced KL Certifies 64K Recurrent State Precision

Unlike full softmax attention (where KV errors stay localized to quantized keys without compounding step over step), recurrent linear-attention states feed $S_{t-1}$ back into $S_t$ at every token [3]. A `bfloat16` recurrent pool that scores `mean_kl = 0.022` at 4,096 tokens can drift past 0.11 relative state error at 65,536 tokens on $\gamma \ge 0.9995$ channels; always evaluate hybrid recurrent precision at the deployment's maximum supported context horizon.

## Related Work

DeepSeek-AI's DeepEP [1] introduced symmetric `LowLatencyLayout` RDMA ping-pong buffers and hook-based dispatch/combine overlap for multi-node MoE serving; Mooncake [2] formalized disaggregated KV/state handoff queues; Dao and Gu (Mamba-2 [3]) and Yang et al. (Gated DeltaNet [4]) established chunked and recurrent state-space / linear-attention dynamics and state-precision sensitivity.

Within `knowledge/inference/`, combine symmetric low-latency EP guards with shape-routed collectives and two-microbatch MoE overlap in [shape-routed-collectives-and-moe-dispatch-overlap](./shape-routed-collectives-and-moe-dispatch-overlap.md), PCI-affine NIC late binding in [sync-free-cp-prefill-overlap-and-pci-affine-late-binding](../disaggregated-serving/sync-free-cp-prefill-overlap-and-pci-affine-late-binding.md), balanced disaggregated P/D handoff watermarks in [prefill-decode-separation-and-balanced-kv-handoff](../disaggregated-serving/prefill-decode-separation-and-balanced-kv-handoff.md), and hybrid linear-attention prefix checkpointing in [chunked-linear-attention-and-hybrid-prefix-checkpoints](../attention-state/chunked-linear-attention-and-hybrid-prefix-checkpoints.md).

## References

- [1] DeepSeek-AI, "DeepEP: An Efficient Expert-Parallel Communication Library" (symmetric RDMA `LowLatencyLayout` buffers and low-latency dispatch/combine kernels, 2025). [deepseek-ai/DeepEP@922fc4b3](https://github.com/deepseek-ai/DeepEP/tree/922fc4b3)
- [2] Ruoyu Qin et al., "Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving," Proceedings of USENIX FAST (2025). [arXiv:2407.00079](https://arxiv.org/abs/2407.00079)
- [3] Tri Dao and Albert Gu, "Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality" (Mamba-2), Proceedings of ICML (2024). [arXiv:2405.21060](https://arxiv.org/abs/2405.21060)
- [4] Songlin Yang, Jan Kautz, and Ali Hatamizadeh, "Gated Delta Networks: Improving Mamba2 with Delta Rule," Proceedings of ICLR (2025), and SGLang Hybrid Linear-Attention Mamba/Radix Pool Implementation. [arXiv:2412.06464](https://arxiv.org/abs/2412.06464); [sgl-project/sglang@75fada63 (memory_pool.py)](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/srt/mem_cache/memory_pool.py)
