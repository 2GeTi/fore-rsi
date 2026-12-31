<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Future-Token Host-Device Overlap and Stateful UTF-8 Incremental Detokenization Eliminate CPU Bubbles and Mojibake

Waiting on `cudaStreamSynchronize()` after every decode step to read sampled token IDs before building the next batch inserts 2 to 4 milliseconds of dead GPU idle bubble per step, while decoding byte-level BPE tokens one by one corrupts multi-byte CJK and emoji codepoints split across token boundaries. Scheduling step $t + 1$ ahead of time against double-buffered device-resident `future_token_ids` placeholders and streaming UTF-8 bytes through a stateful prefix-window and stop-prefix buffer keep accelerators over 99% busy and emit clean text.

## Background and Motivation

Once GPU kernels, device graphs, and low-latency collectives push pure accelerator decode step time $T_{\text{GPU}}$ down to 3.5 to 11 ms, Python host runtime overhead turns into a 25% to 55% wall-clock bottleneck [1]:

1. Synchronous host-scheduler accelerator bubbles: in a naive serving loop, the CPU launches step $t$, blocks at `.cpu()` waiting for step $t$'s sampler to produce the next token ID, then spends $T_{\text{CPU}} \approx 2.0\text{ to }4.0\text{ ms}$ in Python updating `RadixCache` page tables, checking stop criteria, building step $(t + 1)$'s batch metadata, and launching step $t + 1$. Across the entire $T_{\text{CPU}}$ window, every matrix engine and HBM channel sits at 0% utilization [1].
2. Broken UTF-8 characters (`U+FFFD` mojibake), dropped SentencePiece spaces, and leaked partial stop tags: modern byte-level BPE tokenizers (o200k, Llama-3, Qwen, DeepSeek, and GLM) split rare 3-byte CJK characters and 4-byte emojis across two or three consecutive token IDs [2, 3]. Calling `.decode("utf-8", errors="replace")` independently on each streamed token turns every split character into a replacement symbol, strips SentencePiece leading spaces, and flashes partial stop sequences such as `"</tool"` over Server-Sent Events before the closing tag arrives, while re-decoding full generated history burns $O(L^2)$ CPU time.

## Applicability

Apply 1-step future-token CPU-GPU overlap [1] in the scheduler worker alongside stateful incremental UTF-8, subword prefix-window, and stop-prefix detokenization [2] in a dedicated IPC detokenizer process across three explicitly scoped tiers:

- Universal mechanism invariants: across all autoregressive serving engines (SGLang, vLLM V1, TensorRT-LLM, llama.cpp) and byte-level BPE or SentencePiece tokenizers, whenever step $(t + 1)$'s KV page locations and batch membership depend only on deterministic $+1$ (or device-updated speculative) length progression, symbolic negative future-token slots decouple host scheduling from device completion ($\mathrm{TPOT} = \max(T_{\text{GPU}} + \tau_{\text{resolve}}, T_{\text{CPU}})$), and self-synchronizing 1-to-4-byte UTF-8 finite-state buffering reconstructs streamed text losslessly in $O(1)$ CPU time per token.
- Cross-architecture and fabric recalibration: on any GPU or DSA supporting ordered execution streams and pinned asynchronous D2H event copies, overlap hides up to $T_{\text{GPU}}$ of host preparation. In multi-node lockstep Data-Parallel plus Expert-Parallel (DP+EP) deployments, keep per-step scheduler coordination on node-local ZMQ IPC sockets (`step = 1`) and skip cross-host Gloo or CPU control broadcasts on idle prefill channels so host control latency never exceeds fast 3.5 to 6.0 ms speculative GPU cycles.
- Workload provenance and bounded empirical scope: validated across single-node Llama-3-8B/70B and DeepSeek-V2/V3 H100 deployments [1] as well as 2-node 16-GPU lockstep DP+EP MoE serving with $s_q = 4\text{ to }6$ speculative decoding, where synchronous grammar bitmask transitions that strictly depend on CPU finite-state inspection of step $t$'s sampled token ID must either use device-side vocabulary masks or isolate host sync to grammar-constrained requests.

```text
CPU Thread (Step t+1 prep) : [Schedule t+1 with ping-pong negative future slots] --> [Enqueue Resolve + Graph t+1]
Device Stream (Continuous) : [======== Forward + Sample Step t ========][Resolve (<6us)][==== Forward t+1 ====]
Detokenizer Worker (IPC)   : Receive batch token_ids -> subword window + UTF-8 tail + stop-prefix holdback -> SSE
```

## Principles and Analysis

### Timeline Equation and Ping-Pong Slot Isolation for 1-Step Future-Token Overlap

In a synchronous engine loop with CPU scheduling overhead $T_{\text{CPU}}$, device forward-plus-sample execution $T_{\text{GPU}}$, and D2H readback latency $\tau_{\text{sync}}$, per-step wall-clock TPOT equals the serial sum $\mathrm{TPOT}_{\text{sync}} = T_{\text{GPU}} + \tau_{\text{sync}} + T_{\text{CPU}}$. Inspecting step $(t + 1)$'s batch inputs shows why the host does not need step $t$'s concrete vocabulary integer ahead of launch [1]:

1. Input token tensor `input_ids[0..B-1]` for step $t + 1$ consumes step $t$'s sampled outputs on device.
2. KV page slots `out_cache_loc[0..B-1]` and sequence lengths advance deterministically (or via device-side speculative verification counters).
3. Sequences hitting EOS at step $t$ retire one step later on the CPU after step $t$'s async D2H event lands, discarding the single phantom speculative token without mutating `RadixCache` insertion length.

Allocate a two-bank (even/odd ping-pong) device-resident buffer `future_token_map` of size $2 \times S_{\text{future}}$ [1]. A single-bank buffer is unsafe under continuous batching: if request 0 finishes and batch compaction shifts request 1 into batch row 0 for step $t + 2$ while step $t + 1$ is still writing into slot 1, bank aliasing corrupts the resolved token ID. Writing step $t$'s sampled tokens into bank $(t \bmod 2)$ and resolving step $(t + 1)$'s negative symbolic IDs from bank $(t \bmod 2)$ while step $(t + 1)$ writes its outputs into bank $((t + 1) \bmod 2)$ guarantees zero read-after-write or compaction race. Step wall-clock latency drops to:

$$
\mathrm{TPOT}_{\text{overlap}} = \max\!\left(T_{\text{GPU}} + \tau_{\text{resolve}}, \; T_{\text{CPU}}\right)
$$

Whenever $T_{\text{CPU}} \le T_{\text{GPU}}$ (for instance $T_{\text{CPU}} = 2.8\text{ ms}$ hidden behind $T_{\text{GPU}} = 8.4\text{ ms}$), visible CPU scheduling overhead drops from 24.8% down to $\tau_{\text{resolve}} \approx 0.006\text{ ms}$ (under 0.1%).

### Exact Finite-State UTF-8 Byte-Stream, Prefix-Window, and Stop-Prefix Buffering

UTF-8 encodes Unicode scalar values in 1 to 4 bytes with self-synchronizing prefix bit patterns [3]:

| Leading Byte Range | Sequence Byte Length $m$ | Continuation Bytes Required |
| --- | --- | --- |
| `0x00 .. 0x7F` (high bit 0) | 1 byte (ASCII) | 0 |
| `0xC2 .. 0xDF` (high bits 110) | 2 bytes | 1 byte in `0x80..0xBF` (high bits 10) |
| `0xE0 .. 0xEF` (high bits 1110) | 3 bytes (includes most CJK) | 2 bytes in `0x80..0xBF` |
| `0xF0 .. 0xF4` (high bits 11110) | 4 bytes (emojis, supplementary planes) | 3 bytes in `0x80..0xBF` |

When raw BPE byte chunks arrive incrementally into pending byte buffer $b$, inspect at most the final 3 bytes. If the last non-continuation lead byte at index $j$ expects sequence length $m > n - j$ and every trailing byte after $j$ is a continuation byte (`(byte & 0xC0) == 0x80`), retain those 1 to 3 trailing bytes in $O(1)$ state for step $t + 1$ [3]. Decode the completed UTF-8 prefix through a bounded 6-token rolling SentencePiece suffix window [2] so inter-word leading spaces are never stripped, and hold back any trailing substring matching a proper prefix of a registered `stop` sequence (truncating cleanly on full match or flushing immediately on divergence).

## Method and Implementation

The companion directory packages the ping-pong `future_token_ids` overlap simulator (with single-bank batch-compaction race falsification) and the stateful UTF-8 + SentencePiece + stop-prefix detokenizer in [code_refs.md](./zero-overhead-host-overlap-and-incremental-detokenization/code_refs.md), [overlap_and_utf8.py](./zero-overhead-host-overlap-and-incremental-detokenization/overlap_and_utf8.py), and [verify_probe.py](./zero-overhead-host-overlap-and-incremental-detokenization/verify_probe.py). The UTF-8 tail scanner and stop-prefix holdback helper run in $O(1)$ per streamed token [2, 3]:

```python
from __future__ import annotations

from collections.abc import Sequence


def find_complete_utf8_prefix_len(buf: bytearray) -> int:
    """Return the byte offset separating complete UTF-8 codepoints from a 1..3 byte tail."""
    n_bytes = len(buf)
    for back in range(1, min(3, n_bytes) + 1):
        idx = n_bytes - back
        b_val = buf[idx]
        if (b_val & 0x80) == 0x00:
            return n_bytes
        if (b_val & 0xC0) == 0x80:
            continue
        expected = 2 if 0xC2 <= b_val <= 0xDF else (3 if 0xE0 <= b_val <= 0xEF else 4)
        return idx if (0xC2 <= b_val <= 0xF4 and (n_bytes - idx) < expected) else n_bytes
    return n_bytes


def split_stop_holdback(text: str, stop_sequences: Sequence[str]) -> tuple[str, str, bool]:
    """Return `(safe_emit, held_tail, hit_stop)` preventing partial stop-tag flashes."""
    earliest_stop: int | None = None
    for stop in stop_sequences:
        if stop and (pos := text.find(stop)) != -1:
            earliest_stop = pos if earliest_stop is None else min(earliest_stop, pos)
    if earliest_stop is not None:
        return text[:earliest_stop], "", True
    hold_len = 0
    for stop in stop_sequences:
        max_k = min(len(text), max(0, len(stop) - 1))
        for k in range(max_k, hold_len, -1):
            if text.endswith(stop[:k]):
                hold_len = k
                break
    return (text[:-hold_len], text[-hold_len:], False) if hold_len else (text, "", False)
```

Run the standalone falsification probe to verify $>1.30\times$ host-overlap speedup, single-bank compaction aliasing detection vs ping-pong bank isolation, lossless 1-byte-split CJK and emoji streaming, SentencePiece leading-space preservation, and multi-token stop-sequence holdback:

```bash
python3 -B knowledge/inference/host-streaming/zero-overhead-host-overlap-and-incremental-detokenization/verify_probe.py
```

## Experimental Setup

SGLang's zero-overhead batch scheduler [1] and `DetokenizerManager` ZMQ IPC pipeline [2] were evaluated on single-node Llama-3-8B/70B and DeepSeek-V2/V3 H100 servers (hiding 2.2 to 3.8 ms of Python scheduling behind 7 to 12 ms GPU steps for 1.25x to 1.42x throughput gains) and verified across 2-node 16-GPU lockstep DP+EP MoE clusters running speculative decode cycles at 4 to 9 ms per step.

### Baseline Credibility and Conditional Premises

Two runtime conditions bound overlap gains. First, overlap hides $\min(T_{\text{CPU}}, T_{\text{GPU}})$, never more: if synchronous HTTP JSON serialization, Python GC pauses, or cross-node Gloo control polls on idle prefill sub-channels push $T_{\text{CPU}} > T_{\text{GPU}}$, the serving loop turns CPU-bound even with `future_token_ids` enabled. Offload HTTP/SSE framing, tokenization, and detokenization onto separate OS processes over batched ZMQ IPC frames [2] and route node-local DP worker ticks over local IPC (`step = 1`). Second, under multi-token speculative verification ($s_q = 4\text{ to }6$) where accepted length varies dynamically on device, step $(t + 1)$'s captured graph must read device-updated `seq_lens` directly ([device-cycle-graphs-and-draft-vocabulary-pruning](../speculative-decoding/device-cycle-graphs-and-draft-vocabulary-pruning.md)).

## Results and Boundaries

Decoupling host scheduling and incremental text streaming from per-step device synchronization closes host-induced bubbles and text corruption across three boundary tiers:

| Host Runtime Architecture ($T_{\text{GPU}} = 8.4\text{ ms}$, $T_{\text{CPU}} = 2.8\text{ ms}$) | Per-Step TPOT | Active Device Utilization | Split-UTF-8, Space & Stop-Tag Fidelity |
| --- | --- | --- | --- |
| Synchronous `.cpu()` loop + per-token `.decode()` | 11.35 ms | 74.0% (26% bubble) | Corrupted (`U+FFFD`, lost spaces, leaked tags) |
| Single-bank `future_token_map` under batch compaction | 8.41 ms | $>99.0\%$ | Silent cross-request token aliasing on slot shift |
| Ping-pong `future_token_ids` + $O(1)$ prefix/UTF-8/stop buffer [1, 2] | 8.41 ms ($1.35\times$ faster) | $>99.0\%$ ($<0.1\%$ bubble) | 100% lossless in $O(1)$ CPU per token |

### Universal, Cross-Architecture, and Workload Boundaries

- Universal invariant boundaries: EOS detection lags by exactly 1 overlapped step on the CPU; truncating emitted tokens at EOS and clamping `RadixCache` insertion strictly to $L_{\text{final}}$ prevent phantom overshoot tokens from polluting subsequent prefix hits [1].
- Cross-architecture and fabric boundaries: when speculative supergraphs or small draft models compress $T_{\text{GPU}}$ below 3.5 ms while multi-rank Python control ticks take 4.5 ms, $\max(T_{\text{GPU}}, T_{\text{CPU}})$ hits the $T_{\text{CPU}}$ ceiling; vectorizing metadata assembly in C++/Cython or coalescing multi-step device cycles ([device-cycle-graphs-and-draft-vocabulary-pruning](../speculative-decoding/device-cycle-graphs-and-draft-vocabulary-pruning.md)) is then required.
- Observed workload regimes: on long 4K-to-32K reasoning outputs, replacing full-history $O(L^2)$ re-detokenization with the 6-token sliding SentencePiece window + 3-byte UTF-8 tail buffer holds detokenizer CPU spend flat below 0.15 ms per batch across the entire generation horizon.

## Pitfalls and Troubleshooting

### Accidental Hidden Device-to-Host Syncs Inside the Forward Pass

A single stray scalar readback (`tensor.item()`, `.cpu()`, or host-evaluated boolean tensor branching) inside the model forward pass forces a synchronous stream wait mid-enqueue, collapsing 1-step overlap back into serial execution. Audit profiler timelines to confirm CPU graph-launch markers for step $t + 1$ precede GPU kernel completion for step $t$.

### Reusing a Single-Bank `future_token_map` Across Batch Slot Compaction

When an active sequence finishes and continuous-batching compaction shifts active requests to new batch indices between step $t$ and step $t + 1$, writing into a single flat `future_token_map[1..B]` array aliases read and write indices across overlapping steps. Always alternate even and odd `future_token_map` banks [1] indexed by step parity.

### Flashing Partial Multi-Token Stop Sequences Over Streaming SSE

Streaming UTF-8 text out immediately when a client passes `stop=["</tool_call>"]` leaks `"</tool"` to the caller before the closing token arrives two steps later [2]. Buffer trailing characters whenever they match a proper prefix of any active `stop` string, and flush held characters only once a subsequent token diverges from all stop prefixes.

## Related Work

vLLM V1 [4] and TensorRT-LLM C++ executor loops reduce host dispatch cost via persistent input buffers, while SGLang's zero-overhead overlap scheduler [1] achieves under 0.1% GPU idle time inside a Python control plane. HuggingFace `TextIteratorStreamer` re-decodes token windows without bounded byte-offset tracking, whereas `DetokenizerManager` [2] unifies subword prefix windows, exact UTF-8 byte tails, and stop-prefix suppression.

Within `knowledge/inference/`, combine host-device overlap with multi-step device speculative supergraphs in [device-cycle-graphs-and-draft-vocabulary-pruning](../speculative-decoding/device-cycle-graphs-and-draft-vocabulary-pruning.md), align captured runner pools in [workload-aligned-cuda-graph-bucketing-and-pool-lifetimes](../compiler-runtime/workload-aligned-cuda-graph-bucketing-and-pool-lifetimes.md), pace overlapped prefill chunks in [chunked-prefill-budgets-and-kv-watermark-admission](../engine-scheduling/chunked-prefill-budgets-and-kv-watermark-admission.md), and isolate cross-island P2P mailbox visibility in [lockfree-island-mailboxes-symmetric-ep-guards-and-recurrent-state-bounds](../parallelism-communication/lockfree-island-mailboxes-symmetric-ep-guards-and-recurrent-state-bounds.md).

## References

- [1] Lianmin Zheng et al., "SGLang: Efficient Execution of Structured Language Model Programs," Advances in Neural Information Processing Systems 37 (NeurIPS 2024), and Zero-Overhead Batch Scheduler (`run_overlap_loop`). [arXiv:2312.07104](https://arxiv.org/abs/2312.07104); [sgl-project/sglang@75fada63 (scheduler.py)](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/srt/managers/scheduler.py)
- [2] SGLang Incremental UTF-8, Subword Prefix-Window, and Stop-Sequence Streaming Detokenizer (`DetokenizerManager`). [sgl-project/sglang@75fada63 (detokenizer_manager.py)](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/srt/managers/detokenizer_manager.py)
- [3] The Unicode Consortium, "The Unicode Standard, Version 15.1," Chapter 3 Section 3.9 UTF-8 Well-Formed Byte Sequences (Table 3-7). [unicode.org/versions/Unicode15.1.0](https://www.unicode.org/versions/Unicode15.1.0/ch03.pdf)
- [4] vLLM V1 Asynchronous Engine and Persistent Input Preparation Architecture. [vllm-project/vllm@a29e776c](https://github.com/vllm-project/vllm/tree/a29e776c)
