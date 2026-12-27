<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Future-Token Host-Device Overlap and Stateful UTF-8 Incremental Detokenization Eliminate CPU Bubbles and Mojibake

Waiting on `cudaStreamSynchronize()` after every decode step to read sampled token IDs before building the next batch inserts 2 to 4 milliseconds of dead GPU idle bubble per step, while decoding byte-level BPE tokens one by one corrupts multi-byte CJK and emoji codepoints split across token boundaries. Scheduling step $t + 1$ ahead of time against device-resident `future_token_ids` placeholders and streaming UTF-8 bytes through a stateful prefix-window buffer keep GPUs over 99% busy and emit clean text.

## Motivation

Once GPU kernels, CUDA Graphs, and collectives reduce pure GPU decode step time $T_{\text{GPU}}$ down to 6 to 11 ms, Python host runtime overhead unexpectedly becomes a 25% to 45% wall-clock bottleneck [1]:

1. Synchronous host-scheduler GPU bubbles: in a naive serving loop, the CPU launches step $t$ on the GPU, blocks at `.cpu()` waiting for step $t$'s sampler to produce the next token ID, then spends $T_{\text{CPU}} \approx 2.0\text{ to }4.0\text{ ms}$ in Python updating `RadixCache` page tables, checking stop strings, building step $(t + 1)$'s batch tensors, and launching step $t + 1$. During the entire $T_{\text{CPU}}$ window, every GPU Tensor Core and HBM channel sits idle at 0% utilization [1].
2. Broken UTF-8 characters (`U+FFFD` mojibake) and dropped SentencePiece prefixes on token-by-token streaming: modern byte-level BPE tokenizers (GPT-4 `o200k`, Llama-3, Qwen, DeepSeek, and GLM) split rare 3-byte CJK characters and 4-byte emojis across two or three consecutive token IDs [2, 3]. Calling `.decode("utf-8", errors="replace")` independently on each streamed token turns every split character into a replacement symbol and strips SentencePiece leading spaces, while re-decoding the entire generated history on every step burns $O(L^2)$ CPU time across 4,096 output tokens.

## Applicability

Enable 1-step future-token asynchronous CPU-GPU scheduler overlap [1] inside the engine worker process and run stateful incremental UTF-8 plus prefix-window detokenization [2] inside a dedicated detokenizer IPC worker across all streaming LLM deployments:

```text
CPU Thread (Step t+1 prep) : [Schedule t+1 with negative future_slot IDs] --> [Enqueue Resolve + Forward t+1]
GPU Stream (Continuous)    : [======== Forward + Sample Step t ========][Resolve (<5us)][==== Forward t+1 ====]
Detokenizer Worker (IPC)   : Receive batch token_ids -> bounded context window + UTF-8 buffer -> flush text
```

When structured grammar automata require knowing step $t$'s exact sampled token ID on the CPU before computing step $(t + 1)$'s vocabulary bitmask, either use device-side mask lookup or confine host synchronization strictly to grammar-constrained requests.

## Principles and Analysis

### Timeline Equation for 1-Step Future-Token Overlap

In a synchronous engine loop with CPU scheduling overhead $T_{\text{CPU}}$, GPU forward-plus-sample execution $T_{\text{GPU}}$, and D2H readback latency $\tau_{\text{sync}}$, per-step wall-clock TPOT equals the serial sum:

$$
\mathrm{TPOT}_{\text{sync}} = T_{\text{GPU}} + \tau_{\text{sync}} + T_{\text{CPU}}
$$

Inspecting the scheduler metadata prepared for step $t + 1$ reveals why the CPU does not actually need step $t$'s concrete vocabulary integer ahead of launch [1]:

1. Input token tensor `input_ids[0..B-1]` for step $t + 1$ consumes step $t$'s sampled outputs on the GPU.
2. KV page table `out_cache_loc[0..B-1]` and sequence lengths `seq_lens[0..B-1]` advance deterministically by $+1$.
3. Finished sequences hitting EOS or `max_new_tokens` retire from the batch.

Allocate a device-resident buffer `future_token_map` of length $S_{\text{future}}$. While the GPU executes step $t$, the CPU schedules step $t + 1$ immediately by placing symbolic negative slot indices $-1, \dots, -B$ into step $(t + 1)$'s `input_ids`, advancing sequence lengths by $+1$, and enqueueing a sub-5-microsecond GPU resolution kernel that replaces negative entries from `future_token_map` right ahead of step $(t + 1)$'s forward CUDA Graph on the same GPU stream [1]. Step $t$'s completion event copies sampled tokens asynchronously to pinned host RAM so the CPU checks EOS one step later, discarding the single extra speculative token on any sequence that hit EOS at step $t$. Step wall-clock latency drops to:

$$
\mathrm{TPOT}_{\text{overlap}} = \max\!\left(T_{\text{GPU}} + \tau_{\text{resolve}}, \; T_{\text{CPU}}\right)
$$

Whenever $T_{\text{CPU}} \le T_{\text{GPU}}$ (for instance $T_{\text{CPU}} = 2.8\text{ ms}$ hidden behind $T_{\text{GPU}} = 8.4\text{ ms}$), visible CPU scheduling overhead drops from 2.8 ms (24.8% tax) down to $\tau_{\text{resolve}} \approx 0.006\text{ ms}$ (under 0.1% tax).

### Exact Finite-State UTF-8 Byte-Stream and Prefix-Window Detection

UTF-8 encodes Unicode scalar values in 1 to 4 bytes with self-synchronizing prefix bit patterns [3]:

| Leading Byte Range | Sequence Byte Length $m$ | Continuation Bytes Required |
| --- | --- | --- |
| `0x00 .. 0x7F` (high bit 0) | 1 byte (ASCII) | 0 |
| `0xC2 .. 0xDF` (high bits 110) | 2 bytes | 1 byte in `0x80..0xBF` (high bits 10) |
| `0xE0 .. 0xEF` (high bits 1110) | 3 bytes (includes most CJK) | 2 bytes in `0x80..0xBF` |
| `0xF0 .. 0xF4` (high bits 11110) | 4 bytes (emojis, supplementary planes) | 3 bytes in `0x80..0xBF` |

When raw BPE byte chunks arrive incrementally into pending byte buffer $b[0 \dots n - 1]$, inspect at most the final 3 bytes $b[\max(0, n - 3) \dots n - 1]$. If the last non-continuation lead byte at index $j$ expects sequence length $m(b[j]) > n - j$ and every trailing byte $b[j+1 \dots n-1]$ is a continuation byte (`(byte & 0xC0) == 0x80`), then $b[j \dots n - 1]$ is a valid incomplete UTF-8 prefix awaiting the next token [3]. Emit `b[:j].decode("utf-8")` immediately and retain the 1 to 3 trailing bytes $b[j:]$ in $O(1)$ state for step $t + 1$.

To preserve SentencePiece leading-space subword rules in $O(1)$ cost per step (where decoding two adjacent tokens together preserves the leading space on `" world"` whereas decoding the current token alone strips it to `"world"`), evaluate the subword decoder over a bounded rolling suffix window of at most 6 recent tokens and slice off the already-buffered byte offset [2].

## Method and Implementation

The companion directory packages the 1-step `future_token_ids` overlapped scheduler simulator and the bounded-window UTF-8 detokenizer in [overlap_and_utf8.py](./zero-overhead-host-overlap-and-incremental-detokenization/overlap_and_utf8.py) alongside its sub-second falsification probe in [verify_probe.py](./zero-overhead-host-overlap-and-incremental-detokenization/verify_probe.py). The core byte-boundary scanner and incremental detokenizer handle both split multi-byte codepoints and SentencePiece prefix windows in $O(1)$ work per token [2, 3]:

```python
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence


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


def decode_incremental_stream(
    token_ids: Sequence[int],
    vocab_bytes: Mapping[int, bytes],
    *,
    subword_decoder: Callable[[Sequence[int]], bytes] | None = None,
) -> str:
    """Stream-decode `token_ids` in O(1) per token without split-UTF-8 mojibake or lost spaces."""
    pending = bytearray()
    window: list[int] = []
    emitted_window_bytes = 0
    chunks: list[str] = []
    for tid in token_ids:
        if subword_decoder is not None:
            if len(window) >= 6:
                emitted_window_bytes = max(0, emitted_window_bytes - len(subword_decoder(window[:-2])))
                window = window[-2:]
            window.append(tid)
            raw_win = subword_decoder(window)
            pending.extend(raw_win[emitted_window_bytes:])
            emitted_window_bytes = len(raw_win)
        else:
            pending.extend(vocab_bytes[tid])
        cut = find_complete_utf8_prefix_len(pending)
        if cut > 0:
            chunks.append(bytes(pending[:cut]).decode("utf-8", errors="replace"))
            del pending[:cut]
    if pending:
        chunks.append(bytes(pending).decode("utf-8", errors="replace"))
    return "".join(chunks)
```

Run the standalone falsification probe to confirm $>1.30\times$ host-overlap speedup (lifting GPU utilization from 74% above 99%), CPU-bound bottleneck detection when $T_{\text{CPU}} > T_{\text{GPU}}$, lossless 1-byte-split CJK and emoji reconstruction, and SentencePiece leading-space preservation:

```bash
python3 knowledge/inference/host-streaming/zero-overhead-host-overlap-and-incremental-detokenization/verify_probe.py
```

## Experimental Setup

SGLang's zero-overhead batch scheduler [1] and `DetokenizerManager` multiprocess ZMQ pipeline [2] were evaluated across Llama-3-8B/70B and DeepSeek-V2/V3 on H100 GPUs. Hiding 2.2 to 3.8 ms of Python scheduler metadata preparation behind 7 to 12 ms GPU steps lifted end-to-end token throughput by 1.25x to 1.42x on models where GPU step time approaches Python CPU dispatch cost.

### Baseline Credibility and Conditional Premises

Two system conditions govern host-overlap effectiveness. First, overlap hides $\min(T_{\text{CPU}}, T_{\text{GPU}})$, never more: if Python garbage collection, synchronous HTTP JSON serialization inside the worker thread, or unvectorized loops push $T_{\text{CPU}} > T_{\text{GPU}}$ (common on fast 3.5 ms speculative cycles), the engine becomes CPU-bound even with overlap active. Offload HTTP/SSE serialization, tokenization, and detokenization onto separate OS processes communicating via ZMQ batched frames [2]. Second, in multi-token speculative decoding ($s_q = 6$ MTP or EAGLE) where accepted token count varies dynamically on the GPU at step $t$, step $(t + 1)$'s CUDA Graph must read device-resident `seq_lens` updated in place on the GPU by step $t$'s verification kernel ([device-cycle-graphs-and-draft-vocabulary-pruning](../speculative-decoding/device-cycle-graphs-and-draft-vocabulary-pruning.md)).

## Results and Boundaries

Decoupling CPU scheduling and UTF-8 streaming from per-step GPU synchronization closes the host runtime bottleneck:

| Host Runtime Architecture ($T_{\text{GPU}} = 8.4\text{ ms}$, $T_{\text{CPU}} = 2.8\text{ ms}$) | Per-Step TPOT | Active GPU Utilization | Split-Token CJK, Emoji & Space Fidelity |
| --- | --- | --- | --- |
| Synchronous `.cpu()` loop + per-token `.decode()` | 11.35 ms | 74.0% (26% bubble) | Corrupted (`U+FFFD` mojibake & lost spaces) |
| Synchronous loop + full-history $O(L^2)$ re-decode | $>11.4$ ms ($+O(L)$ drift) | 73% (degrades past 4K) | Clean text, quadratic CPU burn |
| 1-step `future_token_ids` overlap + $O(1)$ prefix/UTF-8 buffer [1, 2] | 8.41 ms ($1.35\times$ faster) | $>99.0\%$ ($<0.1\%$ bubble) | 100% lossless in $O(1)$ CPU per step |

### Crossover When EOS Over-Generation Mutates Shared External State

Because the CPU learns that sequence $i$ emitted EOS at step $t$ only after step $t + 1$ has already been enqueued on the GPU, sequence $i$ occupies one phantom slot during step $t + 1$ and writes one extra KV token at position $L_{\text{final}} + 1$ [1]. Truncating `output_tokens` at the EOS index and setting `RadixCache` insertion length strictly to $L_{\text{final}}$ makes the 1-step overshoot invisible to callers and downstream prefix cache hits.

## Pitfalls and Troubleshooting

### Accidental Hidden Device-to-Host Syncs Inside the Model Forward Pass

A single stray scalar readback (such as `tensor.item()` or `.cpu()`) inside the forward pass forces a synchronous stream wait mid-enqueue, collapsing the 1-step asynchronous lookahead pipeline back into serial execution. Verify host-device overlap in Nsight Systems or `mcprof` traces by confirming that CPU graph launch markers for step $t + 1$ precede GPU kernel completion for step $t$.

### Overwriting `future_token_map` Slots Across Double-Buffered Steps

If step $t$ writes sampled outputs into `future_token_map[1..B]` while step $(t + 1)$'s batch reorders active request indices before step $(t + 1)$'s resolution kernel reads `future_token_map`, slot collisions read the wrong request's token. Double-buffer `future_token_map` across even and odd steps [1] so write and read banks never alias.

### Streaming Stop-String Suppression Flashing Partial Stop Sequences to Clients

When a client specifies a multi-token stop sequence such as `stop=["</tool_call>"]`, streaming out early fragments over Server-Sent Events immediately upon UTF-8 completion leaks partial stop text before the engine detects the closing tag three tokens later [2]. Hold back trailing text inside the detokenizer whenever it matches a proper prefix of any registered `stop` string, flushing held text immediately if the next token diverges.

## Related Work

vLLM V1 [4] and TensorRT-LLM C++ executor threads reduce host overhead via persistent input-preparation buffers and compiled C++ loops, while SGLang's `future_token_ids` overlap [1] achieves under 0.1% GPU idle time inside a Python control plane. HuggingFace `TextIteratorStreamer` re-decodes sliding token windows, whereas `DetokenizerManager` [2] combines bounded subword prefix windows with exact UTF-8 byte boundary buffering.

Within `knowledge/inference/`, combine host-device overlap with multi-step device-resident speculative cycles in [device-cycle-graphs-and-draft-vocabulary-pruning](../speculative-decoding/device-cycle-graphs-and-draft-vocabulary-pruning.md), align pre-allocated graph buffers via [workload-aligned-cuda-graph-bucketing-and-pool-lifetimes](../compiler-runtime/workload-aligned-cuda-graph-bucketing-and-pool-lifetimes.md), and schedule dynamic prefill chunks inside the overlapped CPU tick via [chunked-prefill-budgets-and-kv-watermark-admission](../engine-scheduling/chunked-prefill-budgets-and-kv-watermark-admission.md).

## References

- [1] Lianmin Zheng et al., "SGLang: Efficient Execution of Structured Language Model Programs," Advances in Neural Information Processing Systems 37 (NeurIPS 2024), and Zero-Overhead Batch Scheduler (`run_overlap_loop`). [arXiv:2312.07104](https://arxiv.org/abs/2312.07104); [sgl-project/sglang@75fada63 (scheduler.py)](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/srt/managers/scheduler.py)
- [2] SGLang Incremental UTF-8 and Subword Prefix-Window Streaming Detokenizer (`DetokenizerManager`). [sgl-project/sglang@75fada63 (detokenizer_manager.py)](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/srt/managers/detokenizer_manager.py)
- [3] The Unicode Consortium, "The Unicode Standard, Version 15.1," Chapter 3 Section 3.9 UTF-8 Well-Formed Byte Sequences (Table 3-7). [unicode.org/versions/Unicode15.1.0](https://www.unicode.org/versions/Unicode15.1.0/ch03.pdf)
- [4] vLLM V1 Asynchronous Engine and Persistent Input Preparation Architecture. [vllm-project/vllm@a29e776c](https://github.com/vllm-project/vllm/tree/a29e776c)
