<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Hot-Rebind Live Serving Code by Hardware Binding Radius with Synchronized Multi-Graph Recapture

Classifying serving-engine edits by their hardware binding radius lets resident GPU workers update host-read scheduler policies in under 0.1 seconds and swap graphed Python or kernel callables in 1.5 to 5.6 seconds without reloading multi-hundred-gigabyte checkpoints. Synchronizing target and speculative device-graph recapture under copy-in Custom AllReduce, pointer-layout, and mutable-cache rollback guards prevents stale-graph replay, fixed IPC table overflow, and silent warm-state drift.

## Motivation

Iterative optimization of 70B to 1T parameter language model serving engines tests dozens of localized changes across continuous-batching admission rules, attention wrappers, Triton or C++ kernels, and speculative verification loops. None of these edits alter pretrained weights or communicator ranks, yet treating the server as an opaque OS process turns every 15-line patch into a 60 to 330 second restart spent rereading weights, re-establishing collectives, and warming JIT caches.

Calling Python's standard `importlib.reload()` inside a live multi-GPU worker fails or silently corrupts measurements across both CPU and device layers:

- Duplicate registrations and frozen graph nodes: re-executing top-level module definitions triggers duplicate C++ operator registration errors in `torch.library` while leaving already instantiated objects bound to old methods, and replaying a captured CUDA, HIP, MACA, or Ascend ACL Graph launches frozen GPU kernel nodes without running Python `forward` code.
- Stale speculative runners and IPC table exhaustion: recapturing only the target decode graph leaves EAGLE, MTP, or DFLASH draft runners replaying stale kernels [1, 4], while registered Custom AllReduce capture consumes an unfreed row in a fixed-size IPC rank-data table on every recapture until overflowing after 20 to 60 swaps [3].
- Unrolled mutable state and frozen closures: mutating the tuple arity of a module-level cache dictionary breaks LIFO function-pointer rollback, while methods bound via `functools.partial` at `__init__` or infinite-loop daemon threads continue running pre-patch code frames silently.

## Applicability

Use binding-radius hot-rebinding during multi-trial scheduler, model-forward, kernel, or speculative-decoding optimization on resident multi-GPU engines such as SGLang, vLLM, or RSInfer whenever cold or disk-warm startup exceeds 25 seconds [1, 2]:

```text
Candidate diff --> normalized bytecode diff (0 changes -> r0 no-op)
               --> host-only knob / eager method --> r1 attr write (<0.1 s) | r2 callable swap (~1 s)
               --> graphed code / pool growth    --> r3 copy-in multi-graph recapture | r4 pool resize
               --> pointer drift / daemon loop   --> r5 escalate to clean worker restart
```

### Three-Tier Cross-Platform Applicability Scope

- Tier 1 universal core: the six-rung hardware binding-radius ladder ($r_0 \dots r_5$) [1], amortization breakeven inequality against clean restarts, By-Address parameter and slab pointer conservation, copy-in IPC row conservation [3], capture invocation liveness counters $c(f) \ge 1$, and mandatory cold-start confirmation of promoted frontier milestones hold across all device-graph backends and serving engines.
- Tier 2 recalibrated parameters: measure clean worker restart latency $T_{\text{boot}}$ (disk-warm versus `/dev/shm` IPC weight daemon), multi-graph recapture latency $T_{\text{swap}}(B_{\text{graphs}})$ across captured batch buckets, escalation probability $p_{\text{esc}}$, and fixed IPC rank-table capacity $S_{\max}$.
- Tier 3 Python and compiler runtime constraints: escalate directly to $r_5$ clean restarts when an edit alters frozen dataclass fields, mutates methods frozen inside `functools.partial` instance attributes, modifies infinite daemon loops in background transfer threads, alters parent-process `DataParallelController` ZMQ protocols, or targets subgraphs inlined into cached TorchInductor FX binaries.

## Principles and Analysis

### Hardware Binding Radii and the Six-Rung Action Ladder

Let $\operatorname{ptr}(B) = B.\text{data\_ptr}()$ denote the virtual GPU base address of any persistent tensor slab $B$ bound inside attention metadata or captured device graphs. Following RSInfer [1] and SGLang's hot-reload runner architecture [2], worker mutations partition into six ordered action rungs $r_0$ through $r_5$:

| Action Rung | Hardware Binding Mechanism | Representative Symbols | Required Update Action and Typical Latency |
| --- | --- | --- | --- |
| $r_0$ (No-op) | Comment or line-offset shift only | Docstrings, blank lines | Normalized bytecode check skips update in under 1 ms |
| $r_1$ (Live host knob) | Read dynamically by CPU Python per step | `chunked_prefill_size`, admission watermarks | Write live attribute in under 0.1 s with zero recapture |
| $r_2$ (Eager callable) | Dispatched dynamically outside static graphs | Sampler post-processors, ungraphed helpers | Rebind callable and clear leaf JIT caches in 0.5 to 1.5 s |
| $r_3$ (By-value graphed) | Frozen inside captured target and draft graphs | Layer `forward`, attention wrappers, `@triton.jit` | Rebind callables, evict transitive JIT caches, recapture all graphs under `copy_in` in 1.5 to 5.6 s |
| $r_4$ (By-address resize) | Raw device pointers $\operatorname{ptr}(B)$ stored in graphs | Plain Transformer `ReqToTokenPool` capacity | Drain active requests, grow slab via `.resize_()`, and recapture |
| $r_5$ (Process restart) | Fixed recurrent strides, daemon threads, FX binary | Hybrid state slabs, controller protocols, sticky faults | Restart worker against zero-copy `/dev/shm` IPC weight daemon |

Because attention backends and device-graph descriptors store raw virtual addresses $\operatorname{ptr}(B)$ to persistent input and output slabs, allocating a replacement tensor shifts $\operatorname{ptr}(B)$ and leaves captured kernels reading freed memory; any pointer shift outside controlled idle `.resize_()` expansion mandates $r_5$.

### Amortization Crossover Against Cached Restarts

With worker restart ready time $T_{\text{boot}}$, multi-graph swap time $T_{\text{swap}}(B_{\text{graphs}})$, one-time hook setup $T_{\text{setup}}$, and escalation fraction $p_{\text{esc}} \in [0, 1]$, cumulative wall-clock time saved across $K$ trials is $\Delta T(K) = K T_{\text{boot}} - \big(T_{\text{boot}} + T_{\text{setup}} + K (T_{\text{swap}}(B_{\text{graphs}}) + p_{\text{esc}} T_{\text{boot}})\big)$. Hot-rebinding beats clean restarts ($\Delta T(K) > 0$) if and only if:

$$
(1 - p_{\text{esc}}) T_{\text{boot}} > T_{\text{swap}}(B_{\text{graphs}}) + \frac{T_{\text{boot}} + T_{\text{setup}}}{K}
$$

On a 475.2 GiB MoE model where $T_{\text{boot}} = 325.9\text{ s}$, $T_{\text{swap}} = 5.18\text{ s}$, and $p_{\text{esc}} = 0.05$ [1], hot-rebinding breaks even on trial $K = 2$. Conversely, on a small proxy model with IPC weight caching where $T_{\text{boot}} = 3.5\text{ s} < T_{\text{swap}} = 4.2\text{ s}$, clean restarts strictly dominate.

### Conservation Laws for Multi-Rank Recapture and LIFO Rollback

Four deterministic invariants prevent silent corruption across $K$ consecutive swaps on world size $W$:

- Parameter and pointer conservation: snapshot $\mathcal{L}(M) = \big((n_i, \operatorname{ptr}(p_i), \operatorname{shape}(p_i), \operatorname{stride}(p_i), \operatorname{dtype}(p_i))\big)_{i=1}^{P}$ across all $P$ parameters and persistent slabs, verifying $\mathcal{L}(M_{\text{post}}) = \mathcal{L}(M_{\text{ref}})$ after every recapture and rollback [3].
- Custom AllReduce IPC row conservation: registered capture grows IPC rows linearly as $S_{\text{IPC}}(K) = S_0 + K \cdot C_{\text{coll}} \cdot B_{\text{graphs}}$ until overflowing $S_{\max}$. Toggling `enable_register_for_capturing = False` during hot recapture switches to `copy_in` mode and holds $S_{\text{IPC}}(K) = S_0$ across arbitrary $K$ [3].
- Capture invocation liveness: wrapping each rebound callable $f$ in counter $c(f)$ verifies $c(f) \ge 1$ during recapture, immediately catching FX-inlined subgraphs, dead branches, or `functools.partial` instance closures that bypassed module symbol rebinding.
- Mutable cache schema immutability: function-pointer LIFO rollback restores code objects without reverting in-place mutations to module-level cache dictionaries; changing cached tuple arity (such as 2-tuples to 3-tuples) crashes the baseline caller with `ValueError` upon rollback unless cache keys are versioned or cleared atomically in the undo stack.

## Method and Implementation

Upstream module coordinates are listed in [code_refs.md](./in-process-binding-radius-hot-reload/code_refs.md). Install a lazy `sys.meta_path` post-import finder so worker processes patch scheduler hooks only after spawned child ranks import the scheduler, never initializing CUDA inside `sitecustomize.py`. Wrap collective graph recapture inside a Gloo CPU `dist.monitored_barrier` [2, 5], tear down speculative and target graph runners together [4], break runner-to-backend reference cycles, and snapshot mutable cache schemas before recapturing under `copy_in` mode.

The companion directory packages the instance-isolated transaction engine in [hot_transaction.py](./in-process-binding-radius-hot-reload/hot_transaction.py) and its six-scenario falsification probe in [verify_probe.py](./in-process-binding-radius-hot-reload/verify_probe.py):

```python
from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

import numpy as np


class ColdRestartRequiredError(RuntimeError):
    """Raised when an edit shifts By-Address pointers, skips capture, or mutates cache schemas."""


class RecapturableWorker(Protocol):
    """Structural runtime contract satisfied by `ResidentSpeculativeWorker`."""

    weight_scale: np.ndarray

    def recapture_device_graphs(self, *, include_speculative: bool, use_copy_in: bool) -> None: ...
    def matches_reference_layout(self) -> bool: ...


def commit_recapture_with_guards(
    worker: RecapturableWorker,
    undo_stack: list[Callable[[], None]],
    call_counts: dict[str, int],
    *,
    recapture_speculative: bool,
) -> None:
    """Recapture device graphs under `copy_in` and roll back atomically if any guard trips."""
    saved_weight_scale = worker.weight_scale
    undo_stack.append(lambda scale=saved_weight_scale: setattr(worker, "weight_scale", scale))
    try:
        worker.recapture_device_graphs(include_speculative=recapture_speculative, use_copy_in=True)
        if not worker.matches_reference_layout():
            raise ColdRestartRequiredError("By-Address parameter or static slab pointer drifted.")
        dead_symbols = [sym for sym, count in call_counts.items() if count == 0]
        if dead_symbols:
            raise ColdRestartRequiredError(f"Rebound symbols never ran: {dead_symbols}")
    except Exception:
        for undo in reversed(undo_stack):
            undo()
        worker.recapture_device_graphs(include_speculative=True, use_copy_in=True)
        raise
```

Run the standalone falsification probe to verify the fast-boot proxy crossover, $r_0 / r_1$ zero-recapture routing, stale speculative graph detection (`call_counts == 0`), 60-swap `copy_in` IPC slot conservation (holding at 2 of 32 rows) with peer-worker isolation, pointer-drift rollback, and mutable cache tuple-arity rollback safety:

```bash
python3 -B knowledge/inference/compiler-runtime/in-process-binding-radius-hot-reload/verify_probe.py
```

## Experimental Setup

Primary latency and safety measurements come from the RSInfer evaluation [1] across three deployments compared against SGLang 0.5.23 and vLLM 0.26.0: 27B hybrid linear-attention Qwen3.8 in 55.6 GiB BF16 on one SM100 GPU across 20 updates; 552B MoE plus 196B Engram DS4.1 in 475.2 GiB FP8/NVFP4 across four NVLink-5 SM100 GPUs under DP4+EP4 across 95 live updates; and 1.0T MiMo2.6 in 550 GiB MXFP4 MoE across four SM103 GPUs under TP4+EP4 with 5-layer DFLASH speculative graphs over 12 hours. Multi-rank barrier, `functools.partial` closure freezing, persistent transfer-thread frame retention, and mutable cache rollback edge cases were cross-checked against SGLang's hot-reload architecture [2, 3] and a 24-GPU $3 \times 8$ 1P2D multi-node speculative serving campaign where clean cold restarts took 128 to 306 seconds.

## Results and Boundaries

Binding-radius hot-rebinding eliminates multi-minute restart overhead during rapid screening while bounding steady-state dispatch polling to 3.41 $\mu$s per decode step [1]:

| Deployment and Topology | Clean / Disk-Warm Restart | Light $r_1$-$r_2$ Swap | Full $r_3$ Multi-Graph Swap | Multi-Update Campaign Outcome |
| --- | --- | --- | --- | --- |
| 1xSM100 Qwen3.8 (27B BF16) [1] | 71.4 to 99.0 s | 1.00 s (live, zero drain) | 1.00 to 2.22 s | 300/300 bit-exact greedy outputs |
| 4xSM100 DS4.1 (475 GiB, DP4+EP4) [1] | 325.9 s | 2.60 s median | 5.18 s median (16 buckets) | 95 updates in 10.7 min vs >6.7 h restarts |
| 4xSM103 MiMo2.6 (1.0T, TP4+EP4 + DFLASH) [1] | >300 s | ~2.8 s | ~5.6 s (target + 5-layer draft) | 12-hour live run, 0 IPC table overflows |
| 24-GPU 1P2D hybrid MoE + 5-step NextN | 128 to 306 s (`cold_start`) | <0.2 s policy knob | 4.5 to 11.2 s recapture | Fast screening; all promoted frontiers verified on `cold_start` |

### Three-Tier Boundary Summary

- Tier 1 universal crossovers: use hot-rebinding strictly for fast exploratory screening when $(1 - p_{\text{esc}}) T_{\text{boot}} > T_{\text{swap}}$, and always re-verify promoted frontier milestones under a clean `cold_start` process to expose uninitialized-memory bugs masked by pre-populated warm GPU buffers [1].
- Tier 2 hardware recalibration: against an active `/dev/shm` zero-copy IPC weight daemon where restarts take 15 to 25 seconds, hot-rebind speedup narrows from 32x..99x to 4x..12x. Release all target, prefill, speculative draft, and `MetadataGlueGraph` runners before calling `empty_cache()` to hold HBM leakage at 0 GiB [1, 5].
- Tier 3 runtime escalation rules: force $r_5$ clean restarts whenever edits touch frozen graph metadata structs, parent-process ZMQ control step strides (`DataParallelController`), infinite-loop background transfer worker threads, or `TorchInductor` FX-cached binaries.

## Pitfalls and Troubleshooting

### Partial-Rank Eager Fallback Deadlocks and Parent-Worker Protocol Drift

Enabling `eager_fallback=True` when a candidate forward pass raises an exception on rank 0 while succeeding on rank 1 causes mismatched collectives that hang until timeout [2]. Guard collective capture exits with Gloo `dist.monitored_barrier` [2, 5]. Similarly, toggling DP local-control ZMQ fan-out via worker hot-rebinding leaves the un-restarted parent controller broadcasting at the old step stride (`step=16` instead of `step=1`), dropping control messages on 15 of 16 ranks; protocol changes require a full restart.

### Frozen `functools.partial` Attributes, Persistent Daemon Loops, and Mutable Cache Tuples

Hot-rebinding updates module and class function attributes without rebuilding `functools.partial` callables bound onto live layer instances at initialization, and never replaces the outer stack frame of a running infinite-loop background thread (`transfer_worker`). Equally, mutating a module-level cache dictionary's tuple length in place causes `HotRebindTransaction.rollback()` to crash with `ValueError` when restored baseline functions unpack the mutated cache entry. Snapshot or clear touched module caches inside the LIFO undo stack.

### Stale Inlined Triton Helpers, FX Binaries, and Dirty Runner Buffer Contamination

Editing an inner `@triton.jit` helper leaves outer Triton callers executing old inlined binaries unless transitive kernel caches and `importlib.invalidate_caches()` clear together. Meanwhile, compiled TorchDynamo subgraphs replay cached FX binaries without invoking rebound Python functions ($c(f) = 0$). Never chain a second hot-swap trial onto a dirty worker whose runner buffer references were mutated in place by a failed cross-graph experiment.

## Related Work

Out-of-process zero-copy GPU IPC weight daemons reload checkpoints in under 1 second on full worker restarts and serve as the $r_5$ fallback whenever sticky CUDA faults, daemon-thread edits, or topology reshards preclude in-process hot-rebinding. Leaf C++ extension reloaders swap shared-object kernels under versioned module names, whereas binding-radius hot-rebinding coordinates cross-module Python hooks, scheduler policies, and multi-graph speculative runners atomically [1, 2].

Within `knowledge/inference/`, size captured batch buckets and memory pools with [workload-aligned-cuda-graph-bucketing-and-pool-lifetimes](../compiler-runtime/workload-aligned-cuda-graph-bucketing-and-pool-lifetimes.md), coordinate multi-step draft and glue-graph runners with [device-cycle-graphs-and-draft-vocabulary-pruning](../speculative-decoding/device-cycle-graphs-and-draft-vocabulary-pruning.md), and verify dual-state KL parity plus cold-start reproducibility via [critical-path-roofline-and-teacher-forced-kl-verification](../measurement-simulation/critical-path-roofline-and-teacher-forced-kl-verification.md).

## References

- [1] RSInfer: Rethinking Inference Infrastructure When AI Agents Become the Systems Engineers (2026), Sections 4.1-4.3 binding-radius action ladder and Section 6 multi-GPU evaluation. [arXiv:2612.05815](https://arxiv.org/abs/2612.05815); [open-agent-infra/RSInfer@502a47ae](https://github.com/open-agent-infra/RSInfer/tree/502a47ae)
- [2] SGLang Forward Hot-Reload Coordinator (`_await_every_rank` Gloo monitored barrier and multi-rank graph recapture). [sgl-project/sglang@75fada63 (forward_hot_reload.py)](https://github.com/sgl-project/sglang/blob/75fada63/examples/plugins/forward_hot_reload/sglang_forward_hot_reload/forward_hot_reload.py)
- [3] SGLang Hot-Reload Custom AllReduce Copy-In IPC Guard and Process State Conservation Checks. [sgl-project/sglang@75fada63 (custom_allreduce.py)](https://github.com/sgl-project/sglang/blob/75fada63/examples/plugins/forward_hot_reload/sglang_forward_hot_reload/custom_allreduce.py); [process_state_guard.py](https://github.com/sgl-project/sglang/blob/75fada63/examples/plugins/forward_hot_reload/sglang_forward_hot_reload/process_state_guard.py)
- [4] SGLang EAGLE Speculative Draft CUDA Graph Runner and Capture Lifecycle. [sgl-project/sglang@75fada63 (eagle_draft_cuda_graph_runner.py)](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/srt/speculative/eagle_draft_cuda_graph_runner.py)
- [5] PyTorch Distributed Collectives (`monitored_barrier`) and CUDA Graph Memory Pool Semantics. [PyTorch torch.distributed Documentation](https://pytorch.org/docs/stable/distributed.html); [PyTorch CUDA Graphs Notes](https://pytorch.org/docs/stable/notes/cuda.html#cuda-graphs)
