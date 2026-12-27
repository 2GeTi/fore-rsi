<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Hot-Rebind Live Serving Code by Hardware Binding Radius with Synchronized Multi-Graph Recapture

Classifying serving-engine edits by their hardware binding radius lets resident GPU workers update host-read scheduler policies in under 0.1 seconds and swap graphed Python or kernel callables in 1.5 to 5.6 seconds without reloading multi-hundred-gigabyte checkpoints. Synchronizing target and speculative device-graph recapture under copy-in Custom AllReduce and pointer-layout guards prevents stale-graph replay, fixed IPC table overflow, and silent warm-state drift.

## Motivation

Iterative optimization of 70B to 1T parameter language model serving engines tests dozens of localized changes across continuous-batching admission rules, attention wrappers, Triton or CUDA kernels, and speculative verification loops. None of these edits alter pretrained weights or communicator ranks, yet treating the server as an opaque OS process turns every 15-line patch into a 60 to 330 second restart spent rereading weights, re-establishing collectives, and warming JIT caches.

Calling Python's standard `importlib.reload()` inside a live multi-GPU worker fails or silently corrupts measurements for structural reasons across both CPU and device layers. Eagerly importing engine modules inside `sitecustomize.py` initializes CUDA in the parent launcher before worker spawn and crashes multi-rank startup. Re-executing top-level module definitions triggers duplicate C++ operator registration errors in `torch.library` while leaving already instantiated scheduler and model-runner objects bound to old class methods. Even when Python callables update cleanly, replaying a captured CUDA, HIP, MACA, or Ascend ACL Graph launches the frozen GPU kernel nodes and raw device pointers recorded at boot, executing Python `forward` code zero times.

Two further traps appear specifically in multi-rank and speculative serving. Speculative pipelines such as EAGLE, MTP, and DFLASH hold separate draft, verify, and supergraph runners [1, 4]; recapturing only the target decode graph leaves draft runners replaying stale kernels or falling back to eager mode. Meanwhile, SGLang's default Custom AllReduce capture mode consumes a fresh unfreed row in a fixed-size IPC rank-data table on every graph recapture, crashing the worker with an IPC rank-buffer overflow after 20 to 60 swaps [3].

## Applicability

Use binding-radius hot-rebinding during multi-trial scheduler, model-forward, kernel, or speculative-decoding optimization on resident multi-GPU engines such as SGLang, vLLM, or RSInfer whenever cold or disk-warm startup exceeds 25 seconds.

The target edit must preserve pretrained weight values, parallelism world sizes across tensor, data, expert, and pipeline dimensions, and fixed recurrent memory slab geometries. Escalate directly to a cached worker restart in three situations: when the edited Python method was already traced and inlined into a `torch.compile` TorchInductor FX artifact without re-tracing, when an out-of-bounds custom kernel triggers a sticky asynchronous CUDA context trap, or when evaluating a small proxy model whose shared-memory IPC restart already finishes faster than multi-bucket graph recapture.

## Principles and Analysis

Safe in-process evolution separates long-lived GPU state (weights, paged KV slabs, and collective communicators) from stateless execution logic. Every candidate edit routes to the lightest safe action rung determined by how hardware reads the modified symbol:

```text
Candidate diff --> normalized bytecode diff (0 changes -> r0 no-op)
               --> host-only knob / eager method --> r1 attr write (<0.1 s) | r2 callable swap (~1 s)
               --> graphed code / pool growth    --> r3 copy-in multi-graph recapture | r4 pool resize
               --> pointer drift / FX-inlined    --> r5 escalate to cached worker restart
```

### Hardware Binding Radii and the Six-Rung Action Ladder

Let $\operatorname{ptr}(B) = B.\text{data\_ptr}()$ denote the virtual GPU base address of any persistent tensor slab $B$ bound inside attention metadata or captured device graphs. Following RSInfer [1] and SGLang's hot-reload runner architecture [2], worker mutations partition into six ordered action rungs $r_0$ through $r_5$:

| Action Rung | Hardware Binding Mechanism | Representative Symbols | Required Update Action and Typical Latency |
| --- | --- | --- | --- |
| $r_0$ (No-op) | Comment or line-offset shift only | Docstrings, blank lines | Normalized bytecode check skips update in under 1 ms |
| $r_1$ (Live host knob) | Read dynamically by CPU Python per step | `chunked_prefill_size`, admission watermarks | Write live attribute in under 0.1 s with zero recapture |
| $r_2$ (Eager host/device callable) | Dispatched dynamically outside static graphs | Sampler post-processors, ungraphed prefill helpers | Rebind callable and clear leaf JIT caches in 0.5 to 1.5 s |
| $r_3$ (By-value graphed code) | Frozen inside captured target and draft graphs | Layer `forward`, attention wrappers, `@triton.jit` kernels | Rebind callables, evict transitive JIT caches, recapture all graphs under `copy_in` in 1.5 to 5.6 s |
| $r_4$ (By-address pool resize) | Raw device pointers $\operatorname{ptr}(B)$ stored in graphs | Plain Transformer `ReqToTokenPool` capacity | Drain active requests, grow slab via `.resize_()`, and recapture graphs |
| $r_5$ (Process restart) | Fixed recurrent slab strides, rank topology, or FX binary | Hybrid Mamba slabs, TP/EP world size, sticky CUDA faults | Restart worker against zero-copy `/dev/shm` IPC weight daemon |

Notice the strict boundary between $r_4$ and $r_5$: attention backends and CUDA Graph descriptors store raw virtual device pointers $\operatorname{ptr}(B)$ to persistent input and output slabs. Allocating a new tensor shifts $\operatorname{ptr}(B)$ and leaves captured kernels reading freed addresses, so any pointer shift outside controlled idle `.resize_()` expansion mandates $r_5$.

### Amortization Crossover Against Cached Restarts

Hot-rebinding is an optimization over restarts, never an end in itself. Let $T_{\text{boot}}$ denote clean worker restart ready time including any active `/dev/shm` IPC weight cache, $T_{\text{swap}}(B_{\text{graphs}})$ denote multi-graph hot-rebind and recapture time across $B_{\text{graphs}}$ batch buckets, $T_{\text{setup}}$ denote one-time hook setup cost, and $p_{\text{esc}} \in [0, 1]$ denote the fraction of edits that trip state or FX guards and therefore pay both $T_{\text{swap}}$ and $T_{\text{boot}}$. Across $K$ trials, cumulative wall-clock time saved $\Delta T(K)$ is:

$$
\Delta T(K) = K \cdot T_{\text{boot}} - \Big(T_{\text{boot}} + T_{\text{setup}} + K \big(T_{\text{swap}}(B_{\text{graphs}}) + p_{\text{esc}} T_{\text{boot}}\big)\Big)
$$

Hot-rebinding beats clean restarts ($\Delta T(K) > 0$) if and only if:

$$
(1 - p_{\text{esc}}) T_{\text{boot}} > T_{\text{swap}}(B_{\text{graphs}}) + \frac{T_{\text{boot}} + T_{\text{setup}}}{K}
$$

On a 475.2 GiB MoE model where $T_{\text{boot}} = 325.9\text{ s}$, $T_{\text{swap}} = 5.18\text{ s}$, and $p_{\text{esc}} = 0.05$ [1], hot-rebinding breaks even on trial $K = 2$ and saves over six hours across a 95-trial campaign. Conversely, on a small proxy model with IPC weight caching and eager execution where $T_{\text{boot}} = 3.5\text{ s}$ while recapturing 32 speculative buckets takes $T_{\text{swap}} = 4.2\text{ s}$, $\Delta T(K) < 0$ for every $K$, and clean restarts win.

### Conservation Laws for Multi-Rank Recapture

Three deterministic invariants prevent silent corruption across $K$ consecutive swaps on world size $W$.

First, parameter and flag conservation defines the parameter layout tuple $\mathcal{L}(M) = \big((n_i, \operatorname{ptr}(p_i), \operatorname{shape}(p_i), \operatorname{stride}(p_i), \operatorname{dtype}(p_i))\big)_{i=1}^{P}$ across all $P$ named parameters $p_i$. Every swap and rollback verifies $\mathcal{L}(M_{\text{post}}) = \mathcal{L}(M_{\text{ref}})$ alongside global floating-point precision and determinism flags [3].

Second, Custom AllReduce IPC row conservation bounds fixed table usage. Under SGLang's default registered capture, consumed IPC rows grow linearly as $S_{\text{IPC}}(K) = S_0 + K \cdot C_{\text{coll}} \cdot B_{\text{graphs}}$ across $C_{\text{coll}}$ captured collectives per graph, overflowing table capacity $S_{\max}$ at $K \approx \lfloor (S_{\max} - S_0) / (C_{\text{coll}} B_{\text{graphs}}) \rfloor$. Temporarily setting `enable_register_for_capturing = False` during hot recapture copies inputs into the pre-exchanged initialization buffer and holds $S_{\text{IPC}}(K) = S_0$ for arbitrary $K$ [3].

Third, capture invocation counting wraps each rebound callable $f$ in a counter $c(f)$. During graph recapture or a single eager probe request, every active code path executes at least once, yielding $c(f) \ge 1$. Observing $c(f) = 0$ immediately falsifies path liveness and exposes dead branches or FX-inlined subgraphs before full benchmarks run.

## Method and Implementation

### Production Multi-Rank Handshake and Rollback Flow

```text
Idle check + cache flush --> Gloo monitored_barrier --> teardown draft & target graph pools
                         --> instance hook rebind + copy_in recapture --> verify ptrs & call_counts
                                                                      +-> LIFO undo + clean recapture
```

Install a lazy `sys.meta_path` post-import finder gated by `FORERSI_SGLANG_HOT_HOOK=1` so worker processes patch scheduler control hooks only after spawned child processes import the scheduler module. Never import `torch.cuda` inside `sitecustomize.py`.

Before mutating hooks or recapturing graphs, confirm all ranks are idle, flush KV and radix caches, and synchronize devices. Wrap collective graph recapture inside a Gloo CPU `dist.monitored_barrier` [2, 5] so an exception on one rank aborts cleanly rather than stranding peers in NCCL collectives.

Tear down stale speculative graph runners [4] and clear draft sampler capture hooks before releasing target prefill and decode runners. Break runner-to-backend reference cycles and flush the caching allocator so old graph memory pools return to HBM before new graphs capture under `copy_in` mode [3, 5].

### Transaction Skeleton and Companion Probe

The companion directory packages the complete instance-isolated transaction engine in [hot_transaction.py](./in-process-binding-radius-hot-reload/hot_transaction.py) and its five-scenario falsification suite in [verify_probe.py](./in-process-binding-radius-hot-reload/verify_probe.py). The public transaction boundary binds candidate callables strictly to the target worker instance, recaptures both target and draft graphs under `copy_in` IPC conservation, checks pointer stability and non-zero capture invocation counts, and restores baseline state in LIFO order on any guard failure:

```python
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np

TransactionRung = Literal["r0_noop", "r1_live_policy", "r3_multi_graph_recapture"]


class ColdRestartRequiredError(RuntimeError):
    """Raised when an edit shifts By-Address pointers or targets an unexecuted/FX-inlined path."""


class RecapturableWorker(Protocol):
    """Structural runtime contract satisfied by `ResidentSpeculativeWorker`."""

    weight_scale: np.ndarray

    def recapture_device_graphs(self, *, include_speculative: bool, use_copy_in: bool) -> None: ...
    def matches_reference_layout(self) -> bool: ...


@dataclass(frozen=True, slots=True)
class HotTransactionReport:
    """Immutable outcome of an in-process hot-rebind and graph-recapture transaction."""

    rung: TransactionRung
    updated_policies: tuple[str, ...]
    rebound_symbols: tuple[str, ...]
    call_counts: tuple[tuple[str, int], ...]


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
        worker.recapture_device_graphs(
            include_speculative=recapture_speculative,
            use_copy_in=True,
        )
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

Run the standalone falsification probe to verify the fast-boot proxy crossover inequality, $r_0$ and $r_1$ zero-recapture routing, stale speculative graph detection (`call_counts` equal to zero), 60-swap `copy_in` IPC slot conservation (holding at 2 of 32 table rows) with sibling-worker isolation, and pointer-drift rollback:

```bash
python3 knowledge/inference/compiler-runtime/in-process-binding-radius-hot-reload/verify_probe.py
```

## Experimental Setup

Primary latency and safety measurements come from two cross-checked upstream sources.

The RSInfer evaluation [1] benchmarked three deployments against SGLang 0.5.23 and vLLM 0.26.0: 27B hybrid linear-attention Qwen3.8 in 55.6 GiB BF16 on one NVIDIA SM100 GPU across 20 update scenarios; 552B MoE plus 196B Engram DS4.1 in 475.2 GiB FP8/NVFP4 across four NVLink-5 SM100 GPUs under DP4+EP4 across 95 live updates; and 1.0T MiMo2.6 in 550 GiB MXFP4 MoE across four SM103 GPUs under TP4+EP4 with 5-layer DFLASH speculative graphs over 12 hours. Multi-rank barrier and IPC mechanics were cross-checked against SGLang's forward hot-reload plugin [2, 3].

### Baseline Credibility and Conditional Premises

RSInfer's 32x to 99x single-GPU speedup over SGLang and vLLM warm restarts [1] timed both baselines with CUDA Graphs disabled so disk reads and graph compilation would not penalize the baseline, yet those baseline runs did not attach a persistent `/dev/shm` IPC weight daemon. Against an active zero-copy IPC weight daemon on a mid-size model where restarts take 15 to 25 seconds, the hot-rebind speedup narrows to between 4x and 12x. Furthermore, upstream SGLang's minimal hot-reload plugin [2] enforces single-DP, single-PP, a Gloo CPU group, and disabled prefill CUDA Graphs because piecewise prefill graphs replay decoder layers directly without calling `model.forward`. Supporting prefill or speculative graphs requires explicitly releasing and recapturing those extra graph runners [1, 4].

## Results and Boundaries

Binding-radius hot-rebinding eliminates multi-minute restart overhead across all three evaluated deployments while keeping steady-state dispatch polling down to 3.41 microseconds per decode step [1], which accounts for under 0.07% of step time and hides behind one-step CPU-GPU overlap:

| Deployment and Topology | Disk-Warm Restart | Light $r_1$-$r_2$ Swap | Full $r_3$ Multi-Graph Swap | Multi-Update Campaign Outcome |
| --- | --- | --- | --- | --- |
| 1xSM100 Qwen3.8 (27B BF16) [1] | 71.4 to 99.0 s | 1.00 s (live, zero drain) | 1.00 to 2.22 s | 300/300 bit-exact greedy outputs |
| 4xSM100 DS4.1 (475 GiB, DP4+EP4) [1] | 325.9 s | 2.60 s median | 5.18 s median (16 graph buckets) | 95 updates in 10.7 min vs >6.7 h restarts |
| 4xSM103 MiMo2.6 (1.0T, TP4+EP4 + DFLASH) [1] | >300 s | ~2.8 s | ~5.6 s (target + 5-layer draft) | 12-hour live run with zero IPC overflow |

### Memory Reclamation and Warm-State Masking Boundaries

Destroying invalidated graphs before freeing pools, breaking runner-to-backend reference cycles, and flushing the caching allocator cuts HBM leakage from 1.36 GiB per reload down to 0 GiB, sustaining clean rollbacks at 85% HBM occupancy [1, 5]. However, pre-populated warm GPU buffers can still mask uninitialized-memory kernel bugs: in RSInfer Section 6.4 [1], one Qwen3.8 edit passed warm reloads on pre-populated buffers yet failed all 355 cold CUDA Graph replays from zeroed memory. Always validate promoted frontier milestones on a clean restart before final sign-off.

## Pitfalls and Troubleshooting

### Partial-Rank Eager Fallback Deadlocks

Enabling `eager_fallback=True` when a candidate forward pass raises an exception on rank 0 while succeeding on rank 1 causes the two tensor-parallel ranks to issue mismatched NCCL collectives and hang until watchdog timeout [2]. Keep capture strict across all ranks and guard collective capture exits with `dist.monitored_barrier` over Gloo [2, 5].

### Benchmarking Stale TorchInductor FX Artifacts

Mutating a Python `nn.Module` method already traced by TorchDynamo and recapturing only CUDA Graphs replays the cached Inductor FX binary, leaving capture invocation counters at zero. Inspect `call_counts` immediately after recapture; when counts remain zero on a compiled subgraph, escalate to a cached restart with `TORCHINDUCTOR_FX_GRAPH_CACHE=1`.

### Stale Inlined Triton Helpers and Bytecode Timestamp Collisions

Editing an inner `@triton.jit` helper leaves outer Triton callers running old inlined PTX binaries unless every transitive caller in the module clears its host and device kernel caches. Writing a candidate Python file within the same 1-second filesystem mtime tick can also load stale bytecode caches unless you call `importlib.invalidate_caches()` or load modules under content-hashed names.

### Reopening Live Pool Resize on Hybrid Recurrent Models

In-place `.resize_()` expansion of `ReqToTokenPool` currently aborts on hybrid Mamba or GatedDeltaNet models because contiguous recurrent state slabs bind fixed per-layer strides at boot. Re-open live capacity growth on hybrid architectures once the engine migrates recurrent state to paged byte-layout slot pools with indirect page tables.

## Related Work

Out-of-process zero-copy GPU IPC weight daemons reload checkpoints in under 1 second on full worker restarts and form the $r_5$ fallback whenever sticky CUDA faults or topology reshards preclude in-process hot-rebinding. Leaf C++ extension reloaders swap compiled shared-object kernels under versioned module names without restarting Python, whereas AST binding-radius hot-rebinding coordinates cross-module Python aliases, scheduler policies, and multi-graph speculative runners in one atomic transaction.

Within the inference knowledge package, connect this mechanism to three companion cards:

- Size captured batch buckets and memory pools with [workload-aligned-cuda-graph-bucketing-and-pool-lifetimes](../compiler-runtime/workload-aligned-cuda-graph-bucketing-and-pool-lifetimes.md).
- Coordinate multi-step draft and verify runners with [device-cycle-graphs-and-draft-vocabulary-pruning](../speculative-decoding/device-cycle-graphs-and-draft-vocabulary-pruning.md).
- Verify numerical logit parity after every hot swap with [critical-path-roofline-and-teacher-forced-kl-verification](../measurement-simulation/critical-path-roofline-and-teacher-forced-kl-verification.md).

## References

- [1] RSInfer: Rethinking Inference Infrastructure When AI Agents Become the Systems Engineers (2026), Sections 4.1-4.3 binding-radius action ladder and Section 6 multi-GPU evaluation. [arXiv:2612.05815](https://arxiv.org/abs/2612.05815); [open-agent-infra/RSInfer@502a47ae](https://github.com/open-agent-infra/RSInfer/tree/502a47ae)
- [2] SGLang Forward Hot-Reload Coordinator (`_await_every_rank` Gloo monitored barrier and multi-rank graph recapture, lines 113-117). [sgl-project/sglang@75fada63 (forward_hot_reload.py)](https://github.com/sgl-project/sglang/blob/75fada63/examples/plugins/forward_hot_reload/sglang_forward_hot_reload/forward_hot_reload.py)
- [3] SGLang Hot-Reload Custom AllReduce Copy-In IPC Guard and Process State Conservation Checks. [sgl-project/sglang@75fada63 (custom_allreduce.py)](https://github.com/sgl-project/sglang/blob/75fada63/examples/plugins/forward_hot_reload/sglang_forward_hot_reload/custom_allreduce.py); [process_state_guard.py](https://github.com/sgl-project/sglang/blob/75fada63/examples/plugins/forward_hot_reload/sglang_forward_hot_reload/process_state_guard.py)
- [4] SGLang EAGLE Speculative Draft CUDA Graph Runner and Capture Lifecycle. [sgl-project/sglang@75fada63 (eagle_draft_cuda_graph_runner.py)](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/srt/speculative/eagle_draft_cuda_graph_runner.py)
- [5] PyTorch Distributed Collectives (`monitored_barrier`) and CUDA Graph Memory Pool Semantics. [PyTorch torch.distributed Documentation](https://pytorch.org/docs/stable/distributed.html); [PyTorch CUDA Graphs Notes](https://pytorch.org/docs/stable/notes/cuda.html#cuda-graphs)
