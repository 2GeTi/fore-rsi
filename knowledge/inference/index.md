<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Inference Knowledge Index

## Attention state

- [Matrix-Absorbed Multi-Head Latent Attention and Split-KV Layouts Slash Decode Bandwidth Without Hurting Prefill Compute](attention-state/absorbed-mla-and-quantized-kv-layout-matching.md): Decompressing Multi-head Latent Attention (MLA) keys and values during autoregressive decode expands a 576-element latent cache entry into $2 \times H \times d_h$ full per-head vectors, destroying MLA's memory-bandwidth advantage. Absorbing key and value up-projections ($W_{UK}$ and $W_{UV}$) into the query and output projections during decode, while…
- [Chunked WY Linear-Attention Updates, Asymmetric Mixed-Precision Verification, and Strided Checkpoints Scale Hybrid Models](attention-state/chunked-linear-attention-and-hybrid-prefix-checkpoints.md): Advancing recurrent linear-attention states token by token during prefill underutilizes GPU matrix engines by over 20x, while snapshotting recurrent state matrices at every prefix token or materializing full per-step speculative states exhausts HBM capacity and bandwidth. Factoring prefill blocks through chunkwise WY matrix products, pairing three-term…

## Compiler runtime

- [Hot-Rebind Live Serving Code by Hardware Binding Radius with Synchronized Multi-Graph Recapture](compiler-runtime/in-process-binding-radius-hot-reload.md): Classifying serving-engine edits by their hardware binding radius lets resident GPU workers update host-read scheduler policies in under 0.1 seconds and swap graphed Python or kernel callables in 1.5 to 5.6 seconds without reloading multi-hundred-gigabyte checkpoints. Synchronizing target and speculative device-graph recapture under copy-in Custom…
- [Align Static Device-Graph Batch Buckets to Traffic Quantiles and Share Graph Pool Lifetimes](compiler-runtime/workload-aligned-cuda-graph-bucketing-and-pool-lifetimes.md): Capturing CUDA, HIP, or MACA Graphs across dense linear batch sizes wastes gigabytes of HBM and tens of seconds of startup time, while coarse power-of-two buckets pad 35-request batches up to 64 and burn up to 45% extra Tensor-Core compute. Optimizing bucket boundaries by dynamic programming over the empirical batch-size distribution and chaining surviving…

## Disaggregated serving

- [Prefill-Decode Disaggregation and Layer-Streamed RDMA KV Handoffs Eliminate Cross-Phase Interference](disaggregated-serving/prefill-decode-separation-and-balanced-kv-handoff.md): Colocating compute-bound long-prompt prefills and bandwidth-bound autoregressive decodes on the same GPU replica forces a single parallelism layout to compromise both phases while coupling tail decode jitter to prompt bursts. Separating prefill and decode onto phase-specialized GPU pools sized by fluid capacity balance and streaming layer-by-layer KV…
- [Row-Permutation CP Prefill, Saturation-Gated Double-Buffered Replay, and PCIe-Affine Late-Bound Dispatch](disaggregated-serving/sync-free-cp-prefill-overlap-and-pci-affine-late-binding.md): Executing interleaved context-parallel prefill with sequence-order pack and unpack barriers, synchronous breakable-graph host staging, and arrival-time rank assignment wastes tens of gigabytes of HBM traffic per bucket and creates severe tail queueing skew across disaggregated decode ranks. Exploiting row-permutation equivariance across token-wise FFN and…

## Engine scheduling

- [Dynamic Chunked-Prefill Token Budgets and KV Watermark Admission Bound Decode Jitter Without Thrashing](engine-scheduling/chunked-prefill-budgets-and-kv-watermark-admission.md): Running newly arrived long prompts as monolithic prefill batches stalls active decode users for hundreds of milliseconds, while admitting new requests whenever a single KV page is free triggers cascading mid-generation eviction and recompute storms. Piggybacking bounded prefill chunks up to an SLO-calibrated hybrid token budget and gating new admissions…

## Host streaming

- [Future-Token Host-Device Overlap and Stateful UTF-8 Incremental Detokenization Eliminate CPU Bubbles and Mojibake](host-streaming/zero-overhead-host-overlap-and-incremental-detokenization.md): Waiting on `cudaStreamSynchronize()` after every decode step to read sampled token IDs before building the next batch inserts 2 to 4 milliseconds of dead GPU idle bubble per step, while decoding byte-level BPE tokens one by one corrupts multi-byte CJK and emoji codepoints split across token boundaries. Scheduling step $t + 1$ ahead of time against…

## Kernel design

- [Single-Pass Epilogue Fusion and Persistent Stream-K Tile Scheduling Eliminate HBM Round-Trips and Wave Quantization Cliffs](kernel-design/layout-aware-operator-fusion-and-persistent-tile-scheduling.md): Unfused normalization, rotary embedding, and quantization chains bounce identical activation tensors back and forth across HBM, while static data-parallel CTA-to-tile assignment loses up to 48% of GPU compute throughput whenever output tiles barely exceed an integer multiple of hardware compute units. Fusing memory-bound producer-consumer chains in SRAM…

## Kv cache

- [Radix Prefix Caching, Layer-Pipelined KV Prefetch, and Query-Aware Bounding-Box Selection Scale Long-Context KV Caches](kv-cache/tiered-kv-prefetch-and-query-aware-page-selection.md): Recomputing shared multi-turn and agentic tool prefixes burns redundant prefill FLOPs, while streaming 64K-token HBM KV caches on every decode step bottlenecks memory bandwidth and static sink-plus-window eviction drops mid-context needles. Combining reference-counted LRU `RadixCache` prefix trees, layer-pipelined host-DRAM prefetching, and Quest…

## Measurement simulation

- [Teacher-Forced Forward KL Divergence and Stage-Separated Roofline Attribution Certify Lossless Serving Optimizations](measurement-simulation/critical-path-roofline-and-teacher-forced-kl-verification.md): Comparing free-running greedy token strings overreacts to benign floating-point tie flips at a single bifurcating token while missing probability-mass corruption on non-argmax logits. Evaluating teacher-forced full-distribution forward KL divergence $\mathrm{KL}(p_{\text{ref}} \,\|\, p_{\text{cand}})$ alongside prefill-versus-decode Roofline decomposition…

## Moe execution

- [Tile-Aligned Grouped GEMMs, Roofline-Gated Expert Load Balancing, and BF16-Parity Fused Quantization Optimize MoE Serving](moe-execution/fused-grouped-gemm-and-online-expert-load-balancing.md): Routing sparse Mixture-of-Experts (MoE) tokens onto static placements suffers from Tensor-Core tile-padding waste at low token density and hot-expert straggler stalls at high concurrency, while replicating experts indiscriminately in the weight-bandwidth-bound regime or skipping intermediate BF16 rounding in fused dynamic quantization degrades decode…

## Parallelism communication

- [Payload-Routed P2P Collectives and Non-Cooperative Dual-Stream MoE Overlap Hide Multi-GPU Latency](parallelism-communication/shape-routed-collectives-and-moe-dispatch-overlap.md): Routing small decode tensor-parallel or head-island collectives through multi-hop ring kernels pays tens of microseconds of barrier overhead, while oversubscribing cross-GPU P2P push blocks, starving batched RDMA doorbells, or running synchronous AllToAll expert dispatch stalls GPU matrix engines across dozens of layers per token step. Combining…

## Quantization

- [Orthogonal Hadamard Rotations and Hessian-Weighted Block Quantization Suppress Activation Outliers Without Runtime Overhead](quantization/outlier-rotation-and-hessian-aware-block-quantization.md): Uniform 4-bit and 8-bit quantization collapses when a handful of systematic activation channels carry magnitudes 20 to 100 times larger than the tensor RMS, forcing block scales to waste dynamic range on rare spikes. Rotating residual streams by normalized Walsh-Hadamard matrices absorbs channel outliers into weights offline while Cholesky-Hessian column…

## Routing admission

- [Predicted-TTFT Cache-Queue Routing and Deadline Admission Prevent Prefix Thrashing and Overload Collapse](routing-admission/cache-queue-aware-routing-and-deadline-admission.md): Round-robin load balancing destroys multi-replica prefix-cache hit rates down to $1 / K$ across $K$ replicas, while sticky prefix-hash routing piles flash-crowd bursts onto a single hot GPU replica and unbounded FIFO queueing under overload drives every admitted request past its latency objective. Routing each request to the replica minimizing predicted…

## Speculative decoding

- [Multi-Step Device-Cycle Draft Graphs, Vocabulary Pruning, and Lockstep LM-Head Gathers Cut Speculative Overhead](speculative-decoding/device-cycle-graphs-and-draft-vocabulary-pruning.md): Launching $K$ separate Python host steps, projecting hidden states across a 152,000-token vocabulary on every draft step, or triggering mid-traffic lazy graph captures and full-ring output reductions makes multi-step speculative drafting nearly as slow as target decoding. Unrolling $K$-step device-resident draft graphs with read-only sparse-attention seed…
- [Confidence-Pruned Draft Trees and Fused Multi-Round Rejection Maximize Speculative Speedup Across Concurrency Tiers](speculative-decoding/expected-speedup-adaptive-draft-trees-and-fused-rejection.md): Fixed-shape speculative draft trees waste verification compute on low-probability branches when context is deterministic and overflow Tensor-Core compute budgets as active batch size $B$ rises. Ranking candidate tree nodes by cumulative path confidence, shrinking verification tree budget $W_{\text{verify}}(B)$ dynamically with concurrency $B$, and…
