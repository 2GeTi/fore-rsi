<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Code References: Matrix-Absorbed Multi-Head Latent Attention and Split-KV Layouts

## Upstream Repository Coordinates

| Component | Repository & Pinned Commit | Relative Module Path | Primary Symbols |
| --- | --- | --- | --- |
| Absorbed 576-dim MQA decode & Split-KV metadata | [deepseek-ai/FlashMLA@98cea922](https://github.com/deepseek-ai/FlashMLA/blob/98cea922/flash_mla/flash_mla_interface.py) | `flash_mla/flash_mla_interface.py` | `get_mla_metadata`, `flash_mla_with_kvcache` |
| Dual-path unabsorbed prefill vs absorbed decode router | [sgl-project/sglang@75fada63](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/srt/layers/attention/flashmla_backend.py) | `python/sglang/srt/layers/attention/flashmla_backend.py` | `FlashMLABackend`, `forward_extend`, `forward_decode` |
| Matrix-absorbed MLA weight projection & value expand | [sgl-project/sglang@75fada63](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/srt/models/deepseek_v2.py) | `python/sglang/srt/models/deepseek_v2.py` | `DeepseekV2AttentionMLA`, `forward_absorbed` |
| Paged MLA latent + RoPE cache pool | [sgl-project/sglang@75fada63](https://github.com/sgl-project/sglang/blob/75fada63/python/sglang/srt/mem_cache/memory_pool.py) | `python/sglang/srt/mem_cache/memory_pool.py` | `MLATokenToKVPool`, `set_kv_buffer` |
| Paged MLA decode & append reference kernels | [flashinfer-ai/flashinfer@7a651a1f](https://github.com/flashinfer-ai/flashinfer/tree/7a651a1f) | `flashinfer/mla.py` | `BatchMLAPagedAttentionWrapper` |

## Companion Reference Module

| Companion File | Primary Symbols | Verified Invariant |
| --- | --- | --- |
| `./absorbed_mla.py` | `MlaDimensions`, `MlaRouteDecision`, `ValueExpandL2Gate`, `absorbed_mla_forward`, `unabsorbed_mla_forward`, `choose_mla_execution_path`, `evaluate_value_expand_l2_gate`, `plan_flashmla_split_kv` | Associative $W_{UK}$ / $W_{UV}$ matrix absorption equivalence, $s_q \approx 171$ FLOP/bandwidth crossover, L2-bounded `[H, T, d_v]` value-expand quantization gate $T_{\max}(C_{\text{L2}})$, and Split-KV wave balancing |
| `./verify_probe.py` | `run_falsification_probe` | Sub-second parity (`< 1e-12`), 16K decode speedup vs 8K fresh-prefill crossover inversion, 8 MiB vs 50 MiB L2 value-expand thrash guard, and 104-CU / 132-SM wave efficiency |
