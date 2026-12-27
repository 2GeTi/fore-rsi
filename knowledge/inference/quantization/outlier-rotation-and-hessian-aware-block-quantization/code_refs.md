<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Code References: Orthogonal Hadamard Rotations and Hessian-Weighted Block Quantization

Companion runnable reference and sub-second falsification probe for [outlier-rotation-and-hessian-aware-block-quantization.md](../outlier-rotation-and-hessian-aware-block-quantization.md):

- [hadamard_gptq.py](./hadamard_gptq.py): Normalized Sylvester Walsh-Hadamard butterfly (`fast_walsh_hadamard`), RMSNorm-fused offline rotator + damped Cholesky-GPTQ block quantizer (`gptq_quantize_weights`, `evaluate_rotated_gptq_layer`), pre-RoPE vs post-RoPE Hadamard non-commutativity auditor (`audit_rope_hadamard_commutativity`), and `compression_config.ignore` + 16-bit-origin FP32 mantissa product verifier (`audit_ignore_list_and_bf16_product_exactness`).
- [verify_probe.py](./verify_probe.py): Sub-second CPU verification probe checking $>3\times$ outlier crest-factor collapse, Hadamard-GPTQ W4A4 fidelity vs rank-deficient undamped overfitting, pre-RoPE phase corruption vs post-RoPE exactness, and exempt router preservation + exact BF16-product FP32 conservation.
