<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Quantization

- [Orthogonal Hadamard Rotations and Hessian-Weighted Block Quantization Suppress Activation Outliers Without Runtime Overhead](outlier-rotation-and-hessian-aware-block-quantization.md): Uniform 4-bit and 8-bit quantization collapses when systematic activation channels carry magnitudes 20 to 100 times larger than the tensor RMS, forcing block scales to waste dynamic range on rare spikes. Rotating residual streams by normalized Walsh-Hadamard matrices absorbs channel outliers into weights offline while damped Cholesky-Hessian column updates…
