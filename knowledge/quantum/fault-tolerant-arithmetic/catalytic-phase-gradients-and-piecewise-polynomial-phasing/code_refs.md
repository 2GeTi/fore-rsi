<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Code References: Catalytic Phase Gradients, Hamming-Weight Coalescing, and Piecewise Minimax Phasing

## Upstream Repository Coordinates

| Component | Repository & Pinned Commit | Relative Module Path | Primary Symbols |
| --- | --- | --- | --- |
| Phase-gradient state & modular kickback unitaries | [quantumlib/Qualtran@f559b12a](https://github.com/quantumlib/Qualtran/blob/f559b12a/qualtran/bloqs/rotations/phase_gradient.py) | `qualtran/bloqs/rotations/{phase_gradient,rz_via_phase_gradient}.py` | `PhaseGradientUnitary`, `PhaseGradientState`, `AddIntoPhaseGrad` |
| Equal-angle Hamming-weight rotation coalescing | [quantumlib/Qualtran@f559b12a](https://github.com/quantumlib/Qualtran/blob/f559b12a/qualtran/bloqs/rotations/hamming_weight_phasing.py) | `qualtran/bloqs/rotations/hamming_weight_phasing.py` | `HammingWeightPhasing` |
| Coherent phase-gradient Quantum Fourier Transform | [quantumlib/Qualtran@f559b12a](https://github.com/quantumlib/Qualtran/blob/f559b12a/qualtran/bloqs/qft/qft_phase_gradient.py) | `qualtran/bloqs/qft/qft_phase_gradient.py` | `QFTPhaseGradient` |
| Piecewise polynomial approximation for $1/\sqrt{x}$ | [quantumlib/Qualtran@f559b12a](https://github.com/quantumlib/Qualtran/blob/f559b12a/qualtran/bloqs/chemistry/trotter/grid_ham/inverse_sqrt.py) | `qualtran/bloqs/chemistry/trotter/grid_ham/inverse_sqrt.py` | `build_qrom_data_for_poly_fit`, `PolynmomialEvaluationInverseSquareRoot` |

## Companion Reference Module

| Companion File | Primary Symbols | Verified Invariant |
| --- | --- | --- |
| `./phase_gradient_poly.py` | `apply_modular_add_into_gradient`, `check_truncated_mantissa_injectivity`, `compare_minimax_vs_taylor_reciprocal_sqrt`, `hamming_weight_phasing_cost`, `mixed_fallback_rotation_t_budget`, `prepare_phase_gradient_state` | Exact catalytic $|\mathrm{grad}_b\rangle$ phase kickback, Hamming-weight $R_z$ coalescing, piecewise minimax vs Taylor error compression, mixed-fallback margin $T$-budgeting, and Landauer fiber-injectivity check |
| `./verify_probe.py` | `run_falsification_probe` | Sub-second verification of $< 10^{-14}$ catalytic unentangled phase kickback, 62% Hamming-weight $T$-reduction, $\approx 4\times$ degree-2 minimax error drop over midpoint Taylor, margin-widening $T$-savings, and non-injective truncation collapse |
