<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Code References: SelectSwap QROAM, Sublinear Measurement Unlookup, and Multi-Output XAG Synthesis

## Upstream Repository Coordinates

| Component | Repository & Pinned Commit | Relative Module Path | Primary Symbols |
| --- | --- | --- | --- |
| Clean & dirty SelectSwap QROM data loader | [quantumlib/Qualtran@f559b12a](https://github.com/quantumlib/Qualtran/blob/f559b12a/qualtran/bloqs/data_loading/select_swap_qrom.py) | `qualtran/bloqs/data_loading/select_swap_qrom.py` | `SelectSwapQROM`, `find_optimal_log_block_size` |
| Measurement-based `QROAMClean` & $2\sqrt{L}$ `Adjoint` | [quantumlib/Qualtran@f559b12a](https://github.com/quantumlib/Qualtran/blob/f559b12a/qualtran/bloqs/data_loading/qroam_clean.py) | `qualtran/bloqs/data_loading/qroam_clean.py` | `QROAMClean`, `QROAMCleanAdjoint`, `get_optimal_log_block_size_clean_ancilla` |
| Unary-iteration `QROM` base engine | [quantumlib/Qualtran@f559b12a](https://github.com/quantumlib/Qualtran/blob/f559b12a/qualtran/bloqs/data_loading/qrom.py) | `qualtran/bloqs/data_loading/qrom.py` | `QROM` |
| Multiplicative-complexity `XAG` logic minimization | [lsils/mockturtle@a113aa44](https://github.com/lsils/mockturtle/blob/a113aa44/include/mockturtle/algorithms/xag_optimization.hpp) | `include/mockturtle/algorithms/{xag_optimization,xag_algebraic_rewriting}.hpp` | `xag_constant_fanin_optimization`, `xag_dont_cares_optimization` |

## Companion Reference Module

| Companion File | Primary Symbols | Verified Invariant |
| --- | --- | --- |
| `./select_swap_qroam.py` | `dirty_select_swap_toffolis`, `non_separable_coset_rank`, `optimal_clean_qroam_toffolis`, `quadratic_pool_can_span_table`, `simulate_joint_multi_table_mbuc_unlookup` | Exact clean/dirty `SelectSwapQROM` Toffoli optimization, multi-table single-pass $X$-measurement sign-parity `unlookup`, separable $f(h) \oplus g(l)$ quotient rank extraction, and degree-2 $\mathbb{F}_2$ pool rank verification |
| `./verify_probe.py` | `run_falsification_probe` | Sub-second statevector verification of 3-table joint MBUC `unlookup`, $L=1024$ sublinear scaling, dirty-ancilla $L \le 23.31 b$ loss counterexample, separable-coset rank reduction, and $d=20$ 256-row pool rank deficit |
