<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Code References: Block-LU Boolean Elimination, XOR SLP Synthesis, and Graph-State Extraction

## Upstream Repository Coordinates

| Component | Repository & Pinned Commit | Relative Module Path | Primary Symbols |
| --- | --- | --- | --- |
| Block-Gaussian elimination & ZX frontier extraction | [Quantomatic/pyzx@ded8379b](https://github.com/Quantomatic/pyzx/blob/ded8379b/pyzx/linalg.py) | `pyzx/{linalg,extract}.py` | `Mat2.gauss`, `extract_circuit`, `greedy_reduction` |
| Rust F_2 Gaussian & ZX extraction engine | [zxcalc/quizx@cf0e9a18](https://github.com/zxcalc/quizx/blob/cf0e9a18/quizx/src/extract.rs) | `quizx/src/{linalg,extract}.rs` | `Mat2::gauss`, `extract_circuit` |
| Boyar-Peralta minimum-distance & Paar XOR SLP heuristics | [rub-hgi/shorter_linear_slps_for_mds_matrices@1de21b4e](https://github.com/rub-hgi/shorter_linear_slps_for_mds_matrices/blob/1de21b4e/slp_heuristic.cpp) | `slp_heuristic.cpp`, `paar.cpp` | `EasyMove`, `PickNewBaseElement`, `paar_algorithm` |
| Reversible linear circuit synthesis over GF(2) | [quantumlib/Qualtran@f559b12a](https://github.com/quantumlib/Qualtran/blob/f559b12a/qualtran/bloqs/gf_arithmetic/gf2_multiplication.py) | `qualtran/bloqs/gf_arithmetic/gf2_multiplication.py` | `SynthesizeLRCircuit` |

## Companion Reference Module

| Companion File | Primary Symbols | Verified Invariant |
| --- | --- | --- |
| `./pmh_parity_extraction.py` | `OutOfPlaceSlpResult`, `ParitySynthesisResult`, `greedy_weight_one_row_reduction`, `parity_matrix_from_cnots`, `synthesize_linear_reversible_best`, `synthesize_out_of_place_slp`, `synthesize_paar_plu_cnots`, `synthesize_pmh_cnots` | Swept-blocksize Patel-Markov-Hayes $O(n^2 / \log_2 n)$ synthesis, Paar/Boyar-Peralta common-subexpression CNOT compression on $n \le 24$ blocks, and ZX biadjacency weight-1 extraction |
| `./verify_probe.py` | `run_falsification_probe` | Sub-second unitary parity, Paar/SLP advantage over Gaussian/PMH on structured small-width transforms, 24-qubit PMH compression, and sparse-circuit inflation guard |
