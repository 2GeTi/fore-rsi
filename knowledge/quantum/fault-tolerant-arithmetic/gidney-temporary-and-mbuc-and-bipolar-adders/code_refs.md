<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Code References: Temporary Logical-AND MBUC, Bipolar Controlled Adders, and Spooky-Pebble Bounds

## Upstream Repository Coordinates

| Component | Repository & Pinned Commit | Relative Module Path | Primary Symbols |
| --- | --- | --- | --- |
| 4-T temporary logical-AND & 0-T measurement uncompute | [quantumlib/Qualtran@f559b12a](https://github.com/quantumlib/Qualtran/blob/f559b12a/qualtran/bloqs/mcmt/and_bloq.py) | `qualtran/bloqs/mcmt/and_bloq.py` | `And`, `MultiAnd` |
| $(n - 1)$-Toffoli ripple-carry & out-of-place adders | [quantumlib/Qualtran@f559b12a](https://github.com/quantumlib/Qualtran/blob/f559b12a/qualtran/bloqs/arithmetic/addition.py) | `qualtran/bloqs/arithmetic/addition.py` | `Add`, `OutOfPlaceAdder` |
| Target-CX-conjugated $(n - 1)$-Toffoli add-or-subtract | [quantumlib/Qualtran@f559b12a](https://github.com/quantumlib/Qualtran/blob/f559b12a/qualtran/bloqs/arithmetic/controlled_add_or_subtract.py) | `qualtran/bloqs/arithmetic/controlled_add_or_subtract.py` | `ControlledAddOrSubtract` |
| Windowed modular exponentiation & Montgomery arithmetic | [quantumlib/Qualtran@f559b12a](https://github.com/quantumlib/Qualtran/blob/f559b12a/qualtran/bloqs/cryptography/rsa/rsa_mod_exp.py) | `qualtran/bloqs/cryptography/rsa/rsa_mod_exp.py` | `ModExp` |

## Companion Reference Module

| Companion File | Primary Symbols | Verified Invariant |
| --- | --- | --- |
| `./adder_mbuc_pebble.py` | `BipolarQuadraticScanResult`, `evaluate_bipolar_quadratic_without_squaring`, `simulate_temporary_and_mbuc_branches`, `spacetime_wire_retention_worthwhile`, `spooky_pebble_carry_toffolis`, `target_conjugated_ctrl_add_sub` | Exact quantum statevector parity across $X$-measurement branches, $(n - 1)$-Toffoli bipolar controlled add/subtract, squaring-free degree-2 evaluation, and spooky-pebble Bellman carry recurrence |
| `./verify_probe.py` | `run_falsification_probe` | Sub-second verification of both $m \in \{0, 1\}$ MBUC branches, 2x bipolar adder savings, spooky-pebble $C \in \{1, 2, 3\}$ inflation, and in-place measurement corruption counterexample |
