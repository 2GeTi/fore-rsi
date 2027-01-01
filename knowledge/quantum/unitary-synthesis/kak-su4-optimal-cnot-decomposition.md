<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Cartan KAK Decomposition Synthesizes Arbitrary Two-Qubit Unitaries in Minimal 0 to 3 CNOTs

Cartan KAK decomposition factors any two-qubit operator in $U(4)$ into four single-qubit rotations surrounding a canonical Weyl interaction $\exp(i(a X \otimes X + b Y \otimes Y + c Z \otimes Z))$. Inspecting the Weyl chamber coordinates $(a, b, c)$ selects the exact 0, 1, 2, or 3 CNOT circuit minimum without numerical search, collapsing long two-qubit gate chains to at most 3 CNOTs within $10^{-14}$ Frobenius error.

## Background and Motivation

Peephole optimization, Trotterized Hamiltonian simulation, and routing-induced `SWAP` cascades routinely leave back-to-back gates acting on the same pair of qubits. A naive sequence of controlled-phase gates, `SWAP` expansions, and basis changes can spend 8 to 20 CNOTs on a single two-qubit wire pair. Because two-qubit gates dominate both physical gate error on superconducting or trapped-ion hardware and two-qubit gate count on compilation leaderboards, leaving multi-gate two-qubit subblocks unmerged wastes a direct analytical ceiling.

Generic numerical optimization over parameterized circuits risks local minima, slow gradient loops, and approximate fidelities. By contrast, the Lie algebra $\mathfrak{su}(4)$ admits a closed-form Cartan decomposition into local single-qubit subalgebras $\mathfrak{su}(2) \oplus \mathfrak{su}(2)$ and a three-dimensional abelian nonlocal subalgebra. Projecting any $4 \times 4$ unitary matrix onto the Magic Bell basis extracts its exact nonlocal invariants through a single $4 \times 4$ eigendecomposition and emits the provably minimal CNOT count in microseconds.

## Applicability

Use Cartan KAK synthesis whenever a circuit or compiler pass produces two-qubit unitaries or connected two-qubit subcircuits with four or more entangling gates:

```text
2q gate chain --> contract 4x4 U --> Magic-basis KAK --> Weyl (a, b, c) --> 0/1/2/3 CNOTs
```

### Three-Tier Cross-Platform Applicability Scope

- Tier 1 universal core: Magic Bell basis isomorphism $M^\dagger (SU(2) \otimes SU(2)) M = SO(4)$ [4], canonical Weyl chamber folding $\frac{\pi}{4} \ge a \ge b \ge |c| \ge 0$, and the exact 0, 1, 2, or 3 CNOT Vatan-Williams stratification [1, 2] hold across all continuous single-qubit + CNOT gate sets.
- Tier 2 recalibrated parameters: apply KAK to every maximal two-qubit superblock with $\ge 4$ CNOTs (or 2-to-3-CNOT blocks crossing Weyl zero strata), and re-calibrate the 2-versus-3-CNOT super-fidelity threshold $1 - \cos^2(c) < \epsilon_{2q}$ when noisy physical process fidelity is scored instead of exact unitary equivalence [3].
- Tier 3 fault-tolerant and coupler guards: never run generic KAK Euler resynthesis on discrete Clifford+$T$ fault-tolerant tracks where continuous $R_z(\theta)$ rotations incur $\sim 3 \log_2(1/\epsilon)$ $T$-gate synthesis penalties; switch to `XXDecomposer` [3, 6] when hardware exposes fractional $R_{ZX}(\theta)$ gates natively.

## Principles and Analysis

### Magic Basis Isomorphism Between Local Unitaries and Orthogonal Matrices

The computational basis entangles local tensor products $SU(2) \otimes SU(2)$ with complex entries. Conjugating $SU(2) \otimes SU(2)$ by Makhlin's Magic Bell unitary $M$ [4] maps every local two-qubit product $K_1 \otimes K_2 \in SU(2) \otimes SU(2)$ onto the real special orthogonal group $SO(4)$:

$$
M = \frac{1}{\sqrt{2}} \begin{pmatrix} 1 & 0 & 0 & i \\ 0 & i & 1 & 0 \\ 0 & i & -1 & 0 \\ 1 & 0 & 0 & -i \end{pmatrix}, \qquad M^\dagger (SU(2) \otimes SU(2)) M = SO(4)
$$

Here $M$ is a $4 \times 4$ unitary matrix whose columns are phase-shifted Bell states. Simultaneously, $M$ diagonalizes the three commuting nonlocal Pauli generators $X \otimes X$, $Y \otimes Y$, and $Z \otimes Z$:

$$
M^\dagger (X \otimes X) M = \mathrm{diag}(1, 1, -1, -1), \quad M^\dagger (Y \otimes Y) M = \mathrm{diag}(-1, 1, -1, 1), \quad M^\dagger (Z \otimes Z) M = \mathrm{diag}(1, -1, -1, 1)
$$

Normalize any input $U \in U(4)$ to $U_0 = e^{-i\phi} U \in SU(4)$ by choosing the global phase $\phi = \frac{1}{4}\arg\det(U)$ so that $\det(U_0) = 1$, and transform into the Magic basis via $U_M = M^\dagger U_0 M$. Under the Cartan decomposition $U_0 = (A_1 \otimes A_0)\, N(a, b, c)\, (B_1 \otimes B_0)$, the local pairs map to real orthogonal matrices $O_L = M^\dagger (A_1 \otimes A_0) M \in SO(4)$ and $O_R = M^\dagger (B_1 \otimes B_0) M \in SO(4)$, while the canonical Weyl core $N(a, b, c) = \exp(i(a X \otimes X + b Y \otimes Y + c Z \otimes Z))$ becomes a diagonal unitary matrix $D = \mathrm{diag}(e^{i\theta_0}, e^{i\theta_1}, e^{i\theta_2}, e^{i\theta_3})$ with $\sum_{k=0}^3 \theta_k \equiv 0 \pmod{2\pi}$.

### Extracting Weyl Coordinates and Local Kronecker Factors

Because $O_L^\top = O_L^{-1}$ for real orthogonal matrices, forming the symmetric complex product $P = U_M^\top U_M$ eliminates $O_L$ completely:

$$
P = U_M^\top U_M = O_R^\top D^2 O_R
$$

Here $P$ is complex symmetric ($P^\top = P$) and unitary ($P^\dagger P = I_4$), so its real and imaginary parts $\mathrm{Re}(P)$ and $\mathrm{Im}(P)$ are real symmetric matrices that commute because $P^\dagger P = (\mathrm{Re}(P) - i\,\mathrm{Im}(P))(\mathrm{Re}(P) + i\,\mathrm{Im}(P)) = I_4$ forces $\mathrm{Re}(P)\,\mathrm{Im}(P) = \mathrm{Im}(P)\,\mathrm{Re}(P)$. Diagonalizing a generic real linear combination $\alpha\,\mathrm{Re}(P) + \beta\,\mathrm{Im}(P)$ with `np.linalg.eigh` guarantees a real orthonormal eigenbasis $O_R^\top \in O(4)$ even when eigenvalues of $P$ are degenerate. Negating one column of $O_R^\top$ when $\det(O_R) = -1$ enforces $O_R \in SO(4)$.

Setting $d_k = (O_R P O_R^\top)_{kk} = e^{2 i \theta_k}$ recovers the half-angles $\theta_k = \frac{1}{2}\arg(d_k)$ for $k \in \{0, 1, 2\}$. Adjusting $\theta_3 = -(\theta_0 + \theta_1 + \theta_2)$ (shifting one $\theta_k$ by $\pm\pi$ if $\det(O_L) = -1$ where $O_L = U_M O_R^\top D^\dagger$) yields the raw nonlocal parameters $(a, b, c)$ by inverting the Bell eigenvalue matrix:

$$
a = \frac{\theta_0 + \theta_1 - \theta_2 - \theta_3}{4}, \qquad b = \frac{-\theta_0 + \theta_1 - \theta_2 + \theta_3}{4}, \qquad c = \frac{\theta_0 - \theta_1 - \theta_2 + \theta_3}{4}
$$

Sorting magnitudes and applying $\frac{\pi}{2}$ shifts together with signed Pauli permutations folds $(a, b, c)$ uniquely into the canonical Weyl chamber:

$$
\frac{\pi}{4} \ge a \ge b \ge |c| \ge 0, \qquad \text{with } c \ge 0 \text{ when } a = \frac{\pi}{4}
$$

Each local factor $K = K_{\text{left}} \otimes K_{\text{right}} = M O M^\dagger \in SU(2) \otimes SU(2)$ separates in $O(1)$ arithmetic via a rank-1 reshape of $K_{(i_0, j_0), (i_1, j_1)}$ followed by normalization to determinant 1, and each $2 \times 2$ factor decomposes into three ZYZ Euler angles $R_z(\alpha) R_y(\beta) R_z(\gamma)$.

### Exact CNOT Count Thresholds Across the Weyl Chamber

Under standard OpenQASM negative-exponent rotations $R_z(\theta) = \exp(-i\theta Z / 2)$ and $R_y(\theta) = \exp(-i\theta Y / 2)$, the Weyl coordinates $(a, b, c)$ partition $SU(4)$ into four exact CNOT strata [1, 2]:

| Stratum | Weyl Chamber Condition | Minimal CNOT Count | Canonical Realization of $N(a, b, c)$ |
| --- | --- | --- | --- |
| Product gate | $a = b = c = 0$ | 0 CNOTs | Identity $I_4$ (merge left and right single-qubit factors) |
| Controlled-$U$ class | $a = \frac{\pi}{4}$ and $b = c = 0$ | 1 CNOT | $(H R_z(-\frac{\pi}{2}) \otimes R_x(-\frac{\pi}{2}))\,\mathrm{CNOT}_{0,1}\,(H \otimes I)$ |
| Double-axis class | $c = 0$ (and $a < \frac{\pi}{4}$ or $b > 0$) | 2 CNOTs | $(R_x(\frac{\pi}{2}) \otimes R_x(\frac{\pi}{2}))\,\mathrm{CNOT}_{0,1}\,(R_x(-2a) \otimes R_z(-2b))\,\mathrm{CNOT}_{0,1}\,(R_x(-\frac{\pi}{2}) \otimes R_x(-\frac{\pi}{2}))$ |
| Generic $SU(4)$ | $|c| > 0$ | 3 CNOTs | Vatan-Williams 3-CNOT circuit with negated OpenQASM angles |

Notice the strict 1-CNOT subtlety: a single CNOT generates the fixed nonlocal coordinate $(\frac{\pi}{4}, 0, 0)$ up to local unitaries. Any partial entangler with $0 < a < \frac{\pi}{4}$ and $b = c = 0$ (such as $\sqrt{\mathrm{CNOT}}$ or $R_{XX}(0.3)$) requires 2 CNOTs when CNOT is the only entangling primitive.

## Method and Implementation

Upstream implementations in Qiskit and Quantinuum TKET (`KAKDecomposition` [7]) are indexed in [code_refs.md](./kak-su4-optimal-cnot-decomposition/code_refs.md). The companion directory packages the complete Magic-basis Cartan KAK synthesizer in [kak_su4.py](./kak-su4-optimal-cnot-decomposition/kak_su4.py) alongside its four-stratum and 40-Haar-unitary falsification probe in [verify_probe.py](./kak-su4-optimal-cnot-decomposition/verify_probe.py). In the OpenQASM gate list convention where gates act left-to-right on state vectors, Vatan and Williams's Figure 5 angles [1] carry negated exponents relative to their paper definition. The core Magic-basis Weyl invariant extractor and exact CNOT stratum classifier run in closed form:

```python
from __future__ import annotations

import numpy as np

_MAGIC = np.array(
    [
        [1.0, 0.0, 0.0, 1.0j],
        [0.0, 1.0j, 1.0, 0.0],
        [0.0, 1.0j, -1.0, 0.0],
        [1.0, 0.0, 0.0, -1.0j],
    ],
    dtype=np.complex128,
) / np.sqrt(2.0)


def raw_weyl_coordinates(unitary_4x4: np.ndarray) -> tuple[float, float, float]:
    """Extract raw nonlocal Weyl angles `(a, b, c)` via Hermitian-mixed `eigh`."""
    su4 = unitary_4x4 * np.exp(-0.25j * np.angle(np.linalg.det(unitary_4x4)))
    u_magic = _MAGIC.conj().T @ su4 @ _MAGIC
    sym_prod = u_magic.T @ u_magic
    real_part = 0.5 * (sym_prod.real + sym_prod.real.T)
    imag_part = 0.5 * (sym_prod.imag + sym_prod.imag.T)
    _, eigvecs = np.linalg.eigh(real_part + 0.718281828 * imag_part)
    ortho_right = eigvecs.T.copy()
    if np.linalg.det(ortho_right) < 0.0:
        ortho_right[0, :] *= -1.0
    thetas = 0.5 * np.angle(np.diag(ortho_right @ sym_prod @ ortho_right.T))
    thetas[3] = -(thetas[0] + thetas[1] + thetas[2])
    ortho_left = (u_magic @ ortho_right.T @ np.diag(np.exp(-1.0j * thetas))).real
    if np.linalg.det(ortho_left) < 0.0:
        thetas[3] += np.pi
    return (
        0.25 * float(thetas[0] + thetas[1] - thetas[2] - thetas[3]),
        0.25 * float(-thetas[0] + thetas[1] - thetas[2] + thetas[3]),
        0.25 * float(thetas[0] - thetas[1] - thetas[2] + thetas[3]),
    )


def minimal_cnot_stratum(a: float, b: float, c: float, *, atol: float = 1e-9) -> int:
    """Return exact minimal CNOT count for canonical Weyl coordinates `pi/4 >= a >= b >= |c|`."""
    if abs(a) <= atol and abs(b) <= atol and abs(c) <= atol:
        return 0
    if abs(a - 0.25 * np.pi) <= atol and abs(b) <= atol and abs(c) <= atol:
        return 1
    return 2 if abs(c) <= atol else 3
```

Run the standalone falsification probe to verify exact 0, 1, 2, and 3 CNOT synthesis across analytical strata, 40 Haar-random $U(4)$ matrices within $10^{-10}$ Frobenius error, and the 2-CNOT partial-entangler boundary:

```bash
python3 knowledge/quantum/unitary-synthesis/kak-su4-optimal-cnot-decomposition/verify_probe.py
```

## Experimental Setup

Vatan and Williams [1] proved the universal 3-CNOT upper bound and 15 single-qubit elementary gate ceiling for $SU(4)$, while Shende, Bullock, and Markov [2] and Qiskit's `TwoQubitWeylDecomposition` [3] verified the complete 0, 1, 2, and 3 CNOT Weyl chamber stratification. The probe above tests all four analytical strata directly, verifies 40 Haar-random $U(4)$ matrices to within $10^{-10}$ Frobenius error, and falsifies the naive assumption that every single-axis rotation $\exp(i a X \otimes X)$ synthesizes in 1 CNOT.

### Baseline Credibility and Conditional Premises

The 3-CNOT optimality theorem [1] assumes two physical premises. First, the hardware or target basis must permit bidirectional CNOT orientation (`CNOT(0, 1)` and `CNOT(1, 0)`) or supply single-qubit Hadamard conjugations $(H \otimes H)\,\mathrm{CNOT}_{0,1}\,(H \otimes H) = \mathrm{CNOT}_{1,0}$ at zero entangling penalty. Second, exact equality $U^\dagger V = e^{i\phi} I_4$ is required; if a noisy NISQ hardware track scores expected process fidelity under a calibrated CNOT error rate $\epsilon_{2q} \approx 10^{-2}$, an approximate 2-CNOT decomposition of a small-$|c|$ gate can achieve higher physical fidelity than an exact 3-CNOT circuit (`TwoQubitBasisDecomposer` with `basis_fidelity=0.99` in Qiskit [3]).

## Results and Boundaries

Consolidating connected two-qubit gate runs with Cartan KAK enforces a hard constant ceiling regardless of input chain length:

| Input Two-Qubit Pattern | Unmerged CNOT Cost | KAK Synthesized CNOTs | Net Two-Qubit Gate Change |
| --- | --- | --- | --- |
| Adjacent `CNOT(0,1)` + `SWAP(0,1)` | 4 CNOTs (1 + 3) | 2 CNOTs ($c = 0$ stratum) | -50% (saves 2 CNOTs) |
| Trotter step $e^{i(\alpha XX + \beta YY + \gamma ZZ)}$ | 6 CNOTs (three 2-CNOT terms) | 3 CNOTs | -50% (saves 3 CNOTs) |
| Arbitrary 8-gate two-qubit peephole block | 8 CNOTs | $\le 3$ CNOTs | -62.5% to -100% |
| Single `CRZ(theta)` ($\theta \notin k\pi$) | 2 CNOTs | 2 CNOTs ($a = |\theta|/4, b = c = 0$) | 0% (already minimal) |

### Three-Tier Boundary Summary

- Tier 1 universal crossovers: KAK resynthesis flips from optimal to destructive whenever the objective scores discrete fault-tolerant $T$ gates rather than CNOTs (expanding a 2-$T$ discrete block into up to 8 continuous Euler angles costing $> 200$ $T$ gates under gridsynth); restrict KAK strictly to continuous single-qubit rotation bases.
- Tier 2 numerical degeneracy tolerance: set stratum classification tolerance `atol` around $10^{-9}$ and diagonalize Hermitian mixtures $\mathrm{Re}(P) + \gamma\,\mathrm{Im}(P)$ via `eigh` so degenerate SWAP and CNOT eigenvalues preserve real orthogonal eigenvectors.
- Tier 3 sign and orientation guards: negate Vatan-Williams positive-exponent paper angles when emitting OpenQASM $R_z(\theta) = \exp(-i\theta Z / 2)$ gates, and enforce $\mathrm{Re}\,\mathrm{Tr}((A \otimes B)^\dagger K) > 0$ when splitting Kronecker factors.

## Pitfalls and Troubleshooting

### Sign Inversion Between Paper Positive Exponents and OpenQASM Rotations

Vatan and Williams [1] define $R_y(\theta) = \exp(+i\theta Y / 2)$ and $R_z(\theta) = \exp(+i\theta Z / 2)$ in Equation 2 and Figure 5, and draw circuits left-to-right while writing matrix products right-to-left. Copying Figure 5 angles verbatim into OpenQASM, Qiskit, or BQSKit where $R_z(\theta) = \exp(-i\theta Z / 2)$ produces $N(-a, -b, -c)$ with Frobenius error near $1.0$. Always negate the internal Weyl core angles and verify against `weyl_matrix(a, b, c)` in a sub-second probe.

### Complex Eigenvector Non-Orthogonality at Degenerate Weyl Points

Calling `np.linalg.eig(U_M.T @ U_M)` directly on symmetric unitaries with repeated eigenvalues (such as SWAP where $a = b = c = \frac{\pi}{4}$, or CNOT where $b = c = 0$) returns complex linear combinations inside the degenerate subspace that violate $O_R^\top O_R = I_4$. Diagonalize a real symmetric combination $\mathrm{Re}(P) + \gamma\,\mathrm{Im}(P)$ via `np.linalg.eigh` so numpy guarantees real orthonormal eigenvectors everywhere in the Weyl chamber.

### Branch-Cut Sign Flips When Unfactoring $SU(2) \otimes SU(2)$

Because $(-A) \otimes (-B) = A \otimes B$, normalizing each rank-1 SVD factor by $\sqrt{\det(A)}$ independently can pick opposite square-root branches and flip the overall sign of $A \otimes B$, shifting $\det(O_L)$ or turning $N(a, b, c)$ into $-N(a, b, c)$. Check $\mathrm{Re}\,\mathrm{Tr}((A \otimes B)^\dagger K) > 0$ after normalization and negate $A$ when negative.

### Reopening Super-Fidelity Approximate 2-CNOT Synthesis

On exact unitary equivalence tracks, $|c| > 10^{-9}$ mandates 3 CNOTs. When migrating to a noisy hardware execution track where each CNOT incurs depolarizing error $\epsilon_{2q}$, re-open approximate 2-CNOT truncation [3] whenever the Weyl chamber distance satisfies $1 - \cos^2(c) < \epsilon_{2q}$, trading a tiny coherent angle $c$ for eliminating one full entangling gate.

## Related Work

Makhlin [4] and Kraus and Cirac [5] introduced the local invariants of two-qubit operations in the Magic Bell basis and characterized optimal entangling capability via the canonical interaction operator. Tucci [6] and Qiskit's `XXDecomposer` [3] generalize KAK synthesis from CNOT to fractional Ising and cross-resonance native hardware gates $R_{ZX}(\theta)$ of arbitrary interaction strength.

Within `knowledge/quantum/`, collect maximal two-qubit superblocks upstream via [commutation-dag-cnot-cancellation-and-two-qubit-resynthesis](../qubit-routing/commutation-dag-cnot-cancellation-and-two-qubit-resynthesis.md), use this card as the 2-qubit base case inside [quantum-shannon-and-zyz-multi-qubit-synthesis](../unitary-synthesis/quantum-shannon-and-zyz-multi-qubit-synthesis.md), and run it as a post-routing cleanup pass after [sabre-bidirectional-swap-routing](../qubit-routing/sabre-bidirectional-swap-routing.md).

## References

- [1] Farrokh Vatan and Colin Williams, "Optimal Quantum Circuits for General Two-Qubit Gates," Physical Review A 69, 032315 (2004), Equation 2, Theorems 1-3, and Figure 5 minimal 3-CNOT circuit. [arXiv:quant-ph/0308006](https://arxiv.org/abs/quant-ph/0308006); [DOI: 10.1103/PhysRevA.69.032315](https://doi.org/10.1103/PhysRevA.69.032315)
- [2] Vivek V. Shende, Stephen S. Bullock, and Igor L. Markov, "Recognizing Small-Circuit Structure in Two-Qubit Operators," Physical Review A 70, 012310 (2004), 0/1/2/3-CNOT Weyl chamber stratification. [arXiv:quant-ph/0308045](https://arxiv.org/abs/quant-ph/0308045)
- [3] Qiskit Two-Qubit Weyl Decomposition and Magic-Basis Local Invariants (`TwoQubitWeylDecomposition` in `two_qubit_decompose.py`). [Qiskit/qiskit@941bd1a3 (two_qubit_decompose.py)](https://github.com/Qiskit/qiskit/blob/941bd1a3/qiskit/synthesis/two_qubit/two_qubit_decompose.py)
- [4] Yuri Makhlin, "Nonlocal properties of two-qubit gates and mixed states, and the optimization of quantum computations," Quantum Information Processing, Vol. 1, No. 4, pp. 243-252 (2002). [arXiv:quant-ph/0002045](https://arxiv.org/abs/quant-ph/0002045)
- [5] Barbara Kraus and J. Ignacio Cirac, "Optimal creation of entanglement using a two-qubit gate," Physical Review A 63, 062309 (2001). [arXiv:quant-ph/0011050](https://arxiv.org/abs/quant-ph/0011050)
- [6] Robert R. Tucci, "An Introduction to Cartan's KAK Decomposition for QC Programmers" (2005), fractional two-qubit interaction generalization. [arXiv:quant-ph/0507171](https://arxiv.org/abs/quant-ph/0507171)
- [7] Quantinuum TKET Two-Qubit KAK Squash and Fidelity Decomposition (`Decomposition.cpp`). [Quantinuum/tket@45f7d779 (Decomposition.cpp)](https://github.com/Quantinuum/tket/blob/45f7d779/tket/src/Transformations/Decomposition.cpp)
