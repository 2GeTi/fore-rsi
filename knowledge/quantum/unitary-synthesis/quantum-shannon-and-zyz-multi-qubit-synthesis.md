<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Quantum Shannon Decomposition and Walsh-Gray Multiplexers Synthesize Multi-Qubit Unitaries Within Twice the Counting Bound

Quantum Shannon Decomposition (QSD) factors any $n$-qubit operator in $U(2^n)$ recursively through Cosine-Sine Decomposition and unitary demultiplexing into four $(n-1)$-qubit unitaries interleaved with three uniformly controlled single-qubit rotations. Synthesizing each uniformly controlled rotation via reflected Gray-code CNOT schedules and terminating the recursion at Cartan KAK two-qubit leaves reduces 3-qubit and 4-qubit dense unitaries to 20 and 100 CNOTs analytically, while exposing the exponential $\Theta(4^n)$ ceiling that forbids blind resynthesis on wide sparse subblocks.

## Background and Motivation

Quantum algorithms and peephole resynthesizers frequently specify 3-qubit, 4-qubit, or 5-qubit operations directly as dense $2^n \times 2^n$ unitary matrices or accumulate tangled multi-qubit subcircuits containing dozens of redundant Toffoli and controlled-phase gates. Naively expanding an $n$-qubit matrix through standard QR Givens rotations on two-level subspaces requires $O(n^2 4^n)$ CNOT gates, more than an order of magnitude above information-theoretic limits.

Every CNOT gate plus adjacent single-qubit rotations carries at most 4 continuous degrees of freedom, whereas $SU(2^n)$ has $4^n - 1$ real parameters. That dimension count forces any universal $n$-qubit circuit template to use at least $\lceil \frac{1}{4}(4^n - 3n - 1) \rceil$ CNOTs [6]. QSD [1] reaches $\frac{23}{48} 4^n - \frac{3}{2} 2^n + \frac{4}{3}$ CNOTs (tightened to $\frac{22}{48} 4^n$ by Block-ZXZ diagonal commutation [3, 4]), sitting within a factor of two of the universal lower bound without gradient search.

## Applicability

Use QSD with KAK two-qubit leaves whenever compiling arbitrary dense 3-qubit to 5-qubit unitaries (`U(8)` to `U(32)`) or resynthesizing dense connected 3-qubit to 4-qubit circuit blocks whose existing CNOT count exceeds the QSD analytical ceiling:

```text
n-qubit U --> Pure-NumPy CSD --> 2x Unitary Demultiplexing + 3x Walsh-Gray Multiplexers --> 2q KAK leaves
```

### Three-Tier Cross-Platform Applicability Scope

- Tier 1 universal core: Cosine-Sine Decomposition, unitary demultiplexing $U_0 \oplus U_1 = (I_2 \otimes V)(D \oplus D^\dagger)(I_2 \otimes W)$ [1], reflected Gray-code uniformly controlled rotations [2], and 2-qubit KAK base termination hold across all continuous-rotation gate sets in Qiskit [5], BQSKit [4], and TKET `ThreeQubitSquash` [7].
- Tier 2 recalibrated parameters: resynthesize 3-qubit windows only above 20 CNOTs (or 24 CNOTs without diagonal absorption) and 4-qubit windows only above 100 CNOTs; never contract sparse $\ge 5$-qubit subblocks where universal QSD's $\frac{22}{48}4^n$ scaling [3] explodes past 444 CNOTs.
- Tier 3 topology and basis specifics: disable dense QSD on discrete Clifford+$T$ fault-tolerant circuits (use algebraic XAG, QROAM, or phase-polynomial synthesis instead), and account for $+50\%$ to $+90\%$ routing overhead when mapping all-to-all Walsh-Gray multiplexers onto linear nearest-neighbor hardware.

## Principles and Analysis

### Orthogonal-Completion Cosine-Sine Decomposition Without SciPy Fragility

Partition an $n$-qubit unitary $U \in U(2^n)$ along its most significant qubit $q_0$ into four $m \times m$ blocks ($m = 2^{n-1}$):

$$
U = \begin{pmatrix} U_{00} & U_{01} \\ U_{10} & U_{11} \end{pmatrix} = \begin{pmatrix} L_0 & 0 \\ 0 & L_1 \end{pmatrix} \begin{pmatrix} C & -S \\ S & C \end{pmatrix} \begin{pmatrix} R_0^\dagger & 0 \\ 0 & R_1^\dagger \end{pmatrix}
$$

Here $L_0, L_1, R_0, R_1 \in U(m)$ are $(n-1)$-qubit unitaries, and $C = \mathrm{diag}(\cos\theta_0, \dots, \cos\theta_{m-1})$ and $S = \mathrm{diag}(\sin\theta_0, \dots, \sin\theta_{m-1})$ have angles $\theta_k \in [0, \frac{\pi}{2}]$. Notice that the central cosine-sine matrix applies $R_y(2\theta_k)$ to qubit $q_0$ conditioned on the lower $(n-1)$ qubits occupying basis state $|k\rangle$, which is a uniformly controlled rotation $M_{RY}(2\vec{\theta})$.

Computing SVD independently on $U_{00}$ and $U_{01}$ breaks down whenever singular values repeat or hit 0 or 1 (`Toffoli`, `Identity`, or tensor products), because independent SVD calls pick misaligned bases inside degenerate singular subspaces. Instead, derive all four unitaries deterministically from a single SVD $U_{00} = L_0 C R_0^\dagger$:

1. Because $U^\dagger U = I_{2m}$, the rotated lower-left block $Q_{10} = U_{10} R_0$ satisfies $Q_{10}^\dagger Q_{10} = I_m - C^2 = S^2$. Every column $k$ with $s_k = \sqrt{1 - c_k^2} > 0$ already gives the orthonormal column $(L_1)_{:, k} = (Q_{10})_{:, k} / s_k$; any zero-norm columns ($c_k = 1, s_k = 0$) are completed via SVD of the orthogonal projector $I_m - L_{1,\text{active}} L_{1,\text{active}}^\dagger$.
2. Multiplying $\begin{pmatrix} C & S \\ -S & C \end{pmatrix}$ against $\begin{pmatrix} L_0^\dagger U_{00} R_0 & L_0^\dagger U_{01} \\ L_1^\dagger U_{10} R_0 & L_1^\dagger U_{11} \end{pmatrix}$ enforces $R_1^\dagger = -S (L_0^\dagger U_{01}) + C (L_1^\dagger U_{11})$, which is automatically unitary for all $\theta_k \in [0, \frac{\pi}{2}]$.

### Unitary Demultiplexing of Block-Diagonal Factors

Each block-diagonal factor $U_0 \oplus U_1 = \mathrm{diag}(U_0, U_1)$ represents a quantum multiplexer applying $U_0$ when $q_0 = 0$ and $U_1$ when $q_0 = 1$. Shende, Bullock, and Markov [1] factor $U_0 \oplus U_1$ (Theorem 12) into two unconditional $(n-1)$-qubit gates surrounding one uniformly controlled $R_z$ rotation on $q_0$:

$$
\begin{pmatrix} U_0 & 0 \\ 0 & U_1 \end{pmatrix} = (I_2 \otimes V) \begin{pmatrix} D & 0 \\ 0 & D^\dagger \end{pmatrix} (I_2 \otimes W)
$$

Multiplying the upper block $U_0 = V D W$ by the adjoint of the lower block $U_1 = V D^\dagger W$ eliminates $W$:

$$
U_0 U_1^\dagger = V D^2 V^\dagger
$$

Because $H_{\text{prod}} = U_0 U_1^\dagger$ is unitary, its Hermitian and skew-Hermitian parts commute. Diagonalizing $\frac{1}{2}(H_{\text{prod}} + H_{\text{prod}}^\dagger) + \gamma \frac{1}{2i}(H_{\text{prod}} - H_{\text{prod}}^\dagger)$ with `np.linalg.eigh` guarantees a strictly unitary eigenbasis $V$ even at degenerate eigenvalues. Setting $\phi_k = -\arg((V^\dagger U_0 U_1^\dagger V)_{kk})$ defines $D = \mathrm{diag}(e^{-i\phi_k / 2})$ (which applies $R_z(\phi_k)$ to $q_0$ conditioned on $|k\rangle$) and $W = D V^\dagger U_1$.

### Walsh-Hadamard Gray-Code Multiplexer Synthesis and Recurrence Cost

An $m$-controlled rotation $M_{R_a}(\vec{\theta})$ ($a \in \{Y, Z\}$) with $m = n - 1$ control wires expands into $2^{n-1}$ alternating single-qubit rotations $R_a(\alpha_j)$ on $q_0$ and $2^{n-1}$ CNOTs targeting $q_0$ [2]. Ordering the CNOT control flips by the cyclic difference of the reflected binary Gray code $g_j = j \oplus (j \gg 1)$ ensures each basis state $|i\rangle$ accumulates signs $(-1)^{\mathrm{popcount}(i \,\&\, g_j)}$ across step $j$:

$$
\vec{\alpha} = \frac{1}{2^{n-1}} H_{\text{Gray}}^\top \vec{\theta}, \qquad (H_{\text{Gray}})_{i, j} = (-1)^{\mathrm{popcount}(i \,\&\, g_j)}
$$

One QSD level reduces an $n$-qubit unitary into four $(n-1)$-qubit unitaries plus three multiplexers costing $3 \cdot 2^{n-1}$ CNOTs [1]:

$$
C(n) = 4\,C(n - 1) + 3 \cdot 2^{n-1}
$$

Stopping the recursion at $n = 2$ where Cartan KAK ([kak-su4-optimal-cnot-decomposition](../unitary-synthesis/kak-su4-optimal-cnot-decomposition.md)) synthesizes each 2-qubit leaf in $C(2) \le 3$ CNOTs yields $C(3) = 4(3) + 12 = 24$ CNOTs (or 20 CNOTs when absorbing the trailing multiplexer CNOT into adjacent 2-qubit leaves [1, 5], and $\frac{22}{48}4^n$ via Block-ZXZ diagonal extraction [3, 4]), versus $C(3) = 36$ CNOTs if recursed all the way down to $n = 1$ ($C(1) = 0$).

## Method and Implementation

Upstream implementations in Qiskit, BQSKit, and Quantinuum TKET (`ThreeQubitSquash.cpp` [7]) are indexed in [code_refs.md](./quantum-shannon-and-zyz-multi-qubit-synthesis/code_refs.md). The companion directory packages the recursive Quantum Shannon Decomposer with Walsh-Gray multiplexers and 2-qubit Cartan KAK base leaves in [qsd_synthesis.py](./quantum-shannon-and-zyz-multi-qubit-synthesis/qsd_synthesis.py) alongside its Haar, Toffoli, and sparse-inflation probe in [verify_probe.py](./quantum-shannon-and-zyz-multi-qubit-synthesis/verify_probe.py). The two core analytical primitives below perform single-SVD orthogonal-completion Cosine-Sine Decomposition and Hermitian-stabilized unitary demultiplexing without SciPy dependencies:

```python
from __future__ import annotations

import numpy as np


def cosine_sine_decompose(
    unitary: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy CSD safe across degenerate, zero, and unit singular values."""
    half = unitary.shape[0] // 2
    u00, u01 = unitary[:half, :half], unitary[:half, half:]
    u10, u11 = unitary[half:, :half], unitary[half:, half:]

    l0, c_vals, r0h = np.linalg.svd(u00)
    c_vals = np.clip(c_vals, 0.0, 1.0)
    q10 = u10 @ r0h.conj().T
    s_vals = np.sqrt(np.maximum(0.0, 1.0 - c_vals * c_vals))

    active = s_vals > 1e-12
    l1 = np.zeros((half, half), dtype=np.complex128)
    if np.any(active):
        l1[:, active] = q10[:, active] / s_vals[active]
    if not np.all(active):
        proj = np.eye(half, dtype=np.complex128) - (
            l1[:, active] @ l1[:, active].conj().T if np.any(active) else 0.0
        )
        u_comp, _, _ = np.linalg.svd(proj)
        l1[:, ~active] = u_comp[:, : int(np.sum(~active))]

    r1h = -np.diag(s_vals) @ (l0.conj().T @ u01) + np.diag(c_vals) @ (l1.conj().T @ u11)
    return l0, l1, 2.0 * np.arctan2(s_vals, c_vals), r0h, r1h


def demultiplex_pair(u0: np.ndarray, u1: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Factor diag(u0, u1) = (I_2 x V) @ Multiplexed_Rz(phi) @ (I_2 x W)."""
    prod = u0 @ u1.conj().T
    herm_re = 0.5 * (prod + prod.conj().T)
    herm_im = -0.5j * (prod - prod.conj().T)
    _, v_mat = np.linalg.eigh(herm_re + 0.718281828 * herm_im)
    rz_angles = -np.angle(np.diag(v_mat.conj().T @ prod @ v_mat))
    w_mat = np.diag(np.exp(-0.5j * rz_angles)) @ v_mat.conj().T @ u1
    return v_mat, rz_angles, w_mat
```

Run the standalone falsification probe to confirm 36-to-24-to-20 CNOT reduction on 3-qubit Haar unitaries, 120-to-100 CNOT reduction on 4-qubit Haar unitaries, degenerate Toffoli synthesis, and sparse-circuit inflation detection:

```bash
python3 knowledge/quantum/unitary-synthesis/quantum-shannon-and-zyz-multi-qubit-synthesis/verify_probe.py
```

## Experimental Setup

Shende, Bullock, and Markov [1] and Krol and Al-Ars [3] benchmarked recursive decomposition across $n = 2$ to $n = 7$ qubits. Production compilers implement both variants in BQSKit [4] and Qiskit [5]. Our probe verifies exact $U^\dagger V \propto I$ parity on Haar-random 3-qubit and 4-qubit unitaries, degenerate singular-value matrices (`Toffoli` and $I_8$), and a sparse 4-qubit counterexample.

### Baseline Credibility and Conditional Premises

Analytical QSD tables [1, 3] assume a dense, unstructured target unitary in $U(2^n)$ and all-to-all CNOT connectivity. Two hidden caveats apply when deploying QSD inside a full circuit compiler. First, the Walsh-Gray multiplexer [2] places long-range CNOTs from every lower wire `control_qs` onto `q_top`; routing a 20-CNOT 3-qubit QSD block onto a linear 3-qubit hardware chain inflates the routed cost to roughly 32 to 38 CNOTs unless decomposed with linear-nearest-neighbor Gray codes. Second, structured oracles (`Toffoli` costs 6 CNOTs analytically, whereas generic 3-qubit QSD without post-scanning emits 14 to 20 CNOTs) lose their algebraic sparsity when treated as opaque dense matrices.

## Results and Boundaries

Terminating QSD at 2-qubit KAK leaves and commuting two-qubit diagonals (`opt_a1` and `opt_a2` in Qiskit [5]; `BlockZXZPass` in BQSKit [3, 4]) scales exponentially with $4^n$ yet stays within 2x of the universal parameter-counting lower bound [6]:

| Qubit Width $n$ | Universal Lower Bound [6] | 1q-Leaf QSD [1] | 2q-KAK Leaf QSD [1] | Diagonal-Merged QSD / Block-ZXZ [1, 3] |
| --- | --- | --- | --- | --- |
| $n = 2$ | 3 CNOTs | 6 CNOTs | 3 CNOTs | 3 CNOTs |
| $n = 3$ | 14 CNOTs | 36 CNOTs | 24 CNOTs | 20 CNOTs |
| $n = 4$ | 61 CNOTs | 168 CNOTs | 120 CNOTs | 100 CNOTs |
| $n = 5$ | 252 CNOTs | 720 CNOTs | 528 CNOTs | 444 CNOTs |
| $n = 6$ | 1,019 CNOTs | 2,976 CNOTs | 2,208 CNOTs | 1,868 CNOTs |

### Three-Tier Boundary Summary

- Tier 1 universal crossovers: because $C_{\text{QSD}}(n) \approx \frac{22}{48} 4^n$ quadruples with every added qubit, guard every block replacement strictly with `candidate.cnot_count < original_cnots` (crossing over at $> 20$ CNOTs for $n = 3$ and $> 100$ CNOTs for $n = 4$) and never invoke dense QSD above $n = 5$ inside automated passes.
- Tier 2 structured-block alternatives: on sparse 3-qubit blocks with 8 to 19 CNOTs (such as Toffoli or 3-qubit Trotter steps), analytical QSD cannot compress below 20 CNOTs; switch to e-graph equality saturation or bottom-up numerical instantiation (`QSearch` [4]) when compile budgets allow.
- Tier 3 SVD subspace alignment guard: derive $L_1$ and $R_1^\dagger$ by orthogonal projection from a single `svd(U00)` call and diagonalize Hermitian combinations in `demultiplex_pair` so degenerate singular values on structured unitaries never misalign subspaces.

## Pitfalls and Troubleshooting

### Independent SVD Subspace Misalignment on Structured Unitaries

Running separate SVDs on the upper-left and upper-right subblocks (as in naive ports of `BlockZXZPass.initial_decompose` [4]) produces non-commuting polar factors whenever $U$ has repeated singular values, such as on Toffoli, Fredkin, QFT, or tensor-product layers. Always derive $L_1$ and $R_1^\dagger$ by orthogonal projection from a single `svd(U00)` call so shared singular subspaces stay aligned.

### Big-Endian Versus Little-Endian Gray-Code Control Indexing

In `walsh_gray_multiplexer`, row $i \in [0, 2^m - 1]$ of the angle vector indexes computational basis states $|c_0 c_1 \dots c_{m-1}\rangle$ of `control_qs`. When adjacent Gray codewords differ at bit position $b$, bit $b = 0$ corresponds to the least significant control wire $c_{m-1}$ (`control_qs[m - 1]`), whereas $b = m - 1$ corresponds to the most significant control wire $c_0$ (`control_qs[0]`). Reversing the index order scrambles multiplexed angles across non-symmetric states while accidentally passing uniform-angle tests.

### Degenerate Eigenvectors During Unitary Demultiplexing

Calling `np.linalg.eig(u0 @ u1.conj().T)` when $u_0 u_1^\dagger$ has repeated eigenvalues (for example `demultiplex_pair(I, C)` on a controlled gate where $m - 1$ eigenvalues equal $+1$) can return non-orthogonal eigenvectors inside the $+1$ eigenspace, breaking unitarity of $V$ and $W$. Diagonalizing a Hermitian combination of $P + P^\dagger$ and $-i(P - P^\dagger)$ via `np.linalg.eigh` guarantees $V^\dagger V = I_m$ to machine precision.

### Reopening Numerical QSearch / QFactor Synthesis on Sparse 3-Qubit Blocks

When a 3-qubit subblock contains 8 to 19 CNOTs (such as a `Toffoli` or 3-qubit Trotter step), analytical QSD's 20-CNOT ceiling cannot compress it. If compile-time budget allows 50 to 500 ms per unique 3-qubit block, re-open bottom-up numerical instantiation (`QSearch` and `ScanningGateRemovalPass` in BQSKit [4]), which prunes zero-effect CNOTs from a 20-CNOT QSD seed down to 6 to 12 CNOTs.

## Related Work

Möttönen et al. [2] introduced Gray-code uniformly controlled rotation synthesis, Shende, Bullock, and Markov [1] established QSD with two-qubit diagonal absorption, and Krol and Al-Ars [3] replaced the central multiplexed $R_y$ with a Block-ZXZ factorization that saves $2(4^{n-2} - 1)$ CNOTs via trailing-diagonal extraction.

Within `knowledge/quantum/`, delegate every 2-qubit base leaf to [kak-su4-optimal-cnot-decomposition](../unitary-synthesis/kak-su4-optimal-cnot-decomposition.md), partition circuits into candidate 2-qubit and 3-qubit blocks via [commutation-dag-cnot-cancellation-and-two-qubit-resynthesis](../qubit-routing/commutation-dag-cnot-cancellation-and-two-qubit-resynthesis.md), and route emitted multiplexers onto physical topologies with [sabre-bidirectional-swap-routing](../qubit-routing/sabre-bidirectional-swap-routing.md).

## References

- [1] Vivek V. Shende, Stephen S. Bullock, and Igor L. Markov, "Synthesis of Quantum Logic Circuits," IEEE Transactions on Computer-Aided Design of Integrated Circuits and Systems, Vol. 25, No. 6, pp. 1000-1010 (2006), Theorems 9-13 and Table 1 QSD CNOT bounds. [arXiv:quant-ph/0406176](https://arxiv.org/abs/quant-ph/0406176)
- [2] Mikko Möttönen, Juha J. Vartiainen, Ville Bergholm, and Martti M. Salomaa, "Quantum Circuits for General Multiqubit Gates," Physical Review Letters 93, 130502 (2004), reflected Gray-code uniformly controlled rotations. [arXiv:quant-ph/0404089](https://arxiv.org/abs/quant-ph/0404089)
- [3] Anna M. Krol and Zaid Al-Ars, "Highly Efficient Decomposition of n-Qubit Quantum Gates Based on Block-ZXZ Decomposition" (2024), Table 1 $\frac{22}{48}4^n$ diagonal-commuted bound. [arXiv:2403.13692](https://arxiv.org/abs/2403.13692)
- [4] BQSKit Quantum Shannon and Block-ZXZ Synthesis Passes (`FullQSDPass` and `BlockZXZPass`). [BQSKit/bqskit@9324d64a (qsd.py)](https://github.com/BQSKit/bqskit/blob/9324d64a/bqskit/passes/synthesis/qsd.py); [bzxz.py](https://github.com/BQSKit/bqskit/blob/9324d64a/bqskit/passes/synthesis/bzxz.py)
- [5] Qiskit Recursive Quantum Shannon Decomposer (`qs_decomposition` with two-qubit diagonal absorption). [Qiskit/qiskit@941bd1a3 (qsd.py)](https://github.com/Qiskit/qiskit/blob/941bd1a3/qiskit/synthesis/unitary/qsd.py)
- [6] Vivek V. Shende, Stephen S. Bullock, and Igor L. Markov, "Recognizing Small-Circuit Structure in Two-Qubit Operators," Physical Review A 70, 012310 (2004), Proposition III.1 universal parameter-counting lower bound. [arXiv:quant-ph/0308045](https://arxiv.org/abs/quant-ph/0308045)
- [7] Quantinuum TKET Three-Qubit Shannon Squash Transformation (`ThreeQubitSquash.cpp`). [Quantinuum/tket@45f7d779 (ThreeQubitSquash.cpp)](https://github.com/Quantinuum/tket/blob/45f7d779/tket/src/Transformations/ThreeQubitSquash.cpp)
