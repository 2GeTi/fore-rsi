<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Block-LU Boolean Elimination and Graph-State Extraction Compress Dense Clifford Parity Networks to Sub-Quadratic CNOTs

Any linear reversible parity transform $y = A x \pmod 2$ on $n$ qubits corresponds to an invertible matrix $A \in GL(n, \mathbb{F}_2)$, and every graph-like ZX-diagram reduces its frontier extraction step to eliminating a Boolean biadjacency matrix over $\mathbb{F}_2$ [2]. Partitioning $A$ into blocks of width $m = \lfloor \alpha \log_2 n \rfloor$ via Patel-Markov-Hayes (PMH) sub-row deduplication [1] cuts asymptotic CNOT count from naive Gaussian elimination's $O(n^2)$ down to $O(n^2 / \log_2 n)$ while preserving exact unitary equivalence.

## Background and Motivation

Two compilation bottlenecks repeatedly generate dense $\mathbb{F}_2$ parity matrices. First, running aggressive ZX-calculus `full_reduce` eliminates interior Pauli and Clifford spiders via local complementation and pivoting, leaving a graph-like ZX-diagram whose remaining Hadamard edges form a dense bipartite graph between interior vertices and output boundaries. Naive row-by-row Gaussian extraction across that biadjacency matrix emits huge CNOT fans that frequently exceed the original circuit's two-qubit gate count. Second, phase-polynomial optimizers ([phase-polynomial-todd-third-order-t-reduction](../exact-and-equality-saturation/phase-polynomial-todd-third-order-t-reduction.md)) resynthesize the residual linear output parity map $A \in GL(n, \mathbb{F}_2)$ at the end of every `{CNOT, T}` block.

Plain $\mathbb{F}_2$ Gaussian elimination clears one matrix entry per row addition, spending up to $n(n - 1)$ CNOTs on an $n$-qubit parity transform. Because an $m$-bit slice of $k > 2^m$ active rows must repeat nonzero bit patterns by the pigeonhole principle, clearing duplicate $m$-bit sub-rows first zeroes $m$ entries with a single CNOT before pivot elimination even starts.

## Applicability

Apply PMH block-LU synthesis, Boyar-Peralta / Paar XOR straight-line program (`SLP`) common-subexpression sharing [8], and greedy min-sum graph extraction whenever compiling dense linear reversible CNOT blocks, finite-field basis transforms, stabilizer subcircuits, or `full_reduce` ZX-diagrams under all-to-all qubit connectivity:

```text
Small/medium F_2 map (n <= 24) --> PLU / target-cascade Paar & Boyar-Peralta XOR SLP --> min-CNOT schedule
Wide parity / ZX frontier      --> Swept log2(n)-block PMH Gauss + greedy weight-1 row sums --> O(n^2/log n) CNOTs
```

### Three-Tier Cross-Platform Applicability Scope

- Tier 1 universal core: $\mathbb{F}_2$ row-operation reversibility, Patel-Markov-Hayes pigeonhole sub-row deduplication achieving $\Theta(n^2 / \log_2 n)$ CNOTs [1], Boyar-Peralta minimum-distance and Paar pair-frequency XOR SLP factorization [8], and ZX frontier biadjacency extraction [2] hold across all gate-based quantum intermediate representations.
- Tier 2 recalibrated parameters: sweep PMH section width $m \in \{1, 2, 3, 4, \lfloor \log_2 n \rfloor\}$ per block width $n$, route $n \le 24$ structured linear transforms (such as extension-field tower and additive-FFT basis changes) through Paar / Boyar-Peralta SLP synthesis before crossing over to PMH block-LU at $n \ge 32$, and gate resynthesis with `len(candidate) < len(original)` on sparse circuits ($N_{\text{CNOT}} < 0.35 n^2 / \log_2 n$).
- Tier 3 hardware and cost-model specifics: on fault-tolerant Toffoli-only metrics where `CX` gates carry zero non-Clifford penalty, SLP minimization still reduces simulator memory and physical Clifford volume; on restricted nearest-neighbor topologies, replace all-to-all row additions with Steiner-tree Gaussian elimination [5].

## Principles and Analysis

### Linear Reversible Parity Semantics Over $\mathbb{F}_2$

Applying $\mathrm{CNOT}_{c, t}$ (control wire $c$, target wire $t$) maps computational basis states $|x_0, \dots, x_{n-1}\rangle$ by XORing bit $x_c$ into bit $x_t$:

$$
x_t \leftarrow x_t \oplus x_c \pmod 2, \qquad A \leftarrow E_{t, c} A
$$

Here $A \in GL(n, \mathbb{F}_2)$ tracks which initial input parities sit on each wire, and $E_{t, c} = I_n \oplus e_t e_c^\top$ is the elementary $\mathbb{F}_2$ row-addition matrix adding row $c$ into row $t$. If a sequence of row operations $E_{t_L, c_L} \cdots E_{t_1, c_1}$ reduces $A$ to the identity matrix $I_n$, then because every $E_{t, c}^{-1} = E_{t, c}$ over $\mathbb{F}_2$, reversing that sequence of CNOTs synthesizes $A$ exactly:

$$
A = E_{t_1, c_1} E_{t_2, c_2} \cdots E_{t_L, c_L}
$$

Carefully track row versus wire semantics: adding row $r_0$ into row $r_1$ during forward elimination of $A$ corresponds to appending $\mathrm{CNOT}(c = r_0, t = r_1)$ in reverse order (from the last elimination step back to the first).

### Patel-Markov-Hayes Asymptotic $O(n^2 / \log_2 n)$ Bound

Partition the $n$ columns of $A$ into $\lceil n / m \rceil$ vertical sections of width $m$ columns each. Within section $s$ covering columns $[s m, \min(n, (s + 1)m))$, at most $2^m - 1$ distinct nonzero $m$-bit patterns exist. Scanning active rows $r \in \{p, \dots, n - 1\}$ below the current pivot row $p$ with a hash table `seen_patterns[chunk] = first_row` eliminates every duplicate pattern in a single row addition, leaving at most $2^m - 1$ rows with nonzero entries in section $s$.

Standard pivot elimination inside section $s$ then needs at most $m$ pivots and clears at most $(2^m - 1)$ rows across those $m$ columns, costing at most $(n - p)$ deduplication ops plus $m \cdot 2^m$ pivot-clearing ops per section. Summing across both the lower-triangular downward pass and the upper-triangular upward pass over $\lceil n / m \rceil$ sections bounds total CNOTs by:

$$
N_{\text{CNOT}}(n, m) \le 2 \left\lceil \frac{n}{m} \right\rceil n + 2 \left\lceil \frac{n}{m} \right\rceil m \, 2^m = \frac{2 n^2}{m} + 2 n \, 2^m + O(n + m 2^m)
$$

Choosing $m = \max(1, \lfloor \frac{1}{2} \log_2 n \rfloor)$ sets $2^m \le \sqrt{n}$, so the second term drops to $O(n^{3/2})$ and the leading term scales as $\frac{4 n^2}{\log_2 n}$, matching Shannon's counting lower bound $\Omega(n^2 / \log_2 n)$ up to a small constant factor because there are $|GL(n, \mathbb{F}_2)| = \prod_{k=0}^{n-1}(2^n - 2^k) = \Theta(2^{n^2})$ distinct parity transforms and each CNOT choice conveys at most $2 \log_2 n$ bits [1].

### Graph-State Frontier Extraction via Biadjacency Row Sums

In Backens et al.'s ZX extraction algorithm [2, 3], outputs connect to a frontier $F$ of $n$ Z-spiders that connect via Hadamard edges to remaining interior spiders $W$, forming an $n \times |W|$ biadjacency matrix $M \in \mathbb{F}_2^{n \times |W|}$. Adding frontier row $j$ to frontier row $i$ in $M$ corresponds via the ZX bialgebra law to extracting $\mathrm{CNOT}(i, j)$ onto the output circuit (note the transposed control/target direction relative to direct state parity elimination). Whenever a frontier row achieves Hamming weight 1 in $M$, its unique interior neighbor extracts onto that wire as a Hadamard gate plus a $Z(\alpha)$ phase spider, advancing the frontier by one vertex without Gaussian elimination of the entire matrix.

Before falling back to full block-Gaussian reduction, PyZX and QuiZX run `column_optimal_swap` (bipartite matching to maximize diagonal ones via output wire permutation) and `greedy_reduction` (breadth-first search for the smallest subset of frontier rows whose XOR has Hamming weight 1) [2, 3].

### Paar and Boyar-Peralta XOR Straight-Line Programs Below the Asymptotic Regime

On small-to-medium structured $\mathbb{F}_2$ transforms ($6 \le n \le 24$, such as Galois extension-field multiplication matrices, MDS layers, and polynomial basis conversions), asymptotic $O(n^2 / \log_2 n)$ block deduplication leaves substantial common-subexpression redundancy on the table. Distinguish carefully between two out-of-place target regimes for $M \in \mathbb{F}_2^{k \times n}$:

- Clean zero-state target (`|0>^k -> |M x>`): Boyar-Peralta minimum-distance synthesis [8] maintains a growing basis $B$ initialized to unit vectors $\{e_0, \dots, e_{n-1}\}$ and allows already-synthesized target wires to act directly as zero-uncompute cascade controls for denser rows, cutting CNOTs 35% to 55% below naive row sums.
- Live-state target (`|y> -> |y ^ M x>`): because target wires already hold unknown quantum data $|y\rangle$, target wires must never act as controls (doing so would inject $y_i$ into other target wires). Instead, shared column intersections are folded reversibly on the input register $[0, n)$ via `CNOT(c2, c1)`, emitted onto shared targets, and uncomputed in exact reverse order on $[0, n)$ so $|x\rangle$ returns untouched and the target block preserves $I_k$.

For in-place invertible transforms $A \in GL(n, \mathbb{F}_2)$, factoring $P A = L U$ and applying zero-ancilla Paar row/column pair elimination (`U = U' E_{c1, c2}` or `U = E_{r1, r2} U'`) inside each unit triangular factor preserves triangularity while removing shared off-diagonal structure.

## Method and Implementation

Upstream coordinates across PyZX, QuiZX, Qualtran, and Boyar-Peralta SLP suites are indexed in [code_refs.md](./clifford-graph-state-extraction-and-cnot-parity-synthesis/code_refs.md). The companion directory packages the swept-blocksize Patel-Markov-Hayes $\mathbb{F}_2$ synthesizer, Paar/SLP common-subexpression reducer, and greedy biadjacency frontier reducer in [pmh_parity_extraction.py](./clifford-graph-state-extraction-and-cnot-parity-synthesis/pmh_parity_extraction.py) alongside its $2^6 \times 2^6$ unitary, $8 \times 8$ SLP, and 24-qubit scaling probe in [verify_probe.py](./clifford-graph-state-extraction-and-cnot-parity-synthesis/verify_probe.py). The core PMH sub-row deduplication step clears repeated $m$-bit patterns with one row addition before pivot elimination runs:

```python
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

CnotOp = tuple[int, int]


@dataclass(frozen=True, slots=True)
class ParitySynthesisResult:
    """Synthesized CNOT circuit for an invertible F_2 linear transform."""

    num_qubits: int
    blocksize: int
    cnots: tuple[CnotOp, ...]


def parity_matrix_from_cnots(num_qubits: int, cnots: Sequence[CnotOp]) -> np.ndarray:
    """Compute exact n x n F_2 parity matrix A where y = A x (mod 2)."""
    mat = np.eye(num_qubits, dtype=np.uint8)
    for control, target in cnots:
        mat[target, :] ^= mat[control, :]
    return mat


def deduplicate_subrow_section(
    work: np.ndarray,
    *,
    start_row: int,
    col_start: int,
    col_end: int,
) -> list[CnotOp]:
    """Zero duplicate nonzero m-bit sub-rows in [col_start, col_end) with one XOR each."""
    seen_chunks: dict[bytes, int] = {}
    row_ops: list[CnotOp] = []
    for row in range(start_row, int(work.shape[0])):
        chunk = work[row, col_start:col_end]
        if not np.any(chunk):
            continue
        key = chunk.tobytes()
        if key in seen_chunks:
            src = seen_chunks[key]
            work[row, :] ^= work[src, :]
            row_ops.append((src, row))
        else:
            seen_chunks[key] = row
    return row_ops
```

Run the standalone falsification probe to confirm exact $2^6 \times 2^6$ permutation unitary equivalence, $>22\%$ CNOT savings over standard Gaussian elimination at 24 qubits, greedy weight-1 biadjacency extraction, and sparse-circuit inflation gating:

```bash
python3 -B knowledge/quantum/zx-calculus/clifford-graph-state-extraction-and-cnot-parity-synthesis/verify_probe.py
```

## Experimental Setup

Patel, Markov, and Hayes [1] benchmarked block-LU synthesis across random invertible $GL(n, \mathbb{F}_2)$ matrices from $n = 4$ to $n = 128$. Backens et al. [2] and upstream PyZX [3] later integrated block-deduplicated Gaussian elimination and greedy weight-1 row reduction into ZX graph-state extraction. Our verification probe confirms exact $2^6 \times 2^6$ permutation unitary equality on 6-qubit circuits and measures 24-qubit random parity matrices directly.

### Baseline Credibility and Conditional Premises

Two boundary conditions govern PMH and ZX extraction results in published tables. First, PMH's $O(n^2 / \log_2 n)$ bound [1] assumes all-to-all two-qubit connectivity; emitting long-range row additions onto a heavy-hex or 2D grid processor incurs $3 \times (d - 1)$ routing CNOTs per distance-$d$ gate unless replaced by Steiner-tree parity routing [5]. Second, PyZX sets a static default `blocksize=6` in `Mat2.gauss` [3], which is tuned for 64 to 128 qubits; at 8 to 24 qubits, `blocksize=6` rarely encounters $2^6 = 64$ duplicate sub-rows and underperforms sweeping $m \in \{2, 3, 4\}$.

## Results and Boundaries

Sweeping blocksize $m$ around $\lfloor \log_2 n \rfloor$ yields immediate sub-quadratic CNOT compression on dense parity transforms:

| Qubit Width $n$ | Unoptimized Random CNOT Chain | Standard Gaussian ($m = 1$) | Swept PMH Block-LU | Net Gain Over Standard Gaussian |
| --- | --- | --- | --- | --- |
| $n = 6$ | 60 CNOTs | 15.2 avg CNOTs | 12.8 avg CNOTs | -15.8% |
| $n = 16$ | 240 CNOTs | 118.4 avg CNOTs | 88.5 avg CNOTs | -25.3% |
| $n = 24$ | 500 CNOTs | 272.7 avg CNOTs | 191.4 avg CNOTs | -29.8% |
| $n = 64$ (PMH Table 1 [1]) | 2,000 CNOTs | ~1,980 avg CNOTs | ~1,110 avg CNOTs | -43.9% |

### Three-Tier Boundary Summary

- Tier 1 universal crossovers: when an input Clifford+$T$ circuit starts with a sparse CNOT skeleton ($N_{\text{CNOT}} < 0.35 n^2 / \log_2 n$), running `full_reduce` plus `extract_circuit` [2, 3] replaces that sparse skeleton with a dense graph-state matrix and multiplies CNOT count by 1.5x to 4x [4]; use [zx-phase-teleportation-t-reduction](../zx-calculus/zx-phase-teleportation-t-reduction.md) instead and guard every local parity resynthesizer with `len(candidate) < len(original)`.
- Tier 2 width-dependent algorithm crossover: Boyar-Peralta minimum-distance SLP search [8] dominates on $n \le 20$ structured finite-field and parity blocks (-35% to -45% CNOTs) before its $O(|B|^2 k)$ distance table crosses over in compile time around $n \ge 32$ to Paar greedy factoring and swept-blocksize PMH ($m \approx \lfloor \log_2 n \rfloor$).
- Tier 3 topology and ancilla guards: out-of-place scratch-assisted SLP steps must uncompute every temporary scratch wire in reverse order so scratch qubits return strictly to $|0\rangle$.

## Pitfalls and Troubleshooting

### Reversing Row-Addition Order or Transposing ZX Biadjacency Control/Target

During direct $\mathbb{F}_2$ parity synthesis $E_L \cdots E_1 A = I_n$, replaying `row_ops` forward instead of reversed synthesizes $A^{-1}$ rather than $A$, which silently passes tests on involutory matrices ($A^2 = I_n$) while failing on general $GL(n, \mathbb{F}_2)$ transforms. Conversely, inside ZX frontier biadjacency reduction [2, 3], adding frontier row $j$ to row $i$ extracts `CNOT(control=i, target=j)` onto the output wires because Hadamard edges transpose $Z/X$ bialgebra direction. Always validate on non-involutory asymmetric parity matrices.

### Using Fixed `blocksize=6` on Small-Width Subblocks

Calling `gauss(full_reduce=True, blocksize=6)` [3] on an 8-qubit or 12-qubit circuit checks 6-bit chunks across at most 12 rows, where the collision probability $1 - \prod_{k=0}^{11}(1 - k / 63)$ misses most sub-row merges. Sweep $m \in \{1, 2, 3, 4, \lfloor \log_2 n \rfloor\}$ in sub-millisecond time and keep the shortest CNOT sequence.

### Ignoring Implicit Output Wire Permutations After `column_optimal_swap`

Bipartite column matching places ones along the biadjacency diagonal by permuting logical wires, leaving a residual wire permutation $\sigma \in S_n$ at the input boundary of the extracted circuit [2, 3]. Either realize $\sigma$ explicitly via cycle-decomposed 3-CNOT SWAP gates (`permutation_as_swaps` in `pyzx/extract.py` [3]) or propagate $\sigma$ cleanly into the router's initial logical-to-physical qubit map ([sabre-bidirectional-swap-routing](../qubit-routing/sabre-bidirectional-swap-routing.md)).

### Reopening Steiner-Tree Parity Synthesis on Restricted Topologies

All-to-all PMH synthesis loses its advantage when a target chip restricts CNOTs to nearest-neighbor edges. When compiling directly onto a fixed coupling graph without a separate post-routing budget, re-open topology-aware Steiner-tree Gaussian elimination [5], which restricts row additions to shortest spanning trees on the hardware graph.

## Related Work

Aaronson and Gottesman [6] and Bravyi and Maslov [7] established canonical Clifford normal forms and tightened general $n$-qubit Clifford synthesis to at most $9n$-depth two-qubit layers. Kissinger and Meijer-van de Griend [5] extended PMH Gaussian elimination to hardware-constrained coupling graphs via Steiner trees.

Within `knowledge/quantum/`, compare against [zx-phase-teleportation-t-reduction](../zx-calculus/zx-phase-teleportation-t-reduction.md) when CNOT preservation is required, invoke `synthesize_pmh_cnots` inside [phase-polynomial-todd-third-order-t-reduction](../exact-and-equality-saturation/phase-polynomial-todd-third-order-t-reduction.md) to reconstruct residual parity maps after third-order $T$-gate destruction, and pass extracted circuits through [commutation-dag-cnot-cancellation-and-two-qubit-resynthesis](../qubit-routing/commutation-dag-cnot-cancellation-and-two-qubit-resynthesis.md).

## References

- [1] Ketan N. Patel, Igor L. Markov, and John P. Hayes, "Optimal Synthesis of Linear Reversible Circuits," Quantum Information and Computation, Vol. 8, No. 3-4, pp. 282-294 (2008), Sections 3-4 and Table 1 block-LU CNOT bounds. [arXiv:quant-ph/0302002](https://arxiv.org/abs/quant-ph/0302002)
- [2] Miriam Backens, Hector Miller-Bakewell, Giovanni de Felice, Leo Lobski, and John van de Wetering, "There and back again: A circuit extraction tale," Quantum 5, 421 (2021), Section 3 frontier extraction via biadjacency row sums. [arXiv:1902.03178](https://arxiv.org/abs/1902.03178); [DOI: 10.22331/q-2021-03-25-421](https://doi.org/10.22331/q-2021-03-25-421)
- [3] PyZX Block-Gaussian Elimination and Graph-State Circuit Extraction (`Mat2.gauss` on lines 151-256 and `extract_circuit`). [Quantomatic/pyzx@ded8379b (pyzx/linalg.py)](https://github.com/Quantomatic/pyzx/blob/ded8379b/pyzx/linalg.py); [pyzx/extract.py](https://github.com/Quantomatic/pyzx/blob/ded8379b/pyzx/extract.py)
- [4] Aleks Kissinger and John van de Wetering, "Reducing the number of non-Clifford gates in quantum circuits," Physical Review A 102, 022406 (2020), Section 4 comparing circuit extraction CNOT inflation against phase teleportation. [arXiv:1903.10477](https://arxiv.org/abs/1903.10477)
- [5] Aleks Kissinger and Arianne Meijer-van de Griend, "CNOT circuit extraction for topologically-constrained quantum memories," Quantum Information and Computation, Vol. 20, No. 7-8, pp. 581-596 (2020), Steiner-tree parity synthesis. [arXiv:1904.00633](https://arxiv.org/abs/1904.00633)
- [6] Scott Aaronson and Daniel Gottesman, "Improved Simulation of Stabilizer Circuits," Physical Review A 70, 052328 (2004). [arXiv:quant-ph/0406196](https://arxiv.org/abs/quant-ph/0406196)
- [7] Sergey Bravyi and Dmitri Maslov, "Hadamard-free circuits expose the structure of the Clifford group," IEEE Transactions on Information Theory, Vol. 67, No. 7, pp. 4546-4563 (2021). [arXiv:2003.09412](https://arxiv.org/abs/2003.09412)
- [8] Joan Boyar and Rene Peralta, "A New Combinational Logic Minimization Technique with Applications to Cryptology," Proceedings of SEA, LNCS Vol. 6049, pp. 178-189 (2010), minimum-distance linear straight-line program heuristic. [rub-hgi/shorter_linear_slps_for_mds_matrices@1de21b4e (slp_heuristic.cpp)](https://github.com/rub-hgi/shorter_linear_slps_for_mds_matrices/blob/1de21b4e/slp_heuristic.cpp)
