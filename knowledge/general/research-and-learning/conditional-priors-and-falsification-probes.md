<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Treat External Papers, Code Comments, and Knowledge Cards as Conditional Priors Tested by Seconds-Scale Falsification Probes

Treating published papers, repository comments, and internal knowledge cards as conditional priors rather than universal truths prevents wasted engineering cycles on weak-baseline illusions and reopens historical dead ends once their blocking premise changes. Deflating claimed speedups against the local frontier baseline and running a sub-15-second discriminative probe filters out unapplicable mechanisms before full implementation begins.

## Background and Motivation

Engineers and autonomous research agents draw hypotheses every day from peer-reviewed papers, upstream pull requests, profiler comments, and curated knowledge packages. Consuming those sources uncritically creates two opposite failure modes.

First, teams adopt conditional claims as universal laws. A paper reports a 45% operator speedup, so an engineer spends hours integrating the method only to measure a 1% net regression. Armstrong et al. [3] examined a decade of published ad-hoc retrieval papers and found that most statistically significant gains were measured against weak baselines lagging historical TREC frontiers. Even when an upstream benchmark is well tuned, its speedup rests on specific premises such as uncached execution, a dominant bottleneck share, or single-kernel cache residency that disappears inside a full pipeline.

Second, teams treat historical dead-end notes as permanent taboos. An old commit comment or troubleshooting note warns that a route crashes or regresses, deterring future attempts indefinitely. In reality, most past failures hinged on one concrete physical constraint, such as a fixed 32-row IPC registration table or small-batch launch overhead. Once a new hardware target, software release, or workload removes that blocker, the discarded route can become the highest-yield move available.

John R. Platt [1] showed in Strong Inference that fast-moving fields advance by pairing explicit rival hypotheses with a discriminative falsification experiment that excludes false branches upfront. Applying Strong Inference to software and algorithm engineering turns every external claim and every past dead end into a falsifiable mathematical inequality tested by a seconds-scale probe on the live target system.

## Applicability

Use this falsification workflow before implementing any algorithm, kernel optimization, hyperparameter rule, or architectural pattern drawn from an external paper, repository, skill guide, or knowledge card. Apply the same check when reviewing recorded dead ends during direction selection.

This workflow pays off whenever full end-to-end builds, training runs, or serving benchmarks take minutes to hours while an isolated bottleneck probe finishes in under 15 seconds. Skip separate proxy probing only when exact end-to-end verification itself finishes in under 5 seconds or enforces a binary physical specification such as memory-safety locking, cryptographic authentication, or wire-protocol parsing.

## Principles and Analysis

Before writing integration code, pass every external claim through a three-stage filter that connects upstream numbers to local physical reality:

```text
Upstream claim (s_paper, B_paper) --> deflate by local frontier gap g_base & sink share f_sink
                                  --> run <15s paired probe on target + counterexample shapes
                                  --> adopt if CI_low > noise_floor, else log conditional blocker
```

### Baseline Deflation and Amdahl Breakeven Inequality

Suppose an external source reports a local speedup factor $s_{\text{paper}} > 1$ on a target sub-component relative to the source's baseline $B_{\text{paper}}$. Let $B_{\text{frontier}}$ denote the strongest active baseline already running in your workspace. Let $T_{\text{sub}}(B_{\text{paper}})$ and $T_{\text{sub}}(B_{\text{frontier}})$ denote the wall-clock execution times of that sub-component under $B_{\text{paper}}$ and $B_{\text{frontier}}$. Define the baseline gap ratio $g_{\text{base}} > 0$ on that sub-component as:

$$
g_{\text{base}} = \frac{T_{\text{sub}}(B_{\text{paper}})}{T_{\text{sub}}(B_{\text{frontier}})}
$$

When $B_{\text{frontier}}$ already includes partial fusion, vectorized loads, or compiler flags absent from $B_{\text{paper}}$, we have $g_{\text{base}} > 1$ and the remaining transferable local speedup shrinks to $s_{\text{eff}} = s_{\text{paper}} / g_{\text{base}}$. Let $f_{\text{sink}} \in [0, 1]$ denote the measured fraction of end-to-end execution cost spent inside that sub-component on $B_{\text{frontier}}$. Let $c_{\text{tax}} \ge 0$ denote the relative end-to-end integration tax added by the mechanism through off-chip data movement, layout conversion, or host dispatch. By Amdahl's law, the expected net relative gain $\Delta G_{\text{net}}$ over $B_{\text{frontier}}$ is:

$$
\Delta G_{\text{net}} = \frac{1}{(1 - f_{\text{sink}}) + f_{\text{sink}} \cdot \frac{g_{\text{base}}}{s_{\text{paper}}}} - 1 - c_{\text{tax}}
$$

Let $\epsilon_{\text{noise}} \ge 0$ denote the paired measurement noise floor on the target machine. The candidate can advance the frontier only if $\Delta G_{\text{net}} > \epsilon_{\text{noise}}$. Setting $\Delta G_{\text{net}} > 0$ yields the minimum bottleneck share and minimum effective speedup required to break even:

$$
f_{\text{sink}} > \frac{c_{\text{tax}}}{1 + c_{\text{tax}}}, \qquad \frac{s_{\text{paper}}}{g_{\text{base}}} > \frac{f_{\text{sink}}}{f_{\text{sink}} - \frac{c_{\text{tax}}}{1 + c_{\text{tax}}}}
$$

Whenever $f_{\text{sink}} \le c_{\text{tax}} / (1 + c_{\text{tax}})$, even an infinite local speedup produces a net end-to-end loss.

### Posterior Credibility Under Selection Bias

Following Ioannidis [2], let $R = P(H_1) / P(H_0)$ be the pre-probe odds that an external mechanism genuinely helps in your regime, $\alpha$ be the upstream Type-I false-positive rate, and $1 - \beta$ be the upstream statistical power. Let $u \in [0, 1]$ be the selection-bias probability, defined as the chance that negative or null upstream trials were turned into positive reports through dataset, sequence-length, or baseline-flag selection. Across $R$ units of true effects and $1$ unit of null effects, true positives occur with weight $(1 - \beta) R + u \beta R$ and false positives occur with weight $\alpha + u (1 - \alpha)$. The Positive Predictive Value ($\mathrm{PPV}$), giving the posterior probability $P(H_1 \mid \text{Positive Report})$, is:

$$
\mathrm{PPV} = \frac{(1 - \beta) R + u \beta R}{(1 - \beta) R + u \beta R + \alpha + u (1 - \alpha)}
$$

At modest pre-probe odds $R = 0.25$ against a strong frontier and moderate selection flexibility $u = 0.30$ with $\alpha = 0.05$ and $1 - \beta = 0.80$, $\mathrm{PPV}$ is only $0.391$. More than three out of five such literature claims fail to transfer. Running an unbiased paired probe locally drives $u_{\text{probe}} = 0$ and $\alpha_{\text{probe}} \le 0.01$ on your actual shapes before you invest in full integration.

### Conditional Dead-End Representation, Clean-Slate Rewrites, and Salvage Passes

Never record a negative experiment as an unconditional ban, and never log unverified pre-commit no-code thoughts as settled dead ends. Store every verified negative finding as a scope-tagged conditional record $(M, P_{\text{block}}, \text{scope}, \Delta G_{\text{obs}})$ pairing mechanism $M$, active blocker $P_{\text{block}}$, and observed delta $\Delta G_{\text{obs}}$ with an explicit scope tag distinguishing two fundamentally different boundaries:

1. Environment or verifier invariant: a hard hardware, dataset, protocol, or grading constraint that holds across every valid implementation.
2. Architecture or shell-scoped failure boundary: a regression or coupling limit tied to a specific tested shell (such as `#0`'s legacy codebase or wrapper) that does not apply to orthogonal architectures or clean-slate redesigns.

This boundary separation governs two high-yield recovery moves during iterative search. First, on tasks anchored to a heavy legacy `#0` codebase whose accumulated coupling inflates $c_{\text{tax}}$ or blocks structural changes, opening a clean-slate rewrite track (`parent=[]`) drops `#0`'s shell-scoped blockers while respecting every verified environment and verifier invariant. Second, when a promising high-ceiling branch fails evaluation because of a localized, fixable implementation defect (a wiring bug, shape guard, or edge case rather than physical disproof of $M$), run a single focused `revise` salvage round before retiring the branch; retire strictly when $M$'s core premise is physically disproved or the salvage round still misses the target boundary. When a later hardware generation, library upgrade, or clean-slate redesign removes $P_{\text{block}}$ and raises $\Delta G_{\text{net}}$ above $\epsilon_{\text{noise}}$, re-open $M$ immediately with a fresh 15-second probe.

## Method and Implementation

### Four-Step Pre-Integration Falsification Protocol

First, measure $f_{\text{sink}}$ and $\epsilon_{\text{noise}}$ on the live frontier baseline. If the target sub-component accounts for less time than the integration tax $c_{\text{tax}} / (1 + c_{\text{tax}})$, stop immediately with zero edits.

Second, inspect the upstream paper, commit diff, or knowledge card's Section 5 (`Experimental Setup`) and three-tier Section 2/6 scope to separate its universal invariant from host-specific parameters and estimate $g_{\text{base}}$. Do not skip a card merely because Section 5 was measured on a different GPU vendor or dataset when its Tier-1 invariant applies to your bottleneck; instead, plug your local hardware parameters (such as warp or wavefront width, SRAM capacity, or Roofline ridge point) into its parameterized model and check whether the author's baseline omitted optimizations already active in your workspace.

Third, run a sub-15-second paired probe covering both your target input distribution and a boundary counterexample where the mechanism's premise fails. Use paired bootstrap resampling across matched inputs so host jitter cannot masquerade as an algorithmic improvement.

Fourth, log explicit crossover thresholds whether the probe wins or loses. Name the exact batch size, sink share, or buffer limit where $\Delta G_{\text{net}}$ flips sign.

### Reference Prior-Audit Skeleton and Companion Probe

The companion directory bundles the complete validated prior-audit library in [prior_audit.py](./conditional-priors-and-falsification-probes/prior_audit.py) alongside its standalone sub-second falsification probe in [verify_probe.py](./conditional-priors-and-falsification-probes/verify_probe.py). The core public contract enforces boundary invariants at `PriorClaim` construction and evaluates baseline-deflated Amdahl net gain alongside conditional dead-end reopening:

```python
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class PriorClaim:
    """Validated quantitative parameters describing an external paper or knowledge-card claim."""

    name: str
    reported_speedup: float
    baseline_gap_ratio: float
    target_sink_share: float
    fixed_tax_fraction: float
    prior_odds: float
    alpha: float = 0.05
    power: float = 0.80
    selection_bias: float = 0.0


def compute_expected_net_gain(claim: PriorClaim) -> float:
    """Compute baseline-deflated Amdahl net relative gain over the active local frontier."""
    effective_local_speedup = claim.reported_speedup / claim.baseline_gap_ratio
    amdahl_denominator = (1.0 - claim.target_sink_share) + (
        claim.target_sink_share / effective_local_speedup
    )
    return (1.0 / amdahl_denominator - 1.0) - claim.fixed_tax_fraction


def compute_breakeven_sink_share(claim: PriorClaim) -> float:
    """Compute the minimum bottleneck share `f_sink` needed for `Delta G_net > 0`."""
    effective_local_speedup = claim.reported_speedup / claim.baseline_gap_ratio
    if effective_local_speedup <= 1.0:
        return math.inf
    tax_term = claim.fixed_tax_fraction / (1.0 + claim.fixed_tax_fraction)
    return tax_term / (1.0 - (1.0 / effective_local_speedup))


def should_reopen_dead_end(
    *,
    blocking_premise_active: bool,
    updated_claim: PriorClaim,
    noise_floor: float = 0.015,
) -> bool:
    """Return `True` once a historical blocker vanishes and expected gain clears `noise_floor`."""
    if blocking_premise_active:
        return False
    return compute_expected_net_gain(updated_claim) > noise_floor
```

Run the standalone falsification probe to verify weak-baseline deflation [3], Ioannidis Table 2 posterior $\mathrm{PPV} = 0.3909$ [2], paired bootstrap noise-band rejection, and conditional dead-end reopening in under 50 milliseconds:

```bash
python3 knowledge/general/research-and-learning/conditional-priors-and-falsification-probes/verify_probe.py
```

## Experimental Setup

Evidence for conditional-prior falsification spans three cross-domain primary benchmarks audited directly from full papers and upstream source repositories.

In information retrieval, Armstrong et al. [3] examined over 100 ad-hoc retrieval papers published at SIGIR between 1998 and 2008 and at CIKM between 2004 and 2008 across TREC Ad-Hoc, Web, Robust, and Terabyte test collections. In GPU serving systems, the RSInfer evaluation [5] tested offline-autotuned MXFP4 MoE kernels on 1.0T MiMo2.6 across four SM103 GPUs under TP4+EP4 and verified 12 warp-specialized kernels on 27B Qwen3.8 on one SM100 GPU. In quantum compilation, Kissinger and van de Wetering [4] checked prior published ancilla-free T-count records across 36 reversible arithmetic circuits using ZX adjoint reduction and Matthew Amy's Feynman verifier.

### Baseline Credibility and Conditional Premises

Even meta-analytic models carry domain boundaries. Ioannidis's $\mathrm{PPV}$ derivation [2] models noisy statistical hypothesis testing without exact algebraic invariants. In deterministic compilation or theorem proving where an equivalence check drives correctness false positives $\alpha \to 0$, credibility risk shifts from statistical noise to metric omission, such as cutting non-Clifford T-count while silently multiplying two-qubit CNOT depth or breaking physical qubit connectivity. Always check both baseline competitiveness and metric completeness before trusting a headline number.

## Results and Boundaries

Across all three audited domains, quick falsification probes caught either weak-baseline illusions, microbenchmark-to-system inversions, or invalid published records before downstream work was corrupted:

| Domain and Source | Unchecked Prior Claim | Probe Outcome | Physical Cause |
| --- | --- | --- | --- |
| TREC Ad-Hoc IR [3] | Dozens of papers reporting $p < 0.05$ MAP gains | Scored below original TREC median runs | Authors compared against untuned BM25 baselines ($g_{\text{base}} > s_{\text{paper}}$) |
| 4xSM103 MiMo2.6 MoE [5] | Offline-tuned MoE tactic wins isolated benchmark | Regressed live serving by +5.1 ms/step in CUDA Graphs | L2 cache eviction and register pressure under concurrent full-layer replay |
| 1xSM100 Qwen3.8 kernels [5] | 12 warp-specialized kernels pass single-prompt check | Blocked at startup with roughly 1% logit drift | Shared-memory race exposed only across captured graph batch buckets |
| Quantum `qcla-mod_7` [4] | Published record of 235 T-gates (Nam et al. 2018) | Falsified as non-equivalent to input circuit | Algebraic bug caught by ZX adjoint check; verified PyZX count is 237 |

### Crossover Where Separate Probing Costs More Than Direct Testing

Building a standalone proxy script stops paying off when the exact end-to-end deterministic check itself runs in under 5 seconds, such as compiling a 30-gate quantum circuit in memory. In that fast regime, run the true end-to-end verifier directly as your probe. Separate discriminative probes become high leverage whenever full evaluation exceeds 60 seconds or mutates shared cluster state.

## Pitfalls and Troubleshooting

### Probing Syntax Instead of Mechanism Capacity

A smoke test that only runs `import package` or passes a two-element toy array verifies syntax without testing whether the mechanism clears $g_{\text{base}}$. Drive probes with real captured tensor shapes, real benchmark circuits, or production data distributions so capacity limits surface immediately.

### Measuring Cumulative Gain Over Initial Baseline Zero Instead of the Active Frontier

Reporting that a candidate sits 32.0% above initial baseline node 0 when the active frontier parent already sits at 31.8% disguises a 0.2% noise-band stall as a win. Always compute $g_{\text{base}}$ and paired bootstrap intervals directly against the strongest compatible parent node.

### Omitting Integration Tax From Microbenchmarks

Optimizing an isolated kernel probe while ignoring layout transposition or shared-cache contention produces local speedups that invert inside the full system, as seen in the +5.1 ms/step MoE graph regression on MiMo2.6 [5]. Include boundary strides, workspace limits, and fixed tax $c_{\text{tax}}$ inside the probe's cost formula.

### Turning Shell-Scoped Failures Into Permanent Bans or Skipping One-Round Salvage

Logging that persistent GEMM tiles regressed without recording that the trial ran at batch size 2 on a 40-SM GPU, or treating a coupling failure inside `#0`'s legacy shell as a universal environment invariant, blinds future iterations when traffic shifts or a clean-slate rewrite (`parent=[]`) removes `#0`'s shell constraints. Attach both the exact blocking premise $P_{\text{block}}$ and its scope (environment/verifier invariant versus tested architecture/shell) to every verified negative finding. Equally, do not immediately retire a promising high-ceiling branch that failed only from a localized fixable bug: give it one targeted `revise` salvage pass before retiring, and keep unverified pre-commit no-code speculations out of shared knowledge cards.

## Related Work

Karl Popper's falsification criterion and John R. Platt's Strong Inference [1] establish why deductive exclusion of rival hypotheses progresses faster than accumulating confirmatory runs. George E. P. Box's iterative criticism loop [6] further separates core mathematical laws from auxiliary implementation choices so engineers repair fixable bottlenecks without discarding valid physical bounds.

Within the general knowledge package, connect this workflow to five companion cards:

- Forage unfamiliar domains and enforce Mayo probe severity upstream with [epistemic-foraging-and-cross-disciplinary-domain-mastery](../research-and-learning/epistemic-foraging-and-cross-disciplinary-domain-mastery.md).
- Factor atomic cards and execute write-time Type-I/Type-II belief revision with [atomic-knowledge-synthesis-and-dependency-aware-belief-revision](../research-and-learning/atomic-knowledge-synthesis-and-dependency-aware-belief-revision.md).
- Reconcile conflicting papers and repository history upstream with [primary-source-triangulation-and-git-archaeology](../research-and-learning/primary-source-triangulation-and-git-archaeology.md).
- Bound hardware and DAG critical-path headroom upfront with [roofline-and-amdahl-bottleneck-decomposition](../research-and-learning/roofline-and-amdahl-bottleneck-decomposition.md).
- Prevent preprocessing and temporal split leakage with [leakage-free-split-first-validation-pipelines](../validation-and-modeling/leakage-free-split-first-validation-pipelines.md).

## References

- [1] John R. Platt, "Strong Inference," Science, Vol. 146, No. 3642, pp. 347-353 (1964), Steps 1-4 on alternative hypothesis exclusion. [DOI: 10.1126/science.146.3642.347](https://doi.org/10.1126/science.146.3642.347)
- [2] John P. A. Ioannidis, "Why Most Published Research Findings Are False," PLoS Medicine, Vol. 2, No. 8, e124 (2005), Tables 1-2 deriving positive predictive value under pre-study odds $R$ and selection bias $u$. [DOI: 10.1371/journal.pmed.0020124](https://doi.org/10.1371/journal.pmed.0020124)
- [3] Timothy G. Armstrong, Alistair Moffat, William Webber, and Justin Zobel, "Improvements That Don't Add Up: Ad-Hoc Retrieval Results Since 1998," Proceedings of ACM CIKM, pp. 601-610 (2009), Figures 1-4 longitudinal baseline study. [DOI: 10.1145/1645953.1646031](https://doi.org/10.1145/1645953.1646031)
- [4] Aleks Kissinger and John van de Wetering, "Reducing the number of non-Clifford gates in quantum circuits," Physical Review A 102, 022406 (2020), Table 1 footnote falsifying the 235 T-count claim on the 26-qubit modular adder. [arXiv:1903.10477](https://arxiv.org/abs/1903.10477); [Quantomatic/pyzx@ded8379b (pyzx/simplify.py)](https://github.com/Quantomatic/pyzx/blob/ded8379b/pyzx/simplify.py)
- [5] RSInfer: Rethinking Inference Infrastructure When AI Agents Become the Systems Engineers (2026), Section 6.2 MoE graph regression and Section 6.3 startup graph checks. [arXiv:2612.05815](https://arxiv.org/abs/2612.05815); [open-agent-infra/RSInfer@502a47ae](https://github.com/open-agent-infra/RSInfer/tree/502a47ae)
- [6] George E. P. Box, "Science and Statistics," Journal of the American Statistical Association, Vol. 71, No. 356, pp. 791-799 (1976), Section 2 on iterative model criticism. [DOI: 10.1080/01621459.1976.10480949](https://doi.org/10.1080/01621459.1976.10480949)
