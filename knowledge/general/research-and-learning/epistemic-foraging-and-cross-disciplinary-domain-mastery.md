<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Conservation-Law Mental Shelves, Cross-Disciplinary Foraging, and Severe Probes Master Unfamiliar Domains

Mastering an unfamiliar engineering or scientific domain requires building conservation-law mental shelves from official specifications first, abstracting bottlenecks into cross-disciplinary mathematical isomorphisms, and testing comprehension with high-severity sub-15-second probes. Triggering non-blocking external scouting whenever a dominant bottleneck lacks primary source coverage prevents local parameter grinding while respecting compute budgets.

## Background and Motivation

Engineers and autonomous research agents frequently stall on unfamiliar domains for two opposite reasons. The first failure mode is closed-door trial and error: an execution worker reads one local diff hunk or error trace, guesses tweaks from pretraining memory, and spends ten iterations tuning peripheral constants while a 50% primary bottleneck remains untouched. Brendan Gregg [4] calls this the Streetlight Anti-Method, where investigators probe only familiar surface metrics instead of checking physical resource utilization and saturation systematically.

The second failure mode is superficial vocabulary skimming. A researcher runs two narrow keyword queries, reads three paper abstracts, and summarizes terminology into a note without reading full derivations, inspecting cloned source modules, or executing a minimal reproduction. Summarizing secondhand claims creates an illusion of mastery that collapses as soon as an unwritten sign convention, memory-traffic tax, or split-leakage edge case appears in real code.

Combining Information Foraging Theory [1, 2], cross-disciplinary structural abstraction [5, 6], proactive skill scouting [7], and Deborah Mayo's severe testing criterion [3] turns domain learning from passive reading into a falsifiable engineering loop.

## Applicability

Apply this workflow whenever entering an unfamiliar codebase or scientific domain, confronting a stalled optimization frontier, or deciding whether a background knowledge scout should forage external primary sources while frontline seats execute local implementations:

```text
Unfamiliar task or stalled sink --> [1] Conservation-law & official-tutorial shelf
                                --> [2] Structural isomorphism -> 30+ leads -> 12-20+ full sources
                                --> [3] Severe <15s probe (nontrivial forward + boundary counterexample)
```

Use proactive background scouting when an active bottleneck accounts for a major share of remaining loss or latency while local primary-source coverage in shared caches and session knowledge cards is sparse. Skip external web foraging in air-gapped offline sandboxes or on self-contained micro-fixes whose entire causal mechanism already sits verified inside a single local module.

## Principles and Analysis

### Conservation-Law Mental Shelves Before Local Code Edits

Before reading paper variations or tuning parameters, anchor the problem on primary official architecture guides and physical or mathematical conservation bounds. Every technical domain obeys hard conservation laws that partition feasible mechanisms from impossible claims:

| Domain Family | Governing Conservation Bound or Invariant | Primary First-Read Source |
| --- | --- | --- |
| Accelerator kernels and serving | Roofline throughput $\min(\pi_{\text{peak}}, \beta_{\text{mem}} \cdot W / Q)$ and Little's concurrency law $L = \lambda W$ | Vendor ISA manual, official engine runtime tutorial, saturating microbenchmark |
| Statistical ML and tabular competitions | Conditional fold independence $I(X_{\text{train}}^{\text{fit}}; Y_{\text{val}} \mid \text{split}) = 0$ and Bayes risk floor | Official estimator source, split-first pipeline spec, target-permutation null baseline |
| Compilers and quantum synthesis | Semantic equivalence $U^\dagger V \propto I$ (or congruence closure $a \equiv b \Rightarrow f(a) \equiv f(b)$ [6]) | Language/IR reference manual, verifier source code, algebraic rewrite axioms |
| Transactional Web, DB, and UI systems | Serializability / lock-free stream separation and viewport geometric non-overlap | Framework major-version tutorial, SQLite WAL transaction spec, live 1440px/375px render |

Building these shelves first prevents an investigator from chasing impossible speedups or mistaking validation leakage for generalization.

### Cross-Disciplinary Isomorphism and Marginal-Value Scouting Triggers

Literal domain keywords lock search inside a narrow echo chamber. Abstracting a concrete bottleneck into its underlying mathematical structure (for example, mapping quantum gate cancellation or tensor-graph fusion onto equality saturation e-graphs [6], or mapping long-context memory eviction onto paged virtual memory and cache replacement) opens three to five mature sister disciplines where exact algorithms and battle-tested open-source libraries already exist.

To decide when a non-blocking knowledge scout should forage external primary sources rather than staying dormant, adapt Pirolli and Card's Information Foraging Theory [1] and Charnov's Marginal Value Theorem [2]. Let $f_{b} \in [0, 1]$ denote the measured bottleneck share of sub-problem $b$ in the target profile, $c_{b} \in [0, 1]$ denote the current primary-source coverage ratio for $b$ across verified session cards and unpacked primary sources, and $R_{\text{local}} \ge 0$ denote the recent per-attempt frontier gain rate of local code edits. Let $\tau_{\text{scout}} > 0$ denote the amortized cost fraction of one bounded scouting turn. Define the expected patch-enrichment priority score $V_{\text{scout}}(b)$ for bottleneck $b$ as:

$$
V_{\text{scout}}(b) = f_{b} \cdot (1 - c_{b}) - \bigl(R_{\text{local}} + \tau_{\text{scout}}\bigr)
$$

When $\max_{b} V_{\text{scout}}(b) > 0$, frontline local tweaking sits below the external patch-enrichment threshold: scouting full-text specifications, cloned reference repositories, and executable probes for the top one or two uncovered sinks ($f_{b}$ large, $c_{b}$ near zero) raises downstream exploration yield [5, 7]. Conversely, when $c_{b} \to 1$, when $f_{b} \le \tau_{\text{scout}}$, or when $R_{\text{local}}$ is already advancing rapidly, $V_{\text{scout}}(b) \le 0$ and the scout rests at zero tokens.

### Severe Testing Criterion for Genuine Domain Comprehension

Reading full texts and cloned repositories still requires an objective test of whether the learner actually grasped the mechanism. Following Deborah Mayo's error-statistical severity principle [3], a test procedure $T$ with outcome $y_{\text{pass}}$ provides severe warrant for mechanism hypothesis $H$ if and only if two conditions hold simultaneously:

$$
\mathbb{P}(T \text{ passes} \mid H) \ge 1 - \alpha_{\text{probe}}, \qquad \mathrm{Sev}(T, H) = \mathbb{P}(T \text{ fails} \mid \neg H) = 1 - \beta_{\text{probe}} \ge 1 - \beta_{\max}
$$

Here $\alpha_{\text{probe}}$ denotes the false-rejection rate on a valid implementation of $H$, and $\beta_{\text{probe}}$ denotes the false-pass rate when $H$ is violated by a concrete flaw $\neg H$ (such as an inverted sign convention, off-by-one stride, future-target leakage, or unamortized small-batch dispatch tax). A syntax smoke check (`import module` or evaluating a symmetric identity matrix $A = I$) has $\beta_{\text{probe}} \approx 1.0$, yielding severity $\mathrm{Sev}(T, H) \approx 0$. A genuine sub-15-second comprehension probe drives $\mathrm{Sev}(T, H) \ge 0.95$ by pairing an asymmetric nontrivial forward input against an explicit boundary counterexample where $H$'s precondition breaks [7, 8].

## Method and Implementation

### Four-Step Deep Domain Learning and Proactive Scouting Loop

First, read the target stack's official architecture tutorial and conservation bounds before skimming papers, mapping each measured cost or loss sink $f_b$ in the target profile.

Second, rank uncovered sinks by $V_{\text{scout}}(b)$ under explicit event triggers (initial profile completion with uncovered primary bottlenecks, multi-node frontier stagnation, or an explicit oversight blind-spot request) with deterministic signature deduplication so background scouting never polls in an unbounded loop.

Third, expand terminology across 30+ official, community, and cross-disciplinary leads, then pull 12 to 20+ full-text papers and shallow-cloned reference repositories to inspect complete modules, ablation tables, and failure-boundary Issues [5, 7].

Fourth, write and execute a sub-15-second local probe (`PYTHONDONTWRITEBYTECODE=1`) verifying both forward capacity and boundary breakdown cliffs with exit code 0 before recording any card. When scouting ahead of full benchmark evaluation, disclose explicitly in Sections 5 and 6 that the card is mechanistically verified via primary code and a sub-15-second probe and awaits full-benchmark validation on the active parent.

### Reference Foraging-Priority and Probe-Severity Library

The companion directory provides the complete patch-enrichment scorer, cross-disciplinary snowball coverage estimator, and Mayo probe-severity auditor in [epistemic_foraging.py](./epistemic-foraging-and-cross-disciplinary-domain-mastery/epistemic_foraging.py) alongside its sub-second cross-domain falsification probe in [verify_probe.py](./epistemic-foraging-and-cross-disciplinary-domain-mastery/verify_probe.py):

```python
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class BottleneckPatch:
    """Measured sink share and current primary-source coverage for one technical sub-problem."""

    name: str
    sink_share: float
    primary_coverage: float


def score_scouting_priority(
    patch: BottleneckPatch,
    *,
    recent_local_gain_rate: float,
    scout_cost_threshold: float = 0.05,
) -> float:
    """Compute Pirolli-Charnov net patch-enrichment value `f_b * (1 - c_b) - (R_local + tau)`."""
    uncovered_headroom = patch.sink_share * (1.0 - patch.primary_coverage)
    return uncovered_headroom - (recent_local_gain_rate + scout_cost_threshold)


def evaluate_probe_severity[CandidateT](
    probe_passes_fn: Callable[[CandidateT], bool],
    *,
    valid_candidates: Sequence[CandidateT],
    flawed_mutants: Sequence[CandidateT],
) -> tuple[float, float]:
    """Return `(valid_pass_rate, mayo_severity)` where `mayo_severity = P(fail | flawed)`."""
    if not valid_candidates or not flawed_mutants:
        raise ValueError("Provide non-empty valid_candidates and flawed_mutants.")
    valid_pass_rate = sum(1 for c in valid_candidates if probe_passes_fn(c)) / len(valid_candidates)
    rejected_mutants = sum(1 for m in flawed_mutants if not probe_passes_fn(m))
    return valid_pass_rate, rejected_mutants / len(flawed_mutants)
```

Execute the standalone probe to verify marginal-value scouting selection, cooldown deduplication, cross-disciplinary recall gain, and Mayo severity rejection of smoke stubs across ML leakage, matrix algebra, and systems bottlenecks in under 50 milliseconds:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 knowledge/general/research-and-learning/epistemic-foraging-and-cross-disciplinary-domain-mastery/verify_probe.py
```

## Experimental Setup

Primary empirical anchors span evolutionary coding agents, proactive web/embodied skill discovery, and cross-disciplinary compiler synthesis. Novikov et al. [5] ablated explicit domain context and evolutionary archiving in AlphaEvolve across tensor matrix-multiplication decompositions and kissing-number sphere packings (Figure 5). Zheng et al. [7] evaluated proactive three-stage skill proposal, practice, and unit-test honing in SkillWeaver across WebArena and real-world websites, while Wang et al. [8] ablated executable environment verification in Voyager's MineDojo skill library. Willsey et al. [6] measured cross-disciplinary e-graph amortized rebuilding (`egg`) against conventional theorem-prover congruence maintenance across floating-point synthesis in Herbie and linear-algebra optimization in SPORES.

## Results and Boundaries

Across audited primary systems, combining proactive primary-source grounding with executable verification consistently outperformed both ungrounded local mutation and unverified note collection:

| System and Benchmark | Ungrounded or Unverified Baseline | Grounded + Executably Probed Result | Governing Mechanism |
| --- | --- | --- | --- |
| AlphaEvolve MatMul & Kissing [5] | Prompting without domain context or evolutionary archive plateaus early | Full context + evolutionary archive discovers new algebraic records | Primary equations + diverse archive prevent local-optimum trap |
| SkillWeaver WebArena [7] | Reactive task execution without proactive skill practice | +31.8% to +39.8% relative success lift via practiced, sanity-checked APIs | Proactive scouting + AST/type/execution honing before deployment |
| Voyager MineDojo [8] | Skill library without critic verification or executable code | 3.3x more unique items and 15.3x faster tech-tree unlocks | Only runtime-verified executable programs enter the library |
| Companion Mayo Severity Probe | Symmetric / smoke probe passes 100% of broken sign & leakage mutants ($\mathrm{Sev}=0.0$) | Asymmetric + boundary counterexample probe catches 100% ($\mathrm{Sev}=1.0$) | High-power mutant falsification separates mastery from mimicry |

### Crossover Where External Foraging Yields Negative Net Return

Proactive external scouting loses net value ($V_{\text{scout}}(b) \le 0$) in three regimes: when the target sub-problem occupies less than the scouting overhead floor ($f_b \le 0.05$), when `SharedCache` and mounted cards already cover the primary specifications and reference kernels ($c_b \ge 0.85$), or when network access is restricted (`offline`), where repeated web requests burn latency with zero new bytes. Cap each scouting wake to at most one or two highest-$V_{\text{scout}}$ sinks and latch its trigger signature immediately.

## Pitfalls and Troubleshooting

### Mistaking Smoke Execution for Severe Mechanistic Verification

Running `python3 -c "import module"` or testing an operator on symmetric all-ones tensors passes even when causal masking, transpose strides, or fold boundaries are broken ($\mathrm{Sev} \approx 0$) [3]. Always construct flawed mental mutants (sign flip, future-row leakage, small-batch tax) and confirm your sub-15-second probe fails on every mutant.

### Searching Only Within the Problem's Surface Domain Noun

Querying only "quantum T-gate RL" misses decades of Boolean logic synthesis in ABC and Mockturtle as well as equality-saturation e-graph rewriting in `egg` [6]. Always write down a two-line mathematical input/output signature first and search three sister disciplines solving the same signature.

### Polling Background Scouts Without Event Signatures

Running an unbounded background research loop re-queries the same topic and floods `<session>/knowledge/` with speculative clutter. Gate scouting strictly on discrete state transitions (`target_profile.md` completion with uncovered sinks, frontier stagnation buckets, or explicit supervisor focus) backed by persisted trigger signatures.

### Presenting Scouted Priors as Measured Session Benchmark Wins

A mechanism verified in upstream C++ source and a 2-second CPU probe can still regress on the session's target multi-GPU cluster due to interconnect contention. Label scouted cards explicitly in Sections 5 and 6 as primary-source and sub-15-second-probe verified priors awaiting full-benchmark confirmation.

## Related Work

Pirolli and Card's Information Foraging Theory [1] and Charnov's Marginal Value Theorem [2] formalize optimal switching and patch enrichment, while Deborah Mayo's severe testing framework [3] grounds experimental warrant in error probabilities. Voyager [8], SkillWeaver [7], and AlphaEvolve/OpenEvolve [5] demonstrate executable skill synthesis and diversity-preserving archives in autonomous agents.

Within `knowledge/general/`, this card forms Pillar 1 of the three-pillar meta-knowledge loop:

- Triangulate discrepancies across equations, upstream source, and commit history with [primary-source-triangulation-and-git-archaeology](../research-and-learning/primary-source-triangulation-and-git-archaeology.md).
- Decompose hardware Roofline ceilings and DAG critical-path shares upfront with [roofline-and-amdahl-bottleneck-decomposition](../research-and-learning/roofline-and-amdahl-bottleneck-decomposition.md).
- Synthesize atomic cards and execute write-time belief revision (Pillar 2) with [atomic-knowledge-synthesis-and-dependency-aware-belief-revision](../research-and-learning/atomic-knowledge-synthesis-and-dependency-aware-belief-revision.md).
- Deflate weak-baseline claims and reopen unblocked dead ends (Pillar 3) with [conditional-priors-and-falsification-probes](../research-and-learning/conditional-priors-and-falsification-probes.md).

## References

- [1] Peter Pirolli and Stuart Card, "Information Foraging," Psychological Review, Vol. 106, No. 4, pp. 643-675 (1999), patch-enrichment versus within-patch exploitation trade-offs. [DOI: 10.1037/0033-295X.106.4.643](https://doi.org/10.1037/0033-295X.106.4.643)
- [2] Eric L. Charnov, "Optimal foraging, the marginal value theorem," Theoretical Population Biology, Vol. 9, No. 2, pp. 129-136 (1976). [DOI: 10.1016/0040-5809(76)90040-X](https://doi.org/10.1016/0040-5809(76)90040-X)
- [3] Deborah G. Mayo, "Statistical Inference as Severe Testing: How to Get Beyond the Statistics Wars," Cambridge University Press (2018), Excursion 1 severity criterion. [DOI: 10.1017/9781107286184](https://doi.org/10.1017/9781107286184)
- [4] Brendan Gregg, "The USE Method" (Utilization, Saturation, and Errors), systems bottleneck checklist versus Streetlight Anti-Method. [brendangregg.com/usemethod.html](https://www.brendangregg.com/usemethod.html)
- [5] Alexander Novikov et al., "AlphaEvolve: A coding agent for scientific and algorithmic discovery" (2025), Section 2 and Figure 5 context/evolution ablations [arXiv:2506.13131](https://arxiv.org/abs/2506.13131); [algorithmicsuperintelligence/openevolve@0bc65fd (openevolve/database.py)](https://github.com/algorithmicsuperintelligence/openevolve/blob/0bc65fd/openevolve/database.py)
- [6] Max Willsey, Chandrakana Nandi, Yisu Remy Wang, Oliver Flatt, Zachary Tatlock, and Pavel Panchekha, "egg: Fast and Extensible Equality Saturation," Proceedings of ACM POPL (2021), amortized rebuilding and semilattice e-class analyses. [arXiv:2004.03082](https://arxiv.org/abs/2004.03082); [egraphs-good/egg@73975c9 (src/egraph.rs)](https://github.com/egraphs-good/egg/blob/73975c9/src/egraph.rs)
- [7] Boyuan Zheng et al., "SkillWeaver: Web Agents can Self-Improve by Discovering and Honing Skills" (2025), Section 3 proactive skill proposal, practice, and honing. [arXiv:2504.07079](https://arxiv.org/abs/2504.07079); [OSU-NLP-Group/SkillWeaver@f2a63d6 (skillweaver/sanity_check_code.py)](https://github.com/OSU-NLP-Group/SkillWeaver/blob/f2a63d6/skillweaver/sanity_check_code.py)
- [8] Guanzhi Wang et al., "Voyager: An Open-Ended Embodied Agent with Large Language Models" (2023), Section 2.2-2.3 executable skill verification. [arXiv:2305.16291](https://arxiv.org/abs/2305.16291); [MineDojo/Voyager@55e45a8 (voyager/agents/skill.py)](https://github.com/MineDojo/Voyager/blob/55e45a8/voyager/agents/skill.py)
