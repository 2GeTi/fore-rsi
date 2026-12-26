<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Atomic Mechanism Factorization, Cross-Platform Invariant Scoping, and Write-Time Belief Revision Prevent Knowledge Rot

Factoring empirical trajectories and external research into atomic, platform-parameterized mechanism cards prevents both chronological diary clutter and single-hardware over-narrowing. Adjudicating implicit and dependency-propagated contradictions in place at write time eliminates stale-memory coexistence without causing collateral deletion of compatible sibling cards.

## Motivation

Long-running engineering campaigns and autonomous agent teams suffer from three structural knowledge-base failures when curating discoveries across dozens of experiments.

The first failure is the Collector's Fallacy and source-bound diary sprawl. As Andy Matuschak [1] documents, organizing notes by source paper or chronological run numbers feels productive during ingestion yet fails during future problem solving. Downstream researchers search by active bottleneck and physical invariant rather than historical run IDs. Wang et al. [2] confirmed in Agent Workflow Memory (`AWM`) that storing raw instance-bound trajectories achieves less than half the cross-task transfer rate of de-contextualized sub-routine abstractions, dropping from 4.8% to 2.0% on Mind2Web, while mixing verbose raw dumps alongside text actively degrades accuracy.

The second failure is the current-state adjudication gap under evolving evidence. Evaluating frontier LLMs and external memory frameworks such as LightMem, Zep, Mem0, and A-mem on the 2026 `STALE` benchmark [4] revealed that when new empirical observations implicitly invalidate an older belief, append-oriented memory stores retrieve the new evidence in top-20 results 77.5% of the time yet update only 3.3% of invalidated old entries at write time. Because stale and updated claims coexist without write-time adjudication, downstream agents fail 99.0% of adversarial premise-resistance checks and 78.6% of implicit policy-adaptation tasks [4, 6].

The third failure is collateral invalidation paired with single-host over-narrowing. In bi-temporal knowledge graphs such as Zep/Graphiti [5], broad semantic-similarity judges can retire valid orthogonal facts that merely share an entity with an updated fact. Conversely, when curating empirical breakthroughs from one hardware cluster, opportunistic summarizers often paste the single session's machine SKU straight into the card's applicability scope, hiding universal algebraic or systems invariants from future sessions running on different accelerators or sibling frameworks. High-signal knowledge engineering requires exact criteria governing card granularity, three-tier cross-platform applicability scoping, and premise-scoped write-time belief revision.

## Applicability

Use this synthesis, three-tier abstraction, and belief-revision protocol whenever authoring, merging, splitting, or pruning cards in `<session>/knowledge/` or persistent domain packages across live batch curation, post-session distillation, and multi-source external surveys:

```text
Verified finding --> Invariant-coupling modularity check (Merge vs Split vs Skip)
                 --> Separate Section-5 provenance from parameterized C_k(theta) & 3-tier scope
                 --> Write-time conflict scan (Type-I direct + Type-II dependency edges)
```

Apply this discipline across machine learning pipelines, GPU and distributed serving kernels, compiler or quantum rewrites, and Web or database architectures:
- Tier 1 universal core: invariant-coupling modularity, separation of empirical provenance from parameterized invariants, and dependency-propagated belief revision hold across every domain and storage layout.
- Tier 2 recalibrated parameters: tune state-coupling merge thresholds $\kappa_{\text{merge}}$ and domain-specific probe tolerances to your package's module granularity.
- Tier 3 target-specific constraints: Markdown section headings and relative-link syntax follow ForeRSI's nine-section `validate_knowledge_tree` validator. When a batch of failed trials contains only unmotivated hyperparameter jitter with zero generalizable mechanism and zero counter-evidence against existing cards, execute a clean no-op rather than forcing low-signal entries into the index.

## Principles and Analysis

To keep a knowledge tree compact, composable, and contradiction-free as hundreds of experiments accumulate, separate invariant-based card factorization from premise-scoped belief revision.

### Invariant-Coupling Granularity: When to Merge and When to Split

Matuschak [1] compares atomic note titles to software engineering APIs, while Michael Nygard's Architecture Decision Records and MADR [8] bind each record to one architectural force, explicit positive and negative consequences, and an executable confirmation check. Formalize card granularity through invariant coupling and compositional independence.

Let two verified technical observations $o_1$ and $o_2$ modify state variables $S(o_1)$ and $S(o_2)$ under governing physical invariants $I(o_1)$ and $I(o_2)$. Define the state-coupling overlap $\kappa(o_1, o_2) \in [0, 1]$ and independent reuse entropy $H_{\text{comp}}(o_1, o_2) \ge 0$ across downstream pipelines:

$$
\kappa(o_1, o_2) = \frac{|S(o_1) \cap S(o_2)|}{|S(o_1) \cup S(o_2)|}
$$

Choose the structural operation deterministically from $(I, \kappa)$:

1. Merge into one card when $I(o_1) = I(o_2)$ or $\kappa(o_1, o_2) \ge \kappa_{\text{merge}}$ (for example, two batch-size regimes or a boundary cliff of the exact same tiled reduction invariant): unify both regimes inside Sections 5 and 6 of one card so readers see the full operating envelope in one place.
2. Split into orthogonal sibling cards when $I(o_1) \ne I(o_2)$ and $\kappa(o_1, o_2) < \kappa_{\text{merge}}$ (for example, entity-grouped validation splitting versus post-hoc probability temperature scaling): separate atomic cards let downstream syntheses recombine primitives independently across an illumination grid [1, 2] while linking upstream, additive, and mutually exclusive neighbors explicitly in Section 8.

### Lakatos Core-Belt Decomposition and Write-Time Belief Revision

Imre Lakatos [7] resolved the Duhem-Quine falsification ambiguity by decomposing every scientific claim into an invariant hard core $C$ paired with a protective belt of auxiliary premises $A = \{a_1, \dots, a_m\}$ (hardware architecture, tensor shape regime, software version, or bottleneck share). Represent every knowledge card $k \in \mathcal{K}$ as a structured tuple:

$$
k = \bigl(C_k,\; A_k,\; E_k,\; D_k\bigr)
$$

Here $C_k$ is the core causal mechanism and mathematical invariant in Sections 3 and 4, $A_k$ is the explicit applicability domain in Sections 2, 5, and 6, $E_k$ is the executable sub-15-second verification probe (`./<slug>/verify_probe.py`), and $D_k \subseteq \mathcal{K}$ is the set of upstream cards whose invariants $k$ presupposes in Section 8.

Following the `STALE` implicit-conflict taxonomy [4] and `ExpeL` dynamic rule maintenance [3], new primary evidence $e_{\text{new}}$ observed in regime $A_{\text{obs}}$ triggers two distinct write-time revision paths:

- Type-I Direct Revision (Core Disproof versus Auxiliary Boundary Narrowing): When $e_{\text{new}}$ contradicts card $k$'s predicted payoff on $C_k$ inside regime $A_{\text{obs}} \subseteq A_k$, test whether $C_k$ itself is algebraically or physically unsound across all regimes ($A_k \setminus A_{\text{obs}} = \emptyset$). If $C_k$ is globally false, such as an algebraic bug or data-leakage illusion, delete (`rm`) card $k$ immediately. If $C_k$ remains valid on $A_k \setminus A_{\text{obs}}$, narrow $A_k \leftarrow A_k \setminus A_{\text{obs}}$ in place inside Sections 2 and 6 while leaving orthogonal cards $k' \in \mathcal{K}$ with $C_{k'} \ne C_k$ untouched to prevent collateral invalidation [5].
- Type-II Dependency-Propagated Revision: Whenever card $u$ is deleted or narrowed to $A_u'$, traverse every dependent card $v$ carrying $u \in D_v$ through relative `../<category>/<slug>.md` links in the same turn, constraining $A_v \leftarrow A_v \cap A_u'$ or replacing broken links so zero orphan references or implicit contradictions remain on disk [4].

### Separating Bounded Section-5 Provenance From Three-Tier Applicability Scoping

Decontextualizing procedural memory doubled cross-domain transfer in `AWM` [2] precisely because instance-specific literals were replaced by parameterized invariants. To prevent both unmeasured over-claiming and single-machine under-generalization, assign empirical provenance and applicability scoping to distinct structural roles inside every card $k$:

$$
k = \bigl(C_k(\theta),\; P_{\text{meas}},\; A_k = (A_{\text{univ}}, \Theta_{\text{recal}}, A_{\text{vendor}}),\; E_k(\theta),\; D_k\bigr)
$$

Here $P_{\text{meas}}$ denotes the bounded empirical provenance recorded strictly in Section 5 (`Experimental Setup`), naming the exact hardware SKU, software versions, dataset or load profile, and baseline where the reported metrics were measured without fabricating numbers on unmeasured platforms. Meanwhile $C_k(\theta)$ and $E_k(\theta)$ in the title, Section 1, Section 3, and Section 4 (`./<slug>/` code) factor universal mathematical, algorithmic, and systems invariants away from single-session constants by exposing architecture and scale quantities $\theta$ (such as wavefront or warp width $W_{\text{lane}} \in \{32, 64\}$, compute-unit count, SRAM capacity, Roofline ridge point $I_{\text{ridge}}$, concurrency slots, or fold cardinality) as explicit symbolic variables and function arguments.

Sections 2 (`Applicability`) and 6 (`Results and Boundaries`) then stratify $A_k$ into three explicit tiers:

1. Tier 1 universal invariant domain ($A_{\text{univ}}$): state which algebraic, statistical, or systems law holds across hardware vendors (such as NVIDIA CUDA, AMD ROCm, and Muxi MACA), across serving or training frameworks (such as SGLang, vLLM, and TensorRT-LLM), or across isomorphic systems problems.
2. Tier 2 recalibrated parameter layer ($\Theta_{\text{recal}}$): list which quantitative thresholds, tile shapes, or crossover batch sizes depend on $\theta$ and must be re-calibrated via a sub-15-second local probe when migrating to new hardware or scales.
3. Tier 3 vendor, compiler, or version-specific constraints ($A_{\text{vendor}}$): isolate genuine single-vendor ISA instructions, driver allocator quirks, or framework version defects (naming a single vendor SKU in the card title and Tier-1 lead only when the entire card addresses a vendor-exclusive quirk).

## Method and Implementation

### Cross-Domain `<category>/<slug>/` Companion Code Organization

Match Section 4 and optional `<category>/<slug>/` companion files to each domain's true causal substrate rather than forcing one domain's template onto all tasks:

| Domain | Atomic Card Concept Boundary | Companion `./<slug>/` Artifacts & `< 15 s` Probe |
| --- | --- | --- |
| Tabular ML & competitions | Split-first feature transform or target-permutation null-importance filter | Reusable fold transformer + `< 15 s` synthetic leakage vs null-distribution probe |
| GPU kernels & serving | Single memory-layout, graph-bucket, or collective overlap invariant | Complete kernel/module + `< 15 s` numerical parity & byte-traffic model probe |
| Compilers & quantum | Sound rewrite rule set or e-class semilattice cost extractor | Rewrite module + `< 15 s` asymmetric equivalence ($U^\dagger V \propto I$) & depth-cliff probe |
| Web, SQLite & UI systems | Single-owner state machine or WAL short-transaction boundary | Reference store/layout module + `< 15 s` concurrent lock or geometry invariant probe |

### Reference Granularity, Three-Tier Scoping, and Belief-Revision Engine

The companion directory packages the invariant-coupling granularity classifier, three-tier cross-platform scoping auditor, and dependency-aware belief-revision engine in [knowledge_evolution.py](./atomic-knowledge-synthesis-and-dependency-aware-belief-revision/knowledge_evolution.py) alongside its `STALE` and SKU-over-narrowing falsification probe in [verify_probe.py](./atomic-knowledge-synthesis-and-dependency-aware-belief-revision/verify_probe.py):

```python
from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True, slots=True)
class KnowledgeCardRecord:
    """Structured Lakatos `(core, auxiliary_regimes, dependencies)` model of one 9-section card."""

    slug: str
    core_invariant: str
    coupled_state_vars: frozenset[str]
    valid_regimes: frozenset[str]
    depends_on: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class ThreeTierApplicabilityScope:
    """Three-tier separation between universal invariants, recalibrated parameters, and quirks."""

    universal_invariant_layer: str
    recalibrated_parameters: frozenset[str]
    vendor_specific_constraints: frozenset[str] = frozenset()
    is_purely_vendor_specific_quirk: bool = False


def audit_applicability_scoping(
    *,
    title_and_applicability_text: str,
    section5_provenance_host: str,
    scope: ThreeTierApplicabilityScope,
) -> str:
    """Reject both SKU-locked universal invariants and unparameterized universal claims."""
    if scope.is_purely_vendor_specific_quirk:
        return (
            "valid_three_tier_scope"
            if scope.vendor_specific_constraints
            else "unparameterized_universal_claim"
        )
    host_token = section5_provenance_host.strip().lower()
    if host_token and host_token in title_and_applicability_text.lower():
        return "over_narrowed_to_provenance_host"
    if not scope.universal_invariant_layer.strip() or not scope.recalibrated_parameters:
        return "unparameterized_universal_claim"
    return "valid_three_tier_scope"


def adjudicate_counterevidence_at_write_time(
    cards: dict[str, KnowledgeCardRecord],
    *,
    target_slug: str,
    falsified_regimes: frozenset[str],
    core_globally_disproved: bool = False,
) -> dict[str, KnowledgeCardRecord]:
    """Apply Type-I narrowing/deletion and Type-II dependency propagation without collateral loss."""
    updated = dict(cards)
    if target_slug not in updated:
        return updated
    target = updated[target_slug]
    remaining = (
        frozenset() if core_globally_disproved else (target.valid_regimes - falsified_regimes)
    )
    if not remaining:
        del updated[target_slug]
    else:
        updated[target_slug] = replace(target, valid_regimes=remaining)
    changed = True
    while changed:
        changed = False
        for slug, card in list(updated.items()):
            if not card.depends_on:
                continue
            if any(dep not in updated for dep in card.depends_on):
                del updated[slug]
                changed = True
                continue
            allowed = card.valid_regimes
            for dep in card.depends_on:
                allowed = allowed & updated[dep].valid_regimes
            if not allowed:
                del updated[slug]
                changed = True
            elif allowed != card.valid_regimes:
                updated[slug] = replace(card, valid_regimes=allowed)
                changed = True
    return updated
```

Run the standalone falsification probe to confirm that append-only memory suffers stale-premise dominance, careless entity-wide deletion causes collateral knowledge loss, and premise-scoped write-time revision resolves both Type-I and Type-II conflicts cleanly in under 50 milliseconds:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 knowledge/general/research-and-learning/atomic-knowledge-synthesis-and-dependency-aware-belief-revision/verify_probe.py
```

## Experimental Setup

Empirical benchmarks come from multi-turn agent memory consolidation and workflow induction evaluations. Wang et al. [2] evaluated `AWM` across Mind2Web cross-task and cross-website splits as well as WebArena live environments, ablating de-contextualized sub-routine induction against raw rule trajectories and noisy HTML state dumps in Tables 4 through 6. Zhao et al. [3] evaluated `ExpeL` dynamic insight consolidation across HotpotQA, ALFWorld, WebShop, and FEVER. The `STALE` benchmark [4] tested 400 implicit-conflict histories up to 150K tokens across Type-I co-referential and Type-II dependency-propagated updates, comparing frontier LLMs alongside LightMem, Zep [5], LiCoMemory, A-mem, and Mem0. Hu et al. [6] evaluated single-hop and multi-hop fact consolidation up to 262K tokens in `MemoryAgentBench`.

## Results and Boundaries

Structured abstraction and write-time contradiction adjudication produce decisive gains over append-only trajectory storage across every evaluated benchmark:

| Benchmark and Architecture | Append-Only or Raw Trajectory Baseline | Atomic Synthesis + Write-Time Revision | Failure Mode Eliminated |
| --- | --- | --- | --- |
| Mind2Web Cross-Task (`AWM` [2]) | 2.0% task SR with raw trajectory rules; 2.0% with NL + noisy HTML | 4.8% task SR (+140% relative) with abstract sub-routines | Overfitting to instance literals and context clutter |
| `STALE` Implicit Conflicts [4] | 96.7% of invalidated entries left un-updated; 99.0% Premise-Resistance failure | Write-time state adjudication (`CUPMem`) lifts PR from 1.0% to 76.5% avg | Stale cards coexisting with newer counter-evidence |
| Companion Graphiti/STALE Probe | Append-only returns contradicted prior; broad entity wipe deletes orthogonal card | Premise-scoped Type-I/II revision achieves 100% consistency & 0% collateral loss | Collateral deletion of compatible sibling mechanisms |

### Crossover Where Over-Splitting Fragments Cohesive Invariants

Atomicity stops helping if a single coupled state invariant is sliced across multiple micro-cards (for example, putting lock acquisition in one card and cancellation rollback of the exact same lock in another). Whenever $\kappa(o_1, o_2) \ge 0.60$ on the same mutable resource, keep the complete lifecycle invariant in one deep card and move multi-file implementation details into `./<slug>/`.

## Pitfalls and Troubleshooting

### Narrowing Universal Invariants Into Single-Host Recipes in Applicability

Recording an exact measurement cluster such as a 24-GPU Muxi C500X or 4-GPU Hopper setup in Section 5 is mandatory for empirical honesty, yet copying that single machine SKU into Section 2 (`Applicability`) hides universal invariants from sibling sessions. Laws such as interleaved context-parallel row-permutation invariance $(P X) W^\top = P (X W^\top)$, cross-stream piecewise graph-capture ordering for memory-pool reuse, late-bound rank dispatch in disaggregated serving, explicit `bfloat16` intermediate rounding in fused dynamic quantization to eliminate long-chain greedy 1-LSB divergence, low-batch memory-bandwidth amplification under redundant MoE expert replication, and recurrent state-slot caps on paged KV capacity hold across NVIDIA CUDA, AMD ROCm, and Muxi MACA as well as across SGLang, vLLM, and TensorRT-LLM. Parameterize wavefront width ($32$ versus $64$), compute-unit count, cache size, and ridge points in Sections 3 and 4, and write three-tier bounds in Sections 2 and 6 so cross-platform readers recognize transferability immediately.

### Appending New Cards Without Editing Superseded Sibling Cards

Creating `v2-fast-attention.md` while leaving `v1-fast-attention.md` claiming universal superiority in the same directory reproduces the stale-memory coexistence trap [4]: downstream seats matching the older file's phrasing adopt the disproved claim. Always edit or delete the superseded card in the exact same turn.

### Deleting an Entire Mechanism Card When Only One Regime Failed

When an optimization fails on batch size 1 due to fixed kernel launch latency, deleting the card destroys a verified 1.8x throughput win at batch size 128. Apply Lakatos core-versus-belt diagnosis [7]: delete only when $C_k$ itself is broken, and narrow Sections 2 and 6 when an auxiliary boundary $a_i \in A_k$ was crossed.

### Leaving Dangling Relative Links After Deleting a Falsified Card

Removing a disproved card without updating `../<category>/<slug>.md` references in dependent cards breaks graph navigation and fails `validate_knowledge_tree`. Scan incoming relative links with `rg` and propagate Type-II boundary updates across every dependent card before submitting.

### Dumping Multi-Hundred-Line Code Blobs Into Markdown Prose

Pasting 300 lines of raw code or unpruned logs directly into Section 4 buries causal boundaries in token noise [2]. Keep Section 4 focused on architectural boundaries and compact snippets under 60 to 80 lines, placing full runnable modules, kernels, and sub-15-second probes inside `./<slug>/`.

## Related Work

Andy Matuschak's Evergreen Notes [1] and Sönke Ahrens's Zettelkasten synthesis established atomic, concept-oriented linking for human research; Daniele Procida's Diátaxis ([diataxis-page-jobs-and-mental-models](../technical-writing/diataxis-page-jobs-and-mental-models.md)) separated conceptual explanation from operational recipes; and Nygard's ADRs and MADR [8] paired architectural context with explicit consequences and confirmation checks. In agent systems, Agent Workflow Memory [2], ExpeL [3], Zep and Graphiti [5], MemoryAgentBench [6], and `STALE` [4] formalized procedural abstraction and belief revision under contradiction.

Within `knowledge/general/`, connect this Pillar-2/3 card across the full meta-knowledge graph:

- Forage external primary sources and test comprehension severely (Pillar 1) with [epistemic-foraging-and-cross-disciplinary-domain-mastery](../research-and-learning/epistemic-foraging-and-cross-disciplinary-domain-mastery.md).
- Resolve paper-versus-code discrepancies and historical commit premises with [primary-source-triangulation-and-git-archaeology](../research-and-learning/primary-source-triangulation-and-git-archaeology.md).
- Deflate weak-baseline literature claims and reopen conditional dead ends (Pillar 3) with [conditional-priors-and-falsification-probes](../research-and-learning/conditional-priors-and-falsification-probes.md).
- Keep code inside `./<slug>/` cohesive around one owner using [single-owner-deep-modules](../architecture-and-code/single-owner-deep-modules.md).

## References

- [1] Andy Matuschak, "Evergreen notes," "Evergreen notes should be atomic," "Evergreen notes should be concept-oriented," and "Evergreen notes should be densely linked," public working notes on atomic API-like note boundaries and Collector's Fallacy avoidance. [notes.andymatuschak.org/Evergreen_notes](https://notes.andymatuschak.org/z5E5QawiXCMbtNtupvxeoEX)
- [2] Zora Zhiruo Wang, Jiayuan Mao, Daniel Fried, and Graham Neubig, "Agent Workflow Memory," International Conference on Learning Representations (ICLR 2025), Section 3 and Section 6 ablations on abstract sub-routines versus raw trajectories. [arXiv:2409.07429](https://arxiv.org/abs/2409.07429); [zorazrw/agent-workflow-memory@8c0ff8c (mind2web/memory.py)](https://github.com/zorazrw/agent-workflow-memory/blob/8c0ff8c/mind2web/memory.py)
- [3] Andrew Zhao et al., "ExpeL: LLM Agents Are Experiential Learners," Proceedings of AAAI (2024), contrastive trajectory reflection and `ADD/EDIT/AGREE/REMOVE` rule consolidation. [arXiv:2308.10144](https://arxiv.org/abs/2308.10144); [LeapLabTHU/ExpeL@e41ec9a (agent/expel.py)](https://github.com/LeapLabTHU/ExpeL/blob/e41ec9a/agent/expel.py)
- [4] "STALE: Can LLM Agents Know When Their Memories Are No Longer Valid?" (2026), Section 2 Type-I/Type-II implicit conflict axioms and Table 2 current-state adjudication gap diagnostics. [arXiv:2605.06527](https://arxiv.org/abs/2605.06527)
- [5] Preston Rasmussen, Pavlo Paliychuk, Travis Beauvais, Jack Ryan, and Daniel Chalef, "Zep: A Temporal Knowledge Graph Architecture for Agent Memory" (2025), Section 2.2.3 bi-temporal edge invalidation [arXiv:2501.13956](https://arxiv.org/abs/2501.13956); [getzep/graphiti@6a2a9da (graphiti_core/prompts/dedupe_edges.py)](https://github.com/getzep/graphiti/blob/6a2a9da/graphiti_core/prompts/dedupe_edges.py)
- [6] Yuanzhe Hu, Yu Wang, and Julian McAuley, "Evaluating Memory in LLM Agents via Incremental Multi-Turn Interactions" (MemoryAgentBench, ICLR 2026), Section 3.1 selective forgetting and multi-hop `FactConsolidation`. [arXiv:2507.05257](https://arxiv.org/abs/2507.05257)
- [7] Alan Musgrave and Charles Pigden, "Imre Lakatos," The Stanford Encyclopedia of Philosophy, Methodology of Scientific Research Programmes (hard core versus protective belt of auxiliary hypotheses). [plato.stanford.edu/entries/lakatos](https://plato.stanford.edu/entries/lakatos/)
- [8] Michael Nygard, "Documenting Architecture Decisions" (2011) [cognitect.com/blog/2011/11/15/documenting-architecture-decisions](https://cognitect.com/blog/2011/11/15/documenting-architecture-decisions); Markdown Architectural Decision Records [adr/madr@0aeec91 (template/adr-template.md)](https://github.com/adr/madr/blob/0aeec91/template/adr-template.md)
