<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# State a Parameterized Mechanism and Verified Payoff in the Title

Write one or two plain sentences stating the task or problem context, core mechanism, and applicability boundary so any reader with zero session context gets the gist immediately and `rebuild_knowledge_index()` can build `<category>/index.md` and top-level `index.md` directly from this opening paragraph.

## Background and Motivation

Open with two to four crisp sentences grounding the problem or task setting, key inputs, outputs, constraints, and primary metric definition with unit and optimization direction (higher or lower is better) before explaining where prior approaches stall and what headroom sits in the bottleneck. Keep the entire card readable on its own by someone with no session context: explain what problem and metric it addresses, how the approach works, and under what premises it succeeds or fails rather than writing a session diary or issuing bans. Define every metric (unit and direction), abbreviation, internal module codename, and math symbol on first use, and use mechanism names rather than bare session node IDs as narrative subjects (keeping node IDs strictly as parenthetical provenance or inside `Experimental Setup` and `code_refs.md`).

## Applicability

Stratify applicability into three clear layers: (1) the core mathematical, algorithmic, or systems invariant that holds across hardware, frameworks, or isomorphic domains; (2) the hardware or workload parameters (such as warp/wavefront width, compute-unit count, cache bytes, Roofline ridge point, or batch scale) requiring recalibration on new targets; and (3) any true vendor, driver, compiler, or version-specific constraints plus negative-transfer counterexamples.

## Principles and Analysis

Open with a two-to-four-sentence mental model before introducing equations, factor universal invariants away from single-host constants via explicit symbolic parameters, define every mathematical symbol and tensor shape in surrounding prose on first appearance, and cite numbered sources inline such as [1] where specific theorems, baseline figures, or upstream code mechanisms are used.

## Method and Implementation

State module integration boundaries, interface contracts and implementation assumptions, and a concise core interface skeleton of roughly 60 to 80 lines (exposing hardware or scale quantities as explicit parameters rather than hardcoded single-machine literals) without dumping multi-hundred-line production source files into this article. Describe what each interface contract requires and what operating assumptions the implementation relies on, leaving exploration choices to the reader. Store structured code coordinates in optional `./<slug>/code_refs.md` (always overwritten in place, never appended) with pinned commits, relative paths, and symbol names on public packages, or workspace-relative paths on private or session packages. Use `./<slug>/` optionally when a card benefits from real multi-module reference code, kernels, or standalone examples (with Apache-2.0 SPDX headers on public source files, zero filler stubs, and zero OS symlinks), and place private local companion files for a public card under Git-ignored `local/knowledge/<pkg>/<category>/<slug>/`.

```python
def tiled_prefix_sum(values: list[float], tile_size: int) -> list[float]:
    if tile_size <= 0:
        raise ValueError("tile_size must be positive")
    running = 0.0
    out: list[float] = []
    for start in range(0, len(values), tile_size):
        for item in values[start : start + tile_size]:
            running += item
            out.append(running)
    return out
```

## Experimental Setup

Record the bounded empirical provenance where reported numbers were actually measured (task objective, dataset or load profile, problem scale, exact hardware and software versions, and strong comparison baseline [1, 2]) without fabricating unmeasured platforms and without chronological node run logs. If a card is scouted from external primary sources before full session benchmarking, state that plainly here.

## Results and Boundaries

Report quantitative deltas against strong baselines (distinguishing local empirical measurements from upstream paper or benchmark figures [1], with units and optimization direction explicit), overhead costs, parameter recalibration rules across hardware or scale shifts, and crossover bounds. Describe every failure boundary in plain descriptive causal prose ("Under premise P and model or setup M, mechanism X produces behavior Y because of mechanism Z; re-probe if premise P or model fidelity changes") so readers know the exact operating premise rather than reading a blanket prohibition.

## Pitfalls and Troubleshooting

Document subtle engineering failure modes [2], boundary guards, and physical causes observed under specific premises for failed sibling variants so future runs know which premise must change before revisiting an idea.

## Related Work

Compare external competing approaches [1, 2] and link complementary or mutually exclusive sibling cards inside the same package via `../<category>/<slug>.md`.

## References

- [1] Author Names, "Paper or Specification Title," Venue Year, Section 3.2, Equation 4, [arXiv:2401.00001](https://arxiv.org/abs/2401.00001).
- [2] Upstream Implementation (`compute_step` in `src/module.py`), [org/repo@abc1234 (src/module.py)](https://github.com/org/repo/blob/abc1234/src/module.py).
