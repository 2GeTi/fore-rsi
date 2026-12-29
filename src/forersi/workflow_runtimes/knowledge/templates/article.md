<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# State a Vendor-Neutral Parameterized Mechanism and Verified Payoff in the Title

Write one or two plain sentences summarizing the problem, core cross-platform mechanism, and three-tier applicability boundary so `rebuild_knowledge_index()` can build `index.md` directly from this opening paragraph (name a single vendor SKU in the title only when the entire card addresses a vendor-exclusive defect).

## Motivation

Explain why this problem matters in real workloads, where naive or prior approaches stall, and how much headroom sits in this bottleneck.

## Applicability

Stratify applicability into three clear layers: (1) the core mathematical, algorithmic, or systems invariant that holds across hardware vendors, frameworks, or isomorphic domains; (2) the hardware or workload parameters (such as warp/wavefront width, compute-unit count, cache bytes, Roofline ridge point, or batch scale) requiring recalibration via a sub-15-second probe on new targets; and (3) any true vendor, driver, compiler, or version-specific constraints plus negative-transfer counterexamples.

## Principles and Analysis

Open with a two-to-four-sentence mental model before introducing equations, factor universal invariants away from single-host constants via explicit symbolic parameters, define every mathematical symbol and tensor shape in surrounding prose on first appearance, and cite numbered sources inline such as [1] where specific theorems, baseline figures, or upstream code mechanisms are used.

## Method and Implementation

State module integration boundaries, hard correctness invariants, and a concise core interface skeleton of roughly 60 to 80 lines (exposing hardware or scale quantities as explicit function parameters rather than hardcoded single-machine literals) without dumping multi-hundred-line production source files or long file-path tables into this article. Store compact current-state code coordinates in `./<slug>/code_refs.md` (`<= 8 KiB`, rewritten cleanly in place to prune superseded trial nodes rather than appending chronological run logs) with pinned commits, relative paths, and symbol names on public packages, or workspace-relative paths and digests on private or session packages. Place multi-module reference code, operator kernels, or standalone probes under 15 seconds such as `./<slug>/verify_probe.py` in `./<slug>/` (with Apache-2.0 SPDX headers on public source files, zero filler stubs, and zero OS symlinks), and place private local companion files for a public card under Git-ignored `local/knowledge/<pkg>/<category>/<slug>/`.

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


def verify_invariants() -> None:
    sample = [1.5, -0.5, 2.25, 0.75, -1.0]
    assert tiled_prefix_sum(sample, tile_size=2) == [1.5, 1.0, 3.25, 4.0, 3.0]
    assert tiled_prefix_sum([], tile_size=4) == []
    try:
        tiled_prefix_sum(sample, tile_size=0)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError on non-positive tile_size")


if __name__ == "__main__":
    verify_invariants()
```

## Experimental Setup

Record the bounded empirical provenance where reported numbers were actually measured (task objective, dataset or load profile, problem scale, exact hardware SKU and software versions, and strong comparison baseline [1, 2]) without fabricating unmeasured platforms and without chronological node run logs.

## Results and Boundaries

Report quantitative deltas against strong baselines (distinguishing local empirical measurements from upstream paper or benchmark figures [1]), overhead costs, parameter recalibration rules across hardware or scale shifts, and regime crossover bounds.

## Pitfalls and Troubleshooting

Document subtle engineering failure modes [2], boundary guards, and physical disproof causes of falsified sibling variants.

## Related Work

Compare external competing approaches [1, 2] and link complementary or mutually exclusive sibling cards inside the same package via `../<category>/<slug>.md`.

## References

- [1] Author Names, "Paper or Specification Title," Venue Year, Section 3.2, Equation 4, [arXiv:2401.00001](https://arxiv.org/abs/2401.00001).
- [2] Upstream Implementation (`compute_step` in `src/module.py`), [org/repo@abc1234 (src/module.py)](https://github.com/org/repo/blob/abc1234/src/module.py).
