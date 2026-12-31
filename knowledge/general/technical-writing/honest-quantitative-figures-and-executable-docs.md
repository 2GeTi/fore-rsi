<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Perceptually Aligned Quantitative Figures and Schema-Tested Snippets Prevent Visual Distortion and Doc Drift

Truncated bar-chart baselines, dual-axis scale manipulation, detached eight-color legends, and hand-typed configuration snippets mislead readers visually and rot silently as code evolves. Encoding quantitative comparisons along Cleveland-McGill aligned position scales [1] with zero-anchored bar baselines and direct series labels, while validating every documented CLI flag and config snippet against live code, keeps visual claims honest and documentation permanently runnable.

## Background and Motivation

Technical reports and project docs regularly undermine strong engineering work through two avoidable presentation defects:

1. Visual distortion and high-friction chart layout: plotting a bar chart from $y = 94\%$ to $96\%$ makes a 1.5% gain look like a $4\times$ towering bar; plotting two unrelated metrics on left and right dual Y-axes manufactures arbitrary crossover intersections simply by rescaling the right axis; and forcing readers' eyes to shuttle back and forth between tiny legend color swatches and overlapping lines wastes 10 seconds on a comparison that direct end-of-line labels convey in 1 second.
2. Silent documentation-to-code drift: copying a CLI invocation or JSON config block into `README.md` by hand works on Day 1, then breaks silently three weeks later when a developer renames a flag like `--max-workers` inside the CLI parser without testing Markdown blocks.

Fixing both requires treating charts as rigorous perceptual encodings and treating documented snippets as executable contracts.

## Applicability

Apply perceptual chart invariants and executable-doc checks across every benchmark report, slide figure, README quickstart, CLI reference, and knowledge-card code example:

```text
Quantitative table --> Pick Cleveland-McGill encoding (0-based bar | dot/line + CI | paired slope)
                   --> Direct data labels + explicit units + visual inspection at real render size
Doc code / CLI     --> Extract & execute against live parser/module in <3s verification pass
```

Inspect every rendered PNG or SVG figure firsthand at its actual viewing resolution (`1440px` desktop or slide aspect ratio, plus `375px` mobile width for web pages) before publishing; never trust blind Matplotlib script execution without viewing the rendered image.

## Principles and Analysis

### Cleveland and McGill's Perceptual Accuracy Hierarchy and Lie Factor

William Cleveland and Robert McGill [1] measured human judgment error across elementary graphical encodings, ordering them from highest to lowest quantitative precision:

1. Position along a common aligned scale (dot plots, scatter plots, line charts, horizontal bar charts).
2. Position along identical non-aligned scales (small-multiple facets sharing fixed axes).
3. Length (bars anchored strictly at zero).
4. Angle and slope (pie slices, radar spokes, carrying higher perceptual error).
5. Area and volume (2D bubbles, 3D perspective bars, subject to systematic underestimation).
6. Color saturation and hue (heatmaps, suitable for spatial topology rather than exact magnitude comparison).

Edward Tufte [3] quantified graphical exaggeration via the Lie Factor:

$$
\text{Lie Factor} = \frac{\text{Relative size of effect shown in graphic}}{\text{Relative size of effect in data}}
$$

For a bar chart encoding values $v_1$ and $v_2$ from a truncated baseline $b > 0$, bar lengths are $(v_1 - b)$ and $(v_2 - b)$, inflating the Lie Factor to:

$$
\text{Lie Factor}_{\text{bar}}(b) = \frac{(v_2 - b) / (v_1 - b)}{v_2 / v_1} = \frac{v_1}{v_1 - b} \cdot \frac{v_2 - b}{v_2}
$$

At $v_1 = 95.0$, $v_2 = 96.5$ (a 1.58% data effect), truncating a bar baseline at $b = 94.0$ produces bar heights 1.0 versus 2.5 (a 150% visual jump), yielding a Lie Factor of 95x. Whenever small differences around a high offset ($95.0 \to 96.5$) must be zoomed in without zero-anchoring, never use filled bars (whose visual channel is length and area from baseline); use a Cleveland dot plot or line chart with error bars (whose visual channel is position) or plot explicit paired deltas $\Delta v = v - v_{\text{base}}$ anchored at 0.0.

| Data Comparison Goal | Honest High-Precision Encoding | Distorting Encoding to Avoid |
| --- | --- | --- |
| Throughput across 5 discrete systems | Horizontal 0-anchored bar chart or Cleveland dot plot + 95% CI | Truncated-baseline vertical bars or 3D cylinders |
| Pareto tradeoff (Throughput vs TPOT latency) | 2D scatter + Pareto frontier curve + direct point callouts | Dual-Y-axis overlaid bar+line chart |
| Distribution & P99 tail shifts | Empirical CDF (`ECDF`) or quantile box/strip plot | Mean bar alone hiding bimodal/tail spikes |
| Multi-stage latency breakdown | Aligned horizontal stacked bar or waterfall critical-path timeline | Pie / donut chart with 8 legend slices |

### Single-Source-of-Truth Executable Documentation

Model documentation drift across $M$ documented flags or code blocks over $K$ codebase refactors: without automated extraction checking, drift probability approaches $1 - (1 - p_{\text{miss}})^{M K} \to 1$. Three lightweight deterministic mechanisms hold doc drift identically at zero:

1. Parser introspection checks: extract every `--flag` mentioned inside documentation fenced `bash` blocks and verify membership against the CLI parser's registered option set in under 50 ms.
2. Schema-validated config blocks: parse every fenced JSON, TOML, or YAML block in documentation directly through the production boundary parser such as `parse_job_spec` or Pydantic `model_validate_json`.
3. Runnable Python snippets and companion `./<slug>/verify_probe.py` scripts: execute documented code in a clean temporary directory so stale imports or renamed signatures break local verification immediately.

## Method and Implementation

The companion directory houses the perceptual chart auditor and Markdown CLI/schema drift checker in [chart_and_doc_audit.py](./honest-quantitative-figures-and-executable-docs/chart_and_doc_audit.py) alongside its sub-second falsification probe in [verify_probe.py](./honest-quantitative-figures-and-executable-docs/verify_probe.py). The core checker below computes Tufte's Lie Factor [3] on bar specifications and flags truncated baselines, dual Y-axes, and detached multi-series legends [4]:

```python
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ChartMark = Literal["bar", "dot", "line", "scatter", "ecdf", "pie_3d"]


@dataclass(frozen=True, slots=True)
class ChartSpec:
    """Declarative specification of a quantitative figure audited prior to rendering."""

    mark: ChartMark
    values: tuple[float, ...]
    y_axis_min: float
    y_axis_unit: str
    has_secondary_y_axis: bool = False
    num_series: int = 1
    uses_direct_labels: bool = True


def compute_bar_lie_factor(v_base: float, v_cand: float, *, axis_baseline: float) -> float:
    """Compute Tufte's Lie Factor for two positive bar values drawn above `axis_baseline`."""
    if v_base <= 0.0 or v_cand <= 0.0 or axis_baseline >= min(v_base, v_cand):
        raise ValueError("Require positive values strictly above axis_baseline.")
    data_rel = abs(v_cand - v_base) / v_base
    if data_rel <= 1e-12:
        return 1.0
    visual_rel = abs(v_cand - v_base) / (v_base - axis_baseline)
    return visual_rel / data_rel


def audit_chart_spec(spec: ChartSpec) -> tuple[float, tuple[str, ...]]:
    """Return `(lie_factor, violations)` against Cleveland-McGill and Tufte invariants."""
    issues: list[str] = []
    lie = 1.0
    if not spec.y_axis_unit.strip():
        issues.append("missing_axis_unit")
    if spec.mark == "pie_3d":
        issues.append("low_accuracy_3d_or_angle_encoding")
    if spec.has_secondary_y_axis:
        issues.append("arbitrary_scale_dual_y_axis")
    if spec.num_series >= 3 and not spec.uses_direct_labels:
        issues.append("detached_color_legend_shuttle")
    if spec.mark == "bar" and abs(spec.y_axis_min) > 1e-9:
        issues.append("truncated_nonzero_bar_baseline")
        if len(spec.values) >= 2 and spec.y_axis_min < min(spec.values):
            lo, hi = min(spec.values), max(spec.values)
            lie = compute_bar_lie_factor(lo, hi, axis_baseline=spec.y_axis_min)
    return lie, tuple(issues)
```

Run the standalone falsification probe to verify that truncating a bar baseline at $94\%$ on $95.0\% \to 96.5\%$ triggers a $95\times$ Lie Factor violation while renamed CLI options inside Markdown blocks fail parser verification:

```bash
python3 knowledge/general/technical-writing/honest-quantitative-figures-and-executable-docs/verify_probe.py
```

## Experimental Setup

Cleveland and McGill [1] measured empirical perceptual error across human subjects reading bar, dot, angle, and area encodings, replicated at crowdsourced scale by Heer and Bostock [2]. Tufte [3] established the Lie Factor and proportional-ink rules, while Claus Wilke [4] codified colorblind-safe Okabe-Ito palettes and direct series labeling defaults.

### Baseline Credibility and Conditional Premises

Logarithmic Y-axes require explicit care under Cleveland-McGill rules. A log-scale line or scatter plot (`y = 1, 10, 100, 1000` with multiplicative gridlines) honestly encodes multiplicative scaling across orders of magnitude. Conversely, a bar chart on a log axis has an arbitrary baseline because $\log 0 = -\infty$ (choosing $y_{\min} = 1$ versus $y_{\min} = 0.01$ arbitrarily alters bar height ratios); always use dot or line markers rather than filled bars on logarithmic scales.

## Results and Boundaries

Enforcing perceptual encoding rules alongside automated doc-block verification eliminates visual exaggeration and stale quickstarts simultaneously:

| Defect Pattern | Reader / User Impact | Automated + Visual Gate Catch |
| --- | --- | --- |
| Bar chart truncated at $94\%$ for $95.0\% \to 96.5\%$ | $95\times$ Lie Factor exaggeration | Switch to Cleveland dot plot or $\Delta$-from-baseline bar |
| Dual Y-axis (Throughput left, Latency right) | Fake visual crossover movable at will | Plot Throughput-vs-Latency 2D Pareto frontier (`x=TPOT, y=tok/s`) |
| Overlapping text labels / clipped legend in PNG | Unreadable slide or paper figure | Caught immediately by reading rendered `1440px` PNG firsthand |
| Renamed CLI option left in `README.md` | Newcomer hits `unrecognized arguments` on Minute 1 | Caught in under 20 ms by `argparse` doc-flag check |

### Crossover Between Automated Snippet Execution and Heavy Cluster Commands

Not every `bash` block in an infrastructure guide can be executed verbatim inside a single-CPU CI container (for example a 4-node SLURM GPU launch command). For distributed or hardware-specific commands, test CLI flag and config-schema validity (`parser.parse_args` in dry-run validation mode) automatically in CI while running full execution probes on the companion self-contained CPU/NumPy reference model.

## Pitfalls and Troubleshooting

### Publishing Matplotlib / SVG Charts Without Firsthand Pixel Inspection

Scripts that save `chart.png` and exit with status 0 routinely produce overlapping annotations, clipped axis titles, microscopic 7 pt fonts, or missing CJK glyphs when the configured sans-serif font family lacks CJK coverage such as Noto Sans CJK. Always open the rendered PNG image file directly at target display resolution and fix layout collisions before committing.

### Rainbow Colormaps (`jet`) and Red-Green-Only Series Palettes

Non-monotonic luminance colormaps such as `jet` create false visual boundaries in continuous heatmaps, and pure red-versus-green lines are indistinguishable to roughly 8% of male readers with red-green color deficiency. Use perceptually uniform sequential colormaps such as `viridis` and pair Okabe-Ito colorblind-safe hues with direct text labels or dashed line styles.

### Hand-Maintaining Parallel English and Chinese Flag Lists Without Sync Checks

When maintaining bilingual `README.md` and `README_zh.md` pages, updating a command flag in English while forgetting the Chinese counterpart leaves half your users on broken syntax. Run CLI and schema extraction checks across both language files in the same pre-commit pass.

### Reopening Interactive Hover Charts Only After Static Clarity Stands Alone

Interactive HTML tooltips (`Plotly`, `Vega-Lite`) enrich exploratory dashboards, yet screenshots pasted into PRs, PDFs, or chat messages lose hover state completely. Design every figure so its static raster export already communicates the primary quantitative finding, axis units, and key callout values without requiring mouse hover.

## Related Work

William Cleveland [1] and Edward Tufte [3] established modern statistical graphics, Heer and Bostock [2] validated perceptual rankings empirically, and Claus Wilke [4] codified practical scientific figure defaults across color scales, proportional ink, and direct labeling.

Within the general knowledge package, structure each page's overall job with [diataxis-page-jobs-and-mental-models](../technical-writing/diataxis-page-jobs-and-mental-models.md), write crisp figure captions and surrounding explanations using [topic-stress-flow-and-plain-human-prose](../technical-writing/topic-stress-flow-and-plain-human-prose.md), validate config blocks against strict boundary parsers from [parse-at-boundary-and-protocol-contracts](../architecture-and-code/parse-at-boundary-and-protocol-contracts.md), and plot honest paired intervals computed via [paired-variance-reduction-and-tail-sensitive-metrics](../validation-and-modeling/paired-variance-reduction-and-tail-sensitive-metrics.md).

## References

- [1] William S. Cleveland and Robert McGill, "Graphical Perception: Theory, Experimentation, and Application to the Development of Graphical Methods," Journal of the American Statistical Association, Vol. 79, No. 387, pp. 531-554 (1984). [DOI: 10.1080/01621459.1984.10478080](https://doi.org/10.1080/01621459.1984.10478080)
- [2] Jeffrey Heer and Michael Bostock, "Crowdsourcing Graphical Perception: Using Mechanical Turk to Assess Visualization Design," Proceedings of ACM CHI, pp. 203-212 (2010). [DOI: 10.1145/1753326.1753357](https://doi.org/10.1145/1753326.1753357)
- [3] Edward R. Tufte, "The Visual Display of Quantitative Information," 2nd ed., Graphics Press (2001), Chapter 2 Graphical Integrity and Lie Factor equation. [edwardtufte.com](https://www.edwardtufte.com/book/the-visual-display-of-quantitative-information/)
- [4] Claus O. Wilke, "Fundamentals of Data Visualization," O'Reilly Media (2019), Chapters 4, 17, and 20 on color scales, proportional ink, and direct labeling. [clauswilke.com/dataviz](https://clauswilke.com/dataviz/)
