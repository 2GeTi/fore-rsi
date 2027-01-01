<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Single-Job Diátaxis Pages and Upfront Mental Models Enable Ten-Second Technical Comprehension

Mixing newcomer tutorials, operational commands, architectural rationale, and exhaustive parameter tables on one page forces every reader to wade through three irrelevant modes to find one answer. Assigning each document a single Diátaxis job, opening every technical mechanism with a 2-to-4 sentence mental model or compact ASCII flow before equations and code, and keeping prose separate from executable blocks lets cold-start readers orient in ten seconds.

## Background and Motivation

Technical documentation fails readers even when every sentence is factually true whenever its page structure ignores what job the reader came to accomplish. Daniele Procida's Diátaxis framework [1] and John Carroll's minimalist instruction studies [3] identify how distinct reader needs collide inside unfocused catch-all pages:

1. A newcomer opening a `Quickstart` wants one reliable end-to-end success in five minutes, yet gets ambushed on paragraph two by a 40-row configuration matrix and three historical design debates.
2. An on-call operator looking up an exact recovery flag during an incident gets trapped scrolling past narrative analogies without finding a clean, copyable command block and expected output.
3. An engineer extending an algorithm opens an architecture page hoping to see how data moves and who owns state, only to hit 200 lines of raw partial-differential symbols or bottom-up helper tours with zero intuitive mental shelf.

Separating page jobs [1] while leading complex explanations with Bartosz Ciechanowski's concrete mental shelves [4] eliminates all three failure modes.

## Applicability

Apply Diátaxis single-job routing and mental-model-first staging across READMEs, user guides, architecture docs, API references, and standalone 9-section knowledge cards:

```text
Reader intent --> Route to 1 Diátaxis mode (Tutorial | How-To | Reference | Explanation)
Page opening  --> 1-2 sentence scope + 2-4 sentence mental model / 3-line ASCII flow
Body staging  --> Prose explains WHY & constraints; fenced blocks carry copyable commands/code
```

Note how a standalone 9-section knowledge card stays cohesive without violating Diátaxis: instead of jumbling modes inside single paragraphs, its fixed level-2 headings dedicate separate non-overlapping zones to causal explanation, applicability and implementation mechanics, and empirical boundary conditions.

## Principles and Analysis

### The Two-Axis Diátaxis Partition of Reader Cognitive State

Procida [1] partitions technical documentation across two orthogonal axes: Action versus Cognition (doing versus understanding) and Acquisition versus Application (studying versus working):

| Diátaxis Quadrant | Axes | Reader's Immediate Job | Structural Contract | Fatal Mixing Contamination |
| --- | --- | --- | --- | --- |
| Tutorial | Action + Study | Build first working confidence via guided steps | 1 deterministic path, zero option branches, concrete feedback at each step | Dumping alternative flags or edge-case theory mid-tutorial |
| How-To Guide | Action + Work | Accomplish a concrete real-world task safely | Prerequisites $\to$ goal $\to$ copyable command block $\to$ expected output | Hiding commands inside inline prose backtick chains |
| Reference | Cognition + Work | Look up exact signatures, defaults, types, error codes | Mirror codebase structure; exhaustive, neutral, scannable tables | Hand-waving omitting units, types, or failure invariants |
| Explanation | Cognition + Study | Understand why the design works and its tradeoffs | Mental model $\to$ causal derivation $\to$ counterfactual alternatives | Turning architecture pages into file-by-file source tours |

### Cognitive Load and Mental-Shelf Staging Before Formalism

Cognitive-load research [2] and Bartosz Ciechanowski's interactive engineering essays [4] demonstrate that readers cannot parse dense symbolic notation until they hold a low-dimensional spatial or causal anchor ("mental shelf") onto which each new variable hooks. Measure a technical section's cold-start friction by the symbol-before-anchor gap $G_{\text{cold}}$:

$$
G_{\text{cold}} = \text{Tokens before first plain-language causal model} + \sum_{s \in \text{Symbols}} \mathbb{I}[\text{symbol } s \text{ used before named in prose}] \cdot W_{\text{penalty}}
$$

Driving $G_{\text{cold}} \to 0$ requires three strict ordering rules before any equation or multi-line implementation block:

1. State in 2 to 4 everyday sentences (or a 3-line ASCII `input --> transform --> invariant` diagram) what physical problem exists and how the mechanism resolves it.
2. Introduce every mathematical variable in plain prose on first appearance ("Let $T_{\text{boot}}$ denote clean worker restart time in seconds") rather than dropping undefined symbols into display equations and listing a glossary twenty lines below.
3. Separate prose from mechanics: prose sentences carry at most 1 to 2 inline code landmarks (`apply_hot_transaction`), moving any enumeration of 3 or more flags, file paths, or shell commands into a dedicated table or fenced block.

## Method and Implementation

The companion directory packages the full Markdown page-structure linter in [page_structure_audit.py](./diataxis-page-jobs-and-mental-models/page_structure_audit.py) alongside its ten-second scan falsification probe in [verify_probe.py](./diataxis-page-jobs-and-mental-models/verify_probe.py). The core check below verifies that every section introduces an intuitive prose or ASCII mental shelf before dropping display equations or multi-line code walls, while rejecting inline CLI command stuffing:

```python
from __future__ import annotations

import re
from dataclasses import dataclass

_CLI_IN_PROSE_RE = re.compile(
    r"`(?:python3?|uv|pip|git|docker|kubectl|curl|forersi|pytest)\s+[^`\n]{18,}`"
)


@dataclass(frozen=True, slots=True)
class PageShelfCheck:
    """Ten-second cold-start orientation diagnosis for a technical Markdown document."""

    has_opening_lead: bool
    has_shelf_before_math: bool
    inline_cli_commands: int


def check_opening_and_math_shelf(markdown_text: str) -> PageShelfCheck:
    """Verify opening lead presence, prose shelf before `$$` math, and zero inline CLI stuffing."""
    lines = markdown_text.strip().splitlines()
    has_title = bool(lines and lines[0].startswith("# ") and not lines[0].startswith("## "))
    idx = 1
    lead: list[str] = []
    while idx < len(lines) and not lines[idx].startswith("## "):
        if lines[idx].strip():
            lead.append(lines[idx].strip())
        idx += 1

    prose_words = 0
    shelf_ok = True
    cli_hits = 0
    for raw in lines[idx:]:
        stripped = raw.strip()
        if stripped.startswith("## ") and not stripped.startswith("### "):
            prose_words = 0
        elif stripped.startswith("$$"):
            if prose_words < 12:
                shelf_ok = False
        elif stripped and not stripped.startswith("```"):
            prose_words += len(stripped.split())
            cli_hits += len(_CLI_IN_PROSE_RE.findall(raw))

    return PageShelfCheck(
        has_opening_lead=has_title and len(" ".join(lead)) >= 30,
        has_shelf_before_math=shelf_ok,
        inline_cli_commands=cli_hits,
    )
```

Run the standalone falsification probe to contrast a mixed-mode page that drops raw math cold with inline CLI backticks against a mental-model-first page:

```bash
python3 knowledge/general/technical-writing/diataxis-page-jobs-and-mental-models/verify_probe.py
```

## Experimental Setup

Daniele Procida developed and field-tested Diátaxis [1] across the Django, Python, Canonical/Ubuntu, and Cloudflare documentation ecosystems. Cognitive staging of mental models before symbolic formalism draws directly on Sweller's Cognitive Load Theory [2] and Bartosz Ciechanowski's visual engineering monographs [4], which layer tactile physical mechanisms ahead of coordinate equations.

### Baseline Credibility and Conditional Premises

Diátaxis four-file separation targets multi-page product documentation (`docs/`). On small single-binary utilities under 300 lines total where a user needs only a 60-line `README.md`, splitting documentation artificially into four tiny directories creates navigation churn. On compact single-page docs or 9-section knowledge cards, apply Diátaxis by section order (1-sentence summary, quickest applicability, causal explanation, and reference table) rather than fragmenting tiny topics across four separate URLs.

## Results and Boundaries

Restructuring technical docs around single reader jobs and upfront mental models improves both newcomer completion rates and agent retrieval precision:

| Document Pattern | Cold-Start 10-Second Scan | Copy-Paste Command Reliability | Resistance to Stale Drift |
| --- | --- | --- | --- |
| Mixed narrative + inline CLI backtick chains | Reader lost in wall of gray capsules | Error-prone manual unquoting | High (hidden flags missed in prose) |
| Source-file tour (`foo.py calls bar.py`) | Zero causal understanding of design rationale | None | Breaks on every file rename |
| Upfront mental shelf + ASCII flow + fenced blocks | Immediate causal grasp on Screen 1 | 1-click copyable `bash`/`python` | High (explicit boundary contracts) |

### Crossover Between Prose Intuition and Reference Precision

Never sacrifice exact specification inside Reference or Principles sections in the name of friendly intuition. Mental models precede equations and type signatures rather than replacing them. An Explanation section that gives a metaphor without stating exact boundary conditions, variable dimensions, and crossover inequalities leaves engineers guessing during implementation.

## Pitfalls and Troubleshooting

### Writing "Codebase Tour" Architecture Docs Instead of State-and-Invariant Guides

Listing every `.py` file in a directory (`"loader.py loads files; utils.py contains helpers"`) duplicates `ls` output and goes stale on the next refactor. Explain system boundaries, state ownership, lifecycle transitions, and why key constraints exist, linking only the 2 or 3 primary entry points.

### Stuffing Multi-Flag Shell Commands Into Running Prose Sentences

Embedding long multi-flag shell invocations directly inside a running prose sentence wraps awkwardly across lines and mixes shell placeholders with prose punctuation. Lead with one sentence stating prerequisites and goal, render a clean `bash` block, and follow with one sentence describing expected confirmation output.

### Opening Tutorials With Four Optional Installation Paths

Presenting five competing package managers (`uv`, `pip`, Conda, Docker, and source builds) side by side in Step 1 of a Getting Started tutorial paralyzes newcomers before they run a single command. Pick one canonical happy path in the Tutorial and link a separate Installation How-To guide for alternative environments.

### Reopening Collapsible Progressive Disclosure on Reference-Heavy Pages

When an interactive web documentation page genuinely needs to serve an executive overview alongside a 30-parameter reference schema on one URL, place the 10-second mental model and default 5-line snippet at the top and house exhaustive advanced tables in clearly anchored lower Reference sections.

## Related Work

John Carroll's minimalist instruction research in The Nurnberg Funnel [3] pioneered task-oriented documentation after observing learners skip passive theory chapters to act immediately, Daniele Procida systematized the four Diátaxis quadrants [1], and Divio and Canonical proved the layout across multi-product engineering suites.

Within the general knowledge package, pair page-level Diátaxis architecture with sentence-level rhythm and anti-AI-prose craft in [topic-stress-flow-and-plain-human-prose](../technical-writing/topic-stress-flow-and-plain-human-prose.md), back quantitative claims with [honest-quantitative-figures-and-executable-docs](../technical-writing/honest-quantitative-figures-and-executable-docs.md), and mirror clean document ownership in code via [single-owner-deep-modules](../architecture-and-code/single-owner-deep-modules.md).

## References

- [1] Daniele Procida, "Diátaxis Documentation Framework" (Tutorials, How-To Guides, Technical Reference, and Explanation quadrants). [diataxis.fr](https://diataxis.fr/)
- [2] John Sweller, "Cognitive Load During Problem Solving: Effects on Learning," Cognitive Science, Vol. 12, No. 2, pp. 257-285 (1988). [DOI: 10.1207/s15516709cog1202_4](https://doi.org/10.1207/s15516709cog1202_4)
- [3] John M. Carroll, "The Nurnberg Funnel: Designing Minimalist Instruction for Practical Computer Skill," MIT Press (1990). [MIT Press (ISBN 9780262531528)](https://mitpress.mit.edu/9780262531528/the-nurnberg-funnel/)
- [4] Bartosz Ciechanowski, interactive technical monographs staging physical mental models before symbolic equations. [ciechanow.ski](https://ciechanow.ski/)
