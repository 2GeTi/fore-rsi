<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Visual Craft, UI Ergonomics, and Natural Human Copy

This guide governs user-facing interfaces, reports, documentation, `knowledge/` articles, technical prose, interactive explanations, and visual deliverables (inside the ForeRSI repository checkout, also read `docs/doc-style.md` and `docs/doc-style_zh.md`).

## 1. Reader-Centered Structure and Plain Human Copy

- Design from code truth and the reader's immediate job: verify flags, defaults, routes, and failure behavior against owning source files first. Following Diataxis, give each page one job (quickstart, how-to recipe, exact reference, causal explanation, or conditional knowledge card) and link across sibling pages instead of duplicating tables. Focus component READMEs on user-visible contracts, inputs/outputs, entry points, and limits rather than internal `.py` file tours. Rewrite clogged sections from a blank sheet instead of patching sentences in place.
- Build a mental model before dense details: lead multi-symbol tables, derivations, or 60-line code blocks with a 2-to-4-sentence mental model or a 3-line ASCII flow showing ownership, data movement, and failure stops.
- Order procedural steps in four beats:
  1. Put context or precondition first so readers outside that case can skip safely.
  2. Introduce each snippet with a direct goal phrase (never "Run the following command:").
  3. Give pure click-to-copy runnable `bash` blocks with zero `$ ` prompts and zero undefined placeholders (put synopses and sample output in plain text fences).
  4. Show expected screen or disk feedback right after key commands, and tuck secondary setups into column-zero `<details>` folds.
- Separate prose from code blocks and break up bullet walls:
  - Keep at most 1 to 2 inline code landmarks per prose sentence. Move lists of 3+ flags, hooks, or paths into a compact table or commented code block.
  - Keep bullet items crisp (uniform 2-to-46-character leads) instead of 50-to-100-word bullet walls; promote multi-sentence topics with equations or commands into `###` subsections with connected paragraphs. Lift experimental metrics and examples out of mid-sentence parentheticals into normal clauses (reserving parentheses mainly for acronym expansions on first use).
- Use Gopen and Swan's Given-New sentence rhythm and concrete active verbs:
  - Open sentences with familiar context and land the new mechanism or quantitative effect at the end, keeping internal commas to 0-2 per sentence.
  - Put concrete actors ("you", "ForeRSI", `Explorer`, `knowledge-1`, the scheduler) in the subject position with ordinary verbs ("is", "has", "reads", "scores", "releases", "rolls back"). Cut copula clichés ("serves as", "boasts", "leverages", "orchestrates") and weak-verb nominalizations (write "validate" not "perform validation on"; in Chinese, cut `进行 / 加以 / 作出 / 予以 / 实现 / 完成` + abstract noun prosthetics and unpack stacked `的` or `通过……对……在……中进行……` frames).
  - Name every math symbol explicitly when introduced, replace vague adjectives ("stronger", "seamless", "crucial") with concrete mechanisms or bounded measurements, attribute every number to its method and benchmark, and stop once the fact lands.
  - Cut trailing participial commentary (", ensuring...", `“从而确保了……”`), negative parallelisms ("not X, but Y", `不是……而是……`), meta throat-clearing, exclamation marks, `**` bold walls, em-dashes or `--`, chained middle dots, corner quotes, decorative prose arrows, and buzzwords (write `实验` not `实测`; ban `标尺 / 口径 / 考场 / 底座 / 沉淀 / 审计 / 失真 / 抓手 / 赋能 / 门禁 / 台账`).
- Conciseness is not compression: strip filler and stale chronological logs while explaining live mechanisms and boundary conditions clearly. Keep exploration node titles within 64 display cells (at most 32 Chinese or 64 English characters), and keep paired EN/ZH docs idiomatic (with one ASCII space between Chinese text and half-width English, numbers, or backticks, except before `%`).

## 2. Reproducible 9-Section Knowledge Articles (`knowledge/` and `<session>/knowledge/`)

Every `<root>/<category>/<slug>.md` article uses pure Markdown with zero YAML frontmatter, zero OS symlinks, and an auto-built `<root>/index.md`. Start line 1 with `# <Propositional Title>`, follow with a 1-to-2-sentence plain summary, and include all nine ordered sections in one uniform language:

```text
1. Background and Motivation / 背景与动机   6. Results and Boundaries / 效果与边界
2. Applicability / 适用场景                 7. Pitfalls and Troubleshooting / 常见坑与排查
3. Principles and Analysis / 原理与分析     8. Related Work / 相关工作与知识关联
4. Method and Implementation / 方法与实现   9. References / 参考资料
5. Experimental Setup / 实验环境与任务设定
```

- Keep every article readable on its own by someone with no session context: state plainly what problem and metric it addresses, how the approach works, and under what premises it succeeds or fails, rather than writing a session diary or issuing bans. Open Section 1 (`Background and Motivation` / `背景与动机`) with two to four sentences grounding the task setting, key inputs and constraints, and primary metric (unit and direction) before analyzing bottlenecks. Define every abbreviation, module codename, and math symbol on first use, and use approach names rather than bare session node IDs as prose subjects (keeping node IDs strictly as parenthetical provenance or inside Section 5 and `code_refs.md`).
- Separate bounded empirical provenance from cross-platform abstraction: record exact hardware SKU, versions, workload scale, and baseline in Section 5 (zero session diaries and zero fabricated metrics). Parameterize universal invariants away from single-host constants in the Title and Sections 1, 3, and 4, and stratify Sections 2 and 6 into universal core, recalibration parameters, and vendor or version quirks.
- Keep `<category>/<slug>.md` concise with interface contracts, implementation assumptions, and a 60-to-80-line parameterized skeleton in Section 4. State causes and operating premises plainly ("under premise P, approach M produces behavior Y because Z") so readers see what holds and what premise change warrants re-probing, leaving exploration choices to the reader. Rebuild recursive `index.md` automatically, overwrite `./<slug>/code_refs.md` in place, and use `./<slug>/` only for real long examples, kernels, or reference modules without filler stubs or symlinks.
- Align provenance across public and private packages:
  - Public `knowledge/<pkg>/`: include Apache-2.0 SPDX headers on public scripts and pinned `https://...` links in `code_refs.md` and Section 9, with zero machine-local (`/Users/...`, `/home/...`), `local/knowledge/`, or `cache/` paths. Place paired private companions under Git-ignored `local/knowledge/<pkg>/<cat>/<slug>/` (merged automatically into `runtime/knowledge/` without forking `<slug>.md`).
  - Private `local/knowledge/` and live `<session>/knowledge/`: record workspace-relative paths, commits/digests, and symbols (using plain coordinates or `https://...` URLs rather than cross-package relative file links when citing public upstream code).
  - Section 8 links sibling cards via `../<category>/<slug>.md`. Section 9 formats references as `- [1] ...` numbered bullets (never `[1]:` definitions, bare `arXiv:...` code spans, or local `cache/` paths) paired with natural `[1]` inline citations. Edit or delete existing cards in place whenever primary evidence disproves them.

## 3. Visual Craft and Real-Viewport Inspection

- Match each visual to its native domain ontology instead of forcing a generic SaaS dashboard ("top canvas + three metric cards + form sliders"): render continuous fields and anti-aliased geometry directly on borderless stages with direct manipulation for math and physics, and native imagery or spatial-temporal narrative for humanities and design.
- Encode each UI state once per scope, lock conditional column widths against layout shift, preserve theme-matched `:hover`/`:focus` contrast without flashes, and co-locate recovery actions on global quota/auth alerts without duplicating nested banners.
- Verify every web UI, terminal surface, chart, or visual asset firsthand on both generation and review: capture live rendered images at `1440px` desktop and `375px` mobile viewports (including active interaction keyframes) and inspect the images directly for composition, legibility, formula accuracy, and zero clipping or overlap. Never treat HTTP 200, exit code 0, or DOM text checks as visual proof.
