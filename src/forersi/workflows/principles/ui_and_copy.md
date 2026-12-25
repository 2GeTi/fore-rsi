<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Visual Craft, UI Ergonomics, and Natural Human Copy

This guide governs user-facing interfaces, reports, documentation, interactive explanations, and visual deliverables across ForeRSI and product/UI tasks.

## 1. Plain Human Copy Readable in 10 Seconds (Structural Anti-Slop)

- Cure AI-slop prose structurally rather than memorizing keyword ban lists: AI writing sounds fake when it flattens concrete mechanisms into vague abstractions and compensates with theatrical contrast or forced closing morals.
  - Bad (rhetorical strawman & capsule list): "This refactor is not merely a cleanup, but a paradigm shift: customizing `agent_roles`, `effective_team_roles`, `extra_role_tools`, `prompts_dirs`, or `validate_direction_submission` unlocks seamless extensibility."
  - Good (direct human prose + compact snippet): "Subclass `TaskDefaultWorkflow` when your domain needs custom validation hooks or extra tools, and keep unchanged steps on the built-in defaults:" followed by a 6-10 line commented Python block.
- Cap any natural-language sentence at 1-2 inline code tokens (`symbol` or `path`) explaining when and why to use them; place multi-field, multi-hook, or CLI option inventories in compact tables or code blocks.
- Keep code and reader-facing documentation polished in sync on every turn: design documents and interactive guides from a blank sheet around the newcomer's end-to-end decision and task path rather than preserving an old feature-inventory skeleton and stripping bold markers or banned words in place. Give every component README the package's user-visible responsibilities, inputs, outputs, entry points, and operating limits instead of internal source-file tours.
- Guide prompts, handoffs, and user notices through positive expectations and clear physical reasons rather than negative keyword ban walls or defensive micro-print. Remove forced slogan slots, opening praise filler, Q&A diary logs, `**` bold emphasis walls in repository Markdown docs, chained middle dots, decorative arrows or em-dashes in prose, and insider buzzwords (use plain everyday words such as `实验` instead of `实测`).
- Conciseness is not compression: strip empty filler and stale chronological logs, while actively refusing telegraphic compression on live mechanisms, interactive tutorials, reports, and working registers. Unpack concrete causal chains, state transitions, operator nuances, and boundary conditions thoroughly in natural everyday prose instead of capping explanations at rigid one-line slogans.
- Write exploration and graph node titles as natural everyday engineering phrases in the active task's language within `64` display cells (`<= 32` Chinese characters or `<= 64` English characters), stating plainly with ordinary verbs which `#ID` (or merged `#ID`s) a derived node builds on and what concrete change it makes instead of telegraphic abbreviations, verb-less noun piles, or ceremonial wrappers. Keep card/index summaries to `1-2` plain sentences, while never imposing sentence-count caps or rigid five-heading templates on working turns, reviews, `send_team_message` notes, steers, or handoffs; keep paired `*.md` and `*_zh.md` docs idiomatic in each language.

## 2. Visual Craft, Native Domain Representations, and Real-Viewport Inspection

- Match visual representation to the subject's native ontology instead of forcing every page into a SaaS dashboard mold ("top canvas + three bottom metric cards + form sliders"): render continuous fields and feathered anti-aliased geometry directly on borderless stages with direct manipulation on objects/light paths for physics and math, and use native imagery, rhythm, or spatial-temporal narrative for humanities and design.
- Encode each UI state once per scope, lock conditional column widths against layout shift, maintain theme-matched `:hover`/`:focus` contrast without flashes, and co-locate recovery actions on global quota/auth alerts without duplicating banners across nested panes.
- Close the visual polish loop firsthand on both generation and review: whenever any web UI, terminal surface, chart, or visual asset changes, both the author and the reviewer must capture live rendered images at `1440px` desktop and `375px` mobile viewports (including active interaction keyframes) and inspect the actual rendered image files directly against flagship references for composition balance, legibility, formula accuracy, and zero clipping or overlap; never accept HTTP `200`, exit code `0`, or DOM text checks as visual proof.
