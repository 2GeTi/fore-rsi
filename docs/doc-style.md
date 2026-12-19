<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# ForeRSI Documentation Style

English | [简体中文](doc-style_zh.md)

This guide governs English documentation and website copy across ForeRSI: `README.md`, `docs/*.md`, `CONTRIBUTING.md`, `tasks/**/*.md`, `CHANGELOG.md`, and English sections under `site/`. Read this page before editing any English document; when syncing a Chinese counterpart as well, check [docs/doc-style_zh.md](doc-style_zh.md) for Chinese typography rules. For Python, Rust, and `.j2` prompt conventions, see [docs/code-style.md](code-style.md). For local verification and pull requests, see [CONTRIBUTING.md](../CONTRIBUTING.md).

## Follow a clean workflow on every edit

Avoid patching stale sentences from memory or pull request notes:

1. Check code truth and context: Open the owning Python or Rust module under `src/forersi/` or `terminal/` to confirm exact CLI flags, defaults, keybindings, timeouts, and file paths, then read the entire target section on disk.
2. Put each fact in one owning page: Check the page ownership table below. Document a rule once in its owning file and link from sibling pages so flag tables and edge cases stay in sync.
3. Rewrite outgrown sentences cleanly: When an old sentence carries parenthetical caveats or no longer matches current behavior, remove the old sentence and write two or three direct sentences. Draft natural English directly once technical tokens align.
4. Read cold and build the site: Read the whole modified section top to bottom as someone arriving from search, then run `verify_local.py --hygiene-only` and `build_site.py --out /tmp/forersi-site-check` before removing `/tmp/forersi-site-check`.

## Separate pages by reader goal

Readers arrive at documentation with one immediate question: running a quickstart demo, finishing a task, checking an exact flag, or understanding architecture and extension hooks. Keeping each goal on its own dedicated page helps both newcomers and experienced operators scan faster.

| File | Reader goal | What belongs here | What stays out |
| --- | --- | --- | --- |
| `README.md`, `README_zh.md` | First run | One-sentence positioning, one reliable path from install to launch, progress view, and stop, plus a concise architecture map | Internal filenames such as `.workflow-switch` or `.j2`, private classes, and edge-case matrices |
| `docs/guide.md`, `docs/guide_zh.md` | Task recipes | Goal-oriented steps for writing task files, signing in to backends, steering a live team, and reading `Work progress` and `report.md` | Full flag synopsis tables and line-by-line recitations of internal fallback branches |
| `docs/cli.md`, `docs/cli_zh.md` | Lookup dictionary | Exact command syntax, flags, default values, exit codes, and on-disk directory layout mirroring the CLI structure | Extended tutorials or historical design background packed inside parameter table cells |
| `docs/workflows.md`, `docs/workflows_zh.md` | Architecture and SDK | Three-layer and `sidecar-*` boundaries, design trade-offs, built-in workflow stages, and custom workflows using public `forersi` exports | Private step-model class chains that custom workflow authors never import |
| `tasks/**/*.md` | Runnable task specs | Concrete optimization objective, evaluation commands, fixed constraints, hardware or time budget, and team size | Built-in defaults, internal JSON keys, MCP tool names, and rules already enforced by built-in prompts |
| `CONTRIBUTING*.md`, `docs/code-style*.md`, `docs/doc-style*.md`, `docs/code-review*.md`, `docs/architecture-decisions*.md`, `docs/ci-cd*.md` | Contributor standards | Local setup, code and documentation rules, review passes, historical rationale ledger, and CI/CD pipelines | End-user quickstart instructions duplicated from `README` or `guide` |

- Open pages with self-contained context: Readers often jump straight into a section from `Cmd+K` search or a deep link. Start each page with one or two sentences stating what the reader can do here and linking to prerequisites.
- Write specific section headings: `scripts/build_site.py` turns every `##` and `###` into a table-of-contents link and search title. Start task headings with a base verb such as `Resume a session`, use noun phrases for reference sections such as `Session directory layout`, use sentence case without links inside headings, and keep heading levels contiguous (`#`, `##`, `###`) with a short orienting line before `###` subsections.
- Fit structure to content: Use paragraphs for causal explanation, numbered lists for ordered steps, bulleted lists for peer items, and tables when comparing three or more parallel fields per row.

## Write clear instructions and explanations

- Make actors subjects and actions verbs: Name the actor (`you`, `ForeRSI`, `Explorer`, `forersi resume`) as the subject paired with a direct verb such as `validates` or `runs`. Open each sentence with familiar context from the previous sentence and place new details at the end so one sentence flows smoothly into the next.
- State where and when before actions: Match execution order (`In a running session, press Ctrl+B then q to detach`), letting readers outside that condition skip straight ahead without running the wrong command.
- Pair commands with expected output: Introduce each snippet with what it accomplishes (`List local sessions:`) and skip boilerplate like `Run the following command:`. Follow key commands with sample output in a `text` block or a short sentence showing what appears on screen or on disk.
- Describe what users run and see: Explain normal operation and any boundary condition that changes what the user must do next, omitting internal Python or Rust skip branches that leave user behavior unchanged.
- Ground terms once and keep names fixed: Tie ForeRSI terms such as `ExplorationPool`, `Watchdog`, and `--reference` to a concrete directory, command, or action on first mention, and reuse that exact name everywhere afterward.
- Keep the default path clean: Put the primary setup (`uv` install, standard launch) first, and tuck secondary options such as `pip`, editable builds, HTTP proxies, and manual experiment handoffs into `<details>` folds.

## Keep prose natural and free of AI clutter

Clear engineering docs read like a knowledgeable colleague explaining how the tool works at a whiteboard:

- Vary sentence rhythm naturally: Mix crisp direct sentences with medium causal sentences when a relationship needs context. Read edited paragraphs aloud; split sentences that make you backtrack, and merge fragments that belong to a single thought.
- Rewrite overloaded sentences cleanly: When an existing sentence acquires a new flag, fallback, or config key, delete the outgrown sentence and write two or three clear sentences around today's behavior instead of wedging in another parenthetical note.
- Cut filler adjectives and clichés: Replace `serves as`, `functions as`, `boasts`, and `leverages` with `is`, `has`, and `uses`. Remove trailing `-ing` editorial clauses (`, ensuring seamless...`, `, highlighting...`, `, underscoring...`), rhetorical contrasts (`not X, but Y` or `not only ... but also ...`), empty modifiers (`seamless`, `robust`, `crucial`, `pivotal`, `delve`, `tapestry`), insider buzzwords (`yardstick`, `lever`, `flywheel`, `empower`), throat-clearing (`It is important to note that`, `In summary`), and pressure or politeness words (`simply`, `just`, `easily`, `obviously`, `please`). Let exact timeouts, limits, paths, and commands speak for themselves.
- Use standard punctuation: Avoid em-dashes or double hyphens as mid-sentence breaks, decorative arrows in prose, and chained middle dots.

### Concrete rewrite examples

Unstacking pull-request parentheticals because nested caveats force readers to untangle four historical additions inside one clause:

```text
Before:
When a model hits its quota (402 or subscription cap), slots fail over to sibling models (or standby models configured with quota: 0), or pause cleanly until reset if --auto-resume-on-quota-reset (also toggleable in the Accounts modal or constraints.auto_resume_on_quota_reset, plus SIGKILL/OOM host recovery) is enabled.

After:
When a model hits its quota limit, ForeRSI moves active slots to another configured model for that role. If every model for a required role is exhausted, the session pauses and saves its checkpoint. Enable `--auto-resume-on-quota-reset` or turn on auto-resume in the Accounts panel to continue automatically once the provider window resets.
```

Explaining user actions directly because five internal no-op skip checks obscure the one keybinding the user came to learn:

```text
Before:
Opening the panel queries installed and logged-in backends. Completed child sessions also display quota when the local root session is running or resumable. Completed root sessions, SSH mirrors, and copied folders whose host or path differs from recorded metadata skip local queries. The system does not poll in the background and does not write quota balances into usage.json.

After:
In a running or resumable local session, press `b` to view remaining account quota and reset times for each signed-in backend. Results are cached locally for 5 minutes; click Refresh or switch accounts to query again immediately.
```

Cutting rhetorical contrasts, copula inflation, and trailing `-ing` fluff:

```text
Before:
Rather than relying on heavy port forwarding, `--ssh` serves as a lightweight streaming transport, seamlessly eliminating terminal freezes and ensuring a responsive remote monitoring experience.

After:
On your laptop, run `forersi --ssh user@gpu-server --session my-task` to stream compressed session updates over one SSH connection and render `Work progress` locally without opening extra server ports.
```

## Site renderer and repository formatting rules

The rules below are parsed directly by `scripts/build_site.py`, `site/docs-assets/docs.js`, and `scripts/verify_local.py`:

- Keep `bash` blocks pure click-to-copy: Clicking `Copy` copies `code.textContent` verbatim. Omit `$ ` prompt prefixes and `[optional]` or `{a|b}` syntax metacharacters from runnable `bash` blocks; place syntax synopses and sample command outputs in `text` blocks.
- Keep Markdown free of bold emphasis: ForeRSI pages use headings, code spans, tables, and list leads for visual hierarchy. Omit double-asterisk and double-underscore bold markers in headings, prose, lists, and tables.
- Follow Python-Markdown list syntax: `scripts/build_site.py` runs Python-Markdown (`tab_length=4`), so indent nested list items by 4 spaces because 2-space sublists flatten into top-level items. When writing `- Lead: explanation` items, keep `Lead` between 2 and 46 visible characters so `build_site.py` highlights every lead uniformly.
- Place `<details>` tags at column 0: Keep `<details>`, `<summary>...</summary>`, and `</details>` at column 0 outside code fences with blank lines around inner Markdown blocks.
- Keep numbers, headers, and links consistent: Use ASCII digits with a single space before unit symbols (`64 MB`, `5 minutes`) except `%`, express decreases as percentages (`latency drops by 35%`), include the 4-line Apache-2.0 SPDX comment header (`SPDX-License-Identifier` and `SPDX-FileCopyrightText`) at the top of `docs/*.md`, and maintain paired `*.md` and `*_zh.md` files across `README`, `CONTRIBUTING`, `docs/`, and `tasks/**/*.md` with top `English | [简体中文](...)` language links.

## Verification before committing

1. Cold-reader and code-truth check: Read the modified sections outside `git diff` from a newcomer's perspective, verifying clear actor-verb flow, conditions before actions, and exact agreement with `src/forersi/` and `terminal/`.
2. Hygiene and site-build check: Run `uv run --no-sync python scripts/verify_local.py --hygiene-only` and `uv run --isolated --no-project --with markdown python scripts/build_site.py --out /tmp/forersi-site-check`, inspect the generated HTML, and delete `/tmp/forersi-site-check`.
