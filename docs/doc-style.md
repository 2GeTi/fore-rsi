<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# ForeRSI Documentation Style

English | [简体中文](doc-style_zh.md)

This guide covers English documentation and website copy across ForeRSI, including `README.md`, `docs/*.md`, contributor and task guides, and English sections under `site/`.

Read this page before editing English documentation. When syncing a Chinese counterpart, check [docs/doc-style_zh.md](doc-style_zh.md) for Chinese rhythm and typography. For Python, Rust, and `.j2` prompt rules, see [docs/code-style.md](code-style.md).

## Design macro-to-micro from reader tasks and code truth, not from diffs

Check the owning Python or Rust module under `src/forersi/` or `terminal/` before writing so flags, defaults, keybindings, timeouts, and paths match the code on disk. Design and review every page strictly from macro to micro: first ask whether the page or section needs to exist at all and whether its overall structure fits the reader's real task; second read the whole page aloud for natural human prose tone; third inspect full-viewport `1440px` and `375px` visual composition and spacing; only after those three macro pillars hold, polish local punctuation or line spacing. If an existing page is organized around an old feature inventory, an outdated default, or a source-file tour table (such as component READMEs listing internal `.py` filenames), redesign it from a blank sheet rather than clearing bold markers or patching one paragraph in place. Never treat a passing lint or site-build check as proof that the prose reads well: authors write style checks that pass easily while leaving stiff, uninformative copy intact. Handle lint, hygiene, and site-build checks silently as zero-score prerequisites and never boast pass counts or green check badges in PRs or reports.

When an existing sentence has accumulated parenthetical caveats or no longer matches current behavior, delete the old sentence and write two or three plain sentences from scratch, then trace every linked sibling page (`README*.md`, `docs/guide*.md`, `docs/cli*.md`, `docs/workflows*.md`, component READMEs, and `tasks/`) so examples and defaults never contradict each other across pages.

## Give each page one job

Readers rarely read technical documentation from cover to cover. They jump straight into a page from search or a deep link with one question in mind: running a first demo, finishing a task, looking up a flag, or extending the system.

Mixing those modes on the same page breaks concentration. Keep each fact in its single owning page and link from sibling pages instead of repeating flag tables or edge cases:

| File | Reader goal | What belongs here | What stays out |
| --- | --- | --- | --- |
| `README*.md` | First run | One-sentence positioning, one path from install to launch and stop, and a brief architecture overview | Internal filenames (`.workflow-switch`, `.j2`), private classes, and fallback matrices |
| `docs/guide*.md` | Task recipes | Goal-oriented steps for writing tasks, signing in to backends, steering a team, and reading `Work progress` and `report.md` | Full flag reference tables and internal no-op skip branches |
| `docs/cli*.md` | Lookup dictionary | Exact command syntax, flags, defaults, exit codes, and session directory layout | Multi-step tutorials or historical background inside parameter cells |
| `docs/workflows*.md` | Custom workflows | Mental model of workflow execution, built-in package map, one runnable custom workflow, and short code blocks for public hooks | Built-in workflow internal role tables, private step classes, and prose lists of hook names |
| `workflows/**/README.md` | Built-in workflow | Self-contained overview, launch command, role boundaries, and domain hooks next to each `workflow.py` | Duplicated global CLI flag tables or contributor rules |
| `tasks/**/*.md` | Runnable tasks | Optimization goal, evaluation commands, fixed constraints, hardware budget, and team size | Built-in defaults, internal JSON keys, and rules already covered by built-in prompts |
| `CONTRIBUTING*.md` and contributor guides | Project standards | Local setup, code and prose style guides, review passes, and CI/CD pipelines | End-user quickstarts duplicated from `README` or internal bugfix diaries |

Start every page with one or two sentences stating what the reader can do there and where prerequisites live. Keep headings concrete: `scripts/build_site.py` turns every second- and third-level heading into a table-of-contents entry and `Cmd+K` search title. Use verb phrases for actions (`Resume a session`) and noun phrases for reference sections (`Session directory layout`), without links inside headings.

## Mental model first, then action and feedback

Dropping a 60-line file or a table of unfamiliar terms on readers without context forces them to guess how the pieces fit together. Before a multi-part tutorial or subsystem guide, give a two-to-four-sentence mental model (or a three-line ASCII flow) showing who owns what and how data moves. Once the mental shelves exist, every line of code slots into place.

Inside procedural steps, match the order in which a person decides and acts:

1. Context or goal first: Put the condition, location, or goal before the action (`In a running session, press Ctrl+B then q to detach`). Readers outside that situation can skip straight ahead without running the wrong command.
2. Direct command introduction: Introduce snippets by what they accomplish (`List local sessions:`) rather than filler (`Run the following command:`).
3. Expected feedback right after: Follow key commands with sample output in a `text` block or one sentence describing what changes on screen or on disk.
4. Default path upfront: Show the standard workflow first and tuck secondary setups (`pip`, editable builds, proxies, manual handoffs) into `<details>` folds.

## Let prose and code do different jobs

Natural language and code blocks serve complementary roles:

- Prose: explains intent, causality, ownership, and lifetimes, such as when to use an interface, why two directories have different cleanup rules, and what boundary condition changes the user's next move. Keep at most one or two backticked entry symbols in a prose sentence as landmarks.
- Code blocks, ASCII flows, and tables: carry exact syntax and multi-symbol details. Whenever you need to show three or more overridable attributes, imports, or method hooks, write a 6-to-10-line commented code block instead of packing gray inline-code pills into a sentence.

Avoid turning whole pages into walls of long `- Lead: four-line paragraph` bullets. When every bullet runs fifty words across three clauses, everything looks equally urgent and the eye cannot scan. Keep list items crisp, and promote multi-sentence explanations with commands into `###` subsections with short paragraphs.

## Sentence rhythm and plain English

Good technical prose sounds like an experienced engineer explaining how the system works to a colleague: clear, direct, and unhurried.

Put the real actor ("you", "ForeRSI", `Explorer`, `forersi resume`) in the subject position paired with an ordinary verb ("runs", "checks", "keeps", "deletes", "rolls back"). Start sentences with familiar context from the previous sentence and place new information at the end. When ideas connect by cause and effect, you rarely need mechanical transitions like "Furthermore", "Additionally", or "It is worth noting that".

Read edited paragraphs out loud. If a sentence makes you run out of breath or uses stiff brochure phrasing you would never say to a teammate, rewrite it in plain words:

- Use ordinary verbs: prefer "is", "has", "uses", "starts", and "writes" over "serves as", "functions as", "boasts", "leverages", "orchestrates", or "encapsulates".
- Stop when the fact lands: cut trailing "-ing" commentary (", ensuring seamless collaboration"), fake contrasts ("not X, but Y"; "not only ... but also ..."), empty intensifiers ("seamless", "robust", "crucial", "pivotal"), insider buzzwords ("yardstick", "lever", "flywheel", "empower"), and pressure or politeness filler ("simply", "just", "easily", "obviously", "please").
- Conciseness is not compression: remove empty filler and outdated chronological logs, but never flatten active mechanisms, boundary conditions, or tutorial walkthroughs into telegraphic bullet fragments. Explain how parts interact and why edge cases behave the way they do in full, natural sentences.
- Keep terms consistent: anchor ForeRSI terms (`ExplorationPool`, `Watchdog`, `--reference`) to a concrete directory, command, or role on first mention, and use the exact same name afterward instead of rotating synonyms.
- Keep punctuation clean: do not use em-dashes or double hyphens as mid-sentence breaks, decorative arrows in prose, or chained middle dots.

### Before and after examples

Unpacking stacked pull-request parentheticals into clear causal sentences:

```text
Before:
When a model hits its quota (402 or subscription cap), slots fail over to
sibling models (or standby models configured with quota: 0), or pause cleanly
until reset if --auto-resume-on-quota-reset (also toggleable in the Accounts
modal or constraints.auto_resume_on_quota_reset, plus SIGKILL/OOM host
recovery) is enabled.

After:
When a model hits its quota limit, ForeRSI moves active slots to another
configured model for that role. If every model for a required role is
exhausted, the session pauses and saves its checkpoint. Enable
`--auto-resume-on-quota-reset` or turn on auto-resume in the Accounts panel
to continue automatically once the provider window resets.
```

Focusing on what the user runs and sees rather than internal skip checks:

```text
Before:
Opening the panel queries installed and logged-in backends. Completed child
sessions also display quota when the local root session is running or
resumable. Completed root sessions, SSH mirrors, and copied folders whose
host or path differs from recorded metadata skip local queries. The system
does not poll in the background and does not write quota balances into
usage.json.

After:
In a running or resumable local session, press `b` to view remaining account
quota and reset times for each signed-in backend. Results are cached locally
for 5 minutes; click Refresh or switch accounts to query again immediately.
```

Replacing inline-code symbol dumps with one concept sentence and a short code block:

```text
Before:
Import `TaskDefaultWorkflow` from `forersi` to reuse parallel exploration
while customizing `agent_roles`, `effective_team_roles`, `extra_role_tools`,
`prompts_dirs`, `knowledge`, `knowledge_dirs`, `extra_prompt_context()`, or
submission hooks (`validate_direction_submission`, ...).

After:
Subclass `TaskDefaultWorkflow` to reuse parallel exploration and blind
verification while layering domain prompts and knowledge packages:

class KernelTaskWorkflow(TaskDefaultWorkflow):
    workflow_name = "task-kernel"
    knowledge = ("general", "kernel-tuning")
    prompts_dirs = (PACKAGE_DIR / "prompts", *TaskDefaultWorkflow.prompts_dirs)
    knowledge_dirs = (
        PACKAGE_DIR / "knowledge",
        *TaskDefaultWorkflow.knowledge_dirs,
    )
```

## Site renderer and repository conventions

`scripts/build_site.py`, `site/docs-assets/docs.js`, and `scripts/verify_local.py` enforce these formatting contracts directly:

- Pure click-to-copy `bash` blocks: clicking Copy copies the code text verbatim. Omit `$ ` prompts and bracketed syntax placeholders from runnable `bash` blocks; use `text` blocks for command synopses and sample output.
- No bold markers: use headings, code spans, tables, and list leads for visual hierarchy without double-asterisk or double-underscore bold markup.
- Four-space nested lists: Python-Markdown uses `tab_length=4`, so indent child list items by 4 spaces and keep child bullets contiguous with their parent item.
- Column-zero `<details>` folds: place collapsible tags and `<summary>` headers at column 0 outside code fences, with blank lines around inner Markdown blocks.
- Numbers and units: use ASCII digits with one space before unit symbols (such as "64 MB" or "5 minutes") except `%`, and write decreases as percentages ("latency drops by 35%").
- Headers and bilingual pairs: start `docs/*.md` files with the 4-line Apache-2.0 SPDX HTML comment header. Keep paired `*.md` and `*_zh.md` files synchronized across root guides, `docs/`, and task templates with top language links.
- Knowledge card references and inline citations: in 9-section `knowledge/` articles, format Section 9 (`## References`) as hyphenated numbered list bullets `- [1] ...`, `- [2] ...` rather than line-start `[1]: https://...` definitions (which CommonMark hides from rendered output). Attach full provenance and a clickable `https://...` Markdown link to every public paper (`[arXiv:XXXX.XXXXX](https://arxiv.org/abs/XXXX.XXXXX)` or `[DOI](https://doi.org/...)`), open-source file (`[org/repo@commit (path/to/file.py)](https://github.com/org/repo/blob/commit/path/to/file.py)`), or official manual (citing exact repo name, commit, relative path, and symbol without a URL only for non-public internal repositories, and never leaving bare unlinked `arXiv:...` code spans or local `cache/` paths), and cite `[1]` or `[1, 2]` naturally in body prose wherever a specific formula, baseline figure, upstream code mechanism, or failure case from `References` is used.

## Verify before committing

Read every modified page from top to bottom outside `git diff` and walk through the full newcomer path across linked pages so nothing relies on clearing surface style checks over a still-broken structure. Then run both hygiene and static-site checks:

```bash
uv run --no-sync python scripts/verify_local.py --hygiene-only
uv run --isolated --no-project --with markdown \
  python scripts/build_site.py --out tmp/forersi-site-check
rm -rf tmp/forersi-site-check
```
