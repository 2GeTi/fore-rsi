<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Knowledge Packages

English | [简体中文](README_zh.md)

ForeRSI stores reusable domain knowledge under `knowledge/` and Git-ignored `local/knowledge/`. Passing `--knowledge` snapshots mounted packages or topic slices into `<session>/runtime/knowledge/`, while `sidecar-knowledge-live` writes single-session findings to `<output-dir>/<session>/knowledge/`.

Every article separates measured provenance (Section 5) from parameterized mechanisms (Sections 3 and 4) and applicability bounds (Sections 2 and 6). Agents treat cards as falsifiable hypotheses, check local parameters with fast probes, and report counter-evidence so `knowledge-1` fixes or removes disproved cards.

## Public and private locations

ForeRSI checks five locations in priority order when resolving `--knowledge`, workflow defaults, or dynamic `Coordinator` requests:

1. Explicit filesystem path (`./my-kb` or `/abs/path/to/my-kb`)
2. Repository private packages under `local/knowledge/<pkg>/` (Git-ignored; overrides a public package when `index.md` exists, or overlays private companion files when `index.md` is omitted)
3. Repository public packages under `knowledge/<pkg>/`
4. User-level private packages under `~/.config/forersi/knowledge/<pkg>/` (or `%APPDATA%\forersi\knowledge` on Windows)
5. Built-in packages bundled with ForeRSI under `knowledge/<pkg>/` (installed into `share/forersi/knowledge/`)

When authoring persistent packages with `sidecar-knowledge-distill` or `sidecar-knowledge-survey`, pass `submit_task(output_dir=...)` to write into any writable location above or into session `knowledge/`.

## Recursive nine-section Markdown layout

Knowledge packages and session trees use pure Markdown without YAML frontmatter or OS symlinks, which break across `--ssh` mirrors and workspace cleanup. Each tree organizes cards at any topic depth with compact per-directory `index.md` files and optional `<slug>/` companion folders:

```text
knowledge/inference/
├── index.md
└── kernel-design/
    ├── index.md
    ├── wgmma-register-bounds.md
    └── wgmma-register-bounds/
        ├── code_refs.md
        └── verify_probe.py

local/knowledge/inference/
└── kernel-design/
    └── wgmma-register-bounds/
        ├── local_code_refs.md
        └── cluster_probe.py
```

Every article begins with `# Propositional Title` on line 1, followed by a one-to-two-sentence plain summary before the first `##` heading. `rebuild_knowledge_index()` extracts that summary to maintain per-directory `index.md` files automatically.

Below the summary, each article contains nine ordered level-2 sections in one uniform language (English or Simplified Chinese):

| Order | English heading | Chinese heading | Required content |
| --- | --- | --- | --- |
| 1 | `## Motivation` | `## 动机` | Concrete bottleneck or failure mode and why standard defaults fall short |
| 2 | `## Applicability` | `## 适用场景` | Universal invariant core, parameters needing fast probe recalibration, and vendor-specific limits |
| 3 | `## Principles and Analysis` | `## 原理与分析` | Mental model first, followed by host-parameterized invariants, equations, or complexity bounds |
| 4 | `## Method and Implementation` | `## 方法与实现` | Architectural boundaries, invariants, and a concise core skeleton linking `code_refs.md` and probes in `./<slug>/` |
| 5 | `## Experimental Setup` | `## 实验环境与任务设定` | Measured empirical provenance (task, load, scale, exact hardware and software versions, strong baseline) |
| 6 | `## Results and Boundaries` | `## 效果与边界` | Measured net gains over strong baselines, recalibration rules, and explicit breakdown boundaries |
| 7 | `## Pitfalls and Troubleshooting` | `## 常见坑与排查` | Silent failure modes, diagnostic signals, and concrete fixes |
| 8 | `## Related Work` | `## 相关工作与知识关联` | External alternatives plus live relative links (`../<category>/<slug>.md`) across the package |
| 9 | `## References` | `## 参考资料` | Hyphenated `- [1] ...` numbered list with provenance and clickable `https://...` links paired with `[1]` body citations |

Keep `<slug>.md` focused on concepts rather than multi-hundred-line source dumps. Store source coordinates in `code_refs.md` and optional probes under 15 seconds (such as `verify_probe.py`, up to 2 MiB per file) inside `./<slug>/`.

In the `Work progress` Knowledge tab, opening a card displays its nine-section article first while companion files stay collapsed to clickable single-line headers showing origin, line count, and byte size.

### Visibility and overlay layouts

The same `<slug>.md` and `<slug>/` layout covers five visibility scenarios without duplicating public cards or leaking private paths:

| Scenario | Card and companion locations | Provenance and validation rules |
| --- | --- | --- |
| Public card + public companions | `knowledge/<pkg>/<dir/...>/<slug>{.md,/}` | `code_refs.md` cites pinned upstream commits, relative paths, and symbols; public scripts carry Apache-2.0 headers; validator rejects machine-local paths |
| Private card + private companions | `local/knowledge/<pkg>/<dir/...>/<slug>{.md,/}` | Protected by `.gitignore`; `code_refs.md` and Section 9 accept local or private repo paths, digests, and symbols without public URLs |
| Private card + public references | `local/knowledge/<pkg>/<dir/...>/<slug>.md` | Cites pinned upstream `https://...` commits or records `knowledge/<public_pkg>/...` coordinates in `code_refs.md` without copying public code |
| Public card + local private overlay | `knowledge/<pkg>/<dir/...>/<slug>.md` + `local/knowledge/<pkg>/<dir/...>/<slug>/` | Add `local_code_refs.md` or local probes without creating `index.md` or forking `<slug>.md`; merged into `runtime/knowledge/` while keeping Git clean |
| In-session live knowledge | `<session>/knowledge/<dir/...>/<slug>{.md,/}` | `sidecar-knowledge-live` records workspace-relative coordinates, symbols, and digests in `code_refs.md`; `sidecar-knowledge-distill` aligns to the target scope |

### Validation and publishing

`validate_knowledge_tree` and `validate_companion_overlay_tree` verify path safety, reject symlinks and unindexed files, check intra-package relative links, and confirm every companion or overlay folder matches an indexed card.

During live, distill, and survey turns, `submit_knowledge_turn` edits inside a private draft workspace, cleans bytecode, rebuilds affected recursive `index.md` files, verifies touched paths and links, and publishes atomically. `Watchdog` spot-checks published cards asynchronously against primary evidence.

## Mount packages and subtopic slices

Mount whole packages or `<pkg>/<category>` subtopic slices from the command line with repeatable `--knowledge` flags:

```bash
forersi --session sglang-opt \
  --workflow task-inference \
  --task tasks/inference/sglang-throughput.md \
  --knowledge inference/kernel-design \
  --knowledge ./project-kb
```

Declare default packages and lookup directories on a custom `BaseWorkflow` subclass:

```python
class CustomServingWorkflow(TaskDefaultWorkflow):
    workflow_name = "task-custom-serving"
    knowledge = ("general", "inference/kernel-design")
    knowledge_dirs = (PACKAGE_DIR / "knowledge", *TaskDefaultWorkflow.knowledge_dirs)
```

Active sessions snapshot mounted packages into `<session>/runtime/knowledge/` alongside `manifest.json`. Leaving `AgentAllocation.knowledge` empty exposes all mounted indexes plus `<session>/knowledge/`, while listing slices narrows that seat's briefing (blind `Checker` stays unmounted).

## Built-in domain knowledge packages

ForeRSI ships 57 nine-section articles across four domain packages under `knowledge/`, each paired with a runnable `verify_probe.py` script that runs in under 15 seconds:

| Package | Articles / probes | Mounted by default on | Focus |
| --- | --- | --- | --- |
| `general` | 18 / 18 | `task-default`, `task-inference` (`general/research-and-learning` on `sidecar-knowledge-*`) | Research meta-knowledge, falsifiable priors and fast probes, single-owner deep modules, structured concurrency, leakage-free validation, plain technical prose, and explanatory media |
| `inference` | 19 / 19 | `task-inference` | Binding-radius hot reload, CUDA Graph bucketing, absorbed and sparse MLA with slot-0 guards, chunked linear attention, MoE overlap, block quantization, KV prefetch, speculative decoding, PD disaggregation, and KL parity gates |
| `quantum` | 14 / 14 | Mount on demand (`--knowledge quantum`) | ZX-calculus phase teleportation, Cartan KAK and Quantum Shannon synthesis, SABRE routing, e-graph `T`-count reduction, temporary-AND adders, catalytic phase gradients, SelectSwap QROAM, and coherent syndrome decoding |
| `workflows` | 6 / 6 | `rsi-default`, `forersi-maintain` | Candidate workflow packaging, hook delegation and fast rollback, live overlay vs relaunch boundaries, seat formations, adaptive evaluation ladders, and stepping-stone banking with Watchdog circuit breakers |
