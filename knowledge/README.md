<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Knowledge Packages

English | [简体中文](README_zh.md)

ForeRSI stores reusable domain knowledge packages under `knowledge/` and Git-ignored `local/knowledge/`. Passing `--knowledge` snapshots mounted packages or `<pkg>/<category>` subtopic slices into `<session>/runtime/knowledge/`. During a live run, `sidecar-knowledge-live` drafts newly verified empirical findings and bounded primary-source blind-spot scouts inside private `staging_knowledge/`, labeling unbenchmarked or pre-baseline scouted cards explicitly in Sections 5 and 6 until measured on the full benchmark. Approved cards publish atomically to `<output-dir>/<session>/knowledge/` via `mirror_knowledge_tree()`, physically pruning superseded `<category>/<slug>.md` copies, companion folders, and index entries from `<session>/runtime/knowledge/<pkg>/` (recording `shadowed_cards` in `manifest.json`) while keeping reusable inputs separate from single-session outputs until you distill transferable lessons with `sidecar-knowledge-distill`.

Across `live`, `distill`, and `survey`, ForeRSI injects single-source task Python (`FORERSI_PROBE_PYTHON`), `PYTHONPATH`, and `LD_LIBRARY_PATH` into both `knowledge-1` and `checker-1` shells. Calling `submit_knowledge_turn` runs deterministic structural, relative-link, citation-range, bytecode-cleanup, and under-15-second `verify_probe.py` pre-checks and latches `staging_state.json` immediately. Unified `sidecar-checker` blind verification then approves a full batch or individual `approved_cards` (with one rework round and automatic delinking of deferred cross-references on partial publish) so live directories never see unreviewed drafts.

Every knowledge article separates bounded empirical provenance in Section 5 (recording the exact hardware, versions, and load where figures were measured) from parameterized cross-platform mechanisms in the title and Sections 3-4 plus three-tier applicability bounds in Sections 2 and 6 (universal invariant core, recalibrated hardware or scale parameters, and true vendor-specific quirks). Execution roles treat every article as a conditioned falsifiable hypothesis: they transfer cross-platform invariants across vendors and frameworks by plugging local parameters into a sub-15-second probe on current source code, re-probe prior dead ends whenever their blocking premise changes, and record counter-evidence so `Knowledge` (`knowledge-1`) updates or removes disproved articles in place.

## Public and private knowledge locations

ForeRSI checks five locations in priority order when resolving `--knowledge`, workflow defaults, or dynamic `Coordinator` requests:

1. Explicit filesystem directory path (`./my-kb` or `/abs/path/to/my-kb`)
2. Workspace or repository private packages under `local/knowledge/<pkg>/` (ignored by Git; overrides same-named public packages when `index.md` is present, or overlays private companion files onto public cards when `index.md` is omitted)
3. Workspace or repository public packages under `knowledge/<pkg>/`
4. User-level private packages under `~/.config/forersi/knowledge/<pkg>/` (or `%APPDATA%\forersi\knowledge` on Windows)
5. Packaged built-in knowledge packages bundled with ForeRSI under `knowledge/<pkg>/` (installed into `share/forersi/knowledge/`)

When authoring persistent packages through the distillation or survey sidecars, `Coordinator` passes the target scope explicitly via `submit_task(output_dir=...)` to write into any of the writable locations above or into session `knowledge/`.

## Flat nine-section Markdown layout and companion files

Each knowledge package and session knowledge tree uses one flat layout without YAML frontmatter or OS symlinks. Symbolic links pointing into `cache/repos/` or candidate workspaces break across `--ssh` mirrors, cache eviction, and workspace cleanup. Each tree places `index.md` at the root, pure-cognitive `<category>/<slug>.md` articles one level below, and optional companion folders beside each article for code coordinates and runnable probes:

```text
knowledge/inference/
├── index.md
└── kernels/
    ├── wgmma-register-bounds.md
    └── wgmma-register-bounds/
        ├── code_refs.md
        └── verify_probe.py

local/knowledge/inference/
└── kernels/
    └── wgmma-register-bounds/
        ├── local_code_refs.md
        └── cluster_probe.py
```

Every article begins with `# Propositional Title` on line 1, followed by a one-to-two-sentence plain summary before the first `##` heading. `rebuild_knowledge_index` extracts that opening summary in under 1 ms to regenerate `<root>/index.md` automatically. Below the summary, each article contains nine ordered level-2 sections in one uniform language (English or Simplified Chinese):

| Order | English heading | Chinese heading | Required content |
| --- | --- | --- | --- |
| 1 | `## Motivation` | `## 动机` | Concrete bottleneck or failure mode and why standard defaults fall short |
| 2 | `## Applicability` | `## 适用场景` | Three-tier scope: cross-platform/cross-framework invariant core, parameters requiring `< 15 s` probe recalibration across hardware or scales, and true vendor/version-specific constraints |
| 3 | `## Principles and Analysis` | `## 原理与分析` | Mental model first, followed by host-parameterized invariants, equations, or complexity bounds |
| 4 | `## Method and Implementation` | `## 方法与实现` | Architectural boundaries, hard invariants, and a concise 60-to-80-line host-parameterized core skeleton or compact mechanism, linking `code_refs.md` and companion scripts or `< 15 s` probes in `./<slug>/` |
| 5 | `## Experimental Setup` | `## 实验环境与任务设定` | Bounded empirical provenance where numbers were actually measured (task, load distribution, scale, exact hardware/software versions, strong baseline; zero unmeasured platform claims) |
| 6 | `## Results and Boundaries` | `## 效果与边界` | Measured net gains over strong baselines, cross-platform parameter recalibration rules, and explicit degradation or breakdown boundaries |
| 7 | `## Pitfalls and Troubleshooting` | `## 常见坑与排查` | Silent failure modes, diagnostic signals, and concrete fixes |
| 8 | `## Related Work` | `## 相关工作与知识关联` | External alternatives plus live relative links (`../<category>/<slug>.md`) across the package |
| 9 | `## References` | `## 参考资料` | Hyphenated `- [1] ...` numbered list with full provenance and clickable `https://...` links on public sources, paired with natural `[1]` inline citations in body prose |

Keep `<category>/<slug>.md` purely cognitive without stuffing multi-hundred-line source dumps or long file-path tables into the main article. Companion folders store standalone source coordinates in `code_refs.md` alongside optional probes under 15 seconds such as `verify_probe.py`, kernels, or test vectors up to 2 MiB per file when executable code adds real value rather than filler padding. In the `Work progress` Knowledge tab, opening a card displays its nine-section Markdown article first while keeping companion files collapsed to clickable single-line headers with origin, line count, and byte size, plus bottom collapse buttons on expanded files and cards.

### Five public, private, overlay, and session combinations

The same `<category>/<slug>.md` plus `<category>/<slug>/` layout covers all five code-visibility scenarios without duplicating public cards or leaking private paths:

| Scenario | Card and companion locations | Provenance and validation rules |
| --- | --- | --- |
| Public card + public companions | `knowledge/<pkg>/<cat>/<slug>{.md,/}` | `code_refs.md` cites pinned upstream commits, relative paths, and symbols; public scripts carry Apache-2.0 headers; validator rejects machine-local `/Users/...` or private paths |
| Private card + private companions | `local/knowledge/<pkg>/<cat>/<slug>{.md,/}` | Protected by `.gitignore`; `code_refs.md` and Section 9 accept structured local or private repo paths, digests, and symbols without public URLs |
| Private card + public references | `local/knowledge/<pkg>/<cat>/<slug>.md` | Cites pinned upstream `https://...` commits or records `knowledge/<public_pkg>/...` coordinates as inline-code repo paths in `code_refs.md` without copying public code |
| Public card + local private overlay | `knowledge/<pkg>/<cat>/<slug>.md` + `local/knowledge/<pkg>/<cat>/<slug>/` | Drop `local_code_refs.md` or local probes into `local/knowledge/<pkg>/<cat>/<slug>/` without creating `index.md` or forking `<slug>.md`; merged into `runtime/knowledge/` and labeled `local` while keeping Git 100% clean |
| In-session live knowledge | `<session>/knowledge/<cat>/<slug>{.md,/}` | `sidecar-knowledge-live` records workspace-relative coordinates, symbols, and commit or tree digests in `code_refs.md`; `sidecar-knowledge-distill` aligns to the target scope on graduation |

`validate_knowledge_tree` and `validate_companion_overlay_tree` verify the entire tree and any local companion overlay in under 3 ms and report all structural issues together in one pass. All nine sections must be non-empty, standalone inline `[k]` citations must fall within Section 9's numbered list (without false-rejecting array, tensor, or qubit index brackets), intra-package relative links must resolve to real non-symlink files on disk, and every companion or overlay folder must pair with an indexed `<slug>.md` article, while prose readability is guided positively and reviewed semantically by `sidecar-checker`. During knowledge submission turns, `verify_knowledge_turn_precheck` automatically cleans bytecode residue, parses companion Python syntax, resolves the task environment Python interpreter (`FORERSI_PROBE_PYTHON`, active virtual or Conda environment, or workspace `.venv`), and executes touched `verify_probe.py` scripts under `-B` once per content digest.

## Mount packages and subtopic slices

Mount whole packages or `<pkg>/<category>` subtopic slices from the command line with repeatable `--knowledge` flags:

```bash
forersi --session sglang-opt \
  --workflow task-inference \
  --task tasks/inference/sglang-throughput.md \
  --knowledge inference/kernel-design \
  --knowledge ./project-kb
```

Custom workflows declare default packages and lookup directories on their `BaseWorkflow` subclass, while the Coordinator can mount extra packages or assign focused slices per seat at runtime:

```python
class CustomServingWorkflow(TaskDefaultWorkflow):
    workflow_name = "task-custom-serving"
    knowledge = ("general", "inference/kernel-design")
    knowledge_dirs = (PACKAGE_DIR / "knowledge", *TaskDefaultWorkflow.knowledge_dirs)
```

Active sessions snapshot mounted packages into `<session>/runtime/knowledge/` alongside `manifest.json`. When a seat's `AgentAllocation.knowledge` list is empty, that seat sees all session-mounted package indexes plus `<session>/knowledge/`; listing specific packages or `<pkg>/<category>` slices narrows that seat's Turn-1 briefing and step views to only those assigned slices plus `<session>/knowledge/` (blind `Checker` reviews stay unmounted).

## Built-in domain knowledge packages

ForeRSI ships 57 nine-section knowledge articles across four domain-named packages under `knowledge/`, each paired with a runnable `verify_probe.py` script checked under 15 seconds (most completing in under 1 second):

| Package | Articles / probes | Mounted by default on | Focus |
| --- | --- | --- | --- |
| `general` | 18 / 18 | `task-default`, `task-inference` (`general/research-and-learning` on `sidecar-knowledge-*`) | Three-pillar meta-knowledge (conservation-law domain mastery and cross-disciplinary foraging, atomic mechanism synthesis and write-time belief revision, falsifiable priors and `< 15 s` severe probes), single-owner deep modules, structured concurrency, leakage-free validation, plain technical prose, and programmatic explanatory media |
| `inference` | 19 / 19 | `task-inference` | In-process binding-radius hot reload, CUDA Graph bucketing, absorbed and pooled sparse MLA with physical slot-0 guards, chunked WY linear attention and hybrid state bounds, MoE overlap with lock-free island mailboxes and symmetric EP guards, block quantization, KV prefetch, speculative decoding, PD disaggregation, and teacher-forced KL plus token-conservation gates |
| `quantum` | 14 / 14 | Mount on demand (`--knowledge quantum`) | ZX-calculus phase teleportation and Boyar-Peralta/PMH parity extraction, Cartan KAK and Quantum Shannon synthesis, SABRE and commutation-DAG routing, e-graph and phase-polynomial `T`-count reduction, temporary-AND MBUC and bipolar adders, catalytic phase gradients and piecewise minimax phasing, SelectSwap QROAM and 2√L measurement unlookup, and tower-field Karatsuba plus coherent syndrome decoding with in-place coset additive FFTs |
| `workflows` | 6 / 6 | `rsi-default`, `forersi-maintain` | Self-contained candidate workflow packaging, `WorkflowOverlay` hook delegation and `< 1 ms` fault rollback, live overlay versus stop-resume versus clean relaunch boundaries, off-node overhead and single-anchor seat formations, binding-radius hot-reload verification hygiene, adaptive evaluation ladders with affinity-clustered early-stop queues, and stepping-stone banking with Watchdog circuit breakers |
