<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `sidecar-knowledge`

`SidecarKnowledgeWorkflow` (`--workflow sidecar-knowledge`) distills upstream repositories, full-text papers, and empirical findings from prior sessions into clean, deduplicated `knowledge_base/` articles. Baseline `#0` snapshots an existing knowledge tree (or initializes empty indices), `Curator` tackles focused thematic batches in isolated workspaces using built-in primary-source retrieval tools while pruning stale or overlapping notes, and a fresh cross-family blind `Checker` verifies signal-to-noise and evidence before syncing approved batches. Pass `--reference` to consolidate past runs, or omit it for standalone literature and codebase curation.

## Run it

```bash
forersi --session inference-kb \
  --workflow sidecar-knowledge \
  --reference sglang-round1
```

## Package layout

| Path | Responsibility |
| --- | --- |
| `workflow.py` | `SidecarKnowledgeWorkflow` entry point, optional `--reference` auto-binding under `run_subworkflow`, and external sync-directory access |
| `curation_loop.py` | Continuous `Curator` batch authoring loop, deterministic knowledge-tree validation, and fresh blind `Checker` promotion |
| `tools.py` | `Coordinator`, `Curator`, and `Checker` agent definitions, batch creation MCP tool, and typed submission validators |
| `checkpoint.py` | Durable checkpoint model tracking active batch IDs and optional external sync target paths |
| `prompts/` | Jinja2 templates for primary-source curation, deduplication, and blind knowledge review |
