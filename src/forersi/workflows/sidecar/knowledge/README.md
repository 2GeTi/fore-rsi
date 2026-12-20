<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `sidecar-knowledge`

`SidecarKnowledgeWorkflow` (`--workflow sidecar-knowledge`) turns papers, upstream repositories, and empirical findings from prior sessions into verified `knowledge_base/` articles.

## Run it

Pass `--reference` to distill lessons from a finished or running session, or omit `--reference` for standalone literature and codebase curation:

```bash
forersi --session inference-kb \
  --workflow sidecar-knowledge \
  --reference sglang-round1
```

## How curation works

Node `#0` snapshots an existing workflow `knowledge_base/` (or initializes clean `knowledge/index.md` and `meta-knowledge/index.md` indices). Each subsequent node tackles one focused topic in an isolated workspace: `Curator` reads primary code, papers, and `--reference` artifacts, records baseline assumptions and applicability boundaries, and prunes overlapping or outdated notes.

Every batch goes through a fresh blind `Checker` before approved articles sync into `<session>/knowledge_base/`.
