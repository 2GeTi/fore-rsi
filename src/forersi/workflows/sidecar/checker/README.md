<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `sidecar-checker`

`SidecarCheckerWorkflow` (`--workflow sidecar-checker`) runs fresh-context cross-family blind verification over `--reference` adoptions, candidate promotions, breakthrough knowledge notes, and whole-task stop conditions.

## Package layout

- `workflow.py`: `SidecarCheckerWorkflow` supporting resident attached reviews and standalone `--reference <session>` verification.
- `attach.py`: `AttachedCheckerSidecar` concurrent cross-family `Checker` pool, isolated verification checkouts, and rubber-stamp drift detection.
- `checker.py`: `CheckerAgent`, `Zero-Prose Telemetry Header` prompt assembly, `KnowledgeNoteProposal` co-verification, and `premise_or_bloat` vs `prose_only` verdict schemas.
- `checkpoint.py` and `prompts/`: durable checkpointing and overridable Jinja2 templates.

## Standalone usage

```bash
forersi --session verify-round1 \
  --workflow sidecar-checker \
  --reference sglang-round1
```
