<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `sidecar-knowledge-live`

`sidecar-knowledge-live` maintains `<session>/knowledge/` in the background during an active task, workflow-evolution, or maintenance session without blocking `Explorer` or `Experimenter`. You can also run it standalone against a read-only `--reference` session.

## Quick start

Monitor a saved or running session standalone:

```bash
forersi run --workflow sidecar-knowledge-live \
  --reference my-task-run \
  --task "Curate verified empirical breakthroughs and scout uncovered bottlenecks for my-task-run"
```

## How it works

`knowledge-1` is the sole writer for `<session>/knowledge/` and rotates cleanly at the repository-wide two-compaction 55% context watermark. It sleeps at zero token cost until an event wakes it:

```text
Wake (`#0` baseline ready | periodic timer with new progress | teammate or Watchdog message)
  --> inspect raw workspaces, `artifacts/`, transcripts, and `cache/` before `record.md`
  --> edit private `runtime/workflow/draft/` (merge, revise, or retire cards first)
  --> `submit_knowledge_turn` updates recursive `index.md`, checks links, and publishes atomically
```

1. Opening pass after `#0` settles: Once baseline `#0` produces results, `knowledge-1` inspects its code and `artifacts/`, fetches external primary sources into shared cache, and publishes 1 to 3 high-value cards.
2. Periodic maintenance and teammate tips: Afterward, `knowledge-1` wakes on a gentle timer when new nodes settle or immediately on messages from teammates, `Watchdog`, or `Coordinator`. When it finds a strong external technique or shared pitfall, it sends a brief 1-to-1 tip to the relevant explorer.
3. Write-time cleanup and conditioned boundaries: Each turn merges overlapping cards, overwrites `code_refs.md` in place, deletes outdated or disproved articles, and states failure boundaries as conditioned hypotheses. Optional `<slug>/` companion folders hold long code examples or coordinates.
