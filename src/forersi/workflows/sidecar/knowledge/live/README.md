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
  --task path/to/task.md
```

Omit `--task` to describe curation priorities directly in Coordinator chat.

## How it works

`knowledge-1` is the sole writer for `<session>/knowledge/` and rotates cleanly at the repository-wide two-compaction 55% context watermark. It sleeps at zero token cost until an event wakes it:

```text
Wake (`#0` baseline ready | periodic timer with new progress | teammate or Watchdog message)
  --> inspect raw workspaces, `artifacts/`, transcripts, and `cache/` before `record.md`
  --> edit private `runtime/workflow/draft/` (merge, revise, or retire cards first)
  --> `submit_knowledge_turn` updates recursive `index.md`, checks links, and publishes atomically
```

1. Opening pass after `#0` settles: Once baseline `#0` produces results, `knowledge-1` inspects its code and `artifacts/`, fetches external primary sources into shared cache, and publishes 1 to 3 high-value cards.
2. Split wake cadence and stagnation scouting: Afterward, `knowledge-1` batches new `mature` and `reference` settlements by `knowledge_curation_interval` or the gentle periodic timer (never waking on every unbounded single settlement), while waking immediately on card disproofs or direct messages from teammates, `Watchdog`, or `Coordinator`. When only `retired` nodes accumulate, it stays asleep until both a meaningful batch and cooldown elapse, then wakes primarily to scout orthogonal external paradigms rather than cataloging retirements. When it finds a strong external technique or shared pitfall, it sends a brief 1-to-1 tip to the relevant explorer.
3. Write-time cleanup and standalone causal cards: Each turn keeps cards readable with zero session context (starting Section 1 with task and metric background), prioritizes verified positive mechanisms and reusable patterns, merges overlapping cards, overwrites `code_refs.md` in place, deletes outdated or disproved articles, and states causes and operating premises plainly instead of issuing bans. Optional `<slug>/` companion folders hold long code examples or coordinates.
