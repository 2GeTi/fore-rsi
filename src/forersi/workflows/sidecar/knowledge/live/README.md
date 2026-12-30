<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `sidecar-knowledge-live`

`sidecar-knowledge-live` runs asynchronously in the background during an active task, workflow-evolution, or infrastructure-maintenance session to maintain `<session>/knowledge/` as a living wiki and scout uncovered external blind spots without blocking `Explorer` or `Experimenter`. It can also monitor a read-only `--reference` session standalone.

## Non-blocking living-wiki loop

`knowledge-1` is the sole writer for `<session>/knowledge/` and shares the repository-wide two-compaction 55% lossless rotation policy via `rotate_lead_if_needed`. It rests at zero tokens until one of three simple wakeups occurs:

```text
Wake (`#0` baseline results ready | gentle periodic timer with new progress | direct teammate/Watchdog message)
  --> inspect primary workspaces/`artifacts/`/transcripts/`cache/` FIRST (author `record.md` last)
  --> edit private `runtime/workflow/draft/` (merge/rewrite/retire first, overwrite `code_refs.md` in place)
  --> `submit_knowledge_turn` incrementally rebuilds recursive ancestor `index.md` files, checks dirty path/link safety,
      and publishes atomically into `<session>/knowledge/` (zero full-tree recopies, zero dirty reads)
```

1. Opening pioneer turn after `#0` settles: Once `#0` produces baseline results, `knowledge-1` wakes asynchronously to inspect `#0`'s real bottlenecks in code and `artifacts/`, actively search external primary sources (official docs, cloned repos, full-text papers, post-mortems) into `SharedCache`, and publish 1 to 3 high-leverage cards.
2. Gentle periodic maintenance and direct colleague collaboration: Afterward, `knowledge-1` wakes on a gentle timer when new nodes settle or immediately whenever a teammate, `Watchdog`, or `Coordinator` sends a message. When it uncovers a high-leverage external technique or shared pitfall, it sends a brief 1-to-1 `send_team_message(scope="member", target="<workgroup>/<member>")` tip directly to the relevant explorer.
3. Write-time subtraction and conditioned boundaries: Every turn prioritizes merging overlapping cards, overwriting `code_refs.md` in place (never appending), deleting outdated or disproved cards, and writing failure boundaries strictly as conditioned hypotheses under exact premises (never permanent dead walls). `<category>/<slug>/` companion folders are optional for real long code examples or `code_refs.md`.

## Standalone launch

```bash
forersi run --workflow sidecar-knowledge-live \
  --reference my-task-run \
  --task "Curate verified empirical breakthroughs and scout uncovered bottlenecks for my-task-run"
```
