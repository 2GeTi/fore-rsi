<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `sidecar-knowledge-live`

`sidecar-knowledge-live` runs asynchronously in the background during an active task, workflow-evolution, or infrastructure-maintenance session to curate `<session>/knowledge/` and scout uncovered technical blind spots without blocking `Explorer` implementation turns or claiming `Experimenter` hardware leases. It can also monitor a read-only `--reference` session standalone.

## Dual-duty non-blocking loop

When `constraints.knowledge_curation_interval` is positive (scaling adaptively when unset to at least 6 settled empirical nodes or the active `Explorer` slot count while honoring explicit integer overrides) and `Knowledge` or donor quota is active, the host workflow initializes `subworkflows/sidecar-knowledge-live/` at zero tokens as soon as the task is published. `knowledge-1` mounts `general/research-and-learning` meta-knowledge plus any parent domain knowledge packages read-only, resting at zero tokens in the sidebar until a bounded event wakes it:

```text
Event wake (`target_profile.md` | settled batch | impasse streak | `knowledge_scout_focus`)
  --> unified `curate_live_turn` (snapshot -> `knowledge-1` + `<15s` prechecks -> blind `Checker`)
  --> advance `processed_node_ids` on approval, latch `scouted_trigger_signatures`, & refresh `frontier_brief.md`
```

1. Empirical curation and write-time belief revision: Once unsettled empirical nodes reach `knowledge_curation_interval` (or on an explicit flush or normal session closeout, skipping immediately if the parent exits on budget, quota, or operator stop), `knowledge-1` inspects trajectories across all roles, complete owning codebase modules, official framework docs, and raw `artifacts/`. It factors verified mechanisms into pure-cognitive atomic nine-section `<category>/<slug>.md` cards (storing source coordinates in `code_refs.md` and optional 15-second `verify_probe.py` probes in the sibling companion folder without OS symlinks) and edits or deletes disproved cards in place at write time while repairing `../<category>/<slug>.md` links. Attached runs write to `<parent_session>/knowledge/`, whereas standalone runs write to their own session knowledge folder or an explicit `output_dir` package so `--reference` directories stay read-only.
2. Bounded proactive blind-spot scouting: Without polling in a background loop, `sidecar-knowledge-live` wakes on deduplicated trigger signatures during live runs when a task session's `shared/target_profile.md` first lands with sparse session-established primary coverage (while respecting `no_external_benchmarks=True` on self-contained tasks), when `ExplorationPool` hits a layer-aligned stagnation or closed-door zero-external-source streak, or when `Watchdog` or `Coordinator` passes `knowledge_scout_focus` (routed persistently from outer `rsi-default` into managed `<inner_session>/knowledge/`). On a scouting wake, `knowledge-1` pulls full-text papers, official manuals, and shallow-cloned reference repositories into `SharedCache` for the top one or two uncovered bottlenecks, runs an exit-0 local `verify_probe.py` probe under 15 seconds (`python3 -B`), and discloses explicitly in Sections 5 and 6 that the card awaits full session benchmark confirmation.

Setting `knowledge_curation_interval` to 0 stops automatic batch and automatic scouting wakes (reclaiming any unused subworkflow directory) while keeping explicit `flush_knowledge_curation` and `knowledge_scout_focus` requests available while `Knowledge` or donor quota is active; setting `Knowledge` role quota explicitly to 0 disables both automatic and manual passes. Automatic scouting also stays dormant at zero tokens when network reachability is `offline`. Calling `submit_knowledge_turn` rebuilds `index.md` in under 1 ms and runs deterministic pre-checks (zero `__pycache__` or `.pyc` residue, nine-section structure, relative links, Section-9 `[k]` citation bounds, and touched `verify_probe.py` scripts under `python3 -B` in under 15 seconds) before single-owner `sidecar-checker` blind verification on substantive file additions, edits, or deletions. Approved turns advance `processed_node_ids` and refresh `<session>/knowledge/index.md` plus `explorations/frontier_brief.md` immediately; rejected turns roll back from memory in under 1 ms while still latching trigger signatures so failed scouts never retry in a loop.

## Standalone launch

```bash
forersi run --workflow sidecar-knowledge-live \
  --reference my-task-run \
  --task "Curate verified empirical breakthroughs and scout uncovered bottlenecks for my-task-run"
```
