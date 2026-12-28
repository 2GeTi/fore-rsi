<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `sidecar-knowledge-live`

`sidecar-knowledge-live` runs asynchronously in the background during an active task, workflow-evolution, or infrastructure-maintenance session to curate `<session>/knowledge/` and scout uncovered technical blind spots without blocking `Explorer` implementation turns or claiming `Experimenter` hardware leases. It can also monitor a read-only `--reference` session standalone.

## Dual-duty non-blocking loop

When `constraints.knowledge_curation_interval` is omitted (`null`) or positive and `Knowledge` or donor quota is active, the host workflow initializes `subworkflows/sidecar-knowledge-live/` at zero tokens as soon as the task is published. When omitted, `ProportionalPacingSnapshot` scales the curation batch stride smoothly with task horizon and concurrency (`2..max(6, explorer_slots)`) and bounds proactive scouting scope (`1..3` cards) and spend share so short and medium runs still run lean post-`#0` blind-spot scouting and empirical curation without crowding out execution workers. `knowledge-1` mounts `general/research-and-learning` meta-knowledge plus any parent domain knowledge packages read-only, resting at zero tokens in the sidebar until a bounded event wakes it:

```text
Event wake (post-`#0` opening scout | settled batch | impasse / probe-disproof streak | `knowledge_scout_focus`)
  --> unified `curate_live_turn` (snapshot -> `knowledge-1` + `<15s` prechecks -> blind `Checker` probe + review)
  --> advance `processed_node_ids` on approval, latch `scouted_trigger_signatures`, & refresh `frontier_brief.md`
```

1. Empirical curation and write-time belief revision: Once unsettled empirical nodes reach `knowledge_curation_interval` (or on an explicit flush or normal session closeout, skipping immediately if the parent exits on budget, quota, or operator stop), `knowledge-1` inspects trajectories across all roles, complete owning codebase modules, official framework docs, and raw `artifacts/`. It factors verified mechanisms into pure-cognitive atomic nine-section `<category>/<slug>.md` cards (storing source coordinates in `code_refs.md` and optional 15-second `verify_probe.py` probes in the sibling companion folder without OS symlinks) and edits or deletes disproved cards in place at write time while repairing `../<category>/<slug>.md` links. Attached runs write to `<parent_session>/knowledge/`, whereas standalone runs write to their own session knowledge folder or an explicit `output_dir` package so `--reference` directories stay read-only.
2. Bounded proactive blind-spot scouting: Without polling in a background loop, `sidecar-knowledge-live` launches one bounded post-`#0` opening scout once `#0`, `shared/target_profile.md`, and `shared/reference_landmarks.json` have settled (staying dormant when remaining horizon cannot amortize a candidate wave, on self-contained tasks with `no_external_benchmarks=True`, or on already-progressed `--resume` sessions). Additional scouting wakes fire when `ExplorationPool` hits a stagnation, local-probe disproof, or zero-external-source streak, or when `Watchdog` or `Coordinator` passes `knowledge_scout_focus` (routed from outer `rsi-default` into `<inner_session>/knowledge/`). On each scouting wake, `knowledge-1` pinpoints the top one to three uncovered bottlenecks proportional to remaining capacity, pulls shallow-cloned reference repositories, genuine full-text papers (never abstract-only `/abs/` HTML stubs), and tutorials into `SharedCache`, runs an exit-0 `verify_probe.py` probe under 15 seconds (`python3 -B`), and notes in Sections 5 and 6 that the card awaits full session benchmark evaluation while `sidecar-checker` executes verification probe scripts before approving.

Setting `knowledge_curation_interval` to 0 explicitly opts out of automatic batch curation and automatic opening or stagnation scouting wakes (reclaiming any unused subworkflow directory at zero background overhead) while still waking immediately for in-place repair whenever an unprocessed settled node disproves an existing knowledge card (`is_disproved=True`, including during closeout tail flush) and keeping explicit `flush_knowledge_curation` and `knowledge_scout_focus` requests available while `Knowledge` or donor quota is active; setting `Knowledge` role quota explicitly to 0 disables both automatic and manual passes. Automatic scouting also stays dormant at zero tokens when network reachability is `offline`. Calling `submit_knowledge_turn` rebuilds `index.md` in under 1 ms and runs deterministic pre-checks (zero `__pycache__` or `.pyc` residue, nine-section structure, relative links, Section-9 `[k]` citation bounds, and touched `verify_probe.py` scripts under `python3 -B` in under 15 seconds) before single-owner `sidecar-checker` blind verification on substantive file additions, edits, or deletions. Approved turns advance `processed_node_ids` and refresh `<session>/knowledge/index.md` plus `explorations/frontier_brief.md` immediately; rejected turns roll back from memory in under 1 ms while still latching trigger signatures so failed scouts never retry in a loop.

## Standalone launch

```bash
forersi run --workflow sidecar-knowledge-live \
  --reference my-task-run \
  --task "Curate verified empirical breakthroughs and scout uncovered bottlenecks for my-task-run"
```
