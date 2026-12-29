<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `sidecar-knowledge-live`

`sidecar-knowledge-live` runs asynchronously in the background during an active task, workflow-evolution, or maintenance session to curate `<session>/knowledge/` and scout uncovered technical blind spots without blocking `Explorer` coding turns or claiming `Experimenter` hardware leases. It can also monitor a read-only `--reference` session standalone.

## Dual-duty non-blocking loop

When `knowledge_curation_interval` is omitted (`null`) or positive and `Knowledge` (or donor) quota is active, the host initializes `subworkflows/sidecar-knowledge-live/` at zero tokens once the task is published. When omitted, `ProportionalPacingSnapshot` scales the curation batch stride smoothly with task horizon and concurrency (`2` to `max(6, explorer_slots)`) and bounds scouting scope (1 to 3 cards) so short and medium runs still get lean scouting and curation without crowding out execution workers. `knowledge-1` mounts `general/research-and-learning` plus any parent domain packages read-only and sleeps at zero tokens until an event wakes it:

```text
Event wake (opening source/profile readiness | settled batch or disproof | knowledge_scout_focus)
  --> curate_live_turn (seed private staging_knowledge/ -> knowledge-1 + optional <15 s probes -> latch pending_review)
  --> unified blind Checker review (whole-batch or per-card approved_cards + instant verdict persistence + 1 rework round)
  --> mirror_knowledge_tree() atomic publish -> advance processed_node_ids & refresh frontier_brief.md
  --> clean-boundary reset_conversation(preserve_heritage=False) every 3 turns or at >=30% context watermark
```

### Empirical curation and write-time belief revision

Once unsettled empirical nodes reach `knowledge_curation_interval` (or on an explicit flush or normal session closeout, skipping immediately when the parent exits on budget, quota, or operator stop), `knowledge-1` inspects trajectories across all roles, complete owning codebase modules, official framework docs, and raw `artifacts/`. It distills verified mechanisms into atomic nine-section `<category>/<slug>.md` articles (with `code_refs.md` and optional 15-second probes in the sibling folder) and edits or deletes disproved cards in place while repairing relative links. Attached runs write to `<parent_session>/knowledge/`; standalone runs write to their own session knowledge folder or an explicit `output_dir` so `--reference` directories stay read-only.

### Bounded proactive blind-spot scouting

Without background polling, `sidecar-knowledge-live` launches one bounded opening scout once `#0` settles (or earlier on long-evaluation sessions once `target_profile.md`, `reference_landmarks.json`, `#0`'s deterministic checkout, and runbook, cached corpus, or peer explorations are ready while `#0` evaluates). It stays dormant when remaining horizon cannot amortize a candidate wave, on self-contained tasks (`no_external_benchmarks=True`), on already-progressed resumed runs, or when network reachability is offline.

Additional scouts wake strictly on explicit `knowledge_scout_focus` requests from `Watchdog` or `Coordinator` (routed from outer `rsi-default` into `<inner_session>/knowledge/`), rather than automatic stagnation or closed-door counters bypassing `knowledge_curation_interval`. On each scouting wake, `knowledge-1` selects 1 to 3 uncovered bottlenecks, pulls cloned reference repos, full-text papers, and tutorials into `SharedCache`, attaches an optional exit-0 `verify_probe.py` probe under 15 seconds (`"$FORERSI_PROBE_PYTHON" -B` importing real task contracts wherever available) strictly when it offers genuine reuse value, and notes in Sections 5 and 6 that the card awaits full session benchmark evaluation.

### Opt-out and verification boundaries

Setting `knowledge_curation_interval` to 0 disables automatic batch curation and automatic opening scouts (reclaiming unused subworkflow directories) while keeping immediate in-place repair active whenever a settled node disproves an existing card (`is_disproved=True`, including during closeout tail flush) and keeping manual `flush_knowledge_curation` and `knowledge_scout_focus` requests available. Setting `Knowledge` role quota explicitly to 0 disables both automatic and manual passes.

`knowledge-1` edits strictly inside private `staging_knowledge/` with single-source task Python (`FORERSI_PROBE_PYTHON`, prioritizing non-baseline `mature` checkouts ahead of `#0`), `PYTHONPATH`, and `LD_LIBRARY_PATH` pre-injected symmetrically into `knowledge-1`, `checker-1`, and `Explorer` shells. Calling `submit_knowledge_turn` cleans `__pycache__` or `.pyc` residue, rebuilds staged `index.md` in under 1 ms, runs deterministic pre-checks (nine-section structure, relative links, Section-9 citation bounds, full-tree error aggregation, and any attached touched `verify_probe.py` scripts under `"$FORERSI_PROBE_PYTHON" -B` in under 15 seconds), and immediately latches `staging_state.json` (`pending_review`).

Single-owner `sidecar-checker` blind verification supports whole-batch or per-card `approved_cards` approval (enforcing the same deterministic integrity gate on both branches and persisting verdicts atomically in `staging_state.json` so resume never repeats a completed blind check) with one unified rework round across normal and resumed runs, stripping cross-links to deferred cards on partial publish. Approved cards publish atomically via `mirror_knowledge_tree()` and physically prune superseded copies from `runtime/knowledge/<pkg>/` (recording `shadowed_cards` in `manifest.json`) so live readers never see unreviewed staging drafts or stale overridden cards. Rejected drafts clear from staging while latching trigger signatures so failed scouts never loop, and transient runtime faults recover automatically via timed capped exponential backoff (15 s to 300 s) with periodic Watchdog notices rather than permanently locking staging state.

Because `processed_node_ids`, `scouted_trigger_signatures`, `pending_scout_focuses`, `knowledge/index.md`, and each turn's incremental dossier already capture authoritative state on disk, `sidecar-knowledge-live` does not drag one long conversation to 512K compaction. At clean post-settlement boundaries (strictly when `staging_state.json` is clear and no operator steering or team message is pending), it calls `reset_conversation(preserve_heritage=False)` every 3 completed curation turns or once active prompt tokens reach 30% of the compaction ceiling (or after any observed compaction). Prior transcripts archive losslessly for billing and TUI replay while the next turn starts cleanly from disk truth with a fresh prompt prefix.

## Standalone launch

```bash
forersi run --workflow sidecar-knowledge-live \
  --reference my-task-run \
  --task "Curate verified empirical breakthroughs and scout uncovered bottlenecks for my-task-run"
```
