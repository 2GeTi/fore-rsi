# ForeRSI User Guide

English | [简体中文](guide_zh.md)

This guide covers writing tasks, configuring agent backends, steering a running team through the Coordinator, and inspecting progress and experiment reports. For installation and first launch, see the [Quick Start](../README.md#quick-start). For command syntax, exit codes, and directory layout, see the [CLI Reference](cli.md).

## Write a task

You can describe a task interactively in the Coordinator pane or pass a Markdown file at startup with `--task FILE`. Including concrete goals, limits, and reproducible commands lets the team establish baseline `#0` and evaluate candidates without guesswork.

| Element | What to specify |
| --- | --- |
| Objective and metrics | Target system or model, measurable metrics, optimization direction (`higher` or `lower`), and target workload conditions |
| Fixed constraints | Invariants every candidate must preserve, such as model weights, numerical precision, API behavior, or deployment resource caps |
| Experiment resources | Total hardware or cluster capacity, independently assignable device slots or concurrency permits, and cleanup verification rules |
| Evaluation commands | Exact commands, datasets, random seeds, warmup settings, and quality checks used to measure baseline `#0` and compare candidates |
| Team and schedule | Role quotas (`Explorer`, `Checker`, `Experimenter`, optional `Watchdog`), optional per-role models and reasoning effort, review cadence, time budget, or task-wide stop conditions |

### Minimal task template

Save the template below as `task.md`, adapt the commands and resource limits to your project, and start the team with `fore-rsi --session my-task --task task.md`:

````markdown
# Optimize request latency and throughput

## Objective and constraints

- Target: service in the current repository, preserving existing API responses and test pass rate.
- Objective: increase throughput (req/s, higher is better) and reduce P95 latency (ms, lower is better) at concurrency 16.
- Fixed constraints: do not change external wire formats or disable request validation.
- Time budget: 4 hours total.

## Agent team

2 Explorers, 2 Checkers, 1 Experimenter, and 1 Watchdog reviewing progress every 20 minutes.

## Experiment resources

- Run benchmarks on the local host using port range 18000-18010, one service instance at a time.
- Stop candidate processes and verify the port is free before finishing each experiment.

## Baseline and evaluation

Give each candidate its own Git worktree and measure baseline `#0` before testing changes:

```bash
pytest -q
python benchmarks/run_load.py --concurrency 16 --requests 200 --seed 0
```
````

For production inference optimization examples on SGLang, see [Example Tasks](../tasks/README.md).

## Choose an agent backend

Select the native agent CLI at startup with `--harness`, and optionally set the entry agent's model and reasoning effort:

```bash
fore-rsi --session my-task --harness claude --model sonnet --effort high
```

Before creating a new session, ForeRSI checks whether the selected CLI is installed and runs its official user-level installer if needed. It then probes your credentials and guides you through native sign-in in the foreground terminal before opening the workspace. Inside the session, ForeRSI disables interactive questionnaire and plan-approval widgets across all backends so workflow turns proceed unattended.

| `--harness` | Native CLI | Supported authentication | Notes |
| --- | --- | --- | --- |
| `pi` (default) | Pi (`pi`) | Provider subscription or API key via `pi auth login` | Uses `PI_CODING_AGENT_DIR` or `~/.pi/agent` without altering personal defaults |
| `codex` | OpenAI Codex (`codex`) | ChatGPT browser login, device code, OpenAI API key, or custom `model_provider` | Preserves your Codex config and prompts natively when project hooks change |
| `claude` | Claude Code (`claude`) | Claude subscription (`--claudeai`), Anthropic Console (`--console`), or cloud provider | Supports wrapper scripts via `FORE_RSI_CLAUDE_EXECUTABLE` |
| `antigravity` (`agy`) | Google Antigravity (`agy`) | Google / Gemini Enterprise login, `GEMINI_API_KEY`, or ADC (`AGY_ADC_AUTH=true`) | Guides workspace trust on first run in a directory |

### Backend notes

- Pi (`--harness pi`): When no usable model credentials are configured (or `--model` requires an unconfigured provider), ForeRSI opens Pi's provider picker and runs `pi auth login` before starting the session.
- Codex (`--harness codex`): Members inherit your existing Codex configuration and hook approvals. Review any new or modified project hooks in the native Codex prompt. If a custom `model_provider` declares a required environment variable (`env_key`) that is unset, ForeRSI reports the missing variable before startup.
- Claude Code (`--harness claude`): ForeRSI launches `claude` by default. To run a wrapper executable that forwards arguments to Claude Code, set `FORE_RSI_CLAUDE_EXECUTABLE` to its command name on `PATH` or its absolute path. Workflow messages stream directly into each member's conversation while leaving its input prompt free for you to type. If you press `Esc` in a Claude Code pane to interrupt a turn, Claude Code pauses plugin-dispatched prompts in that pane until you send a message there manually.
- Antigravity (`--harness antigravity`): By default, ForeRSI uses your signed-in Google or Gemini Enterprise account and runs `agy acp --login` when sign-in is needed. You can also export `GEMINI_API_KEY`, or use [Google Cloud Application Default Credentials](https://antigravity.google/docs/install/#application-default-credentials-adc) by setting `AGY_ADC_AUTH=true` (which guides `gcloud auth application-default login` when unconfigured). If the working directory has not been trusted in Antigravity yet, ForeRSI opens `agy` once before session startup so you can approve workspace trust and exit (`/exit` or `Ctrl+D` twice). Inside the workspace, each member pane provides a dedicated message box: `Enter` sends your message, `Shift+Enter` inserts a newline, and `Esc` interrupts the active turn without clearing your draft.

### Context window and compaction

ForeRSI automatically configures each model up to its maximum supported context window—targeting 1M tokens by default—and compacts earlier conversation history at 80% of the active window across all four backends:

- Pi resolves each model's physical capacity (including extended OpenAI API and ChatGPT Codex limits), caps it at the 1M default target, and compacts at 80% per workflow session (including forked agents) without modifying your personal profile; explicit model definitions or context-window overrides in `models.json` take precedence.
- Codex resolves each model's maximum supported window from `model_catalog_json`, `models_cache.json`, or known model limits (capped at 1M) and sets an 80% post-turn compaction threshold unless your Codex configuration already specifies context or compaction limits.
- Claude Code selects `[1m]` variants when required and entitled, caps `--autocompact` at the smaller of 1M and each model's limit, sets `CLAUDE_CODE_MAX_CONTEXT_TOKENS` to the model's ceiling for non-Claude gateway models, and sets `CLAUDE_AUTOCOMPACT_PCT_OVERRIDE=80` unless already configured.
- Antigravity uses each model's native context limit (capped at the 1M target via ACP usage tracking) and sets `AGY_CLI_AUTO_COMPACT_OVERRIDE=80%` unless already set in your environment.

## Steer a running task

Select the Coordinator pane in the ForeRSI terminal sidebar to adjust a task while it is running. Each accepted update writes a new `task_revision_<N>.json` in the session directory while keeping earlier revisions intact.

### Update requirements and constraints

Tell the Coordinator in plain language whenever goals, allowed changes, or evaluation rules change. Requirement updates steer active agent turns immediately; Experimenters let already-issued runs finish unless the update revokes their resource limits or authorization, in which case they stop the affected run and report cleanup status.

### Scale the team, switch models, or enable Watchdog reviews

Ask the Coordinator to change role quotas, assign specific models and reasoning effort per role, or adjust Watchdog cadence. For example:

> Use 4 Explorers and 4 Checkers on sonnet with high effort, 2 Experimenters sharing 4 GPUs, and 1 Watchdog reviewing progress every 20 minutes.

When Experimenter quotas or experiment resource pools change, ForeRSI stops new measurement claims, waits for running benchmarks and cleanup to finish, resizes the team, and lets Experimenters divide the updated resource units before starting queued runs.

### Pause new experiments

To drain current benchmarks without starting new ones, tell the Coordinator:

> Set the Experimenter quota to 0 to pause new experiments.

In-flight runs finish and release their resources, while newly approved candidates remain queued until you restore a positive Experimenter quota.

### Suggest a specific exploration direction

Exploration workgroups choose candidate directions automatically, but you can inject a specific hypothesis at any time:

> Open an independent exploration branch to test chunked prefill size 4096 with CUDA graphs enabled.

The Coordinator queues that direction for the next available Explorer and Checker pair without changing overall role quotas.

### Set or revise a time budget or stop condition

You can bound the entire task by wall-clock duration, evidence-based criteria, or both:

- Time budget: Tell the Coordinator, for example, "Use a total time budget of 6 hours." Active runtime is accumulated across runs from when the first task revision was accepted (offline time while a session is stopped does not consume the budget). You can shorten, extend, or clear the budget (`null`) during execution or when resuming without resetting prior active runtime.
- Evidence-based stop condition: Tell the Coordinator, for example, "Stop the entire task once a candidate improves C16 output throughput by 15% over baseline #0 while passing GSM8K." A Checker verifies the condition against recorded measurements before ForeRSI stops all branches.

### Pause, stop, or recover from network and quota interruptions

You can stop a running session at any time—either from the Coordinator conversation, from the terminal, or automatically when external faults occur:

- Pause or finish via the Coordinator: Tell the Coordinator "Pause the workflow for now" to stop active work while keeping all in-flight branches and checkpoints resumable, or tell it "Stop and finish the task now" to retire unfinished branches and write the final `report.md`.
- Network and quota resilience: Transient network drops, stream disconnects, and burst rate limits (`429`) trigger automatic exponential backoff and native conversation reconnection without losing in-flight progress. If model or subscription credits are exhausted (`402` / quota or auth limit) or connectivity remains down across retries, ForeRSI pauses the clock, checkpoints all active branches, records the cause in `Work progress` and `report.md`, and transitions cleanly to `stopped` so you can continue later with `fore-rsi resume` (including `--model` or Coordinator role updates to switch models).

### Run experiments yourself (external operator mode)

If benchmarks must run on an external system or under manual operator control, tell the Coordinator to omit the `Experimenter` role (if Experimenters are currently active, let queued team runs finish first).

When an exploration item is approved for measurement, its status changes to `queued_for_experiment` and its `exploration_record.md` lists the candidate's `Working directory`, shell commands, and `External report file` path (`<cache-dir>/workflows/<session>/exploration_pool/<id>-<name>/experiment_report.json`).

1. Run the listed commands, stop any test services, and verify hardware cleanup.
2. Write `experiment_report.json` at the path shown in `exploration_record.md` with `resources_released` set to `true`:

```json
{
  "exploration_id": "1",
  "report": "Measured candidate #1 at C1 and C16 on A100-SXM4-80GB. Service exited cleanly and GPU memory returned to 0 MiB.",
  "experiment_summary": "C16 throughput +14.2% vs #0",
  "resources_released": true,
  "measurements": [
    {
      "condition": "random, concurrency 16",
      "metric": "output throughput",
      "unit": "tok/s",
      "direction": "higher",
      "status": "valid",
      "value": 1485.4,
      "evidence": "results/iter-1/summary.json#output_throughput",
      "parents": [
        {
          "exploration_id": "0",
          "value": 1300.6,
          "evidence": "results/baseline/summary.json#output_throughput"
        }
      ]
    }
  ]
}
```

3. Message the Coordinator (for example, "Experiment report for exploration #1 is ready; please relay it") so it validates and publishes the result to the waiting Explorer. Use `"measurements": []` for qualitative checks without numeric metrics, `"status": "reference"` for non-comparable diagnostic runs, or `"status": "failed"` (with `"value": null`) when a run fails.

## Inspect progress and results

### Navigate the ForeRSI terminal and Work progress

Select `Work progress` at the top of the ForeRSI sidebar, reopen any saved session from your shell with `fore-rsi --session NAME`, or resume execution directly with `fore-rsi resume --session NAME`. ForeRSI manages all session panes as a unified workspace: use the sidebar or native navigation shortcuts to switch between `Work progress` and agent panes, press `Ctrl+B` then `q` to detach while leaving the team running, or press `Ctrl+C` twice in a live or standby workspace (once in an offline archived view) to stop the session. When viewing a stopped session via `fore-rsi --session NAME`, press `R` (or click `Resume (R)`) in `Work progress` or send a message to the standby Coordinator to trigger full resumption.

Inside `Work progress`:

- Session status header: Displays active exploration groups and quota (such as `3/4`, or `Paused` when `0`), any experiment-team blocker, or the final workflow/task outcome. Hover over a task-stop banner to view the full stop reason and supporting evidence.
- Exploration lineage graph (left): Shows root baseline `#0` and child explorations arranged left-to-right by generation, with arrows indicating parent lineage and an animated border and spinner on actively running nodes. Click a node or move between nodes with the arrow keys, then press `Enter` to focus its detail tabs (`Overview`, `Experiments`, and `Exploration log`).
- Status filtering and layout controls: Press `f` to hide or show a status (`retired` by default), or click any status label in the legend above the graph to filter that status. Press `d` (or click the arrow on the divider) to collapse or expand the detail pane, and drag the horizontal divider to resize panels.
- Watchdog reports (right): Lists published Watchdog inspections in chronological order (`#1`, `#2`, ...). Select any entry to read the full Markdown review in the detail pane.
- Interface language: Click `中文` or `English` in the top-right corner to switch `Work progress` and session prompts between English and Chinese; your preference is saved across sessions.

### Resolve blocked items and unconfirmed cleanup

A `Blocked` badge in `Work progress` highlights an item that requires operator or Coordinator action:

- Unconfirmed experiment cleanup: If an experiment was interrupted before confirming cleanup (`resources_released: false`), ForeRSI holds the assignment so another run does not collide with lingering processes or GPU leases. Check the host or cluster to ensure jobs exited and resources are free. If the workflow is still running, tell the Coordinator what you verified so it confirms cleanup and releases the existing report to the Explorer without rerunning the benchmark.
- Resource allocation failure: If no Experimenter could claim resources for a queued item, free or adjust the available resources and ask the Coordinator to resubmit the task so Experimenters retry allocation.

### Read report.md and exported data

In the `default` workflow, ForeRSI maintains a live Markdown report at `<cache-dir>/workflows/<session>/report.md` alongside charts and CSV exports under `<cache-dir>/workflows/<session>/figures/progress/`:

- Task summary and node index: Records the task goal, final outcome (when stopped or completed), reasons for any early-stopped branches, links to items with unconfirmed cleanup, and an `Explorations` table linking directly to each node's `progress.md` and `exploration_record.md`, reported outcome, conclusion, and adopted conditions.
- Baseline `#0` and gain percentages: The `Measurements` table places each exploration on one row and pairs every measured `(condition, metric, unit)` column with `Gain vs #0`. Gains compare `valid` measurements against root baseline `#0` under identical conditions; positive percentages always indicate improvement (`↑` higher is better, `↓` lower is better), while missing or zero baselines show `—`.
- Adopted milestones vs search history charts: Each measured condition and metric section embeds two PNG charts—an `Adopted milestones` chart tracking configurations adopted along the lineage, and a `Search history` chart plotting every reported attempt across the session.
- CSV export: Every comparison section links to a companion `.csv` file in `figures/progress/` containing exploration IDs, raw values, measurement statuses (`valid`, `reference`, `failed`), evidence references, adoption flags, JSON-encoded parent control measurements, baseline `#0` values, and percentage gains.
