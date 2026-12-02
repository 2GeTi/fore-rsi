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
| Evaluation setup | Reference commands, datasets, random seeds, warmup settings, and quality checks for baseline `#0` and full candidate acceptance, plus any fast exploratory checks (such as standalone scripts or single-condition slices; Experimenters prepare shared native host environments, read-only assets, and persistent caches once up front and reuse them across branches) |
| Team and schedule | Role quotas (`Explorer`, `Checker`, `Experimenter`, and `Watchdog`—enabled by default every 1 hour unless customized or disabled), optional per-role backends (`harness`), models, and reasoning effort, review cadence, time, token, or USD cost budgets, and task-wide stop conditions |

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

Select the default native agent CLI (used by the entry Coordinator and any role that does not specify its own backend) at startup with `--harness`, and optionally set the entry agent's model and reasoning effort:

```bash
fore-rsi --session my-task --harness claude --model sonnet --effort high
```

Individual roles—or separate quota slices within the same role—can also run on different backends (`pi`, `codex`, `claude`, or `agy`) inside the same session when declared in your task file or requested through the Coordinator. Before creating a new session, ForeRSI checks whether the startup CLI is installed, runs its official user-level installer if needed, and guides you through native sign-in in the foreground terminal; when a task assigns additional backends to team roles, ForeRSI installs any missing CLI and verifies its credentials before admitting the revision. Inside the session, ForeRSI disables interactive questionnaire and plan-approval widgets across all backends so workflow turns proceed unattended.

| `--harness` | Native CLI | Supported authentication | Notes |
| --- | --- | --- | --- |
| `pi` (default) | Pi (`pi`) | Provider subscription or API key via `pi auth login` | Uses `PI_CODING_AGENT_DIR` or `~/.pi/agent` without altering personal defaults |
| `codex` | OpenAI Codex (`codex`) | ChatGPT browser login, device code, OpenAI API key, or custom `model_provider` | Preserves your Codex config and prompts natively when project hooks change |
| `claude` | Claude Code (`claude`) | Claude subscription (`--claudeai`), Anthropic Console (`--console`), or cloud provider | Supports wrapper scripts via `FORE_RSI_CLAUDE_EXECUTABLE` |
| `agy` | Google Antigravity (`agy`) | Google / Gemini Enterprise login, `GEMINI_API_KEY`, or ADC (`AGY_ADC_AUTH=true`) | Also accepts `antigravity`; guides workspace trust on first run in a directory |

### Backend notes

- Pi (`--harness pi`): When no usable model credentials are configured (or `--model` requires an unconfigured provider), ForeRSI opens Pi's provider picker and runs `pi auth login` before starting the session.
- Codex (`--harness codex`): Members inherit your existing Codex configuration and hook approvals. Review any new or modified project hooks in the native Codex prompt. If a custom `model_provider` declares a required environment variable (`env_key`) that is unset, ForeRSI reports the missing variable before startup.
- Claude Code (`--harness claude`): ForeRSI launches `claude` by default. To run a wrapper executable that forwards arguments to Claude Code, set `FORE_RSI_CLAUDE_EXECUTABLE` to its command name on `PATH` or its absolute path. Workflow messages stream directly into each member's conversation while leaving its input prompt free for you to type. If you press `Esc` in a Claude Code pane to interrupt a turn, Claude Code pauses plugin-dispatched prompts in that pane until you send a message there manually.
- Antigravity (`--harness agy`): By default, ForeRSI uses your signed-in Google or Gemini Enterprise account and runs `agy acp --login` when sign-in is needed. You can also export `GEMINI_API_KEY`, or use [Google Cloud Application Default Credentials](https://antigravity.google/docs/install/#application-default-credentials-adc) by setting `AGY_ADC_AUTH=true` (which guides `gcloud auth application-default login` when unconfigured). If the working directory has not been trusted in Antigravity yet, ForeRSI opens `agy` once before session startup so you can approve workspace trust and exit (`/exit` or `Ctrl+D` twice). Inside the workspace, each member pane runs the native `agy` interactive CLI directly while preserving your configured status line.

### Context window and compaction

ForeRSI automatically configures each model up to its maximum supported context window—targeting 1M tokens by default—and compacts earlier conversation history at 80% of the active window across all four backends:

- Pi resolves each model's physical capacity (including extended OpenAI API and ChatGPT Codex limits), caps it at the 1M default target, and compacts at 80% per workflow session (including forked agents) without modifying your personal profile; explicit model definitions or context-window overrides in `models.json` take precedence.
- Codex resolves each model's maximum supported window from `model_catalog_json`, `models_cache.json`, or known model limits (capped at 1M) and sets an 80% post-turn compaction threshold unless your Codex configuration already specifies context or compaction limits.
- Claude Code selects `[1m]` variants when required and entitled, caps `--autocompact` at the smaller of 1M and each model's limit, sets `CLAUDE_CODE_MAX_CONTEXT_TOKENS` to the model's ceiling for non-Claude gateway models, and sets `CLAUDE_AUTOCOMPACT_PCT_OVERRIDE=80` unless already configured.
- Antigravity uses each model's native context limit and sets `AGY_CLI_AUTO_COMPACT_OVERRIDE` to 80% of ForeRSI's target context budget unless already set in your environment.

## Steer a running task

Select the Coordinator pane in the ForeRSI terminal sidebar to adjust a task while it is running. Each accepted update writes a new `runtime/task/revision_<N>.json` in the session directory while keeping earlier revisions intact.

### Update requirements and constraints

Tell the Coordinator in plain language whenever goals, allowed changes, or evaluation rules change. Requirement updates steer active agent turns immediately; Experimenters let already-issued runs finish unless the update revokes their resource limits or authorization, in which case they stop the affected run and report cleanup status.

### Scale the team, mix backends or models, or enable Watchdog reviews

Ask the Coordinator to change role quotas, assign specific backends (`pi`, `codex`, `claude`, `agy`), models, and reasoning effort per role, or adjust Watchdog cadence. For example:

> Use 2 Explorers on claude opus and 2 Explorers on codex gpt-5.4 with high effort, 4 Checkers on codex gpt-5.4, 2 Experimenters on pi sharing 4 GPUs, and 1 Watchdog reviewing progress every 20 minutes.

When Experimenter quotas or experiment resource pools change, ForeRSI pauses new measurement dispatches, waits for active benchmarks to drain, updates the shared resource pool, and resizes the Experimenter team before starting queued runs.

### Pause new experiments

To drain current benchmarks without starting new ones, tell the Coordinator:

> Set the Experimenter quota to 0 to pause new experiments.

In-flight runs finish and release their resources, while newly approved candidates remain queued until you restore a positive Experimenter quota.

### Suggest a specific exploration direction

Exploration workgroups choose candidate directions automatically, but you can inject a specific hypothesis at any time:

> Open an independent exploration branch to test chunked prefill size 4096 with CUDA graphs enabled.

The Coordinator queues that direction for the next available Explorer and Checker pair without changing overall role quotas.

### Set or revise time, token, or cost budgets and stop conditions

You can bound the entire task by wall-clock duration, cumulative token volume, estimated USD spend, evidence-based criteria, or any combination (whichever limit is reached first stops the run cleanly):

- Time budget (`time_budget`): Tell the Coordinator, for example, "Use a total time budget of 6 hours." Active runtime is accumulated across runs from when the first task revision was accepted (offline time while a session is stopped does not consume the budget).
- Token budget (`token_budget`): Tell the Coordinator, for example, "Cap total LLM usage at 50M tokens." ForeRSI counts deduplicated input and output tokens across all roles, which works for subscription plans, local endpoints, and unpriced custom models alike.
- Cost budget (`cost_budget`): Tell the Coordinator, for example, "Keep total model spend under $50." ForeRSI evaluates cumulative API-equivalent USD cost across uncached input, prompt-cache reads/writes, output, and long-context pricing tiers. Every active model in the session must have a known USD rate (built in or configured in `pricing.toml`); otherwise `submit_task` prompts you to add a rate or use `token_budget` instead.
- Revising budgets and resuming: Revisions never reset accumulated runtime, tokens, or USD spend. You can raise, lower (above current usage), or clear (`null`) any budget during execution, or raise an exhausted budget via the Coordinator after `fore-rsi resume` to continue from saved checkpoints.
- Evidence-based stop condition (`stop_conditions`): Tell the Coordinator, for example, "Stop the entire task once a candidate improves C16 output throughput by 15% over baseline #0 while passing GSM8K." A Checker verifies the condition against recorded measurements before ForeRSI stops all branches.

### Pause, stop, or recover from network and quota interruptions

You can stop a running session at any time—either from the Coordinator conversation, from the terminal, or automatically when external faults occur:

- Pause or finish via the Coordinator: Tell the Coordinator "Pause the workflow for now" to stop active work while keeping all in-flight branches and checkpoints resumable, or tell it "Stop and finish the task now" to retire unfinished branches and write the final `report.md`.
- Network and quota resilience: Transient network drops, stream disconnects, and burst rate limits (`429`) trigger automatic exponential backoff and native conversation reconnection without losing in-flight progress. When a role is configured with multiple `(harness, model)` allocations (or a `quota: 0` standby fallback allocation) and one model hits a subscription or billing cap (`402` / quota limit), ForeRSI automatically shifts that role's slots onto its remaining healthy models so working Agent concurrency stays intact while resuming in-flight branches and background experiments in place. If all configured models for a required role are exhausted or connectivity remains down across retries, ForeRSI pauses the clock, checkpoints all active branches, records the cause in `Work progress` and `report.md`, and transitions cleanly to `stopped` so you can continue later with `fore-rsi resume` (including `--model` or Coordinator role updates to switch models).

### Start a fresh session referencing prior sessions

When an earlier session has gone through many iterations and you want a clean new session instead of continuing in place with `resume`, pass one or more prior session names via `--reference`:

```bash
fore-rsi --session sglang-round2 \
  --workflow inference \
  --reference sglang-round1 sglang-exp-alt \
  --task tasks/inference-optimization/sglang-throughput.md
```

ForeRSI exposes each referenced session's `report.md`, `explorations/`, `workspaces/`, `knowledge_base/`, and `shared/` directories read-only to the new team while keeping the original sessions untouched. Agents inspect those references on their own and can directly copy, cherry-pick, or adapt verified code, benchmark scripts, message-space notes, and `knowledge_base/` entries into the new session while leaving behind stale branches and long conversation history.

### Run experiments yourself (external operator mode)

If benchmarks must run on an external system or under manual operator control, tell the Coordinator to omit the `Experimenter` role (if Experimenters are currently active, let queued team runs finish first).

When an exploration item is approved for measurement, its status changes to `queued_for_experiment` and its `record.md` lists the candidate's `Working directory`, experiment request, and `External report file` path (`<output-dir>/<session>/explorations/<id>-<name>/experiment_report.json`).

1. Run the requested evaluation, stop any test services, and verify hardware cleanup.
2. Write `experiment_report.json` at the path shown in `record.md` with `resources_released` set to `true`:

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
      "evidence": "artifacts/iter-1/summary.json#output_throughput",
      "parents": [
        {
          "exploration_id": "0",
          "value": 1300.6,
          "evidence": "../0-baseline/artifacts/summary.json#output_throughput"
        }
      ]
    }
  ]
}
```

3. Message the Coordinator (for example, "Experiment report for exploration #1 is ready; please relay it") so it validates and publishes the result to the waiting Explorer. Use `"status": "valid"` for full task-compliant evaluations comparable to baseline `#0`, `"status": "reference"` for partial or exploratory checks (or `"measurements": []` for qualitative checks), and `"status": "failed"` with `"value": null` on failed runs.

## Inspect progress and results

### Navigate the ForeRSI terminal and Work progress

Select `Work progress` at the top of the ForeRSI sidebar, reopen any saved session from your shell with `fore-rsi --session NAME`, or resume execution directly with `fore-rsi resume --session NAME`. ForeRSI manages all session panes as a unified workspace: use the sidebar or native navigation shortcuts to switch between `Work progress` and agent panes (grouped under `global`, `watchdog`, `experiments`, and `workgroup-*`, including preserved transcript panes when viewing a stopped session), click `EN/中文` in the bottom-left sidebar footer to switch the workspace and `Work progress` between English and Chinese, click `detach` in the middle of the footer (or press `Ctrl+B` then `q`) to detach while leaving the team running, or press `Ctrl+C` twice in a live or standby workspace (once in an offline archived view) to stop the session. Above the left-sidebar footer, ForeRSI displays the live workflow status badge (`● Running`, `⏸ Paused`, `■ Stopped`, `✓ Completed`, or `✕ Failed`) alongside `⏸ Pause`, `▶ Resume`, and `■ Terminate` controls.

Inside `Work progress`:

- Top status, filter, and cost bar: The left side combines active exploration groups and quota (such as `3/4`, or `Paused` when `0`), any experiment-team blocker, and clickable status dots (`● Exploring`, `● Experimenting`, `○ Not adopted`), while a dedicated right-aligned badge (`$1.52 · 567K tok (55% cache)`, showing `/ $budget` or `/ budget` caps when configured) keeps live deduplicated cost, token volume, and cache hit rate visible without truncation. Click any status badge to hide or show nodes with that status, or click the right-hand cost badge to open `Cost & usage`.
- Lineage and Agent team graphs (upper pane): Switch between `Lineage` (arranging root baseline `#0` and child explorations left-to-right by generation with colored status borders, shared dashed `┄ #ID ┄` cross-level trunk bridges, `├►` merge collectors for multi-parent branches, interactive lineage highlighting on selection, and an independent horizontal `Watchdog #1` -> `Watchdog #2` review chain underneath) and `Agent team` (organizing the live team into three side-by-side zones—`Control & oversight` for `coordinator` and `watchdog`, `Exploration groups` pairing each `explorer-k` and `checker-k` inside its `workgroup-k` card alongside staggered pending fork slots, and `Experiment pool` showing resident `experimenter` workers, leased units, and live `#ID` experiment links—automatically displayed during initialization before `#0` is registered). Click any exploration or Watchdog card or navigate with the arrow keys, click the divider arrow to collapse or expand the lower pane, and drag the horizontal divider to resize panes. In `Lineage`, use `−` and `+` in the divider to zoom between 50% and 150%, click the percentage badge to reset to 100%, or press `-`, `+`/`=`, and `0` while the graph is focused.
- Overview, cost, message space, task knowledge, and detail tabs (lower pane): Session-wide tabs stay fixed on the left for `Overview` (task goal, condition-grouped benchmark comparison tables showing all measured branches with status and lineage-aware gain coloring, and a full-width exploration progress list showing all branches distinguished by color with clickable `#ID` links), `Cost & usage` (session KPI totals, `By role`, `By model`, and `By node` breakdowns with per-1M USD unit rates, and a collapsible per-member table), `Message space` (expandable cross-workgroup files under `<session>/shared/` grouped by directory), and `Task knowledge` (entries distilled during the current session under `<session>/knowledge_base/`, expandable inline); selecting an exploration node opens its `Proposal` and `Experiments` tabs (with full node title, owning `Team` and `Experimenter`, and parent lineage at the top of the content area, concrete estimated and measured durations, and collapsible executed-commands, experiment-request, technical-record, and parent-control sections), and selecting a Watchdog node opens its `Watchdog report`. Dragging to select text anywhere in the upper or lower pane of `Work progress` or inside any agent pane copies it directly to your clipboard.

### Resolve blocked items and unconfirmed cleanup

A `Blocked` badge in `Work progress` highlights an item that requires operator or Coordinator action:

- Unconfirmed experiment cleanup: If an experiment was interrupted before confirming cleanup (`resources_released: false`), ForeRSI holds the assignment so another run does not collide with lingering processes or GPU leases. Check the host or cluster to ensure jobs exited and resources are free. If the workflow is still running, tell the Coordinator what you verified so it confirms cleanup and releases the existing report to the Explorer without rerunning the benchmark.
- Insufficient shared resource capacity: If queued runs cannot start because unconfirmed cleanup holds lock needed units or the task declares fewer `experiment_resources.units` than a multi-unit workload requires, confirm cleanup or ask the Coordinator to update `experiment_resources` in a new task revision.

### Read report.md and progress charts

In the `default` workflow, ForeRSI maintains a live Markdown report at `<output-dir>/<session>/report.md` alongside progress charts under `<output-dir>/<session>/report_assets/`:

- Task summary, efficiency, cost, and distilled knowledge: Records the task goal, final outcome (when stopped or completed), latest independent Watchdog review link, active runtime, measured experiment wall-clock and device unit-time, deduplicated LLM token usage (uncached input, cache read, cache write, output, and prompt-cache hit rate) with estimated USD cost broken down by role, model, and node, reasons for early-stopped branches, links to items with unconfirmed cleanup, an `Explorations` table linking directly to each node's `progress.md` and `record.md`, and a `Knowledge base` index linking verified `knowledge` and `meta-knowledge` entries curated primarily by Watchdog under `<session>/knowledge_base/`.
- Baseline `#0` and gain percentages: `Measurements` groups comparison tables by `condition` (up to six metrics per table) and combines each measured value with its signed percentage change against `#0` in a single cell (`1250 (+25%)`), listing `#0` alongside branches measured under that condition while keeping exploratory `reference` checks inside each node's own `progress.md`, `record.md`, and archived `experiment_report.stage-<k>-<seconds>s.json` files. Gains compare `valid` measurements against root baseline `#0` under identical conditions; positive percentages always indicate improvement (`↑` higher is better, `↓` lower is better), while missing or zero baselines omit percentage deltas.
- Adopted milestones vs search history charts: Each measured condition and metric section embeds two PNG charts—an `Adopted milestones` chart tracking configurations adopted along the lineage, and a `Search history` chart plotting every reported attempt across the session.

### Model pricing and custom overrides

ForeRSI tracks token usage across `pi`, `codex`, `claude`, and `agy` without double-counting shared fork-seed history, and estimates API-equivalent USD cost using built-in public model rates (including long-context pricing tiers) plus any model pricing entries in Pi's local catalog. When a session uses an internal or custom gateway model without a built-in USD rate, ForeRSI still reports exact token counts and marks that model as unpriced.

To supply or override per-1M-token USD rates for custom or enterprise models, create `~/.config/fore-rsi/pricing.toml` (`$XDG_CONFIG_HOME/fore-rsi/pricing.toml` when set, or `%APPDATA%\fore-rsi\pricing.toml` on Windows):

```toml
[models."internal-coder-70b"]
input = 2.0
output = 10.0
cache_read = 0.2
cache_write = 0.0
```
