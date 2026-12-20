<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# User Guide

English | [简体中文](guide_zh.md)

Use this guide to pick a workflow across ForeRSI's three layers, write task files, sign in to agent backends, manage quota and budgets, steer live sessions, and read results in `Work progress` and `report.md`.

- Install & demo: see [Quick start](../README.md#quick-start)
- Flags & files: see the [CLI Reference](cli.md)
- Custom workflows: see [Custom Workflows](workflows.md)

## Choose a workflow

ForeRSI separates self-improvement into three layers alongside reusable sidecars you can run standalone or attach as subworkflows.

| Target | Built-in workflow | Typical use |
| --- | --- | --- |
| Solve a concrete task | `task-default`, `task-inference` | Optimize code, ML models, benchmarks, or LLM inference throughput |
| Improve a workflow package | `rsi-default` | Diagnose bottlenecks in a workflow's code or prompts across real runs |
| Maintain ForeRSI itself | `forersi-maintain` | Evolve ForeRSI runtimes, CLI, TUI, terminal, built-in workflows, or docs |
| Review, repair, or curate | `sidecar-checker`, `sidecar-watchdog`, `sidecar-knowledge` | Inspect nodes, diagnose and repair a live session, or curate knowledge |

Start from `task-default` for most engineering, benchmark, and Kaggle-style optimization tasks. Use `task-inference` when optimizing LLM serving latency, concurrency, or GPU memory where cluster profiling comes first.

Run the built-in inference workflow against a task file:

```bash
forersi --session vllm-opt \
  --workflow task-inference \
  --task tasks/inference/sglang-throughput.md
```

This opens a new session named `vllm-opt`, starts with cluster profiling, and writes outputs to `outputs/vllm-opt/`.

Run `rsi-default` on a target workflow package:

```bash
forersi --session refine-task-flow \
  --workflow rsi-default \
  --task tasks/rsi-default/rsi-inference.md
```

ForeRSI evolves a working copy of the target workflow over real inner task runs and writes candidate workflow directories under `outputs/refine-task-flow/workspaces/`.

## Write a task

You can omit `--task` and describe your goal directly in the Coordinator chat pane, or write a Markdown file with `--task path/to/task.md` for repeatable multi-hour runs.

A good task file gives the team clear success criteria, hard boundaries, and a command that measures real outputs without polluting git checkouts.

```markdown
# Minimize RMSE on tabular validation split

## Goal
Reduce 5-fold cross-validation RMSE on data/train.csv using feature
engineering and gradient-boosted trees without touching data/test.csv labels.

## Constraints
- CPU only, up to 8 threads, under 120 seconds per evaluation run
- Stop condition: reach CV RMSE <= 0.115 verified on held-out folds
- Global budgets: 2 hours active runtime or $30 estimated API spend
- Harness caps: limit claude to $15, failing over to codex if reached

## Agent team
- Explorer: 1 on claude (claude-opus-4-6, medium), 1 on codex (gpt-5.3-codex, medium)
- Experimenter: 1 on codex (gpt-5.3-codex, medium)
- Checker: 1 on pi (deepseek-chat, medium)
- Watchdog: 1 on codex (gpt-5.4-mini, low)

## Evaluation
Run evaluation with ARTIFACTS_DIR set to the node's artifacts folder:

python eval.py --output-dir "$ARTIFACTS_DIR"
```

Keep these principles in mind when defining teams and constraints:

- Team role sizing: Two to four Explorers create healthy parallel branches, while one Experimenter and one Checker keep resource contention and review overhead low. Set the Coordinator's backend and model on the launch command (`--harness`, `--model`, `--effort`), and assign the remaining workgroups under `## Agent team`.
- Cross-family Checker: Put Checker on a different model family than Explorers so implementation and evaluation bugs get caught independently.
- Whole-task vs branch stops: Put overall end conditions in stop conditions, while time, token, USD, and per-backend limits belong in budgets so raising a limit later does not alter the scientific goal.
- Evaluation isolation: Write predictions, logs, and temporary build files inside `ARTIFACTS_DIR` instead of the code checkout so `workspaces/` stay clean across candidate branches.

Try the bundled CPU starter task to see this structure in action:

```bash
forersi --session house-prices \
  --workflow task-default \
  --task house-prices-cpu
```

## Configure agent backends

ForeRSI supports `pi`, `codex`, `claude`, and `agy` as native CLI backends. By default every role uses `--harness`, or you can assign different backends and models per role inside your task prompt or task file.

### Sign in and run headless

Run `forersi` once interactively to follow each backend's guided login flow, or configure API credentials before starting detached sessions on headless hosts.

| Backend | Interactive sign-in | Headless API or token variables | Profile directory override |
| --- | --- | --- | --- |
| `pi` | Provider selector TUI | `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `DEEPSEEK_API_KEY`, `OPENROUTER_API_KEY`, `MOONSHOT_API_KEY`, `GEMINI_API_KEY`, `GOOGLE_API_KEY`, `XAI_API_KEY`, `MISTRAL_API_KEY`, `GROQ_API_KEY` | `PI_CODING_AGENT_DIR` |
| `codex` | ChatGPT browser, device code, or API key | `OPENAI_API_KEY`, or `codex login --with-api-key` | `CODEX_HOME` |
| `claude` | Claude subscription or Console OAuth | `ANTHROPIC_API_KEY` or `CLAUDE_CODE_OAUTH_TOKEN` | `CLAUDE_CONFIG_DIR` |
| `agy` | Antigravity login or `GEMINI_API_KEY` | `GEMINI_API_KEY`, or `AGY_ADC_AUTH=true` with `gcloud` ADC | Default user config |

Start a session where `Explorer` agents use Claude and the rest of the team uses Codex:

```bash
forersi --session mixed-team \
  --harness codex \
  --task path/to/task.md
```

Specify the per-role breakdown inside `path/to/task.md` or in your opening Coordinator message so each workgroup launches on its assigned backend.

When your `claude` CLI is wrapped in an alias or launcher script instead of sitting directly on `PATH`, point ForeRSI to it explicitly:

```bash
export FORERSI_CLAUDE_EXECUTABLE="$HOME/.local/bin/claude-work"
forersi --session work --harness claude
```

### Context window and custom pricing

Every team member defaults to a `500,000` token context window and compacts earlier conversation history at `80%` usage. You can change `context_window_tokens` and `auto_compact_percent` per task by instructing the Coordinator.

If your session uses self-hosted or unlisted models and you set a USD `cost_budget`, add per-1M-token rates to `~/.config/forersi/pricing.toml` so cost estimates stay accurate:

```toml
[models."deepseek/deepseek-reasoner"]
input = 0.55
cache_read = 0.07
output = 2.19
```

<details>
<summary>Backend defaults, context-window overrides, and custom Pi provider setup</summary>

- `codex`: When `$CODEX_HOME/config.toml` leaves `model_context_window` unset, ForeRSI caps `context_window_tokens` to the model's catalog limit from `model_catalog_json`, `$CODEX_HOME/models_cache.json`, or ForeRSI's built-in table, while unrecognized custom models keep Codex's native window. When `model_auto_compact_token_limit` and `model_post_turn_compact_threshold_percent` are unset, ForeRSI sets `model_post_turn_compact_threshold_percent` to `auto_compact_percent`. When `web_search` and `[features]` search toggles (`web_search_cached = true`, `web_search_request = false`, or `web_search = false`) are unset and enterprise requirements permit `"live"`, ForeRSI sets `web_search = "live"`; set `sandbox_workspace_write.network_access = true` if you also want shell commands such as `git clone` or `curl` inside the sandbox.
- `claude`: ForeRSI enables `[1m]` automatically for `Opus 4.6`, `Sonnet 4.6`, and `Sonnet 4.5` models (as well as `opus` and `sonnet` aliases) when active credentials support 1M context, unless `CLAUDE_CODE_DISABLE_1M_CONTEXT` is set to a truthy value (`1`, `true`, `yes`, `on`). Set `CLAUDE_CODE_MAX_CONTEXT_TOKENS` to preserve custom gateway model limits, or set `CLAUDE_CODE_AUTO_COMPACT_WINDOW` or `CLAUDE_AUTOCOMPACT_PCT_OVERRIDE` to control compaction thresholds. ForeRSI passes read-only `WebSearch` and `WebFetch` in `--allowedTools`, leaving `permissions.deny`, `permissions.ask`, and managed enterprise rules in control; shell commands remain subject to your `Bash` permission rules.
- `pi`: Built-in providers follow each model's catalog limit. If `$PI_CODING_AGENT_DIR/models.json` (`~/.pi/agent/models.json` by default) defines custom `models` or `modelOverrides.<id>.contextWindow`, `pi` keeps your limit instead.
- `agy`: ForeRSI stores per-member runtime settings under `<session>/runtime/harnesses/agy/` (reading `statusLine` from `~/.gemini/antigravity-cli/settings.json` and setting `modelProvider` to `gemini` when `GEMINI_API_KEY` is set without `AGY_ADC_AUTH=true`) and sets `AGY_CLI_AUTO_COMPACT_OVERRIDE` from the task window and compaction percent unless already set in your environment.

</details>

## Monitor quota, pause, resume, and migrate

ForeRSI keeps session cost, model quota, and runtime state separate so you can pause, recover, extend limits, or move across machines without losing exploration history.

### Manage multiple accounts and check quota

In a running or resumable local session, focus `Work progress` and press `b`, or click `[⚙ Accounts & Budgets]` in the left sidebar, to manage accounts and view live quota alongside session spend (completed root sessions and `--ssh` mirrors skip local quota queries):

- Directory-isolated profiles: On `codex` (`CODEX_HOME`), `claude` (`CLAUDE_CONFIG_DIR`), and `pi` (`PI_CODING_AGENT_DIR`), click `[+ Account]` to run native CLI sign-in inside an isolated directory without modifying global `~/.codex/auth.json`, `~/.claude`, or `~/.pi/agent/auth.json`. ForeRSI promotes and activates the profile only after sign-in succeeds, so pressing `Ctrl+C` leaves your active account unchanged, and `[Sign out]` detaches ForeRSI without deleting host default credentials. Running members and an idle Coordinator pick up account switches between turns while keeping conversation history.
- Single-instance Antigravity (`agy`): Desktop login uses a single OS Keychain session; click `[Switch]` to run `agy acp --login` in place.
- Subscription quota: Reads rolling remaining percentages and reset timestamps for `codex`, `claude`, and `agy` without touching session cost ledgers.
- API balances: Displays live balances for `pi` when `DEEPSEEK_API_KEY`, `OPENROUTER_API_KEY`, or `MOONSHOT_API_KEY` is active in your standard configuration.
- Refresh cadence: Quota readings cache locally for 5 minutes and never poll in the background when the modal is closed. Click `[↻ Refresh]` inside the modal for an immediate re-query.

### Pause, recover, and resume

While attached to the interactive workspace, the bottom of the left sidebar shows `Status: Running`, `[|| Pause]`, and `[■ Terminate]`, plus `[▶ Resume]` whenever paused.

When a session pauses on a time limit, token cap, USD cap, quota limit, or missing login, the top alert bar in `Work progress` offers one-click recovery:

- Limit or login pause: Click `[+2h & Resume]`, `[+$200 & Resume]`, `[+500M & Resume]`, `[+$200/+500M & Resume]`, or `[Sign in / Switch]` to resolve the pause in one step, or press `b` to enter custom caps and per-harness failover budgets.
- Account rotation and quota wait: When `codex`, `claude`, or `pi` hits a quota limit, ForeRSI records any deterministic reset timestamp reported by the error or provider quota query and rotates to the next healthy saved account on that backend before shifting slots to fallback models. Auto-resume stays off by default; toggle `[○ Auto-resume]` in the alert bar, `Quota auto-resume` in `Accounts & Budgets`, or start with `--auto-resume-on-quota-reset` to resume automatically once a provider-reported reset window opens, without inventing fallback timers when unreported.
- Unexpected process exit: Enabled `--auto-resume-on-quota-reset` sessions also respawn active members from the latest checkpoint after unexpected host kills, excluding manual `[|| Pause]` and `forersi stop`.

When you start an interactive local session from a desktop terminal without inline Kitty PNG graphics, ForeRSI automatically opens Ghostty, Kitty, or WezTerm if installed (WezTerm on Windows) for smoother mouse handling and inline charts. Set `FORERSI_HOST_TERMINAL=current` to stay in your current terminal.

Run long sessions unattended in the background:

```bash
forersi --session nightly-run --task path/to/task.md --detach
```

This starts the session and prints its name and output directory without attaching a terminal UI. Check status or reattach later:

```bash
forersi list
forersi --session nightly-run
```

Click `[detach]` in the left sidebar footer or press `Ctrl+B` then `q` to close only your viewer while keeping running agents active. Pressing `Ctrl+C` behaves differently by session state: while agents are running, press `Ctrl+C` twice in short succession to stop cleanly; when paused, in standby, finished, or viewing an archived report, a single `Ctrl+C` exits.

### Continue or migrate sessions

You can carry verified discoveries into a fresh session with `--reference` or copy an entire session directory to a stronger machine.

Start a follow-up session referencing one or more prior runs:

```bash
forersi --session sglang-round2 \
  --reference sglang-round1 outputs/other-run \
  --task tasks/inference/sglang-throughput.md
```

ForeRSI mounts each `--reference` session read-only without modifying it, letting `rsi-default` and `sidecar-*` inspect those records directly. In `task-default` and `task-inference`, when constraints and evaluation rules match, the lead Explorer and Checker can adopt pool nodes from one compatible reference session. They can seed `#0` directly from a verified `mature` or valid-measured `retired` node, or keep `#0` or a settled ancestor as a common root to bring in complementary `mature` frontier branches, reconstructible `retired` plateau branches, or interrupted partial snapshots (imported as immutable `retired` snapshots so new work opens a child branch). Referenced `shared/` docs remain available, and `knowledge_base/` entries can be imported across multiple `--reference` sessions.

Move an entire session directory (`outputs/<session>/`) to another machine using `--session path/to/session` to view history offline or resume work there:

```bash
forersi resume --session /data/runs/sglang-round1
```

If paths inside the moved folder still point to the old host, adjust them once in your opening prompt so the team continues on local resources.

## Steer a running team

Once a session is running, talk to the Coordinator in plain language in its chat pane whenever you want to shift priorities, adjust budgets, pause exploration, or assign different models.

- Priority shifts: Ask the Coordinator to drop a dead-end line of work, toggle `elastic_slots`, or stop a specific exploration branch.
- Live budget and team updates: Press `b` in `Work progress` to adjust time, token, or USD limits, per-harness caps, role concurrency and models, or `Quota auto-resume` without restarting running agents (you can also ask the Coordinator in chat).
- Built-in oversight: Watchdog sleeps at zero idle tokens during healthy runs and wakes on physical progress anomalies to audit raw diffs and exit codes, preempt-steer healthy slots, reset poisoned turns with clean Turn-1 briefings, and flag invalid measurements (while breakthrough knowledge notes are co-verified by Checker during promotion).
- On-demand sidecars: Run `sidecar-watchdog` against an existing session with `--reference <session>` to review progress externally, or run `sidecar-knowledge` offline to curate findings across sessions.

<details>
<summary>Run manual external experiments or clear unconfirmed cleanup</summary>

- External operator handoff: If benchmarks must run on an external cluster or under manual control, ask the Coordinator to omit the `Experimenter` role after any active team runs finish. When a node enters `queued_for_experiment`, inspect `<output-dir>/<session>/explorations/<id>-<name>/record.md` for its checkout path and evaluation request. Run the benchmark, stop any test processes, write narrative notes to `experiment_report.md` (`<= 1 MiB`), write structured metrics to `experiment_report.json`, and ask the Coordinator in chat to relay the result. Use `"status": "valid"` for full baseline-equivalent runs, `"reference"` for fast screens, `"failed"` with `"value": null` for crashed or truncated runs, or `"measurements": []` for qualitative checks.
- Clearing unconfirmed cleanup: When an interrupted experiment reports `resources_released: false`, ForeRSI holds the leased units and flags the node `Blocked` (`Experiment cleanup unconfirmed` in `Work progress` and `report.md`) so later runs do not collide with leftover processes. Verify on the host that processes, GPUs, and ports are free, then tell the Coordinator in chat to confirm cleanup so queued experiments continue without re-running valid measurements.

Sample `experiment_report.json`:

```json
{
  "exploration_id": "1",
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

</details>

## Inspect Work progress and report.md

Open any active or saved session to watch progress live in `Work progress` or inspect finished artifacts directly on disk.

### Work progress workspace

The left sidebar lists every agent pane, `Status: ...`, `[|| Pause]` / `[▶ Resume]`, `[■ Terminate]`, `[detach]`, `[⚙ Accounts & Budgets]`, and active or saved `Inner sessions` (such as `sidecar-checker`, `sidecar-watchdog`, or inner `task-*` runs under `rsi-default`). Click any item to switch panes (focusing a live child or `--ssh` session's `Coordinator` attaches directly to its native interactive CLI), or click `EN/中文` at the bottom to toggle interface language.

Keyboard shortcuts inside `Work progress`:

- Upper canvas tabs: Press `1` for `Exploration graph` or `2` for `Agent team`. In terminals with Kitty PNG graphics support (Ghostty, Kitty, WezTerm), chart-producing workflows keep `Progress charts` visible in the top bar from startup (press `3`). Click a member card in `Agent team` to jump straight to that agent's terminal pane.
- Graph controls: Click `[−]` / `[100%]` / `[+]` on the horizontal middle divider (or press `-`, `0`, `+`/`=`) to zoom, press `h`/`l` or `[`/`]` (uppercase `H`/`L` for larger steps) to pan horizontally, and click any exploration card to inspect its proposal, iteration logs, and experiment measurements.
- Lower detail tabs: Press `o` for `Overview`, `c` for `Cost & usage`, `m` for `Message space`, or `k` for `Task knowledge`. Selecting an exploration card reveals `Proposal` and `Experiments`; selecting a Watchdog card reveals `Watchdog report`.
- Quick actions: Press `b` to open `Accounts & Budgets`, `r` to resume a paused or interrupted session, or `Esc` / `Backspace` to return from an inner session back to its parent.

Inside `Progress charts`, switch X-axes between active runtime, evaluation step, USD cost, LLM calls, tokens, and compute time, or click `[PNG ↗]` to open a high-resolution static or animated PNG of the active chart in your OS viewer. On terminals without Kitty graphics (such as macOS `Terminal.app` or iTerm2), click any metric column header in `Overview` (`Benchmark comparison`) to open its PNG chart directly.

### Live report.md and charts

ForeRSI updates `<output-dir>/<session>/report.md` and `report_assets/` continuously whenever nodes finish measurements or branches converge:

- Overview & Metric progress: Summarizes the active goal, latest Watchdog link, and baseline vs strongest score per condition and metric.
- Efficiency and cost: Breaks down active runtime, experiment compute (wall-clock and device unit-time), deduplicated LLM token counts across forks, call counts, and estimated USD cost by role, model, and exploration node.
- Explorations, Knowledge base & Measurements: Lists key nodes (baseline, active, leading, mature, and recent attempts; complete unpruned history lives in `explorations/lineage.sqlite3`), promoted domain and meta-knowledge entries, condition-grouped measurement tables, and any stopped branches or unconfirmed experiment cleanups.
- Progress charts: Pairs adopted milestone progression with full search trajectory in both SVG and animated PNG formats, alongside collapsible alternate X-axis views by active runtime and evaluation step.
