<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# ForeRSI CLI Reference

English | [简体中文](cli_zh.md)

Reference for `forersi` commands, options, exit codes, and session files. For task authoring, backend sign-in, runtime steering, and `Work progress` usage, see the [User Guide](guide.md).

## Synopsis

```text
forersi [SESSION_OPTIONS] [--ssh HOST] [LOGGING_OPTIONS]
forersi [SESSION_OPTIONS] [--detach] [WORKFLOW_OPTIONS] [LOGGING_OPTIONS] [run]
forersi [SESSION_OPTIONS] [--ssh HOST] [--detach] [--workflow SPEC] [--cache-dir PATH] [--model STR] [--effort LEVEL] [--max-attempts INT] [--[no-]elastic-slots] [--[no-]auto-resume-on-quota-reset] [LOGGING_OPTIONS] resume
forersi [LOGGING_OPTIONS] [--ssh HOST] [--output-dir PATH] list
forersi [LOGGING_OPTIONS] [--ssh HOST] [--output-dir PATH] stop --session NAME | DIR
forersi [LOGGING_OPTIONS] [--output-dir PATH] delete --session NAME | DIR
forersi -h | --help
forersi --version
```

Option names accept hyphens (`--max-attempts`) or underscores (`--max_attempts`). Values can be passed as `--option VALUE` or `--option=VALUE`. Every `forersi` command can also be invoked through the `fore-rsi` or `frsi` aliases.

## Commands

### Default action and `run`

Start a new workflow session or reopen `Work progress` for an existing session:

```bash
# Start a new session, or open Work progress if sglang-throughput already exists
forersi --session sglang-throughput

# Explicitly start a new inference session with backend, model, and task file (requires an unused session name)
forersi run --session sglang-throughput \
  --workflow task-inference \
  --harness pi \
  --model gpt-5.4 \
  --task tasks/inference/sglang-throughput.md

# Start a fresh session with one or more prior sessions visible as read-only references
forersi --session sglang-round2 \
  --workflow task-inference \
  --reference sglang-throughput sglang-baseline-exp \
  --task tasks/inference/sglang-throughput.md
```

- Requires an interactive terminal (`stdin` and `stdout` connected to a TTY) unless `--detach` is passed. With `--detach`, ForeRSI starts the session's terminal server and workflow host in the background (requiring pre-configured non-interactive backend credentials), prints the started session path to `stdout`, and returns immediately without attaching a foreground UI, which is also safe to run from automation scripts or an outer `--workflow rsi-default` session.
- Omitting the positional command starts a new workflow when the session name (`default` if `--session` is omitted) has no saved `runtime/workflow.json`, or opens the existing session when `runtime/workflow.json` already exists and no conflicting `--workflow`, `--task`, `--harness`, or `--reference` flag was supplied. If the existing session is stopped and backend credentials are available, ForeRSI mounts the Coordinator and saved teammates as zero-PTY dormant panes in standby (activating native CLIs on demand when focused) so you can inspect progress without background CLI overhead and resume execution anytime by clicking `▶ Resume` in the left sidebar or messaging the Coordinator.
- Passing `run` (or supplying a different `--workflow`, `--task`, `--harness`, or `--reference` when the session already exists) fails with exit code `2` (or `1` if only a terminal snapshot exists) when the session name is already in use.
- Before creating a new session, ForeRSI installs the selected backend CLI if absent and runs its credential check (`ensure_authenticated`), prompting interactively in the terminal when login or workspace trust is required.
- Inside the attached ForeRSI terminal, all session panes are managed as a single workspace: click `detach` in the bottom-left sidebar (or press `Ctrl+B` then `q`) to return to your shell while keeping an active `running` session executing in the background (if the session is stopped or completed and not resumed, detaching closes the idle standby host and terminal server automatically), press `Ctrl+C` twice in a live running workspace to stop the workflow and terminal server while retaining checkpoints and session files, or press `Ctrl+C` once in a standby or offline archived view to exit.

### `resume`

Resume an existing workflow session from its saved task revisions, active elapsed timer, shared documents, and workgroup checkpoints:

```bash
# Resume the default session or a named session
forersi resume --session sglang-throughput

# Optionally override workflow, entry model/effort, or retry budgets when resuming
forersi resume --session sglang-throughput --model gpt-5.4 --effort high
forersi resume --session sglang-throughput --workflow outputs/rsi-inference/workspaces/1-streamlined-inference
```

- Requires an interactive terminal unless `--detach` is passed, and requires an existing saved session (`default` when `--session` is omitted); exits with code `2` if the session does not exist or if `--task`, `--harness`, or `--reference` is supplied.
- Reattaches directly when the session is already `running`, or verifies backend CLI authentication and resumes execution when `stopped`, `interrupted`, `failed`, or `completed`.
- Continues in-flight exploration workgroups, candidate checkouts, and queued/interrupted experiments automatically when no task-wide stop was latched (having Experimenters inspect and clean up interrupted test resources on restart), or opens in interactive Coordinator mode when a prior `time_budget`, `token_budget`, `cost_budget`, `stop_conditions`, or user `stop_workflow` (`operator`) latch or `completed` state awaits updated user instructions.

### `list`

List registered workflow sessions across saved storage bindings, unbound workflow records under `--output-dir`, and local terminal sessions:

```bash
forersi list
```

`list` runs in both interactive and non-interactive shells, writes a four-column table (`SESSION`, `WORKFLOW`, `WORKFLOW_STATE`, `TERMINAL_SERVER`) to `stdout`, does not accept `--session` or workflow options, and never modifies saved session files.

`WORKFLOW_STATE` values:

| Value | Meaning |
| --- | --- |
| `running` | Saved state is `running`, and the local host process matching the recorded PID and creation timestamp is alive |
| `completed` | Workflow finished all scheduled work normally |
| `stopped` | Workflow stopped cleanly via `forersi stop`, `Ctrl+C`, a Coordinator stop/pause request, an elapsed time, token, or cost budget, a confirmed stop condition, or a resumable quota/network pause |
| `failed` | Workflow host exited with an unhandled exception |
| `interrupted` | Saved state is `running`, but the recorded host process exited or its PID was reused without recording shutdown |
| `incompatible` | Saved session record or store uses a superseded or corrupted schema; remove it with `forersi delete --session NAME` |
| `unknown` | Host PID or creation timestamp is missing, or the OS denied process inspection |
| `—` | No `runtime/workflow.json` record or saved state exists for this session |

`TERMINAL_SERVER` values:

| Value | Meaning |
| --- | --- |
| `running` | Session terminal server is active |
| `stopped` | Session terminal snapshot exists on disk and its server is stopped |
| `unavailable` | Session terminal exists, but connecting to its server returned an error |
| `—` | No terminal session exists for this name |

### `stop`

Stop a named session's workflow host and terminal server while retaining all session data and storage bindings:

```bash
forersi stop --session sglang-throughput
```

- Works in both interactive and non-interactive shells.
- Requires `--session NAME | DIR` (pass `--session default` to stop the default session, or a single remote `NAME` when paired with `--ssh`).
- Resolves the session's bound output directory automatically, waits for cooperative workflow cleanup before stopping the terminal server, and prints `stopped session NAME` to `stdout`.
- Stopping an already stopped session succeeds with exit code `0`; an unknown session name exits with code `1`.

### `delete`

Stop a named session and delete its session output directory, native agent conversations, terminal session, and storage binding:

```bash
forersi delete --session sglang-throughput
```

- Works in both interactive and non-interactive shells.
- Requires `--session NAME | DIR` (pass `--session default` to delete the default session).
- Waits for workflow shutdown and cleanup, deletes the terminal session, removes native agent transcripts created for the workflow, deletes `<output-dir>/<session>/` and its entry in `sessions.sqlite3`, prunes stale Git worktree links inside `<cache-dir>/repos/`, and prints `deleted session NAME` to `stdout`.
- Also cleans up sessions that exist on only the workflow side or only the terminal side. If workflow shutdown fails, retains the session directory and storage binding.
- Preserves reusable assets in `--cache-dir`, project files outside `<output-dir>/<session>/`, and personal agent CLI settings and conversation history created outside ForeRSI.

### Cross-machine session migration

Every `<output-dir>/<session>/` directory stays self-contained on disk while running and when paused. Copy a session folder directly to another computer (via `scp -r`, `rsync`, `cp -r`, or your file manager) and pass its folder name or folder path to `--session` or `--reference`, with no separate `export` or `import` command needed:

```bash
# Open or resume a copied session folder directly by directory path
forersi --session ~/Downloads/sglang-throughput
forersi resume --session ~/Downloads/sglang-throughput

# Or place the folder under ./outputs/ (or your current directory) and pass its folder name
forersi resume --session sglang-throughput
```

- ForeRSI snapshots external task Markdown files, external directory-based workflow specifications, external `#0` baseline workspaces (`workspaces/0-portable`), and external CLI transcripts inside `<output-dir>/<session>/` automatically as the session runs so even mid-run or crash-interrupted session folders can be copied directly.
- Opening, resuming, or referencing a relocated session folder automatically clears foreign-host locks and transient control markers, rebases saved task/workflow/cache/subworkflow/SQLite workspace paths and Git worktree metadata to the destination host, and rotates unreachable source-host CLI thread IDs into `.history-ids` while preserving full transcripts and token usage. Primary sessions opened via `--session` are registered in `sessions.sqlite3`, whereas `--reference` mounts prior session folders read-only without modifying `sessions.sqlite3` (`forersi list` inspects sessions read-only without mutating files on disk).

### Remote server monitoring with `--ssh`

Monitor and control a session running on a remote SSH host while rendering the full `Work progress` workspace locally on your machine:

```bash
# List sessions registered on a remote GPU server
forersi list --ssh user@gpu-server

# Stream compact session deltas over SSH and render Work progress locally
forersi --ssh user@gpu-server --session sglang-throughput

# Resume or stop a remote session from your local machine
forersi resume --ssh user@gpu-server --detach --session sglang-throughput
forersi stop --ssh user@gpu-server --session sglang-throughput
```

- Uses a single persistent `ssh` stdio stream without opening server ports or installing extra daemons, transferring compressed JSON/Markdown deltas, atomic SQLite snapshots of `explorations/lineage.sqlite3`, and tail-bounded agent transcripts into `<user-state-dir>/remote_sessions/`.
- Renders `Work progress`, interactive 2D graphs, high-DPI Matplotlib PNG charts, and saved member transcripts natively on your local terminal, and forwards local `Pause`, `Terminate`, `Resume`, budget updates, and quota auto-resume preferences back to the remote session. Detaching or closing the local viewer leaves the remote server workflow running.

## Options

### General and session options

| Option | Default | Description |
| --- | --- | --- |
| `-h`, `--help` | — | Print CLI usage and exit with code `0` |
| `--version` | — | Print `forersi <version>` to `stdout` and exit with code `0` |
| `--session NAME \| DIR` | `default` (required for `stop` and `delete`; rejected by `list`) | Session name or local session directory path (auto-rebased and registered in place; single remote session name when paired with `--ssh`) |
| `--ssh HOST` | — | Remote SSH target (`[user@]host` or SSH config alias) whose session data is streamed incrementally and rendered locally (supported by default view, `list`, `resume`, and `stop`) |
| `--output-dir PATH` | `./outputs` | Root directory for per-session deliverables and runtime state (`<output-dir>/<session>/`) and unbound `list` scans. Relative paths resolve from the current Git repository root (or working directory outside Git). Once created, each session name stays bound to its original output directory for the current user |
| `--cache-dir PATH` | `./cache` | Shared reusable cache root across branches and sessions (`repos/`, `build/`, `envs/`, `workflows/<workflow>/`). Accepted on new runs and `resume`; preserved when deleting a session |
| `--detach` | `false` | Launch or resume the session's terminal server and workflow host in the background without attaching a foreground TUI (`run`, default new-session launch, and `resume` only; rejected by `list`, `stop`, and `delete`, and requires `forersi resume --detach --session NAME` when targeting an existing session) |

### Workflow options

`--task`, `--harness`, and `--reference` apply only when starting a new session (`run` or default launch). `--workflow`, `--model`, `--effort`, `--max-attempts`, `--elastic-slots`, `--auto-resume-on-quota-reset`, and `--cache-dir` also work with `resume` to override saved settings. Passing workflow options with `list`, `stop`, or `delete` exits with code `2`.

| Option | Default | Description |
| --- | --- | --- |
| `--workflow NAME \| DIR \| FILE.py[:CLASS] \| MODULE:CLASS` | `task-default` | Self-declared built-in workflow (`task-default`, `task-inference`, `rsi-default`, `forersi-maintain`, `sidecar-checker`, `sidecar-watchdog`, or `sidecar-knowledge`), installed `forersi.workflows` plugin, workflow directory containing `workflow.py` (with optional `agents/`, `subflows/`, sibling `.py` modules, `prompts/`, and `knowledge_base/`), `<path/to/file.py>[:ClassName]` module, or Python `module:ClassName` target |
| `--task PATH \| NAME` | None | Markdown task file (resolved relative to the current working directory) or built-in starter task (`house-prices-cpu`, `house-prices-cpu_zh`), sent automatically to the entry agent at startup |
| `--reference SESSION [SESSION ...]` | None | One or more existing prior session names or session directory paths exposed read-only (`report.md`, `explorations/`, `workspaces/`, `knowledge_base/`, `shared/`) so the new team can seed `#0` directly from the strongest compatible node (reconstructing reclaimed checkouts from `workspace.patch` or Git snapshots when needed without re-running `#0` benchmarks), adopt complementary `mature` frontier nodes, reconstructible `retired` plateau/stepping-stone branches, immutable partial/queued work-in-progress snapshots, and `knowledge_base/` entries, or inspect code and findings without mutating earlier sessions. Accepts space-separated values (`--reference s1 s2`) or repeated `--reference` flags |
| `--harness {pi,codex,claude,agy}` | `pi` | Default native agent CLI runtime for the entry agent and roles without an explicit `harness` allocation (`antigravity` is also accepted as an alias) |
| `--model STR` | Backend default | Model identifier passed to the entry agent (such as the Coordinator in `task-default`) |
| `--effort {off,minimal,low,medium,high,xhigh,max}` | Backend default | Reasoning effort level passed to the entry agent |
| `--max-attempts INT` | `3` | Maximum attempts (minimum `1`, including the initial try) per required tool submission, direction proposal round, implementation review, or cumulative workgroup finish review |
| `--elastic-slots` | `false` | Allow role pools whose members passively wait on downstream work to open elastic slots up to `2 * quota` (can also be overridden per team via `agent_team.elastic_slots` or per role via `AgentAllocation.elastic_slots`) |
| `--auto-resume-on-quota-reset` | `false` | Automatically resume a quota-paused session once the provider's quota reset window elapses (across hourly, multi-day, or billing-cycle windows) and recover an active root host from unexpected OS-level kills (`SIGKILL` / OOM) with bounded crash-loop protection (`--no-auto-resume-on-quota-reset` keeps it disabled so fresh quota is never consumed unattended; also toggleable live in Accounts & budgets or via `constraints.auto_resume_on_quota_reset`) |

### Logging options

| Option | Default | Description |
| --- | --- | --- |
| `--log-level {TRACE,DEBUG,INFO,SUCCESS,WARNING,ERROR,CRITICAL}` | `INFO` | Minimum Python diagnostic log level |
| `--log-file PATH` | `<output-dir>/<session>/runtime/workflow.log` for workflow hosts; none for foreground CLI commands | Append UTF-8 diagnostics to `PATH` with automatic `64 MB` rotation (`5` files retained), creating missing parent directories (`--help` and `--version` do not create log files) |
| `--log-format {text,json}` | `text` | Diagnostic log format written to `stderr` and `--log-file`. Command results remain on `stdout` |

## Exit status

| Code | Condition |
| --- | --- |
| `0` | Command succeeded, or `--help` / `--version` completed |
| `1` | Runtime or shutdown error, cancelled sign-in or workspace trust, concurrent session lock conflict, unknown session on `stop`/`delete`, or multiple failed native subprocesses |
| `2` | CLI usage or validation error: invalid flag, incompatible command/option combination, missing `--session` on `stop`/`delete`, missing `--task` file, invalid `--workflow` or `--harness`, non-interactive terminal when opening a session, or existing workflow session on `run` |
| `130` / `128 + N` | Interrupted by `Ctrl+C` (`SIGINT`, `130`) or terminated by signal `N` (`SIGTERM`, `SIGHUP`, `SIGBREAK`) |
| Subprocess code | Exit status propagated from a single failed native subprocess |

## Storage layout

ForeRSI separates per-session deliverables (`--output-dir`), cross-session reusable assets (`--cache-dir`), and user-level configuration and daemon state.

### Session output directory (`<output-dir>/<session>/`)

User-facing reports, exploration records, and candidate workspaces sit at the session root, while internal host records, checkpoints, and CLI adapter files are grouped under `runtime/`:

```text
<output-dir>/<session>/
├── report.md
├── report_assets/
├── explorations/
│   ├── frontier_brief.md
│   ├── lineage.sqlite3
│   └── <id>-<name>/
│       ├── progress.md
│       ├── record.md
│       ├── experiment_report.md
│       ├── experiment_report.json
│       ├── workspace.patch
│       └── artifacts/
├── shared/
│   ├── target_profile.md
│   └── experiment_runbook.md
├── workspaces/
│   └── <id>-<name>/
├── subworkflows/
│   ├── sidecar-checker/
│   └── sidecar-watchdog/
├── watchdog/
│   ├── published.json
│   └── <watchdog>-review-<n>.md
├── knowledge_base/
│   ├── knowledge/
│   │   ├── index.md
│   │   └── <category>/<slug>.md
│   └── meta-knowledge/
│       ├── index.md
│       └── <category>/<slug>.md
└── runtime/
    ├── workflow.json
    ├── workflow.log
    ├── usage.json
    ├── task/
    │   ├── revision_1.json
    │   ├── elapsed.json
    │   └── stop.json
    ├── workflow/
    │   ├── checkpoint.json
    │   └── drafts/
    ├── ephemeral_subagents/
    └── harnesses/
        └── <harness>/
```

| Path | Contents |
| --- | --- |
| `report.md` | Live task report with exploration table, baseline `#0` comparisons, and chart embeds (`task-default` workflow) |
| `report_assets/` | Generated PNG milestone and search charts (`task-default` workflow) |
| `explorations/lineage.sqlite3` | SQLite database backing the exploration graph, measurements, and live scheduling status, paired with `explorations/frontier_brief.md` rendering the multi-hop exploration graph, all `mature` nodes with Pareto multi-metric summaries, active and recent branches, and synthesis context (`task-default` workflow) |
| `explorations/<id>-<name>/` | Per-exploration directory containing `progress.md`, `record.md`, `experiment_report.md`, `experiment_report.json`, per-item `artifacts/`, and `workspace.patch` when a retired workspace is reclaimed |
| `shared/` | Cross-workgroup message space holding reusable `target_profile.md`, `experiment_runbook.md`, steady-state `profiles/`, and shared `benchmarks/` |
| `workspaces/<id>-<name>/` | Isolated candidate checkouts and linked Git worktrees matching exploration IDs (`task-default` workflow) |
| `subworkflows/` | Sidecar (`sidecar-checker`, `sidecar-watchdog`, `sidecar-knowledge`) and child subworkflow sessions mounted inside the parent session |
| `watchdog/` | `published.json` index and Watchdog Markdown review files (`<watchdog>-review-<n>.md`) |
| `knowledge_base/` | Optional session-distilled `knowledge/` (verified domain mechanisms and falsified hypotheses) and `meta-knowledge/` (Watchdog and team process lessons), sharing the same 5-section Markdown layout as built-in workflow baselines |
| `runtime/workflow.json` | Session name, workflow target, selected harness, bound `cache_dir`, recorded state, and host process PID and creation timestamp |
| `runtime/workflow.log` | Default Python diagnostic log for the detached workflow host |
| `runtime/usage.json` | Deduplicated LLM token counts, estimated USD cost by member/role/model (including native subagents and `delegate_subagent` calls), active runtime, and experiment compute summary |
| `runtime/task/` | Immutable `revision_<N>.json` declarations, `elapsed.json` active timer, and optional `stop.json` latch |
| `runtime/workflow/` | Workflow-owned internal checkpoints (`checkpoint.json`) and transient `.md` submission `drafts/` |
| `runtime/ephemeral_subagents/` | Per-invocation Markdown audit logs for headless `delegate_subagent` runs |
| `runtime/harnesses/<harness>/` | Per-member native CLI session bindings, IPC endpoints, role prompt files, and study markers |

### Shared reusable cache (`<cache-dir>/`)

Reusable assets shared across branches and sessions live under `--cache-dir` (default `./cache`) and remain intact when individual sessions are deleted:

| Path | Contents |
| --- | --- |
| `<cache-dir>/repos/` | Cached Git repositories shared across branches and sessions via linked `git worktree` checkouts |
| `<cache-dir>/build/` | Persistent compiler, kernel, and JIT caches reused across local checks and evaluations |
| `<cache-dir>/envs/` | Shared virtual environments and local evaluation toolchains |
| `<cache-dir>/workflows/<workflow>/` | Workflow-specific cross-session caches owned by custom workflows |

### User configuration and state

Static user configuration lives in `~/.config/forersi/` (`$XDG_CONFIG_HOME/forersi` when set, or `%APPDATA%\forersi` on Windows), including `config.toml` (terminal settings), `pricing.toml` (optional per-model USD rate overrides), and `ui-language`. Runtime user state for both Python and `forersi-terminal` (`sessions.sqlite3`, `session-locks/`, and `sessions/<session>/` terminal sockets, snapshots, and logs) is unified under `~/.local/state/forersi/` (`$XDG_STATE_HOME/forersi` when set, or `%LOCALAPPDATA%\forersi` on Windows).

When opening an interactive local desktop workspace from a terminal without inline Kitty PNG graphics, ForeRSI automatically launches an installed GPU terminal (`ForeRSI.app` wrapping `Ghostty.app`, `kitty.app`, or `WezTerm.app` on macOS; `ghostty`, `kitty`, or `wezterm` on Linux desktop; `wezterm-gui.exe` on Windows). Set `FORERSI_HOST_TERMINAL` to `ghostty`, `kitty`, `wezterm`, `iterm` on macOS, or `current` to stay in the calling terminal (`auto` by default).
