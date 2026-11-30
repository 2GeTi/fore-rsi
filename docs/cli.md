# ForeRSI CLI Reference

English | [简体中文](cli_zh.md)

Reference for `fore-rsi` commands, options, exit codes, and session files. For task authoring, backend sign-in, runtime steering, and `Work progress` usage, see the [User Guide](guide.md).

## Synopsis

```text
fore-rsi [SESSION_OPTIONS] [WORKFLOW_OPTIONS] [LOGGING_OPTIONS] [run]
fore-rsi [SESSION_OPTIONS] [--model STR] [--effort LEVEL] [--max-attempts INT] [--max-rounds-without-progress N] [LOGGING_OPTIONS] resume
fore-rsi [LOGGING_OPTIONS] [--cache-dir PATH] list
fore-rsi [LOGGING_OPTIONS] [--cache-dir PATH] stop --session NAME
fore-rsi [LOGGING_OPTIONS] [--cache-dir PATH] delete --session NAME
fore-rsi -h | --help
fore-rsi --version
```

Option names accept hyphens (`--max-attempts`) or underscores (`--max_attempts`). Values can be passed as `--option VALUE` or `--option=VALUE`.

## Commands

### Default action and `run`

Start a new workflow session or reopen `Work progress` for an existing session:

```bash
# Start a new session, or open Work progress if sglang-throughput already exists
fore-rsi --session sglang-throughput

# Explicitly start a new session with a task file (requires an unused session name)
fore-rsi run --session sglang-throughput \
  --task tasks/inference-optimization/sglang-throughput.md
```

- Requires an interactive terminal (`stdin` and `stdout` connected to a TTY).
- Omitting the positional command starts a new workflow when the session name (`default` if `--session` is omitted) has no saved `workflow.json`, or opens `Work progress` when `workflow.json` already exists and no workflow options were supplied. If the existing session is stopped and backend credentials are available, ForeRSI mounts the Coordinator in standby so you can resume execution anytime by pressing `R` in `Work progress` or messaging the Coordinator.
- Passing `run` or any workflow option (`--workflow`, `--task`, `--harness`, `--model`, `--effort`, `--max-attempts`, `--max-rounds-without-progress`) without `resume` requests a new workflow and fails with exit code `2` (or `1` if only a terminal snapshot exists) when the session name is already in use.
- Before creating a new session, ForeRSI installs the selected backend CLI if absent and runs its credential check (`ensure_authenticated`), prompting interactively in the terminal when login or workspace trust is required.
- Inside the attached ForeRSI terminal, all session panes are managed as a single workspace: press `Ctrl+B` then `q` to detach while keeping the session running, or press `Ctrl+C` twice in a live or standby workspace (once in an offline archived view) to stop the workflow and terminal server while retaining checkpoints and session files.

### `resume`

Resume an existing workflow session from its saved task revisions, active elapsed timer, fork seeds, and workgroup checkpoints:

```bash
# Resume the default session or a named session
fore-rsi resume --session sglang-throughput

# Optionally override entry model/effort or retry budgets when resuming
fore-rsi resume --session sglang-throughput --model gpt-5.4 --effort high
```

- Requires an interactive terminal and an existing saved session (`default` when `--session` is omitted); exits with code `2` if the session does not exist or if `--workflow`, `--task`, or `--harness` is supplied.
- Reattaches directly when the session is already `running`, or verifies backend CLI authentication and resumes execution when `stopped`, `interrupted`, `failed`, or `completed`.
- Continues in-flight exploration workgroups, candidate checkouts, and queued/interrupted experiments automatically when no task-wide stop was latched (having Experimenters inspect and clean up interrupted test resources on restart), or opens in interactive Coordinator mode when a prior `time_budget`, `stop_conditions`, or user `stop_workflow` (`operator`) latch or `completed` state awaits updated user instructions.

### `list`

List registered workflow sessions across saved storage bindings, unbound workflow records under `--cache-dir`, and local terminal sessions:

```bash
fore-rsi list
```

`list` runs in both interactive and non-interactive shells, writes a four-column table (`SESSION`, `WORKFLOW`, `WORKFLOW_STATE`, `TERMINAL_SERVER`) to `stdout`, does not accept `--session` or workflow options, and never modifies saved session files.

`WORKFLOW_STATE` values:

| Value | Meaning |
| --- | --- |
| `running` | Saved state is `running`, and the local host process matching the recorded PID and creation timestamp is alive |
| `completed` | Workflow finished all scheduled work normally |
| `stopped` | Workflow stopped cleanly via `fore-rsi stop`, `Ctrl+C`, a Coordinator stop/pause request, an elapsed time budget, a confirmed stop condition, or a resumable quota/network pause |
| `failed` | Workflow host exited with an unhandled exception |
| `interrupted` | Saved state is `running`, but the recorded host process exited or its PID was reused without recording shutdown |
| `unknown` | Host PID or creation timestamp is missing, or the OS denied process inspection |
| `—` | No `workflow.json` record or saved state exists for this session |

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
fore-rsi stop --session sglang-throughput
```

- Works in both interactive and non-interactive shells.
- Requires `--session NAME` (pass `--session default` to stop the default session).
- Resolves the session's bound cache directory automatically, waits for cooperative workflow cleanup before stopping the terminal server, and prints `stopped session NAME` to `stdout`.
- Stopping an already stopped session succeeds with exit code `0`; an unknown session name exits with code `1`.

### `delete`

Stop a named session and delete its workflow directory, native agent conversations, terminal session, and storage binding:

```bash
fore-rsi delete --session sglang-throughput
```

- Works in both interactive and non-interactive shells.
- Requires `--session NAME` and rejects the reserved `default` session.
- Waits for workflow shutdown and cleanup, deletes the terminal session, removes native agent transcripts created for the workflow, deletes `<cache-dir>/workflows/<session>/` and its entry in `sessions.sqlite3`, and prints `deleted session NAME` to `stdout`.
- Also cleans up sessions that exist on only the workflow side or only the terminal side. If workflow shutdown fails, retains the workflow directory and storage binding.
- Preserves project files outside `<cache-dir>/workflows/<session>/` as well as personal agent CLI settings and conversation history created outside ForeRSI.

## Options

### General and session options

| Option | Default | Description |
| --- | --- | --- |
| `-h`, `--help` | — | Print CLI usage and exit with code `0` |
| `--version` | — | Print `fore-rsi <version>` to `stdout` and exit with code `0` |
| `--session STR` | `default` (required for `stop` and `delete`; rejected by `list`) | Session identifier shared by the workflow record and ForeRSI terminal workspace; must be a single directory name |
| `--cache-dir PATH` | `./cache` | Storage root for a new session or unbound `list` scan. Relative paths resolve from the current Git repository root (or working directory outside Git). Once created, each session name stays bound to its original cache directory for the current user |

### Workflow options

`--workflow`, `--task`, and `--harness` apply only when starting a new session (`run` or default launch). `--model`, `--effort`, `--max-attempts`, and `--max-rounds-without-progress` also work with `resume` to override saved settings. Passing workflow options with `list`, `stop`, or `delete` exits with code `2`.

| Option | Default | Description |
| --- | --- | --- |
| `--workflow NAME \| MODULE:CLASS` | `default` | Registered workflow name (`default` or an installed `fore_rsi.workflows` entry-point plugin) or Python `module:ClassName` import target resolved from the working directory or project root |
| `--task PATH` | None | Markdown task file resolved relative to the current working directory and sent automatically to the entry agent at startup |
| `--harness {pi,codex,claude,antigravity}` | `pi` | Default native agent CLI runtime for the entry agent and roles without an explicit `harness` allocation (`agy` is accepted as an alias for `antigravity`) |
| `--model STR` | Backend default | Model identifier passed to the entry agent (such as the Coordinator in `default`) |
| `--effort {off,minimal,low,medium,high,xhigh,max}` | Backend default | Reasoning effort level passed to the entry agent |
| `--max-attempts INT` | `3` | Maximum attempts (minimum `1`, including the initial try) per required tool submission, direction proposal round, implementation review, or cumulative workgroup finish review |
| `--max-rounds-without-progress N` | `3` | Positive integer setting how many consecutive rounds without Checker-verified progress an exploration branch may run before stopping in `default` |

### Logging options

| Option | Default | Description |
| --- | --- | --- |
| `--log-level {TRACE,DEBUG,INFO,SUCCESS,WARNING,ERROR,CRITICAL}` | `INFO` | Minimum Python diagnostic log level |
| `--log-file PATH` | `<cache-dir>/workflows/<session>/workflow.log` for workflow hosts; none for foreground CLI commands | Append UTF-8 diagnostics to `PATH`, creating missing parent directories (`--help` and `--version` do not create log files) |
| `--log-format {text,json}` | `text` | Diagnostic log format written to `stderr` and `--log-file`. Command results remain on `stdout` |

## Exit status

| Code | Condition |
| --- | --- |
| `0` | Command succeeded, or `--help` / `--version` completed |
| `1` | Runtime or shutdown error, cancelled sign-in or workspace trust, concurrent session lock conflict, unknown session on `stop`/`delete`, or multiple failed native subprocesses |
| `2` | CLI usage or validation error: invalid flag, incompatible command/option combination, missing `--task` file, invalid `--workflow` or `--harness`, non-interactive terminal when opening a session, or existing workflow session on `run` |
| `130` / `128 + N` | Interrupted by `Ctrl+C` (`SIGINT`, `130`) or terminated by signal `N` (`SIGTERM`, `SIGHUP`, `SIGBREAK`) |
| Subprocess code | Exit status propagated from a single failed native subprocess |

## Session directory layout

Each workflow session stores its state, logs, exploration database, and reports under `<cache-dir>/workflows/<session>/`:

```text
<cache-dir>/workflows/<session>/
├── workflow.json
├── workflow.log
├── checkpoint.json
├── task_revision_1.json
├── task_elapsed.json
├── task_stop.json
├── report.md
├── code/
├── figures/
│   └── progress/
├── exploration_pool/
│   ├── exploration_status.sqlite3
│   └── <id>-<name>/
│       ├── progress.md
│       ├── exploration_record.md
│       └── experiment_report.json
├── watchdog_reports/
│   ├── published.json
│   └── <watchdog>-review-<n>/
└── harnesses/
    └── <harness>/
```

| Path | Contents |
| --- | --- |
| `workflow.json` | Session name, workflow name, selected harness, recorded state, and host process PID and creation timestamp |
| `workflow.log` | Default Python diagnostic log for the detached workflow host |
| `checkpoint.json` | Saved workgroup, fork-snapshot, and subflow resume state for `fore-rsi resume` (`default` workflow) |
| `task_revision_<N>.json` | Immutable task declarations published by the Coordinator in revision order (`default` workflow) |
| `task_elapsed.json` | Accumulated active runtime seconds across starts and resumes (`default` workflow) |
| `task_stop.json` | Latched task-wide stop cause (`deadline`, `condition`, or `operator`), reason, revision number, and evidence when triggered |
| `report.md` | Live task report with exploration table, baseline `#0` comparisons, chart embeds, and CSV links (`default` workflow) |
| `code/` | Isolated candidate source checkouts and worktrees claimed by Explorers (`default` workflow) |
| `figures/progress/` | Generated PNG milestone and search charts plus companion `.csv` measurement tables |
| `exploration_pool/exploration_status.sqlite3` | SQLite database backing the exploration lineage graph, measurements, and live scheduling status |
| `exploration_pool/<id>-<name>/` | Per-exploration directory containing `progress.md`, `exploration_record.md`, and `experiment_report.json` |
| `watchdog_reports/` | `published.json` index and per-review directories containing Watchdog Markdown reports |
| `harnesses/<harness>/` | Per-member runtime bindings, IPC endpoints, role prompt files, and local session metadata |

ForeRSI also keeps user-level session storage bindings in `<user-state-dir>/fore-rsi/sessions.sqlite3` (via `platformdirs`) and the shared UI language preference in `~/.config/fore-rsi/ui-language` (`$XDG_CONFIG_HOME/fore-rsi/ui-language` when set, or `%APPDATA%\fore-rsi\ui-language` on Windows).
