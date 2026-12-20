<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# CLI Reference

English | [简体中文](cli_zh.md)

Command syntax, options, environment variables, exit codes, and session directory layout for `forersi` (with aliases `fore-rsi` and `frsi`).

- Task setup & Work progress: see the [User Guide](guide.md)
- Custom workflows & layers: see [Workflows](workflows.md)

## Command synopsis

```text
forersi [OPTIONS] [{run,resume,list,stop,delete}]
forersi --version
forersi --help
```

Omitting the subcommand starts a new session if `--session` does not exist yet on disk, attaches live if the session is already running, or opens `Work progress` in standby viewer mode when a compatible saved session is not running (`stopped` / paused, `interrupted`, `failed`, or `completed`). Use `resume` to continue a saved session immediately instead of opening in standby.

## Session commands

| Subcommand | Behavior |
| --- | --- |
| Default (no subcommand) | Starts a new session if absent, attaches live if running, or opens in standby viewer mode if saved and not running |
| `run` | Requires a new session name or empty target directory and starts running immediately |
| `resume` | Continues a saved session (`stopped`, `interrupted`, `failed`, or `completed`) from its latest checkpoint, or attaches if already `running` (supports `--detach` and `--ssh`) |
| `list` | Prints known local or remote `--ssh` sessions and statuses (rejects `--session`) |
| `stop` | Stops a running local or remote `--ssh` workflow host cleanly (requires `--session`) |
| `delete` | Stops any active host, deletes the session folder and workflow transcripts, and keeps `--cache-dir` (requires `--session`) |

Start a new detached session:

```bash
forersi run --session sglang-opt --task tasks/inference/sglang-throughput.md --detach
```

Output:

```text
Started detached session 'sglang-opt' (/path/to/outputs/sglang-opt).
```

List local sessions:

```bash
forersi list
```

Output columns:

```text
SESSION       WORKFLOW       WORKFLOW_STATE  TERMINAL_SERVER
sglang-opt    task-default   running         running
```

Status values shown by `forersi list` and `forersi list --ssh`:

| Column | Values |
| --- | --- |
| `WORKFLOW_STATE` | `running`, `completed`, `stopped`, `failed`, `interrupted` (recorded running after host exit), `incompatible` (corrupted or superseded saved format), `unknown`, `—` |
| `TERMINAL_SERVER` | `running`, `stopped`, `unavailable` (local server unreachable), `—` |
| `REMOTE_STATUS` (`--ssh`) | `running`, `standby` (remote viewer active without running workflow), `stopped`, `—` |

Resume, stop, or inspect a session over SSH without transferring workspace files eagerly:

```bash
forersi list --ssh gpu-box
forersi resume --ssh gpu-box --session sglang-opt --detach
forersi --ssh gpu-box --session sglang-opt
forersi stop --ssh gpu-box --session sglang-opt
```

`--ssh` accepts `list`, `resume`, `stop`, or default attachment (`--detach` requires `resume`), and rejects `run`, `delete`, and startup or override options such as `--task`, `--harness`, or `--model`. Foreground `--ssh` streams deltas to a local mirror under `<user_state_dir>/remote_sessions/` and prints `REMOTE_STATUS` in `forersi list --ssh`.

Click `[detach]` in the sidebar footer or press `Ctrl+B` then `q` to close the viewer while keeping a running session active in the background. Pressing `Ctrl+C` twice in short succession inside an attached running session stops the workflow host cleanly. When the session is paused, in standby, finished, or viewing an archived run, a single `Ctrl+C` exits the viewer.

## General and session options

| Option | Default | Description |
| --- | --- | --- |
| `-h`, `--help` | — | Print help text and exit `0` |
| `--version` | — | Print installed `forersi` version and exit `0` |
| `--session NAME` / `DIR` | `default` | Session name (`1..64` chars in `[A-Za-z0-9._-]`, excluding `help`) or local directory path |
| `--ssh HOST` | None | Remote SSH target (`[user@]host` or SSH config alias) rendered locally via delta sync |
| `--output-dir PATH` | `./outputs` | Parent directory storing `<output-dir>/<session>/` (relative paths resolve against the enclosing Git repository root, or current directory outside Git) |
| `--cache-dir PATH` | `./cache` | Shared directory for reusable repositories, virtualenvs, and build artifacts when starting or resuming a local session (relative paths resolve against the enclosing Git repository root, or current directory outside Git) |
| `--detach` | `False` | Run a new session (`run` or no subcommand) or `resume` an existing one in the background without attaching a UI |

## Workflow and agent options

Startup-only flags (`--task`, `--harness`, `--reference`) apply when creating a new session. Override flags below also apply on `resume`. Both `--elastic-slots` and `--auto-resume-on-quota-reset` are one-way flags on the CLI: to disable `--auto-resume-on-quota-reset`, toggle it inside `Work progress` (`Accounts & Budgets`); to change `elastic_slots`, ask the Coordinator in chat.

| Option | Default | Scope | Description |
| --- | --- | --- | --- |
| `--workflow TARGET` | `task-default` | Run / Resume | Built-in name (`task-default`, `task-inference`, `rsi-default`, `forersi-maintain`, `sidecar-checker`, `sidecar-watchdog`, `sidecar-knowledge`), plugin, directory, `<file.py>[:Class]`, or `module:Class` |
| `--task PATH` / `NAME` | None | Run only | Markdown task file path or built-in starter (`house-prices-cpu`, `house-prices-cpu_zh`) |
| `--reference SESSION [...]` | None | Run only | Existing session names or directories mounted read-only (accepts space-separated, comma-separated, or repeated flags; see [User Guide](guide.md#continue-or-migrate-sessions)) |
| `--harness {pi,codex,claude,agy}` | `pi` | Run only | Default CLI backend for roles without a per-role allocation (`antigravity` accepted as alias) |
| `--model STR` | Backend default | Run / Resume | Model identifier for the entry agent (such as Coordinator) |
| `--effort {off,minimal,low,medium,high,xhigh,max}` | Backend default | Run / Resume | Reasoning effort level for the entry agent |
| `--max-attempts INT` | `3` | Run / Resume | Maximum retry rounds per required tool call, proposal, review, or completion check |
| `--elastic-slots` | `False` | Run / Resume | Allow roles to open up to `2x` slots while earlier members await downstream work |
| `--auto-resume-on-quota-reset` | `False` | Run / Resume | Auto-resume from checkpoint after rolling quota resets and unexpected host kills |

## Logging options

CLI management commands write diagnostics to `stderr` (plus `--log-file` when passed). Workflow hosts (both attached and `--detach`) write rotating `64 MB` UTF-8 logs to `<session>/runtime/workflow.log` (`5` files kept) unless overridden by `--log-file`.

| Option | Default | Description |
| --- | --- | --- |
| `--log-level {TRACE,DEBUG,INFO,SUCCESS,WARNING,ERROR,CRITICAL}` | `INFO` | Minimum Python diagnostic log level |
| `--log-file PATH` | None | Override the workflow host log path (`<session>/runtime/workflow.log`), or add a file sink on CLI management commands |
| `--log-format {text,json}` | `text` | Output format for active diagnostic log sinks (`stderr`, `workflow.log`, and `--log-file`) |

## Environment variables

| Variable | Effect |
| --- | --- |
| `FORERSI_HOST_TERMINAL` | Local desktop terminal handoff: `auto` (default: opens Ghostty, Kitty, or WezTerm on macOS/Linux, or WezTerm on Windows when the calling terminal lacks Kitty graphics), `ghostty`, `kitty`, `wezterm`, `iterm` (macOS), or `current` |
| `FORERSI_CLAUDE_EXECUTABLE` | Explicit executable path when `claude` uses a custom wrapper outside `PATH` |
| `PI_CODING_AGENT_DIR` | Override Pi profile directory (`~/.pi/agent` by default) |
| `CODEX_HOME` | Override Codex profile directory |
| `CLAUDE_CONFIG_DIR` | Override Claude Code config directory |
| `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `CLAUDE_CODE_OAUTH_TOKEN`, `GEMINI_API_KEY`, `GOOGLE_API_KEY` | Headless backend credentials read automatically on launch |
| `DEEPSEEK_API_KEY`, `OPENROUTER_API_KEY`, `MOONSHOT_API_KEY` | Pi provider API keys and balance endpoints queried in `Accounts & Budgets` |
| `AGY_ADC_AUTH` | Set `true` to authenticate Antigravity with Google Cloud ADC (`gcloud auth application-default login`) |
| `CLAUDE_CODE_MAX_CONTEXT_TOKENS`, `CLAUDE_CODE_DISABLE_1M_CONTEXT`, `CLAUDE_CODE_AUTO_COMPACT_WINDOW`, `CLAUDE_AUTOCOMPACT_PCT_OVERRIDE` | Control Claude Code `[1m]` auto-upgrade, custom gateway limits, and auto-compaction thresholds |
| `AGY_CLI_AUTO_COMPACT_OVERRIDE` | Override Antigravity auto-compact limit |
| `XDG_CONFIG_HOME`, `XDG_STATE_HOME` | Base directories on POSIX (`~/.config` and `~/.local/state` by default) |

## Exit codes

| Code | Meaning |
| --- | --- |
| `0` | Clean command completion, `--help`, or `--version` |
| `1` | Cancelled login, interrupted host startup, or runtime failure |
| `2` | Invalid CLI syntax, rejected flag combination, or invalid session identifier |
| `128 + signal` | Process terminated by OS signal: `129` (`SIGHUP`), `130` (`SIGINT` / `Ctrl+C`), or `143` (`SIGTERM`) |

## Files and directories

A local session directory under `<output-dir>/<session>/` organizes durable state and artifacts cleanly:

```text
<output-dir>/<session>/
├── report.md                 # Live human summary of metrics, costs, and explorations
├── report_assets/            # Generated SVG and animated PNG charts
├── explorations/             # Node records, frontier_brief.md summary, and lineage.sqlite3 graph
├── workspaces/               # Isolated git checkouts per candidate branch
├── knowledge_base/           # Promoted domain and meta-knowledge entries
├── shared/                   # Experiment runbooks, profiles, and message space
├── watchdog/                 # Published Watchdog review reports and published.json
├── subworkflows/             # Attached sidecars and run_subworkflow child runs (rsi-default inner task runs live at <output-dir>/<inner-session>/)
└── runtime/                  # Workflow state, task/revision_*.json specs, transcripts, logs, and archives
```

Shared user-level files outside individual sessions live in standard OS locations (`~/.config/forersi/` and `~/.local/state/forersi/` on Linux/macOS; `%APPDATA%\forersi` and `%LOCALAPPDATA%\forersi` on Windows):

| Path | Contents |
| --- | --- |
| `<user_config_dir>/ui-language` | Persisted `Work progress` interface language (`en` or `zh`) |
| `<user_config_dir>/pricing.toml` | Custom per-1M-token USD overrides read before built-in pricing tables |
| `<user_state_dir>/sessions.sqlite3` | Local index mapping `--session` names to canonical session directories |
| `<user_state_dir>/account_profiles/` | Directory-isolated account profiles (`codex`, `claude`, `pi`), `active.json` markers, and `quota_state.json` ledgers |
| `<user_state_dir>/subscription_quota/` | 5-minute cached quota window snapshots (`<harness>.json` and `<harness>--<profile_id>.json`) |
| `<user_state_dir>/remote_sessions/` | Local delta mirrors synced during `--ssh` sessions |
