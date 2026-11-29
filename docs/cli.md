# CLI reference

English | [简体中文](cli_zh.md)

## Start a session

Run `fore-rsi` or `fore-rsi run` in the project directory to start a ForeRSI session and describe the task in the conversation. Both forms accept the same options. You can select a workflow, choose an agent backend, name the session, and supply a task file:

```bash
fore-rsi --session sglang-throughput \
  --task tasks/inference-optimization/sglang-throughput.md
```

Run this example from the ForeRSI repository root. In an interactive terminal, `--task` opens the Coordinator with the file ready. Sign in or select a model if needed, then send `continue` to start. The Coordinator reads the file and incorporates any additional instructions in your message before starting the team.

In a script without an interactive terminal, `--task FILE` starts automatically and the command returns the workflow outcome. Set up any required credentials, workspace trust and permissions before starting the script.

Startup options:

- `--workflow NAME` selects a registered workflow by name. The built-in `default` is selected if you omit it.
- `--harness NAME` selects the native agent CLI: `pi`, `codex`, `claude` (Claude Code), or `antigravity` (Google Antigravity CLI). The default is Pi.
- `--model MODEL` selects the entry agent's model (the Coordinator in the default workflow). Use a model name accepted by the backend, or omit it to keep the native selection.
- `--effort LEVEL` sets reasoning effort for that agent, independently of `--model`. For example: `fore-rsi --harness claude --model sonnet --effort high`. Supported levels depend on the backend and model; omitting the option keeps the native setting.
- `--max-attempts N` caps attempts per required tool submission (default: 3). In the default workflow, it also caps direction proposals per round, implementation submissions for review per exploration item, and total finish-review attempts per workgroup. Each limit includes the first attempt.
- `--max-rounds-without-progress N` stops an exploration branch in the default workflow after N consecutive rounds without progress. Use a positive integer (default: 3). This limit is independent of `--max-attempts`.
- `--session NAME` names the new workflow. Choose a name that has no saved workflow yet.
- `--task FILE` provides a Markdown task file. Omit it to describe the task in the conversation.
- `--cache-dir PATH` chooses workflow storage for a new session (default: `./cache`). Relative paths use the current project's Git repository root, or the startup directory outside Git; absolute paths are used directly. Workflow data is stored in its `workflows/` subdirectory. Each session name keeps its original storage location for the current user, even when started again from another directory.

Agent conversations target a 1M-token context window where the selected model supports it. By default, the backend prepares to summarize earlier messages at about 80% of the available window. Pi and Codex check at turn boundaries; native limits can trigger compaction sooner. If your Claude Code model requires a separate `[1m]` variant, select that variant. For a custom endpoint, use the capacity declared in the backend's model configuration.

Quote values containing spaces. Relative task paths are relative to the working directory. To change a requirement, tell the Coordinator in the same conversation. The team works from the latest revision; earlier revisions remain available in the session directory.

For example, tell the Coordinator, “Share eight GPUs among three Experimenters and review progress every 20 minutes.” If you resize the team, new measurements wait until current runs finish and the team has reassigned its resources. Set the Experimenter quota to zero to pause new measurements.

To bound the whole task, tell the Coordinator “Use a total budget of 30 minutes,” or give an evidence-based condition, such as “Stop once a candidate beats the baseline by 10% without failing the quality check.” A budget starts when the first task is accepted and includes time spent waiting or paused. You can shorten, extend, or remove the limit while the task is running; revisions keep the original start time. With no budget there is no deadline. A Checker must confirm a whole-task condition against the evidence; finishing one branch does not stop the other branches.

For Antigravity, start `fore-rsi --harness antigravity --task task.md` from a shell with `GEMINI_API_KEY`, or with [Google Cloud Application Default Credentials](https://antigravity.google/docs/install/#application-default-credentials-adc) and `AGY_ADC_AUTH=true`. The backend uses these credentials rather than a personal Antigravity subscription. In an interactive terminal, send your starting instruction in the native Coordinator conversation. Other members have separate conversation panes: Enter sends your message, Shift+Enter inserts a newline, and Ctrl+C interrupts the current turn without submitting your draft. Context size and compaction follow Antigravity's native policy.

With `--harness claude`, workflow messages appear in the member’s existing Claude Code conversation and leave its prompt box free for you to type. If you interrupt a turn with `Esc`, send a message in that terminal before dispatching more work: Claude Code pauses plugin-initiated prompts after a manual stop.

`fore-rsi --help` lists available options; `fore-rsi --version` prints the installed version. Both commands exit after displaying their output.

## List sessions

List registered workflows from their saved locations and local terminal sessions:

```bash
fore-rsi list
```

`WORKFLOW` shows the registered workflow name. `WORKFLOW_STATE` preserves recorded `completed`, `stopped`, and `failed` outcomes. For a `running` record, it checks the local host's PID and creation time: a matching live process remains `running`, an exited host or reused PID shows `interrupted`, and missing identity or unavailable process information shows `unknown`. These observations do not change the saved record.

`TERMINAL_SERVER` independently shows `running`, `stopped`, or `unavailable`. A dash (`—`) marks a missing record or a workflow record that has no saved state.

Saved sessions do not need `--cache-dir` for listing, stopping, or deletion. The current project's default cache, or a directory selected with `--cache-dir`, is also checked for workflow records without a saved storage binding.

To inspect a saved workflow, use its name with `fore-rsi workprogress --session NAME`.

## Open work progress

Select Work progress at the top of the sidebar to switch to the progress page. Under the workspace, `global` is the first group. Its first member is the workflow's entry agent, listed by name. To open the progress page in a separate terminal:

```bash
fore-rsi workprogress --session sglang-throughput
```

The sidebar and progress page default to English. Select `中文` or `English` in the top-right corner of the progress page to switch both. ForeRSI remembers your choice across sessions and in the separate viewer.

Press `q` or `Esc` to close this separate viewer without affecting the workflow. In the expanded desktop sidebar, select `+ Terminal` to open a terminal and select its name to return to it. You can close your own panes; the workflow keeps its progress and agent panes open. The command uses the session's saved location and does not accept `--cache-dir`.

While the workflow runs, the progress page shows active exploration groups and their quota (for example, `3/4`). Groups try openings one at a time. A replacement that finds no viable direction or exits without verified progress leaves its slot open rather than starting another batch. When the workflow ends, the header shows the outcome instead. Hover over a task-wide stop to read its full reason.

Select a node for its experiment result and working notes. `Blocked` means work cannot proceed, not just that it is waiting its turn. If experiment cleanup is unconfirmed, check that jobs stopped and resources were released. Tell the Coordinator if the task is still active. If the experiment team could not allocate resources, ask the Coordinator to resubmit the task to retry. A branch that ended early shows `Stopped`, with the reason in its Overview. Select a Watchdog report in the adjacent chain to read that review.

For a task-wide view, open `report.md` in the default workflow's session directory (`<cache-dir>/workflows/<session>/`). Its measurements table shows each exploration on one row. For each dataset or workload condition and metric, adjacent columns show the measured value and its gain over the baseline. For each comparison, the search chart shows all reported attempts; the milestone chart shows which measured configurations were adopted. If the whole task stops, the report records why and links to any experiment whose cleanup could not be confirmed. Running out of time does not mean the goal was achieved.

## Stop a session

Stop a session while keeping its data:

```bash
fore-rsi stop --session sglang-throughput
```

`stop` requires `--session NAME` and uses the saved storage location. It waits for workflow cleanup before stopping the terminal server, keeping session data and the storage binding. An already stopped session succeeds; an unknown name reports an error. The default session can also be stopped with `--session default`. On Windows, exit the running workflow first.

## Delete a session

Stop and delete a named session:

```bash
fore-rsi delete --session sglang-throughput
```

`delete` requires `--session NAME`. It uses the session's saved storage location, stops the workflow and waits for cleanup, then stops and deletes the terminal session, and finally removes the workflow directory and its storage binding. It also handles sessions present on only one side. If shutdown fails, the command reports the error and retains the workflow cache and binding.

Deletion removes the session's native agent conversations along with its workflow data. It preserves the default session `default`, project files outside the session directory, and the native CLI's personal settings and history outside ForeRSI. On Windows, exit the running workflow before deleting its session.

`--workflow`, `--harness`, `--model`, `--effort`, `--max-attempts`, `--max-rounds-without-progress`, and `--task` apply only to `run`. `--cache-dir` applies to `run`, `list`, `stop`, and `delete`.

## Diagnostic logs

Python diagnostics default to `INFO`. While the interactive terminal is open, workflow logs go to `<cache-dir>/workflows/<session>/workflow.log` or the file selected with `--log-file`. Other commands and redirected stderr keep their normal output. To increase detail or write JSON:

```bash
fore-rsi --log-level DEBUG
fore-rsi --log-format json --log-file logs/fore-rsi.jsonl
```

`--log-format` applies to stderr and the optional file. File output appends in UTF-8 and creates missing parent directories. Use separate files for independently running processes. Help and version commands do not create log files, and normal command results remain on stdout.

Agent conversations and native terminal logs retain their own recording paths.
