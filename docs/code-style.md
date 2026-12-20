<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# ForeRSI Code Style

English | [简体中文](code-style_zh.md)

This guide covers package layout, module ordering, docstrings, error handling, and `.j2` workflow prompts across ForeRSI.

For prose and website documentation rules, see [docs/doc-style.md](doc-style.md). For local setup and verification commands, see [CONTRIBUTING.md](../CONTRIBUTING.md).

## Package boundaries

Keep the `src/forersi/` tree clear enough that a contributor can tell which subpackage owns a behavior before opening individual files:

- Keep only entry points, shared config, logging setup, lazy SDK exports (`__init__.py`), and PEP 561 typing metadata (`py.typed`) at `src/forersi/`. Put subsystem implementations inside their owning subpackages (see the layout table in [CONTRIBUTING.md](../CONTRIBUTING.md)).
- Keep `workflow_runtimes/` neutral across workflows, `agent_runtimes/` focused on thin native CLI adapters, and `ui/tui/` and `ui/web/` viewers read-only over session stores. Never put ForeRSI business logic inside `terminal/vendor/`.
- Give each built-in workflow under `src/forersi/workflows/` its own `workflow_name` and `README.md` alongside `workflow.py`, declarative state/driver modules, `tools.py`, `prompts/`, and `knowledge_base/`.
- Register MCP tools strictly for workflow state transitions, cross-workgroup wakeups, and shared store writes. Leave shell commands and file edits to each agent's native CLI tools.

Before refactoring or deleting existing code, check `git log -S/-L`, GitHub Issues and PRs, and packaged `knowledge_base/` notes so cross-platform, harness, quota-failover, and storage invariants stay intact. Judge every module, hook, and field by whether it improves output quality, speed, or cost along the real execution path, since having callers and tests only proves code is wired in. When replacing a path, trace all callers with `ty check` and repo-wide search and delete the old path in the same change.

## Core logic at the top

Order every file from main orchestration down to supporting details so readers meet the primary flow on screen 1:

1. SPDX license header and a short module docstring stating what the file owns.
2. Imports, constants, and domain data types.
3. Primary state-owning classes and public entry functions.
4. Stage helpers, SQL or serialization routines, rollback cleanup, layout math, and helper widgets.

Follow the same discipline inside classes and across file splits:

- Put `__init__` and primary public methods (`run`, `run_workflow`) above stage helpers, callbacks, and formatters.
- Write complete, unabbreviated domain names without leading single underscores (`rollback_failed_launch`, not `_rollback_failed_launch`). Express public boundaries through `__all__`, subpackage layout, and top-down ordering, reserving leading underscores for Python dunder methods or third-party framework hooks.
- Keep code that changes together in one single-owner module, splitting only orthogonal concerns such as worker scheduling versus declarative state/driver loops, or SQLite persistence versus read-only UI views.
- When a first-party file grows past 300 effective code lines or a function grows past 150 effective code lines (excluding blank lines, comments, and docstrings), read the whole module and simplify accumulated drift instead of appending more branches at the bottom.
- Never slice sequential steps by line count into single-caller fragments, leave one-line forwarding wrappers on host classes, pass parallel mutable dicts across modules, add reverse host callbacks, or mutate another module's storage files directly.

## Docstrings, comments, and ASCII flow diagrams

### Function docstrings

Write an English docstring on every public function and every stage helper that owns a subprocess handshake, database transaction, lock transition, or non-obvious invariant. Cover four points concisely:

- Purpose: what decision, stage, or transformation the function performs.
- Caller: which CLI command, workflow stage, or runtime invokes it.
- Output and side effects: return value plus any in-memory or on-disk mutations.
- Failure invariants: lock ordering, slot reservation, cancellation, and what stays clean on rollback.

### ASCII lifecycle diagrams

Include a compact ASCII flow diagram (`-->`, `+--`, `+->`) in the docstring of multi-stage workflows, state-driver loops, turn-submission loops, cross-process handshakes, and session startup/stop/delete routines:

```python
async def run_new_workflow(config: Config, terminal: TuiRunner, arguments: Sequence[str]) -> None:
    """Validate a new session, prepare CLI credentials, and start the detached workflow host.

    Called by `forersi.main.main` when launching a brand-new workflow session.

    Startup flow:
        lock session name --> validate workflow & unused session/terminal records
                          --> install & authenticate selected CLI backend on foreground TTY
                          --> start terminal server --> bind storage --> prepare Work progress pane
                          --> spawn detached host --> wait for workflow.json --> release lock
        [any startup error] --> stop newly started terminal & unbind storage (rollback_failed_launch)
    """
```

### Inline comments

Place brief `# Stage:` or invariant comments before major phase boundaries, lock-scope transitions, and recovery branches where code order alone is not obvious. Skip line-by-line narration of ordinary syntax, comparisons against deleted code, and PR review notes.

## Error handling and output streams

- Validate at the entry boundary: reject invalid CLI flag combinations in `cli/validation.py` with exit code `2`, validate structured agent inputs with Pydantic models, and raise `ToolError` inside MCP handlers when the agent should fix its input and retry in the same turn.
- Fail loudly on broken invariants: catch only exceptions the caller can handle or roll back cleanly, and never hide missing state behind silent empty defaults.
- Keep output streams separate: emit diagnostics via `from loguru import logger` configured in `logging.py`, sending normal command output to standard output and usage errors to standard error.

## Workflow `.j2` prompts and built-in knowledge

Workflow `.j2` templates and packaged `knowledge_base/` articles are executable workflow source code:

- Keep prompt-cached `system.j2` files focused on durable role responsibilities, workspace paths, and state contracts. Keep `<step>.j2` files focused on live turn context, submission schemas, and two or three plain decision principles.
- Put universal working principles once in `prompts/`, domain references and helper scripts in `knowledge_base/`, and deterministic state checks in Python workflow code. Do not hard-code single-incident patches or backend filenames into general prompts.
