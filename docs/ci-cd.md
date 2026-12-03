<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Testing, CI, and CD

English | [简体中文](ci-cd_zh.md)

ForeRSI keeps testing, continuous integration (CI), and continuous delivery (CD) coarse-grained, necessary, and concise: build the real distributable package, verify one complete session lifecycle end-to-end without mocks or paid LLM calls, and publish verified multi-platform artifacts.

## Principles

- End-to-end and critical boundaries only: Verify packaged installation, `fore-rsi-terminal` workspace lifecycle, loopback MCP (`ToolMcpHost` + `tool_stdio.py`), `ExplorationPool` SQLite/Markdown persistence, `report.md` generation, and `Work progress` TUI rendering as one cohesive flow. Do not add micro-unit tests for getters, field forwarding, CLI flags, or private helpers.
- Real local processes, zero mocks, zero LLM spend: Run against real SQLite files, real local sockets, real terminal sessions, and real packaged wheels without mock objects or `monkeypatch` stubs, and never invoke paid external LLM APIs in automated tests or CI.
- Verify the built distribution: Editable installs (`-e .`) read from the source checkout and can mask missing `package-data` or `MANIFEST.in` entries. CI and CD always build the `.whl` (and `.tar.gz`) first and run verification inside an isolated environment outside the repository.

## End-to-End Verifier

Automated verification is owned by one repository script, [scripts/verify_e2e.py](../scripts/verify_e2e.py):

```bash
uv run --no-sync python scripts/verify_e2e.py
```

To include native Codex startup, empty-thread persistence, snapshot forks, and resume in the same
terminal workspace, pass `--codex /absolute/path/to/codex` (or `codex.exe` / `codex.cmd` on Windows). This optional
check isolates the Codex home and database, using a loopback-only provider without submitting model turns.

Before importing `fore_rsi`, the script re-executes inside a short-path disposable OS sandbox (`HOME`, `XDG_*`, `APPDATA`, `LOCALAPPDATA`) so host sessions, locks, and SQLite indices are never touched, then runs one complete lifecycle:

1. CLI and package provenance: Verify `fore-rsi --version`, argument validation exit status (`2`), `DefaultWorkflow` resolution, and all registered `AGENT_ENTRY_POINTS` adapters.
2. Terminal workspace startup: Start a detached `fore-rsi-terminal` server via `TuiRunner`, bind `sessions.sqlite3`, and mount the `Work progress` pane.
3. Workflow runtime, MCP bridge, store rollback, and reporting: Run a deterministic `BaseWorkflow` through `WorkflowRunner`, publish an `@register_agent_tool` server on `ToolMcpHost`, and call it through the bundled `libexec/fore-rsi/tool_stdio.py` subprocess—asserting that invalid evidence returns an MCP error without mutating `ExplorationPool`, valid `ExperimentReport` metrics and `WatchdogReports` commit cleanly, `write_task_report` emits `report.md` and PNG charts, and `WorkProgressApp` renders the resulting lineage graph headlessly.
4. Session teardown: Run `fore-rsi list`, `fore-rsi stop`, and `fore-rsi delete`, verifying that the terminal daemon, session output directory, stale cached-repo git worktrees, and `sessions.sqlite3` binding are removed while shared reusable assets in `--cache-dir` remain intact.

## Continuous Integration (`ci.yaml`)

[.github/workflows/ci.yaml](../.github/workflows/ci.yaml) runs a single `verify` job on `ubuntu-latest` with `permissions: contents: read` and zero external secrets:

```text
pull_request / push (develop, main)
  |
  --> pre-commit (YAML/JSON/TOML, actionlint, Python syntax, ruff; + rustfmt/clippy when terminal/ changes)
  --> [skipped on docs/tasks-only PRs]
        uv build --wheel
          --> clean-room `uv run --isolated --no-project --with dist/*.whl python -P scripts/verify_e2e.py`
```

Superseded `pull_request` runs are cancelled automatically; Zig and Cargo build caches are reused across runs so incremental checks stay fast on a single runner without duplicating toolchain setup across jobs.

## Continuous Delivery (`release.yaml`)

[setup.py](../setup.py) compiles `fore-rsi-terminal` as a standalone executable (`Binding.Exec`) and emits Python-ABI-independent platform wheels (`py3-none-<platform>`). CD therefore builds exactly five native wheels plus one source archive (`sdist`) rather than multiplying across Python minor versions.

[.github/workflows/release.yaml](../.github/workflows/release.yaml) runs on `v*` tags (and `workflow_dispatch` dry-runs):

```text
git tag `vX.Y.Z` (or `workflow_dispatch`)
  |
  +-- sdist          --> verify `vX.Y.Z` == `pyproject.toml` --> `uv build --sdist` --> clean-room rebuild & `verify_e2e.py`
  +-- linux-wheels   --> `manylinux_2_28` (`x86_64`, `aarch64`) + `auditwheel repair` --> clean-room `verify_e2e.py`
  +-- native-wheels  --> `macos-14` (arm64), `macos-15-intel` (x86_64), `windows-latest` (x86_64) --> clean-room `verify_e2e.py`
  |
  --> publish (`refs/tags/v*` only, `cancel-in-progress: false`)
        verify 5 wheels + 1 sdist --> generate `SHA256SUMS` --> PyPI OIDC Trusted Publishing + GitHub Release
```

| Target | Artifact | Environment |
| --- | --- | --- |
| Linux x86_64 | `py3-none-manylinux_2_28_x86_64.whl` | x86_64 Linux workstations and GPU nodes (`glibc >= 2.28`) |
| Linux ARM64 | `py3-none-manylinux_2_28_aarch64.whl` | ARM64 Linux hosts and GH200 / Grace Hopper nodes |
| macOS Apple Silicon | `py3-none-macosx_11_0_arm64.whl` | Apple Silicon macOS workstations |
| macOS Intel | `py3-none-macosx_10_15_x86_64.whl` | Intel macOS workstations |
| Windows x86_64 | `py3-none-win_amd64.whl` | Windows 10/11 x64 workstations (static-CRT `fore-rsi-terminal.exe`) |
| Source archive | `fore_rsi-<version>.tar.gz` | Source fallback build via `uv` / `pip` + Rustup |
