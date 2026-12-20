<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Testing, CI, and CD

English | [简体中文](ci-cd_zh.md)

ForeRSI tests what users actually install. Every CI and release run builds a real wheel or source archive, runs a full local session lifecycle end to end without mocks or paid LLM API calls, and publishes only artifacts that pass clean-room checks.

## Testing philosophy

- Test complete lifecycles rather than getters: one cohesive flow verifies package installation, `forersi-terminal` startup and teardown, loopback MCP tool calls, SQLite lineage persistence, live `report.md` and PNG generation, and `Work progress` TUI rendering. We do not add micro-unit tests for trivial wrappers or private helpers.
- Real processes, zero mocks, zero API spend: automated tests run against real SQLite files, local sockets, and terminal daemons, and never call external paid LLM endpoints.
- Test the built wheel outside the repo: editable installs (`-e .`) read straight from the Git checkout and can hide missing `package-data` files, so CI installs the built `.whl` into an isolated directory before running tests.

## End-to-end verification (`verify_e2e.py`)

Run the end-to-end suite locally with:

```bash
uv run --no-sync python scripts/verify_e2e.py
```

On startup, `verify_e2e.py` re-executes inside a disposable OS sandbox with isolated home directories and a minimal `PATH` so local sessions, SQLite bindings, and global developer CLIs cannot leak in. It then runs four stages in sequence:

1. CLI and discovery: checks `forersi --version` and CLI aliases, piped UTF-8 help output, and invalid-flag exit code `2`. It also verifies AST discovery of every built-in workflow under `src/forersi/workflows/` and all agent runtime adapters.
2. Terminal startup: starts a detached `forersi-terminal` server, records `sessions.sqlite3`, and mounts the Work progress pane.
3. Workflow runtime, MCP, and reporting: runs a deterministic `BaseWorkflow`, calls loopback MCP tools over `tool_stdio.py`, and verifies transactional rollback on invalid submissions. It then writes metrics and Watchdog reports, generates `report.md` and PNG charts, and renders `WorkProgressApp` off-screen.
4. Teardown and cache preservation: runs `forersi stop` and `forersi delete` after listing sessions, verifying that the terminal daemon, session directory, stale Git worktrees, and SQLite bindings are removed while `--cache-dir` assets remain intact.

## Continuous integration (`ci.yaml`)

[.github/workflows/ci.yaml](../.github/workflows/ci.yaml) runs a single `verify` job on `ubuntu-latest` with `contents: read` permissions and zero external secrets:

```text
pull_request / push (main)
  |
  --> pre-commit (YAML/JSON/TOML, actionlint, ruff, 3-OS ty check, repo hygiene;
                  plus 3-OS rustfmt & clippy when terminal/ or docs/assets/ changes)
  --> [skipped when only Markdown docs, non-packaged tasks/*.md, or site/ changed]
        uv build --wheel --> twine check --strict
          --> clean-room `uv run --isolated --no-project --with dist/*.whl`
              running `python -P scripts/verify_e2e.py`
```

Pushing a new commit to the same branch cancels older in-flight runs (`cancel-in-progress: true`), and Zig plus Cargo caches stay warm on the single Linux runner.

## Continuous delivery (`release.yaml`)

[setup.py](../setup.py) compiles `forersi-terminal` as a standalone binary and tags wheels as `py3-none-<platform>`. Each release builds five native platform wheels and one source archive (`sdist`) without multiplying across Python minor versions.

[.github/workflows/release.yaml](../.github/workflows/release.yaml) supports manual `workflow_dispatch` dry-runs and `v*` tag releases:

```text
git tag `vX.Y.Z` on `main` (or `workflow_dispatch` dry-run)
  |
  +-- sdist          --> verify tag == `pyproject.toml` --> `uv build --sdist`
                         --> clean-room rebuild & `verify_e2e.py`
  +-- linux-wheels   --> `manylinux_2_28` (`x86_64`, `aarch64`) + `auditwheel`
                         --> clean-room `verify_e2e.py`
  +-- native-wheels  --> `macos-15` (arm64/x86_64), `windows-latest` (x86_64)
                         --> clean-room `verify_e2e.py`
  |
  --> publish (`refs/tags/v*` push only, `cancel-in-progress: false`)
        verify 5 wheels + 1 sdist --> `SHA256SUMS` --> PyPI OIDC + GitHub Release
```

| Target | Artifact | Environment |
| --- | --- | --- |
| Linux x86_64 | `py3-none-manylinux_2_28_x86_64.whl` | x86_64 Linux workstations and GPU servers (`glibc >= 2.28`) |
| Linux ARM64 | `py3-none-manylinux_2_28_aarch64.whl` | ARM64 Linux hosts and GH200 / Grace Hopper nodes |
| macOS Apple Silicon | `py3-none-macosx_11_0_arm64.whl` | Apple Silicon Macs |
| macOS Intel | `py3-none-macosx_10_15_x86_64.whl` | Intel Macs |
| Windows x86_64 | `py3-none-win_amd64.whl` | Windows 10/11 x64 (`forersi-terminal.exe` with static CRT) |
| Source archive | `forersi-<version>.tar.gz` | Source build via `uv` or `pip` with Rustup |

## Cutting a release

1. Open a pull request to `main` updating the package version in `pyproject.toml` (and `uv.lock` if dependencies changed). Optionally trigger a manual release dry-run across all six targets before merging.
2. Tag the merged `main` commit and push the tag (replacing `vX.Y.Z` with the version number):

```text
git fetch origin main
git tag -a vX.Y.Z origin/main -m "Release forersi vX.Y.Z"
git push origin vX.Y.Z
```

`release.yaml` confirms that the tag matches `pyproject.toml` on `main`, verifies every artifact in an isolated sandbox, and publishes to PyPI via keyless OIDC Trusted Publishing alongside the GitHub Release.

## Documentation site (`pages.yaml`)

[.github/workflows/pages.yaml](../.github/workflows/pages.yaml) runs [scripts/build_site.py](../scripts/build_site.py) to combine [site/](../site/) with rendered English and Chinese Markdown pages under `_site/docs/`, deploying the output to GitHub Pages on `main` pushes or manual dispatch.
