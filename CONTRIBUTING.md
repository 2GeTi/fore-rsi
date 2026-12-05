# Contributing to ForeRSI

English | [简体中文](CONTRIBUTING_zh.md)

Thank you for contributing code, workflows, documentation, or bug reports to ForeRSI. This guide covers local development setup, package boundaries, validation checks, distribution builds, and pull request conventions.

## Development Setup

Source builds compile the built-in Rust terminal under `terminal/` and bundle it as package data alongside the Python source. Install [uv](https://docs.astral.sh/uv/), [Rustup](https://rustup.rs/), and your platform's C/C++ build toolchain, then install ForeRSI in editable mode from the repository root:

```bash
uv tool install --python 3.13 -e .
```

Edits to Python modules under `src/fore_rsi/` take effect immediately on `fore-rsi` commands without activating a virtual environment. Re-run `uv tool install --python 3.13 --reinstall -e .` whenever `pyproject.toml`, `setup.py`, or Rust files under `terminal/` change. Additional installation options, including virtual-environment `pip install -e .` workflows, are covered in [README.md](README.md#install).

## Repository Layout

| Path | Responsibility |
| --- | --- |
| `src/fore_rsi/__init__.py` | Lazy-loaded public SDK exports (`BaseWorkflow`, `SharedCache`, `BaseAgent`, `DefaultWorkflow`, `InferenceWorkflow`, `KnowledgeBase`, `Workgroup`, `Workgroups`, `AgentScheduler`, `ExpectedToolCalls`, `query_explorations`, `record_knowledge_entry`, `register_agent_tool`, and configuration/state types). |
| `src/fore_rsi/cli/`, `main.py` | Command-line option parsing, validation, and top-level command dispatch. |
| `src/fore_rsi/sessions/` | Detached workflow host startup and resume/standby orchestration (`host.py`), per-session locks, and SQLite-backed session storage bindings (`manager.py`: `list`, `stop`, `delete`). |
| `src/fore_rsi/workflow_runtimes/` | Workflow-neutral runtime primitives: `BaseWorkflow`, `SharedCache`, `WorkflowRunner`, `BaseAgent`, `Workgroups`, `AgentScheduler`, `Task`, `ExplorationPool`, `ExperimentReport`, `WatchdogReports`, `KnowledgeBase`, `MetaWorkflowStore`, and `trajectory_digest`. |
| `src/fore_rsi/rsi_workflows/` | Workflow resolution (`fore_rsi.workflows` entry points, `<session>/meta_workflow` directories, `<file.py>[:ClassName]`, and `module:ClassName` targets) and built-in `default` (`DefaultWorkflow`), `inference` (`InferenceWorkflow`), and `meta` (`MetaDefaultWorkflow`, `MetaInferenceWorkflow`) workflows. See [docs/workflows.md](docs/workflows.md) for the architecture and extension API. |
| `src/fore_rsi/agent_runtimes/` | Native agent CLI adapters (`pi`, `codex`, `claude_code`, `antigravity`), installation and authentication checks, cross-harness usage and pricing (`usage.py`, `usage_store.py`, `pricing.py`, and per-adapter `<adapter>/usage.py`), and the loopback MCP tool host ([tool_mcp.py](src/fore_rsi/agent_runtimes/tool_mcp.py), `tool_stdio.py`). |
| `src/fore_rsi/reporting/` | Live `report.md` and `explorations/frontier_brief.md` generation, baseline comparison tables, and Matplotlib progress charts. |
| `src/fore_rsi/ui/tui/` | Terminal workspace orchestration and the Textual `Work progress` viewer (lineage, agent team, overview, workflow evolution, cost, message space, and knowledge tabs). |
| `terminal/` | Built-in Rust terminal multiplexer and workspace server (`terminal/vendor/` contains vendored upstream crates and patches). |
| `docs/`, `tasks/` | User and developer guides (`guide`, `cli`, `workflows`, `code-style`, `ci-cd`) and maintained task examples. |

## Code and Documentation Conventions

Follow [docs/code-style.md](docs/code-style.md) for full module layout, core-logic-first ordering, function docstring, ASCII workflow diagram, and documentation rules:

- Structure and comments: Keep only top-level entry points at `src/fore_rsi/` and group subsystem files into cohesive subpackages. Place primary classes and main orchestration methods at the top of each file and class ahead of helpers, document every public function and stage-owning helper clearly, and include ASCII flow diagrams (`-->`, `+--`, `+->`) on multi-stage workflow, subflow, and lifecycle functions.
- Diagnostics and output streams: Use `from loguru import logger` for Python diagnostics. Application entry points configure sinks through [src/fore_rsi/logging.py](src/fore_rsi/logging.py); Loguru closes synchronous sinks at process exit, and independent processes write to separate log files. Keep explicit command outputs (such as `fore-rsi list` tables) on stdout, usage errors on stderr, and agent transcripts or experiment outputs in their respective session stores.
- Version metadata: [pyproject.toml](pyproject.toml) is the single source of truth for the package version. The CLI reads the installed version via `importlib.metadata`, and [setup.py](setup.py) passes `FORE_RSI_VERSION` to the Cargo build.
- Bilingual documentation: Update English and Simplified Chinese documentation together (`README.md` and `README_zh.md`, `CONTRIBUTING.md` and `CONTRIBUTING_zh.md`, `docs/*.md` and `docs/*_zh.md`). Organize content for final-state readers with headings, paragraphs, lists, code blocks, and tables; do not use bold emphasis or defensive caveat piling. Write natural technical prose in each language while keeping commands, flags, API symbols, and file paths aligned.
- Repository hygiene: Keep credentials, API keys, private hostnames, personal absolute paths, and local runtime artifacts (`outputs/`, `cache/`, `build/`, `dist/`) out of Git history.

## Pre-commit and Verification

Install `pre-commit` with `uv`, enable the Git hook, and run the full suite across all tracked files before opening a pull request:

```bash
uv tool install pre-commit
pre-commit install
pre-commit run --all-files
```

The configured hooks check whitespace and structured files (YAML, JSON, TOML), detect private keys and merge conflicts, lint GitHub Actions workflows with `actionlint`, compile and lint Python sources (`python -I -m compileall -q src scripts terminal/scripts` and `ruff check`), and run `cargo fmt --check` and strict `cargo clippy` (`-D warnings`) against `terminal/Cargo.toml`.

Verify the installed CLI entry points and exercise the commands or workflows affected by your change:

```bash
fore-rsi --help
fore-rsi --version
python scripts/verify_e2e.py
```

Record the exact verification commands and observed outcomes in your pull request description. Available flags and session subcommands are documented in [docs/cli.md](docs/cli.md), and the end-to-end testing, CI, and CD architecture is documented in [docs/ci-cd.md](docs/ci-cd.md).

## Build Distributions

Build the source distribution (`.tar.gz`) and platform wheel (`.whl`) from the repository root:

```bash
uv build
```

Artifacts are written to `dist/`. The platform wheel bundles the compiled `fore-rsi-terminal` executable and runtime assets; the source archive includes the Python and Rust inputs needed to rebuild from source. Before cutting a release, install the built wheel in a clean environment outside the source checkout and verify session startup and teardown.

## Pull Requests

Active development happens on the `develop` branch. Base feature, bugfix, refactor, and documentation pull requests on `develop` unless maintainers ask for a release-branch target.

- Keep each pull request focused on one clear responsibility. Open an issue first to align on design before changing public SDK contracts, CLI flags, session storage schemas, or role lifecycles.
- Use a short English pull request title starting with a category tag such as `[Feature]`, `[Bugfix]`, `[Refactor]`, or `[Docs]`, and write commit messages in English.
- Include the problem context, resulting behavior, and actual validation commands run.

Contributions to ForeRSI are licensed under the [Apache License 2.0](LICENSE).
