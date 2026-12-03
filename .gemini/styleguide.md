<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# ForeRSI Code Review Style Guide

Consult [AGENTS.md](../AGENTS.md), [docs/code-style.md](../docs/code-style.md), and [docs/ci-cd.md](../docs/ci-cd.md) as the canonical engineering standards for ForeRSI. Skip vendored upstream crates under `terminal/vendor/`. Focus review comments on architecture, ownership boundaries, redundancy, code ordering, naming, prompt clarity, and bilingual documentation consistency rather than formatting details already enforced by Ruff and `rustfmt`.

## Architecture, Ownership, and Redundancy

- Keep `src/fore_rsi/` root restricted to top-level entry points and shared configuration (`main.py`, `__main__.py`, `config.py`, `logging.py`, `__init__.py`); place subsystem code in its owning subpackage (`cli/`, `sessions/`, `workflow_runtimes/`, `rsi_workflows/`, `agent_runtimes/`, `reporting/`, `ui/tui/`).
- Keep `workflow_runtimes/` workflow-neutral (no domain-specific prompts or policies), `agent_runtimes/` thin over native CLIs, `ui/tui/` read-only over session stores, and `terminal/vendor/` free of ForeRSI-specific business logic.
- Give each state transition, subprocess, lock, and config parser a single owner. Flag duplicated logic, thin forwarding wrappers with a single caller, dead helpers, unused constants or translation strings, and superseded code paths left behind after refactors.
- Validate inputs at the owning boundary (`cli/validation.py`, Pydantic models, or MCP handlers raising `ToolError`) without masking broken invariants via broad `except` blocks or silent fallback defaults.
- On Windows, background console executables spawned from the detached workflow host (`fore-rsi-terminal`, `git`, agent CLIs, status hooks) must pass `BACKGROUND_PROCESS_FLAGS` (`CREATE_NO_WINDOW`) to avoid flashing transient console windows.

## Core-Logic-First Ordering and Naming

- Enforce top-down ordering in every first-party module and class: place primary state-owning classes and main orchestration/entry methods (`run`, `run_workflow`, `request_submission`, `send_message`, `compose`) at the top, and sink stage helpers, SQL/JSON mappers, rollback plumbing, coordinate math, and auxiliary UI widgets below.
- Flag leading-underscore names (`_foo`) on functions, methods, classes, or module globals. Use direct domain names and express public surfaces via explicit `__all__` exports and subpackage layout, reserving leading underscores strictly for Python special methods (`__init__`, `__getattr__`) or mandated third-party framework hooks.

## Comments, Docstrings, and Role Prompts

- Require the Apache-2.0 SPDX header on new first-party source and script files.
- Require clear English docstrings on public functions and stage-owning helpers stating purpose, caller, side effects, and invariants, plus compact ASCII flow diagrams (`-->`, `+--`, `+->`) on multi-stage workflow, subflow, turn-loop, and session-lifecycle functions.
- Flag comments or docstrings that narrate obvious syntax line by line, record PR/discussion history ("previously X, now Y"), or pile on defensive disclaimers.
- In `.j2` role prompts (`src/fore_rsi/rsi_workflows/`), flag repeated instructions across paragraphs, multi-thousand-character run-on walls of text, domain-specific paths leaked into `rsi_workflows/default/`, and hardcoded trick catalogs presented as exhaustive review or exploration checklists instead of first-principles reasoning.

## Bilingual Documentation

- Whenever a PR changes user-visible behavior, CLI flags, TUI views, or workflow SDK contracts, require paired updates across English and Simplified Chinese files (`README.md` / `README_zh.md`, `CONTRIBUTING.md` / `CONTRIBUTING_zh.md`, `docs/*.md` / `docs/*_zh.md`).
- Flag any double-asterisk bold emphasis in documentation prose or lists, nested-parenthesis run-on bullets, defensive caveat piling, or internal implementation diaries leaked into user-facing guides.

## Testing, CI/CD, and Hygiene

- Flag micro-unit tests, mock/monkeypatch stubs, paid external LLM or cloud API calls in automated tests/CI, or new permanent CI jobs and matrices; keep verification unified in `scripts/verify_e2e.py` over real local processes and stores.
- Flag committed credentials, personal absolute paths, or local runtime directories (`outputs/`, `cache/`, `build/`, `dist/`).
