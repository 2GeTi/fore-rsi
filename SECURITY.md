<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Security Policy

## Supported Versions

Security fixes are applied on `main` and shipped in the next release on the active `0.1.x` line.

| Version | Supported |
| --- | --- |
| `main` / `0.1.x` | Yes |
| `< 0.1.0` | No |

## Reporting a Vulnerability

Please do not open a public GitHub issue or pull request for security vulnerabilities.

Instead, report vulnerabilities privately through [GitHub Security Advisories](https://github.com/shiweijiezero/fore-rsi/security/advisories/new). Include:

- A clear description of the vulnerability and affected component (CLI, runtime, agent harness adapter, `--ssh` mirroring, terminal server, or workflow).
- Minimal reproduction steps or a proof of concept.
- Potential impact and any suggested remediation if known.

Maintainers aim to acknowledge private reports within 3 business days and coordinate a fix and disclosure timeline with the reporter once validated.

## Operational Security Boundaries

ForeRSI orchestrates local coding agent CLIs (`pi`, `codex`, `claude`, `agy`) that read files, edit workspaces, and execute shell commands to run real evaluations. Keep these operational boundaries in mind:

- Treat untrusted `--task` files and third-party `--workflow` directories or Python modules as executable code; inspect them before running them on machines with sensitive data or credentials.
- Never place API keys, tokens, private SSH keys, or secrets inside task prompts, checked-in repositories, or session directories you plan to share or copy across machines.
- When using `--ssh`, connect only to hosts you trust and review remote session outputs before executing copied scripts locally.
- ForeRSI creates session directories and atomic state metadata files with owner-only permissions (`0700` / `0600`) where the platform supports them and keeps internal loopback MCP and IPC tokens out of command-line `argv`. However, `forersi` does not automatically scan or scrub secrets from agent-edited workspaces, Git commits, or external harness stores; users remain responsible for securing host accounts, provider credentials, and committed code.
