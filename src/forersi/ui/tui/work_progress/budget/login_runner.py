# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Zero-Textual interactive terminal login pane launcher and standalone CLI runner."""

from __future__ import annotations

import argparse
import asyncio
import os
import subprocess
import sys
import tempfile
from contextlib import suppress
from pathlib import Path
from typing import Literal

from forersi.agent_runtimes import get_agent_runtime_class
from forersi.agent_runtimes.authentication import run_isolated_or_default_sign_in
from forersi.ui.tui.tui_runner import active_terminal_session_name
from forersi.ui.tui.work_progress.i18n import display_harness_badge
from forersi.ui.tui.work_progress.runtime import resolve_active_progress_runtime
from forersi.utils.terminal import (
    call_terminal_rpc,
    ensure_terminal_pane,
    list_terminal_panes,
    run_terminal,
)
from forersi.workflow_runtimes.exploration_pool.task_state import normalize_budget_harness_key

__all__ = [
    "LoginLaunchMode",
    "open_harness_login_pane",
    "run_login_flow",
]

type LoginLaunchMode = Literal["login", "add"]

_NATIVE_LOGIN_HINTS: dict[str, str] = {
    "antigravity": "agy login",
    "codex": "codex login",
    "claude": "claude auth login",
    "pi": "pi auth login <provider>",
}


async def open_harness_login_pane(
    harness_key: str,
    *,
    mode: LoginLaunchMode,
    is_zh: bool,
    root_session_directory: Path,
) -> tuple[bool, str]:
    """Open an interactive login pane in the active terminal session and return `(launched, message)`.

    Called by `HarnessAccountsPanel._dispatch_harness_action` when the user clicks Sign in / + Account.
    Closes any stale login pane for the same harness, launches `python -P -m ...budget.login_runner`
    without importing Textual, focuses it, and falls back to a native CLI command hint on RPC error.
    """
    normalized_harness = normalize_budget_harness_key(harness_key)
    badge = display_harness_badge(normalized_harness)
    term_session = active_terminal_session_name(root_session_directory.name)
    workspace_id = os.environ.get("HERDR_WORKSPACE_ID") or None
    pane_label = f"登录 {badge}" if is_zh else f"login-{badge}"
    pane_key = f"forersi.login.{badge}"
    entry_archive = resolve_active_progress_runtime()
    login_env = {"PYTHONPATH": str(entry_archive)} if entry_archive is not None else None
    login_argv = [
        sys.executable,
        "-P",
        "-m",
        "forersi.ui.tui.work_progress.budget.login_runner",
        "--harness",
        normalized_harness,
        "--mode",
        mode,
        *(["--zh"] if is_zh else []),
        "--term-session",
        term_session,
        "--pane-key",
        pane_key,
    ]
    with suppress(OSError, subprocess.SubprocessError, ValueError, KeyError):
        for existing in await list_terminal_panes(term_session) or ():
            managed_key = str(existing.get("managed_key") or existing.get("key") or "")
            if managed_key == pane_key or managed_key.startswith(f"{pane_key}."):
                await _dispatch_pane_action(
                    term_session, "close", str(existing.get("pane_id") or "")
                )
        pane = await ensure_terminal_pane(
            term_session,
            key=pane_key,
            working_directory=Path(tempfile.gettempdir()),
            workspace_id=workspace_id,
            label=pane_label,
            command=login_argv,
            environment=login_env,
            tokens={
                "forersi_group": "global",
                "forersi_group_order": "0",
                "forersi_member": pane_label,
                "forersi_state": "running",
            },
        )
        await _dispatch_pane_action(term_session, "focus", pane["pane_id"])
        notice = (
            f"已打开 {badge} 登录窗格，完成后将自动返回工作进展。"
            if is_zh
            else f"Opened {badge} sign-in pane; returns automatically when done."
        )
        return True, notice
    cli_hint = _NATIVE_LOGIN_HINTS[normalized_harness]
    return (
        False,
        f"请在终端运行授权命令：{cli_hint}"
        if is_zh
        else f"Run `{cli_hint}` in a terminal to sign in.",
    )


async def run_login_flow(
    harness_key: str,
    *,
    mode: LoginLaunchMode,
    is_zh: bool,
    term_session: str | None,
    pane_key: str | None,
    provider: str | None = None,
    label: str | None = None,
) -> int:
    """Execute staged or single-instance interactive sign-in and return focus to `Work progress`.

    Called by `main()` inside the terminal login pane subprocess.

    Sign-in lifecycle:
        ensure backend CLI installed --> run_isolated_or_default_sign_in(force_staged=(mode=="add"))
        --> [failure in pane] pause for Enter so error text stays readable
        --> [term_session] refocus `forersi.work-progress` pane & close login pane
    """
    harness_name = normalize_budget_harness_key(harness_key)
    badge = display_harness_badge(harness_name)
    clean_provider = (provider or "").strip() or None
    clean_label = (label or "").strip() or None
    target_suffix = f", {clean_label}" if clean_label else ""
    banner = (
        f"── 账号登录 / 添加 ({badge}{target_suffix}) ──\n按 Ctrl+C 可随时取消。\n"
        if is_zh
        else f"── Account Sign-In ({badge}{target_suffix}) ──\nPress Ctrl+C anytime to cancel.\n"
    )
    print(banner, flush=True)
    cancelled = False
    return_code = 1
    try:
        runtime_class = get_agent_runtime_class(harness_name)
        executable = await runtime_class.ensure_installed()

        async def sign_in_with_env(env: dict[str, str]) -> bool:
            if harness_name == "pi" and clean_provider is not None:
                from forersi.agent_runtimes.pi.runtime import PiAgentRuntime

                return await PiAgentRuntime.interactive_sign_in(
                    executable,
                    environment=env,
                    provider=clean_provider,
                    direct_provider_login=True,
                )
            return await runtime_class.interactive_sign_in(executable, environment=env)

        succeeded = await run_isolated_or_default_sign_in(
            harness_name,
            sign_in_with_env,
            force_staged=(mode == "add"),
            custom_label=clean_label,
        )
        return_code = 0 if succeeded else 1
    except (KeyboardInterrupt, SystemExit):
        cancelled = True
        return_code = 130
    finally:
        if not cancelled:
            if term_session and return_code != 0:
                prompt_en = f"\n! Sign-in exited ({return_code}). Press Enter…"
                prompt_zh = f"\n! 登录未完成 (退出码 {return_code})，按回车返回…"
                with suppress(EOFError, KeyboardInterrupt):
                    input(prompt_zh if is_zh else prompt_en)
            elif not term_session:
                status_en = (
                    f"\n! Sign-in exited ({return_code})."
                    if return_code
                    else "\n✓ Sign-in finished."
                )
                status_zh = (
                    f"\n! 登录未完成 (退出码 {return_code})。"
                    if return_code
                    else "\n✓ 已完成登录。"
                )
                print(status_zh if is_zh else status_en, flush=True)
        if term_session:
            with suppress(OSError, subprocess.SubprocessError, ValueError, KeyError):
                panes = await list_terminal_panes(term_session) or ()
                progress_id = next(
                    (
                        str(entry.get("pane_id") or "")
                        for entry in panes
                        if (entry.get("managed_key") or entry.get("key")) == "forersi.work-progress"
                    ),
                    "",
                )
                login_id = next(
                    (
                        str(entry.get("pane_id") or "")
                        for entry in panes
                        if pane_key and (entry.get("managed_key") or entry.get("key")) == pane_key
                    ),
                    "",
                )
                await _dispatch_pane_action(term_session, "focus", progress_id)
                await _dispatch_pane_action(term_session, "close", login_id)
    return return_code


async def _dispatch_pane_action(
    term_session: str, action: Literal["focus", "close"], pane_id: str
) -> None:
    """Invoke `pane.<action>` via Unix socket RPC with CLI fallback."""
    if not pane_id:
        return
    with suppress(OSError, subprocess.CalledProcessError):
        if await call_terminal_rpc(term_session, f"pane.{action}", {"pane_id": pane_id}) is None:
            await run_terminal(["pane", action, pane_id], term_session, capture_output=True)


def main() -> int:
    """CLI entry point for `python -P -m forersi.ui.tui.work_progress.budget.login_runner`."""
    parser = argparse.ArgumentParser(prog="forersi-login-runner")
    parser.add_argument("--harness", required=True)
    parser.add_argument("--mode", choices=("login", "add"), default="login")
    parser.add_argument("--zh", action="store_true")
    parser.add_argument("--term-session", default=None)
    parser.add_argument("--pane-key", default=None)
    parser.add_argument("--provider", default=None)
    parser.add_argument("--label", default=None)
    args = parser.parse_args()
    try:
        return asyncio.run(
            run_login_flow(
                args.harness,
                mode=args.mode,
                is_zh=bool(args.zh),
                term_session=args.term_session,
                pane_key=args.pane_key,
                provider=args.provider,
                label=args.label,
            )
        )
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
