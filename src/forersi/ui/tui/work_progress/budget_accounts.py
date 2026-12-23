# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Account status probing, multi-account profile widgets, and interactive sign-in pane runner."""

from __future__ import annotations

import argparse
import asyncio
import os
import subprocess
import sys
import tempfile
import time
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Horizontal, ItemGrid
from textual.widgets import Button, Static

from forersi.agent_runtimes import get_agent_runtime_class
from forersi.agent_runtimes.account_profiles import (
    ISOLATED_PROFILE_HARNESSES,
    SavedAccountProfile,
    active_account_profile_stamp,
    describe_session_auth,
    format_compact_eta_seconds,
    inspect_local_harness_account,
    list_account_profiles,
    models_match_quota_key,
    profile_exhausted_models,
)
from forersi.agent_runtimes.authentication import run_isolated_or_default_sign_in
from forersi.utils.terminal import (
    call_terminal_rpc,
    ensure_terminal_pane,
    list_terminal_panes,
    run_terminal,
)
from forersi.workflow_runtimes.quota_recovery import (
    infer_paused_session_harnesses,
    inspect_paused_session_quota_state,
)
from forersi.workflow_runtimes.task import TaskRevision
from forersi.workflow_runtimes.task_state import normalize_budget_harness_key

from .i18n import COLOR_AMBER, COLOR_GREEN, PauseDiagnostic, display_harness_badge
from .team_snapshot import QuotaNoticeSnapshot
from .work_progress_runtime import resolve_active_progress_runtime

__all__ = [
    "HarnessAccountStatus",
    "SavedProfileButton",
    "SavedProfileDeleteButton",
    "SavedProfileRow",
    "bracket_button_label",
    "open_harness_login_pane",
    "probe_harness_account_status",
    "resolve_paused_quota_harnesses",
    "run_login_flow",
]

type LoginLaunchMode = Literal["login", "add"]

HARNESS_PROVIDER_TITLES: dict[str, str] = {
    "antigravity": "Google Antigravity (agy)",
    "codex": "OpenAI Codex",
    "claude": "Claude Code",
    "pi": "Pi Agent",
}
NATIVE_LOGIN_HINTS: dict[str, str] = {
    "antigravity": "agy acp --login",
    "codex": "codex login",
    "claude": "claude auth login",
    "pi": "pi auth login <provider>",
}


@dataclass(frozen=True, slots=True)
class HarnessAccountStatus:
    """Fast local CLI installation and sign-in snapshot for one agent backend."""

    harness: str
    provider_title: str
    status_badge: str
    status_color: str
    cli_installed: bool
    signed_in: bool


class SavedProfileButton(Button):
    """One-click profile switch pill keeping `SavedAccountProfile` separate from widget IDs."""

    def __init__(self, profile: SavedAccountProfile, *, is_zh: bool = False) -> None:
        suffix = ""
        if profile.exhausted_models:
            now = time.time()
            future = [
                reset for _, reset in profile.exhausted_models if reset is not None and reset > now
            ]
            suffix = (
                f" · {format_compact_eta_seconds(max(future) - now)}"
                if future
                else (" · 耗尽" if is_zh else " · quota out")
            )
        label = bracket_button_label(f"⇄ {mask_email_short(profile.label, max_len=24)}{suffix}")
        super().__init__(label, classes="quick-btn")
        self.column_width = label.cell_len + 3
        self.profile = profile


class SavedProfileDeleteButton(Button):
    """Compact `[×]` delete button for removing an isolated non-default profile directory."""

    def __init__(self, profile: SavedAccountProfile) -> None:
        super().__init__(Text("[×]"), classes="step-btn")
        self.profile = profile


class SavedProfileRow(Horizontal):
    """Display inactive selectable account profiles (`default` + isolated profiles) for one harness."""

    def __init__(self, harness: str, *, is_zh: bool) -> None:
        super().__init__(id=f"profiles-{harness}", classes="profile-row")
        self.harness = harness
        self.is_zh = is_zh
        self.profiles = list_account_profiles(harness)

    def compose(self) -> ComposeResult:
        """Render up to six alternative accounts, wrapping cleanly on narrow terminals."""
        inactive = [profile for profile in self.profiles if not profile.is_active]
        self.display = bool(inactive)
        if not inactive:
            return
        yield Static(
            Text("备选账号：" if self.is_zh else "Accounts:", style="dim"),
            classes="account-provider",
        )
        switch_buttons = [SavedProfileButton(profile, is_zh=self.is_zh) for profile in inactive[:6]]
        width = max(26, max(button.column_width + 5 for button in switch_buttons))
        with ItemGrid(min_column_width=width):
            for profile, switch_button in zip(inactive[:6], switch_buttons, strict=True):
                with Horizontal(classes="profile-chip"):
                    yield switch_button
                    if profile.profile_id != "default":
                        yield SavedProfileDeleteButton(profile)

    async def reload_profiles(self) -> None:
        """Recompose only when the harness's profile list or active selection changes."""
        profiles = await asyncio.to_thread(list_account_profiles, self.harness)
        if profiles != self.profiles:
            self.profiles = profiles
            await self.recompose()


def bracket_button_label(raw_label: str) -> Text:
    """Wrap `raw_label` in `[...]` as a plain `rich.text.Text` so Textual does not strip Rich markup."""
    cleaned = raw_label.strip()
    return Text(cleaned if cleaned.startswith("[") and cleaned.endswith("]") else f"[{cleaned}]")


def resolve_paused_quota_harnesses(
    *,
    pause_diag: PauseDiagnostic | None,
    session_directory: Path | None = None,
    paused_at: float | None = None,
    latest_revision: TaskRevision | None = None,
    default_harness: str = "agy",
    stop_reason: str | None = None,
) -> set[str]:
    """Resolve which normalized harness key(s) still have an active (`quota != 0`) quota block."""
    if pause_diag is None or pause_diag.kind != "quota" or pause_diag.quota_reset_due:
        return set()
    combined = " ".join(
        part for part in (stop_reason or "", pause_diag.title, pause_diag.detail) if part
    )
    revision_payload = (
        {"task_submission": latest_revision.task_submission.model_dump(mode="json")}
        if latest_revision is not None
        else None
    )
    if "per-harness budget reached" in combined.lower():
        return set(
            infer_paused_session_harnesses(
                session_directory,
                stop_reason=combined,
                model_hint=pause_diag.exhausted_model or "",
                default_harness=default_harness,
                revision_payload=revision_payload,
                skip_if_zeroed=True,
            )
        )
    blocked, _, _ = inspect_paused_session_quota_state(
        session_directory,
        stop_reason=combined,
        paused_at=paused_at,
        default_harness=default_harness,
        revision_payload=revision_payload,
        skip_if_zeroed=True,
    )
    return set(blocked)


def probe_harness_account_status(
    harness_key: str,
    *,
    is_zh: bool,
    quota_notice: QuotaNoticeSnapshot | None = None,
    pause_diag: PauseDiagnostic | None = None,
    paused_on_quota: bool | None = None,
    session_directory: Path | None = None,
    paused_at: float | None = None,
    remote_ssh: bool = False,
) -> HarnessAccountStatus:
    """Inspect local CLI binary and credential metadata in `<3ms` without spawning subprocesses."""
    normalized = normalize_budget_harness_key(harness_key)
    provider_title = HARNESS_PROVIDER_TITLES.get(normalized, normalized)
    effective_paused = (
        paused_on_quota
        if paused_on_quota is not None
        else (
            normalized
            in resolve_paused_quota_harnesses(
                pause_diag=pause_diag,
                session_directory=session_directory,
                paused_at=paused_at,
            )
        )
    )
    if remote_ssh:
        if (
            quota_notice is not None
            and not quota_notice.whole_harness
            and quota_notice.active_fallbacks
            and not effective_paused
        ):
            badge = "远端接力运行中" if is_zh else "Remote failover active"
            color = COLOR_GREEN
        elif quota_notice is not None or effective_paused:
            badge = "远端额度用尽" if is_zh else "Remote quota out"
            color = COLOR_AMBER
        else:
            badge = "远端主机管理" if is_zh else "Managed on remote host"
            color = "#64748b"
        return HarnessAccountStatus(normalized, provider_title, badge, color, False, False)
    snapshot = inspect_local_harness_account(normalized)
    session_auth = describe_session_auth(normalized, session_directory)
    has_session_keys = session_auth.mode == "api_key" and bool(session_auth.all_keys)
    healthy_session_keys = session_auth.healthy_keys if has_session_keys else ()
    explicit_oauth = session_auth.mode == "oauth"

    if has_session_keys and not healthy_session_keys:
        total_keys = len(session_auth.all_keys)
        if is_zh:
            capped_badge = (
                f"! API Key (0/{total_keys} 把可用，需更换)"
                if total_keys > 1
                else "! API Key 限流或失效，需更换"
            )
        else:
            capped_badge = (
                f"! API key (0/{total_keys} usable, replace)"
                if total_keys > 1
                else "! API key capped/invalid, replace"
            )
        return HarnessAccountStatus(
            normalized,
            provider_title,
            capped_badge,
            COLOR_AMBER,
            snapshot.cli_installed,
            False,
        )

    effective_signed_in = bool(healthy_session_keys) or (
        snapshot.has_oauth if explicit_oauth else snapshot.signed_in
    )
    if not snapshot.cli_installed and not effective_signed_in:
        return HarnessAccountStatus(
            normalized,
            provider_title,
            "○ 未安装" if is_zh else "○ Not installed",
            "#64748b",
            False,
            False,
        )
    if effective_signed_in:
        effective_notice = quota_notice
        if effective_notice is not None and not healthy_session_keys:
            _, profile_generation, _ = active_account_profile_stamp(normalized)
            if normalized in ISOLATED_PROFILE_HARNESSES:
                profiles = list_account_profiles(normalized)
                active_profile = next(
                    (p for p in profiles if p.profile_id == snapshot.active_profile_id), None
                )
                has_rotated = profile_generation > 0 or any(
                    p.exhausted_models
                    for p in profiles
                    if p.profile_id != snapshot.active_profile_id
                )
                active_exhausted = active_profile.exhausted_models if active_profile else ()
            else:
                active_profile = None
                has_rotated = profile_generation > 0
                active_exhausted = profile_exhausted_models(normalized, "default")
            if (
                active_profile is not None or normalized not in ISOLATED_PROFILE_HARNESSES
            ) and has_rotated:
                notice_models = effective_notice.models or (None,)
                if not any(
                    any(models_match_quota_key(m, k) for k, _ in active_exhausted)
                    for m in notice_models
                ):
                    effective_notice = None
        if healthy_session_keys:
            healthy_count = len(healthy_session_keys)
            total_count = len(session_auth.all_keys)
            if total_count > 1 and healthy_count < total_count:
                base = (
                    f"✓ API Key ({healthy_count}/{total_count} 把按槽位分流)"
                    if is_zh
                    else f"✓ API key ({healthy_count}/{total_count} slot-pinned)"
                )
            elif healthy_count > 1:
                base = (
                    f"✓ API Key ({healthy_count} 把按槽位分流)"
                    if is_zh
                    else f"✓ API key ({healthy_count} slot-pinned)"
                )
            else:
                base = "✓ API Key" if is_zh else "✓ API key"
            email_suffix = ""
        elif explicit_oauth and normalized == "antigravity":
            base = "✓ OAuth 订阅" if is_zh else "✓ OAuth"
            email_suffix = f" ({mask_email_short(snapshot.identity)})" if snapshot.identity else ""
        else:
            api_only = (
                not explicit_oauth
                and normalized != "pi"
                and snapshot.has_api_key
                and not snapshot.has_oauth
            )
            base = (
                ("✓ API Key" if api_only else "✓ 已登录")
                if is_zh
                else ("✓ API key" if api_only else "✓ Signed in")
            )
            email_suffix = f" ({mask_email_short(snapshot.identity)})" if snapshot.identity else ""
        if effective_notice is None and not effective_paused:
            badge, color = f"{base}{email_suffix}", COLOR_GREEN
        elif (
            effective_notice
            and not effective_notice.whole_harness
            and effective_notice.active_fallbacks
            and not effective_paused
        ):
            tag = "部分限流，已接力" if is_zh else "partial quota, failover active"
            detail = (
                f" ({mask_email_short(snapshot.identity)} · {tag})"
                if (snapshot.identity and not healthy_session_keys)
                else f" ({tag})"
            )
            badge, color = f"{base}{detail}", COLOR_GREEN
        else:
            tag = "额度用尽，需处理" if is_zh else "quota out, action needed"
            badge, color = f"{base}{email_suffix} ({tag})", COLOR_AMBER
        return HarnessAccountStatus(
            normalized, provider_title, badge, color, snapshot.cli_installed, True
        )
    return HarnessAccountStatus(
        normalized,
        provider_title,
        "○ 未登录" if is_zh else "○ Not signed in",
        COLOR_AMBER,
        snapshot.cli_installed,
        False,
    )


async def open_harness_login_pane(
    harness_key: str,
    *,
    mode: LoginLaunchMode,
    is_zh: bool,
    root_session_directory: Path,
) -> tuple[bool, str]:
    """Open an interactive login pane in the active terminal session and return `(launched, message)`."""
    normalized_harness = normalize_budget_harness_key(harness_key)
    badge = display_harness_badge(normalized_harness)
    term_session = os.environ.get("HERDR_SESSION") or root_session_directory.name
    workspace_id = os.environ.get("HERDR_WORKSPACE_ID") or None
    pane_label = f"登录 {badge}" if is_zh else f"login-{badge}"
    pane_key = f"forersi.login.{badge}"
    entry_archive = resolve_active_progress_runtime()
    login_env = {"PYTHONPATH": str(entry_archive)} if entry_archive is not None else None
    login_argv = [
        sys.executable,
        "-P",
        "-m",
        "forersi.ui.tui.work_progress.budget_accounts",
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
                await dispatch_pane_action(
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
        await dispatch_pane_action(term_session, "focus", pane["pane_id"])
        notice = (
            f"已打开 {badge} 登录窗格，完成后将自动返回工作进展。"
            if is_zh
            else f"Opened {badge} sign-in pane; returns automatically when done."
        )
        return True, notice
    cli_hint = NATIVE_LOGIN_HINTS[normalized_harness]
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
    """Execute staged or single-instance interactive sign-in and return focus to `Work progress`."""
    harness_name = normalize_budget_harness_key(harness_key)
    badge = display_harness_badge(harness_name)
    clean_provider = (provider or "").strip() or None
    clean_label = (label or "").strip() or None
    target_suffix = f" · {clean_label}" if clean_label else ""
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
                await dispatch_pane_action(term_session, "focus", progress_id)
                await dispatch_pane_action(term_session, "close", login_id)
    return return_code


def mask_email_short(email: str, *, max_len: int = 34) -> str:
    """Format account email without hiding distinguishing prefixes (`<= max_len` chars shown in full)."""
    cleaned = email.strip()
    if len(cleaned) <= max_len:
        return cleaned
    if "@" not in cleaned:
        return cleaned[: max(4, max_len - 3)] + "…"
    local_part, domain_part = cleaned.split("@", 1)
    keep_length = max(6, max_len - 1 - len(domain_part) - 2)
    prefix = local_part[:keep_length] + "…" if len(local_part) > keep_length else local_part
    candidate = f"{prefix}@{domain_part}"
    if len(candidate) > max_len:
        return candidate[: max(4, max_len - 1)] + "…"
    return candidate


async def dispatch_pane_action(
    term_session: str, action: Literal["focus", "close"], pane_id: str
) -> None:
    """Invoke `pane.<action>` via Unix socket RPC with CLI fallback."""
    if not pane_id:
        return
    with suppress(OSError, subprocess.CalledProcessError):
        if await call_terminal_rpc(term_session, f"pane.{action}", {"pane_id": pane_id}) is None:
            await run_terminal(["pane", action, pane_id], term_session, capture_output=True)


def main() -> int:
    """CLI entry point for `python -P -m forersi.ui.tui.work_progress.budget_accounts`."""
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
