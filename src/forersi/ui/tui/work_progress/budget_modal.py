# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Zero-LLM modal hub for backend accounts, interactive sign-in, role models, and budgets."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import shlex
import subprocess
import sys
import time
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, cast

from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Input, Label, Static

from forersi.agent_runtimes import canonical_harness_name
from forersi.agent_runtimes.authentication import AUTH_PROBE_CACHE_FILENAME
from forersi.agent_runtimes.installation import find_installed_cli
from forersi.agent_runtimes.usage import (
    SessionUsageSummary,
    TokenUsage,
    format_token_count,
    format_usd,
)
from forersi.config import (
    AgentHarness,
    ReasoningEffort,
    UiLanguage,
    WorkflowConfig,
    user_state_dir,
)
from forersi.utils.paths import write_private_text
from forersi.utils.terminal import call_terminal_rpc, ensure_terminal_pane, run_terminal
from forersi.workflow_runtimes.agent_scheduler import AgentAllocation
from forersi.workflow_runtimes.exploration_pool import format_seconds
from forersi.workflow_runtimes.run_state import WorkflowState
from forersi.workflow_runtimes.task import HarnessBudget, Task
from forersi.workflow_runtimes.task_state import normalize_budget_harness_key
from forersi.workflow_runtimes.workflow_runner import WorkflowRunner

from .agent_team_graph import QuotaNoticeSnapshot
from .i18n import (
    COLOR_AMBER,
    COLOR_GREEN,
    COLOR_ROSE,
    PauseDiagnostic,
    display_harness_badge,
    localize_role_noun,
)

COLOR_SLATE = "#64748b"

__all__ = [
    "BudgetHarnessModal",
    "BudgetModalOutcome",
    "HarnessAccountStatus",
    "format_allocation_spec",
    "parse_duration_input",
    "parse_role_allocations_spec",
    "parse_token_input",
    "parse_usd_input",
    "probe_harness_account_status",
]

ALL_HARNESS_KEYS: tuple[str, ...] = ("antigravity", "codex", "claude", "pi")
HARNESS_PROVIDER_LABELS: dict[str, tuple[str, str]] = {
    "antigravity": ("Google Antigravity (agy)", "Google Antigravity (agy)"),
    "codex": ("OpenAI Codex", "OpenAI Codex"),
    "claude": ("Claude Code", "Claude Code"),
    "pi": ("Pi Agent", "Pi Agent"),
}
DEFAULT_HARNESS_MODELS: dict[str, str] = {
    "antigravity": "gemini-4-neon",
    "codex": "gpt-5.4",
    "claude": "claude-sonnet-4-6",
    "pi": "gpt-5.4",
}
LEAD_REVIEW_ROLES: frozenset[str] = frozenset(
    {"coordinator", "supervisor", "checker", "watchdog", "auditor"}
)
VALID_EFFORTS: frozenset[str] = frozenset(
    {"off", "minimal", "low", "medium", "high", "xhigh", "max"}
)
UNLIMITED_TOKENS: frozenset[str] = frozenset(
    {"", "none", "null", "unlimited", "inf", "∞", "不限", "无", "无限"}
)
DURATION_PART_RE = re.compile(r"(\d+(?:\.\d+)?)\s*([dhms]?)", flags=re.IGNORECASE)
ALLOC_TOKEN_RE = re.compile(
    r"^\s*(?:([a-zA-Z0-9_-]+)\s*[/:\s]\s*)?([^\s@x×*]+)"
    r"(?:\s*@\s*([a-zA-Z0-9_-]+))?"
    r"(?:\s*(?:[x×*]\s*)?(unlimited|∞|\d+))?\s*$",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class HarnessAccountStatus:
    """Fast local CLI installation and sign-in snapshot for one agent backend."""

    harness: str
    provider_title: str
    status_badge: str
    status_color: str
    cli_installed: bool
    signed_in: bool


class BudgetModalOutcome:
    """Result returned to `WorkProgressApp` when `BudgetHarnessModal` closes."""

    def __init__(self, *, saved: bool, resume_requested: bool, message: str = "") -> None:
        self.saved = saved
        self.resume_requested = resume_requested
        self.message = message


EMAIL_TOKEN_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


def mask_email_short(email: str) -> str:
    """Format account email without hiding distinguishing prefixes (`<= 34` chars shown in full)."""
    cleaned = email.strip()
    if len(cleaned) <= 34:
        return cleaned
    if "@" not in cleaned:
        return cleaned[:31] + "…"
    local, domain = cleaned.split("@", 1)
    keep = max(8, 33 - len(domain) - 2)
    prefix = local[:keep] + "…" if len(local) > keep else local
    return f"{prefix}@{domain}"


def read_agy_account_email(home: Path) -> str:
    """Extract the active Google Antigravity (`agy`) signed-in email in <1ms without subprocesses."""
    jetski = read_json_dict(home / ".gemini" / "jetski-standalone-oauth-token-unified")
    for key in ("id_token_email", "email", "user_email"):
        val = str(jetski.get(key) or "").strip()
        if "@" in val:
            return val
    for pbtxt in (
        home / ".gemini" / "antigravity-cli" / "antigravity_state.pbtxt",
        home / ".gemini" / "antigravity" / "antigravity_state.pbtxt",
    ):
        if not pbtxt.is_file():
            continue
        try:
            raw = pbtxt.read_text(encoding="utf-8", errors="ignore")[:16384]
        except OSError:
            continue
        if (m := EMAIL_TOKEN_RE.search(raw)) is not None:
            return m.group(0)
    return ""


def read_codex_account_email(auth_data: Mapping[str, object]) -> str:
    """Decode optional `email` claim from `~/.codex/auth.json` OAuth `id_token` JWT payload."""
    tokens = auth_data.get("tokens")
    if not isinstance(tokens, Mapping):
        return ""
    id_tok = str(tokens.get("id_token") or "").strip()
    parts = id_tok.split(".")
    if len(parts) < 2:
        return ""
    payload_b64 = parts[1] + ("=" * (-len(parts[1]) % 4))
    try:
        payload = json.loads(base64.urlsafe_b64decode(payload_b64).decode("utf-8"))
    except (ValueError, UnicodeError):
        return ""
    if isinstance(payload, Mapping):
        email = str(payload.get("email") or "").strip()
        if "@" in email:
            return email
    return ""


def format_signed_in_badge(
    *,
    is_zh: bool,
    base_label: str,
    email: str,
    quota_notice: QuotaNoticeSnapshot | None,
    paused_on_quota: bool,
) -> tuple[str, str]:
    """Build a clear status badge preserving both login identity and partial/full quota state."""
    email_sfx = f" ({mask_email_short(email)})" if email else ""
    if quota_notice is None and not paused_on_quota:
        return (f"{base_label}{email_sfx}", COLOR_GREEN)
    has_healthy_fallback = (
        quota_notice is not None
        and not quota_notice.whole_harness
        and bool(quota_notice.active_fallbacks)
        and not paused_on_quota
    )
    if has_healthy_fallback:
        tag = "部分模型限流" if is_zh else "partial quota"
        detail = f" ({mask_email_short(email)} · {tag})" if email else f" ({tag})"
        return (f"{base_label}{detail}", COLOR_GREEN)
    tag = "额度受限" if is_zh else "Quota hit"
    return (f"{base_label} · ! {tag}{email_sfx}", COLOR_AMBER)


def read_json_dict(path: Path) -> dict[str, object]:
    """Read `path` as a JSON object, returning `{}` when absent or malformed."""
    if not path.is_file():
        return {}
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def probe_harness_account_status(
    harness_key: str,
    *,
    is_zh: bool,
    quota_notice: QuotaNoticeSnapshot | None = None,
    pause_diag: PauseDiagnostic | None = None,
) -> HarnessAccountStatus:
    """Inspect local CLI binary and credential metadata in <3ms without spawning subprocesses."""
    hk = normalize_budget_harness_key(harness_key)
    en_title, zh_title = HARNESS_PROVIDER_LABELS.get(hk, (hk, hk))
    title = zh_title if is_zh else en_title
    home = Path.home()
    state_dir = user_state_dir()
    probe_cache = read_json_dict(state_dir / AUTH_PROBE_CACHE_FILENAME)

    if hk == "antigravity":
        exe = find_installed_cli(
            "agy",
            home / ".local" / "bin" / ("agy.cmd" if os.name == "nt" else "agy"),
        )
        agy_stamp = read_json_dict(state_dir / "agy_headless_auth.json")
        has_stamp_ok = any(
            isinstance(v, Mapping) and v.get("status") == "ok" for v in agy_stamp.values()
        )
        has_unauth = any(
            isinstance(v, Mapping) and v.get("status") == "unauthenticated"
            for v in agy_stamp.values()
        )
        has_cache_ok = any(str(k).startswith("agy:") for k in probe_cache)
        has_cli_state = (
            (home / ".gemini" / "antigravity-cli" / "antigravity_state.pbtxt").is_file()
            or (home / ".gemini" / "antigravity" / "antigravity_state.pbtxt").is_file()
            or (home / ".gemini" / "jetski-standalone-oauth-token-unified").is_file()
        )
        has_env = bool(
            os.environ.get("AGY_ADC_AUTH", "").lower() == "true" or os.environ.get("GEMINI_API_KEY")
        )
        signed_in = has_env or ((has_stamp_ok or has_cache_ok or has_cli_state) and not has_unauth)
        paused_on_agy_quota = (
            pause_diag is not None
            and pause_diag.kind == "quota"
            and any(
                tok in (pause_diag.title + " " + pause_diag.detail).lower()
                for tok in ("agy", "antigravity", "gemini", "claude-sonnet-5", "claude-opus-5")
            )
        )
        if exe is None:
            return HarnessAccountStatus(
                hk, title, "○ 未安装" if is_zh else "○ Not installed", COLOR_SLATE, False, False
            )
        if signed_in:
            email = read_agy_account_email(home)
            base_lbl = (
                ("✓ API Key" if (has_env and not has_cli_state) else "✓ 已登录")
                if is_zh
                else ("✓ API key" if (has_env and not has_cli_state) else "✓ Signed in")
            )
            badge, col = format_signed_in_badge(
                is_zh=is_zh,
                base_label=base_lbl,
                email=email,
                quota_notice=quota_notice,
                paused_on_quota=paused_on_agy_quota,
            )
            return HarnessAccountStatus(hk, title, badge, col, True, True)
        return HarnessAccountStatus(
            hk, title, "○ 未登录" if is_zh else "○ Not signed in", COLOR_AMBER, True, False
        )

    if hk == "codex":
        exe = find_installed_cli(
            "codex",
            home / ".local" / "bin" / ("codex.exe" if os.name == "nt" else "codex"),
        )
        codex_home = Path(os.environ.get("CODEX_HOME") or (home / ".codex")).expanduser()
        auth_data = read_json_dict(codex_home / "auth.json")
        auth_mode = str(auth_data.get("auth_mode") or "").strip().lower()
        tokens = auth_data.get("tokens")
        has_oauth = auth_mode == "chatgpt" or (isinstance(tokens, Mapping) and bool(tokens))
        has_apikey = bool(auth_data.get("OPENAI_API_KEY") or os.environ.get("OPENAI_API_KEY"))
        signed_in = has_oauth or has_apikey
        if exe is None and not signed_in:
            return HarnessAccountStatus(
                hk, title, "○ 未安装" if is_zh else "○ Not installed", COLOR_SLATE, False, False
            )
        if signed_in:
            email = read_codex_account_email(auth_data) if has_oauth else ""
            base_lbl = (
                ("✓ 已登录" if has_oauth else "✓ API Key")
                if is_zh
                else ("✓ Signed in" if has_oauth else "✓ API key")
            )
            badge, col = format_signed_in_badge(
                is_zh=is_zh,
                base_label=base_lbl,
                email=email,
                quota_notice=quota_notice,
                paused_on_quota=False,
            )
            return HarnessAccountStatus(hk, title, badge, col, exe is not None, True)
        return HarnessAccountStatus(
            hk,
            title,
            "○ 未登录" if is_zh else "○ Not signed in",
            COLOR_AMBER,
            exe is not None,
            False,
        )

    if hk == "claude":
        exe = find_installed_cli(
            "claude",
            home / ".local" / "bin" / ("claude.exe" if os.name == "nt" else "claude"),
        )
        cfg_dir = os.environ.get("CLAUDE_CONFIG_DIR")
        claude_cfg = (
            Path(cfg_dir).expanduser() / ".claude.json" if cfg_dir else (home / ".claude.json")
        )
        cdata = read_json_dict(claude_cfg)
        oauth = cdata.get("oauthAccount")
        has_oauth = isinstance(oauth, Mapping) and bool(
            oauth.get("accountUuid") or oauth.get("emailAddress")
        )
        has_apikey = bool(os.environ.get("ANTHROPIC_API_KEY"))
        signed_in = has_oauth or has_apikey
        if exe is None and not signed_in:
            return HarnessAccountStatus(
                hk, title, "○ 未安装" if is_zh else "○ Not installed", COLOR_SLATE, False, False
            )
        email = (
            str(oauth.get("emailAddress") or "").strip()
            if (has_oauth and isinstance(oauth, Mapping))
            else ""
        )
        if signed_in:
            base_lbl = (
                ("✓ 已登录" if has_oauth else "✓ API Key")
                if is_zh
                else ("✓ Signed in" if has_oauth else "✓ API key")
            )
            badge, col = format_signed_in_badge(
                is_zh=is_zh,
                base_label=base_lbl,
                email=email,
                quota_notice=quota_notice,
                paused_on_quota=False,
            )
            return HarnessAccountStatus(hk, title, badge, col, exe is not None, True)
        return HarnessAccountStatus(
            hk,
            title,
            "○ 未登录" if is_zh else "○ Not signed in",
            COLOR_AMBER,
            exe is not None,
            False,
        )

    from forersi.agent_runtimes.pi.runtime import has_local_pi_credentials

    exe = find_installed_cli(
        "pi",
        home / ".pi" / "agent" / "bin" / ("pi.cmd" if os.name == "nt" else "pi"),
    )
    if exe is None:
        return HarnessAccountStatus(
            hk, title, "○ 未安装" if is_zh else "○ Not installed", COLOR_SLATE, False, False
        )
    pi_signed_in = has_local_pi_credentials({})
    if pi_signed_in:
        badge, col = format_signed_in_badge(
            is_zh=is_zh,
            base_label="✓ 已登录" if is_zh else "✓ Signed in",
            email="",
            quota_notice=quota_notice,
            paused_on_quota=False,
        )
        return HarnessAccountStatus(hk, title, badge, col, True, True)
    return HarnessAccountStatus(
        hk, title, "○ 未登录" if is_zh else "○ Not signed in", COLOR_AMBER, True, False
    )


def build_interactive_login_script(
    harness_key: str,
    *,
    is_zh: bool,
    term_session: str | None = None,
    pane_key: str | None = None,
) -> list[str]:
    """Build a self-contained interactive login command that auto-returns to `Work progress` on finish or Ctrl+C."""
    hk = normalize_budget_harness_key(harness_key)
    badge = display_harness_badge(hk)
    banner_msg = (
        f"── 账号登录 / 切换 ({badge}) ──\\n"
        "提示：如果选错或想取消，直接按 Ctrl+C 即可自动关闭本页并返回「工作进展」。\\n"
        if is_zh
        else f"── Account Sign-In / Switch ({badge}) ──\\n"
        "Tip: Press Ctrl+C anytime to cancel and return automatically to Work progress.\\n"
    )
    done_msg = (
        "\\n✓ 登录流程已结束，按回车键立即返回「工作进展」…"
        if is_zh
        else "\\n✓ Sign-in flow finished. Press Enter to return to Work progress…"
    )
    code = f"""
import asyncio, json, subprocess, sys
from pathlib import Path
from tempfile import TemporaryDirectory
from forersi.config import user_state_dir
from forersi.agent_runtimes import get_agent_runtime_class
from forersi.agent_runtimes.authentication import AUTH_PROBE_CACHE_FILENAME
from forersi.utils.paths import stage_runtime_asset
from forersi.utils.terminal import call_terminal_rpc

hk = {hk!r}
term_session = {term_session!r}
pane_key = {pane_key!r}

async def return_to_progress() -> None:
    if not term_session:
        return
    try:
        listing = await call_terminal_rpc(term_session, "pane.list", {{}})
        panes = (listing or {{}}).get("panes", []) if isinstance(listing, dict) else []
        wp_id = None
        self_id = None
        for p in panes:
            if not isinstance(p, dict):
                continue
            pid = p.get("pane_id")
            mkey = str(p.get("managed_key") or p.get("key") or "")
            if mkey == "forersi.work-progress":
                wp_id = pid
            elif pane_key and mkey == pane_key:
                self_id = pid
        if wp_id:
            await call_terminal_rpc(term_session, "pane.focus", {{"pane_id": wp_id}})
        if self_id:
            await call_terminal_rpc(term_session, "pane.close", {{"pane_id": self_id}})
    except Exception:
        pass

async def main() -> None:
    print({banner_msg!r}, flush=True)
    cancelled = False
    try:
        rt_cls = get_agent_runtime_class(hk)
        exe = await rt_cls.ensure_installed()
        if hk == "antigravity":
            rc = subprocess.call([str(exe), "acp", "--login"])
        elif hk == "codex":
            rc = subprocess.call([str(exe), "login"])
        elif hk == "claude":
            rc = subprocess.call([str(exe), "auth", "login"])
        else:
            from forersi.agent_runtimes.pi import runtime as pi_mod
            rc = 0
            with TemporaryDirectory(prefix="forersi-pi-login-") as d:
                cf = Path(d) / "choice.json"
                sel = [
                    str(exe), "--offline", "--no-session", "--no-approve", "--no-tools",
                    "--no-mcp", "--no-skills", "--no-prompt-templates", "--no-context-files",
                    "--no-extensions", "--extension",
                    str(stage_runtime_asset(Path(pi_mod.__file__).resolve().with_name("login.ts"), "pi")),
                    "--forersi-login-output", str(cf),
                ]
                if subprocess.call(sel) == 0 and cf.is_file():
                    ch = json.loads(cf.read_bytes())
                    cmd = [str(exe), "auth", "login", str(ch["provider"])]
                    if ch.get("api_key"):
                        cmd.append("--api-key")
                    rc = subprocess.call(cmd)
                else:
                    cancelled = True
        if rc in (-2, 130):
            cancelled = True
        sd = user_state_dir()
        for fname in (AUTH_PROBE_CACHE_FILENAME, "agy_headless_auth.json"):
            try:
                (sd / fname).unlink(missing_ok=True)
            except OSError:
                pass
        if not cancelled and not term_session:
            try:
                input({done_msg!r})
            except (EOFError, KeyboardInterrupt):
                pass
    except KeyboardInterrupt:
        pass
    finally:
        await return_to_progress()

try:
    asyncio.run(main())
except KeyboardInterrupt:
    pass
"""
    return [sys.executable, "-c", code.strip()]


def parse_duration_input(raw: str) -> float | None:
    """Parse human duration text (`6h`, `90m`, `1h30m`, `21600`, or blank/`不限`) into seconds."""
    cleaned = raw.strip().lower()
    if cleaned in UNLIMITED_TOKENS:
        return None
    if re.fullmatch(r"\d+(?:\.\d+)?", cleaned):
        val = float(cleaned)
        if val <= 0:
            raise ValueError("Time budget must be positive or blank.")
        return val
    total = 0.0
    pos = 0
    for match in DURATION_PART_RE.finditer(cleaned):
        if cleaned[pos : match.start()].strip():
            raise ValueError(f"Invalid duration format: {raw!r} (examples: 6h, 90m, 1h30m)")
        pos = match.end()
        amount = float(match.group(1))
        unit = (match.group(2) or "s").lower()
        mult = {"d": 86400.0, "h": 3600.0, "m": 60.0, "s": 1.0}[unit]
        total += amount * mult
    if cleaned[pos:].strip() or total <= 0:
        raise ValueError(f"Invalid duration format: {raw!r} (examples: 6h, 90m, 1h30m)")
    return round(total, 1)


def parse_usd_input(raw: str) -> float | None:
    """Parse USD amount (`800`, `$800`, `1250.5`, or blank/`不限`) into a positive float."""
    cleaned = raw.strip().lower().lstrip("$").replace(",", "").strip()
    if cleaned in UNLIMITED_TOKENS:
        return None
    try:
        val = float(cleaned)
    except ValueError as exc:
        raise ValueError(f"Invalid USD budget: {raw!r}") from exc
    if val <= 0:
        raise ValueError("USD budget must be greater than 0 or blank.")
    return round(val, 4)


def parse_token_input(raw: str) -> int | None:
    """Parse token cap (`500M`, `2B`, `800K`, `500000000`, or blank/`不限`) into an integer."""
    cleaned = raw.strip().lower().replace(",", "").strip()
    if cleaned in UNLIMITED_TOKENS:
        return None
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([kmb]?)", cleaned)
    if m is None:
        raise ValueError(f"Invalid token budget: {raw!r} (examples: 500M, 2B)")
    amount = float(m.group(1))
    suffix = m.group(2)
    mult = {"": 1, "k": 1_000, "m": 1_000_000, "b": 1_000_000_000}[suffix]
    total = round(amount * mult)
    if total <= 0:
        raise ValueError("Token budget must be greater than 0 or blank.")
    return total


def format_duration_input(seconds: float | None) -> str:
    """Format seconds into compact editable text (`6h`, `1h30m`, or empty string when unlimited)."""
    if seconds is None or seconds <= 0:
        return ""
    secs = round(seconds)
    if secs % 3600 == 0:
        return f"{secs // 3600}h"
    if secs % 60 == 0:
        hours, rem_m = divmod(secs // 60, 60)
        return f"{hours}h{rem_m}m" if hours > 0 else f"{rem_m}m"
    return format_seconds(secs)


def format_token_input(tokens: int | None) -> str:
    """Format token budget into compact editable text (`500M`, `2B`, or empty string)."""
    if tokens is None or tokens <= 0:
        return ""
    if tokens % 1_000_000_000 == 0:
        return f"{tokens // 1_000_000_000}B"
    if tokens % 1_000_000 == 0:
        return f"{tokens // 1_000_000}M"
    if tokens % 1_000 == 0:
        return f"{tokens // 1_000}K"
    return str(tokens)


def format_allocation_spec(
    allocations: list[AgentAllocation],
    *,
    default_harness: str,
) -> str:
    """Format role `AgentAllocation` list into concise human syntax (`agy/model@high x 3`)."""
    parts: list[str] = []
    for alloc in allocations:
        h_disp = display_harness_badge(alloc.harness or default_harness)
        q_disp = "∞" if alloc.quota == "unlimited" else str(alloc.quota)
        parts.append(f"{h_disp}/{alloc.model}@{alloc.effort} x {q_disp}")
    return ", ".join(parts)


def parse_role_allocations_spec(
    raw: str,
    *,
    default_harness: str,
    prior_allocations: list[AgentAllocation],
) -> list[AgentAllocation]:
    """Parse `harness/model@effort x quota, ...` back into validated `AgentAllocation` entries."""
    chunks = [chunk.strip() for chunk in re.split(r"[,;]+", raw) if chunk.strip()]
    if not chunks:
        raise ValueError("Each role requires at least one model allocation.")
    default_effort: ReasoningEffort = prior_allocations[0].effort if prior_allocations else "high"
    default_subagents = prior_allocations[0].max_subagents if prior_allocations else None
    parsed: list[AgentAllocation] = []
    for chunk in chunks:
        m = ALLOC_TOKEN_RE.match(chunk)
        if m is None:
            raise ValueError(
                f"Cannot parse allocation {chunk!r} (expected e.g. agy/gemini-4-neon@high x 3)"
            )
        raw_h, raw_model, raw_effort, raw_quota = m.groups()
        h_name = display_harness_badge(raw_h or default_harness)
        canon_h = canonical_harness_name("agy" if h_name == "agy" else h_name)
        harness_val: AgentHarness = "agy" if canon_h == "antigravity" else canon_h
        effort_str = (raw_effort or default_effort).strip().lower()
        if effort_str not in VALID_EFFORTS:
            raise ValueError(
                f"Unknown effort {effort_str!r} in {chunk!r} (valid: {', '.join(sorted(VALID_EFFORTS))})"
            )
        quota_val: int | str
        if raw_quota is None:
            quota_val = 1
        elif raw_quota.lower() in ("unlimited", "∞"):
            quota_val = "unlimited"
        else:
            quota_val = int(raw_quota)
        sub_cap = next(
            (p.max_subagents for p in prior_allocations if p.model == raw_model),
            default_subagents,
        )
        parsed.append(
            AgentAllocation(
                harness=harness_val,
                model=raw_model.strip(),
                effort=cast("ReasoningEffort", effort_str),
                quota=cast("Any", quota_val),
                max_subagents=sub_cap,
            )
        )
    return parsed


class BudgetHarnessModal(ModalScreen[BudgetModalOutcome | None]):
    """Zero-LLM modal hub for backend accounts, interactive sign-in, role models, and budgets."""

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("escape", "cancel", "Cancel", show=False),
        Binding("b", "cancel", "Cancel", show=False),
    ]

    DEFAULT_CSS = """
    BudgetHarnessModal {
        align: center middle;
        background: transparent;
    }
    #budget-dialog {
        width: 118;
        max-width: 98%;
        height: auto;
        max-height: 92%;
        background: $background;
        color: $text;
        border: round $text-muted;
        padding: 1 2;
    }
    #budget-title-row {
        height: 1;
        margin-bottom: 1;
    }
    #budget-title {
        width: 1fr;
        text-style: bold;
    }
    #budget-banner {
        margin-bottom: 1;
    }
    #budget-scroll {
        height: auto;
        max-height: 36;
    }
    .section-title {
        text-style: bold;
        margin-top: 1;
    }
    .section-hint {
        color: $text-muted;
        margin-bottom: 1;
    }
    .field-row {
        height: 1;
        margin-bottom: 1;
        align-vertical: middle;
    }
    .account-row {
        height: 1;
        margin-bottom: 1;
        align-vertical: middle;
    }
    .account-title {
        width: 1fr;
        height: 1;
        content-align: left middle;
    }
    .field-label {
        width: 18;
        color: $text-muted;
        content-align: left middle;
        height: 1;
    }
    BudgetHarnessModal Input,
    BudgetHarnessModal Input:hover,
    BudgetHarnessModal Input:focus,
    BudgetHarnessModal Input.-invalid,
    BudgetHarnessModal Input.-invalid:focus {
        height: 1;
        min-height: 1;
        border: none !important;
        padding: 0 1;
        background: $surface;
        color: $text;
        text-style: underline;
    }
    BudgetHarnessModal Input:focus {
        color: #2f6fed;
        text-style: bold underline;
    }
    BudgetHarnessModal Button,
    BudgetHarnessModal Button:hover,
    BudgetHarnessModal Button:focus,
    BudgetHarnessModal Button.-active,
    BudgetHarnessModal Button.-default,
    BudgetHarnessModal Button:disabled {
        height: 1;
        min-height: 1;
        border: none !important;
        tint: transparent;
    }
    .compact-input {
        width: 22;
    }
    .harness-input {
        width: 12;
        margin-left: 1;
    }
    .role-input {
        width: 1fr;
    }
    .quick-btn {
        min-width: 6;
        padding: 0 1;
        margin-left: 1;
        background: $surface;
        color: $text-muted;
        text-style: none;
    }
    .quick-btn:hover,
    .quick-btn:focus {
        color: #2f6fed;
        text-style: bold;
    }
    .login-btn {
        min-width: 6;
        padding: 0 1;
        margin-left: 1;
        background: $surface;
        color: #2f6fed;
        text-style: bold;
    }
    .login-btn:hover,
    .login-btn:focus {
        background: #2f6fed;
        color: #ffffff;
    }
    #budget-error {
        color: #e11d48;
        height: auto;
    }
    #budget-footer {
        height: 1;
        margin-top: 1;
        align-horizontal: right;
    }
    #budget-footer > Button {
        margin-left: 1;
        height: 1;
        padding: 0 2;
        border: none;
    }
    #btn-save-resume {
        background: #2f6fed;
        color: #ffffff;
        text-style: bold;
    }
    #btn-save-only {
        background: $background;
        color: $text;
        text-style: bold;
    }
    #btn-cancel {
        background: transparent;
        color: $text-muted;
    }
    """

    def __init__(
        self,
        *,
        session_directory: Path,
        output_dir: Path,
        language: UiLanguage,
        usage_summary: SessionUsageSummary,
        workflow_state: WorkflowState | None,
        pause_diag: PauseDiagnostic | None,
        quota_notices: tuple[QuotaNoticeSnapshot, ...] = (),
        root_session_directory: Path | None = None,
    ) -> None:
        super().__init__()
        self.session_directory = session_directory
        self.root_session_directory = root_session_directory or session_directory
        self.output_dir = output_dir
        self.language = language
        self.usage_summary = usage_summary
        self.workflow_state = workflow_state
        self.pause_diag = pause_diag
        self.quota_notices = quota_notices
        self.task_store = Task(session_directory, auto_start_clock=False)
        self.latest_revision = self.task_store.current_task
        self.default_harness = self.read_default_harness()
        self.role_keys: list[str] = (
            list(self.latest_revision.task_submission.agent_team.roles.keys())
            if self.latest_revision is not None
            else []
        )
        self.account_statuses: dict[str, HarnessAccountStatus] = {
            hk: probe_harness_account_status(
                hk,
                is_zh=(language == "zh"),
                quota_notice=next((q for q in quota_notices if q.harness == hk), None),
                pause_diag=pause_diag,
            )
            for hk in ALL_HARNESS_KEYS
        }

    @property
    def is_zh(self) -> bool:
        return self.language == "zh"

    def read_default_harness(self) -> str:
        wf = WorkflowRunner.read_workflow_session(self.session_directory) or {}
        return str(wf.get("harness") or "agy")

    def render_account_head(self, hk: str) -> Text:
        acct = self.account_statuses[hk]
        hu = self.usage_summary.by_harness.get(hk, TokenUsage())
        head_txt = Text(no_wrap=True)
        head_txt.append(acct.provider_title, style="bold")
        head_txt.append("  ")
        head_txt.append(acct.status_badge, style=f"bold {acct.status_color}")
        if hu.total_tokens > 0 or hu.cost_usd > 0:
            head_txt.append(
                f"  ({format_usd(hu.cost_usd)} · {format_token_count(hu.total_tokens)})",
                style="dim",
            )
        return head_txt

    def compose(self) -> ComposeResult:
        is_zh = self.is_zh
        title = (
            f"账号授权、模型与预算设置 ({self.session_directory.name})"
            if is_zh
            else f"Accounts, Models & Budgets ({self.session_directory.name})"
        )
        with Vertical(id="budget-dialog"):
            with Horizontal(id="budget-title-row"):
                yield Static(title, id="budget-title")
                yield Button(
                    "↻ 刷新登录状态" if is_zh else "↻ Refresh status",
                    id="btn-refresh-auth",
                    classes="quick-btn",
                )
            if self.pause_diag is not None:
                col = COLOR_ROSE if self.pause_diag.kind == "fault" else COLOR_AMBER
                banner = Text()
                sep = "：" if is_zh else ": "
                banner.append(f"! {self.pause_diag.title}{sep}", style=f"bold {col}")
                banner.append(self.pause_diag.detail)
                yield Static(banner, id="budget-banner")

            with VerticalScroll(id="budget-scroll"):
                yield Static(
                    "1. 后端账号与分项限额"
                    if is_zh
                    else "1. Backend accounts & optional per-backend caps",
                    classes="section-title",
                )
                yield Static(
                    (
                        "所有后端（含订阅与 API Key）统一按相同标准统计 Token 与估算成本；右侧可一键打开授权终端或按需设置单后端限额。"
                        if is_zh
                        else "All backends (subscriptions and API keys alike) count tokens and estimated cost uniformly; sign in or set optional per-backend caps on the right."
                    ),
                    classes="section-hint",
                )

                sub = (
                    self.latest_revision.task_submission
                    if self.latest_revision is not None
                    else None
                )
                norm_h_budgets: dict[str, HarnessBudget] = (
                    {
                        normalize_budget_harness_key(k): v
                        for k, v in sub.constraints.harness_budgets.items()
                    }
                    if sub is not None
                    else {}
                )

                for hk in ALL_HARNESS_KEYS:
                    acct = self.account_statuses[hk]
                    hb = norm_h_budgets.get(hk)
                    login_lbl = (
                        ("换号" if acct.signed_in else "登录")
                        if is_zh
                        else ("Switch" if acct.signed_in else "Sign in")
                    )
                    logout_btn = Button(
                        "退出" if is_zh else "Sign out",
                        id=f"btn-logout-{hk}",
                        classes="quick-btn",
                    )
                    logout_btn.display = acct.signed_in
                    with Horizontal(classes="account-row"):
                        yield Static(
                            self.render_account_head(hk),
                            id=f"acct-head-{hk}",
                            classes="account-title",
                        )
                        if sub is not None:
                            yield Input(
                                value=f"{hb.cost_budget:g}"
                                if (hb and hb.cost_budget is not None)
                                else "",
                                placeholder="USD 不限" if is_zh else "USD none",
                                id=f"in-hcost-{hk}",
                                classes="harness-input",
                            )
                            yield Input(
                                value=format_token_input(hb.token_budget if hb else None),
                                placeholder="Token 不限" if is_zh else "Tokens none",
                                id=f"in-htok-{hk}",
                                classes="harness-input",
                            )
                        yield Button(
                            login_lbl,
                            id=f"btn-login-{hk}",
                            classes="login-btn",
                        )
                        yield logout_btn

                if sub is None:
                    msg = (
                        "当前会话尚未生成初始任务修订，完成上方账号登录后返回即可启动立项。"
                        if is_zh
                        else "No task revision exists yet; sign in above and return to start."
                    )
                    yield Static(msg, classes="section-hint")
                else:
                    yield Static(
                        "2. 角色模型与限流兜底" if is_zh else "2. Role models & quota failover",
                        classes="section-title",
                    )
                    yield Static(
                        (
                            "格式：后端/模型@推理强度 x 并发数；逗号追加 `x 0` 槽位可在主模型限流时自动接力。"
                            if is_zh
                            else "Syntax: backend/model@effort x concurrency; append `, backend/model@high x 0` for automatic quota failover."
                        ),
                        classes="section-hint",
                    )
                    with Horizontal(classes="field-row"):
                        yield Label("快捷填入" if is_zh else "Quick fill", classes="field-label")
                        yield Button(
                            "用 agy" if is_zh else "Use agy",
                            id="preset-switch-agy",
                            classes="quick-btn",
                        )
                        yield Button(
                            "用 Codex" if is_zh else "Use Codex",
                            id="preset-switch-codex",
                            classes="quick-btn",
                        )
                        yield Button(
                            "用 Claude" if is_zh else "Use Claude",
                            id="preset-switch-claude",
                            classes="quick-btn",
                        )
                        yield Button(
                            "+Codex 兜底" if is_zh else "+Codex failover",
                            id="quick-standby-codex",
                            classes="quick-btn",
                        )
                        yield Button(
                            "+Claude 兜底" if is_zh else "+Claude failover",
                            id="quick-standby-claude",
                            classes="quick-btn",
                        )

                    for idx, role_name in enumerate(self.role_keys):
                        allocs = sub.agent_team.roles[role_name]
                        disp_role = localize_role_noun(role_name, "zh") if is_zh else role_name
                        with Horizontal(classes="field-row"):
                            yield Label(disp_role, classes="field-label")
                            yield Input(
                                value=format_allocation_spec(
                                    allocs, default_harness=self.default_harness
                                ),
                                id=f"in-role-{idx}",
                                classes="role-input",
                            )

                    c = sub.constraints
                    tot = self.usage_summary.total
                    elapsed_str = format_seconds(round(self.task_store.elapsed_seconds))
                    spent_str = format_usd(tot.cost_usd)
                    tok_str = format_token_count(tot.total_tokens)
                    yield Static(
                        (
                            f"3. 全局时长与总预算上限（已运行 {elapsed_str} · 累计 {spent_str} · {tok_str} Token）"
                            if is_zh
                            else f"3. Session limits (elapsed {elapsed_str} · spent {spent_str} · {tok_str} tokens)"
                        ),
                        classes="section-title",
                    )
                    with Horizontal(classes="field-row"):
                        yield Label(
                            "运行时间上限" if is_zh else "Time limit", classes="field-label"
                        )
                        yield Input(
                            value=format_duration_input(c.time_budget),
                            placeholder="不限 (如 6h / 90m)" if is_zh else "Unlimited (e.g. 6h)",
                            id="in-time-budget",
                            classes="compact-input",
                        )
                        yield Button("+2h", id="bump-time-2h", classes="quick-btn")
                        yield Button("+6h", id="bump-time-6h", classes="quick-btn")
                        yield Button(
                            "不限" if is_zh else "None", id="clear-time", classes="quick-btn"
                        )

                    with Horizontal(classes="field-row"):
                        yield Label(
                            "总费用上限 (USD)" if is_zh else "Total USD cap",
                            classes="field-label",
                        )
                        yield Input(
                            value=f"{c.cost_budget:g}" if c.cost_budget is not None else "",
                            placeholder="不限 (如 800)" if is_zh else "Unlimited (e.g. 800)",
                            id="in-cost-budget",
                            classes="compact-input",
                        )
                        yield Button("+$200", id="bump-cost-200", classes="quick-btn")
                        yield Button("+$500", id="bump-cost-500", classes="quick-btn")
                        yield Button(
                            "不限" if is_zh else "None", id="clear-cost", classes="quick-btn"
                        )

                    with Horizontal(classes="field-row"):
                        yield Label(
                            "总 Token 上限" if is_zh else "Total token cap",
                            classes="field-label",
                        )
                        yield Input(
                            value=format_token_input(c.token_budget),
                            placeholder="不限 (如 2B / 500M)" if is_zh else "Unlimited (e.g. 2B)",
                            id="in-token-budget",
                            classes="compact-input",
                        )
                        yield Button(
                            "不限" if is_zh else "None", id="clear-token", classes="quick-btn"
                        )

            yield Static("", id="budget-error")
            with Horizontal(id="budget-footer"):
                if self.latest_revision is None:
                    yield Button("关闭 (Esc)" if is_zh else "Close (Esc)", id="btn-cancel")
                else:
                    yield Button("取消 (Esc)" if is_zh else "Cancel (Esc)", id="btn-cancel")
                    if self.workflow_state == WorkflowState.RUNNING:
                        yield Button(
                            "保存并热生效" if is_zh else "Save & Apply Live",
                            id="btn-save-only",
                        )
                    else:
                        yield Button("仅保存" if is_zh else "Save Only", id="btn-save-only")
                        yield Button(
                            "▶ 保存并恢复运行" if is_zh else "▶ Save & Resume",
                            id="btn-save-resume",
                        )

    def action_cancel(self) -> None:
        self.dismiss(None)

    @on(Button.Pressed)
    async def handle_button(self, event: Button.Pressed) -> None:
        bid = event.button.id or ""
        if bid == "btn-cancel":
            self.dismiss(None)
            return
        if bid == "btn-refresh-auth":
            self.refresh_account_statuses()
            return
        if bid.startswith("btn-login-"):
            hk = bid.removeprefix("btn-login-")
            await self.launch_harness_login(hk)
            return
        if bid.startswith("btn-logout-"):
            hk = bid.removeprefix("btn-logout-")
            await self.logout_harness(hk)
            return
        if bid == "bump-time-2h":
            self.bump_time_hours(2.0)
            return
        if bid == "bump-time-6h":
            self.bump_time_hours(6.0)
            return
        if bid == "clear-time":
            self.query_one("#in-time-budget", Input).value = ""
            return
        if bid == "bump-cost-200":
            self.bump_cost_usd(200.0)
            return
        if bid == "bump-cost-500":
            self.bump_cost_usd(500.0)
            return
        if bid == "clear-cost":
            self.query_one("#in-cost-budget", Input).value = ""
            return
        if bid == "clear-token":
            self.query_one("#in-token-budget", Input).value = ""
            return
        if bid.startswith("quick-standby-"):
            target_h = bid.removeprefix("quick-standby-")
            self.append_standby_harness(target_h)
            return
        if bid == "preset-switch-agy":
            depleted_agy = {
                m for q in self.quota_notices if q.harness == "antigravity" for m in q.models
            }
            self.apply_backend_preset(
                "antigravity",
                lead_model=(
                    "claude-opus-5-5" if "gemini-4-carbon" in depleted_agy else "gemini-4-carbon"
                ),
                pool_model=(
                    "claude-sonnet-5-5" if "gemini-4-neon" in depleted_agy else "gemini-4-neon"
                ),
                lead_effort="medium",
            )
            return
        if bid == "preset-switch-codex":
            self.apply_backend_preset("codex", lead_model="gpt-5.4", pool_model="gpt-5.4")
            return
        if bid == "preset-switch-claude":
            self.apply_backend_preset(
                "claude",
                lead_model="claude-opus-4-6",
                pool_model="claude-sonnet-4-6",
            )
            return
        if bid == "btn-save-only":
            self.commit_changes(resume_after=False)
            return
        if bid == "btn-save-resume":
            self.commit_changes(resume_after=True)

    def refresh_account_statuses(self) -> None:
        """Re-probe local CLI auth status in place without closing the modal."""
        is_zh = self.is_zh
        for hk in ALL_HARNESS_KEYS:
            acct = probe_harness_account_status(
                hk,
                is_zh=is_zh,
                quota_notice=next((q for q in self.quota_notices if q.harness == hk), None),
                pause_diag=self.pause_diag,
            )
            self.account_statuses[hk] = acct
            self.query_one(f"#acct-head-{hk}", Static).update(self.render_account_head(hk))
            self.query_one(f"#btn-login-{hk}", Button).label = (
                ("换号" if acct.signed_in else "登录")
                if is_zh
                else ("Switch" if acct.signed_in else "Sign in")
            )
            self.query_one(f"#btn-logout-{hk}", Button).display = acct.signed_in

    async def logout_harness(self, harness_key: str) -> None:
        """Sign out local OAuth/session credentials for `harness_key` and refresh the modal row."""
        hk = normalize_budget_harness_key(harness_key)
        home = Path.home()
        state_dir = user_state_dir()

        def run_logout_io() -> None:
            if hk == "antigravity":
                for p in (
                    home / ".gemini" / "jetski-standalone-oauth-token-unified",
                    home / ".gemini" / "antigravity-cli" / "antigravity_state.pbtxt",
                    home / ".gemini" / "antigravity" / "antigravity_state.pbtxt",
                    state_dir / "agy_headless_auth.json",
                ):
                    with suppress(OSError):
                        p.unlink(missing_ok=True)
            elif hk == "codex":
                exe = find_installed_cli(
                    "codex",
                    home / ".local" / "bin" / ("codex.exe" if os.name == "nt" else "codex"),
                )
                if exe is not None:
                    with suppress(OSError, subprocess.SubprocessError):
                        subprocess.run(
                            [str(exe), "logout"],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            timeout=5,
                            check=False,
                        )
                codex_home = Path(os.environ.get("CODEX_HOME") or (home / ".codex")).expanduser()
                with suppress(OSError):
                    (codex_home / "auth.json").unlink(missing_ok=True)
            elif hk == "claude":
                exe = find_installed_cli(
                    "claude",
                    home / ".local" / "bin" / ("claude.exe" if os.name == "nt" else "claude"),
                )
                if exe is not None:
                    with suppress(OSError, subprocess.SubprocessError):
                        subprocess.run(
                            [str(exe), "auth", "logout"],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            timeout=5,
                            check=False,
                        )
                cfg_dir = os.environ.get("CLAUDE_CONFIG_DIR")
                claude_cfg = (
                    Path(cfg_dir).expanduser() / ".claude.json"
                    if cfg_dir
                    else (home / ".claude.json")
                )
                cdata = read_json_dict(claude_cfg)
                if "oauthAccount" in cdata:
                    cdata.pop("oauthAccount", None)
                    with suppress(OSError):
                        write_private_text(
                            claude_cfg,
                            json.dumps(cdata, indent=2, ensure_ascii=False) + "\n",
                        )
            else:
                pi_dir = Path(
                    os.environ.get("PI_CODING_AGENT_DIR") or (home / ".pi" / "agent")
                ).expanduser()
                with suppress(OSError):
                    (pi_dir / "auth.json").unlink(missing_ok=True)
            with suppress(OSError):
                (state_dir / AUTH_PROBE_CACHE_FILENAME).unlink(missing_ok=True)

        await asyncio.to_thread(run_logout_io)
        self.refresh_account_statuses()

    async def launch_harness_login(self, harness_key: str) -> None:
        """Open and focus an interactive sign-in / account-switch terminal pane for `harness_key`."""
        hk = normalize_budget_harness_key(harness_key)
        badge = display_harness_badge(hk)
        term_session = os.environ.get("HERDR_SESSION") or self.root_session_directory.name
        workspace_id = os.environ.get("HERDR_WORKSPACE_ID") or None
        pane_label = f"登录 {badge}" if self.is_zh else f"login-{badge}"
        pane_key = f"forersi.login.{badge}.{int(time.time())}"
        login_argv = build_interactive_login_script(
            hk,
            is_zh=self.is_zh,
            term_session=term_session,
            pane_key=pane_key,
        )

        try:
            pane = await ensure_terminal_pane(
                term_session,
                key=pane_key,
                working_directory=self.root_session_directory,
                workspace_id=workspace_id,
                label=pane_label,
                command=login_argv,
                tokens={
                    "forersi_group": "global",
                    "forersi_group_order": "0",
                    "forersi_member": pane_label,
                    "forersi_state": "running",
                },
            )
            focused = await call_terminal_rpc(
                term_session, "pane.focus", {"pane_id": pane["pane_id"]}
            )
            if focused is None:
                await run_terminal(
                    ["pane", "focus", pane["pane_id"]], term_session, capture_output=True
                )
            msg = (
                f"已打开 {badge} 登录窗格，完成授权后点击左侧「工作进展」即可返回。"
                if self.is_zh
                else f"Opened {badge} sign-in pane; click 'Work progress' in the sidebar once done."
            )
            self.dismiss(BudgetModalOutcome(saved=False, resume_requested=False, message=msg))
            return
        except Exception:
            pass

        if sys.platform == "darwin":
            quoted = shlex.join(login_argv)
            ghostty = Path("/Applications/Ghostty.app")
            try:
                if ghostty.is_dir():
                    await asyncio.to_thread(
                        subprocess.Popen,
                        ["open", "-na", str(ghostty), "--args", "-e", "/bin/zsh", "-lc", quoted],
                    )
                else:
                    osa = f'tell application "Terminal" to do script {json.dumps(quoted)}\ntell application "Terminal" to activate'
                    await asyncio.to_thread(subprocess.Popen, ["osascript", "-e", osa])
                msg = (
                    f"已在新终端窗口打开 {badge} 登录流程，完成后重新打开「⚙ 账号与预算」即可生效。"
                    if self.is_zh
                    else f"Opened {badge} sign-in in a new terminal window."
                )
                self.dismiss(BudgetModalOutcome(saved=False, resume_requested=False, message=msg))
                return
            except OSError as exc:
                self.query_one("#budget-error", Static).update(str(exc))
                return

        err_msg = (
            f"请在新终端运行授权命令：{badge} login"
            if self.is_zh
            else f"Run `{badge} login` in a terminal to sign in."
        )
        self.query_one("#budget-error", Static).update(err_msg)

    def bump_time_hours(self, delta_hours: float) -> None:
        inp = self.query_one("#in-time-budget", Input)
        try:
            cur = parse_duration_input(inp.value)
        except ValueError:
            cur = None
        base = max(cur or 0.0, self.task_store.elapsed_seconds)
        inp.value = format_duration_input(base + delta_hours * 3600.0)

    def bump_cost_usd(self, delta_usd: float) -> None:
        inp = self.query_one("#in-cost-budget", Input)
        try:
            cur = parse_usd_input(inp.value)
        except ValueError:
            cur = None
        base = max(cur or 0.0, self.usage_summary.total.cost_usd)
        inp.value = f"{round(base + delta_usd, 2):g}"

    def append_standby_harness(self, short_h: str) -> None:
        canon_h = normalize_budget_harness_key(short_h)
        model = DEFAULT_HARNESS_MODELS.get(canon_h, "gpt-5.4")
        badge = display_harness_badge(canon_h)
        suffix = f"{badge}/{model}@high x 0"
        for idx in range(len(self.role_keys)):
            inp = self.query_one(f"#in-role-{idx}", Input)
            if f"{badge}/" not in inp.value:
                inp.value = f"{inp.value.strip()}, {suffix}" if inp.value.strip() else suffix

    def apply_backend_preset(
        self,
        short_h: str,
        *,
        lead_model: str,
        pool_model: str,
        lead_effort: str | None = None,
    ) -> None:
        if self.latest_revision is None:
            return
        canon_h = normalize_budget_harness_key(short_h)
        badge = display_harness_badge(canon_h)
        sub = self.latest_revision.task_submission
        for idx, role_name in enumerate(self.role_keys):
            inp = self.query_one(f"#in-role-{idx}", Input)
            try:
                cur_allocs = parse_role_allocations_spec(
                    inp.value,
                    default_harness=self.default_harness,
                    prior_allocations=sub.agent_team.roles[role_name],
                )
            except ValueError:
                cur_allocs = sub.agent_team.roles[role_name]
            total_q: int | str = 0
            effort = cur_allocs[0].effort if cur_allocs else "high"
            for item in cur_allocs:
                if item.quota == "unlimited":
                    total_q = "unlimited"
                    break
                total_q = int(total_q) + int(item.quota)
            q_str = "∞" if total_q == "unlimited" else str(max(1, int(total_q)))
            is_lead = role_name.strip().lower() in LEAD_REVIEW_ROLES
            chosen_model = lead_model if is_lead else pool_model
            chosen_effort = lead_effort if (is_lead and lead_effort) else effort
            inp.value = f"{badge}/{chosen_model}@{chosen_effort} x {q_str}"

    def commit_changes(self, *, resume_after: bool) -> None:
        err_widget = self.query_one("#budget-error", Static)
        if self.latest_revision is None:
            self.dismiss(None)
            return
        try:
            new_time = parse_duration_input(self.query_one("#in-time-budget", Input).value)
            new_cost = parse_usd_input(self.query_one("#in-cost-budget", Input).value)
            new_tokens = parse_token_input(self.query_one("#in-token-budget", Input).value)

            new_h_budgets: dict[str, HarnessBudget] = {}
            for hk in ALL_HARNESS_KEYS:
                h_cost = parse_usd_input(self.query_one(f"#in-hcost-{hk}", Input).value)
                h_tok = parse_token_input(self.query_one(f"#in-htok-{hk}", Input).value)
                if h_cost is not None or h_tok is not None:
                    new_h_budgets[display_harness_badge(hk)] = HarnessBudget(
                        token_budget=h_tok,
                        cost_budget=h_cost,
                    )

            sub = self.latest_revision.task_submission
            new_roles: dict[str, list[AgentAllocation]] = {}
            for idx, role_name in enumerate(self.role_keys):
                raw_spec = self.query_one(f"#in-role-{idx}", Input).value
                new_roles[role_name] = parse_role_allocations_spec(
                    raw_spec,
                    default_harness=self.default_harness,
                    prior_allocations=sub.agent_team.roles[role_name],
                )

            updated_constraints = sub.constraints.model_copy(
                update={
                    "time_budget": new_time,
                    "cost_budget": new_cost,
                    "token_budget": new_tokens,
                    "harness_budgets": new_h_budgets,
                }
            )
            updated_team = sub.agent_team.model_copy(update={"roles": new_roles})
            updated_sub = sub.model_copy(
                update={
                    "constraints": updated_constraints,
                    "agent_team": updated_team,
                }
            )

            fresh_task = Task(self.session_directory, auto_start_clock=False)
            fresh_task.sync_usage(
                total_tokens=self.usage_summary.total.total_tokens,
                cost_usd=self.usage_summary.total.cost_usd,
                by_harness=self.usage_summary.by_harness,
            )
            rev = fresh_task.publish_task(updated_sub, allow_clear_stop=True)
            self.sync_entry_harness_if_migrated(new_roles)
        except Exception as exc:
            err_widget.update(str(exc))
            return

        msg = (
            f"已保存第 {rev.revision_number} 版模型与预算配置"
            if self.is_zh
            else f"Saved task revision {rev.revision_number}"
        )
        self.dismiss(BudgetModalOutcome(saved=True, resume_requested=resume_after, message=msg))

    def sync_entry_harness_if_migrated(
        self,
        new_roles: Mapping[str, list[AgentAllocation]],
    ) -> None:
        """Update saved `harness`/`entry_model` on stopped sessions when all active roles migrated."""
        if self.workflow_state == WorkflowState.RUNNING:
            return
        active_pairs = [
            (
                canonical_harness_name(alloc.harness or self.default_harness),
                alloc.model,
            )
            for allocs in new_roles.values()
            for alloc in allocs
            if alloc.quota != 0
        ]
        if not active_pairs:
            return
        cur_canon = canonical_harness_name(self.default_harness)
        if any(h == cur_canon for h, _ in active_pairs):
            return
        next_canon, next_model = active_pairs[0]
        next_h = "agy" if next_canon == "antigravity" else next_canon
        for path in (
            WorkflowRunner.runtime_directory(self.session_directory)
            / WorkflowConfig.SESSION_RECORD_NAME,
            WorkflowRunner.session_record_path(self.output_dir, self.session_directory.name),
        ):
            if not path.is_file():
                continue
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(raw, dict):
                    continue
                raw["harness"] = next_h
                raw["entry_model"] = next_model
                write_private_text(path, json.dumps(raw, indent=2, ensure_ascii=False) + "\n")
            except (OSError, ValueError):
                continue
