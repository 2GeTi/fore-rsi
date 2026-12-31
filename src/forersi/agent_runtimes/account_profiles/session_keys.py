# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Explicit per-session API key binding, 1-token liveness probing, seat parsing, and locked JSON.

Single owner for `<session>/runtime/harnesses/<harness>/api_keys.json` (`0o600`):
  - Paid API keys are bound strictly when explicitly configured; exhausted OAuth subscriptions
    NEVER auto-fallback to paid API keys.
  - One-token generation probes catch `401`/`403` and `429` spending caps upfront (zero external
    calls inside offline test sandboxes).
  - `mutate_locked_private_json` enforces per-file thread + OS locks raising
    `AccountLockTimeoutError` on contention (never misclassified as 401).
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import socket
import time
import zlib
from collections.abc import Generator, Iterable, Mapping, Sequence
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Literal, cast
from urllib.parse import urlsplit

import httpx2

from forersi.agent_runtimes.installation import find_installed_cli
from forersi.agent_runtimes.isolation import (
    HARNESS_AMBIENT_API_KEYS,
    isolated_harness_env_unsets,
)
from forersi.config import WorkflowConfig
from forersi.utils.paths import (
    exclusive_file_lock,
    read_json_object,
    read_text_optional,
    write_private_text,
)
from forersi.workflow_runtimes.exploration_pool.task_state import normalize_budget_harness_key

from .profile_store import (
    _SINGLETON_PREFIXES,
    _sync_isolated_profile_links,
    default_agy_installed_path,
    default_harness_config_dir,
    find_claude_cli,
    find_pi_cli,
    invalidate_stat_cached_json,
    normalize_member_base_seat,
    parse_member_seat_and_generation,
    read_stat_cached_json,
    resolve_profile_config_dir,
    resolve_runtime_endpoint_hints,
    split_member_reference,
    state_root_for_home,
)
from .quota_ledger import (
    INVALID_API_KEY_RE,
    AccountLockTimeoutError,
    classify_profile_quota_or_auth_fault,
    is_burst_rate_limit_fault,
)

__all__ = [
    "SESSION_API_KEYS_FILENAME",
    "SESSION_OAUTH_PROFILES_FILENAME",
    "SESSION_SINGLE_API_KEY_FILENAME",
    "ApiKeyProbeError",
    "SessionApiKeyEntry",
    "SessionAuthMode",
    "clear_session_auth_override",
    "configure_session_api_keys",
    "configure_session_oauth_mode",
    "describe_session_auth",
    "has_explicit_env_credentials",
    "infer_enclosing_session_dir",
    "is_offline_verification_sandbox",
    "match_seat_assignment",
    "materialize_session_key_home",
    "mutate_locked_private_json",
    "normalize_member_base_seat",
    "parse_member_seat_and_generation",
    "probe_and_configure_session_api_keys",
    "probe_session_api_key_pool",
    "select_ephemeral_session_api_key",
    "select_member_session_api_key",
    "session_key_launch_overrides",
    "session_member_credential_tag",
    "split_member_reference",
]

type SessionAuthMode = Literal["default", "oauth", "api_key"]
type _ProbeVerdictStatus = Literal[
    "ok",
    "rate_limited_burst",
    "quota_exhausted",
    "unauthorized",
    "forbidden",
    "unreachable",
]

SESSION_API_KEYS_FILENAME = "api_keys.json"
SESSION_OAUTH_PROFILES_FILENAME = "account_profiles.json"
SESSION_SINGLE_API_KEY_FILENAME = "api_key"
_ENV_DISABLED_KEYS_FILENAME = ".env_api_keys_disabled.json"
_API_KEY_PROBE_CACHE_FILENAME = "api_key_probes.json"
_PROBE_CACHE_TTL_SECONDS = 600.0
_PROBE_TIMEOUT_SECONDS = 10.0
_QUOTA_DISABLED_KEY_TTL_SECONDS = 3600.0
_AUTH_DISABLED_KEY_TTL_SECONDS = 6 * 3600.0
_HARD_QUOTA_429_RE = re.compile(
    r"per[\s_-]*(?:day|week|month)\b"
    r"|(?:requests?|tokens?|queries|calls|permodel)per(?:day|week|month)"
    r"|\b(?:daily|weekly|monthly)\b[^\n]{0,60}\b(?:quota|limit|cap|allowance)\b",
    re.IGNORECASE,
)

_HARNESS_SUBDIR = {"antigravity": "agy", "codex": "codex", "claude": "claude", "pi": "pi"}
_FIXED_PROVIDER = {"antigravity": "google", "codex": "openai", "claude": "anthropic"}
_PI_PROVIDERS = frozenset(
    {
        "google",
        "openai",
        "anthropic",
        "openrouter",
        "deepseek",
        "moonshot",
        "moonshotai",
        "moonshotai-cn",
        "xai",
        "mistral",
        "groq",
    }
)
_PI_ALIASES = {
    "gemini": "google",
    "google-ai-ultra": "google",
    "openai-codex": "openai",
    "claude": "anthropic",
}
_PROVIDER_DEFAULTS: dict[str, tuple[str, str]] = {
    "openai": ("https://api.openai.com/v1", "gpt-4o-mini"),
    "openrouter": ("https://openrouter.ai/api/v1", "openai/gpt-4o-mini"),
    "deepseek": ("https://api.deepseek.com", "deepseek-chat"),
    "moonshotai": ("https://api.moonshot.ai/v1", "moonshot-v1-8k"),
    "moonshotai-cn": ("https://api.moonshot.cn/v1", "moonshot-v1-8k"),
    "xai": ("https://api.x.ai/v1", "grok-3-mini"),
    "mistral": ("https://api.mistral.ai/v1", "mistral-small-latest"),
    "groq": ("https://api.groq.com/openai/v1", "llama-3.1-8b-instant"),
}
_GROUP_SLOT_OFFSETS = {
    "global": 0,
    "explorers": 0,
    "maintainers": 0,
    "experimenters": 1,
    "supervisors": 1,
    "checkers": 2,
    "knowledge": 2,
    "watchdogs": 3,
    "auditors": 3,
}
_PROXY_LINE_RE = re.compile(
    r"(?im)^\s*(?:export\s+)?(?:https_proxy|HTTPS_PROXY|http_proxy|HTTP_PROXY)\s*=\s*(.+)$"
)
_URL_TOKEN_RE = re.compile(r"https?://[^\s\"'}$]+")


@dataclass(frozen=True, slots=True)
class SessionApiKeyEntry:
    raw_token: str
    provider: str
    secret: str
    fingerprint: str
    masked_tail: str


@dataclass(frozen=True, slots=True)
class _DisabledKeyRecord:
    fingerprint: str
    http_status: int
    kind: Literal["quota_exhausted", "unauthorized", "forbidden"]
    reason: str
    disabled_at: float


@dataclass(frozen=True, slots=True)
class _SessionAuthSnapshot:
    harness: str
    mode: SessionAuthMode
    all_keys: tuple[SessionApiKeyEntry, ...]
    healthy_keys: tuple[SessionApiKeyEntry, ...]
    disabled_keys: dict[str, _DisabledKeyRecord]
    assignments: dict[str, int | str]
    source: Literal["none", "file", "env"]


@dataclass(frozen=True, slots=True)
class _ApiKeyProbeVerdict:
    index: int
    entry: SessionApiKeyEntry
    status: _ProbeVerdictStatus
    http_status: int | None
    detail: str
    from_cache: bool = False

    @property
    def usable(self) -> bool:
        return self.status in ("ok", "rate_limited_burst")

    @property
    def hard_invalid(self) -> bool:
        return self.status in ("unauthorized", "forbidden")

    @property
    def quota_capped(self) -> bool:
        return self.status == "quota_exhausted"


@dataclass(frozen=True, slots=True)
class _SessionKeyPoolProbeReport:
    harness: str
    verdicts: tuple[_ApiKeyProbeVerdict, ...]
    healthy_entries: tuple[SessionApiKeyEntry, ...]
    quarantined_verdicts: tuple[_ApiKeyProbeVerdict, ...]
    rejected_verdicts: tuple[_ApiKeyProbeVerdict, ...]

    @property
    def all_usable(self) -> bool:
        return (
            bool(self.healthy_entries)
            and not self.quarantined_verdicts
            and not self.rejected_verdicts
        )

    def format_failure_summary(self, *, is_zh: bool) -> str:
        targets = self.rejected_verdicts or self.quarantined_verdicts or self.verdicts
        joined = ("；" if is_zh else "; ").join(
            _format_verdict(verdict, is_zh=is_zh) for verdict in targets if not verdict.usable
        )
        prefix = (
            "API Key 1-Token 生成验活未通过："
            if is_zh
            else "API key 1-token generation check failed: "
        )
        return f"{prefix}{joined}"

    def format_quarantine_notice(self, *, is_zh: bool) -> str:
        if not self.quarantined_verdicts:
            return ""
        skipped = ("、" if is_zh else ", ").join(
            _format_verdict(verdict, is_zh=is_zh) for verdict in self.quarantined_verdicts
        )
        kept, total = len(self.healthy_entries), len(self.verdicts)
        if is_zh:
            return f"已启用 {kept}/{total} 把可用 Key 按槽位分流（已自动隔离：{skipped}）"
        return f"Applied {kept}/{total} healthy slot-pinned keys (quarantined: {skipped})"


class ApiKeyProbeError(ValueError):
    def __init__(self, report: _SessionKeyPoolProbeReport, *, is_zh: bool = False) -> None:
        super().__init__(report.format_failure_summary(is_zh=is_zh))
        self.report = report


# -------------------------------------------------------------------------
# Locked private JSON & session path / seat identity helpers
# -------------------------------------------------------------------------


@contextmanager
def mutate_locked_private_json(
    target_file: Path, *, timeout_seconds: float = 2.5
) -> Generator[dict[str, object]]:
    """Atomically read-modify-write `target_file` (`0o600`), raising `AccountLockTimeoutError`."""
    target_file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock_file = target_file.parent / f".{target_file.name}.lock"
    bounded = max(0.05, timeout_seconds)
    with ExitStack() as stack:
        try:
            stack.enter_context(exclusive_file_lock(lock_file, timeout_seconds=bounded))
        except TimeoutError:
            raise AccountLockTimeoutError(
                f"File lock timeout acquiring {target_file.name}"
            ) from None
        before = dict(read_json_object(target_file) or {})
        payload = json.loads(json.dumps(before))
        yield payload
        if payload != before or not target_file.is_file():
            write_private_text(
                target_file, json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
            )
            invalidate_stat_cached_json(target_file)


def _session_harness_dir(harness_key: str, session_directory: Path) -> Path:
    subdir = _HARNESS_SUBDIR[normalize_budget_harness_key(harness_key)]
    return (
        session_directory
        / WorkflowConfig.RUNTIME_DIR_NAME
        / WorkflowConfig.HARNESSES_DIR_NAME
        / subdir
    )


def infer_enclosing_session_dir(paths: Iterable[Path | None]) -> Path | None:
    seen: set[Path] = set()
    for raw_path in paths:
        if raw_path is None:
            continue
        with suppress(OSError):
            resolved = Path(raw_path).expanduser().resolve()
            for candidate in (resolved, *resolved.parents):
                if candidate in seen:
                    continue
                seen.add(candidate)
                runtime_dir = candidate / WorkflowConfig.RUNTIME_DIR_NAME
                if (runtime_dir / WorkflowConfig.SESSION_RECORD_NAME).is_file() or (
                    runtime_dir / WorkflowConfig.HARNESSES_DIR_NAME
                ).is_dir():
                    return candidate
    return None


def _coupled_outer_session(session_dir: Path) -> Path | None:
    raw = read_stat_cached_json(
        session_dir / WorkflowConfig.RUNTIME_DIR_NAME / "parent_outer_session.json"
    )
    if not isinstance(raw, Mapping):
        return None
    inner = session_dir.resolve()
    outputs_root = inner.parent
    for key in ("directory", "name"):
        ref = str(raw.get(key) or "").strip()
        if not ref or ref in {".", ".."}:
            continue
        direct = Path(ref).expanduser()
        if (
            ("/" in ref.replace("\\", "/") or direct.is_absolute())
            and direct.is_dir()
            and direct.resolve() != inner
        ):
            return direct.resolve()
        leaf = ref.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
        if leaf and leaf not in {".", ".."}:
            for parent in (outputs_root, outputs_root.parent / "coupled_inner" / "outputs"):
                sibling = parent / leaf
                if sibling.is_dir() and sibling.resolve() != inner:
                    return sibling.resolve()
    return None


def _candidate_session_harness_dirs(
    normalized_harness: str, workflow_directory: Path | None
) -> list[Path]:
    candidates: list[Path] = []
    if workflow_directory is None:
        return candidates
    with suppress(OSError):
        current = workflow_directory.expanduser().resolve()
        for _ in range(4):
            harness_dir = _session_harness_dir(normalized_harness, current)
            if harness_dir not in candidates:
                candidates.append(harness_dir)
            if current.parent.name != WorkflowConfig.SUBWORKFLOWS_DIR_NAME:
                break
            current = current.parent.parent
        outer = _coupled_outer_session(current)
        if outer is not None:
            outer_dir = _session_harness_dir(normalized_harness, outer)
            if outer_dir not in candidates:
                candidates.append(outer_dir)
    return candidates


def _resolve_owning_pool_session_dir(
    normalized_harness: str,
    session_directory: Path,
    *,
    filenames: Sequence[str] = (SESSION_API_KEYS_FILENAME, SESSION_SINGLE_API_KEY_FILENAME),
    prefer_enclosing_root: bool = False,
) -> Path:
    candidates = _candidate_session_harness_dirs(normalized_harness, session_directory)
    order = tuple(reversed(candidates)) if prefer_enclosing_root else tuple(candidates)
    for harness_dir in order:
        if any((harness_dir / filename).is_file() for filename in filenames):
            return harness_dir.parent.parent.parent
    if prefer_enclosing_root and candidates:
        return candidates[-1].parent.parent.parent
    return session_directory.expanduser().resolve()


def _deterministic_member_slot_index(clean_group: str, base_agent: str) -> int:
    offset = _GROUP_SLOT_OFFSETS.get(clean_group, zlib.crc32(clean_group.encode()))
    _, seat_num, _ = parse_member_seat_and_generation(base_agent)
    if seat_num > 0 and base_agent not in _SINGLETON_PREFIXES:
        return offset + max(0, seat_num - 1)
    return offset if base_agent in _SINGLETON_PREFIXES else offset + zlib.crc32(base_agent.encode())


def match_seat_assignment[T](
    assignments: Mapping[str, T],
    *,
    clean_group: str,
    clean_agent: str,
    base_agent: str,
    base_full_seat: str,
    session_scope: str = "",
    node_label: str = "",
) -> T | None:
    if not assignments:
        return None
    full_exact = f"{clean_group}/{clean_agent}" if clean_group else clean_agent
    role_prefix = parse_member_seat_and_generation(base_agent)[0]
    base_selectors = (full_exact, base_full_seat, clean_agent, base_agent)
    prefixes = [p for p in (node_label.strip().lower(), session_scope.strip().lower()) if p]
    selectors = [
        *(f"{prefix}:{sel}" for prefix in prefixes for sel in base_selectors),
        *base_selectors,
        role_prefix,
        clean_group,
    ]
    for selector in selectors:
        if selector and selector in assignments:
            return assignments[selector]
    return None


# -------------------------------------------------------------------------
# Explicit API key binding & slot selection (zero auto-fallback from OAuth)
# -------------------------------------------------------------------------


def has_explicit_env_credentials(harness_key: str) -> bool:
    normalized = normalize_budget_harness_key(harness_key)
    if normalized == "antigravity" and os.environ.get("AGY_ADC_AUTH", "").strip():
        return True
    return any(
        bool(os.environ.get(var, "").strip())
        for var in HARNESS_AMBIENT_API_KEYS.get(normalized, ())
    )


def _parse_api_keys_input(
    harness_key: str,
    raw_text: str,
    *,
    default_model: str | None = None,
    session_directory: Path | None = None,
) -> tuple[SessionApiKeyEntry, ...]:
    normalized = normalize_budget_harness_key(harness_key)
    pi_provider = _infer_pi_provider(default_model, session_directory) if normalized == "pi" else ""
    entries: list[SessionApiKeyEntry] = []
    seen: set[str] = set()
    for token in re.split(r"[\s,;]+", raw_text.strip()):
        if not token:
            continue
        entry = _parse_key_token(normalized, token, pi_provider=pi_provider, strict=True)
        assert entry is not None
        if entry.fingerprint not in seen:
            seen.add(entry.fingerprint)
            entries.append(entry)
    if not entries:
        raise ValueError(f"Enter at least one API key for {normalized}.")
    return tuple(entries)


def configure_session_oauth_mode(harness_key: str, session_directory: Path) -> None:
    normalized = normalize_budget_harness_key(harness_key)
    owning = _resolve_owning_pool_session_dir(
        normalized, session_directory, prefer_enclosing_root=True
    )
    target_dir = _session_harness_dir(normalized, owning)
    target_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    pool_file = target_dir / SESSION_API_KEYS_FILENAME
    lock_file = target_dir / f".{SESSION_API_KEYS_FILENAME}.lock"
    with exclusive_file_lock(lock_file):
        write_private_text(pool_file, json.dumps({"mode": "oauth", "keys": []}, indent=2) + "\n")
        invalidate_stat_cached_json(pool_file)
        (target_dir / SESSION_SINGLE_API_KEY_FILENAME).unlink(missing_ok=True)
        env_disabled = target_dir / _ENV_DISABLED_KEYS_FILENAME
        env_disabled.unlink(missing_ok=True)
        invalidate_stat_cached_json(env_disabled)


def clear_session_auth_override(harness_key: str, session_directory: Path) -> None:
    normalized = normalize_budget_harness_key(harness_key)
    candidates = _candidate_session_harness_dirs(normalized, session_directory)
    for harness_dir in candidates:
        if not harness_dir.is_dir():
            continue
        pool_file = harness_dir / SESSION_API_KEYS_FILENAME
        lock_file = harness_dir / f".{SESSION_API_KEYS_FILENAME}.lock"
        with exclusive_file_lock(lock_file):
            pool_file.unlink(missing_ok=True)
            invalidate_stat_cached_json(pool_file)
            (harness_dir / SESSION_SINGLE_API_KEY_FILENAME).unlink(missing_ok=True)
            env_disabled = harness_dir / _ENV_DISABLED_KEYS_FILENAME
            env_disabled.unlink(missing_ok=True)
            invalidate_stat_cached_json(env_disabled)


def _serialize_disabled_keys(
    disabled_keys: Mapping[str, _DisabledKeyRecord],
    *,
    valid_fps: set[str],
) -> dict[str, dict[str, object]]:
    return {
        fp: {
            "http_status": rec.http_status,
            "kind": rec.kind,
            "reason": rec.reason[:240],
            "disabled_at": rec.disabled_at,
        }
        for fp, rec in disabled_keys.items()
        if fp in valid_fps
    }


def _env_disabled_keys_path(normalized: str, session_directory: Path | None) -> Path:
    if session_directory is not None:
        owning = _resolve_owning_pool_session_dir(
            normalized, session_directory, prefer_enclosing_root=True
        )
        return _session_harness_dir(normalized, owning) / _ENV_DISABLED_KEYS_FILENAME
    return state_root_for_home() / "account_profiles" / normalized / _ENV_DISABLED_KEYS_FILENAME


def _persist_env_disabled_keys(
    normalized: str,
    session_directory: Path | None,
    disabled_keys: Mapping[str, _DisabledKeyRecord],
    *,
    valid_fps: set[str],
) -> None:
    target = _env_disabled_keys_path(normalized, session_directory)
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock_file = target.parent / f".{target.name}.lock"
    serialized = _serialize_disabled_keys(disabled_keys, valid_fps=valid_fps)
    with exclusive_file_lock(lock_file):
        if serialized:
            write_private_text(
                target,
                json.dumps({"disabled_keys": serialized}, ensure_ascii=False, indent=2) + "\n",
            )
        else:
            target.unlink(missing_ok=True)
        invalidate_stat_cached_json(target)


def _update_file_disabled_keys(
    normalized: str,
    session_directory: Path,
    disabled_keys: Mapping[str, _DisabledKeyRecord],
    *,
    default_model: str | None = None,
) -> None:
    owning = _resolve_owning_pool_session_dir(normalized, session_directory)
    target_dir = _session_harness_dir(normalized, owning)
    pool_file = target_dir / SESSION_API_KEYS_FILENAME
    if not pool_file.is_file():
        return
    lock_file = target_dir / f".{SESSION_API_KEYS_FILENAME}.lock"
    pi_provider = _infer_pi_provider(default_model, owning) if normalized == "pi" else ""
    with exclusive_file_lock(lock_file):
        raw = read_json_object(pool_file)
        if not isinstance(raw, dict):
            return
        if str(raw.get("mode") or "").strip().lower() in ("oauth", "profile"):
            return
        raw_keys = raw.get("keys")
        entries = (
            _parse_key_list(normalized, raw_keys, pi_provider=pi_provider)
            if isinstance(raw_keys, list)
            else ()
        )
        assignments = _normalize_assignments(raw.get("assignments"))
        valid_fps = {entry.fingerprint for entry in entries}
        for target_val in assignments.values():
            if isinstance(target_val, str) and not target_val.isdigit():
                parsed_target = _parse_key_token(
                    normalized, target_val, pi_provider=pi_provider, strict=False
                )
                if parsed_target is not None:
                    valid_fps.add(parsed_target.fingerprint)
        serialized = _serialize_disabled_keys(disabled_keys, valid_fps=valid_fps)
        updated = dict(raw)
        if serialized:
            updated["disabled_keys"] = serialized
        else:
            updated.pop("disabled_keys", None)
        write_private_text(pool_file, json.dumps(updated, ensure_ascii=False, indent=2) + "\n")
        invalidate_stat_cached_json(pool_file)


def configure_session_api_keys(
    harness_key: str,
    session_directory: Path,
    keys: Sequence[str | SessionApiKeyEntry],
    *,
    disabled_keys: Mapping[str, _DisabledKeyRecord] | None = None,
    assignments: Mapping[str, int | str] | None = None,
    default_model: str | None = None,
) -> tuple[SessionApiKeyEntry, ...]:
    normalized = normalize_budget_harness_key(harness_key)
    owning = _resolve_owning_pool_session_dir(
        normalized, session_directory, prefer_enclosing_root=True
    )
    raw = " ".join(
        item.raw_token if isinstance(item, SessionApiKeyEntry) else str(item).strip()
        for item in keys
    )
    parsed = _parse_api_keys_input(
        normalized, raw, default_model=default_model, session_directory=owning
    )
    target_dir = _session_harness_dir(normalized, owning)
    target_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    pool_file = target_dir / SESSION_API_KEYS_FILENAME
    lock_file = target_dir / f".{SESSION_API_KEYS_FILENAME}.lock"
    with exclusive_file_lock(lock_file):
        existing = read_json_object(pool_file)
        kept_assignments = (
            dict(assignments)
            if assignments is not None
            else (
                _normalize_assignments(existing.get("assignments"))
                if isinstance(existing, dict)
                else {}
            )
        )
        payload: dict[str, object] = {
            "mode": "api_key",
            "keys": [entry.raw_token for entry in parsed],
        }
        if kept_assignments:
            payload["assignments"] = kept_assignments
        if disabled_keys:
            serialized = _serialize_disabled_keys(
                disabled_keys, valid_fps={entry.fingerprint for entry in parsed}
            )
            if serialized:
                payload["disabled_keys"] = serialized
        write_private_text(pool_file, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
        invalidate_stat_cached_json(pool_file)
        (target_dir / SESSION_SINGLE_API_KEY_FILENAME).unlink(missing_ok=True)
        env_disabled = target_dir / _ENV_DISABLED_KEYS_FILENAME
        env_disabled.unlink(missing_ok=True)
        invalidate_stat_cached_json(env_disabled)
    return parsed


def describe_session_auth(
    harness_key: str,
    session_directory: Path | None = None,
    *,
    default_model: str | None = None,
) -> _SessionAuthSnapshot:
    normalized = normalize_budget_harness_key(harness_key)
    if normalized == "antigravity" and os.environ.get("AGY_ADC_AUTH", "").strip().lower() == "true":
        return _SessionAuthSnapshot(normalized, "default", (), (), {}, {}, "none")
    pi_provider = _infer_pi_provider(default_model, session_directory) if normalized == "pi" else ""

    candidates = _candidate_session_harness_dirs(normalized, session_directory)
    for harness_dir in candidates:
        pool_file = harness_dir / SESSION_API_KEYS_FILENAME
        if pool_file.is_file():
            _chmod_private(pool_file)
            raw = read_stat_cached_json(pool_file)
            if isinstance(raw, list):
                if entries := _parse_key_list(normalized, raw, pi_provider=pi_provider):
                    return _SessionAuthSnapshot(
                        normalized, "api_key", entries, entries, {}, {}, "file"
                    )
            elif isinstance(raw, dict):
                if str(raw.get("mode") or "").strip().lower() in ("oauth", "profile"):
                    return _SessionAuthSnapshot(normalized, "oauth", (), (), {}, {}, "file")
                raw_keys = raw.get("keys")
                entries = (
                    _parse_key_list(normalized, raw_keys, pi_provider=pi_provider)
                    if isinstance(raw_keys, list)
                    else ()
                )
                assignments = _normalize_assignments(raw.get("assignments"))
                known = {entry.fingerprint for entry in entries}
                extra: list[SessionApiKeyEntry] = []
                for target in assignments.values():
                    if isinstance(target, str) and not target.isdigit():
                        parsed_target = _parse_key_token(
                            normalized, target, pi_provider=pi_provider, strict=False
                        )
                        if parsed_target is not None and parsed_target.fingerprint not in known:
                            known.add(parsed_target.fingerprint)
                            extra.append(parsed_target)
                all_entries = (*entries, *extra)
                disabled = _parse_disabled_keys(
                    raw.get("disabled_keys"), valid_fps={entry.fingerprint for entry in all_entries}
                )
                healthy = tuple(entry for entry in all_entries if entry.fingerprint not in disabled)
                if all_entries:
                    return _SessionAuthSnapshot(
                        normalized, "api_key", all_entries, healthy, disabled, assignments, "file"
                    )

        single_file = harness_dir / SESSION_SINGLE_API_KEY_FILENAME
        if single_file.is_file():
            _chmod_private(single_file)
            with suppress(OSError, UnicodeError):
                for line in single_file.read_text(encoding="utf-8").splitlines():
                    cleaned = line.strip()
                    if cleaned and not cleaned.startswith("#"):
                        entry = _parse_key_token(
                            normalized, cleaned, pi_provider=pi_provider, strict=False
                        )
                        if entry is not None:
                            return _SessionAuthSnapshot(
                                normalized, "api_key", (entry,), (entry,), {}, {}, "file"
                            )

    if any((harness_dir / SESSION_OAUTH_PROFILES_FILENAME).is_file() for harness_dir in candidates):
        return _SessionAuthSnapshot(normalized, "oauth", (), (), {}, {}, "file")

    if env_entries := _load_env_keys(normalized, pi_provider=pi_provider):
        env_disabled_file = _env_disabled_keys_path(normalized, session_directory)
        raw_env_disabled = (
            read_stat_cached_json(env_disabled_file) if env_disabled_file.is_file() else None
        )
        disabled = _parse_disabled_keys(
            raw_env_disabled.get("disabled_keys")
            if isinstance(raw_env_disabled, Mapping)
            else None,
            valid_fps={entry.fingerprint for entry in env_entries},
        )
        healthy = tuple(entry for entry in env_entries if entry.fingerprint not in disabled)
        return _SessionAuthSnapshot(
            normalized, "api_key", env_entries, healthy, disabled, {}, "env"
        )
    return _SessionAuthSnapshot(normalized, "default", (), (), {}, {}, "none")


def select_member_session_api_key(
    harness_key: str,
    workflow_directory: Path | None,
    workgroup_name: str,
    agent_name: str,
    *,
    default_model: str | None = None,
) -> SessionApiKeyEntry | None:
    snap = describe_session_auth(harness_key, workflow_directory, default_model=default_model)
    if snap.mode != "api_key" or not snap.healthy_keys:
        return None
    clean_group, clean_agent, base_agent, base_full = normalize_member_base_seat(
        workgroup_name, agent_name
    )
    target = match_seat_assignment(
        snap.assignments,
        clean_group=clean_group,
        clean_agent=clean_agent,
        base_agent=base_agent,
        base_full_seat=base_full,
    )
    if target is not None:
        chosen: SessionApiKeyEntry | None = None
        if isinstance(target, int) or target.isdigit():
            idx = int(target)
            chosen = snap.all_keys[idx] if 0 <= idx < len(snap.all_keys) else None
        else:
            chosen = next((e for e in snap.all_keys if target in (e.raw_token, e.secret)), None)
        if chosen is not None and chosen.fingerprint not in snap.disabled_keys:
            return chosen
    if len(snap.all_keys) == 1:
        return snap.healthy_keys[0]
    slot_hash = _deterministic_member_slot_index(clean_group, base_agent)
    primary = snap.all_keys[slot_hash % len(snap.all_keys)]
    if primary.fingerprint not in snap.disabled_keys:
        return primary
    return snap.healthy_keys[slot_hash % len(snap.healthy_keys)]


def select_ephemeral_session_api_key(
    harness_key: str,
    candidate_paths: Iterable[Path | None],
    *,
    shard_seed: str,
    default_model: str | None = None,
) -> tuple[SessionAuthMode, SessionApiKeyEntry | None, Path | None]:
    session_dir = infer_enclosing_session_dir(candidate_paths)
    snap = describe_session_auth(harness_key, session_dir, default_model=default_model)
    if snap.mode != "api_key" or not snap.healthy_keys:
        return snap.mode, None, session_dir
    chosen = snap.healthy_keys[zlib.crc32(shard_seed.encode()) % len(snap.healthy_keys)]
    return ("api_key", chosen, session_dir)


def session_member_credential_tag(
    harness_key: str,
    workflow_directory: Path | None,
    workgroup_name: str,
    agent_name: str,
    *,
    default_model: str | None = None,
) -> str:
    snap = describe_session_auth(harness_key, workflow_directory, default_model=default_model)
    if snap.mode != "api_key":
        return snap.mode
    selected = select_member_session_api_key(
        harness_key, workflow_directory, workgroup_name, agent_name, default_model=default_model
    )
    return f"api_key:{selected.fingerprint if selected is not None else 'exhausted'}"


def materialize_session_key_home(
    harness_key: str, session_directory: Path | None, entry: SessionApiKeyEntry
) -> Path:
    normalized = normalize_budget_harness_key(harness_key)
    if normalized not in ("codex", "pi"):
        raise ValueError(f"Harness {harness_key!r} does not use a key-slot directory.")
    base_dir = (
        _session_harness_dir(normalized, session_directory)
        if session_directory is not None
        else (state_root_for_home() / "account_profiles" / normalized / "ephemeral-key-slots")
    )
    slot_dir = (base_dir / "key-slots" / f"slot-{entry.fingerprint}").resolve()
    slot_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    default_dir = default_harness_config_dir(normalized)
    if normalized == "codex":
        _sync_isolated_profile_links("codex", slot_dir, default_dir)
        config_toml = slot_dir / "config.toml"
        if not config_toml.is_file():
            write_private_text(config_toml, 'cli_auth_credentials_store = "file"\n')
        desired = json.dumps({"OPENAI_API_KEY": entry.secret}, indent=2) + "\n"
    else:
        source_dir = resolve_profile_config_dir("pi")
        _sync_isolated_profile_links(
            "pi", slot_dir, source_dir if source_dir.is_dir() else default_dir
        )
        provider_key = "moonshotai" if entry.provider == "moonshot" else entry.provider
        if (
            provider_key == "moonshotai"
            and str(
                (read_json_object(slot_dir / "settings.json") or {}).get("defaultProvider") or ""
            ).strip()
            == "moonshotai-cn"
        ):
            provider_key = "moonshotai-cn"
        desired = (
            json.dumps({provider_key: {"type": "api_key", "key": entry.secret}}, indent=2) + "\n"
        )
    auth_file = slot_dir / "auth.json"
    if (read_text_optional(auth_file) or "") != desired:
        write_private_text(auth_file, desired)
    return slot_dir


def session_key_launch_overrides(
    harness_key: str,
    session_directory: Path | None,
    *,
    entry: SessionApiKeyEntry | None,
    auth_mode: SessionAuthMode,
) -> dict[str, str | None]:
    normalized = normalize_budget_harness_key(harness_key)
    effective_mode = "api_key" if entry is not None else auth_mode
    overrides = isolated_harness_env_unsets(
        normalized,
        mode=effective_mode,
        include_oauth_tokens=(entry is not None or auth_mode in ("oauth", "api_key")),
    )
    if entry is None:
        return overrides
    if normalized == "antigravity":
        return {**overrides, "GEMINI_API_KEY": entry.secret}
    if normalized == "claude":
        return {**overrides, "ANTHROPIC_API_KEY": entry.secret}
    if normalized == "codex":
        slot_home = materialize_session_key_home("codex", session_directory, entry)
        return {**overrides, "CODEX_HOME": str(slot_home), "OPENAI_API_KEY": entry.secret}
    slot_home = materialize_session_key_home("pi", session_directory, entry)
    return {**overrides, "PI_CODING_AGENT_DIR": str(slot_home)}


# -------------------------------------------------------------------------
# 1-token minimal real generation probes & spending-cap quarantine
# -------------------------------------------------------------------------


def is_offline_verification_sandbox() -> bool:
    return bool(os.environ.get("FORERSI_TEST_SANDBOX_ID", "").strip())


async def probe_and_configure_session_api_keys(
    harness_key: str,
    session_directory: Path,
    raw_text_or_keys: str | Sequence[str],
    *,
    default_model: str | None = None,
    is_zh: bool = False,
) -> _SessionKeyPoolProbeReport:
    normalized = normalize_budget_harness_key(harness_key)
    raw = (
        raw_text_or_keys
        if isinstance(raw_text_or_keys, str)
        else " ".join(str(x) for x in raw_text_or_keys)
    )
    entries = _parse_api_keys_input(
        normalized, raw, default_model=default_model, session_directory=session_directory
    )
    verdicts = await _probe_all_entries(
        normalized,
        entries,
        session_directory=session_directory,
        default_model=default_model,
        use_cache=False,
    )
    hard_rejected = tuple(v for v in verdicts if v.hard_invalid or v.status == "unreachable")
    healthy = tuple(v.entry for v in verdicts if v.usable)
    quarantined = tuple(v for v in verdicts if v.quota_capped)
    if hard_rejected or not healthy:
        report = _SessionKeyPoolProbeReport(
            normalized,
            verdicts,
            healthy,
            quarantined if healthy else (),
            hard_rejected or tuple(v for v in verdicts if not v.usable),
        )
        raise ApiKeyProbeError(report, is_zh=is_zh)
    disabled_map = {
        v.entry.fingerprint: _DisabledKeyRecord(
            v.entry.fingerprint, v.http_status or 429, "quota_exhausted", v.detail, time.time()
        )
        for v in quarantined
    }
    await asyncio.to_thread(
        configure_session_api_keys,
        normalized,
        session_directory,
        entries,
        disabled_keys=disabled_map,
        default_model=default_model,
    )
    return _SessionKeyPoolProbeReport(normalized, verdicts, healthy, quarantined, ())


async def probe_session_api_key_pool(
    harness_key: str,
    session_directory: Path | None,
    *,
    default_model: str | None = None,
    use_cache: bool = True,
    persist_quarantine: bool = True,
) -> _SessionKeyPoolProbeReport:
    normalized = normalize_budget_harness_key(harness_key)
    snap = describe_session_auth(normalized, session_directory, default_model=default_model)
    if snap.mode != "api_key" or not snap.all_keys:
        return _SessionKeyPoolProbeReport(normalized, (), (), (), ())
    verdicts = await _probe_all_entries(
        normalized,
        snap.all_keys,
        session_directory=session_directory,
        default_model=default_model,
        use_cache=use_cache,
    )
    healthy = [
        v.entry
        for v in verdicts
        if v.usable or (v.status == "unreachable" and v.entry.fingerprint not in snap.disabled_keys)
    ]
    quarantined = [v for v in verdicts if v.quota_capped]
    rejected = [v for v in verdicts if v.entry not in healthy and not v.quota_capped]
    if persist_quarantine and snap.source in ("file", "env"):
        new_disabled: dict[str, _DisabledKeyRecord] = {}
        for verdict in (*quarantined, *rejected):
            kind: Literal["quota_exhausted", "unauthorized", "forbidden"] = (
                "forbidden"
                if verdict.status == "forbidden"
                else ("unauthorized" if verdict.status == "unauthorized" else "quota_exhausted")
            )
            new_disabled[verdict.entry.fingerprint] = _DisabledKeyRecord(
                verdict.entry.fingerprint,
                verdict.http_status or (429 if kind == "quota_exhausted" else 401),
                kind,
                verdict.detail,
                time.time(),
            )
        if set(new_disabled) != set(snap.disabled_keys):
            if snap.source == "file" and session_directory is not None:
                await asyncio.to_thread(
                    _update_file_disabled_keys,
                    normalized,
                    session_directory,
                    new_disabled,
                    default_model=default_model,
                )
            elif snap.source == "env":
                await asyncio.to_thread(
                    _persist_env_disabled_keys,
                    normalized,
                    session_directory,
                    new_disabled,
                    valid_fps={entry.fingerprint for entry in snap.all_keys},
                )
    healthy_tuple = tuple(healthy)
    return _SessionKeyPoolProbeReport(
        normalized,
        verdicts,
        healthy_tuple,
        tuple(quarantined) if healthy_tuple else (),
        tuple(rejected)
        if healthy_tuple
        else tuple(v for v in verdicts if v.entry not in healthy_tuple),
    )


async def _probe_all_entries(
    normalized: str,
    entries: Sequence[SessionApiKeyEntry],
    *,
    session_directory: Path | None,
    default_model: str | None,
    use_cache: bool,
) -> tuple[_ApiKeyProbeVerdict, ...]:
    if is_offline_verification_sandbox():
        return tuple(
            _ApiKeyProbeVerdict(
                idx, entry, "ok", 200, "offline verification sandbox", from_cache=True
            )
            for idx, entry in enumerate(entries, start=1)
        )
    cache = _read_probe_cache() if use_cache else {}
    now = time.time()
    proxy_url = await asyncio.to_thread(_resolve_probe_proxy, normalized)

    async def probe_one(idx: int, entry: SessionApiKeyEntry) -> _ApiKeyProbeVerdict:
        base_url, model = _resolve_probe_endpoint(
            normalized, entry.provider, default_model, session_directory
        )
        digest = _probe_cache_digest(entry.provider, base_url, model, entry.secret)
        if use_cache and isinstance(cached := cache.get(digest), dict):
            checked, status = cached.get("checked_at"), str(cached.get("status") or "")
            if (
                isinstance(checked, int | float)
                and 0.0 <= now - float(checked) <= _PROBE_CACHE_TTL_SECONDS
                and status
                in ("ok", "rate_limited_burst", "quota_exhausted", "unauthorized", "forbidden")
            ):
                raw_code = cached.get("http_status")
                return _ApiKeyProbeVerdict(
                    idx,
                    entry,
                    cast(_ProbeVerdictStatus, status),
                    int(raw_code) if isinstance(raw_code, int) else None,
                    str(cached.get("detail") or ""),
                    from_cache=True,
                )
        return await _execute_one_token_probe(idx, entry, base_url, model, proxy_url)

    verdicts = tuple(
        await asyncio.gather(*(probe_one(i, e) for i, e in enumerate(entries, start=1)))
    )
    _write_probe_cache(verdicts, normalized, session_directory, default_model)
    return verdicts


def _probe_url_and_headers(
    provider: str, secret: str, clean_base: str, suffix: str
) -> tuple[str, dict[str, str]]:
    if provider == "google":
        base = clean_base if "/v1" in clean_base else f"{clean_base}/v1beta"
        return f"{base}/{suffix}", {"Content-Type": "application/json", "x-goog-api-key": secret}
    if provider == "anthropic":
        base = clean_base if clean_base.endswith("/v1") else f"{clean_base}/v1"
        return f"{base}/{suffix}", {
            "Content-Type": "application/json",
            "x-api-key": secret,
            "anthropic-version": "2023-06-01",
        }
    base = (
        clean_base
        if (clean_base.endswith(("/v1", "/api/v1", "/openai/v1")) or provider == "deepseek")
        else f"{clean_base}/v1"
    )
    return f"{base}/{suffix}", {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {secret}",
    }


async def _execute_one_token_probe(
    index: int,
    entry: SessionApiKeyEntry,
    base_url: str,
    model: str,
    proxy_url: str | None,
    *,
    allow_discovery: bool = True,
) -> _ApiKeyProbeVerdict:
    clean_base = base_url.rstrip("/")
    if entry.provider == "google":
        url, headers = _probe_url_and_headers(
            "google", entry.secret, clean_base, f"models/{model}:generateContent"
        )
        payload: dict[str, object] = {
            "contents": [{"parts": [{"text": "1"}]}],
            "generationConfig": {"maxOutputTokens": 1},
        }
    elif entry.provider == "anthropic":
        url, headers = _probe_url_and_headers("anthropic", entry.secret, clean_base, "messages")
        payload = {"model": model, "max_tokens": 1, "messages": [{"role": "user", "content": "1"}]}
    else:
        url, headers = _probe_url_and_headers(
            entry.provider, entry.secret, clean_base, "chat/completions"
        )
        cap_key = (
            "max_completion_tokens"
            if model.startswith(("gpt-5", "o1", "o3", "o4"))
            else "max_tokens"
        )
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": "1"}],
            cap_key: 16 if cap_key == "max_completion_tokens" else 1,
        }

    try:
        async with httpx2.AsyncClient(
            proxy=proxy_url, trust_env=True, follow_redirects=False, timeout=_PROBE_TIMEOUT_SECONDS
        ) as client:
            resp = await client.post(url, headers=headers, json=payload)
            code, body = resp.status_code, resp.text[:1200]
    except (httpx2.HTTPError, OSError, TimeoutError) as exc:
        return _ApiKeyProbeVerdict(
            index, entry, "unreachable", None, f"network unreachable ({type(exc).__name__})"
        )

    if 200 <= code < 300:
        return _ApiKeyProbeVerdict(index, entry, "ok", code, "ok")
    message = _extract_error_message(body)
    if code == 401 or (code == 400 and INVALID_API_KEY_RE.search(body)):
        return _ApiKeyProbeVerdict(index, entry, "unauthorized", code, message or "invalid API key")
    if code == 403:
        return _ApiKeyProbeVerdict(
            index, entry, "forbidden", 403, message or "permission denied (403)"
        )
    if code == 402:
        return _ApiKeyProbeVerdict(
            index, entry, "quota_exhausted", 402, message or "payment required (402)"
        )
    if code == 429:
        detail_429 = f"HTTP 429: {message or body}"
        is_quota_429, is_auth_429 = classify_profile_quota_or_auth_fault(detail_429)
        if is_auth_429:
            return _ApiKeyProbeVerdict(
                index, entry, "unauthorized", 429, message or "auth error (429)"
            )
        if not is_burst_rate_limit_fault(detail_429) and (
            is_quota_429 or bool(_HARD_QUOTA_429_RE.search(detail_429))
        ):
            return _ApiKeyProbeVerdict(
                index, entry, "quota_exhausted", 429, message or "quota exhausted (429)"
            )
        return _ApiKeyProbeVerdict(
            index, entry, "rate_limited_burst", 429, message or "rate limited (429)"
        )
    is_quota, is_auth = classify_profile_quota_or_auth_fault(f"HTTP {code}: {body}")
    if is_auth:
        return _ApiKeyProbeVerdict(index, entry, "unauthorized", code, message or f"auth ({code})")
    if is_quota:
        return _ApiKeyProbeVerdict(
            index, entry, "quota_exhausted", code, message or f"quota ({code})"
        )
    if (
        allow_discovery
        and code == 404
        and "model" in (message or body).lower()
        and (discovered := await _discover_gateway_model(entry, clean_base, proxy_url))
        and discovered != model
    ):
        return await _execute_one_token_probe(
            index, entry, base_url, discovered, proxy_url, allow_discovery=False
        )
    return _ApiKeyProbeVerdict(index, entry, "unreachable", code, message or f"HTTP {code}")


async def _discover_gateway_model(
    entry: SessionApiKeyEntry, clean_base: str, proxy_url: str | None
) -> str | None:
    url, headers = _probe_url_and_headers(entry.provider, entry.secret, clean_base, "models")
    with suppress(httpx2.HTTPError, OSError, TimeoutError, json.JSONDecodeError):
        async with httpx2.AsyncClient(
            proxy=proxy_url, trust_env=True, follow_redirects=False, timeout=_PROBE_TIMEOUT_SECONDS
        ) as client:
            resp = await client.get(url, headers=headers)
            if resp.status_code != 200 or not isinstance(body := resp.json(), Mapping):
                return None
            if entry.provider == "google" and isinstance(models := body.get("models"), list):
                for item in models:
                    if isinstance(item, Mapping) and "generateContent" in (
                        item.get("supportedGenerationMethods") or ()
                    ):
                        name = str(item.get("name") or "").removeprefix("models/").strip()
                        if name and not any(
                            t in name for t in ("tts", "image", "embedding", "veo")
                        ):
                            return name
            elif isinstance(data := body.get("data"), list):
                for item in data:
                    if (
                        isinstance(item, Mapping)
                        and (model_id := str(item.get("id") or "").strip())
                        and not any(
                            t in model_id.lower()
                            for t in ("embed", "tts", "whisper", "dall-e", "moderation")
                        )
                    ):
                        return model_id
    return None


def _resolve_probe_endpoint(
    normalized: str, provider: str, default_model: str | None, session_dir: Path | None
) -> tuple[str, str]:
    if provider == "google":
        _, base, _ = resolve_runtime_endpoint_hints(
            "antigravity", default_model, session_directory=session_dir
        )
        return (base or "https://generativelanguage.googleapis.com"), "gemini-flash-lite-latest"
    if provider == "anthropic":
        _, claude_base, _ = resolve_runtime_endpoint_hints(
            "claude", default_model, session_directory=session_dir
        )
        base = claude_base or "https://api.anthropic.com"
        if normalized != "claude":
            dm = (
                f"anthropic/{default_model}"
                if default_model and "/" not in default_model
                else default_model
            )
            _, pi_base, _ = resolve_runtime_endpoint_hints("pi", dm, session_directory=session_dir)
            base = pi_base or base
        cfg = (default_model or "").strip().removesuffix("[1m]").strip()
        model = (
            cfg
            if ("api.anthropic.com" not in base.lower() and cfg.startswith("claude-"))
            else "claude-haiku-4-5"
        )
        return base, model
    if provider == "openai" and normalized == "codex":
        _, base, _ = resolve_runtime_endpoint_hints(
            "codex", default_model, session_directory=session_dir
        )
        effective_base = base or "https://api.openai.com/v1"
        clean_model = (default_model or "").strip()
        return effective_base, (
            clean_model
            if ("api.openai.com" not in effective_base.lower() and clean_model)
            else "gpt-4o-mini"
        )
    dm = (
        f"{provider}/{default_model}"
        if (default_model and "/" not in default_model)
        else (default_model or f"{provider}/")
    )
    prov_hint, custom_base, _ = resolve_runtime_endpoint_hints(
        "pi", dm, session_directory=session_dir
    )
    fb_base, fb_model = _PROVIDER_DEFAULTS.get(
        prov_hint or ("moonshotai" if provider == "moonshot" else provider),
        _PROVIDER_DEFAULTS["openai"],
    )
    chosen_base = (
        os.environ.get(f"{provider.upper()}_BASE_URL", "").strip() or custom_base or fb_base
    )
    slug = (default_model or "").strip()
    if "/" in slug and provider != "openrouter":
        slug = slug.split("/", 1)[1].strip()
    slug = slug.rsplit(":", 1)[0].strip() if ":" in slug else slug
    return chosen_base, (slug if (custom_base and slug) else fb_model)


def _resolve_probe_proxy(normalized: str) -> str | None:
    if any(
        os.environ.get(k, "").strip()
        for k in (
            "HTTPS_PROXY",
            "https_proxy",
            "ALL_PROXY",
            "all_proxy",
            "HTTP_PROXY",
            "http_proxy",
        )
    ):
        return None
    if normalized == "antigravity":
        launcher = find_installed_cli("agy", default_agy_installed_path())
    elif normalized == "claude":
        launcher = find_claude_cli()
    elif normalized == "pi":
        launcher = find_pi_cli()
    else:
        exe_name = "codex.exe" if os.name == "nt" else "codex"
        launcher = find_installed_cli("codex", Path.home() / ".local/bin" / exe_name)
    if launcher is None or not launcher.is_file():
        return None
    with suppress(OSError):
        if launcher.stat().st_size <= 16384 and (head := launcher.read_bytes()[:8192]).startswith(
            b"#!"
        ):
            for match in _PROXY_LINE_RE.finditer(head.decode("utf-8", errors="ignore")):
                if url_match := _URL_TOKEN_RE.search(match.group(1)):
                    candidate = url_match.group(0).rstrip(")")
                    parsed = urlsplit(candidate)
                    host, port = (parsed.hostname or "").lower(), parsed.port
                    if not host or port is None:
                        continue
                    if host not in ("127.0.0.1", "localhost", "::1"):
                        return candidate
                    with suppress(OSError), socket.create_connection((host, port), timeout=0.05):
                        return candidate
    return None


def _extract_error_message(raw_body: str) -> str:
    stripped = raw_body.strip()
    if stripped.startswith("{"):
        with suppress(json.JSONDecodeError):
            if isinstance(parsed := json.loads(stripped), Mapping):
                err = parsed.get("error")
                if isinstance(err, Mapping) and (msg := str(err.get("message") or "").strip()):
                    return msg[:220]
                if isinstance(err, str) and err.strip():
                    return err.strip()[:220]
                if isinstance(msg := parsed.get("message"), str) and msg.strip():
                    return msg.strip()[:220]
    return " ".join(stripped.split())[:220]


def _format_verdict(verdict: _ApiKeyProbeVerdict, *, is_zh: bool) -> str:
    code_prefix = f"{verdict.http_status} " if verdict.http_status else ""
    if verdict.status == "quota_exhausted":
        short = (
            ("月度消费上限已触顶" if is_zh else "monthly spending cap reached")
            if "spend" in verdict.detail.lower()
            else ("配额或余额耗尽" if is_zh else "quota or credit limit reached")
        )
    elif verdict.status == "unauthorized":
        short = "密钥无效" if is_zh else "invalid API key"
    elif verdict.status == "forbidden":
        short = "无权限或未开启计费" if is_zh else "permission or billing denied"
    else:
        short = verdict.detail or ("网络不可达" if is_zh else "endpoint unreachable")
    return f"Key #{verdict.index} ({verdict.entry.masked_tail}): {code_prefix}{short}".strip()


def _probe_cache_digest(provider: str, base_url: str, model: str, secret: str) -> str:
    return sha256(f"{provider}:{base_url}:{model}:{secret}".encode()).hexdigest()


def _probe_cache_path() -> Path:
    return state_root_for_home() / "account_profiles" / _API_KEY_PROBE_CACHE_FILENAME


def _read_probe_cache() -> dict[str, object]:
    now = time.time()
    return {
        key: val
        for key, val in (read_json_object(_probe_cache_path()) or {}).items()
        if isinstance(val, Mapping)
        and isinstance(checked := val.get("checked_at"), int | float)
        and now - float(checked) < 86400.0
    }


def _write_probe_cache(
    verdicts: Sequence[_ApiKeyProbeVerdict],
    normalized: str,
    session_dir: Path | None,
    default_model: str | None,
) -> None:
    fresh = [v for v in verdicts if not v.from_cache and v.status != "unreachable"]
    if not fresh:
        return
    cache_path = _probe_cache_path()
    lock_file = cache_path.parent / f".{cache_path.name}.lock"
    with suppress(OSError, TimeoutError), exclusive_file_lock(lock_file):
        cache = _read_probe_cache()
        now = time.time()
        for verdict in fresh:
            base_url, model = _resolve_probe_endpoint(
                normalized, verdict.entry.provider, default_model, session_dir
            )
            digest = _probe_cache_digest(
                verdict.entry.provider, base_url, model, verdict.entry.secret
            )
            cache[digest] = {
                "status": verdict.status,
                "http_status": verdict.http_status,
                "detail": verdict.detail[:220],
                "checked_at": now,
            }
        write_private_text(cache_path, json.dumps(cache, separators=(",", ":")) + "\n")


# -------------------------------------------------------------------------
# Internal key parsing helpers
# -------------------------------------------------------------------------


def _load_env_keys(normalized: str, *, pi_provider: str) -> tuple[SessionApiKeyEntry, ...]:
    blob = {
        "antigravity": os.environ.get("GEMINI_API_KEYS", "").strip()
        or os.environ.get("GEMINI_API_KEY", "").strip(),
        "codex": os.environ.get("OPENAI_API_KEYS", "").strip(),
        "claude": os.environ.get("ANTHROPIC_API_KEYS", "").strip(),
        "pi": os.environ.get("PI_API_KEYS", "").strip(),
    }.get(normalized, "")
    return (
        _parse_key_list(normalized, re.split(r"[\s,;]+", blob), pi_provider=pi_provider)
        if blob
        else ()
    )


def _parse_key_list(
    normalized: str, raw_items: Sequence[object], *, pi_provider: str
) -> tuple[SessionApiKeyEntry, ...]:
    entries: list[SessionApiKeyEntry] = []
    seen: set[str] = set()
    for item in raw_items:
        if isinstance(item, str) and item.strip():
            entry = _parse_key_token(
                normalized, item.strip(), pi_provider=pi_provider, strict=False
            )
            if entry is not None and entry.fingerprint not in seen:
                seen.add(entry.fingerprint)
                entries.append(entry)
    return tuple(entries)


def _parse_key_token(
    normalized: str, raw_token: str, *, pi_provider: str, strict: bool
) -> SessionApiKeyEntry | None:
    cleaned = raw_token.strip()
    if any(ch.isspace() or ord(ch) < 33 or ch in {'"', "'"} for ch in cleaned):
        if strict:
            raise ValueError(f"Invalid API key token: {cleaned[:12]!r}")
        return None
    explicit_prov, secret = "", cleaned
    if ":" in cleaned:
        prefix, remainder = cleaned.split(":", 1)
        canon_prov = _PI_ALIASES.get(prefix.strip().lower(), prefix.strip().lower())
        if canon_prov in _PI_PROVIDERS and remainder.strip():
            explicit_prov = "moonshot" if canon_prov.startswith("moonshot") else canon_prov
            secret = remainder.strip()
    if len(secret) < 12:
        if strict:
            raise ValueError(f"API key is too short: {cleaned[:12]!r}")
        return None
    if (fixed := _FIXED_PROVIDER.get(normalized)) is not None:
        if explicit_prov and explicit_prov != fixed:
            if strict:
                raise ValueError(
                    f"Harness {normalized!r} expects {fixed} API keys, got {explicit_prov!r}."
                )
            return None
        provider, canonical = fixed, secret
    else:
        inferred = next(
            (
                prov
                for pref, prov in (
                    ("AIza", "google"),
                    ("sk-ant-", "anthropic"),
                    ("sk-or-", "openrouter"),
                    ("xai-", "xai"),
                    ("gsk_", "groq"),
                )
                if secret.startswith(pref)
            ),
            "",
        )
        provider = explicit_prov or inferred or pi_provider
        if not provider:
            if strict:
                raise ValueError(
                    "Prefix ambiguous Pi API keys with provider name (e.g. openai:sk-...)."
                )
            provider = "openai"
        canonical = f"{provider}:{secret}" if (explicit_prov or not inferred) else secret
    fingerprint = sha256(f"{provider}:{secret}".encode()).hexdigest()[:16]
    tail = f"...{secret[-4:]}"
    return SessionApiKeyEntry(
        raw_token=canonical,
        provider=provider,
        secret=secret,
        fingerprint=fingerprint,
        masked_tail=f"{provider}:{tail}" if normalized == "pi" else tail,
    )


def _infer_pi_provider(default_model: str | None, session_dir: Path | None) -> str:
    candidates = [default_model.strip()] if (default_model and default_model.strip()) else []
    if session_dir is not None:
        workflow_rec = (
            read_json_object(
                session_dir / WorkflowConfig.RUNTIME_DIR_NAME / WorkflowConfig.SESSION_RECORD_NAME
            )
            or {}
        )
        if entry_model := str(
            workflow_rec.get("entry_model") or workflow_rec.get("model") or ""
        ).strip():
            candidates.append(entry_model)
    for model_str in candidates:
        low = model_str.lower()
        if "/" in low:
            prov_key = _PI_ALIASES.get(low.split("/", 1)[0].strip(), low.split("/", 1)[0].strip())
            if prov_key in _PI_PROVIDERS:
                return "moonshot" if prov_key.startswith("moonshot") else prov_key
        for prefixes, prov in (
            (("gemini", "gemma"), "google"),
            (("claude-",), "anthropic"),
            (("deepseek",), "deepseek"),
            (("kimi", "moonshot"), "moonshot"),
            (("grok",), "xai"),
            (("gpt-", "o3", "o4", "codex"), "openai"),
        ):
            if low.startswith(prefixes):
                return prov
    raw_settings = read_stat_cached_json(resolve_profile_config_dir("pi") / "settings.json")
    raw_def = (
        str(raw_settings.get("defaultProvider") or "").strip().lower()
        if isinstance(raw_settings, Mapping)
        else ""
    )
    mapped = _PI_ALIASES.get(raw_def, raw_def)
    return (
        ("moonshot" if mapped.startswith("moonshot") else mapped) if mapped in _PI_PROVIDERS else ""
    )


def _normalize_assignments(raw: object) -> dict[str, int | str]:
    result: dict[str, int | str] = {}
    if isinstance(raw, Mapping):
        for raw_key, raw_val in raw.items():
            if isinstance(raw_key, str) and (clean_key := raw_key.strip().lower()):
                if isinstance(raw_val, int) and not isinstance(raw_val, bool):
                    result[clean_key] = raw_val
                elif isinstance(raw_val, str) and raw_val.strip():
                    result[clean_key] = raw_val.strip()
    return result


def _parse_disabled_keys(
    raw: object, *, valid_fps: set[str], now: float | None = None
) -> dict[str, _DisabledKeyRecord]:
    result: dict[str, _DisabledKeyRecord] = {}
    if not isinstance(raw, Mapping):
        return result
    base_now = time.time() if now is None else now
    for fp, rec in raw.items():
        if isinstance(fp, str) and fp in valid_fps and isinstance(rec, Mapping):
            raw_status = rec.get("http_status")
            raw_kind = str(rec.get("kind") or "quota_exhausted").strip()
            raw_ts = rec.get("disabled_at")
            kind: Literal["quota_exhausted", "unauthorized", "forbidden"] = (
                raw_kind
                if raw_kind in ("quota_exhausted", "unauthorized", "forbidden")
                else "quota_exhausted"
            )
            disabled_at = (
                float(raw_ts)
                if isinstance(raw_ts, int | float) and not isinstance(raw_ts, bool)
                else 0.0
            )
            ttl = (
                _QUOTA_DISABLED_KEY_TTL_SECONDS
                if kind == "quota_exhausted"
                else _AUTH_DISABLED_KEY_TTL_SECONDS
            )
            if disabled_at <= 0.0 or (base_now - disabled_at) >= ttl:
                continue
            result[fp] = _DisabledKeyRecord(
                fingerprint=fp,
                http_status=int(raw_status)
                if isinstance(raw_status, int) and not isinstance(raw_status, bool)
                else 429,
                kind=kind,
                reason=str(rec.get("reason") or ""),
                disabled_at=disabled_at,
            )
    return result


def _chmod_private(path: Path) -> None:
    if os.name != "nt":
        with suppress(OSError):
            if (path.stat().st_mode & 0o777) != 0o600:
                os.chmod(path, 0o600)
