# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Minimal-cost 1-token real generation liveness probing and `429` spending-cap quarantine.

Replaces quota-exempt `/models` list checks with concurrent 1-token HTTP generation calls
(`maxOutputTokens=1` / `max_tokens=1`, zero system prompt) so keys hitting a project monthly
spending cap (`429`) or invalid/disabled billing (`401`/`403`) are caught and quarantined before
any member slot starts a turn. Skips external network calls inside offline CI/test sandboxes.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import socket
import threading
import time
import tomllib
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

import httpx2

from forersi.agent_runtimes.installation import find_installed_cli
from forersi.utils.paths import read_json_object, safe_expanduser, write_private_text
from forersi.workflow_runtimes.exploration_pool.task_state import normalize_budget_harness_key

from .inspection import (
    default_harness_config_dir,
    find_claude_cli,
    find_pi_cli,
    state_root_for_home,
)
from .provisioning import resolve_profile_config_dir
from .quota_state import (
    INVALID_API_KEY_RE,
    classify_profile_quota_or_auth_fault,
    is_burst_rate_limit_fault,
)
from .session_keys import (
    API_KEY_PROBE_CACHE_FILENAME,
    DisabledKeyRecord,
    SessionApiKeyEntry,
    configure_session_api_keys,
    describe_session_auth,
    parse_session_api_keys_input,
    resolve_owning_pool_session_dir,
)

__all__ = [
    "ApiKeyProbeError",
    "ApiKeyProbeVerdict",
    "ProbeVerdictStatus",
    "SessionKeyPoolProbeReport",
    "is_offline_verification_sandbox",
    "probe_and_configure_session_api_keys",
    "probe_session_api_key_pool",
    "resolve_runtime_endpoint_hints",
]

type ProbeVerdictStatus = Literal[
    "ok",
    "rate_limited_burst",
    "quota_exhausted",
    "unauthorized",
    "forbidden",
    "unreachable",
]

API_KEY_PROBE_CACHE_TTL_SECONDS = 600.0
API_KEY_PROBE_TIMEOUT_SECONDS = 10.0

_WRAPPER_PROXY_LINE_RE = re.compile(
    r"(?im)^\s*(?:export\s+)?(?:https_proxy|HTTPS_PROXY|http_proxy|HTTP_PROXY)\s*=\s*(.+)$"
)
_HTTP_URL_TOKEN_RE = re.compile(r"https?://[^\s\"'}$]+")


@dataclass(frozen=True, slots=True)
class ApiKeyProbeVerdict:
    """Outcome of a 1-token minimal generation liveness check against one API key."""

    index: int
    entry: SessionApiKeyEntry
    status: ProbeVerdictStatus
    http_status: int | None
    detail: str
    from_cache: bool = False

    @property
    def usable(self) -> bool:
        """Return whether this key passed 1-token generation (or hit only a momentary RPM burst)."""
        return self.status in ("ok", "rate_limited_burst")

    @property
    def hard_invalid(self) -> bool:
        """Return whether this key was rejected with `401` invalid key or `403` permission denied."""
        return self.status in ("unauthorized", "forbidden")

    @property
    def quota_capped(self) -> bool:
        """Return whether this key hit a `429`/`402` monthly spending cap or exhausted credit limit."""
        return self.status == "quota_exhausted"


@dataclass(frozen=True, slots=True)
class SessionKeyPoolProbeReport:
    """Aggregated 1-token probe report across all keys in a session's explicit key pool."""

    harness: str
    verdicts: tuple[ApiKeyProbeVerdict, ...]
    healthy_entries: tuple[SessionApiKeyEntry, ...]
    quarantined_verdicts: tuple[ApiKeyProbeVerdict, ...]
    rejected_verdicts: tuple[ApiKeyProbeVerdict, ...]

    @property
    def all_usable(self) -> bool:
        """Return `True` when every supplied key is healthy with zero invalid or capped keys."""
        return (
            bool(self.healthy_entries)
            and not self.quarantined_verdicts
            and not self.rejected_verdicts
        )

    def format_failure_summary(self, *, is_zh: bool) -> str:
        """Format per-key HTTP status and masked tail reasons when key validation blocks apply/start."""
        targets = self.rejected_verdicts or self.quarantined_verdicts or self.verdicts
        parts = [
            _format_single_verdict_reason(verdict, is_zh=is_zh)
            for verdict in targets
            if not verdict.usable
        ]
        joined = "；".join(parts) if is_zh else "; ".join(parts)
        if is_zh:
            return f"API Key 1-Token 生成验活未通过：{joined}"
        return f"API key 1-token generation check failed: {joined}"

    def format_quarantine_notice(self, *, is_zh: bool) -> str:
        """Format a clear warning naming any `429` spending-capped keys skipped from slot sharding."""
        if not self.quarantined_verdicts:
            return ""
        skipped = (
            "、".join(
                _format_single_verdict_reason(v, is_zh=True) for v in self.quarantined_verdicts
            )
            if is_zh
            else ", ".join(
                _format_single_verdict_reason(v, is_zh=False) for v in self.quarantined_verdicts
            )
        )
        kept = len(self.healthy_entries)
        total = len(self.verdicts)
        if is_zh:
            return f"已启用 {kept}/{total} 把可用 Key 按槽位分流（已自动隔离：{skipped}）"
        return f"Applied {kept}/{total} healthy slot-pinned keys (quarantined: {skipped})"


class ApiKeyProbeError(ValueError):
    """Raised when 1-token generation verification rejects a supplied key pool."""

    def __init__(self, report: SessionKeyPoolProbeReport, *, is_zh: bool = False) -> None:
        super().__init__(report.format_failure_summary(is_zh=is_zh))
        self.report = report


def is_offline_verification_sandbox() -> bool:
    """Return `True` inside `verify_local.py` or `pytest` sandboxes where paid external calls are off."""
    return os.environ.get("FORERSI_VERIFY_LOCAL_ONLY", "").strip() == "1" or bool(
        os.environ.get("FORERSI_TEST_SANDBOX_ID", "").strip()
    )


async def probe_and_configure_session_api_keys(
    harness_key: str,
    session_directory: Path,
    raw_text_or_keys: str | Sequence[str],
    *,
    default_model: str | None = None,
    is_zh: bool = False,
) -> SessionKeyPoolProbeReport:
    """Parse, run live 1-token generation checks on every key, quarantine partial `429` keys, and save.

    Rejects without writing when any key fails with `401` (invalid key) or `403` (permission/billing
    disabled), when network reachability fails, or when every key in the pool is `429` capped.
    When a multi-key pool contains both healthy keys and `429` spending-capped keys, persists the
    pool with the capped keys isolated in `disabled_keys` so zero slots receive a dead key.
    """
    normalized = normalize_budget_harness_key(harness_key)
    raw_input = (
        raw_text_or_keys
        if isinstance(raw_text_or_keys, str)
        else " ".join(str(item) for item in raw_text_or_keys)
    )
    entries = parse_session_api_keys_input(
        normalized,
        raw_input,
        default_model=default_model,
        session_directory=session_directory,
    )
    verdicts = await _probe_entries_concurrently(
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
        rejected = hard_rejected if hard_rejected else tuple(v for v in verdicts if not v.usable)
        report = SessionKeyPoolProbeReport(
            harness=normalized,
            verdicts=verdicts,
            healthy_entries=healthy,
            quarantined_verdicts=quarantined if healthy else (),
            rejected_verdicts=rejected,
        )
        raise ApiKeyProbeError(report, is_zh=is_zh)

    disabled_map = {
        v.entry.fingerprint: DisabledKeyRecord(
            fingerprint=v.entry.fingerprint,
            http_status=v.http_status or 429,
            kind="quota_exhausted",
            reason=v.detail,
            disabled_at=time.time(),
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
    return SessionKeyPoolProbeReport(
        harness=normalized,
        verdicts=verdicts,
        healthy_entries=healthy,
        quarantined_verdicts=quarantined,
        rejected_verdicts=(),
    )


async def probe_session_api_key_pool(
    harness_key: str,
    session_directory: Path | None,
    *,
    default_model: str | None = None,
    use_cache: bool = True,
    persist_quarantine: bool = True,
) -> SessionKeyPoolProbeReport:
    """Verify configured session API keys with 1-token minimal generation probes (`10 min` digest cache).

    Used by `can_open_standby`, `ensure_authenticated`, `BudgetHarnessModal` refresh, and mid-turn
    spending-cap quarantine. Automatically updates `disabled_keys` on disk when `persist_quarantine`
    is `True` and a file-backed pool has newly capped or newly recovered keys.
    """
    normalized = normalize_budget_harness_key(harness_key)
    snapshot = describe_session_auth(
        normalized,
        session_directory,
        default_model=default_model,
    )
    if snapshot.mode != "api_key" or not snapshot.all_keys:
        return SessionKeyPoolProbeReport(normalized, (), (), (), ())

    verdicts = await _probe_entries_concurrently(
        normalized,
        snapshot.all_keys,
        session_directory=session_directory,
        default_model=default_model,
        use_cache=use_cache,
    )
    # Stage: If an already-configured session loses internet transiently (`unreachable`), keep
    # previously healthy keys eligible rather than poisoning `disabled_keys`.
    healthy: list[SessionApiKeyEntry] = []
    quarantined: list[ApiKeyProbeVerdict] = []
    rejected: list[ApiKeyProbeVerdict] = []
    for verdict in verdicts:
        if verdict.usable or (
            verdict.status == "unreachable"
            and verdict.entry.fingerprint not in snapshot.disabled_keys
        ):
            healthy.append(verdict.entry)
        elif verdict.quota_capped:
            quarantined.append(verdict)
        else:
            rejected.append(verdict)

    if persist_quarantine and session_directory is not None and snapshot.source == "file":
        new_disabled: dict[str, DisabledKeyRecord] = {}
        for verdict in (*quarantined, *rejected):
            kind: Literal["quota_exhausted", "unauthorized", "forbidden"] = (
                "forbidden"
                if verdict.status == "forbidden"
                else ("unauthorized" if verdict.status == "unauthorized" else "quota_exhausted")
            )
            new_disabled[verdict.entry.fingerprint] = DisabledKeyRecord(
                fingerprint=verdict.entry.fingerprint,
                http_status=verdict.http_status or (429 if kind == "quota_exhausted" else 401),
                kind=kind,
                reason=verdict.detail,
                disabled_at=time.time(),
            )
        if set(new_disabled) != set(snapshot.disabled_keys):
            owning_session = resolve_owning_pool_session_dir(normalized, session_directory)
            await asyncio.to_thread(
                configure_session_api_keys,
                normalized,
                owning_session,
                snapshot.all_keys,
                disabled_keys=new_disabled,
                assignments=snapshot.assignments,
                default_model=default_model,
            )

    healthy_tuple = tuple(healthy)
    effective_rejected = (
        tuple(rejected)
        if healthy_tuple
        else tuple(v for v in verdicts if v.entry not in healthy_tuple)
    )
    return SessionKeyPoolProbeReport(
        harness=normalized,
        verdicts=verdicts,
        healthy_entries=healthy_tuple,
        quarantined_verdicts=tuple(quarantined) if healthy_tuple else (),
        rejected_verdicts=effective_rejected,
    )


# -------------------------------------------------------------------------
# Internal 1-token HTTP requests, gateway model discovery, and digest cache
# -------------------------------------------------------------------------


async def _probe_entries_concurrently(
    normalized_harness: str,
    entries: Sequence[SessionApiKeyEntry],
    *,
    session_directory: Path | None,
    default_model: str | None,
    use_cache: bool,
) -> tuple[ApiKeyProbeVerdict, ...]:
    """Run 1-token generation checks across `entries` concurrently (`0` paid calls in CI sandboxes)."""
    if is_offline_verification_sandbox():
        return tuple(
            ApiKeyProbeVerdict(
                index=idx,
                entry=entry,
                status="ok",
                http_status=200,
                detail="offline verification sandbox",
                from_cache=True,
            )
            for idx, entry in enumerate(entries, start=1)
        )

    cache_entries = _read_probe_cache() if use_cache else {}
    now = time.time()
    proxy_url = await asyncio.to_thread(_resolve_harness_probe_proxy, normalized_harness)

    async def probe_one(idx: int, entry: SessionApiKeyEntry) -> ApiKeyProbeVerdict:
        base_url, probe_model = _resolve_provider_endpoint_and_model(
            normalized_harness,
            entry.provider,
            default_model=default_model,
            session_directory=session_directory,
        )
        cache_digest = sha256(f"{entry.provider}:{base_url}:{entry.secret}".encode()).hexdigest()
        if use_cache and isinstance(cached := cache_entries.get(cache_digest), dict):
            checked_at = cached.get("checked_at")
            cached_status = str(cached.get("status") or "")
            if (
                isinstance(checked_at, int | float)
                and 0.0 <= now - float(checked_at) <= API_KEY_PROBE_CACHE_TTL_SECONDS
                and cached_status
                in ("ok", "rate_limited_burst", "quota_exhausted", "unauthorized", "forbidden")
            ):
                raw_code = cached.get("http_status")
                code = int(raw_code) if isinstance(raw_code, int) else None
                return ApiKeyProbeVerdict(
                    index=idx,
                    entry=entry,
                    status=cached_status,  # type: ignore[arg-type]
                    http_status=code,
                    detail=str(cached.get("detail") or ""),
                    from_cache=True,
                )
        return await _execute_one_token_generation_probe(
            index=idx,
            entry=entry,
            base_url=base_url,
            probe_model=probe_model,
            proxy_url=proxy_url,
        )

    verdicts = tuple(
        await asyncio.gather(*(probe_one(idx, entry) for idx, entry in enumerate(entries, start=1)))
    )
    _persist_probe_cache_updates(verdicts, normalized_harness, session_directory, default_model)
    return verdicts


async def _execute_one_token_generation_probe(
    *,
    index: int,
    entry: SessionApiKeyEntry,
    base_url: str,
    probe_model: str,
    proxy_url: str | None,
    allow_model_discovery: bool = True,
) -> ApiKeyProbeVerdict:
    """Issue a minimal 1-token real generation HTTP request and classify `200`/`401`/`403`/`429`."""
    clean_base = base_url.rstrip("/")
    headers: dict[str, str] = {"Content-Type": "application/json"}

    if entry.provider == "google":
        v1_root = clean_base if "/v1" in clean_base else f"{clean_base}/v1beta"
        url = f"{v1_root}/models/{probe_model}:generateContent"
        headers["x-goog-api-key"] = entry.secret
        payload: dict[str, object] = {
            "contents": [{"parts": [{"text": "1"}]}],
            "generationConfig": {"maxOutputTokens": 1},
        }
    elif entry.provider == "anthropic":
        v1_root = clean_base if clean_base.endswith("/v1") else f"{clean_base}/v1"
        url = f"{v1_root}/messages"
        headers["x-api-key"] = entry.secret
        headers["anthropic-version"] = "2023-06-01"
        payload = {
            "model": probe_model,
            "max_tokens": 1,
            "messages": [{"role": "user", "content": "1"}],
        }
    else:
        url = (
            f"{clean_base}/chat/completions"
            if clean_base.endswith(("/v1", "/api/v1", "/openai/v1")) or entry.provider == "deepseek"
            else f"{clean_base}/v1/chat/completions"
        )
        headers["Authorization"] = f"Bearer {entry.secret}"
        token_cap_key = (
            "max_completion_tokens"
            if probe_model.startswith(("gpt-5", "o1", "o3", "o4"))
            else "max_tokens"
        )
        token_cap_val = 16 if token_cap_key == "max_completion_tokens" else 1
        payload = {
            "model": probe_model,
            "messages": [{"role": "user", "content": "1"}],
            token_cap_key: token_cap_val,
        }

    try:
        async with httpx2.AsyncClient(
            proxy=proxy_url,
            trust_env=True,
            follow_redirects=False,
            timeout=API_KEY_PROBE_TIMEOUT_SECONDS,
        ) as client:
            response = await client.post(url, headers=headers, json=payload)
            status_code = response.status_code
            raw_body = response.text[:1200]
    except (httpx2.HTTPError, OSError, TimeoutError) as exc:
        return ApiKeyProbeVerdict(
            index=index,
            entry=entry,
            status="unreachable",
            http_status=None,
            detail=f"network unreachable ({type(exc).__name__}: {str(exc)[:140]})",
        )

    if 200 <= status_code < 300:
        return ApiKeyProbeVerdict(
            index=index,
            entry=entry,
            status="ok",
            http_status=status_code,
            detail="ok",
        )

    message = _extract_provider_error_message(raw_body)
    if status_code == 401 or (status_code == 400 and INVALID_API_KEY_RE.search(raw_body)):
        return ApiKeyProbeVerdict(
            index=index,
            entry=entry,
            status="unauthorized",
            http_status=401 if status_code == 401 else 400,
            detail=message or "invalid API key (401)",
        )
    if status_code == 403:
        return ApiKeyProbeVerdict(
            index=index,
            entry=entry,
            status="forbidden",
            http_status=403,
            detail=message or "permission or billing denied (403)",
        )
    if status_code in (402, 429):
        combined_text = f"HTTP {status_code}: {message or raw_body}"
        if status_code == 429 and is_burst_rate_limit_fault(combined_text):
            return ApiKeyProbeVerdict(
                index=index,
                entry=entry,
                status="rate_limited_burst",
                http_status=429,
                detail=message or "per-minute burst rate limit (429)",
            )
        return ApiKeyProbeVerdict(
            index=index,
            entry=entry,
            status="quota_exhausted",
            http_status=status_code,
            detail=message or f"quota or spending cap reached ({status_code})",
        )
    is_quota, is_auth = classify_profile_quota_or_auth_fault(f"HTTP {status_code}: {raw_body}")
    if is_auth:
        return ApiKeyProbeVerdict(
            index=index,
            entry=entry,
            status="unauthorized",
            http_status=status_code,
            detail=message or f"authentication rejected ({status_code})",
        )
    if is_quota:
        return ApiKeyProbeVerdict(
            index=index,
            entry=entry,
            status="quota_exhausted",
            http_status=status_code,
            detail=message or f"quota exhausted ({status_code})",
        )
    # Stage: If a custom gateway does not serve the default lightweight probe model (`404`),
    # discover one model ID from its `/models` catalog and execute a real 1-token generation POST
    # so project spending caps and billing gates are still genuinely exercised.
    if allow_model_discovery and status_code == 404 and "model" in (message or raw_body).lower():
        discovered = await _discover_gateway_probe_model(
            entry=entry,
            clean_base=clean_base,
            proxy_url=proxy_url,
        )
        if discovered and discovered != probe_model:
            return await _execute_one_token_generation_probe(
                index=index,
                entry=entry,
                base_url=base_url,
                probe_model=discovered,
                proxy_url=proxy_url,
                allow_model_discovery=False,
            )
    return ApiKeyProbeVerdict(
        index=index,
        entry=entry,
        status="unreachable",
        http_status=status_code,
        detail=message or f"HTTP {status_code}",
    )


async def _discover_gateway_probe_model(
    *,
    entry: SessionApiKeyEntry,
    clean_base: str,
    proxy_url: str | None,
) -> str | None:
    """Query `/models` on a custom gateway when the default probe slug returns `404`."""
    if entry.provider == "google":
        v1_root = clean_base if "/v1" in clean_base else f"{clean_base}/v1beta"
        models_url = f"{v1_root}/models"
        headers = {"x-goog-api-key": entry.secret}
    elif entry.provider == "anthropic":
        v1_root = clean_base if clean_base.endswith("/v1") else f"{clean_base}/v1"
        models_url = f"{v1_root}/models"
        headers = {"x-api-key": entry.secret, "anthropic-version": "2023-06-01"}
    else:
        models_url = (
            f"{clean_base}/models"
            if clean_base.endswith(("/v1", "/api/v1", "/openai/v1")) or entry.provider == "deepseek"
            else f"{clean_base}/v1/models"
        )
        headers = {"Authorization": f"Bearer {entry.secret}"}
    with suppress(httpx2.HTTPError, OSError, TimeoutError, json.JSONDecodeError):
        async with httpx2.AsyncClient(
            proxy=proxy_url,
            trust_env=True,
            follow_redirects=False,
            timeout=API_KEY_PROBE_TIMEOUT_SECONDS,
        ) as client:
            resp = await client.get(models_url, headers=headers)
            if resp.status_code != 200:
                return None
            body = resp.json()
            if not isinstance(body, Mapping):
                return None
            if entry.provider == "google" and isinstance(models := body.get("models"), list):
                for item in models:
                    if not isinstance(item, Mapping):
                        continue
                    methods = item.get("supportedGenerationMethods")
                    name = str(item.get("name") or "").removeprefix("models/").strip()
                    if (
                        name
                        and isinstance(methods, list)
                        and "generateContent" in methods
                        and not any(tag in name for tag in ("tts", "image", "embedding", "veo"))
                    ):
                        return name
            elif isinstance(data := body.get("data"), list):
                for item in data:
                    if (
                        isinstance(item, Mapping)
                        and (mid := str(item.get("id") or "").strip())
                        and not any(
                            tag in mid.lower()
                            for tag in ("embed", "tts", "whisper", "dall-e", "moderation")
                        )
                    ):
                        return mid
    return None


_ENDPOINT_CONFIG_CACHE_LOCK = threading.Lock()
_CODEX_TOML_CACHE: OrderedDict[
    Path, tuple[tuple[int, int], tuple[str | None, str | None, str | None]]
] = OrderedDict()
_CLAUDE_SETTINGS_CACHE: OrderedDict[Path, tuple[tuple[int, int], tuple[str | None, str | None]]] = (
    OrderedDict()
)
_PI_CONFIG_CACHE: OrderedDict[
    Path,
    tuple[tuple[int, int], dict[str, tuple[str, frozenset[str]]]],
] = OrderedDict()
_PI_SETTINGS_CACHE: OrderedDict[Path, tuple[tuple[int, int], tuple[str | None, str]]] = (
    OrderedDict()
)


def _read_stat_cached_config[ValueT](
    path: Path,
    cache: OrderedDict[Path, tuple[tuple[int, int], ValueT]],
    default: ValueT,
    parse_fn: Callable[[Path], ValueT],
) -> ValueT:
    try:
        resolved = path.resolve()
        st = resolved.stat()
    except OSError:
        return default
    sig = (st.st_mtime_ns, st.st_size)
    with _ENDPOINT_CONFIG_CACHE_LOCK:
        cached = cache.get(resolved)
        if cached is not None and cached[0] == sig:
            cache.move_to_end(resolved)
            return cached[1]
    result = parse_fn(resolved)
    with _ENDPOINT_CONFIG_CACHE_LOCK:
        cache[resolved] = (sig, result)
        cache.move_to_end(resolved)
        while len(cache) > 64:
            cache.popitem(last=False)
    return result


def _read_cached_codex_toml_hints(
    config_toml: Path,
) -> tuple[str | None, str | None, str | None]:
    """Return `(provider_name, base_url, cache_retention)` from Codex `config.toml`."""

    def _parse(resolved: Path) -> tuple[str | None, str | None, str | None]:
        prov_name: str | None = None
        base_url: str | None = None
        retention: str | None = None
        with suppress(OSError, UnicodeError, tomllib.TOMLDecodeError):
            parsed = tomllib.loads(resolved.read_text(encoding="utf-8"))
            if raw_top := str(
                parsed.get("openai_base_url") or parsed.get("base_url") or ""
            ).strip():
                base_url = raw_top
            if raw_ret := str(parsed.get("prompt_cache_retention") or "").strip():
                retention = raw_ret.lower()
            if raw_prov := str(parsed.get("model_provider") or "").strip():
                prov_name = raw_prov.lower()
                provs = parsed.get("model_providers")
                prov_cfg = (
                    (provs.get(raw_prov) or provs.get(prov_name))
                    if isinstance(provs, Mapping)
                    else None
                )
                if isinstance(prov_cfg, Mapping):
                    if prov_url := str(
                        prov_cfg.get("base_url") or prov_cfg.get("baseUrl") or ""
                    ).strip():
                        base_url = prov_url
                    if not retention and (
                        prov_ret := str(prov_cfg.get("prompt_cache_retention") or "").strip()
                    ):
                        retention = prov_ret.lower()
        return (prov_name, base_url, retention)

    return _read_stat_cached_config(config_toml, _CODEX_TOML_CACHE, (None, None, None), _parse)


def _read_cached_claude_settings_hints(
    settings_json: Path,
) -> tuple[str | None, str | None]:
    """Return `(base_url, cache_ttl)` from Claude Code `settings.json`."""

    def _parse(resolved: Path) -> tuple[str | None, str | None]:
        base_url: str | None = None
        cache_ttl: str | None = None
        with suppress(OSError, UnicodeDecodeError, json.JSONDecodeError):
            parsed = json.loads(resolved.read_text(encoding="utf-8"))
            if isinstance(parsed, Mapping):
                cfg_env = raw_env if isinstance(raw_env := parsed.get("env"), Mapping) else {}
                if raw_url := str(
                    cfg_env.get("ANTHROPIC_BASE_URL")
                    or parsed.get("apiBaseUrl")
                    or parsed.get("baseUrl")
                    or ""
                ).strip():
                    base_url = raw_url
                if raw_ttl := str(
                    cfg_env.get("ANTHROPIC_CACHE_TTL")
                    or cfg_env.get("CLAUDE_CODE_CACHE_TTL")
                    or cfg_env.get("FORERSI_ANTHROPIC_CACHE_TTL")
                    or ""
                ).strip():
                    cache_ttl = raw_ttl.lower()
        return (base_url, cache_ttl)

    return _read_stat_cached_config(settings_json, _CLAUDE_SETTINGS_CACHE, (None, None), _parse)


def _read_cached_pi_settings_hints(settings_json: Path) -> tuple[str | None, str]:
    """Return `(default_provider, default_model)` from Pi `settings.json` with stat caching."""

    def _parse(resolved: Path) -> tuple[str | None, str]:
        settings_dict = read_json_object(resolved) or {}
        raw_def_prov = str(settings_dict.get("defaultProvider") or "").strip().lower()
        raw_def_model = str(settings_dict.get("defaultModel") or "").strip().lower()
        return (raw_def_prov or None, raw_def_model)

    return _read_stat_cached_config(settings_json, _PI_SETTINGS_CACHE, (None, ""), _parse)


def _read_cached_pi_models_catalog(
    models_json: Path,
) -> dict[str, tuple[str, frozenset[str]]]:
    """Return `{provider_lower: (base_url, frozenset(declared_model_ids_lower))}` from Pi `models.json`."""

    def _parse(resolved: Path) -> dict[str, tuple[str, frozenset[str]]]:
        catalog: dict[str, tuple[str, frozenset[str]]] = {}
        with suppress(OSError, UnicodeDecodeError, json.JSONDecodeError):
            payload = json.loads(resolved.read_text(encoding="utf-8"))
            providers = payload.get("providers") if isinstance(payload, Mapping) else None
            if isinstance(providers, Mapping):
                for prov_name, prov_cfg in providers.items():
                    if not (isinstance(prov_name, str) and isinstance(prov_cfg, Mapping)):
                        continue
                    raw_url = str(prov_cfg.get("baseUrl") or prov_cfg.get("base_url") or "").strip()
                    raw_models = prov_cfg.get("models")
                    declared_ids = {
                        mid
                        for item in (raw_models if isinstance(raw_models, list) else ())
                        if isinstance(item, Mapping)
                        and (mid := str(item.get("id") or "").strip().lower())
                    }
                    if raw_url or declared_ids:
                        catalog[prov_name.strip().lower()] = (raw_url, frozenset(declared_ids))
        return catalog

    return dict(_read_stat_cached_config(models_json, _PI_CONFIG_CACHE, {}, _parse))


def resolve_runtime_endpoint_hints(
    harness: str,
    model: str | None = None,
    *,
    session_directory: Path | None = None,
    profile_dir: Path | None = None,
    member_key_entry: SessionApiKeyEntry | None = None,
    home: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> tuple[str | None, str | None, str | None]:
    """Resolve `(provider_name, base_url, cache_tier_hint)` across all four CLI harnesses.

    Unifies endpoint discovery across session API key pools, isolated account profile directories,
    environment variables, Codex `config.toml`, Claude `settings.json`, and Pi `settings.json` +
    `models.json` without leaking unrelated custom Pi providers when `model` is unset.
    """
    environ = os.environ if env is None else env
    clean_harness = harness.strip().lower()
    norm_harness = normalize_budget_harness_key(
        "antigravity"
        if clean_harness in ("agy", "antigravity")
        else ("claude" if clean_harness in ("claude", "claude_code") else clean_harness)
    )
    clean_model = (model or "").strip()
    explicit_provider: str | None = None
    bare_model = clean_model.lower()
    if "/" in clean_model:
        raw_prov, raw_rest = clean_model.split("/", 1)
        if raw_prov.strip():
            explicit_provider = raw_prov.strip().lower()
            bare_model = raw_rest.strip().lower()

    key_provider: str | None = None
    effective_entry = member_key_entry
    if effective_entry is None and session_directory is not None:
        with suppress(OSError, ValueError):
            snap = describe_session_auth(
                norm_harness,
                session_directory,
                default_model=clean_model or None,
            )
            if snap.mode == "api_key" and snap.healthy_keys:
                providers = {
                    entry.provider.strip().lower() for entry in snap.healthy_keys if entry.provider
                }
                if len(providers) == 1:
                    key_provider = next(iter(providers))
    elif effective_entry is not None and effective_entry.provider:
        key_provider = effective_entry.provider.strip().lower()

    if norm_harness == "antigravity":
        base_url = (
            environ.get("GEMINI_API_BASE_URL", "").strip()
            or environ.get("GOOGLE_GEMINI_BASE_URL", "").strip()
            or None
        )
        return (explicit_provider or key_provider or "antigravity"), base_url, None

    if norm_harness == "claude":
        candidate_dirs: list[Path] = []
        if (env_dir := environ.get("CLAUDE_CONFIG_DIR", "").strip()) and (
            expanded_dir := safe_expanduser(env_dir)
        ) is not None:
            candidate_dirs.append(expanded_dir)
        if profile_dir is not None:
            candidate_dirs.append(profile_dir)
        with suppress(OSError):
            candidate_dirs.append(resolve_profile_config_dir("claude", home=home))
            candidate_dirs.append(default_harness_config_dir("claude", home=home))
        cfg_url: str | None = None
        cfg_ttl: str | None = None
        for cand_dir in candidate_dirs:
            settings_file = cand_dir / "settings.json"
            if settings_file.is_file():
                cfg_url, cfg_ttl = _read_cached_claude_settings_hints(settings_file)
                break
        base_url = environ.get("ANTHROPIC_BASE_URL", "").strip() or cfg_url or None
        ttl_hint = (
            environ.get("ANTHROPIC_CACHE_TTL")
            or environ.get("CLAUDE_CODE_CACHE_TTL")
            or environ.get("FORERSI_ANTHROPIC_CACHE_TTL")
            or cfg_ttl
            or ""
        ).strip().lower() or None
        return (explicit_provider or key_provider or "anthropic"), base_url, ttl_hint

    if norm_harness == "codex":
        codex_dirs: list[Path] = []
        if (env_codex := environ.get("CODEX_HOME", "").strip()) and (
            expanded_codex := safe_expanduser(env_codex)
        ) is not None:
            codex_dirs.append(expanded_codex)
        if profile_dir is not None:
            codex_dirs.append(profile_dir)
        with suppress(OSError):
            codex_dirs.append(resolve_profile_config_dir("codex", home=home))
            codex_dirs.append(default_harness_config_dir("codex", home=home))
        toml_prov: str | None = None
        toml_url: str | None = None
        toml_ret: str | None = None
        for cand_dir in codex_dirs:
            cfg_toml = cand_dir / "config.toml"
            if cfg_toml.is_file():
                toml_prov, toml_url, toml_ret = _read_cached_codex_toml_hints(cfg_toml)
                break
        base_url = environ.get("OPENAI_BASE_URL", "").strip() or toml_url or None
        ret_hint = (
            environ.get("OPENAI_PROMPT_CACHE_RETENTION")
            or environ.get("CODEX_PROMPT_CACHE_RETENTION")
            or toml_ret
            or ""
        ).strip().lower() or None
        return (explicit_provider or toml_prov or key_provider or "openai"), base_url, ret_hint

    # Pi (`norm_harness == "pi"`): consult `settings.json` (`defaultProvider` / `defaultModel`)
    # and `models.json` from the active isolated profile or `PI_CODING_AGENT_DIR`.
    pi_dirs: list[Path] = []
    if (env_pi := environ.get("PI_CODING_AGENT_DIR", "").strip()) and (
        expanded_pi := safe_expanduser(env_pi)
    ) is not None:
        pi_dirs.append(expanded_pi)
    if profile_dir is not None:
        pi_dirs.append(profile_dir)
    with suppress(OSError):
        pi_dirs.append(resolve_profile_config_dir("pi", home=home))
        pi_dirs.append(default_harness_config_dir("pi", home=home))

    default_pi_prov: str | None = None
    default_pi_model = ""
    for cand_dir in pi_dirs:
        settings_path = cand_dir / "settings.json"
        if settings_path.is_file():
            default_pi_prov, default_pi_model = _read_cached_pi_settings_hints(settings_path)
            break

    pi_catalog: dict[str, tuple[str, frozenset[str]]] = {}
    for cand_dir in pi_dirs:
        models_path = cand_dir / "models.json"
        if models_path.is_file():
            pi_catalog = _read_cached_pi_models_catalog(models_path)
            break

    resolved_prov = explicit_provider or key_provider
    if not resolved_prov and not bare_model:
        if default_pi_prov:
            resolved_prov = default_pi_prov
        elif "/" in default_pi_model:
            resolved_prov = default_pi_model.split("/", 1)[0].strip() or None
        if not bare_model and default_pi_model:
            bare_model = default_pi_model.rsplit("/", 1)[-1]

    prov_lookup = "moonshotai" if resolved_prov == "moonshot" else resolved_prov
    if prov_lookup == "moonshotai" and default_pi_prov == "moonshotai-cn":
        prov_lookup = "moonshotai-cn"

    base_url: str | None = None
    if prov_lookup and prov_lookup in pi_catalog:
        base_url = pi_catalog[prov_lookup][0] or None
    elif not prov_lookup and bare_model:
        matching_provs = [
            (p_name, p_url)
            for p_name, (p_url, model_ids) in pi_catalog.items()
            if bare_model in model_ids
        ]
        if len(matching_provs) == 1:
            resolved_prov, matched_url = matching_provs[0]
            prov_lookup = resolved_prov
            base_url = matched_url or None

    if not base_url and prov_lookup:
        env_key = f"{prov_lookup.upper().replace('-', '_')}_BASE_URL"
        base_url = environ.get(env_key, "").strip() or None
    if not base_url:
        if prov_lookup in ("anthropic",):
            base_url = environ.get("ANTHROPIC_BASE_URL", "").strip() or None
        elif prov_lookup in ("google", "google-gemini-cli", "google-antigravity"):
            base_url = (
                environ.get("GEMINI_API_BASE_URL", "").strip()
                or environ.get("GOOGLE_GEMINI_BASE_URL", "").strip()
                or None
            )
        elif prov_lookup in ("openai", "openai-codex"):
            base_url = environ.get("OPENAI_BASE_URL", "").strip() or None

    return prov_lookup, base_url, None


def _resolve_provider_endpoint_and_model(
    normalized_harness: str,
    provider: str,
    *,
    default_model: str | None,
    session_directory: Path | None,
) -> tuple[str, str]:
    """Resolve `(base_url, lightweight_probe_model)` honoring user gateway overrides."""
    if provider == "google":
        _, hinted_base, _ = resolve_runtime_endpoint_hints(
            "antigravity",
            default_model,
            session_directory=session_directory,
        )
        base = hinted_base or "https://generativelanguage.googleapis.com"
        return base, "gemini-flash-lite-latest"

    if provider == "anthropic" and normalized_harness == "claude":
        _, hinted_base, _ = resolve_runtime_endpoint_hints(
            "claude",
            default_model,
            session_directory=session_directory,
        )
        base = hinted_base or "https://api.anthropic.com"
        clean_cfg = (default_model or "").strip().removesuffix("[1m]").strip()
        is_custom_base = "api.anthropic.com" not in base.lower()
        model = (
            clean_cfg
            if (is_custom_base and clean_cfg.startswith("claude-"))
            else "claude-haiku-4-5"
        )
        return base, model

    if provider == "openai" and normalized_harness == "codex":
        _, hinted_base, _ = resolve_runtime_endpoint_hints(
            "codex",
            default_model,
            session_directory=session_directory,
        )
        effective_base = hinted_base or "https://api.openai.com/v1"
        is_custom = "api.openai.com" not in effective_base.lower()
        clean_m = (default_model or "").strip()
        return effective_base, (clean_m if (is_custom and clean_m) else "gpt-4o-mini")

    if provider == "anthropic":
        _, claude_base, _ = resolve_runtime_endpoint_hints(
            "claude",
            default_model,
            session_directory=session_directory,
        )
        _, pi_base, _ = resolve_runtime_endpoint_hints(
            "pi",
            f"anthropic/{default_model}"
            if default_model and "/" not in default_model
            else default_model,
            session_directory=session_directory,
        )
        base = pi_base or claude_base or "https://api.anthropic.com"
        clean_cfg = (default_model or "").strip().removesuffix("[1m]").strip()
        is_custom_base = "api.anthropic.com" not in base.lower()
        model = (
            clean_cfg
            if (is_custom_base and clean_cfg.startswith("claude-"))
            else "claude-haiku-4-5"
        )
        return base, model

    prov_hint, custom_base, _ = resolve_runtime_endpoint_hints(
        "pi",
        f"{provider}/{default_model}"
        if (default_model and "/" not in default_model)
        else (default_model or f"{provider}/"),
        session_directory=session_directory,
    )
    prov_lookup = prov_hint or ("moonshotai" if provider == "moonshot" else provider)
    env_base = os.environ.get(f"{provider.upper()}_BASE_URL", "").strip()

    defaults: dict[str, tuple[str, str]] = {
        "openai": ("https://api.openai.com/v1", "gpt-4o-mini"),
        "openrouter": ("https://openrouter.ai/api/v1", "openai/gpt-4o-mini"),
        "deepseek": ("https://api.deepseek.com", "deepseek-chat"),
        "moonshotai": ("https://api.moonshot.ai/v1", "moonshot-v1-8k"),
        "moonshotai-cn": ("https://api.moonshot.cn/v1", "moonshot-v1-8k"),
        "xai": ("https://api.x.ai/v1", "grok-3-mini"),
        "mistral": ("https://api.mistral.ai/v1", "mistral-small-latest"),
        "groq": ("https://api.groq.com/openai/v1", "llama-3.1-8b-instant"),
    }
    fallback_base, fallback_model = defaults.get(
        prov_lookup, ("https://api.openai.com/v1", "gpt-4o-mini")
    )
    chosen_base = env_base or (custom_base or "") or fallback_base
    raw_slug = (default_model or "").strip()
    if "/" in raw_slug and provider != "openrouter":
        raw_slug = raw_slug.split("/", 1)[1].strip()
    if ":" in raw_slug:
        raw_slug = raw_slug.rsplit(":", 1)[0].strip()
    chosen_model = raw_slug if (custom_base and raw_slug) else fallback_model
    return chosen_base, chosen_model


def _resolve_harness_probe_proxy(normalized_harness: str) -> str | None:
    """Return an explicit fallback proxy from the CLI launcher wrapper script when `os.environ` has none."""
    for env_key in (
        "HTTPS_PROXY",
        "https_proxy",
        "ALL_PROXY",
        "all_proxy",
        "HTTP_PROXY",
        "http_proxy",
    ):
        if os.environ.get(env_key, "").strip():
            return None

    launcher: Path | None = None
    if normalized_harness == "antigravity":
        default_agy = (
            Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local")) / "agy/bin/agy.exe"
            if os.name == "nt"
            else Path.home() / ".local/bin/agy"
        )
        launcher = find_installed_cli("agy", default_agy)
    elif normalized_harness == "claude":
        launcher = find_claude_cli()
    elif normalized_harness == "pi":
        launcher = find_pi_cli()
    else:
        default_codex = Path.home() / ".local/bin" / ("codex.exe" if os.name == "nt" else "codex")
        launcher = find_installed_cli("codex", default_codex)

    if launcher is None or not launcher.is_file():
        return None
    with suppress(OSError):
        if launcher.stat().st_size > 16384:
            return None
        head_bytes = launcher.read_bytes()[:8192]
        if not head_bytes.startswith(b"#!"):
            return None
        script_text = head_bytes.decode("utf-8", errors="ignore")
        for match in _WRAPPER_PROXY_LINE_RE.finditer(script_text):
            if url_match := _HTTP_URL_TOKEN_RE.search(match.group(1)):
                candidate_proxy = url_match.group(0).rstrip(")")
                if _is_local_proxy_reachable(candidate_proxy):
                    return candidate_proxy
    return None


def _is_local_proxy_reachable(proxy_url: str) -> bool:
    """Verify local `127.0.0.1`/`localhost` wrapper proxy port is listening in `<15ms`."""
    parsed = urlsplit(proxy_url)
    host = (parsed.hostname or "").strip().lower()
    port = parsed.port
    if not host or port is None:
        return False
    if host not in ("127.0.0.1", "localhost", "::1"):
        return True
    try:
        with socket.create_connection((host, port), timeout=0.05):
            return True
    except OSError:
        return False


def _extract_provider_error_message(raw_body: str) -> str:
    """Extract a concise human-readable error message from a JSON or plain HTTP error body."""
    stripped = raw_body.strip()
    if stripped.startswith("{"):
        with suppress(json.JSONDecodeError):
            parsed = json.loads(stripped)
            if isinstance(parsed, Mapping):
                err = parsed.get("error")
                if isinstance(err, Mapping):
                    msg = str(err.get("message") or "").strip()
                    reason = ""
                    details = err.get("details")
                    if isinstance(details, list):
                        for item in details:
                            if isinstance(item, Mapping) and item.get("reason"):
                                reason = str(item["reason"]).strip()
                                break
                    if msg and reason and reason.lower() not in msg.lower():
                        return f"{msg} ({reason})"[:220]
                    if msg:
                        return msg[:220]
                elif isinstance(err, str) and err.strip():
                    return err.strip()[:220]
                if isinstance(parsed.get("message"), str) and str(parsed["message"]).strip():
                    return str(parsed["message"]).strip()[:220]
    return " ".join(stripped.split())[:220]


def _format_single_verdict_reason(verdict: ApiKeyProbeVerdict, *, is_zh: bool) -> str:
    """Format `Key #1 (...a9F2): 429 monthly spending cap` in concise EN or ZH prose."""
    code_prefix = f"{verdict.http_status} " if verdict.http_status else ""
    if verdict.status == "quota_exhausted":
        lowered = verdict.detail.lower()
        if "spending cap" in lowered or "spend cap" in lowered:
            short = "月度消费上限已触顶" if is_zh else "monthly spending cap reached"
        else:
            short = "配额或余额耗尽" if is_zh else "quota or credit limit reached"
    elif verdict.status == "unauthorized":
        short = "密钥无效" if is_zh else "invalid API key"
    elif verdict.status == "forbidden":
        short = "无权限或未开启计费" if is_zh else "permission or billing denied"
    else:
        short = verdict.detail or ("网络不可达" if is_zh else "endpoint unreachable")
    key_noun = f"Key #{verdict.index} ({verdict.entry.masked_tail})"
    return f"{key_noun}: {code_prefix}{short}".strip()


def _probe_cache_path() -> Path:
    """Return `<state_root>/account_profiles/api_key_probes.json` (`0o600`, digest-only)."""
    return state_root_for_home() / "account_profiles" / API_KEY_PROBE_CACHE_FILENAME


def _read_probe_cache() -> dict[str, object]:
    """Read cached 1-token key probe digests, pruning entries older than 24 hours."""
    raw = read_json_object(_probe_cache_path()) or {}
    now = time.time()
    return {
        key: val
        for key, val in raw.items()
        if isinstance(val, Mapping)
        and isinstance(checked := val.get("checked_at"), int | float)
        and now - float(checked) < 86400.0
    }


def _persist_probe_cache_updates(
    verdicts: Sequence[ApiKeyProbeVerdict],
    normalized_harness: str,
    session_directory: Path | None,
    default_model: str | None,
) -> None:
    """Update `api_key_probes.json` (`0o600`) with fresh SHA-256 key probe outcomes."""
    fresh = [v for v in verdicts if not v.from_cache and v.status != "unreachable"]
    if not fresh:
        return
    cache = _read_probe_cache()
    now = time.time()
    for verdict in fresh:
        base_url, _ = _resolve_provider_endpoint_and_model(
            normalized_harness,
            verdict.entry.provider,
            default_model=default_model,
            session_directory=session_directory,
        )
        digest = sha256(
            f"{verdict.entry.provider}:{base_url}:{verdict.entry.secret}".encode()
        ).hexdigest()
        cache[digest] = {
            "status": verdict.status,
            "http_status": verdict.http_status,
            "detail": verdict.detail[:220],
            "checked_at": now,
        }
    with suppress(OSError):
        write_private_text(_probe_cache_path(), json.dumps(cache, separators=(",", ":")) + "\n")
