# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Per-1M-token USD model pricing, long-context tiers, and local override catalogs.

Resolves API-equivalent USD rates across four priority tiers:
1. Provider-reported USD cost recorded directly in native harness transcripts.
2. User overrides in `~/.config/forersi/pricing.toml`.
3. Built-in vendor pricing table (`MODEL_PRICING`), including long-context rate tiers.
4. Local Pi agent catalog files (`~/.pi/agent/models.json` and `models-store.json`).
"""

from __future__ import annotations

import json
import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from forersi.agent_runtimes.account_profiles import resolve_profile_config_dir
from forersi.agent_runtimes.lifecycle.context_window import normalize_model_slug
from forersi.config import user_pricing_path

__all__ = [
    "MODEL_PRICING",
    "ModelPricing",
    "PricingTier",
    "estimate_call_cost",
    "float_field",
    "format_model_rate",
    "int_field",
    "load_pi_catalog_pricing",
    "load_pricing_overrides",
    "pricing_slug_candidates",
    "resolve_model_pricing",
]

EFFORT_SUFFIX_RE = re.compile(r"-(?:xhigh|high|medium|low|minimal|max)$")
JSON_COMMENT_OR_STRING_RE = re.compile(r'"(?:\\.|[^"\\])*"|//[^\r\n]*|/\*[\s\S]*?\*/')
SHORTHAND_MODEL_ALIASES: dict[str, str] = {
    "opus": "claude-opus-4-6",
    "opusplan": "claude-opus-4-6",
    "sonnet": "claude-sonnet-4",
    "haiku": "claude-haiku-4-5",
}

PRICING_FILE_CACHE: dict[Path, tuple[int, dict[str, ModelPricing]]] = {}
PI_CATALOG_CACHE: dict[Path, tuple[int, dict[str, ModelPricing]]] = {}


# ------------------------------------------------------------------
# Core pricing data structures and resolution API
# ------------------------------------------------------------------


@dataclass(frozen=True)
class PricingTier:
    """Long-context per-1M-token USD rate tier activated when total input exceeds `input_tokens_above`."""

    input_tokens_above: int
    input: float
    output: float
    cache_read: float = 0.0
    cache_write: float = 0.0


@dataclass(frozen=True)
class ModelPricing:
    """Per-1M-token USD rates (`input` is uncached non-write input) with optional long-context `tiers`."""

    input: float
    output: float
    cache_read: float = 0.0
    cache_write: float = 0.0
    tiers: tuple[PricingTier, ...] = ()

    def rate_for_input(self, total_input_tokens: int) -> tuple[float, float, float, float]:
        """Return `(input, output, cache_read, cache_write)` per-1M USD rates for `total_input_tokens`."""
        selected: ModelPricing | PricingTier = self
        highest_threshold = -1
        for tier in self.tiers:
            if (
                total_input_tokens > tier.input_tokens_above
                and tier.input_tokens_above > highest_threshold
            ):
                selected = tier
                highest_threshold = tier.input_tokens_above
        return (selected.input, selected.output, selected.cache_read, selected.cache_write)


def estimate_call_cost(
    model: str | None,
    *,
    input_tokens: int,
    cache_read_tokens: int = 0,
    cache_write_tokens: int = 0,
    output_tokens: int,
    provider_cost_usd: float | None = None,
    custom_pricing: Mapping[str, ModelPricing] | None = None,
) -> tuple[float, bool]:
    """Return `(cost_usd, is_priced)` for one normalized LLM call.

    Called by `MemberAccumulator.add_call` during session usage collection. Uses positive
    `provider_cost_usd` directly when reported by the harness; otherwise resolves per-1M-token
    USD rates for `model` and applies any long-context tier matching this call's prompt size.
    """
    if provider_cost_usd is not None and provider_cost_usd > 0.0:
        return (float(provider_cost_usd), True)
    total_input = input_tokens + cache_read_tokens + cache_write_tokens
    if total_input + output_tokens <= 0:
        return (0.0, True)
    pricing = resolve_model_pricing(model, custom_pricing=custom_pricing)
    if pricing is None:
        return (0.0, False)
    in_rate, out_rate, cr_rate, cw_rate = pricing.rate_for_input(total_input)
    effective_cw = cw_rate if cw_rate > 0.0 else in_rate
    cost = (
        input_tokens * in_rate
        + cache_read_tokens * cr_rate
        + cache_write_tokens * effective_cw
        + output_tokens * out_rate
    ) / 1_000_000.0
    return (cost, True)


def resolve_model_pricing(
    model: str | None,
    *,
    custom_pricing: Mapping[str, ModelPricing] | None = None,
) -> ModelPricing | None:
    """Resolve `ModelPricing` for `model` from user `pricing.toml`, built-in rates, or Pi catalog."""
    if not model:
        return None
    overrides = load_pricing_overrides() if custom_pricing is None else custom_pricing
    candidates = pricing_slug_candidates(model)
    for candidate in candidates:
        if candidate in overrides:
            return overrides[candidate]
    for candidate in candidates:
        for prefix, override in overrides.items():
            if candidate.startswith((f"{prefix}-", f"{prefix}.")):
                return override
    for candidate in candidates:
        for prefix, pricing in MODEL_PRICING:
            if candidate == prefix or candidate.startswith((f"{prefix}-", f"{prefix}.")):
                return pricing
    pi_catalog = load_pi_catalog_pricing()
    for candidate in candidates:
        if candidate in pi_catalog:
            return pi_catalog[candidate]
    return None


def format_model_rate(pricing: ModelPricing) -> str:
    """Format per-1M-token USD rates compactly (`$3/$0.15/$15`, appending `↑` when tiered)."""
    cache_str = f"${pricing.cache_read:g}" if pricing.cache_read > 0 else "—"
    tier_mark = "↑" if pricing.tiers else ""
    return f"${pricing.input:g}/{cache_str}/${pricing.output:g}{tier_mark}"


# ------------------------------------------------------------------
# User `pricing.toml` and local Pi catalog loaders
# ------------------------------------------------------------------


def load_pricing_overrides() -> dict[str, ModelPricing]:
    """Load optional per-1M-token USD overrides from `~/.config/forersi/pricing.toml` (mtime-cached)."""
    path = user_pricing_path()
    try:
        mtime_ns = path.stat().st_mtime_ns
    except OSError:
        PRICING_FILE_CACHE.pop(path, None)
        return {}
    cached = PRICING_FILE_CACHE.get(path)
    if cached is not None and cached[0] == mtime_ns:
        return cached[1]
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return {}
    table = raw.get("models") if isinstance(raw.get("models"), Mapping) else raw
    parsed: dict[str, ModelPricing] = {}
    if isinstance(table, Mapping):
        for key, entry in table.items():
            if not isinstance(key, str) or not isinstance(entry, Mapping):
                continue
            pricing = parse_pricing_entry(entry)
            if pricing is not None:
                for slug in pricing_slug_candidates(key):
                    parsed[slug] = pricing
    PRICING_FILE_CACHE[path] = (mtime_ns, parsed)
    return parsed


def load_pi_catalog_pricing() -> dict[str, ModelPricing]:
    """Read model pricing from local Pi `models.json` and `models-store.json` if present (mtime-cached)."""
    pi_dir = resolve_profile_config_dir("pi")
    merged: dict[str, ModelPricing] = {}
    # Load `models-store.json` first so explicit user overrides in `models.json` take precedence.
    for filename in ("models-store.json", "models.json"):
        path = pi_dir / filename
        try:
            mtime_ns = path.stat().st_mtime_ns
        except OSError:
            PI_CATALOG_CACHE.pop(path, None)
            continue
        cached = PI_CATALOG_CACHE.get(path)
        if cached is not None and cached[0] == mtime_ns:
            merged.update(cached[1])
            continue
        parsed_file: dict[str, ModelPricing] = {}
        try:
            text = path.read_text(encoding="utf-8", errors="replace").lstrip("\ufeff")
            if filename == "models.json":
                text = JSON_COMMENT_OR_STRING_RE.sub(
                    lambda match: " " if match.group(0).startswith("/") else match.group(0),
                    text,
                )
            data = json.loads(text)
        except (OSError, ValueError):
            continue
        providers = (
            data.get("providers") if isinstance(data, Mapping) and "providers" in data else data
        )
        if isinstance(providers, Mapping):
            for prov_entry in providers.values():
                models = prov_entry.get("models") if isinstance(prov_entry, Mapping) else None
                if not isinstance(models, list):
                    continue
                for model_obj in models:
                    if not isinstance(model_obj, Mapping):
                        continue
                    model_id = model_obj.get("id")
                    cost_obj = model_obj.get("cost")
                    if not isinstance(model_id, str) or not isinstance(cost_obj, Mapping):
                        continue
                    pricing = parse_pricing_entry(cost_obj)
                    if (
                        pricing is not None
                        and (pricing.input > 0 or pricing.output > 0)
                        and (slug := normalize_model_slug(model_id))
                    ):
                        parsed_file[slug] = pricing
        PI_CATALOG_CACHE[path] = (mtime_ns, parsed_file)
        merged.update(parsed_file)
    return merged


def pricing_slug_candidates(model: str) -> tuple[str, ...]:
    """Return normalized slug candidates for `model`, including effort-stripped, display-name, and CLI aliases."""
    from forersi.agent_runtimes.antigravity.customizations import canonicalize_agy_model_slug

    base = normalize_model_slug(model)
    if not base:
        return ()
    ordered: list[str] = [base]
    canonical_agy, _ = canonicalize_agy_model_slug(model, include_cached=False)
    if canonical_agy and canonical_agy not in ordered:
        ordered.append(canonical_agy)
    stripped = EFFORT_SUFFIX_RE.sub("", base)
    if stripped and stripped != base:
        ordered.append(stripped)
    if alias := SHORTHAND_MODEL_ALIASES.get(stripped or base):
        ordered.append(alias)
    return tuple(dict.fromkeys(ordered))


def int_field(mapping: Mapping[str, object], key: str, default: int = 0) -> int:
    """Read an integer value from `mapping[key]`, returning `default` on missing or boolean types."""
    val = mapping.get(key)
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return default
    return int(val)


def float_field(mapping: Mapping[str, object], key: str, default: float = 0.0) -> float:
    """Read a float value from `mapping[key]`, returning `default` on missing or boolean types."""
    val = mapping.get(key)
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return default
    return float(val)


def parse_pricing_entry(entry: Mapping[str, object]) -> ModelPricing | None:
    """Parse a TOML or Pi JSON pricing mapping into `ModelPricing`, or `None` if missing input/output."""
    if not isinstance(entry.get("input"), (int, float)) or not isinstance(
        entry.get("output"), (int, float)
    ):
        return None
    cache_read = float_field(entry, "cache_read", float_field(entry, "cacheRead"))
    cache_write = float_field(entry, "cache_write", float_field(entry, "cacheWrite"))
    tiers: list[PricingTier] = []
    if isinstance(raw_tiers := entry.get("tiers"), list):
        for item in raw_tiers:
            if not isinstance(item, Mapping):
                continue
            above = int_field(item, "input_tokens_above", int_field(item, "inputTokensAbove", -1))
            if (
                above >= 0
                and isinstance(item.get("input"), (int, float))
                and isinstance(item.get("output"), (int, float))
            ):
                tiers.append(
                    PricingTier(
                        input_tokens_above=above,
                        input=float(item["input"]),
                        output=float(item["output"]),
                        cache_read=float_field(item, "cache_read", float_field(item, "cacheRead")),
                        cache_write=float_field(
                            item, "cache_write", float_field(item, "cacheWrite")
                        ),
                    )
                )
    inp_val = entry.get("input")
    out_val = entry.get("output")
    assert isinstance(inp_val, int | float) and isinstance(out_val, int | float)
    return ModelPricing(
        input=float(inp_val),
        output=float(out_val),
        cache_read=cache_read,
        cache_write=cache_write,
        tiers=tuple(tiers),
    )


# ------------------------------------------------------------------
# Built-in vendor pricing catalog (USD per 1M tokens)
# ------------------------------------------------------------------

# Ordered most-specific prefix first within each vendor family.
# Arguments: `ModelPricing(input, output, cache_read=0.0, cache_write=0.0, tiers=())`.
MODEL_PRICING: tuple[tuple[str, ModelPricing], ...] = (
    # OpenAI
    (
        "gpt-6.3-astra",
        ModelPricing(8.0, 40.0, 0.4, 10.0, (PricingTier(272_000, 16.0, 60.0, 0.8, 20.0),)),
    ),
    (
        "gpt-6.2-astra",
        ModelPricing(8.0, 40.0, 0.4, 10.0, (PricingTier(272_000, 16.0, 60.0, 0.8, 20.0),)),
    ),
    (
        "gpt-6.2-sol",
        ModelPricing(2.0, 10.0, 0.1, 2.5, (PricingTier(272_000, 4.0, 15.0, 0.2, 5.0),)),
    ),
    (
        "gpt-6.1-sol",
        ModelPricing(2.0, 10.0, 0.1, 2.5, (PricingTier(272_000, 4.0, 15.0, 0.2, 5.0),)),
    ),
    (
        "gpt-6.1-terra",
        ModelPricing(1.0, 5.0, 0.05, 1.25, (PricingTier(272_000, 2.0, 7.5, 0.1, 2.5),)),
    ),
    (
        "gpt-6-astra",
        ModelPricing(10.0, 50.0, 1.0, 12.5, (PricingTier(272_000, 20.0, 75.0, 2.0, 25.0),)),
    ),
    ("gpt-6-cyber", ModelPricing(20.0, 100.0, 2.0, 25.0)),
    (
        "gpt-6-luna",
        ModelPricing(0.1, 0.5, 0.01, 0.125, (PricingTier(272_000, 0.2, 0.75, 0.02, 0.25),)),
    ),
    ("gpt-6-sol", ModelPricing(2.0, 10.0, 0.2, 2.5, (PricingTier(272_000, 4.0, 15.0, 0.4, 5.0),))),
    ("gpt-5.6-cyber", ModelPricing(12.5, 75.0, 1.25, 15.625)),
    (
        "gpt-5.6-luna",
        ModelPricing(0.2, 1.2, 0.02, 0.25, (PricingTier(272_000, 0.4, 1.8, 0.04, 0.5),)),
    ),
    (
        "gpt-5.6-sol",
        ModelPricing(4.0, 20.0, 0.4, 5.0, (PricingTier(272_000, 8.0, 30.0, 0.8, 10.0),)),
    ),
    (
        "gpt-5.6-terra",
        ModelPricing(2.0, 12.0, 0.2, 2.5, (PricingTier(272_000, 4.0, 18.0, 0.4, 5.0),)),
    ),
    ("gpt-5.5-pro", ModelPricing(30.0, 180.0, tiers=(PricingTier(272_000, 60.0, 270.0),))),
    ("gpt-5.5", ModelPricing(5.0, 30.0, 0.5, tiers=(PricingTier(272_000, 10.0, 45.0, 1.0),))),
    ("gpt-5.4-pro", ModelPricing(30.0, 180.0, tiers=(PricingTier(272_000, 60.0, 270.0),))),
    ("gpt-5.4-mini", ModelPricing(0.75, 4.5, 0.075)),
    ("gpt-5.4-nano", ModelPricing(0.2, 1.25, 0.02)),
    ("gpt-5.4", ModelPricing(2.5, 15.0, 0.25, tiers=(PricingTier(272_000, 5.0, 22.5, 0.5),))),
    ("gpt-5.3-codex", ModelPricing(1.75, 14.0, 0.175)),
    ("gpt-5.2-pro", ModelPricing(21.0, 168.0)),
    ("gpt-5.2", ModelPricing(1.75, 14.0, 0.175)),
    ("gpt-5.1", ModelPricing(1.25, 10.0, 0.125)),
    ("gpt-5-pro", ModelPricing(15.0, 120.0)),
    ("gpt-5-mini", ModelPricing(0.25, 2.0, 0.025)),
    ("gpt-5-nano", ModelPricing(0.05, 0.4, 0.005)),
    ("gpt-5", ModelPricing(1.25, 10.0, 0.125)),
    (
        "gpt-daybreak-blue",
        ModelPricing(4.0, 20.0, 0.4, 5.0, (PricingTier(272_000, 8.0, 30.0, 0.8, 10.0),)),
    ),
    ("gpt-daybreak-red", ModelPricing(12.5, 75.0, 1.25, 15.625)),
    ("chat-latest", ModelPricing(5.0, 30.0, 0.5)),
    ("gpt-4.1-mini", ModelPricing(0.4, 1.6, 0.1)),
    ("gpt-4.1-nano", ModelPricing(0.1, 0.4, 0.025)),
    ("gpt-4.1", ModelPricing(2.0, 8.0, 0.5)),
    ("gpt-4o-mini", ModelPricing(0.15, 0.6, 0.075)),
    ("gpt-4o", ModelPricing(2.5, 10.0, 1.25)),
    ("gpt-4-turbo", ModelPricing(10.0, 30.0)),
    ("gpt-4", ModelPricing(30.0, 60.0)),
    ("o3-pro", ModelPricing(20.0, 80.0)),
    ("o3-mini", ModelPricing(1.1, 4.4, 0.55)),
    ("o3", ModelPricing(2.0, 8.0, 0.5)),
    ("o4-mini", ModelPricing(1.1, 4.4, 0.275)),
    ("o1-pro", ModelPricing(150.0, 600.0)),
    ("o1", ModelPricing(15.0, 60.0, 7.5)),
    ("codex-mini", ModelPricing(1.5, 6.0, 0.375)),
    ("gpt-oss-120b", ModelPricing(0.25, 0.69)),
    ("gpt-oss-20b", ModelPricing(0.1, 0.5)),
    # Anthropic Claude
    ("claude-fable-5-2", ModelPricing(8.0, 40.0, 0.2, 10.0)),
    ("claude-fable-5-1", ModelPricing(10.0, 50.0, 0.25, 12.5)),
    ("claude-fable-5", ModelPricing(10.0, 50.0, 1.0, 12.5)),
    ("fable-5-2", ModelPricing(8.0, 40.0, 0.2, 10.0)),
    ("fable-5-1", ModelPricing(10.0, 50.0, 0.25, 12.5)),
    ("fable-5", ModelPricing(10.0, 50.0, 1.0, 12.5)),
    ("claude-opus-5-5", ModelPricing(4.0, 20.0, 0.2, 5.0)),
    ("claude-opus-5", ModelPricing(5.0, 25.0, 0.5, 6.25)),
    ("claude-opus-4-8", ModelPricing(5.0, 25.0, 0.5, 6.25)),
    ("claude-opus-4-7", ModelPricing(5.0, 25.0, 0.5, 6.25)),
    ("claude-opus-4-6", ModelPricing(5.0, 25.0, 0.5, 6.25)),
    ("claude-opus-4-5", ModelPricing(5.0, 25.0, 0.5, 6.25)),
    ("claude-opus-4", ModelPricing(15.0, 75.0, 1.5, 18.75)),
    ("claude-sonnet-5-5", ModelPricing(2.0, 10.0, 0.1, 2.5)),
    ("claude-sonnet-5", ModelPricing(2.0, 10.0, 0.2, 2.5)),
    ("claude-sonnet-4", ModelPricing(3.0, 15.0, 0.3, 3.75)),
    (
        "claude-haiku-5-5",
        ModelPricing(0.1, 0.5, 0.01, 0.125, (PricingTier(100_000, 0.5, 2.5, 0.05, 0.625),)),
    ),
    ("claude-haiku-4-5", ModelPricing(1.0, 5.0, 0.1, 1.25)),
    ("claude-haiku-3-5", ModelPricing(0.8, 4.0, 0.08, 1.0)),
    # Google Gemini & Gemma
    ("gemini-pro-orchestrator", ModelPricing(4.0, 20.0, 0.2)),
    ("gemini-4-carbon", ModelPricing(4.0, 20.0, 0.2)),
    ("gemini-4-argon", ModelPricing(4.0, 20.0, 0.2)),
    ("gemini-4-neon", ModelPricing(3.0, 15.0, 0.15)),
    ("gemini-4-hydrogen", ModelPricing(1.5, 7.5, 0.075)),
    ("gemini-helium", ModelPricing(1.5, 7.5, 0.075)),
    ("gemini-3.8-flash", ModelPricing(0.75, 3.75, 0.075)),
    ("gemini-3.7-flash", ModelPricing(0.75, 3.75, 0.075)),
    ("gemini-3.6-flash", ModelPricing(0.75, 3.75, 0.075)),
    ("gemini-3.5-flash-lite", ModelPricing(0.3, 2.5, 0.03)),
    ("gemini-3.5-flash", ModelPricing(1.5, 9.0, 0.15)),
    ("gemini-3.1-flash-lite", ModelPricing(0.25, 1.5, 0.025)),
    ("gemini-3.1-pro", ModelPricing(2.0, 12.0, 0.2, tiers=(PricingTier(200_000, 4.0, 18.0, 0.4),))),
    ("gemini-3-flash", ModelPricing(0.5, 3.0, 0.05)),
    ("gemini-3-pro", ModelPricing(2.0, 12.0, 0.2, tiers=(PricingTier(200_000, 4.0, 18.0, 0.4),))),
    ("gemini-2.5-flash-lite", ModelPricing(0.1, 0.4, 0.01)),
    ("gemini-2.5-flash", ModelPricing(0.3, 2.5, 0.03)),
    (
        "gemini-2.5-pro",
        ModelPricing(1.25, 10.0, 0.125, tiers=(PricingTier(200_000, 2.5, 15.0, 0.25),)),
    ),
    ("gemini-flash-lite", ModelPricing(0.25, 1.5, 0.025)),
    ("gemini-flash", ModelPricing(1.5, 9.0, 0.15)),
    ("gemini-pro", ModelPricing(2.0, 12.0, 0.2, tiers=(PricingTier(200_000, 4.0, 18.0, 0.4),))),
    ("gemma-4-31b", ModelPricing(0.14, 0.4)),
    ("gemma-4-26b", ModelPricing(0.13, 0.4)),
    ("gemma-3-27b", ModelPricing(0.08, 0.16)),
    ("gemma-3-12b", ModelPricing(0.05, 0.15)),
    ("gemma-3-4b", ModelPricing(0.05, 0.1)),
    # xAI Grok
    ("grok-4.7", ModelPricing(2.0, 6.0, 0.5, tiers=(PricingTier(200_000, 4.0, 12.0, 1.0),))),
    ("grok-4.6", ModelPricing(2.0, 6.0, 0.5, tiers=(PricingTier(200_000, 4.0, 12.0, 1.0),))),
    ("grok-4.5", ModelPricing(2.0, 6.0, 0.3, tiers=(PricingTier(200_000, 4.0, 12.0, 0.6),))),
    ("grok-4.3", ModelPricing(1.25, 2.5, 0.2, tiers=(PricingTier(200_000, 2.5, 5.0, 0.4),))),
    ("grok-4", ModelPricing(3.0, 15.0, 0.75)),
    ("grok-3", ModelPricing(3.0, 15.0, 0.75)),
    # DeepSeek
    ("deepseek-v4.1-flash", ModelPricing(0.3, 1.2)),
    ("deepseek-v4-flash", ModelPricing(0.14, 0.28)),
    ("deepseek-v4-pro-0813", ModelPricing(1.32, 3.96)),
    ("deepseek-v4-pro", ModelPricing(0.435, 0.87, 0.003625)),
    ("deepseek-v3.2", ModelPricing(0.28, 0.4, 0.028)),
    ("deepseek-v3.1", ModelPricing(0.27, 1.0, 0.07)),
    ("deepseek-v3", ModelPricing(0.27, 1.1, 0.07)),
    ("deepseek-r1-0528", ModelPricing(3.0, 5.0)),
    ("deepseek-r1", ModelPricing(0.55, 2.19, 0.14)),
    ("deepseek-chat", ModelPricing(0.27, 1.1, 0.07)),
    ("deepseek-reasoner", ModelPricing(0.55, 2.19, 0.14)),
    # Alibaba Qwen
    ("qwen3.8-2.4t", ModelPricing(2.5, 6.25)),
    ("qwen3.8-27b", ModelPricing(0.4, 3.0)),
    ("qwen3.8", ModelPricing(2.5, 6.25)),
    ("qwen3.6-35b", ModelPricing(0.15, 0.95)),
    ("qwen3.6-27b", ModelPricing(0.47, 3.19)),
    ("qwen3.6", ModelPricing(0.47, 3.19)),
    ("qwen3.5-397b", ModelPricing(0.6, 3.6)),
    ("qwen3.5-122b", ModelPricing(0.4, 3.2)),
    ("qwen3.5-35b", ModelPricing(0.25, 2.0)),
    ("qwen3.5-27b", ModelPricing(0.3, 2.4)),
    ("qwen3.5-9b", ModelPricing(0.17, 0.25)),
    ("qwen3-coder-480b", ModelPricing(2.0, 2.0)),
    ("qwen3-coder-next", ModelPricing(0.2, 1.5)),
    ("qwen3-coder-30b", ModelPricing(0.07, 0.26)),
    ("qwen3-coder", ModelPricing(0.2, 1.5)),
    ("qwen3-next", ModelPricing(0.25, 1.0)),
    ("qwen3-vl-235b-a22b-thinking", ModelPricing(0.98, 3.95)),
    ("qwen3-vl-235b", ModelPricing(0.3, 1.5)),
    ("qwen3-vl-30b", ModelPricing(0.2, 0.7)),
    ("qwen3-235b-a22b-instruct", ModelPricing(0.855, 2.565)),
    ("qwen3-235b-a22b-thinking", ModelPricing(0.3, 3.0)),
    ("qwen3-235b", ModelPricing(0.2, 0.8)),
    ("qwen3-32b", ModelPricing(0.29, 0.59)),
    ("qwen3-30b-a3b-instruct", ModelPricing(0.09, 0.3)),
    ("qwen3-30b", ModelPricing(0.12, 0.5)),
    ("qwen3-8b", ModelPricing(0.07, 0.18)),
    ("qwen2.5-coder-32b", ModelPricing(0.06, 0.2)),
    # Moonshot Kimi
    ("kimi-k3.1-pro-highspeed", ModelPricing(4.0, 20.0, 0.2)),
    ("kimi-k3.1-pro", ModelPricing(2.0, 10.0, 0.2)),
    ("k3.1-pro-highspeed", ModelPricing(4.0, 20.0, 0.2)),
    ("k3.1-pro", ModelPricing(2.0, 10.0, 0.2)),
    ("kimi-k3", ModelPricing(3.0, 15.0, 0.3)),
    ("k3", ModelPricing(3.0, 15.0, 0.3)),
    ("kimi-for-coding-highspeed", ModelPricing(1.9, 8.0, 0.38)),
    ("kimi-for-coding", ModelPricing(0.95, 4.0, 0.19)),
    ("kimi-k2.7", ModelPricing(0.95, 4.0)),
    ("kimi-k2.6", ModelPricing(0.95, 4.0, 0.16)),
    ("kimi-k2.5", ModelPricing(0.6, 3.0, 0.1)),
    ("kimi-k2-instruct", ModelPricing(1.0, 3.0)),
    ("kimi-k2", ModelPricing(0.6, 2.5, 0.15)),
    # Z.ai GLM
    ("glm-5.3-flash", ModelPricing(0.15, 0.5, 0.03)),
    ("glm-5.3", ModelPricing(1.4, 4.4, 0.26)),
    ("glm-5.2", ModelPricing(1.4, 4.4, 0.26)),
    ("glm-5.1", ModelPricing(1.0, 3.2, 0.2)),
    ("glm-5-turbo", ModelPricing(1.2, 4.0, 0.24)),
    ("glm-5", ModelPricing(1.0, 3.2, 0.2)),
    ("glm-4.7", ModelPricing(0.6, 2.2, 0.11)),
    ("glm-4.6v", ModelPricing(0.3, 0.9)),
    ("glm-4.6", ModelPricing(0.55, 2.2)),
    ("glm-4.5-air", ModelPricing(0.13, 0.85)),
    ("glm-4.5v", ModelPricing(0.6, 1.8)),
    ("glm-4.5", ModelPricing(0.6, 2.2)),
    # MiniMax
    ("minimax-m3.1-flash", ModelPricing(0.15, 0.6, 0.015)),
    ("minimax-m3", ModelPricing(0.3, 1.2, 0.06, tiers=(PricingTier(512_000, 0.6, 2.4, 0.12),))),
    ("minimax-m2.7-highspeed", ModelPricing(0.6, 2.4, 0.06, 0.375)),
    ("minimax-m2.7", ModelPricing(0.3, 1.2, 0.06, 0.375)),
    ("minimax-m2.5", ModelPricing(0.3, 1.2, 0.03)),
    ("minimax-m2", ModelPricing(0.3, 1.2)),
    ("minimax-m1", ModelPricing(0.55, 2.2)),
    # Meta Llama
    ("llama-3.3-70b", ModelPricing(0.59, 0.79)),
    ("llama-3.2-3b", ModelPricing(0.0509, 0.335)),
    ("llama-3.2-1b", ModelPricing(0.027, 0.201)),
    ("llama-3.1-70b", ModelPricing(0.72, 0.72)),
    ("llama-3.1-8b", ModelPricing(0.06, 0.06)),
)
