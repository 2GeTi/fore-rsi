# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Known-model physical context-window capacities and auto-compaction trigger resolution."""

import re

from forersi.config import AgentConfig

DEFAULT_NEAR_LIMIT_RESERVE_TOKENS = 16_384

BEDROCK_REGION_PREFIX_RE = re.compile(r"^(?:global|us-gov|us|eu|apac|ap|au|ca|in|jp|sa)\.")
CLAUDE_DOT_VERSION_RE = re.compile(r"^(claude-(?:opus|sonnet|haiku|fable|mythos)-\d+)\.(\d+)")
DATE_OR_BEDROCK_SUFFIX_RE = re.compile(r"(?:@|-)\d{8}(?:-v\d+)?$")
CLAUDE_BEDROCK_REV_RE = re.compile(r"^(claude-.+)-v\d+$")

# Ordered most-specific prefix first within each model family.
MODEL_CONTEXT_CAPACITIES: tuple[tuple[str, int], ...] = (
    # OpenAI
    ("gpt-4.1", 1_047_576),
    ("gpt-5.3-codex-spark", 128_000),
    ("gpt-5-chat", 128_000),
    ("gpt-5.4-mini", 400_000),
    ("gpt-5.4-nano", 400_000),
    ("gpt-5.6-cyber", 400_000),
    ("gpt-daybreak-red", 372_000),
    ("gpt-daybreak-blue", 1_050_000),
    ("gpt-5.4", 1_050_000),
    ("gpt-5.5", 1_050_000),
    ("gpt-5.6", 1_050_000),
    ("gpt-6", 1_050_000),
    ("gpt-5", 400_000),
    ("chat-latest", 400_000),
    ("o1", 200_000),
    ("o3", 200_000),
    ("o4", 200_000),
    ("codex-mini", 200_000),
    ("gpt-oss", 131_072),
    ("gpt-4o", 128_000),
    ("gpt-4-turbo", 128_000),
    ("gpt-4-32k", 32_768),
    ("gpt-4", 8_192),
    # Anthropic Claude
    ("claude-fable", 1_000_000),
    ("fable", 1_000_000),
    ("claude-mythos", 1_000_000),
    ("claude-opus-5", 1_000_000),
    ("claude-opus-4-8", 1_000_000),
    ("claude-opus-4-7", 1_000_000),
    ("claude-opus-4-6", 1_000_000),
    ("claude-sonnet-5", 1_000_000),
    ("claude-sonnet-4-6", 1_000_000),
    ("claude-sonnet-4-5", 1_000_000),
    ("claude-haiku-5", 1_000_000),
    ("claude-opus-4", 200_000),
    ("claude-sonnet-4", 200_000),
    ("claude-haiku-4", 200_000),
    ("claude-3", 200_000),
    # Google Gemini & Gemma
    ("gemini-2.5-computer-use", 128_000),
    ("gemini-robotics", 131_072),
    ("gemini-3-pro-image", 65_536),
    ("gemini-2.5", 1_048_576),
    ("gemini-3", 1_048_576),
    ("gemini-4", 1_048_576),
    ("gemini-helium", 1_048_576),
    ("gemini-pro", 1_048_576),
    ("gemini-flash", 1_048_576),
    ("gemma-4", 262_144),
    ("gemma-3", 131_072),
    # xAI Grok
    ("grok-4.20", 2_000_000),
    ("grok-4.3", 1_000_000),
    ("grok-4.5", 500_000),
    ("grok-4.6", 500_000),
    ("grok-4.7", 500_000),
    ("grok-3", 256_000),
    ("grok-4", 256_000),
    ("grok-code", 256_000),
    ("grok-build", 256_000),
    # DeepSeek
    ("deepseek-v4", 1_000_000),
    ("deepseek-flash", 1_000_000),
    ("deepseek-v3-0324", 163_840),
    ("deepseek-v3.2", 163_840),
    ("deepseek-v3.1", 131_072),
    ("deepseek-v3", 64_000),
    ("deepseek-r1-0528", 163_840),
    ("deepseek-r1", 64_000),
    ("deepseek-chat", 128_000),
    ("deepseek-reasoner", 128_000),
    # Alibaba Qwen
    ("qwen4", 1_000_000),
    ("qwen3.6", 1_000_000),
    ("qwen3.7", 1_000_000),
    ("qwen3.8", 1_000_000),
    ("qwen-max-latest", 1_000_000),
    ("qwen-plus-latest", 1_000_000),
    ("qwen3-coder", 262_144),
    ("qwen3-next", 262_144),
    ("qwen3.5", 262_144),
    ("qwen3-235b-a22b-instruct-2507", 262_144),
    ("qwen3-235b-a22b-thinking-2507", 262_144),
    ("qwen3-30b-a3b-instruct-2507", 262_144),
    ("qwen2.5", 131_072),
    ("qwen3-32b", 131_072),
    ("qwen3", 40_960),
    # Moonshot Kimi
    ("kimi-k3-256k", 262_144),
    ("k3-256k", 262_144),
    ("kimi-for-coding-highspeed", 262_144),
    ("kimi-k3", 1_048_576),
    ("k3", 1_048_576),
    ("kimi-for-coding", 1_048_576),
    ("kimi-k2.5", 262_144),
    ("kimi-k2.6", 262_144),
    ("kimi-k2.7", 262_144),
    ("kimi-k2-thinking", 262_144),
    ("kimi-k2-instruct-0905", 262_144),
    ("kimi-k2", 131_072),
    ("moonshot-v1-128k", 131_072),
    # Z.ai GLM
    ("glm-5.2", 1_000_000),
    ("glm-5.3", 1_000_000),
    ("glm-5.4", 1_000_000),
    ("glm-5", 200_000),
    ("glm-4.7", 204_800),
    ("glm-4.6", 200_000),
    ("glm-4.5", 131_072),
    # MiniMax
    ("minimax-m4", 1_000_000),
    ("minimax-m3", 1_000_000),
    ("minimax-m1", 1_000_000),
    ("minimax-m2.5", 196_608),
    ("minimax-m2", 204_800),
    # Meta Llama & Muse
    ("muse-ember", 1_048_576),
    ("muse-spark", 1_048_576),
    ("muse-wonder", 1_048_576),
    ("llama-4-maverick", 1_000_000),
    ("llama-4-scout", 1_048_576),
    ("llama-4", 131_072),
    ("llama-3.3", 131_072),
    ("llama-3.1", 131_072),
    # Mistral, Xiaomi MiMo, and StepFun
    ("mistral-large-4", 1_048_576),
    ("mimo-v2.6", 1_048_576),
    ("step-5", 1_000_000),
)

__all__ = [
    "DEFAULT_NEAR_LIMIT_RESERVE_TOKENS",
    "infer_model_context_capacity",
    "normalize_model_slug",
    "resolve_auto_compact_tokens",
]


def resolve_auto_compact_tokens(
    model: str | None,
    *,
    target: int = AgentConfig.AUTO_COMPACT_TOKENS,
    reserve_tokens: int = DEFAULT_NEAR_LIMIT_RESERVE_TOKENS,
) -> int:
    """Return the token count at which `model` begins auto-compaction.

    Models whose physical window accommodates `target + reserve_tokens` compact at `target`
    (`512,000` by default); smaller-context models compact near their physical ceiling
    (`capacity - min(reserve_tokens, capacity // 5)`).
    """
    capacity = infer_model_context_capacity(model)
    if capacity is None or capacity >= target + reserve_tokens:
        return max(1, target)
    headroom = min(max(0, reserve_tokens), capacity // 5)
    return max(1, min(target, capacity - headroom))


def infer_model_context_capacity(model: str | None) -> int | None:
    """Return the physical maximum context window in tokens for `model`, or `None` if unrecognized.

    Normalizes provider/region prefixes (`openai/gpt-5.4`, `global.anthropic.claude-opus-5-5`),
    `:thinking` / `:batch` suffixes, `[1m]` tags, and release-date suffixes before matching
    `MODEL_CONTEXT_CAPACITIES`.
    """
    slug = normalize_model_slug(model)
    if not slug:
        return None
    for prefix, capacity in MODEL_CONTEXT_CAPACITIES:
        if slug == prefix or slug.startswith((f"{prefix}-", f"{prefix}.")):
            return capacity
    return None


def normalize_model_slug(model: str | None) -> str:
    """Strip provider/region prefixes, `[1m]`, `:variant`, and date suffixes from `model`."""
    if not model:
        return ""
    slug = model.strip().lower()
    if slug.endswith("[1m]"):
        slug = slug[:-4].strip()
    if "/" in slug:
        slug = slug.rsplit("/", 1)[-1]
    slug = BEDROCK_REGION_PREFIX_RE.sub("", slug)
    for vendor in (
        "anthropic.",
        "openai.",
        "google.",
        "meta.",
        "deepseek.",
        "qwen.",
        "moonshotai.",
        "moonshot.",
        "amazon.",
        "minimax.",
        "mistral.",
        "nvidia.",
        "xai.",
        "zai.",
    ):
        if slug.startswith(vendor):
            slug = slug[len(vendor) :]
            break
    if ":" in slug:
        slug = slug.split(":", 1)[0]
    slug = DATE_OR_BEDROCK_SUFFIX_RE.sub("", slug)
    slug = CLAUDE_BEDROCK_REV_RE.sub(r"\1", slug)
    return CLAUDE_DOT_VERSION_RE.sub(r"\1-\2", slug)
