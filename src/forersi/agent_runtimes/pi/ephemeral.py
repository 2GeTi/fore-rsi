# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Live `pi -p --mode json` per-message usage and error accumulator."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field

from forersi.agent_runtimes.ephemeral import EphemeralSubagentResult
from forersi.agent_runtimes.usage.pricing import (
    ModelPricing,
    estimate_call_cost,
    int_field,
)

__all__ = [
    "PiEphemeralStreamAccumulator",
]


@dataclass
class PiEphemeralStreamAccumulator:
    """Fold live `pi -p --mode json` JSONL records per completed message (`message_end`).

    Pi's JSON event stream emits `message_start`, delta `message_update` frames, one authoritative
    `message_end` carrying the completed `AssistantMessage` (`usage` and `stopReason`) before tool
    execution, and a closing `turn_end` repeating that `AssistantMessage` alongside `toolResults`.
    Counting `message_end` (plus persisted `message` records and `compaction_end` usage) prices
    each completed assistant round once and stops the subprocess tree immediately when cumulative
    estimated USD spend crosses `max_cost_usd`.
    """

    fallback_model: str | None = None
    max_cost_usd: float | None = None
    pricing_overrides: Mapping[str, ModelPricing] | None = None

    detected_model: str | None = field(init=False)
    texts: list[str] = field(default_factory=list, init=False)
    last_error: str = field(default="", init=False)
    input_tokens: int = field(default=0, init=False)
    cache_read_tokens: int = field(default=0, init=False)
    cache_write_tokens: int = field(default=0, init=False)
    output_tokens: int = field(default=0, init=False)
    provider_cost_sum: float = field(default=0.0, init=False)
    missing_provider_cost: bool = field(default=False, init=False)
    accumulated_cost_usd: float = field(default=0.0, init=False)
    completed_rounds: int = field(default=0, init=False)
    saw_json: bool = field(default=False, init=False)
    is_priced: bool = field(default=True, init=False)
    unpriced_model: str | None = field(default=None, init=False)
    budget_exceeded: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        """Seed `detected_model` from the caller-requested `fallback_model`."""
        self.detected_model = self.fallback_model

    def observe_line(self, raw_line: str) -> bool:
        """Process one stdout line and return `True` if `max_cost_usd` requires immediate stop."""
        stripped = raw_line.strip()
        if not stripped or not stripped.startswith("{"):
            return False
        try:
            record = json.loads(stripped)
        except json.JSONDecodeError:
            return False
        if not isinstance(record, dict):
            return False
        self.saw_json = True
        event_type = record.get("type")

        if event_type in ("message_end", "message"):
            msg = record.get("message")
            if isinstance(msg, dict) and msg.get("role") == "assistant":
                raw_model = msg.get("model")
                if isinstance(raw_model, str) and raw_model:
                    prov = msg.get("provider")
                    self.detected_model = (
                        f"{prov}/{raw_model}"
                        if isinstance(prov, str) and prov and "/" not in raw_model
                        else raw_model
                    )
                content = msg.get("content")
                if isinstance(content, str) and content.strip():
                    self.texts.append(content.strip())
                elif isinstance(content, list):
                    chunks = [
                        str(part.get("text") or "").strip()
                        for part in content
                        if isinstance(part, dict) and part.get("type") == "text"
                    ]
                    if any(chunks):
                        self.texts.append("\n".join(c for c in chunks if c))
                stop_reason = msg.get("stopReason")
                if stop_reason in ("error", "aborted"):
                    raw_err = msg.get("errorMessage")
                    self.last_error = (
                        raw_err.strip()
                        if isinstance(raw_err, str) and raw_err.strip()
                        else f"Pi request {stop_reason}"
                    )
                elif stop_reason != "pending":
                    self.last_error = ""
                    self.completed_rounds += 1
                if isinstance(usage := msg.get("usage"), dict):
                    self.fold_usage(usage)
        elif (
            event_type == "compaction_end"
            and isinstance(comp_res := record.get("result"), dict)
            and isinstance(comp_usage := comp_res.get("usage"), dict)
        ):
            self.fold_usage(comp_usage)

        if self.max_cost_usd is not None:
            if self.unpriced_model is not None:
                return True
            if self.accumulated_cost_usd > self.max_cost_usd:
                self.budget_exceeded = True
                return True
        return False

    def fold_usage(self, usage: Mapping[str, object]) -> None:
        """Accumulate token counts and per-call USD cost from one completed Pi `usage` object."""
        msg_in = max(0, int_field(usage, "input"))
        msg_cr = max(0, int_field(usage, "cacheRead"))
        msg_cw = max(0, int_field(usage, "cacheWrite"))
        msg_out = max(0, int_field(usage, "output"))
        msg_provider_cost: float | None = None
        if isinstance(cost_obj := usage.get("cost"), dict) and isinstance(
            cost_obj.get("total"), (int, float)
        ):
            raw_total = float(cost_obj["total"])
            if raw_total > 0.0:
                msg_provider_cost = raw_total

        self.input_tokens += msg_in
        self.cache_read_tokens += msg_cr
        self.cache_write_tokens += msg_cw
        self.output_tokens += msg_out
        msg_tokens = msg_in + msg_cr + msg_cw + msg_out
        if msg_provider_cost is not None:
            self.provider_cost_sum += msg_provider_cost
        elif msg_tokens > 0:
            self.missing_provider_cost = True

        call_cost, call_priced = estimate_call_cost(
            self.detected_model,
            input_tokens=msg_in,
            cache_read_tokens=msg_cr,
            cache_write_tokens=msg_cw,
            output_tokens=msg_out,
            provider_cost_usd=msg_provider_cost,
            custom_pricing=self.pricing_overrides,
        )
        self.accumulated_cost_usd += call_cost
        if not call_priced and (msg_in + msg_cr + msg_cw + msg_out) > 0:
            self.is_priced = False
            self.unpriced_model = self.detected_model or "unknown"

    def build_result(self, raw_stdout: str = "") -> EphemeralSubagentResult:
        """Materialize the normalized `EphemeralSubagentResult` from observed JSONL events."""
        final_output = (
            self.texts[-1] if self.texts else ("" if self.saw_json else raw_stdout.strip())
        )
        provider_cost = (
            self.provider_cost_sum
            if (self.provider_cost_sum > 0.0 and not self.missing_provider_cost)
            else None
        )
        return EphemeralSubagentResult(
            harness="pi",
            model=self.detected_model,
            output=final_output,
            input_tokens=self.input_tokens,
            cache_read_tokens=self.cache_read_tokens,
            cache_write_tokens=self.cache_write_tokens,
            output_tokens=self.output_tokens,
            provider_cost_usd=provider_cost,
            completed_rounds=self.completed_rounds,
            budget_exceeded=self.budget_exceeded,
            accumulated_cost_usd=self.accumulated_cost_usd if self.saw_json else None,
            is_priced=self.is_priced,
        )
