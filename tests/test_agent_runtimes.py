# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Contract tests for `agent_runtimes/`, loopback MCP tool routing, pricing, and fault classification."""

from __future__ import annotations

import json
import os
from inspect import signature

import pytest
from mcp.client.session import ClientSession
from mcp.client.streamable_http import streamable_http_client

from forersi.agent_runtimes import (
    AGENT_ENTRY_POINTS,
    canonical_harness_name,
    get_agent_runtime_class,
)
from forersi.agent_runtimes.antigravity.native_status import stage_agy_script
from forersi.agent_runtimes.antigravity.runtime import resolve_agy_model_args
from forersi.agent_runtimes.pricing import resolve_model_pricing
from forersi.agent_runtimes.tool_mcp import ToolMcpHost, create_tool_mcp, register_agent_tool
from forersi.agent_runtimes.usage import TokenUsage, format_token_count, format_usd
from forersi.workflow_runtimes.base_agent import (
    AgentNonRetryableTurnError,
    AgentQuotaExhaustedError,
    AgentTransientTurnError,
    ExpectedToolCalls,
    StepToolCalls,
    build_step_retry_prompt,
    classify_turn_error,
    first_recoverable_fault,
)

from .conftest import ForersiSandbox

__all__ = [
    "test_agent_runtime_entrypoints_and_agy_launcher_staging",
    "test_loopback_tool_mcp_host_publish_invoke_and_unpublish",
    "test_pricing_and_token_usage_formatting",
    "test_turn_error_classification_and_retry_prompt",
]


def test_agent_runtime_entrypoints_and_agy_launcher_staging() -> None:
    """Resolve all 4 native CLI harness adapters (`pi`, `codex`, `claude`, `agy`) and model args."""
    assert set(AGENT_ENTRY_POINTS) >= {"pi", "codex", "claude", "antigravity"}
    assert canonical_harness_name("agy") == "antigravity"
    for name in AGENT_ENTRY_POINTS:
        cls = get_agent_runtime_class(name)
        assert cls is not None

    assert resolve_agy_model_args("gemini-4-neon", "high") == ["--model", "gemini-4-neon-high"]
    if os.name != "nt":
        staged = stage_agy_script("agy_launch.py")
        assert staged.is_file()


def test_turn_error_classification_and_retry_prompt() -> None:
    """Distinguish quota exhaustion, transient rate/network blips, and non-retryable model/cancel faults."""
    quota_err, quota_delay = classify_turn_error(
        "explorers/explorer-1", RuntimeError("Error: credit balance is too low (HTTP 402)")
    )
    sub_err, sub_delay = classify_turn_error(
        "explorers/explorer-1",
        RuntimeError("Individual quota reached. Please upgrade your subscription"),
    )
    burst_err, burst_delay = classify_turn_error(
        "explorers/explorer-1", RuntimeError("429 quota exceeded: 60 requests/min")
    )
    port_err, port_delay = classify_turn_error(
        "explorers/explorer-1", ConnectionResetError("Connection reset on 127.0.0.1:42910")
    )
    cancel_err, cancel_delay = classify_turn_error(
        "global/coordinator", RuntimeError("Antigravity turn ended: USER_CANCELED.")
    )
    bad_model_err, _ = classify_turn_error(
        "explorers/explorer-1 (gemini-typo)",
        RuntimeError("models/gemini-typo is not found for API version v1beta"),
        model_verified=False,
    )
    verified_blip_err, _ = classify_turn_error(
        "explorers/explorer-1 (gemini-4-neon)",
        RuntimeError("models/gemini-4-neon is not found for API version v1beta"),
        model_verified=True,
    )
    bad_key_err, _ = classify_turn_error(
        "explorers/explorer-1", RuntimeError("Authentication error: API_KEY_INVALID")
    )

    assert isinstance(quota_err, AgentQuotaExhaustedError) and quota_delay == 0.0
    assert isinstance(sub_err, AgentQuotaExhaustedError) and sub_delay == 0.0
    assert isinstance(burst_err, AgentTransientTurnError) and burst_delay == 5.0
    assert isinstance(port_err, AgentTransientTurnError) and port_delay == 2.0
    assert isinstance(cancel_err, AgentNonRetryableTurnError) and cancel_delay == 0.0
    assert isinstance(bad_model_err, AgentNonRetryableTurnError)
    assert isinstance(verified_blip_err, AgentTransientTurnError)
    assert isinstance(bad_key_err, AgentQuotaExhaustedError)
    assert first_recoverable_fault(ExceptionGroup("subflows", [quota_err])) is quota_err

    expected = ExpectedToolCalls(step="parse_task", tools=frozenset({"submit_task"}))
    calls = StepToolCalls(expected, attempt_number=1, tool_errors=[("submit_task", "missing goal")])
    retry_prompt = build_step_retry_prompt(expected, calls)
    assert "missing goal" in retry_prompt
    assert "Do not repeat" in retry_prompt


@pytest.mark.asyncio
async def test_loopback_tool_mcp_host_publish_invoke_and_unpublish(
    isolated_forersi_sandbox: ForersiSandbox,
) -> None:
    """Bind dependencies out of MCP schemas, serve over `127.0.0.1`, invoke tools, and unmount cleanly."""
    recorded: list[tuple[str, int]] = []

    async def record_score(
        label: str,
        score: int,
        *,
        secret_store: list[tuple[str, int]],
    ) -> dict[str, object]:
        """Record one benchmark score."""
        secret_store.append((label, score))
        return {"ok": True, "count": len(secret_store)}

    bound_tool = register_agent_tool(record_score, secret_store=recorded)
    assert "secret_store" not in signature(bound_tool).parameters

    mcp_server = create_tool_mcp([bound_tool])
    addr_file = isolated_forersi_sandbox.root / "agent.mcp-url"
    host = ToolMcpHost()

    async with host.serve():
        url = await host.publish(mcp_server, address_file=addr_file)
        assert url.startswith("http://127.0.0.1:")
        assert addr_file.read_text(encoding="utf-8") == url

        async with (
            streamable_http_client(url) as (read_stream, write_stream),
            ClientSession(read_stream, write_stream) as client,
        ):
            await client.initialize()
            listed = await client.list_tools()
            tool_names = [t.name for t in listed.tools]
            assert tool_names == ["record_score"]
            tool_schema = getattr(listed.tools[0], "input_schema", None) or getattr(
                listed.tools[0], "inputSchema", {}
            )
            assert "secret_store" not in json.dumps(tool_schema)

            res = await client.call_tool("record_score", {"label": "node-1", "score": 42})
            assert bool(getattr(res, "is_error", getattr(res, "isError", False))) is False
            assert recorded == [("node-1", 42)]

        await host.unpublish(mcp_server)
        addr_file.unlink(missing_ok=True)
        assert not addr_file.exists()


def test_pricing_and_token_usage_formatting() -> None:
    """Resolve flagship model pricing entries and format compact token and USD strings."""
    gpt_price = resolve_model_pricing("gpt-5.4")
    claude_price = resolve_model_pricing("claude-sonnet-4-6")
    assert gpt_price is not None and gpt_price.input > 0
    assert claude_price is not None and claude_price.output > 0

    usage = TokenUsage(input_tokens=1_500_000, output_tokens=25_000, cost_usd=4.25)
    assert usage.total_tokens == 1_525_000
    assert "1.5" in format_token_count(usage.input_tokens)
    assert format_usd(usage.cost_usd) == "$4.25"
