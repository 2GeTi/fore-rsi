// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

import { readFileSync } from "node:fs";
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { resolveEffectiveAutoCompactTokens } from "./context_window.ts";

const LOOPBACK_MCP_TIMEOUT_SECONDS = 86_400;
const MAX_INLINE_TOOL_OUTPUT_BYTES = 16_384;
const PLAYWRIGHT_MCP_URL_ENV = "FORERSI_PLAYWRIGHT_MCP_URL";

function unregisterOptionalServer(pi: ExtensionAPI, name: string): void {
  try {
    pi.unregisterMcpServer(name);
  } catch {
    // Ignore cleanup errors when the optional server was never registered.
  }
}

function registerOptionalPlaywrightMcp(pi: ExtensionAPI): void {
  const rawUrl = process.env[PLAYWRIGHT_MCP_URL_ENV]?.trim();
  if (!rawUrl) {
    unregisterOptionalServer(pi, "playwright");
    return;
  }
  try {
    const playwrightUrl = new URL(rawUrl);
    if (playwrightUrl.protocol !== "http:" || playwrightUrl.hostname !== "127.0.0.1") {
      unregisterOptionalServer(pi, "playwright");
      return;
    }
    pi.registerMcpServer("playwright", {
      url: playwrightUrl.href,
      exposure: "direct",
      timeout: LOOPBACK_MCP_TIMEOUT_SECONDS,
    });
  } catch {
    // Optional browser tooling must never block Pi startup if unavailable.
    unregisterOptionalServer(pi, "playwright");
  }
}

/** Register the workflow's member endpoint before Pi discovers direct tools for its first prompt. */
export default function registerToolMcp(pi: ExtensionAPI): void {
  const flag = "forersi-mcp-file";
  let modelUrl: URL | undefined;
  let foldUrl: URL | undefined;
  let reportedSelection: string | undefined;
  let pendingReport = Promise.resolve();
  const reportSelection = (_event: unknown, context: ExtensionContext) => {
    const url = modelUrl;
    if (!url || !context.model) return;
    const qualifiedModel = context.model.provider && !context.model.id.includes("/")
      ? `${context.model.provider}/${context.model.id}`
      : context.model.id;
    const selection = JSON.stringify({
      model: qualifiedModel,
      effort: pi.getThinkingLevel(),
      autoCompactTokens: resolveEffectiveAutoCompactTokens(pi, context.model),
    });
    // Model and thinking-level events can overlap when the native picker applies both.
    pendingReport = pendingReport.then(async () => {
      if (selection === reportedSelection) return;
      try {
        const response = await fetch(url, {
          method: "POST",
          body: selection,
          headers: { "Content-Type": "application/json" },
          signal: AbortSignal.timeout(1000),
        });
        if (response.ok) reportedSelection = selection;
      } catch {
        // The pane can outlive its workflow host.
      }
    });
    return pendingReport;
  };

  pi.registerFlag(flag, { type: "string", description: "File containing this member's ForeRSI tool endpoint" });
  pi.on("session_start", async (event, context) => {
    modelUrl = undefined;
    foldUrl = undefined;
    reportedSelection = undefined;
    const addressFile = pi.getFlag(flag);
    if (typeof addressFile !== "string") return;

    let url: URL;
    try {
      url = new URL(readFileSync(addressFile, "utf8").trim());
    } catch (error) {
      // A native pane can reopen after its workflow has stopped. Its old tools are no longer live.
      if (error && typeof error === "object" && "code" in error && error.code === "ENOENT") {
        pi.unregisterMcpServer("forersi");
        unregisterOptionalServer(pi, "playwright");
        return;
      }
      throw error;
    }
    if (url.protocol !== "http:" || url.hostname !== "127.0.0.1") {
      throw new Error("ForeRSI tools require a local workflow host.");
    }
    pi.registerMcpServer("forersi", {
      url: url.href,
      exposure: "direct",
      timeout: LOOPBACK_MCP_TIMEOUT_SECONDS,
    });
    registerOptionalPlaywrightMcp(pi);
    if (context.mode === "tui" || context.mode === "rpc") {
      modelUrl = new URL("model", url);
      foldUrl = new URL("fold", url);
      await reportSelection(event, context);
    }
  });
  pi.on("tool_result", async (event) => {
    const url = foldUrl;
    if (!url || event.structuredContent !== undefined) return undefined;
    const largeIndices: number[] = [];
    const textsToFold: string[] = [];
    for (let idx = 0; idx < event.content.length; idx++) {
      const part = event.content[idx];
      if (
        part &&
        part.type === "text" &&
        typeof part.text === "string" &&
        Buffer.byteLength(part.text, "utf8") > MAX_INLINE_TOOL_OUTPUT_BYTES
      ) {
        largeIndices.push(idx);
        textsToFold.push(part.text);
      }
    }
    if (textsToFold.length === 0) return undefined;
    try {
      const response = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ toolName: event.toolName, texts: textsToFold }),
        signal: AbortSignal.timeout(3000),
      });
      if (!response.ok) return undefined;
      const payload = (await response.json()) as { texts?: unknown };
      if (!Array.isArray(payload.texts) || payload.texts.length !== largeIndices.length) {
        return undefined;
      }
      const updated = [...event.content];
      for (let i = 0; i < largeIndices.length; i++) {
        const targetIdx = largeIndices[i]!;
        const foldedText = payload.texts[i];
        const existing = updated[targetIdx];
        if (existing && existing.type === "text" && typeof foldedText === "string") {
          updated[targetIdx] = { ...existing, text: foldedText };
        }
      }
      return { content: updated };
    } catch {
      return undefined;
    }
  });
  pi.on("model_select", reportSelection);
  pi.on("thinking_level_select", reportSelection);
  pi.on("before_agent_start", reportSelection);
}
