// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

import { readFileSync } from "node:fs";
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { resolveEffectiveAutoCompactTokens } from "./context_window.ts";

const LOOPBACK_MCP_TIMEOUT_SECONDS = 86_400;

/** Register the workflow's member endpoint before Pi discovers direct tools for its first prompt. */
export default function registerToolMcp(pi: ExtensionAPI): void {
  const flag = "forersi-mcp-file";
  let modelUrl: URL | undefined;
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
    if (context.mode === "tui" || context.mode === "rpc") {
      modelUrl = new URL("model", url);
      await reportSelection(event, context);
    }
  });
  pi.on("model_select", reportSelection);
  pi.on("thinking_level_select", reportSelection);
  pi.on("before_agent_start", reportSelection);
}
