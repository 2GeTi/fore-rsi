// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

import { readFileSync } from "node:fs";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

/** Register the workflow's member endpoint before Pi discovers direct tools for its first prompt. */
export default function registerToolMcp(pi: ExtensionAPI): void {
  const flag = "fore-rsi-mcp-file";
  pi.registerFlag(flag, { type: "string", description: "File containing this member's ForeRSI tool endpoint" });
  pi.on("session_start", () => {
    const addressFile = pi.getFlag(flag);
    if (typeof addressFile !== "string") return;

    let url: URL;
    try {
      url = new URL(readFileSync(addressFile, "utf8").trim());
    } catch (error) {
      // A native pane can reopen after its workflow has stopped. Its old tools are no longer live.
      if (error && typeof error === "object" && "code" in error && error.code === "ENOENT") {
        pi.unregisterMcpServer("fore_rsi");
        return;
      }
      throw error;
    }
    if (url.protocol !== "http:" || url.hostname !== "127.0.0.1") {
      throw new Error("ForeRSI tools require a local workflow host.");
    }
    pi.registerMcpServer("fore_rsi", { url: url.href, exposure: "direct" });
  });
}
