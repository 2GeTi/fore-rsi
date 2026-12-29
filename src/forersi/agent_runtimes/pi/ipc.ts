// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

// Expose the interactive Pi session's state and message delivery through local IPC.
import { chmodSync, existsSync, readFileSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { createServer, type IncomingMessage, type Server, type ServerResponse } from "node:http";
import type { AddressInfo } from "node:net";
import { dirname } from "node:path";
import {
  getAgentDir,
  ProjectTrustStore,
  SettingsManager,
  type ExtensionAPI,
} from "@earendil-works/pi-coding-agent";
import configureContextWindow, { resolveEffectiveAutoCompactTokens } from "./context_window.ts";

type MessageDeliveryMode = "queue" | "steer";

type MessageRequest = {
  message: string;
  mode: MessageDeliveryMode;
};

type PreemptRequest = {
  message: string;
};

/** Serve state and message control for one Pi session. */
export default function serveIpc(pi: ExtensionAPI): void {
  const socketFlag = "forersi-ipc-socket";
  const portFlag = "forersi-ipc-port";
  const portFileFlag = "forersi-ipc-port-file";
  const tokenFileFlag = "forersi-ipc-token-file";
  pi.registerFlag(socketFlag, { type: "string", description: "Private IPC socket for this workflow member" });
  pi.registerFlag(portFlag, { type: "string", description: "Private IPC port for this workflow member" });
  pi.registerFlag(portFileFlag, { type: "string", description: "File where the bound IPC port is published" });
  pi.registerFlag(tokenFileFlag, { type: "string", description: "File containing this member's private IPC token" });
  configureContextWindow(pi);

  let server: Server | undefined;
  let editorWatchTimer: ReturnType<typeof setInterval> | undefined;
  let socketPath: string | undefined;
  let portFilePath: string | undefined;
  let settledSequence = 0;
  let aborted = false;
  let compacting = false;
  let completedStepAbort = false;
  let preemptSteerAbort = false;
  let lastEditorText = "";
  let lastEditorChangeUnixMs: number | null = null;
  const pendingPreemptMessages: string[] = [];
  let lastRunError: string | undefined;
  let settledError: string | undefined;
  let inputRequired: string | undefined;
  const inFlightTools = new Set<string>();
  const settledWaiters = new Map<ServerResponse, number>();

  // The interactive entry uses Pi's own prompt. Members without an operator skip
  // undecided project resources without recording a decision in the user's profile.
  pi.on("project_trust", ({ cwd }) => {
    if (process.env.FORERSI_PI_INTERACTIVE_ENTRY === "1") return { trusted: "undecided" };
    const agentDir = getAgentDir();
    if (new ProjectTrustStore(agentDir).get(cwd) !== null ||
        SettingsManager.create(cwd, agentDir, { projectTrusted: false }).getDefaultProjectTrust() !== "ask") {
      return { trusted: "undecided" };
    }
    return { trusted: "no" };
  });

  // Headers acknowledge a running turn. Long experiments have no execution deadline;
  // only a settled turn or a blocking native dialog completes the wait.
  function acknowledgeStart(response: ServerResponse): void {
    if (!response.headersSent) {
      response.writeHead(200, { "Content-Type": "application/json; charset=utf-8" });
      response.flushHeaders();
    }
  }

  function finishWait(response: ServerResponse, problem?: string): void {
    acknowledgeStart(response);
    response.end(
      JSON.stringify(
        problem === undefined
          ? { settled_seq: settledSequence, aborted, ...(settledError ? { error: settledError } : {}) }
          : { input_required: problem },
      ),
    );
  }

  function notifyWaiters(problem?: string): void {
    for (const [response, after] of settledWaiters) {
      if (problem === undefined && settledSequence <= after) continue;
      finishWait(response, problem);
      settledWaiters.delete(response);
    }
  }

  pi.on("agent_start", () => {
    lastRunError = undefined;
    completedStepAbort = false;
    inFlightTools.clear();
    for (const response of settledWaiters.keys()) acknowledgeStart(response);
  });
  pi.on("tool_execution_start", ({ toolCallId }) => { inFlightTools.add(toolCallId); });
  pi.on("tool_execution_end", ({ toolCallId }) => { inFlightTools.delete(toolCallId); });
  pi.on("message_end", ({ message }) => {
    if (message.role === "assistant") {
      lastRunError = message.stopReason === "error"
        ? (message.errorMessage || "Pi assistant request failed.")
        : undefined;
    }
  });
  pi.on("session_before_compact", () => {
    compacting = true;
  });
  pi.on("session_compact", () => {
    compacting = false;
  });
  pi.on("session_compact_failed", () => {
    compacting = false;
  });
  pi.on("agent_settled", (event) => {
    compacting = false;
    const wasCompletedStep = completedStepAbort;
    const wasPreemptSteer = preemptSteerAbort;
    completedStepAbort = false;
    preemptSteerAbort = false;
    inFlightTools.clear();
    if (wasPreemptSteer && pendingPreemptMessages.length > 0) {
      const nextPrompt = pendingPreemptMessages.splice(0).join("\n\n");
      aborted = false;
      lastRunError = undefined;
      pi.sendUserMessage(nextPrompt, { deliverAs: "followUp" });
      return;
    }
    settledSequence++;
    aborted = event.aborted && !wasCompletedStep && !wasPreemptSteer;
    settledError = lastRunError;
    notifyWaiters();
  });
  pi.on("ui_prompt_start", ({ kind, title }) => {
    inputRequired = `Pi requires terminal input (${kind}${title ? `: ${title}` : ""}).`;
    notifyWaiters(inputRequired);
  });
  pi.on("ui_prompt_end", () => { inputRequired = undefined; });

  pi.on("session_start", async (_event, context) => {
    compacting = false;
    if (context.mode !== "tui" && context.mode !== "rpc") return;
    const configuredSocket = pi.getFlag(socketFlag);
    const configuredPort = pi.getFlag(portFlag);
    const configuredPortFile = pi.getFlag(portFileFlag);
    const configuredTokenFile = pi.getFlag(tokenFileFlag);
    const port = typeof configuredPort === "string" ? Number.parseInt(configuredPort, 10) : undefined;
    if (
      typeof configuredTokenFile !== "string" ||
      (typeof configuredSocket !== "string" && !Number.isInteger(port) && typeof configuredPortFile !== "string")
    ) return;
    const configuredToken = readIpcToken(configuredTokenFile);
    if (!configuredToken) return;
    if (typeof configuredSocket === "string" && !existsSync(dirname(configuredSocket))) return;
    if (typeof configuredPortFile === "string" && !existsSync(dirname(configuredPortFile))) return;

    if (editorWatchTimer) {
      clearInterval(editorWatchTimer);
      editorWatchTimer = undefined;
    }
    if (server) {
      const prior = server;
      server = undefined;
      await new Promise<void>(resolve => prior.close(() => resolve()));
    }
    if (typeof configuredSocket === "string") {
      rmSync(configuredSocket, { force: true });
      socketPath = configuredSocket;
    }
    const readEditorText = (): string =>
      typeof context.ui?.getEditorText === "function" ? context.ui.getEditorText() : "";
    lastEditorText = readEditorText();
    const syncEditorChange = (): void => {
      const currentText = readEditorText();
      if (currentText !== lastEditorText) {
        lastEditorText = currentText;
        lastEditorChangeUnixMs = Date.now();
      }
    };
    if (process.env.FORERSI_PI_INTERACTIVE_ENTRY === "1") {
      editorWatchTimer = setInterval(syncEditorChange, 250);
      editorWatchTimer.unref();
    }
    const handleRequest = async (request: IncomingMessage, response: ServerResponse): Promise<void> => {
      if (request.headers.authorization !== `Bearer ${configuredToken}`) {
        response.writeHead(403).end();
        return;
      }
      if (request.method === "GET" && request.url === "/state") {
        syncEditorChange();
        sendJson(response, 200, {
          record_file: context.sessionManager.getSessionFile(),
          session_id: context.sessionManager.getSessionId(),
          auto_compact_tokens: context.model
            ? resolveEffectiveAutoCompactTokens(pi, context.model)
            : null,
          idle: context.isIdle(),
          compacting,
          active_tools: inFlightTools.size,
          last_editor_change_unix_ms: lastEditorChangeUnixMs,
        });
        return;
      }
      if (
        request.method === "GET" &&
        (request.url === "/settled" || request.url?.startsWith("/settled?"))
      ) {
        try {
          const after = Number(new URL(request.url, "http://pi").searchParams.get("after") ?? NaN);
          if (!Number.isSafeInteger(after) || after < 0 || after > settledSequence) {
            throw new Error("Invalid settle sequence for this session.");
          }
          if (settledSequence > after) {
            finishWait(response);
          } else if (inputRequired !== undefined) {
            finishWait(response, inputRequired);
          } else {
            settledWaiters.set(response, after);
            response.once("close", () => settledWaiters.delete(response));
            if (!context.isIdle()) acknowledgeStart(response);
          }
        } catch (error) {
          sendJson(response, 400, { error: String(error) });
        }
        return;
      }
      if (request.method === "POST" && request.url === "/complete-step") {
        if (compacting) {
          sendJson(response, 200, { aborted_in_place: false, compacting: true });
        } else if (!context.isIdle() && inFlightTools.size === 0) {
          completedStepAbort = true;
          context.abort();
          sendJson(response, 200, { aborted_in_place: true, compacting: false });
        } else {
          sendJson(response, 200, {
            aborted_in_place: false,
            compacting: false,
            active_tools: inFlightTools.size,
          });
        }
        return;
      }
      if (request.method === "POST" && request.url === "/preempt") {
        try {
          const { message } = await readPreemptRequest(request);
          if (inputRequired !== undefined) {
            sendJson(response, 409, { error: inputRequired });
            return;
          }
          if (!context.isIdle()) {
            pendingPreemptMessages.push(message);
            preemptSteerAbort = true;
            context.abort();
            sendJson(response, 202, { after: settledSequence, preempted: true });
          } else {
            const after = settledSequence;
            pi.sendUserMessage(message, { deliverAs: "followUp" });
            sendJson(response, 202, { after, preempted: false });
          }
        } catch (error) {
          sendJson(response, 400, { error: String(error) });
        }
        return;
      }
      if (request.method === "POST" && request.url === "/message") {
        try {
          const { message, mode } = await readMessageRequest(request);
          if (inputRequired !== undefined) {
            sendJson(response, 409, { error: inputRequired });
            return;
          }
          const after = settledSequence;
          pi.sendUserMessage(message, { deliverAs: mode === "queue" ? "followUp" : "steer" });
          sendJson(response, 202, { after });
        } catch (error) {
          sendJson(response, 400, { error: String(error) });
        }
        return;
      }
      response.writeHead(404).end();
    };
    const listener = createServer((request, response) => {
      void handleRequest(request, response).catch((error: unknown) => {
        if (response.headersSent) response.destroy();
        else sendJson(response, 500, { error: String(error) });
      });
    });
    server = listener;
    await new Promise<void>((resolve, reject) => {
      listener.once("error", reject);
      const listening = () => { listener.off("error", reject); resolve(); };
      if (typeof configuredSocket === "string") listener.listen(configuredSocket, listening);
      else listener.listen({ host: "127.0.0.1", port: Number.isInteger(port) ? port : 0 }, listening);
    });
    if (typeof configuredSocket === "string") {
      chmodSync(configuredSocket, 0o600);
    } else if (typeof configuredPortFile === "string") {
      const bound = listener.address() as AddressInfo | null;
      if (bound && typeof bound.port === "number" && bound.port > 0) {
        const tempPortFile = `${configuredPortFile}.${process.pid}.tmp`;
        try {
          writeFileSync(tempPortFile, `${bound.port}\n`, { encoding: "utf8", mode: 0o600 });
          renameSync(tempPortFile, configuredPortFile);
          portFilePath = configuredPortFile;
        } catch (error) {
          rmSync(tempPortFile, { force: true });
          throw error;
        }
      }
    }
  });

  pi.on("session_shutdown", () => {
    for (const response of settledWaiters.keys()) response.destroy();
    settledWaiters.clear();
    if (!server) return;
    server.close();
    server = undefined;
    if (socketPath) {
      rmSync(socketPath, { force: true });
      socketPath = undefined;
    }
    if (portFilePath) {
      rmSync(portFilePath, { force: true });
      portFilePath = undefined;
    }
  });
}

async function readMessageRequest(request: IncomingMessage): Promise<MessageRequest> {
  const chunks: Buffer[] = [];
  for await (const chunk of request) {
    chunks.push(typeof chunk === "string" ? Buffer.from(chunk) : chunk);
  }
  const value = JSON.parse(Buffer.concat(chunks).toString("utf8")) as Partial<MessageRequest>;
  if (
    typeof value.message !== "string" ||
    value.message.length === 0 ||
    (value.mode !== "queue" && value.mode !== "steer")
  ) {
    throw new Error("message requests require non-empty message and queue or steer mode");
  }
  return { message: value.message, mode: value.mode };
}

async function readPreemptRequest(request: IncomingMessage): Promise<PreemptRequest> {
  const chunks: Buffer[] = [];
  for await (const chunk of request) {
    chunks.push(typeof chunk === "string" ? Buffer.from(chunk) : chunk);
  }
  const value = JSON.parse(Buffer.concat(chunks).toString("utf8")) as Partial<PreemptRequest>;
  if (typeof value.message !== "string" || value.message.trim().length === 0) {
    throw new Error("preempt requests require a non-empty message");
  }
  return { message: value.message };
}

function readIpcToken(tokenFile: string): string | undefined {
  try {
    const token = readFileSync(tokenFile, "utf8").trim();
    return token.length > 0 ? token : undefined;
  } catch (error) {
    // A native pane reopened after its workflow stopped has no live IPC token file.
    if (error && typeof error === "object" && "code" in error && error.code === "ENOENT") {
      return undefined;
    }
    throw error;
  }
}

function sendJson(response: ServerResponse, status: number, value: object): void {
  response.writeHead(status, { "Content-Type": "application/json; charset=utf-8" });
  response.end(JSON.stringify(value));
}
