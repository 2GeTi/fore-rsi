// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

// Configure Pi's session model window so native auto-compaction triggers at the ForeRSI token target.
import { existsSync, readFileSync, realpathSync } from "node:fs";
import { dirname, isAbsolute, join, relative, resolve } from "node:path";
import {
  DEFAULT_COMPACTION_SETTINGS,
  getAgentDir,
  type ExtensionAPI,
  type ExtensionContext,
} from "@earendil-works/pi-coding-agent";

// OpenAI API models publishing 1,050,000 tokens where Pi's catalog records the 272K pricing-tier boundary.
const longContextOpenAIModels = new Set([
  "gpt-5.4", "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra",
  "gpt-6-astra", "gpt-6-luna", "gpt-6-sol", "gpt-6.1-sol", "gpt-6.1-terra",
  "gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.3-astra",
]);

// ChatGPT Codex subscription models publishing 872,000 max input context on chatgpt.com/backend-api.
const longContextCodexModels = new Set([
  "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra",
  "gpt-6-astra", "gpt-6-luna", "gpt-6-sol", "gpt-6.1-sol", "gpt-6.1-terra",
  "gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.3-astra",
]);

type ModelSettings = {
  baseUrl?: string;
  models?: { id: string }[];
  modelOverrides?: Record<string, { contextWindow?: number }>;
};

const compactTokensFlag = "forersi-auto-compact-tokens";
const contextScopeRootEnv = "FORERSI_CONTEXT_SCOPE_ROOT";

/** Canonicalize `targetPath` on disk, falling back to `resolve()` when absent. */
function canonicalizeDirectory(targetPath: string): string {
  const resolved = resolve(targetPath);
  try {
    return realpathSync.native(resolved);
  } catch {
    return resolved;
  }
}

/** Return `true` when `candidateDir` is equal to or nested under `rootDir`. */
function isDirectoryWithin(candidateDir: string, rootDir: string): boolean {
  const left = process.platform === "win32" ? rootDir.toLowerCase() : rootDir;
  const right = process.platform === "win32" ? candidateDir.toLowerCase() : candidateDir;
  const rel = relative(left, right);
  return rel === "" || (!rel.startsWith("..") && !isAbsolute(rel));
}

/** Filter out ancestor `AGENTS.md` / `CLAUDE.md` files located outside `FORERSI_CONTEXT_SCOPE_ROOT`. */
function filterScopedContextFiles(
  contextFiles: Array<{ path: string; content: string }> | undefined,
): void {
  if (!Array.isArray(contextFiles) || contextFiles.length === 0) return;
  const rawScopeRoot = process.env[contextScopeRootEnv]?.trim();
  if (!rawScopeRoot) return;
  const scopeRoot = canonicalizeDirectory(rawScopeRoot);
  const globalAgentDir = canonicalizeDirectory(getAgentDir());
  const filtered = contextFiles.filter(entry => {
    if (!entry || typeof entry.path !== "string" || !entry.path) return false;
    const entryDir = canonicalizeDirectory(dirname(entry.path));
    return isDirectoryWithin(entryDir, scopeRoot) || isDirectoryWithin(entryDir, globalAgentDir);
  });
  if (filtered.length !== contextFiles.length) {
    contextFiles.splice(0, contextFiles.length, ...filtered);
  }
}

/** Register ForeRSI's compaction-threshold flag, ancestor context filter, and model-window hooks on `pi`. */
export default function configureContextWindow(pi: ExtensionAPI): void {
  pi.registerFlag(compactTokensFlag, {
    type: "string",
    description: "Workflow auto-compaction trigger threshold in tokens",
  });
  const selectWindow = (_event: unknown, context: ExtensionContext) =>
    applyContextWindow(pi, context, pi.getFlag(compactTokensFlag));
  pi.on("session_start", selectWindow);
  pi.on("model_select", selectWindow);
  // A session opened before login can acquire its model only when its first turn starts.
  pi.on("before_agent_start", async (event, context) => {
    filterScopedContextFiles(event.systemPromptOptions?.contextFiles);
    await selectWindow(event, context);
  });
}

/** Set `model.contextWindow` to `min(capacity, target + reserveTokens)` on startup, resume, and model changes. */
export async function applyContextWindow(pi: ExtensionAPI, context: ExtensionContext, target: unknown): Promise<void> {
  const model = context.model;
  if (!model || model.api === "pi-virtual" || typeof target !== "string") return;
  const requested = Number(target);
  if (!Number.isSafeInteger(requested) || requested <= 0) {
    throw new Error("Expected a positive workflow auto-compaction token threshold.");
  }
  if (context.modelRegistry.getError() || context.modelRegistry.getRegisteredProviderIds().includes(model.provider)) return;

  const settings = readProviderSettings(model.provider);
  if (settings?.models?.some(entry => entry.id === model.id) === true ||
      settings?.modelOverrides?.[model.id]?.contextWindow !== undefined) return;

  const capacity = resolveModelCapacity(model, context, settings?.baseUrl !== undefined);
  const window = Math.min(capacity, requested + resolveReserveTokens(pi, model));
  if (window === model.contextWindow) return;

  // setModel selects a new session-local model and can reapply the user's default effort.
  // Keep the effort the scheduler or operator actually selected for this member.
  const effort = pi.getThinkingLevel();
  if (await pi.setModel({ ...model, contextWindow: window })) pi.setThinkingLevel(effort);
}

/** Return Pi's effective native auto-compaction trigger threshold (`contextWindow - reserveTokens`). */
export function resolveEffectiveAutoCompactTokens(
  pi: ExtensionAPI,
  model: NonNullable<ExtensionContext["model"]>,
): number {
  return Math.max(1, model.contextWindow - resolveReserveTokens(pi, model));
}

/** Return Pi's effective `compaction.reserveTokens` for `model` (`shouldCompact` triggers at `window - reserve`). */
function resolveReserveTokens(
  pi: ExtensionAPI,
  model: NonNullable<ExtensionContext["model"]>,
): number {
  const compaction = pi.getSettings().compaction;
  const override = compaction?.modelOverrides?.[`${model.provider}/${model.id}`]?.reserveTokens;
  if (typeof override === "number" && Number.isFinite(override) && override >= 0) return override;
  const globalReserve = compaction?.reserveTokens;
  if (typeof globalReserve === "number" && Number.isFinite(globalReserve) && globalReserve >= 0) {
    return globalReserve;
  }
  return DEFAULT_COMPACTION_SETTINGS.reserveTokens;
}

/** Resolve the physical maximum context window for `model` before clamping to the workflow target. */
function resolveModelCapacity(
  model: NonNullable<ExtensionContext["model"]>,
  context: ExtensionContext,
  customEndpoint: boolean,
): number {
  const capacity = model.contextWindow;
  if (customEndpoint) return capacity;
  const tiered = hasPricingTierAtOrAboveWindow(model);

  if (capacity === 272_000 && (
      (model.provider === "openai" && model.api === "openai-responses" &&
       model.baseUrl === "https://api.openai.com/v1" && !context.modelRegistry.isUsingOAuth(model)) ||
      (model.provider === "azure" && model.api === "azure-openai-responses") ||
      (model.provider === "opencode" && model.api === "openai-responses") ||
      (model.provider === "radius" && model.api === "pi-messages")
    ) && (longContextOpenAIModels.has(model.id) || tiered)) {
    return 1_050_000;
  }
  if (capacity < 872_000 && model.provider === "openai-codex" && model.api === "openai-codex-responses" &&
      model.baseUrl === "https://chatgpt.com/backend-api" &&
      (longContextCodexModels.has(model.id) || (tiered && model.id !== "gpt-5.5"))) {
    return 872_000;
  }
  return capacity;
}

/** Return whether the model's pricing tiers prove its physical limit exceeds its catalog `contextWindow`. */
function hasPricingTierAtOrAboveWindow(model: NonNullable<ExtensionContext["model"]>): boolean {
  const tiers = (model.cost as { tiers?: { inputTokensAbove?: number }[] } | undefined)?.tiers;
  return Array.isArray(tiers) && tiers.some(
    tier => typeof tier.inputTokensAbove === "number" && tier.inputTokensAbove >= model.contextWindow,
  );
}

/** Read provider-level overrides from the operator's `models.json` if present. */
function readProviderSettings(provider: string): ModelSettings | undefined {
  const path = join(getAgentDir(), "models.json");
  if (!existsSync(path)) return undefined;
  try {
    // Pi accepts a UTF-8 BOM and JSON comments. Quoted strings (including URLs) must remain intact.
    const json = readFileSync(path, "utf8").replace(/^\uFEFF/, "").replace(
      /"(?:\\.|[^"\\])*"|\/\/[^\r\n]*|\/\*[\s\S]*?\*\//g, token => token.startsWith("/") ? " " : token,
    );
    return JSON.parse(json).providers?.[provider];
  } catch {
    return undefined;
  }
}
