// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

// Select the largest supported context window up to the ForeRSI target without altering Pi's user profile.
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { getAgentDir, type ExtensionAPI, type ExtensionContext } from "@earendil-works/pi-coding-agent";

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

/** Apply the workflow target to Pi's active model on startup, resume, and model changes. */
export async function applyContextWindow(pi: ExtensionAPI, context: ExtensionContext, target: unknown): Promise<void> {
  const model = context.model;
  if (!model || model.api === "pi-virtual" || typeof target !== "string") return;
  const requested = Number(target);
  if (!Number.isSafeInteger(requested) || requested <= 0) throw new Error("Expected a positive workflow context window.");
  if (context.modelRegistry.getError() || context.modelRegistry.getRegisteredProviderIds().includes(model.provider)) return;

  const settings = readProviderSettings(model.provider);
  if (settings?.models?.some(entry => entry.id === model.id) === true ||
      settings?.modelOverrides?.[model.id]?.contextWindow !== undefined) return;

  const capacity = resolveModelCapacity(model, context, settings?.baseUrl !== undefined);
  const window = Math.min(requested, capacity);
  if (window === model.contextWindow) return;

  // setModel selects a new session-local model and can reapply the user's default effort.
  // Keep the effort the scheduler or operator actually selected for this member.
  const effort = pi.getThinkingLevel();
  if (await pi.setModel({ ...model, contextWindow: window })) pi.setThinkingLevel(effort);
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

  if (capacity === 272_000 && model.provider === "openai" && model.api === "openai-responses" &&
      model.baseUrl === "https://api.openai.com/v1" && !context.modelRegistry.isUsingOAuth(model) &&
      (longContextOpenAIModels.has(model.id) || tiered)) {
    return 1_050_000;
  }
  if (capacity < 872_000 && model.provider === "openai-codex" && model.api === "openai-codex-responses" &&
      model.baseUrl === "https://chatgpt.com/backend-api" &&
      (longContextCodexModels.has(model.id) || (tiered && model.id !== "gpt-5.5"))) {
    return 872_000;
  }
  if (capacity === 272_000 && model.provider === "opencode" && model.api === "openai-responses" &&
      (longContextOpenAIModels.has(model.id) || tiered)) {
    return 1_050_000;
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
