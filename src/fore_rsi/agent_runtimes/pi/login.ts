// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

// Present Pi's native provider and authentication-method selector before starting a session.
import { writeFileSync } from "node:fs";
import {
  OAuthSelectorComponent,
  type ExtensionAPI,
  type ExtensionContext,
} from "@earendil-works/pi-coding-agent";

const PREFERRED_PROVIDERS = ["radius", "openrouter"];

type ProviderChoice = {
  id: string;
  name: string;
  authType: "oauth" | "api_key";
  subscription?: boolean;
};

/** Let the operator choose a Pi login provider using Pi's native TUI selector, then exit. */
export default function selectPiLogin(pi: ExtensionAPI): void {
  const outputFlag = "fore-rsi-login-output";
  const providerFlag = "fore-rsi-login-provider";
  pi.registerFlag(outputFlag, { type: "string", description: "Destination for the selected Pi login target" });
  pi.registerFlag(providerFlag, { type: "string", description: "Optional provider preselected by --model" });

  pi.on("session_start", async (_event, context) => {
    if (context.mode !== "tui") return;
    const outputPath = pi.getFlag(outputFlag);
    if (typeof outputPath !== "string" || !outputPath) {
      context.shutdown();
      return;
    }
    const requestedProvider = pi.getFlag(providerFlag);
    const allOptions = collectLoginProviders(
      context,
      typeof requestedProvider === "string" && requestedProvider ? requestedProvider : undefined,
    );
    try {
      if (allOptions.length === 0) return;
      if (allOptions.length === 1) {
        const [only] = allOptions;
        writeFileSync(outputPath, JSON.stringify({ provider: only.id, api_key: only.authType === "api_key" }), { mode: 0o600 });
        return;
      }

      const subscriptionLabel = "Sign in with an account";
      const apiKeyLabel = "Sign in with an API key";
      while (true) {
        const hasOAuth = allOptions.some(option => option.authType === "oauth");
        const hasApiKey = allOptions.some(option => option.authType === "api_key");
        let authType: "oauth" | "api_key";
        if (hasOAuth && hasApiKey) {
          const title = allOptions[0] && new Set(allOptions.map(option => option.id)).size === 1
            ? `Select authentication method for ${allOptions[0].name}:`
            : "Configure Pi credentials before starting ForeRSI:";
          const method = await context.ui.select(title, [subscriptionLabel, apiKeyLabel]);
          if (!method) return;
          authType = method === subscriptionLabel ? "oauth" : "api_key";
        } else {
          authType = hasOAuth ? "oauth" : "api_key";
        }

        const candidates = allOptions.filter(option => option.authType === authType);
        if (candidates.length === 1) {
          writeFileSync(outputPath, JSON.stringify({ provider: candidates[0].id, api_key: authType === "api_key" }), { mode: 0o600 });
          return;
        }
        const selected = await context.ui.custom<{ provider: string; api_key: boolean } | undefined>(
          (tui, _theme, _kb, done) => new OAuthSelectorComponent(
            "login",
            candidates,
            (providerId, selectedAuth) => done({ provider: providerId, api_key: selectedAuth === "api_key" }),
            () => done(undefined),
            undefined,
            tui,
          ),
        );
        if (selected) {
          writeFileSync(outputPath, JSON.stringify(selected), { mode: 0o600 });
          return;
        }
        if (!(hasOAuth && hasApiKey)) return;
      }
    } finally {
      context.shutdown();
    }
  });
}

function collectLoginProviders(context: ExtensionContext, requestedProvider?: string): ProviderChoice[] {
  const ids = new Set<string>(context.modelRegistry.getAll().map(model => model.provider));
  ids.add("radius");
  const options: ProviderChoice[] = [];
  for (const id of ids) {
    if (requestedProvider && id !== requestedProvider) continue;
    const provider = context.modelRegistry.getProvider(id);
    if (!provider) continue;
    if (provider.auth.oauth) {
      options.push({
        id: provider.id,
        name: provider.name,
        authType: "oauth",
        subscription: provider.auth.oauth.isSubscription === true,
      });
    }
    if (provider.auth.apiKey?.login) {
      options.push({
        id: provider.id,
        name: provider.name,
        authType: "api_key",
      });
    }
  }
  return options.sort(compareProviders);
}

function compareProviders(left: ProviderChoice, right: ProviderChoice): number {
  const leftRank = PREFERRED_PROVIDERS.indexOf(left.id);
  const rightRank = PREFERRED_PROVIDERS.indexOf(right.id);
  const normalizedLeft = leftRank === -1 ? PREFERRED_PROVIDERS.length : leftRank;
  const normalizedRight = rightRank === -1 ? PREFERRED_PROVIDERS.length : rightRank;
  if (normalizedLeft !== normalizedRight) return normalizedLeft - normalizedRight;
  return left.name.localeCompare(right.name);
}
