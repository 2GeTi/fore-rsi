# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Keep native Antigravity history and automation credentials scoped to one workflow."""

import json
import os
from pathlib import Path
from uuid import uuid4

from fore_rsi.utils.paths import write_private_text


def prepare_profile(directory: Path) -> tuple[dict[str, str], str]:
    """Prepare the shared native home for ACP members and their TUI forks; never persist credentials."""
    adc = os.environ.get("AGY_ADC_AUTH", "").lower() == "true"
    home = (directory / "home").resolve()
    overrides = {"HOME": str(home), "USERPROFILE": str(home), "AGY_ADC_AUTH": str(adc).lower()}
    if adc:
        overrides.update({key: os.environ[key] for key in (
            "GOOGLE_CLOUD_PROJECT", "GOOGLE_CLOUD_QUOTA_PROJECT", "GOOGLE_CLOUD_LOCATION", "GOOGLE_APPLICATION_CREDENTIALS",
        ) if key in os.environ})
    if adc and not os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"):
        # Google's local ADC lookup normally starts at the real user's home. Managed identity
        # and other native ADC sources remain available when no local ADC file exists.
        cloud_config = os.environ.get("CLOUDSDK_CONFIG")
        if cloud_config is None:
            cloud_config = str(Path(os.environ.get("APPDATA", Path.home() / ".config")) / "gcloud")
        credentials = Path(cloud_config) / "application_default_credentials.json"
        if credentials.is_file():
            overrides["GOOGLE_APPLICATION_CREDENTIALS"] = str(credentials.resolve())

    name_file = directory / "mcp-name"
    if name_file.is_file():
        return overrides, name_file.read_text(encoding="utf-8").strip()

    # The grant identifies this workflow's injected MCP server, not a server of the
    # same conventional name discovered in a project. Explicit ask/deny still win.
    name = f"fore_rsi_{uuid4().hex}"
    native_settings = Path.home() / ".gemini" / "antigravity-cli" / "settings.json"
    source = json.loads(native_settings.read_bytes()) if native_settings.is_file() else {}
    settings = {key: source[key] for key in (
        "model", "effort", "toolPermission", "agentMode", "enableTerminalSandbox", "allowNonWorkspaceAccess",
        "gcp", "trustedWorkspaces",
    ) if key in source}
    if proxy := source.get("sandboxProxy"):
        if proxy.get("password"):
            raise ValueError("Antigravity cannot copy password-authenticated sandboxProxy settings into a workflow.")
        settings["sandboxProxy"] = proxy
    permissions = dict(source.get("permissions", {}))
    for scope in ("ask", "deny"):
        rules = permissions.get(scope, [])
        permissions[scope] = [*rules, *(rule.replace("mcp(fore_rsi/", f"mcp({name}/", 1)
                                        for rule in rules if rule.startswith("mcp(fore_rsi/"))]
    permissions["allow"] = [*permissions.get("allow", []), f"mcp({name}/*)"]
    settings["permissions"] = permissions
    if not adc:
        settings["modelProvider"] = "gemini"
    write_private_text(home / ".gemini" / "antigravity-cli" / "settings.json", json.dumps(settings))
    write_private_text(name_file, name + "\n")
    return overrides, name
