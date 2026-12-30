# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Thin `--ssh` CLI entrypoint for remote account pool snapshots and controls."""

from __future__ import annotations

from forersi.agent_runtimes.account_profiles.account_pool import run_remote_account_cli

if __name__ == "__main__":
    raise SystemExit(run_remote_account_cli())
