# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Read-only WebUI frontend surface for ForeRSI sessions.

Consumes `forersi.reporting` read-only projections alongside `forersi.ui.tui` and delegates all
session lifecycle or budget control mutations strictly through `forersi.sessions`.
"""

__all__: list[str] = []
