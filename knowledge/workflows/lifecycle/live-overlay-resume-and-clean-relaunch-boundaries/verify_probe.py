# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Sub-second SQLite falsification probe for `deployment_planner.py`."""

from __future__ import annotations

import json
import sqlite3
import time

from deployment_planner import plan_workflow_deployment


def run_falsification_probe() -> None:
    """Verify clean relaunch on truncated node 0, live overlay, and stop-and-resume routing."""
    started = time.perf_counter()
    db = sqlite3.connect(":memory:")
    db.execute(
        """
        CREATE TABLE nodes (
            node_id INTEGER PRIMARY KEY,
            status TEXT NOT NULL,
            completed_requests INTEGER NOT NULL,
            timed_out INTEGER NOT NULL,
            artifact_verified INTEGER NOT NULL
        )
        """
    )

    # Case 1: Falsify hot-switch when node 0 timed out at 410/500 requests (survivorship bias).
    db.execute("INSERT INTO nodes VALUES (0, 'mature', 410, 1, 1)")
    corrupted = plan_workflow_deployment(
        db,
        expected_requests=500,
        changed_symbols={"effective_team_roles", "knowledge", "skills"},
    )
    assert corrupted.mode == "clean_relaunch"
    assert not corrupted.baseline_clean

    # Case 2: Clean node 0 + single-track knowledge/skills/quota edits -> live_overlay.
    db.execute("UPDATE nodes SET completed_requests = 500, timed_out = 0 WHERE node_id = 0")
    live = plan_workflow_deployment(
        db,
        expected_requests=500,
        changed_symbols={"effective_team_roles", "knowledge", "skills", "explorer_quota_cap"},
    )
    assert live.mode == "live_overlay"

    # Case 3: Clean node 0 + structural agent_roles edit -> stop_and_resume with drain check.
    structural = plan_workflow_deployment(
        db,
        expected_requests=500,
        changed_symbols={"agent_roles", "extra_subflow_workers"},
        in_flight_remaining_seconds=40.0,
        in_flight_rerun_seconds=600.0,
    )
    assert structural.mode == "stop_and_resume"
    assert "Drain active run" in structural.rationale

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    print(json.dumps({"ok": True, "elapsed_ms": round(elapsed_ms, 3)}))


if __name__ == "__main__":
    run_falsification_probe()
