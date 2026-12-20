<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# `sidecar-checker`

`SidecarCheckerWorkflow` (`--workflow sidecar-checker`) runs fresh, cross-family blind reviews so authors never grade their own work. It checks baseline `#0`, `--reference` imports, and candidate promotions in isolated verification checkouts.

## Ways to run it

Built-in task workflows mount it automatically under `<session>/subworkflows/sidecar-checker/`, and custom workflows can invoke it via `self.run_subworkflow("sidecar-checker", ...)`.

You can also audit any saved session standalone without modifying its existing checkouts:

```bash
forersi --session audit-round1 \
  --workflow sidecar-checker \
  --reference sglang-round1
```

Each review runs in a brand-new agent conversation with its own isolated verification checkout. Author persuasion summaries are withheld so `Checker` judges raw `git diff` changes, workspace file hashes, holdout leakage, and benchmark parity directly from disk.
