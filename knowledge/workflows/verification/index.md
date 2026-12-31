<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Verification

- [Enforce Binding-Radius Routing, Resident State Flushes, and Conservation Gates for Clean Hot-Reload Evaluation](binding-radius-hot-reload-and-parity-hygiene.md): Warm process reuse and in-process hot reloads cut evaluation startup latency by 5x to 10x, yet unguarded hot swaps silently corrupt scores through stale caches, leaked instrumentation wrappers, mutated process flags, or untested cold-only code paths. Pairing sub-second binding-radius classification with explicit multi-endpoint flush receipts, dual-state…
