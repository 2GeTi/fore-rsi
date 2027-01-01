<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Host streaming

- [Future-Token Host-Device Overlap and Stateful UTF-8 Incremental Detokenization Eliminate CPU Bubbles and Mojibake](zero-overhead-host-overlap-and-incremental-detokenization.md): Waiting on `cudaStreamSynchronize()` after every decode step to read sampled token IDs before building the next batch inserts 2 to 4 milliseconds of dead GPU idle bubble per step, while decoding byte-level BPE tokens one by one corrupts multi-byte CJK and emoji codepoints split across token boundaries. Scheduling step $t + 1$ ahead of time against…
