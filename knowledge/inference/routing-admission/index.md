<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Routing admission

- [Predicted-TTFT Cache-Queue Routing and Deadline Admission Prevent Prefix Thrashing and Overload Collapse](cache-queue-aware-routing-and-deadline-admission.md): Round-robin load balancing destroys multi-replica prefix-cache hit rates down to $1 / K$ across $K$ replicas, while sticky prefix-hash routing piles flash-crowd bursts onto a single hot replica and unbounded FIFO queueing under overload drives every admitted request past its latency objective. Routing each request to the replica minimizing predicted…
