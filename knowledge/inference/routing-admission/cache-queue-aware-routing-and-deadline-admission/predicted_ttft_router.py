# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Predicted-TTFT cache-queue router, synchronous load tracker, and priority deadline admission.

Ingress routing flow:
    PredictedTTFTRouter.dispatch(req)
      --> query K replica shadow prefix LRU sets for cumulative L_match(r, req)
      --> pred_TTFT(r) = sync_inflight_wait_ms(r) + estimate_prefill_ms(delta, L_match)
      --> select r* = argmin pred_TTFT(r); reject (HTTP 429) if pred_TTFT(r*) > eta * slo_ms
          (eta = 1.05 for warm multi-turn continuations vs 0.90..0.95 for cold arrivals)
      --> advance free_at_ms[r*] synchronously and insert page hashes into shadow LRU(r*)
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

__all__ = [
    "IngressRequest",
    "PageHashChainAudit",
    "PredictedTTFTRouter",
    "RoutingEvalSummary",
    "audit_cumulative_vs_unchained_page_hashes",
    "estimate_prefill_ms",
    "simulate_cluster_routing",
]


@dataclass(frozen=True, slots=True)
class IngressRequest:
    """Incoming cluster request with cumulative page-chunked prefix hashes and TTFT deadline."""

    req_id: int
    arrival_ms: float
    page_hashes: tuple[int, ...]
    page_size: int = 64
    ttft_slo_ms: float = 450.0
    is_warm_continuation: bool = False


@dataclass(frozen=True, slots=True)
class RoutingEvalSummary:
    """Cluster-wide SLO goodput, cache hit rate, warm survival, and early-rejection statistics."""

    policy: str
    admitted_count: int
    rejected_429_count: int
    slo_met_count: int
    warm_admitted_count: int
    slo_goodput_req_per_s: float
    cache_hit_token_ratio: float
    ttft_p95_admitted_ms: float


@dataclass(frozen=True, slots=True)
class PageHashChainAudit:
    """False-hit token count comparing unchained substring hashes vs cumulative prefix hashes."""

    unchained_false_hit_pages: int
    cumulative_false_hit_pages: int


def audit_cumulative_vs_unchained_page_hashes(
    cached_prompt_pages: Sequence[int],
    incoming_prompt_pages: Sequence[int],
) -> PageHashChainAudit:
    """Show why unchained page hashes falsely match shared middle pages behind divergent prefixes."""
    if not cached_prompt_pages or not incoming_prompt_pages:
        raise ValueError("Prompt page sequences must be non-empty.")

    def _chain(pages: Sequence[int]) -> tuple[int, ...]:
        running = 1469598103934665603
        out: list[int] = []
        for p_val in pages:
            running = ((running ^ (p_val + 1009)) * 1099511628211) & 0x7FFFFFFFFFFFFFFF
            out.append(running)
        return tuple(out)

    # True causal prefix match count:
    true_prefix = 0
    for a_val, b_val in zip(cached_prompt_pages, incoming_prompt_pages, strict=False):
        if a_val == b_val:
            true_prefix += 1
        else:
            break

    # Buggy unchained set membership counts shared interior paragraphs after a divergent page 0:
    cached_unchained_set = set(cached_prompt_pages)
    unchained_hits = sum(1 for p_val in incoming_prompt_pages if p_val in cached_unchained_set)

    # Valid cumulative prefix-chained lookup:
    cached_chained_set = set(_chain(cached_prompt_pages))
    cum_hits = 0
    for h_val in _chain(incoming_prompt_pages):
        if h_val in cached_chained_set:
            cum_hits += 1
        else:
            break

    return PageHashChainAudit(
        unchained_false_hit_pages=max(0, unchained_hits - true_prefix),
        cumulative_false_hit_pages=max(0, cum_hits - true_prefix),
    )


def simulate_cluster_routing(
    requests: Sequence[IngressRequest],
    *,
    policy: str,
    num_replicas: int = 8,
    heartbeat_interval_ms: float = 0.0,
) -> RoutingEvalSummary:
    """Simulate an arrival stream across `num_replicas` workers under `policy`.

    Supported policies: `round_robin`, `sticky_prefix`, `ttft_no_admit`, `ttft_stale_hb`,
    and `ttft_deadline`.
    """
    if not requests:
        raise ValueError("requests must be non-empty.")
    router = PredictedTTFTRouter(
        num_replicas=num_replicas,
        shadow_capacity_pages=384,
        enable_deadline_admission=(policy == "ttft_deadline"),
        stale_heartbeat_interval_ms=(heartbeat_interval_ms if policy == "ttft_stale_hb" else 0.0),
    )
    admitted = 0
    rejected = 0
    slo_met = 0
    warm_admitted = 0
    total_prompt_toks = 0
    total_hit_toks = 0
    admitted_ttfts: list[float] = []

    for req in requests:
        chosen, ttft_ms, hit_toks = router.dispatch(req, policy=policy)
        if chosen is None:
            rejected += 1
            continue
        admitted += 1
        if req.is_warm_continuation:
            warm_admitted += 1
        admitted_ttfts.append(ttft_ms)
        total_prompt_toks += len(req.page_hashes) * req.page_size
        total_hit_toks += hit_toks
        if ttft_ms <= req.ttft_slo_ms:
            slo_met += 1

    span_s = max((requests[-1].arrival_ms - requests[0].arrival_ms) / 1000.0, 1e-3)
    p95 = float(np.percentile(np.array(admitted_ttfts), 95)) if admitted_ttfts else 0.0
    return RoutingEvalSummary(
        policy=policy,
        admitted_count=admitted,
        rejected_429_count=rejected,
        slo_met_count=slo_met,
        warm_admitted_count=warm_admitted,
        slo_goodput_req_per_s=float(slo_met) / span_s,
        cache_hit_token_ratio=float(total_hit_toks) / max(float(total_prompt_toks), 1.0),
        ttft_p95_admitted_ms=p95,
    )


def estimate_prefill_ms(uncached_tokens: int, cached_prefix_tokens: int) -> float:
    """Calibrated prefill latency combining launch overhead, linear GEMMs, and causal attention."""
    if uncached_tokens <= 0:
        return 3.5
    delta = float(uncached_tokens)
    prefix = float(cached_prefix_tokens)
    return 3.5 + 0.022 * delta + 1.4e-6 * delta * (prefix + 0.5 * delta)


class PredictedTTFTRouter:
    """Gateway balancer combining per-replica shadow LRU page caches with queue-wait prediction."""

    def __init__(
        self,
        *,
        num_replicas: int = 8,
        shadow_capacity_pages: int = 512,
        enable_deadline_admission: bool = True,
        stale_heartbeat_interval_ms: float = 0.0,
    ) -> None:
        if num_replicas < 1 or shadow_capacity_pages < 1:
            raise ValueError("num_replicas and shadow_capacity_pages must be >= 1.")
        self._num_replicas = num_replicas
        self._cap_pages = shadow_capacity_pages
        self._enable_admission = enable_deadline_admission
        self._hb_interval_ms = stale_heartbeat_interval_ms
        self._replica_free_at_ms = np.zeros(num_replicas, dtype=np.float64)
        self._reported_free_at_ms = np.zeros(num_replicas, dtype=np.float64)
        self._next_hb_at_ms = 0.0
        self._shadow_caches: list[OrderedDict[int, None]] = [
            OrderedDict() for _ in range(num_replicas)
        ]
        self._rr_cursor = 0

    def dispatch(
        self,
        req: IngressRequest,
        *,
        policy: str,
    ) -> tuple[int | None, float, int]:
        """Route `req` under `policy` and return `(replica_or_None, actual_ttft_ms, hit_tokens)`."""
        total_tokens = len(req.page_hashes) * req.page_size
        if self._hb_interval_ms > 0.0 and req.arrival_ms >= self._next_hb_at_ms:
            self._reported_free_at_ms[:] = self._replica_free_at_ms
            self._next_hb_at_ms = req.arrival_ms + self._hb_interval_ms

        if policy == "round_robin":
            chosen = self._rr_cursor % self._num_replicas
            self._rr_cursor += 1
        elif policy == "sticky_prefix":
            chosen = hash(req.page_hashes[0]) % self._num_replicas
        elif policy in ("ttft_no_admit", "ttft_stale_hb", "ttft_deadline"):
            best_r = 0
            best_pred = float("inf")
            observed_free = (
                self._reported_free_at_ms
                if (policy == "ttft_stale_hb" and self._hb_interval_ms > 0.0)
                else self._replica_free_at_ms
            )
            for r_idx in range(self._num_replicas):
                hit_toks = self._prefix_hit_tokens(r_idx, req.page_hashes, req.page_size)
                wait_ms = max(0.0, float(observed_free[r_idx]) - req.arrival_ms)
                pred_ms = wait_ms + estimate_prefill_ms(total_tokens - hit_toks, hit_toks)
                if pred_ms < best_pred:
                    best_pred = pred_ms
                    best_r = r_idx
            admit_mult = 1.05 if req.is_warm_continuation else 0.92
            if (
                policy == "ttft_deadline"
                and self._enable_admission
                and best_pred > admit_mult * req.ttft_slo_ms
            ):
                return None, best_pred, 0
            chosen = best_r
        else:
            raise ValueError(f"Unknown routing policy: {policy}")

        matched_toks = self._prefix_hit_tokens(chosen, req.page_hashes, req.page_size)
        wait_actual = max(0.0, float(self._replica_free_at_ms[chosen]) - req.arrival_ms)
        service_ms = estimate_prefill_ms(total_tokens - matched_toks, matched_toks)
        actual_ttft = wait_actual + service_ms

        self._replica_free_at_ms[chosen] = (
            max(float(self._replica_free_at_ms[chosen]), req.arrival_ms) + service_ms
        )
        self._record_shadow_pages(chosen, req.page_hashes)
        return chosen, actual_ttft, matched_toks

    def _prefix_hit_tokens(
        self,
        replica: int,
        page_hashes: tuple[int, ...],
        page_size: int,
    ) -> int:
        cache = self._shadow_caches[replica]
        hit_pages = 0
        for h_val in page_hashes:
            if h_val in cache:
                hit_pages += 1
            else:
                break
        return hit_pages * page_size

    def _record_shadow_pages(self, replica: int, page_hashes: tuple[int, ...]) -> None:
        cache = self._shadow_caches[replica]
        for h_val in page_hashes:
            if h_val in cache:
                cache.move_to_end(h_val)
            else:
                cache[h_val] = None
                if len(cache) > self._cap_pages:
                    cache.popitem(last=False)
