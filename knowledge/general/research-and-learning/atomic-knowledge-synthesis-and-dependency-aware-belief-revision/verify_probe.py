# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Sub-second falsification probe for `knowledge_evolution.py`."""

from __future__ import annotations

import time

from knowledge_evolution import (
    KnowledgeCardRecord,
    ThreeTierApplicabilityScope,
    adjudicate_counterevidence_at_write_time,
    append_only_query_conflicts,
    audit_applicability_scoping,
    broad_entity_wipe_collateral_loss,
    classify_card_granularity,
)


def run_falsification_probe() -> None:
    """Verify granularity, three-tier cross-platform scoping, and Type-I/II write-time revision."""
    started = time.perf_counter()

    base_cards = {
        "persistent-gemm-tiling": KnowledgeCardRecord(
            slug="persistent-gemm-tiling",
            entity="moe_gemm_layer",
            core_invariant="persistent_cta_tile_schedule",
            coupled_state_vars=frozenset({"cta_grid", "smem_stages", "reg_budget"}),
            valid_regimes=frozenset({"bs_1_8", "bs_64_256"}),
        ),
        "pipelined-epilogue-fusion": KnowledgeCardRecord(
            slug="pipelined-epilogue-fusion",
            entity="moe_gemm_layer",
            core_invariant="async_epilogue_store_pipeline",
            coupled_state_vars=frozenset({"async_store_desc", "smem_epilogue"}),
            valid_regimes=frozenset({"bs_1_8", "bs_64_256"}),
            depends_on=frozenset({"persistent-gemm-tiling"}),
        ),
        "router-logit-zloss-clamp": KnowledgeCardRecord(
            slug="router-logit-zloss-clamp",
            entity="moe_gemm_layer",
            core_invariant="fp32_router_softmax_stability",
            coupled_state_vars=frozenset({"router_logits"}),
            valid_regimes=frozenset({"bs_1_8", "bs_64_256"}),
        ),
    }

    # Case 1: Granularity check merges same-invariant or tightly coupled state findings into one card
    # while splitting orthogonal composable mechanisms (`router_logits` vs `cta_grid`).
    assert (
        classify_card_granularity(
            base_cards["persistent-gemm-tiling"],
            candidate_invariant="persistent_cta_tile_schedule",
            candidate_state_vars=frozenset({"cta_grid"}),
        )
        == "merge_into_existing"
    )
    assert (
        classify_card_granularity(
            base_cards["persistent-gemm-tiling"],
            candidate_invariant="warp_specialized_register_cap",
            candidate_state_vars=frozenset(
                {"cta_grid", "smem_stages", "reg_budget", "warp_barriers"}
            ),
        )
        == "merge_into_existing"
    )
    assert (
        classify_card_granularity(
            base_cards["persistent-gemm-tiling"],
            candidate_invariant="fp32_router_softmax_stability",
            candidate_state_vars=frozenset({"router_logits"}),
        )
        == "split_atomic"
    )

    # Case 2: Three-tier cross-platform applicability scoping audit.
    # (a) Counterexample: locking universal BF16 intermediate rounding & row-permutation invariance
    # behind the Section-5 measurement SKU ("Muxi C500X") blinds sibling NVIDIA/AMD sessions.
    well_parameterized_scope = ThreeTierApplicabilityScope(
        universal_invariant_layer=(
            "Explicit bfloat16 intermediate rounding before fused dynamic int8 quantization "
            "prevents greedy 1-LSB long-CoT divergence across all SIMT GPUs."
        ),
        recalibrated_parameters=frozenset(
            {"wavefront_lanes", "sram_capacity_bytes", "ridge_arithmetic_intensity"}
        ),
        vendor_specific_constraints=frozenset({"driver_stream_capture_pool_alignment"}),
    )
    assert (
        audit_applicability_scoping(
            title_and_applicability_text=(
                "Applies exclusively to Muxi C500X 64-lane wavefront accelerators."
            ),
            section5_provenance_host="Muxi C500X",
            scope=well_parameterized_scope,
        )
        == "over_narrowed_to_provenance_host"
    )
    # (b) Counterexample: claiming universality without naming Tier-2 recalibrated parameters.
    assert (
        audit_applicability_scoping(
            title_and_applicability_text=(
                "Applies to all GPU serving engines using fused dynamic quantization."
            ),
            section5_provenance_host="Muxi C500X",
            scope=ThreeTierApplicabilityScope(
                universal_invariant_layer="Explicit bfloat16 intermediate rounding",
                recalibrated_parameters=frozenset(),
            ),
        )
        == "unparameterized_universal_claim"
    )
    # (c) Positive check: vendor-neutral parameterized Title/Section 2 + honest Section-5 provenance.
    assert (
        audit_applicability_scoping(
            title_and_applicability_text=(
                "Applies to SIMT accelerators (warp 32 or wavefront 64) running greedy or "
                "low-temperature autoregressive decoding with fused dynamic quantization."
            ),
            section5_provenance_host="Muxi C500X",
            scope=well_parameterized_scope,
        )
        == "valid_three_tier_scope"
    )
    # (d) Genuine single-vendor driver bug card may honestly name that vendor SKU in Title/Section 2.
    assert (
        audit_applicability_scoping(
            title_and_applicability_text="Workaround for Muxi C500X IPC handle table cap at 32.",
            section5_provenance_host="Muxi C500X",
            scope=ThreeTierApplicabilityScope(
                universal_invariant_layer="",
                recalibrated_parameters=frozenset(),
                vendor_specific_constraints=frozenset({"maca_ipc_32_entry_table"}),
                is_purely_vendor_specific_quirk=True,
            ),
        )
        == "valid_three_tier_scope"
    )

    # Case 3: Write-time Type-I and Type-II belief revision vs append-only & broad entity wipe.
    append_only = [
        *base_cards.values(),
        KnowledgeCardRecord(
            slug="small-batch-splitk-fallback",
            entity="moe_gemm_layer",
            core_invariant="splitk_small_batch_reduction",
            coupled_state_vars=frozenset({"cta_grid", "workspace_partials"}),
            valid_regimes=frozenset({"bs_1_8"}),
        ),
    ]
    stale_hits = append_only_query_conflicts(
        append_only,
        entity="moe_gemm_layer",
        regime="bs_1_8",
    )
    assert "persistent-gemm-tiling" in stale_hits and "small-batch-splitk-fallback" in stale_hits
    assert (
        broad_entity_wipe_collateral_loss(
            base_cards,
            invalidated_entity="moe_gemm_layer",
            compatible_slugs=frozenset({"router-logit-zloss-clamp"}),
        )
        == 1
    )

    adjudicated = adjudicate_counterevidence_at_write_time(
        base_cards,
        target_slug="persistent-gemm-tiling",
        falsified_regimes=frozenset({"bs_1_8"}),
    )
    assert adjudicated["persistent-gemm-tiling"].valid_regimes == frozenset({"bs_64_256"})
    assert adjudicated["pipelined-epilogue-fusion"].valid_regimes == frozenset({"bs_64_256"})
    assert adjudicated["router-logit-zloss-clamp"].valid_regimes == frozenset(
        {"bs_1_8", "bs_64_256"}
    )

    pruned = adjudicate_counterevidence_at_write_time(
        adjudicated,
        target_slug="persistent-gemm-tiling",
        falsified_regimes=frozenset(),
        core_globally_disproved=True,
    )
    assert "persistent-gemm-tiling" not in pruned
    assert "pipelined-epilogue-fusion" not in pruned
    assert "router-logit-zloss-clamp" in pruned

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert elapsed_ms < 1000.0
    print(f"Atomic synthesis, 3-tier scoping & belief-revision probe passed in {elapsed_ms:.1f} ms")


if __name__ == "__main__":
    run_falsification_probe()
