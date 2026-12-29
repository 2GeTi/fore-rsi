# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Sub-second falsification probe for `kl_and_roofline.py`."""

from __future__ import annotations

import time

import numpy as np
from kl_and_roofline import (
    ServingStageSpec,
    attribute_prefill_decode_roofline,
    audit_dual_state_kl_and_cot_truncation,
    audit_speculative_workload_conservation,
    audit_teacher_forced_kl,
)


def run_falsification_probe() -> None:
    """Verify BF16 tie resilience, max_kl tail-spike catch, token conservation, and Roofline."""
    started = time.perf_counter()
    rng = np.random.default_rng(303)

    seq_len, vocab = 2048, 256
    ref_z = rng.normal(0.0, 2.2, size=(seq_len, vocab))
    top_token = int(np.argmax(ref_z[5]))
    runner_up = (top_token + 1) % vocab
    ref_z[5, runner_up] = ref_z[5, top_token] - 1e-5

    healthy_bf16_z = ref_z + rng.normal(0.0, 2.0e-4, size=ref_z.shape)
    healthy_bf16_z[5, runner_up] = healthy_bf16_z[5, top_token] + 1e-4
    rep_healthy = audit_teacher_forced_kl(ref_z, healthy_bf16_z)
    assert rep_healthy.raw_argmax_match_rate < 1.0
    assert rep_healthy.non_tie_argmax_match_rate == 1.0
    assert rep_healthy.mean_kl_nats < 1e-6
    assert rep_healthy.passed_gate

    corrupted_tail_z = ref_z.copy()
    for pos in range(seq_len):
        best_v = int(np.argmax(ref_z[pos]))
        mask = np.ones(vocab, dtype=bool)
        mask[best_v] = False
        corrupted_tail_z[pos, mask] -= 3.5
    rep_corrupt = audit_teacher_forced_kl(ref_z, corrupted_tail_z)
    assert rep_corrupt.raw_argmax_match_rate == 1.0
    assert rep_corrupt.mean_kl_nats > 0.15
    assert not rep_corrupt.passed_gate

    # Counterexample 1: single-token `b_q=1` tail-split bug spiking 1 confident reasoning position
    # of 2048 to KL > 40 gets diluted below a quantized/BF16-state `mean_kl_limit=0.03`, passing
    # `mean_kl` alone while failing `max_kl_limit=0.35` immediately:
    spike_ref_z = ref_z.copy()
    true_top = int(np.argmax(spike_ref_z[1777]))
    spike_ref_z[1777, true_top] = float(np.max(spike_ref_z[1777])) + 4.0
    single_spike_z = spike_ref_z.copy()
    single_spike_z[1777, true_top] -= 50.0
    rep_spike = audit_teacher_forced_kl(
        spike_ref_z,
        single_spike_z,
        mean_kl_limit=0.03,
        max_kl_limit=0.35,
    )
    assert rep_spike.passed_mean_only
    assert rep_spike.max_kl_nats > 40.0
    assert not rep_spike.passed_gate

    # Counterexample 1b: Dual-state asymmetric spikes (`#81` cold 3.3503 vs warm 27.2463, `#74` cold 30.16 vs warm 3.35)
    # and clean-KL long-CoT greedy truncation (`#36` / seed-overwrite: both states 3.3503, GSM8K 28/30 = 93.33%):
    dual_clean = audit_dual_state_kl_and_cot_truncation(
        cold_flush_mean_dp=0.0231,
        cold_flush_k3_kl_max=3.3503,
        warm_hit_mean_dp=0.0242,
        warm_hit_k3_kl_max=3.3503,
        greedy_cot_accuracy=29.0 / 30.0,
    )
    dual_warm_spike = audit_dual_state_kl_and_cot_truncation(
        cold_flush_mean_dp=0.0215,
        cold_flush_k3_kl_max=3.3503,
        warm_hit_mean_dp=0.0246,
        warm_hit_k3_kl_max=27.2463,
        greedy_cot_accuracy=29.0 / 30.0,
    )
    dual_cot_trunc = audit_dual_state_kl_and_cot_truncation(
        cold_flush_mean_dp=0.0206,
        cold_flush_k3_kl_max=3.3503,
        warm_hit_mean_dp=0.0213,
        warm_hit_k3_kl_max=3.3503,
        greedy_cot_accuracy=28.0 / 30.0,
    )
    assert dual_clean.passed
    assert dual_warm_spike.passed_mean_dp_only and not dual_warm_spike.passed
    assert dual_warm_spike.failure_reason == "warm_prefill_hit_max_kl_spike"
    assert dual_cot_trunc.passed_mean_dp_only and not dual_cot_trunc.passed
    assert dual_cot_trunc.failure_reason == "long_cot_silent_truncation"

    # Counterexample 2: speculative token-accounting conservation & cold-cache leak guards:
    clean_run = audit_speculative_workload_conservation(
        reported_output_tokens=32000,
        client_retokenized_tokens=32004,
        spec_verify_steps=10000,
        mean_accept_length=3.20,
        baseline_mean_output_len=1024.0,
        candidate_mean_output_len=1019.0,
        is_cold_flush_benchmark=True,
        observed_cached_prompt_tokens=0,
    )
    assert clean_run.passed_conservation

    draft_inflated = audit_speculative_workload_conservation(
        reported_output_tokens=40000,
        client_retokenized_tokens=32000,
        spec_verify_steps=10000,
        mean_accept_length=3.20,
        baseline_mean_output_len=1024.0,
        candidate_mean_output_len=1024.0,
    )
    assert not draft_inflated.passed_conservation
    assert draft_inflated.failure_reason == "unaccepted_draft_token_inflation"

    warm_leak = audit_speculative_workload_conservation(
        reported_output_tokens=32000,
        client_retokenized_tokens=32000,
        spec_verify_steps=10000,
        mean_accept_length=3.20,
        baseline_mean_output_len=1024.0,
        candidate_mean_output_len=1024.0,
        is_cold_flush_benchmark=True,
        observed_cached_prompt_tokens=4096,
    )
    assert not warm_leak.passed_conservation
    assert warm_leak.failure_reason == "cold_flush_cache_leak"

    stage_spec = ServingStageSpec(
        active_params=16e9,
        touched_weight_bytes=32e9,
        kv_bytes_per_seq=64e6,
        num_layers=48,
        attn_dim=4096,
        peak_flops_per_s=300e12,
        hbm_bw_bytes_per_s=3.0e12,
        non_overlapped_comm_ms=0.8,
    )
    roof = attribute_prefill_decode_roofline(
        stage_spec,
        prompt_len=4096,
        decode_batch=16,
        observed_prefill_ms=680.0,
        observed_decode_tpot_ms=14.5,
    )
    assert roof.decode_bottleneck == "hbm_bandwidth_bound"
    assert roof.prefill_utilization > 0.70
    assert roof.decode_utilization > 0.75

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert elapsed_ms < 1000.0
    print(
        f"Teacher-forced KL, conservation & Roofline probe passed in {elapsed_ms:.1f} ms "
        f"(diluted spike mean_kl={rep_spike.mean_kl_nats:.4f} caught by max_kl={rep_spike.max_kl_nats:.1f})"
    )


if __name__ == "__main__":
    run_falsification_probe()
