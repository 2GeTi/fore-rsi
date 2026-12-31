# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
# Adapted from Apache-2.0 KL-consistency, serving-gate, and anytime-valid confidence-sequence
# protocols in sgl-project/sglang, Truth-Ke/InferRSI-Serving, and InferMatrixLab/InferRSI.

"""Two-stage HTTP lossless / KL numerical verifier and anytime-valid early-stopping gate.

Provides two zero-dependency tools for `Experimenter` harnesses on SGLang, vLLM, and OpenAI servers:
  1. `calibrate` / `verify`:
     - Flushes prefix caches, runs deterministic `input_ids` greedy decoding (`temperature=0`)
       across short and long context prompts, and self-calibrates the unmodified baseline binary's
       single-vs-batched teacher-forced token-probability noise floor (`eps_mean_dp`, `eps_p95_dp`).
     - Screens candidates in ~1-3s: accepts exact greedy token-ID matches immediately, enforces
       strict zero-tolerance parity (`--mode exact`) on scheduler/routing/cache edits, supports
       `--cache-mode prefill_hit` to isolate prefix/RadixCache/recurrent state restoration bugs
       from arithmetic noise, and computes teacher-forced probability drift plus `k3` KL divergence
       (`exp(logr) - 1 - logr`, mean and max tail) for low-precision kernels and speculative
       decoding (`--mode kernel`).
  2. `check-stream` (`BettingConfidenceSequence`):
     - Computes time-uniform `(1 - alpha)` confidence intervals over paired throughput/latency
       observations in `[0, 1]` using Ville's inequality betting martingales so continuous
       mid-benchmark peeking can abort clear losers early without inflating false-rejection rates.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import json
import math
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

__all__ = [
    "BettingConfidenceSequence",
    "calibrate_golden_reference",
    "evaluate_paired_stream",
    "main",
    "verify_candidate_fidelity",
]

DIRECT_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
TOKEN_ID_RE = re.compile(r"token_id:(\d+)")


class BettingConfidenceSequence:
    """Time-uniform `(1 - alpha)` confidence sequence for bounded observations in `[0, 1]`.

    Uses Ville's inequality over without-replacement / finite-horizon predictable Laplace-Kelly
    betting martingales (Waudby-Smith & Ramdas, 2020) with `math.nextafter(..., 0.0)` conservative
    downward ULP rounding so continuous peeking never inflates Type-I error above `alpha`.
    """

    def __init__(self, horizon: int, alpha: float = 0.05) -> None:
        if horizon < 1 or not (0.0 < alpha < 1.0):
            raise ValueError("Require horizon >= 1 and alpha in (0, 1)")
        self.horizon = int(horizon)
        self.alpha = float(alpha)
        self.values: list[float] = []
        self.total = 0.0
        self.lower = 0.0
        self.upper = 1.0

    def append(self, observation: float) -> tuple[float, float]:
        """Append one `[0, 1]` observation and return the updated `(lower, upper)` bounds."""
        if not math.isfinite(observation) or not (0.0 <= observation <= 1.0):
            raise ValueError(f"Observation {observation!r} must lie in [0, 1]")
        if len(self.values) >= self.horizon:
            raise ValueError("Exceeded configured horizon")
        self.values.append(float(observation))
        self.total += float(observation)
        return self.interval()

    def interval(self) -> tuple[float, float]:
        """Compute current outer `(lower, upper)` bounds covering the true population mean."""
        count = len(self.values)
        lo = max(self.lower, self.total / self.horizon)
        hi = min(self.upper, (self.total + self.horizon - count) / self.horizon)
        if count == 0 or count == self.horizon:
            self.lower, self.upper = lo, hi
            return lo, hi

        left, right = lo, hi
        for _ in range(36):
            mid = 0.5 * (left + right)
            if self.wealth_exceeds_threshold(mid, positive_side=True):
                left = mid
            else:
                right = mid
        lo = left

        left, right = lo, hi
        for _ in range(36):
            mid = 0.5 * (left + right)
            if self.wealth_exceeds_threshold(mid, positive_side=False):
                right = mid
            else:
                left = mid
        hi = right

        self.lower, self.upper = lo, hi
        return lo, hi

    def wealth_exceeds_threshold(self, null_mean: float, *, positive_side: bool) -> bool:
        """Return True if the predictable Laplace-Kelly martingale rejects `null_mean` at `2 / alpha`."""
        past_sum = 0.0
        threshold = 2.0 / self.alpha
        wealth = 1.0
        for idx, obs in enumerate(self.values):
            remaining = self.horizon - idx
            cond_mean = (self.horizon * null_mean - past_sum) / remaining
            if cond_mean < 0.0 or cond_mean > 1.0:
                return True
            denom = cond_mean if positive_side else (1.0 - cond_mean)
            bern_var = cond_mean * (1.0 - cond_mean)
            if denom <= 1e-12 or bern_var <= 1e-12:
                bet = 0.0
            else:
                hat_mu = (0.5 + past_sum) / (idx + 1)
                edge = (hat_mu - cond_mean) if positive_side else (cond_mean - hat_mu)
                raw_kelly = (edge / bern_var) if edge > 0.0 else 0.0
                bet = max(0.0, min(0.90 / denom, raw_kelly))
            diff = (obs - cond_mean) if positive_side else (cond_mean - obs)
            factor = 1.0 + bet * diff
            if factor <= 0.0:
                return False
            wealth = math.nextafter(wealth * factor, 0.0)
            if wealth > threshold:
                return True
            past_sum += obs
        return wealth > threshold


def calibrate_golden_reference(
    *,
    engine: str,
    base_url: str,
    out_path: Path,
    model_path: Path | None = None,
    model_name: str = "",
    prompt_lengths: tuple[int, ...] = (128, 1024, 4096),
    gen_tokens: int = 48,
    calibration_batch: int = 8,
    min_floor: float = 1e-4,
) -> dict[str, Any]:
    """Lock deterministic golden token IDs and self-calibrate same-binary concurrency noise."""
    vocab_cap = detect_safe_vocab_cap(model_path)
    resolved_model = model_name or resolve_served_model(engine, base_url, model_path)
    flush_engine_cache(engine, base_url)

    prompts = [
        build_deterministic_token_ids(idx, length, vocab_cap)
        for idx, length in enumerate(prompt_lengths)
    ]
    cases: list[dict[str, Any]] = []
    single_tf_probs: list[list[float]] = []

    for idx, prompt_ids in enumerate(prompts):
        greedy = infer_greedy_tokens(
            engine=engine,
            base_url=base_url,
            model_name=resolved_model,
            prompt_ids=prompt_ids,
            max_new_tokens=gen_tokens,
        )
        out_ids = greedy["output_ids"]
        if len(out_ids) != gen_tokens:
            raise RuntimeError(
                f"Baseline prompt #{idx} returned {len(out_ids)} tokens (expected {gen_tokens})."
            )
        tf_single = score_teacher_forced_logprobs(
            engine=engine,
            base_url=base_url,
            model_name=resolved_model,
            prompt_ids=prompt_ids,
            target_ids=out_ids,
        )
        probs = [math.exp(max(-60.0, min(0.0, lp))) for lp in tf_single]
        single_tf_probs.append(probs)
        cases.append(
            {
                "case_id": idx,
                "prompt_ids": prompt_ids,
                "golden_output_ids": out_ids,
                "golden_tf_logprobs": tf_single,
            }
        )

    flush_engine_cache(engine, base_url)

    def run_batched_case(item_idx: int) -> tuple[list[float], list[float]]:
        case = cases[item_idx % len(cases)]
        lps = score_teacher_forced_logprobs(
            engine=engine,
            base_url=base_url,
            model_name=resolved_model,
            prompt_ids=case["prompt_ids"],
            target_ids=case["golden_output_ids"],
        )
        return ([math.exp(max(-60.0, min(0.0, lp))) for lp in lps], lps)

    batch_n = max(2, calibration_batch)
    with concurrent.futures.ThreadPoolExecutor(max_workers=batch_n) as pool:
        batched_results = list(pool.map(run_batched_case, range(batch_n)))

    deltas: list[float] = []
    cal_k3_terms: list[float] = []
    for item_idx, (batch_probs, batch_lps) in enumerate(batched_results):
        case_idx = item_idx % len(cases)
        ref_probs = single_tf_probs[case_idx]
        ref_lps = cases[case_idx]["golden_tf_logprobs"]
        for p_ref, p_bat in zip(ref_probs, batch_probs, strict=True):
            deltas.append(abs(p_ref - p_bat))
        for lp_ref, lp_bat in zip(ref_lps, batch_lps, strict=True):
            logr = max(-20.0, min(20.0, float(lp_bat) - float(lp_ref)))
            cal_k3_terms.append(max(0.0, math.exp(logr) - 1.0 - logr))

    deltas_sorted = sorted(deltas) if deltas else [0.0]
    raw_mean = sum(deltas_sorted) / len(deltas_sorted)
    raw_p95 = percentile_sorted(deltas_sorted, 0.95)
    eps_mean = max(min_floor, round(raw_mean * 2.5, 6))
    eps_p95 = max(min_floor * 2.5, round(raw_p95 * 2.5, 6))
    raw_k3_mean = (sum(cal_k3_terms) / len(cal_k3_terms)) if cal_k3_terms else 0.0
    raw_k3_max = max(cal_k3_terms) if cal_k3_terms else 0.0
    eps_k3_mean = max(1e-2, round(raw_k3_mean * 3.0, 6))
    eps_k3_max = max(0.5, round(raw_k3_max * 3.0, 6))

    bundle = {
        "engine": engine,
        "model_name": resolved_model,
        "gen_tokens": gen_tokens,
        "calibrated_same_binary_mean_dp": round(raw_mean, 7),
        "calibrated_same_binary_p95_dp": round(raw_p95, 7),
        "eps_mean_dp": eps_mean,
        "eps_p95_dp": eps_p95,
        "eps_k3_kl_mean": eps_k3_mean,
        "eps_k3_kl_max": eps_k3_max,
        "cases": cases,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    return {
        "ok": True,
        "golden_path": str(out_path),
        "cases": len(cases),
        "eps_mean_dp": eps_mean,
        "eps_p95_dp": eps_p95,
        "eps_k3_kl_mean": eps_k3_mean,
        "eps_k3_kl_max": eps_k3_max,
    }


def verify_candidate_fidelity(
    *,
    engine: str,
    base_url: str,
    golden_path: Path,
    mode: str = "kernel",
    cache_mode: str = "flush",
    model_name: str = "",
    max_k3_kl_mean: float | None = None,
    max_k3_kl_max: float | None = None,
) -> dict[str, Any]:
    """Run two-stage lossless / KL numerical verification against `golden_path`.

    When `cache_mode == "prefill_hit"`, warms each prompt prefix in the server cache once before
    running greedy and teacher-forced scoring so RadixCache, Mamba/KDA/GDN conv/recurrent state,
    and SWA prefix-restoration bugs surface immediately even when `cache_mode == "flush"` passes.
    """
    bundle = json.loads(golden_path.read_text(encoding="utf-8"))
    resolved_model = model_name or str(bundle.get("model_name") or "")
    gen_tokens = int(bundle["gen_tokens"])
    eps_mean = float(bundle["eps_mean_dp"])
    eps_p95 = float(bundle["eps_p95_dp"])
    eps_k3_mean = float(
        max_k3_kl_mean if max_k3_kl_mean is not None else bundle.get("eps_k3_kl_mean", 1e-2)
    )
    eps_k3_max = float(
        max_k3_kl_max if max_k3_kl_max is not None else bundle.get("eps_k3_kl_max", 0.5)
    )
    cases = list(bundle["cases"])
    strict_flush = cache_mode == "flush"

    flush_engine_cache(engine, base_url, strict=strict_flush)
    mismatched_cases: list[int] = []
    for case in cases:
        if cache_mode == "prefill_hit":
            infer_greedy_tokens(
                engine=engine,
                base_url=base_url,
                model_name=resolved_model,
                prompt_ids=case["prompt_ids"],
                max_new_tokens=1,
            )
        greedy = infer_greedy_tokens(
            engine=engine,
            base_url=base_url,
            model_name=resolved_model,
            prompt_ids=case["prompt_ids"],
            max_new_tokens=gen_tokens,
        )
        cand_ids = greedy["output_ids"]
        if len(cand_ids) != len(case["golden_output_ids"]):
            return {
                "ok": False,
                "tier": "length_mismatch",
                "cache_mode": cache_mode,
                "case_id": case["case_id"],
                "expected_len": len(case["golden_output_ids"]),
                "got_len": len(cand_ids),
            }
        if cand_ids != case["golden_output_ids"]:
            mismatched_cases.append(int(case["case_id"]))

    if not mismatched_cases:
        return {
            "ok": True,
            "tier": "byte_exact",
            "cache_mode": cache_mode,
            "mean_dp": 0.0,
            "p95_dp": 0.0,
            "k3_kl_mean": 0.0,
            "k3_kl_max": 0.0,
        }

    if mode == "exact":
        return {
            "ok": False,
            "tier": "byte_exact_required",
            "cache_mode": cache_mode,
            "mismatched_cases": mismatched_cases,
            "reason": "Host/scheduler/cache edits require strict byte-exact greedy token parity.",
        }

    flush_engine_cache(engine, base_url, strict=strict_flush)
    all_dp: list[float] = []
    k3_kl_terms: list[float] = []
    nll_terms: list[float] = []
    for case in cases:
        if cache_mode == "prefill_hit":
            infer_greedy_tokens(
                engine=engine,
                base_url=base_url,
                model_name=resolved_model,
                prompt_ids=case["prompt_ids"],
                max_new_tokens=1,
            )
        cand_lps = score_teacher_forced_logprobs(
            engine=engine,
            base_url=base_url,
            model_name=resolved_model,
            prompt_ids=case["prompt_ids"],
            target_ids=case["golden_output_ids"],
        )
        gold_lps = [float(x) for x in case["golden_tf_logprobs"]]
        if len(cand_lps) != len(gold_lps) or any(not math.isfinite(x) for x in cand_lps):
            return {
                "ok": False,
                "tier": "teacher_forced_invalid",
                "cache_mode": cache_mode,
                "case_id": case["case_id"],
                "reason": "Non-finite or truncated teacher-forced logprobs.",
            }
        for lp_g, lp_c in zip(gold_lps, cand_lps, strict=True):
            p_g = math.exp(max(-60.0, min(0.0, lp_g)))
            p_c = math.exp(max(-60.0, min(0.0, lp_c)))
            all_dp.append(abs(p_g - p_c))
            nll_terms.append(p_g * max(0.0, lp_g - lp_c))
            logr = max(-20.0, min(20.0, lp_c - lp_g))
            k3_kl_terms.append(max(0.0, math.exp(logr) - 1.0 - logr))

    dp_sorted = sorted(all_dp)
    mean_dp = round(sum(dp_sorted) / len(dp_sorted), 7)
    p95_dp = round(percentile_sorted(dp_sorted, 0.95), 7)
    k3_mean = round(sum(k3_kl_terms) / len(k3_kl_terms), 7)
    k3_max = round(max(k3_kl_terms), 7)
    mean_kl_proxy = round(sum(nll_terms) / len(nll_terms), 7)
    passed = (
        mean_dp <= eps_mean
        and p95_dp <= eps_p95
        and k3_mean <= eps_k3_mean
        and k3_max <= eps_k3_max
    )
    return {
        "ok": passed,
        "tier": "teacher_forced",
        "cache_mode": cache_mode,
        "mismatched_greedy_cases": mismatched_cases,
        "mean_dp": mean_dp,
        "p95_dp": p95_dp,
        "eps_mean_dp": eps_mean,
        "eps_p95_dp": eps_p95,
        "k3_kl_mean": k3_mean,
        "k3_kl_max": k3_max,
        "eps_k3_kl_mean": eps_k3_mean,
        "eps_k3_kl_max": eps_k3_max,
        "ref_weighted_nll_drift": mean_kl_proxy,
    }


def evaluate_paired_stream(
    candidate_samples: list[float],
    reference_samples: list[float],
    *,
    horizon: int,
    higher_is_better: bool = True,
    min_gain_ratio: float = 1.0,
    swing_band: float = 0.20,
    min_steps_before_stop: int = 4,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compare paired block metrics `(cand_i, ref_i)` via `BettingConfidenceSequence`."""
    if swing_band <= 0:
        raise ValueError("swing_band must be positive")
    n_pairs = min(len(candidate_samples), len(reference_samples))
    eff_horizon = max(horizon, n_pairs, 1)
    cs = BettingConfidenceSequence(horizon=eff_horizon, alpha=alpha)
    target_u = 0.5

    lo, hi = 0.0, 1.0
    valid_pairs = 0
    for idx in range(n_pairs):
        c_val = float(candidate_samples[idx])
        r_val = float(reference_samples[idx])
        if c_val <= 0 or r_val <= 0:
            continue
        ratio = (c_val / r_val) if higher_is_better else (r_val / c_val)
        clipped = max(-1.0, min(1.0, (ratio - min_gain_ratio) / swing_band))
        score = 0.5 + 0.5 * clipped
        lo, hi = cs.append(score)
        valid_pairs += 1

    verdict = "CONTINUE"
    if valid_pairs >= min_steps_before_stop:
        if hi < target_u:
            verdict = "ABORT_LOSER"
        elif lo > target_u:
            verdict = "CLEAR_WINNER"

    lo_ratio = round(max(0.0, min_gain_ratio + (2.0 * lo - 1.0) * swing_band), 4)
    hi_ratio = round(max(0.0, min_gain_ratio + (2.0 * hi - 1.0) * swing_band), 4)
    return {
        "verdict": verdict,
        "observed_pairs": valid_pairs,
        "horizon": eff_horizon,
        "alpha": alpha,
        "target_gain_ratio": min_gain_ratio,
        "ci_u": [round(lo, 5), round(hi, 5)],
        "ci_gain_ratio": [lo_ratio, hi_ratio],
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for `calibrate`, `verify`, and `check-stream`."""
    parser = argparse.ArgumentParser(
        description="Fast Inference Lossless / KL & Sequential Early-Stop Gates"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_cal = sub.add_parser("calibrate", help="Lock #0 golden reference & concurrency noise floor")
    p_cal.add_argument("--engine", choices=("sglang", "vllm"), required=True)
    p_cal.add_argument("--url", required=True)
    p_cal.add_argument("--out", type=Path, required=True)
    p_cal.add_argument("--model-path", type=Path)
    p_cal.add_argument("--model-name", default="")
    p_cal.add_argument("--prompt-lengths", default="128,1024,4096")
    p_cal.add_argument("--gen-tokens", type=int, default=48)
    p_cal.add_argument("--calibration-batch", type=int, default=8)

    p_ver = sub.add_parser("verify", help="Verify candidate server against golden reference in ~2s")
    p_ver.add_argument("--engine", choices=("sglang", "vllm"), required=True)
    p_ver.add_argument("--url", required=True)
    p_ver.add_argument("--golden", type=Path, required=True)
    p_ver.add_argument("--mode", choices=("exact", "kernel"), default="kernel")
    p_ver.add_argument(
        "--cache-mode",
        choices=("flush", "prefill_hit"),
        default="flush",
        help="flush: clean no-cache check; prefill_hit: warm prefix first to catch cache/state restore bugs",
    )
    p_ver.add_argument("--model-name", default="")
    p_ver.add_argument("--max-k3-kl-mean", type=float, default=None)
    p_ver.add_argument("--max-k3-kl-max", type=float, default=None)

    p_cs = sub.add_parser(
        "check-stream", help="Run anytime-valid early-stop check on paired block metrics"
    )
    p_cs.add_argument("--candidate", required=True, help="Comma-separated candidate block values")
    p_cs.add_argument("--reference", required=True, help="Comma-separated reference block values")
    p_cs.add_argument("--horizon", type=int, default=12, help="Total planned blocks in full window")
    p_cs.add_argument("--lower-is-better", action="store_true")
    p_cs.add_argument("--min-gain-ratio", type=float, default=1.0)
    p_cs.add_argument("--min-steps", type=int, default=4)
    p_cs.add_argument("--alpha", type=float, default=0.05)

    args = parser.parse_args(argv)
    if args.cmd == "calibrate":
        lengths = tuple(int(x.strip()) for x in args.prompt_lengths.split(",") if x.strip())
        res = calibrate_golden_reference(
            engine=args.engine,
            base_url=args.url,
            out_path=args.out.resolve(),
            model_path=args.model_path.resolve() if args.model_path else None,
            model_name=args.model_name,
            prompt_lengths=lengths,
            gen_tokens=args.gen_tokens,
            calibration_batch=args.calibration_batch,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == "verify":
        res = verify_candidate_fidelity(
            engine=args.engine,
            base_url=args.url,
            golden_path=args.golden.resolve(),
            mode=args.mode,
            cache_mode=args.cache_mode,
            model_name=args.model_name,
            max_k3_kl_mean=args.max_k3_kl_mean,
            max_k3_kl_max=args.max_k3_kl_max,
        )
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    cand_vals = [float(x) for x in args.candidate.split(",") if x.strip()]
    ref_vals = [float(x) for x in args.reference.split(",") if x.strip()]
    res = evaluate_paired_stream(
        cand_vals,
        ref_vals,
        horizon=args.horizon,
        higher_is_better=not args.lower_is_better,
        min_gain_ratio=args.min_gain_ratio,
        min_steps_before_stop=args.min_steps,
        alpha=args.alpha,
    )
    print(json.dumps(res, indent=2))
    return 2 if res["verdict"] == "ABORT_LOSER" else 0


def http_post_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 90.0) -> Any:
    """Send a local HTTP POST bypassing ambient HTTP_PROXY settings."""
    data = json.dumps(payload or {}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with DIRECT_OPENER.open(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
        return json.loads(raw) if raw.strip() else {}


def flush_engine_cache(engine: str, base_url: str, *, strict: bool = True) -> None:
    """Reset prefix/KV caches between verification stages (`/flush_cache` or `/reset_prefix_cache`)."""
    endpoint = "/flush_cache" if engine == "sglang" else "/reset_prefix_cache"
    try:
        http_post_json(f"{base_url.rstrip('/')}{endpoint}", {}, timeout=20.0)
    except urllib.error.HTTPError as err:
        if not strict:
            return
        detail = err.read().decode("utf-8", errors="replace").strip()[:300]
        suffix = f" ({detail})" if detail else ""
        raise RuntimeError(
            f"Cache flush {endpoint} failed with HTTP {err.code}{suffix}; "
            "cannot guarantee a clean flushed state."
        ) from err


def resolve_served_model(engine: str, base_url: str, model_path: Path | None) -> str:
    """Query `/v1/models` to resolve the active `model` identifier for OpenAI endpoints."""
    if engine == "sglang":
        return str(model_path or "default")
    with (
        contextlib.suppress(OSError, ValueError, KeyError),
        DIRECT_OPENER.open(f"{base_url.rstrip('/')}/v1/models", timeout=5.0) as resp,
    ):
        items = json.loads(resp.read().decode("utf-8")).get("data") or []
        if items and isinstance(items[0], dict) and items[0].get("id"):
            return str(items[0]["id"])
    return str(model_path or "default")


def detect_safe_vocab_cap(model_path: Path | None) -> int:
    """Read `vocab_size` from `config.json` when available, staying inside regular BPE IDs."""
    if model_path is not None and (model_path / "config.json").is_file():
        cfg = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
        text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {}
        v_sz = int(cfg.get("vocab_size") or text_cfg.get("vocab_size") or 32000)
        return max(2048, min(v_sz - 256, 30000))
    return 16000


def build_deterministic_token_ids(seed_idx: int, length: int, vocab_cap: int) -> list[int]:
    """Generate a reproducible integer token-ID sequence avoiding special BOS/EOS boundary IDs."""
    state = (seed_idx + 1) * 1103515245 + 12345
    span = max(1024, vocab_cap - 512)
    out: list[int] = []
    for _ in range(length):
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        out.append(256 + (state % span))
    return out


def parse_vllm_token_id(token_entry: Any) -> int:
    """Extract integer token ID from vLLM `return_tokens_as_token_ids` strings (`token_id:123`)."""
    if isinstance(token_entry, int):
        return token_entry
    match = TOKEN_ID_RE.search(str(token_entry))
    if match is None:
        raise ValueError(f"vLLM server did not return token_id:<int> format (got {token_entry!r})")
    return int(match.group(1))


def infer_greedy_tokens(
    *,
    engine: str,
    base_url: str,
    model_name: str,
    prompt_ids: list[int],
    max_new_tokens: int,
) -> dict[str, Any]:
    """Run deterministic `temperature=0` greedy generation from exact `prompt_ids`."""
    root = base_url.rstrip("/")
    if engine == "sglang":
        resp = http_post_json(
            f"{root}/generate",
            {
                "input_ids": prompt_ids,
                "sampling_params": {
                    "temperature": 0.0,
                    "max_new_tokens": max_new_tokens,
                    "ignore_eos": True,
                },
                "return_logprob": True,
            },
        )
        out_lps = (resp.get("meta_info") or {}).get("output_token_logprobs") or []
        return {
            "output_ids": [
                int(item[1]) for item in out_lps if len(item) >= 2 and item[1] is not None
            ],
            "output_logprobs": [
                float(item[0]) for item in out_lps if len(item) >= 2 and item[0] is not None
            ],
        }

    resp = http_post_json(
        f"{root}/v1/completions",
        {
            "model": model_name,
            "prompt": prompt_ids,
            "max_tokens": max_new_tokens,
            "temperature": 0.0,
            "ignore_eos": True,
            "logprobs": 1,
            "return_tokens_as_token_ids": True,
        },
    )
    choice = (resp.get("choices") or [{}])[0]
    lp_info = choice.get("logprobs") or {}
    return {
        "output_ids": [parse_vllm_token_id(tok) for tok in (lp_info.get("tokens") or [])],
        "output_logprobs": [
            float(val) for val in (lp_info.get("token_logprobs") or []) if val is not None
        ],
    }


def score_teacher_forced_logprobs(
    *,
    engine: str,
    base_url: str,
    model_name: str,
    prompt_ids: list[int],
    target_ids: list[int],
) -> list[float]:
    """Evaluate teacher-forced log-probabilities at every `target_ids` position over HTTP."""
    root = base_url.rstrip("/")
    full_ids = list(prompt_ids) + list(target_ids)
    start_idx = len(prompt_ids)

    if engine == "sglang":
        resp = http_post_json(
            f"{root}/generate",
            {
                "input_ids": full_ids,
                "sampling_params": {"temperature": 0.0, "max_new_tokens": 1, "ignore_eos": True},
                "return_logprob": True,
                "logprob_start_len": start_idx - 1,
            },
        )
        in_lps = (resp.get("meta_info") or {}).get("input_token_logprobs") or []
        extracted = [float(item[0]) for item in in_lps[-len(target_ids) :] if item[0] is not None]
        if len(extracted) != len(target_ids):
            raise RuntimeError(
                f"SGLang teacher-forced logprob count {len(extracted)} != {len(target_ids)}"
            )
        return extracted

    resp = http_post_json(
        f"{root}/v1/completions",
        {
            "model": model_name,
            "prompt": full_ids,
            "max_tokens": 0,
            "temperature": 0.0,
            "echo": True,
            "logprobs": 1,
            "return_tokens_as_token_ids": True,
        },
    )
    choice = (resp.get("choices") or [{}])[0]
    raw_lps = (choice.get("logprobs") or {}).get("token_logprobs") or []
    slice_lps = raw_lps[start_idx : start_idx + len(target_ids)]
    if len(slice_lps) != len(target_ids) or any(x is None for x in slice_lps):
        raise RuntimeError(f"vLLM echo logprobs incomplete ({len(slice_lps)} vs {len(target_ids)})")
    return [float(x) for x in slice_lps]


def percentile_sorted(sorted_vals: list[float], q: float) -> float:
    """Compute linear-interpolated quantile `q in [0, 1]` on a non-empty sorted list."""
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo = math.floor(pos)
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


if __name__ == "__main__":
    raise SystemExit(main())
