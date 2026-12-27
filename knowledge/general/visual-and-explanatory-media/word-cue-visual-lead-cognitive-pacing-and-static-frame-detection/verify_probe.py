# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project

"""Sub-second falsification probe for `[cue]` visual lead, cognitive breathing windows, and static-frame detection."""

from __future__ import annotations

import math
import time
from collections.abc import Iterator, Sequence
from typing import overload

from visual_lead_and_frame_audit import (
    BeatPacingSpec,
    WordAlignment,
    audit_beat_cognitive_pacing,
    audit_multi_frame_motion,
    extract_cues_and_clean_text,
    plan_motion_sample_frames,
    resolve_beat_cues_and_lead_frames,
    tri_phase_beat_frames,
)


def _render_synthetic_ray_raster(
    progress: float, width: int = 64, height: int = 36
) -> tuple[int, ...]:
    """Generate a deterministic 8-bit grayscale raster with a moving refracted ray and 3x3 focal head."""
    pixels = [248] * (width * height)
    tip_x = int(12 + 44 * min(1.0, max(0.0, progress)))
    tip_y = min(height - 3, max(2, int(8 + 0.45 * (tip_x - 10))))
    for x in range(10, tip_x + 1):
        y = min(height - 2, max(1, int(8 + 0.45 * (x - 10))))
        pixels[y * width + x] = 32
        pixels[(y + 1) * width + x] = 64
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            pixels[(tip_y + dy) * width + (tip_x + dx)] = 20
    return tuple(pixels)


def run_probe() -> None:
    """Verify `[cue]` visual-lead alignment, provider fallback, pacing bounds, and frozen-video detection."""
    started = time.perf_counter()

    # 1. Inline [cue] stripping prevents TTS from speaking bracket tags aloud and maps 150ms visual lead.
    raw_script = "观察水面交点，[refract]折射光线向远离法线方向偏折。"
    clean_text, offsets = extract_cues_and_clean_text(raw_script)
    assert "[" not in clean_text and "refract" not in clean_text
    assert clean_text.startswith("观察水面交点，折射光线")
    assert clean_text[offsets["refract"] : offsets["refract"] + 4] == "折射光线"

    word_alignments = (
        WordAlignment("观察", 40, 420),
        WordAlignment("水面", 420, 820),
        WordAlignment("交点", 820, 1280),
        WordAlignment("折射", 1450, 1880),
        WordAlignment("光线", 1880, 2320),
        WordAlignment("向远离法线方向偏折", 2320, 4100),
    )
    resolved = resolve_beat_cues_and_lead_frames(
        raw_script,
        beat_start_ms=3000,
        beat_duration_ms=4500,
        fps=30,
        visual_lead_ms=150,
        alignments=word_alignments,
    )
    assert not resolved.used_fallback_interpolation
    cue_ms = dict(resolved.cue_audio_ms)["refract"]
    lead_frame = dict(resolved.cue_visual_lead_frames)["refract"]
    assert cue_ms == 3000 + 1450
    # Audio keyword starts at 4450ms (~frame 134); 150ms visual lead triggers at 4300ms (frame 129, 5 frames ahead).
    assert lead_frame == round((4300 / 1000.0) * 30)
    assert lead_frame < round((cue_ms / 1000.0) * 30)

    # Unpunctuated adjacent CJK tokens across a 500ms prosodic pause plus first-word leading silence (120ms):
    # `[obs]` (offset 0) must map to first word's `start_ms=120` (not `0`), and `[refract]` (offset 4)
    # must map to `"折射"`'s onset `1320ms` after the pause (not `"水面"`'s end `820ms`).
    pause_script = "  [obs]观察水面[refract]折射光线[tail_cue]偏折  "
    pause_alignments = (
        WordAlignment("观察", 120, 420),
        WordAlignment("水面", 420, 820),
        WordAlignment("折射", 1320, 1750),
        WordAlignment("光线", 1750, 2250),
        WordAlignment("偏折", 2780, 2960),
    )
    pause_resolved = resolve_beat_cues_and_lead_frames(
        pause_script,
        beat_start_ms=1000,
        beat_duration_ms=3000,
        fps=30,
        visual_lead_ms=150,
        alignments=pause_alignments,
    )
    pause_audio = dict(pause_resolved.cue_audio_ms)
    pause_frames = dict(pause_resolved.cue_visual_lead_frames)
    assert pause_audio["obs"] == 1000 + 120
    assert pause_frames["obs"] == pause_resolved.start_frame  # 1120 - 150 clamps cleanly to 1000ms
    assert pause_audio["refract"] == 1000 + 1320
    assert pause_frames["refract"] == round(((2320 - 150) / 1000.0) * 30)
    # Late-beat word cue (`2780ms` into a `3000ms` beat) preserves exact `t_word - lead` without silent tail clamping.
    assert pause_audio["tail_cue"] == 1000 + 2780
    assert pause_frames["tail_cue"] == round(((3780 - 150) / 1000.0) * 30)

    # Space-delimited English and multi-line scripts collapse tag-splice spaces (including after `\n`).
    en_script = "Observe how [refract] the ray bends"
    en_clean, en_offsets = extract_cues_and_clean_text(en_script)
    assert en_clean == "Observe how the ray bends"
    assert en_clean[en_offsets["refract"] : en_offsets["refract"] + 3] == "the"
    nl_clean, nl_offsets = extract_cues_and_clean_text("line one\n[c] next")
    assert nl_clean == "line one\nnext"
    assert nl_clean[nl_offsets["c"] : nl_offsets["c"] + 4] == "next"
    en_phrase_resolved = resolve_beat_cues_and_lead_frames(
        en_script,
        beat_start_ms=0,
        beat_duration_ms=2000,
        fps=30,
        visual_lead_ms=150,
        alignments=(
            WordAlignment("Observe", 50, 450),
            WordAlignment("how the", 450, 1100),
            WordAlignment("ray bends", 1100, 1850),
        ),
    )
    assert 450 < dict(en_phrase_resolved.cue_audio_ms)["refract"] < 1100

    # Bounded-lookahead word-boundary guard + explicit `char_start` offset: TTS normalizing `"2"` ->
    # `"two"` or `"二"` must neither match inside `"network"` nor jump across intervening tokens to a
    # later standalone `"two"` or `"二叉树"`, while duplicate `[cue]` tags raise `ValueError`.
    norm_resolved = resolve_beat_cues_and_lead_frames(
        "Compute 2 [net]network layers",
        beat_start_ms=0,
        beat_duration_ms=2200,
        fps=30,
        visual_lead_ms=150,
        alignments=(
            WordAlignment("Compute", 0, 500),
            WordAlignment("two", 500, 900),
            WordAlignment("network", 900, 1450),
            WordAlignment("layers", 1450, 2000),
        ),
    )
    assert dict(norm_resolved.cue_audio_ms)["net"] == 900

    later_dup_en_resolved = resolve_beat_cues_and_lead_frames(
        "Compute 2 [net]networks with two layers",
        beat_start_ms=0,
        beat_duration_ms=2600,
        fps=30,
        visual_lead_ms=150,
        alignments=(
            WordAlignment("Compute", 0, 500),
            WordAlignment("two", 500, 900),
            WordAlignment("networks", 900, 1450),
            WordAlignment("with", 1450, 1700),
            WordAlignment("two", 1700, 1950),
            WordAlignment("layers", 1950, 2350),
        ),
    )
    assert dict(later_dup_en_resolved.cue_audio_ms)["net"] == 900

    later_dup_zh_resolved = resolve_beat_cues_and_lead_frames(
        "第2层[t]二叉树",
        beat_start_ms=0,
        beat_duration_ms=2200,
        fps=30,
        visual_lead_ms=150,
        alignments=(
            WordAlignment("第", 0, 200),
            WordAlignment("二", 200, 550),
            WordAlignment("层", 550, 900),
            WordAlignment("二叉树", 1100, 1800),
        ),
    )
    assert dict(later_dup_zh_resolved.cue_audio_ms)["t"] == 1100

    adjacent_dup_zh_resolved = resolve_beat_cues_and_lead_frames(
        "第2[t]二叉树",
        beat_start_ms=0,
        beat_duration_ms=2200,
        fps=30,
        visual_lead_ms=150,
        alignments=(
            WordAlignment("第", 0, 200),
            WordAlignment("二", 200, 550),
            WordAlignment("二", 1100, 1350),
            WordAlignment("叉树", 1350, 1800),
        ),
    )
    assert dict(adjacent_dup_zh_resolved.cue_audio_ms)["t"] == 1100

    explicit_span_resolved = resolve_beat_cues_and_lead_frames(
        "Compute 2 [net]network layers",
        beat_start_ms=0,
        beat_duration_ms=2200,
        fps=30,
        visual_lead_ms=150,
        alignments=(
            WordAlignment("Compute", 0, 500, char_start=0, char_end=7),
            WordAlignment("two", 500, 900, char_start=8, char_end=9),
            WordAlignment("network", 900, 1450, char_start=10, char_end=17),
        ),
    )
    assert dict(explicit_span_resolved.cue_audio_ms)["net"] == 900

    # `char_start`-only (`char_end=None`, Edge TTS `WordBoundary.text_offset`) normalization contracts:
    # single-word expansion (`"2" -> "two"`, `"3" -> "three"`), multi-word same-offset expansion
    # (`"100" -> "one", "hundred"`), inter-word pause cues (`"100[net] network"`), and unspaced Chinese
    # percent/Greek-symbol/degree expansions (`"3.5%"`, `"θ₁"`, `"45°"`) must never overrun next cues.
    char_start_only_en = resolve_beat_cues_and_lead_frames(
        "Compute 2 [a]and [b]3 layers",
        beat_start_ms=0,
        beat_duration_ms=2500,
        fps=30,
        visual_lead_ms=150,
        alignments=(
            WordAlignment("Compute", 0, 400, char_start=0),
            WordAlignment("two", 400, 800, char_start=8),
            WordAlignment("and", 800, 1100, char_start=10),
            WordAlignment("three", 1100, 1500, char_start=14),
            WordAlignment("layers", 1500, 2100, char_start=16),
        ),
    )
    assert dict(char_start_only_en.cue_audio_ms) == {"a": 800, "b": 1100}

    char_start_multi_word = resolve_beat_cues_and_lead_frames(
        "Compute 100[pause_cue] [net]network [tail]layers",
        beat_start_ms=0,
        beat_duration_ms=2500,
        fps=30,
        visual_lead_ms=150,
        alignments=(
            WordAlignment("Compute", 0, 400, char_start=0),
            WordAlignment("one", 400, 650, char_start=8),
            WordAlignment("hundred", 650, 1050, char_start=8),
            WordAlignment(" ", 1050, 1120, char_start=11),
            WordAlignment("network", 1120, 1650, char_start=12),
        ),
    )
    multi_word_cues = dict(char_start_multi_word.cue_audio_ms)
    assert multi_word_cues["pause_cue"] == 1120
    assert multi_word_cues["net"] == 1120
    assert 1650 <= multi_word_cues["tail"] <= 2500

    char_start_zh_symbols = resolve_beat_cues_and_lead_frames(
        "升温3.5%[c1]后，入射角θ₁[c2]达到45°[c3]稳定",
        beat_start_ms=0,
        beat_duration_ms=3200,
        fps=30,
        visual_lead_ms=150,
        alignments=(
            WordAlignment("升温", 0, 320, char_start=0),
            WordAlignment("百分之", 320, 640, char_start=2),
            WordAlignment("三点五", 640, 1060, char_start=2),
            WordAlignment("后", 1060, 1280, char_start=6),
            WordAlignment("入射角", 1420, 1820, char_start=8),
            WordAlignment("theta", 1820, 2080, char_start=11),
            WordAlignment("one", 2080, 2260, char_start=11),
            WordAlignment("达到", 2260, 2540, char_start=13),
            WordAlignment("四十五", 2540, 2820, char_start=15),
            WordAlignment("度", 2820, 2960, char_start=15),
            WordAlignment("稳定", 2960, 3160, char_start=18),
        ),
    )
    assert dict(char_start_zh_symbols.cue_audio_ms) == {"c1": 1060, "c2": 2260, "c3": 2960}

    char_start_silent_sep = resolve_beat_cues_and_lead_frames(
        "见图(2[c_paren]) — [c_dash]折射率",
        beat_start_ms=0,
        beat_duration_ms=2000,
        fps=30,
        visual_lead_ms=150,
        alignments=(
            WordAlignment("见图", 0, 350, char_start=0),
            WordAlignment("二", 350, 700, char_start=3),
            WordAlignment("折射率", 1050, 1650, char_start=8),
        ),
    )
    assert dict(char_start_silent_sep.cue_audio_ms) == {"c_paren": 1050, "c_dash": 1050}

    # Unbounded trailing `char_start`-only tokens with tight ASCII/compound unit suffixes (`150ms`,
    # `2.5x`, `60fps`, `30km/s`, `64MB`) or technical `+`/`#` suffixes (`C++`, `C#`) must absorb the
    # full source suffix without drifting `[c]` across the end-of-beat breathing hold or swallowing CJK.
    for marked_tail, tail_alignments, expected_cue_ms in (
        (
            "Delay 150ms[c]",
            (
                WordAlignment("Delay", 0, 420, char_start=0),
                WordAlignment("one hundred fifty", 420, 980, char_start=6),
                WordAlignment("milliseconds", 980, 1420, char_start=6),
            ),
            1420,
        ),
        (
            "延迟150ms[c]",
            (
                WordAlignment("延迟", 0, 360, char_start=0),
                WordAlignment("一百五十", 360, 880, char_start=2),
                WordAlignment("毫秒", 880, 1340, char_start=2),
            ),
            1340,
        ),
        (
            "Zoom 2.5x[c]",
            (
                WordAlignment("Zoom", 0, 380, char_start=0),
                WordAlignment("two point five", 380, 960, char_start=5),
                WordAlignment("times", 960, 1320, char_start=5),
            ),
            1320,
        ),
        (
            "Rate 60fps and 30km/s[c]",
            (
                WordAlignment("Rate", 0, 300, char_start=0),
                WordAlignment("sixty frames per second", 300, 820, char_start=5),
                WordAlignment("and", 820, 980, char_start=11),
                WordAlignment("thirty kilometers per second", 980, 1520, char_start=15),
            ),
            1520,
        ),
        (
            "Cache 64MB[c]",
            (
                WordAlignment("Cache", 0, 350, char_start=0),
                WordAlignment("sixty four megabytes", 350, 1280, char_start=6),
            ),
            1280,
        ),
        (
            "Learn C++[c]",
            (
                WordAlignment("Learn", 0, 380, char_start=0),
                WordAlignment("C", 380, 620, char_start=6),
                WordAlignment("plus", 620, 880, char_start=6),
                WordAlignment("plus", 880, 1240, char_start=6),
            ),
            1240,
        ),
        (
            "Use C#[c]",
            (
                WordAlignment("Use", 0, 320, char_start=0),
                WordAlignment("C", 320, 580, char_start=4),
                WordAlignment("sharp", 580, 1100, char_start=4),
            ),
            1100,
        ),
    ):
        tail_res = resolve_beat_cues_and_lead_frames(
            marked_tail,
            beat_start_ms=0,
            beat_duration_ms=2200,
            fps=30,
            visual_lead_ms=150,
            alignments=tail_alignments,
        )
        assert dict(tail_res.cue_audio_ms)["c"] == expected_cue_ms, (
            f"{marked_tail!r} resolved to {tail_res.cue_audio_ms}, expected {expected_cue_ms}"
        )

    # Tight unit suffix followed immediately by unaligned CJK (`"延迟150ms继续"`) must stop right after
    # `"150ms"` without swallowing adjacent Han/Kana characters.
    cjk_after_unit_res = resolve_beat_cues_and_lead_frames(
        "延迟150ms[c]继续",
        beat_start_ms=0,
        beat_duration_ms=2200,
        fps=30,
        visual_lead_ms=150,
        alignments=(
            WordAlignment("延迟", 0, 360, char_start=0),
            WordAlignment("一百五十毫秒", 360, 1260, char_start=2),
            WordAlignment("继续", 1480, 1860),
        ),
    )
    assert dict(cjk_after_unit_res.cue_audio_ms)["c"] == 1480

    raised_dup_cue = False
    try:
        extract_cues_and_clean_text("First [dup] ray and second [dup] ray")
    except ValueError:
        raised_dup_cue = True
    assert raised_dup_cue, "Expected ValueError on duplicate [cue] tag"

    # Graceful fallback when backup TTS provider omits WordBoundary items.
    fallback_resolved = resolve_beat_cues_and_lead_frames(
        raw_script,
        beat_start_ms=3000,
        beat_duration_ms=4500,
        fps=30,
        visual_lead_ms=150,
        alignments=(),
    )
    assert fallback_resolved.used_fallback_interpolation
    fb_frame = dict(fallback_resolved.cue_visual_lead_frames)["refract"]
    assert resolved.start_frame < fb_frame < resolved.end_frame - 10

    # 2. Cognitive breathing window & dual-channel modality overload checks.
    healthy_beat = BeatPacingSpec(
        spoken_text=raw_script,
        on_stage_visible_text="θ₁  θ₂",
        beat_duration_ms=4500,
        last_motion_settle_ms=3950,
        concurrent_visual_transients=2,
    )
    healthy_report = audit_beat_cognitive_pacing(healthy_beat)
    assert healthy_report.is_well_paced, healthy_report.violations
    assert healthy_report.breathing_hold_ms == 550

    # Mixed CJK-English technical narration ("Transformer", "Softmax") counts English terms as word
    # tokens rather than 18 separate CJK syllables, passing comfortably at 4.5s duration.
    bilingual_beat = BeatPacingSpec(
        spoken_text="当 Transformer 的 Softmax 注意力权重收敛时",
        on_stage_visible_text="Softmax",
        beat_duration_ms=4500,
        last_motion_settle_ms=4000,
        concurrent_visual_transients=1,
    )
    bilingual_report = audit_beat_cognitive_pacing(bilingual_beat)
    assert bilingual_report.is_well_paced, bilingual_report.violations
    assert bilingual_report.stage_text_ratio <= 0.22

    # Normal instructional Japanese narration (25 Kana moras in 4.0s = 6.25 moras/s <= 8.0, plus `々`/`〇`
    # iteration and ideographic zero characters) passes, whereas rapid 37-character Japanese narration
    # crammed into 2.0s (18.5 chars/s) and over-speed CJK Extension-B Han ideographs are rejected.
    healthy_japanese_beat = BeatPacingSpec(
        spoken_text="ひかりがみずのなかへすすむときにおおきくまがります",
        on_stage_visible_text="θ₁",
        beat_duration_ms=4000,
        last_motion_settle_ms=3500,
        concurrent_visual_transients=1,
    )
    healthy_jp_report = audit_beat_cognitive_pacing(healthy_japanese_beat)
    assert healthy_jp_report.is_well_paced, healthy_jp_report.violations
    assert 6.2 <= healthy_jp_report.units_per_second <= 6.3

    iter_zero_jp_report = audit_beat_cognitive_pacing(
        BeatPacingSpec(
            spoken_text="人々は〇〇を見る",
            on_stage_visible_text="x",
            beat_duration_ms=2000,
            last_motion_settle_ms=1500,
        )
    )
    assert iter_zero_jp_report.is_well_paced, iter_zero_jp_report.violations
    assert iter_zero_jp_report.units_per_second == 4.0

    fast_japanese_mutant = BeatPacingSpec(
        spoken_text="これはとても速いナレーションで画面の切り替えが追いつかないテストケースです",
        on_stage_visible_text="θ",
        beat_duration_ms=2000,
        last_motion_settle_ms=1500,
        concurrent_visual_transients=1,
    )
    fast_jp_report = audit_beat_cognitive_pacing(fast_japanese_mutant)
    assert not fast_jp_report.is_well_paced
    assert "excessive_spoken_syllable_density" in fast_jp_report.violations
    assert fast_jp_report.units_per_second == 18.5

    ext_b_report = audit_beat_cognitive_pacing(
        BeatPacingSpec(
            spoken_text="𠀀𠀁𠀂𠀃𠀄𠀅𠀆𠀇𠀈𠀉𠀊𠀋𠀌𠀍",
            on_stage_visible_text="x",
            beat_duration_ms=2000,
            last_motion_settle_ms=1500,
        )
    )
    assert not ext_b_report.is_well_paced
    assert "excessive_spoken_syllable_density" in ext_b_report.violations

    overloaded_zero_hold_mutant = BeatPacingSpec(
        spoken_text="观察水面交点折射光线向远离法线方向偏折而且入射角继续增大时会发生全反射现象全部能量反射回水中",
        on_stage_visible_text="观察水面交点折射光线向远离法线方向偏折而且入射角继续增大时发生全反射",
        beat_duration_ms=3200,
        last_motion_settle_ms=3150,
        concurrent_visual_transients=4,
    )
    bad_pacing = audit_beat_cognitive_pacing(overloaded_zero_hold_mutant)
    assert not bad_pacing.is_well_paced
    assert "missing_post_climax_breathing_window" in bad_pacing.violations
    assert "excessive_spoken_syllable_density" in bad_pacing.violations
    assert "redundant_on_stage_transcript_wall" in bad_pacing.violations
    assert "split_attention_concurrent_transients" in bad_pacing.violations

    # 3. Tri-phase + boundary-anchored gap-bounded sampling & static "fake video PPT" interception.
    # Exact integer floor division prevents `int(90 * 0.70) == 62` float drift at L = 90, 180, 360.
    assert tri_phase_beat_frames(0, 90) == (13, 63, 82)
    assert tri_phase_beat_frames(0, 180) == (27, 126, 165)
    beats = ((0, 120), (120, 120))
    assert tri_phase_beat_frames(0, 120) == (18, 84, 110)
    assert tri_phase_beat_frames(120, 120) == (138, 204, 230)
    planned_samples = plan_motion_sample_frames(beats, fps=30, max_freeze_seconds=3.0)
    assert planned_samples[0] == 0 and planned_samples[-1] == 239
    assert planned_samples == tuple(sorted(set(planned_samples)))
    assert all(
        planned_samples[i + 1] - planned_samples[i] <= 9 for i in range(len(planned_samples) - 1)
    )

    frozen_raster = _render_synthetic_ray_raster(0.5)
    frozen_map = {f: frozen_raster for f in planned_samples}
    frozen_audit = audit_multi_frame_motion(beats, frozen_map, fps=30)
    assert not frozen_audit.is_genuine_motion
    assert frozen_audit.max_diff == 0.0

    # Long 80-second fully frozen clip (`2400` frames at `30 fps`) must finish linearly in a few ms
    # without O(R^2) tail re-scanning.
    class _CountingRaster(Sequence[int]):
        def __init__(self, data: tuple[int, ...]) -> None:
            self._data = data
            self.iter_reads = 0

        @overload
        def __getitem__(self, index: int) -> int: ...

        @overload
        def __getitem__(self, index: slice) -> Sequence[int]: ...

        def __getitem__(self, index: int | slice) -> int | Sequence[int]:
            return self._data[index]

        def __len__(self) -> int:
            return len(self._data)

        def __iter__(self) -> Iterator[int]:
            self.iter_reads += 1
            return iter(self._data)

    long_80s_beats = tuple((i * 300, 300) for i in range(8))
    long_80s_samples = plan_motion_sample_frames(long_80s_beats, fps=30, max_freeze_seconds=3.0)
    read_cap = 4 * len(long_80s_samples) + 20
    counted_frozen = _CountingRaster(frozen_raster)
    long_80s_audit = audit_multi_frame_motion(
        long_80s_beats, {f: counted_frozen for f in long_80s_samples}, fps=30
    )
    assert not long_80s_audit.is_genuine_motion
    assert counted_frozen.iter_reads <= read_cap

    # Long 80-second plateau exiting via a 2-step zero-initial-velocity smoothstep ramp (single-step
    # diff ~ 0.00084 < 0.0015, 2-step cumulative diff ~ 0.00168 >= 0.0015) and sub-threshold micro-noise
    # plateau + smoothstep ramp must both stay strictly linear `O(R)` without `O(R^2)` prefix re-scans.
    n_pix = len(frozen_raster)
    smooth_tail_rasters: dict[int, _CountingRaster] = {}
    for idx, frame in enumerate(long_80s_samples):
        buf = list(frozen_raster)
        if idx >= 275:
            shift = min(4, idx - 274)
            for p_idx in range(493):
                buf[p_idx] = max(0, buf[p_idx] - shift)
        smooth_tail_rasters[frame] = _CountingRaster(tuple(buf))
    smooth_tail_audit = audit_multi_frame_motion(long_80s_beats, smooth_tail_rasters, fps=30)
    smooth_tail_reads = sum(r.iter_reads for r in smooth_tail_rasters.values())
    assert not smooth_tail_audit.is_genuine_motion
    assert smooth_tail_audit.max_freeze_duration_s > 78.0
    assert smooth_tail_reads <= read_cap

    noisy_smooth_rasters: dict[int, _CountingRaster] = {}
    for idx, frame in enumerate(long_80s_samples):
        buf = list(frozen_raster)
        # Deterministic sub-threshold encoder/dither micro-noise (~0.00031..0.00055 < 0.0015) on plateau
        # followed by a continuous sub-threshold-step smooth pan (0.00061 per step, zero hard jumps).
        offset = (idx * 37) % 520
        delta_noise = 1 if (idx % 2 == 0) else -1
        for p_idx in range(offset, offset + 180):
            buf[p_idx] = min(255, max(0, buf[p_idx] + delta_noise))
        if idx > 150:
            total_shift = (idx - 150) * 360
            span = n_pix - 1000
            full_layers = total_shift // span
            rem_px = total_shift % span
            for p_idx in range(1000, n_pix):
                step_drop = full_layers + (1 if (p_idx - 1000) < rem_px else 0)
                buf[p_idx] = max(0, buf[p_idx] - step_drop)
        noisy_smooth_rasters[frame] = _CountingRaster(tuple(buf))
    noisy_smooth_audit = audit_multi_frame_motion(long_80s_beats, noisy_smooth_rasters, fps=30)
    noisy_smooth_reads = sum(r.iter_reads for r in noisy_smooth_rasters.values())
    assert not noisy_smooth_audit.is_genuine_motion
    assert 42.5 <= noisy_smooth_audit.max_freeze_duration_s <= 44.0
    assert noisy_smooth_reads <= read_cap

    # Non-monotone swing-back (`R = 960`, unaligned segment start + noisy plateau + swing to `-0.6 T`
    # and back past `+1.0 T`, plus 20-cycle sub-threshold pendulum wave) must cache interior witnesses,
    # retain refreshed pivot caches, and stay strictly within the `4 * R + 20` linear read budget.
    swing_beats = ((0, 960),)
    swing_samples = plan_motion_sample_frames(swing_beats, fps=30, max_freeze_seconds=0.3)
    assert len(swing_samples) == 960
    swing_read_cap = 4 * len(swing_samples) + 20
    swing_base = [128] * 240
    plateau_swing_rasters: dict[int, _CountingRaster] = {}
    for idx, frame in enumerate(swing_samples):
        buf = list(swing_base)
        if idx in (4, 9):
            for p_idx in range(120):
                buf[p_idx] += 2
        else:
            if idx == 10:
                pos = 0
            elif idx <= 480:
                pos = 56
            elif idx <= 485:
                pos = max(-56, 56 - (idx - 480) * 24)
            elif idx <= 492:
                pos = min(104, -56 + (idx - 485) * 24)
            else:
                pos = 104
            step_delta = 1 if pos >= 0 else -1
            for p_idx in range(abs(pos)):
                buf[p_idx] += step_delta
            if 11 <= idx <= 480 and (idx % 2 == 1):
                for p_idx in range(150, 164):
                    buf[p_idx] += 1
        plateau_swing_rasters[frame] = _CountingRaster(tuple(buf))
    plateau_swing_audit = audit_multi_frame_motion(
        swing_beats, plateau_swing_rasters, fps=30, max_freeze_seconds=0.3
    )
    plateau_swing_reads = sum(r.iter_reads for r in plateau_swing_rasters.values())
    assert not plateau_swing_audit.is_genuine_motion
    assert plateau_swing_audit.max_freeze_duration_s >= 15.5
    assert plateau_swing_reads <= swing_read_cap

    pendulum_rasters: dict[int, _CountingRaster] = {}
    for idx, frame in enumerate(swing_samples):
        buf = list(swing_base)
        pos = int(62 * math.sin(idx * 0.22)) if idx < 940 else 110
        step_delta = 1 if pos >= 0 else -1
        for p_idx in range(abs(pos)):
            buf[p_idx] += step_delta
        pendulum_rasters[frame] = _CountingRaster(tuple(buf))
    pendulum_audit = audit_multi_frame_motion(
        swing_beats, pendulum_rasters, fps=30, max_freeze_seconds=0.3
    )
    pendulum_reads = sum(r.iter_reads for r in pendulum_rasters.values())
    assert not pendulum_audit.is_genuine_motion
    assert pendulum_reads <= swing_read_cap

    def _healthy_two_beat_progress(frame: int) -> float:
        # Beat 1 (0..120): evolves 0..84 (0.05 -> 0.62), then holds 84..119 (1.17s <= 1.5s breathing hold).
        # Beat 2 (120..240): evolves 120..204 (0.62 -> 1.00), then holds 204..239 (1.17s <= 1.5s breathing hold).
        if frame < 84:
            return 0.05 + 0.57 * (frame / 84.0)
        if frame < 120:
            return 0.62
        if frame < 204:
            return 0.62 + 0.38 * ((frame - 120) / 84.0)
        return 1.00

    evolving_map = {
        f: _render_synthetic_ray_raster(_healthy_two_beat_progress(f)) for f in planned_samples
    }
    evolving_audit = audit_multi_frame_motion(beats, evolving_map, fps=30)
    assert evolving_audit.is_genuine_motion
    assert evolving_audit.active_beat_transitions_moving == 2
    assert evolving_audit.max_freeze_duration_s <= 1.5

    # Unsorted beat_intervals input must yield identical chronologically sorted frames and freeze duration.
    partial_freeze_beats = ((0, 120), (120, 150))
    partial_samples = plan_motion_sample_frames(partial_freeze_beats, fps=30)
    partial_freeze_map = {
        f: _render_synthetic_ray_raster(0.18 + 0.44 * min(1.0, f / 84.0)) for f in partial_samples
    }
    partial_freeze_audit = audit_multi_frame_motion(
        partial_freeze_beats, partial_freeze_map, fps=30
    )
    unsorted_freeze_audit = audit_multi_frame_motion(
        ((120, 150), (0, 120)), partial_freeze_map, fps=30
    )
    assert not partial_freeze_audit.is_genuine_motion
    assert partial_freeze_audit.max_freeze_duration_s > 5.0
    assert unsorted_freeze_audit == partial_freeze_audit

    # Standard 4.0-second single-beat `enter-and-freeze` mutant: moves only during frames 0..19 (0.67s),
    # then freezes across frames 20..119 (100 frames = 3.33s > 3.0s). Must be rejected!
    four_sec_beat = ((0, 120),)
    four_sec_samples = plan_motion_sample_frames(four_sec_beat, fps=30, max_freeze_seconds=3.0)
    four_sec_freeze_map = {
        f: _render_synthetic_ray_raster(min(1.0, f / 19.0)) for f in four_sec_samples
    }
    four_sec_freeze_audit = audit_multi_frame_motion(four_sec_beat, four_sec_freeze_map, fps=30)
    assert not four_sec_freeze_audit.is_genuine_motion
    assert four_sec_freeze_audit.max_freeze_duration_s > 3.0

    # Long 10-second `enter-and-freeze` mutants: (a) 1.8..10.0s freeze (8.2s), (b) mid-beat 46..182 freeze
    # (4.57s) followed by late motion, and (c) tail 184..299 freeze (3.87s). All three must be rejected!
    long_beat = ((0, 300),)
    long_samples = plan_motion_sample_frames(long_beat, fps=30, max_freeze_seconds=3.0)
    long_enter_freeze_map = {
        f: _render_synthetic_ray_raster(min(1.0, f / 54.0)) for f in long_samples
    }
    long_enter_freeze_audit = audit_multi_frame_motion(long_beat, long_enter_freeze_map, fps=30)
    assert not long_enter_freeze_audit.is_genuine_motion
    assert long_enter_freeze_audit.max_freeze_duration_s > 7.5

    mid_freeze_map = {
        f: _render_synthetic_ray_raster(
            0.45 * (f / 45.0)
            if f <= 45
            else (0.45 if f <= 182 else 0.45 + 0.55 * ((f - 182) / 117.0))
        )
        for f in long_samples
    }
    assert not audit_multi_frame_motion(long_beat, mid_freeze_map, fps=30).is_genuine_motion

    tail_freeze_map = {f: _render_synthetic_ray_raster(min(1.0, f / 183.0)) for f in long_samples}
    assert not audit_multi_frame_motion(long_beat, tail_freeze_map, fps=30).is_genuine_motion

    # Cross-beat `enter-and-freeze` mutant: freezes from frame 20 (0.67s) to frame 139 (4.63s, 3.97s > 3.0s).
    cross_beat_freeze_map = {
        f: _render_synthetic_ray_raster(
            0.25 * (f / 20.0)
            if f <= 20
            else (0.25 if f <= 139 else 0.25 + 0.75 * min(1.0, (f - 139) / 65.0))
        )
        for f in planned_samples
    }
    cross_beat_audit = audit_multi_frame_motion(beats, cross_beat_freeze_map, fps=30)
    assert not cross_beat_audit.is_genuine_motion
    assert cross_beat_audit.max_freeze_duration_s > 3.5

    # Jump-cut PPT slide mutants: both two 3.5-second static slides AND four short 1.8-second static slides
    # (`active_beat_transitions_moving == 0`) must be rejected.
    jump_cut_beats = ((0, 105), (105, 105))
    slide_a = _render_synthetic_ray_raster(0.25)
    slide_b = _render_synthetic_ray_raster(0.85)
    jump_cut_map = {
        f: (slide_a if f < 105 else slide_b)
        for f in plan_motion_sample_frames(jump_cut_beats, fps=30)
    }
    jump_cut_audit = audit_multi_frame_motion(jump_cut_beats, jump_cut_map, fps=30)
    assert not jump_cut_audit.is_genuine_motion

    short_ppt_beats = ((0, 54), (54, 54), (108, 54), (162, 54))
    short_slides = tuple(_render_synthetic_ray_raster(p) for p in (0.15, 0.40, 0.68, 0.95))
    short_ppt_map = {
        f: short_slides[min(3, f // 54)] for f in plan_motion_sample_frames(short_ppt_beats, fps=30)
    }
    short_ppt_audit = audit_multi_frame_motion(short_ppt_beats, short_ppt_map, fps=30)
    assert short_ppt_audit.active_beat_transitions_moving == 0
    assert not short_ppt_audit.is_genuine_motion

    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert elapsed_ms < 1000.0
    print(
        f"Visual-lead, cognitive-pacing & static-frame probe passed in {elapsed_ms:.2f} ms "
        f"(lead_frame={lead_frame} vs audio_frame={round(cue_ms * 30 / 1000.0)}, "
        f"evolving_max_diff={evolving_audit.max_diff:.4f})"
    )


if __name__ == "__main__":
    run_probe()
