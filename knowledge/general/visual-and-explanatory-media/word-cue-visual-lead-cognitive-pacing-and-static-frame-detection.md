<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Word-Boundary Visual Lead, Cognitive Breathing Windows, and Tri-Phase Frame Diffs Prevent Desynchronized Static Explainer Videos

Hardcoding animation frame numbers before speech synthesis or locking visual highlights to exact word onset causes voiceover truncation, late visual signaling behind ocular saccade latency, abrupt zero-hold scene cuts, and frozen slide-show videos masquerading as animations. Synthesizing narration first to map inline `[cue]` anchors via word-boundary timestamps with a 120 to 200 millisecond visual lead, reserving a 350 to 600 millisecond post-climax breathing window, and auditing three canonical frames per beat (15%, 70%, and 92%) for pixel evolution keeps audio-visual pacing tight and eliminates static fake videos.

## Motivation

Explanatory video pipelines and multi-agent lecture generators [6, 7] frequently pass code compilation and TTS synthesis checks while delivering exhausting or deceptive viewer experiences due to three temporal defects:

1. Audio-visual drift and backward visual lag: when a script hardcodes `[0, 90]` frame intervals before generating speech, natural TTS prosody shifts clause durations so formulas disappear mid-sentence [3, 4]. Even when locked to exact word onset ($0\text{ ms}$ offset), a newly appearing pointer or highlight lags the learner's gaze because human eyes require 150 to 200 milliseconds of reactive saccade latency to locate and foveate the signaled region [1, 2].
2. Zero-hold cuts versus cognitive overload: animations that finish morphing an equation on the exact final frame of a beat (`100%`) cut away before working memory can register the result [1, 5], whereas packing continuous speech above 4.2 words per second, 5.8 Chinese Han syllables per second, or 8.0 Japanese Kana moras per second [9, 10] alongside on-canvas transcript walls violates Mayer's Modality and Redundancy principles [1].
3. Frozen "fake video PPT" slides: single-midpoint screenshot checks (`50%` of clip duration) pass static diagrams pasted inside a `<Player>` container that sit completely motionless across 15 seconds of voiceover [5, 8].

Coupling audio-first word-boundary scheduling with tri-phase frame-difference verification resolves all three defects deterministically at zero VLM token cost.

## Applicability

Stratify audio-visual synchronization and temporal verification across three portability tiers:

```text
Spoken script with [cue] tags --> Strip tags -> TTS synthesis -> WordBoundary interpolation
                              --> Schedule visual cue at (t_cue - 150 ms) + >= 400 ms end hold
                              --> Sample beat frames at 15%, 70%, 92% -> pixel/DOM diff gate
```

1. Cross-engine universal invariants: audio-first timeline sizing, inline `[cue]` bookmark stripping prior to TTS synthesis [3], reactive-saccade visual lead $\Delta t_{\text{lead}} \in [120, 200]\text{ ms}$ [1, 2], post-climax breathing holds $\Delta t_{\text{hold}} \in [350, 600]\text{ ms}$ [5], dual-channel separation (concise visual symbols on stage, full spoken caption outside the canvas [1]), and tri-phase (15%, 70%, and 92%) inter-frame motion verification apply across Remotion, Motion Canvas, Revideo, Manim, and HTML5 Canvas players.
2. Sub-15-second probe recalibration parameters: frame-integer offsets $\Delta F_{\text{lead}} = \mathrm{round}(\Delta t_{\text{lead}} \cdot \mathrm{fps} / 1000)$ scale linearly with frame rate (4 to 6 frames at 30 fps, or 8 to 12 frames at 60 fps), and comfortable speech density ranges combine additively across Chinese Han ideographs (3.2 to 5.2 syllables/s, ceiling 5.8 syllables/s [9]), Japanese Hiragana/Katakana moras (5.3 to 7.5 moras/s across instructional and broadcast speech, ceiling 8.0 moras/s [9, 10]), and space-delimited word scripts such as English and Korean Hangul eojeol (2.2 to 3.6 words/s, ceiling 4.2 words/s).
3. Provider timestamp and normalization contracts: neural TTS streams such as Edge TTS emit 100-nanosecond WordBoundary events with explicit character start offsets (`text_offset`) while omitting the source character end offset. Pass `char_start` directly whenever the synthesizer expands digits, percentages, tight ASCII units ("150ms", "2.5x", "30km/s"), or technical identifiers ("C++", "C#"); consecutive spoken tokens sharing the same `char_start`, such as "100" spoken as "one" and "hundred" or "3.5%" spoken as two Chinese tokens, merge into one source interval bounded by the next aligned token onset and clean-text punctuation rather than spoken word length. Providers returning raw audio bytes without word alignments fall back to punctuation-weighted character-offset interpolation over the measured beat duration [3].

## Principles and Analysis

### Ocular Saccade Latency and Audio-First `[cue]` Visual Lead

Under Richard Mayer's Signaling and Temporal Contiguity principles [1], learners integrate spoken explanations with dynamic diagrams most effectively when their foveal gaze rests on the target component at the moment the auditory keyword arrives. In human visuo-motor physiology, an exogenous peripheral visual transient triggers a reactive ocular saccade after latency $\tau_{\text{sac}} \approx 150\text{ to }200\text{ ms}$ plus 25 to 45 milliseconds of saccadic flight [2].

Let $t_{\text{word}}$ denote the synthesized audio timestamp (in milliseconds) at which the narrator begins pronouncing a target domain noun or causal verb marked by `[cue]` in the authoring script. Triggering the visual highlight, arrow growth, or camera focus push at $t_{\text{vis}}$ ahead of $t_{\text{word}}$ compensates for $\tau_{\text{sac}}$:

$$
t_{\text{vis}} = \max\!\bigl(t_{\text{beat,start}},\; t_{\text{word}} - \Delta t_{\text{lead}}\bigr), \qquad \Delta t_{\text{lead}} \in [120, 200]\text{ ms}
$$

When the TTS engine returns ordered word alignments $\{(c_{k,\text{start}}, c_{k,\text{end}}, t_{k,\text{start}}, t_{k,\text{end}})\}_{k=0}^{M-1}$ pairing clean-text character spans $[c_{k,\text{start}}, c_{k,\text{end}})$ (either directly via provider `text_offset` fields or via bounded-lookahead word-boundary matching so normalized digits never jump ahead to later duplicate words) with audio intervals $[t_{k,\text{start}}, t_{k,\text{end}}]$, let $k$ be the first token with $c^* < c_{k,\text{end}}$. Any bookmark `[name]` placed at token onset, after leading beat silence, or across an inter-word prosodic pause ($c^* \le c_{k,\text{start}}$) resolves directly to $t_{k,\text{start}}$, whereas bookmarks strictly inside a compound multi-character token ($c_{k,\text{start}} < c^* < c_{k,\text{end}}$) interpolate linearly (`TimeInterpolator` [3]):

$$
\hat{t}(c^*) = \begin{cases} t_{k,\text{start}}, & c^* \le c_{k,\text{start}} \\[4pt] t_{k,\text{start}} + \dfrac{c^* - c_{k,\text{start}}}{c_{k,\text{end}} - c_{k,\text{start}}} \bigl(t_{k,\text{end}} - t_{k,\text{start}}\bigr), & c_{k,\text{start}} < c^* < c_{k,\text{end}} \end{cases}
$$

When a fallback TTS provider omits word boundaries ($M = 0$), assigning relative character weights of 3.2 to sentence-final stops, 2.0 to clause commas, 0.35 to whitespace, and 1.0 to lexical characters estimates $\hat{t}(c^*)$ smoothly across $[t_{\text{beat,start}}, t_{\text{beat,end}}]$ without crashing downstream frame functions [3].

### Cognitive Breathing Windows and Dual-Channel Load Bounds

Working memory requires an explicit consolidation pause after an equation transformation or geometric climax lands [1, 5]. For a beat spanning $[t_{\text{start}}, t_{\text{end}}]$ with duration $D_b = t_{\text{end}} - t_{\text{start}}$, let $t_{\text{settle}}$ denote the timestamp when the final primary motion or camera pan in that beat reaches its settled pose. Enforce two temporal pacing invariants:

1. Post-climax breathing window: $D_{\text{hold}} = t_{\text{end}} - t_{\text{settle}} \ge \Delta t_{\text{hold,min}}$ with $\Delta t_{\text{hold,min}} \in [350, 600]\text{ ms}$ (at least 11 to 18 frames at 30 fps), and extend total clip frames by $+450\text{ ms}$ beyond the final audio sample so trailing syllables and final visual state never clip abruptly.
2. Dual-channel cognitive density bound: keep simultaneously active uncoordinated visual transients $K_{\text{trans}} \le 2$, segment multilingual text into Chinese Han ideographs $N_{\text{han}}$, Japanese Kana moras $N_{\text{kana}}$, and space-delimited word tokens $N_{\text{word}}$ (such as English and Korean Hangul) so on-stage semantic token ratio stays $\le 0.22$ (`22%` once stage text exceeds 4 tokens, delegating verbatim captions to an external subtitle bar [1, 4]), and enforce additive speaking-pace load $(N_{\text{han}} / D_b) / 5.8 + (N_{\text{kana}} / D_b) / 8.0 + (N_{\text{word}} / D_b) / 4.2 \le 1.0$ [9, 10].

### Tri-Phase Per-Beat Sampling and Frozen Fake-Video Detection

Sampling a single midpoint frame (`50%`) misses both early overlap transients and multi-beat static slides. For each beat $b$ with frame interval $[F_{b,0}, F_{b,1})$ and length $L_b = F_{b,1} - F_{b,0}$, sample three canonical phase frames:

$$
F_{b,\text{enter}} = F_{b,0} + \lfloor 0.15 L_b \rfloor, \qquad F_{b,\text{climax}} = F_{b,0} + \lfloor 0.70 L_b \rfloor, \qquad F_{b,\text{hold}} = F_{b,0} + \lfloor 0.92 L_b \rfloor
$$

Here $15\%$ inspects visual-lead signaling and entrance staging, $70\%$ inspects the settled primary diagram or morphed formula for AABB collisions, and $92\%$ verifies the post-climax breathing hold. To eliminate leading/trailing blind spots and discrete step quantization leaks (while staying invariant to unsorted beat inputs), unconditionally anchor clip boundaries $F_{\min} = \min_b F_{b,0}$ and $F_{\max} = \max_b (F_{b,0} + L_b - 1)$ alongside all beat checkpoints, sort their union strictly in ascending order $F^{(0)} < F^{(1)} < \dots < F^{(R-1)}$, and subdivide any adjacent gap exceeding $\Delta F_{\max} = \max(1, \lfloor \frac{1}{10} \Delta t_{\text{freeze,cap}} \cdot \mathrm{fps} \rfloor)$ (9 frames or 0.30 s at 30 fps for $\Delta t_{\text{freeze,cap}} = 3.0\text{ s}$). Across consecutive sampled stage rasters $I^{(r)}, I^{(r+1)} \in [0, 255]^{H \times W \times C}$ (cropping out any external player scrubber or subtitle bar [5]), define the normalized L1 inter-frame pixel difference:

$$
\Delta_{\text{pix}}\bigl(I^{(r)}, I^{(r+1)}\bigr) = \frac{1}{255 \cdot H W C} \sum_{y,x,c} \bigl|I^{(r)}_{y,x,c} - I^{(r+1)}_{y,x,c}\bigr|
$$

For each maximal contiguous static window $F^{(a)}, \dots, F^{(b)}$ ($b > a$) where both adjacent steps $\Delta_{\text{pix}}(I^{(r-1)}, I^{(r)}) < \epsilon_{\text{static}}$ and cumulative drift from the window anchor $\Delta_{\text{pix}}(I^{(a)}, I^{(r)}) < \epsilon_{\text{static}}$ hold for all $r \in (a, b]$ ($\epsilon_{\text{static}} \approx 0.0015$ [5], keeping slow continuous motion scale-invariant as $\Delta F_{\max}$ shrinks), let $F_{\text{prev}} = F^{(a-1)} + 1$ when $a > 0$ (else $F^{(0)}$) and $F_{\text{next}} = F^{(b+1)} - 1$ when $b < R - 1$ (else $F^{(R-1)}$). The observed static span $\Delta t_{\text{obs}} = (F^{(b)} - F^{(a)}) / \mathrm{fps}$ and discrete upper-bound span $\Delta t_{\text{upper}} = (F_{\text{next}} - F_{\text{prev}}) / \mathrm{fps}$ bracket the true freeze duration within $2(\Delta F_{\max} - 1) / \mathrm{fps} < 0.20\,\Delta t_{\text{freeze,cap}}$. Because $\Delta_{\text{pix}}$ is a metric on $[0, 255]^{H \times W \times C}$ and any later anchor $a' > a$ with right endpoint $b' \le b$ yields strictly smaller observed and upper-bound spans, combining monotone right-endpoint dominance with forward path-sum jumps, remembered interior violation witnesses, and lazy reference-pivot block maxima evaluates $\max_{[a, b]} \Delta t_{\text{upper}}$ in $O(R)$ raster comparisons across plateaus, sub-threshold micro-noise, zero-velocity smoothstep ramps, and non-monotone swing-back trajectories. Arbitrary $H W C$-dimensional L1 inputs still retain an $O(R^2)$ theoretical worst-case metric-comparison bound on adversarial orthogonal vectors. On any clip of duration $\ge \Delta t_{\text{freeze,cap}}$, reject the stage as a frozen or jump-cut "fake video PPT" whenever $\max_{[a, b]} \Delta t_{\text{upper}} > \Delta t_{\text{freeze,cap}}$ (guaranteeing 100% capture of freezes $> 3.0\text{ s}$ while passing every pedagogical hold $\le 2.4\text{ s}$), whenever any multi-second beat ($L_b / \mathrm{fps} \ge 2.0\text{ s}$) lacks 15% to 70% evolution, or whenever fewer than $\lceil B / 2 \rceil$ beats evolve across 15% to 70% (blocking short-beat jump-cut static slide decks).

## Method and Implementation

The companion directory provides the `[cue]` bookmark extractor, word-boundary and fallback interpolator, visual-lead beat scheduler, cognitive load auditor, and tri-phase static-frame detector in [visual_lead_and_frame_audit.py](./word-cue-visual-lead-cognitive-pacing-and-static-frame-detection/visual_lead_and_frame_audit.py), pinned upstream coordinates in [code_refs.md](./word-cue-visual-lead-cognitive-pacing-and-static-frame-detection/code_refs.md), and a sub-second falsification probe in [verify_probe.py](./word-cue-visual-lead-cognitive-pacing-and-static-frame-detection/verify_probe.py):

```python
from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass

_CUE_TAG_RE = re.compile(r"\[([a-zA-Z][a-zA-Z0-9_-]{0,31})\]")


@dataclass(frozen=True, slots=True)
class WordAlignment:
    """Word-boundary timestamp interval in ms relative to beat start (with optional char span)."""

    text: str
    start_ms: int
    end_ms: int
    char_start: int | None = None
    char_end: int | None = None


def extract_cues_and_clean_text(marked_text: str) -> tuple[str, dict[str, int]]:
    """Strip unique inline `[cue]` tags (collapsing splice double spaces) and record clean offsets."""
    cues: dict[str, int] = {}
    clean_parts: list[str] = []
    clean_len = 0
    cursor = 0
    after_tag = False
    for match in _CUE_TAG_RE.finditer(marked_text):
        cue_name = match.group(1)
        if cue_name in cues:
            raise ValueError(f"Duplicate [cue] tag {cue_name!r} in marked_text.")
        segment = marked_text[cursor : match.start()]
        if after_tag and clean_parts and clean_parts[-1][-1].isspace():
            segment = segment.lstrip(" \t")
        if segment:
            clean_parts.append(segment)
            clean_len += len(segment)
        cues[cue_name] = clean_len
        cursor = match.end()
        after_tag = True
    tail = marked_text[cursor:]
    if after_tag and clean_parts and clean_parts[-1][-1].isspace():
        tail = tail.lstrip(" \t")
    if tail:
        clean_parts.append(tail)
    raw_clean = "".join(clean_parts)
    leading_ws = len(raw_clean) - len(raw_clean.lstrip())
    stripped_clean = raw_clean.strip()
    shifted = {
        name: min(len(stripped_clean), max(0, pos - leading_ws)) for name, pos in cues.items()
    }
    return stripped_clean, shifted


def tri_phase_beat_frames(start_frame: int, duration_in_frames: int) -> tuple[int, int, int]:
    """Return `(enter_15pct, climax_70pct, hold_92pct)` frame indices for one beat."""
    if start_frame < 0 or duration_in_frames <= 0:
        raise ValueError("Require start_frame >= 0 and duration_in_frames > 0.")
    last = start_frame + duration_in_frames - 1
    return (
        min(last, start_frame + (duration_in_frames * 15) // 100),
        min(last, start_frame + (duration_in_frames * 70) // 100),
        min(last, start_frame + (duration_in_frames * 92) // 100),
    )


def plan_motion_sample_frames(
    beat_intervals: Sequence[tuple[int, int]], *, fps: int = 30, max_freeze_seconds: float = 3.0
) -> tuple[int, ...]:
    """Return strictly sorted, boundary-anchored beat sample frames (`gap <= max_freeze_seconds / 10`)."""
    max_gap = max(1, int((max_freeze_seconds * fps) / 10.0))
    min_s = min(s for s, _ in beat_intervals)
    max_e = max(s + d for s, d in beat_intervals)
    anchors = sorted(
        {min_s, max_e - 1, *(f for s, d in beat_intervals for f in tri_phase_beat_frames(s, d))}
    )
    samples = set(anchors)
    for idx in range(len(anchors) - 1):
        fa, fb = anchors[idx], anchors[idx + 1]
        if fb - fa > max_gap:
            steps = math.ceil((fb - fa) / float(max_gap))
            samples.update(fa + round(((fb - fa) * k) / float(steps)) for k in range(1, steps))
    return tuple(sorted(samples))


def mean_normalized_frame_diff(frame_a: Sequence[int], frame_b: Sequence[int]) -> float:
    """Compute normalized L1 pixel difference in `[0, 1]` between equal-length 8-bit rasters."""
    if not frame_a or len(frame_a) != len(frame_b):
        raise ValueError("Rasters must be non-empty and equal in length.")
    total = sum(abs(int(a) - int(b)) for a, b in zip(frame_a, frame_b, strict=True))
    return total / (255.0 * len(frame_a))
```

Execute the standalone falsification probe under zero-bytecode mode to verify `[cue]` extraction, word-boundary interpolation, fallback alignment without word timestamps, visual-lead compensation, cognitive overload rejection, and static fake-video PPT interception in sub-second wall time:

```bash
PYTHONDONTWRITEBYTECODE=1 uv run --no-sync python -B knowledge/general/visual-and-explanatory-media/word-cue-visual-lead-cognitive-pacing-and-static-frame-detection/verify_probe.py
```

## Experimental Setup

Empirical timing constants and verification architectures draw from four primary sources alongside local probe validation:

1. Human dual-channel multimedia experiments by Mayer [1] (Signaling, Temporal Contiguity, Modality, and Redundancy effect sizes across STEM animations) paired with reactive ocular saccade latency measurements ($150\text{ to }200\text{ ms}$) in human visuo-motor psychophysics [2].
2. Programmatic voiceover alignment implementations in manim-voiceover (character-offset `TimeInterpolator` over 100-nanosecond word boundaries [3]), Motion Canvas `waitUntil` audio time events [4], and Remotion caption timing schemas [4].
3. Empirical frame-by-frame motion-check postmortems on 44-to-47-shot Remotion explainer videos in `anything2explainer` (320-by-180 stage-only grayscale diff threshold, 3.0-second maximum freeze cap, and 30-frame post-settle hold rule [5]), alongside long-form theorem video evaluation in `TheoremExplainAgent` (240 STEM theorems [6]), Paper2Video [7], and MoVer [8].
4. Local companion falsification probe executed on Python 3.13 (CPU-only, sub-second wall time across macOS arm64 and x86_64 Linux) testing multilingual `[cue]` interpolation, provider fallback accuracy, pacing violations, and synthetic 8-bit raster freeze detection.

## Results and Boundaries

Enforcing audio-first `[cue]` visual leads, post-climax breathing holds, and tri-phase frame-diff checks eliminates desynchronization and static slide-show regressions:

| Temporal or Verification Mechanism | Unaligned / Single-Frame Baseline | Synchronized Tri-Phase Pipeline | Measured Effect or Boundary |
| --- | --- | --- | --- |
| Inline `[cue]` + `150 ms` visual lead [1, 2, 3] | Highlight lags spoken noun or hardcodes `frame=90` | Gaze lands on signaled target right at word onset | Absorbs `150-200 ms` reactive saccade latency; zero drift on script edits |
| Post-climax breathing window [1, 5] | Zero-hold cut (`settle-and-cut`) wipes formula on settle frame | `350-600 ms` (`11-18` frames at `30 fps`) steady hold | Preserves working-memory consolidation before scene transition [5] |
| Tri-phase (`15%`, `70%`, `92%`) pixel/DOM diff [5, 8] | Single `50%` midpoint frame passes frozen slides & misses `15%` clash | Enforces $\Delta t_{\text{upper}} \le 3.0\text{ s}$ + $\ge \lceil B/2 \rceil$ active `15% -> 70%` beats | Catches full, partial, `enter-and-freeze`, and jump-cut slides ($\Delta_{\text{pix}} < 0.0015$) |
| Dual-channel stage text pruning [1, 6] | Full narration paragraph duplicated inside stage canvas | Symbols/labels on stage; spoken text in external caption bar | Eliminates split-attention reading competition [1] |

### Recalibration Rules and Breakdown Boundaries

1. Stage-only raster cropping: if the raster crop includes an animated bottom progress bar or changing subtitle strip, a 100% static stage diagram can exceed $\epsilon_{\text{static}} = 0.0015$ solely from subtitle glyph changes [5]. Always measure $\Delta_{\text{pix}}$ and DOM visual signatures strictly inside the stage viewport container.
2. Deliberate pedagogical holds under 3.0 seconds: pausing motion for 0.4 to 1.5 seconds at the end of a derivation beat is a desirable breathing window (`70% -> 92%` within the same beat may legitimately hold steady), whereas zero stage evolution across `15% -> 70%` within an active beat or across consecutive multi-second beats indicates a frozen slide [5].

## Pitfalls and Troubleshooting

### Leaving Raw `[cue]` Tags Inside Synthesized TTS Text

Passing `"Observe how [refract] the ray bends"` directly to Edge TTS or Volcano TTS causes the synthesizer to speak the literal words "bracket refract bracket" aloud and shifts every subsequent word timestamp by 600 milliseconds [3]. Always strip `[cue]` tokens into a character-offset map before invoking the TTS provider and before rendering visible subtitles.

### Clamping Visual Lead Past Beat Start Without Preserving Morph Duration

When a `[cue]` bookmark sits on the very first word of a beat ($t_{\text{word}} - t_{\text{beat,start}} = 40\text{ ms}$), subtracting $\Delta t_{\text{lead}} = 150\text{ ms}$ clamps $t_{\text{vis}}$ to local frame `0`. Ensure the highlight's duration `[localStart, localStart + morphFrames]` shifts cleanly rather than compressing `morphFrames` toward zero.

### Inserting Artificial Floating Wobble Just to Cheat Static-Frame Gates

Adding meaningless continuous sine-wave bobbing (`translateY(sin(frame) * 6px)`) to static text bullets passes naive pixel-diff thresholds while increasing extraneous cognitive load [1, 5]. Every continuous motion must encode a domain verb (wavefront propagation, pointer sweep, phase-point evolution, or camera focus shift); if a card needs no temporal evolution, render a high-precision static SVG figure instead of a fake video.

### Failing Hard When a Backup TTS Provider Returns Empty Word Boundaries

Failover TTS providers or cached MP3 streams occasionally return valid audio bytes with `alignment = []` [3]. Never raise an unhandled exception on empty word boundaries; fall back automatically to punctuation-weighted character-offset interpolation over the measured MP3 beat duration `(start_ms, end_ms)`.

## Related Work

Richard Mayer's Cognitive Theory of Multimedia Learning [1] established empirical bounds on signaling, temporal contiguity, and modality separation. The `manim-voiceover` package [3] introduced inline bookmark character-offset interpolation over neural TTS word boundaries, while Motion Canvas [4] introduced interactive `waitUntil` audio time markers. TheoremExplainAgent [6] and Paper2Video [7] demonstrated multi-agent planning for narrated STEM and academic videos, while `anything2explainer` [5] and `MoVer` [8] established quantitative stage-only pixel-diff and logic gates against static or desynchronized motion graphics.

Within `knowledge/general/`, combine this temporal and audio-visual card with:

- Five-layer mineral color palettes, critically damped logarithmic cameras, and three-phase arc-lifted equation morphing in [layered-palette-damped-camera-and-collision-free-morphing](../visual-and-explanatory-media/layered-palette-damped-camera-and-collision-free-morphing.md).
- Direct active-verb narration rhythm and Given-New sentence cohesion in [topic-stress-flow-and-plain-human-prose](../technical-writing/topic-stress-flow-and-plain-human-prose.md).
- Sub-3-second real-artifact verification probes over mock unit tests in [real-data-probes-and-active-path-verification](../architecture-and-code/real-data-probes-and-active-path-verification.md).
- Conditional-prior verification when transferring timing thresholds across languages or frame rates in [conditional-priors-and-falsification-probes](../research-and-learning/conditional-priors-and-falsification-probes.md).

## References

- [1] Richard E. Mayer, "Multimedia Learning," 3rd ed., Cambridge University Press (2020), Signaling Principle, Temporal Contiguity Principle, Modality Principle, and Redundancy Principle. [DOI: 10.1017/9781316941355](https://doi.org/10.1017/9781316941355)
- [2] R. J. Leigh and David S. Zee, "The Neurology of Eye Movements," 5th ed., Oxford University Press (2015), Chapter 4 Saccadic Latency and Visuo-Motor Reaction Times (`150-200 ms`). [DOI: 10.1093/med/9780199969289.001.0001](https://doi.org/10.1093/med/9780199969289.001.0001)
- [3] Manim Community Developers, "manim-voiceover: Character-Offset `TimeInterpolator` and Inline Bookmark Synchronization (`tracker.py`)," GitHub Repository. [ManimCommunity/manim-voiceover@3dc0d95d (src/manim_voiceover/tracker.py)](https://github.com/ManimCommunity/manim-voiceover/blob/3dc0d95d2f1d9d0937872b3dd68c7b38c4dfc96a/src/manim_voiceover/tracker.py)
- [4] Motion Canvas and Remotion Contributors, "Audio Time Events (`time-events.mdx`) and Word-Level Caption Timing (`display-captions.md`)," GitHub Repositories. [motion-canvas/motion-canvas@7b91435c (packages/docs/docs/getting-started/time-events.mdx)](https://github.com/motion-canvas/motion-canvas/blob/7b91435c301d530351dcf5ebb91dd139c002e405/packages/docs/docs/getting-started/time-events.mdx); [remotion-dev/skills@2d814248 (skills/remotion-best-practices/remotion-captions/display-captions.md)](https://github.com/remotion-dev/skills/blob/2d814248b8204fd4ee081ec67a8d334f020a3b88/skills/remotion-best-practices/remotion-captions/display-captions.md)
- [5] Vincent Wei, "anything2explainer: Verb-Driven Continuous Motion, Post-Settle Hold Windows, and Stage-Only Static Frame Metrics (`reference/composition-and-light.md` and `reference/narration-guidance.zh.md`)," GitHub Repository. [Vincentwei1021/anything2explainer@107d6dc8 (reference/composition-and-light.md)](https://github.com/Vincentwei1021/anything2explainer/blob/107d6dc8d94584129e8c3c6fb2ae57b88d959ae9/reference/composition-and-light.md)
- [6] Max Ku, Thomas Chong, Jonathan Leung, Krish Shah, Alvin Yu, and Wenhu Chen, "TheoremExplainAgent: Towards Video-based Multimodal Explanations for LLM Theorem Understanding," Proceedings of ACL (2025). [arXiv:2502.19400](https://arxiv.org/abs/2502.19400); [TIGER-AI-Lab/TheoremExplainAgent@e9ece5db](https://github.com/TIGER-AI-Lab/TheoremExplainAgent/tree/e9ece5db7756b6ded8a812eceeb936cfd02aae21)
- [7] Zeyu Zhu, Kevin Qinghong Lin, and Mike Zheng Shou, "Paper2Video: Automatic Video Generation from Scientific Papers" (2025). [arXiv:2510.05096](https://arxiv.org/abs/2510.05096); [showlab/Paper2Video@47beb503](https://github.com/showlab/Paper2Video/tree/47beb503e24218f8f8b3075f5d2bed7844d199b4)
- [8] Jiaju Ma and Maneesh Agrawala, "MoVer: Motion Verification for Motion Graphics Animations," SIGGRAPH (2025), `AnimationPipeline` Verification Loop (`src/mover/pipeline.py`). [arXiv:2502.13372](https://arxiv.org/abs/2502.13372); [jama1017/MoVer@dcd904b4 (src/mover/pipeline.py)](https://github.com/jama1017/MoVer/blob/dcd904b4ecea318e357176afd66b36d046f1cf82/src/mover/pipeline.py)
- [9] Francois Pellegrino, Christophe Coupe, and Egidio Marsico, "A Cross-Language Perspective on Speech Information Rate," Language, Vol. 87, No. 3, pp. 539-558 (2011). [DOI: 10.1353/lan.2011.0057](https://doi.org/10.1353/lan.2011.0057)
- [10] Hafiyan Prafiyanto, Takashi Nose, Yuya Chiba, and Akinori Ito, "Analysis of Preferred Speaking Rate and Pause in Spoken Easy Japanese for Non-Native Listeners," Acoustical Science and Technology, Vol. 39, No. 2, pp. 92-100 (2018). [DOI: 10.1250/ast.39.92](https://doi.org/10.1250/ast.39.92)
