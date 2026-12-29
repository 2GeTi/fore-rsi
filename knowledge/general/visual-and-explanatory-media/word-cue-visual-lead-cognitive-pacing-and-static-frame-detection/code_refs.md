<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: Copyright contributors to the ForeRSI project
-->

# Upstream Code References

Pinned public source coordinates for word-boundary bookmark interpolation, audio-first timeline events, post-settle breathing windows, and stage-only static-frame detection:

- Word-boundary bookmark `TimeInterpolator`: character-offset alignment, XML bookmark stripping, and linear fallback (`TimeInterpolator`, `VoiceoverTracker._get_fallback_word_boundaries`, and `VoiceoverTracker._process_bookmarks`) in [ManimCommunity/manim-voiceover@3dc0d95d (src/manim_voiceover/tracker.py)](https://github.com/ManimCommunity/manim-voiceover/blob/3dc0d95d2f1d9d0937872b3dd68c7b38c4dfc96a/src/manim_voiceover/tracker.py)
- Audio-driven `waitUntil` timeline events: `waitUntil` markers and `useDuration` span binding eliminating hardcoded frame waits in [motion-canvas/motion-canvas@7b91435c (packages/docs/docs/getting-started/time-events.mdx)](https://github.com/motion-canvas/motion-canvas/blob/7b91435c301d530351dcf5ebb91dd139c002e405/packages/docs/docs/getting-started/time-events.mdx)
- Word-timestamp `Caption` synchronization: `startMs`, `endMs`, and `timestampMs` sequence alignment in [remotion-dev/skills@2d814248 (skills/remotion-best-practices/remotion-captions/display-captions.md)](https://github.com/remotion-dev/skills/blob/2d814248b8204fd4ee081ec67a8d334f020a3b88/skills/remotion-best-practices/remotion-captions/display-captions.md)
- Continuous motion and static-frame metrics: verb-driven continuous motion rules, `30-45` frame (`1.0-1.5 s`) end-of-beat settle window (`settle-and-cut` versus `enter-and-freeze` postmortem), and stage-only `320x180` grayscale static-frame thresholding in [Vincentwei1021/anything2explainer@107d6dc8 (reference/composition-and-light.md)](https://github.com/Vincentwei1021/anything2explainer/blob/107d6dc8d94584129e8c3c6fb2ae57b88d959ae9/reference/composition-and-light.md)
- Multi-agent planning and verification loops: storyboard/narration planning and programmatic motion verification (`AnimationPipeline.run_loop`) in [TIGER-AI-Lab/TheoremExplainAgent@e9ece5db](https://github.com/TIGER-AI-Lab/TheoremExplainAgent/tree/e9ece5db7756b6ded8a812eceeb936cfd02aae21), [showlab/Paper2Video@47beb503](https://github.com/showlab/Paper2Video/tree/47beb503e24218f8f8b3075f5d2bed7844d199b4), and [jama1017/MoVer@dcd904b4 (src/mover/pipeline.py)](https://github.com/jama1017/MoVer/blob/dcd904b4ecea318e357176afd66b36d046f1cf82/src/mover/pipeline.py)
