# scripts/test_inference_video.py
# =====================================================
# Quick single-video test. Uses the same pipeline as step6_inference.py
# (normalised coordinates, pair-aligned frames, stride 32, causal W=7),
# so both scripts always give the same result.
#
#   python scripts/test_inference_video.py                       # sample clip below
#   python scripts/test_inference_video.py --video my_clip.mp4   # any other option of step6
# =====================================================

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import step6_inference  # noqa: E402

DEFAULTS = [
    "--video", "data/raw_videos/fight/F_205_0_1_0_0.mp4",
    "--model", "models/fight_detection_final_BiGRU.keras",
    "--output", "reports/demo_result_final.mp4",
]

if __name__ == "__main__":
    given = set(a for a in sys.argv[1:] if a.startswith("--"))
    extra = []
    for i in range(0, len(DEFAULTS), 2):
        if DEFAULTS[i] not in given:
            extra += DEFAULTS[i:i + 2]
    sys.argv = [sys.argv[0]] + extra + sys.argv[1:]
    step6_inference.main()
