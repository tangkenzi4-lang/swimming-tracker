# M2: Stroke rate validated on SWIM-360

Date: 2026-11-06. Reproduce: `python -m swimtrack.stroke_eval outputs/swim360_videomode_rot_pre.npz` (code: `swimtrack/stroke_eval.py`).

## Verdict

- **Counting individual pulls doesn't work on MediaPipe keypoints.** The rate is within ±6% (about ±3 strokes/min) on only 1 of 9 swims. It finds 68% of pulls, and 39% of what it detects are false.
- **Measuring the rhythm of the near-side arm does work.** 7 of 9 swims get a rate, and all 7 are within ±2%. The other 2 are reported as "no rate" (low confidence) instead of a wrong number. This is now `stroke.cycle_rate`.
- **v1 gets no rate.** Its passes are too short (mostly under 2 arm cycles) and too low-resolution. This matches the earlier conclusion that M2 needs footage with 10 s or more of continuous swimming.

## Setup

- **Data:** 12 labeled underwater freestyle sequences from 8 swimmers. 9 are continuous swims of 290–555 labeled frames each; 3 are turns, which have no stroke rate and are listed only for completeness.
- **Predictions:** the default pipeline (VIDEO mode + auto-rotate + preprocessing), from `outputs/swim360_videomode_rot_pre.npz`.
- **Sampling:** labels exist for every 10th source frame. That's dense enough: one stroke spans 12–15 labeled frames.

**Ground truth.** Each labeled wrist is treated separately, using only labels marked *visible*. A pull is that wrist crossing behind the shoulder line. Labels marked *occluded* (mostly the far arm) are the annotator's guesses and jump around, so they're not used. Both wrists give the same arm-cycle length in every swim, and the true stroke interval is half of it.

**Frame rate.** The source frame rate isn't published. True strokes are 120–155 source frames apart. At 120 fps that's 46–60 strokes/min, a normal easy pace; at 60 fps it would be 23–30, which is implausible. So 120 fps is assumed. Results are in source frames and percent, so they don't depend on this. The frame rate only sets the detector's time limits, and the rhythm result is unchanged anywhere from 90 to 180 fps.

## Results (120 fps assumed)

| swimmer | phase | true strokes | pulls matched (recall) | precision | true interval (src frames) | pull-count rate error | rhythm rate error | rhythm confidence |
|---|---|---|---|---|---|---|---|---|
| P007 | swim1 | 33 | 85% | 72% | 120 | +14% | −2% | 0.37 |
| P007 | swim2 | 40 | 25% | 43% | 120 | −40% | 0% | 0.32 |
| P012 | swim1 | 44 | 55% | 46% | 120 | +20% | −1% | 0.61 |
| P013 | swim1 | 43 | 81% | 59% | 130 | +53% | 0% | 0.43 |
| P014 | swim1 | 20 | 85% | 55% | 145 | +81% | +1% | 0.48 |
| P020 | swim2 | 25 | 72% | 69% | 155 | +29% | +2% | 0.56 |
| P021 | swim1 | 26 | 88% | 77% | 140 | +8% | 0% | 0.19, withheld |
| P021 | swim2 | 26 | 73% | 73% | 150 | 0% | +9% | 0.20, withheld |
| P022 | swim1 | 24 | 71% | 65% | 130 | +18% | −1% | 0.49 |

A matched pull is a detection within 2 labeled frames (20 source frames, about 1/6 of a stroke).

## What we learned

1. **The pull detector's logic is fine; the keypoints aren't.** On the visible label keypoints the same detector finds 90–100% of pulls and gets the rate within 6% on 8 of 9 swims. (This test is partly circular, since it uses the same labels as the ground truth.) On MediaPipe's output, the far-side wrist often stays "forward" when it's really at the hip, so pulls are missed. Jitter around the shoulder line adds false ones.
2. **The rate comes out doubled if the wrists are taken as labeled.** MediaPipe's left/right labels sometimes follow the near arm rather than a fixed arm, so a labeled wrist repeats twice per cycle. Following the more visible wrist instead (the camera-side arm) gives one physical arm per pass.
3. **Masking glides hurt.** A missed pull looks like "both hands forward", the same as a glide, so the glide filter blanked up to a third of each swim. With the mask the rhythm method got 5/9 within ±6%; without it, 8/9. `cycle_rate` doesn't mask glides by default.
4. **Settings and robustness.**
   - The peak-choice ratio barely matters: 8–9 of 9 within ±6% for any value from 0.5 to 0.8. It's set to 0.6.
   - The confidence floor (0.25) was set on this same data. It's the most tuned part, and it needs checking on new footage.
   - The design choices in items 2–3 were made while looking at these 9 swims. There's no held-out set yet.
5. **Turns produce spurious rates** at high confidence (0.34–0.57). Turns are out of scope for v1, but the report must not run on clips that are mostly turns or push-offs.

## Next

- Event timing, which M3 and M4 need, is still weak: 68% of pulls found. Better arm keypoints would help (RTMPose, or fine-tuning on SWIM-360), as would footage at higher resolution.
- M2's "done when" asks for a hand count on our own clips. That needs continuous side-on freestyle footage (10 s or more per pass), which is still the blocker.
