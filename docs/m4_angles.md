# M4: Body-position angle accuracy on SWIM-360

Date: 2026-11-06. Reproduce: `python -m swimtrack.angle_eval outputs/swim360_videomode_rot_pre.npz` (code: `swimtrack/angle_eval.py`).

This measures how close MediaPipe's angles are to the hand labels on 9 underwater freestyle swims. It doesn't decide what counts as good or bad technique. Those thresholds need a cited source (see CLAUDE.md), and M4's "done when" needs a coach.

## Results (default pipeline, frames with a detected pose)

| angle | frames | bias (pred − label) | median abs error | 90th pct abs error | within 10° |
|---|---|---|---|---|---|
| trunk (shoulder-hip line vs horizontal) | 3689 | −2.8° | 3.3° | 8.0° | 96% |
| hip bend (180 − shoulder-hip-ankle, near side) | 3525 | −2.5° | 5.0° | 15.0° | 78% |
| knee (near side) | 3525 | +3.4° | 6.1° | 18.3° | 70% |
| elbow, all frames (near arm) | 3551 | +1.7° | 7.6° | 32.8° | 62% |
| elbow, catch (wrist 0.1–0.9 torso ahead of shoulders) | 1050 | +1.3° | 8.3° | 36.2° | 58% |
| elbow, catch, if the right arm were always picked | 1050 | +1.8° | 4.9° | 14.4° | 78% |

## What it means

1. **The trunk angle is ready to use.** The typical error is about 3°. The angle is measured against the image horizontal, so it also needs a level camera, or a correction from the water surface or lane line.
2. **Hip bend, the hip/leg-sink cue, is usable for averages over a pass, not single frames.** The typical error is 5°, but 1 frame in 10 is off by 15° or more. Averaging over strokes should shrink the random part. The −2.5° bias would cancel out when comparing swimmers.
3. **The elbow during the catch is limited by picking the right arm, not by placing the joints.** Picking the near arm by MediaPipe's visibility matches the labels' near arm only 44–74% of the time. With the right arm, the error falls from 8.3° to 4.9°, and the share within 10° rises from 58% to 78%. The fix is a better near-arm choice, for example keeping the arm that stays on the camera side across a pass, or a pose model that's better at left/right.
4. **All angles are 2D projections.** In a true side view, the early-vertical-forearm bend shows up in the image plane. If the camera is oblique, the angles shrink. Footage needs to be side-on, as v1 scope says.

**Update 2026-12-01:** picking the elbow's arm by shoulder depth (`stroke.near_side`, which fixed stroke rate) doesn't help here. It gives 8.6° median error and 56% within 10°, the same as visibility. MediaPipe's left/right *arm* labels likely swap within a pass, so even a stable side doesn't mean a stable arm. This is still open.

## Still needed for M4

- Reference ranges from a cited source, kept in one config file.
- A better near-arm choice for the elbow.
- A coach to review flags on 10 or more clips.
