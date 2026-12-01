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
3. **The elbow during the catch:** see the 2026-12-01 re-check below. The table above scored against an arm reference that turned out to be wrong.
4. **All angles are 2D projections.** In a true side view, the early-vertical-forearm bend shows up in the image plane. If the camera is oblique, the angles shrink. Footage needs to be side-on, as v1 scope says.

## Re-check of the catch elbow (2026-12-01)

Reproduce: `python -m swimtrack.angle_eval outputs/swim360_video_rot_pre_z.npz` (current `extract` code).

**The earlier conclusion, that arm choice was the problem, was wrong.** Two flaws in the evaluation caused it:

1. **The reference arm jumped between arms.** It was "the arm whose joints are labeled visible". Annotators mark the far arm visible whenever it swings out in front of the body. So that arm flips 18–53 times per swim, while the legs show the swimmer stays on one side (P012: right leg visible in 548 of 552 frames, arm side flips 50 times). The reference is now the **camera-side arm**, taken from the visible torso and leg joints (running median over 15 frames). SWIM-360 places both arms in every frame, so this arm always has a label.
2. **The "right arm" row was optimistic by construction.** It took whichever of MediaPipe's two arm angles was closer to the label: the better of two guesses. That's where 4.9° came from. The oracle now picks the MediaPipe arm that is *physically* the reference arm (nearest by elbow and wrist position).

| elbow at catch (1037 frames) | bias | median abs error | 90th pct | within 10° |
|---|---|---|---|---|
| arm by visibility (what `report` uses) | +3.8° | 9.1° | 39.7° | 54% |
| oracle: physically correct arm | +5.4° | 8.5° | 26.4° | 58% |
| old oracle: closer of the two angles (not a valid ceiling) | +3.2° | 6.1° | 18.9° | 71% |

Label-free rules tried for picking the arm all chose the physically correct MediaPipe arm 59–67% of the time, and none beat visibility at the median:

| rule | correct arm | median | 90th pct |
|---|---|---|---|
| elbow+wrist visibility (kept) | 67% | 9.1° | 39.7° |
| shoulder depth (`stroke.near_side`) | 66% | 9.4° | 40.8° |
| arm whose wrist is in the catch zone, else depth | 65% | 9.4° | 28.9° |
| most forward wrist | 59% | 9.2° | 31.5° |

MediaPipe's arm depth follows its shoulder depth almost exactly (elbow, wrist and shoulder depth give the same answer), so depth can't tell the arms apart.

**What it means:** perfect arm choice would gain only about 0.6° at the median. It would mostly trim the worst frames (90th percentile 40° → 26°). **The limit is where MediaPipe places the elbow and wrist during the catch**, not which arm is picked. The report keeps the visibility rule. The "catching arm" rule cuts the tail (29° vs 40°), but it was found on this same data and is worse at the median, so it isn't adopted. The catch elbow should be reported only as a per-pass median, with this ±9° typical error, until a better pose model or our own footage shows otherwise.

## Still needed for M4

- Reference ranges from a cited source, kept in one config file. Started 2026-12-01: trunk incline has two cited sources in `config/reference_ranges.toml` (see `docs/reference_ranges.md`); hip bend and catch elbow have none verified yet.
- Better elbow/wrist placement during the catch (a different pose model, or training on coach-labeled clips). Arm choice is not the bottleneck.
- A coach to review flags on 10 or more clips.
