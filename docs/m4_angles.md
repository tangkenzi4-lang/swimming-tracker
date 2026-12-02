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

## Camera-tilt correction for the trunk angle (2026-12-01)

Reproduce: `python -m swimtrack.horizon_eval outputs/swim360_video_rot_pre_z.npz` (code: `swimtrack/horizon.py`, about 12 min).

The trunk angle used to be measured against the image horizontal, so a tilted camera shifted it one-for-one. `report` now measures it against the **local horizontal at the swimmer**, found from the pool's straight lines.

**How:** lane ropes, floor lane lines and gutter/tile edges all run along the lane, so in the image they meet at one vanishing point (at infinity if the camera is square to the lane). A horizontal line through the swimmer along the lane points at the same place, so the local horizontal is the direction from the body centre toward that point. One line on its own isn't enough: in oblique views (P004, P009, P011) the floor lines and the surface lines tilt opposite ways. Per frame: OpenCV's line detector finds long, near-horizontal segments outside the swimmer; RANSAC picks the vanishing point most segments agree with (segments weighted by length and closeness to the swimmer, so surface ripples and lens-curved edge lines count less); then a 1 s running median. Frames with too few agreeing lines get the nearest estimate. If a clip has none at all, the report falls back to the image horizontal and says so.

The angle is now **signed**: positive = hips lower than shoulders, the same convention as the cited trunk-incline papers (`docs/reference_ranges.md`). It used to be unsigned.

**There's no ground truth for SWIM-360's real camera tilt**, so these checks test the method, not the absolute answer:

1. **Rotation test:** each 4th labeled frame is turned by a known angle, and all versions are cropped to the same central window so the frame's edges can't help.

   | rotation | usable frames | median error | median abs error | 90th pct abs error |
   |---|---|---|---|---|
   | −10° | 85% | −0.02° | 0.66° | 3.10° |
   | −5° | 86% | −0.07° | 0.53° | 2.54° |
   | +5° | 86% | +0.07° | 0.52° | 2.68° |
   | +10° | 84% | +0.06° | 0.72° | 3.97° |

   No bias, about 0.6° typical error on a single frame. The 1 s smoothing damps the occasional 3–4° frame.
2. **Stability:** the per-frame estimate moves 0.3–0.8° (median) between labeled frames 1/12 s apart, and 93–100% of frames get an estimate. The tilts found per swim range from −3.5° to +3.8°.
3. **Effect on the labeled trunk angle** (median per swim): the correction moves it by 1.0–3.8°. Across the 9 swims the range goes from 8.3–17.0° to 7.4–15.0°. For the same swimmer filmed twice, P007's two swims move closer (9.9 / 13.4° → 13.8 / 15.0°), but P021's move apart (8.3 / 8.4° → 10.6 / 7.4°). So this doesn't prove the corrected value is closer to the truth; it only shows the tilt is large enough to matter.
4. **MediaPipe's trunk error is unchanged** (bias −2.8°, median 3.4°), as expected: the same tilt is applied to prediction and label.

**On v1** (hand-held or moving camera): the estimated tilt moves between about −1° and +10° over the clip, smoothly. On overlays of the report video, the reference line follows the lane rope and floor lines, including in the +10° stretches, so without the correction those stretches would read up to 10° too steep.

**Limits:** it needs lane-direction lines in view (a pool, not open water), and camera tilt under about 20°. Lens distortion isn't modelled, only down-weighted. Its absolute accuracy against a known level camera hasn't been measured. To check that, film one clip with the camera levelled (spirit level or phone level app).

## Forearm pitch: a candidate early-vertical-forearm measure (2026-12-01)

Reproduce: `python -m swimtrack.angle_eval outputs/swim360_video_rot_pre_z.npz --forearm` (and the two `forearm pitch` rows of the main table).

"Early vertical forearm" is about the forearm's **direction**, pointing down rather than forward, not about how bent the elbow is: the same 100° elbow bend can have the forearm pointing down or pointing forward. So this measures **forearm pitch**: the direction from elbow to wrist, in degrees below straight ahead (0° = pointing forward, 90° = straight down, 180° = pointing back). Camera tilt is the same for MediaPipe and the label, so it cancels in the error. For an absolute value, pitch should be measured against `horizon`'s local horizontal, like the trunk angle. The idea came from a coaching article with no citations (`docs/reference_ranges.md`), so there's no reference value. Only accuracy is measured here.

**Per frame, on the same 1,037 catch frames as the elbow re-check:**

| on the catch frames | median abs error | 90th pct |
|---|---|---|
| elbow angle, arm by visibility | 9.1° | 39.7° |
| forearm pitch, arm by visibility | 5.9° | 89.9° |
| elbow angle, physically correct arm | 8.5° | 26.4° |
| forearm pitch, physically correct arm | 4.1° | 26.0° |

When the arm is right, pitch is about twice as accurate as the elbow angle. But **arm choice matters much more for pitch**: the wrong arm's forearm points somewhere else entirely, so about 1 frame in 10 is off by around 90°. No label-free rule picks the right arm more than about 67% of the time (visibility, shoulder depth, catching arm, and torso/leg visibility were all tried).

**Which part of the stroke:** within the current catch window (wrist 0.1–0.9 torso lengths ahead of the shoulder), the labeled pitch runs from about 0° just after entry to 70–80° deeper in the pull (IQR 5–51°). A median over that window mixes phases. With only the underwater part of the stroke (wrist below the shoulder) and three windows tried:

| window (wrist ahead of shoulder, torso lengths) | labeled pitch (median) | per-swim median error, catching-arm rule |
|---|---|---|
| 0.1–0.9 | 33° | median 4°, max 13° |
| **0.1–0.4 ("late catch")** | **59°** | **median 3°, max 4°** |
| −0.15 to 0.15 (wrist under shoulder) | 70° | median 5°, max 121° (arms swapped on 2 swims) |

"Catching-arm rule": use the MediaPipe arm whose wrist is in the window, or shoulder depth if both or neither are. Single frames still go badly wrong (90th percentile above 100°), but the median over a swim outvotes them.

**Fully label-free check** (frames picked by MediaPipe's own wrist being in the late-catch window and underwater, with elbow and wrist visibility at least 0.5): the per-swim median is within 6° on 7 of 9 swims (median 4°), but **P014 is off by 22°** (only 8 labeled frames in the window) and P021 swim2 by 9°. The labeled per-swim medians range from 50° to 86°.

**What it means:**
- **Promising, not proven.** Late-catch forearm pitch looks like a better early-vertical-forearm measure than the elbow angle, and its per-swim median is usually within about 5°.
- **Chosen on the same data it was scored on.** The window and arm rule were picked from 3 × 4 options on these 9 swims, so the 3° figure is optimistic. One swim in nine was off by 22°.
- **Next before it goes in the report:** confirm on footage it wasn't tuned on (our own side-on clips at 30–60 fps would also give 3–5× more frames per pass than SWIM-360's 12 labeled fps). It needs a cited reference or a coach before any good/bad wording.
- **Not in `report` yet.**
