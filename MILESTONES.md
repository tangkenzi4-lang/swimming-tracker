# Milestones

Each session should target one milestone. Check the "done when" line before moving on.

## M0: Fix the prototype and set up the repo ✅ (2026-11-05)
Result on v1: pose found in 66% of frames. Shoulders and hips have ~1.0 mean visibility; elbows, wrists, knees and ankles only ~0.4–0.5.
- Fix the rotation and drawing bugs in `pose.py` (see CLAUDE.md), and honor `--output`.
- Split the code into `extract` (video → keypoints file) and `render` (keypoints → annotated video).
- **Done when:** `v1.mp4` renders with the skeleton on the swimmer, and keypoints are saved to `outputs/`.

## M1: Measure pose quality on real footage *(gating milestone)* ✅ (2026-11-05)
Result ([report](docs/m1_pose_quality.md)): only v1 (underwater, side-on) is partly usable. Shoulders and hips are reliable; arms are marginal; knees are poor. The deck clips are not usable and seem to include other strokes. Preprocessing helps, so keep it on. **Next blocker: side-on underwater freestyle footage.** M2 (stroke rate) can be prototyped on v1 in the meantime.
Update (later on 2026-11-05): measured against 4,031 hand-labeled SWIM-360 frames. MediaPipe on the whole frame places visible wrists correctly 29% of the time. Auto-rotating the frame raises that to 51%, and also cropping to the swimmer raises it to 68%. The best setup without labels is MediaPipe's video tracking plus auto-rotate, at **77% wrists, 78% elbows and 90% knees**. That is now the `swimtrack extract` default. A swimmer-tracking crop was tried and dropped (60%); it's available as the experimental `--crop`. RTMPose-m was tried too (2026-11-06). It's better than MediaPipe frame by frame (56% vs 51% wrists) but well below MediaPipe with video tracking, and worse on every downstream metric, so MediaPipe stays the default.

- For each clip, record the percentage of frames with a detection and the mean visibility per joint (shoulder, elbow, wrist, hip, knee, ankle).
- Hand-check about 20 frames per clip and note where the pose is wrong (splash, underwater, far away).
- Try preprocessing on and off, the heavy and full models, and RTMPose if MediaPipe is weak.
- **Done when:** a short report states which views are usable. If none are good enough, the next step is getting better footage, not writing more code.

## M2: Stroke rate 🟡 validated on labeled footage; waiting on our own footage
Status: `swimtrack/stroke.py` detects glides and stroke events (min wrist "forwardness" crossing the shoulder line), skips non-horizontal frames, and pools intervals across passes. On v1, the clean stretches agree with the frames by eye (e.g. strokes at 704/736/774 and 1621/1661/1697, about 1.2 s apart → about 49 strokes/min by hand). The pooled detector estimate is 61 strokes/min from only 4 intervals, so it doesn't agree yet. Open issues: some real strokes are dropped (e.g. 1701), some short intervals (23–27 frames) may be wrong, and it's unclear whether the far arm is visible (if it isn't, the rate is halved). v1 has too few continuous strokes per pass to reach the ±3/min target. That needs footage with 10 s or more of continuous swimming.

Update (later on 2026-11-05): re-ran on the new default keypoints (video tracking + auto-rotate) after `swimtrack clean`, which drops impossible torso sizes, over-long limbs and one-frame jumps. The pooled rate is now **52 strokes/min (4 intervals) vs about 49 by hand**. That's closer, but the detector still finds only **3 of the 6 hand-counted pulls**:
- **704:** the wrist is visible in only 5 of 17 frames.
- **1621 and 1697:** the estimated wrist never crosses behind the shoulder line (it stays 0.16–0.23 torso lengths ahead).

The threshold was deliberately not tuned to these 6 points. Next step: validate on SWIM-360, where the hand-labeled wrist tracks give true stroke timing to compare against, even at its sparse sampling.

Update (2026-11-06), validated on SWIM-360 ([report](docs/m2_stroke_rate.md)): counting individual pulls gets the rate within ±6% (about ±3/min) on only 1 of 9 labeled swims. MediaPipe misses and doubles pulls: 68% found, 61% precision. The new `stroke.cycle_rate` measures the rhythm of the near-side arm instead. It reports a rate on 7 of 9 swims, **all within ±2%**, and withholds the other 2 as low confidence. On v1 it correctly reports no rate (passes too short). Remaining for "done": a hand-count check on our own continuous side-on footage.

Update (2026-12-01): the near arm is now chosen by shoulder depth, after the M5 end-to-end test caught a doubled rate (110 vs 55/min on P013). Re-validated through the exact `extract` code: **all 9 swims within ±6%; 8 reported, all within ±4%; 1 withheld.**

The filter itself, checked against SWIM-360 labels: on the weak single-frame setup it removes 16% of joints, and 81% of those were wrong (accuracy of the rest 55% → 62%). On the default setup it removes only 0.6%, because the remaining errors look anatomically plausible. The jump threshold is 1.0 torso length; 0.5 cut real wrist pulls.
- Find the arm cycle from the wrist trajectory (peak detection or autocorrelation).
- **Done when:** the computed stroke rate is within ±3 strokes/min of a hand count on every usable clip.

## M3: Breathing pattern 🟡 prototyped on SWIM-360
Status (2026-11-06, [report](docs/m3_breathing.md)): `swimtrack/breath.py` uses the nose height above the body line. The breathing pattern (every N strokes) is right on 4 of 5 checkable SWIM-360 swims, and 77% of camera-side breaths are found (81% on the re-run of 2026-12-01 through the current extract code). The labels only show breaths toward the camera, so precision is unknown. Breathing side isn't possible yet: SWIM-360's faces are blurred. Needs our own unblurred footage and a hand count.
- Detect head turns from nose/ear visibility and head rotation, then match breaths to stroke cycles.
- **Done when:** the computed breath counts and sides match a hand count on usable clips.

## M4: Body-position cues 🟡 angle accuracy measured
Status (2026-11-06, [report](docs/m4_angles.md)): against SWIM-360 labels, the trunk angle is within 3° (median) and hip bend within 5°. The catch elbow is within about 9°. Update (2026-12-01): an earlier estimate said picking the right arm would cut that to 5°. That was an evaluation artifact (the reference arm flipped, and the oracle took the better of two guesses). Picking the physically correct arm gives only 8.5°, so the limit is joint placement during the catch, not arm choice. No good/bad thresholds yet: they need a cited source and a coach.
Update (2026-12-01): the trunk angle is now signed (positive = hips lower) and measured against the local horizontal found from the pool's lines (`swimtrack/horizon.py`), so camera tilt no longer shifts it. On SWIM-360, a rotation test recovers known tilts with no bias (about 0.6° typical error per frame). The cameras were tilted by up to ±3.8°; v1's moving camera by up to about 10°. Absolute accuracy against a levelled camera isn't measured yet.
- Body line angle (hip/leg sink) and elbow angle during the catch, normalized by limb length.
- Reference ranges come from cited sources and live in one config file.
- **Done when:** a coach reviews the output on 10 or more clips and agrees with most of the flags.

## M5: Report 🟡 built, needs a reader
Status (2026-12-01): `python -m swimtrack report <video>` writes `outputs/<name>.report.md` (plain-language summary with timestamps) and `outputs/<name>.report.mp4` (skeleton, live angles, STROKE / BREATH? markers, and a timeline). It states only validated numbers and gives no good/bad verdicts (no cited ranges yet). On v1 it correctly reports no stroke rate. On a SWIM-360 swim rendered as video (P013) it reports 55.1 strokes/min against a true 55.4. Remaining: have a swimmer who isn't a developer read one, and fix what confuses them.
- One command turns a clip into an annotated video plus a text summary with timestamps.
- **Done when:** a swimmer who isn't a developer can read the report and understand it.

## Later
Labeled dataset from coach annotations → learned models → web app → more strokes and views.

## Blocking inputs (only the project owner can provide these)
- More **side-on** footage. Only `v1` qualifies right now. Get consent from each swimmer.
- A coach to label 20–50 clips.
- A GPU account, once training starts.
