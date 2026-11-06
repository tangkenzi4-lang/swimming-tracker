# Milestones

Each session should target one milestone. Check the "done when" line before moving on.

## M0: Fix the prototype and set up the repo ✅ (2026-11-05)
Result on v1: pose found in 66% of frames. Shoulders and hips have ~1.0 mean visibility; elbows, wrists, knees and ankles only ~0.4–0.5.
- Fix the rotation and drawing bugs in `pose.py` (see CLAUDE.md), and honor `--output`.
- Split the code into `extract` (video → keypoints file) and `render` (keypoints → annotated video).
- **Done when:** `v1.mp4` renders with the skeleton on the swimmer, and keypoints are saved to `outputs/`.

## M1: Measure pose quality on real footage *(gating milestone)* ✅ (2026-11-05)
Result ([report](docs/m1_pose_quality.md)): only v1 (underwater, side-on) is partly usable. Shoulders and hips are reliable; arms are marginal; knees are poor. The deck clips are not usable and seem to include other strokes. Preprocessing helps, so keep it on. **Next blocker: side-on underwater freestyle footage.** M2 (stroke rate) can be prototyped on v1 in the meantime.
Update (later on 2026-11-05): measured against 4,031 hand-labeled SWIM-360 frames. MediaPipe on the whole frame places visible wrists correctly 29% of the time. Auto-rotating the frame raises that to 51%, and also cropping to the swimmer raises it to 68%. The best setup without labels is MediaPipe's video tracking plus auto-rotate, at **77% wrists, 78% elbows and 90% knees**. That is now the `swimtrack extract` default. A swimmer-tracking crop was tried and dropped (60%); it's available as the experimental `--crop`.

- For each clip, record the percentage of frames with a detection and the mean visibility per joint (shoulder, elbow, wrist, hip, knee, ankle).
- Hand-check about 20 frames per clip and note where the pose is wrong (splash, underwater, far away).
- Try preprocessing on and off, the heavy and full models, and RTMPose if MediaPipe is weak.
- **Done when:** a short report states which views are usable. If none are good enough, the next step is getting better footage, not writing more code.

## M2: Stroke rate 🟡 in progress (paused 2026-11-05)
Status: `swimtrack/stroke.py` detects glides and stroke events (min wrist "forwardness" crossing the shoulder line), skips non-horizontal frames, and pools intervals across passes. On v1, the clean stretches agree with the frames by eye (e.g. strokes at 704/736/774 and 1621/1661/1697, about 1.2 s apart → about 49 strokes/min by hand). The pooled detector estimate is 61 strokes/min from only 4 intervals, so it doesn't agree yet. Open issues: some real strokes are dropped (e.g. 1701), some short intervals (23–27 frames) may be wrong, and it's unclear whether the far arm is visible (if it isn't, the rate is halved). v1 has too few continuous strokes per pass to reach the ±3/min target. That needs footage with 10 s or more of continuous swimming.
- Find the arm cycle from the wrist trajectory (peak detection or autocorrelation).
- **Done when:** the computed stroke rate is within ±3 strokes/min of a hand count on every usable clip.

## M3: Breathing pattern
- Detect head turns from nose/ear visibility and head rotation, then match breaths to stroke cycles.
- **Done when:** the computed breath counts and sides match a hand count on usable clips.

## M4: Body-position cues
- Body line angle (hip/leg sink) and elbow angle during the catch, normalized by limb length.
- Reference ranges come from cited sources and live in one config file.
- **Done when:** a coach reviews the output on 10 or more clips and agrees with most of the flags.

## M5: Report
- One command turns a clip into an annotated video plus a text summary with timestamps.
- **Done when:** a swimmer who isn't a developer can read the report and understand it.

## Later
Labeled dataset from coach annotations → learned models → web app → more strokes and views.

## Blocking inputs (only the project owner can provide these)
- More **side-on** footage. Only `v1` qualifies right now. Get consent from each swimmer.
- A coach to label 20–50 clips.
- A GPU account, once training starts.
