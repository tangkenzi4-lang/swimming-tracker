# Milestones

Each session should target one milestone. Check the "done when" line before moving on.

## M0: Fix the prototype and set up the repo ✅ (2026-11-05)
Result on v1: pose found in 66% of frames. Shoulders and hips have ~1.0 mean visibility; elbows, wrists, knees and ankles only ~0.4–0.5.
- Fix the rotation and drawing bugs in `pose.py` (see CLAUDE.md), and honor `--output`.
- Split the code into `extract` (video → keypoints file) and `render` (keypoints → annotated video).
- **Done when:** `v1.mp4` renders with the skeleton on the swimmer, and keypoints are saved to `outputs/`.

## M1: Measure pose quality on real footage *(gating milestone)*
- For each clip, record the percentage of frames with a detection and the mean visibility per joint (shoulder, elbow, wrist, hip, knee, ankle).
- Hand-check about 20 frames per clip and note where the pose is wrong (splash, underwater, far away).
- Try preprocessing on and off, the heavy and full models, and RTMPose if MediaPipe is weak.
- **Done when:** a short report states which views are usable. If none are good enough, the next step is getting better footage, not writing more code.

## M2: Stroke rate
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
