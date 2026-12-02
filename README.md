# Swimming Tracker

Turns a phone video of a freestyle swimmer into technique metrics and an annotated video report: stroke rate, breathing pattern and body-position angles, each tied to *when* in the clip it happens.

## How it works

No end-to-end video model. Each step is small, testable, and measured against hand labels:

1. **Pose:** MediaPipe Pose Landmarker (heavy) in video-tracking mode gives per-frame body keypoints. Each frame is also analysed turned ±90°, because a horizontal swimmer looks "upright" to the model that way.
2. **Clean:** drop physically impossible frames and joints (torso-size jumps, over-long limbs, one-frame glitches).
3. **Metrics:**
   - **Stroke rate** from the rhythm of the arm nearest the camera, chosen by shoulder depth. The rate is withheld when confidence is low, instead of guessing.
   - **Breathing pattern** (a breath every N strokes) from the nose height relative to the body line.
   - **Trunk angle** (hip sink), **hip bend** and **catch elbow** angles, normalised by the swimmer's own limb lengths.
4. **Camera-tilt correction:** lane ropes and floor lines run along the lane, so in the image they meet at one vanishing point. RANSAC finds that point from OpenCV line segments, which gives the true horizontal at the swimmer even when the camera is tilted.
5. **Report:** an annotated video plus a short markdown summary with timestamps. It states only validated numbers and makes no good/bad technique judgements, because those need a cited source or a coach.

## Results

Measured on the freestyle part of [SWIM-360](https://github.com/UM-SWIM-360/swim-360-dynamic-cv-dataset) (Apache-2.0): 4,031 hand-labelled underwater frames from 10 swimmers.

| What | Result | Details |
|---|---|---|
| Pose accuracy | Visible wrists placed correctly: **29% → 77%** (single-frame MediaPipe → video tracking + auto-rotate) | [docs/m1_pose_quality.md](docs/m1_pose_quality.md) |
| Model comparison | RTMPose-m beat single-frame MediaPipe (56% vs 51% wrists) but scored below the tracking setup on every check, so MediaPipe stays the default | [docs/m1_pose_quality.md](docs/m1_pose_quality.md) |
| Stroke rate | **8 of 9** swims reported, **all within ±4%** of the labelled rate; 1 withheld as low confidence | [docs/m2_stroke_rate.md](docs/m2_stroke_rate.md) |
| Breathing | Breathing pattern right on **4 of 5** checkable swims; **81%** of breaths toward the camera found | [docs/m3_breathing.md](docs/m3_breathing.md) |
| Body angles | Median error: trunk **3°**, hip bend **5°**, catch elbow **~9°** | [docs/m4_angles.md](docs/m4_angles.md) |
| Camera-tilt correction | Known tilts (±5°, ±10°) recovered with no bias, **~0.6°** median error per frame | [docs/m4_angles.md](docs/m4_angles.md) |
| End to end | A SWIM-360 swim rendered as video: **55.1** strokes/min reported vs **55.4** true | [docs/m2_stroke_rate.md](docs/m2_stroke_rate.md) |

**Limits, stated plainly:**
- **One dataset so far.** Some design choices were made while looking at these same 9 swims, so there's no held-out test set yet. Validating on new side-on footage with hand counts is the next step.
- **No coach review yet.** The report gives no good/bad verdicts.
- **Breathing side isn't detected yet.** SWIM-360's faces are blurred.
- **Tilt correction's absolute accuracy isn't measured.** That needs a clip filmed with a levelled camera.

## Scope (v1)

- **Covered:** freestyle only, one swimmer, filmed side-on (underwater best, deck level second).
- **Not covered:** other strokes, starts and turns, and real-time use.

## Setup

Requires Python 3.14 and the MediaPipe model file `pose_landmarker_heavy.task`, downloaded from the [MediaPipe Pose Landmarker page](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker) into the repo root.

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
python -m swimtrack report clip.mp4    # outputs/clip.report.md + outputs/clip.report.mp4
python -m swimtrack extract clip.mp4   # video -> outputs/clip.keypoints.npz
python -m swimtrack render clip.mp4    # keypoints -> outputs/clip.annotated.mp4
```

Useful options:
- `--rotate 90|180|270` for clips filmed sideways.
- `--no-preprocess` to skip the underwater colour fix.
- `--no-tilt-correction` (on `report`) to measure angles against the video frame instead of the pool's lines.

Evaluation against SWIM-360 (see [docs/data_sources.md](docs/data_sources.md) for the download):

```bash
python -m swimtrack.evaluate predict --video --rotate auto --name video_rot_pre_z
python -m swimtrack.stroke_eval outputs/swim360_video_rot_pre_z.npz
python -m swimtrack.breath_eval outputs/swim360_video_rot_pre_z.npz
python -m swimtrack.angle_eval  outputs/swim360_video_rot_pre_z.npz
python -m swimtrack.horizon_eval outputs/swim360_video_rot_pre_z.npz
```

## Code layout

| Module | Role |
|---|---|
| `swimtrack/extract.py` | MediaPipe pose extraction (video tracking + auto-rotate) |
| `swimtrack/clean.py` | Removes impossible frames and joints |
| `swimtrack/stroke.py` | Stroke rate from arm rhythm |
| `swimtrack/breath.py` | Breathing pattern |
| `swimtrack/geometry.py` | Joint and body-line angles |
| `swimtrack/horizon.py` | Camera-tilt correction from pool-line vanishing points |
| `swimtrack/report.py`, `render.py` | Summary and annotated video |
| `swimtrack/*_eval.py`, `evaluate.py` | Validation against SWIM-360 labels |

Progress and milestones: [MILESTONES.md](MILESTONES.md).
