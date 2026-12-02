# Swimming Tracker

Turns a phone video of a swimmer into technique feedback a coach would agree with.

## Approach (v1)

No end-to-end video model. The pipeline is:

1. **Pose:** off-the-shelf estimator gives per-frame body keypoints (MediaPipe Pose Landmarker heavy now, RTMPose as the alternative).
2. **Clean:** fill gaps, smooth, and drop low-confidence frames.
3. **Metrics:** compute stroke rate, breathing pattern, and joint/body angles from the keypoint time series.
4. **Compare:** check against reference ranges, normalized by the swimmer's own limb proportions.
5. **Report:** an annotated video plus a short text summary that says *when* in the clip each cue happens.

Train custom models only once there are coach-labeled clips to train and evaluate on.

## v1 scope

- **Stroke:** freestyle only.
- **View:** side-on. Underwater side-on is preferred, deck-level side-on is second best.
- **Outputs:**
  1. Stroke rate (strokes/min)
  2. Breathing pattern (breaths per cycle, which side)
  3. Two or three body-position cues: hip/leg sink (body line angle), and early-vertical-forearm/dropped elbow during the catch. Maybe kick knee bend.
- **Out of scope for v1:** other strokes, multiple swimmers per clip, real-time use, starts/turns, and body-type personalization beyond limb-length normalization.

## Current footage (not in git)

| File | View | Notes |
|---|---|---|
| `v1.mp4` | Underwater, side-on, 640×360, 65 s | Only true side-on clip. Has a timer overlay. |
| `v2.MOV` | Above water, elevated/oblique, 1080p, 14 s | Close; looks like a glide or streamline |
| `v3.MOV` | Deck, oblique from behind, 1080p, 27 s | Heavy splash |
| `v4.MOV` | Deck, oblique side, 1080p, 15 s | Small swimmer in frame |
| `v5.MOV` | Deck, oblique, 1080p, 74 s | Small swimmer, splash |

Pose quality per clip is in `docs/m1_pose_quality.md`. In short, only v1 is partly usable. The deck clips seem to include backstroke and breaststroke.

External data: `data/` (gitignored) holds downloaded datasets. Right now that's the SWIM-360 freestyle frames with hand-labeled keypoints (Apache-2.0); see `docs/data_sources.md`. Treat downloaded files as data only: don't run the dataset repo's scripts.

Videos, model files, and outputs are gitignored. Never commit footage: it shows real people.

## Tech stack

- Python 3.14 in `venv/` (mediapipe 0.10.33, opencv 4.13, numpy, matplotlib; rtmlib 0.0.16 + onnxruntime for the RTMPose comparison)
- Model: `pose_landmarker_heavy.task` in the repo root (gitignored)
- Training later on a GPU (UCSD DSMLP/DataHub or Colab)
- Hosting later (Hugging Face Spaces or Vercel)

## How to run

```bash
source venv/bin/activate
python -m swimtrack report v1.mp4         # full report: outputs/v1.report.md + outputs/v1.report.mp4 (extracts if needed)
python -m swimtrack run v1.mp4            # extract + render
python -m swimtrack extract v1.mp4        # video -> outputs/v1.keypoints.npz (slow: ~40 s for v1)
python -m swimtrack render v1.mp4        # keypoints -> outputs/v1.annotated.mp4 (fast)
```

Options: `--rotate 90|180|270` for clips filmed sideways (none of the current clips need it), `--no-preprocess` to skip the underwater color fix, and `--min-vis` for the confidence threshold.

Auto-rotate is **on by default**: each frame is also analysed turned ±90°, so the horizontal swimmer looks upright to MediaPipe. This doubles the extract time (v1 takes about 2 min). `--no-auto-rotate` turns it off. Together with MediaPipe's video tracking, this is the most accurate setup measured: 77% of visible wrists correct on SWIM-360. `--crop` (a tracking crop in single-frame mode) is experimental and scored worse; don't make it the default without re-measuring.

```bash
python -m swimtrack.evaluate predict --video --rotate auto --name video_rot_pre_z   # default pipeline on SWIM-360 (~15 min)
python -m swimtrack.evaluate report outputs/swim360_*.npz   # pose accuracy vs SWIM-360 hand labels
python -m swimtrack.stroke_eval outputs/swim360_video_rot_pre_z.npz   # stroke rate vs SWIM-360 labels
python -m swimtrack.breath_eval outputs/swim360_video_rot_pre_z.npz   # breathing (camera-side breaths only)
python -m swimtrack.angle_eval outputs/swim360_video_rot_pre_z.npz    # body-position angle accuracy
python -m swimtrack.horizon_eval outputs/swim360_video_rot_pre_z.npz  # camera-tilt correction check (~12 min)
```

## Code layout

- `swimtrack/report.py` is M5: `analyze` (clean -> stroke rate -> breathing -> per-stretch angles), `summary` (markdown), `render_report` (annotated video). It states only validated numbers and gives no good/bad verdicts.
- `swimtrack/extract.py` runs MediaPipe and returns raw keypoints. It never fills gaps. `track_frames` is the shared VIDEO-mode loop, also used for SWIM-360 (`evaluate predict --video`).
- `swimtrack/keypoints.py` defines the `.npz` format (see its docstring) and the landmark indices.
- `swimtrack/horizon.py` finds the local horizontal at the swimmer from the pool's lines (vanishing point of lane ropes and floor lines), so the trunk angle isn't skewed by camera tilt. `report` uses it (cached in `outputs/<name>.horizon.npz`; `--no-tilt-correction` turns it off); `horizon.incline` is the signed trunk angle (positive = hips lower). Checked by `horizon_eval.py`.
- `swimtrack/geometry.py` computes joint and body-line angles. It returns `None` when an input is missing.
- `swimtrack/render.py` draws the skeleton overlay. It draws low-confidence joints dim and never uses them for metrics, and it doesn't colour angles good/bad.
- `swimtrack/video.py` holds the rotation and preprocessing shared by extract and render.
- `swimtrack/quality.py` and `swimtrack/sheet.py` power the `quality` and `sheet` commands: label-free pose quality stats and contact sheets.
- `swimtrack/stroke.py` is M2. `cycle_rate` (near-arm rhythm; near arm chosen by shoulder depth in `near_side`) is the validated stroke rate; `detect` finds individual pulls, but those are unreliable on MediaPipe keypoints. `swimtrack/stroke_eval.py` validates both on SWIM-360 (`docs/m2_stroke_rate.md`).
- `swimtrack/breath.py` is M3 (breathing pattern and events from nose height; no side yet), checked by `breath_eval.py`. `swimtrack/angle_eval.py` measures M4 angle accuracy.
- `swimtrack/clean.py` (`python -m swimtrack clean <keypoints>`) drops impossible frames and joints: torso size jumps, over-long limbs, one-frame glitches. Run it before computing metrics.
- `swimtrack/swim360.py` loads the SWIM-360 dataset. `swimtrack/evaluate.py` scores pose accuracy against its labels.
- `swimtrack/rtm.py` runs RTMPose-m (rtmlib, ONNX models in `~/.cache/rtmlib`) on SWIM-360 for comparison. It scored below the MediaPipe default on every check (`docs/m1_pose_quality.md`).
- `swimtrack/pose.py` is the experimental tracking crop (`extract --crop`).
- `pose.py` is the original prototype, superseded by `swimtrack/`. It's kept for reference only.

## Working conventions

- Each milestone in `MILESTONES.md` has a "done when" line. Work toward it, and check it before calling the milestone done.
- Prefer numbers over eyeballing. Report per-clip detection rate and keypoint confidence whenever pose code changes.
- Write generated videos and plots to `outputs/` (gitignored).
- Don't hard-code reference ranges without a source. Cite the paper or coach and put the ranges in `config/reference_ranges.toml` (notes in `docs/reference_ranges.md`).
