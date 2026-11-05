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

Videos, model files, and outputs are gitignored. Never commit footage: it shows real people.

## Tech stack

- Python 3.14 in `venv/` (mediapipe 0.10.33, opencv 4.13, numpy, matplotlib)
- Model: `pose_landmarker_heavy.task` in the repo root (gitignored)
- Training later on a GPU (UCSD DSMLP/DataHub or Colab)
- Hosting later (Hugging Face Spaces or Vercel)

## How to run

```bash
source venv/bin/activate
python -m swimtrack run v1.mp4            # extract + render
python -m swimtrack extract v1.mp4        # video -> outputs/v1.keypoints.npz (slow: ~40 s for v1)
python -m swimtrack render v1.mp4        # keypoints -> outputs/v1.annotated.mp4 (fast)
```

Options: `--rotate 90|180|270` for clips filmed sideways (none of the current clips need it), `--no-preprocess` to skip the underwater color fix, and `--min-vis` for the confidence threshold.

## Code layout

- `swimtrack/extract.py` runs MediaPipe and returns raw keypoints. It never fills gaps.
- `swimtrack/keypoints.py` defines the `.npz` format (see its docstring) and the landmark indices.
- `swimtrack/geometry.py` computes joint and body-line angles. It returns `None` when an input is missing.
- `swimtrack/render.py` draws the overlay. It draws low-confidence joints dim and never uses them for metrics.
- `swimtrack/video.py` holds the rotation and preprocessing shared by extract and render.
- `pose.py` is the original prototype, superseded by `swimtrack/`. It's kept for reference only.

## Working conventions

- Each milestone in `MILESTONES.md` has a "done when" line. Work toward it, and check it before calling the milestone done.
- Prefer numbers over eyeballing. Report per-clip detection rate and keypoint confidence whenever pose code changes.
- Write generated videos and plots to `outputs/` (gitignored).
- Don't hard-code reference ranges without a source. Cite the paper or coach and put the ranges in one config file.
