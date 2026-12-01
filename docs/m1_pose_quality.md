# M1: Pose quality on current footage

Date: 2026-11-05. Model: MediaPipe Pose Landmarker **heavy**, one pose per frame, confidence thresholds 0.5.

## Verdict

- **v1 (underwater, side-on) is the only clip usable for freestyle metrics, and only partly.** Shoulders and hips are tracked whenever a pose is found, which supports body-line angle and probably stroke timing. Elbows and wrists are found in about half the frames, so elbow angles are marginal. Knees are found in a third of frames, so kick cues are not supported yet.
- **The deck clips (v2–v5) can't support v1 metrics.** The model finds a pose mainly when the swimmer is close and not splashing: standing, pushing off, or gliding. Once the swimmer is actually stroking it mostly loses them. These clips also seem to include strokes other than freestyle (see the hand-check notes).
- **Keep the underwater preprocessing on.** It improved detection on every clip, and by the most on underwater footage (v1: 66% vs 22%).

So the next blocker is **footage, not code**. See "What footage to collect" below.

## Numbers

`python -m swimtrack quality outputs/v?.{pre,raw}.keypoints.npz`

- **"pre"** means the underwater color/contrast fix was on; **"raw"** means it was off.
- **"Usable %"** is the share of *all* frames where at least one side of that joint has visibility ≥ 0.5.
- **Jitter** is the median frame-to-frame movement, measured in torso lengths.
- **Length CV** is the variation in limb length. Above ~0.3 means tracking is inconsistent.

| run | detected % | shoulder | elbow | wrist | hip | knee | ankle | wrist jitter | ankle jitter | upper arm CV | forearm CV | thigh CV | shin CV |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v1.pre | **66** | 66 | 46 | 51 | 66 | 33 | 46 | 0.11 | 0.09 | 0.28 | 0.29 | 0.20 | 0.20 |
| v2.pre | 57 | 57 | 52 | 52 | 57 | 47 | 34 | 0.05 | 0.12 | 0.28 | 0.34 | 0.34 | 0.48 |
| v3.pre | 33 | 33 | 23 | 24 | 29 | 11 | 20 | 0.25 | 0.18 | 0.41 | 0.43 | 0.28 | 0.43 |
| v4.pre | 29 | 29 | 12 | 7 | 29 | 2 | 9 | 0.33 | 0.30 | 0.32 | 0.46 | – | – |
| v5.pre | 24 | 24 | 8 | 11 | 24 | 4 | 7 | 0.27 | 0.28 | 0.47 | 0.48 | 0.47 | 0.45 |
| v1.raw | 22 | 22 | 16 | 14 | 22 | 9 | 13 | 0.10 | 0.09 | 0.52 | 0.37 | 0.50 | 0.44 |
| v2.raw | 48 | 48 | 48 | 48 | 48 | 40 | 26 | 0.05 | 0.12 | 0.24 | 0.28 | 0.35 | 0.45 |
| v3.raw | 31 | 31 | 24 | 24 | 30 | 6 | 10 | 0.22 | 0.16 | 0.35 | 0.35 | 0.37 | 0.34 |
| v4.raw | 11 | 11 | 7 | 7 | 11 | 2 | 6 | 0.28 | 0.28 | 0.46 | 0.31 | – | – |
| v5.raw | 16 | 16 | 4 | 2 | 16 | 2 | 3 | 0.24 | 0.29 | 0.43 | 0.44 | 0.33 | 0.33 |

v1.pre is the only run with both decent coverage and stable limb lengths (CV 0.20–0.29). On the deck clips, jitter is 2–3× higher and limb lengths vary by 30–50%, which means that even when a pose is "detected", it often isn't on the right body parts.

## Hand-check (20 evenly spaced frames per clip)

To regenerate the sheets: `python -m swimtrack sheet <clip> --keypoints outputs/<clip>.pre.keypoints.npz --output outputs/<clip>.sheet.jpg`

| Clip | Skeleton roughly on the swimmer | Notes |
|---|---|---|
| v1 | ~10/20 | Fails when the swimmer is coming toward or going away from the camera. Some frames show a second swimmer. When it works, the arms are often folded onto the body line, so arm placement needs a closer look. |
| v2 | ~9/20 | Good while the swimmer is standing, pushing off, or gliding in streamline (frames 20–201). Lost once they swim away with splash (222+). No freestyle strokes are tracked. |
| v3 | ~2/20 | Splash hides the body during freestyle. Later frames (around 539–616) appear to be backstroke. |
| v4 | ~3/20 | The swimmer is small in the frame. The frames that do track appear to be backstroke (arm recovering straight up). |
| v5 | ~3/20 | Appears to be mixed strokes (head-up breaststroke-like frames near 105–844, possibly butterfly near 1899). The swimmer is mostly small. |

The stroke labels come from low-resolution thumbnails, so they're worth confirming by watching the clips.

## Measured accuracy on labeled footage (SWIM-360)

Date: 2026-11-05.
- **Data:** 4,031 hand-labeled underwater freestyle frames from 10 swimmers (see `docs/data_sources.md`).
- **Model:** MediaPipe heavy, with the underwater preprocessing on unless noted.
- **Two modes:**
  - **IMAGE mode:** each frame is analysed on its own.
  - **VIDEO mode:** MediaPipe's own tracking carries information between frames. Each sequence is fed in order, with a fresh tracker per sequence. Labeled frames are 10 source frames apart, so the timestamps assume 30 fps.
- **Reproduce:** `python -m swimtrack.evaluate report outputs/swim360_*.npz`. Code is in `swimtrack/evaluate.py`. The VIDEO-mode runs used an ad-hoc script that does what `swimtrack extract` does.
- **Metric:** PCK@0.2 is the share of labeled joints that MediaPipe places within 0.2 torso lengths of the hand label. Frames with no detection count as misses. The scores below are for **visible** joints and are swap-tolerant (each frame may flip left/right if that fits better).

| config | uses labels? | detected | head | shoulder | elbow | wrist | hip | knee | ankle |
|---|---|---|---|---|---|---|---|---|---|
| IMAGE, whole frame | no | 61% | 39% | 32% | 30% | 29% | 36% | 37% | 35% |
| IMAGE, whole frame + auto-rotate | no | 85% | 59% | 53% | 52% | 51% | 51% | 58% | 54% |
| IMAGE, crop to labeled box | **yes** | 87% | 69% | 64% | 58% | 57% | 66% | 70% | 65% |
| IMAGE, tracking crop + auto-rotate (`extract --crop`) | no | 97% | 72% | 69% | 61% | 60% | 68% | 73% | 68% |
| IMAGE, labeled-box crop + auto-rotate | **yes** | 96% | 78% | 74% | 69% | 68% | 74% | 80% | 74% |
| IMAGE, labeled-box crop + auto-rotate, no preprocessing | **yes** | 94% | 66% | 61% | 52% | 51% | 67% | 68% | 61% |
| VIDEO, whole frame | no | 98% | 81% | 77% | 72% | 71% | 77% | 85% | 79% |
| VIDEO + tracking crop, more confident per frame | no | 100% | 85% | 81% | 76% | 76% | 78% | 87% | 81% |
| **VIDEO, whole frame + auto-rotate (`swimtrack extract` default)** | no | **99%** | **88%** | **83%** | **78%** | **77%** | **80%** | **90%** | **84%** |

"Auto-rotate" runs MediaPipe on the frame turned 90° each way, so the horizontal swimmer looks upright, and keeps the more confident result. "Tracking crop" crops around the previous frame's pose (`swimtrack/pose.py`). The labeled-box rows use the dataset's own boxes, so they can't be used on real footage; they're there for comparison.

### Findings
1. **MediaPipe on single frames is poor on side-on swimmers.** It finds a pose in 61% of frames and places joints correctly about 30–40% of the time. It expects upright people, and the swimmer is a long, thin shape in a wide frame.
2. **MediaPipe's own video tracking is the biggest single win.** Wrists go from 29% to 71%, even though these frames are 10 source frames apart. On continuous video it should do at least as well.
3. **Auto-rotate adds about 5 points on top of video tracking** (wrists 71% → 77%, knees 85% → 90%). Keep it on, even though it doubles the extract time.
4. **The tracking crop isn't worth it.** It needs single-frame mode, and losing video tracking costs more than the crop gains: it gets 60% vs 77%. Combined with video tracking it doesn't beat video tracking alone. It also made `v1` worse (39% of frames with a pose vs 72%). It's kept as `extract --crop` for reference only.
5. **The underwater preprocessing helps,** by 7–17 points per joint. Keep it on.
6. **Hidden joints are mostly wrong.** Even with the best setup, only about 22% of occluded wrists and 27% of occluded elbows land within 0.2 torso lengths. Use only the near-side arm for elbow angles.
7. **Results vary a lot by swimmer and phase.** In single-frame mode, wrist PCK ranged from 48% (P021) to 81% (P013). Turns and P021 are the weakest.
8. **Typical error is small once a pose is found.** The median error for visible wrists is 0.07–0.08 torso lengths, about 3–4 cm on an adult. So errors are mostly "completely wrong" frames (wrong person, a squashed skeleton) rather than slight misplacement, and these can be filtered out with checks for jumps and impossible limb lengths.

### Remaining failure types (labeled-box crop + auto-rotate, single frames)
- **Swimmer partly out of frame,** mostly at turns. These also blow up the normalized error, because the labeled torso becomes tiny.
- **Another swimmer inside the crop:** P021 often locks onto the next lane.
- **Bubbles and splash at push-offs and turns.**
- 150 frames (4%) still have no detection, including some clear, frame-filling P021 shots.

### What this changes
- **Done: auto-rotate in `swimtrack extract`** (on by default). On `v1` it helps less than on SWIM-360:

  | v1 | detected | elbow usable | wrist usable | knee usable | ankle usable |
  |---|---|---|---|---|---|
  | before | 66% | 46% | 51% | 33% | 46% |
  | auto-rotate | 72% | 52% | 55% | 37% | 52% |

  It gained 295 frames and lost 186. The facing direction stays stable (22 flips in 1,332 consecutive frame pairs). `v1` is 640×360, so the swimmer is only about 80 px long by the time MediaPipe shrinks the frame.
- **Tried and dropped as the default: the tracking crop** (see finding 4). On `v1` it found poses in only 39% of frames.
- **Current default** (`swimtrack extract`): VIDEO mode + auto-rotate + underwater preprocessing. On labeled footage that's 77% of visible wrists and 78% of elbows correct.
- **If arm accuracy needs to go higher:** fine-tune a pose model on SWIM-360, or try RTMPose. With MediaPipe's current numbers, the bigger lever is probably better footage (higher resolution, a swimmer who fills more of the frame), not more pose engineering.

## RTMPose (2026-11-06)

`swimtrack/rtm.py` runs RTMPose-m (rtmlib "balanced": a YOLOX-m person detector plus RTMPose-m 256×192, trained on 7 body datasets) on each frame alone. There's no tracking between frames. Reproduce with `python -m swimtrack.rtm --rotate auto`, then `python -m swimtrack.evaluate report outputs/swim360_rtm_*.npz`. Visible joints, swap-tolerant PCK@0.2:

| config | shoulder | elbow | wrist | hip | knee |
|---|---|---|---|---|---|
| RTMPose-m, whole frame | 60% | 47% | 46% | 50% | 59% |
| RTMPose-m + auto-rotate | **70%** | **60%** | **56%** | **72%** | **78%** |
| RTMPose-m + auto-rotate + underwater preprocessing | 64% | 56% | 54% | 67% | 73% |
| *for comparison:* MediaPipe IMAGE + auto-rotate | 53% | 52% | 51% | 51% | 58% |
| *for comparison:* **MediaPipe VIDEO + auto-rotate (default)** | **83%** | **78%** | **77%** | **80%** | **90%** |

- **Frame by frame, RTMPose beats MediaPipe** (wrists 56% vs 51%). But MediaPipe's video tracking is worth much more, so the default stays.
- **Downstream it's worse on everything.** Stroke rate is within ±6% on 2/9 swims (MediaPipe: 7/9). The catch elbow is within 10° on 56% of frames (58%). Hip bend is within 10° on 68% (78%). The breathing pattern is right on 1/5 (4/5).
- **Auto-rotate helps RTMPose too** (+10 points on wrists). Its crop is portrait-shaped, so a horizontal swimmer is squeezed.
- **Underwater preprocessing hurts RTMPose** (−2 to −5 points), unlike MediaPipe.
- **Not tried:** RTMPose-x ("performance", another download), and smoothing RTMPose over time. The bigger lever is still fine-tuning on SWIM-360 (needs a GPU) or better footage.

## Not tried yet

- **MediaPipe "full"/"lite" models:** these would need another model file downloaded. Heavy is the most accurate of the three, so they are unlikely to help.
- **Cropping with a proper person detector**, as opposed to our pose-based tracking crop. It might still help the deck clips, where the swimmer is tiny, but the tracking crop didn't help underwater.

## What footage to collect

Footage like this would let M2–M4 proceed:

- Underwater, side-on: a camera at about mid-depth, pointed at right angles to the lane.
- Fixed camera, or panned to follow the swimmer.
- The swimmer fills at least a third of the frame width.
- One swimmer in view, freestyle only, several full stroke cycles per pass.
- 1080p if possible, and 60 fps if the camera supports it (better for wrist and elbow timing).
- Optionally, an above-water side shot of the same pass, to get breathing from above the surface.
- Consent from every swimmer in the shot.
