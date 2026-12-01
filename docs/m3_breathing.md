# M3: Breathing, first check on SWIM-360

Date: 2026-11-06. Reproduce: `python -m swimtrack.breath_eval outputs/swim360_videomode_rot_pre.npz` (code: `swimtrack/breath.py`, `swimtrack/breath_eval.py`).

## Verdict

- **Breathing pattern (every N strokes): promising.** It's right on 4 of the 5 swims where it can be checked, and the stroke rate it relies on comes from the same MediaPipe keypoints.
- **Individual breaths: partly.** 24 of 31 camera-side breaths are found (77%). Precision can't be measured: there are extra detections, and some are probably breaths away from the camera.
- **Breathing side: not possible yet.** It would need the face. SWIM-360's faces are blurred, and MediaPipe's eye/ear visibility doesn't follow the head turn.
- **Update (2026-12-01):** re-run on `outputs/swim360_video_rot_pre_z.npz` (the current `extract` code, near arm by shoulder depth). Pattern still 4/5; camera-side breaths found **25/31 (81%)**. Per-swim counts shift slightly from the table below (e.g. P021 swim2 now detects every 2 strokes, P021 swim1 2/4, P021 swim2 4/5, P022 6/7).
- So M3 is **not done**. Its "done when" needs breath counts and sides checked against a hand count on our own footage.

## Ground truth, and its limits

SWIM-360 has no breath labels. Annotators mark the **far-side eye** visible only when the face turns toward the camera. In frames, those bursts show the head lifted and the body rolled toward the camera, which is a breath. Bursts under 1.5 strokes apart are merged.

This only captures breaths **toward the camera**. Breaths away leave no mark in the labels.

| Swims | Camera-side breaths |
|---|---|
| P007 swim1, P021 swim1 | every 6 strokes, which fits bilateral breathing every 3 |
| P022 | every 4 strokes |
| P013, P014, P020 | none, so these swimmers probably breathe only away from the camera |

## Signal

The signal is nose height above the shoulder-hip line, in torso lengths. On single frames it separates breath frames from the rest only weakly:
- **From hand labels:** AUC 0.71–0.87, so the information exists.
- **From MediaPipe:** AUC 0.64–0.74.

Rhythm makes up for this. `breath.pattern` scores each N from 2 to 8 by autocorrelation at N stroke intervals and takes the best. `breath.events` takes peaks more than 1 standard deviation high and at least 1.5 strokes apart.

## Results (120 fps assumed, as in M2)

| swimmer | phase | camera-side breaths | every N strokes (labels) | every N strokes (detected) | events detected | camera-side breaths found |
|---|---|---|---|---|---|---|
| P007 | swim1 | 6 | 6.1 | 6 | 15 | 6/6 |
| P007 | swim2 | 8 | 5.6 | 6 | 16 | 7/8 |
| P012 | swim1 | 1 | – | 4 | 14 | 0/1 |
| P013 | swim1 | 0 | – | 2 | 13 | – |
| P014 | swim1 | 0 | – | 2 | 8 | – |
| P020 | swim2 | 0 | – | 4 | 13 | – |
| P021 | swim1 | 4 | 6.1 | 6 | 10 | 3/4 |
| P021 | swim2 | 5 | 5.0 (irregular: gaps 6, 6, 2, 4) | 7 | 12 | 3/5 |
| P022 | swim1 | 7 | 4.0 | 4 | 8 | 5/7 |

## Caveats

- **The pattern rule changed after the first run.** I first took the smallest N close to the best score. That rule gave 2/5, because the nose also bobs with body roll once per arm cycle, which makes N = 2 look good. Taking the best score gives 4/5. It was the rule used in exploration, but the change was made after seeing this data.
- **A result of "every 2 strokes" can't be told apart from plain body roll.** That covers P013 and P014.
- **Turns and push-offs aren't handled.**

## What would move M3 forward

- **Unblurred footage with an above-water side view.** The face and the mouth clearing the water show breaths, and their side, directly.
- **A hand count of breaths and sides on a few of our own clips.**
