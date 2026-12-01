"""Score MediaPipe pose against SWIM-360 hand labels.

    python -m swimtrack.evaluate predict --name full_pre            # whole frame, preprocessing on
    python -m swimtrack.evaluate predict --name crop_pre --crop     # crop to the labeled box first
    python -m swimtrack.evaluate report outputs/swim360_*.npz

Frames are 10 source frames apart, so MediaPipe runs in IMAGE mode (no tracking).

Metric: PCK — a predicted joint is "correct" if it lands within `alpha` torso
lengths of the label (torso = labeled shoulder-to-hip distance, averaged over
both sides). Side-on views make left/right ambiguous, so we also report a
swap-tolerant score that lets each frame flip all left/right labels if that fits
better. Visible (flag 2) and occluded (flag 1) labels are scored separately:
occluded labels are the annotator's best guess, so they are a softer target.
"""

import argparse
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from .swim360 import COCO_NAMES, COCO_TO_MP, load_frames
from .video import preprocess_underwater, unrotate_points
from .video import rotate as rotate_frame

# COCO-17 left/right pairs (indices), used for the swap-tolerant score
LR_PAIRS = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)]
FLIP = np.arange(17)
for a, b in LR_PAIRS:
    FLIP[a], FLIP[b] = b, a

GROUPS = {
    "head": [0, 1, 2, 3, 4],
    "shoulder": [5, 6], "elbow": [7, 8], "wrist": [9, 10],
    "hip": [11, 12], "knee": [13, 14], "ankle": [15, 16],
}


def _crop_box(bbox, img_w, img_h, pad=0.25, min_aspect=0.6):
    """Expand a labeled box: pad all sides, then grow height so h >= min_aspect * w."""
    x, y, w, h = bbox
    cx, cy = x + w / 2, y + h / 2
    w2 = w * (1 + 2 * pad)
    h2 = max(h * (1 + 2 * pad), min_aspect * w2)
    x0, y0 = int(max(0, cx - w2 / 2)), int(max(0, cy - h2 / 2))
    x1, y1 = int(min(img_w, cx + w2 / 2)), int(min(img_h, cy + h2 / 2))
    return x0, y0, x1, y1


def _detect(lm, img_bgr, rotate: str):
    """Run the landmarker; returns (33, 3) x, y (pixels in img_bgr) + visibility, or None.

    rotate: "none", or "auto" = try 90° clockwise and counter-clockwise (a horizontal
    swimmer becomes upright) and keep the result with the higher mean visibility.
    Needs no labels, so it would work on real footage too.
    """
    H, W = img_bgr.shape[:2]
    candidates = []
    for deg in ([0] if rotate == "none" else [90, 270]):
        im = rotate_frame(img_bgr, deg)
        rgb = np.ascontiguousarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        if not res.pose_landmarks:
            continue
        rh, rw = im.shape[:2]
        pts = np.array([(p.x * rw, p.y * rh, p.visibility) for p in res.pose_landmarks[0]])
        candidates.append(unrotate_points(pts, deg, W, H))
    if not candidates:
        return None
    return max(candidates, key=lambda c: c[:, 2].mean())


def predict_tracked(model_path: str, preprocess: bool, rotate: str):
    """Label-free pipeline: SwimmerPose with its tracking crop, run through each
    sequence in order (reset at each new video). Uses no labeled boxes."""
    from .pose import SwimmerPose
    frames = load_frames()   # sorted by video, then frame index
    pred = np.full((len(frames), 17, 3), np.nan)
    with SwimmerPose(model_path, auto_rotate=(rotate == "auto"), crop=True,
                     preprocess=preprocess) as est:
        prev_video = None
        for i, f in enumerate(frames):
            if f.video != prev_video:
                est.reset()
                prev_video = f.video
            pts = est(cv2.imread(str(f.image_path)))
            if pts is not None:
                for c, m in enumerate(COCO_TO_MP):
                    pred[i, c] = (pts[m, 0], pts[m, 1], pts[m, 3])
            if (i + 1) % 250 == 0:
                print(f"  {i + 1}/{len(frames)}  {est.stats}")
        print(f"  final {est.stats}")
    gt = np.stack([f.keypoints for f in frames])
    meta = np.array([(f.swimmer, f.video, f.phase, str(f.image_path)) for f in frames])
    return pred, gt, meta


def predict(model_path: str, preprocess: bool, crop: bool, limit: int | None = None,
            rotate: str = "none"):
    frames = load_frames()
    if limit:
        frames = frames[:: max(1, len(frames) // limit)][:limit]
    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
    )
    pred = np.full((len(frames), 17, 3), np.nan)
    with vision.PoseLandmarker.create_from_options(options) as lm:
        for i, f in enumerate(frames):
            img = cv2.imread(str(f.image_path))
            H, W = img.shape[:2]
            x0, y0, x1, y1 = _crop_box(f.bbox, W, H) if crop else (0, 0, W, H)
            sub = img[y0:y1, x0:x1]
            if preprocess:
                sub = preprocess_underwater(sub)
            pts = _detect(lm, sub, rotate)
            if pts is not None:
                for c, m in enumerate(COCO_TO_MP):
                    pred[i, c] = (x0 + pts[m, 0], y0 + pts[m, 1], pts[m, 2])
            if (i + 1) % 250 == 0:
                print(f"  {i + 1}/{len(frames)}")
    gt = np.stack([f.keypoints for f in frames])
    meta = np.array([(f.swimmer, f.video, f.phase, str(f.image_path)) for f in frames])
    return pred, gt, meta


def _torso(gt):
    """Labeled shoulder-hip distance per frame (mean of both sides)."""
    l = np.linalg.norm(gt[:, 5, :2] - gt[:, 11, :2], axis=1)
    r = np.linalg.norm(gt[:, 6, :2] - gt[:, 12, :2], axis=1)
    return (l + r) / 2


def scores(pred, gt, alpha=0.2, swap_tolerant=False):
    """Per-frame, per-joint normalized error (N, 17); NaN where no prediction or no label."""
    torso = _torso(gt)[:, None]
    err = np.linalg.norm(pred[:, :, :2] - gt[:, :, :2], axis=2) / torso
    if swap_tolerant:
        err_f = np.linalg.norm(pred[:, FLIP, :2] - gt[:, :, :2], axis=2) / torso
        use_flip = np.nansum(err_f, axis=1) < np.nansum(err, axis=1)
        err = np.where(use_flip[:, None], err_f, err)
    err[gt[:, :, 2] == 0] = np.nan
    return err


def report(path: str, alpha: float = 0.2) -> str:
    d = np.load(path, allow_pickle=False)
    pred, gt = d["pred"], d["gt"]
    detected = ~np.isnan(pred[:, 0, 0])
    lines = [f"### {Path(path).stem}",
             f"Frames: {len(gt)}, pose detected in {detected.sum()} ({100 * detected.mean():.0f}%)", ""]
    lines.append(f"PCK@{alpha} torso (share of labeled joints within {alpha} torso lengths; "
                 "undetected frames count as misses). strict / swap-tolerant")
    lines.append("")
    lines.append("| joint | visible: strict | visible: swap-tol | occluded: strict | occluded: swap-tol "
                 "| median err (visible, detected, swap-tol) |")
    lines.append("|---|---|---|---|---|---|")
    e_s = scores(pred, gt, alpha)
    e_t = scores(pred, gt, alpha, swap_tolerant=True)
    for name, idx in GROUPS.items():
        row = [name]
        for flag in (2, 1):
            m = gt[:, idx, 2] == flag
            for e in (e_s, e_t):
                ok = (e[:, idx] < alpha) & m   # NaN (undetected) -> False -> miss
                row.append(f"{100 * ok.sum() / max(m.sum(), 1):.0f}% (n={m.sum()})" if e is e_s
                           else f"{100 * ok.sum() / max(m.sum(), 1):.0f}%")
        vis_det = (gt[:, idx, 2] == 2) & detected[:, None]
        row.append(f"{np.nanmedian(e_t[:, idx][vis_det]):.2f}")
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def predict_video(model_path: str, preprocess: bool, rotate: str, fps: float = 12.0):
    """The `swimtrack extract` default (VIDEO mode, tracking across frames) on SWIM-360.

    Each labeled sequence is fed in order as a video with a fresh tracker.
    fps = 12: labels are every 10th frame of what looks like 120 fps footage
    (docs/m2_stroke_rate.md), so 12 fps is real time. Also returns MediaPipe's
    relative depth z per COCO joint, which the stroke-rate near-arm choice uses.
    """
    from .extract import track_frames
    frames = load_frames()   # sorted by video, then frame index
    pred = np.full((len(frames), 17, 3), np.nan)
    z = np.full((len(frames), 17), np.nan)
    start = 0
    while start < len(frames):
        end = start
        while end < len(frames) and frames[end].video == frames[start].video:
            end += 1
        seq = frames[start:end]
        lms, det, _ = track_frames((cv2.imread(str(f.image_path)) for f in seq), fps, model_path,
                                   preprocess, auto_rotate=(rotate == "auto"), progress_every=0)
        mp_pts = lms[:, COCO_TO_MP]
        pred[start:end, :, :2] = mp_pts[..., :2]
        pred[start:end, :, 2] = mp_pts[..., 3]
        z[start:end] = mp_pts[..., 2]
        print(f"  {seq[0].video}: {len(seq)} frames, pose in {det.mean():.0%}", flush=True)
        start = end
    gt = np.stack([f.keypoints for f in frames])
    meta = np.array([(f.swimmer, f.video, f.phase, str(f.image_path)) for f in frames])
    return pred, gt, meta, z


def main():
    p = argparse.ArgumentParser(prog="swimtrack.evaluate")
    sub = p.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("predict")
    pr.add_argument("--name", required=True)
    pr.add_argument("--model", default="pose_landmarker_heavy.task")
    pr.add_argument("--crop", action="store_true", help="crop to the labeled box (oracle crop)")
    pr.add_argument("--track", action="store_true",
                    help="label-free tracking crop (swimtrack.pose.SwimmerPose); ignores --crop/--limit")
    pr.add_argument("--no-preprocess", action="store_true")
    pr.add_argument("--rotate", choices=("none", "auto"), default="none",
                    help="auto: also try the frame rotated 90° both ways, keep the more confident")
    pr.add_argument("--limit", type=int, help="evaluate an evenly spaced subset of N frames")
    pr.add_argument("--video", action="store_true",
                    help="VIDEO mode with tracking, as `swimtrack extract` does (default pipeline); saves depth too")
    rp = sub.add_parser("report")
    rp.add_argument("files", nargs="+")
    rp.add_argument("--alpha", type=float, default=0.2)
    a = p.parse_args()

    if a.cmd == "predict":
        extra = {}
        if a.video:
            pred, gt, meta, extra["z"] = predict_video(a.model, not a.no_preprocess, a.rotate)
        elif a.track:
            pred, gt, meta = predict_tracked(a.model, not a.no_preprocess, a.rotate)
        else:
            pred, gt, meta = predict(a.model, not a.no_preprocess, a.crop, a.limit, a.rotate)
        Path("outputs").mkdir(exist_ok=True)
        out = f"outputs/swim360_{a.name}.npz"
        np.savez_compressed(out, pred=pred, gt=gt, meta=meta, **extra)
        print(f"Saved {out}")
        print(report(out))
    else:
        for f in a.files:
            print(report(f, a.alpha))
            print()


if __name__ == "__main__":
    main()
