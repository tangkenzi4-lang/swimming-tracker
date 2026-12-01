"""RTMPose (via rtmlib) as an alternative pose model, scored on SWIM-360.

Top-down: a YOLOX person detector finds boxes, then RTMPose-m (256x192, trained
on 7 body datasets) places COCO-17 keypoints in each box. Models are ONNX files
in ~/.cache/rtmlib/hub/checkpoints (see docs/data_sources.md); the "balanced"
pair is used. Frames are single images, with no tracking between them.

If several people are found (other lanes), the one with the highest mean
keypoint score is kept. rotate="auto" also runs on the frame turned 90° each
way and keeps the higher-scoring result, as for MediaPipe: RTMPose's crop is
portrait-shaped, so a horizontal swimmer is squeezed.

    python -m swimtrack.rtm --rotate auto [--preprocess] [--limit N]
    -> outputs/swim360_rtm_<rot>_<pre|raw>.npz (same format as swimtrack.evaluate)
"""

import argparse
import time

import cv2
import numpy as np

from .swim360 import load_frames
from .video import preprocess_underwater, rotate as rotate_frame, unrotate_points


def _best_person(body, img):
    kps, scores = body(img)
    if len(kps) == 0:
        return None
    i = int(np.argmax(scores.mean(axis=1)))
    return np.column_stack([kps[i], scores[i]])


def detect(body, img, rotate: str):
    H, W = img.shape[:2]
    cands = []
    for deg in ([0] if rotate == "none" else [90, 270]):
        p = _best_person(body, rotate_frame(img, deg))
        if p is not None:
            cands.append(unrotate_points(p, deg, W, H) if deg else p)
    return max(cands, key=lambda c: c[:, 2].mean()) if cands else None


def predict(rotate: str = "auto", preprocess: bool = False, limit: int | None = None, mode: str = "balanced"):
    from rtmlib import Body
    body = Body(mode=mode, backend="onnxruntime", device="cpu")
    frames = load_frames()[:limit] if limit else load_frames()
    pred = np.full((len(frames), 17, 3), np.nan)
    t0 = time.time()
    for n, f in enumerate(frames):
        img = cv2.imread(str(f.image_path))
        if preprocess:
            img = preprocess_underwater(img)
        p = detect(body, img, rotate)
        if p is not None:
            pred[n] = p
        if n % 500 == 0:
            print(f"{n}/{len(frames)} {time.time() - t0:.0f}s", flush=True)
    gt = np.stack([f.keypoints for f in frames])
    meta = np.array([(f.swimmer, f.video, f.phase, str(f.image_path)) for f in frames])
    return pred, gt, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rotate", choices=("none", "auto"), default="auto")
    ap.add_argument("--preprocess", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--mode", default="balanced", choices=("lightweight", "balanced", "performance"))
    a = ap.parse_args()
    pred, gt, meta = predict(a.rotate, a.preprocess, a.limit, a.mode)
    name = f"swim360_rtm_{'rot' if a.rotate == 'auto' else 'norot'}_{'pre' if a.preprocess else 'raw'}"
    if a.limit:
        name += f"_smoke{a.limit}"
    out = f"outputs/{name}.npz"
    np.savez_compressed(out, pred=pred, gt=gt, meta=meta)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
