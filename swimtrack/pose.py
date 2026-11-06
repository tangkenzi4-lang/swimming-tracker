"""Pose estimation tuned for side-on swimmers: auto-rotation + a tracking crop.

STATUS: experimental, not the default. On SWIM-360 it scored 60% on visible
wrists, against 77% for MediaPipe's own VIDEO-mode tracking on the whole frame
with auto-rotation (swimtrack.extract's default). Losing VIDEO-mode tracking
costs more than the crop gains. Kept for reference and for `extract --crop`.

Measured on SWIM-360 (docs/m1_pose_quality.md), MediaPipe does much better when
(a) the horizontal swimmer is turned upright and (b) the image is cropped to the
swimmer, so the body fills the model's small input. This module does both
without labels:

- auto-rotate: run on the image turned 90° clockwise and counter-clockwise; keep
  the more confident result.
- tracking crop: crop around the previous frame's keypoints (padded). If the
  crop finds nothing, or nothing has been seen for `max_lost` frames, fall back
  to the whole frame to (re)acquire the swimmer.

Runs MediaPipe in IMAGE mode, because the crop window moves every frame and
MediaPipe's own VIDEO-mode tracking assumes a fixed image.
"""

from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from .video import preprocess_underwater, rotate, unrotate_points


@dataclass
class CropParams:
    pad: float = 0.25          # padding on each side, as a fraction of box width
    min_aspect: float = 0.6    # crop height >= min_aspect * crop width
    min_frac: float = 0.15     # crop width >= this fraction of frame width
    box_vis: float = 0.3       # landmarks used for the box need this visibility
    max_lost: int = 5          # frames without a pose before re-acquiring on the full frame


class SwimmerPose:
    def __init__(self, model_path: str, auto_rotate: bool = True, crop: bool = True,
                 preprocess: bool = True, params: CropParams | None = None):
        options = vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
        )
        self._lm = vision.PoseLandmarker.create_from_options(options)
        self.turns = [90, 270] if auto_rotate else [0]
        self.crop = crop
        self.preprocess = preprocess
        self.p = params or CropParams()
        self.reset()
        self.stats = {"crop": 0, "full": 0, "none": 0}

    def reset(self):
        """Forget the tracked box (call at the start of each new clip/sequence)."""
        self._box = None
        self._lost = 0

    def close(self):
        self._lm.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # -- internals -----------------------------------------------------------

    def _run(self, img):
        """Best pose in img over the rotations: (33, 4) x, y, z, vis in img pixels."""
        H, W = img.shape[:2]
        best = None
        for turn in self.turns:
            im = rotate(img, turn)
            rgb = np.ascontiguousarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
            res = self._lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            if not res.pose_landmarks:
                continue
            rh, rw = im.shape[:2]
            pts = np.array([[l.x * rw, l.y * rh, l.z, l.visibility] for l in res.pose_landmarks[0]])
            pts = unrotate_points(pts, turn, W, H)
            if best is None or pts[:, 3].mean() > best[:, 3].mean():
                best = pts
        return best

    def _box_from(self, pts, W, H):
        use = pts[pts[:, 3] >= self.p.box_vis]
        if len(use) < 4:
            use = pts
        x0, y0 = use[:, 0].min(), use[:, 1].min()
        x1, y1 = use[:, 0].max(), use[:, 1].max()
        w = max(x1 - x0, 1.0) * (1 + 2 * self.p.pad)
        w = max(w, self.p.min_frac * W)
        h = max((y1 - y0) * (1 + 2 * self.p.pad), self.p.min_aspect * w)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        bx0, by0 = int(max(0, cx - w / 2)), int(max(0, cy - h / 2))
        bx1, by1 = int(min(W, cx + w / 2)), int(min(H, cy + h / 2))
        if bx1 - bx0 < 16 or by1 - by0 < 16:
            return None
        return bx0, by0, bx1, by1

    # -- public --------------------------------------------------------------

    def __call__(self, frame_bgr):
        """Pose for one frame: (33, 4) x, y, z, visibility in frame pixels, or None."""
        H, W = frame_bgr.shape[:2]
        img = preprocess_underwater(frame_bgr) if self.preprocess else frame_bgr

        pts = None
        if self.crop and self._box is not None:
            x0, y0, x1, y1 = self._box
            sub = self._run(img[y0:y1, x0:x1])
            if sub is not None:
                sub[:, 0] += x0
                sub[:, 1] += y0
                pts = sub
                self.stats["crop"] += 1
        if pts is None:
            pts = self._run(img)
            self.stats["full" if pts is not None else "none"] += 1

        if pts is not None:
            self._lost = 0
            if self.crop:
                self._box = self._box_from(pts, W, H)
        else:
            self._lost += 1
            if self._lost > self.p.max_lost:
                self._box = None
        return pts
