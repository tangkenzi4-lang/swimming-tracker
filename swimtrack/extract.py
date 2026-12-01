"""Run pose estimation on a video and save raw keypoints."""

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from .keypoints import Keypoints
from .video import preprocess_underwater, rotate, unrotate_points


def _landmarker(model_path: str):
    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.PoseLandmarker.create_from_options(options)


def _extract_tracked(video_path, model_path, rotate_deg, preprocess, auto_rotate, progress_every):
    """Per-frame pose with the tracking crop (see swimtrack.pose)."""
    from .pose import SwimmerPose

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    rows, detected = [], []
    width = height = 0
    with SwimmerPose(model_path, auto_rotate=auto_rotate, crop=True, preprocess=preprocess) as est:
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = rotate(frame, rotate_deg)
            height, width = frame.shape[:2]
            pts = est(frame)
            rows.append(pts if pts is not None else np.full((33, 4), np.nan))
            detected.append(pts is not None)
            i += 1
            if progress_every and i % progress_every == 0:
                print(f"  frame {i}/{total}")
        print(f"  pose from crop: {est.stats['crop']}, from full frame: {est.stats['full']}, "
              f"none: {est.stats['none']}")
    cap.release()
    return Keypoints(
        landmarks=np.asarray(rows, dtype=np.float32).reshape(-1, 33, 4),
        detected=np.asarray(detected, dtype=bool),
        fps=float(fps), width=width, height=height, rotate=rotate_deg,
        preprocess=preprocess, source=video_path, model=model_path,
        auto_rotate=auto_rotate, crop=True,
    )


def extract(
    video_path: str,
    model_path: str,
    rotate_deg: int = 0,
    preprocess: bool = True,
    auto_rotate: bool = False,
    progress_every: int = 300,
    crop: bool = False,
) -> Keypoints:
    """Pose per frame. Coordinates are in the frame after `rotate_deg`.

    auto_rotate: MediaPipe expects upright people, and a side-on swimmer is
    horizontal. With this on, each frame is also analysed turned 90° clockwise and
    counter-clockwise (one tracker per direction, so each keeps its own temporal
    tracking), and the more confident of the two is kept. Measured on SWIM-360,
    this lifts visible-wrist accuracy from 29% to 51% on whole frames. Costs 2x time.
    """
    if crop:
        return _extract_tracked(video_path, model_path, rotate_deg, preprocess, auto_rotate, progress_every)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    def frames():
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    return
                yield rotate(frame, rotate_deg)
        finally:
            cap.release()

    lms, detected, (width, height) = track_frames(frames(), fps, model_path, preprocess, auto_rotate,
                                                  progress_every, total)
    return Keypoints(
        landmarks=lms,
        detected=detected,
        fps=float(fps),
        width=width,
        height=height,
        rotate=rotate_deg,
        preprocess=preprocess,
        source=video_path,
        model=model_path,
        auto_rotate=auto_rotate,
    )


def track_frames(frames, fps: float, model_path: str, preprocess: bool = True, auto_rotate: bool = True,
                 progress_every: int = 300, total: int | None = None):
    """MediaPipe VIDEO mode over an iterable of BGR frames (consecutive, `fps` apart).

    Returns (landmarks (T, 33, 4) float32, detected (T,), (width, height)).
    Shared by `extract` (video files) and `evaluate predict --video` (SWIM-360
    image sequences), so both measure the same pipeline.
    """
    turns = [90, 270] if auto_rotate else [0]
    landmarkers = [_landmarker(model_path) for _ in turns]

    rows, detected, chosen = [], [], []
    width = height = 0
    try:
        for i, frame in enumerate(frames):
            height, width = frame.shape[:2]
            model_in = preprocess_underwater(frame) if preprocess else frame
            ts = int(i * 1000 / fps)

            best, best_turn = None, -1
            for turn, lm in zip(turns, landmarkers):
                im = rotate(model_in, turn)
                rgb = np.ascontiguousarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
                result = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
                if not result.pose_landmarks:
                    continue
                rh, rw = im.shape[:2]
                pts = np.array([[l.x * rw, l.y * rh, l.z, l.visibility] for l in result.pose_landmarks[0]])
                pts = unrotate_points(pts, turn, width, height)
                if best is None or pts[:, 3].mean() > best[:, 3].mean():
                    best, best_turn = pts, turn

            rows.append(best if best is not None else np.full((33, 4), np.nan))
            detected.append(best is not None)
            chosen.append(best_turn)
            if progress_every and (i + 1) % progress_every == 0:
                print(f"  frame {i + 1}/{total or '?'}")
    finally:
        for lm in landmarkers:
            lm.close()

    if auto_rotate:
        c = np.array(chosen)
        print(f"  auto-rotate picked 90°: {(c == 90).sum()}, 270°: {(c == 270).sum()}, none found: {(c == -1).sum()}")
    lms = np.asarray(rows, dtype=np.float32).reshape(-1, 33, 4)
    return lms, np.asarray(detected, dtype=bool), (width, height)
