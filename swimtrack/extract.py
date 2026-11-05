"""Run pose estimation on a video and save raw keypoints."""

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from .keypoints import Keypoints
from .video import preprocess_underwater, rotate


def extract(
    video_path: str,
    model_path: str,
    rotate_deg: int = 0,
    preprocess: bool = True,
    progress_every: int = 300,
) -> Keypoints:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    rows, detected = [], []
    width = height = 0
    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = rotate(frame, rotate_deg)
            height, width = frame.shape[:2]
            model_in = preprocess_underwater(frame) if preprocess else frame
            rgb = cv2.cvtColor(model_in, cv2.COLOR_BGR2RGB)
            result = landmarker.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                int(i * 1000 / fps),
            )
            if result.pose_landmarks:
                lms = result.pose_landmarks[0]
                rows.append([[l.x * width, l.y * height, l.z, l.visibility] for l in lms])
                detected.append(True)
            else:
                rows.append(np.full((33, 4), np.nan))
                detected.append(False)
            i += 1
            if progress_every and i % progress_every == 0:
                print(f"  frame {i}/{total}")
    cap.release()

    return Keypoints(
        landmarks=np.asarray(rows, dtype=np.float32).reshape(-1, 33, 4),
        detected=np.asarray(detected, dtype=bool),
        fps=float(fps),
        width=width,
        height=height,
        rotate=rotate_deg,
        preprocess=preprocess,
        source=video_path,
        model=model_path,
    )
