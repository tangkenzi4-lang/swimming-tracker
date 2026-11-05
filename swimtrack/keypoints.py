"""Keypoint file format and landmark definitions.

A keypoints file (.npz) holds:
    landmarks  float32 (T, 33, 4)  x, y in pixels of the oriented frame; z (MediaPipe
                                   relative depth); visibility in [0, 1]. NaN where
                                   no pose was detected.
    detected   bool    (T,)        a pose was found in this frame
    fps, width, height, rotate     metadata (width/height are after rotation)
    preprocess bool                underwater preprocessing was applied
    source, model  str
No gap filling happens here: missing stays missing, so metrics can decide.
"""

from dataclasses import dataclass

import numpy as np

LANDMARKS = {
    "nose": 0,
    "left_ear": 7,
    "right_ear": 8,
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_hip": 23,
    "right_hip": 24,
    "left_knee": 25,
    "right_knee": 26,
    "left_ankle": 27,
    "right_ankle": 28,
}

CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (24, 26), (26, 28),
]


@dataclass
class Keypoints:
    landmarks: np.ndarray
    detected: np.ndarray
    fps: float
    width: int
    height: int
    rotate: int
    preprocess: bool
    source: str
    model: str

    def save(self, path: str) -> None:
        np.savez_compressed(
            path,
            landmarks=self.landmarks,
            detected=self.detected,
            fps=self.fps,
            width=self.width,
            height=self.height,
            rotate=self.rotate,
            preprocess=self.preprocess,
            source=self.source,
            model=self.model,
        )

    @classmethod
    def load(cls, path: str) -> "Keypoints":
        d = np.load(path)
        return cls(
            landmarks=d["landmarks"],
            detected=d["detected"],
            fps=float(d["fps"]),
            width=int(d["width"]),
            height=int(d["height"]),
            rotate=int(d["rotate"]),
            preprocess=bool(d["preprocess"]),
            source=str(d["source"]),
            model=str(d["model"]),
        )

    def point(self, frame: int, idx: int, min_vis: float = 0.5):
        """(x, y) for a landmark, or None if undetected or below min_vis."""
        x, y, _, vis = self.landmarks[frame, idx]
        if not self.detected[frame] or not vis >= min_vis:
            return None
        return (float(x), float(y))
