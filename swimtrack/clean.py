"""Throw out pose estimates that are physically impossible.

M1 found that once MediaPipe finds the right body, joints are usually within a
few cm; the errors that matter are whole frames or joints that are completely
wrong (wrong swimmer, skeleton squashed onto the legs). Three label-free checks:

1. torso: the shoulder-hip distance can't suddenly change size. A frame whose
   torso length is far from the rolling median of nearby frames is dropped.
2. limb length: in a 2D image a limb can look shorter (pointing toward the
   camera) but never much longer than it really is. A segment much longer than
   anatomy allows, relative to the torso, marks its far joint as bad.
3. jumps (continuous video only): a joint that is far from the median of its
   neighbours in time is a one-frame glitch.

Flagged joints get visibility 0, so everything downstream that applies a
visibility threshold (metrics, stroke detection, drawing) ignores them.
Dropped frames get detected = False.
"""

from dataclasses import dataclass, replace

import numpy as np

from .keypoints import Keypoints

SH = (11, 12)
HIP = (23, 24)
# (near joint, far joint, max length / torso length). Typical adult ratios are
# about 0.6 upper arm, 0.5 forearm, 0.85 thigh and shin; the caps leave room
# for estimation noise and perspective.
SEGMENTS = [
    (11, 13, 0.95), (12, 14, 0.95),   # upper arm -> elbow
    (13, 15, 0.85), (14, 16, 0.85),   # forearm   -> wrist
    (23, 25, 1.30), (24, 26, 1.30),   # thigh     -> knee
    (25, 27, 1.30), (26, 28, 1.30),   # shin      -> ankle
]
TRACKED = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 0]


@dataclass
class CleanParams:
    torso_window: int = 31        # frames for the rolling median torso length
    torso_ratio: float = 1.5      # drop frame if torso is >1.5x or <1/1.5x the median
    jump_window: int = 5          # frames for the rolling median position
    jump_torso: float = 1.0       # flag joint further than this (torso lengths) from it.
    # 0.5 removed real wrist pulls on v1: a pull's lowest point is a sharp turn in
    # the wrist path, which a tighter threshold mistakes for a glitch.


def _torso(lm):
    both = np.stack([
        np.linalg.norm(lm[:, SH[0], :2] - lm[:, HIP[0], :2], axis=1),
        np.linalg.norm(lm[:, SH[1], :2] - lm[:, HIP[1], :2], axis=1),
    ])
    n = np.isfinite(both).sum(axis=0)
    return np.where(n > 0, np.nansum(both, axis=0) / np.maximum(n, 1), np.nan)


def _rolling_nanmedian(x, window):
    half = window // 2
    out = np.full(len(x), np.nan)
    for i in range(len(x)):
        w = x[max(0, i - half): i + half + 1]
        w = w[np.isfinite(w)]
        if len(w):
            out[i] = np.median(w)
    return out


def flags(landmarks: np.ndarray, detected: np.ndarray, continuous: bool = True,
          p: CleanParams | None = None):
    """Return (bad_frame (T,), bad_joint (T, 33), reasons dict of counts).

    landmarks: (T, 33, >=2) pixel x, y in MediaPipe order. continuous: frames are
    consecutive video frames (enables the jump check).
    """
    p = p or CleanParams()
    lm = landmarks.astype(float)
    T = len(lm)
    bad_frame = ~detected.copy()
    bad_joint = np.zeros((T, 33), dtype=bool)
    reasons = {"torso_frames": 0, "limb_joints": 0, "jump_joints": 0}

    with np.errstate(invalid="ignore"):
        torso = _torso(lm)
    torso[~detected] = np.nan
    med = _rolling_nanmedian(torso, p.torso_window)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = torso / med
        torso_bad = detected & ((ratio > p.torso_ratio) | (ratio < 1 / p.torso_ratio) | ~np.isfinite(ratio))
    reasons["torso_frames"] = int(torso_bad.sum())
    bad_frame |= torso_bad

    ref = med  # reference torso for limb and jump checks: robust to the frame's own torso glitch
    for a, b, cap in SEGMENTS:
        length = np.linalg.norm(lm[:, a, :2] - lm[:, b, :2], axis=1)
        with np.errstate(invalid="ignore"):
            too_long = length > cap * ref
        too_long &= ~bad_frame
        bad_joint[:, b] |= too_long
    reasons["limb_joints"] = int(bad_joint.sum())

    if continuous:
        for j in TRACKED:
            x = np.where(bad_frame, np.nan, lm[:, j, 0])
            y = np.where(bad_frame, np.nan, lm[:, j, 1])
            mx, my = _rolling_nanmedian(x, p.jump_window), _rolling_nanmedian(y, p.jump_window)
            with np.errstate(invalid="ignore"):
                jump = np.hypot(x - mx, y - my) > p.jump_torso * ref
            new = jump & ~bad_joint[:, j]
            reasons["jump_joints"] += int(new.sum())
            bad_joint[:, j] |= jump
    bad_joint[bad_frame] = False
    return bad_frame, bad_joint, reasons


def clean(kp: Keypoints, p: CleanParams | None = None) -> tuple[Keypoints, dict]:
    bad_frame, bad_joint, reasons = flags(kp.landmarks, kp.detected, continuous=True, p=p)
    lm = kp.landmarks.copy()
    lm[..., 3] = np.where(bad_joint, 0.0, lm[..., 3])
    reasons["frames_before"] = int(kp.detected.sum())
    reasons["frames_after"] = int((kp.detected & ~bad_frame).sum())
    return replace(kp, landmarks=lm, detected=kp.detected & ~bad_frame), reasons
