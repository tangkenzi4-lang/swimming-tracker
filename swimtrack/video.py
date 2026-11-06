"""Shared video helpers: frame orientation and preprocessing.

Extract and render must transform frames identically, so both use these.
"""

import cv2
import numpy as np

_ROTATIONS = {
    0: None,
    90: cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}


def rotate(frame: np.ndarray, degrees: int) -> np.ndarray:
    """Rotate clockwise by 0/90/180/270 degrees."""
    code = _ROTATIONS[degrees]
    return frame if code is None else cv2.rotate(frame, code)


def unrotate_points(pts: np.ndarray, degrees: int, w: int, h: int) -> np.ndarray:
    """Map (N, >=2) pixel points from a frame rotated clockwise by `degrees` back to
    the original w x h frame. Extra columns (e.g. visibility) are kept."""
    out = pts.copy()
    u, v = pts[:, 0], pts[:, 1]
    if degrees == 90:      # original (x, y) -> rotated (h-1-y, x)
        out[:, 0], out[:, 1] = v, h - 1 - u
    elif degrees == 270:   # original (x, y) -> rotated (y, w-1-x)
        out[:, 0], out[:, 1] = w - 1 - v, u
    elif degrees == 180:
        out[:, 0], out[:, 1] = w - 1 - u, h - 1 - v
    return out


def preprocess_underwater(frame: np.ndarray) -> np.ndarray:
    """Restore some red (absorbed underwater) and boost local contrast."""
    b, g, r = cv2.split(frame)
    r = np.clip(r.astype(np.int16) + 40, 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(cv2.merge([b, g, r]), cv2.COLOR_BGR2LAB)
    l, a, b_ch = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b_ch]), cv2.COLOR_LAB2BGR)


def open_writer(path: str, fps: float, size: tuple[int, int]) -> cv2.VideoWriter:
    """Open an mp4 writer, preferring H.264 and falling back to mp4v."""
    for codec in ("avc1", "mp4v"):
        w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*codec), fps, size)
        if w.isOpened():
            return w
    raise RuntimeError(f"Could not open video writer for {path}")
