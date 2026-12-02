"""Local horizontal at the swimmer, from the pool's straight lines (camera-tilt correction).

The trunk angle should be measured against the water's horizontal, not the
video frame's, so a tilted camera doesn't shift it. Pools have many straight
lines that run along the lane: lane ropes, floor lane lines, gutter and tile
edges. In the image they all point at one vanishing point. If the camera is
square to the lane, that point is at infinity and the lines are parallel.
The image of a horizontal line through the swimmer, running along the lane,
points at the same vanishing point. So the local horizontal at the swimmer is
the direction from the body centre toward the vanishing point. A single line
(e.g. the water surface) is not enough on its own: in an oblique view the
floor lines and the surface lines tilt in opposite directions.

Per frame:
1. Find line segments (OpenCV LSD) at most `MAX_LINE_ANGLE` from the image
   horizontal and at least `MIN_LEN` of the frame width long, outside the
   swimmer's box.
2. RANSAC: try the intersection of random segment pairs as the vanishing point
   and keep the one most segments agree with (within `INLIER_DEG`). Segments
   are weighted by length and by closeness to the swimmer's height in the frame,
   so water-surface ripples (short) and lens-curved lines near the frame edge
   (far) count less. Refit on the agreeing segments.
3. Tilt = angle of the local horizontal at the body centre (degrees, image y
   points down, so positive = the horizontal runs down to the right).

Per video, frames with too little line support get no estimate, and the rest
are smoothed with a 1 s running median.

Limits: needs lane-direction lines in view (a pool, not open water), assumes
the camera's tilt is under about 20°, and ignores lens distortion (handled only
by down-weighting lines far from the swimmer). Validation: docs/m4_angles.md.
"""

import cv2
import numpy as np

MAX_LINE_ANGLE = 30.0   # degrees from image horizontal
MIN_LEN = 0.03          # fraction of frame width
INLIER_DEG = 1.0        # a segment agrees with a vanishing point within this angle
NEAR_SIGMA = 0.3        # weight falloff with distance from the swimmer, fraction of frame height
MIN_SUPPORT = 0.25      # share of segment weight that must agree with the vanishing point
MIN_INLIERS = 4
WORK_WIDTH = 960        # frames are downscaled to this width first (speed)
ITERS = 300

_LSD = None


def _lsd():
    global _LSD
    if _LSD is None:
        _LSD = cv2.createLineSegmentDetector()
    return _LSD


def segments(frame: np.ndarray, box: np.ndarray | None = None) -> np.ndarray:
    """(N, 4) segments x1, y1, x2, y2 in frame pixels: near-horizontal, long, outside `box`.

    box: x0, y0, x1, y1 of the swimmer (already padded), or None.
    """
    h, w = frame.shape[:2]
    scale = min(1.0, WORK_WIDTH / w)
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    if scale < 1:
        g = cv2.resize(g, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    found = _lsd().detect(g)[0]
    if found is None:
        return np.zeros((0, 4))
    s = found[:, 0].astype(float) / scale
    d = s[:, 2:] - s[:, :2]
    length = np.linalg.norm(d, axis=1)
    ang = np.degrees(np.arctan2(np.abs(d[:, 1]), np.abs(d[:, 0])))
    keep = (ang <= MAX_LINE_ANGLE) & (length >= MIN_LEN * w)
    if box is not None:
        mid = (s[:, :2] + s[:, 2:]) / 2
        inside = (mid[:, 0] > box[0]) & (mid[:, 0] < box[2]) & (mid[:, 1] > box[1]) & (mid[:, 1] < box[3])
        keep &= ~inside
    return s[keep]


def _lines(s: np.ndarray) -> np.ndarray:
    """Homogeneous lines through each segment, scaled so |l . (x, y, 1)| is pixel distance."""
    L = np.cross(np.c_[s[:, :2], np.ones(len(s))], np.c_[s[:, 2:], np.ones(len(s))])
    return L / np.linalg.norm(L[:, :2], axis=1, keepdims=True)


def _residual(s: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Angle (deg) between each segment and the direction from its midpoint to vanishing point p."""
    mid = (s[:, :2] + s[:, 2:]) / 2
    d = s[:, 2:] - s[:, :2]
    t = p[:2][None] - mid * p[2]
    cos = np.abs((d * t).sum(1)) / (np.linalg.norm(d, axis=1) * np.linalg.norm(t, axis=1) + 1e-12)
    return np.degrees(np.arccos(np.clip(cos, 0, 1)))


def tilt_at(p: np.ndarray, pt) -> float:
    """Angle (deg, in [-90, 90]) of the line from point pt toward vanishing point p (homogeneous)."""
    t = p[:2] - np.asarray(pt, float) * p[2]
    if t[0] < 0:
        t = -t
    return float(np.degrees(np.arctan2(t[1], t[0])))


def fit(s: np.ndarray, center, height: float, rng: np.random.Generator | None = None):
    """Vanishing point of the lane-direction lines. Returns (p, support, n_inliers) or None.

    s: segments from `segments`; center: body centre (x, y); height: frame height.
    """
    if len(s) < MIN_INLIERS:
        return None
    rng = rng or np.random.default_rng(0)
    L = _lines(s)
    length = np.linalg.norm(s[:, 2:] - s[:, :2], axis=1)
    off = np.abs(L @ np.array([center[0], center[1], 1.0]))   # distance of each line from the body centre
    w = length * np.exp(-0.5 * (off / (NEAR_SIGMA * height)) ** 2)
    total = w.sum()
    if total <= 0:
        return None
    prob = w / total
    best, best_score = None, -1.0
    pairs = rng.choice(len(s), size=(ITERS, 2), p=prob)
    for i, j in pairs:
        if i == j:
            continue
        p = np.cross(L[i], L[j])
        n = np.linalg.norm(p)
        if n < 1e-12:
            continue
        p = p / n
        if abs(tilt_at(p, center)) > MAX_LINE_ANGLE:
            continue
        score = w[_residual(s, p) < INLIER_DEG].sum()
        if score > best_score:
            best, best_score = p, score
    if best is None:
        return None
    p = best
    for _ in range(2):   # refit on the agreeing segments (weighted least squares)
        inl = _residual(s, p) < INLIER_DEG
        if inl.sum() < 2:
            break
        M = (L[inl] * w[inl, None]).T @ L[inl]
        q = np.linalg.eigh(M)[1][:, 0]
        if abs(tilt_at(q, center)) > MAX_LINE_ANGLE:
            break
        p = q
    inl = _residual(s, p) < INLIER_DEG
    return p, float(w[inl].sum() / total), int(inl.sum())


def frame_tilt(frame: np.ndarray, center, box=None, rng=None):
    """(tilt_deg, support, n_inliers) for one frame, or (nan, 0, 0) if no lines agree."""
    r = fit(segments(frame, box), center, frame.shape[0], rng)
    if r is None:
        return float("nan"), 0.0, 0
    p, support, n = r
    return tilt_at(p, center), support, n


def body_box(lm: np.ndarray, min_vis: float = 0.3, pad: float = 0.15):
    """Padded swimmer box (x0, y0, x1, y1) and body centre from one frame's (33, 4) landmarks."""
    ok = (lm[:, 3] >= min_vis) & np.isfinite(lm[:, 0])
    if ok.sum() < 4:
        return None, None
    pts = lm[ok, :2]
    (x0, y0), (x1, y1) = pts.min(0), pts.max(0)
    p = pad * max(x1 - x0, y1 - y0)
    torso = lm[[11, 12, 23, 24]]
    tok = (torso[:, 3] >= min_vis) & np.isfinite(torso[:, 0])
    center = torso[tok, :2].mean(0) if tok.any() else pts.mean(0)
    return np.array([x0 - p, y0 - p, x1 + p, y1 + p]), center


def smooth(tilt: np.ndarray, support: np.ndarray, n_inl: np.ndarray, fps: float) -> np.ndarray:
    """Drop weak frames, then 1 s running median; gaps filled from the nearest estimate. All-NaN if none."""
    t = np.where((support >= MIN_SUPPORT) & (n_inl >= MIN_INLIERS), tilt, np.nan)
    if not np.isfinite(t).any():
        return t
    h = max(1, int(round(fps / 2)))
    out = np.array([np.nanmedian(t[max(0, i - h): i + h + 1]) if np.isfinite(t[max(0, i - h): i + h + 1]).any()
                    else np.nan for i in range(len(t))])
    good = np.flatnonzero(np.isfinite(out))
    nearest = good[np.clip(np.searchsorted(good, np.arange(len(out))), 0, len(good) - 1)]
    prev = good[np.clip(np.searchsorted(good, np.arange(len(out))) - 1, 0, len(good) - 1)]
    pick = np.where(np.abs(prev - np.arange(len(out))) < np.abs(nearest - np.arange(len(out))), prev, nearest)
    return np.where(np.isfinite(out), out, out[pick])


def estimate_video(video_path: str, kp, every: int = 1) -> dict[str, np.ndarray]:
    """Per-frame local-horizontal tilt for a clip, using its keypoints to place the swimmer.

    Returns raw (per frame), support, inliers, and tilt (smoothed; all-NaN if the clip
    has no usable lines). Frames not analysed (every > 1) or without a swimmer are NaN in raw.
    """
    from .video import rotate
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(video_path)
    T = len(kp.detected)
    raw, sup, n = np.full(T, np.nan), np.zeros(T), np.zeros(T, int)
    rng = np.random.default_rng(0)
    last_center = None
    for i in range(T):
        ok, frame = cap.read()
        if not ok:
            break
        if i % every:
            continue
        frame = rotate(frame, kp.rotate)
        box, center = (body_box(kp.landmarks[i]) if kp.detected[i] else (None, None))
        center = center if center is not None else last_center
        if center is None:
            continue
        last_center = center
        raw[i], sup[i], n[i] = frame_tilt(frame, center, box, rng)
    cap.release()
    return {"raw": raw, "support": sup, "inliers": n, "tilt": smooth(raw, sup, n, kp.fps)}


def incline(sh: np.ndarray, hip: np.ndarray, tilt_deg) -> np.ndarray:
    """Signed trunk incline (deg): shoulder-hip line vs the local horizontal.

    Positive = hips lower than shoulders (the usual "hip sink" direction), 0 = level.
    sh, hip: (..., 2) image points; tilt_deg: local-horizontal tilt (0 = image horizontal).
    """
    d = np.asarray(sh, float) - np.asarray(hip, float)
    t = np.radians(np.asarray(tilt_deg, float))
    along = d[..., 0] * np.cos(t) + d[..., 1] * np.sin(t)
    up = d[..., 0] * np.sin(t) - d[..., 1] * np.cos(t)
    return np.degrees(np.arctan2(up, np.abs(along)))
