"""M3 breathing from side-on keypoints (experimental, partly validated).

Signal: how far the nose sits above the body line (shoulder-hip axis), in
torso lengths. When the swimmer turns the head to breathe, the nose comes up.
On SWIM-360 this separates breath frames from the rest with AUC 0.71-0.87 on
hand labels and 0.64-0.74 on MediaPipe keypoints: weak per frame, so we lean
on the rhythm, as for stroke rate.

- `pattern`: breathing every N strokes, from the autocorrelation of the signal
  at whole multiples of the stroke interval.
- `events`: individual breaths, peaks of the signal at least 1.5 strokes apart.

What this can't do yet: say which *side* the breath is on. On SWIM-360 the
faces are blurred, and MediaPipe's eye/ear visibility doesn't follow the head
turn. See docs/m3_breathing.md.
"""

import numpy as np

from .keypoints import Keypoints

NOSE, L_SH, R_SH, L_HIP, R_HIP = 0, 11, 12, 23, 24


def nose_up(kp: Keypoints, smooth_s: float = 0.25, min_vis: float = 0.0) -> np.ndarray:
    """(T,) nose height above the shoulder-hip line in torso lengths, NaN where unknown.

    Positive is toward the top of the image (the water surface in a side view).
    """
    lm = kp.landmarks.astype(float)
    sh = lm[:, [L_SH, R_SH], :2].mean(axis=1)
    hip = lm[:, [L_HIP, R_HIP], :2].mean(axis=1)
    axis = sh - hip
    torso = np.linalg.norm(axis, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        u = axis / torso[:, None]
    normal = np.stack([-u[:, 1], u[:, 0]], axis=1)
    up = -np.sign(np.nanmedian(normal[:, 1])) or 1.0   # image y grows downward
    with np.errstate(invalid="ignore", divide="ignore"):
        x = up * ((lm[:, NOSE, :2] - sh) * normal).sum(axis=1) / torso
    x[~kp.detected | (lm[:, NOSE, 3] < min_vis)] = np.nan
    k = max(1, int(round(smooth_s * kp.fps)))
    half = k // 2
    out = np.full(len(x), np.nan)
    for i in range(len(x)):
        w = x[max(0, i - half): i + half + 1]
        w = w[np.isfinite(w)]
        if len(w) and np.isfinite(x[i]):
            out[i] = w.mean()
    return out


def _acf(x: np.ndarray, max_lag: int) -> np.ndarray:
    ok = np.isfinite(x)
    if ok.sum() < 3:
        return np.full(max_lag + 1, np.nan)
    x = np.where(ok, x - np.nanmean(x), 0.0)
    var = (x * x).sum() / ok.sum()
    ac = [1.0]
    for k in range(1, max_lag + 1):
        n = (ok[:-k] & ok[k:]).sum()
        ac.append((x[:-k] * x[k:]).sum() / n / var if n >= 10 else np.nan)
    return np.array(ac)


def pattern(kp: Keypoints, stroke_interval: float, max_n: int = 8, signal: np.ndarray | None = None):
    """Breathing every N strokes (N = 2..max_n).

    stroke_interval: frames between strokes (e.g. from `stroke.cycle_rate`).
    Scores each N by the autocorrelation around lag N x stroke_interval and
    takes the best. Caveat: the nose also bobs with body roll once per arm
    cycle, so N = 2 always scores fairly high; an answer of 2 can't be told
    apart from plain body roll.
    Returns (N or None, {N: score}).
    """
    x = nose_up(kp) if signal is None else signal
    ac = _acf(x, int(np.ceil((max_n + 0.5) * stroke_interval)) + 1)
    scores = {}
    for n in range(2, max_n + 1):
        c = int(round(n * stroke_interval))
        w = ac[max(1, c - 1): c + 2]
        scores[n] = float(np.nanmean(w)) if np.isfinite(w).any() else np.nan
    valid = {n: s for n, s in scores.items() if np.isfinite(s)}
    if not valid or max(valid.values()) <= 0.1:
        return None, scores
    return max(valid, key=valid.get), scores


def events(kp: Keypoints, stroke_interval: float, z: float = 1.0, signal: np.ndarray | None = None) -> list[int]:
    """Frames where the nose peaks well above its usual height, >= 1.5 strokes apart."""
    x = nose_up(kp) if signal is None else signal
    zs = (x - np.nanmedian(x)) / np.nanstd(x)
    out, last = [], -10 ** 9
    for k in range(1, len(zs) - 1):
        if (np.isfinite(zs[k]) and zs[k] > z and zs[k] >= np.nan_to_num(zs[k - 1], nan=-9)
                and zs[k] >= np.nan_to_num(zs[k + 1], nan=-9) and k - last >= 1.5 * stroke_interval):
            out.append(k)
            last = k
    return out
