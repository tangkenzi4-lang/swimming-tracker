"""Stroke detection and stroke rate from side-on keypoints.

Signal: each wrist's *forwardness* — its distance ahead of the shoulders along
the swimming direction, in torso lengths. Arm extended in front ≈ +1, hand under
the shoulder ≈ 0, hand at the hip at the end of the push ≈ -1.

MediaPipe often swaps left/right in side views, so we never rely on labels. We
use min(forwardness of both wrists) — "the hand furthest back". Each time it
drops through the shoulder line (crosses `pull_threshold` downward) one arm is
mid-pull: that is one stroke. Strokes per minute = 60 / median interval.
Cycles (both arms) per minute = strokes / 2.

Glide (streamline after a push-off or turn, both arms forward and together) is
detected and excluded, because there is no stroking to measure there.

Caveat: if the far arm is hidden for a whole pass, only every other stroke is
seen and the rate comes out halved. Check by eye (see `swimtrack strokes --sheet`).
"""

from dataclasses import dataclass, field

import numpy as np

from .keypoints import Keypoints

L_SH, R_SH, L_WR, R_WR, L_HIP, R_HIP, NOSE = 11, 12, 15, 16, 23, 24, 0


@dataclass
class Segment:
    start: int                      # first frame (inclusive)
    end: int                        # last frame (inclusive)
    direction: int                  # +1 swimming toward +x, -1 toward -x
    glide: np.ndarray               # bool per frame in segment
    strokes: list[int] = field(default_factory=list)  # absolute frame indices

    @property
    def intervals(self) -> np.ndarray:
        return np.diff(self.strokes)


def tracked_segments(detected: np.ndarray, max_gap: int = 5, min_len: int = 30) -> list[tuple[int, int]]:
    """Runs of detection, bridging gaps of up to max_gap frames."""
    runs, start, last = [], None, None
    for i, d in enumerate(detected):
        if d:
            if start is None:
                start = i
            last = i
        elif start is not None and i - last > max_gap:
            runs.append((start, last))
            start = None
    if start is not None:
        runs.append((start, last))
    return [(s, e) for s, e in runs if e - s + 1 >= min_len]


def _fill_gaps(x: np.ndarray, max_gap: int) -> np.ndarray:
    """Linear interpolation across NaN runs no longer than max_gap."""
    x = x.copy()
    isnan = np.isnan(x)
    if isnan.all() or not isnan.any():
        return x
    idx = np.arange(len(x))
    filled = np.interp(idx, idx[~isnan], x[~isnan])
    # only keep fills inside short gaps
    run_start = None
    for i in range(len(x) + 1):
        if i < len(x) and isnan[i]:
            run_start = i if run_start is None else run_start
        elif run_start is not None:
            if i - run_start <= max_gap and run_start > 0 and i < len(x):
                x[run_start:i] = filled[run_start:i]
            run_start = None
    return x


def _median_smooth(x: np.ndarray, k: int = 5) -> np.ndarray:
    half = k // 2
    out = np.full_like(x, np.nan)
    for i in range(len(x)):
        w = x[max(0, i - half): i + half + 1]
        w = w[~np.isnan(w)]
        if len(w) and not np.isnan(x[i]):
            out[i] = np.median(w)
    return out


def forwardness(kp: Keypoints, s: int, e: int, min_vis: float, direction: int) -> np.ndarray:
    """(n, 2) forwardness of both wrists over frames s..e, NaN where not trusted."""
    lm = kp.landmarks[s:e + 1].astype(float)
    sh = lm[:, [L_SH, R_SH], :2].mean(axis=1)
    hip = lm[:, [L_HIP, R_HIP], :2].mean(axis=1)
    torso = np.linalg.norm(sh - hip, axis=1)
    out = np.empty((len(lm), 2))
    for j, w in enumerate((L_WR, R_WR)):
        f = (lm[:, w, 0] - sh[:, 0]) * direction / torso
        f[lm[:, w, 3] < min_vis] = np.nan
        out[:, j] = _median_smooth(_fill_gaps(f, 5))
    return out


def detect(kp: Keypoints, min_vis: float = 0.5, pull_threshold: float = 0.0,
           refractory_s: float = 0.5, glide_fwd: float = 0.6, glide_sep: float = 0.35,
           glide_min_s: float = 0.5, max_body_angle: float = 35.0) -> list[Segment]:
    """Find tracked segments, glides and stroke events.

    refractory_s: minimum time between strokes. 0.5 s allows up to 120 strokes/min
    (60 cycles/min, faster than elite sprint freestyle) while suppressing double hits.
    max_body_angle: shoulder-hip line must be within this many degrees of horizontal;
    excludes standing at the wall and turns, where forwardness means nothing.
    """
    segments = []
    for s, e in tracked_segments(kp.detected):
        lm = kp.landmarks[s:e + 1].astype(float)
        hip = lm[:, [L_HIP, R_HIP], :2].mean(axis=1)
        sh = lm[:, [L_SH, R_SH], :2].mean(axis=1)
        dx, dy = (sh - hip).T
        horizontal = np.degrees(np.arctan2(np.abs(dy), np.abs(dx))) <= max_body_angle
        hip_x = hip[:, 0]
        direction = 1 if np.nanmedian(lm[:, NOSE, 0] - hip_x) >= 0 else -1
        f = forwardness(kp, s, e, min_vis, direction)
        f[~horizontal] = np.nan

        # glide: every visible hand forward (and close together if both seen), sustained.
        # In streamline the hands overlap, so often only one wrist is trusted.
        seen = ~np.isnan(f)
        with np.errstate(invalid="ignore"):
            fwd = np.where(seen, f > glide_fwd, True).all(axis=1) & seen.any(axis=1)
            together = np.where(seen.all(axis=1), np.abs(f[:, 0] - f[:, 1]) < glide_sep, True)
        raw_glide = fwd & together
        glide = np.zeros_like(raw_glide)
        min_len = int(glide_min_s * kp.fps)
        i = 0
        while i < len(raw_glide):
            if raw_glide[i]:
                j = i
                while j < len(raw_glide) and raw_glide[j]:
                    j += 1
                if j - i >= min_len:
                    glide[i:j] = True
                i = j
            else:
                i += 1

        back = np.nanmin(np.where(np.isnan(f), np.inf, f), axis=1)
        back[np.isinf(back)] = np.nan
        seg = Segment(s, e, direction, glide)
        refractory = int(refractory_s * kp.fps)
        last = -10 ** 9
        for k in range(1, len(back)):
            a, b = back[k - 1], back[k]
            if np.isnan(a) or np.isnan(b) or glide[k]:
                continue
            if a >= pull_threshold > b and k - last >= refractory:
                seg.strokes.append(s + k)
                last = k
        segments.append(seg)
    return segments


def clip_stroke_rate(segments: list[Segment], fps: float, max_interval_s: float = 2.5):
    """Pool stroke intervals across all segments (passes are often too short alone).

    Intervals longer than max_interval_s are gaps (glide, lost tracking), not strokes.
    Returns (strokes/min or None, number of intervals used).
    """
    iv = np.concatenate([s.intervals for s in segments]) if segments else np.array([])
    iv = iv[iv <= max_interval_s * fps]
    if len(iv) < 3:
        return None, len(iv)
    return 60.0 * fps / float(np.median(iv)), len(iv)


def stroke_rate(seg: Segment, fps: float) -> float | None:
    """Strokes (single-arm) per minute from the median stroke interval; needs ≥2 intervals."""
    iv = seg.intervals
    if len(iv) < 2:
        return None
    return 60.0 * fps / float(np.median(iv))


def summary(kp: Keypoints, segments: list[Segment]) -> str:
    lines = ["| frames | time (s) | dir | glide (s) | strokes | median interval (s) | strokes/min | cycles/min |",
             "|---|---|---|---|---|---|---|---|"]
    for seg in segments:
        rate = stroke_rate(seg, kp.fps)
        iv = seg.intervals
        lines.append(
            f"| {seg.start}-{seg.end} | {seg.start / kp.fps:.1f}-{seg.end / kp.fps:.1f} | {seg.direction:+d} | "
            f"{seg.glide.sum() / kp.fps:.1f} | {len(seg.strokes)} | "
            f"{np.median(iv) / kp.fps:.2f} | " if len(iv) else
            f"| {seg.start}-{seg.end} | {seg.start / kp.fps:.1f}-{seg.end / kp.fps:.1f} | {seg.direction:+d} | "
            f"{seg.glide.sum() / kp.fps:.1f} | {len(seg.strokes)} | – | "
        )
        lines[-1] += "– | – |" if rate is None else f"{rate:.0f} | {rate / 2:.0f} |"
    return "\n".join(lines)
