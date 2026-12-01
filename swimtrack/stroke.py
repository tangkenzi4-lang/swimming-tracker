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

For the stroke *rate*, use `cycle_rate`, not the event count: on SWIM-360 the
events give the rate within 6% on 1 of 9 swims, cycle_rate on all 7 it reports
(docs/m2_stroke_rate.md). Events are kept for timing cues (M3/M4).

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
    signal: np.ndarray | None = None  # (n, 2) wrist forwardness, NaN where untrusted/non-horizontal
    vis: np.ndarray | None = None     # (n, 2) wrist visibility
    near: np.ndarray | None = None    # (n,) index 0/1 of the camera-side arm per frame
    near_from: str = ""               # "depth" or "visibility"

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


def forwardness(kp: Keypoints, s: int, e: int, min_vis: float, direction: int,
                smooth_k: int = 5, max_gap: int = 5) -> np.ndarray:
    """(n, 2) forwardness of both wrists over frames s..e, NaN where not trusted.

    smooth_k / max_gap are in frames (median window, longest gap interpolated);
    the defaults suit continuous video. Use smaller values for sparsely sampled frames.
    """
    lm = kp.landmarks[s:e + 1].astype(float)
    sh = lm[:, [L_SH, R_SH], :2].mean(axis=1)
    hip = lm[:, [L_HIP, R_HIP], :2].mean(axis=1)
    torso = np.linalg.norm(sh - hip, axis=1)
    out = np.empty((len(lm), 2))
    for j, w in enumerate((L_WR, R_WR)):
        f = (lm[:, w, 0] - sh[:, 0]) * direction / torso
        f[lm[:, w, 3] < min_vis] = np.nan
        out[:, j] = _median_smooth(_fill_gaps(f, max_gap), smooth_k)
    return out


def detect(kp: Keypoints, min_vis: float = 0.5, pull_threshold: float = 0.0,
           refractory_s: float = 0.5, glide_fwd: float = 0.6, glide_sep: float = 0.35,
           glide_min_s: float = 0.5, max_body_angle: float = 35.0,
           smooth_k: int = 5, max_gap: int = 5) -> list[Segment]:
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
        f = forwardness(kp, s, e, min_vis, direction, smooth_k, max_gap)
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
        near, near_from = near_side(lm)
        seg = Segment(s, e, direction, glide, signal=f, vis=lm[:, [L_WR, R_WR], 3], near=near, near_from=near_from)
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


def near_side(lm: np.ndarray, k: int = 5) -> tuple[np.ndarray, str]:
    """Per-frame index (0 = left, 1 = right label) of the arm nearer the camera.

    Preferred: MediaPipe's relative depth z of the two shoulders (smaller = nearer),
    median-filtered over k frames. The shoulders stay on their side of the body
    through the stroke, so this doesn't flip arm-to-arm the way wrist visibility
    can. On the SWIM-360 P013 swim, wrist visibility switched arms 58 times in one
    pass and doubled the stroke rate; shoulder depth never switched.
    Fallback, when there's no depth (e.g. older SWIM-360 prediction files): the
    wrist with the higher visibility.
    """
    z = lm[:, [L_SH, R_SH], 2].astype(float)
    has_z = np.isfinite(z).all(axis=1) & (np.abs(z).sum(axis=1) > 0)
    if has_z.mean() >= 0.5:
        raw = np.where(has_z, (z[:, 1] < z[:, 0]).astype(float), np.nan)
        half = k // 2
        out = np.empty(len(raw), dtype=int)
        for i in range(len(raw)):
            w = raw[max(0, i - half): i + half + 1]
            w = w[np.isfinite(w)]
            out[i] = int(np.median(w) > 0.5) if len(w) else (out[i - 1] if i else 0)
        return out, "depth"
    return np.argmax(np.nan_to_num(lm[:, [L_WR, R_WR], 3]), axis=1), "visibility"


def cycle_rate(segments: list[Segment], fps: float, min_cycle_s: float = 0.8,
               max_cycle_s: float = 4.0, peak_ratio: float = 0.6, min_overlap: int = 20,
               skip_glide: bool = False, min_conf: float = 0.25):
    """Stroke rate from the rhythm of the near-side arm, not from individual events.

    Per frame we follow the camera-side arm (`near_side`: shoulder depth, else
    wrist visibility), which is one physical arm for the whole pass even when
    MediaPipe's left/right labels flip. Its forwardness repeats once per arm
    cycle. The autocorrelation, pooled over all segments (glides and gaps
    excluded), peaks at that cycle; strokes/min = 2 arms x 60 / cycle.

    Why not the left/right wrists as labeled: when the labels follow the near
    arm instead of a fixed arm, a "wrist" repeats twice per cycle, and the rate
    can come out doubled. Why not count events: on MediaPipe keypoints pulls get
    missed and doubled (SWIM-360: see docs/m2_stroke_rate.md).

    Peaks at 2x the cycle can be about as strong as the cycle itself, so we take
    the shortest-lag peak reaching `peak_ratio` of the strongest. Cycle limits
    0.8-4 s cover 30-150 strokes/min.

    skip_glide is off: on MediaPipe keypoints a missed pull (both hands appear
    forward) looks like a glide, and masking those frames cut up the rhythm
    (SWIM-360: 5/9 swims within 6% with masking, 8/9 without). A real glide is
    a flat stretch, which weakens the peak but doesn't move it.

    Returns (strokes/min, confidence = autocorrelation at the chosen peak). The
    rate is None when confidence < min_conf. 0.25 is provisional: it was set on
    the same data it's judged on (SWIM-360 swims 0.19-0.61, v1 0.14-0.16, where
    there isn't enough continuous swimming and the estimate was 2x off).
    """
    lo, hi = max(2, int(min_cycle_s * fps)), int(np.ceil(max_cycle_s * fps))
    num, cnt, var_n, var = np.zeros(hi + 2), np.zeros(hi + 2), 0, 0.0
    for seg in segments:
        if seg.signal is None or seg.near is None:
            continue
        near = seg.near
        x = seg.signal[np.arange(len(near)), near].copy()
        if skip_glide:
            x[seg.glide] = np.nan
        ok = ~np.isnan(x)
        if ok.sum() < min_overlap:
            continue
        x = np.where(ok, x - np.nanmean(x), 0.0)
        var += float((x * x).sum())
        var_n += int(ok.sum())
        for k in range(1, min(hi + 2, len(x))):
            num[k] += float((x[:-k] * x[k:]).sum())
            cnt[k] += int((ok[:-k] & ok[k:]).sum())
    if var_n == 0 or var == 0:
        return None, 0.0
    with np.errstate(invalid="ignore", divide="ignore"):
        ac = np.where(cnt >= min_overlap, num / cnt, np.nan) / (var / var_n)
    peaks = [k for k in range(lo, min(hi, len(ac) - 2) + 1)
             if np.isfinite(ac[k]) and ac[k] > 0
             and ac[k] >= np.nan_to_num(ac[k - 1], nan=-9) and ac[k] >= np.nan_to_num(ac[k + 1], nan=-9)]
    if not peaks:
        return None, 0.0
    best = max(ac[k] for k in peaks)
    k = min(p for p in peaks if ac[p] >= peak_ratio * best)
    # parabolic interpolation: sparse sampling quantizes the lag (e.g. 1 in 25 = 4%)
    lag = float(k)
    a, b, c = ac[k - 1], ac[k], ac[k + 1]
    if np.isfinite(a) and np.isfinite(c) and (a - 2 * b + c) < 0:
        lag += 0.5 * (a - c) / (a - 2 * b + c)
    if ac[k] < min_conf:
        return None, float(ac[k])
    return 2 * 60.0 * fps / lag, float(ac[k])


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
