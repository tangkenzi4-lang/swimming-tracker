"""M5: turn a clip's keypoints into a summary a swimmer can read, plus an annotated video.

    python -m swimtrack report v1.mp4
    -> outputs/v1.report.md and outputs/v1.report.mp4

Pipeline: keypoints -> `clean` -> stroke rate (`stroke.cycle_rate`), breathing
(`breath`), and body-position angles per swimming stretch. Only what passed a
check on labeled footage is stated as a number; the rest is marked as
approximate. No good/bad judgements: those need reference ranges from a cited
source or a coach (CLAUDE.md), which we don't have yet.
"""

from dataclasses import dataclass, field

import cv2
import numpy as np

from . import breath, horizon, stroke
from .clean import clean
from .keypoints import Keypoints
from .video import open_writer, rotate

SH, EL, WR, HIP, KN, AN = 11, 13, 15, 23, 25, 27   # MediaPipe left side; +1 = right
MAX_BODY_ANGLE = 35.0   # same as stroke.detect: steeper means not swimming (wall, turn)
MIN_PASS_S = 1.0


def fmt_t(frame: float, fps: float) -> str:
    s = frame / fps
    return f"{int(s // 60)}:{s % 60:04.1f}"


def _ang(a, b, c):
    ba, bc = a - b, c - b
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = (ba * bc).sum(-1) / (np.linalg.norm(ba, axis=-1) * np.linalg.norm(bc, axis=-1))
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def angles(kp: Keypoints, min_vis: float = 0.5, tilt: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Per-frame angles (NaN where a joint isn't trusted).

    body:  signed trunk incline, shoulder-hip line vs the local horizontal from
           `horizon` (`tilt`, degrees per frame), or vs the image horizontal if
           tilt is None. Positive = hips lower than shoulders, 0 = level.
    hip:   hip bend = 180 - shoulder-hip-ankle on the near side (0 = straight line)
    elbow: shoulder-elbow-wrist on the near arm (180 = straight)
    fwd:   near wrist ahead of the shoulders, torso lengths (catch ~ 0.1-0.9)
    Near side = the side with higher visibility (label-free).
    """
    lm = kp.landmarks.astype(float)
    T = len(lm)
    v = lm[..., 3]
    ok = lambda idx: v[np.arange(T)[:, None], idx] >= min_vis   # noqa: E731
    pick = lambda j, s: lm[np.arange(T), j + s, :2]             # noqa: E731

    sh, hip = lm[:, [SH, SH + 1], :2].mean(1), lm[:, [HIP, HIP + 1], :2].mean(1)
    d = sh - hip
    body = horizon.incline(sh, hip, 0.0 if tilt is None else tilt)
    body[~(ok(np.array([[SH, SH + 1, HIP, HIP + 1]])).all(1) & kp.detected)] = np.nan

    leg = (v[:, [HIP + 1, KN + 1, AN + 1]].sum(1) > v[:, [HIP, KN, AN]].sum(1)).astype(int)
    hb = 180 - _ang(pick(SH, leg), pick(HIP, leg), pick(AN, leg))
    leg_ok = np.array([v[i, [SH + s, HIP + s, AN + s]].min() >= min_vis for i, s in enumerate(leg)])
    hb[~(leg_ok & kp.detected)] = np.nan

    arm = (v[:, [EL + 1, WR + 1]].sum(1) > v[:, [EL, WR]].sum(1)).astype(int)
    el = _ang(pick(SH, arm), pick(EL, arm), pick(WR, arm))
    arm_ok = np.array([v[i, [SH + s, EL + s, WR + s]].min() >= min_vis for i, s in enumerate(arm)])
    el[~(arm_ok & kp.detected)] = np.nan
    nose_x = lm[:, 0, 0]
    direction = np.sign(np.nanmedian(nose_x - hip[:, 0])) or 1.0
    torso = np.linalg.norm(d, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        fwd = (pick(WR, arm)[:, 0] - sh[:, 0]) * direction / torso
    fwd[~(arm_ok & kp.detected)] = np.nan
    return {"body": body, "hip": hb, "elbow": el, "fwd": fwd}


@dataclass
class Pass:
    start: int
    end: int
    direction: int
    strokes: list[int]
    body: float | None
    hip: float | None
    catch_elbow: float | None
    catch_frames: int


@dataclass
class Analysis:
    kp: Keypoints
    passes: list[Pass]
    rate: float | None
    rate_conf: float
    breath_every: int | None
    breaths: list[int]
    clean_stats: dict
    frame_angles: dict = field(default_factory=dict)
    tilt: np.ndarray | None = None   # local horizontal per frame (deg), None = image horizontal used


def _med(x):
    x = x[np.isfinite(x)]
    return float(np.median(x)) if len(x) >= 5 else None


def analyze(raw: Keypoints, tilt: np.ndarray | None = None) -> Analysis:
    """tilt: per-frame local horizontal from `horizon.estimate_video` (all-NaN or None = not available)."""
    kp, stats = clean(raw)
    fps = kp.fps
    segs = stroke.detect(kp)
    rate, conf = stroke.cycle_rate(segs, fps)
    if tilt is not None and not np.isfinite(tilt).any():
        tilt = None
    A = angles(kp, tilt=tilt)
    swimming = np.zeros(len(kp.detected), bool)
    passes = []
    for s in segs:
        idx = np.arange(s.start, s.end + 1)
        horiz = idx[np.abs(np.nan_to_num(A["body"][idx], nan=90)) <= MAX_BODY_ANGLE]
        if len(horiz) < MIN_PASS_S * fps:
            continue
        swimming[horiz] = True
        catch = horiz[(A["fwd"][horiz] > 0.1) & (A["fwd"][horiz] < 0.9)]
        passes.append(Pass(s.start, s.end, s.direction, s.strokes, _med(A["body"][horiz]),
                           _med(A["hip"][horiz]), _med(A["elbow"][catch]), int(np.isfinite(A["elbow"][catch]).sum())))

    every, breaths = None, []
    if rate:
        iv = 60 * fps / rate
        sig = breath.nose_up(kp)
        sig[~swimming] = np.nan
        every, _ = breath.pattern(kp, iv, signal=sig)
        breaths = breath.events(kp, iv, signal=sig)
    return Analysis(kp, passes, rate, conf, every, breaths, stats, A, tilt)


def summary(a: Analysis, name: str) -> str:
    kp, fps = a.kp, a.kp.fps
    T = len(kp.detected)
    swim_s = sum(p.end - p.start + 1 for p in a.passes) / fps
    L = [f"# Swim report: {name}", "",
         f"Clip length {T / fps:.1f} s. The swimmer was tracked in {100 * kp.detected.mean():.0f}% of frames, "
         f"with {len(a.passes)} stretch(es) of swimming ({swim_s:.1f} s in total).", ""]

    L += ["## Stroke rate", ""]
    if a.rate:
        L.append(f"**{a.rate:.0f} strokes per minute** ({a.rate / 2:.0f} arm cycles per minute; a stroke is one arm pull). "
                 f"Confidence {a.rate_conf:.2f}. On labeled test footage (9 swims) this method was within 4% of the true rate "
                 "whenever its confidence was at least 0.25.")
    else:
        L.append("**Not reported.** There isn't enough continuous swimming for a reliable stroke rate "
                 f"(confidence {a.rate_conf:.2f}, needs at least 0.25). Film passes of 10 s or more without stopping.")
    L.append("")

    L += ["## Breathing", ""]
    if a.breath_every:
        L.append(f"The head comes up about **every {a.breath_every} strokes**"
                 + (" (this can also be plain body roll, so treat it as unconfirmed)." if a.breath_every == 2 else "."))
        if a.breaths:
            L.append("Likely breaths at: " + ", ".join(fmt_t(b, fps) for b in a.breaths) + ".")
        L.append("The breathing side isn't detected yet. On test footage about 3 in 4 breaths were found, "
                 "and some marks may be extra.")
    else:
        L.append("**Not reported**: it needs a stroke rate first.")
    L.append("")

    L += ["## Body position, per stretch of swimming", "",
          "| time | direction | strokes seen | body angle | hip bend | elbow at catch |",
          "|---|---|---|---|---|---|"]
    f = lambda x: "–" if x is None else f"{x:.0f}°"   # noqa: E731
    for p in a.passes:
        L.append(f"| {fmt_t(p.start, fps)}–{fmt_t(p.end, fps)} | {'→' if p.direction > 0 else '←'} | {len(p.strokes)} | "
                 f"{f(p.body)} | {f(p.hip)} | {f(p.catch_elbow)} |")
    L += ["",
          "How to read these (medians over each stretch):",
          "- **Body angle:** tilt of the shoulder-to-hip line. 0° is level; positive means the hips are lower than "
          "the shoulders. " + (
              "It's measured against the pool's own lines (lane ropes, floor lines), so a tilted camera doesn't shift it "
              f"(camera tilt found: median {np.median(a.tilt):+.1f}°). " if a.tilt is not None else
              "**No pool lines were found, so it's measured against the video frame**: a tilted camera shifts it. ")
          + "Test accuracy: about 3°.",
          "- **Hip bend:** how far the legs drop below the line of the upper body. 0° is a straight line from "
          "shoulders to ankles. Test accuracy: about 5°.",
          "- **Elbow at catch:** elbow angle on the camera-side arm while the hand is in front of the shoulder. "
          "180° is a straight arm. Test accuracy: about 8°, but sometimes it reads the wrong arm.",
          "- **Strokes seen:** single pulls the detector picked out. It misses about 1 in 3, so use the stroke rate "
          "above, not these counts.", "",
          "No good/bad verdicts yet: these need reference ranges from a coach or a published source.", "",
          "## Data quality", "",
          f"The cleaning step dropped {a.clean_stats['frames_before'] - a.clean_stats['frames_after']} frame(s) "
          f"with impossible poses and hid {a.clean_stats['limb_joints'] + a.clean_stats['jump_joints']} "
          "joint position(s) that jumped or had impossible limb lengths."]
    return "\n".join(L) + "\n"


def _flash(events: list[int], i: int, n: int) -> bool:
    return any(0 <= i - e < n for e in events)


def render_report(a: Analysis, video_path: str, out_path: str, min_vis: float = 0.5) -> None:
    from .render import draw
    kp, fps = a.kp, a.kp.fps
    T = len(kp.detected)
    strokes = sorted(e for p in a.passes for e in p.strokes)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(video_path)
    out = open_writer(out_path, fps, (kp.width, kp.height))
    flash = max(1, int(0.3 * fps))
    in_pass = np.zeros(T, bool)
    for p in a.passes:
        in_pass[p.start:p.end + 1] = True
    font = cv2.FONT_HERSHEY_SIMPLEX
    for i in range(T):
        ok, frame = cap.read()
        if not ok:
            break
        frame = rotate(frame, kp.rotate)
        h, w = frame.shape[:2]
        if a.tilt is not None and in_pass[i] and np.isfinite(a.tilt[i]) and kp.detected[i]:
            # the horizontal the body angle is measured against, through the body centre
            c = kp.landmarks[i, [SH, SH + 1, HIP, HIP + 1], :2].mean(0)
            if np.isfinite(c).all():
                u = np.array([np.cos(np.radians(a.tilt[i])), np.sin(np.radians(a.tilt[i]))]) * 0.3 * w
                cv2.line(frame, tuple((c - u).astype(int)), tuple((c + u).astype(int)), (200, 200, 255), 1, cv2.LINE_AA)
        draw(frame, kp, i, min_vis, panel=False)
        s = max(1.0, w / 1280)   # text scale: normal size at <=1280 px wide, larger above
        lines = [f"{fmt_t(i, fps)}",
                 f"Stroke rate: {a.rate:.0f}/min" if a.rate else "Stroke rate: not enough data"]
        A = a.frame_angles
        for key, label in (("body", "Body angle"), ("hip", "Hip bend"), ("elbow", "Elbow")):
            val = A[key][i]
            lines.append(f"{label}: {val:.0f} deg" if np.isfinite(val) and in_pass[i] else f"{label}: --")
        box_h = int((len(lines) + 1) * 22 * s)
        ov = frame.copy()
        cv2.rectangle(ov, (8, 8), (int(250 * s), 8 + box_h), (15, 15, 15), -1)
        cv2.addWeighted(ov, 0.55, frame, 0.45, 0, frame)
        for r, t in enumerate(lines):
            cv2.putText(frame, t, (16, int((28 + r * 22) * s)), font, 0.45 * s, (230, 230, 230), 1, cv2.LINE_AA)
        if _flash(strokes, i, flash):
            cv2.putText(frame, "STROKE", (int(w * 0.42), int(40 * s)), font, 0.8 * s, (80, 200, 255), 2, cv2.LINE_AA)
        if _flash(a.breaths, i, flash):
            cv2.putText(frame, "BREATH?", (int(w * 0.62), int(40 * s)), font, 0.8 * s, (255, 200, 80), 2, cv2.LINE_AA)
        # timeline: grey = tracked, green = swimming stretch, ticks = strokes / breaths
        y0 = h - int(14 * s)
        for x in range(w):
            j = int(x / w * T)
            col = (60, 160, 90) if in_pass[j] else ((110, 110, 110) if kp.detected[j] else (40, 40, 40))
            cv2.line(frame, (x, y0), (x, h - 2), col, 1)
        for e in strokes:
            x = int(e / T * w)
            cv2.line(frame, (x, y0 - int(6 * s)), (x, y0), (80, 200, 255), 1)
        for e in a.breaths:
            x = int(e / T * w)
            cv2.line(frame, (x, y0 - int(10 * s)), (x, y0), (255, 200, 80), 2)
        x = int(i / T * w)
        cv2.line(frame, (x, y0 - int(12 * s)), (x, h - 2), (255, 255, 255), 2)
        out.write(frame)
    cap.release()
    out.release()
