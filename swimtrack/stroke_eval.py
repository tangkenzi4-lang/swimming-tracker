"""Validate stroke detection on SWIM-360, where hand labels give the true timing.

Ground truth comes from each labeled wrist on its own, using only labels marked
*visible*: a pull is that wrist crossing behind the shoulder line. Labels marked
occluded (mostly the far arm) are the annotator's guesses and jump around, so
they're not used. Both wrists give the same arm-cycle length in every sequence,
and the true stroke interval is half of it (two arms per cycle).

The detector under test (`stroke.detect`) runs on MediaPipe's predictions saved
by `swimtrack.evaluate predict` (default pipeline: VIDEO mode + auto-rotate).
Then we compare:

- event recall / precision: a predicted stroke within `tol` labeled frames of a
  true one counts as a hit;
- stroke rate: median interval between strokes, per sequence.

Labels exist for every 10th source frame and the source frame rate isn't
published, so intervals are reported in source frames and rate errors as a
percentage, which don't depend on the frame rate. `src_fps` only sets the
detector's time-based limits (refractory period, glide length). 120 is inferred:
true strokes are 120-155 source frames apart, which is 46-60 strokes/min at 120
fps (an easy pace) but an implausible 23-30 at 60 fps.

    python -m swimtrack.stroke_eval outputs/swim360_videomode_rot_pre.npz
"""

import argparse
from collections import OrderedDict

import numpy as np

from . import stroke
from .clean import flags
from .keypoints import Keypoints
from .swim360 import COCO_TO_MP

STEP = 10  # source frames between labeled frames
MIN_CONF = 0.25  # stroke.cycle_rate default


def to_keypoints(arr: np.ndarray, fps: float, labels: bool, z: np.ndarray | None = None) -> Keypoints:
    """(T, 17, 3) COCO array -> Keypoints with MediaPipe indices.

    labels: third column is the COCO flag (0 missing, 1 occluded, 2 visible);
    occluded labels are still human estimates of position, so they count.
    Otherwise it is MediaPipe visibility, NaN rows = no detection.
    z: optional (T, 17) MediaPipe depth (files from `evaluate predict --video`);
    without it, stroke.near_side falls back to wrist visibility.
    """
    T = len(arr)
    lm = np.full((T, 33, 4), np.nan)
    lm[..., 3] = 0.0
    for c, m in enumerate(COCO_TO_MP):
        lm[:, m, :2] = arr[:, c, :2]
        lm[:, m, 3] = (arr[:, c, 2] > 0).astype(float) if labels else np.nan_to_num(arr[:, c, 2])
        if labels:
            lm[arr[:, c, 2] == 0, m, :2] = np.nan
        if z is not None:
            lm[:, m, 2] = z[:, c]
    detected = ~np.isnan(arr[:, :, 0]).all(axis=1)
    lm[~detected, :, 3] = 0.0
    return Keypoints(landmarks=lm.astype(np.float32), detected=detected, fps=fps,
                     width=1920, height=1080, rotate=0, preprocess=True, source="swim360", model="labels" if labels else "mediapipe")


def events(kp: Keypoints, **kw) -> list[int]:
    return sorted(e for seg in stroke.detect(kp, **kw) for e in seg.strokes)


def match(true: list[int], pred: list[int], tol: int) -> int:
    """Greedy one-to-one matching within tol frames; returns number of hits."""
    used, hits = set(), 0
    for t in true:
        best = None
        for j, p in enumerate(pred):
            if j not in used and abs(p - t) <= tol and (best is None or abs(p - t) < abs(pred[best] - t)):
                best = j
        if best is not None:
            used.add(best)
            hits += 1
    return hits


def true_strokes(gt: np.ndarray, refractory: int):
    """Pull events per labeled wrist from visible labels -> (all events, stroke interval in src frames)."""
    sh = gt[:, 5:7, :2].mean(axis=1)
    hip = gt[:, 11:13, :2].mean(axis=1)
    torso = np.linalg.norm(sh - hip, axis=1)
    direction = np.sign(np.nanmedian(gt[:, 0, 0] - hip[:, 0]))
    events, cycles = [], []
    for c in (9, 10):  # COCO wrists
        f = np.where(gt[:, c, 2] == 2, (gt[:, c, 0] - sh[:, 0]) * direction / torso, np.nan)
        f = stroke._fill_gaps(f, 1)
        ev, last = [], -10 ** 9
        for k in range(1, len(f)):
            if f[k - 1] >= 0 > f[k] and k - last >= refractory:
                ev.append(k)
                last = k
        events += ev
        cycles += list(np.diff(ev))
    cycles = np.array(cycles)
    cycles = cycles[cycles <= 2 * np.median(cycles)] if len(cycles) else cycles
    interval = float(np.median(cycles)) * STEP / 2 if len(cycles) >= 3 else None
    return sorted(events), interval


def median_interval(ev: list[int], max_iv: int) -> float | None:
    iv = np.diff(ev)
    iv = iv[iv <= max_iv]
    return float(np.median(iv)) * STEP if len(iv) >= 3 else None


def sequences(path: str, with_z: bool = False):
    """Yield ((swimmer, video, phase), gt, pred[, z]) per labeled sequence; z is None if not saved."""
    d = np.load(path, allow_pickle=False)
    groups = OrderedDict()
    for i, (swimmer, video, phase, _) in enumerate(d["meta"]):
        groups.setdefault((str(swimmer), str(video), str(phase)), []).append(i)
    for key, idx in groups.items():
        if with_z:
            yield key, d["gt"][idx], d["pred"][idx], (d["z"][idx] if "z" in d.files else None)
        else:
            yield key, d["gt"][idx], d["pred"][idx]


def evaluate(path: str, src_fps: float = 120.0, tol: int = 2, use_clean: bool = False):
    fps = src_fps / STEP
    # Sparse frames: no median smoothing, only bridge 1-frame gaps.
    kw = dict(smooth_k=1, max_gap=1)
    max_iv = int(2.5 * fps)
    rows = []
    for (swimmer, video, phase), gt, pred, z in sequences(path, with_z=True):
        kp = to_keypoints(pred, fps, labels=False, z=z)
        if use_clean:
            bad_frame, bad_joint, _ = flags(kp.landmarks, kp.detected, continuous=False)
            kp.landmarks[..., 3] = np.where(bad_joint, 0.0, kp.landmarks[..., 3])
            kp.detected = kp.detected & ~bad_frame
        eg, iv_true = true_strokes(gt, int(0.5 * fps))
        segs = stroke.detect(kp, **kw)
        ep = sorted(e for seg in segs for e in seg.strokes)
        rate, conf = stroke.cycle_rate(segs, fps, min_conf=0.0)
        hits = match(eg, ep, tol)
        rows.append(dict(swimmer=swimmer, phase=phase, n=len(gt), true=len(eg), pred=len(ep), hits=hits,
                         iv_true=iv_true, iv_pred=median_interval(ep, max_iv),
                         iv_cycle=60 * src_fps / rate if rate else None, conf=conf,
                         ev_true=eg, ev_pred=ep))
    return rows


def table(rows) -> str:
    out = ["| swimmer | phase | labeled frames | true strokes | detected | matched | recall | precision | "
           "true interval (src frames) | event interval | event rate error | rhythm interval | rhythm rate error | rhythm conf |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        rec = r["hits"] / r["true"] if r["true"] else float("nan")
        prec = r["hits"] / r["pred"] if r["pred"] else float("nan")
        def err(iv):   # rate ∝ 1/interval
            return f"{100 * (r['iv_true'] / iv - 1):+.0f}%" if r["iv_true"] and iv else "–"
        fmt = lambda x: "–" if x is None else f"{x:.0f}"
        out.append(f"| {r['swimmer']} | {r['phase']} | {r['n']} | {r['true']} | {r['pred']} | {r['hits']} | "
                   f"{100 * rec:.0f}% | {100 * prec:.0f}% | {fmt(r['iv_true'])} | {fmt(r['iv_pred'])} | {err(r['iv_pred'])} | "
                   f"{fmt(r['iv_cycle'])} | {err(r['iv_cycle'])} | {r['conf']:.2f}{'' if r['conf'] >= MIN_CONF else ' (withheld)'} |")
    swim = [r for r in rows if r["phase"].startswith("swim")]
    T, P, H = (sum(r[k] for r in swim) for k in ("true", "pred", "hits"))
    out.append(f"| **swim total** | | {sum(r['n'] for r in swim)} | {T} | {P} | {H} | "
               f"**{100 * H / T:.0f}%** | **{100 * H / P:.0f}%** | | | | | | |")
    ok = lambda k: sum(1 for r in swim if r["iv_true"] and r[k] and abs(r["iv_true"] / r[k] - 1) <= 0.06)
    rep = [r for r in swim if r["conf"] >= MIN_CONF]
    ok_rep = sum(1 for r in rep if r["iv_true"] and abs(r["iv_true"] / r["iv_cycle"] - 1) <= 0.06)
    out.append(f"\nSwims with rate within ±6% (≈ ±3 strokes/min): events {ok('iv_pred')}/{len(swim)}, "
               f"rhythm {ok('iv_cycle')}/{len(swim)}; rhythm with confidence ≥ {MIN_CONF}: "
               f"{len(rep)} reported, {ok_rep} within ±6%")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--src-fps", type=float, default=120.0)
    ap.add_argument("--tol", type=int, default=2, help="match tolerance in labeled frames")
    ap.add_argument("--clean", action="store_true", help="apply the torso/limb checks to predictions first")
    a = ap.parse_args()
    print(table(evaluate(a.file, a.src_fps, a.tol, a.clean)))


if __name__ == "__main__":
    main()
