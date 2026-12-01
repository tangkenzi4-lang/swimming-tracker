"""Check M3 breathing on SWIM-360 against breaths visible in the hand labels.

Ground truth covers only breaths *toward the camera*: the annotators mark the
far-side eye visible only when the face turns toward the camera. Bursts of that
flag (merged when under 1.5 strokes apart) are taken as breaths. Breaths away
from the camera leave no trace in the labels, so precision can't be measured.

Stroke interval comes from `stroke.cycle_rate` on the same MediaPipe keypoints,
so the pattern result is end to end.

    python -m swimtrack.breath_eval outputs/swim360_videomode_rot_pre.npz
"""

import argparse

import numpy as np

from . import breath, stroke
from .stroke_eval import STEP, sequences, to_keypoints, true_strokes


def _bursts(mask: np.ndarray, merge: int = 2, min_len: int = 2):
    out, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j:j + merge + 1].any():
                j += 1
            if mask[i:j].sum() >= min_len:
                out.append((i, j - 1))
            i = j
        else:
            i += 1
    return out


def camera_side_breaths(gt: np.ndarray, stroke_iv: float):
    """(start, end) labeled-frame spans where the far eye is labeled visible."""
    near_r = (gt[:, 2, 2] == 2).mean() > (gt[:, 1, 2] == 2).mean()
    far_eye = 1 if near_r else 2        # COCO: 1 left eye, 2 right eye
    merged = []
    for a, e in _bursts(gt[:, far_eye, 2] == 2):
        if merged and a - merged[-1][1] < 1.5 * stroke_iv:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((a, e))
    return merged


def evaluate(path: str, src_fps: float = 120.0):
    fps = src_fps / STEP
    rows = []
    for (swimmer, _, phase), gt, pred, z in sequences(path, with_z=True):
        if not phase.startswith("swim"):
            continue
        _, iv_true = true_strokes(gt, int(0.5 * fps))
        s_true = iv_true / STEP
        kp = to_keypoints(pred, fps, labels=False, z=z)
        rate, _ = stroke.cycle_rate(stroke.detect(kp, smooth_k=1, max_gap=1), fps, min_conf=0.0)
        s_pred = 60 * fps / rate if rate else s_true
        spans = camera_side_breaths(gt, s_true)
        true_n = (np.median(np.diff([(a + e) / 2 for a, e in spans])) / s_true) if len(spans) > 2 else None
        n_pred, scores = breath.pattern(kp, s_pred)
        ev = breath.events(kp, s_pred)
        hits = sum(any(a - 2 <= e <= b + 2 for e in ev) for a, b in spans)
        rows.append(dict(swimmer=swimmer, phase=phase, breaths=len(spans), true_n=true_n,
                         n_pred=n_pred, detected=len(ev), hits=hits))
    return rows


def table(rows) -> str:
    out = ["| swimmer | phase | camera-side breaths | every N strokes (labels) | every N strokes (detected) | "
           "breath events detected | camera-side breaths found |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        tn = "–" if r["true_n"] is None else f"{r['true_n']:.1f}"
        out.append(f"| {r['swimmer']} | {r['phase']} | {r['breaths']} | {tn} | {r['n_pred'] or '–'} | "
                   f"{r['detected']} | {r['hits']}/{r['breaths']} |")
    chk = [r for r in rows if r["true_n"] is not None]
    ok = sum(1 for r in chk if r["n_pred"] and abs(r["n_pred"] - r["true_n"]) <= 0.6)
    B, H = sum(r["breaths"] for r in rows), sum(r["hits"] for r in rows)
    out.append(f"\nPattern correct on {ok}/{len(chk)} swims with camera-side breaths; "
               f"camera-side breaths found {H}/{B} ({100 * H / max(B, 1):.0f}%)")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--src-fps", type=float, default=120.0)
    a = ap.parse_args()
    print(table(evaluate(a.file, a.src_fps)))


if __name__ == "__main__":
    main()
