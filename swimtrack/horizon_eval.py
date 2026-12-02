"""Check the camera-tilt correction (`horizon`) on SWIM-360.

There is no ground truth for the cameras' true tilt, so this checks what can be
checked without it:

1. Rotation test: turn each frame by a known angle (±5°, ±10°) and see whether the
   estimated horizontal turns by the same amount. All versions, including the
   unrotated one, are cropped to the same central 1400x700 window, so the
   frame's own edges can't give the answer away.
2. Stability: how much the per-frame estimate jumps within a swim (camera roll
   shouldn't change much between frames 1/12 s apart), and how often a frame
   has too few agreeing lines.
3. Effect: trunk incline from the hand labels, against the image horizontal vs
   against the estimated local horizontal, per swim; and MediaPipe's signed
   trunk error with the correction applied (same tilt for prediction and label).

The swimmer box and body centre come from the labels, to test the line fit on
its own. Labeled frames are every 10th source frame (12 fps assumed, as in
stroke_eval).

    python -m swimtrack.horizon_eval outputs/swim360_video_rot_pre_z.npz [--rot-every 4]
"""

import argparse

import cv2
import numpy as np

from . import horizon
from .stroke_eval import sequences

SH, HIP = 5, 11   # COCO left shoulder / hip; +1 = right
FPS = 12.0
CROP = (1400, 700)


def _box_center(G):
    ok = G[:, 2] > 0
    pts = G[ok, :2]
    (x0, y0), (x1, y1) = pts.min(0), pts.max(0)
    p = 0.15 * max(x1 - x0, y1 - y0)
    torso = G[[SH, SH + 1, HIP, HIP + 1]]
    c = torso[torso[:, 2] > 0, :2].mean(0)
    return np.array([x0 - p, y0 - p, x1 + p, y1 + p]), c


def _rotated(img, box, c, deg):
    """Rotate img by deg (counter-clockwise on screen) about its centre, crop CROP; map box corners and c."""
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
    out = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR)
    ox, oy = (w - CROP[0]) // 2, (h - CROP[1]) // 2
    out = out[oy:oy + CROP[1], ox:ox + CROP[0]]
    tr = lambda p: M[:, :2] @ p + M[:, 2] - (ox, oy)   # noqa: E731
    corners = np.array([tr(np.array(q)) for q in ((box[0], box[1]), (box[2], box[1]), (box[0], box[3]), (box[2], box[3]))])
    return out, np.r_[corners.min(0), corners.max(0)], tr(c)


def run(path: str, rot_every: int = 4, angles=(-10, -5, 5, 10)):
    d = np.load(path)
    img_path = {}
    for i, (sw, vid, ph, p) in enumerate(d["meta"]):
        img_path.setdefault((str(sw), str(vid), str(ph)), []).append(str(p))
    rng = np.random.default_rng(0)
    seqs, rot_err = [], {a: [] for a in angles}
    for key, G, P in sequences(path):
        paths = img_path[key]
        raw, sup, n = np.full(len(G), np.nan), np.zeros(len(G)), np.zeros(len(G), int)
        for i, p in enumerate(paths):
            img = cv2.imread(p)
            box, c = _box_center(G[i])
            raw[i], sup[i], n[i] = horizon.frame_tilt(img, c, box, rng)
            if i % rot_every == 0:
                h, w = img.shape[:2]
                base, bb, cc = _rotated(img, box, c, 0)
                if not (0 <= cc[0] < CROP[0] and 0 <= cc[1] < CROP[1]):
                    continue
                t0, s0, n0 = horizon.frame_tilt(base, cc, bb, rng)
                for a in angles:
                    im, bb, cc = _rotated(img, box, c, a)
                    t, s, nn = horizon.frame_tilt(im, cc, bb, rng)
                    ok0 = s0 >= horizon.MIN_SUPPORT and n0 >= horizon.MIN_INLIERS
                    ok = s >= horizon.MIN_SUPPORT and nn >= horizon.MIN_INLIERS
                    # rotating the picture counter-clockwise by a turns its horizontal lines by -a (y points down)
                    rot_err[a].append((t - t0) - (-a) if ok and ok0 else np.nan)
        tilt = horizon.smooth(raw, sup, n, FPS)
        seqs.append(dict(key=key, G=G, P=P, raw=raw, sup=sup, n=n, tilt=tilt))
    return seqs, rot_err


def _mid(A):
    return A[:, SH:SH + 2, :2].mean(1), A[:, HIP:HIP + 2, :2].mean(1)


def report(seqs, rot_err) -> str:
    L = ["## 1. Rotation test (estimate shift minus true shift)", "",
         "| rotation | frames | usable | median error | median abs error | 90th pct abs error |", "|---|---|---|---|---|---|"]
    for a, e in rot_err.items():
        e = np.array(e)
        f = e[np.isfinite(e)]
        L.append(f"| {a:+d}° | {len(e)} | {len(f) / max(len(e), 1):.0%} | {np.median(f):+.2f}° | "
                 f"{np.median(np.abs(f)):.2f}° | {np.percentile(np.abs(f), 90):.2f}° |")
    L += ["", "## 2. Per swim: estimated tilt and stability", "",
          "| swim | frames | usable | median tilt | frame-to-frame jump (median) | raw minus smoothed (90th pct) |",
          "|---|---|---|---|---|---|"]
    for s in seqs:
        ok = (s["sup"] >= horizon.MIN_SUPPORT) & (s["n"] >= horizon.MIN_INLIERS)
        r = np.where(ok, s["raw"], np.nan)
        jump = np.abs(np.diff(r))
        dev = np.abs(r - s["tilt"])
        L.append(f"| {s['key'][0]} {s['key'][2]} | {len(r)} | {ok.mean():.0%} | {np.nanmedian(s['tilt']):+.1f}° | "
                 f"{np.nanmedian(jump):.2f}° | {np.nanpercentile(dev, 90):.2f}° |")
    L += ["", "## 3. Labeled trunk incline (swim phases), image horizontal vs corrected", "",
          "| swim | image horizontal | corrected | change |", "|---|---|---|---|"]
    errs_img, errs_cal = [], []
    for s in seqs:
        G, P, tilt = s["G"], s["P"], s["tilt"]
        if not s["key"][2].startswith("swim") or not np.isfinite(tilt).any():
            continue
        ok = (G[:, SH:SH + 2, 2] > 0).all(1) & (G[:, HIP:HIP + 2, 2] > 0).all(1)
        gs, gh = _mid(G)
        img = horizon.incline(gs, gh, 0.0)[ok]
        cal = horizon.incline(gs, gh, tilt)[ok]
        L.append(f"| {s['key'][0]} {s['key'][2]} | {np.median(img):+.1f}° | {np.median(cal):+.1f}° | "
                 f"{np.median(cal) - np.median(img):+.1f}° |")
        det = ok & ~np.isnan(P[:, 0, 0])
        ps, ph = _mid(P)
        errs_img.append(horizon.incline(ps, ph, 0.0)[det] - horizon.incline(gs, gh, 0.0)[det])
        errs_cal.append(horizon.incline(ps, ph, tilt)[det] - horizon.incline(gs, gh, tilt)[det])
    L += ["", "## 4. MediaPipe signed trunk error vs labels", "",
          "| reference | frames | bias | median abs error | 90th pct | within 10° |", "|---|---|---|---|---|---|"]
    for name, e in (("image horizontal", errs_img), ("corrected", errs_cal)):
        e = np.concatenate(e)
        e = e[np.isfinite(e)]
        a = np.abs(e)
        L.append(f"| {name} | {len(e)} | {np.median(e):+.1f}° | {np.median(a):.1f}° | {np.percentile(a, 90):.1f}° | "
                 f"{np.mean(a <= 10):.0%} |")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--rot-every", type=int, default=4, help="rotation test on every Nth frame")
    a = ap.parse_args()
    print(report(*run(a.file, a.rot_every)))


if __name__ == "__main__":
    main()
