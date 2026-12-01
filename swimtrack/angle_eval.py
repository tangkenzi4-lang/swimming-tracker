"""M4: how accurately MediaPipe gives the body-position angles, vs SWIM-360 labels.

Angles (2D, image plane, side view):
- trunk:    shoulder-midpoint to hip-midpoint line vs image horizontal (0 = flat)
- hip bend: 180 - angle shoulder-hip-ankle on the near side (0 = straight body line;
            larger = legs sinking or piking)
- knee:     hip-knee-ankle on the near side (180 = straight)
- elbow:    shoulder-elbow-wrist on the camera-side arm; "catch" = that wrist
            0.1-0.9 torso lengths ahead of the shoulders (per labels)

Reference side for the legs = the side whose leg joints are labeled visible.
Reference arm = the camera-side arm, from the torso and legs (labeled visible
shoulder/hip/knee/ankle, running median over 15 frames). The arm's own visible
flags are not used: annotators mark the far arm visible whenever it swings in
front of the body, so "visible arm" flips 18-53 times per swim while the
swimmer's side doesn't change. SWIM-360 labels both arms' positions in every
frame (flag 1 = occluded but placed), so the camera-side arm always has a label.

For MediaPipe the arm is picked label-free (higher elbow+wrist visibility, as in
report.angles). The "oracle" row picks the MediaPipe arm that is physically the
reference arm (nearest by elbow+wrist position), which separates arm-picking
from joint-placement error. Only frames where MediaPipe found a pose are scored.

This measures accuracy only. It sets no good/bad thresholds: those need a cited
source (CLAUDE.md).

    python -m swimtrack.angle_eval outputs/swim360_video_rot_pre_z.npz
"""

import argparse

import numpy as np

from .stroke_eval import sequences

SH, EL, WR, HIP, KN, AN = 5, 7, 9, 11, 13, 15   # COCO left-side indices; +1 = right


def _ang(a, b, c):
    ba, bc = a - b, c - b
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = (ba * bc).sum(1) / (np.linalg.norm(ba, axis=1) * np.linalg.norm(bc, axis=1))
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def _side(A, joints, labels):
    """Per-frame near side: 0 left, 1 right, -1 none (labels only)."""
    if labels:
        r = np.all([A[:, j + 1, 2] == 2 for j in joints], axis=0)
        l = np.all([A[:, j, 2] == 2 for j in joints], axis=0)
        return np.where(r, 1, np.where(l, 0, -1))
    vr = sum(np.nan_to_num(A[:, j + 1, 2]) for j in joints)
    vl = sum(np.nan_to_num(A[:, j, 2]) for j in joints)
    return (vr > vl).astype(int)


def _camera_side(G, k: int = 15):
    """Per-frame camera side from labels: 0 left, 1 right (torso + legs, running median)."""
    s = sum((G[:, j + 1, 2] == 2).astype(float) - (G[:, j, 2] == 2) for j in (SH, HIP, KN, AN))
    h = k // 2
    return np.array([np.median(s[max(0, i - h): i + h + 1]) > 0 for i in range(len(s))], dtype=int)


def _pick(A, j, side):
    return A[np.arange(len(A)), j + np.clip(side, 0, 1), :2]


def errors(path: str) -> dict[str, np.ndarray]:
    out = {k: [] for k in ("trunk", "hip bend", "knee", "elbow (all)", "elbow (catch)", "elbow (catch, oracle arm)")}
    for (_, _, phase), G, P in sequences(path):
        if not phase.startswith("swim"):
            continue
        det = ~np.isnan(P[:, 0, 0])
        torso_ok = (G[:, SH:SH + 2, 2] > 0).all(1) & (G[:, HIP:HIP + 2, 2] > 0).all(1)

        def trunk(A):
            d = A[:, SH:SH + 2, :2].mean(1) - A[:, HIP:HIP + 2, :2].mean(1)
            return np.degrees(np.arctan2(np.abs(d[:, 1]), np.abs(d[:, 0])))
        m = det & torso_ok
        out["trunk"].append(trunk(P)[m] - trunk(G)[m])

        gl, pl = _side(G, (HIP, KN, AN), True), _side(P, (HIP, KN, AN), False)
        m = det & torso_ok & (gl >= 0)
        hb = lambda A, s: 180 - _ang(_pick(A, SH, s), _pick(A, HIP, s), _pick(A, AN, s))
        kn = lambda A, s: _ang(_pick(A, HIP, s), _pick(A, KN, s), _pick(A, AN, s))
        out["hip bend"].append(hb(P, pl)[m] - hb(G, gl)[m])
        out["knee"].append(kn(P, pl)[m] - kn(G, gl)[m])

        ga, pa = _camera_side(G), _side(P, (EL, WR), False)
        el = lambda A, s: _ang(_pick(A, SH, s), _pick(A, EL, s), _pick(A, WR, s))
        ge, pe = el(G, ga), el(P, pa)
        sh = G[:, SH:SH + 2, :2].mean(1)
        hip = G[:, HIP:HIP + 2, :2].mean(1)
        direction = np.sign(np.median(G[:, 0, 0] - hip[:, 0]))
        fwd = (_pick(G, WR, ga)[:, 0] - sh[:, 0]) * direction / np.linalg.norm(sh - hip, axis=1)
        m = det
        catch = m & (fwd > 0.1) & (fwd < 0.9)
        out["elbow (all)"].append(pe[m] - ge[m])
        out["elbow (catch)"].append(pe[catch] - ge[catch])
        dist = np.stack([sum(np.linalg.norm(P[:, j + s, :2] - _pick(G, j, ga), axis=1) for j in (EL, WR))
                         for s in (0, 1)], axis=1)
        oracle = np.argmin(np.nan_to_num(dist, nan=np.inf), axis=1)
        out["elbow (catch, oracle arm)"].append(el(P, oracle)[catch] - ge[catch])
    return {k: (lambda e: e[np.isfinite(e)])(np.concatenate(v)) for k, v in out.items()}


def table(errs) -> str:
    lines = ["| angle | frames | bias (pred - label) | median abs error | 90th pct abs error | within 10° |",
             "|---|---|---|---|---|---|"]
    for k, e in errs.items():
        a = np.abs(e)
        lines.append(f"| {k} | {len(e)} | {np.median(e):+.1f}° | {np.median(a):.1f}° | "
                     f"{np.percentile(a, 90):.1f}° | {np.mean(a <= 10):.0%} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    print(table(errors(ap.parse_args().file)))


if __name__ == "__main__":
    main()
