"""M4: how accurately MediaPipe gives the body-position angles, vs SWIM-360 labels.

Angles (2D, image plane, side view):
- trunk:    shoulder-midpoint to hip-midpoint line vs image horizontal (0 = flat)
- hip bend: 180 - angle shoulder-hip-ankle on the near side (0 = straight body line;
            larger = legs sinking or piking)
- knee:     hip-knee-ankle on the near side (180 = straight)
- elbow:    shoulder-elbow-wrist on the camera-side arm; "catch" = that wrist
            0.1-0.9 torso lengths ahead of the shoulders (per labels)
- forearm pitch: direction of elbow->wrist on that arm, measured downward from
            straight ahead (0 = pointing forward, 90 = straight down, the
            "early vertical forearm", 180 = pointing back). Camera tilt is the
            same for prediction and label, so it cancels in the error.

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


def forearm_pitch(A, side, direction):
    """Elbow->wrist direction, degrees below straight ahead (0 forward, 90 down, 180 back)."""
    d = _pick(A, WR, side) - _pick(A, EL, side)
    return np.degrees(np.arctan2(d[:, 1], d[:, 0] * direction))


def errors(path: str) -> dict[str, np.ndarray]:
    out = {k: [] for k in ("trunk", "hip bend", "knee", "elbow (all)", "elbow (catch)", "elbow (catch, oracle arm)",
                           "forearm pitch (catch)", "forearm pitch (catch, oracle arm)")}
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
        gp = forearm_pitch(G, ga, direction)
        for key, side in (("forearm pitch (catch)", pa), ("forearm pitch (catch, oracle arm)", oracle)):
            out[key].append(((forearm_pitch(P, side, direction) - gp + 180) % 360 - 180)[catch])
    return {k: (lambda e: e[np.isfinite(e)])(np.concatenate(v)) for k, v in out.items()}


PITCH_WINDOWS = {"catch (0.1-0.9)": (0.1, 0.9), "late catch (0.1-0.4)": (0.1, 0.4), "wrist at shoulder (-0.15-0.15)": (-0.15, 0.15)}


def forearm_check(path: str) -> str:
    """Forearm pitch while the camera-side wrist is underwater (below the shoulder) and in a
    window of forwardness, for three ways of picking MediaPipe's arm. Also per-swim medians,
    which is what a report would state. Windows and arm rules were compared on this same data."""
    wrap = lambda x: (x + 180) % 360 - 180   # noqa: E731
    res = {k: {"visibility": [], "catching arm": [], "oracle": [], "label": [], "per": []} for k in PITCH_WINDOWS}
    for (sw, _, ph), G, P, z in sequences(path, with_z=True):
        if not ph.startswith("swim"):
            continue
        det = ~np.isnan(P[:, 0, 0])
        ga = _camera_side(G)
        sh, hip = G[:, SH:SH + 2, :2].mean(1), G[:, HIP:HIP + 2, :2].mean(1)
        direction = np.sign(np.median(G[:, 0, 0] - hip[:, 0]))
        fwd = (_pick(G, WR, ga)[:, 0] - sh[:, 0]) * direction / np.linalg.norm(sh - hip, axis=1)
        under = _pick(G, WR, ga)[:, 1] > sh[:, 1]
        gp = forearm_pitch(G, ga, direction)
        dist = np.stack([sum(np.linalg.norm(P[:, j + s, :2] - _pick(G, j, ga), axis=1) for j in (EL, WR))
                         for s in (0, 1)], axis=1)
        oracle = np.argmin(np.nan_to_num(dist, nan=np.inf), axis=1)
        psh, phip = P[:, SH:SH + 2, :2].mean(1), P[:, HIP:HIP + 2, :2].mean(1)
        pf = np.stack([(P[:, WR + s, 0] - psh[:, 0]) * direction / np.linalg.norm(psh - phip, axis=1)
                       for s in (0, 1)], axis=1)
        vis = _side(P, (EL, WR), False)
        depth = (z[:, SH + 1] < z[:, SH]).astype(int) if z is not None else vis
        for k, (lo, hi) in PITCH_WINDOWS.items():
            inz = (pf > lo) & (pf < hi)
            zone = np.where(inz.sum(1) == 1, np.argmax(inz, 1), depth)   # the one wrist in the window, else depth
            m = det & under & (fwd > lo) & (fwd < hi)
            res[k]["label"].append(gp[m])
            for name, side in (("visibility", vis), ("catching arm", zone), ("oracle", oracle)):
                res[k][name].append(wrap(forearm_pitch(P, side, direction) - gp)[m])
            res[k]["per"].append((f"{sw} {ph}", int(m.sum()), np.median(gp[m]),
                                  np.median(forearm_pitch(P, zone, direction)[m])))
    L = []
    for k, r in res.items():
        lab = np.concatenate(r["label"])
        L += [f"### {k}: {len(lab)} frames, label pitch median {np.median(lab):.0f}° "
              f"(IQR {np.percentile(lab, 25):.0f}-{np.percentile(lab, 75):.0f}°)", "",
              "| arm | median abs error | 90th pct | within 10° |", "|---|---|---|---|"]
        for name in ("visibility", "catching arm", "oracle"):
            a = np.abs(np.concatenate(r[name]))
            a = a[np.isfinite(a)]
            L.append(f"| {name} | {np.median(a):.1f}° | {np.percentile(a, 90):.1f}° | {np.mean(a <= 10):.0%} |")
        L += ["", "Per swim (catching arm): " + "; ".join(f"{n} {lb:.0f}° vs {pr:.0f}° ({c} fr)"
                                                     for n, c, lb, pr in r["per"]),
              f"Per-swim median abs difference: {np.median([abs(p[3] - p[2]) for p in r['per']]):.0f}°, "
              f"max {max(abs(p[3] - p[2]) for p in r['per']):.0f}°", ""]
    return "\n".join(L)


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
    ap.add_argument("--forearm", action="store_true", help="forearm pitch by window and arm rule, per-swim medians")
    a = ap.parse_args()
    print(forearm_check(a.file) if a.forearm else table(errors(a.file)))


if __name__ == "__main__":
    main()
