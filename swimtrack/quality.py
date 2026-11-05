"""Pose quality statistics for a keypoints file.

Detection rate alone is misleading: MediaPipe often "detects" a pose with
limbs guessed in the wrong place. So alongside confidence we report two
plausibility checks that need no labels:

  - jitter: median frame-to-frame joint movement, in torso lengths. A swimmer's
    wrist moves maybe 0.05-0.15 torso lengths per frame at 30 fps; much more
    means the estimate is jumping around.
  - limb length stability: coefficient of variation of upper-arm, forearm,
    thigh and shin length (in px). Real limbs don't change length; side-on
    foreshortening adds some variation, but a CV above ~0.3 means the joints
    are not being tracked consistently.
"""

import numpy as np

from .keypoints import Keypoints

GROUPS = {
    "shoulder": (11, 12),
    "elbow": (13, 14),
    "wrist": (15, 16),
    "hip": (23, 24),
    "knee": (25, 26),
    "ankle": (27, 28),
}

SEGMENTS = {
    "upper_arm": [(11, 13), (12, 14)],
    "forearm": [(13, 15), (14, 16)],
    "thigh": [(23, 25), (24, 26)],
    "shin": [(25, 27), (26, 28)],
}


def _torso_len(lm: np.ndarray) -> np.ndarray:
    """Per-frame mean shoulder-to-hip distance (px), NaN if undetected."""
    left = np.linalg.norm(lm[:, 11, :2] - lm[:, 23, :2], axis=1)
    right = np.linalg.norm(lm[:, 12, :2] - lm[:, 24, :2], axis=1)
    both = np.stack([left, right])
    n = (~np.isnan(both)).sum(axis=0)
    total = np.nansum(both, axis=0)
    return np.where(n > 0, total / np.maximum(n, 1), np.nan)


def quality(kp: Keypoints, min_vis: float = 0.5) -> dict:
    lm = kp.landmarks.astype(float)
    det = kp.detected
    out = {"frames": int(len(det)), "detected_pct": 100 * float(det.mean())}
    if not det.any():
        return out

    vis = lm[det, :, 3]
    torso = _torso_len(lm)
    out["torso_px_median"] = float(np.nanmedian(torso))

    for name, (l, r) in GROUPS.items():
        g_vis = vis[:, [l, r]]
        out[f"{name}_vis_mean"] = float(g_vis.mean())
        # share of all frames where at least one side is confidently seen
        conf = np.zeros(len(det), dtype=bool)
        conf[det] = (g_vis >= min_vis).any(axis=1)
        out[f"{name}_usable_pct"] = 100 * float(conf.mean())

        # jitter on consecutive detected frames, using the more visible side
        xy = lm[:, [l, r], :2]
        step = np.linalg.norm(np.diff(xy, axis=0), axis=2) / torso[1:, None]
        both = det[1:] & det[:-1]
        out[f"{name}_jitter"] = float(np.nanmedian(step[both])) if both.any() else float("nan")

    for name, pairs in SEGMENTS.items():
        cvs = []
        for a, b in pairs:
            ok = det & (lm[:, a, 3] >= min_vis) & (lm[:, b, 3] >= min_vis)
            if ok.sum() < 10:
                continue
            length = np.linalg.norm(lm[ok, a, :2] - lm[ok, b, :2], axis=1)
            cvs.append(length.std() / length.mean())
        out[f"{name}_len_cv"] = float(np.mean(cvs)) if cvs else float("nan")
    return out


def format_table(rows: list[tuple[str, dict]]) -> str:
    """Markdown table: one row per run."""
    cols = (["detected_pct"]
            + [f"{g}_usable_pct" for g in GROUPS]
            + ["wrist_jitter", "ankle_jitter"]
            + [f"{s}_len_cv" for s in SEGMENTS])
    head = "| run | " + " | ".join(c.replace("_", " ") for c in cols) + " |"
    sep = "|---" * (len(cols) + 1) + "|"
    lines = [head, sep]
    for name, q in rows:
        cells = []
        for c in cols:
            v = q.get(c, float("nan"))
            cells.append("–" if v != v else (f"{v:.0f}" if c.endswith("pct") else f"{v:.2f}"))
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)
