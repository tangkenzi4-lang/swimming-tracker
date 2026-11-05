"""Angle helpers. All inputs are (x, y) pixel points; return None if any are missing."""

import numpy as np


def joint_angle(a, b, c):
    """Interior angle at b, in degrees (180 = straight)."""
    if a is None or b is None or c is None:
        return None
    ba = np.subtract(a, b)
    bc = np.subtract(c, b)
    denom = np.linalg.norm(ba) * np.linalg.norm(bc)
    if denom < 1e-6:
        return None
    return float(np.degrees(np.arccos(np.clip(np.dot(ba, bc) / denom, -1.0, 1.0))))


def body_line_angle(l_shoulder, r_shoulder, l_hip, r_hip):
    """Angle of the shoulder-to-hip line from horizontal, in degrees (0 = flat).

    Uses whichever side is visible; side-on views often hide the far side.
    """
    shoulders = [p for p in (l_shoulder, r_shoulder) if p is not None]
    hips = [p for p in (l_hip, r_hip) if p is not None]
    if not shoulders or not hips:
        return None
    dx, dy = np.subtract(np.mean(shoulders, axis=0), np.mean(hips, axis=0))
    return float(np.degrees(np.arctan2(abs(dy), abs(dx) + 1e-6)))
