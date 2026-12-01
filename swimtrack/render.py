"""Draw keypoints and per-frame angles onto the source video."""

import cv2

from .geometry import body_line_angle, joint_angle
from .keypoints import CONNECTIONS, LANDMARKS, Keypoints
from .video import open_writer, rotate

L = LANDMARKS
TEXT = (230, 230, 230)
# No good/bad colouring: there are no cited reference ranges yet (CLAUDE.md).


def frame_metrics(kp: Keypoints, i: int, min_vis: float):
    p = lambda name: kp.point(i, L[name], min_vis)  # noqa: E731
    l_knee = joint_angle(p("left_hip"), p("left_knee"), p("left_ankle"))
    r_knee = joint_angle(p("right_hip"), p("right_knee"), p("right_ankle"))
    return {
        "Body angle": body_line_angle(p("left_shoulder"), p("right_shoulder"), p("left_hip"), p("right_hip")),
        "L elbow": joint_angle(p("left_shoulder"), p("left_elbow"), p("left_wrist")),
        "R elbow": joint_angle(p("right_shoulder"), p("right_elbow"), p("right_wrist")),
        "L knee bend": None if l_knee is None else 180 - l_knee,
        "R knee bend": None if r_knee is None else 180 - r_knee,
    }


def _pt(xy):
    return (int(round(xy[0])), int(round(xy[1])))


def draw(frame, kp: Keypoints, i: int, min_vis: float, panel: bool = True):
    if not kp.detected[i]:
        cv2.putText(frame, "no pose", (16, frame.shape[0] - 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
        return

    # Low-confidence joints are drawn dim so you can see what the model guessed,
    # but they are never used for metrics.
    for a, b in CONNECTIONS:
        pa, pb = kp.landmarks[i, a], kp.landmarks[i, b]
        sure = pa[3] >= min_vis and pb[3] >= min_vis
        cv2.line(frame, _pt(pa), _pt(pb), (220, 220, 220) if sure else (90, 90, 90), 2, cv2.LINE_AA)
    for idx in LANDMARKS.values():
        lm = kp.landmarks[i, idx]
        sure = lm[3] >= min_vis
        cv2.circle(frame, _pt(lm), 5 if sure else 3, (100, 210, 170) if sure else (60, 100, 80), -1, cv2.LINE_AA)

    metrics = frame_metrics(kp, i, min_vis)
    for name, joint in (("L elbow", "left_elbow"), ("R elbow", "right_elbow"),
                        ("L knee bend", "left_knee"), ("R knee bend", "right_knee")):
        val = metrics[name]
        if val is not None:
            x, y = _pt(kp.landmarks[i, L[joint]])
            cv2.putText(frame, f"{val:.0f}", (x + 8, y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 220, 255), 1, cv2.LINE_AA)

    if not panel:
        return
    panel_h = 30 + len(metrics) * 20
    overlay = frame.copy()
    cv2.rectangle(overlay, (8, 8), (248, 8 + panel_h), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
    cv2.putText(frame, "SWIM ANALYZER", (16, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (100, 210, 170), 1, cv2.LINE_AA)
    for row, (name, val) in enumerate(metrics.items()):
        text, color = (f"{name}: --", (140, 140, 140)) if val is None else (f"{name}: {val:.1f} deg", TEXT)
        cv2.putText(frame, text, (16, 46 + row * 20), cv2.FONT_HERSHEY_SIMPLEX, 0.40, color, 1, cv2.LINE_AA)


def render(kp: Keypoints, video_path: str, out_path: str, min_vis: float = 0.5) -> None:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    out = open_writer(out_path, kp.fps, (kp.width, kp.height))
    n = len(kp.detected)
    for i in range(n):
        ok, frame = cap.read()
        if not ok:
            break
        frame = rotate(frame, kp.rotate)
        draw(frame, kp, i, min_vis)
        out.write(frame)
    cap.release()
    out.release()
