"""
Swimming Form Corrector — Stage 1: Pose Estimation with Continuous Tracking
----------------------------------------------------------------------------
Uses the new MediaPipe Tasks API (mediapipe >= 0.10)

Setup:
    1. pip install mediapipe opencv-python numpy
    2. Download the pose landmarker model file:
       https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task
    3. Put pose_landmarker_heavy.task in the same folder as this script

Usage:
    python pose.py --input your_video.MOV --output output.mp4
"""

import argparse
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from datetime import datetime

# ── Landmark index lookup ──────────────────────────────────────────────────────
KEYPOINTS = {
    "nose":           0,
    "left_shoulder":  11,
    "right_shoulder": 12,
    "left_elbow":     13,
    "right_elbow":    14,
    "left_wrist":     15,
    "right_wrist":    16,
    "left_hip":       23,
    "right_hip":      24,
    "left_knee":      25,
    "right_knee":     26,
    "left_ankle":     27,
    "right_ankle":    28,
}

CONNECTIONS = [
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
    (11, 23),
    (12, 24),
    (23, 24),
    (23, 25),
    (25, 27),
    (24, 26),
    (26, 28),
]


# ── Utility functions ──────────────────────────────────────────────────────────

def landmark_to_pixel(landmark, frame_w, frame_h):
    x = int(landmark.x * frame_w)
    y = int(landmark.y * frame_h)
    return (x, y), landmark.visibility


def get_joint_position(landmark, index, last_known, frame_w, frame_h, threshold=0.5):
    position, _ = landmark_to_pixel(landmark, frame_w, frame_h)

    if landmark.visibility >= threshold:
        last_known[index] = position
        return position

    if index in last_known:
        return last_known[index]

    return None

def compute_angle(a, b, c):
    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)
    c = np.array(c, dtype=float)
    ba = a - b
    bc = c - b
    cosine = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))


def compute_body_angle(l_shoulder, r_shoulder, l_hip, r_hip):
    mid_shoulder = np.mean([l_shoulder, r_shoulder], axis=0)
    mid_hip      = np.mean([l_hip,      r_hip],      axis=0)
    delta        = mid_shoulder - mid_hip
    return np.degrees(np.arctan2(abs(delta[1]), abs(delta[0]) + 1e-6))


# ── Underwater preprocessing ───────────────────────────────────────────────────

def preprocess_frame(frame):
    b, g, r = cv2.split(frame)
    r = np.clip(r.astype(int) + 40, 0, 255).astype(np.uint8)
    merged = cv2.merge([b, g, r])
    lab = cv2.cvtColor(merged, cv2.COLOR_BGR2LAB)
    l, a, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b_ch]), cv2.COLOR_LAB2BGR)


# ── Drawing helpers ────────────────────────────────────────────────────────────

def draw_skeleton(frame, landmarks, last_known, frame_w, frame_h):
    for start_idx, end_idx in CONNECTIONS:
        start_lm = landmarks[start_idx]
        end_lm   = landmarks[end_idx]

        start_pt = get_joint_position(start_lm, start_idx, last_known, frame_w, frame_h)
        end_pt   = get_joint_position(end_lm,   end_idx,   last_known, frame_w, frame_h)

        if start_pt is None or end_pt is None:
            continue

        both_visible = (start_lm.visibility >= 0.5 and end_lm.visibility >= 0.5)
        color = (200, 200, 200) if both_visible else (100, 100, 100)
        cv2.line(frame, start_pt, end_pt, color, 2, cv2.LINE_AA)

    for idx in KEYPOINTS.values():
        lm = landmarks[idx]
        pt = get_joint_position(lm, idx, last_known, frame_w, frame_h)

        if pt is None:
            continue

        confident = lm.visibility >= 0.5
        color  = (100, 210, 170) if confident else (60, 100, 80)
        radius = 5 if confident else 3
        cv2.circle(frame, pt, radius, color, -1, cv2.LINE_AA)


def draw_angle_at_joint(frame, joint_px, angle, color=(180, 220, 255)):
    if joint_px is None:
        return
    x, y = joint_px
    cv2.putText(
        frame, f"{angle:.0f}°",
        (x + 8, y - 8),
        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA
    )


def draw_hud(frame, metrics):
    panel_w, panel_h = 240, 30 + len(metrics) * 20
    overlay = frame.copy()
    cv2.rectangle(overlay, (8, 8), (8 + panel_w, 8 + panel_h), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    cv2.putText(frame, "SWIM ANALYZER", (16, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, (100, 210, 170), 1, cv2.LINE_AA)

    for i, (label, value, threshold, unit) in enumerate(metrics):
        if value is None:
            continue
        good  = value <= threshold
        color = (80, 200, 120) if good else (80, 130, 230)
        cv2.putText(
            frame, f"{label}: {value:.1f}{unit}",
            (16, 46 + i * 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.40, color, 1, cv2.LINE_AA
        )


# ── Main pipeline ──────────────────────────────────────────────────────────────

def process_video(input_path, output_path, model_path, preprocess=True):

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"Could not open video: {input_path}")
        return

    frame_w      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps          = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    timestamp   = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = f"output_{timestamp}.mp4"
    fourcc      = cv2.VideoWriter_fourcc(*"avc1")
    out         = cv2.VideoWriter(output_path, fourcc, fps, (frame_h, frame_w))

    base_options = python.BaseOptions(model_asset_path=model_path)
    options      = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    landmarker = vision.PoseLandmarker.create_from_options(options)

    last_known = {}

    print(f"Processing {total_frames} frames at {fps:.1f} fps...")

    frame_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        if frame_idx % 60 == 0:
            pct = int(100 * frame_idx / total_frames)
            print(f"  {pct}% — frame {frame_idx}/{total_frames}")


        if preprocess:
            processed = preprocess_frame(frame)
        else:
            processed = frame.copy()

        processed     = cv2.rotate(processed, cv2.ROTATE_90_CLOCKWISE)
        display_frame = cv2.rotate(frame.copy(), cv2.ROTATE_90_CLOCKWISE)

        rotated_w = frame_h
        rotated_h = frame_w

        processed = cv2.rotate(processed, cv2.ROTATE_90_CLOCKWISE)
        rgb = cv2.cvtColor(processed, cv2.COLOR_BGR2RGB)
        timestamp_ms = int((frame_idx / fps) * 1000)
        mp_image     = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result       = landmarker.detect_for_video(mp_image, timestamp_ms)

        if not result.pose_landmarks:
            out.write(display_frame)
            continue

        landmarks = result.pose_landmarks[0]

        # ── Extract joint positions using memory ──────────────────────────
        l_shoulder = get_joint_position(landmarks[KEYPOINTS["left_shoulder"]],  11, last_known, rotated_w, rotated_h)
        r_shoulder = get_joint_position(landmarks[KEYPOINTS["right_shoulder"]], 12, last_known, rotated_w, rotated_h)
        l_elbow    = get_joint_position(landmarks[KEYPOINTS["left_elbow"]],     13, last_known, rotated_w, rotated_h)
        r_elbow    = get_joint_position(landmarks[KEYPOINTS["right_elbow"]],    14, last_known, rotated_w, rotated_h)
        l_wrist    = get_joint_position(landmarks[KEYPOINTS["left_wrist"]],     15, last_known, rotated_w, rotated_h)
        r_wrist    = get_joint_position(landmarks[KEYPOINTS["right_wrist"]],    16, last_known, rotated_w, rotated_h)
        l_hip      = get_joint_position(landmarks[KEYPOINTS["left_hip"]],       23, last_known, rotated_w, rotated_h)
        r_hip      = get_joint_position(landmarks[KEYPOINTS["right_hip"]],      24, last_known, rotated_w, rotated_h)
        l_knee     = get_joint_position(landmarks[KEYPOINTS["left_knee"]],      25, last_known, rotated_w, rotated_h)
        r_knee     = get_joint_position(landmarks[KEYPOINTS["right_knee"]],     26, last_known, rotated_w, rotated_h)
        l_ankle    = get_joint_position(landmarks[KEYPOINTS["left_ankle"]],     27, last_known, rotated_w, rotated_h)
        r_ankle    = get_joint_position(landmarks[KEYPOINTS["right_ankle"]],    28, last_known, rotated_w, rotated_h)

        # ── Compute metrics ───────────────────────────────────────────────
        l_elbow_angle = compute_angle(l_shoulder, l_elbow, l_wrist)             if all([l_shoulder, l_elbow, l_wrist])   else None
        r_elbow_angle = compute_angle(r_shoulder, r_elbow, r_wrist)             if all([r_shoulder, r_elbow, r_wrist])   else None
        l_knee_angle  = compute_angle(l_hip, l_knee, l_ankle)                   if all([l_hip, l_knee, l_ankle])         else None
        r_knee_angle  = compute_angle(r_hip, r_knee, r_ankle)                   if all([r_hip, r_knee, r_ankle])         else None
        body_angle    = compute_body_angle(l_shoulder, r_shoulder, l_hip, r_hip) if all([l_shoulder, r_shoulder, l_hip, r_hip]) else None

        # ── Draw ──────────────────────────────────────────────────────────
        draw_skeleton(display_frame, landmarks, last_known, frame_w, frame_h)

        if l_elbow_angle is not None: draw_angle_at_joint(display_frame, l_elbow, l_elbow_angle)
        if r_elbow_angle is not None: draw_angle_at_joint(display_frame, r_elbow, r_elbow_angle)
        if l_knee_angle  is not None: draw_angle_at_joint(display_frame, l_knee,  l_knee_angle)
        if r_knee_angle  is not None: draw_angle_at_joint(display_frame, r_knee,  r_knee_angle)

        metrics = [
            ("Body angle",  body_angle,                                    15,  "°"),
            ("L elbow",     l_elbow_angle,                                 110, "°"),
            ("R elbow",     r_elbow_angle,                                 110, "°"),
            ("L knee bend", 180 - l_knee_angle if l_knee_angle else None,  30,  "°"),
            ("R knee bend", 180 - r_knee_angle if r_knee_angle else None,  30,  "°"),
        ]
        draw_hud(display_frame, metrics)

        out.write(display_frame)

    cap.release()
    out.release()
    landmarker.close()
    print(f"\nDone. Saved to '{output_path}'")


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Swimming form analyzer — Stage 1")
    parser.add_argument("--input",         required=True,                        help="Input video path")
    parser.add_argument("--output",        default="output.mp4",                 help="Output video path")
    parser.add_argument("--model",         default="pose_landmarker_heavy.task", help="Path to .task model file")
    parser.add_argument("--no-preprocess", action="store_true",                  help="Skip underwater color correction")
    args = parser.parse_args()

    process_video(
        input_path=args.input,
        output_path=args.output,
        model_path=args.model,
        preprocess=not args.no_preprocess,
    )