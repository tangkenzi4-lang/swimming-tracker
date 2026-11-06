"""SWIM-360 dataset: shrink frames and load labeled freestyle frames.

Layout (all under data/swim360/, gitignored):
    data/P*/Under Water/freestyle/annotations/<video>/frame_NNNNNN.json   labels (original 3840x2160 coords)
    frames/P*/Under Water/freestyle/<video>/frame_NNNNNN.jpg             1920-wide frames

Labels stay in original pixel coordinates; `load_frames` rescales them to the
image actually on disk, so the scale is never hard-coded.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ROOT = Path("data/swim360")
PNG_ROOT = ROOT / "images" / "blurred_images"
JPG_ROOT = ROOT / "frames"

# COCO-17 index -> MediaPipe Pose (33) index
COCO_TO_MP = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
COCO_NAMES = ["nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_shoulder", "r_shoulder",
              "l_elbow", "r_elbow", "l_wrist", "r_wrist", "l_hip", "r_hip",
              "l_knee", "r_knee", "l_ankle", "r_ankle"]


def shrink(width: int = 1920, quality: int = 92, delete_png: bool = True) -> dict:
    """Convert every downloaded PNG to a `width`-wide JPEG.

    A PNG is deleted only after its JPEG has been written and read back with the
    expected size. Unreadable PNGs (e.g. partial downloads) are left in place.
    """
    stats = {"converted": 0, "skipped_existing": 0, "bad_png": 0}
    for png in sorted(PNG_ROOT.rglob("*.png")):
        jpg = JPG_ROOT / png.relative_to(PNG_ROOT).with_suffix(".jpg")
        if jpg.exists() and cv2.imread(str(jpg)) is not None:
            stats["skipped_existing"] += 1
        else:
            img = cv2.imread(str(png))
            if img is None:
                stats["bad_png"] += 1
                continue
            h = round(img.shape[0] * width / img.shape[1])
            small = cv2.resize(img, (width, h), interpolation=cv2.INTER_AREA)
            jpg.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(jpg), small, [cv2.IMWRITE_JPEG_QUALITY, quality])
            check = cv2.imread(str(jpg))
            if check is None or check.shape[:2] != (h, width):
                raise RuntimeError(f"JPEG verify failed: {jpg}")
            stats["converted"] += 1
        if delete_png:
            png.unlink()
    return stats


@dataclass
class LabeledFrame:
    swimmer: str
    video: str
    phase: str
    frame_index: int
    image_path: Path
    keypoints: np.ndarray   # (17, 3): x, y in on-disk image pixels; flag 0/1/2 (COCO)
    bbox: np.ndarray        # (4,): x, y, w, h in on-disk image pixels


def load_frames(stroke: str = "freestyle") -> list[LabeledFrame]:
    """All labeled frames that have an image on disk, labels scaled to that image."""
    frames = []
    for ann_path in sorted((ROOT / "data").glob(f"P*/*/{stroke}/annotations/*/frame_*.json")):
        ann = json.loads(ann_path.read_text())
        swimmer_dir = ann_path.parents[3]          # .../P007/Under Water
        img = JPG_ROOT / swimmer_dir.relative_to(ROOT / "data") / stroke / ann["source_video"] / (
            ann_path.stem + ".jpg")
        if not img.exists() or not ann["annotations"]:
            continue
        a = ann["annotations"][0]
        scale = 1920 / ann["image"]["width"]
        kp = np.array(a["keypoints"], dtype=float).reshape(17, 3)
        kp[:, :2] *= scale
        frames.append(LabeledFrame(
            swimmer=ann["swimmer"], video=ann["source_video"], phase=ann["phase"],
            frame_index=ann["frame_index"], image_path=img, keypoints=kp,
            bbox=np.array(a["bbox"], dtype=float) * scale,
        ))
    return frames


if __name__ == "__main__":
    print(shrink())
