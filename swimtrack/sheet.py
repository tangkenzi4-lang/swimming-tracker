"""Contact sheet of evenly spaced annotated frames, for hand-checking pose quality."""

import cv2
import numpy as np

from .keypoints import Keypoints
from .render import draw
from .video import rotate


def contact_sheet(kp: Keypoints, video_path: str, out_path: str, n: int = 20,
                  cols: int = 5, tile_w: int = 384, min_vis: float = 0.5) -> list[int]:
    """Save a grid of n frames spread over the clip; returns the frame indices."""
    total = len(kp.detected)
    idxs = np.linspace(0, total - 1, n + 2, dtype=int)[1:-1]
    cap = cv2.VideoCapture(video_path)
    tiles = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, frame = cap.read()
        if not ok:
            continue
        frame = rotate(frame, kp.rotate)
        draw(frame, kp, int(i), min_vis)
        h = int(tile_w * frame.shape[0] / frame.shape[1])
        tile = cv2.resize(frame, (tile_w, h), interpolation=cv2.INTER_AREA)
        cv2.putText(tile, f"#{i}", (tile_w - 70, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        tiles.append(tile)
    cap.release()
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)])
    cv2.imwrite(out_path, grid)
    return [int(i) for i in idxs]
