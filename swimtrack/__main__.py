"""CLI: python -m swimtrack {extract,render,run} ...

    extract  video -> outputs/<name>.keypoints.npz
    render   keypoints + video -> outputs/<name>.annotated.mp4
    run      both
"""

import argparse
from pathlib import Path

from .keypoints import Keypoints

OUT_DIR = Path("outputs")
DEFAULT_MODEL = "pose_landmarker_heavy.task"


def _default(video: str, suffix: str) -> str:
    OUT_DIR.mkdir(exist_ok=True)
    return str(OUT_DIR / f"{Path(video).stem}.{suffix}")


def _summary(kp: Keypoints) -> None:
    n = len(kp.detected)
    print(f"{n} frames, pose detected in {kp.detected.sum()} ({100 * kp.detected.mean():.0f}%)")


def cmd_extract(a) -> Keypoints:
    from .extract import extract
    print(f"Extracting {a.video} (rotate={a.rotate}, preprocess={not a.no_preprocess})")
    kp = extract(a.video, a.model, rotate_deg=a.rotate, preprocess=not a.no_preprocess)
    path = a.keypoints or _default(a.video, "keypoints.npz")
    kp.save(path)
    _summary(kp)
    print(f"Saved keypoints to {path}")
    return kp


def cmd_render(a, kp: Keypoints | None = None) -> None:
    from .render import render
    kp_path = a.keypoints or _default(a.video, "keypoints.npz")
    kp = kp or Keypoints.load(kp_path)
    out = a.output or _default(a.video, "annotated.mp4")
    render(kp, a.video, out, min_vis=a.min_vis)
    print(f"Saved video to {out}")


def main() -> None:
    p = argparse.ArgumentParser(prog="swimtrack")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("extract", "render", "run"):
        s = sub.add_parser(name)
        s.add_argument("video")
        s.add_argument("--keypoints", help="keypoints .npz path (default outputs/<name>.keypoints.npz)")
        if name != "render":
            s.add_argument("--model", default=DEFAULT_MODEL)
            s.add_argument("--rotate", type=int, choices=(0, 90, 180, 270), default=0,
                           help="rotate frames clockwise before analysis")
            s.add_argument("--no-preprocess", action="store_true", help="skip underwater color correction")
        if name != "extract":
            s.add_argument("--output", help="annotated video path (default outputs/<name>.annotated.mp4)")
            s.add_argument("--min-vis", type=float, default=0.5, help="min landmark visibility for metrics")
    a = p.parse_args()

    if a.cmd == "extract":
        cmd_extract(a)
    elif a.cmd == "render":
        cmd_render(a)
    else:
        cmd_render(a, cmd_extract(a))


if __name__ == "__main__":
    main()
