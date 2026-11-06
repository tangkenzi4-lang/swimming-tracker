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
    auto = not a.no_auto_rotate
    crop = a.crop
    print(f"Extracting {a.video} (rotate={a.rotate}, auto_rotate={auto}, crop={crop}, "
          f"preprocess={not a.no_preprocess})")
    kp = extract(a.video, a.model, rotate_deg=a.rotate, preprocess=not a.no_preprocess,
                 auto_rotate=auto, crop=crop)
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


def cmd_quality(a) -> None:
    from .quality import format_table, quality
    rows = [(Path(f).name.removesuffix(".keypoints.npz"), quality(Keypoints.load(f), a.min_vis))
            for f in a.keypoints_files]
    print(format_table(rows))


def cmd_clean(a) -> None:
    from .clean import clean
    kp, r = clean(Keypoints.load(a.keypoints))
    out = a.output or a.keypoints.replace(".keypoints.npz", ".clean.keypoints.npz")
    kp.save(out)
    print(f"frames kept {r['frames_after']}/{r['frames_before']} (torso check dropped {r['torso_frames']}), "
          f"joints flagged: limb length {r['limb_joints']}, jumps {r['jump_joints']}")
    print(f"Saved {out}")


def cmd_sheet(a) -> None:
    from .sheet import contact_sheet
    kp_path = a.keypoints or _default(a.video, "keypoints.npz")
    out = a.output or _default(a.video, "sheet.jpg")
    idxs = contact_sheet(Keypoints.load(kp_path), a.video, out, n=a.n)
    print(f"Saved contact sheet ({len(idxs)} frames) to {out}")


def main() -> None:
    p = argparse.ArgumentParser(prog="swimtrack")
    sub = p.add_subparsers(dest="cmd", required=True)
    cl = sub.add_parser("clean", help="drop physically impossible frames/joints from a keypoints file")
    cl.add_argument("keypoints")
    cl.add_argument("--output", help="default: <name>.clean.keypoints.npz")
    sh = sub.add_parser("sheet", help="grid of annotated frames for hand-checking")
    sh.add_argument("video")
    sh.add_argument("--keypoints")
    sh.add_argument("--output")
    sh.add_argument("-n", type=int, default=20)
    q = sub.add_parser("quality", help="pose quality table for one or more keypoints files")
    q.add_argument("keypoints_files", nargs="+")
    q.add_argument("--min-vis", type=float, default=0.5)
    for name in ("extract", "render", "run"):
        s = sub.add_parser(name)
        s.add_argument("video")
        s.add_argument("--keypoints", help="keypoints .npz path (default outputs/<name>.keypoints.npz)")
        if name != "render":
            s.add_argument("--model", default=DEFAULT_MODEL)
            s.add_argument("--rotate", type=int, choices=(0, 90, 180, 270), default=0,
                           help="rotate frames clockwise before analysis")
            s.add_argument("--no-preprocess", action="store_true", help="skip underwater color correction")
            s.add_argument("--no-auto-rotate", action="store_true",
                           help="don't also try the frame turned ±90° (faster, much less accurate side-on)")
            s.add_argument("--crop", action="store_true",
                           help="experimental: crop around the tracked swimmer, single-frame mode. "
                                "Scored worse than the default video tracking on SWIM-360 (see docs/m1_pose_quality.md)")
        if name != "extract":
            s.add_argument("--output", help="annotated video path (default outputs/<name>.annotated.mp4)")
            s.add_argument("--min-vis", type=float, default=0.5, help="min landmark visibility for metrics")
    a = p.parse_args()

    if a.cmd == "quality":
        cmd_quality(a)
    elif a.cmd == "clean":
        cmd_clean(a)
    elif a.cmd == "sheet":
        cmd_sheet(a)
    elif a.cmd == "extract":
        cmd_extract(a)
    elif a.cmd == "render":
        cmd_render(a)
    else:
        cmd_render(a, cmd_extract(a))


if __name__ == "__main__":
    main()
