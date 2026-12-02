"""CLI: python -m swimtrack {report,extract,render,run,clean,quality,sheet} ...

    report   video -> outputs/<name>.report.md + outputs/<name>.report.mp4
             (extracts keypoints first if outputs/<name>.keypoints.npz is missing)
    extract  video -> outputs/<name>.keypoints.npz
    render   keypoints + video -> outputs/<name>.annotated.mp4 (skeleton only)
    run      extract + render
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


def _tilt(video: str, kp: Keypoints, kp_path: str):
    """Per-frame local horizontal (horizon.estimate_video), cached next to the keypoints."""
    import numpy as np
    from .horizon import estimate_video
    path = Path(kp_path).with_name(Path(kp_path).name.replace(".keypoints.npz", "") + ".horizon.npz")
    if path.exists() and path.stat().st_mtime >= Path(kp_path).stat().st_mtime:
        h = dict(np.load(path))
        if len(h["tilt"]) == len(kp.detected):
            print(f"Using camera-tilt estimate {path}")
            return h["tilt"]
    print("Estimating camera tilt from the pool's lines...")
    h = estimate_video(video, kp)
    np.savez(path, **h)
    usable = np.isfinite(h["raw"]).mean() if len(h["raw"]) else 0
    print(f"Saved {path} (frames with a line fit: {usable:.0%}; "
          + (f"median tilt {np.nanmedian(h['tilt']):+.1f}°)" if np.isfinite(h["tilt"]).any() else "no usable lines)"))
    return h["tilt"]


def cmd_report(a) -> None:
    from .report import analyze, render_report, summary
    kp_path = a.keypoints or _default(a.video, "keypoints.npz")
    if Path(kp_path).exists():
        kp = Keypoints.load(kp_path)
        print(f"Using keypoints {kp_path}")
        if not kp.auto_rotate or kp.crop:
            print("Warning: these keypoints weren't made with the current default (video tracking + auto-rotate). "
                  "Delete the file or pass --keypoints to re-extract for the validated accuracy.")
    else:
        a.rotate, a.no_preprocess, a.no_auto_rotate, a.crop = 0, False, False, False
        a.keypoints = kp_path
        kp = cmd_extract(a)
    tilt = None if a.no_tilt_correction else _tilt(a.video, kp, kp_path)
    an = analyze(kp, tilt)
    md = a.output or _default(a.video, "report.md")
    Path(md).write_text(summary(an, Path(a.video).name))
    print(Path(md).read_text())
    print(f"Saved summary to {md}")
    if not a.no_video:
        mp4 = md.removesuffix(".md") + ".mp4"
        render_report(an, a.video, mp4)
        print(f"Saved video to {mp4}")


def cmd_sheet(a) -> None:
    from .sheet import contact_sheet
    kp_path = a.keypoints or _default(a.video, "keypoints.npz")
    out = a.output or _default(a.video, "sheet.jpg")
    idxs = contact_sheet(Keypoints.load(kp_path), a.video, out, n=a.n)
    print(f"Saved contact sheet ({len(idxs)} frames) to {out}")


def main() -> None:
    p = argparse.ArgumentParser(prog="swimtrack")
    sub = p.add_subparsers(dest="cmd", required=True)
    rp = sub.add_parser("report", help="stroke rate, breathing and body position: summary + annotated video")
    rp.add_argument("video")
    rp.add_argument("--keypoints", help="default outputs/<name>.keypoints.npz (extracted if missing)")
    rp.add_argument("--model", default=DEFAULT_MODEL)
    rp.add_argument("--output", help="summary path (default outputs/<name>.report.md; video goes next to it)")
    rp.add_argument("--no-video", action="store_true")
    rp.add_argument("--no-tilt-correction", action="store_true",
                    help="measure the body angle against the video frame instead of the pool's lines")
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

    if a.cmd == "report":
        cmd_report(a)
    elif a.cmd == "quality":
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
