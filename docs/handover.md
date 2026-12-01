# Handover (2026-12-01)

Written when the previous Claude session got too long. Read this, `CLAUDE.md` and `MILESTONES.md` first.

## State of the repo

- Branch `main`, no remote. Last commit `73b79cb` (clean filter + M2 validation).
- **Uncommitted, all working and documented:**
  - M3 breathing: `swimtrack/breath.py`, `swimtrack/breath_eval.py`, `docs/m3_breathing.md`.
  - M4 angle accuracy: `swimtrack/angle_eval.py`, `docs/m4_angles.md`.
  - RTMPose comparison: `swimtrack/rtm.py` and a section in `docs/m1_pose_quality.md`. It's worse than the MediaPipe default on every check.
  - M5 report: `swimtrack/report.py`, the `report` command in `swimtrack/__main__.py`, and neutral colours in `render.py`.
  - Near arm by shoulder depth: `stroke.near_side`. Updated in `docs/m2_stroke_rate.md`.
  - The extract loop is factored into `extract.track_frames`, and `evaluate predict --video` now runs the same code on SWIM-360.
  - Doc updates to `CLAUDE.md`, `MILESTONES.md` and `docs/data_sources.md`.
- **Pending decision (the user's): whether to commit all of the above.** Commit only when the user asks.

## Milestones

| | Status | Key number |
|---|---|---|
| M0, M1 | done | Default pose: VIDEO mode + auto-rotate, 77% visible wrists |
| M2 stroke rate | validated on SWIM-360 | 8/9 swims reported, all within ±4%, 1 withheld |
| M3 breathing | prototype | pattern 4/5, 81% of camera-side breaths found, no side |
| M4 body position | accuracy measured | trunk 3°, hip bend 5°, catch elbow 9.1° (limit is joint placement, not arm choice; see docs/m4_angles.md re-check) |
| M5 report | built | P013 test: 55.1 vs true 55.4 strokes/min; v1 correctly gets no rate |

## Decisions made

- **By the user:** downloads need per-file approval (RTMPose models were approved and fetched). Commit only on request. Never commit footage.
- **By Claude, recorded in the docs:**
  - SWIM-360 is assumed to be 120 fps.
  - The stroke-rate confidence floor is 0.25 (provisional).
  - Glide masking is off for the rhythm estimate.
  - The breathing pattern takes the best-scoring N.
  - No good/bad thresholds without a cited source.

## Useful files (gitignored)

- `outputs/swim360_video_rot_pre_z.npz`: SWIM-360 predictions through the exact extract code, with depth. Use it for all `*_eval` runs.
- `outputs/v1.rot.keypoints.npz`: v1 with the current default. `outputs/v1.keypoints.npz` is stale (pre auto-rotate), and the report warns about it.
- `outputs/swim360_P013.mp4` and its `.report.*`: an end-to-end test clip made from SWIM-360 frames at 12 fps.
- RTMPose ONNX models: `~/.cache/rtmlib/hub/checkpoints/`.

## Nothing running

No background jobs.

## Next steps

1. Commit the uncommitted work, if the user says so.
2. **Blocked on the user:**
   - Side-on underwater freestyle footage: 10 s or more per pass, 1080p, 60 fps if possible, with consent.
   - Hand counts of strokes and breaths on those clips.
   - A non-developer to read a report (M5 "done when").
   - A coach.
3. **Claude can do now:**
   - Cited reference ranges: started 2026-12-01 in `config/reference_ranges.toml` + `docs/reference_ranges.md`. Trunk incline has 2 sources; hip bend and catch elbow have none verified (Payton 2002 full text needed).
   - ~~Fix the elbow arm choice~~ Done 2026-12-01: arm choice is not the bottleneck (correct arm only gains ~0.6°).
   - Calibrate the body angle against the water surface or lane line.
