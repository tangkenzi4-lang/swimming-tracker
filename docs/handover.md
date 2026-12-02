# Handover (2026-12-01)

Written when the previous Claude session got too long. Read this, `CLAUDE.md` and `MILESTONES.md` first.

## State of the repo

- Branch `main`, pushed to the private GitHub repo `tangkenzi4-lang/swimming-tracker` (remote `origin`, SSH) on 2026-12-01. Commits from the second session (2026-12-01):
  - `9fb52c5`: M3 breathing, M4 angle accuracy, M5 report, RTMPose comparison, near arm by shoulder depth, shared `extract.track_frames`.
  - `881dfe5`: catch-elbow re-check. Arm choice is **not** the bottleneck: the physically correct arm gives 8.5° median vs 9.1° by visibility. The old 4.9° "oracle" was an artifact. `angle_eval` now scores against the camera-side arm. See `docs/m4_angles.md`.
  - `c4c5e3e`: `config/reference_ranges.toml` + `docs/reference_ranges.md`. Trunk incline has 2 cited sources (about 10° competitive, about 15–16° non-expert); descriptive only, not used by the report.
- Third session (2026-12-01), committed on the user's request as "Add camera-tilt correction for trunk angle and forearm pitch check":
  - camera-tilt correction: `swimtrack/horizon.py`, `horizon_eval.py`, changes to `report.py` and `__main__.py`;
  - forearm pitch check: `angle_eval.py --forearm`;
  - reading notes in `docs/reference_ranges.md`: the body-roll review (Psycharakis & Sanders 2010), plus the Vanderbilt and CT Yeh articles (checked, not used);
  - doc updates in `CLAUDE.md`, `MILESTONES.md`, `docs/m4_angles.md` and this handover.
- Still to get: the Payton, Baltzopoulos & Bartlett 2002 full text (the user is finding it; also Payton 1999, J Sports Sci 17:689–696), for hip-bend and catch-elbow reference values.
- M3 breathing re-run on the current predictions: 25/31 camera-side breaths found (81%), pattern 4/5.

## Milestones

| | Status | Key number |
|---|---|---|
| M0, M1 | done | Default pose: VIDEO mode + auto-rotate, 77% visible wrists |
| M2 stroke rate | validated on SWIM-360 | 8/9 swims reported, all within ±4%, 1 withheld |
| M3 breathing | prototype | pattern 4/5, 81% of camera-side breaths found, no side |
| M4 body position | accuracy measured | trunk 3°, hip bend 5°, catch elbow 9.1° (limit is joint placement, not arm choice; see docs/m4_angles.md re-check) |
| M5 report | built | P013 test: 55.1 vs true 55.4 strokes/min; v1 correctly gets no rate |

## Decisions made

- **By the user:** commit each step only on request. Downloads need per-file approval (RTMPose models were approved and fetched). Commit only on request. Never commit footage.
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

1. (Done) The M3–M5 work, elbow re-check and reference ranges are committed.
2. **Blocked on the user:**
   - Side-on underwater freestyle footage: 10 s or more per pass, 1080p, 60 fps if possible, with consent.
   - Hand counts of strokes and breaths on those clips.
   - A non-developer to read a report (M5 "done when").
   - A coach.
   - One clip filmed with the camera levelled (spirit level or phone level app), to measure the tilt correction's absolute accuracy.
3. **Claude can do now:**
   - Cited reference ranges: started 2026-12-01 in `config/reference_ranges.toml` + `docs/reference_ranges.md`. Trunk incline has 2 sources; hip bend and catch elbow have none verified (Payton 2002 full text needed).
   - ~~Fix the elbow arm choice~~ Done 2026-12-01: arm choice is not the bottleneck (correct arm only gains ~0.6°).
   - Forearm pitch (early vertical forearm), 2026-12-01, committed: `angle_eval --forearm`. Late-catch per-swim median within ~4° on most SWIM-360 swims, 22° off on one; chosen on the same data. Not in `report`. See `docs/m4_angles.md`.
   - ~~Calibrate the body angle against the water surface or lane line~~ Done 2026-12-01 (third session, committed): `swimtrack/horizon.py` + `horizon_eval.py`, wired into `report`; see `docs/m4_angles.md`. Next for it: compare the per-pass median trunk angle with the cited values only at the papers' instants (end of insweep / hand entry), not over all frames.
