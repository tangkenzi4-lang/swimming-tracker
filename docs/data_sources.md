# External data sources

Researched 2026-11-05. Approve each download by name.

## Downloaded

| Dataset | Local path (gitignored) | What |
|---|---|---|
| SWIM-360, freestyle only | `data/swim360/` | 4,036 frames, 4,031 of them labeled (5 label files are empty upstream). 10 swimmers. Labels: `data/swim360/data/P*/Under Water/freestyle/annotations/`. Frames: `data/swim360/frames/` as **1920×1080 JPEGs (1.9 GB)**, shrunk from the 4K PNGs (about 29 GB), which were deleted. Load with `swimtrack.swim360.load_frames()`. |

Re-download from scratch, without running the dataset's own scripts:

```bash
git clone --depth 1 --filter=blob:none --no-checkout https://github.com/UM-SWIM-360/swim-360-dynamic-cv-dataset.git data/swim360
cd data/swim360 && git sparse-checkout set --no-cone '/LICENSE' '/README.md' '/dataset_config.yaml' '/data/*/*/freestyle/**' && git checkout main && cd ../..
HF_HUB_DISABLE_XET=1 venv/bin/python -c "from huggingface_hub import snapshot_download as s; s('UM-SWIM-360/swim-360-dynamic-cv-dataset', repo_type='dataset', allow_patterns=['blurred_images/*/*/freestyle/**'], local_dir='data/swim360/images')"
venv/bin/python -m swimtrack.swim360   # PNG -> 1920px JPEG, deletes each PNG after verifying
```

- **Download notes:** `HF_HUB_DISABLE_XET=1` is required. Without it, the Xet transfer fails with a 401 partway through, and `snapshot_download` doesn't raise an error.
- **Disk space:** the 4K PNGs average about 7 MB each, so download in batches if disk is tight. Shrinking runs at about 6 frames/s.
- **Label caveats:** 43% of keypoints are flagged occluded (placed by the annotator but not visible), and every label is marked "not a CVAT keyframe", which may mean some are interpolated.

Annotation format: one JSON file per frame, in COCO-17 keypoint order (nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles, each with a left and right). Each keypoint has a flag: 2 = visible, 1 = labeled but occluded. The `metadata.json` in each swimmer folder gives `frame_step: 10` and the image size (3840×2160).

### Models

| Model | Local path (outside the repo) | What |
|---|---|---|
| RTMPose-m body7 256×192 + YOLOX-m HumanArt person detector (rtmlib "balanced") | `~/.cache/rtmlib/hub/checkpoints/*.onnx` | ONNX exports from OpenMMLab (MMPose, Apache-2.0), downloaded 2026-11-06. 51 MB + 94 MB zips, which contain only ONNX weights and config JSON. Used by `swimtrack/rtm.py`. |

`pip install rtmlib onnxruntime`, then fetch the zips with curl. rtmlib's own downloader fails with an SSL certificate error on this python.org Python. rtmlib unpacks the zips on first use.

```bash
cd ~/.cache/rtmlib/hub/checkpoints
curl -sSfLO https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/yolox_m_8xb8-300e_humanart-c2c7a14a.zip
curl -sSfLO https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.zip
```

## Recommended

### 1. SWIM-360 Dynamic CV dataset ⭐ best fit
- **What:** real swimmers filmed **underwater only**, with **hand-labeled COCO-17 keypoints**. 18,434 frames, 46 sequences, 23 swimmers, all four strokes. Frames are UHD (3840×2160), and faces are blurred.
- **Freestyle portion:** 4,036 frames across 12 sequences from 9 swimmers. Folder names include `SWIM1`, `SWIM2`, and `TURN` phases. Some folder names say `SIDE_UNDERWATER`, so at least some sequences are side-on. The camera position isn't otherwise documented ("dynamic lane camera").
- **Sampling:** every 10th frame of each source video. The source frame rate isn't stated. Stroke timing suggests about 120 fps, and one stroke spans 12–15 labeled frames, which is close enough for stroke-rate timing (see `docs/m2_stroke_rate.md`).
- **License:** **Apache-2.0** on both the GitHub repo and the Hugging Face dataset card. It's not gated. The README asks you to cite Camilleri et al. 2026 (a BibTeX entry is in the repo).
- **Size:** about 14.9 GB for everything, roughly **3.3 GB for freestyle only** (estimated from the frame count).
- **Get it:** annotations are at [github.com/UM-SWIM-360/swim-360-dynamic-cv-dataset](https://github.com/UM-SWIM-360/swim-360-dynamic-cv-dataset). Images are on Hugging Face as [`UM-SWIM-360/swim-360-dynamic-cv-dataset`](https://huggingface.co/datasets/UM-SWIM-360/swim-360-dynamic-cv-dataset).
- **Use for:**
  - **M1, properly done.** Measure MediaPipe's accuracy against real ground truth (PCK/OKS) instead of eyeballing it.
  - Fine-tuning a pose model on underwater swimmers later.
- **Caveats:** the repo is new (June 2026) with no stars yet. The frames are sampled, not continuous video. The swimmers are probably competitive level, so this isn't elite reference data.

## Maybe later

### 2. SwimXYZ (synthetic)
- **What:** computer-generated swimmers with exact 2D/3D joints. 3.4M frames, 240 motion sequences in SMPL format.
- **License:** **CC BY 4.0**.
- **Problem:** the freestyle videos are **front and aerial views only, not side-on**, and they're large: 40.3 GB + 36.0 GB.
- **Smaller parts:** `smpl_swimming_motions.zip` (0.1 GB) holds 3D motion sequences that could be rendered from a side view ourselves later. `Freestyle_labels.zip` is 1.7 GB.
- **Get it:** Zenodo [annotations](https://zenodo.org/record/8399376), [freestyle part 1](https://zenodo.org/records/8402009), [freestyle part 2](https://zenodo.org/records/8402031).
- **Use for:** probably the 0.1 GB motion file only, as a source of clean "textbook" stroke trajectories.

### 3. KadyT/Swimmer: a side-view swimmer pose model (not data)
- **What:** YOLO11-pose fine-tuned on 28,000 side-view swimming images (all strokes). It outputs 7 keypoints: head, shoulder, elbow, wrist, hip, knee, ankle.
- **License:** the model card says MIT. But it runs on Ultralytics, which is **AGPL-3.0**: hosting an app that uses it publicly would require open-sourcing the app, or buying an Ultralytics license.
- **Size:** `best.pt` is 118 MB.
- **⚠️ Caution:**
  - **Safety:** `.pt` files are Python pickles and can run code when loaded. The author is unknown, it has 0 downloads, and the training data isn't published. Only load it in a sandbox (e.g. Colab), never in this venv.
  - **Fewer keypoints:** 7 points, with no left/right distinction, so it can't tell which arm is which.
- **Use for:** a head-to-head comparison against MediaPipe on `v1`, if we want a second opinion.
- **Get it:** [huggingface.co/KadyT/Swimmer](https://huggingface.co/KadyT/Swimmer)

## Not useful

- **Wikimedia Commons, [Videos of swimming](https://commons.wikimedia.org/wiki/Category:Videos_of_swimming):** mostly historical Dutch newsreels of races and military swim demonstrations. Nothing is side-on underwater freestyle.
- **Free stock sites (Mixkit, Coverr, Uppbeat):** they have short cinematic swimming clips under their own free licenses. I found no confirmed side-on underwater freestyle clip, and slow-motion cinematic footage is a poor fit for timing metrics anyway. Not worth chasing.
- **Getty and other paid stock:** they have exactly the right shots (e.g. "side view following a professional swimmer"), but they're licensed per clip.

## Still the best source
Your own footage of consenting swimmers. See "What footage to collect" in `docs/m1_pose_quality.md`.
