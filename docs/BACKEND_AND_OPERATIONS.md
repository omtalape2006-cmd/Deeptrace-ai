# Backend, Logic, Operations, and UI Reference

This document details DeepTrace AI's software architecture, backend module responsibilities, preprocessing and tensor contracts, Grad-CAM explainability, Streamlit UI workflows, storage layout, future deployment boundaries, and known operational caveats.

---

## 1. System Architecture

DeepTrace AI is a local Python package. `app.py` launches the Streamlit **Studio** (`studio.py`) by default—or the legacy research dashboard (`dashboard.py`) when `DEEPTRACE_LEGACY_UI=1`—in the same process as media validation, preprocessing, inference, Grad-CAM generation, and report assembly. CLI tools invoke the exact same core modules. There is currently no separate REST microservice, relational database, message queue, or authentication layer.

```mermaid
flowchart LR
    A[Annotations and source media] --> B[Frozen grouped manifest or video bundle]
    B --> C[Image or video trainer]
    C --> D[Validation and best.pt]
    C --> E[last.pt with optimizer and RNG state]
    F[Local upload or CLI path] --> G[Checkpoint-specific preprocessing]
    D --> G
    G --> H[Image or video inference]
    H --> I[Prediction and Grad-CAM]
    I --> J[Studio or CLI report]
```

* Image and video backends keep separate preprocessing, label spaces, and summary filenames (`image_summary.json` vs. `summary.json`) so image runs never enter the video checkpoint registry.
* Model input dimensions, mode (`full-frame` vs. `face`), and limits are stored inside dataset manifests/bundles and embedded inside every saved checkpoint.
* Training JSON configs independently control architecture selection and optimization hyperparameters.

---

## 2. Backend Module & API Reference

| Module | Primary Entry Points & Responsibilities |
|---|---|
| `app.py` | Resolves `PROJECT_ROOT`, prepends `src/` to `sys.path`, routes to `studio.main` (or `dashboard.main` if `DEEPTRACE_LEGACY_UI=1`). |
| `src/deeptrace/studio.py` | 6-page Studio UI (*Overview*, *Video Forensics*, *Image Detection*, *Multi-Model Detection Lab*, *Research & Models*, *Analysis Reports*), upload previews, single/multi-model execution, timeline slider, and downloads (`studio.css`). |
| `src/deeptrace/studio_analysis.py` | Discovers compatible Video and Image checkpoints (`catalog`), enforces SHA-256 verification and `configs/inference-defaults.json` preference sorting, dispatches `run_model`, and builds HTML/JSON exports. |
| `src/deeptrace/dashboard.py` | Legacy 6-page research dashboard (*Overview*, *Video Analysis*, *Extracted Frames*, *CNN Model*, *Research Architecture*, *Implementation Status*) plus conditional Image Detection sidebar routing. Reads `implementation_status.json`. |
| `src/deeptrace/prototype.py` | Streams uploads (`save_upload`), manages UUID-isolated workspaces (`new_workspace`), extracts first-frame preview, discovers verified `research_bundles` and `checkpoint_catalog`, runs `approved_checkpoint`, executes `run_research_model` / `run_fixture_model`, and writes `analysis_report.{html,json,md}`. |
| `src/deeptrace/pipeline.py` | `Config`, `PipelineError`, `inspect_video`, `sample_indices`, Haar cascade loader (`load_face_detector`), overlap tracking (`select_face`), letterboxing, partial-decode retry, and `preprocess`. |
| `src/deeptrace/data/` | `manifest.py` (CSV/provenance validation, bundle hashing, `load_bundle`), `splits.py` (connected components over source/identity/byte-duplicates, seeded 60/20/20 split), `dataset.py` (lazy integrity-checked `VideoDataset`), `sample.py` (geometric control/modified fixtures). |
| `src/deeptrace/models/` | `__init__.py` (`ARCHITECTURES` registry & `build_model`), `baseline.py` (`FrameCNN`), `hybrid.py` (`DenseSwishBiLSTM`), `mesonet.py` (`Meso4`), `texture.py` (`TextureCNN`), `transfer_video.py` (`TransferVideoCNN`). |
| `src/deeptrace/training.py` | `TrainConfig`, `configure`, `authorize_kind`, `load_checkpoint`, `train_baseline` (trains all registered video models, feature caching for transfer models, resume from `last.pt`), `evaluate_baseline`. |
| `src/deeptrace/inference.py` | `predict_video` — loads compatible checkpoint, runs checkpoint-exact preprocessing, computes `sigmoid(logit)`, runs best-effort Grad-CAM, and emits `prediction.json` + per-frame scores for `FrameCNN`. |
| `src/deeptrace/explain.py` | `grad_cam` and `explain_prepared` — hooks `model.cam_layer`, targets video-level fake logit, computes normalized heatmaps, and saves up to 8 evenly spaced JET overlays + `explanation.json`. |
| `src/deeptrace/resources.py` | Validates shared CPU thread, worker (`0`), sample-cap (`max_train_samples`), time budget (`max_seconds`), and checkpoint file-size limits. |
| `src/deeptrace/metrics.py` | `binary_metrics` (accuracy, precision/recall/F1, confusion matrix, tie-aware ROC-AUC, `null` for undefined divisions) and `select_binary_threshold` (balanced accuracy / recall search). |
| `src/deeptrace/common.py`, `report.py`, `demo.py` | SHA-256 `file_hash`, `prepared_manifest_digest` (excluding elapsed time), atomic JSON writes, Phase 1 standalone `report.html`, and synthetic demo AVI generator. |
| `src/deeptrace/software_check.py`, `cli.py` | Full synthetic round-trip verification (`software-check`) and unified video CLI (`inspect`, `prepare`, `demo`, `sample`, `dataset`, `train`, `evaluate`, `predict`, `explain`, `software-check`). |
| `src/deeptrace/image/` | Independent 3-class image package: `acquire.py` (`fetch-sid`), `preprocessing.py` (safe decode, EXIF, RGB, bicubic resize + center crop, ImageNet norm), `data.py` (SHA-256 + pixel hash + 63-bit DCT `phash` grouping & manifests), `model.py` (EfficientNet-B0 builder & strict loader), `training.py` (`train`, `evaluate`, `benchmark`, resume), `inference.py` (`predict`, `grad_cam`), `dashboard.py`, `__main__.py`. |

---

## 3. Preprocessing, Tensor, and Inference Pipelines

### Video Upload & Inference Flow
1. **Validation & Metadata:** `save_upload` strips directory paths, streams in 1 MiB chunks, and enforces byte limits. `inspect_video` checks decoder access, positive finite metadata, file size (default `100 MiB`), duration (`300 s`), decoded frames (`18,000`), pixel count (`8,294,400`), and first-frame decode.
2. **Chronological Sampling:** `sample_indices` computes unique `linspace` indices over advertised frames (never duplicating frames on short clips). Decoding runs sequentially to the final selected frame. If decoding ends early after reading some frames, `preprocess` resamples the readable prefix once and attaches a partial-content warning.
3. **Mode Policy (`full-frame` vs. `face`):**
   * **Full-frame:** Preserves aspect ratio by resizing and black-letterboxing to square `image_size × image_size`.
   * **Face mode:** Runs OpenCV's Haar frontal-face cascade (downscaling large frames to max dimension 640 for detection), picks the largest face in the first valid frame, tracks subsequent frames requiring bounding-box IoU `>= 0.1` against the prior box, and applies a `0.15` crop margin. Failed frames are excluded as `no_face` or `track_lost`; clips below `min_valid_frames` fail explicitly without falling back to full-frame.
4. **Tensor & Mask Contract:**
   * `frames`: `float32` tensor `[B, T, 3, H, W]` in RGB `[0, 1]` (zero-padded where unused).
   * `mask`: boolean `[B, T]` (`True` for valid frames, `False` for padding). Padded positions are masked out before CNN/LSTM execution; empty sequences are rejected.
   * Saved `sequence.npz` stores `frames`, `mask`, `length`, `frame_indices`, and nominal `timestamps` (`frame_index / nominal_fps`; VFR presentation timestamps are not supported).
5. **Prediction:** Studio passes the uploaded file to `predict_video`, which creates a fresh inference workspace and preprocesses the video using the **checkpoint's saved policy** (`frame_count`, `image_size`, `mode`, `min_valid_frames`). `sigmoid(video_logit)` is compared against the checkpoint's stored `threshold` (`0.5` by default; `0.4846` for `frame-42`).

### Image Upload & Inference Flow
1. **Validation & Safe Decode:** `image_bytes` and `load_image` enforce `20 MiB` and `25,000,000` pixels, decode JPEG/PNG/WebP/BMP/single-frame TIFF, reject animated/multipage files, apply EXIF orientation transpose, composite transparency onto white, and convert to RGB.
2. **Transform (`model_view` & `preprocess`):** Bicubic resize of the shorter side to `256` (bounded for extreme aspect ratios), `224 × 224` center crop, float32 CHW `/ 255`, and ImageNet normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).
3. **Prediction:** EfficientNet-B0 produces 3 logits in fixed order `[REAL, AI_GENERATED, MANIPULATED]`. Softmax determines class probabilities and argmax label. Result state is keyed to image bytes + checkpoint SHA-256.

---

## 4. Grad-CAM Explainability

* **Video (`src/deeptrace/explain.py`):** Hooks `model.cam_layer` (`FrameCNN.encoder[5]`, `DenseSwishBiLSTM.encoder` final SiLU, `Meso4.conv4`, `TextureCNN.encoder[-1]`, `TransferVideoCNN.encoder[7]`). Backpropagates the **video-level fake logit** (even when the verdict is `REAL`), applies ReLU to positive weighted activations, upsamples, normalizes, and blends an OpenCV JET heatmap (`alpha=0.45`) onto up to 8 evenly spaced valid frames. Relative frame importance sums absolute weighted activations (not a frame probability).
* **Image (`src/deeptrace/image/inference.py`):** Hooks `model.features[-1]`, targets the predicted class logit (enabling input gradients even when the backbone is frozen), upsamples to the center crop, and blends (`alpha=0.40`). Heatmaps align to the **224×224 model crop**, not uncropped original image coordinates. Zero/black maps are valid if no positive activation survives ReLU.
* **Interpretation limit:** Grad-CAM indicates gradient sensitivity for the current weights (including spurious cues); it does not prove forgery localization, causal manipulation, or temporal reasoning.

---

## 5. Checkpoint Security, Storage, and Exports

* **Checkpoint Validation:** Loaders use `torch.load(..., weights_only=True)` and strict `state_dict` checks, enforce size limits (≤64 MiB video, ≤150 MiB image), verify `summary.json` / `config.json` SHA-256 and `kind` (`research` vs. `synthetic_software_test`), and require a matching verified `bundle_id` in `data/` or `outputs/` for research video checkpoints. Arbitrary checkpoint uploads are never accepted in the UI.
* **Synthetic Guard:** Synthetic fixture checkpoints (`kind="synthetic_software_test"`) are blocked from normal `train`/`evaluate`/`predict`/`explain` CLI calls and from Studio's Research inference selectors unless `--software-test` is explicitly supplied.
* **Session Storage (`outputs/web/<session-id>/`):**
  * Studio creates `inference-<uuid>/model-<k>/` containing `frames/`, `sequence.npz`, `manifest.json`, `prediction.json`, `explain/`, and `report.html`.
  * Legacy Dashboard creates `upload-<uuid>/`, `analysis-<uuid>/`, and separate `fixture-<uuid>/` workspaces.
  * Studio exports self-contained HTML reports (base64-embedded PNGs) and structured JSON via **Analysis Reports**.

---

## 6. Target Backend Evolution (Future Deployment)

If DeepTrace AI moves from local academic demonstration to multi-user/remote deployment, preserve the current Python inference boundaries and build in order:
1. **Data Quality First:** Acquire an authorized, identity-grouped corpus with generator/manipulation metadata and an untouched external test set.
2. **Credible Baseline & Metrics:** Report fake recall at fixed FPR, balanced accuracy, PR-AUC, ROC-AUC, and intervals on development splits.
3. **Generalization:** Compare sampling rates, face vs. full-frame crops, augmentation, and temporal models on independent identities.
4. **Calibration & 3-Class Video:** Calibrate scores, add uncertainty abstention, test compression/blur/noise robustness, and add 3-class video labels (`REAL` / `AI_GENERATED` / `MANIPULATED`).
5. **Service Layer (Optional):** Wrap `predict_video` / `image.inference.predict` behind a REST API + worker queue + SQLite/server DB (storing job IDs, model digests, thresholds, retention policies) + access-controlled object storage.
6. **Maintenance:** Automated regression gates and versioned rollback.

---

## 7. Troubleshooting & Known Operational Caveats

| Issue / Caveat | Details |
|---|---|
| **Meso4 incomplete bundle** | `outputs/trained-meso4` passes `load_bundle` metadata checks because `load_bundle` verifies metadata hashes rather than checking all `.npz` files; its 6 sequences in `data/research-mesonet/` are missing, so training cannot be reproduced. |
| **Legacy `dashboard.py` label fallback** | In the legacy dashboard (`DEEPTRACE_LEGACY_UI=1`), `cnn_model` reads `entry['config'].get('architecture', 'meso4')`, whereas SDFVD2 runs store `architecture` inside `training_config`, causing misleading `meso4` display suffixes (inference itself uses the strict checkpoint architecture). Studio (`studio_analysis.py`) reads `checkpoint["architecture"]` directly and does not have this bug. |
| **Legacy `dashboard.py` gallery vs. inference mismatch** | Legacy dashboard keeps the exploratory `workspace/prepared` gallery while `run_research_model` reruns preprocessing per checkpoint in a child folder. Studio avoids this by showing each model's own sampled timeline. |
| **Duplicate video Grad-CAM in legacy service** | `training.predict_video` computes Grad-CAM by default, and `prototype.run_research_model` calls `add_explanation` again. |
| **Resize policy versioning** | Video checkpoints store `image_size` and `mode` without a separate resize-policy version string distinguishing historical direct resize vs. current letterboxing. |
| **Stale `implementation_status.json`** | `implementation_status.json` (read only by legacy `dashboard.py`) still reflects the 2026-10-09 snapshot prior to Studio, image detection, hybrid, and Grad-CAM implementations. |
| **Video playback in browser** | Browser `<video>` elements may not play MJPG `.avi` clips natively; first-frame previews, sampled timelines, and inference still work normally. |
| **Port 8501 occupied / `output_exists`** | Launch on another port with `--server.port 8502`. Always supply a fresh `--output` directory for CLI commands. |
| **PyArrow / NumPy mismatch** | Install from `requirements.txt` (`pyarrow==19.0.1`, `numpy==1.26.4`) to avoid NumPy 2.x ABI errors. |
