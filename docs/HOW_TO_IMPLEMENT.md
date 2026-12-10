# How to Implement and Run DeepTrace AI

This guide provides step-by-step instructions to set up the environment, run the Studio web application, execute the full image and video pipelines via CLI, run tests, and extend the codebase.

---

## 1. Prerequisites and Environment Setup

### System Requirements
* **OS:** Linux (verified on Ubuntu 24.04.5 LTS).
* **Python:** `>=3.10` declared in `pyproject.toml` (verified on Python `3.12.3`).
* **Ubuntu system packages** (install if missing):
  ```bash
  sudo apt-get update && sudo apt-get install -y python3-venv libgl1 libglib2.0-0
  ```
* **Network access:** Required only for initial `pip` installation from PyPI / PyTorch CPU index, downloading `EfficientNet_B0_Weights.IMAGENET1K_V1` on first pretrained run (cached at `~/.cache/torch/hub/checkpoints/efficientnet_b0_rwightman-7f5810bc.pth`), or running `fetch-sid`.

### Create and Verify the Python Environment

Always clear any inherited `PYTHONPATH` when installing or running in `.venv-review` to avoid mixing system packages:

```bash
python3 -m venv .venv-review
env -u PYTHONPATH .venv-review/bin/python -m pip install -r requirements.txt
env -u PYTHONPATH .venv-review/bin/python -m pip install --no-build-isolation --no-deps -e .
env -u PYTHONPATH .venv-review/bin/python -m pip check
```

#### Dependency Specification

| File | Scope |
|---|---|
| `requirements.txt` | Consolidated pinned CPU stack: NumPy `1.26.4`, OpenCV `4.6.0.66`, Torch `2.5.1+cpu`, torchvision `0.20.1+cpu`, Pillow `11.3.0`, Streamlit `1.41.1`, Graphviz `0.20.3`, PyArrow `19.0.1`, pytest `7.4.4`, and runtime pins |
| `pyproject.toml` extras | `.[dev]`, `.[ml]`, `.[ui]`, `.[image]`, `.[browser-test]` (Playwright `1.49.1`) |

> [!NOTE]
> The repository retains `.venv/` (system-site-inheriting Phase 1 environment) alongside `.venv-review/` (isolated CPU review environment). Prefer `.venv-review` for all ML/UI commands.

---

## 2. Profile Hardware and Resource Budgets

Before training on CPU, profile your machine:

```bash
env -u PYTHONPATH .venv-review/bin/python scripts/profile_hardware.py
```

Default CPU configs enforce cooperative safety limits (`src/deeptrace/resources.py`):
* `threads`: `2` (or `4` for `train-video-recall-cpu.json`)
* `workers`: `0` (in-process DataLoader)
* `max_seconds`: `180` (or `420` for recall transfer training)
* `max_train_samples`: `100` (rejects oversized splits instead of silently truncating groups)
* If RAM is tight, reduce `batch_size` first (keep `workers: 0`), or prepare bundles with smaller `image_size` / `frame_count`.

---

## 3. Launch and Use the Web Interface (Streamlit Studio)

### Start the Server

```bash
bash scripts/launch-prototype.sh
```

Or run directly:

```bash
env -u PYTHONPATH .venv-review/bin/python -m streamlit run app.py
```

Open **`http://127.0.0.1:8501`** (`.streamlit/config.toml` binds loopback only, disables telemetry and file watching, and sets a 100 MiB upload limit — restart the server after code edits).

### Environment Variables

| Variable | Purpose |
|---|---|
| `DEEPTRACE_LEGACY_UI=1` | Opens the original 6-section research dashboard (`src/deeptrace/dashboard.py`) instead of Studio |
| `DEEPTRACE_IMAGE_CHECKPOINT=/abs/path/best.pt` | Overrides default discovery under `outputs/image/**/checkpoints/*.pt` |
| `DEEPTRACE_UI_OUTPUT_ROOT=/path/to/dir` | Redirects new UI session outputs away from `outputs/web/` |

### Studio Pages & Workflow
1. **Overview:** View system summary, recent session analyses, and discovered research checkpoints.
2. **Video Forensics:** Upload `.mp4`, `.avi`, `.mov`, `.mkv`, or `.webm` (up to 100 MiB), pick a single checkpoint or **Compare models**, click **Analyze video**, inspect verdict, score bars, per-frame scores, timeline, and Grad-CAM overlays.
3. **Image Detection:** Upload `.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`, or single-frame `.tif`/`.tiff` (up to 20 MiB / 25M pixels), run `EfficientNet-B0`, and inspect original, center crop, heatmap, and overlay.
4. **Multi-Model Detection Lab:** Run multiple compatible checkpoints side-by-side on the same uploaded image or video.
5. **Research & Models:** Inspect registered Image, Video, and Software Fixture checkpoints, parameter counts, preprocessing policies, SHA-256 digests, and any unavailable-checkpoint errors.
6. **Analysis Reports:** Review session history and download self-contained **HTML** or **JSON** reports.

---

## 4. Implement the Image Pipeline (CLI)

The independent 3-class (`0 REAL`, `1 AI_GENERATED`, `2 MANIPULATED`) image CLI runs via `python -m deeptrace.image`. Output directories must be fresh (existing paths are never overwritten).

### Step 1: Acquire or Supply Labeled Images
Download the bounded SID-Set preview subset (30 per class from upstream training rows):

```bash
py=.venv-review/bin/python
env -u PYTHONPATH "$py" -m deeptrace.image fetch-sid --per-class 30 --max-rows 600 --output data/image/my-sid-preview
```

For manual datasets, copy `configs/image-annotations-template.csv` and `configs/image-provenance-template.json`, fill verified annotations/groups (`sample_id,relative_path,label,label_source` + optional `source_group,identity_group,official_split,uncertain`), and set `"labels_verified": true` only after verifying annotations and license terms.

### Step 2: Prepare Frozen Manifest and Grouped Splits

```bash
env -u PYTHONPATH "$py" -m deeptrace.image prepare \
  --annotations data/image/my-sid-preview/annotations.csv \
  --image-root data/image/my-sid-preview \
  --provenance data/image/my-sid-preview/provenance.json \
  --size 224 --resize 256 \
  --output data/image/my-sid-manifest \
  --allow-ungrouped
```
*(Omit `--allow-ungrouped` when real `source_group` / `identity_group` metadata is provided.)*

### Step 3: Benchmark, Train, and Resume

```bash
# Optional 3-step CPU throughput sanity check (weights discarded)
env -u PYTHONPATH "$py" -m deeptrace.image benchmark \
  --manifest data/image/my-sid-manifest/manifest.json \
  --config configs/image-train-cpu.json \
  --steps 3 --output outputs/image/my-benchmark.json

# Train frozen-backbone cached-feature head (or use configs/image-train-finetune-cpu.json)
env -u PYTHONPATH "$py" -m deeptrace.image train \
  --manifest data/image/my-sid-manifest/manifest.json \
  --config configs/image-train-cpu.json \
  --output outputs/image/my-run
```

To **resume** from `last.pt`, copy the config JSON, increase `epochs` while keeping all other fields identical, and write to a **new** output directory:

```bash
env -u PYTHONPATH "$py" -m deeptrace.image train \
  --manifest data/image/my-sid-manifest/manifest.json \
  --config configs/image-resume.json \
  --resume outputs/image/my-run/checkpoints/last.pt \
  --output outputs/image/my-run-resumed
```
*(If moving image files to a new directory, pass `--image-root /new/path` to `train`, `benchmark`, or `evaluate`; hashes are verified against the frozen manifest.)*

### Step 4: Evaluate and Predict

```bash
# Evaluate validation first; open test only after finalizing model selection
env -u PYTHONPATH "$py" -m deeptrace.image evaluate \
  --manifest data/image/my-sid-manifest/manifest.json \
  --checkpoint outputs/image/my-run/checkpoints/best.pt \
  --split test --output outputs/image/my-run-test

# Single-image prediction + Grad-CAM (add --no-gradcam to skip explanation)
env -u PYTHONPATH "$py" -m deeptrace.image predict /path/to/image.jpg \
  --checkpoint outputs/image/my-run/checkpoints/best.pt \
  --output outputs/image/my-prediction
```

---

## 5. Implement the Video Pipeline (CLI)

The video CLI runs via `.venv-review/bin/python scripts/deeptrace` (or `deeptrace` when the editable package bin is on `PATH`).

### Quick Preprocessing & Software Loop
```bash
py=.venv-review/bin/python

# Inspect container metadata without processing
env -u PYTHONPATH "$py" scripts/deeptrace inspect path/to/video.mp4

# Run Phase 1 synthetic preprocessing demo
env -u PYTHONPATH "$py" scripts/deeptrace demo --workspace outputs/my-phase1-demo

# Prepare a single video explicitly (full-frame or face mode)
env -u PYTHONPATH "$py" scripts/deeptrace prepare path/to/video.mp4 --output outputs/my-prep --mode full-frame --frames 16 --size 224

# End-to-end synthetic fixture verification (create fixtures -> prepare -> train -> reload -> evaluate -> predict)
env -u PYTHONPATH "$py" scripts/deeptrace software-check --output outputs/my-software-check --architecture frame_cnn_v1
```

### Step 1: Prepare Video Dataset Bundle
Required CSV header: `video_id,relative_path,dataset,label,label_source,source_group_id,identity_group_id`.

* **Synthetic fixture workflow** (software testing only; requires `--software-test` on downstream commands):
  ```bash
  env -u PYTHONPATH "$py" scripts/deeptrace sample --output outputs/my-fixture-media
  env -u PYTHONPATH "$py" scripts/deeptrace dataset \
    --annotations outputs/my-fixture-media/annotations.csv \
    --video-root outputs/my-fixture-media \
    --provenance outputs/my-fixture-media/provenance.json \
    --config configs/dataset-smoke.json \
    --output outputs/my-fixture-dataset
  ```
* **Research video workflow** (e.g., SDFVD2 or approved FaceForensics++ subset with `labels_verified: true`):
  ```bash
  env -u PYTHONPATH "$py" scripts/deeptrace dataset \
    --annotations data/approved-sample/annotations.csv \
    --video-root data/approved-sample \
    --provenance data/approved-sample/provenance.json \
    --config configs/dataset-research.json \
    --output outputs/approved-dataset
  ```

### Step 2: Train, Compare, and Resume Video Models

```bash
# FrameCNN baseline
env -u PYTHONPATH "$py" scripts/deeptrace train --dataset outputs/sdfvd2-letterbox-pilot --config configs/train-video-cpu.json --output outputs/my-video-frame

# Dense-Swish CNN + Bi-LSTM hybrid
env -u PYTHONPATH "$py" scripts/deeptrace train --dataset outputs/sdfvd2-letterbox-pilot --config configs/train-video-hybrid-cpu.json --output outputs/my-video-hybrid

# Recall-focused EfficientNet transfer video model (4 threads, balanced threshold search)
env -u PYTHONPATH "$py" scripts/deeptrace train --dataset outputs/sdfvd2-letterbox-pilot --config configs/train-video-recall-cpu.json --output outputs/my-video-recall
```

Resume into a fresh output directory with an updated config having a larger `epochs` value:

```bash
env -u PYTHONPATH "$py" scripts/deeptrace train \
  --dataset outputs/sdfvd2-letterbox-pilot \
  --config my-video-resume.json \
  --resume outputs/my-video-frame/checkpoints/last.pt \
  --output outputs/my-video-resumed
```

Compare frame logit vs probability aggregation on validation:

```bash
env -u PYTHONPATH "$py" scripts/compare_video_aggregation.py \
  --dataset outputs/sdfvd2-letterbox-pilot \
  --checkpoint outputs/my-video-frame/checkpoints/best.pt
```

### Step 3: Evaluate, Predict, and Explain

```bash
env -u PYTHONPATH "$py" scripts/deeptrace evaluate \
  --dataset outputs/sdfvd2-letterbox-pilot \
  --checkpoint outputs/my-video-frame/checkpoints/best.pt \
  --split test --output outputs/my-video-test

env -u PYTHONPATH "$py" scripts/deeptrace predict path/to/video.mp4 \
  --checkpoint outputs/my-video-frame/checkpoints/best.pt \
  --output outputs/my-video-predict

env -u PYTHONPATH "$py" scripts/deeptrace explain path/to/video.mp4 \
  --checkpoint outputs/my-video-frame/checkpoints/best.pt \
  --output outputs/my-video-explain
```
*(Add `--software-test` when running against synthetic fixture datasets/checkpoints.)*

### Step 4: Promote Preferred Checkpoints in Studio
To set a newly trained checkpoint as preferred in Studio:
1. Ensure the run directory contains valid `summary.json`, `config.json`, and `checkpoints/best.pt`, and its `bundle_id` exists in a local verified bundle under `data/` or `outputs/`.
2. For images, place runs under `outputs/image/<run>/` (or pass `DEEPTRACE_IMAGE_CHECKPOINT`).
3. Update `configs/inference-defaults.json` with the new relative path, SHA-256 digest, and an honest `evaluation_note`.

---

## 6. Automated Testing and Browser Verification

### Unit & Integration Test Suite
```bash
env -u PYTHONPATH OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv-review/bin/python -m pytest -q
env -u PYTHONPATH .venv-review/bin/python -m compileall -q app.py src tests
```

### Live Chrome / Playwright Verification
Install optional browser test dependency (`pip install --no-build-isolation -e '.[browser-test]'`), then run:

```bash
# Default Studio UI check (uploads image + video, checks Grad-CAM, comparison, exports)
env -u PYTHONPATH .venv-review/bin/python scripts/verify-studio-browser.py \
  --image data/image/sid-preview-pilot/images/full_synthetic_063970.jpg \
  --video demo/videos/fake_vs36.avi \
  --output outputs/studio-check

# Legacy dashboard checks (launches with DEEPTRACE_LEGACY_UI=1)
env -u PYTHONPATH .venv-review/bin/python scripts/verify-image-browser.py \
  --image data/image/sid-preview-pilot/images/full_synthetic_063970.jpg \
  --output outputs/image-legacy-check
env -u PYTHONPATH .venv-review/bin/python scripts/verify-prototype-browser.py
```

---

## 7. Extending the Codebase

* **Adding a new video architecture:**
  1. Subclass `nn.Module` (or `FrameCNN` if frame-logit averaged) in `src/deeptrace/models/<name>.py`, accepting `(frames [B,T,3,H,W], mask [B,T]) -> logits [B]` and exposing `@property def cam_layer` for Grad-CAM.
  2. Register the architecture string in `ARCHITECTURES` inside `src/deeptrace/models/__init__.py`.
  3. Add its display name and description to `MODELS` in `src/deeptrace/studio_analysis.py` so Studio discovers and renders it automatically.
  4. Add shape, mask-invariance, gradient, and Grad-CAM tests in `tests/`.
* **Adding a new dataset:** Always ingest via `deeptrace dataset` (video) or `python -m deeptrace.image prepare` (image) so source/identity groups, duplicate hashes, provenance metadata, and preprocessing policies are frozen into an immutable bundle/manifest before training.
