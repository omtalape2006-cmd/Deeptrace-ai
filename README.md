# DeepTrace AI

DeepTrace AI is a local Python and Streamlit project for experimental media forensics. It classifies still images as **REAL**, **AI_GENERATED**, or **MANIPULATED**. The available video datasets train a binary **REAL / FAKE** detector. The interface supports checkpoint comparison, Grad-CAM, sampled video frames, and HTML and JSON exports.

**Pilot performance:** The selected image checkpoint classified 9 of 18 held-out images correctly. The selected video checkpoint classified 10 of 21 held-out videos correctly and missed all 11 labeled fakes. Use the application for research and demonstrations. Its uncalibrated scores cannot establish authenticity.

## Install and launch

The verified platform is Ubuntu 24.04 with Python 3.12 and CPU Torch 2.5.1. The project declares Python 3.10 or later. On Ubuntu, install `python3-venv`, `libgl1`, and `libglib2.0-0` if missing. A new dependency install requires access to PyPI and the PyTorch CPU wheel index.

```bash
python3 -m venv .venv-review
env -u PYTHONPATH .venv-review/bin/python -m pip install -r requirements.txt
env -u PYTHONPATH .venv-review/bin/python -m pip install --no-build-isolation --no-deps -e .
env -u PYTHONPATH .venv-review/bin/python -m pip check
bash scripts/launch-prototype.sh
```

Open `http://127.0.0.1:8501` and choose **Image Detection** or **Video Forensics**. For the review, upload the [verified test clips](demo/README.md) in Video Forensics. The [review documents](docs/review/README.md) include the backend reference and the current-to-target pipeline plan. `DEEPTRACE_LEGACY_UI=1 bash scripts/launch-prototype.sh` opens the original dashboard. The app loads compatible local weights and never runs training on launch. Restore the local checkpoint artifacts and their matching frozen video bundles when moving this checkout.

## Reproduce the local pilots

Run from the repository root and use fresh output paths. Prepare datasets using the source and annotation commands in the [training guide](docs/TRAINING_GUIDE.md). The paths below refer to the pilot assets in this checkout.

```bash
unset PYTHONPATH
py=.venv-review/bin/python

"$py" scripts/profile_hardware.py
"$py" -m deeptrace.image train --manifest data/image/sid-pilot-manifest/manifest.json --config configs/image-train-cpu.json --output outputs/reproduce-image
"$py" scripts/deeptrace train --dataset outputs/sdfvd2-letterbox-pilot --config configs/train-video-cpu.json --output outputs/reproduce-video

"$py" -m deeptrace.image evaluate --manifest data/image/sid-pilot-manifest/manifest.json --checkpoint outputs/reproduce-image/checkpoints/best.pt --split test --output outputs/reproduce-image-test
"$py" scripts/deeptrace evaluate --dataset outputs/sdfvd2-letterbox-pilot --checkpoint outputs/reproduce-video/checkpoints/best.pt --split test --output outputs/reproduce-video-test
```

Use `--split validation` to compare candidates before running a final test. For inference, replace `input.jpg` and `input.mp4` with local files.

```bash
"$py" -m deeptrace.image predict input.jpg --checkpoint outputs/finalization/image-cached/checkpoints/best.pt --output outputs/new-image-prediction
"$py" scripts/deeptrace predict input.mp4 --checkpoint outputs/finalization/video-frame/checkpoints/best.pt --output outputs/new-video-prediction
env -u PYTHONPATH OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 "$py" -m pytest -q
```

## Repository guide

| Location | Purpose |
|---|---|
| `app.py`, `src/deeptrace/studio.py` | Streamlit entry point and current media analysis UI |
| `src/deeptrace/image/` | Image manifests, preprocessing, EfficientNet training and inference |
| `src/deeptrace/data/` | Video manifests, source and identity grouping, tensor integrity and fixture generation |
| `src/deeptrace/models/`, `pipeline.py` | Reusable video architectures and preprocessing |
| `src/deeptrace/training.py`, `inference.py` | Video training and evaluation, plus checkpoint-based prediction |
| `docs/review/`, `demo/` | Review documentation, demo instructions and exact local review media |
| `configs/`, `scripts/`, `tests/` | Reproducible CPU settings, operational scripts and automated tests |
| `data/`, `outputs/` | Local datasets and generated results, excluded from Git |

[Architecture](docs/ARCHITECTURE.md) · [Training guide](docs/TRAINING_GUIDE.md) · [Datasets and models](docs/DATASETS_AND_MODELS.md) · [Detection pipeline](docs/DETECTION_PIPELINE.md) · [Evaluation](docs/EVALUATION.md) · [Cleanup](docs/PROJECT_CLEANUP.md) · [Project status](PROJECT_STATUS.md)
