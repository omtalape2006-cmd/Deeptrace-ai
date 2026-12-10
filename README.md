# DeepTrace AI

DeepTrace AI is a local Python and Streamlit application for experimental media forensics. It classifies still images into **REAL**, **AI_GENERATED**, or **MANIPULATED**, and trains/evaluates binary **REAL / FAKE** detectors on video datasets. The Studio interface supports checkpoint selection, multi-model comparison, Grad-CAM overlays, sampled video frame timelines, and self-contained HTML and JSON report exports.

> [!WARNING]
> **Pilot performance & research disclaimer:** Use this application for research, code verification, and academic demonstrations only. Its scores are uncalibrated and cannot establish media authenticity or forensic proof.
> - **Selected Image checkpoint** (`outputs/finalization/image-cached/checkpoints/best.pt`): classified **9 of 18** held-out pilot images correctly (50.0% accuracy, 0.493 macro F1). Source/identity grouping metadata was unavailable.
> - **Selected Video checkpoint** (`outputs/finalization/video-frame/checkpoints/best.pt`): classified **10 of 21** held-out pilot videos correctly and **missed all 11 labeled fakes** (0% fake recall).
> - **Recall-focused experimental checkpoint** (`outputs/video-retraining/frame-42/checkpoints/best.pt`): selectable in Video Forensics as **Frame CNN · frame-42**; caught **3 of 11** fakes and falsely flagged **6 of 10** real videos on the saved holdout. The existing default was retained.

---

## Documentation Map

All project documentation is consolidated into six Markdown files:

| Document | Scope |
|---|---|
| [`README.md`](README.md) | Project overview, quickstart, demo walkthrough, repository layout, and current status |
| [`docs/HOW_TO_IMPLEMENT.md`](docs/HOW_TO_IMPLEMENT.md) | End-to-end guide to install, configure, prepare data, train, evaluate, run UI/CLI, test, and extend the project |
| [`docs/BACKEND_AND_OPERATIONS.md`](docs/BACKEND_AND_OPERATIONS.md) | Software architecture, module/API reference, preprocessing & tensor contracts, Grad-CAM, UI workflows, storage, and troubleshooting |
| [`docs/MODELS_AND_DATASETS.md`](docs/MODELS_AND_DATASETS.md) | All 6 model architectures, checkpoints, local datasets/bundles, candidate datasets, annotation schemas, and integrity policies |
| [`docs/TRAINING_AND_EVALUATION.md`](docs/TRAINING_AND_EVALUATION.md) | Hardware budgets, config reference, training/resume methodology, and all measured validation, test, and verification results |
| [`docs/RESEARCH_AND_HISTORY.md`](docs/RESEARCH_AND_HISTORY.md) | Base-paper reference, literature review, research master plan, six-phase roadmap, engineering decisions, cleanup log, and viva Q&A |

---

## Quick Start

The verified platform is **Ubuntu 24.04** with **Python 3.12** and **CPU PyTorch 2.5.1+cpu** (the package declares Python `>=3.10`). On Ubuntu, ensure `python3-venv`, `libgl1`, and `libglib2.0-0` are installed. A fresh dependency installation requires access to PyPI and the PyTorch CPU wheel index.

```bash
python3 -m venv .venv-review
env -u PYTHONPATH .venv-review/bin/python -m pip install -r requirements.txt
env -u PYTHONPATH .venv-review/bin/python -m pip install --no-build-isolation --no-deps -e .
env -u PYTHONPATH .venv-review/bin/python -m pip check
bash scripts/launch-prototype.sh
```

Open `http://127.0.0.1:8501` in a browser:
- Choose **Image Detection**, **Video Forensics**, or **Multi-Model Detection Lab**.
- Set `DEEPTRACE_LEGACY_UI=1 bash scripts/launch-prototype.sh` to open the original research dashboard (`src/deeptrace/dashboard.py`).
- The app loads compatible local weights and never starts training on launch. Restore local checkpoint artifacts and matching frozen video bundles when moving a checkout.

### Review Demonstration (`demo/`)

1. Run `bash scripts/launch-prototype.sh` and open `http://127.0.0.1:8501`.
2. Choose **Video Forensics** and select **Frame CNN · frame-42** (`outputs/video-retraining/frame-42/checkpoints/best.pt`, threshold `0.48462143540382385`).
3. Upload the primary clips from `demo/videos/` (listed in [`demo/manifest.json`](demo/manifest.json)), click **Analyze video**, and export JSON/HTML under **Analysis Reports**:

| Role | Publisher label | Exact local file | Recorded SHA-256 | Verified fake score |
|---|---|---|---|---:|
| Primary | REAL | `demo/videos/real_v5.avi` | `8b83679ff5811c2bc5d677920e76e10659866b1311dc86dd12edd8135f76a4f4` | `0.484404` |
| Primary | FAKE | `demo/videos/fake_vs36.avi` | `e7004c83f27356e6c3ddcdfd1e5878217532890bf1330f88601d5de865205308` | `0.484838` |
| Backup | REAL | `demo/videos/real_v3.avi` | `82301146268c66bbd6e1aaa56d5fa882f89765c2d1a138e894a7d6cd33bdee6c` | `0.484532` |
| Backup | FAKE | `demo/videos/fake_vs2.avi` | `86ce7c830029bb7129dcec17350ba5d409614c06570f7608e09790ed72d78a50` | `0.484749` |

Keep the original bytes because re-encoding can shift scores. These clips are lossless reconstructions of eight prepared frames per SDFVD2 holdout example and are kept outside Git (`demo/videos/` is git-ignored).

---

## Reproduce Local Pilots (CLI)

Run from the repository root using fresh `--output` directories:

```bash
unset PYTHONPATH
py=.venv-review/bin/python

"$py" scripts/profile_hardware.py
"$py" -m deeptrace.image train --manifest data/image/sid-pilot-manifest/manifest.json --config configs/image-train-cpu.json --output outputs/reproduce-image
"$py" scripts/deeptrace train --dataset outputs/sdfvd2-letterbox-pilot --config configs/train-video-cpu.json --output outputs/reproduce-video

"$py" -m deeptrace.image evaluate --manifest data/image/sid-pilot-manifest/manifest.json --checkpoint outputs/reproduce-image/checkpoints/best.pt --split test --output outputs/reproduce-image-test
"$py" scripts/deeptrace evaluate --dataset outputs/sdfvd2-letterbox-pilot --checkpoint outputs/reproduce-video/checkpoints/best.pt --split test --output outputs/reproduce-video-test

"$py" -m deeptrace.image predict input.jpg --checkpoint outputs/finalization/image-cached/checkpoints/best.pt --output outputs/new-image-prediction
"$py" scripts/deeptrace predict input.mp4 --checkpoint outputs/finalization/video-frame/checkpoints/best.pt --output outputs/new-video-prediction
env -u PYTHONPATH OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 "$py" -m pytest -q
```

---

## Repository Structure

```text
deeptrace/
├── app.py                              # Streamlit entry point (Studio default; DEEPTRACE_LEGACY_UI=1 for legacy dashboard)
├── pyproject.toml                      # Package metadata (deeptrace-ai), extras (dev, ml, ui, image, browser-test), CLI entry point
├── requirements.txt                    # Composes review-cpu, prototype, and image requirement files
├── requirements.txt                    # Consolidated CPU, ML, UI, image, and test dependencies
├── implementation_status.json          # Legacy Oct-2026 phase snapshot read by dashboard.py
├── .streamlit/config.toml              # Loopback binding (127.0.0.1:8501), 100 MiB upload limit, light theme
├── configs/                            # Dataset, preprocessing, training, template, and inference-defaults JSON/CSV files
├── scripts/                            # CLI wrapper, Studio launcher, hardware profiler, aggregation compare, browser verifiers
├── src/deeptrace/
│   ├── __init__.py, __main__.py        # Package root and module entry point
│   ├── cli.py                          # Video CLI (inspect, prepare, demo, sample, dataset, train, evaluate, predict, explain, software-check)
│   ├── studio.py, studio.css           # Current 6-page Streamlit Studio UI and styling
│   ├── studio_analysis.py              # Studio checkpoint discovery, inference defaults, and report export adapters
│   ├── dashboard.py, prototype.py      # Legacy 6-page research dashboard, upload workspace management, and checkpoint registry
│   ├── pipeline.py                     # Video inspection, chronological sampling, letterboxing, and Haar face cropping
│   ├── training.py, inference.py       # Video training, resume, evaluation, and checkpoint-driven prediction
│   ├── explain.py                      # Video Grad-CAM generation and frame overlays
│   ├── metrics.py, resources.py        # Binary metrics, balanced threshold search, and CPU/sample/time/checkpoint guards
│   ├── common.py, report.py, demo.py   # Hashing, atomic JSON writes, Phase 1 HTML report, and synthetic demo generator
│   ├── software_check.py               # End-to-end synthetic fixture verification loop
│   ├── data/                           # Video annotation ingestion, connected-group splitting, NPZ dataset loader, fixtures
│   ├── models/                         # FrameCNN, DenseSwishBiLSTM, Meso4, TextureCNN, TransferVideoCNN
│   └── image/                          # Independent 3-class EfficientNet-B0 pipeline (acquire, data, preprocessing, model, training, inference, dashboard, __main__)
├── tests/                              # Automated pytest suite (test_phase1, test_checkpoint, test_prototype, test_hybrid, test_image, test_finalization)
├── demo/                               # Review manifest.json and git-ignored lossless demo clips (demo/videos/)
├── data/                               # Local datasets and manifests (git-ignored)
├── outputs/                            # Experiment runs, frozen bundles, web session workspaces, and verification artifacts (git-ignored)
└── docs/                               # Consolidated project documentation (5 Markdown files)
```

---

## Project Status Summary

| Area | Current Status |
|---|---|
| **Hardware** | CPU training and ImageNet initialization verified on local Intel Core i3-1005G1 with 7.52 GiB RAM. CUDA unavailable. |
| **Training** | Resource-safe CPU runs completed on existing SID-Set preview and SDFVD2 pilot splits; selected artifacts pinned in `configs/inference-defaults.json`. |
| **Verification** | Recorded finalization suite passed all 99 tests; Chrome Playwright verification exercised Studio image & video flows, Grad-CAM, evaluation warnings, and HTML/JSON downloads; both training paths resumed cleanly; wheel packaging verified. |
| **Image reliability** | Selected EfficientNet-B0 head achieved 9/18 (50.0%) on the local preview test split. Source and identity grouping metadata remains unavailable. |
| **Video reliability** | Selected FrameCNN achieved 10/21 (47.6%) and missed all 11 fakes (`frame-42` experimental checkpoint caught 3/11 fakes with 6/10 false positives). Available labels only support binary inference. |
| **Open research work** | Independent identity-grouped corpus, 3-class generated vs. manipulated video labels, distortion robustness testing, and probability calibration remain open. |
