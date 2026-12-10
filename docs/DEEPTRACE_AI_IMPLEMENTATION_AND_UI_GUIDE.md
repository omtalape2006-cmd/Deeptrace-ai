# DeepTrace AI — Complete Implementation and UI Guide

**Repository:** `/home/om/Downloads/deeptrace`  
**Inspection date:** 9 October 2026  
**Application title:** DeepTrace AI — Video Deepfake Analysis System  
**Verified boundary:** Working local preprocessing dashboard and conventional CNN software-test workflow. No legitimate research-trained detector or measured deepfake performance is available.

## 1. Purpose and reading guide

This document explains the existing implementation, its user interface, backend responsibilities, operating instructions, evidence, and research limitations. It is suitable for a final-year Computer Engineering demonstration and technical handover. “Implemented” means executable code exists; it does not mean the research hypothesis has been validated. “Conditional” means a code path exists but requires artifacts that are currently unavailable. “Planned” means the component has no implementation here.

The inspection covered the README, architecture, build requirements, six-phase roadmap, original master plan, research alignment, dataset and experiment guides, implementation-status JSON, Python modules, CLI, configuration, dependency files, tests, and saved prototype evidence. The UI was verified from `app.py`, `src/deeptrace/dashboard.py`, and `src/deeptrace/prototype.py`; it is an implemented application, not a proposed mockup. Saved reports, frame images, tensors, fixture checkpoints, and browser screenshots exist. Test results are distinguished from research results throughout.

Navigation:

- [Project and research objective](#2-project-and-research-objective)
- [Current implementation and phases](#3-current-implementation-and-six-phase-status)
- [Installation and launch](#4-environment-installation-and-launch)
- [Every UI section and control](#5-interface-and-controls)
- [Backend and tensor contracts](#6-backend-implementation-and-data-contracts)
- [Datasets, training and evaluation](#7-datasets-training-evaluation-and-inference)
- [Reports and existing evidence](#8-reports-artifacts-and-verification-evidence)
- [Faculty demonstration](#9-first-faculty-demonstration)
- [Troubleshooting and limitations](#10-troubleshooting-and-known-limitations)
- [Research alignment and next work](#11-research-alignment-document-conflicts-and-next-work)

## 2. Project and research objective

DeepTrace AI is an academic video deepfake detection project. Its intended task is to classify a video as authentic or manipulated using learned visual evidence. Manipulated video can undermine trust in recorded events and can be used for impersonation and misinformation. A detector is useful only when its data, evaluation protocol, and limitations are understood; a binary result should not be presented as forensic certainty.

The research objective is to investigate **Dense-Swish-CNN spatial feature extraction followed by Bi-LSTM temporal sequence learning**, compare it with a conventional frame-only CNN, and evaluate robustness and explainability. Spatial learning examines visual patterns within frames. Temporal learning examines relationships between ordered frame features and may help investigate inconsistencies across time. Whether the proposed combination improves detection is a hypothesis requiring experiments.

The intended progression is video validation → ordered frame/face extraction → verified annotation and leakage-resistant splits → model training → validation-selected checkpoint → held-out evaluation → new-video inference → explanation and research reporting. The current implementation establishes the software foundation and a local demonstration. It does not yet implement the temporal research model or explanation algorithm.

### Preserved base-paper reference

B. C. Soundarya and H. L. Gururaj, “A Novel Dense-Swish-CNN With Bi-LSTM Framework for Image Deepfake Detection,” *IEEE Access*, vol. 13, pp. 89641–89653, 2025, doi: **10.1109/ACCESS.2025.3570761**.

This exact reference comes from section 6.3 and reference [3] of the [original master plan](archive/DeepTrace_AI_Full_Project_and_Literature_Review_Plan.md). Its publisher metadata, exact architecture and the name “DF3” remain unverified in project records. This guide preserves the local reference; it does not claim independent bibliographic verification. The paper title concerns image detection. Sampling video frames and building a video sequence is a proposed adaptation, not proof of exact reproduction. Published findings are not our project results.

## 3. Current implementation and six-phase status

| Phase | Recorded status | Working implementation | Remaining acceptance requirement |
|---|---|---|---|
| 1 — Video preprocessing | Complete | Inspection, chronological sampling, resize, normalization, optional Haar crops, masked tensors, metadata, HTML, CLI | Research-grade crop validation remains a later concern |
| 2 — Dataset integrity | Blocked as research milestone | Annotation/provenance checks, duplicates, connected groups, deterministic splits, prepared-bundle integrity | Approved research videos, verified labels and real-video crop inspection |
| 3 — CNN baseline | Blocked as research milestone | Actual optimizer training, checkpoint save/load, metrics and inference; fixture-tested | Legitimate training, held-out research evaluation and research checkpoint |
| 4 — Dense-Swish-CNN + Bi-LSTM | Not started | Ordered frames/masks provide foundation | Verify reference design, implement and train hybrid model |
| 5 — Explainability and robustness | Not started | Baseline classification metrics exist | Grad-CAM, distortion experiments, fair model comparison and uncertainty work |
| 6 — Interface and reporting | In progress | Functional six-section Streamlit dashboard and real-browser software verification | Legitimate predictions, explanations and final empirical report |

The Overview component counter currently corresponds to six present module categories and three planned research categories. It counts file presence; it is not a completion percentage. The roadmap's 10/20/20/20/15/15 allocations are planning milestones, not measured performance or precise effort.

The authoritative operational records are [implementation_status.json](../implementation_status.json), [NEXT_BUILDS.md](archive/NEXT_BUILDS.md), and executable source. Phase 2/3 software availability and research-phase blockage can both be true.

## 4. Environment, installation and launch

### Existing Ubuntu workspace

```bash
cd /home/om/Downloads/deeptrace
bash scripts/launch-prototype.sh
```

Open **http://127.0.0.1:8501**. Keep the launch terminal open; Ctrl+C stops a server launched from that terminal. The launcher resolves the repository directory, uses `.venv-review`, and removes an unrelated inherited `PYTHONPATH`.

Equivalent commands:

```bash
cd /home/om/Downloads/deeptrace
env -u PYTHONPATH .venv-review/bin/python -m streamlit run app.py
```

Or activate the environment, then run `streamlit run app.py`. If port 8501 is occupied, inspect whether the intended application is already running or launch another instance with `bash scripts/launch-prototype.sh --server.port 8502`.

### Clean installation

The project declares Python 3.10+, while the pinned review environment was tested on Python 3.12/Linux. Use a new environment location if `.venv-review` already contains work you need to retain.

```bash
python3 -m venv .venv-review
env -u PYTHONPATH .venv-review/bin/python -m pip install -r requirements-review-cpu.txt
env -u PYTHONPATH .venv-review/bin/python -m pip install -r requirements-prototype-lock.txt
env -u PYTHONPATH .venv-review/bin/python -m pip install --no-deps --no-build-isolation -e .
env -u PYTHONPATH .venv-review/bin/python -m pip check
bash scripts/launch-prototype.sh
```

| Technology | Actual role | Pinned review version / configuration |
|---|---|---|
| Python | Modules, CLI and application | Python 3.12 review environment; package requires ≥3.10 |
| OpenCV | Video inspection/decoding, resize, Haar crops, PNG output | 4.6.0.66 dependency pin |
| NumPy | Normalized frames, masks and compressed NPZ | 1.26.4 |
| PyTorch | CNN, autograd, optimization and checkpoint execution | 2.5.1+cpu |
| Streamlit | Widgets, pages, session state and reports | 1.41.1 |
| Python graphviz / Streamlit Graphviz widget | Research architecture diagram | graphviz 0.20.3; browser rendering |
| PyArrow | Streamlit dataframe serialization | 19.0.1; pinned for compatibility with NumPy 1.26.4 |
| pytest | Unit/integration tests | 7.4.4 review pin |
| Playwright | Optional real-browser verification | 1.49.1; installed Chrome/Chromium |

The pinned CPU PyTorch build has no CUDA execution capability. A GPU is not required for the prototype. It uses no external AI API, paid service, model download or cloud deployment. Installing dependencies requires package-network access. Codec support depends on OpenCV; browser playback has its own codec requirements. The baseline does not require torchvision, scikit-learn, YAML, or an FFmpeg command-line binary.

`pyproject.toml` declares `ml`, `ui`, `dev` and `browser-test` extras. `.streamlit/config.toml` binds to loopback, sets port 8501 and a 100 MB upload setting, disables telemetry and file watching, and configures the light theme. After changing application code, restart the server because automatic file watching is disabled.

## 5. Interface and controls

### 5.1 Shared application shell

`app.py` resolves the repository root, exposes `src/` for imports, and calls `dashboard.main(project)`. Streamlit renders the academic banner and wide-layout dashboard. The sidebar contains a **Navigation** radio with six sections and an **Operating mode** selector. Changing navigation selects a page; it does not execute preprocessing or inference.

**Prototype demonstration** is available now. **Research inference** is conditionally added only when checkpoint discovery and compatibility checks succeed. The sidebar explains the current mode and local-output policy. This design prevents a software-test checkpoint from appearing as a research detector.

The UI creates a random per-session ID. Its custom state holds paths, metadata and latest results rather than prepared video tensors. Streamlit's uploader itself holds the upload buffer. Only checkpoint catalogs/compatibility metadata are cached; analyses are not shared globally between sessions.

### 5.2 Overview — implemented

Purpose: give faculty a clear entry point and disclose the distinction between a working software system and completed research.

| Component | Interaction and reason | Backend / technology | Actual output and boundary |
|---|---|---|---|
| Project summary | Read objective and current scope | `dashboard.overview`, Streamlit text | Explains baseline versus proposed hybrid |
| Implemented/planned component metrics | Read counts | Checks designated module paths on disk; `st.metric` | File-presence counts, not performance |
| Compatible research checkpoint count | Read availability | `checkpoint_catalog` plus `approved_checkpoint` through cached adapters | Zero with current artifacts |
| **Start Video Analysis** | Click to begin workflow | `goto('Video Analysis')`, session navigation | Opens analysis section without processing |
| Latest analysis summary | Appears after analysis in this session | Session `analysis` context | Actual filename, status, valid frames and shape |
| **Inspect Extracted Frames** | Available with latest analysis | `goto('Extracted Frames')` | Opens saved results |
| CNN availability and warning | Read registered fixture count and research blocker | Local run catalog | No invented accuracy, F1 or ROC-AUC |

### 5.3 Video Analysis — implemented

Purpose: turn a local video into inspectable, reproducible preprocessing artifacts before any detector claim.

| Input/control/output | What happens and why | Invoked code / technology | Status |
|---|---|---|---|
| **Upload a video** | Accepts MP4, AVI, MOV, MKV, WEBM; a new file is streamed into a unique local workspace and inspected once | `st.file_uploader`; `prototype.save_upload`; `pipeline.inspect_video` | Implemented |
| Validation messages | Reject empty, unreadable, unsupported or oversized input with actionable information | `PipelineError`, service upload checks and OpenCV | Implemented; extension alone cannot certify codec support |
| Filename and metadata cards | Show actual duration, resolution, FPS and file size | Upload metadata and `st.metric` | Implemented |
| First-frame preview | Decode and show actual first RGB frame | `prototype.first_frame`, OpenCV, `st.image` | Implemented |
| **Show video player (browser codec support varies)** | Optional playback; useful when the browser supports the upload codec | `st.checkbox`, `st.video` | Implemented; AVI playback is not guaranteed |
| **Extraction mode** | Choose `full-frame` or `face` | `st.selectbox`; `pipeline.Config.mode` | Implemented; Haar face policy is provisional |
| **Sampled frames** | Select 1–32; default 16 | `st.slider`; `Config.frame_count` | Implemented |
| **Frame size** | Choose 224, 128, 64 or 32 square pixels | `st.selectbox`; `Config.image_size` | Implemented |
| **Analyze Video** | Explicitly decode, sample, crop if requested, resize, normalize and save; disabled without a valid upload | `prototype.analyze_upload` → original `pipeline.preprocess`; spinner | Implemented |
| Completion cards | Show valid frames, dimensions, valid/configured count, elapsed seconds and actual tensor shape | `display_summary`, returned manifest | Implemented; success is not a detection result |
| Configuration/provenance expander | Inspect saved settings, crops, exclusions, hashes and environment | `st.json(manifest)` | Implemented |
| **Open Extracted Frames** | Navigate to existing gallery | Session navigation | Implemented |
| Report downloads / browser inspection | Inspect and save actual output | Shared `downloads` helper; see §5.8 | Implemented |

A new upload clears the previous uploaded-video analysis from session state, but does not delete its disk outputs. Changing controls does not alter existing results. Clicking Analyze again creates another unique analysis directory. Upload inspection uses default limits: 100 MiB, 300 seconds, 18,000 advertised frames and 8,294,400 pixels/frame. Preprocessing has a configured 60-second cooperative timeout; it is checked between decoder calls, not a guaranteed cancellation of a blocked native codec operation.

If face mode leaves too few valid frames, the service writes a failure report. There is no silent full-frame fallback and no fabricated tensor or score.

### 5.4 Extracted Frames — implemented

Purpose: make the preprocessing behavior visible and auditable.

| Component | Interaction / output | Backend and technology | Boundary |
|---|---|---|---|
| Empty-state instruction and **Go to Video Analysis** | Direct user to a successful analysis | `dashboard.extracted_frames`, navigation button | No placeholder frames |
| Analysis heading | Actual filename, count, mode and dimensions | Saved manifest | Results retain their original configuration |
| Four-column responsive gallery | View actual PNG frames in saved chronological order | Manifest `frames`; `st.columns`, `st.image` | Indices and nominal timestamps are captions |
| Face crops | In face mode, gallery contains the actual saved crops | Original Haar preprocessing | No separate UI detector; not validated identity tracking |
| Exclusion warning and JSON | Inspect sampled frames rejected as `no_face` or `track_lost` | `manifest['excluded_frames']` | Exclusions are visible |
| Artifact path | Locate `prepared/` on disk | Session workspace and `st.code` | Local path, not a public download service |
| Reports | Read/download HTML, JSON, Markdown | Shared downloads | Tensor remains a disk artifact |

The gallery does not rerun extraction. It uses the same PNGs and manifest associated with `sequence.npz`. Timestamps are frame index divided by nominal FPS; exact variable-frame-rate timing is unsupported. A sequence is chronological, but this baseline does not learn temporal dependencies.

### 5.5 CNN Model — implemented baseline; research execution conditional

Purpose: show the real model contract, execute approved artifacts honestly, and explain why valid data is needed for research inference.

| Component | Interaction / output | Backend and technology | Current status |
|---|---|---|---|
| Architecture/layer summary | Read exact `FrameCNN` structure, parameter count and tensor contract | `models.baseline.FrameCNN`, PyTorch, `st.code` | Implemented; constructor used for summary, not random prediction |
| **Refresh local checkpoints** | Clear cached catalog/compatibility metadata and rerender | `local_catalog.clear`, `compatible_info.clear`, `st.rerun` | Implemented |
| **Unavailable checkpoint details** | Inspect corrupt/incompatible run errors | Catalog and approved loader errors | Implemented; conditional display |
| **Software fixture checkpoint** | Select a registered compatible synthetic artifact | `st.selectbox`, catalog | Implemented; cannot enable research mode |
| **Run fixture CNN test** | Generate separate geometry, prepare it with saved checkpoint settings and run actual optimized weights | `run_fixture_model` → `create_sample` → `training.predict_video(...software_test=True)` | Implemented and fixture-tested |
| Fixture output, score, JSON and preview | Show actual `fixture_control`/`fixture_modified`, geometric-edit sigmoid score and separate sample | PyTorch result, `st.metric`, `st.json`, `st.image` | Implemented; uploaded video is never scored by this button |
| Missing-fixture instruction/disabled execution | Explain how to create an optimized fixture artifact | Existing `software-check` CLI | Implemented fallback; no random replacement |
| **Research checkpoint** | Select a compatible research artifact | Provenance/bundle-aware catalog | Conditional; none available now |
| **Run research CNN** | Run checkpoint-configured preprocessing and actual prediction on the upload | `run_research_model` → original `predict_video` | Conditional implemented path; not verified on legitimate data |
| Research prediction and score | Display actual class and uncalibrated fake score | Research result and report | Conditional, currently unavailable |
| Baseline training section | Show exact prerequisites and training command; with a verified bundle, show split counts and bundle selector | `research_bundles`, existing CLI | Implemented instructions; no in-browser training button |

Prototype output carries the exact banner:

> SOFTWARE DEMONSTRATION ONLY — NOT A VALID DEEPFAKE DETECTION RESULT.

The CNN fixture button processes a separately generated video even if an upload has been analyzed. Its report and session result are separate from the uploaded-video analysis. A geometric-edit score is an actual model output, but is not evidence about human deepfakes.

Research mode requires a local completed training checkpoint with `kind='research'`, correct model format, checksum-matched run summary/configuration, and a matching validated local research bundle with `labels_verified=true`. This attestation does not independently prove annotation truth. No arbitrary checkpoint upload or free-form checkpoint-path field is exposed. `torch.load(...weights_only=True)` and strict state loading remain in use.

Research inference reruns preprocessing with checkpoint settings in a child directory; the general analysis gallery retains the initially selected settings. The report records checkpoint-specific inference configuration and artifact path. A sigmoid fake score is uncalibrated; it should not be described as forensic confidence.

### 5.6 Research Architecture — implemented visualization, planned hybrid

Purpose: distinguish the functioning baseline from the intended contribution.

`dashboard.architecture` uses `st.graphviz_chart` to render a readable directed diagram. Green means implemented software, amber means capability exists but research validation is pending, and dashed gray means planned components. There are no execution controls on this page.

- Video input and preprocessing are implemented.
- Frame extraction is implemented; optional face cropping is a starter method needing research validation.
- The conventional CNN → valid-frame logit mean → checkpoint-gated score branch exists separately.
- Dense-Swish-CNN, research spatial-feature sequence assembly, Bi-LSTM, hybrid classification and Grad-CAM are planned.
- Prediction reliability remains unvalidated.
- The exact stored base-paper reference is displayed from `implementation_status.json`, with its verification limits.

This guide expresses the same distinction below; the actual application uses Graphviz rather than Mermaid.

```mermaid
flowchart LR
    V[Video input: implemented] --> P[Preprocessing: implemented]
    P --> F[Ordered frames / optional Haar crops]
    F --> C[Conventional FrameCNN: implemented]
    C --> M[Valid frame logit mean: implemented]
    M --> B[Checkpoint-gated baseline score: fixture-tested]
    F -.-> D[Dense-Swish-CNN: planned]
    D -.-> S[Spatial feature sequence: planned]
    S -.-> L[Bi-LSTM: planned]
    L -.-> H[Hybrid classification: planned]
    H -.-> R[Research prediction: validation required]
    R -.-> X[Grad-CAM / explainability: planned]
```

### 5.7 Implementation Status — implemented

Purpose: report progress against six phases without presenting planned files as finished research.

`dashboard.implementation_status` reads `implementation_status.json` and renders a Streamlit dataframe with **Phase**, **Recorded status**, **Working software features** count, and **Research blockers**. The caption shows the recorded update date and currently compatible research-checkpoint count. The **Machine-readable status and recorded test evidence** expander exposes the JSON.

There are no buttons to mark a phase complete and no fabricated performance charts. Status is a recorded project artifact, not a live exhaustive code verifier; it must be maintained after implementation changes. The current phase statuses are listed in §3. The page explicitly identifies Phase 4/5 work as planned and separates software implementation from research validation.

### 5.8 Shared reports, warnings and error handling — implemented

Video results, frame results and fixture/research execution use a common report panel. **Download HTML report**, **Download JSON report**, and **Download MD report** transfer existing local report bytes. **Inspect analysis report in browser** opens a scrolling HTML view using `streamlit.components.v1.html`.

`prototype.write_report` uses actual context/manifest data. HTML includes escaped filenames/data and embedded PNG images, so the download is self-contained. JSON is written with the project's atomic helper; Markdown includes warnings and machine-readable content. The report is a review artifact, not a Grad-CAM visualization.

Caught UI errors use `show_error`: a code/message appears and the backend logs the exception. Upload failures retain `upload_error.json` after removing only their own incomplete saved input. Preprocessing failures receive analysis error reports. Existing user outputs are not overwritten.

## 6. Backend implementation and data contracts

### File responsibilities

| Existing file | Responsibility |
|---|---|
| `app.py` | Streamlit entry point and repository-relative import bootstrap |
| `src/deeptrace/dashboard.py` | Six pages, controls, navigation, display, checkpoint metadata cache |
| `src/deeptrace/prototype.py` | Safe upload, isolated workspaces, adapters to existing pipeline/inference, UI reports |
| `src/deeptrace/pipeline.py` | `Config`, `PipelineError`, `inspect_video`, `sample_indices`, Haar crop selection, `preprocess` |
| `src/deeptrace/report.py` | Original Phase 1 HTML report |
| `src/deeptrace/demo.py` | Unlabeled synthetic Phase 1 demonstration video |
| `src/deeptrace/data/manifest.py` | Annotation/provenance preparation, quality reports and immutable bundle loading |
| `src/deeptrace/data/splits.py` | Connected source/identity/duplicate groups, deterministic split allocation and audits |
| `src/deeptrace/data/dataset.py` | Lazy checked NPZ-to-PyTorch dataset loading |
| `src/deeptrace/data/sample.py` | Explicit geometric control/edit software fixtures |
| `src/deeptrace/models/baseline.py` | Actual conventional `FrameCNN` |
| `src/deeptrace/training.py` | Training configuration, optimizer, checkpoints, evaluation and prediction |
| `src/deeptrace/metrics.py` | Binary/class-wise metrics and tie-aware ROC-AUC |
| `src/deeptrace/cli.py`, `__main__.py`, `scripts/deeptrace` | Existing command interfaces |
| `src/deeptrace/software_check.py` | Complete synthetic software verification workflow |
| `src/deeptrace/common.py` | Shared CSV, hashing, fresh-directory and atomic JSON helpers |

### Preprocessing contract

`preprocess(path, output, config=Config())` validates input, sequentially decodes through the final sampled frame, selects unique ordered indices, applies optional face crops, resizes, converts BGR to RGB, and divides float32 pixels by 255. It rejects existing output directories. Short clips are padded with zeros rather than repeated frames; masks identify valid positions.

| Artifact / tensor | Actual meaning |
|---|---|
| `frames` | `[T,3,H,W]`, RGB float32 in `[0,1]` |
| `mask` | Boolean `[T]`, true for retained frames, false for padding |
| `length` | Number of valid frames |
| `frame_indices`, `timestamps` | Valid retained records; timestamps use nominal FPS |
| `frames/frame_*.png` | Actual resized frame or face-crop images |
| `manifest.json` | Metadata/hash, full configuration, detector details, crop coordinates, exclusions, tensor shape, environment and time |
| `report.html` | Original preprocessing report |

Face mode uses an OpenCV Haar detector and box-overlap association. Its crop margin defaults to 0.15. It is not identity recognition and may miss faces or lose association. Exclusions are recorded. Full-frame mode makes no face-detection claim.

### Actual baseline architecture

```text
Valid RGB frames
→ Conv2d(3, 8, kernel=3, stride=2, padding=1) → ReLU
→ Conv2d(8, 16, kernel=3, stride=2, padding=1) → ReLU
→ Conv2d(16, 32, kernel=3, stride=2, padding=1) → ReLU
→ AdaptiveAvgPool2d(1)
→ Linear(32, 1): frame logit
→ Mean of valid frame logits: video logit
→ Sigmoid for reporting
```

Model input is `[B,T,3,H,W]` plus boolean `[B,T]`; output is one logit per video `[B]`. Padding is excluded before CNN execution. Empty valid sequences are rejected. The classifier averages logits, not probabilities. It is permutation-invariant over valid frames and has no recurrent temporal reasoning. It is not Dense-Swish-CNN, uses ReLU rather than Swish, and starts from scratch rather than a downloaded pretrained model.

The planned hybrid contract is `[B,T,3,H,W]` → valid-frame encoder features → chronological `[B,T,D]` → length-aware Bi-LSTM → video logit. Exact encoder design, feature dimension, recurrent settings and paper reproduction details remain unresolved; these values must not be invented.

## 7. Datasets, training, evaluation and inference

### Dataset provenance and integrity

No finalized acquired research dataset is established by the current repository. FaceForensics++, DFDC, Celeb-DF, UADFV and ForgeryNIR are candidates in planning documents. The [dataset guide](DATASET_GUIDE.md) recommends a small officially approved FaceForensics++ subset and records acquisition/terms information from its earlier audit. This document does not reverify current access terms. Obtain legitimate access and official annotations; no large download is required to demonstrate the interface. ForgeryNIR is a conditional near-infrared/image extension, not a supplied RGB-video dataset.

Required input CSV header:

```csv
video_id,relative_path,dataset,label,label_source,source_group_id,identity_group_id
```

Research labels are `real=0`, `fake=1`. Fixture targets are `fixture_control=0`, `fixture_modified=1` with `kind='synthetic_software_test'`. Filenames never establish research labels. Provenance requires kind, dataset version, annotation source and usage terms; research additionally requires `labels_verified=true` after actual annotation checks.

Preparation validates safe IDs/root-contained paths, annotations, video readability, limits and duplicates. Identical files with conflicting labels reject preparation; same-label exact duplicates are excluded. Known source/identity memberships and duplicates form connected components kept within one partition. Multiple memberships may be separated by `|`. At least three independent connected groups are required.

The default 60/20/20 split uses deterministic seeded group allocation, not frame randomization, official benchmark splits, or guaranteed stratified class balance. Quality reports disclose class distribution and missing class warnings. Unknown identities and near duplicates are not automatically verified; source/identity grouping is dataset-scoped. The `--allow-ungrouped` override weakens guarantees and is recorded. Hashed bundle and sequence checks detect modified prepared artifacts.

### Existing CLI commands

From the repository, use `.venv-review/bin/python scripts/deeptrace --help`. Commands are `inspect`, `prepare`, `demo`, `sample`, `dataset`, `train`, `evaluate`, `predict`, and `software-check`. Successful commands return JSON. Handled failures return structured errors and exit code 2. Output directories must be fresh.

```bash
# Read metadata without training.
.venv-review/bin/python scripts/deeptrace inspect outputs/phase1-review-final/synthetic_demo.avi

# Independent preprocessing; choose an unused output directory.
.venv-review/bin/python scripts/deeptrace prepare /path/to/video.mp4 --output outputs/new-preparation --config configs/phase1.json

# Complete synthetic software loop, explicitly not a research experiment.
.venv-review/bin/python scripts/deeptrace software-check --output outputs/new-software-verification
```

Separate fixture workflow:

```bash
.venv-review/bin/python scripts/deeptrace sample --output outputs/new-fixture-media
.venv-review/bin/python scripts/deeptrace dataset --annotations outputs/new-fixture-media/annotations.csv --video-root outputs/new-fixture-media --provenance outputs/new-fixture-media/provenance.json --config configs/dataset-smoke.json --output outputs/new-fixture-dataset
.venv-review/bin/python scripts/deeptrace train --dataset outputs/new-fixture-dataset --config configs/train-smoke.json --output outputs/new-fixture-run --software-test
.venv-review/bin/python scripts/deeptrace evaluate --dataset outputs/new-fixture-dataset --checkpoint outputs/new-fixture-run/checkpoints/best.pt --split test --output outputs/new-fixture-evaluation --software-test
```

These example destinations do not imply existing artifacts. The automatic software-check also verifies inference on a held-out fixture. Arbitrarily choosing a generated sample does not establish that it belongs to the test partition.

### Research commands — currently require unavailable data

The following are templates, not completed research runs. Supply approved media, verified annotation/provenance files and justified group metadata first.

```bash
.venv-review/bin/python scripts/deeptrace dataset --annotations data/approved-sample/annotations.csv --video-root data/approved-sample --provenance data/approved-sample/provenance.json --config configs/dataset-research.json --output outputs/approved-dataset
.venv-review/bin/python scripts/deeptrace train --dataset outputs/approved-dataset --config configs/train-smoke.json --output runs/approved-smoke
.venv-review/bin/python scripts/deeptrace evaluate --dataset outputs/approved-dataset --checkpoint runs/approved-smoke/checkpoints/best.pt --split validation --output outputs/approved-validation
# Freeze all model-selection decisions before evaluating the held-out test set.
.venv-review/bin/python scripts/deeptrace evaluate --dataset outputs/approved-dataset --checkpoint runs/approved-smoke/checkpoints/best.pt --split test --output outputs/approved-test
.venv-review/bin/python scripts/deeptrace predict /path/to/new-video.mp4 --checkpoint runs/approved-smoke/checkpoints/best.pt --output outputs/approved-prediction
```

`dataset-research.json` proposes face mode, 16 frames, 224-pixel images and a minimum of four valid face frames. `dataset-smoke.json` uses four frames and 32-pixel full-frame fixtures. Research preprocessing is provisional and must be inspected on actual data.

### Training behavior and saved checkpoint

`train_baseline(dataset, output, config_path=None, software_test=False)` requires both training classes. It uses AdamW and BCEWithLogitsLoss. Optional positive weighting is calculated only from training labels; validation uses unweighted BCE. Minimum validation loss selects the checkpoint; configured patience enables early stopping. Training/model selection loads training and validation tensors, not test tensors.

`train-smoke.json`: two epochs, batch size two, learning rate 0.001, weight decay 0.0001, patience two, seed 42, two CPU threads, fixed threshold 0.5. `train-baseline.json`: up to 20 epochs, learning rate 0.0001 and patience four; these are project configurations, not verified base-paper settings.

Training produces configuration, logs, CSV history, SVG loss curves, validation predictions/metrics, `summary.json` and `checkpoints/best.pt`. Checkpoints record architecture `frame_cnn_v1`, format version 1, completed-training status, weights, provenance, labels, preprocessing, bundle ID, selected epoch, threshold, seed/settings, environment and source fingerprint. Writes use same-directory temporary files and atomic replacement. The loader validates compatibility and refuses fixture provenance unless explicitly allowed.

The training UI shows prerequisites or a validated bundle selector and CLI instructions. It does not launch training in the browser, label an uploaded video, or automatically optimize a model.

### Evaluation and inference interpretation

`evaluate_baseline` supports validation or test partitions and verifies matching bundle/checkpoint provenance. Results include accuracy, positive-class precision/recall/F1, ROC-AUC where both classes exist, confusion matrix, class-wise results and false-positive/false-negative IDs. Undefined ratios and single-class AUC are JSON null. Matrix rows are true labels and columns predicted labels, each ordered `[0,1]`. Metric code uses NumPy; no hardcoded results exist.

`predict_video(video, checkpoint_path, output, software_test=False)` loads compatible weights, reruns the original preprocessing with the saved configuration, executes the model in evaluation mode, applies sigmoid and the saved threshold, and writes `prediction.json`. Fixture results name fixture classes and explicitly reject a deepfake-probability interpretation. Research results would name real/fake, but those paths have not been verified with legitimate data.

A single uploaded video has no verified ground-truth label, so its analysis cannot produce accuracy/F1/AUC. Those metrics require a labeled evaluation set. The current dashboard does not expose an evaluation page or fabricated performance cards. Test-set discipline still requires researcher judgment; the CLI does not permanently lock a holdout after evaluation.

## 8. Reports, artifacts and verification evidence

### Local output layout

```text
outputs/web/<session-id>/
  upload-<uuid>/source.<extension>
  analysis-<uuid>/
    prepared/frames/frame_*.png
    prepared/sequence.npz
    prepared/manifest.json
    prepared/report.html
    analysis_report.html
    analysis_report.json
    analysis_report.md
    research-inference-<uuid>/     # conditional, currently no legitimate run
  fixture-<uuid>/
    sample/                       # separately generated software fixtures
    scored/                       # real checkpoint inference and prepared frames
    analysis_report.html/json/md
```

Unique UUID paths prevent overwrite and cross-session result mixing. Outputs persist after the browser closes; session summaries are not a persistent analysis-history database. An optional `DEEPTRACE_UI_OUTPUT_ROOT` changes the destination of new UI outputs. Model/data discovery still searches the repository's recognized `runs/`, `outputs/` and `data/` locations.

The UI report contains actual input metadata, mode, preprocessing configuration, valid frame count and tensor shape, normalization, face exclusions, CNN execution status, checkpoint/provenance when executed, valid mode-specific result, warnings/errors and artifact paths. No Grad-CAM or calibration output is implied. Failure reports identify missing outputs rather than pretending processing succeeded.

### Existing inspectable artifacts

- [Phase 1 HTML report](../outputs/phase1-review-final/prepared/report.html) and its sibling frames, manifest and NPZ.
- [Software-check report](../outputs/review-checkpoint-ready/report.md), [dataset quality report](../outputs/review-checkpoint-ready/dataset/quality_report.json), and dataset split CSVs.
- [Actually optimized fixture checkpoint](../outputs/review-checkpoint-ready/training/checkpoints/best.pt), [training history](../outputs/review-checkpoint-ready/training/history.csv), and [loss curves](../outputs/review-checkpoint-ready/training/training_curves.svg).
- [Fixture evaluation](../outputs/review-checkpoint-ready/evaluation/metrics.json) and [fixture prediction](../outputs/review-checkpoint-ready/fixture-score/prediction.json). These are software verification, not empirical deepfake findings.
- [Real-browser verification](../outputs/prototype-browser-verification/verification.json), [downloaded self-contained report](../outputs/prototype-browser-verification/downloaded-analysis.html), and existing screenshots: [Overview](../outputs/prototype-browser-verification/overview.png), [Video Analysis](../outputs/prototype-browser-verification/video-analysis.png), [Frames](../outputs/prototype-browser-verification/extracted-frames.png), [CNN fixture execution](../outputs/prototype-browser-verification/cnn-fixture-test.png), [Architecture](../outputs/prototype-browser-verification/research-architecture.png), [Status](../outputs/prototype-browser-verification/implementation-status.png), [Invalid upload](../outputs/prototype-browser-verification/invalid-upload.png).

The browser verification JSON records the exact unique uploaded-video and separate fixture report paths. Do not rely on a hardcoded “latest” analysis folder: each explicit execution creates a new one.

### Verification commands and evidence boundaries

```bash
env -u PYTHONPATH .venv-review/bin/python -m pytest -q
env -u PYTHONPATH .venv-review/bin/python -m pip check
```

The suite contains `tests/test_phase1.py`, `tests/test_checkpoint.py`, and `tests/test_prototype.py`. It covers chronological extraction, masks, label/path/duplicate integrity, connected splits, tamper checks, actual optimization, checkpoint reload, metrics, synthetic guards, uploads/errors, report generation, output isolation, AppTest navigation and rerender behavior. Observed results for this documentation audit are recorded in the final verification note below. The prior [prototype verification record](PROTOTYPE_VERIFICATION.json) records 60 passing tests and successful dependency checking; it is historical evidence, not a newly executed command claim.

The existing real Chrome/Playwright evidence records twelve passed checks: startup, six-section navigation, upload, actual metadata, Analyze processing, 16 chronological frames/tensor, HTML download, no rerender reprocessing, actual fixture execution, mode separation, independent session isolation and invalid-upload handling. This browser run was completed during the prototype build; it was not repeated merely to write this document. Its tested example produced `[16,3,224,224]` and embedded sixteen PNGs in the HTML download.

Optional browser rerun, with the application already running and Chrome/Chromium available:

```bash
env -u PYTHONPATH .venv-review/bin/python scripts/verify-prototype-browser.py
```

This optional script requires Playwright, uses the existing synthetic demo video, creates new local analysis artifacts and updates its owned browser evidence. Browser tests do not establish detector accuracy. Legitimate dataset acceptance, research training/inference and CUDA execution remain blocked or unverified. Deterministic same-environment fixtures do not promise cross-hardware bitwise equality.

## 9. First faculty demonstration

1. Launch from the repository and open port 8501.
2. Explain the project objective and show Overview counts and the research-checkpoint warning.
3. Click **Start Video Analysis** and upload your compatible local video. For a fully reproducible software demonstration use `outputs/phase1-review-final/synthetic_demo.avi`, clearly describing it as generated geometry.
4. Show actual duration, resolution, FPS, file size and first-frame preview. Optional playback may not work for MJPG AVI; the preview/gallery still work.
5. Select full-frame, 16 frames and size 224; click **Analyze Video**.
6. Explain the tensor `[16,3,224,224]`, RGB normalization and masks using actual displayed results. The shape applies to these chosen settings, not every run.
7. Open **Extracted Frames**, point out chronological indices/timestamps, and show the artifact path.
8. Open **CNN Model**, explain the convolutional layers and masked logit averaging. Click **Run fixture CNN test** and identify its separate fixture input, optimized weights and prominent software-only warning.
9. Show **Research Architecture**, emphasizing the planned hybrid and Grad-CAM components. Open **Implementation Status** to explain software completion versus research blockers.
10. Download/open the HTML report and explain its actual provenance and limitations. State that no valid real/fake prediction is being made for the uploaded video in prototype mode.

Suggested presentation wording: “We have built and tested the local preprocessing and conventional CNN software loop. The dashboard exposes actual frames, tensors and provenance. The spatial-temporal research architecture and empirical detection evaluation remain future milestones after approved labeled data and reference verification.”

## 10. Troubleshooting and known limitations

| Symptom | Explanation / action |
|---|---|
| `streamlit` not found or import errors | Use `.venv-review` and the pinned installation steps; avoid mixing system and isolated packages |
| PyArrow requires a newer NumPy | Install `requirements-prototype-lock.txt`; it pins compatible PyArrow 19.0.1 and preserves NumPy 1.26.4 |
| Port 8501 occupied | Open the existing app if appropriate or use `--server.port 8502` |
| Accepted extension but decode failure | The codec/container may be unsupported or corrupt; choose a readable video and inspect CLI errors |
| Empty/oversized/long input rejected | Use a shorter clip within configured limits; do not bypass limits to force a demonstration |
| Face mode rejects a clip | Inspect excluded frames and quality; choose full-frame explicitly for a preprocessing demo, not as proof of detection |
| Player cannot play AVI | Use the actual first-frame preview/gallery or provide browser-compatible MP4; automatic re-encoding is not implemented |
| Controls changed but results unchanged | Click Analyze explicitly; saved results reflect their original settings |
| Research mode missing | No compatible legitimate checkpoint/matching verified bundle exists; fixture checkpoints cannot enable it |
| Checkpoint corrupt or changed | Inspect unavailable details, matching run files and checksums, then refresh; do not rename fixtures as research artifacts |
| `output_exists` | Choose a fresh output path; existing results are preserved |
| `bundle_changed` / `sequence_changed` | Prepared artifacts differ from recorded hashes; prepare a new immutable bundle |
| New page session has no results | Latest analysis lives in browser-session state; files remain on disk but automatic history reloading is not implemented |

Known limitations: no legitimate labeled research data/checkpoint; no measured deepfake accuracy or generalization; no Dense-Swish encoder, Bi-LSTM, Grad-CAM, uncertainty intervals, calibrated probabilities, cross-dataset evaluation or completed robustness study. Haar cropping is provisional. Video timing uses nominal FPS. Unknown related identities/near duplicates may defeat leakage guarantees. CPU work runs synchronously behind a spinner; there is no task queue, cancellation button or online training service. Local upload artifacts are retained and may consume disk space. Loopback access is configured; this application is a local academic demonstration, not a hardened public hosting system.

## 11. Research alignment, document conflicts and next work

The conventional CNN is the initial baseline, not a replacement for the intended Dense-Swish-CNN + Bi-LSTM. The project preserves ordered sequence preparation and metadata so a temporal model can be integrated later. Grad-CAM would visualize gradient sensitivity at a declared convolutional layer; it cannot establish manipulation or provide a complete causal explanation. These components must be implemented and tested before the UI can claim them.

Several historical documents contain planning language that predates the prototype. The original master plan remains proposal-stage because legitimate experiments have not occurred, while current software is demonstrable. `BUILD_REQUIREMENTS.md` includes historical Phase 1 boundaries and a sentence saying no interface infrastructure was added; that sentence describes an earlier checkpoint and is superseded for current implementation by the actual Streamlit files, README, roadmap and status records. It also proposes technologies that are not current dependencies. The smallest resolution is to retain historical material and identify the current boundary here, rather than rewrite the research plan.

The master plan uses seven research work stages, while delivery now follows six implementation phases. The stored bibliography is preserved; “DF3” is unresolved. Candidate dataset names are not evidence of acquisition. No original-paper accuracy, architecture settings or experimental claims have been adopted as measured project findings.

The most useful next action is to obtain an approved small RGB-video dataset subset with verified annotations and source/identity relationships. Validate and inspect that bundle, train the existing baseline, fix the validation protocol, and perform held-out evaluation. Only a compatible research checkpoint should enable uploaded-video real/fake inference. Subsequent phases verify the paper design, implement the hybrid, compare both models fairly, and add explainability/robustness and final research reporting.

### Source documents

[README](../README.md) · [Architecture](archive/ARCHITECTURE.md) · [Build requirements](archive/BUILD_REQUIREMENTS.md) · [Six-phase roadmap](archive/NEXT_BUILDS.md) · [Original master plan](archive/DeepTrace_AI_Full_Project_and_Literature_Review_Plan.md) · [Dataset guide](DATASET_GUIDE.md) · [Experiments](EXPERIMENTS.md) · [Research alignment](RESEARCH_ALIGNMENT.md) · [Prototype guide](PROTOTYPE_GUIDE.md) · [Review checkpoint](REVIEW_CHECKPOINT.md).

### Documentation-audit verification — 9 October 2026

Executed during preparation of this guide:

- `env -u PYTHONPATH .venv-review/bin/python -m pytest -q` → **60 passed, 0 failed, in 15.73 seconds**.
- `env -u PYTHONPATH .venv-review/bin/python -m pip check` → **No broken requirements found**.
- Local discovery using `research_bundles` and `checkpoint_catalog` → **0 research bundles, 0 available research checkpoints, 5 available registered synthetic software-test checkpoints**. Catalog availability is metadata-level; actual fixture compatibility/execution is covered by tests and prior browser evidence.
- Guide validation → **all local Markdown file links exist; fenced code blocks are balanced**.

Only this documentation file was created for the current request. Application code, existing documentation, original research references and generated experimental artifacts were not changed. Prior browser screenshots and model outputs were inspected as saved evidence, not regenerated or presented as new research results.
