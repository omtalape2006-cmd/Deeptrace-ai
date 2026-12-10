# DeepTrace AI — Proposed Architecture

**Status:** Target implementation blueprint, updated 2026-10-09. Phase 1 is preserved. Dataset preparation and a minimal conventional CNN training/evaluation/inference loop are implemented and fixture-tested. The Dense-Swish-CNN/Bi-LSTM and Grad-CAM sections remain later-phase plans; the current baseline is detailed at the end.

## Current Phase 1 implementation

`src/deeptrace/pipeline.py` implements video validation/inspection, chronological frame sampling, optional Haar face cropping, RGB / 255 normalization, masked sequence saving, and provenance. `cli.py` exposes `inspect`, `prepare`, and `demo`. `report.py` produces the HTML frame gallery; `demo.py` generates a synthetic fixture. `Config` loads `configs/phase1.json`. Tests cover pipeline correctness and failures.

Current output is `[T,3,H,W]` plus mask and valid length; batching into `[B,T,3,H,W]` is later work. Phase 1 itself does not implement source/identity grouping, dataset labels, training augmentation, feature caching or model checkpoints. Grouping, explicit annotation handling and conventional baseline checkpoints have now been added as the initial-loop checkpoint described at the end; augmentation and feature caching remain planned. The default full-frame demo and optional starter Haar association are provisional preprocessing choices; Phase 2 validates the face-based training policy.

```mermaid
flowchart LR
    A[Local video or synthetic fixture] --> B[Inspect metadata and limits]
    B --> C[Sequential decode and ordered sampling]
    C --> D[Full frame or optional Haar crop]
    D --> E[Resize and RGB normalization]
    E --> F[Masked sequence NPZ]
    E --> G[PNG frames and manifest]
    G --> H[Local HTML report]
```

## 1. Architecture choice

Build a modular Python research package with command-line entry points. Training, evaluation, preprocessing, and inference share the same configuration and data contracts. This keeps baseline and hybrid comparisons auditable without introducing service infrastructure before a model exists.

Use a Dense-Swish-CNN encoder only after verifying its definition. A DenseNet with changed activations is not automatically the paper's architecture. If exact reproduction is unavailable, name and document the implemented video adaptation and its differences.

```mermaid
flowchart TD
    V[Dataset videos and labels] --> M[Manifest and grouped split audit]
    M --> P[Decode and chronological sampling]
    P --> F[Face detection and track selection]
    F --> C[Crop resize normalize and valid-frame mask]
    C --> E[Shared CNN encoder]
    E --> B[Frame classifier and video aggregation]
    E --> L[Bi-LSTM and video classifier]
    B --> T[Training and checkpoint selection]
    L --> T
    T --> K[Versioned model artifacts]
    K --> Q[Held-out evaluation]
    V --> R[Configured video distortions]
    R --> P
    Q --> O[Predictions metrics timing and reports]
    L --> G[Grad-CAM for selected frames]
    G --> O
    U[Local input video] --> P
    K --> I[Shared inference runner]
    C --> I
    I --> D[Score decision metadata or structured error]
```

The two model paths are separate comparable experiments, not an ensemble. Training chooses a checkpoint using validation; held-out evaluation runs after that choice is fixed. Distorted media inherit the original split.

## 2. Module boundaries

| Module | Responsibility | Outputs |
|---|---|---|
| `data/manifest.py` | Dataset adapters, label validation, media inventory | Video manifest and exclusion log |
| `data/splits.py` | Source/identity grouping and partition audit | Immutable split manifests |
| `data/video.py` | Bounded decoding and chronological sampling | Frames and source timestamps |
| `data/faces.py` | Detection, track selection, crop coordinates | Selected face crops and failure reasons |
| `data/dataset.py` | Normalize, pad, collate, train-only augmentation | Video tensors, lengths, labels |
| `models/encoder.py` | Verified encoder or documented adaptation | Frame features and convolutional maps |
| `models/baseline.py` | Frame logits and video aggregation | One video logit |
| `models/hybrid.py` | Packed sequence, Bi-LSTM, classification | One video logit |
| `training/runner.py` | Optimizer, validation, early stopping, checkpoints | Run artifacts |
| `evaluation/metrics.py` | Video metrics and coverage | Metric JSON and confusion matrix |
| `evaluation/robustness.py` | Deterministic transformation jobs and pairing | Transform manifest and paired reports |
| `explainability/gradcam.py` | Gradient-based frame maps | Maps with target/frame/layer metadata |
| `inference/predict.py` | Load artifact and run shared pipeline | Structured prediction or error |

## 3. Tensor and model contracts

For batch size `B`, selected maximum frame count `T`, feature dimension `D`, and LSTM hidden size `H`:

| Stage | Contract |
|---|---|
| Preprocessed batch | Float tensor `[B,T,3,224,224]`, integer lengths `[B]`, boolean mask `[B,T]` |
| CNN input | Valid frames gathered as `[N_valid,3,224,224]` |
| Encoder output | Feature vectors `[N_valid,D]`; preserve maps for Grad-CAM when requested |
| Reassembled sequence | `[B,T,D]` in timestamp order; padding identified by lengths |
| Bi-LSTM | Packed valid sequences; bidirectional output dimension `2H` |
| Temporal pooling | Concatenate final valid forward/backward hidden states from the final recurrent layer, yielding `[B,2H]` |
| Classifier | One logit per video `[B]`; sigmoid gives fake score |
| Labels and loss | Labels `[B]`, real=0/fake=1; BCEWithLogitsLoss |

`D`, `H`, layer count, dropout, and exact convolutional design remain configurable pending paper verification and feasibility tests. Do not invent them as reproduced settings.

The baseline applies a frame head to the same valid frames and averages valid frame logits into one video logit. Train with video labels and video-level loss, then apply sigmoid after aggregation. Document this pooling choice because averaging probabilities would be a different baseline.

## 4. Frame and face policy

Proposed policy: sample uniformly over the usable video duration, retain chronological timestamps, choose one consistent face track, and exclude sampled frames where that track cannot be recovered. Record detection boxes and original frame coordinates. Configure a minimum valid-frame count before experiments; videos below it are excluded or rejected with an explicit reason.

Choose a deterministic initial track using an agreed rule, such as the largest face in the first usable frame, then match subsequent detections by a documented tracking method. This single-track scope can miss manipulations of another face; report that limitation. Avoid switching silently between identities.

Short sequences are padded only for batching; packed lengths prevent padding from entering recurrent modelling or baseline aggregation. A video with zero valid frames never reaches the classifier. Training augmentation uses consistent spatial transforms across a sequence when appropriate; evaluation uses deterministic preprocessing.

Cache keys include video checksum, timestamps, detector version, crop policy, normalization, and preprocessing config hash. Feature caches additionally include encoder checkpoint hash. Cached features from a frozen encoder can accelerate temporal training; fine-tuning requires live encoder execution, and gradients cannot pass through detached caches.

## 5. Training and artifact lifecycle

1. Validate media and create grouped partitions before preprocessing.
2. Train a baseline and save validation-selected artifacts.
3. Train the hybrid with documented encoder initialization and freeze/fine-tune policy.
4. Save weights with architecture config, preprocessing config, label mapping, threshold, dataset/split hashes, code revision, dependency versions, seeds, and hardware metadata.
5. Evaluate each selected artifact on frozen held-out partitions and save per-video predictions before report generation.

Proposed run layout:

```text
runs/<run_id>/
  config.yaml
  metadata.json
  split_manifest.csv
  exclusions.csv
  checkpoints/best.pt
  history.csv
  predictions/<condition>.csv
  metrics/<condition>.json
  explanations/
  report.md
```

Prediction rows include `video_id`, label, fake score, decision, condition, model hash, valid-frame count, status, and timing. Failed items belong in the status/exclusion report; do not assign them score zero.

## 6. Grad-CAM pathway

Select a convolutional layer after verifying the encoder. For hybrid explanations, backpropagate the selected video's target logit through the Bi-LSTM into each selected frame's convolutional activations. Keep gradient tracking enabled and the model in evaluation mode. An explanation of a separate frame head must be labeled as such.

For a one-logit classifier, use the fake logit for the fake target and its negative for the real target. Record target, checkpoint, layer, frame timestamp, crop box, and normalization. Overlay maps on the corresponding crop or map them back to original frame coordinates using the saved box.

Select examples by a declared rule across true/false positives and negatives when available. Heatmaps are spatial sensitivity visualizations, not causal proof or a complete temporal explanation.

## 7. Robustness and external evaluation

Create each transformed video from the same clean source using versioned severity settings and seeded noise. Re-run the normal decoder/detector/crop path so detection failures count as part of pipeline robustness. Record clean/transformed coverage and report paired metrics over common valid IDs with exclusions disclosed.

External-dataset evaluation loads the same checkpoint and preprocessing policy. Do not choose thresholds or model settings from external labels. Report source/domain differences and group-overlap limitations.

## 8. Proposed repository layout

```text
deeptrace/
  README.md
  BUILD_REQUIREMENTS.md
  ARCHITECTURE.md
  NEXT_BUILDS.md
  DeepTrace_AI_Full_Project_and_Literature_Review_Plan.md
  pyproject.toml
  configs/
  src/deeptrace/
    data/
    models/
    training/
    evaluation/
    explainability/
    inference/
    cli.py
  tests/
  scripts/
  data/                 # ignored; respect dataset terms
  runs/                 # ignored; publish selected permitted artifacts
  demo/                 # optional later build
```

The implemented package uses a consolidated Phase 1 pipeline module; the module layout above is the later target. Original Phase 1 CLI commands are `inspect`, `prepare`, and `demo`; the initial-loop commands added later in this document are implemented. Later proposed CLI responsibilities are `inventory`, `split`, `preprocess`, `train`, `evaluate`, `robustness`, `explain`, and `predict`; the additional research/training commands are not executable yet.

## 9. Optional demonstration boundary

A later local interface calls the inference runner, displaying score, thresholded decision, checkpoint identity, processing status, and optional heatmaps. It does not train models during upload handling. Use temporary media with cleanup and configured resource limits. Add a service or cloud architecture only if deployment becomes an actual requirement.

## Initial research-loop implementation checkpoint

The target research architecture above is preserved. Newly implemented modules are `common.py` (stable hashes/safe artifacts), `data/manifest.py` (explicit annotations and preparation), `data/splits.py` (connected groups), `data/sample.py` (geometric fixtures), `data/dataset.py` (lazy checked tensors), `models/baseline.py` (small conventional CNN), `metrics.py`, `training.py` (train/evaluate/predict) and `software_check.py`. CLI adds `sample`, `dataset`, `train`, `evaluate`, `predict`, `software-check`.

```mermaid
flowchart LR
    A[Explicit CSV annotations and provenance] --> B[Integrity validation]
    B --> C[Connected source identity duplicate groups]
    C --> D[Seeded frozen train validation test partitions]
    D --> E[Existing Phase 1 preprocessing]
    E --> F[Checked sequence and mask]
    F --> G[Three convolution baseline and valid frame logit mean]
    G --> H[Validation selected atomic checkpoint]
    H --> I[Video level metrics and inference]
```

Baseline shapes: `[B,T,3,H,W]` + boolean `[B,T]` → valid frames `[N,3,H,W]` → CNN maps → global pooling `[N,32]` → frame logits `[N]` → valid-frame mean `[B]`. Sigmoid is applied for scores; BCEWithLogitsLoss consumes logits. No temporal model is implemented yet.

Dataset bundles retain all split hashes, preprocessing and provenance; tensor bytes and stable per-video metadata are checked on load. Exact duplicates are excluded without losing grouping bridges. Splits are assigned before preprocessing. Model selection reads only train/validation tensors, minimizing validation BCE; evaluation loads the same frozen bundle and never changes its threshold. Synthetic and research artifact kinds remain distinct.

Only the synthetic path has been executed end to end. Genuine data, paper reproduction, Bi-LSTM, Grad-CAM, robustness evaluation and a detection UI remain outside this checkpoint.

## Interactive local prototype (implemented)

`app.py` launches Streamlit; `src/deeptrace/dashboard.py` implements six navigation sections. `prototype.py` streams uploads into unique session workspaces, calls the original inspection/preprocessing functions, writes self-contained reports from saved manifests/frames, and invokes the existing checkpoint loader/inference function. Large media/tensors stay on disk; explicit buttons control execution. Only checkpoint compatibility metadata is cached across sessions.

```mermaid
flowchart TD
    U[Video upload] --> V[Actual metadata validation and preview]
    V --> A[Analyze Video button]
    A --> P[Existing Phase 1 preprocessing]
    P --> F[Saved frames sequence mask and manifest]
    F --> G[Gallery and downloadable report]
    C[Registered local checkpoint with hash and provenance] --> R{Research checkpoint and verified bundle available?}
    R -->|Yes| I[Existing predict_video with checkpoint configuration]
    V --> I
    I --> O[Actual research class and uncalibrated model score]
    R -->|No| B[Research inference unavailable]
    C --> D[Separate generated fixture test]
    D --> S[Actual optimized fixture CNN output with demonstration warning]
```

The uploaded video never enters the synthetic checkpoint path. Checkpoint files cannot be uploaded or selected by arbitrary paths; only recorded local run artifacts are eligible. Legitimate-data attestation and matching frozen bundle are required for Research mode, and existing synthetic guards are preserved. Training uses the existing small CPU CLI in a separate terminal rather than freezing the dashboard. Dense-Swish-CNN/Bi-LSTM/Grad-CAM remain planned.
