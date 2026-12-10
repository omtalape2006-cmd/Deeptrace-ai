# Architecture

The Streamlit Studio shares checkpoint selection, presentation, session state, and report export. The image and video backends keep separate preprocessing and label contracts because their inputs and annotations differ. The original dashboard and CLI still use the same core model APIs.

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

## Components

| Module | Responsibility |
|---|---|
| `image/data.py`, `data/` | Explicit annotations, content hashes, relationship grouping, split audits and dataset loading |
| `image/preprocessing.py`, `pipeline.py` | Decode and input limits, deterministic model crops or video sampling and tensors |
| `image/model.py`, `models/` | EfficientNet-B0, FrameCNN, Dense-Swish CNN + Bi-LSTM and Meso4 implementations |
| `image/training.py`, `training.py` | Validation-selected training, early stopping, evaluation and resumable checkpoints |
| `resources.py` | Shared worker, sample, time and checkpoint budget validation |
| `image/inference.py`, `inference.py`, `explain.py` | Checkpoint-driven predictions and gradient-based visualizations |
| `studio.py`, `studio_analysis.py` | Checkpoint catalog, input UI, comparison, and session report download |

The image path uses three-class softmax over an ImageNet-initialized EfficientNet backbone. The selected CPU run caches pooled frozen features for head training. The alternative fine-tuning run updates the final feature block as well as the head. The full network is used for upload inference and Grad-CAM.

The video path uses chronological RGB frames and a validity mask. FrameCNN averages valid frame logits. The hybrid encodes individual frames, then pools outputs of a bidirectional LSTM. Meso4 is available for compatible face crops. This setup supports comparing frame-only and temporal methods with identical prepared clips.

Model input size and limits belong to dataset/preprocessing configuration and are embedded in each checkpoint. Training JSON separately controls model and optimization. A best checkpoint exports inference weights, class mapping, dataset identity and preprocessing policy. A last checkpoint also stores optimizer state and training history. The Studio resolves preferred local artifacts by path and SHA-256 from `configs/inference-defaults.json`, then falls back to its compatible catalog if the preferred files are unavailable.
