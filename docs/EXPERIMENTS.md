# Baseline experiments and reproducibility

## Implemented baseline

`models/baseline.py` implements a small conventional CNN from scratch: three 3 × 3 stride-2 convolutions (3→8→16→32 channels), ReLU, adaptive spatial average pooling, and a linear frame logit. Valid frame logits are averaged into one video logit. This is a baseline; it is not Dense-Swish-CNN, Bi-LSTM or an exact paper reproduction.

Input `[B,T,3,H,W]`, boolean mask `[B,T]`; output `[B]`. Invalid padded frames are never sent through the CNN. Train using BCEWithLogitsLoss and AdamW. Optional positive weighting is negative/positive count computed **only from training**. Checkpoint selection minimizes unweighted validation BCE. The threshold is fixed in configuration (default 0.5); test labels never determine it.

`configs/train-smoke.json`: two epochs, batch size two, CPU, two threads, LR 0.001, seed 42. `configs/train-baseline.json`: proposed full-run configuration with 20-epoch maximum, LR 1e-4 and patience four. Smoke settings differ from the master plan to verify software cheaply and are not optimized research settings.

## Actual verification executed

A two-epoch optimization run completed on 18 generated geometric fixtures grouped into nine independent source groups. Ten fixture videos trained the model, four validated it, and four were held out for software evaluation. Exact observed losses and fixture metrics are saved under `outputs/review-checkpoint-ready/`; they are **software-test evidence only**, not deepfake detection findings. No legitimate research training or new-video deepfake inference has been performed.

The saved checkpoint contains actually optimized weights and synthetic provenance. Tests verify weight changes, reproducible histories/weights, and save/load output equality. Normal `predict` refuses this checkpoint. Explicit fixture scoring reports a fixture-modified score rather than real/fake or a deepfake probability.

## One-command software loop

```bash
.venv-review/bin/python scripts/deeptrace software-check --output outputs/my-software-check
```

This generates fixtures, validates/splits/prepares them, trains, saves/reloads the validation-selected checkpoint, computes held-out fixture metrics and scores one held-out fixture with explicit software-test provenance. Each output directory must be new.

## Individual fixture commands

First prepare fixtures as shown in DATASET_GUIDE.md, then:

```bash
.venv-review/bin/python scripts/deeptrace train --dataset outputs/fixture-dataset --config configs/train-smoke.json --output outputs/fixture-run --software-test
.venv-review/bin/python scripts/deeptrace evaluate --dataset outputs/fixture-dataset --checkpoint outputs/fixture-run/checkpoints/best.pt --split test --output outputs/fixture-evaluation --software-test
.venv-review/bin/python scripts/deeptrace predict outputs/fixture-media/videos/fixture_00_0.avi --checkpoint outputs/fixture-run/checkpoints/best.pt --output outputs/fixture-score --software-test
```

The last command is a controlled fixture example; to claim a held-out fixture score, pick the video path from the generated test CSV. The automatic software-check does so.

## Legitimate-data commands — require approved data first

```bash
.venv-review/bin/python scripts/deeptrace train --dataset outputs/approved-dataset --config configs/train-smoke.json --output runs/approved-smoke
.venv-review/bin/python scripts/deeptrace train --dataset outputs/approved-dataset --config configs/train-baseline.json --output runs/approved-baseline
.venv-review/bin/python scripts/deeptrace evaluate --dataset outputs/approved-dataset --checkpoint runs/approved-baseline/checkpoints/best.pt --split validation --output outputs/approved-validation
.venv-review/bin/python scripts/deeptrace evaluate --dataset outputs/approved-dataset --checkpoint runs/approved-baseline/checkpoints/best.pt --split test --output outputs/approved-test
.venv-review/bin/python scripts/deeptrace predict /path/to/new-video.mp4 --checkpoint runs/approved-baseline/checkpoints/best.pt --output outputs/new-video-prediction
```

These research paths are templates; they do not exist yet. Test evaluation belongs after all model selection. Once test results are inspected, do not tune the model against that holdout. The software does not replace this research discipline with a filesystem lock.

## Artifacts and measurements

Training saves `config.json`, `history.csv`, `training.log`, `training_curves.svg`, `checkpoints/best.pt`, `validation_predictions.csv`, `validation_metrics.json` and `summary.json`. Checkpoints retain preprocessing, architecture identifier, label mapping, fixed threshold, selected epoch, validation metrics, source-code fingerprint, environment and bundle ID. Checkpoint writes use a same-directory temporary file and atomic replacement. Only compatible completed-training artifacts are loaded with `weights_only=True`.

Evaluation saves `predictions.csv`, `metrics.json`, `report.md`, class-wise metrics, confusion matrix (rows=true, columns=predicted, order 0/1), false-positive/false-negative IDs, seed and hashes. Undefined denominators and single-class ROC-AUC return null. Tie-aware ranking calculates AUC from scores. No confidence intervals are implemented yet; a small fixture metric is not an uncertainty estimate.

Prediction reruns Phase 1 with checkpoint preprocessing and saves PNGs, tensor, manifest, HTML frame report and `prediction.json`. For research checkpoints the score is an **uncalibrated sigmoid model output**, not a calibrated forensic probability. The HTML report remains a preprocessing view; read `prediction.json` or CLI JSON for scores. No Grad-CAM is implemented at this checkpoint.

## Reproducibility and limits

Random Python/NumPy/PyTorch seeds, deterministic PyTorch algorithms, configured threads, zero loader workers and immutable dataset hashes are used. Same-environment repeated training was tested to produce identical histories and weights. Cross-hardware numerical equality is not promised. Train/validation tensors are the only tensors read during selection; a test verifies training still works with test tensors absent. Evaluation refuses a different bundle; external-domain evaluation remains future work.

CPU PyTorch 2.5.1+cpu is pinned; CUDA is unavailable in this tested build. PyTorch's [official previous-version CPU installation instructions](https://pytorch.org/get-started/previous-versions/) were checked. A separate `.venv-review` was created without system-site packages and tested with external PYTHONPATH cleared. Existing `.venv` and Phase 1 functions are preserved.
