# Initial review checkpoint — DeepTrace AI

**Date:** 2026-10-09. The independent software milestone is ready. Legitimate research dataset acquisition, training and deepfake prediction are blocked by absent verified media/annotations. Stop here for user review before further phases.

## A. What was implemented

Phase 1 remains working and unchanged in `pipeline.py`, `demo.py`, `report.py`, its tests and config. New code adds explicit annotation/provenance ingestion, video/label/path/duplicate validation, transitive source/identity/duplicate grouping, seeded partition manifests, per-video preprocessing status, prepared-artifact integrity, a small conventional trainable CNN, AdamW/BCE training, early stopping, validation-only checkpoint selection, actual weight saving/loading, metrics, error IDs and single-video baseline scoring.

Source: `src/deeptrace/data/{manifest,splits,dataset,sample}.py`, `models/baseline.py`, `training.py`, `metrics.py`, `common.py`, `software_check.py`, extended `cli.py`. New critical tests: `tests/test_checkpoint.py`. A separate pinned CPU environment `.venv-review` avoids hidden reliance on system OpenCV/NumPy/PyTorch. Research provenance requires explicit verified-annotation attestation; software targets and checkpoint provenance are distinct.

## B. What you can run

From the existing project folder:

```bash
cd /home/om/Downloads/deeptrace
# Existing local environment is ready; use a fresh output directory.
env -u PYTHONPATH .venv-review/bin/python scripts/deeptrace software-check --output outputs/my-review
# Regression suite
env -u PYTHONPATH .venv-review/bin/python -m pytest -q
# Original preprocessing demonstration
env -u PYTHONPATH .venv-review/bin/python scripts/deeptrace demo --workspace outputs/my-phase1-review
```

Clean-environment setup, if needed (do not replace an environment containing your own work):

```bash
python3 -m venv .venv-review
env -u PYTHONPATH .venv-review/bin/python -m pip install -r requirements-review-cpu.txt
env -u PYTHONPATH .venv-review/bin/python -m pip install --no-deps --no-build-isolation -e .
env -u PYTHONPATH .venv-review/bin/python -m pip check
```

Separately inspect dataset validation, training, evaluation and fixture inference:

```bash
.venv-review/bin/python scripts/deeptrace sample --output outputs/my-fixture-media
.venv-review/bin/python scripts/deeptrace dataset --annotations outputs/my-fixture-media/annotations.csv --video-root outputs/my-fixture-media --provenance outputs/my-fixture-media/provenance.json --config configs/dataset-smoke.json --output outputs/my-fixture-dataset
.venv-review/bin/python scripts/deeptrace train --dataset outputs/my-fixture-dataset --config configs/train-smoke.json --output outputs/my-fixture-training --software-test
.venv-review/bin/python scripts/deeptrace evaluate --dataset outputs/my-fixture-dataset --checkpoint outputs/my-fixture-training/checkpoints/best.pt --split test --output outputs/my-fixture-evaluation --software-test
.venv-review/bin/python scripts/deeptrace predict outputs/my-fixture-media/videos/fixture_00_0.avi --checkpoint outputs/my-fixture-training/checkpoints/best.pt --output outputs/my-fixture-score --software-test
```

These commands need no research dataset and intentionally produce only software-fixture artifacts. The default seed's generated test split includes `fixture_00_0`; confirm generated split CSVs before claiming any held-out fixture.

For **actual research**, first obtain approved media and verified annotations/provenance, then use:

```bash
.venv-review/bin/python scripts/deeptrace dataset --annotations data/approved-sample/annotations.csv --video-root data/approved-sample --provenance data/approved-sample/provenance.json --config configs/dataset-research.json --output outputs/approved-dataset
.venv-review/bin/python scripts/deeptrace train --dataset outputs/approved-dataset --config configs/train-smoke.json --output runs/approved-smoke
.venv-review/bin/python scripts/deeptrace evaluate --dataset outputs/approved-dataset --checkpoint runs/approved-smoke/checkpoints/best.pt --split validation --output outputs/approved-validation
.venv-review/bin/python scripts/deeptrace evaluate --dataset outputs/approved-dataset --checkpoint runs/approved-smoke/checkpoints/best.pt --split test --output outputs/approved-test
.venv-review/bin/python scripts/deeptrace predict /path/to/new-video.mp4 --checkpoint runs/approved-smoke/checkpoints/best.pt --output outputs/new-video-prediction
```

Research paths are templates and do not currently exist. Evaluate test data only after model selection is fixed. Normal prediction refuses synthetic checkpoints; remove `--software-test` only when a genuine research checkpoint exists. See DATASET_GUIDE.md and EXPERIMENTS.md for acquisition, schema and interpretation.

## C. What you can inspect now

Current canonical review artifacts are under `outputs/review-checkpoint-ready/`:

- `report.md` and `verification.json`: executed software loop and explicit research blocker.
- `sample/annotations.csv`, `sample/provenance.json`, `sample/videos/*.avi`: 18 geometric fixtures and explicit construction targets.
- `dataset/manifest.csv`, `dataset/quality_report.{json,md}`, `dataset/config.json`, `dataset/bundle.json`: validated fixture inventory, settings, hashes and audit.
- `dataset/splits/{train,validation,test}.csv`: 10 / 4 / 4 fixture videos; nine independent known source groups, zero reported group violations.
- `dataset/prepared/<video_id>/{frames,sequence.npz,manifest.json,report.html}`: actual saved tensors, masks, images and provenance.
- `training/checkpoints/best.pt`: actual optimized **synthetic-software** checkpoint, not a research detector.
- `training/history.csv`, `training/training.log`, `training/training_curves.svg`, `training/config.json`, `training/summary.json`: measured optimization evidence and environment/configuration.
- `training/validation_predictions.csv`, `training/validation_metrics.json`: validation-selected checkpoint measurements.
- `evaluation/{predictions.csv,metrics.json,report.md}`: held-out fixture metrics and error IDs.
- `fixture-score/{prediction.json,manifest.json,report.html,frames,sequence.npz}`: explicit fixture scoring and preprocessing gallery.

Additional executed individual CLI artifacts are under `outputs/cli-fixture-*`; the clean Phase 1 demo is `outputs/phase1-review-final/prepared/report.html`. Earlier exploratory software outputs are retained, but use `review-checkpoint-ready` with current code. `docs/BASELINE_STATUS.md`, file/environment snapshots, `docs/REVIEW_ENVIRONMENT.json` and `implementation_status.json` provide audit/provenance evidence. No genuine research checkpoint is listed because none exists.

## D. Test evidence

- Initial audit: `.venv/bin/python -m pytest -q` → **17 passed**; original demo succeeded.
- Extended current environment: `.venv/bin/python -m pytest -q` → **45 passed**.
- Independent pinned environment: `env -u PYTHONPATH .venv-review/bin/python -m pytest -q` → **45 passed, zero failures**.
- `env -u PYTHONPATH .venv-review/bin/python -m pip check` → **No broken requirements found**.
- `python -m compileall -q src tests` completed; local wheel build and installed CLI help succeeded. No formatter/type-check tool was configured originally; no such result is claimed.
- Actual CLI `demo`, `sample`, `dataset`, `train`, `evaluate`, `predict --software-test`, and `software-check` ran successfully.
- A default research-prediction attempt with the synthetic checkpoint returned expected exit code 2 (`research_data_unavailable`) and created no output directory.

Covered: label/provenance integrity, path traversal, missing/corrupt input, duplicates/conflicts, transitive groups and leakage, deterministic splits, tensor integrity, padded-frame invariance, gradients, actual optimizer updates, checkpoint equality, deterministic histories/weights, training without loading test tensors, undefined metrics, score/metric recomputation, incompatible/corrupt checkpoints, and research/fixture guards.

Failures found and fixed during development: elapsed-time metadata changed reproducible hashes; corrupt checkpoint bytes exposed an IndexError in PyTorch deserialization; one test fixture omitted a required label. No unresolved failing software test remains. Legitimate-media crop quality, legitimate training and real deepfake inference tests are blocked by absent approved annotated data; CUDA tests are blocked by the CPU-only build/no detected NVIDIA runtime.

## E. Research alignment

The original master plan remains byte-identical. Exact stored architectural reference is Soundarya and Gururaj, “A Novel Dense-Swish-CNN With Bi-LSTM Framework for Image Deepfake Detection,” IEEE Access 13, 89641–89653 (2025), DOI 10.1109/ACCESS.2025.3570761. The DF3 alias is not found locally and remains unconfirmed; publisher verification and exact layer details remain unresolved.

This CNN is an initial conventional baseline authorized by the plan. Dense-Swish-CNN + Bi-LSTM remains the intended Phase 4 architecture; Grad-CAM remains Phase 5. Ordered sequences/masks and reproducible video evaluation provide groundwork but do not constitute temporal modelling or explainability. Full alignment/conflict notes are in RESEARCH_ALIGNMENT.md.

## F. Known limitations

All available optimization/metrics/scoring artifacts are from geometric software fixtures. They do not measure human-video deepfake detection or research generalization. No dataset was downloaded, no random untrained prediction was presented as inference, and no result was fabricated. Synthetic target mapping is distinct from research real/fake labels.

The initial baseline is small, uses a fixed threshold, and has no calibrated probability, Grad-CAM, robustness study, confidence interval or temporal model. Real-data crop quality, unknown identities, cross-dataset identity overlap, near duplicates, exact variable-frame-rate timing and hard decoder interruption remain unverified/unsupported. A hash-protected bundle guards accidental changes; preparer attestation does not verify annotation truth or data rights automatically.

## G. Six-phase status

| Phase | Status | Evidence / remaining acceptance |
|---|---|---|
| 1. Preprocessing foundation | Complete | Preserved, original and clean-env demos/tests pass |
| 2. Dataset preparation/integrity | Blocked | Software verified; legitimate dataset/provenance and crop-quality acceptance missing |
| 3. CNN baseline | Blocked | Train/evaluate/infer software verified on fixtures; legitimate-data experiment/checkpoint missing |
| 4. Dense-Swish-CNN + Bi-LSTM | Not started | Exact architecture verification and implementation remain |
| 5. Robustness and explainability | Not started | Baseline metrics exist; full robustness/Grad-CAM comparison remains |
| 6. Interface and final research reporting | Not started | CLI checkpoint documentation exists; trained detection UI/final empirical report remain |

A file's existence does not mark a phase complete. Phase 2/3 blockers concern their research acceptance, not an unfinished independent software feature.

## H. Your next decision

Inspect the ready software loop and approve supplying **one small legitimately acquired labeled RGB-video sample with official annotations and source/identity relationships**. A FaceForensics++ subset obtained through the maintainers' approved access route is the recommended initial option. That is the most useful next action: it enables genuine validation, a research-trained baseline and legitimate-video inference before Phase 4 or UI work.
