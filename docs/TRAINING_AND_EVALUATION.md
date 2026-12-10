# Training, Configuration, Evaluation, and Verification Results

This document covers hardware profiling, CPU resource limits, all configuration files, training/resumption rules, threshold selection, and all measured experimental and verification results in the repository.

---

## 1. Profiled Hardware & Resource Budgets

* **Verified machine (`outputs/finalization/hardware.json`):** Intel Core i3-1005G1 (2 physical cores, 4 logical CPUs), `7.52 GiB` total RAM (`4.80 GiB` available during profiling), `~352 GiB` free disk, Ubuntu 24.04.5, Python 3.12.3, PyTorch `2.5.1+cpu`, torchvision `0.20.1+cpu`. No usable CUDA GPU (`nvidia-smi` / CUDA unavailable).
* **CPU training rules (`src/deeptrace/resources.py`):**
  * Standard CPU configs enforce `threads: 2` (`4` in `train-video-recall-cpu.json`), `workers: 0`, `batch_size: 4` (image) or `2` (video; `8` for cached recall features), cooperative `max_seconds: 180` (`420` for recall), and `max_train_samples: 100`.
  * Cooperative deadlines allow the first full epoch and check at epoch boundaries (video also preserves the last completed state if a later epoch stops early).
  * `max_train_samples` rejects oversized training splits rather than silently subsampling and breaking group balance.
  * Run one trainer at a time on CPU. Video training supports CUDA on compatible PyTorch builds; current image training runs on CPU.

---

## 2. Configuration Reference (`configs/`)

| Config File | Purpose & Key Settings |
|---|---|
| `phase1.json` | Preprocessing defaults: `frame_count=16`, `image_size=224`, `mode="full-frame"`, `min_valid_frames=1`, `max_file_mb=100`, `max_duration_s=300`, `max_decoded_frames=18000`, `max_pixels=8294400`, `timeout_s=60`, `crop_margin=0.15`. |
| `dataset-smoke.json` | Fixture dataset prep: seed 42, `[0.6, 0.2, 0.2]`, 4 frames, `32×32`, `full-frame`, min 1 frame. |
| `dataset-sdfvd2-pilot.json` | SDFVD2 pilot prep: seed 42, `[0.6, 0.2, 0.2]`, 8 frames, `128×128`, `full-frame`, min 4 frames. |
| `dataset-research.json` | Proposed research adaptation: seed 42, `[0.6, 0.2, 0.2]`, 16 frames, `224×224`, `face`, min 4 frames. |
| `image-train-cpu.json` | Selected image CPU config: 8 epochs, batch 4, lr `0.001`, patience 3, 2 threads, 180 s, `freeze_backbone=true`, `cache_features=true`, `initialization="imagenet"`. |
| `image-train-finetune-cpu.json` | Selective image fine-tuning: 5 epochs, batch 4, lr `0.0003`, patience 3, `cache_features=false`, `fine_tune_last_block=true`. |
| `image-train-pilot.json` | Earlier Nov-2 image pilot: 5 epochs, batch 2, lr `0.001`, weight decay `0.0001`, patience 2, seed 42. |
| `train-video-cpu.json` | Selected video CPU baseline: `frame_cnn_v1`, 5 epochs, batch 2, lr `0.0003`, patience 2, 2 threads, 180 s. |
| `train-video-hybrid-cpu.json` | Paired video hybrid CPU run: `dense_swish_bilstm_v1`, 5 epochs, batch 2, lr `0.0003`, patience 2, 2 threads, 180 s. |
| `train-video-recall-cpu.json` | Recall-focused transfer video config: `transfer_video_cnn_v1`, max 100 epochs, patience 16, batch 8, lr `0.0003`, weight decay `0.01`, 4 threads, 420 s, `selection="balanced"`. |
| `train-baseline.json`, `train-hybrid.json`, `train-sdfvd2-hybrid-pilot.json` | 20-epoch CPU pilot configs (batch 2, patience 4, class weighting, lr `0.0001` baseline / `0.0003` hybrid). |
| `train-smoke.json`, `train-hybrid-smoke.json` | 2-epoch smoke-test configs (batch 2, lr `0.001`, patience 2). |
| `inference-defaults.json` | Pins Studio's preferred Video (`video-frame`) and Image (`image-cached`) checkpoints by path + SHA-256 + evaluation warning. |
| `image-annotations-template.csv`, `image-provenance-template.json` | Blank templates for manual 3-class image dataset ingestion. |

---

## 3. Training, Selection, and Resumption Rules

* **Reproducibility:** Seeds Python, NumPy, PyTorch, and per-epoch DataLoader shuffling (`seed=42`); requests deterministic algorithms. Cross-hardware bitwise equality is not guaranteed.
* **Image Optimization:** 3-class cross-entropy + AdamW. `best.pt` is selected by lowest validation log loss. `last.pt` additionally saves optimizer state, RNG state, selection state, and epoch history.
* **Video Optimization:** `BCEWithLogitsLoss` + AdamW. Optional positive class weighting (`real_count / fake_count`) is computed **only from training labels**; validation uses unweighted BCE. Lowest validation loss selects `best.pt` by default.
* **Balanced Threshold Search (`selection="balanced"`):** Searches validation predictions only, preferring thresholds with positive fake recall and at least 50% real recall, ranking by balanced accuracy (ties broken by validation ROC-AUC, then fake recall, then loss). Saved in `best.pt`.
* **Resume Discipline:** Copy the original config JSON, increase total `epochs`, keep all model/data/preprocessing/optimization settings unchanged, pass `--resume .../last.pt`, and write to a **fresh** `--output` directory. Interrupted-vs-continuous state equality is verified in tests.
* **Holdout Discipline:** Training never reads test tensors. Compare models on `--split validation` before opening `--split test`. Leave `demo/videos/` out of training and threshold tuning.

---

## 4. Measured Experimental Results

> [!IMPORTANT]
> Both SID-Set preview and SDFVD2 holdouts are small, reused local pilot partitions with incomplete identity/source metadata. These numbers measure local software runs and must not be cited as generalizable forensic detection accuracy.

### Finalization Pass (`outputs/finalization/`)

#### Validation & Cost Comparison

| Candidate | Validation Accuracy | Discrimination (ROC-AUC / Macro F1) | Log Loss | Train Time | Peak RSS |
|---|---:|---:|---:|---:|---:|
| Previous SID image checkpoint (`outputs/image/sid-pilot`) | 7/18 | F1 `0.376` | `0.961` | historical | historical |
| **Cached EfficientNet head** (`image-cached`, **selected**) | 7/18 | F1 `0.376` | `0.939` | `12.02 s` | `454 MiB` |
| EfficientNet final-block fine-tune (`image-finetune`) | 9/18 | F1 `0.464` | `0.980` | `23.85 s` | `461 MiB` |
| **FrameCNN** (`video-frame`, **selected**) | 16/21 | AUC `0.300` | `0.673` | `4.78 s` | `454 MiB` |
| Dense-Swish CNN + Bi-LSTM (`video-hybrid`) | 16/21 | AUC `0.438` | `0.688` | `18.80 s` | `576 MiB` |

* Both video finalization runs stopped after 3 epochs with zero fake recall on validation.
* Aggregation check (`scripts/compare_video_aggregation.py` on `video-frame`): mean logit vs. mean probability differed negligibly; median probability shifted validation AUC from `0.300` to `0.325` without improving fake recall or F1, so mean logit was retained.

#### Selected Checkpoints on Local Test Splits

| Selected Checkpoint | Test Accuracy | Detailed Metrics | Size | Mean Eval Time |
|---|---:|---|---:|---:|
| `outputs/finalization/image-cached/checkpoints/best.pt` | **9/18 (50.0%)** | Macro F1 `0.493`, Balanced Acc `50.0%`, Log loss `0.928`; OvR ROC-AUC: REAL `0.611`, AI_GENERATED `0.875`, MANIPULATED `0.778`; Confusion (`R/G/M`): `[[2,1,3],[2,4,0],[1,2,3]]` | `16,348,538 B` | `54 ms/image` |
| `outputs/finalization/video-frame/checkpoints/best.pt` | **10/21 (47.6%)** | Fake recall `0%`, F1 `0`, ROC-AUC `0.473`, FPR `0%`, FNR `100%`, Precision `null`, Log loss `0.696`; Confusion (`R/F`): `[[10,0],[11,0]]` | `28,144 B` | `29 ms/clip` |

*(Timings cover reading prepared items + CPU forward pass only; decoding, Grad-CAM, and UI rendering excluded.)*

---

### Recall-Focused Video Retraining (`outputs/video-retraining/`)

Four sequential runs used 4 CPU threads on the 64-video SDFVD2 training split and 21-video validation split (5 fake, 16 real):

| Candidate (`outputs/video-retraining/`) | Epochs | Wall Time | Val Balanced Acc | Val Fake Recall | Val ROC-AUC |
|---|---:|---:|---:|---:|---:|
| **`frame-42`** (FrameCNN + augmentation, **chosen on val**) | 18 | `12.15 s` | **64.4%** | 3/5 | `0.425` |
| `hybrid-42` (Dense-Swish + Bi-LSTM + augmentation) | 16 | `107.67 s` | 63.8% | 2/5 | `0.563` |
| `transfer-42` (Frozen ImageNet EfficientNet transfer) | 17 | `14.25 s` | 58.1% | 3/5 | `0.425` |
| `texture-42` (TextureCNN + augmentation) | 20 | `36.21 s` | 53.8% | 1/5 | `0.325` |

* **Selected candidate (`frame-42`, threshold `0.48462143540382385`) on 21-clip holdout (`outputs/video-retraining/selected-test/metrics.json`):** Caught **3/11 fakes** and mislabeled **6/10 reals** — Accuracy `33.3%`, Balanced accuracy `33.6%`, Fake precision `33.3%`, Fake recall `27.3%`, Fake F1 `0.30`, ROC-AUC `0.30`. Retained as an experimental selector option (`Frame CNN · frame-42`), not promoted over the default.
* **Isolation check (`training-isolation.json`):** SHA-256 check found zero exact file overlaps between the 64 training sources and 101 local demo/upload-test videos (cannot establish identity independence or detect re-encoded copies).

---

### Historical Pilot Runs (`outputs/image/sid-pilot/` & `outputs/sdfvd2-*`)

| Historical Run | Split | n | Accuracy | Precision / Recall / F1 | ROC-AUC / Log Loss | Confusion Matrix |
|---|---|---:|---:|---|---|---|
| Image pilot (`outputs/image/sid-pilot`) | Val | 18 | `38.9%` | Macro F1 `0.3762`, Bal Acc `38.9%` | Loss `0.9609` | `[[1,0,5],[3,3,0],[0,3,3]]` |
| Image pilot (`outputs/image/sid-pilot-test`) | Test | 18 | `50.0%` | Macro F1 `0.4930`, Bal Acc `50.0%` | Loss `0.9066` | `[[2,1,3],[2,4,0],[1,2,3]]` |
| `sdfvd2-baseline-run` (FrameCNN) | Val | 21 | `76.2%` | P `null`, R `0`, F1 `0` | AUC `0.2625` | `[[16,0],[5,0]]` |
| `sdfvd2-baseline-run` (`sdfvd2-test-evaluation`) | Test | 21 | `47.6%` | P `null`, R `0`, F1 `0` | AUC `0.4818` | `[[10,0],[11,0]]` |
| `sdfvd2-hybrid-pilot` (Original full-frame) | Val | 21 | `57.1%` | P `0.1667`, R `0.20`, F1 `0.1818` | AUC `0.4125` | `[[11,5],[4,1]]` |
| `sdfvd2-hybrid-pilot` (`sdfvd2-hybrid-test-evaluation`) | Test | 21 | `47.6%` | P `0.5000`, R `0.5455`, F1 `0.5217` | AUC `0.5091` | `[[4,6],[5,6]]` |
| `sdfvd2-hybrid-letterbox-run` | Val | 21 | `57.1%` | P `0`, R `0`, F1 `0` | AUC `0.4500` | `[[12,4],[5,0]]` |
| `sdfvd2-hybrid-letterbox-run` (`sdfvd2-hybrid-letterbox-evaluation`) | Test | 21 | `28.6%` | P `0.2500`, R `0.1818`, F1 `0.2105` | AUC `0.3091` | `[[4,6],[9,2]]` |

* **Image Pilot Runtime & Benchmark (`outputs/image/sid-pilot`, `benchmark-pilot.json`):** 5 epochs completed in `26.03 s` (peak RSS `553.61 MiB`). Benchmark initialization took `0.870 s`, and 3 optimizer steps over 6 images took `0.215 s` (~`27.92` images/s compute only).
* **Example Image Prediction (`outputs/image/example-prediction/`):** On `data/image/sid-preview-pilot/images/full_synthetic_063970.jpg`, `sid-pilot` returned `AI_GENERATED` (`REAL 0.0943`, `AI_GENERATED 0.7871`, `MANIPULATED 0.1186`).
* **Software-check fixture loop (`outputs/review-checkpoint-ready/`):** 18 synthetic geometric clips (10 train / 4 val / 4 test across 9 source groups) verified optimization, weight updates, save/load equality, metrics, and `--software-test` inference gating.

---

## 5. Automated Tests & Browser Verification

* **Pytest Suite (`tests/`):** 6 test modules (`test_phase1.py`, `test_checkpoint.py`, `test_prototype.py`, `test_hybrid.py`, `test_image.py`, `test_finalization.py`) covering preprocessing contracts, face tracking/exclusions, resource budgets, connected-group split leakage, hash tamper detection, deterministic training & resume equality, masked sequence invariance, Grad-CAM shapes, undefined metric edge cases, fixture provenance guards, Studio/legacy UI flows, and extreme aspect ratios. Recorded finalization run: **99 passed**.
* **Browser Automation (`scripts/`):**
  * `verify-studio-browser.py` (`outputs/finalization/studio-browser-final/`): Live Chrome/Playwright verification of Studio Image & Video uploads, Grad-CAM, video evaluation warnings, and HTML/JSON report downloads.
  * `verify-image-browser.py` (`outputs/image/browser-final/`): Legacy dashboard image upload, 4 visual panels, corrupt upload rejection, and switching to 16-frame video preprocessing.
  * `verify-prototype-browser.py` (`outputs/prototype-browser-verification/`): Legacy dashboard 12-point check (uploads, 16 frames, HTML download, no rerender reprocessing, fixture execution, cross-session isolation, invalid uploads).
