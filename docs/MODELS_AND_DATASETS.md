# Models, Checkpoints, Datasets, and Data Integrity

This document covers all implemented image and video model architectures, registered checkpoints, local datasets and bundles, candidate future datasets, annotation schemas, and leakage/integrity policies.

---

## 1. Implemented Model Architectures

DeepTrace AI registers **1 image architecture** (`src/deeptrace/image/model.py`) and **5 video architectures** (`src/deeptrace/models/__init__.py`).

| Architecture ID | Display Name | Classes | Parameters | Grad-CAM Layer | Status & Notes |
|---|---|---|---:|---|---|
| `image_efficientnet_b0_v1` | **EfficientNet-B0** | `REAL` (0), `AI_GENERATED` (1), `MANIPULATED` (2) | 4,011,391 (3,843 head) | `model.features[-1]` | Default image model. Torchvision ImageNet `IMAGENET1K_V1` backbone (`1280 → 3` head). Frozen-backbone head training keeps feature BatchNorm in eval mode; selective final-block fine-tuning also supported. |
| `frame_cnn_v1` | **Frame CNN** | `REAL` (0), `FAKE` (1) | 6,065 | `encoder[5]` (final ReLU) | Default experimental video baseline. Three `3×3` stride-2 conv stages (`3→8→16→32`), ReLU, `AdaptiveAvgPool2d(1)`, linear `32→1` frame logit, and masked mean of valid frame logits. Permutation-invariant; no temporal reasoning. |
| `dense_swish_bilstm_v1` | **Dense-Swish CNN + Bi-LSTM** | `REAL` (0), `FAKE` (1) | 33,073 | `encoder` final SiLU | Compact adaptation (`models/hybrid.py`). Stem (`→16` ch) + DenseBlock1 (3 layers, growth 8, `16→40`) + `1×1` transition + `AvgPool2d(2)` (`→20`) + DenseBlock2 (`20→44`) + SiLU/AdaptiveAvgPool → 44-D frame vector. Packed 1-layer Bi-LSTM (`hidden=32`/dir → 64-D), masked temporal mean+max pool (`128-D`), dropout `0.2`, linear `128→1`. *Exact equivalence to Soundarya & Gururaj (2025) is not verified.* |
| `texture_cnn_v1` | **Texture CNN** | `REAL` (0), `FAKE` (1) | — | `encoder[-1]` | Concatenates centered RGB (`x - 0.5`) and high-pass residual (`4 * (x - avg_pool2d(x, 5))`) as 6-channel input through 3 stride-2 `Conv2d + GroupNorm(4) + SiLU` stages (`6→16→24→48`), crops inner `3/4` spatial region to reduce border padding bias, pools mean+std (`96→32→1`), and averages valid frame logits. |
| `transfer_video_cnn_v1` | **EfficientNet Video** | `REAL` (0), `FAKE` (1) | — | `encoder[7]` | Frozen ImageNet `efficientnet_b0.features[:8]` extracting mean+std features from stages 3 and 7 (`720-D`), followed by `LayerNorm(720) → Dropout(0.3) → Linear(720, 1)` and masked frame-logit averaging. Supports pre-cached frame features (`encode_batch`). |
| `meso4` | **Meso4** | `REAL` (0), `FAKE` (1) | 27,898 | `conv4` | Four conv blocks (`3→8`, `8→8`, `8→16`, `16→16`) on `256×256` face crops scaled to `[-1, 1]`, sharing `bn1`/`bn2` across block pairs, `1024→16→2` FC head (`logit_fake - logit_real`), averaged across valid frames. *Training provenance and accuracy unverified locally.* |

* **Image vs. Video output rules:** Image inference applies **softmax** across 3 logits (`REAL`, `AI_GENERATED`, `MANIPULATED`). Video inference applies **sigmoid** to the clip-level logit and thresholds against the checkpoint's stored `threshold` (`0.5` by default). All scores are uncalibrated.

---

## 2. Active & Historical Checkpoints on Disk

### Preferred Defaults (`configs/inference-defaults.json`) and Demo (`demo/manifest.json`)

| Role | Checkpoint Path | Architecture | SHA-256 | Threshold / Notes |
|---|---|---|---|---|
| **Default Image** | `outputs/finalization/image-cached/checkpoints/best.pt` | `image_efficientnet_b0_v1` | `fcc590f75dab68caee1b336127099d4c2f78b212f7da95d928abc18fa4e0f40d` | 9/18 test images correct; source/identity groups unavailable. (`outputs/image/sid-pilot` is discovered by `studio_analysis.catalog` glob; pass `DEEPTRACE_IMAGE_CHECKPOINT` to load `outputs/finalization/image-cached/checkpoints/best.pt` directly in Studio.) |
| **Default Video** | `outputs/finalization/video-frame/checkpoints/best.pt` | `frame_cnn_v1` | `c5d745a9b9a4481dea5cccc039573cedf8c357deb6a9b8fcd940e9db3a1fc48a` | `threshold=0.5`, 28,144 bytes; missed all 11 test fakes (0% recall). |
| **Review Demo Video** | `outputs/video-retraining/frame-42/checkpoints/best.pt` | `frame_cnn_v1` | `0cd45e6044045d03e311ed930a5d3738820e6db50a6cc59733ea3ac7b0d162a7` | `threshold=0.48462143540382385`; caught 3/11 fakes, flagged 6/10 reals. Selectable as **Frame CNN · frame-42**. |

### Additional Local Checkpoints (`outputs/`)

* **Finalization comparisons:** `outputs/finalization/image-finetune/checkpoints/best.pt`, `outputs/finalization/video-hybrid/checkpoints/best.pt` (plus resumable `last.pt` in `image-cached` and `video-frame`).
* **Recall-focused retraining:** `outputs/video-retraining/{hybrid-42,texture-42,transfer-42}/checkpoints/best.pt` (plus `frame-42/checkpoints/last.pt`).
* **Earlier Image Pilot:** `outputs/image/sid-pilot/checkpoints/best.pt` (`d79ace5f11a366fe07800b1f2ff1545dab5d4fb5972923bb5252c1bf687845b3`, epoch 5, 16,348,218 bytes).
* **Earlier SDFVD2 Pilots:**
  * `outputs/sdfvd2-baseline-run/checkpoints/best.pt` (`47580740d6f20d6c0bce9bc16b4204e2d3393d7594374ea712563a22a0792d67`, epoch 1, 8 full frames `128×128`).
  * `outputs/sdfvd2-hybrid-pilot/checkpoints/best.pt` (`beee8ebd15f24ec16e936c43ab40ba823fda035f28c615a3b374892ce2afde9c`, epoch 2, original full-frame bundle).
  * `outputs/sdfvd2-hybrid-letterbox-run/checkpoints/best.pt` (`74bd01441354f416a8dfd82bef64cb05613c4cebb6452548dd95dda355cb3b89`, epoch 2, letterbox bundle).
* **Meso4 (unverified provenance):** `outputs/trained-meso4/checkpoints/best.pt` (`08422d5f45bfff76128c66cc3c0531ac74b1efd7316a01e0a0a6c4f88cd19fa4`, epoch 100 claimed).
* **Synthetic Fixture Checkpoint:** `outputs/review-checkpoint-ready/training/checkpoints/best.pt` (`kind="synthetic_software_test"`).

---

## 3. Local Datasets & Frozen Bundles

| Dataset / Artifact | Contents & Split | Provenance & Limitations |
|---|---|---|
| **SID-Set preview** (`data/image/sid-preview-pilot/`, manifest `data/image/sid-pilot-manifest/`) | 90 publisher dataset-viewer JPEG previews (30/class). Split: **54 train (18/class), 18 val (6/class), 18 test (6/class)**. `224×224` center crop from `256` short-side bicubic resize. | CC BY 4.0 recorded ([Hugging Face](https://huggingface.co/datasets/saberzl/SID_Set)); full dataset is ~140 GB. Bundle ID `d3bcf8ca849a0b9f71ceb58501ff8c2702f4a72ae77e43c56e4def229b4332a8`. Sampled from **upstream training split only** using `--allow-ungrouped`; all 90 samples flag missing source/identity relationships. Zero near-duplicates found at perceptual Hamming distance `<= 6`. |
| **SDFVD2 pilot** (`data/sdfvd2/`, bundles `outputs/sdfvd2-fullframe-pilot`, `outputs/sdfvd2-letterbox-pilot`) | 106 clips (53 real, 53 fake). Split: **64 train (27 real / 37 fake), 21 val (16 real / 5 fake), 21 test (10 real / 11 fake)**. Finalization uses 8 full-frame letterboxed `128×128` frames (`min_valid_frames=4`). | CC BY 4.0 recorded ([Mendeley Data](https://data.mendeley.com/datasets/zzb7jyy8w8/1)). Labels from publisher real/fake folders. Known source groups used; verified identity groups and perceptual near-duplicate checks remain incomplete. Face-mode attempt `outputs/sdfvd2-pilot` was **rejected** (11/106 clips failed min face frames). Bundle IDs: fullframe `4ca1ac32...`, letterbox `6e024707...`. |
| **Meso4 local manifest** (`data/research-mesonet/`) | 6 manifest rows (2 train, 2 val, 2 test) claiming FaceForensics++ / DMB provenance. | **Incomplete:** all 6 referenced `sequence.npz` files are missing; original training run cannot be verified or reproduced. |
| **Review demo clips** (`demo/videos/`) | 4 lossless AVI reconstructions of 8 prepared SDFVD2 holdout frames (`real_v5.avi`, `fake_vs36.avi`, `real_v3.avi`, `fake_vs2.avi`). | Demonstration only, pinned in `demo/manifest.json`, kept outside Git. |
| **Software fixtures** (`data/sample.py`) | 18 geometric animations across 9 source groups (`fixture_control=0`, `fixture_modified=1`), `kind="synthetic_software_test"`. | Software testing only. (`outputs/review-checkpoint-20261009/dataset` has historical prepared hash mismatches; `review-checkpoint-ready` passes.) |

---

## 4. Candidate Future Datasets & Acquisition Policy

Research candidates identified for future expansion (not automatically downloaded):

| Modality | Candidate | Official Access & Constraints | Intended Role |
|---|---|---|---|
| **Video** | **FaceForensics++** | Maintainer access form + Terms of Service ([GitHub](https://github.com/ondyari/FaceForensics), [ToS PDF](https://kaldir.vc.in.tum.de/faceforensics_tos.pdf)); non-commercial research/education. | Recommended initial RGB-video benchmark with clear original-to-manipulated source links. |
| **Video** | **Celeb-DF** | Maintainer request form + terms ([GitHub](https://github.com/yuezunli/celeb-deepfakeforensics)); official test list. | External evaluation or alternative authorized corpus. |
| **Video** | **DFDC** | Meta dataset page & access terms ([Meta AI](https://ai.meta.com/datasets/dfdc/)). | Larger-scale benchmark after storage/compute verification. |
| **Video** | **UADFV** | Original maintainers; verify official source/terms before use. | Smaller conditional alternative. |
| **Video/NIR** | **ForgeryNIR** | Near-infrared generated/source images ([GitHub](https://github.com/AEP-WYK/forgerynir)). | Separate NIR extension only; do not mix with RGB or substitute DeepfakeNIR silently. |
| **Image** | **GenImage** | AI-generated + ImageNet nature images ([GitHub](https://github.com/GenImage-Dataset/GenImage)); no manipulation class. | Future cross-generator benchmark (review ImageNet terms). |
| **Image** | **DGM⁴** | Multimodal human-centric news ([GitHub](https://github.com/rshaojimmy/MultiModal-DeepFake), [HF](https://huggingface.co/datasets/rshaojimmy/DGM4)); Apache 2.0 metadata does not clear underlying news photos. | Future manipulation coverage (must exclude text-only fake labels from `MANIPULATED`). |
| **Image** | **DEFACTO** | Copy-move, splicing, removal, morphing ([Site](https://defactodataset.github.io/)); access request; underlying COCO rights apply. | Future manipulation coverage after access review. |

### Procedure for Adding Legitimate Data
1. Confirm official access terms, preserve license/attribution, and begin with a small curated subset.
2. Export verified annotations (never infer truth from filenames). Keep official test splits isolated rather than repartitioning them.
3. Populate `provenance.json` with `labels_verified: true` only after verifying annotations and terms.
4. Prepare a new frozen bundle/manifest, inspect `quality_report.{json,md}`, class balance, exclusions, and face-crop galleries before training.

---

## 5. Annotation Schemas & Integrity Controls

### Video Schema (`deeptrace dataset`)
* **CSV header:** `video_id,relative_path,dataset,label,label_source,source_group_id,identity_group_id`
* **Labels:** `real=0`, `fake=1` (or `fixture_control=0`, `fixture_modified=1` for synthetic tests). Multiple donor/source/identity IDs are `|`-separated.
* **Checks:** Safe IDs (`[A-Za-z0-9_-]`), root-contained paths, readable decoding through the final sampled frame, exact-byte duplicate detection (same-label duplicates excluded; conflicting labels reject the bundle).
* **Splitting (`data/splits.py`):** Transitive connected components over `source_group_id`, `identity_group_id`, and exact-byte duplicates are assigned deterministically (seed `42`, target `60/20/20` group counts, minimum 3 independent groups; non-stratified). Requires both classes in training.
* **Tensor validation (`VideoDataset`):** Verifies bundle SHA-256, `sequence.npz` bytes, stable `prepared_manifest_digest` (excluding elapsed time), shape, dtype, finite `[0,1]` range, and masks on load.

### Image Schema (`python -m deeptrace.image prepare`)
* **Required CSV columns:** `sample_id,relative_path,label,label_source` (`0 REAL`, `1 AI_GENERATED`, `2 MANIPULATED`).
* **Optional CSV columns:** `source_group,identity_group,official_split,uncertain` (templates in `configs/image-annotations-template.csv` and `configs/image-provenance-template.json`).
* **Checks & Splitting:** Validates file bytes, decoded-pixel hashes (excluding exact duplicates and conflicting labels), and 63-bit DCT perceptual hashes (`phash`, default Hamming distance `<= 6`). Forms transitive union over near-duplicates + source/identity groups, and searches deterministic `60/20/20` partitions preserving all 3 classes in every split (capped at 5,000 samples due to quadratic near-match comparison).
* **Known limits:** Haar crop quality is unbenchmarked on large research corpora; perceptual hashing is approximate and does not perform face/identity recognition; automatic cross-dataset identity matching is not implemented.
