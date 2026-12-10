# DeepTrace AI — Technical Working Guide

Audit date: 2026-11-04. Repository: `/home/om/Downloads/deeptrace`.

## 1. Scope, evidence, and current implementation

DeepTrace AI is a local research prototype with separate video and image classification pipelines sharing a Streamlit application. Video models produce one binary fake score per sequence. The image pipeline uses EfficientNet-B0 to classify `REAL`, `AI_GENERATED`, and `MANIPULATED`. Both have Grad-CAM implementations. The code and saved small-data evaluations establish functional software, not reliable forensic detection.

This guide follows the current working tree, including pre-existing uncommitted changes. Source references use repository-relative `path:line` locations as observed during this audit. JSON artifacts are cited by path and field; line positions can change when regenerated. External dataset descriptions and paper claims are treated as recorded provenance, not independently verified facts.

Terminology throughout this guide:

| Status | Meaning |
|---|---|
| Implemented | Executable source exists. |
| Trained | Saved optimization history/checkpoint evidence exists; the strength of that evidence must still be assessed. |
| Tested | A specific software test or dataset evaluation has evidence. Software tests do not measure detection generalization. |
| Production-ready | Reliability and operational suitability have been established. This audit does **not** establish this for any detector. |
| **NOT VERIFIED** | Available source/artifacts cannot substantiate the claim. |

Read-only audit actions included source inspection, restricted `torch.load(..., weights_only=True)` loading of registered checkpoints, registry checksum/provenance validation, loading every row of every frozen video bundle through `VideoDataset`, validating the image manifest and image hashes, in-memory forwards for all four research video checkpoints, and one image prediction with Grad-CAM without an output destination. No training, downloads, report regeneration, browser runs, or test-suite execution were performed during this audit. Python bytecode writing was disabled for runtime inspection. Historical tests are explicitly identified below. Only this guide was created.

Important outcome: four research video checkpoints are registered and loadable, but they represent **three** architectures: one FrameCNN, two DenseSwishBiLSTM runs, and one Meso4. There are also five registered synthetic fixture checkpoints and one separate image best checkpoint. Thus “four checkpoints” refers to the research video selector, not every weight file in the repository. Evidence: `prototype.checkpoint_catalog` (`src/deeptrace/prototype.py:109`), `models.ARCHITECTURES` (`src/deeptrace/models/__init__.py:6`), and direct audit loading.

## 2. Complete video workflow

1. **Start the application.** `app.py:5` resolves the project directory, adds `src` to the import path, and invokes `dashboard.main`. The launcher is `scripts/launch-prototype.sh`; it uses `.venv-review/bin/python -m streamlit run app.py`. `.streamlit/config.toml` configures localhost `127.0.0.1:8501`, a 100 MiB server upload limit, and disabled usage statistics.
2. **Choose Video Detection and a mode.** `dashboard.main` (`src/deeptrace/dashboard.py:343`) discovers local checkpoint summaries, checks compatibility, and exposes research inference if compatible research entries exist. Synthetic demonstration is a separate mode. Research sorting explicitly favors `sdfvd2-hybrid-letterbox-run` (`dashboard.py:369`). This is a UI ordering policy, not a quality ranking established by results.
3. **Upload a supported video.** `video_analysis` (`dashboard.py:102`) accepts MP4, AVI, MOV, MKV, and WEBM. `prototype.save_upload` (`prototype.py:29`) strips supplied directories from the name, streams bytes in 1 MiB chunks to a unique local workspace, enforces the file-size limit, and inspects the saved file. File extension alone does not guarantee codec support.
4. **Validate and preview.** `pipeline.inspect_video` (`src/deeptrace/pipeline.py:72`) checks existence, size, decoder access, positive finite metadata, duration, frame count, resolution, and first-frame decoding. It records SHA-256, FPS, dimensions, and nominal duration. Default limits in `Config` (`pipeline.py:20`) are 100 MiB, 300 seconds, 18,000 decoded frames, 8,294,400 pixels, and 180 seconds processing time. `prototype.first_frame` (`prototype.py:56`) converts BGR to RGB for preview.
5. **Select exploratory preprocessing.** The UI offers full-frame/face mode, 1–32 sampled frames (default 16), and sizes 256/224/128/64 (`dashboard.py:133`). These settings control the initial prepared gallery. They do not override the selected model checkpoint's own preprocessing.
6. **Choose chronological sample positions.** `pipeline.sample_indices` (`pipeline.py:108`) uses integer `linspace` over the advertised frame count, requesting at most the number of available frames. Short clips are not duplicated. Decoding proceeds sequentially to the last selected frame (`preprocess`, `pipeline.py:150`). If decoding ends early after some readable frames, the current implementation resamples the readable prefix once, preserves the time budget, and emits a partial-content warning (`pipeline.py:175`, `pipeline.py:234`). A second inconsistent decode is rejected.
7. **Optionally locate a face.** `load_face_detector` (`pipeline.py:115`) loads OpenCV's Haar frontal-face cascade. Large frames are reduced to a maximum dimension of 640 for detection and boxes are mapped back. `select_face` (`pipeline.py:136`) starts with the largest face, then follows the best overlap with the previous box only if IoU is at least 0.1. A 15% margin is the default. Failed detections/associations are excluded as `no_face` or `track_lost`. This is simple box association, not identity recognition or landmark alignment.
8. **Prepare tensors.** `preprocess` (`pipeline.py:210`) crops the selected region or whole frame, preserves aspect ratio by resizing and black letterboxing to a square, converts BGR to RGB, divides by 255, and stores float32 `[T,3,H,W]`. Zero padding fills unused sequence positions; a boolean `[T]` mask marks valid frames. The configured minimum number of valid frames must be reached. The current pipeline's default is 16 frames at 224 pixels, full-frame mode, minimum one; individual checkpoints differ.
9. **Save preparation evidence.** `pipeline.py:244–263` writes chronological frame PNGs, `sequence.npz` containing frames/mask/length/indices/timestamps, `manifest.json`, and a preparation HTML report. Timestamps are `frame_index / nominal_fps`; exact variable-frame-rate timing is unsupported. Preparation manifests initially say `model_status: not_trained` and `prediction: null`, referring to that preparation operation, not the entire repository.
10. **Run the selected checkpoint.** `prototype.run_research_model` (`prototype.py:171`) calls `approved_checkpoint` and `training.predict_video` (`src/deeptrace/training.py:305`). Inference creates a fresh child directory and **preprocesses the uploaded video again using checkpoint settings**. It loads the saved tensors, adds a batch dimension, runs the model in evaluation mode, computes `sigmoid(video_logit)`, and compares it with the checkpoint threshold. The research mapping is real=0/fake=1; all four current research checkpoints use 0.5.
11. **Explain and display.** `predict_video` attempts Grad-CAM; the dashboard service additionally calls `add_explanation` (`prototype.py:157`). `display_prediction` (`dashboard.py:202`) shows REAL/FAKE, fake score, its complement as the real score, checkpoint, threshold, warnings, and overlays. These complementary numbers are uncalibrated scores, not independently measured probabilities of authenticity.
12. **Export results.** `prototype.write_report` (`prototype.py:229`) creates `analysis_report.json`, `.md`, and `.html`; `dashboard.downloads` (`dashboard.py:44`) exposes them. Workspaces are unique by session and UUID under `outputs/web` unless `DEEPTRACE_UI_OUTPUT_ROOT` overrides the root (`dashboard.py:362`). The dashboard HTML embeds preparation images. Prediction artifacts reside in the model's child inference directory.

Synthetic demonstration uses the uploaded clip only for preparation. `run_fixture_model` (`prototype.py:187`) creates a separate geometric video and scores it with an explicit synthetic checkpoint. Its output concerns a constructed rectangle edit, not human deepfakes; its score must never be presented as research accuracy (`data/sample.py:9`, `training.authorize_kind`, `training.py:90`).

## 3. Video dashboard sections

The source has **six** navigation pages (`dashboard.py:15`). The three main operational sections requested here are:

| Main section | What the user sees and what actually runs |
|---|---|
| Video Analysis | Upload, metadata, preview/player, preparation controls, detector selection, Analyze Video, prediction, and downloads. Runs preparation first, then selected research inference if preparation succeeds. `video_analysis`, `dashboard.py:102`. |
| Extracted Frames | Chronological four-column gallery, count, dimensions, extraction mode, nominal timestamps, exclusions, and local output path. Shows the initial preparation, not necessarily the frames used by the selected checkpoint. `extracted_frames`, `dashboard.py:167`. |
| CNN Model / Deepfake Detection & CNN Model | Architecture inspection, parameter count, local registry refresh, unavailable-checkpoint errors, research checkpoint selection, rerun detection, fixture execution, and terminal training guidance. Architecture inspection constructs a fresh model; it does not select or train the inference checkpoint. `cnn_model`, `dashboard.py:225`. |

The other pages are **Overview** (`overview`, `dashboard.py:71`), **Research Architecture** (`architecture`, `dashboard.py:311`), and **Implementation Status** (`implementation_status`, `dashboard.py:333`). Overview counts source files and compatible research entries. Research Architecture renders a Graphviz component diagram and preserved paper metadata. Implementation Status displays `implementation_status.json`, whose 2026-10-09 claims are stale relative to current hybrid, explainability, dataset, and image implementations. Diagram colors and “active” labels are presentation, not empirical validation.

## 4. Four research video checkpoints: exact identity and evidence

The audit checked registered file hashes and strict state-dictionary compatibility. All four loaded and returned a `[1]` logit for an in-memory `[1,2,3,64,64]` test input with a valid mask. That is an execution check, not accuracy evaluation. Parameter counts below are from the loaded models.

| Checkpoint under repository root | Actual architecture | Parameters | Saved selection / preprocessing | Training evidence and limits |
|---|---|---:|---|---|
| `outputs/sdfvd2-baseline-run/checkpoints/best.pt` | `frame_cnn_v1` / `FrameCNN` | 6,065 | Best epoch 1; 8 full frames, 128×128, minimum 4 | Summary records 5 epochs run; configured maximum 20. History, validation metrics, and test results exist. No LSTM or Dense-Swish encoder. |
| `outputs/sdfvd2-hybrid-pilot/checkpoints/best.pt` | `dense_swish_bilstm_v1` / `DenseSwishBiLSTM` | 33,073 | Best epoch 2; 8 full frames, 128×128, minimum 4 | Summary records 6 epochs run, maximum 20. Uses original full-frame frozen bundle. Shares architecture with the next entry; separate weights and bundle. |
| `outputs/sdfvd2-hybrid-letterbox-run/checkpoints/best.pt` | `dense_swish_bilstm_v1` / `DenseSwishBiLSTM` | 33,073 | Best epoch 2; 8 full frames, 128×128, minimum 4 | Summary records 6 epochs run, maximum 20. Uses letterbox frozen bundle. Preferred in current UI ordering despite weak saved test performance. |
| `outputs/trained-meso4/checkpoints/best.pt` | `meso4` / `Meso4` | 27,898 | Checkpoint epoch 100; 16 face frames, 256×256, minimum 1 | Summary claims 100 epochs. Compatible weights exist, but all six referenced prepared dataset sequences are absent; no history or validation/test metrics were found in this run directory. Actual dataset training provenance and claimed optimization history are **NOT VERIFIED**. |

For each row, evidence is the adjacent `summary.json` and `config.json`, checkpoint fields `architecture`, `epoch`, `preprocessing`, `training_config`, and `state_dict`, plus the strict loader (`training.py:113`). Selected tensor evidence: FrameCNN has `head.weight [1,32]`; hybrids have encoder dense-layer weights and bidirectional LSTM weights; Meso4 has `conv1.weight [8,3,3,3]`, `conv4.weight [16,16,5,5]`, `fc1.weight [16,1024]`, and `fc2.weight [2,16]`.

Checkpoint SHA-256 values observed:

| Entry | SHA-256 |
|---|---|
| FrameCNN baseline | `47580740d6f20d6c0bce9bc16b4204e2d3393d7594374ea712563a22a0792d67` |
| Original hybrid | `beee8ebd15f24ec16e936c43ab40ba823fda035f28c615a3b374892ce2afde9c` |
| Letterbox hybrid | `74bd01441354f416a8dfd82bef64cb05613c4cebb6452548dd95dda355cb3b89` |
| Meso4 | `08422d5f45bfff76128c66cc3c0531ac74b1efd7316a01e0a0a6c4f88cd19fa4` |

Registry acceptance checks summary status, size ≤64 MiB, hash, provenance kind, matching bundle metadata, label mapping, known architecture, strict weight loading, and a threshold between zero and one (`prototype.py:109–154`, `training.py:113–135`). It does not establish scientific provenance. In particular, `load_bundle` verifies metadata files, not all prepared sequences (`data/manifest.py:131`); Meso4 therefore appears available despite missing training tensors.

The five synthetic checkpoint entries are under `outputs/cli-fixture-training`, `outputs/my-review/training`, and `outputs/review-checkpoint-{20261009,final,ready}/training`. They are FrameCNN software fixtures, not additional research detectors. Image runs use `image_summary.json` deliberately to avoid entering the video registry (`image/training.py:181`).

## 5. Individual video architectures and spatial/temporal features

### Frame CNN

`FrameCNN` (`src/deeptrace/models/baseline.py:6`) applies three 3×3 stride-2 convolutions with channels 3→8→16→32, ReLU after each, and adaptive global average pooling. A linear 32→1 head produces a logit for each valid frame. It averages these logits by video, excluding padded frames (`baseline.py:19`). Sigmoid is applied later by inference.

Plain explanation: each frame is summarized independently and the summaries are combined. It has no mechanism to learn frame order or motion. Permuting valid frames does not change its evaluation-mode mean aggregation. Its Grad-CAM target is the final ReLU, `encoder[5]`.

### Dense-Swish-CNN

`DenseSwishCNN` (`models/hybrid.py:27`) is a compact custom encoder, trained from scratch in this video training path. A convolution/BatchNorm/SiLU stem produces 16 channels at half resolution. Each `DenseLayer` (`hybrid.py:12`) computes BatchNorm→SiLU→3×3 convolution, then concatenates eight new channels with its input. The first three-layer dense block grows 16→40 channels; a 1×1 transition compresses 40→20 and average-pools by two. The second three-layer block grows 20→44. Final BatchNorm, SiLU, and adaptive average pooling produce a **44-value vector per valid frame**.

Dense connections retain earlier features through concatenation. Swish/SiLU is the activation `x × sigmoid(x)`. These operations extract **spatial** patterns within each frame; they do not themselves compare time steps. For 128×128 input, the final spatial activation is 44×32×32, following the two downsampling stages. This is a code-derived dimension, not an observed detection capability.

The module docstring explicitly calls it an adaptation and says the paper's exact encoder is not verified (`hybrid.py:1–5`). Exact paper reproduction is **NOT VERIFIED**, regardless of the UI's “Paper Architecture” label.

### Bi-LSTM and the hybrid sequence classifier

`DenseSwishBiLSTM` (`hybrid.py:49`) couples the 44-feature frame encoder to a one-layer bidirectional LSTM with hidden size 32 per direction. The LSTM produces 64 values at each valid time step. Bidirectional means it processes the sampled sequence in forward and reverse order; therefore this implementation uses the available clip as a whole rather than causal live streaming.

`forward` (`hybrid.py:61`) validates `[B,T,3,H,W]` frames and boolean `[B,T]` masks, rejects sequences with no valid frames, and encodes only `frames[mask]`. It compacts valid feature vectors into chronological prefixes, packs them with `pack_padded_sequence`, runs the LSTM, and unpacks the result. Padded frames never enter the encoder or LSTM. Masked temporal mean and max pool the 64-value outputs into two vectors; concatenating them gives 128 values. Dropout 0.2 and a 128→1 linear head produce the video logit.

Plain explanation: the CNN describes what appears in each sampled picture; the LSTM learns relationships among those descriptions over time. Mean pooling summarizes the sequence and max pooling retains strong activations. This is learned temporal modeling, not optical flow, explicit blinking measurement, lip synchronization, audio analysis, or a guarantee that motion inconsistencies are detected. No such dedicated analyses occur in this forward path. Frame indices/timestamps are stored but are not supplied as LSTM input (`data/dataset.py:28–35`).

### Meso4

`Meso4` (`models/mesonet.py:15`) processes valid frames independently. It resizes input internally to 256×256 and maps `[0,1]` to `[-1,1]` (`forward_frames`, `mesonet.py:51`). Four convolution blocks use 3→8 (3×3), 8→8 (5×5), 8→16 (5×5), and 16→16 (5×5). Each uses ReLU, BatchNorm, and pooling: 2×2 after the first three, 4×4 after the fourth. The final tensor is 16×8×8. Dropout 0.5, a 1024→16 linear layer, LeakyReLU(0.1), dropout, and a 16→2 layer yield real/fake logits.

The binary frame logit is `logit_fake − logit_real`; its sigmoid equals the fake component of a two-class softmax for that frame. `forward` averages valid frame logits per video (`mesonet.py:97`). It has no recurrent temporal model. Its Grad-CAM target is `conv4`.

This implementation shares the same eight-channel `bn1` between blocks 1/2 and the same sixteen-channel `bn2` between blocks 3/4 (`mesonet.py:65–83`). That is actual code behavior and relevant when comparing external Meso4 weights. Exact equivalence to the cited original paper and external pretrained weight origin are **NOT VERIFIED**. The docstring's “calibrated” aggregation wording is unsupported by a calibration routine; the operation is an arithmetic mean of logits.

## 6. Image architecture and complete workflow

The independent image pipeline lives under `src/deeptrace/image/`. `preprocessing.CLASSES` (`image/preprocessing.py:10`) fixes the output order to REAL=0, AI_GENERATED=1, MANIPULATED=2. These training labels are distinct from binary video labels. The image UI groups either non-REAL class under a FAKE heading while retaining the actual predicted three-class type (`image/dashboard.py:45–54`). It does not run a second binary classifier.

`image.model.build_model` (`image/model.py:11`) constructs torchvision EfficientNet-B0 with either explicit ImageNet initialization (`IMAGENET1K_V1`) or explicit random initialization. Download failure raises an error; there is no silent fallback. The feature extractor is torchvision's EfficientNet-B0; this repository does not reimplement its internal blocks. The loaded model has a 1,280-feature classifier input, dropout 0.2, and a replacement linear 1280→3 head. Audit inspection counted **4,011,391 total parameters** and **3,843 trainable parameters** with the saved frozen-backbone policy. `outputs/image/sid-pilot/config.json` and the checkpoint record `initialization: imagenet`, `freeze_backbone: true`; the best checkpoint is epoch 5. Historical ImageNet initialization is recorded, not a new download performed by this audit.

Workflow:

1. `image.dashboard.render` (`image/dashboard.py:10`) discovers `outputs/image/**/checkpoints/best.pt`, or uses `DEEPTRACE_IMAGE_CHECKPOINT`. It requires a checkpoint and accepts one still image.
2. `image.preprocessing.image_bytes` and `load_image` (`image/preprocessing.py:41`, `:59`) enforce default limits of 20 MiB and 25 million pixels, verify and fully decode JPEG/PNG/WebP/BMP/single-frame TIFF, reject animated/multipage images, correct EXIF orientation, composite transparency on white, and convert to RGB.
3. `model_view` (`image/preprocessing.py:82`) scales the short side to 256 with bicubic interpolation, then center-crops 224×224 by default. Extreme-aspect-ratio resizing is bounded. Unlike video preprocessing, it center-crops rather than letterboxing.
4. `preprocess` (`image/preprocessing.py:94`) converts to float32 CHW, divides by 255, then normalizes RGB with mean `(0.485,0.456,0.406)` and standard deviation `(0.229,0.224,0.225)`.
5. `image.model.load_checkpoint` (`image/model.py:29`) validates file size ≤150 MiB, format, architecture, classes, completed epoch, provenance kind, policy, and strict state-dictionary loading. Rebuilding with random initialization during loading avoids downloading ImageNet weights; the saved state replaces initialization. This does not mean predictions use a random untrained model.
6. `image.inference.predict` (`image/inference.py:33`) runs three logits through softmax. The largest probability selects the class and the displayed confidence. Scores sum to one but have no established calibration.
7. With explanation enabled, `image.inference.grad_cam` (`image/inference.py:14`) targets the predicted class, returns a heatmap, and blends it with the exact center crop. The UI shows original, crop, heatmap, overlay, probability table, and limitation warning. It keys stored results to the image bytes and checkpoint hash (`image/dashboard.py:30`) to invalidate results after either changes.
8. CLI prediction with an output directory saves `original.png`, `model_view.png`, `heatmap.png`, `overlay.png`, and `prediction.json`; without an output directory, prediction returns results in memory (`image/inference.py:51`). The image UI uses that in-memory path.

The image checkpoint is `outputs/image/sid-pilot/checkpoints/best.pt`, SHA-256 `d79ace5f11a366fe07800b1f2ff1545dab5d4fb5972923bb5252c1bf687845b3`. The audit validated its manifest and performed an in-memory image prediction with Grad-CAM. This verifies execution, not class correctness or generalization.

## 7. Data, training, checkpoint generation, and evaluation

### Video data and integrity

`prepare_dataset` (`data/manifest.py:18`) requires explicit annotated labels, label sources, dataset/provenance fields, safe relative paths, unique IDs, readable videos, and source/identity groups unless explicitly allowing unknown groups. For research it requires `labels_verified: true`, which is an attestation in metadata, not automatic forensic verification. It excludes exact duplicates and rejects conflicts. `connected_groups` and `assign_splits` (`data/splits.py:9`, `:35`) connect known source, identity, and exact-byte duplicate relationships before deterministic group splitting. This is not random frame splitting and is not stratified by class.

Frozen bundles hash manifests, configurations, provenance, and split CSVs (`data/manifest.py:121`). `VideoDataset.__getitem__` (`data/dataset.py:18`) additionally checks tensor and prepared-manifest hashes, policy/source agreement, shape/dtype, length, finite values, range, and masks. `prepared_manifest_digest` excludes observational elapsed time (`common.py:15`).

Actual local research artifacts:

| Dataset/bundle | Verified contents and limitations |
|---|---|
| `data/sdfvd2/annotations.csv`, `provenance.json` | Pilot provenance records 53 real + 53 fake original videos, labels checked against source archive class folders. It records 456 real/471 fake archive files versus a published 461/class description; these are provenance statements, not an independent external audit. Identity and near-duplicate content are **NOT VERIFIED**. |
| `outputs/sdfvd2-pilot/quality_report.json` | Rejected face-mode attempt: 95/106 videos prepared, 11 insufficient-face-frame failures. It is not an approved complete training bundle. |
| `outputs/sdfvd2-fullframe-pilot` | 106 prepared videos: train 64 (27 real/37 fake), validation 21 (16 real/5 fake), test 21 (10 real/11 fake). All 106 tensors passed current loader checks during this audit. Bundle ID `4ca1ac3264ba21aa63dbb9aefb01c95cdca2abcd7b8939b0f68bb7f50d1d30da`. |
| `outputs/sdfvd2-letterbox-pilot` and `outputs/sdfvd2-letterbox-pilot-20261030-031851` | Each has 106 readable tensors with the same split counts. Both expose bundle ID `6e024707acb8d53c5154eff584efd809e9bf5825733af78c5cf606bf647cf019`. They are duplicate bundle instances, not independent datasets. |
| `data/research-mesonet` | Six manifest rows, two each for train/validation/test. Its provenance claims FaceForensics++ / Deepfake Manipulation Benchmark, but all six `prepared/.../sequence.npz` files are absent. Original training media and reproducibility are **NOT VERIFIED**. |

All 106 full-frame pilot identities are unknown in the saved quality report. A passing connected-group audit therefore means no known group overlap, not proven identity independence. Synthetic data from `data/sample.py:9` consists of nine groups with two eight-frame MJPG animations per group, one with an added rectangle; it is explicitly software-only.

The audit loaded all rows of all nine local video bundles. Four valid synthetic bundles each passed 18 tensor loads; `outputs/review-checkpoint-20261009/dataset` failed all 18 due to prepared-artifact hash mismatches. All three SDFVD2 bundle instances passed 106 each. The MesoNet bundle failed all six due to missing files. These are current loader outcomes, not new model evaluations.

### Video training and checkpoint generation

`train_baseline` (`training.py:175`) serves all three registered video architectures despite its name. It seeds Python/NumPy/Torch, enables deterministic algorithms, configures threads/device (`configure`, `training.py:75`), loads a frozen bundle, and uses only train/validation partitions. Both classes are required for training. DataLoaders use zero workers; training shuffles and validation does not.

The loss is binary cross-entropy with logits, with optional positive weighting `real_count/fake_count` derived only from training. Validation uses unweighted BCE. AdamW updates weights. Lower validation loss selects `best.pt`; patience stops training after no improvement (`training.py:192–250`). Threshold is configured, not optimized or calibrated. Saved artifacts include configuration/environment/source fingerprint, epoch history, SVG loss curves, validation predictions/metrics, and a summary/checkpoint checksum. Atomic checkpoints store actual weights plus architecture, bundle, labels, preprocessing, epoch, threshold, and training config (`training.py:232`). `training_completed: true` is set on a selected epoch; alone it is not proof that an entire planned experiment completed.

SDFVD2 baseline recorded learning rate 0.0001; both hybrids recorded 0.0003. All used batch size 2, weight decay 0.0001, patience 4, seed 42, two CPU threads, class weighting, and 20 maximum epochs (adjacent run `config.json`). Meso4 metadata instead records 100 epochs, batch 16, learning rate 0.001, no weight decay or class weighting, patience 5; those records do not resolve its missing training evidence.

`evaluate_baseline` (`training.py:270`) evaluates validation/test only and requires the same frozen bundle ID and provenance kind as the checkpoint. Cross-dataset evaluation is not supported by this function. It writes scores, decisions, class metrics, false positive/negative IDs, and a report. Saved metadata says tests were not used for checkpoint selection; the standard training code likewise never loads test data for selection. Independent confirmation of every historical manual experiment is **NOT VERIFIED**.

### Saved video results

These are saved artifact results, not rerun by this audit. Accuracy and precision/recall/F1 use threshold 0.5; precision/recall/F1 below refer to the fake class. Confusion matrices have true rows and predicted columns ordered real/fake.

| Run / split | n | Accuracy | Precision | Recall | F1 | ROC-AUC | Confusion matrix |
|---|---:|---:|---:|---:|---:|---:|---|
| FrameCNN / validation | 21 | 0.7619 | null | 0 | 0 | 0.2625 | `[[16,0],[5,0]]` |
| FrameCNN / test | 21 | 0.4762 | null | 0 | 0 | 0.4818 | `[[10,0],[11,0]]` |
| Original hybrid / validation | 21 | 0.5714 | 0.1667 | 0.2000 | 0.1818 | 0.4125 | `[[11,5],[4,1]]` |
| Original hybrid / test | 21 | 0.4762 | 0.5000 | 0.5455 | 0.5217 | 0.5091 | `[[4,6],[5,6]]` |
| Letterbox hybrid / validation | 21 | 0.5714 | 0 | 0 | 0 | 0.4500 | `[[12,4],[5,0]]` |
| Letterbox hybrid / test | 21 | 0.2857 | 0.2500 | 0.1818 | 0.2105 | 0.3091 | `[[4,6],[9,2]]` |
| Meso4 | — | **NOT VERIFIED** | — | — | — | — | No corresponding validation/test result found. |

Validation sources: each SDFVD2 run's `validation_metrics.json`. Test sources: `outputs/sdfvd2-test-evaluation/metrics.json`, `outputs/sdfvd2-hybrid-test-evaluation/metrics.json`, and `outputs/sdfvd2-hybrid-letterbox-evaluation/metrics.json`. `outputs/sdfvd2-hybrid-original-test-comparison/metrics.json` repeats the original hybrid's test values; it is not another independent test set.

`binary_metrics` (`src/deeptrace/metrics.py:5`) computes accuracy, per-class precision/recall/F1/support, a confusion matrix, and tie-aware rank-based ROC-AUC. Undefined divisions produce null; AUC is null for single-class labels. Accuracy measures correct decisions; precision measures how many predicted fakes are fake; recall measures how many labeled fakes were found; F1 combines precision and recall; AUC measures score ranking across classes. Validation loss is also saved. The baseline's 76.19% validation accuracy came from predicting every validation video real, missing all five fakes. It is not evidence of useful fake detection.

### Image dataset, training, and saved results

The local SID-Set preview subset has 90 JPEG derivatives, 30 per class, from publisher training rows. `image/acquire.py:33` implements bounded acquisition with publisher numeric labels rather than filename inference. Saved attribution/license statements are in `data/image/sid-preview-pilot/provenance.json` and its publisher dataset card. Official validation/test images were not downloaded. Original-source authenticity, license scope beyond the recorded declaration, and complete paper dataset coverage are **NOT VERIFIED**.

`prepare_manifest` (`image/data.py:37`) checks labels, provenance, image safety, paths, exact bytes, decoded-pixel hashes, and a DCT perceptual hash (`phash`, `image/data.py:31`). It connects declared source/identity relations and near matches, excludes exact duplicates or conflicting duplicate labels, and searches deterministic group partitions approximating 60/20/20 while retaining all classes in every split. Default perceptual-hash Hamming-distance threshold is six. Similarity grouping is approximate.

`data/image/sid-pilot-manifest/manifest.json` has 54 training images (18/class), 18 validation (6/class), and 18 local test (6/class). Audit hash validation passed. Its quality report includes all 90, excludes none, detects zero near pairs, and flags **all 90** as lacking source/identity relationships, with `allow_ungrouped: true`. Zero detected pairs is not proof of no related-image leakage. Bundle ID: `d3bcf8ca849a0b9f71ceb58501ff8c2702f4a72ae77e43c56e4def229b4332a8`.

`image.training.train` (`image/training.py:102`) uses cross-entropy on three logits and AdamW over trainable parameters. With the frozen backbone, it keeps feature BatchNorm in evaluation mode (`image/training.py:132`). Preprocessing is deterministic; this dataset path has no training augmentation. The saved pilot used five epochs, batch 2, learning rate 0.001, weight decay 0.0001, patience 2, seed 42, two threads, and ImageNet initialization. Best validation log loss selects `best.pt`; `last.pt` additionally stores optimizer/RNG/history/best state for resume to a new output directory with matching bundle and config (`image/training.py:108–172`). Histories, validation metrics, and `image_summary.json` are saved.

`image.training.metrics` (`image/training.py:69`) computes argmax accuracy, mean per-class recall (balanced accuracy), macro-F1, multiclass log loss, confusion matrix, and class precision/recall/F1/support. Unlike binary metrics, zero-denominator class measures become 0. No image ROC-AUC or calibration metric is implemented here.

| Split | n | Accuracy | Balanced accuracy | Macro-F1 | Log loss | Confusion matrix (REAL, AI_GENERATED, MANIPULATED) |
|---|---:|---:|---:|---:|---:|---|
| Validation | 18 | 0.3889 | 0.3889 | 0.3762 | 0.9609 | `[[1,0,5],[3,3,0],[0,3,3]]` |
| Local test | 18 | 0.5000 | 0.5000 | 0.4930 | 0.9066 | `[[2,1,3],[2,4,0],[1,2,3]]` |

Sources: `outputs/image/sid-pilot/validation_metrics.json`, `image_summary.json`, and `outputs/image/sid-pilot-test/metrics.json`. Local-test class recalls are REAL 2/6, AI_GENERATED 4/6, MANIPULATED 3/6. These are small local holdouts of a sequential publisher training preview, not official benchmark performance. The saved training summary reports approximately 26.03 seconds and 553.61 MiB process peak RSS; these measurements apply to that run, not all hardware. `outputs/image/benchmark-pilot.json` is a short optimization benchmark whose weights were discarded, not an extra trained detector (`image/training.py:201`).

## 8. Grad-CAM and explainability

Grad-CAM uses spatially averaged gradients of a chosen class logit with respect to a late feature map as channel weights. It sums weighted activations, clips negative values with ReLU, resizes to input resolution, and normalizes the positive map. It explains sensitivity of the current model, including any spurious associations it learned; it does not certify edits or authenticity.

For video, `explain.grad_cam` (`src/deeptrace/explain.py:10`) targets the **video-level fake logit**, even if the final decision is real. The target layer is FrameCNN's last ReLU, the hybrid encoder's final SiLU, or Meso4's fourth convolution. It returns maps for all valid frames and relative importance from the absolute weighted-activation sum, normalized by the maximum. Importance is not a frame-level fake probability. `explain_prepared` (`explain.py:49`) saves up to eight evenly spaced overlay PNGs and `explanation.json`. Overlays use an OpenCV JET heatmap blended at alpha 0.45. Model padding is excluded.

For images, `image.inference.grad_cam` (`image/inference.py:14`) hooks `model.features[-1]` and targets the predicted class by default, with an optional explicit class index 0–2. It enables input gradients even with frozen backbone weights. It resizes the map to the center-cropped tensor and blends at 0.4. The explanation applies to the displayed model crop, not the uncropped original. Black maps can occur when no positive weighted activation survives ReLU; they are not evidence that the image is real.

Video explanation failures are best-effort and can be reported without hiding the prediction (`prototype.add_explanation`, `prototype.py:157`). Image prediction with explanation enabled propagates an explanation failure to the UI; CLI `--no-gradcam` uses plain inference (`image/__main__.py:30`). There is no verified localization benchmark, segmentation supervision, or causal explanation validation in the reviewed artifacts: these capabilities are **NOT VERIFIED**.

## 9. Actual repository structure and source map

This is a condensed inventory of existing directories and important files, not a proposed layout. Output subdirectories contain historical runs as well as current artifacts.

```text
deeptrace/
├── app.py
├── pyproject.toml
├── requirements-{phase1,review-cpu,prototype,prototype-lock,image}.txt
├── .streamlit/config.toml
├── .venv/ and .venv-review/
├── configs/
│   ├── phase1.json, dataset-{smoke,research,sdfvd2-pilot}.json
│   ├── train-{baseline,smoke,hybrid,hybrid-smoke,sdfvd2-hybrid-pilot}.json
│   └── image-train-pilot.json, image-annotations-template.csv,
│       image-provenance-template.json
├── data/
│   ├── sdfvd2/                 # annotation/provenance and local media tree
│   ├── research-mesonet/       # metadata/splits; prepared tensors absent
│   └── image/
│       ├── sid-preview-pilot/  # preview images, annotations, publisher evidence
│       └── sid-pilot-manifest/ # frozen image manifest and quality report
├── src/deeptrace/
│   ├── __init__.py, __main__.py, cli.py
│   ├── pipeline.py, prototype.py, dashboard.py
│   ├── training.py, metrics.py, explain.py
│   ├── common.py, report.py, demo.py, software_check.py
│   ├── data/{__init__,manifest,splits,dataset,sample}.py
│   ├── models/{__init__,baseline,hybrid,mesonet}.py
│   └── image/
│       ├── __init__.py, __main__.py, README.md
│       ├── acquire.py, data.py, preprocessing.py
│       ├── model.py, training.py, inference.py, dashboard.py
├── scripts/
│   ├── deeptrace, demo.sh, launch-prototype.sh
│   └── verify-{prototype,image}-browser.py
├── tests/test_{phase1,checkpoint,prototype,hybrid,image}.py
├── outputs/
│   ├── sdfvd2-{pilot,fullframe-pilot,letterbox-pilot,...}/
│   ├── sdfvd2-{baseline-run,hybrid-pilot,hybrid-letterbox-run}/
│   ├── sdfvd2-*-evaluation/, trained-meso4/
│   ├── cli-fixture-*/, my-review/, review-checkpoint-*/
│   ├── image/{sid-pilot,sid-pilot-test,...}/
│   └── upload-verification-*/ and other historical verification/demo outputs
├── docs/                       # guides, saved verification, maintenance evidence
├── README.md, PROJECT_STATUS.md, ARCHITECTURE.md
├── BUILD_REQUIREMENTS.md, NEXT_BUILDS.md, implementation_status.json
├── DeepTrace_AI_Full_Project_and_Literature_Review_Plan.md
├── DeepTrace_AI_Report updated(1).pdf and two root video recordings
└── WORKING_GUIDE.md
```

Important support files: `common.py:30` provides atomic JSON writing; `report.py:5` generates the original preparation HTML; `demo.py` generates demonstration video; `software_check.py:10` orchestrates a synthetic preparation/train/evaluate/predict round trip; `cli.py:11` defines video commands. The research plan and PDF are reference material, not proof of implementation or training results.

## 10. Technologies, dependencies, and working commands

Declarations are in `pyproject.toml:1`, `requirements-phase1.txt`, `requirements-review-cpu.txt`, `requirements-prototype.txt`, `requirements-prototype-lock.txt`, and `requirements-image.txt`.

| Technology | Actual role / declared version evidence |
|---|---|
| Python | Package requires ≥3.10; saved image run records Python 3.12.3. |
| NumPy | Arrays, normalization, NPZ tensors, metric calculations; project range ≥1.24,<2, CPU review pin 1.26.4. |
| OpenCV | Video decode, Haar detector, resize/crops, fixture encoding, perceptual DCT, heatmap overlays; range ≥4.6,<5, review pin 4.6.0.66. |
| PyTorch | Models, masked sequence operations, LSTM, autograd, optimizers, checkpoints, DataLoaders; 2.5.1, CPU requirements use 2.5.1+cpu. |
| torchvision | EfficientNet-B0 factory and ImageNet initialization; image requirements 0.20.1+cpu paired with Torch. |
| Pillow | Safe still-image decode, orientation, compositing, resize/crop; 11.3.0. |
| Streamlit | Local upload/dashboard/session state; 1.41.1. |
| Graphviz | Research architecture rendering; Python dependency 0.20.3. |
| PyArrow | Streamlit tabular dependency; 19.0.1. |
| pytest | Automated software tests; project range ≥7,<9, CPU review pin 7.4.4. |
| Playwright | Browser verification scripts; optional package pin 1.49.1. |
| setuptools | Packaging and `deeptrace` console entry point; build requires ≥68. |
| Standard library | pathlib, JSON/CSV, SHA-256, argparse, logging, tempfile, UUID, urllib, threading/concurrency, random, timing, resource reporting. |

Requirements declarations are not proof that every environment has identical installed versions. No external AI inference API is called by the reviewed prediction paths. Dataset acquisition can access Hugging Face, and ImageNet initialization can download weights during training. Video training accepts CPU/CUDA but audited runs are CPU; GPU behavior/performance is **NOT VERIFIED**. Image training has no device-transfer option in its current loop.

Examples below explain existing entry points; they were not executed as part of this read-only audit. Commands that write outputs require fresh destinations:

```bash
# Existing local application
bash scripts/launch-prototype.sh

# Video CLI discovery and metadata inspection
.venv-review/bin/python scripts/deeptrace --help
.venv-review/bin/python scripts/deeptrace inspect path/to/video.mp4

# Train/evaluate an existing frozen video bundle
.venv-review/bin/python scripts/deeptrace train --dataset outputs/sdfvd2-letterbox-pilot --config configs/train-sdfvd2-hybrid-pilot.json --output outputs/new-video-run
.venv-review/bin/python scripts/deeptrace evaluate --dataset outputs/sdfvd2-letterbox-pilot --checkpoint outputs/sdfvd2-hybrid-letterbox-run/checkpoints/best.pt --split test --output outputs/new-video-evaluation
.venv-review/bin/python scripts/deeptrace predict path/to/video.mp4 --checkpoint outputs/sdfvd2-hybrid-letterbox-run/checkpoints/best.pt --output outputs/new-video-prediction

# Independent image CLI (src import path supplied explicitly)
PYTHONPATH=src .venv-review/bin/python -m deeptrace.image --help
PYTHONPATH=src .venv-review/bin/python -m deeptrace.image train --manifest data/image/sid-pilot-manifest/manifest.json --config configs/image-train-pilot.json --output outputs/image/new-run
PYTHONPATH=src .venv-review/bin/python -m deeptrace.image evaluate --manifest data/image/sid-pilot-manifest/manifest.json --checkpoint outputs/image/sid-pilot/checkpoints/best.pt --split test --output outputs/image/new-evaluation
PYTHONPATH=src .venv-review/bin/python -m deeptrace.image predict path/to/image.jpg --checkpoint outputs/image/sid-pilot/checkpoints/best.pt --output outputs/image/new-prediction
```

Video command dispatch: `cli.main`, `cli.py:61`. Image commands: `image.__main__.main`, `image/__main__.py:10`. Preparation also requires annotation/provenance arguments; consult these parsers for supported options. No pretrained paper-exact Dense-Swish model is acquired by these commands.

## 11. Known bugs, mismatches, limitations, and incomplete work

1. **Meso4 provenance gap despite compatibility.** Its six prepared sequences are missing and no run history or evaluation metrics are present. Metadata claims and loadable tensors cannot substantiate training on FaceForensics++. Registry availability is therefore weaker than dataset reproducibility. Evidence: current audit, `data/research-mesonet`, `outputs/trained-meso4`, `prototype.py:88–154`, and `data/manifest.py:131`.
2. **UI checkpoint architecture label fallback.** `cnn_model` formats checkpoint names using `entry['config'].get('architecture', 'meso4')` (`dashboard.py:259`), but SDFVD2 run architectures are nested under `training_config`. Consequently FrameCNN/hybrid entries can be displayed with a misleading `meso4` suffix. Strict loader architectures remain correct. Architecture inspection is a separate, newly instantiated model and does not determine selected checkpoint inference.
3. **Paper/training labels overstate verification.** The UI labels the hybrid “Paper Architecture” and Meso4 “Trained & Active” (`dashboard.py:227–233`), while `hybrid.py:1–5` calls the encoder an adaptation and Meso4 lacks reproducible training data. Exact paper equivalence and Meso4 experimental performance are **NOT VERIFIED**.
4. **Gallery/inference preprocessing mismatch.** Exploratory preparation is saved at `workspace/prepared`; research inference prepares another sequence under a fresh child using checkpoint settings (`prototype.py:171`). The gallery remains tied to the exploratory manifest (`dashboard.py:174`). A displayed 16-frame face gallery can therefore differ from an eight-frame full-frame hybrid input. Initial face-preparation failure can also prevent an otherwise usable full-frame detector from running (`dashboard.py:145–149`).
5. **Resize-policy versioning gap.** Current video preprocessing letterboxes (`pipeline.py:213`) but `Config` and checkpoints do not include an explicit resize-policy/version field. Original and letterbox SDFVD2 runs expose the same numeric preprocessing settings with different frozen bundle IDs. Historical transformation equivalence to current inference cannot be established from those settings alone: **NOT VERIFIED**. The letterbox-named run is the explicit current UI preference; that does not repair policy metadata for older weights.
6. **Stale implementation metadata.** `implementation_status.json` still dates to 2026-10-09 and describes research inference/hybrid/Grad-CAM as blocked or not started. Current code and artifacts contradict that snapshot. The dashboard reads it directly (`dashboard.py:327`, `:335`). Old saved verification that calls the image namespace empty is likewise historical (`docs/maintenance/extended-results.json`).
7. **One historical fixture bundle is inconsistent.** All 18 items in `outputs/review-checkpoint-20261009/dataset` fail current prepared-artifact hash validation. The associated checkpoint remains loadable; checkpoint loading does not guarantee every referenced dataset sequence is usable. Saved earlier evidence: `docs/maintenance/preexisting-tensor-issues.json` and `extended-results.json`; confirmed by this audit.
8. **Meso4 BatchNorm sharing and calibration claim.** Reusing `bn1`/`bn2` across blocks is actual behavior (`mesonet.py:65–83`). It may matter for external weight compatibility; no automatic conversion is implemented here. Its “calibrated” docstring is not supported by a fitted calibration procedure. Exact original-paper fidelity is **NOT VERIFIED**.
9. **Duplicate video explanation computation.** `training.predict_video` attempts Grad-CAM by default, then `prototype.run_research_model` reloads the checkpoint and calls `add_explanation` again (`training.py:340`, `prototype.py:182`). This duplicates computation. Saved manifest JSON is updated before explanation is added to `prediction.json`, so explanation fields need not match across these artifacts (`training.py:333–345`). The dashboard's top-level report contains the separate service explanation.
10. **Weak evidence of detection quality.** The video baseline predicts all test videos real; saved hybrid AUCs are approximately 0.509 and 0.309; image local-test accuracy is 0.5 on just 18 images. Generalization, calibrated probabilities, robust compression/resizing behavior, subgroup fairness, and forensic reliability are **NOT VERIFIED**. Software success and confident scores cannot substitute for these evaluations.
11. **Limited face/temporal coverage.** Haar boxes can fail; 11 clips failed the face pilot. Box overlap is not identity tracking. Uniform samples may miss brief edits. LSTM inputs contain appearance vectors, not explicit timestamps, landmarks, audio, or optical flow. Exact variable-frame-rate timing and real-time causal video detection are not implemented in the reviewed paths (`pipeline.py:108–143`, `hybrid.py:61`, `data/dataset.py:35`).
12. **Unknown relationships and narrow holdouts.** SDFVD2 identities are missing; all image source/identity relations are missing. Approximate image similarity grouping cannot guarantee independence. Current evaluation functions require the frozen training bundle, so independent cross-dataset evaluation needs further implementation (`training.py:275`, `image/training.py:190`).
13. **Operational limitations.** The app is configured for local use and stores media/results locally. These paths do not implement an authentication service, automatic retention cleanup, or production monitoring. Suitability for hosted multi-user deployment is **NOT VERIFIED**. Byte/pixel/time guards are implemented, but do not establish deployment readiness.

## 12. Verification evidence and its practical meaning

Historical software evidence includes `outputs/image/final-tests.txt`, recording **91 passed in 29.62s**, and `docs/IMAGE_VERIFICATION.json`, recording 69 existing-video and 22 image tests. The current test sources cover preparation/error handling (`tests/test_phase1.py`), splits/checkpoints/metrics/optimization (`test_checkpoint.py`), dashboard services (`test_prototype.py`), masks/hybrid gradients/Grad-CAM/Meso4 forward (`test_hybrid.py`), and image decode/grouping/training/resume/Grad-CAM/UI (`test_image.py`). The audit did not rerun these suites; the historical 91-pass result is not a new guarantee for every current working-tree change.

`outputs/upload-verification-final-20261104/verification.json` records successful browser image upload/inference/table/visuals, corrupt-image rejection, switching to video, actual video preparation, and video/image REAL/FAKE verdict rendering. `outputs/image/browser-final/verification.json` records an earlier image/video browser check. Browser evidence proves tested interactions, not correctness of authenticity verdicts.

Current audit checks directly confirmed all four research video checkpoint hashes/loaders/forward output shapes, image checkpoint loading and in-memory Grad-CAM prediction, all frozen-video tensor integrity outcomes described above, and the image manifest/image checksums. No fresh detection benchmark was generated. Production readiness remains **NOT VERIFIED**.

## 13. How to Explain DeepTrace AI in Viva

Use these explanations together with the evidence and limitations above:

| Component / likely question | Simple, technically accurate answer |
|---|---|
| What is the project? | “DeepTrace is a local research prototype for classifying images and videos. The workflows run, but the small datasets and weak evaluations do not establish reliable deepfake detection.” |
| Image versus video | “Images have three labels: real, AI-generated, and manipulated. Video models output a binary fake score for a sampled sequence. They use separate checkpoints.” |
| What does preprocessing do? | “It converts media to the exact shape, colors, and numeric scale expected by a model. Video uses RGB values in [0,1] and letterboxing; the image model uses a normalized center crop.” |
| Why extract frames? | “A video contains many images. We select a limited chronological sample to keep computation bounded. This can miss a short manipulation.” |
| Why face detection? | “Face mode tries to focus on a face with Haar detection and box overlap. It can fail and does not recognize identity. Our SDFVD2 models use full frames.” |
| What is a mask? | “It marks actual frames so zero-filled padding is ignored. Short clips are not duplicated to pretend that more evidence exists.” |
| Frame CNN | “It extracts spatial features from each valid frame independently, predicts frame logits, and averages them. It does not learn frame order.” |
| Dense connections | “Each dense layer appends new feature maps to earlier ones, letting later layers reuse those features.” |
| Swish | “Swish, called SiLU in PyTorch, multiplies an activation by its sigmoid. Our custom encoder uses it between normalization and convolution.” |
| Spatial features | “They are learned patterns within a frame. Our hybrid summarizes each valid frame into 44 values.” |
| Bi-LSTM / temporal features | “The LSTM reads those feature vectors in both directions and learns sequence relationships. It has 32 hidden units per direction; it uses the full sampled clip.” |
| Hybrid pooling | “We combine mean and maximum LSTM outputs into 128 values, then use dropout and a linear layer to produce one video logit.” |
| Is the hybrid exactly the paper? | “No exact reproduction is verified. The source explicitly calls this a compact DenseNet-style adaptation.” |
| Meso4 | “It is a four-convolution frame model adapted to average frame logits over a video. Its weights execute, but the claimed training dataset cannot be reproduced from this checkout because its prepared sequences are missing.” |
| Why four video entries but three architectures? | “Two entries are different training runs of the same Dense-Swish plus Bi-LSTM model. The others are FrameCNN and Meso4.” |
| EfficientNet-B0 | “We use torchvision EfficientNet-B0 with a three-output classifier. The pilot records ImageNet initialization and freezes its feature extractor while training the new classifier.” |
| Transfer learning | “It starts from previously learned image features. Our frozen-backbone pilot updates 3,843 classifier parameters, rather than all 4,011,391 model parameters.” |
| Logit, sigmoid, softmax | “A logit is a raw model score. Sigmoid converts the binary video logit to [0,1]. Softmax converts three image logits into three scores summing to one.” |
| Confidence | “It is the model output, not a guarantee. Our scores have not been calibrated against real-world correctness rates.” |
| Training | “Video uses weighted binary cross-entropy and AdamW. Image training uses multiclass cross-entropy and AdamW. Validation loss chooses the saved best weights.” |
| Train/validation/test | “Training updates weights. Validation selects checkpoints and controls stopping. Test measures the selected model on held-out samples; our image test is a local preview holdout, not the official dataset test.” |
| Leakage | “Related originals and edits can make evaluation artificially easy if split apart. We group known relationships and duplicates, but unknown identities remain a limitation.” |
| Checkpoint | “It stores learned tensors plus the architecture, labels, preprocessing, and training metadata. Loading it strictly checks tensor compatibility; that alone cannot prove its claimed training history.” |
| Grad-CAM | “It uses gradients to highlight regions that influence a selected logit. Video explanations target the fake logit; image explanations usually target the predicted class. The heatmap does not prove where manipulation happened.” |
| Accuracy and F1 | “Accuracy is the fraction correct. Fake precision and recall tell us about false alarms and missed fakes; F1 combines them. Our baseline's validation accuracy was misleading because it predicted everything real.” |
| ROC-AUC | “It measures whether fake samples receive higher scores than real samples over thresholds. Our saved hybrid test AUCs do not show strong discrimination.” |
| Actual results | “The image model got 9 of 18 local test images correct. The original video hybrid got 10 of 21; the letterbox hybrid got 6 of 21. Meso4 accuracy is not verified here.” |
| Dashboard and reports | “Streamlit controls local uploads and inference. We save tensors, hashes, metadata, predictions, and explanations so the software behavior can be inspected.” |
| What do passing tests mean? | “They verify defined software behaviors, such as shapes, masks, safe loading, and UI interactions. They are different from evaluating real deepfake detection performance.” |
| Main contribution and next work | “The current contribution is a working, inspectable experimental pipeline. The next research work is stronger documented data, reproducible training, independent evaluation, calibration, and robustness checks.” |

## 14. What Is Working vs What Is Pending

Legend: ✅ verified implementation/execution or explicitly saved evidence; ⚠️ working with material limitations; ❌ missing/broken; ⏳ pending research/engineering. “Trained” and “tested” below do not imply production-ready.

| Component | Status | Training / testing distinction |
|---|---|---|
| Local video upload, validation, sampling, letterboxing, masks, saved preparation | ✅ Implemented | Current source plus historical tests/browser evidence; no new browser run in this audit. |
| Three main video workflow pages and three supporting pages | ✅ Implemented | Six navigation pages in source; saved browser/UI tests. |
| FrameCNN video baseline | ⚠️ Trained and loadable | History/evaluation present; test predicts every sample real. |
| Dense-Swish encoder + Bi-LSTM | ⚠️ Implemented and trained | Two compatible research checkpoints; saved pilot results weak. Exact reference-paper match **NOT VERIFIED**. |
| Meso4 model and checkpoint inference | ⚠️ Implemented and loadable | Forward works. Claimed training and accuracy **NOT VERIFIED**. |
| Meso4 training dataset reproduction | ❌ Incomplete | Six referenced prepared sequences absent. |
| SDFVD2 full-frame and letterbox bundles | ✅ Loader integrity passes | 106 tensors per bundle instance; identity independence remains **NOT VERIFIED**. |
| Face-mode SDFVD2 pilot | ❌ Rejected bundle | 11/106 clips failed minimum face-frame count. |
| Historical October 9 fixture bundle | ❌ Integrity mismatch | All 18 prepared items rejected; other four fixture bundles pass. |
| EfficientNet-B0 three-class image workflow | ⚠️ Implemented and trained | Five-epoch pilot, checkpoint and in-memory Grad-CAM verified; 50% local-test accuracy on 18 images. |
| Image data integrity / split machinery | ⚠️ Implemented | Manifest/image hashes pass; all 90 samples lack source/identity relationships. |
| Video and image Grad-CAM | ✅ Implemented | Software behavior has evidence; manipulation localization accuracy **NOT VERIFIED**. |
| Reports and artifact tracking | ✅ Implemented | Paths, hashes, JSON/HTML/Markdown video exports, image visuals/JSON; preprocessing/report inconsistencies noted above. |
| UI labels and implementation status metadata | ⚠️ Corrections pending | Misleading checkpoint suffix fallback and stale status snapshot remain unchanged by this audit. |
| Explicit versioned preprocessing compatibility | ⏳ Pending | Current checkpoint configs omit a resize-policy/version field. |
| Independent cross-dataset evaluation, calibrated scores, robustness, fairness | ⏳ Pending / **NOT VERIFIED** | Current metrics and loaders do not establish them. |
| Reliable forensic deployment / production readiness | ⏳ **NOT VERIFIED** | No reviewed detector meets an evidenced production-readiness claim. |

The accurate project claim is: **DeepTrace AI implements functional video inference and a three-class EfficientNet-B0 image prototype with probability-based outputs and Grad-CAM; current data scale, provenance gaps, and evaluation results do not establish reliable deepfake detection performance.**
