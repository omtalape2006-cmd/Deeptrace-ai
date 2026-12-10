# DeepTrace AI — Build Requirements

**Status:** Requirements derived from the existing master plan, updated 2026-10-09. Phase 1 is preserved and tested. Dataset preparation and a minimal conventional CNN loop are implemented and software-tested. Legitimate research data and research training/classification experiments remain blocked. See `NEXT_BUILDS.md` for the six-phase delivery plan.

## 1. Product and research scope

Accept a video, preprocess a chronological sequence of face frames, and return a video-level real/fake prediction. Train and evaluate a frame-only baseline and a Dense-Swish-CNN + Bi-LSTM model using comparable partitions and preprocessing. Measure robustness, inference cost, and selected frame-level Grad-CAM explanations.

The primary deliverable is a reproducible research pipeline. A local demonstration interface comes after training and evaluation. Audio detection, cross-modal fusion, live streaming, cloud deployment, and near-infrared experiments are outside the initial build.

## 2. Evidence and decisions

| Item | Status |
|---|---|
| Video real/fake task; fake as positive class | Required; label mapping must be explicit |
| CNN + Bi-LSTM; frame-only baseline; Grad-CAM | Specified by master plan |
| 16 frames, 224 × 224, AdamW, learning rate 1e-4 | Initial proposals, subject to validation |
| Exact Dense-Swish architecture and sequence construction | Must be verified from source paper before reproduction claims |
| Dataset access, hardware, face detector, pretrained weights | Unresolved |
| PyTorch implementation and CLI-first workflow | Proposed engineering choices |
| Cross-dataset evaluation | Conditional on compatible external data |

Existing literature citations have been read as local planning material, not independently verified. Phase 2 must check dataset terms and annotations; exact source-paper architecture must be verified before implementing or claiming the research encoder. The authorized conventional baseline can proceed independently.

## 3. Functional requirements and acceptance

| ID | Requirement | Acceptance evidence |
|---|---|---|
| FR-01 | Inventory dataset videos and labels | Manifest validates unique IDs, labels, paths, dataset version, and decode failures |
| FR-02 | Prevent partition leakage | Split audit shows disjoint videos and known source/identity groups; unknown identity metadata is reported |
| FR-03 | Sample frames chronologically | Saved timestamps are ordered; fixed-seed preprocessing reproduces frame selection |
| FR-04 | Apply consistent face cropping | Detector version, crop margin, track policy, exclusions, and normalization are recorded |
| FR-05 | Handle unsuitable videos | Corrupt/no-face/unsupported videos return explicit errors or exclusions, never a fabricated prediction |
| FR-06 | Train frame-only baseline | Checkpoint, config, learning curves, and held-out video predictions are saved |
| FR-07 | Train temporal model | Valid sequence contract, gradient flow, checkpoint, and run metadata are demonstrated |
| FR-08 | Evaluate at video level | Metrics recompute from saved scores, labels, and validation-selected threshold |
| FR-09 | Run paired robustness evaluation | Clean/transformed IDs match; transformation settings and failures are logged |
| FR-10 | Generate Grad-CAM | Maps target the stated logit/layer; selection includes errors where available |
| FR-11 | Support local video inference | Input produces score, decision, model version, sampled-frame count, and timing or a structured error |
| FR-12 | Preserve reproducibility | Runs retain code revision, seeds, dependency versions, manifests, configs, and hardware metadata |

## 4. Development and runtime prerequisites

Proposed stack: Python, PyTorch/torchvision, FFmpeg/ffprobe for video inspection and re-encoding, a selected face detector, NumPy, scikit-learn for metrics, YAML configuration, and pytest for critical correctness checks. Image/video decoding library and Grad-CAM implementation are selected for the review checkpoint where implemented; future Grad-CAM dependencies remain to be selected. A demonstration UI may use Streamlit; it is optional and separate from the training core.

Use an isolated environment and a committed dependency lock. Choose a mutually supported Python/PyTorch/CUDA combination after inspecting actual hardware; this document intentionally does not assert unverified package versions. CPU execution must support smoke tests and inference where practical. GPU training availability is a feasibility gate rather than an assumed resource.

Provisional starting configuration: 16 frames/video, 224 × 224 RGB crops, batch size 4 videos, AdamW, learning rate 1e-4, weight decay 1e-4, maximum 20 epochs, early stopping patience 3–5. Select settings using validation data only. These are not verified source-paper settings.

Measure memory with one batch before choosing batch size. Storage must cover original videos, processed crops, checkpoints, and transformed evaluation media. Estimate from the chosen subset and measured bytes per video; no fixed GPU or disk requirement can be justified before those measurements.

## 5. Data requirements

Begin with one accessible RGB video dataset; the master plan lists FaceForensics++, DFDC, Celeb-DF, and UADFV as candidates. Add another only after checking terms, labels, modality, source overlap, and compute cost. ForgeryNIR is a separate conditional extension.

Required manifest fields: `video_id`, `dataset`, `dataset_version`, `relative_path`, `label`, `split`, `source_group_id`, `identity_group_id`, `checksum`, `duration_s`, `fps`, `decode_status`. Unknown group IDs must remain explicitly unknown. Multiple identity memberships may require a separate relation table; connected source/identity groups must stay in one partition.

Use official splits where appropriate and audit their grouping guarantees. Split before creating frames. Keep derived versions of each video in its parent partition. Record exclusions by reason and class. Raw media, processed face crops, and restricted checkpoints must follow applicable dataset terms and remain outside Git.

## 6. Training and evaluation requirements

- Use identical held-out videos, crop policy, frame sampling, and label mapping for baseline and hybrid comparisons; document differences in training and pretraining.
- Save raw scores. Use binary logits with BCEWithLogitsLoss; convert with sigmoid for reporting.
- Select checkpoints and decision thresholds using validation only. Default 0.5 is acceptable if declared in advance.
- Report accuracy, fake precision/recall/F1, ROC-AUC when both classes exist, confusion matrix, evaluated count, exclusions, inference time, and peak memory.
- Predeclare a primary metric and checkpoint rule. Handle single-class evaluation explicitly rather than returning misleading AUC.
- Define compression, blur, downscaling, and noise severities in versioned configuration before testing. Transform source videos before repeating the standard preprocessing to measure end-to-end robustness.
- Report crop/detection failures separately; paired metrics use common valid IDs and disclose coverage changes.
- Treat cross-dataset evaluation as external testing without tuning on its labels.
- Compare 8/16/32 frames only if feasible and record cost as well as quality.

## 7. Quality and operational requirements

Critical checks cover grouped splits, label mapping, chronological sequences, masks, model shapes, checkpoint reload, metric recomputation, and prediction reproducibility within documented numerical tolerances. Tiny-subset overfitting is a pipeline sanity check, not evidence of generalization.

Local inference must bound file size, duration, decode time, and memory using configuration. Reject invalid input clearly. Avoid public upload storage in the research MVP. Do not log raw face media or personal identifiers unnecessarily. Any demonstration must label scores as model outputs rather than forensic certainty; Grad-CAM does not establish forgery or fully explain temporal reasoning.

## 8. Open decisions before implementation

1. Exact source-paper architecture, pretrained weights, Swish placement, and reproduction versus video adaptation.
2. Accessible dataset and official split/group metadata.
3. Hardware, disk budget, experiment deadline, and feasible subset.
4. Face detector, tracking strategy, crop margin, and permitted preprocessing exclusions.
5. Primary validation metric, checkpoint rule, uncertainty method, and robustness severities.
6. Whether a local UI is required for final delivery.

Phase 2 resolves data and architecture decisions; Phase 3 resolves the training environment. Phase 1 choices are recorded in `docs/PHASE1_DECISIONS.md`. Later changes must be recorded, especially changes made after inspecting evaluation outputs.

## 9. Phase 1 delivered boundary

Implemented source resides in `src/deeptrace/`. Phase 1 covers local video inspection, chronological sampling, resize, RGB / 255 normalization, short-video masks, optional starter Haar face crops, provenance, a synthetic demo and an HTML report. It does not yet implement dataset label adapters or grouped partition audits (FR-01/02), training (FR-06/07), classification evaluation (FR-08/09), Grad-CAM (FR-10), or trained inference (FR-11). These remain explicit later-phase requirements.

OpenCV is the implemented Phase 1 decoder; FFmpeg executables and PyTorch are not Phase 1 dependencies. Final encoder normalization, dataset quality, exact source-paper reproduction and validated face tracking remain unresolved.

## 10. Current initial-loop implementation acceptance

Implemented: explicit annotation/provenance ingestion, binary-label validation, video and duplicate integrity, transitive grouped partitions, deterministic split/config saving, checked prepared tensors, CPU trainable conventional CNN, masked frame aggregation, weighted training BCE, unweighted validation checkpoint selection, early stopping, safe checkpoint reload, history/curve artifacts, video metrics/error IDs, and video inference gated by checkpoint provenance. Synthetic software verification executes all these paths; legitimate-data acceptance and empirical claims remain blocked.

Critical regression tests cover labels, paths, transitive groups, duplicate conflicts, split reproducibility, artifact tampering, mask invariance/gradients, optimizer updates, deterministic histories/weights, test-tensor isolation, checkpoint load equality, undefined metrics, evaluation recomputation, missing/corrupt checkpoints and synthetic research guardrails. See `docs/REVIEW_CHECKPOINT.md` for observed counts.

Pinned dependency installation and clean environment verification are provided in `requirements-review-cpu.txt`; the CPU-only PyTorch build has no CUDA capability. No model download is required for the baseline. No additional cloud or interface infrastructure was added.
