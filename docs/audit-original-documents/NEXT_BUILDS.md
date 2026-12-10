# DeepTrace AI — Six Implementation Phases

**Updated:** 2026-10-09. Phase 1 is implemented and tested. Phases 2–6 are pending. Percentages are planning allocations for review milestones, not measured model performance or exact effort estimates. This six-phase plan replaces the earlier Build 0–7 roadmap.

| Phase | Allocation | Cumulative milestone | Visible review output | Status |
|---|---:|---:|---|---|
| 1. Video preparation foundation | 10% | 10% | Runnable video-to-frame demo, tensor, manifest, HTML report | Complete |
| 2. Dataset preparation and partitions | 20% | 30% | Labeled manifest, split audit, face-crop samples, coverage report | Pending |
| 3. Frame-only CNN baseline | 20% | 50% | Baseline checkpoint, predictions, metric table, training curves | Pending |
| 4. Dense-Swish-CNN + Bi-LSTM | 20% | 70% | Hybrid checkpoint and fair baseline comparison | Pending |
| 5. Robustness and explainability | 15% | 85% | Distortion comparison and Grad-CAM gallery; external evaluation if feasible | Pending |
| 6. Inference demo and research handover | 15% | 100% | Local detection interface, reproducible report, final presentation | Pending |

## Phase 1 — Video preparation foundation (10%)

**Implemented:** Python package, CLI, configuration validation, video inspection, file/duration/frame/pixel limits, sequential decoding, uniform ordered sampling, resize, RGB normalization, masked zero padding, optional starter Haar face crops, source checksum, frame coordinates, saved NumPy sequence, HTML report, synthetic video generator, and correctness tests.

**Output:** `outputs/phase1-demo/prepared/report.html`, PNG frames, `manifest.json`, and `sequence.npz`.

**Acceptance:** Demo runs successfully; 16 ordered frames are generated from the 48-frame synthetic video; tensor shape is `[16,3,224,224]`; invalid inputs return explicit errors; repeated runs reproduce tensors; tests pass. See `docs/PHASE1_VERIFICATION.md` for observed evidence.

**Boundary:** No labeled research dataset, trained model, real/fake prediction, measured accuracy, or validated research-grade face tracking. Synthetic content demonstrates the pipeline only. Phase 1 is complete against these defined deliverables.

## Phase 2 — Dataset preparation and partitions (next 20%)

**Depends on:** Phase 1 and accessible dataset files/terms.

**Work:** Obtain one compatible RGB dataset; verify labels and source/identity metadata; build video inventory; create source/identity-connected groups and train/validation/test partitions before frames; audit leakage and class distribution. Validate or replace the starter detector/tracking policy on real sample videos. Define minimum valid frames, crop margin, preprocessing exclusions, and immutable preprocessing configuration. Resolve the source paper's exact encoder and reproduction-versus-adaptation scope before model work.

**Output:** Dataset manifest, split manifests and audit JSON, class/coverage summary, sample face crops, exclusions by label/reason, and an architecture decision record.

**Done when:** Known source/identity groups and derived variants do not cross partitions; unknown identity metadata is explicitly reported; held-out data is frozen; crop quality and feasible compute/storage are assessed. Official split guarantees must be checked rather than assumed.

## Phase 3 — Frame-only CNN baseline (next 20%)

**Depends on:** Phase 2.

**Work:** Add a pinned compatible PyTorch environment, agreed CNN encoder and frame head; train with video-level labels and valid-frame logit averaging. Establish validation metric, checkpoint rule, threshold, seeds and logs. Perform a tiny overfit sanity check, then train and evaluate without test-driven tuning.

**Output:** Loadable checkpoint, training/validation curves, per-video scores, accuracy/precision/recall/F1/ROC-AUC where valid, confusion matrix, exclusion coverage, runtime/memory, and run metadata.

**Done when:** Reloaded predictions match within declared tolerance and metrics recompute from saved scores. A poor baseline is a legitimate result; success means reliable measurement, not a promised accuracy.

## Phase 4 — Dense-Swish-CNN + Bi-LSTM (next 20%)

**Depends on:** Phase 3 and verified architecture decisions.

**Work:** Implement the verified encoder or documented video adaptation; add chronological feature sequences, packed lengths, bidirectional recurrence, pooling and video classifier. Record frozen/fine-tuned layers, initialization and cache policy. Compare with the baseline using the same held-out videos and preprocessing.

**Output:** Hybrid checkpoint, shape/gradient checks, curves, video predictions, comparative metric/cost table, and a paper-adaptation record.

**Done when:** Padding is excluded from sequence computation, intended layers receive gradients, and comparison is traceable and fair. Outperforming the baseline is a research hypothesis, not an acceptance requirement.

## Phase 5 — Robustness and explainability (next 15%)

**Depends on:** Phases 3–4.

**Work:** Predeclare compression/blur/downscaling/noise settings; transform held-out source videos and rerun preprocessing; compare clean/transformed outputs with paired IDs and coverage. Generate Grad-CAM for declared target logit and CNN layer, including incorrect predictions. Compare 8/16/32 frames if feasible. Use a compatible external dataset only with frozen settings and accessible data.

**Output:** Transformation manifest, robustness metric changes, failure/coverage table, runtime and frame-count results, annotated explanation gallery, and external evaluation if actually performed.

**Done when:** Every artifact traces to a source video, condition and checkpoint; no cherry-picking or external-label tuning; Grad-CAM limitations are documented. Unrun experiments are marked “Not evaluated.”

## Phase 6 — Inference demo and research handover (final 15%)

**Depends on:** A verified checkpoint and completed experiments within the agreed scope.

**Work:** Add single-video trained inference and a local demonstration interface using shared preprocessing. Display model identity, fake score, thresholded decision, processing status, timing and optional explanations. Test invalid files and artifact compatibility. Populate research tables from saved predictions, evaluate hypotheses, verify references, document limitations and prepare the required manuscript/presentation.

**Output:** Runnable local detection demonstration, reproducible run index and instructions, actual experiment tables/figures, final report, and presentation.

**Done when:** A fresh compatible environment reproduces known outputs; every reported number traces to measured artifacts; failures are visible; original-paper results remain attributed to their authors.

## Review progression

Present one tangible output at each phase. Phase 1 demonstrates preprocessing; Phase 2 demonstrates trustworthy data; Phases 3 and 4 demonstrate trained predictions; Phase 5 demonstrates robustness and explanation analysis; Phase 6 demonstrates the complete research prototype and handover. Time estimates remain unset until dataset access, hardware and deadline are known.
