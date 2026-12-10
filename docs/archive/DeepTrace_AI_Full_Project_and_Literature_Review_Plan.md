# DeepTrace AI — Complete Project and Literature Review Master Plan

**Status:** Proposal and literature-review planning stage. Experiments have not yet been completed. No proposed setting or hypothesis in this file is a measured result.

**Working title:** DeepTrace AI: Robust and Explainable Video Deepfake Detection Using Dense-Swish-CNN and Bi-LSTM

**Author and affiliation:** To be completed.

## 1. Executive summary

DeepTrace AI is a proposed video deepfake detection study. It will investigate a hybrid spatial-temporal approach using Dense-Swish-CNN frame features and Bi-LSTM sequence modelling. The planned evaluation will compare this model with a frame-only CNN baseline, test robustness to selected post-processing transformations, and use Grad-CAM to inspect salient regions in selected frames.

The literature basis currently consists of three supplied studies: a survey of image-based deepfake detection; an explainable multimodal detection framework; and a Dense-Swish-CNN + Bi-LSTM paper. This is a focused review, not an exhaustive systematic review of all deepfake research.

The intended contribution is a controlled empirical evaluation of the chosen video pipeline, not a claim that the underlying architecture is entirely new. Any claim of novelty must be verified against additional literature and supported by completed experiments.

## 2. Current decisions

- Task: video-level real/fake classification.
- Core model under investigation: Dense-Swish-CNN frame encoder + Bi-LSTM temporal model.
- Explainability: Grad-CAM on selected frames/layers.
- Baseline: frame-only CNN under comparable splits and preprocessing.
- Robustness tests: compression, blur, resizing/downscaling, additive noise.
- Metrics: accuracy, precision, recall, F1-score, ROC-AUC, confusion matrix, robustness change, and computational cost.
- Candidate datasets: FaceForensics++, DFDC, Celeb-DF, UADFV, and ForgeryNIR, subject to access and compatibility checks.
- Current status: planning. Do not claim experiments have been completed.

## 3. Problem statement

Deepfake detectors can perform well on a particular benchmark but lose reliability when evaluated on videos created using different generation methods, identities, recording conditions, compression settings, or post-processing operations. A detector may learn dataset-specific cues rather than manipulation characteristics that generalize. A binary prediction also does not explain which image regions influenced the model, while a visualization alone does not prove that a highlighted region causally determined the prediction.

This study proposes to evaluate a hybrid video detector combining spatial feature extraction with sequential modelling. It will compare the model with a frame-only baseline, test selected distortions, and inspect frame-level visual explanations. It will document limitations and avoid inferring real-world reliability from benchmark accuracy alone.

## 4. Aim and objectives

### Aim
To investigate detection performance, robustness, and frame-level visual explanations for a Dense-Swish-CNN + Bi-LSTM approach to video deepfake detection.

### Objectives
1. Review work on deepfake generation, detection architectures, datasets, robustness, and explainable AI.
2. Prepare a video-level data pipeline with consistent frame and face preprocessing.
3. Implement or reproduce the Dense-Swish-CNN feature extraction and Bi-LSTM sequence pipeline, after verifying the base paper's details.
4. Build a frame-only CNN baseline.
5. Evaluate using multiple classification metrics.
6. Test performance under selected post-processing distortions.
7. Generate Grad-CAM visualizations and discuss their limitations.
8. Conduct cross-dataset evaluation only where data, labels, modality, and protocols are compatible.
9. Record computational cost, limitations, and reproducibility details.
10. Compare results against hypotheses written before experimentation.

## 5. Research questions

**RQ1.** How does the hybrid Dense-Swish-CNN + Bi-LSTM compare with a frame-only CNN under comparable data splits and preprocessing?

**RQ2.** How much does detection performance change under compression, blur, resizing/downscaling, and additive noise?

**RQ3.** How does performance change when a compatible external dataset is used for evaluation?

**RQ4.** What regions are highlighted by Grad-CAM for selected predictions, and how consistent are these visualizations under distortions?

**RQ5.** What computational cost is introduced by sequence modelling and by using more frames per video?

If a question cannot be tested, state that clearly and mark it as future work.

## 6. Literature review scope

The current review synthesizes three supplied papers. It compares their objectives, architectures, datasets, reported evaluation, explainability methods, robustness concerns, and research gaps. It should not be described as exhaustive or systematic unless a broader, documented search method is completed.

### 6.1 Prabhu et al. (2026): survey of deepfake image detection

O. Prabhu, S. S. Naik, P. B. K., S. Prabhu, and K. Chadaga, “Countering Synthetic Realities: Advances, Challenges, and Future Directions in Deepfake Image Detection,” *Systems and Soft Computing*, vol. 8, Art. no. 200476, 2026, doi: 10.1016/j.sasc.2026.200476.

This survey discusses CNNs, vision transformers, frequency-domain methods, hybrid systems, explainable AI, adversarial robustness, domain generalization, and deployment considerations. Its main relevance is the need to evaluate beyond a single benchmark and consider robustness, transferability, and computational suitability. Attribute survey claims to the survey, or check the original studies it cites before making a direct claim about a particular model.

### 6.2 Armagan et al. (2026): explainable multimodal detection

S. Armagan, E. Gündogan, M. Kaya, and R. Alhajj, “An Integrated Explainable Framework for Multimodal Deepfake Detection Across Image, Audio, and Video Data,” *Ain Shams Engineering Journal*, vol. 17, Art. no. 104233, 2026, doi: 10.1016/j.asej.2026.104233.

This paper discusses image, video, audio, and audio-visual processing, cross-attention fusion, and SHAP, LIME, LRP, and Grad-CAM. It highlights the potential value of complementary modalities and the limitations of post-hoc explanations. DeepTrace AI's current scope is video-focused; do not imply that audio analysis or cross-modal fusion is implemented unless it actually is.

### 6.3 Soundarya and Gururaj (2025): Dense-Swish-CNN + Bi-LSTM

B. C. Soundarya and H. L. Gururaj, “A Novel Dense-Swish-CNN With Bi-LSTM Framework for Image Deepfake Detection,” *IEEE Access*, vol. 13, pp. 89641–89653, 2025, doi: 10.1109/ACCESS.2025.3570761.

This paper is the main architectural reference. It discusses Dense-Swish-CNN feature extraction with Bi-LSTM sequence modelling and multi-dataset evaluation. Verify the exact backbone, sequence construction, split protocol, preprocessing, and training setup before claiming to reproduce the method. The title refers to image deepfake detection; a video-level adaptation that samples multiple frames is not automatically identical to the original experiment.

**Do not present results from the base paper as DeepTrace AI results.** When cited, they must be explicitly identified as published results from the original authors.

## 7. Comparative synthesis

| Dimension | Prabhu et al. | Armagan et al. | Soundarya & Gururaj |
|---|---|---|---|
| Scope | Image-detection survey | Explainable multimodal detection | Dense-Swish-CNN + Bi-LSTM |
| Main value | Field-level challenges and methods | Multiple modalities and XAI | Concrete hybrid architecture |
| Temporal modelling | Covered in broader literature | Relevant to video | Bi-LSTM sequence modelling |
| Explainability | Identifies XAI as important | SHAP, LIME, LRP, Grad-CAM | Not the central focus of the title |
| Generalization | Major challenge | Data diversity and multimodal limits | Multi-dataset evaluation reported |
| Project implication | Test robustness and domain shift | Interpret explanations carefully | Architectural starting point; verify protocol |

Together, the papers motivate an evaluation that balances classification quality, robustness, interpretability, and compute cost. They do not establish in advance that the proposed model will outperform a baseline.

## 8. Research gaps and positioning

These are gaps suggested by the three reviewed studies, not proof that no other publication has addressed them.

1. **Post-processing robustness:** Measure performance changes under defined transformations such as compression, blur, resizing, and noise.
2. **Cross-dataset generalization:** Test a separate compatible dataset when feasible, rather than assuming in-domain performance generalizes.
3. **Temporal modelling:** Compare a frame-only baseline with a CNN + Bi-LSTM sequence model using comparable splits and preprocessing.
4. **Explanation reliability:** Inspect Grad-CAM outputs but do not treat them as causal proof of manipulation.
5. **Computational trade-offs:** Record runtime and resource use; more frames may cost more compute without necessarily improving performance.

**Proposed positioning:** A controlled evaluation of a hybrid video detector under selected post-processing/domain conditions, compared with a frame-only baseline and accompanied by frame-level visual analysis. This is a proposed contribution whose value must be demonstrated empirically.

## 9. Proposed architecture

```text
Input Video
    |
    v
Chronological Frame Sampling
    |
    v
Face Detection / Crop (if required)
    |
    v
Resize + Normalize
    |
    v
Dense-Swish-CNN Frame Feature Encoder
    |
    v
Ordered Feature Sequence
    |
    v
Bi-LSTM Temporal Modelling
    |
    v
Classification Head
    |
    +----> Video-Level Real/Fake Prediction
    |
    +----> Grad-CAM on Selected CNN Frames
```

Grad-CAM is an auxiliary visualization pathway. It does not fully explain the Bi-LSTM's temporal reasoning and does not prove that highlighted regions are causal evidence of forgery.

### Questions to verify before implementation
- Which exact CNN backbone(s) are used?
- How is Swish implemented?
- What tensor shape is produced by the CNN?
- How are feature maps converted to feature vectors?
- What is the Bi-LSTM input dimension?
- How is a video-level label predicted?
- Which layer is appropriate for Grad-CAM?
- Does the model fit available GPU memory?
- Is this an exact reproduction or a documented adaptation?

## 10. Dataset plan

### FaceForensics++
Candidate benchmark for manipulated facial content. Confirm access terms, manipulation types, compression variants, video labels, and split strategy. If only a subset is processed, document it and do not claim to evaluate the entire dataset.

### DFDC
Potential large-scale training or evaluation source. Confirm access, download completeness, labels, storage and compute requirements. If using a subset, report exactly what was used.

### Celeb-DF
Potential external-domain evaluation dataset, subject to access and compatibility. Confirm labels, preprocessing, identity overlap, and whether the experiment is genuinely cross-dataset.

### UADFV
Possible additional benchmark if files and labels are verified. Confirm its official source, size, labels, and limitations before use.

### ForgeryNIR
Potential separate near-infrared-domain extension only if appropriate sequences, labels, and protocol are available. It is not interchangeable with standard RGB video data. If suitable video data are unavailable, exclude it from the core RGB-video experiments and list it only as future work.

### Selection rule
Begin with the smallest accessible, compatible dataset that supports a defensible baseline. Add datasets only when they answer a clear research question and can be processed reliably.

## 11. Data preparation protocol

### Video-level splits
Do not split frames from one video across training and testing. Split at video level and separate identities/source videos where feasible to reduce leakage.

### Frame sampling
Initial proposal: 16 chronologically sampled frames per video. Compare 8 or 32 only if compute permits. These are proposed settings, not proven optimal values.

Record sampling strategy, timestamps or indices, handling of short videos, corrupt files, face-detection failures, and exclusions.

### Face crop and preprocessing
If face crops are used, apply the same detector and crop policy across all splits. Define how multiple faces and failed detections are handled. A 224 × 224 input size may be a starting point if compatible with the backbone. Use consistent normalization.

### Augmentation
Apply documented augmentation to training data only. Keep validation and test data free from training augmentation except for explicitly defined robustness tests. Do not silently change preprocessing between baseline and hybrid models.

## 12. Experimental plan

### Experiment 1: frame-only CNN baseline
Use the same video split and comparable preprocessing as the hybrid model. Define how frame-level outputs become a video-level prediction. Record training time, inference time, and metrics.

### Experiment 2: Dense-Swish-CNN + Bi-LSTM
Extract ordered frame features, construct per-video sequences, train the sequence model, and document whether the CNN is frozen or fine-tuned. Use the same held-out videos as the baseline.

### Experiment 3: frame-count sensitivity
Candidate settings: 8, 16, and 32 frames per video. Record metrics, training/inference time, memory, and failed runs. Do not assume more frames are always better.

### Experiment 4: robustness
Evaluate the same held-out videos under clean and transformed conditions:
- Compression/re-encoding.
- Blur.
- Resizing/downscaling.
- Additive noise.

Define transformation settings and apply them consistently. Preserve labels and compare against the clean test set.

### Experiment 5: cross-dataset testing
Only conduct this if a second dataset is accessible and compatible. Train on one dataset and evaluate on another without training on the external test set. Document differences in labels, populations, manipulation methods, and preprocessing. If not feasible, mark it as future work.

### Experiment 6: Grad-CAM analysis
Inspect selected true positives, true negatives, false positives, and false negatives, including clean and degraded cases if feasible. Discuss whether salient regions appear on faces, backgrounds, borders, or irrelevant areas. Do not show only successful examples.

## 13. Initial hyperparameters

These are starting proposals, not the base paper's verified settings.

| Parameter | Initial proposal | Notes |
|---|---|---|
| Optimizer | AdamW | Compare alternatives only if justified |
| Learning rate | `1e-4` | Initial candidate |
| Candidate learning rates | `3e-5`, `3e-4` | Select using validation data |
| Weight decay | `1e-4` | Tune after baseline |
| Batch size | 4 videos | Adjust to GPU memory |
| Epoch limit | 20 | Maximum, not guaranteed duration |
| Early stopping | Patience 3–5 epochs | Monitor a preselected validation metric |
| Loss | Binary cross-entropy | Confirm output/loss compatibility |
| Frame count | 16 initial | Compare 8 and 32 if feasible |
| Input resolution | 224 × 224 initial | Confirm backbone requirements |
| Random seed | Record chosen seed(s) | For reproducibility |

Never tune on the final test set. Record each run's configuration, checkpoint selection rule, results, and failures. Do not choose settings merely to obtain a desired result.

## 14. Evaluation metrics

- **Accuracy:** Fraction of correct predictions.
- **Precision:** Fraction of predicted fake examples that are actually fake.
- **Recall:** Fraction of fake examples correctly identified.
- **F1-score:** Harmonic mean of precision and recall.
- **ROC-AUC:** Ranking quality across thresholds, where valid prediction scores and both classes are available.
- **Confusion matrix:** True positives, true negatives, false positives, false negatives.
- **Robustness change:** Difference between clean-test and transformed-test performance.
- **Computational cost:** Training time, inference time, memory, and hardware details.
- **Explanation analysis:** Qualitative examples and quantitative consistency measures only if a defensible method is defined.

Specify the positive class and threshold. If feasible, report repeated-run variability or confidence intervals. Numbers from different papers should not be compared as though the protocols were identical.

### Result table template — fill only after experiments

| Model | Dataset/split | Accuracy | Precision | Recall | F1 | ROC-AUC | Inference cost |
|---|---|---:|---:|---:|---:|---:|---|
| Frame-only CNN | To be measured | — | — | — | — | — | — |
| Dense-Swish-CNN + Bi-LSTM | To be measured | — | — | — | — | — | — |

| Model condition | Accuracy | F1 | Change from clean |
|---|---:|---:|---:|
| Clean test | — | — | Reference |
| Compression | — | — | — |
| Blur | — | — | — |
| Resizing | — | — | — |
| Noise | — | — | — |

| Frames per video | Accuracy | F1 | Training time | Inference time | Peak memory |
|---:|---:|---:|---:|---:|---:|
| 8 | — | — | — | — | — |
| 16 | — | — | — | — | — |
| 32 | — | — | — | — | — |

Use “Not evaluated” if an experiment was not run. Never fill these tables with guessed values.

## 15. Hypotheses and expected outcomes

These are hypotheses to test, not results.

- **H1:** The hybrid model may outperform a frame-only baseline when temporal information is useful; this may not occur on every dataset.
- **H2:** Compression, blur, resizing, and noise may reduce performance to different degrees.
- **H3:** Performance may decrease on a dataset with different identities, generators, compression, or capture conditions.
- **H4:** Grad-CAM maps may change under distortions and between correct and incorrect predictions.
- **H5:** Increasing frame count may increase compute cost and may or may not improve performance.

After testing, report whether each hypothesis is supported, partly supported, not supported, or inconclusive. Do not rewrite hypotheses after seeing results simply to make them fit.

## 16. Grad-CAM plan

Grad-CAM uses gradients for a target class to produce a spatial localization map for a selected convolutional layer.

It can help inspect salient regions, compare correct and incorrect predictions, diagnose attention to irrelevant backgrounds, and observe changes under distortion.

It cannot by itself:
- fully explain the Bi-LSTM's temporal reasoning;
- prove that a highlighted region caused the prediction;
- prove that the region contains a genuine forgery artifact;
- replace classification and robustness evaluation.

Show examples selected using a stated rule, including failures. If a quantitative explanation-stability metric is used, define it and justify its interpretation.

## 17. Reproducibility log

Record:
- Date and run ID.
- Code version/Git commit.
- Dataset version, subset, access source.
- Split manifest and random seed.
- Architecture and pretrained checkpoint.
- Input resolution and frame count.
- Batch size, learning rate, optimizer, weight decay, epochs.
- Frozen/fine-tuned layers.
- Augmentation settings.
- Training/validation curves.
- Checkpoint-selection rule.
- Test metrics and saved predictions.
- Hardware and software versions.
- Training/inference duration.
- Errors, skipped videos, and limitations.

Follow dataset terms and do not redistribute restricted media.

## 18. Ethics and responsible use

Datasets may contain real people, manipulated likenesses, and sensitive media. Follow dataset terms and institutional guidance. Avoid unnecessary redistribution of raw videos. Report false positives and false negatives. Present the detector as a research prototype rather than a definitive forensic authority. Do not use its prediction alone for a high-impact judgment about a person or evidence. Generalization to unseen generators and real-world conditions requires validation.

## 19. Proposed manuscript structure

Follow the exact university, conference, or journal template if one is required.

1. Title and author affiliations.
2. Abstract.
3. Index Terms.
4. Introduction.
5. Related Work / Literature Review.
6. Research Gap and Contributions.
7. Proposed Methodology.
8. Dataset and Preprocessing.
9. Experimental Setup.
10. Results.
11. Robustness Analysis.
12. Explainability Analysis.
13. Discussion and Limitations.
14. Conclusion and Future Work.
15. References.

Until experiments are completed, use “Expected Outcomes and Hypotheses” in a proposal or interim review instead of presenting a completed Results section. For the final empirical paper, replace it with measured results and analysis.

## 20. Draft proposal-stage abstract

Deepfake detection remains challenging as generated media becomes more realistic and detection systems encounter changes in data domains and post-processing conditions. This project proposes a video-focused evaluation of a hybrid Dense-Swish-CNN and Bi-LSTM architecture, combining spatial feature extraction and sequential modelling. A frame-only CNN will serve as a baseline under comparable data splits and preprocessing. The planned evaluation will consider classification metrics, robustness to compression, blur, resizing, and noise, and Grad-CAM visualizations for selected frames. Cross-dataset evaluation will be performed only where access, labels, and modality are compatible. The study will document computational cost and the limitations of post-hoc explanations. Since implementation and experiments remain to be completed, this abstract describes a proposed study rather than reporting measured performance.

Revise after implementation. A final abstract should report actual experiments and measured findings without exaggeration.

## 21. Introduction writing outline

1. Define deepfake media and explain why reliable detection matters.
2. Describe how increasingly realistic synthesis makes artifact-based detection difficult.
3. Introduce dataset shift, generator shift, and post-processing.
4. Explain why video detection may require spatial and sequential evidence.
5. Introduce Dense-Swish-CNN + Bi-LSTM as a source-informed starting point.
6. Explain the role and limitations of visual explanations.
7. State research questions and experiments.
8. Define scope and limits: video-focused, not a complete audio-visual system.

Avoid claiming novelty merely because this architecture is being used in the project.

## 22. Methodology writing outline

### Task definition
Define video-level real/fake labels and the treatment of ambiguous or unusable examples.

### Data partitions
Split at video level, separate identities where possible, and do not use test data for model selection.

### Preprocessing
Describe video decoding, frame sampling, face detection/cropping, resizing, normalization, augmentation, and failed-file handling.

### Baseline
Describe the frame-only CNN, pretraining, output aggregation, training configuration, and evaluation.

### Hybrid model
Describe feature extraction, sequence construction, Bi-LSTM, classification head, loss, optimizer, and fine-tuning policy. Identify reproductions versus adaptations.

### Robustness
Define each transformation and its parameters, and state whether it is used for training or testing.

### Explainability
State target layer, target class, frame selection, and how true/false positives and negatives are sampled.

### Evaluation
Define metrics, positive class, threshold, hardware, software, seeds, and uncertainty reporting.

## 23. Limitations to acknowledge

Potential limitations include:
- The current review covers only three supplied papers.
- Dataset access and compute may restrict experiments.
- Selected datasets cannot represent every real-world generator.
- Face detection and crop selection can fail or introduce bias.
- Frame sampling can miss brief artifacts.
- The Bi-LSTM models only the sampled temporal span.
- Grad-CAM is post-hoc and spatial, not a full explanation of temporal reasoning.
- Cross-dataset comparisons can be invalid if labels, modalities, or preprocessing differ.
- Benchmark performance does not establish forensic certainty.

Include limitations that actually apply to the completed implementation and update this list as the project progresses.

## 24. Work plan

### Phase 1 — Literature and requirements
- Confirm source PDFs and bibliographic details.
- Verify the base paper's architecture and experimental protocol.
- Expand the literature search if the supervisor expects more papers.
- Confirm format, expected length, and review requirements.
- Finalize scope and research questions.

### Phase 2 — Dataset readiness
- Confirm access and terms.
- Inspect labels and file integrity.
- Create a video-level manifest.
- Design leakage-resistant splits.
- Test preprocessing on a small sample.

### Phase 3 — Baseline
- Implement frame-only CNN.
- Run a sanity check.
- Verify predictions and training behaviour.
- Record metrics and failures.

### Phase 4 — Hybrid model
- Implement/reproduce Dense-Swish-CNN features.
- Build sequence pipeline.
- Train Bi-LSTM.
- Record hyperparameters and checkpoint selection.

### Phase 5 — Robustness and explanations
- Transform held-out videos.
- Compare clean and degraded performance.
- Generate Grad-CAM examples, including failures.
- Record runtime and resources.

### Phase 6 — Analysis and writing
- Populate tables from actual outputs only.
- Compare models fairly.
- Evaluate hypotheses against evidence.
- Revise literature review and references.
- Write limitations, conclusion, and future work.

### Phase 7 — Final verification
- Verify logs and key outputs.
- Check figures and tables against measured results.
- Check for data leakage and test-set tuning.
- Verify citations and references.
- Obtain supervisor feedback.

## 25. Supervisor discussion checklist

Be ready to explain:
- Exact problem statement.
- Why video-level detection is the chosen scope.
- The base paper and what is reused/adapted.
- How the video pipeline differs from the source paper's original task.
- Which datasets are accessible.
- How video-level leakage is prevented.
- Why a frame-only baseline is needed.
- Which distortions will be tested.
- What Grad-CAM can and cannot explain.
- Which metrics will be reported.
- Actual implementation status.
- Which results have been measured, if any.
- Main limitations and intended contribution.

If implementation has not begun, say so and present the next milestone rather than suggesting training or evaluation is complete.

## 26. Final checklist

### Literature
- [ ] Read/check all cited papers.
- [ ] Attribute numerical results to their original authors.
- [ ] Synthesize studies rather than merely list them.
- [ ] State the review scope honestly.
- [ ] Verify references against publisher records.

### Method
- [ ] Define task and labels.
- [ ] Confirm dataset access and terms.
- [ ] Split at video level.
- [ ] Verify architecture against the base paper.
- [ ] Document adaptations.
- [ ] Label hyperparameters as proposed until used.
- [ ] Define robustness transformations.
- [ ] Explain Grad-CAM limitations.

### Results
- [ ] No invented results.
- [ ] Fair baseline/hybrid comparison.
- [ ] Metrics computed from saved predictions.
- [ ] Exclusions and failed runs documented.
- [ ] Cross-dataset evaluation claimed only if performed.
- [ ] Hypotheses evaluated against evidence.

### Submission
- [ ] Correct author and affiliation details.
- [ ] Required template followed.
- [ ] In-text citations and references match.
- [ ] Figures/tables readable.
- [ ] Supervisor feedback obtained.
- [ ] AI-use disclosure follows institutional rules.

## 27. References

[1] O. Prabhu, S. S. Naik, P. B. K., S. Prabhu, and K. Chadaga, “Countering Synthetic Realities: Advances, Challenges, and Future Directions in Deepfake Image Detection,” *Systems and Soft Computing*, vol. 8, Art. no. 200476, 2026, doi: 10.1016/j.sasc.2026.200476.

[2] S. Armagan, E. Gündogan, M. Kaya, and R. Alhajj, “An Integrated Explainable Framework for Multimodal Deepfake Detection Across Image, Audio, and Video Data,” *Ain Shams Engineering Journal*, vol. 17, Art. no. 104233, 2026, doi: 10.1016/j.asej.2026.104233.

[3] B. C. Soundarya and H. L. Gururaj, “A Novel Dense-Swish-CNN With Bi-LSTM Framework for Image Deepfake Detection,” *IEEE Access*, vol. 13, pp. 89641–89653, 2025, doi: 10.1109/ACCESS.2025.3570761.

[4] A. Rössler et al., “FaceForensics++: Learning to Detect Manipulated Facial Images,” in *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, 2019, doi: 10.1109/ICCV.2019.00009.

[5] B. Dolhansky et al., “The DeepFake Detection Challenge Dataset,” arXiv:2006.07397, 2020.

[6] Y. Li et al., “Celeb-DF: A Large-Scale Challenging Dataset for DeepFake Forensics,” in *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2020, doi: 10.1109/CVPR42600.2020.00327.

[7] R. R. Selvaraju et al., “Grad-CAM: Visual Explanations From Deep Networks via Gradient-Based Localization,” in *Proceedings of the IEEE International Conference on Computer Vision (ICCV)*, 2017, pp. 618–626, doi: 10.1109/ICCV.2017.74.

[8] Y. Wang et al., “ForgeryNIR: Deep Face Forgery and Detection in Near-Infrared Scenario,” *IEEE Transactions on Information Forensics and Security*, 2022. **Verify the complete volume, issue, page range, and DOI from the publisher before final submission.**

These are working references. Verify all metadata, and ensure each reference is actually cited in the final paper. Add more sources if the supervisor expects a broader literature review.

## 28. Master rule

Keep a strict boundary between what the literature reports, what the project proposes, and what experiments demonstrate:

- **Published finding:** attribute it to the original paper.
- **Proposed setting:** label it as a plan or initial configuration.
- **Hypothesis:** label it as something to test.
- **Measured result:** include only after the experiment has run and the output has been checked.
- **Research contribution:** claim only what the completed work and comparison with prior literature support.

This is the working master plan. Update it as the project progresses, and do not treat planned work as completed work.
