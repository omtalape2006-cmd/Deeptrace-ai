# DeepTrace AI pipeline today and target design

## Current workflow

```mermaid
flowchart LR
    A[Upload or review clip] --> B[Validate and decode locally]
    B --> C[Checkpoint-specific preprocessing]
    C --> D[Image or video prediction]
    D --> E[Verdict and Grad-CAM]
    E --> F[Studio report and local artifacts]
    G[Annotations and provenance] --> H[Frozen grouped split]
    H --> I[Local training and validation]
    I --> J[Verified checkpoint]
    J --> C
```

The UI, inference, and report assembly run in the same Streamlit process. Images use a normalized center crop and EfficientNet-B0. Videos sample frames chronologically, resize or crop per checkpoint, mask invalid frames, and compute a binary score. The studio presents a sampled timeline, frame scores where supported, Grad-CAM, and local report exports. Review clips can be uploaded through Video Forensics. See [Detection pipeline](../DETECTION_PIPELINE.md) for actual inputs, limits and failure paths.

## Target and implementation order

| Order | Current state | Target and acceptance evidence |
|---|---|---|
| 1. Establish data quality | The 106-video and 90-image pilots are small. Identity and relation labels are incomplete. | Acquire an authorized, versioned dataset with original-to-edit links, identity groups and generator or manipulation metadata. Verify rights, decode quality and exact or near-duplicate overlap. Keep an untouched external test set. |
| 2. Measure a credible baseline | The video model catches some fakes at the cost of many false positives. Existing holdout results were viewed historically. | Train a transfer-learning frame baseline on the improved data. Report fake recall at a defined false-positive rate, balanced accuracy, PR-AUC, ROC-AUC, counts and intervals. Compare variants on the same development partitions. |
| 3. Improve generalization | Current video inference samples a few frames. Full-frame and face-crop paths serve different models. | Compare frame sampling, face crops versus full frames, augmentation, and temporal aggregation. Keep each change only if it helps on independent identities or sources within the latency budget. |
| 4. Validate outputs | The current video outputs are binary and model scores are uncalibrated. | Freeze the operating threshold on validation and test it once externally. Measure distortion robustness and provide an uncertain result when policy requires it. Introduce three video classes after collecting verified generated and manipulated video labels. |
| 5. Package and deploy | Local Streamlit runs synchronously and saves reports to local artifacts. | Keep the current Python inference boundary. Add an API and worker only for remote or concurrent usage. Define model versions, artifact retention, access control, monitoring and rollback before deployment. |
| 6. Maintain | Bundle hashes and reports establish local reproducibility. | Add independent regression data, automated evaluation at release time, versioned monitoring, and a documented process for retraining and reverting models. |

Prioritize step 1 before adding more training capacity. Keep the review pack isolated from data preparation and model selection. Treat the demonstrated predictions as a software walkthrough and show the full recorded metrics alongside them.
