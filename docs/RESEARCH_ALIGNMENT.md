# Research alignment and unresolved evidence

## Exact stored base-paper reference

B. C. Soundarya and H. L. Gururaj, “A Novel Dense-Swish-CNN With Bi-LSTM Framework for Image Deepfake Detection,” *IEEE Access*, vol. 13, pp. 89641–89653, 2025, doi: **10.1109/ACCESS.2025.3570761**.

This is copied from master-plan section 6.3 and reference [3], preserved unchanged. The user refers to “DF3”; no explicit DF3 alias or PDF exists in the inspected project. Treat DF3 as an **unconfirmed alias**, not a different invented reference. DOI browsing could not access the publisher page and the official-domain search returned no matching result; exact architecture and publisher metadata are still unverified here. No paper methodology, layer counts, weights or numerical findings were invented.

## Objective-to-module mapping

| Research objective | Implemented now | Planned / unverified |
|---|---|---|
| Video preprocessing and useful face analysis | `pipeline.py`: ordered sampling, optional starter Haar association/crops, normalization/mask/provenance | Legitimate-dataset crop quality and identity tracking remain unverified |
| Data integrity and defensible evaluation | `data/manifest.py`, `data/splits.py`, `data/dataset.py`: annotation validation, grouped partitions, artifact integrity | Genuine research media and annotations not available; no guarantee for unknown identities/near duplicates |
| Conventional frame-only baseline | `models/baseline.py`, `training.py`: trainable CPU CNN, checkpointing and video-logit aggregation | Research-trained baseline and empirical generalization blocked by data |
| Dense-Swish spatial feature learning | Intention preserved in original plan and architecture | Exact paper encoder needs verification; not implemented at this checkpoint |
| Bi-LSTM temporal inconsistency learning | Ordered sequence/mask foundation available | Temporal model and training are Phase 4; baseline has no temporal reasoning |
| Classification metrics | `metrics.py`, baseline evaluator: accuracy, fake precision/recall/F1, ROC-AUC when valid, class-wise confusion/error IDs | Only fixture evaluation performed; no legitimate detection results |
| Explainable AI / Grad-CAM | No explanation algorithm implemented | Phase 5: gradients from declared target logit to selected CNN map; no heatmap proof claims |
| Usable local demonstration | Streamlit upload/analysis/frame/report interface and separate actual fixture CNN execution; original CLI preserved | Research inference awaits verified data/checkpoint; final empirical Phase 6 handover remains pending |

## Adaptations and decisions

The conventional CNN is an explicitly authorized initial baseline, not a silent replacement for Dense-Swish-CNN + Bi-LSTM. The small smoke configuration uses four frames and 32 × 32 images on geometric fixtures; the proposed research configuration retains 16 frames and 224 × 224. RGB / 255 normalization is inherited from Phase 1 and saved in checkpoints. Future paper/pretrained requirements must be versioned rather than applied silently.

Research labels remain real=0/fake=1 only with explicitly verified official annotations. Synthetic targets have distinct fixture names and provenance, and the default research CLI refuses synthetic checkpoints. Stored fixture metrics are software evidence, not measurements of the proposed research contribution.

## Document conflicts and smallest resolutions

1. The original master plan contains seven research work stages; the accepted NEXT_BUILDS.md contains six implementation phases. Preserve the original and use the six-phase roadmap for delivery status.
2. “DF3” appears in the user's directive but not in project evidence. Preserve reference [3] above and mark the alias unresolved until the original DF3 PDF/notes are available.
3. Candidate datasets are listed in the plan but no choice/acquisition is finalized. Recommend a small officially approved FaceForensics++ subset; do not declare it selected or obtained.
4. Earlier documentation described the entire project as preprocessing-only. Current-status additions now describe new baseline software while retaining Phase 1 historical documentation. Original versions of changed top-level documents are archived in `docs/audit-original-documents/`.

No empirical result or original reference in the master plan was rewritten. The research plan's proposal-stage status remains appropriate because no legitimate research experiment has been completed.
