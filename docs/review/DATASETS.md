# Datasets

| Dataset | Actual use | Split and constraints |
|---|---|---|
| SDFVD2 video pilot | Binary training and evaluation. Publisher real/fake class-folder annotations. | 106 clips. Training 27 real and 37 fake. Validation 16 real and 5 fake. Test 10 real and 11 fake. Known sources and exact duplicates are considered during split generation. Verified identity relationships and re-encoded duplicate checks remain incomplete. |
| SID-Set viewer previews | Three-class image transfer learning. Publisher-supplied labels. | 90 JPEG previews, split 54 train, 18 validation, 18 test. Source and identity metadata were absent. This is a local pilot holdout from upstream training previews. |
| Meso4 local metadata | Face-crop checkpoint provenance reference. | Six prepared sequences are missing, and the recorded training run cannot be reconstructed here. |
| Software fixtures | Generated media for automated tests. | Separate from the research splits. |
| Review videos | Demonstration only. | Four reconstructions from labeled SDFVD2 test frames. The review manifest pins their hashes. |

Store source media and annotations under the local `data/` area. Keep the prepared video tensors, dataset manifests, quality reports and splits in versioned local bundles. Reuse a frozen bundle for resuming or evaluating its checkpoint. Use explicit annotations and keep related originals, edits and identities together where reliable IDs exist. The existing dataset and bundles were left in place during review cleanup.

Publisher links and recorded licensing are in [Datasets and models](../DATASETS_AND_MODELS.md). See [Dataset preparation](../TRAINING_GUIDE.md) for reproducible commands.
