# Evaluation

## Method

The recorded pilots reused frozen dataset splits. Validation log loss selected the checkpoint within each run and the preferred pilot for each media type. Candidate checks included classification metrics, inference contract, training time, checkpoint size and measured peak RSS. The test partition was excluded from optimization and selection for this finalization pass. Both holdouts have historical results in the checkout, so they are reused pilot holdouts and provide limited evidence of generalization.

## Validation and cost

| Candidate | Validation accuracy | ROC-AUC or macro F1 | Log loss | Training time | Peak process RSS |
|---|---:|---:|---:|---:|---:|
| Previous SID image checkpoint | 7/18 | F1 0.376 | 0.961 | historical run | historical run |
| Cached EfficientNet head, selected | 7/18 | F1 0.376 | 0.939 | 12.02 s | 454 MiB |
| EfficientNet final-block fine-tune | 9/18 | F1 0.464 | 0.980 | 23.85 s | 461 MiB |
| FrameCNN, selected | 16/21 | AUC 0.300 | 0.673 | 4.78 s | 454 MiB |
| Dense-Swish CNN + Bi-LSTM | 16/21 | AUC 0.438 | 0.688 | 18.80 s | 576 MiB |

Both new video runs stopped after three epochs with zero fake recall on validation. They shared the same preparation, seed and maximum budget. The reported RSS is process-wide and includes model and dependency loading. On FrameCNN, switching from mean logit to mean probability made a negligible difference. Median probability changed validation AUC from 0.300 to 0.325 and did not improve fake recall or F1. The existing mean-logit rule was retained.

## Selected checkpoints on local test

| Checkpoint | Accuracy | Other metrics | File size | Mean evaluation time |
|---|---:|---|---:|---:|
| `outputs/finalization/image-cached/checkpoints/best.pt` | 9/18, 50.0% | Macro F1 0.493, log loss 0.928 | 16,348,538 bytes | 54 ms/image |
| `outputs/finalization/video-frame/checkpoints/best.pt` | 10/21, 47.6% | Fake recall 0%, F1 0, ROC-AUC 0.473, FPR 0%, FNR 100% | 28,144 bytes | 29 ms/prepared clip |

The image one-vs-rest ROC-AUC was 0.611 for real, 0.875 for generated and 0.778 for manipulated. Its confusion matrix, with true classes on rows and predictions on columns in that order, was `[[2,1,3],[2,4,0],[1,2,3]]`. The video matrix in real/fake order was `[[10,0],[11,0]]`. Video fake precision is undefined because the checkpoint called zero clips fake. Timings include reading prepared evaluation items and the CPU forward. They exclude original video decoding, Grad-CAM and browser rendering.

The image held-out accuracy stayed at 50% compared with the previous pilot. The selected video run numerically exceeds the previous letterbox hybrid's 28.6% accuracy by 19 percentage points on the same test labels, while its fake recall fell from 18.2% to zero. This is evidence of a majority-class failure, and no dependable detection improvement was demonstrated. Per-frame video accuracy cannot be measured from clip-level labels.

Metrics, per-class rates, raw predictions, training curves and aggregation results are under `outputs/finalization/`. The best next experiment needs verified identities and more diverse examples, including fully generated video, with a separate external holdout. Perturbation tests for compression, resizing and blur, and threshold calibration should use held-out development data before scoring the external test.

## Recall-focused local retraining

Four sequential CPU runs used all four logical threads and the same 64-video SDFVD2 training split. The validation split had 5 fake and 16 real clips. Thresholds were selected on validation with a preference for positive fake recall and at least 50% real recall. Candidate selection used validation balanced accuracy, then AUC, fake recall and loss. The test split was opened for the selected candidate only.

| Candidate | Epochs run | Wall time | Validation balanced accuracy | Validation fake recall | Validation ROC-AUC |
|---|---:|---:|---:|---:|---:|
| FrameCNN with augmentation | 18 | 12.2 s | 64.4% | 3/5 | 0.425 |
| Dense-Swish CNN + Bi-LSTM with augmentation | 16 | 107.7 s | 63.8% | 2/5 | 0.563 |
| Frozen ImageNet EfficientNet transfer | 17 | 14.2 s | 58.1% | 3/5 | 0.425 |
| Texture CNN with augmentation | 20 | 36.2 s | 53.8% | 1/5 | 0.325 |

FrameCNN won on validation and used a saved threshold of 0.4846214354. On the 21-clip historical holdout, it detected 3 of 11 fakes and mislabeled 6 of 10 real videos. Accuracy was 33.3%, balanced accuracy 33.6%, fake precision 33.3%, fake recall 27.3%, fake F1 0.30 and ROC-AUC 0.30. The prior FrameCNN had 0% fake recall and 50% balanced accuracy. The new threshold and run traded missed fakes for more false alarms. The evidence did not support promoting the candidate to the default.

The run is selectable as **Frame CNN · frame-42** in Video Forensics. Chrome verified prediction, frame scores, Grad-CAM and report export using a generated video fixture. A file hash check found zero exact overlaps between the 64 training sources and 101 identified local demo or upload-test videos. That check cannot establish identity independence or detect re-encoded copies.

See `outputs/video-retraining/selection.json`, `selected-test/metrics.json`, `training-isolation.json` and `browser/verification.json`. The four run configurations and checkpoints are saved in the same directory. Greater training compute on this split has limited value until a larger, identity-grouped corpus and fresh independent holdout are available.
