# Models and checkpoints

| Model | Classes | Current use |
|---|---|---|
| EfficientNet-B0 | REAL, AI_GENERATED, MANIPULATED | Default image model. ImageNet features with a locally trained head. It classified 9/18 local SID preview test images correctly. |
| FrameCNN, `video-frame` | REAL, FAKE | Default experimental video checkpoint. It classified 10/21 test clips correctly and missed all 11 fakes. |
| FrameCNN, `frame-42` | REAL, FAKE | Fixed review checkpoint. Its threshold was selected on validation, then it caught 3/11 test fakes and flagged 6/10 real test videos. |
| Dense-Swish CNN + Bi-LSTM | REAL, FAKE | Historical and paired temporal comparison runs. Temporal modeling did not establish reliable improvement in the local pilot. |
| Texture CNN | REAL, FAKE | Comparison candidate using local texture and high-pass residuals. |
| EfficientNet video transfer | REAL, FAKE | Comparison candidate using cached, frozen ImageNet frame features and a trained binary head. |
| Meso4 | REAL, FAKE | Face-crop comparison. The weights load, while training provenance and accuracy remain unverified. |

## How each architecture works

- **EfficientNet-B0 (image)** uses an ImageNet-pretrained feature extractor and a locally trained three-class output head. Grad-CAM highlights regions in the normalized model crop that influenced the image score.
- **FrameCNN** encodes each sampled frame with three convolution stages and averages the logits for valid frames. The default and review checkpoints use this same architecture with different fitted weights and thresholds.
- **Dense-Swish CNN + Bi-LSTM** encodes each frame with dense convolution blocks and SiLU activation. A bidirectional LSTM uses frame order and pools the sequence into a video-level score.
- **Texture CNN** feeds the model both RGB pixels and residuals from a local smoothing operation. It pools feature means and variation, scores individual frames, and aggregates them across the clip.
- **EfficientNet video transfer** uses frozen intermediate and later ImageNet features. A locally trained binary head scores each sampled frame, and the video result aggregates scores from valid frames.
- **Meso4** uses four convolution blocks on face crops and averages valid-frame logits. It needs enough detectable face crops to score a clip.

The video score comes from sigmoid applied to a video logit. Frame-based models aggregate valid frame logits before classification. The image scores come from softmax over three logits. The stored video threshold determines the verdict. These scores are uncalibrated.

The app matches preferred artifacts by path and SHA-256 from [inference defaults](../../configs/inference-defaults.json). The [demo manifest](../../demo/manifest.json) records the checkpoint to select for manual uploads during the review. Keep `best.pt` for inference and keep `last.pt` for runs that need to resume. [Detailed results](../EVALUATION.md) · [Training commands](../TRAINING_GUIDE.md)
