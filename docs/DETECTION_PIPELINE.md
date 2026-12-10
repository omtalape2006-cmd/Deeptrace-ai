# Detection pipeline

## Image upload

1. The UI or CLI validates byte size and decodes a supported still image using Pillow. The default policy bounds encoded size and pixel count.
2. Preprocessing applies EXIF orientation, RGB conversion, resizing and the checkpoint's center crop and normalization.
3. EfficientNet-B0 outputs three logits. Softmax provides the displayed class scores, and the highest score determines the image label.
4. Grad-CAM targets that label and overlays the heatmap on the actual model crop. The Studio shows the scores, crop, heatmap and checkpoint details.

Low-quality images, a manipulation outside the crop, and media from unseen sources can change predictions. The class scores are uncalibrated.

## Video upload

1. The UI or CLI validates size, playable metadata, first-frame decode and checkpoint resource limits.
2. The pipeline samples chronological positions across the clip and decodes up to the final selected position. Full-frame mode resizes with padding. Face mode uses an OpenCV frontal-face detector and an overlap heuristic to follow the previous crop. It returns a clear error when too few valid frames survive.
3. Frames become RGB tensors in `[0, 1]` with a validity mask. If decoding ends early, the reader can retry against the readable prefix and report partial coverage.
4. FrameCNN scores individual valid frames, averages their logits, and applies sigmoid. The hybrid passes frame features through a Bi-LSTM and produces a clip-level logit. The stored threshold converts the fake score to a binary label.
5. The UI shows sampled frames, Grad-CAM, and true per-frame model scores for FrameCNN. Report exports include checkpoint metadata and frame timestamps. Clip predictions use the video-level score.

Sampled frames can miss brief edits. Grad-CAM shows regions influencing a score and has no verified localization accuracy. The video checkpoints support `REAL` and `FAKE` as a combined category. No trained video checkpoint distinguishes `AI_GENERATED` from `MANIPULATED`.

The Studio reports missing or incompatible weights and does not substitute a random model. New datasets should go through the frozen manifest or bundle interfaces so training and inference can keep the same class and preprocessing contract.
