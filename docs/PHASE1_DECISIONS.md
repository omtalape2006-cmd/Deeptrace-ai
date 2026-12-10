# Phase 1 implementation decisions

- Phase 1 is the first approximately 10% review milestone, not a measured percentage of total research effort.
- Implement CPU-only media preparation first. PyTorch, classifier training, dataset acquisition, and paper reproduction are later work.
- Use locally available OpenCV and NumPy; do not require a network download to run the installed-environment demo.
- Default to full-frame mode for the synthetic demonstration. This is a preparation mode, not the final face-based training policy.
- Optional face mode uses OpenCV's locally available Haar cascade with recorded resource checksum. It is a starter detector, not a claim of research-grade detection quality.
- Select the largest first detected face; subsequent sampled detections require bounding-box IoU >= 0.1 against the prior box. Failed tracks are excluded, with no whole-frame fallback. This lightweight association can fail for motion or identity changes and does not establish identity tracking. Replace/evaluate it in Phase 2.
- Sample unique indices uniformly from first through last frame. Short videos have fewer valid frames and zero padding with a boolean mask.
- Decode sequentially through the final selected index rather than seeking to keyframes. Reject truncated input rather than returning a misleading complete sequence.
- RGB / 255 is Phase 1 normalization. A pretrained encoder may require different normalization in Phase 3; configurations/artifacts must be versioned when this changes.
- Timestamps use frame index / nominal FPS. Variable-frame-rate presentation timestamps are not supported by this phase.
- New output directories prevent accidentally overwriting previous results. Decoder limits are local guardrails; OpenCV read calls are not hard-interruptible. Do not expose this CLI as a public untrusted-upload service.
- No training metrics, real/fake scores, or accuracy claims are produced by Phase 1. Synthetic media demonstrates plumbing only.
