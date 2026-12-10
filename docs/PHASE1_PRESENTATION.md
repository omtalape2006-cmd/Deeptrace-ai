# Phase 1 review demonstration

## What is implemented

A working Python package and command-line application validates videos, inspects metadata, samples ordered frames, resizes to 224 × 224, converts to RGB float32, saves a padded sequence with a mask, and creates a visual HTML report. Optional face mode detects/crops a face with explicit exclusions. Unit and integration checks verify data and failure handling.

## Demonstrate in a review

1. From the project root run `python3 scripts/deeptrace --help`.
2. Run `python3 scripts/deeptrace demo --workspace outputs/review-demo` using a fresh output directory.
3. Open `outputs/review-demo/prepared/report.html` in a browser. Show the synthetic video metadata and 16 chronological frames.
4. Show `manifest.json`: source checksum, sampling indices, crop coordinates, config, environment versions, and exclusions.
5. Show the normalized tensor and mask using the README example.
6. Run `python3 -m pytest -q` to show correctness checks.
7. Show `NEXT_BUILDS.md` for the six-phase progression.

For your own accessible video, run `python3 scripts/deeptrace prepare /path/to/video.mp4 --output outputs/my-video --mode full-frame`. Optional `--mode face` demonstrates the starter face cropper.

## How to describe the 10% milestone

“Phase 1 of DeepTrace AI is implemented as the initial 10% milestone. The working output is a reproducible video-to-frame preprocessing pipeline with saved tensors, metadata, and a visual report. The next phase adds a validated labeled dataset and leakage-resistant partitions. Detection models and measured accuracy are later deliverables.”

The 10% figure is the requested review milestone, not a claim that 10% of model accuracy or research validation has been achieved. No trained detection model exists yet.
