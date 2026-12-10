# Training guide

## Hardware and budget

```bash
unset PYTHONPATH
py=.venv-review/bin/python
"$py" scripts/profile_hardware.py
```

The profiled machine has an Intel Core i3-1005G1 with two physical cores and four logical CPUs, 7.52 GiB RAM with 4.80 GiB available during profiling, and about 352 GiB free disk. Ubuntu 24.04.5, Python 3.12.3, Torch 2.5.1+cpu and torchvision 0.20.1+cpu ran a cached ImageNet-weight CPU forward. The Intel Iris Plus integrated GPU has no usable CUDA device in this environment. The raw profile is `outputs/finalization/hardware.json`.

The CPU configs use two Torch threads, zero loader workers, batch size four for images or two for video, a 180-second cooperative training budget, a 100-item training split cap, and per-epoch resume saves. Run one trainer at a time. The deadline allows the first complete epoch and checks at epoch boundaries. Video can also abandon a later incomplete epoch and retain the preceding completed state. Dataset validation, reporting and individual operations can extend wall time. `max_train_samples` rejects oversized splits so the sampler cannot silently change group membership or class balance.

If memory is tight, reduce `batch_size` first and keep `workers` at zero. For video, prepare a new bundle with a smaller `image_size` or `frame_count` and retrain. For images, prepare a new manifest with smaller `--size` and `--resize` together and measure validation performance. Mixed precision and gradient accumulation were unnecessary in these CPU pilots. The video trainer supports CUDA on a compatible Torch build. The current image trainer runs on CPU.

## Prepare data

Use publisher annotations and preserve verified original, derivative and identity IDs. On each addition, merge annotations into a new manifest or bundle, keep the previous frozen version, and check connected groups across sources before splitting. Keep a genuinely independent final test set outside model development. Existing local pilot paths are in the README. When restoring image assets at a different location, pass `--image-root` to the image train, benchmark or evaluate command. This preserves the manifest ID and verifies the source files against their original hashes.

```bash
"$py" -m deeptrace.image prepare --annotations annotations.csv --image-root images --provenance image-provenance.json --size 224 --resize 256 --output data/image/new-manifest
"$py" scripts/deeptrace dataset --annotations video-annotations.csv --video-root videos --provenance video-provenance.json --config configs/dataset-sdfvd2-pilot.json --output outputs/new-video-bundle
```

Image preparation uses exact and perceptual image fingerprints. Video preparation checks file readability and hashes exact duplicates. Both group known relationships and freeze split membership. The preview image pilot used explicit `--allow-ungrouped` because the publisher preview lacked relationship metadata. Keep that option for exploratory runs.

## Train, compare and resume

```bash
"$py" -m deeptrace.image train --manifest data/image/sid-pilot-manifest/manifest.json --config configs/image-train-cpu.json --output outputs/run-image
"$py" scripts/deeptrace train --dataset outputs/sdfvd2-letterbox-pilot --config configs/train-video-cpu.json --output outputs/run-video
"$py" scripts/deeptrace train --dataset outputs/sdfvd2-letterbox-pilot --config configs/train-video-hybrid-cpu.json --output outputs/run-hybrid
"$py" -m deeptrace.image train --manifest data/image/sid-pilot-manifest/manifest.json --config configs/image-train-finetune-cpu.json --output outputs/run-image-finetune
```

Compare validation log loss and discrimination alongside training time and model size. The hybrid and selective fine-tuning runs are optional CPU-sized comparisons. Training histories and validation metrics are written in each run, along with dataset IDs, configuration and checkpoint metadata. Video and image pilots use seed 42 and AdamW. The cached image head uses learning rate 0.001, and both video candidates and image fine-tuning use 0.0003. The image presets favor a frozen backbone. The fine-tune preset unfreezes only the final feature block and keeps feature normalization statistics in evaluation mode.

To resume, copy the original config to an explicit resume JSON with a higher total `epochs` value. Keep model, data, preprocessing, and optimization settings the same. Use a fresh output folder and pass the last checkpoint.

```bash
"$py" -m deeptrace.image train --manifest data/image/sid-pilot-manifest/manifest.json --config image-resume.json --resume outputs/run-image/checkpoints/last.pt --output outputs/resumed-image
"$py" scripts/deeptrace train --dataset outputs/sdfvd2-letterbox-pilot --config video-resume.json --resume outputs/run-video/checkpoints/last.pt --output outputs/resumed-video
```

For deployment use `best.pt` from the selected run, together with its provenance metadata. Video catalog registration requires `summary.json`, `config.json`, a matching checkpoint hash and its matching frozen bundle. Reproduced checkpoints may have different file hashes. Update the preferred path and SHA-256 when choosing a new run.

Compare aggregation on validation using the generated FrameCNN run.

```bash
"$py" scripts/compare_video_aggregation.py --dataset outputs/sdfvd2-letterbox-pilot --checkpoint outputs/run-video/checkpoints/best.pt
```

Use the browser smoke script with local Chrome and Playwright. For a fresh environment, install the optional browser test extra with `"$py" -m pip install --no-build-isolation -e '.[browser-test]'`.

```bash
"$py" scripts/verify-studio-browser.py --image input.jpg --video input.mp4 --output outputs/studio-check
```

The browser check exercises the selected pilot checkpoints and expects the FrameCNN report to include per-frame scores. Its video should be a readable clip with at least four valid sampled frames.

## Recall-focused video experiments

Run the ImageNet transfer candidate against the existing SDFVD2 bundle. This uses four CPU threads and computes frozen frame features once. The same registered architecture can read its checkpoint and score frames from an uploaded video.

```bash
"$py" scripts/deeptrace train --dataset outputs/sdfvd2-letterbox-pilot --config configs/train-video-recall-cpu.json --output outputs/run-video-recall
```

When `selection` is `balanced`, threshold search uses validation predictions only. It prefers thresholds with positive fake recall and at least 50% real recall, then ranks by balanced accuracy. Validation ROC-AUC breaks ties between epochs before fake recall and loss. Each best checkpoint stores its own operating threshold. The score remains uncalibrated. Leave the test partition and the application's demo uploads out of training and threshold selection.
