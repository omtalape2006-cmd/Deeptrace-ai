# DeepTrace image detection — development context

Implementation date: 2026-11-02. Repository: `/home/om/Downloads/deeptrace`.

## 1. Overview and implementation stage

The independent image system is implemented and has a locally trained **limited
pilot** checkpoint. It accepts a still image, runs a real three-class EfficientNet-B0
forward pass, returns softmax probabilities, and generates Grad-CAM visualizations.
CLI, Streamlit, dataset preparation, training, evaluation, and resume are implemented.
This is an executable college-project prototype, **not a sufficiently validated
deepfake detector**. Its small local test accuracy is 50% on 18 images.

The existing video system remains at its original module and checkpoint paths.
Only a sidebar routing branch was added to the existing dashboard; image logic lives
under `src/deeptrace/image/`. No video architecture, preprocessing, inference,
explainability, experiment, or checkpoint was redeveloped.

## 2. Classes and annotation policy

The class order is fixed everywhere: `0 REAL`, `1 AI_GENERATED`, `2 MANIPULATED`.

| Class | Annotation meaning |
| --- | --- |
| REAL | Authentic photograph, supported by dataset/source annotation |
| AI_GENERATED | Fully synthesized image, supported by generator/dataset annotation |
| MANIPULATED | Photograph with substantive edits: face swapping/editing, inserted/removed objects, inpainting, compositing |

Routine resizing, compression, orientation correction, or color normalization alone
does not establish MANIPULATED. Unknown Internet images cannot be assigned REAL by
appearance. A text-only news alteration does not establish image manipulation.
Conflicting exact-image labels are excluded. Explicitly uncertain labels and invalid
images are excluded and recorded. Software fixtures use `kind=software_fixture`,
are never research data, and require explicit `--software-test` authorization.

## 3. Dataset investigation and selection

The local repository contains video-derived frames, generated software fixtures,
recordings and video metadata. These do not establish the requested three still-image
classes; none was relabelled for image research training.

| Candidate | Verified fit and access | Decision |
| --- | --- | --- |
| SID-Set | Publisher labels 0 authentic, 1 synthetic, 2 tampered; Hugging Face card declares CC BY 4.0; train/validation public, official test acquired separately | Selected for pilot |
| GenImage | Publisher provides AI-generated and ImageNet-derived nature images; archive links available; no third manipulation class | Future cross-generator benchmark; underlying ImageNet terms must be reviewed |
| DGM⁴ | Human-centric news with image and text edits; original and face-edited samples can contribute, but text-only fake labels must not become MANIPULATED | Not mixed into pilot; requires annotation adapter and source/donor grouping |
| DEFACTO | Copy-move, splicing, removal and morphing; access request form; underlying COCO/other image rights apply | Future manipulation coverage after access/terms review |

Primary sources checked:

- [SID-Set publisher card](https://huggingface.co/datasets/saberzl/SID_Set/blob/main/README.md)
- [SIDA official implementation](https://github.com/hzlsaber/SIDA)
- [GenImage official repository](https://github.com/GenImage-Dataset/GenImage)
- [DGM⁴ official repository](https://github.com/rshaojimmy/MultiModal-DeepFake)
- [DGM⁴ publisher dataset card](https://huggingface.co/datasets/rshaojimmy/DGM4)
- [DEFACTO publisher access and licensing page](https://defactodataset.github.io/)

The SID publisher's licensing declaration is recorded, not independently adjudicated
for every incorporated image. Preserve creator attribution and the downloaded
dataset card. DGM⁴'s hosted metadata declares Apache 2.0; that is not a blanket
clearance of underlying news photographs. DEFACTO defers rights to source datasets.

### Actual acquired subset

`data/image/sid-preview-pilot/` contains 90 labelled images, 30 per class, downloaded
from the publisher's dataset-viewer API. They are **JPEG preview derivatives**, not
the original full-resolution parquet payloads. No local transformation was applied
to the downloaded bytes. The full hosted dataset is approximately 140 GB, so it was
not downloaded on this machine. Downloading previews is an explicit pilot choice.

Acquisition scans the upstream **training split only**, taking the first 30 available
examples per class. This is not a random representative sample. IDs, upstream row
indices, revision, labels, derivative URLs without expiring signatures, byte hashes,
retrieval time, attribution, and any failures are retained. Acquisition completed
without download failures. This snapshot is reproducible locally; future live API
ordering/revisions are not guaranteed identical. The original data remain unchanged.

## 4. Preparation and split policy

CSV required columns: `sample_id,relative_path,label,label_source`.
Optional columns: `source_group,identity_group,official_split,uncertain`.
Group columns can contain `|`-separated IDs, allowing an original and multiple donor
sources/identities to connect. Use globally meaningful IDs, including dataset prefixes
where appropriate. Templates are under `configs/image-*-template.*`.

Preparation validates explicit provenance, paths, file decoding, labels, dimensions,
file hashes, decoded-pixel hashes, and perceptual hashes. It performs:

1. Exact byte/pixel duplicate detection; identical-label duplicates are deduplicated,
   conflicting labels exclude all exact copies.
2. 63-bit DCT perceptual hash comparison with Hamming distance <= 6 by default.
3. Transitive union of near matches, source relations, and identity relations.
4. Deterministic group partition search with seed 42, targeting 60/20/20 class counts.
5. Rejection if every partition cannot contain all three classes without splitting a group.

Near matches are grouped rather than automatically discarded: a substantive edit
can legitimately change an image's label. Similarity matching is approximate and
can miss relations or over-group unrelated images. It does not identify every person.
Missing source/identity metadata is rejected unless `--allow-ungrouped` is explicit.
The SID preview provides no usable original/donor/identity relationship map, so that
flag was used and **all 90 samples have a relationship-uncertainty record**.
No sample was excluded and no near-duplicate pair was detected at the chosen threshold.
This is not proof that no related content exists.

The pilot manifest has 54 training images and 18 images in each local holdout, balanced
across classes (18/6/6 per class). Both holdouts come from the upstream training pool;
the local test is **not SID-Set's official test**. The adapter rejects upstream
validation/test annotations rather than accidentally repartitioning official holdouts.
Manifests have a content hash, input/provenance/preprocessing records, quality report
hash, per-image hashes and group/split assignments. Loaders recheck bytes before use.
Preparation is bounded to 5000 samples because near-duplicate comparison is quadratic.

## 5. Complete pipeline architecture

```text
publisher labels / explicit CSV + provenance
  -> bounded image validation + RGB/EXIF normalization
  -> exact/pixel/perceptual grouping + source/identity grouping
  -> immutable manifest + reproducible grouped train/validation/test
  -> shared deterministic preprocessing
  -> ImageNet EfficientNet-B0 features + three-logit classification head
  -> cross-entropy / AdamW / validation loss selection / early stopping
  -> best.pt and resumable last.pt
  -> checkpoint-exact inference + softmax + predicted-class Grad-CAM
  -> independent Streamlit image page or CLI JSON and PNG artifacts
```

Training/inference preprocessing is identical: validate file bytes and decoder format,
reject animated/multipage inputs, EXIF transpose, composite transparency onto white,
RGB conversion, bicubic resize of shorter side to 256, center crop 224×224, float32
CHW conversion, ImageNet mean `[0.485,0.456,0.406]` and std `[0.229,0.224,0.225]`.
The byte limit is 20 MiB and pixel limit 25 million. Extreme aspect-ratio resizing is
bounded. JPEG/PNG/WebP/BMP/single-frame TIFF are supported. No class-specific image
transform, filename cue or mask is supplied to the classifier.
Center cropping can discard a tampered region; this is a known baseline limitation.

## 6. Files and ownership

```text
src/deeptrace/image/
  __init__.py, __main__.py    Package and independent CLI
  acquire.py                 Bounded labelled SID preview downloader
  preprocessing.py           Validation, orientation, RGB, resize and normalization
  data.py                    Manifest integrity, duplicates, groups, splits, dataset
  model.py                   EfficientNet builder and guarded checkpoint loading
  training.py                CPU training, metrics, benchmark, evaluation, resume
  inference.py               Predictions and image Grad-CAM
  dashboard.py               Independent Streamlit image page
configs/image-train-pilot.json
configs/image-annotations-template.csv
configs/image-provenance-template.json
requirements-image.txt
tests/test_image.py
scripts/verify-image-browser.py
data/image/sid-preview-pilot/        Local labelled derivatives and source records
data/image/sid-pilot-manifest/       Frozen manifest and quality report
outputs/image/                      Local runs, benchmark and verification artifacts
docs/IMAGE_DETECTION_GUIDE.md        This context document
```

Existing video CLI, models, data handling and Grad-CAM modules are not imported as
image implementations. NumPy/OpenCV/Pillow/Torch and the existing Streamlit shell
are reused. Image run summaries are named **image_summary.json**, because the old
video registry scans for `summary.json`. Do not change that name without checking
registry isolation. Existing video checkpoints must never become image choices.

## 7. Model and pretrained initialization

`image_efficientnet_b0_v1` uses torchvision EfficientNet-B0, replacing the ImageNet
classifier with a three-output linear layer. There are 4,011,391 parameters; with the
default frozen backbone, 3,843 head parameters train. Features run in evaluation mode
during head training to preserve pretrained batch-normalization statistics.

Official `EfficientNet_B0_Weights.IMAGENET1K_V1` weights were successfully downloaded
and loaded. Their cache is
`~/.cache/torch/hub/checkpoints/efficientnet_b0_rwightman-7f5810bc.pth`.
See [torchvision's documented architecture and transforms](https://docs.pytorch.org/vision/0.20/models/generated/torchvision.models.efficientnet_b0.html).
If downloading fails, training raises an actionable error. `random_explicit` is an
opt-in offline initialization policy, recorded in checkpoints; it never claims
pretraining. Tests use it solely with generated software fixtures. Loading a trained
checkpoint constructs the architecture without downloading anything, then loads its
saved state strictly.

## 8. Training methodology

Pilot configuration: maximum 5 epochs, batch size 2, AdamW, learning rate 0.001,
weight decay 0.0001, patience 2, seed 42, two CPU threads, zero worker processes,
frozen backbone, ImageNet initialization. No random augmentation is used in this
first baseline. Seeds cover Python, NumPy, Torch and epoch-specific loader shuffling;
deterministic algorithms are requested. Cross-platform bitwise equality is not promised.

Training minimizes three-class cross-entropy. Lowest validation log loss selects
`best.pt`; `last.pt` additionally stores optimizer state, RNG state, selection state
and history. Patience-based stopping is implemented, but did not activate in this
five-epoch run because validation loss continued improving. Training never reads
test samples for optimization or selection. Resume uses a fresh output directory,
the identical dataset/config, and a larger total epoch target. Interrupted-vs-continuous
fixture state equality is tested. Full backbone tuning is configurable, not benchmarked
as a recommended setting on this machine.

## 9. Installation and preparation commands

From the repository root on Ubuntu (Python 3.12 was used):

```bash
python3 -m venv .venv-review
env -u PYTHONPATH .venv-review/bin/python -m pip install -r requirements-review-cpu.txt
env -u PYTHONPATH .venv-review/bin/python -m pip install -r requirements-prototype.txt
env -u PYTHONPATH .venv-review/bin/python -m pip install -r requirements-image.txt
env -u PYTHONPATH .venv-review/bin/python -m pip install --no-deps --no-build-isolation -e .
env -u PYTHONPATH .venv-review/bin/python -m pip check
```

Torch 2.5.1+cpu remains unchanged. Added torchvision 0.20.1+cpu; existing Pillow
11.3.0 is reused. The optional package extra is `.[image,ui,dev]`; the CPU profile above
is preferred on this machine. Ubuntu may need `python3-venv`, `libgl1` and
`libglib2.0-0`. A fresh full network environment installation was not performed.

The following acquisition/preparation commands produced the current local corpus.
They refuse to overwrite existing paths: use new output names for a new snapshot.

```bash
env -u PYTHONPATH .venv-review/bin/python -m deeptrace.image fetch-sid --per-class 30 --max-rows 600 --output data/image/sid-preview-pilot
env -u PYTHONPATH .venv-review/bin/python -m deeptrace.image prepare --annotations data/image/sid-preview-pilot/annotations.csv --image-root data/image/sid-preview-pilot --provenance data/image/sid-preview-pilot/provenance.json --output data/image/sid-pilot-manifest --allow-ungrouped
```

For manually acquired data, populate the CSV and provenance templates from verified
annotations, including original/donor/identity groups. Do not set `labels_verified`
to true without checking source annotations and access terms.

## 10. Benchmark, train, resume and evaluate commands

These are the exact pilot commands; their output paths now exist. For a fresh run,
change only output destinations while preserving the frozen manifest/config.

```bash
env -u PYTHONPATH .venv-review/bin/python -m deeptrace.image benchmark --manifest data/image/sid-pilot-manifest/manifest.json --config configs/image-train-pilot.json --steps 3 --output outputs/image/benchmark-pilot.json
env -u PYTHONPATH .venv-review/bin/python -m deeptrace.image train --manifest data/image/sid-pilot-manifest/manifest.json --config configs/image-train-pilot.json --output outputs/image/sid-pilot
env -u PYTHONPATH .venv-review/bin/python -m deeptrace.image evaluate --manifest data/image/sid-pilot-manifest/manifest.json --checkpoint outputs/image/sid-pilot/checkpoints/best.pt --split test --output outputs/image/sid-pilot-test
```

Resume template: copy the training JSON to `configs/image-resume.json`, increase
`epochs` to a total greater than 5, retain every other value, then:

```bash
env -u PYTHONPATH .venv-review/bin/python -m deeptrace.image train --manifest data/image/sid-pilot-manifest/manifest.json --config configs/image-resume.json --resume outputs/image/sid-pilot/checkpoints/last.pt --output outputs/image/sid-resumed
```

The resume command is documentation, not an executed research extension. Do not
tune this pilot using its already inspected test holdout; use a new untouched
evaluation population for future model claims.

## 11. Inference and application commands

```bash
cd ~/Downloads/deeptrace
bash scripts/launch-prototype.sh
```

Open `http://127.0.0.1:8501`, select **Image Detection** in the Detection system
sidebar, upload an image, and click **Analyze Image**. The default video page and its
six navigation pages remain available under **Video Detection**.
Image choices are local `outputs/image/**/checkpoints/best.pt` files only.
An administrator can override discovery with `DEEPTRACE_IMAGE_CHECKPOINT=/absolute/path/best.pt`.
No checkpoint: the UI explains training is required and disables analysis. Invalid
or corrupt input: an understandable error, with no fabricated output. Results are
session-scoped and tied to image/checkpoint hashes; uploads are not saved by the
image UI. CLI predictions save requested artifacts explicitly.

```bash
env -u PYTHONPATH .venv-review/bin/python -m deeptrace.image predict /path/to/image.jpg --checkpoint outputs/image/sid-pilot/checkpoints/best.pt --output outputs/image/new-prediction
env -u PYTHONPATH .venv-review/bin/python -m deeptrace.image --help
```

The executed example used
`data/image/sid-preview-pilot/images/full_synthetic_063970.jpg` and saved results in
`outputs/image/example-prediction/`. It returned AI_GENERATED with probabilities
REAL 0.09432070, AI_GENERATED 0.78707701, MANIPULATED 0.11860227. That image is from
the sampled corpus; this single result is a functionality demonstration, not independent
evidence of accuracy. Softmax confidence does not measure forensic certainty.

## 12. Checkpoint and artifact locations

- `outputs/image/sid-pilot/checkpoints/best.pt`: 16,348,218 bytes; selected epoch 5.
- `outputs/image/sid-pilot/checkpoints/last.pt`: 32,716,650 bytes; resumable epoch 5.
- `outputs/image/sid-pilot/image_summary.json`: actual training summary.
- `outputs/image/sid-pilot/config.json`: config, manifest path, provenance and environment.
- `outputs/image/sid-pilot/history.csv` and `history.json`: measured epoch history.
- `outputs/image/sid-pilot/validation_metrics.json`: selected checkpoint validation metrics.
- `outputs/image/sid-pilot-test/metrics.json` and `predictions.json`: frozen local holdout.
- `outputs/image/benchmark-pilot.json`: measured CPU optimization benchmark.
- `outputs/image/example-prediction/`: original, model crop, heatmap, overlay and JSON.

Best checkpoint SHA-256:
`d79ace5f11a366fe07800b1f2ff1545dab5d4fb5972923bb5252c1bf687845b3`.
Weights, datasets and outputs remain ignored by Git, so a fresh clone requires
restoring these assets or rerunning acquisition/training. Checkpoint files store
class mapping, architecture, preprocessing, initialization, provenance, training
counts, bundle ID, selection epoch, limitations and metrics. Loading uses
`torch.load(..., weights_only=True)` and strict parameter checks; use trusted local
checkpoints, never arbitrary uploaded weights.

## 13. Actual measured results

All numbers below describe this tiny publisher-preview pilot only.

| Measure | Selected validation | Local test holdout |
| --- | ---: | ---: |
| Images | 18 | 18 |
| Accuracy | 0.388889 | 0.500000 |
| Balanced accuracy | 0.388889 | 0.500000 |
| Macro F1 | 0.376190 | 0.493007 |
| Log loss | 0.960874 | 0.906613 |

Test confusion matrix, rows=true and columns=predicted, order
REAL / AI_GENERATED / MANIPULATED:

```text
2 1 3
2 4 0
1 2 3
```

Test per-class recall: REAL 0.333333; AI_GENERATED 0.666667; MANIPULATED 0.500000,
with six images of each class. Per-class precision/F1/support are in `metrics.json`.
There is no external-domain, official-test, calibration, localization-IoU, robustness
or statistically reliable accuracy result. No confidence intervals are implemented.
The test was not used for training or checkpoint selection. Do not describe this
pilot as a validated general-purpose detector.

## 14. Grad-CAM

The target is the predicted class logit. A temporary forward hook captures the final
EfficientNet feature activation; `autograd.grad` obtains its gradient. Spatially
averaged channel gradients weight features, followed by ReLU, bilinear upsampling
and positive-maximum normalization. Hooks are removed in `finally`. It works with a
frozen backbone by enabling input gradients, without accumulating parameter gradients.

The UI shows original image, actual center-cropped model view, heatmap and overlay.
The heatmap aligns to the **model crop**, not uncropped original coordinates. A zero
map is valid if no positive activation signal remains. Grad-CAM shows model attention;
it does not prove the location, nature, or cause of manipulation. Pixel masks are
not used or evaluated by this classification baseline.

## 15. Hardware and runtime

This machine has about 7.5 GiB RAM and a CPU-only Torch build. Pilot training used two
threads and batch size two, finishing five epochs in 26.032 seconds (excluding setup
and some final reporting). Observed process peak RSS was 553.61 MiB; browser/system
memory is additional. Benchmark: initialization 0.870 seconds, three actual optimizer
steps over six images took 0.215 seconds, approximately 27.92 images/second of compute.
Benchmark timing excludes loader/preprocessing time and discards its weights. It is
not a full-data throughput guarantee. Epoch timings were roughly 3.8–4.8 seconds.
No dataset scale-up or GPU install was attempted.

## 16. Tests and verification

```bash
env -u PYTHONPATH PYTHONDONTWRITEBYTECODE=1 .venv-review/bin/python -m pytest -q -p no:cacheprovider
env -u PYTHONPATH .venv-review/bin/python scripts/verify-image-browser.py --image data/image/sid-preview-pilot/images/full_synthetic_063970.jpg --output outputs/image/new-browser-verification
```

Final combined suite: **91 passed in 29.62 seconds**: all 69 existing video tests
and 22 image tests, including the added extreme-aspect-ratio safety regression.
The first image-only run after implementation fixes had 21 passed in 11.30 seconds.
Tests cover RGB/grayscale/alpha,
orientation, corruption/resource limits, repeatability, annotation validation,
unknown labels, exact/conflicting/near duplicates, group splits, manifest/image
tampering, explicit random/pretrained-failure behavior, model shape, checkpoint
round trips, fixture guards, resume equality, three-class metrics, Grad-CAM, missing
checkpoint UI, actual inference through AppTest, and switching back to video.
Generated test data are clearly marked software fixtures and never shown as research
training success. Live Chrome verification passed real image upload, trained
inference, three-class display, all four image views, limited-validation warning,
corrupt upload rejection, switching to video, and actual 16-frame video preprocessing.
See `outputs/image/browser-final/verification.json` and its screenshots (the preceding
successful run is also retained at `outputs/image/browser-verification-r3/`).
All nine original video checkpoint hashes and loads were verified unchanged;
Meso4 video inference still returns exactly the pre-image baseline score
0.010499647818505764 with two valid frames and matching Grad-CAM results.
`outputs/image/video-preservation.json` records this verification. `pip check` and
`git diff --check` pass. No original video Python module changed except the five-line
dashboard routing branch; the reserved image package docstring was also updated.

An initial combined test exposed image `summary.json` discovery by the legacy video
registry. Image summaries were renamed to `image_summary.json`; the video registry
was not changed. An initial checkpoint-save test exposed a Torch temporary filename
restriction, corrected by using a normal `.pt` temporary filename. Failures were
investigated, not suppressed. A browser check initially used an outdated overview
heading; its selector was corrected against the existing UI. A subsequent browser
script race uploaded before the video-page rerender; explicit page/upload readiness
waits fixed the verification script. No video code change was needed for either.

## 17. Known limitations and unresolved issues

- Insufficient data and weak measured performance; the warning is always visible.
- JPEG preview derivatives, sequential sample bias, possible generator/content/codec
  shortcuts and ImageNet pretraining overlap; no broad generalization conclusion.
- Missing source/donor/person metadata prevents complete leakage prevention despite
  duplicate grouping. Future data need explicit relationship maps.
- Center cropping can hide the relevant edit; no region detector or mask supervision.
- No calibrated probabilities, out-of-distribution rejection, source attribution,
  official-test benchmark or adversarial/robustness evaluation.
- CPU pilot limit of 5000 prepared images; quadratic perceptual comparison needs a
  scalable index before substantially larger preparation.
- Full-backbone tuning and GPU use have not been benchmarked here.
- Existing video research issues remain: missing tensors in `data/research-mesonet`,
  historical prepared checksum mismatches, low face coverage on some recordings,
  and uncalibrated scores. Image work does not repair or relabel that evidence.

## 18. Implemented, tested and planned

Implemented: image download adapter, validation/transforms, duplicate/group manifest,
CPU transfer training, resumable state, evaluation, checkpoint inference, Grad-CAM,
independent CLI and Streamlit integration. Tested: the image contracts listed above,
real ImageNet initialization, real limited pilot optimization/evaluation and CLI
prediction. Planned: larger original-image corpus with stronger grouping, adapters
for complementary datasets, improved evaluation, calibration and robust performance.
Do not confuse architecture availability or a trained head with sufficient validation.

## 19. Next milestones

1. Acquire representative original SID images and source/donor/identity mapping,
   preserve official split boundaries and audit creator attribution.
2. Review near-match groups manually and audit compression/resolution/content shortcuts.
3. Establish a larger untouched validation/test population and cross-generator/domain
   protocols before model changes; retain this pilot as historical evidence.
4. Benchmark selective backbone fine-tuning with conservative resources; compare with
   the frozen-head baseline using validation only.
5. Measure macro/per-class F1, uncertainty, calibration, false positives and robustness
   on approved holdouts. Evaluate actual localization only with annotated masks.

## 20. Instructions for future coding agents

Read this guide, source files, actual JSON metrics and the user's current request.
Preserve all existing video modules/checkpoints and research evidence. Image model
class order and preprocessing are checkpoint contracts. Do not add image architectures
to the video model registry, use video summaries for image runs, overwrite run outputs,
or silently replace pretrained initialization with random weights. Never infer labels
from filenames or visual plausibility. Never use fixture results as detection accuracy.
Retain explicit uncertainty, licensing/source records and grouped split audits.
Keep UI messages understandable and explain Grad-CAM's limits. Run the complete
suite and practical video regression checks after integration changes.

Pre-image source/config/doc backup:
`/home/om/Downloads/deeptrace-before-image-20261102-133536/`.
Earlier full repository backup:
`/home/om/Downloads/deeptrace-maintenance-20261102-131306/backup/`.
The pre-image snapshot includes hashes for original Python modules and nine video
checkpoints. Existing uncommitted work must remain intact. No Git reset/clean/force
operation or model retraining outside explicitly authorized image work is appropriate.
