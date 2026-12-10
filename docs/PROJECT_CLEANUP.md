# Project cleanup

No files were deleted or moved in this pass. The existing checkout contains historical pilot runs, paper and project documentation, original recordings and active user changes. Those files serve reproducibility, reference or user ownership. Generated training artifacts from this pass live in `outputs/finalization/`. Temporary resume and browser workspaces were isolated from the retained research outputs.

The Git ignore rule now anchors `/data/` at the project root. The source package `src/deeptrace/data/` becomes visible to Git and should travel with the other source files at handoff. The built wheel includes the dataset package and Studio stylesheet. Weights, original data, local environments and generated outputs remain local assets.

`requirements.txt` composes the existing CPU, UI and image dependency lists. Torch and torchvision retain their paired CPU versions. The original locked environment and the legacy verification scripts remain available. The older image browser script explicitly selects the legacy dashboard. The new script tests the default Studio.

Video inference moved out of the training implementation into `src/deeptrace/inference.py`. The existing training-module import remains available for older callers. Historical status and architecture snapshots retain their original dates. The README, current project status and documentation in this directory describe the finalization pass.

The recorded Meso4 bundle remains incomplete. Historical invalid fixture bundles and prior pilot files were preserved as evidence. A source checkout does not include the local selected weights or frozen dataset bundles.

## Review-stage cleanup

The latest pass added a review document index and an isolated demo pack. It retained every dataset and frozen bundle, active research weights, and the fixture checkpoint required by the legacy UI tests. The active image, default video, and review video resume checkpoints remain available. Best checkpoints from research comparisons remain available for inference and evaluation.

### Archived Markdown

- `docs/archive/ARCHITECTURE.md`
- `docs/archive/BUILD_REQUIREMENTS.md`
- `docs/archive/NEXT_BUILDS.md`
- `docs/archive/DeepTrace_AI_Full_Project_and_Literature_Review_Plan.md`
- `docs/archive/WORKING_GUIDE.md`

### Removed checkpoints

Obsolete fixture copies and resume states of completed comparison runs were cleared. Historical metrics and the old checkpoint provenance records remain in place.

- `outputs/cli-fixture-training/checkpoints/best.pt`
- `outputs/my-review/training/checkpoints/best.pt`
- `outputs/review-checkpoint-final/training/checkpoints/best.pt`
- `outputs/review-checkpoint-20261009/training/checkpoints/best.pt`
- `outputs/finalization/video-hybrid/checkpoints/last.pt`
- `outputs/finalization/image-finetune/checkpoints/last.pt`
- `outputs/image/sid-pilot/checkpoints/last.pt`
- `outputs/video-retraining/hybrid-42/checkpoints/last.pt`
- `outputs/video-retraining/texture-42/checkpoints/last.pt`
- `outputs/video-retraining/transfer-42/checkpoints/last.pt`

### Other removed artifacts

- Generated `build/` copies of source and `docs/IMAGE_IMPLEMENTATION_FILES.txt`, a superseded file inventory.
- Duplicate demo AVIs after SHA-256 verification of the canonical copies in `demo/videos/`.
- Alternate demo transcodes, their generated verification workspaces, and the alternate-format verification summary in `outputs/review-demo/`.

Removed approximately 101.4 MiB.

The older installed-wheel source copy and three generated review wheels were also removed. Package-check reports and the maintained source remain.
