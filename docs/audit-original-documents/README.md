# DeepTrace AI

Video deepfake detection research project. **Phase 1 is implemented as the initial 10% milestone:** a runnable video preparation pipeline with saved frames, normalized tensors, provenance and an HTML report. Classifier training and detection predictions are planned for later phases.

## Run the Phase 1 demo

From this folder, using the existing compatible Python/OpenCV/NumPy environment:

```bash
python3 scripts/deeptrace demo --workspace outputs/phase1-demo
```

Open `outputs/phase1-demo/prepared/report.html` in a browser. A generated example already exists there in this workspace; to run again use a fresh directory such as `outputs/review-demo`. Existing output paths are deliberately never overwritten.

The sample is a synthetic animation, not a labeled deepfake dataset. It produces 16 chronological frames from a 48-frame video, a `[16,3,224,224]` float32 tensor and a boolean valid-frame mask. The report does not make a real/fake prediction.

## Use your own video

```bash
python3 scripts/deeptrace inspect /path/to/video.mp4
python3 scripts/deeptrace prepare /path/to/video.mp4 --output outputs/my-video --config configs/phase1.json
python3 scripts/deeptrace prepare /path/to/face-video.mp4 --output outputs/my-face-video --mode face
python3 scripts/deeptrace --help
```

Default preparation uses full frames. Face mode uses a starter OpenCV Haar face detector and conservative overlap association, logs crop coordinates and exclusions, and rejects insufficient detected frames. It is not a validated identity tracker. Real-video crop quality and final training preprocessing are Phase 2 work.

## Environment and installation

Python 3.10+ is declared; this workspace was tested with Python 3.12.3, OpenCV 4.6.0 and NumPy 1.26.4. Phase 1 runs on CPU and does not require PyTorch, GPU hardware, FFmpeg executables, model downloads, or dataset downloads. Supported video codecs depend on the installed OpenCV backend. The demo uses MJPG AVI.

A local `.venv` was created with system packages so the already installed OpenCV/NumPy can be reused without downloads:

```bash
.venv/bin/python scripts/deeptrace demo --workspace outputs/another-demo
.venv/bin/python -m pytest -q
```

For a clean machine with package-network access, install the declared package and test dependencies:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/deeptrace demo --workspace outputs/phase1-demo
```

Portable dependency ranges are in `pyproject.toml` and `requirements-phase1.txt`; the tested local versions are in `docs/PHASE1_ENVIRONMENT.json`. The local environment inherits system packages and is not a portable dependency lock. Pin a dedicated training environment in Phase 3 after hardware compatibility is checked.

## Saved output

```text
outputs/phase1-demo/
  synthetic_demo.avi
  prepared/
    frames/frame_*.png
    sequence.npz
    manifest.json
    report.html
```

`sequence.npz` contains `frames` (`[T,3,H,W]`, RGB float32 / 255), `mask`, `length`, valid `frame_indices`, and nominal `timestamps`. Short videos are padded with zero frames; only mask-true entries may be used downstream. Load with:

```python
import numpy as np
with np.load("outputs/phase1-demo/prepared/sequence.npz") as sequence:
    print(sequence["frames"].shape)
    print(sequence["length"].item(), sequence["mask"].tolist())
```

The manifest records source SHA-256, configuration, image coordinates, exclusions, environment and timing. Timestamps are frame index / nominal FPS; exact variable-frame-rate timing is not supported. CLI errors return JSON on stderr and exit code 2. Invalid input never receives a fake prediction.

## Verification

```bash
python3 -m pytest -q
```

See [Phase 1 verification](docs/PHASE1_VERIFICATION.md) for observed results and [review presentation guide](docs/PHASE1_PRESENTATION.md) for a walkthrough.

## Six phases and project documents

- [Six-phase roadmap](NEXT_BUILDS.md): Phase 1 complete, Phases 2–6 pending, with output and acceptance criteria for each.
- [Build requirements](BUILD_REQUIREMENTS.md): research scope and implementation requirements.
- [Architecture](ARCHITECTURE.md): overall target architecture and current implementation boundary.
- [Phase 1 decisions](docs/PHASE1_DECISIONS.md): defaults and known limits.
- [Original research master plan](DeepTrace_AI_Full_Project_and_Literature_Review_Plan.md): literature, research questions and planned experiments, preserved unchanged.

Raw videos, generated outputs, environments and future checkpoints are excluded from Git. No measured detection accuracy or trained checkpoint exists yet.
