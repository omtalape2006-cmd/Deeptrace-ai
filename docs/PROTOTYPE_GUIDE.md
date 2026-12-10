# DeepTrace AI — Interactive Prototype Guide

## Current working application

A local Streamlit dashboard integrates the existing preprocessing pipeline, dataset/checkpoint integrity and actual CNN inference functions. It provides six sections: Overview, Video Analysis, Extracted Frames, CNN Model, Research Architecture and Implementation Status. The original master research plan, Phase 1 behavior, CLI, dataset modules, CNN implementation and training functions are preserved.

The local prototype was launched successfully and tested in a real Chrome browser. Research inference remains unavailable because no compatible research-trained checkpoint and matching verified legitimate-data bundle exist. This does not block uploading videos, generating actual preprocessing outputs, inspecting frames, downloading reports or running a separate CNN fixture test.

## Launch on Ubuntu

The existing `.venv-review` already contains the tested dependencies. From the project directory, run one command:

```bash
bash scripts/launch-prototype.sh
```

Open **http://127.0.0.1:8501** in your browser. Keep the terminal running. Press Ctrl+C in that terminal to stop a server you launched.

Equivalent direct command:

```bash
env -u PYTHONPATH .venv-review/bin/python -m streamlit run app.py
```

Or activate the environment and use Streamlit normally:

```bash
source .venv-review/bin/activate
streamlit run app.py
```

The launcher resolves the project directory, clears unrelated external Python paths, and works even if invoked from another working directory. Streamlit binds to loopback only. No cloud, external AI API, account or paid service is needed. Browser usage telemetry is disabled.

## Installation on a clean environment

Use Python 3.12/Linux for the tested pinned configuration; do not replace an environment containing your own work.

```bash
python3 -m venv .venv-review
env -u PYTHONPATH .venv-review/bin/python -m pip install -r requirements-review-cpu.txt
env -u PYTHONPATH .venv-review/bin/python -m pip install -r requirements-prototype-lock.txt
env -u PYTHONPATH .venv-review/bin/python -m pip install --no-deps --no-build-isolation -e .
env -u PYTHONPATH .venv-review/bin/python -m pip check
bash scripts/launch-prototype.sh
```

`requirements-prototype.txt` pins the main UI dependencies; `requirements-prototype-lock.txt` records all installed UI dependency versions. `pyproject.toml` declares the optional `ui`, `ml`, `dev`, and `browser-test` extras. Browser automation is optional and not required to use the application. Tested UI: Streamlit 1.41.1, graphviz 0.20.3, CPU PyTorch 2.5.1+cpu. Architecture visualization renders in the browser without requiring a system Graphviz executable.

## First faculty demonstration

1. Open the app and show Overview: actual implemented/planned component counts, zero research checkpoints, and the distinction between software verification and research experiments.
2. Click **Start Video Analysis**.
3. Upload an MP4, AVI, MOV, MKV or WEBM file. To demonstrate without acquiring data, choose the existing `outputs/phase1-review-final/synthetic_demo.avi`. This is visibly synthetic geometry, not a research dataset.
4. The app validates the actual video once and shows filename, duration, resolution, frame rate, size and first decoded frame. The optional video player depends on browser codec support; the first-frame preview also works for AVI/MJPG.
5. Keep **full-frame**, **16 frames**, **224** for the initial demonstration. Click **Analyze Video** and wait for the processing indicator. These are real decoder/preprocessing operations, not a simulated completion.
6. Inspect valid frame count, actual tensor shape and configuration. Open **Extracted Frames** to see chronological frames, indices and nominal timestamps. Navigating between pages does not run analysis again.
7. Open **CNN Model** to inspect the actual layer summary, parameter count, tensor contract and local checkpoint information. Research inference is unavailable with the current artifacts.
8. Click **Run fixture CNN test**. This creates a **separate geometric sample**, loads an actually optimized synthetic checkpoint, executes the existing `predict_video` function and displays its real fixture output. The uploaded video is never classified with this fixture checkpoint. The prominent banner reads: **SOFTWARE DEMONSTRATION ONLY — NOT A VALID DEEPFAKE DETECTION RESULT.**
9. Inspect **Research Architecture**: implemented baseline path is separate from the planned Dense-Swish-CNN/Bi-LSTM/Grad-CAM path. Show the preserved bibliographic reference and verification limits.
10. Use **Download HTML report**, **Download JSON report**, or **Download MD report**. HTML reports embed the actual frame PNGs and can be viewed offline without sibling image files. Inspect report contents in the browser expander.

Uploaded-video reports and fixture-model reports are separate. The latter contains synthetic provenance and a geometric-edit score, never a valid human-video real/fake result. Selecting a different checkpoint or changing preprocessing controls does not execute processing; results retain the configuration and checkpoint from their last explicit button click.

## Operating modes and checkpoints

**Prototype demonstration:** always available for upload/preprocessing. It never scores an uploaded video using synthetic or untrained weights. CNN execution uses only a separately generated software fixture and a compatible actually optimized fixture checkpoint. If none is available, the app disables fixture execution and directs you to the existing `software-check` command; it does not substitute random predictions.

**Research inference:** appears only after a compatible local research checkpoint passes the existing loader, its training-summary checksum matches, and its bundle ID matches a local validated research bundle with verified-label attestation. Select the checkpoint and click **Run research CNN** after successful upload analysis. The existing inference function reruns preprocessing using the checkpoint's saved configuration in a unique inference directory. The report distinguishes the general upload preprocessing from checkpoint-specific preprocessing. It displays the actual class and **uncalibrated sigmoid fake score**; this is not calibrated forensic confidence and does not establish generalization.

The UI does not accept uploaded checkpoint files or arbitrary checkpoint paths. It discovers only recorded local training runs under `runs/` and `outputs/`, with matching `summary.json`, `config.json` and `checkpoints/best.pt`. Symlinks escaping the project and artifacts without matching summaries are not enabled. Existing `weights_only=True`, compatibility checks, research/synthetic provenance and checksum protection remain in force. This is a local trusted-artifact workflow, not proof that annotations are truthful or that a model is accurate. Corrupt/incompatible entries are explained in **Unavailable checkpoint details**. Refresh checkpoint discovery after training.

For research data and checkpoint preparation, follow DATASET_GUIDE.md and EXPERIMENTS.md. No valid research bundle currently exists, so the app displays the precise training prerequisites. CPU training is run through the existing small-training CLI in a separate terminal to keep the web interface responsive; no full training starts silently from a video upload.

## Artifacts and session isolation

Each browser session has its own generated identifier. Files are saved under:

```text
outputs/web/<session-id>/
  upload-<uuid>/source.<extension>
  analysis-<uuid>/
    prepared/frames/*.png
    prepared/sequence.npz
    prepared/manifest.json
    prepared/report.html
    analysis_report.html
    analysis_report.json
    analysis_report.md
    research-inference-<uuid>/     # only after a real research inference
  fixture-<uuid>/
    sample/                       # separate geometric fixture
    scored/                       # actual fixture checkpoint execution
    analysis_report.*
```

Report content includes actual metadata/configuration, valid frames, dimensions/tensor shape, face exclusions, CNN execution status, checkpoint/provenance when run, mode-appropriate results, warnings/errors and local artifact paths. Failed preprocessing creates an error report rather than fabricating a tensor or prediction. Invalid upload content is removed only from its newly created incomplete workspace; its error JSON is retained. Previous completed results and user data are not overwritten.

Large video/tensor payloads are not stored in custom session state. The uploader widget necessarily holds its upload buffer; the app streams it to disk and keeps paths and lightweight metadata/results thereafter. Checkpoint compatibility metadata is cached; actual video analyses are not globally cached across sessions. All preprocessing/model execution occurs on explicit button clicks. Outputs are retained for review; closing a page does not delete them.

The optional `DEEPTRACE_UI_OUTPUT_ROOT` environment variable can relocate newly generated UI outputs. Paths are otherwise derived from the project location; application logic contains no user-specific absolute directory.

## Troubleshooting

- **Port 8501 already used:** an existing verified app may already be running; open its URL. For another instance, use `bash scripts/launch-prototype.sh --server.port 8502` and open port 8502.
- **Missing Streamlit/PyTorch/OpenCV:** use the documented environment and requirements. CNN execution reports missing PyTorch while a working media environment can still preprocess videos.
- **Invalid or unsupported video:** extension acceptance does not guarantee codec support. Use a readable compatible video; OpenCV validation errors are displayed. Maximum upload is 100 MiB, with existing pipeline duration/frame/pixel limits.
- **No face/track lost:** face mode reports exclusions or fails when too few face frames survive. For a preprocessing demonstration choose full-frame explicitly; do not call that a detection success. Final research crop quality remains unverified.
- **Browser cannot play AVI:** the actual decoded frame preview and extracted-frame gallery still work. Use browser-compatible MP4 for playback if available; no silent re-encoding is performed.
- **Checkpoint unavailable:** inspect the error details and preserve matching training metadata/bundle. Synthetic checkpoints cannot enable Research inference.
- **Old results after changing settings:** analysis is intentionally button-driven. Click Analyze Video again to produce a new output with the new settings.

## Verification and remaining work

Existing audit suite: **45 passed** before changes. Expanded unit/integration/Streamlit AppTest suite: **60 passed**, including startup and all six pages, valid/invalid/oversized uploads, pipeline/report integration, face-failure reporting, output isolation, frame/tensor correctness, actual fixture CNN execution, checkpoint/provenance guards and no processing on rerender.

```bash
env -u PYTHONPATH .venv-review/bin/python -m pytest -q
env -u PYTHONPATH .venv-review/bin/python -m pip check
env -u PYTHONPATH .venv-review/bin/python -m compileall -q app.py src tests
```

Real browser automation successfully verified startup, actual upload/metadata, Analyze button, 16 chronological frames, report download, no repeated processing on navigation, actual fixture model output, research/prototype separation, independent browser-session state and invalid-upload handling. Screenshots and evidence: `outputs/prototype-browser-verification/verification.json` and sibling PNGs. Optional rerun with the app active:

```bash
.venv-review/bin/python -m pip install 'playwright==1.49.1'
env -u PYTHONPATH .venv-review/bin/python scripts/verify-prototype-browser.py
```

The browser script uses an installed Chrome/Chromium, or Playwright's browser if installed. UI tests do not fabricate or promote research checkpoints. Legitimate research inference remains untested/blocked because verified data and a research-trained checkpoint are unavailable.

Implemented now: interactive upload/preprocessing/reporting, actual frame gallery, CNN architecture and provenance-aware execution, separate fixture testing, current/planned architecture, status and training prerequisites. Pending: legitimate research training/results, Dense-Swish-CNN, Bi-LSTM, Grad-CAM, robustness study, uncertainty/calibration validation and final empirical research reporting. Phase 6 is **in progress**: its interface is implemented; its full research handover is not complete.
