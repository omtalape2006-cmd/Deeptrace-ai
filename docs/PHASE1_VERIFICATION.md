# Phase 1 verification evidence

**Verified:** 2026-10-09 in the local workspace. Phase 1 acceptance criteria passed. No classifier accuracy experiment was performed.

## Observed results

| Check | Observed output |
|---|---|
| `python3 -m pytest -q` | 17 passed |
| `.venv/bin/python -m pytest -q` | 17 passed |
| Local editable install without network dependencies | Successful |
| Synthetic demo | Successful, 48 source frames, 12 FPS, 4 seconds, 640 × 360 |
| Prepared sequence | float32 `[16,3,224,224]`, finite values in [0,1] |
| Valid mask and length | 16 true entries; valid length 16 |
| Ordered sampling | 16 unique indices, first 0 and last 47 |
| Exported image gallery | 16 PNG files and a generated HTML report |
| Metadata inspection | Video size, checksum, FPS, duration, dimensions returned |
| Original master plan | Preserved unchanged |

## Test coverage

Tests verify short-video padding, masking, chronological frame indices/timestamps, RGB conversion against saved PNGs, deterministic repeated preprocessing, report/manifest output, overwrite protection, missing/empty/corrupt input, resource limits, invalid configuration, face-box association, deterministic crop coordinates with a test detector, real Haar rejection of blank media, CLI success and structured errors.

Face crop coordinates are verified using controlled detections; no research-dataset face quality benchmark has been run. The installed Haar detector is exercised on blank video to verify explicit failure handling. The synthetic demo contains no real human face and no deepfake labels.

## Review artifacts

- [HTML output](../outputs/phase1-demo/prepared/report.html)
- [Manifest](../outputs/phase1-demo/prepared/manifest.json)
- [Normalized sequence](../outputs/phase1-demo/prepared/sequence.npz)
- [Synthetic input video](../outputs/phase1-demo/synthetic_demo.avi)
- [Environment record](PHASE1_ENVIRONMENT.json)

Open the HTML file locally in a browser. No browser rendering automation was performed; report structure, frame references and generated artifacts were checked programmatically.

## Remaining work

Dataset labels and grouped splits are Phase 2. Baseline training is Phase 3. The hybrid model is Phase 4. Robustness, Grad-CAM and conditional cross-dataset evaluation are Phase 5. Trained inference and final research handover are Phase 6. No deepfake score, trained checkpoint, or measured detection performance is claimed for this milestone.
