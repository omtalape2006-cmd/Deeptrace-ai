# DeepTrace AI project status

The current checkout supports local image and video uploads, checkpoint-based inference, sampled video results, Grad-CAM, checkpoint comparison, and report export. Both training pipelines save best and resumable checkpoints. The selected CPU artifacts are listed in `configs/inference-defaults.json`.

| Area | Status |
|---|---|
| Hardware | CPU training and ImageNet initialization verified on the local i3 with 7.5 GiB RAM. CUDA unavailable. |
| Training | Four resource-safe runs completed on existing pilot data. Training and held-out results are documented in the evaluation report. |
| Verification | All 99 tests passed. The legacy tests explicitly select their intended dashboard. Chrome exercised both Studio upload flows, explanations, the video evaluation warning and both report downloads. Both training paths resumed, the SID manifest reproduced its bundle ID, and the packaged wheel installed and imported locally. |
| Image reliability | Selected EfficientNet head got 9/18 correct on the pilot test. The source and identity grouping for this preview remains uncertain. |
| Video reliability | Selected FrameCNN got 10/21 correct and missed every fake in the pilot test. Studio exposes the known failure. Available video labels only support binary inference. |
| Research completion | Independent identity-grouped evaluation, generated-video labels, robustness testing and calibration remain open. |

[Setup and execution](README.md) · [Evaluation and selected artifacts](docs/EVALUATION.md) · [Training and resume](docs/TRAINING_GUIDE.md)

The recall-focused retraining produced a new experimental FrameCNN checkpoint, available as **Frame CNN · frame-42** in Video Forensics. It caught 3 of 11 fakes and falsely flagged 6 of 10 real videos on the saved holdout. The existing default was retained. See [the retraining evaluation](docs/EVALUATION.md#recall-focused-local-retraining).
