# Research Alignment, Literature Review, Decisions, and Project History

This document consolidates the project's academic research plan, literature basis, six-phase roadmap, architectural decisions, cleanup history, and viva/demonstration talking points.

---

## 1. Preserved Literature Review & Base-Paper Reference

### Base Architectural Reference
> B. C. Soundarya and H. L. Gururaj, *"A Novel Dense-Swish-CNN With Bi-LSTM Framework for Image Deepfake Detection,"* **IEEE Access**, vol. 13, pp. 89641–89653, 2025, doi: **`10.1109/ACCESS.2025.3570761`**.

* Preserved from Section 6.3 / Reference `[3]` of the original master plan.
* **"DF3" note:** Referenced in early notes but absent from local artifacts; treated as an unconfirmed alias.
* **Adaptation boundary:** Soundarya & Gururaj targets image detection; sampling video frames sequentially and building `DenseSwishBiLSTM` (`src/deeptrace/models/hybrid.py`) is an explicit compact adaptation rather than a verified bit-for-bit reproduction. Published findings belong strictly to the original authors and are never reported as DeepTrace AI results.

### Literature Basis & References
1. **Prabhu et al. (2026)** — *"Countering Synthetic Realities: Advances, Challenges, and Future Directions in Deepfake Image Detection,"* *Systems and Soft Computing*, vol. 8, Art. no. 200476, doi: `10.1016/j.sasc.2026.200476`. (Survey of CNNs, ViTs, frequency methods, XAI, adversarial robustness, and domain generalization.)
2. **Armagan et al. (2026)** — *"An Integrated Explainable Framework for Multimodal Deepfake Detection Across Image, Audio, and Video Data,"* *Ain Shams Engineering Journal*, vol. 17, Art. no. 104233, doi: `10.1016/j.asej.2026.104233`. (Multimodal fusion and SHAP/LIME/LRP/Grad-CAM limits; DeepTrace AI currently covers visual image and video modalities without audio fusion.)
3. **Soundarya & Gururaj (2025)** — Base hybrid reference (`10.1109/ACCESS.2025.3570761`).
4. **Rössler et al. (2019)** — *"FaceForensics++: Learning to Detect Manipulated Facial Images,"* ICCV, doi: `10.1109/ICCV.2019.00009`.
5. **Dolhansky et al. (2020)** — *"The DeepFake Detection Challenge Dataset,"* arXiv:2006.07397.
6. **Li et al. (2020)** — *"Celeb-DF: A Large-Scale Challenging Dataset for DeepFake Forensics,"* CVPR, doi: `10.1109/CVPR42600.2020.00327`.
7. **Selvaraju et al. (2017)** — *"Grad-CAM: Visual Explanations From Deep Networks via Gradient-Based Localization,"* ICCV, pp. 618–626, doi: `10.1109/ICCV.2017.74`.
8. **Wang et al. (2022)** — *"ForgeryNIR: Deep Face Forgery and Detection in Near-Infrared Scenario,"* *IEEE Trans. Info. Forensics & Security* (verify volume/issue/DOI before formal citation).

---

## 2. Research Master Plan (Questions, Hypotheses, and Protocols)

* **Problem Statement:** Deepfake detectors often fail under domain shift (unseen generators, identities, compression, post-processing), and binary predictions without spatial cues lack interpretability—while post-hoc heatmaps cannot prove causal forgery.
* **Aim:** Evaluate detection performance, post-processing robustness, and Grad-CAM visual explanations for spatial vs. spatial-temporal video detection alongside 3-class image detection.

### Research Questions & Hypotheses

| ID | Research Question | Paired Hypothesis |
|---|---|---|
| **RQ1 / H1** | How does `DenseSwishBiLSTM` compare with a frame-only CNN under identical splits and preprocessing? | Temporal modeling may help when inter-frame artifacts exist, though this is not guaranteed on every dataset. |
| **RQ2 / H2** | How much does performance change under compression, blur, downscaling, and additive noise? | Post-processing distortions may degrade accuracy and F1 differently by severity. |
| **RQ3 / H3** | How does performance shift on a compatible external dataset? | Performance may decrease across unseen identities, generators, and capture conditions. |
| **RQ4 / H4** | What regions does Grad-CAM highlight, and how consistent are maps under distortions? | Grad-CAM maps may shift under distortions and differ between correct/incorrect verdicts without proving causality. |
| **RQ5 / H5** | What compute cost is added by sequence modeling and increasing sampled frames (8 / 16 / 32)? | Higher frame counts and recurrent layers increase compute cost without guaranteeing higher accuracy. |

### Open Research Protocols (Not Yet Executed at Full Scale)
* **Distortion Robustness (Experiment 4):** Transform source videos with versioned compression, blur, downscaling, and noise severities before running standard preprocessing; report paired metrics on common valid IDs and disclose detection exclusions.
* **Cross-Dataset Evaluation (Experiment 5):** Train on one verified corpus and evaluate on an external dataset without tuning thresholds on external labels.
* **Ethics & Reproducibility:** Follow dataset terms, avoid redistributing raw human media, never tune on test sets, record seeds/hashes/versions, and present scores as uncalibrated prototype outputs rather than forensic certainty.

---

## 3. Six-Phase Roadmap & Document Conflict Resolutions

* **7-Stage Master Plan vs. 6-Phase Delivery Plan:** The original master plan outlined 7 academic stages; delivery tracking uses the **6-phase implementation roadmap** (`10% / 20% / 20% / 20% / 15% / 15%` review milestones, not accuracy or effort claims):
  1. **Phase 1 — Video preparation foundation (10%):** Complete (inspection, chronological sampling, masks, Haar face mode, HTML report, synthetic demo).
  2. **Phase 2 — Dataset preparation & partitions (20%):** Software complete; small pilots executed on SDFVD2 & SID-Set preview. Full identity-grouped research corpus remains open.
  3. **Phase 3 — Frame-only CNN baseline (20%):** Software and CPU pilot runs complete (`FrameCNN`, `TextureCNN`, `TransferVideoCNN`); reliable detection performance remains open.
  4. **Phase 4 — Dense-Swish-CNN + Bi-LSTM (20%):** Compact adaptation implemented and pilot-trained (`outputs/sdfvd2-hybrid-*`, `video-hybrid`, `hybrid-42`); exact base-paper verification and large-scale evaluation remain open.
  5. **Phase 5 — Robustness & explainability (15%):** Grad-CAM implemented for both video and image models; systematic distortion benchmarks and localization evaluation remain open.
  6. **Phase 6 — Inference demo & research handover (15%):** Studio & legacy Streamlit UIs implemented, browser-verified, and documented; final empirical paper writing remains pending stronger data.
* **Note on `implementation_status.json`:** Retained at repository root because the legacy dashboard (`src/deeptrace/dashboard.py`) reads it directly. Its contents reflect the `2026-10-09` pre-Studio/pre-pilot checkpoint and are superseded by this documentation.

---

## 4. Key Engineering Decisions & Project History

### Foundational Phase 1 Decisions
* **CPU-first deterministic sampling:** Uniform `linspace` indices over advertised frames, sequential decode through the last selected index, zero-padded short clips with boolean masks (`[T]`) rather than frame duplication.
* **Provisional Haar tracking:** OpenCV frontal-face Haar cascade picks the largest face in the first valid frame, requires `IoU >= 0.1` for subsequent frames with `0.15` crop margin, and excludes lost tracks (`no_face` / `track_lost`) without silent full-frame fallback.
* **Normalization versioning:** Video pipelines save RGB `/ 255` in `[0, 1]` (`Meso4` maps to `[-1, 1]`; `TransferVideoCNN` and `EfficientNet-B0` image models apply ImageNet mean/std normalization). Every checkpoint embeds its preprocessing policy.
* **Fresh output directories:** CLI commands refuse to overwrite existing output paths (`output_exists`) to protect experiment provenance.

### Chronological Build & Cleanup Log
* **2026-10-09 (Phase 1 & Interactive Prototype):** Implemented preprocessing pipeline, synthetic geometric fixtures, connected-group split engine, `FrameCNN`, `software-check`, and the 6-page legacy `dashboard.py` / `prototype.py` (60 pytest checks + Playwright check).
* **2026-11-02 (First Cleanup & Independent Image Pipeline):** Removed 7 `__pycache__`/`.pytest_cache` directories and quarantined 4 orphaned `.bak`/`.save` files externally; added `src/deeptrace/image/` (`EfficientNet-B0`, `fetch-sid`, `prepare`, `train`, `evaluate`, `predict`, Grad-CAM) using `image_summary.json` for registry isolation (91 pytest checks + Chrome check).
* **2026-11-04 (Full Audit):** Audited `DenseSwishBiLSTM`, `Meso4`, Grad-CAM, and SDFVD2 full-frame/letterbox bundles, documenting Meso4's missing sequences in `data/research-mesonet/` and weak pilot generalization.
* **2026-12-09 (Finalization, Retraining & Review Cleanup):**
  * Added `src/deeptrace/studio.py`, `studio_analysis.py`, `studio.css`, `inference.py`, `resources.py`, `models/texture.py`, `models/transfer_video.py`, `configs/inference-defaults.json`, `requirements.txt`, `demo/manifest.json`, and `scripts/verify-studio-browser.py`.
  * Ran resource-safe CPU finalization (`outputs/finalization/`) and 4 recall-focused retraining candidates (`outputs/video-retraining/`).
  * Removed ~101.4 MiB of obsolete fixture/resume checkpoints (`cli-fixture-training`, `my-review/training`, `review-checkpoint-{final,20261009}/training`, `last.pt` from completed comparison runs, duplicate demo AVIs, alternate transcodes, and build artifacts) while retaining active `best.pt` weights and resumable defaults.
* **2026-12-10 (Documentation Consolidation):** Consolidated 38 scattered Markdown files and archived/maintenance snapshots into 6 structured Markdown files (`README.md` + 5 guides in `docs/`).

---

## 5. Viva & Faculty Demonstration Q&A

| Likely Question | Concise, Technically Accurate Answer |
|---|---|
| **What does DeepTrace AI do?** | It is a local Python & Streamlit research prototype for 3-class image detection (`REAL`, `AI_GENERATED`, `MANIPULATED`) and binary video detection (`REAL`, `FAKE`), with checkpoint comparison, Grad-CAM, and HTML/JSON report export. |
| **Why are the pilot scores low?** | The local pilots use tiny subsets (90 SID-Set JPEG previews and 106 SDFVD2 clips) lacking verified identity grouping. The pipeline and evaluation mechanics work end-to-end, while reliable detection requires a larger identity-grouped corpus. |
| **How do image and video pipelines differ?** | Images use torchvision `EfficientNet-B0` on `224×224` ImageNet-normalized center crops for 3-class softmax classification. Videos sample chronological frames (letterboxed or Haar-cropped, masked against zero padding) and run binary logit models (`FrameCNN`, `DenseSwishBiLSTM`, `TextureCNN`, `TransferVideoCNN`, `Meso4`). |
| **Why use a validity mask?** | Short clips are zero-padded to fixed tensor length `T`, and the boolean mask `[B, T]` ensures padded frames never enter CNN pooling or Bi-LSTM recurrence. |
| **Is `DenseSwishBiLSTM` an exact paper reproduction?** | No. Source docstrings explicitly mark it as a compact DenseNet-style SiLU adaptation (`44-D` frame features + `32`-unit bidirectional LSTM) because exact layer/protocol details from Soundarya & Gururaj (2025) were not independently verified. |
| **What does Grad-CAM prove?** | It highlights input regions with positive gradient sensitivity toward the target logit (video fake logit, or predicted image class) on the model crop. It aids error inspection and does not prove forgery localization or causality. |
| **How is data leakage prevented?** | Connected components link known source IDs, identity IDs, exact byte hashes, and image perceptual hashes (`phash`) so related samples stay in the same train/validation/test split; missing identity metadata is flagged explicitly in quality reports. |
| **What do passing tests verify?** | The `pytest` and Playwright suites verify software contracts—shapes, masking, tamper/hash checks, resume equality, synthetic guards, and UI workflows—not real-world forensic accuracy. |
