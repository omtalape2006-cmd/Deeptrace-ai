# Backend, API, data and storage reference

## What the backend is today

DeepTrace AI is a local Python package. `app.py` starts the Streamlit Studio in the same process as media validation, inference and report assembly. The CLI calls the same core Python modules. Streamlit provides its own server for the browser. The project currently has no separate REST service, relational database, message queue, or authentication layer.

| Layer | Main entry point | Responsibility |
|---|---|---|
| Browser and server | `app.py`, `studio.py` | Navigation, uploads, checkpoint selection and session reports |
| Video validation | `prototype.save_upload`, `pipeline.inspect_video` | Bound upload size, save to a unique workspace, verify readable video metadata |
| Video inference | `inference.predict_video` | Load a registered checkpoint, preprocess frames, score, generate Grad-CAM and write artifacts |
| Image inference | `image.inference.predict` | Validate, preprocess, predict three class scores and return image visuals |
| Registry and report adapters | `prototype.checkpoint_catalog`, `studio_analysis` | Find compatible checkpoints, verify hashes and provenance, assemble JSON and HTML |
| Dataset backend | `data/`, `image/data.py` | Parse explicit labels, validate source data, group related samples, generate split manifests and load samples |
| Training backend | `training.py`, `image/training.py`, `resources.py` | Resource limits, validation, checkpoint selection, resume and evaluation |

## Interfaces and data formats

An **API** is an interface between components. The current APIs are Python functions and CLI commands. For example, the video prediction function receives a video path, checkpoint path and output directory. It produces a Python result and files such as `prediction.json`, `manifest.json`, `sequence.npz`, sampled frames and `report.html`. The image backend returns class scores and visual outputs. Both channels use checkpoint-defined input policies.

A **REST API** would expose an explicit network contract for other applications. If remote analysis becomes necessary, a design could accept a media upload with a requested model version, validate it, return a job ID, then let the client retrieve status and results. Define supported media, file limits, errors, authorization, expiry and reproducible model IDs before exposing the service. A **worker** then performs expensive analysis separately from the request. A **queue** coordinates pending jobs and retries. This separation is optional for local use.

| Term | Meaning in DeepTrace |
|---|---|
| Dataset | Source media, trusted labels, relationship groups, provenance and a frozen split. It serves training and evaluation. |
| Manifest | A structured inventory tying sample IDs, files, labels, groups and hashes to the dataset version. |
| Provenance | Where media and labels came from, their recorded terms, and how they were verified. |
| Bundle ID | Digest identifying the prepared dataset contract for a run. |
| Artifact | A file produced by processing, training or verification, such as a tensor, report or checkpoint. |
| Checkpoint | Saved weights and model metadata. `best.pt` is the validation-selected artifact. `last.pt` adds state for resuming a retained run. |
| Session state | In-memory UI state for the current browser session. It tracks selection and recent analyses. Exported reports survive separately on disk. |
| Database | Persistent structured storage for querying records, tracking jobs, and enforcing consistency. Today this information lives in JSON and CSV files and the app has no database schema. |
| Object storage | Storage for media and other large binary artifacts. A future deployment could keep file references in a database and store media and reports in an access-controlled artifact store. |

## Future storage and service boundaries

A multi-user backend could store structured rows for jobs, model versions, dataset versions, and artifact references. Give each record a stable ID and each prediction a model digest, threshold and creation time. Store uploaded media separately with user-level authorization and an explicit retention policy. Use durable job states if users must recover after a restart, and make retry operations idempotent so they do not create duplicate jobs. A local SQLite store could be sufficient for an initial single-machine persistent job index. Choose a server database and workers if deployment requires concurrent remote users.

Preserve the current separation between data preparation, model training and prediction. Deploy pinned inference artifacts, restrict accepted uploads, and keep training jobs behind a separate operator workflow. [Target pipeline](PIPELINE_PLAN.md) · [Source architecture](../ARCHITECTURE.md)
