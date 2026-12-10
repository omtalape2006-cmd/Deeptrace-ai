# Directory structure and responsibilities

```text
deeptrace/
  app.py                        Streamlit entry point
  src/deeptrace/
    dashboard.py                Application UI
    prototype.py                Uploads, model registry, inference orchestration
    image/                      Independent three-class EfficientNet image pipeline
    pipeline.py                 Existing video preprocessing
    models/                     FrameCNN, Meso4, DenseSwishBiLSTM architectures
    data/                       Metadata, splits, dataset loading and fixtures
    training.py                 Training, evaluation and video prediction
    explain.py                  Grad-CAM and overlays
    common.py, metrics.py        Shared utilities
    cli.py, __main__.py          Command dispatch
    report.py, demo.py           Reports and synthetic video fixture
    software_check.py           End-to-end fixture verification
  configs/                      Preprocessing, dataset and training JSON
  scripts/                      CLI/app launchers, demo and browser verification
  tests/                        Existing automated tests
  data/                         Local manifests, metadata and provenance
  outputs/                      Preserved experiments and generated artifacts
    <experiment>/checkpoints/   Weights with original run configs and evidence
  docs/                         Research guides and historical verification
    maintenance/                Cleanup plan, inventory, changes and results
  pyproject.toml                Package definition, extras, CLI entry point
  requirements-*.txt            Existing environment profiles
  .streamlit/                   Application configuration
  .venv/, .venv-review/          Ignored local environments
```

Existing video modules keep their public paths. Image orchestration has a separate
namespace; shared architectures, data utilities and explainability remain independent
modules. Training and evaluation use the existing CLI rather than duplicate scripts.
Checkpoints stay with their original experiments because registry discovery and
manifests depend on their locations. Original research plans, PDF and root recordings
remain unchanged because their external consumers cannot be established.

Complete before/after project inventories and change lists are in `maintenance/`.
Full environment and Git inventories live in the external maintenance backup to
avoid adding environment internals to repository documentation. No existing module
or research asset is renamed. Duplicate experiment trees and historical document
snapshots are retained evidence.
