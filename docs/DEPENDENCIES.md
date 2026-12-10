# Dependency and environment profiles

There is no requirements.txt. `pyproject.toml` defines the package and optional
ML/UI/dev/browser extras. Existing profiles serve different installation scopes:

| File | Purpose |
| --- | --- |
| requirements-phase1.txt | Portable NumPy/OpenCV/test ranges |
| requirements-review-cpu.txt | Pinned CPU Torch and review/test environment |
| requirements-prototype.txt | Direct Streamlit/Graphviz/PyArrow UI dependencies |
| requirements-prototype-lock.txt | Historical pinned UI transitive snapshot |
| requirements-image.txt | CPU torchvision 0.20.1 paired with existing Torch 2.5.1, plus Pillow |

NumPy/OpenCV support preprocessing; Torch executes models; Streamlit provides the
app; Graphviz renders its architecture chart; PyArrow supports the UI stack; pytest
runs tests. Playwright is optional and used by the existing browser check script.
Transitive pins are not evidence of unused dependencies. No dependency declaration
was removed or upgraded. Follow README for installation. A fresh network install
was not tested; historical lock availability was not revalidated.

Image implementation adds the optional `image` extra and `requirements-image.txt`.
The active environment gained only torchvision 0.20.1+cpu; Torch 2.5.1+cpu and Pillow
11.3.0 were already present. Official EfficientNet-B0 ImageNet weights were downloaded
to the Torch cache. The final active environment passes `pip check`.

Both ignored environments are retained: `.venv-review` powers the launcher/tests;
`.venv` inherits system packages and is referenced by historical Phase 1 commands.
Neither is confirmed unused. To recreate a portable Phase 1 environment:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
```

This does not reproduce inherited system packages bit for bit. Historical
environment inventories remain in docs/. The full CPU/UI recreation procedure is
in README. Keep environments, secrets, weights, datasets and outputs out of Git;
existing ignore rules cover them. Maintain separate backups for ignored assets.
