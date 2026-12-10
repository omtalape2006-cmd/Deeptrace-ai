"""Image-only contracts; generated fixtures never stand in for research labels."""

import csv
from io import BytesIO
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
import pytest
import torch

from deeptrace.image.preprocessing import (
    CLASSES,
    ImageError,
    Preprocessing,
    load_image,
    preprocess,
)
from deeptrace.image.data import prepare_manifest, load_manifest, phash, ImageDataset
from deeptrace.image.model import build_model, load_checkpoint
from deeptrace.image.training import train, evaluate, metrics
from deeptrace.image.inference import predict, grad_cam

PROJECT = Path(__file__).resolve().parents[1]


def write_csv(path, rows):
    fields = sorted(set().union(*(set(r) for r in rows)))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


@pytest.fixture
def annotated(tmp_path):
    root = tmp_path / "images"
    root.mkdir()
    rows = []
    for c, label in enumerate(CLASSES):
        for i in range(6):
            name = f"{c}_{i}.png"
            a = np.random.default_rng(c * 100 + i).integers(
                0, 256, (64, 80, 3), dtype=np.uint8
            )
            Image.fromarray(a).save(root / name)
            rows.append(
                {
                    "sample_id": f"{c}_{i}",
                    "relative_path": name,
                    "label": label,
                    "label_source": "Explicit generated SOFTWARE FIXTURE class, not real/fake evidence",
                    "source_group": f"group_{c}_{i}",
                }
            )
    annotations = tmp_path / "annotations.csv"
    write_csv(annotations, rows)
    prov = tmp_path / "provenance.json"
    prov.write_text(
        json.dumps(
            {
                "kind": "software_fixture",
                "dataset": "unit fixtures",
                "source_url": "local:test",
                "license": "test-only generated arrays",
                "labels_verified": True,
                "annotation_policy": "Explicit software fixtures",
            }
        )
    )
    return root, annotations, prov, rows


@pytest.fixture
def manifest(annotated, tmp_path):
    root, csv_path, prov, _ = annotated
    out = tmp_path / "dataset"
    prepare_manifest(
        csv_path,
        root,
        prov,
        out,
        near_distance=0,
        policy=Preprocessing(size=64, resize=72),
    )
    return out / "manifest.json"


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    # Build an isolated fixture corpus once; avoid network and pretrained claims.
    base = tmp_path_factory.mktemp("image_train")
    root = base / "images"
    root.mkdir()
    rows = []
    for c, label in enumerate(CLASSES):
        for i in range(5):
            name = f"{c}_{i}.png"
            Image.fromarray(
                np.random.default_rng(100 * c + i).integers(
                    0, 256, (64, 64, 3), dtype=np.uint8
                )
            ).save(root / name)
            rows.append(
                {
                    "sample_id": name,
                    "relative_path": name,
                    "label": label,
                    "label_source": "software_fixture",
                    "source_group": name,
                }
            )
    ann = base / "annotations.csv"
    write_csv(ann, rows)
    prov = base / "provenance.json"
    prov.write_text(
        json.dumps(
            {
                "kind": "software_fixture",
                "dataset": "software fixture",
                "source_url": "local:test",
                "license": "generated test data",
                "labels_verified": True,
                "annotation_policy": "not research",
            }
        )
    )
    prepare_manifest(
        ann,
        root,
        prov,
        base / "dataset",
        near_distance=0,
        policy=Preprocessing(size=64, resize=72),
    )
    config = base / "config.json"
    config.write_text(
        json.dumps(
            {
                "epochs": 1,
                "initialization": "random_explicit",
                "threads": 2,
                "batch_size": 2,
            }
        )
    )
    train(base / "dataset/manifest.json", base / "run", config, software_test=True)
    assert (base / "run/image_summary.json").is_file()
    assert not (base / "run/summary.json").exists()
    return base


@pytest.mark.parametrize("mode", ["RGB", "L", "RGBA"])
def test_loading_and_deterministic_preprocessing(mode):
    b = BytesIO()
    Image.new(mode, (80, 60)).save(b, format="PNG")
    raw = b.getvalue()
    image = load_image(raw)
    assert image.mode == "RGB"
    x, original, view = preprocess(raw)
    assert (
        x.shape == (3, 224, 224)
        and x.dtype == torch.float32
        and torch.isfinite(x).all()
    )
    assert torch.equal(x, preprocess(raw)[0])
    assert view.size == (224, 224)
    if mode == "RGBA":
        assert np.array(image).min() == 255  # Transparent pixels composite on white.


def test_exif_orientation():
    b = BytesIO()
    image = Image.new("RGB", (80, 40))
    exif = image.getexif()
    exif[274] = 6
    image.save(b, format="JPEG", exif=exif)
    assert load_image(b.getvalue()).size == (40, 80)


def test_extreme_aspect_ratio_is_bounded():
    raw = BytesIO()
    Image.new("RGB", (1, 2000)).save(raw, format="PNG")
    with pytest.raises(ImageError, match="aspect ratio"):
        preprocess(raw.getvalue())


@pytest.mark.parametrize("raw", [b"", b"not an image", b"\x89PNG\r\n\x1a\ncorrupt"])
def test_corrupt_images(raw):
    with pytest.raises(ImageError):
        load_image(raw)


def test_limits_animation_and_policy(tmp_path):
    b = BytesIO()
    Image.new("RGB", (30, 30)).save(b, format="PNG")
    with pytest.raises(ImageError):
        load_image(b.getvalue(), Preprocessing(max_pixels=10))
    with pytest.raises(ImageError):
        load_image(b.getvalue(), Preprocessing(max_bytes=10))
    with pytest.raises(ImageError):
        load_image(tmp_path / "missing.png")
    with pytest.raises(ImageError):
        Preprocessing(size=0).validate()
    gif = BytesIO()
    Image.new("RGB", (20, 20)).save(gif, format="GIF")
    with pytest.raises(ImageError):
        load_image(gif.getvalue())


def test_split_repeatability_and_no_group_overlap(manifest, annotated, tmp_path):
    first = load_manifest(manifest)
    root, ann, prov, _ = annotated
    prepare_manifest(
        ann,
        root,
        prov,
        tmp_path / "again",
        near_distance=0,
        policy=Preprocessing(size=64, resize=72),
    )
    second = load_manifest(tmp_path / "again/manifest.json")
    assert first["rows"] == second["rows"]
    assert first["bundle_id"] == second["bundle_id"]
    groups = {
        s: {r["connected_group"] for r in first["rows"] if r["split"] == s}
        for s in ("train", "validation", "test")
    }
    assert (
        not groups["train"] & groups["validation"]
        and not groups["train"] & groups["test"]
        and not groups["validation"] & groups["test"]
    )
    x, y, _ = ImageDataset(first, "train")[0]
    assert x.shape == (3, 64, 64) and 0 <= y < 3


def test_duplicates_relationships_and_invalid_labels(annotated, tmp_path):
    root, ann, prov, rows = annotated
    shutil.copy2(root / "0_0.png", root / "duplicate.png")
    rows.append({**rows[0], "sample_id": "duplicate", "relative_path": "duplicate.png"})
    rows.append({**rows[0], "sample_id": "unknown", "label": "UNKNOWN"})
    rows.append({**rows[0], "sample_id": "escape", "relative_path": "../escape.png"})
    rows.append({**rows[0], "sample_id": "heldout", "official_split": "test"})
    # Group distinct class examples by source across class labels.
    rows[0]["source_group"] = rows[6]["source_group"] = "shared_source"
    rows[1]["identity_group"] = rows[7]["identity_group"] = "same_identity"
    write_csv(ann, rows)
    prepare_manifest(ann, root, prov, tmp_path / "out", near_distance=0)
    m = load_manifest(tmp_path / "out/manifest.json")
    report = json.loads((tmp_path / "out/quality_report.json").read_text())
    assert len(report["excluded"]) == 4
    assert (
        len({r["split"] for r in m["rows"] if r.get("source_group") == "shared_source"})
        == 1
    )
    assert (
        len(
            {
                r["split"]
                for r in m["rows"]
                if r.get("identity_group") == "same_identity"
            }
        )
        == 1
    )


def test_conflicting_duplicates_excluded(annotated, tmp_path):
    root, ann, prov, rows = annotated
    rows.append({**rows[0], "sample_id": "conflict", "label": "MANIPULATED"})
    write_csv(ann, rows)
    prepare_manifest(ann, root, prov, tmp_path / "out", near_distance=0)
    m = load_manifest(tmp_path / "out/manifest.json")
    assert not {"0_0", "conflict"} & {r["sample_id"] for r in m["rows"]}


def test_near_duplicates_grouped(annotated, tmp_path):
    root, ann, prov, rows = annotated
    img = load_image(root / "0_0.png")
    img.save(root / "near.jpg", quality=99)
    distance = (phash(img) ^ phash(load_image(root / "near.jpg"))).bit_count()
    assert distance <= 6
    rows.append(
        {
            **rows[0],
            "sample_id": "near",
            "relative_path": "near.jpg",
            "source_group": "other",
        }
    )
    write_csv(ann, rows)
    prepare_manifest(ann, root, prov, tmp_path / "out", near_distance=6)
    m = load_manifest(tmp_path / "out/manifest.json")
    related = [r for r in m["rows"] if r["sample_id"] in ("0_0", "near")]
    assert (
        len(related) == 2
        and related[0]["connected_group"] == related[1]["connected_group"]
    )


def test_manifest_tampering_and_image_changes(manifest):
    m = load_manifest(manifest)
    p = Path(m["image_root"]) / m["rows"][0]["relative_path"]
    p.write_bytes(b"changed")
    with pytest.raises(ImageError, match="changed image"):
        load_manifest(manifest)


def test_unknown_provenance_and_ungrouped(annotated, tmp_path):
    root, ann, prov, rows = annotated
    data = json.loads(prov.read_text())
    data["labels_verified"] = False
    prov.write_text(json.dumps(data))
    with pytest.raises(ImageError, match="attestation"):
        prepare_manifest(ann, root, prov, tmp_path / "bad")
    data["labels_verified"] = True
    prov.write_text(json.dumps(data))
    for r in rows:
        r["source_group"] = ""
    write_csv(ann, rows)
    with pytest.raises(ImageError, match="Cannot form"):
        prepare_manifest(ann, root, prov, tmp_path / "ungrouped")
    prepare_manifest(
        ann, root, prov, tmp_path / "explicit", allow_ungrouped=True, near_distance=0
    )
    assert (
        len(
            json.loads((tmp_path / "explicit/quality_report.json").read_text())[
                "uncertain"
            ]
        )
        == 18
    )


def test_model_shape_initialization_and_gradcam():
    torch.set_num_threads(2)
    model = build_model("random_explicit")
    model.eval()
    x = torch.randn(2, 3, 64, 64)
    assert model(x).shape == (2, 3)
    assert not any(p.requires_grad for p in model.features.parameters())
    cam, probabilities, index = grad_cam(model, x[0])
    assert (
        cam.shape == (64, 64)
        and np.isfinite(cam).all()
        and cam.min() >= 0
        and cam.max() <= 1
    )
    assert (
        probabilities.shape == (3,)
        and np.isclose(probabilities.sum(), 1)
        and 0 <= index < 3
    )
    assert not model.features[-1]._forward_hooks
    with pytest.raises(ImageError):
        build_model("pretend_pretrained")


def test_pretrained_download_failure_is_explicit(monkeypatch):
    import torchvision.models

    def unavailable(**kwargs):
        raise OSError("offline")

    monkeypatch.setattr(torchvision.models, "efficientnet_b0", unavailable)
    with pytest.raises(ImageError, match="No pretrained claim or silent fallback"):
        build_model("imagenet")


def test_checkpoint_prediction_and_fixture_guard(trained, tmp_path):
    cp = trained / "run/checkpoints/best.pt"
    with pytest.raises(ImageError, match="Fixture checkpoint"):
        load_checkpoint(cp)
    model, a = load_checkpoint(cp, allow_fixture=True)
    assert a["initialization"] == "random_explicit" and a["training_completed"]
    source = next((trained / "images").glob("*.png"))
    result, visuals = predict(source, cp, tmp_path / "prediction", allow_fixture=True)
    assert result["predicted_class"] in CLASSES and set(result["probabilities"]) == set(
        CLASSES
    )
    assert abs(sum(result["probabilities"].values()) - 1) < 1e-6
    assert result["predicted_class"] == max(
        result["probabilities"], key=result["probabilities"].get
    )
    assert {"original", "model_view", "heatmap", "overlay"} == set(visuals)
    assert (tmp_path / "prediction/overlay.png").is_file()
    with pytest.raises(ImageError, match="No trained image checkpoint"):
        predict(source, tmp_path / "missing.pt")
    bad = tmp_path / "bad.pt"
    bad.write_bytes(b"corrupt checkpoint")
    with pytest.raises(ImageError):
        load_checkpoint(bad)
    actual = evaluate(
        trained / "dataset/manifest.json",
        cp,
        tmp_path / "evaluation",
        software_test=True,
    )
    assert actual["count"] > 0 and len(actual["confusion_matrix"]) == 3


def test_resume_and_no_overwrite(trained, tmp_path):
    config = json.loads((trained / "config.json").read_text())
    config["epochs"] = 2
    p = tmp_path / "resume-config.json"
    p.write_text(json.dumps(config))
    summary = train(
        trained / "dataset/manifest.json",
        tmp_path / "resumed",
        p,
        trained / "run/checkpoints/last.pt",
        True,
    )
    assert summary["epochs_completed"] == 2
    uninterrupted = train(
        trained / "dataset/manifest.json",
        tmp_path / "continuous",
        p,
        software_test=True,
    )
    a, _ = load_checkpoint(tmp_path / "resumed/checkpoints/last.pt", True)
    b, _ = load_checkpoint(tmp_path / "continuous/checkpoints/last.pt", True)
    assert all(torch.equal(a.state_dict()[k], v) for k, v in b.state_dict().items())
    with pytest.raises(ImageError, match="exists"):
        train(
            trained / "dataset/manifest.json",
            tmp_path / "resumed",
            p,
            software_test=True,
        )


def test_metrics_three_class_mapping():
    result = metrics([0, 1, 2], [[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    assert result["accuracy"] == result["macro_f1"] == 1.0
    assert result["confusion_order"] == list(CLASSES)


def test_streamlit_missing_image_checkpoint(monkeypatch, tmp_path):
    monkeypatch.setenv("DEEPTRACE_LEGACY_UI", "1")
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("DEEPTRACE_IMAGE_CHECKPOINT", str(tmp_path / "missing.pt"))
    app = AppTest.from_file(str(PROJECT / "app.py"), default_timeout=30).run()
    app.radio(key="detection_system").set_value("Image Detection").run()
    assert not app.exception and "Image Detection" in app.title[0].value
    assert any("No trained image checkpoint" in e.value for e in app.error)
    assert app.button(key="image_analyze").disabled
    app.radio(key="detection_system").set_value("Video Detection").run()
    assert not app.exception and app.radio(key="page").value == "Overview"


def test_streamlit_actual_image_inference(monkeypatch, trained, tmp_path):
    monkeypatch.setenv("DEEPTRACE_LEGACY_UI", "1")
    from streamlit.testing.v1 import AppTest
    from deeptrace.image.training import save_checkpoint

    # Permit a SOFTWARE FIXTURE only in this test service call, never in production UI.
    cp = trained / "run/checkpoints/best.pt"
    monkeypatch.setenv("DEEPTRACE_IMAGE_CHECKPOINT", str(cp))
    import deeptrace.image.inference as service

    real_predict = service.predict
    monkeypatch.setattr(
        service, "predict", lambda *a, **kw: real_predict(*a, **kw, allow_fixture=True)
    )
    import streamlit as st

    raw = next((trained / "images").glob("*.png")).read_bytes()
    monkeypatch.setattr(st, "file_uploader", lambda *a, **kw: BytesIO(raw))
    app = AppTest.from_file(str(PROJECT / "app.py"), default_timeout=30)
    app.session_state["detection_system"] = "Image Detection"
    app.run()
    app.button(key="image_analyze").click().run()
    assert not app.exception and not app.error
    assert len(app.dataframe) == 1 and len(app.dataframe[0].value) == 3
    assert app.session_state["image_result"]["result"]["predicted_class"] in CLASSES
    assert len(app.metric) == 1


def test_relocated_manifest_keeps_identity_and_checks_hashes(
    manifest, annotated, tmp_path
):
    source, _, _, _ = annotated
    destination = tmp_path / "relocated"
    shutil.copytree(source, destination)
    original = load_manifest(manifest)
    relocated = load_manifest(manifest, image_root=destination)
    assert relocated["bundle_id"] == original["bundle_id"]
    assert relocated["image_root"] == str(destination)
    row = relocated["rows"][0]
    (destination / row["relative_path"]).write_bytes(b"changed")
    with pytest.raises(ImageError, match="changed image"):
        load_manifest(manifest, image_root=destination)


def test_cached_frozen_features_match_model(manifest):
    from deeptrace.image.training import FrozenFeatures, TrainConfig

    model = build_model("random_explicit").eval()
    data = ImageDataset(load_manifest(manifest), "validation")
    cached = FrozenFeatures(model, data, TrainConfig(batch_size=2))
    image, label, sample_id = data[0]
    feature, cached_label, cached_id = cached[0]
    with torch.inference_mode():
        torch.testing.assert_close(model(image[None]), model.classifier(feature[None]))
    assert (int(cached_label), cached_id) == (label, sample_id)
