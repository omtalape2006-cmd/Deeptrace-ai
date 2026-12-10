from dataclasses import replace
from pathlib import Path
import json
import shutil

import numpy as np
import pytest
import torch

from deeptrace.cli import main
from deeptrace.common import read_csv, write_csv
from deeptrace.data.manifest import prepare_dataset, load_bundle
from deeptrace.data.sample import create_sample
from deeptrace.data.splits import assign_splits, audit_splits, connected_groups
from deeptrace.metrics import binary_metrics
from deeptrace.models.baseline import FrameCNN
from deeptrace.pipeline import PipelineError
from deeptrace.training import (
    train_baseline,
    evaluate_baseline,
    predict_video,
    load_checkpoint,
)


@pytest.fixture(scope="module")
def sample(tmp_path_factory):
    root = tmp_path_factory.mktemp("sample") / "media"
    create_sample(root, groups=6)
    return root


@pytest.fixture(scope="module")
def bundle(sample, tmp_path_factory):
    root = tmp_path_factory.mktemp("bundle")
    config = root / "data-config.json"
    config.write_text(
        json.dumps({"seed": 42, "preprocessing": {"frame_count": 4, "image_size": 32}})
    )
    output = root / "prepared"
    result = prepare_dataset(
        sample / "annotations.csv", sample, sample / "provenance.json", output, config
    )
    assert result["status"] == "ready"
    return output


@pytest.fixture(scope="module")
def trained(bundle, tmp_path_factory):
    root = tmp_path_factory.mktemp("train")
    config = root / "config.json"
    config.write_text(
        json.dumps({"epochs": 2, "batch_size": 2, "threads": 1, "seed": 42})
    )
    result = train_baseline(bundle, root / "run", config, software_test=True)
    return root / "run", config, result


def test_connected_groups_transitive_and_checksum():
    rows = [
        {
            "video_id": "a",
            "dataset": "d",
            "source_group_id": "s1",
            "identity_group_id": "i1",
            "sha256": "a",
        },
        {
            "video_id": "b",
            "dataset": "d",
            "source_group_id": "s2",
            "identity_group_id": "i1|i2",
            "sha256": "b",
        },
        {
            "video_id": "c",
            "dataset": "d",
            "source_group_id": "s2",
            "identity_group_id": "",
            "sha256": "c",
        },
        {
            "video_id": "d",
            "dataset": "other",
            "source_group_id": "",
            "identity_group_id": "",
            "sha256": "c",
        },
    ]
    assert connected_groups(rows) == [["a", "b", "c", "d"]]
    for row, split in zip(rows, ["train", "train", "test", "test"]):
        row["split"] = split
        row["label"] = "0"
    assert not audit_splits(rows)["passed"]


def test_deterministic_group_splits():
    rows = [
        {
            "video_id": str(i),
            "dataset": "d",
            "source_group_id": str(i // 2),
            "identity_group_id": "",
            "label": str(i % 2),
        }
        for i in range(18)
    ]
    first = assign_splits(rows, seed=42)
    assert first == assign_splits(list(reversed(rows)), seed=42)
    assert first != assign_splits(rows, seed=99)
    for i in range(0, 18, 2):
        assert first[str(i)] == first[str(i + 1)]
    for row in rows:
        row["split"] = first[row["video_id"]][0]
    assert audit_splits(rows)["passed"]
    assert all(
        set(counts) == {"0", "1"}
        for counts in audit_splits(rows)["class_distribution"].values()
    )


@pytest.mark.parametrize(
    "ratios", [(1, 0, 0), (0.5, 0.5, 0.5), (float("nan"), 0.5, 0.5)]
)
def test_invalid_ratios(ratios):
    with pytest.raises(PipelineError):
        assign_splits([], ratios)


def test_insufficient_groups():
    with pytest.raises(PipelineError, match="three"):
        assign_splits([{"video_id": "a", "dataset": "d"}])


def test_dataset_artifacts_and_repeatability(sample, bundle, tmp_path):
    metadata, splits, config = load_bundle(bundle)
    assert metadata["kind"] == "synthetic_software_test"
    assert sum(map(len, splits.values())) == 12
    report = json.loads((bundle / "quality_report.json").read_text())
    assert report["split_integrity"]["passed"]
    assert report["label_mapping"] == {"fixture_control": 0, "fixture_modified": 1}
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps({"seed": 42, "preprocessing": {"frame_count": 4, "image_size": 32}})
    )
    result = prepare_dataset(
        sample / "annotations.csv",
        sample,
        sample / "provenance.json",
        tmp_path / "repeat",
        config_path,
    )
    assert result["status"] == "ready"
    for split in splits:
        assert (bundle / f"splits/{split}.csv").read_bytes() == (
            tmp_path / f"repeat/splits/{split}.csv"
        ).read_bytes()
    assert metadata["bundle_id"] == load_bundle(tmp_path / "repeat")[0]["bundle_id"]


@pytest.mark.parametrize(
    "field,value,expected",
    [
        ("label", "fake", "invalid_label"),
        ("label_source", "", "invalid_label"),
        ("relative_path", "../outside.avi", "invalid_path"),
        ("relative_path", "missing.avi", "missing_input"),
        ("video_id", "../x", "invalid_video_id"),
    ],
)
def test_bad_annotations_rejected(sample, tmp_path, field, value, expected):
    rows = read_csv(sample / "annotations.csv")
    rows[0][field] = value
    csv = tmp_path / "bad.csv"
    write_csv(csv, rows, list(rows[0]))
    result = prepare_dataset(csv, sample, sample / "provenance.json", tmp_path / "out")
    assert result["status"] == "rejected"
    assert any(issue["code"] == expected for issue in result["issues"])
    assert not (tmp_path / "out/bundle.json").exists()


def test_unverified_provenance_rejected_before_artifacts(sample, tmp_path):
    provenance = json.loads((sample / "provenance.json").read_text())
    provenance["kind"] = "research"
    path = tmp_path / "provenance.json"
    path.write_text(json.dumps(provenance))
    with pytest.raises(PipelineError, match="labels_verified"):
        prepare_dataset(sample / "annotations.csv", sample, path, tmp_path / "output")
    assert not (tmp_path / "output").exists()


def test_duplicate_handling_and_conflicting_labels(sample, tmp_path):
    rows = read_csv(sample / "annotations.csv")
    duplicate = dict(rows[0], video_id="z_duplicate")
    csv = tmp_path / "duplicates.csv"
    write_csv(csv, rows + [duplicate], list(rows[0]))
    result = prepare_dataset(
        csv, sample, sample / "provenance.json", tmp_path / "dedup"
    )
    assert result["status"] == "ready" and result["duplicates_excluded"] == 1
    duplicate["label"] = str(1 - int(duplicate["label"]))
    write_csv(csv, rows + [duplicate], list(rows[0]))
    result = prepare_dataset(
        csv, sample, sample / "provenance.json", tmp_path / "conflict"
    )
    assert result["status"] == "rejected"
    assert any(i["code"] == "conflicting_duplicate_label" for i in result["issues"])


def test_unknown_groups_fail_without_explicit_override(sample, tmp_path):
    rows = read_csv(sample / "annotations.csv")
    for row in rows:
        row["source_group_id"] = ""
    path = tmp_path / "annotations.csv"
    write_csv(path, rows, list(rows[0]))
    result = prepare_dataset(path, sample, sample / "provenance.json", tmp_path / "out")
    assert any(i["code"] == "unknown_group" for i in result["issues"])


def test_bundle_tampering_detected(bundle, tmp_path):
    copy = tmp_path / "copied"
    shutil.copytree(bundle, copy)
    with (copy / "splits/train.csv").open("a") as stream:
        stream.write("\n")
    with pytest.raises(PipelineError, match="changed"):
        load_bundle(copy)


def test_forward_padding_invariance_and_gradient():
    torch.manual_seed(4)
    model = FrameCNN()
    frames = torch.rand(2, 4, 3, 32, 32)
    mask = torch.tensor([[True, True, False, False], [True, True, True, False]])
    logits = model(frames, mask)
    changed = frames.clone()
    changed[~mask] = 100
    torch.testing.assert_close(logits, model(changed, mask), rtol=0, atol=0)
    assert logits.shape == (2,)
    logits.sum().backward()
    assert all(parameter.grad is not None for parameter in model.parameters())
    with pytest.raises(ValueError, match="valid frame"):
        model(frames, torch.zeros_like(mask))


def test_known_metrics_and_auc_ties():
    metrics = binary_metrics([0, 0, 1, 1], [0.1, 0.8, 0.4, 0.9])
    assert (
        metrics["accuracy"] == 0.5
        and metrics["f1"] == 0.5
        and metrics["roc_auc"] == 0.75
    )
    assert metrics["confusion_matrix"] == [[1, 1], [1, 1]]
    assert binary_metrics([0, 1], [0.5, 0.5])["roc_auc"] == 0.5
    one = binary_metrics([0, 0], [0.1, 0.2])
    assert one["roc_auc"] is None and one["precision"] is None and one["recall"] is None
    with pytest.raises(ValueError):
        binary_metrics([0], [float("nan")])


def test_research_training_guard(bundle, tmp_path):
    with pytest.raises(PipelineError, match="Synthetic"):
        train_baseline(bundle, tmp_path / "run")
    assert not (tmp_path / "run").exists()


def test_actual_optimizer_history_checkpoint_evaluate_predict(
    bundle, trained, sample, tmp_path
):
    run, _, summary = trained
    checkpoint = run / "checkpoints/best.pt"
    history = read_csv(run / "history.csv")
    assert len(history) == 2 and all(float(row["train_loss"]) > 0 for row in history)
    assert summary["test_used_for_selection"] is False
    model, artifact = load_checkpoint(checkpoint, software_test=True)
    torch.manual_seed(artifact["training_config"]["seed"])
    original = FrameCNN()
    assert any(
        not torch.equal(value, original.state_dict()[key])
        for key, value in artifact["state_dict"].items()
    )
    clone, _ = load_checkpoint(checkpoint, software_test=True)
    frames = torch.rand(1, 4, 3, 32, 32)
    mask = torch.ones(1, 4, dtype=torch.bool)
    torch.testing.assert_close(model(frames, mask), clone(frames, mask), rtol=0, atol=0)
    evaluation = evaluate_baseline(
        bundle, checkpoint, tmp_path / "eval", split="test", software_test=True
    )
    predictions = read_csv(tmp_path / "eval/predictions.csv")
    recomputed = binary_metrics(
        [int(r["label"]) for r in predictions], [float(r["score"]) for r in predictions]
    )
    for key in recomputed:
        assert evaluation["metrics"][key] == recomputed[key]
    _, splits, _ = load_bundle(bundle)
    result = predict_video(
        sample / splits["test"][0]["relative_path"],
        checkpoint,
        tmp_path / "score",
        software_test=True,
    )
    assert result["status"] == "software_fixture_scored" and result["class"].startswith(
        "fixture_"
    )
    assert (
        0 <= result["score"] <= 1
        and "NOT a deepfake probability" in result["score_meaning"]
    )
    assert (
        json.loads((tmp_path / "score/manifest.json").read_text())["model_status"]
        == "trained_software_fixture"
    )
    assert "no real/fake prediction" in (tmp_path / "score/report.html").read_text()
    with pytest.raises(PipelineError, match="Synthetic"):
        predict_video(
            sample / splits["test"][0]["relative_path"],
            checkpoint,
            tmp_path / "forbidden",
        )
    assert not (tmp_path / "forbidden").exists()


def test_training_deterministic_and_never_loads_test(bundle, trained, tmp_path):
    run, config, _ = trained
    copy = tmp_path / "dataset"
    shutil.copytree(bundle, copy)
    _, splits, _ = load_bundle(copy)
    for row in splits["test"]:
        (copy / row["sequence_path"]).unlink()
    # Missing test tensors must not affect training or checkpoint selection.
    train_baseline(copy, tmp_path / "repeat", config, software_test=True)
    assert (run / "history.csv").read_bytes() == (
        tmp_path / "repeat/history.csv"
    ).read_bytes()
    _, first = load_checkpoint(run / "checkpoints/best.pt", True)
    _, second = load_checkpoint(tmp_path / "repeat/checkpoints/best.pt", True)
    for key in first["state_dict"]:
        torch.testing.assert_close(
            first["state_dict"][key], second["state_dict"][key], rtol=0, atol=0
        )


def test_changed_sequence_rejected(bundle, trained, tmp_path):
    copy = tmp_path / "dataset"
    shutil.copytree(bundle, copy)
    _, splits, _ = load_bundle(copy)
    (copy / splits["test"][0]["sequence_path"]).write_bytes(b"broken")
    with pytest.raises(PipelineError, match="changed"):
        evaluate_baseline(
            copy, trained[0] / "checkpoints/best.pt", tmp_path / "out", "test", True
        )


def test_cli_dataset_and_missing_checkpoint(sample, tmp_path, capsys):
    assert (
        main(
            [
                "dataset",
                "--annotations",
                str(sample / "annotations.csv"),
                "--video-root",
                str(sample),
                "--provenance",
                str(sample / "provenance.json"),
                "--output",
                str(tmp_path / "data"),
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["status"] == "ready"
    assert (
        main(
            [
                "predict",
                str(sample / "videos/fixture_00_0.avi"),
                "--checkpoint",
                str(tmp_path / "missing.pt"),
                "--output",
                str(tmp_path / "p"),
            ]
        )
        == 2
    )
    assert json.loads(capsys.readouterr().err)["status"] == "error"


def test_corrupt_checkpoint_returns_actionable_error(tmp_path, capsys):
    path = tmp_path / "bad.pt"
    path.write_bytes(b"broken checkpoint")
    assert (
        main(
            [
                "predict",
                "missing.mp4",
                "--checkpoint",
                str(path),
                "--output",
                str(tmp_path / "out"),
            ]
        )
        == 2
    )
    error = json.loads(capsys.readouterr().err)
    assert error["code"] == "invalid_checkpoint"


def test_empty_annotations_and_invalid_provenance(sample, tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("video_id,label\n")
    with pytest.raises(PipelineError, match="CSV"):
        prepare_dataset(path, sample, sample / "provenance.json", tmp_path / "out")
    provenance = tmp_path / "provenance.json"
    provenance.write_text("[]")
    with pytest.raises(PipelineError, match="JSON object"):
        prepare_dataset(
            sample / "annotations.csv", sample, provenance, tmp_path / "other"
        )


def test_duplicate_video_id_rejected(sample, tmp_path):
    rows = read_csv(sample / "annotations.csv")
    rows[1]["video_id"] = rows[0]["video_id"]
    path = tmp_path / "annotations.csv"
    write_csv(path, rows, list(rows[0]))
    report = prepare_dataset(path, sample, sample / "provenance.json", tmp_path / "out")
    assert any(issue["code"] == "invalid_video_id" for issue in report["issues"])
    assert not (tmp_path / "out/splits").exists()


def test_train_config_validation(tmp_path):
    from deeptrace.training import TrainConfig

    path = tmp_path / "config.json"
    path.write_text('{"epochs":0}')
    with pytest.raises(PipelineError, match="epochs"):
        TrainConfig.load(path)
    path.write_text('{"device":"not-a-device"}')
    with pytest.raises(PipelineError):
        TrainConfig.load(path)


def test_checkpoint_dataset_mismatch_rejected(sample, trained, tmp_path):
    config = tmp_path / "data.json"
    config.write_text('{"seed":99,"preprocessing":{"frame_count":4,"image_size":32}}')
    prepare_dataset(
        sample / "annotations.csv",
        sample,
        sample / "provenance.json",
        tmp_path / "dataset",
        config,
    )
    with pytest.raises(PipelineError, match="frozen"):
        evaluate_baseline(
            tmp_path / "dataset",
            trained[0] / "checkpoints/best.pt",
            tmp_path / "eval",
            "test",
            True,
        )
