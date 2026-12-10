"""Deterministic software verification across dataset/train/checkpoint/evaluate/score."""

import json
from .common import atomic_json, fresh_directory
from .data.manifest import prepare_dataset
from .data.sample import create_sample
from .training import train_baseline, evaluate_baseline, predict_video
from .pipeline import PipelineError


def run_software_check(output, architecture="frame_cnn_v1"):
    root = fresh_directory(output)
    create_sample(root / "sample")
    atomic_json(
        root / "dataset-config.json",
        {
            "seed": 42,
            "split_ratios": [0.6, 0.2, 0.2],
            "preprocessing": {
                "frame_count": 4,
                "image_size": 32,
                "mode": "full-frame",
                "min_valid_frames": 1,
            },
        },
    )
    atomic_json(
        root / "train-config.json",
        {
            "epochs": 2,
            "batch_size": 2,
            "learning_rate": 0.001,
            "patience": 2,
            "seed": 42,
            "threads": 2,
            "architecture": architecture,
        },
    )
    quality = prepare_dataset(
        root / "sample/annotations.csv",
        root / "sample",
        root / "sample/provenance.json",
        root / "dataset",
        root / "dataset-config.json",
    )
    if quality["status"] != "ready":
        raise PipelineError(
            "software_check_failed",
            "Synthetic dataset rejected; inspect quality_report.json",
        )
    train = train_baseline(
        root / "dataset",
        root / "training",
        root / "train-config.json",
        software_test=True,
    )
    evaluation = evaluate_baseline(
        root / "dataset",
        root / "training/checkpoints/best.pt",
        root / "evaluation",
        split="test",
        software_test=True,
    )
    score = predict_video(
        root / "sample/videos/fixture_00_1.avi",
        root / "training/checkpoints/best.pt",
        root / "fixture-score",
        software_test=True,
    )
    report = {
        "status": "software_check_complete",
        "kind": "synthetic_software_test",
        "architecture": architecture,
        "checkpoint": train["checkpoint"],
        "checkpoint_sha256": train["checkpoint_sha256"],
        "evaluation_accuracy": evaluation["metrics"]["accuracy"],
        "evaluation_f1": evaluation["metrics"]["f1"],
        "evaluation_roc_auc": evaluation["metrics"]["roc_auc"],
        "fixture_score": score["score"],
        "fixture_class": score["class"],
        "notice": "All metrics and predictions are software-test artifacts on synthetic geometry; they are not deepfake research findings",
    }
    atomic_json(root / "verification.json", report)
    (root / "report.md").write_text(
        "# Software verification\n\n"
        + report["notice"]
        + "\n\n```json\n"
        + json.dumps(report, indent=2)
        + "\n```\n"
    )
    return report
