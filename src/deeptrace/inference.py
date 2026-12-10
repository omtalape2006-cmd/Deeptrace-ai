"""Video prediction through the frozen checkpoint preprocessing contract."""

import logging
from pathlib import Path
import time

import numpy as np
import torch

from .common import atomic_json
from .models.baseline import FrameCNN
from .pipeline import Config, file_hash, preprocess
from .training import load_checkpoint

LOG = logging.getLogger(__name__)


def predict_video(video, checkpoint_path, output, software_test=False, explain=True):
    started = time.monotonic()
    model, checkpoint = load_checkpoint(checkpoint_path, software_test)
    torch.set_num_threads(checkpoint["training_config"]["threads"])
    manifest = preprocess(video, output, Config(**checkpoint["preprocessing"]))
    with np.load(Path(output) / "sequence.npz", allow_pickle=False) as saved:
        frames = torch.from_numpy(saved["frames"]).unsqueeze(0)
        mask = torch.from_numpy(saved["mask"]).unsqueeze(0)
    with torch.no_grad():
        if isinstance(model, FrameCNN):
            logits = model.frame_logits(frames, mask)
            frame_scores = logits.sigmoid().tolist()
            video_logit = model.aggregate(logits, mask)
        else:
            frame_scores = None
            video_logit = model(frames, mask)
        score = float(video_logit.sigmoid()[0])
    decision = int(score >= checkpoint["threshold"])
    name = {value: key for key, value in checkpoint["label_mapping"].items()}[decision]
    result = {
        "status": (
            "predicted"
            if checkpoint["kind"] == "research"
            else "software_fixture_scored"
        ),
        "kind": checkpoint["kind"],
        "architecture": checkpoint.get("architecture", "frame_cnn_v1"),
        "class": name,
        "score": score,
        "threshold": checkpoint["threshold"],
        "score_meaning": (
            "sigmoid model output for fake; uncalibrated"
            if checkpoint["kind"] == "research"
            else "fixture-modified sigmoid score; NOT a deepfake probability"
        ),
        "checkpoint_sha256": file_hash(checkpoint_path),
        "source_sha256": manifest["video"]["sha256"],
        "valid_frames": manifest["valid_frames"],
        "warnings": manifest.get("warnings", []),
    }
    result["elapsed_seconds_before_explanation"] = time.monotonic() - started
    if frame_scores is not None:
        result["frame_scores"] = [
            {
                "frame_index": frame["frame_index"],
                "timestamp_s": frame["timestamp_s"],
                "fake_score": frame_score,
            }
            for frame, frame_score in zip(manifest["frames"], frame_scores, strict=True)
        ]
    atomic_json(Path(output) / "prediction.json", result)
    manifest.update(
        model_status=(
            "trained_research_baseline"
            if checkpoint["kind"] == "research"
            else "trained_software_fixture"
        ),
        prediction=result,
    )
    atomic_json(Path(output) / "manifest.json", manifest)

    if explain and hasattr(model, "cam_layer"):
        try:
            from .explain import explain_prepared

            explain_meta = explain_prepared(
                model, Path(output) / "sequence.npz", Path(output) / "explain"
            )
            result["explanation"] = explain_meta
            atomic_json(Path(output) / "prediction.json", result)
        except Exception as e:
            LOG.warning("Could not generate Grad-CAM explanation: %s", e)

    report_path = Path(output) / "report.html"
    if report_path.is_file():
        note = (
            f"Trained deepfake detector ({checkpoint.get('architecture', 'model')}) executed. Prediction: {name.upper()} (fake score: {score:.4f})."
            if checkpoint["kind"] == "research"
            else "This view shows software-fixture preprocessing. An actually optimized geometric-fixture score is saved in prediction.json; no real/fake prediction or deepfake probability is produced."
        )
        report_path.write_text(
            report_path.read_text().replace(
                "This output demonstrates video decoding and frame preparation. No trained deepfake detector is available yet; no real/fake prediction is made.",
                note,
            )
        )
    return result
