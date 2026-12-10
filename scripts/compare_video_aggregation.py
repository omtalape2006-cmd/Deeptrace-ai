"""Compare three FrameCNN aggregation rules on the frozen validation split."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from deeptrace.data.dataset import VideoDataset
from deeptrace.data.manifest import load_bundle
from deeptrace.metrics import binary_metrics
from deeptrace.models.baseline import FrameCNN
from deeptrace.training import load_checkpoint


def compare(dataset, checkpoint_path):
    bundle, splits, config = load_bundle(dataset)
    model, checkpoint = load_checkpoint(checkpoint_path)
    if (
        not isinstance(model, FrameCNN)
        or checkpoint["bundle_id"] != bundle["bundle_id"]
    ):
        raise ValueError("Use a FrameCNN checkpoint and its frozen training bundle")
    torch.set_num_threads(checkpoint["training_config"]["threads"])
    labels = []
    scores = {"mean_logit": [], "mean_probability": [], "median_probability": []}
    with torch.inference_mode():
        for frames, mask, target, _ in VideoDataset(
            dataset, splits["validation"], config["preprocessing"]
        ):
            logits = model.frame_logits(frames.unsqueeze(0), mask.unsqueeze(0))
            probabilities = logits.sigmoid().numpy()
            labels.append(int(target))
            scores["mean_logit"].append(float(logits.mean().sigmoid()))
            scores["mean_probability"].append(float(probabilities.mean()))
            scores["median_probability"].append(float(np.median(probabilities)))
    results = {}
    for name, values in scores.items():
        metrics = binary_metrics(labels, values, checkpoint["threshold"])
        probabilities = np.clip(np.asarray(values), 1e-12, 1 - 1e-12)
        y = np.asarray(labels)
        metrics["log_loss"] = float(
            -np.mean(y * np.log(probabilities) + (1 - y) * np.log1p(-probabilities))
        )
        results[name] = metrics
    return {"split": "validation", "bundle_id": bundle["bundle_id"], "rules": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    arguments = parser.parse_args()
    print(json.dumps(compare(arguments.dataset, arguments.checkpoint), indent=2))
