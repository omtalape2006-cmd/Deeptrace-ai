"""Conservative CPU transfer learning with validation selection and resumable state."""

from dataclasses import asdict, dataclass
from collections import Counter
import csv
import json
import math
import os
from pathlib import Path
import platform
import random
import resource
import tempfile
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from ..metrics import binary_metrics
from ..resources import TrainingBudget

from .data import ImageDataset, load_manifest, write_json
from .model import ARCHITECTURE, build_model, load_checkpoint
from .preprocessing import CLASSES, ImageError

LIMITATION = (
    "Experimental small-data image classifier; not sufficiently validated for reliable "
    "deepfake detection. Probabilities are uncalibrated; do not treat predictions as proof."
)


@dataclass(frozen=True)
class TrainConfig(TrainingBudget):
    epochs: int = 5
    batch_size: int = 2
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    patience: int = 2
    seed: int = 42
    threads: int = 2
    freeze_backbone: bool = True
    initialization: str = "imagenet"
    cache_features: bool = False
    fine_tune_last_block: bool = False

    @classmethod
    def load(cls, path=None):
        c = cls(**(json.loads(Path(path).read_text()) if path else {}))
        c.validate_budget()
        if type(c.cache_features) is not bool or (
            c.cache_features and not c.freeze_backbone
        ):
            raise ImageError("Feature caching requires a frozen backbone.")
        if type(c.fine_tune_last_block) is not bool or (
            c.fine_tune_last_block and (not c.freeze_backbone or c.cache_features)
        ):
            raise ImageError(
                "Selective fine-tuning requires a frozen backbone and no feature cache."
            )
        for key, maximum in [
            ("epochs", 100),
            ("batch_size", 16),
            ("patience", 100),
            ("threads", 8),
        ]:
            if type(getattr(c, key)) is not int or not 1 <= getattr(c, key) <= maximum:
                raise ImageError(f"{key} must be a positive integer <= {maximum}.")
        if type(c.seed) is not int or type(c.freeze_backbone) is not bool:
            raise ImageError("Seed must be integer; freeze_backbone must be boolean.")
        if (
            not math.isfinite(c.learning_rate)
            or not 0 < c.learning_rate <= 1
            or not math.isfinite(c.weight_decay)
            or c.weight_decay < 0
        ):
            raise ImageError("Invalid learning rate or weight decay.")
        if c.initialization not in ("imagenet", "random_explicit"):
            raise ImageError("Choose imagenet or random_explicit initialization.")
        return c


def configure(c):
    random.seed(c.seed)
    np.random.seed(c.seed)
    torch.manual_seed(c.seed)
    torch.set_num_threads(c.threads)
    torch.use_deterministic_algorithms(True)


def save_checkpoint(path, artifact):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(
        prefix="image-checkpoint-", suffix=".pt", dir=path.parent
    )
    os.close(fd)
    try:
        torch.save(artifact, tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def metrics(labels, probabilities):
    labels = np.asarray(labels, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    if p.shape != (len(labels), 3) or not len(labels) or not np.isfinite(p).all():
        raise ImageError("Invalid three-class evaluation arrays.")
    predicted = p.argmax(axis=1)
    cm = np.zeros((3, 3), dtype=int)
    for a, b in zip(labels, predicted):
        cm[a, b] += 1
    per_class = {}
    recalls = []
    f1s = []
    for i, name in enumerate(CLASSES):
        tp = int(cm[i, i])
        support = int(cm[i].sum())
        precision = tp / int(cm[:, i].sum()) if cm[:, i].sum() else 0.0
        recall = tp / support if support else 0.0
        f1 = (
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        )
        rates = binary_metrics((labels == i).astype(int), p[:, i])
        negatives = len(labels) - support
        per_class[name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
            "roc_auc": rates["roc_auc"],
            "false_positive_rate": (
                (int(cm[:, i].sum()) - tp) / negatives if negatives else None
            ),
            "false_negative_rate": (support - tp) / support if support else None,
        }
        recalls.append(recall)
        f1s.append(f1)
    return {
        "count": len(labels),
        "accuracy": float((predicted == labels).mean()),
        "balanced_accuracy": float(np.mean(recalls)),
        "macro_f1": float(np.mean(f1s)),
        "log_loss": float(
            -np.log(np.maximum(p[np.arange(len(labels)), labels], 1e-12)).mean()
        ),
        "confusion_matrix": cm.tolist(),
        "confusion_order": list(CLASSES),
        "per_class": per_class,
    }


def score(model, loader):
    model.eval()
    probabilities = []
    labels = []
    ids = []
    with torch.no_grad():
        for images, target, sample_ids in loader:
            probabilities.extend(model(images).softmax(1).tolist())
            labels.extend(target.tolist())
            ids.extend(sample_ids)
    return metrics(labels, probabilities), {
        "sample_ids": ids,
        "labels": labels,
        "probabilities": probabilities,
    }


class FrozenFeatures(Dataset):
    """Small in-memory float32 feature bank with labels and sample IDs."""

    def __init__(self, model, dataset, config):
        self.rows = dataset.rows
        self.features, self.labels, self.ids = [], [], []
        model.features.eval()
        with torch.no_grad():
            for images, labels, ids in DataLoader(
                dataset, batch_size=config.batch_size, num_workers=config.workers
            ):
                vectors = model.avgpool(model.features(images)).flatten(1)
                self.features.append(vectors)
                self.labels.append(labels)
                self.ids.extend(ids)
        self.features = torch.cat(self.features)
        self.labels = torch.cat(self.labels)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        return self.features[index], self.labels[index], self.ids[index]


def authorize(manifest, software_test):
    if manifest["provenance"]["kind"] == "software_fixture" and not software_test:
        raise ImageError("Fixture training/evaluation needs explicit --software-test.")


def train(
    manifest_path,
    output,
    config=None,
    resume=None,
    software_test=False,
    image_root=None,
):
    started = time.monotonic()
    c = TrainConfig.load(config)
    configure(c)
    m = load_manifest(manifest_path, image_root=image_root)
    authorize(m, software_test)
    out = Path(output)
    if out.exists():
        raise ImageError(
            "Training output exists; use a fresh run directory, including for resume."
        )
    history = []
    best = math.inf
    bad_epochs = 0
    start = 0
    best_state = None
    if resume:
        model, previous = load_checkpoint(resume, allow_fixture=software_test)
        if (
            previous["bundle_id"] != m["bundle_id"]
            or previous["preprocessing"] != m["preprocessing"]
        ):
            raise ImageError(
                "Resume requires the identical frozen dataset and preprocessing."
            )
        old = previous["training_config"]
        old = {"cache_features": False, "fine_tune_last_block": False, **old}
        if not c.compatible_resume(asdict(c), old):
            raise ImageError(
                "Resume config must match the original except the total epochs target."
            )
        if not all(
            k in previous
            for k in (
                "optimizer_state",
                "rng_state",
                "best_state_dict",
                "history",
                "bad_epochs",
                "best_loss",
            )
        ):
            raise ImageError(
                "Resume requires a last.pt checkpoint with complete optimizer state."
            )
        start = previous["epoch"]
        history = previous["history"]
        best = previous["best_loss"]
        bad_epochs = previous["bad_epochs"]
        best_state = previous["best_state_dict"]
        if c.epochs <= start:
            raise ImageError("Resume epochs must exceed the completed epoch.")
        torch.set_rng_state(previous["rng_state"])
    else:
        model = build_model(c.initialization, c.freeze_backbone, c.fine_tune_last_block)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=c.learning_rate,
        weight_decay=c.weight_decay,
    )
    if resume:
        optimizer.load_state_dict(previous["optimizer_state"])
    training = ImageDataset(m, "train")
    c.check_sample_count(len(training))
    validation_images = ImageDataset(m, "validation")
    validation = DataLoader(
        validation_images, batch_size=c.batch_size, num_workers=c.workers
    )
    # A 1,280-element float32 vector takes about 5 KB per sample.
    if c.cache_features:
        if len(training) + len(validation_images) > 5000:
            raise ImageError("Frozen-feature caching supports at most 5,000 images.")
        training = FrozenFeatures(model, training, c)
        validation = DataLoader(
            FrozenFeatures(model, validation_images, c), batch_size=c.batch_size
        )
    train_forward = model.classifier if c.cache_features else model
    out.mkdir(parents=True)
    (out / "checkpoints").mkdir()
    write_json(
        out / "config.json",
        {
            "training": asdict(c),
            "preprocessing": m["preprocessing"],
            "bundle_id": m["bundle_id"],
            "manifest_path": str(Path(manifest_path).resolve()),
            "image_root": m["image_root"],
            "provenance": m["provenance"],
            "environment": {
                "python": platform.python_version(),
                "torch": str(torch.__version__),
            },
            "resume": str(resume) if resume else None,
        },
    )
    last_state = None
    for epoch in range(start + 1, c.epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        if c.freeze_backbone:
            model.features.eval()  # Preserve pretrained BN statistics.
        loader = DataLoader(
            training,
            batch_size=c.batch_size,
            shuffle=True,
            num_workers=0 if c.cache_features else c.workers,
            generator=torch.Generator().manual_seed(c.seed + epoch),
        )
        losses = []
        for images, target, _ in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(train_forward(images), target)
            if not torch.isfinite(loss):
                raise ImageError(
                    "Nonfinite training loss; no successful checkpoint claimed."
                )
            loss.backward()
            optimizer.step()
            losses.extend([loss.item()] * len(target))
        validation_metrics, _ = score(train_forward, validation)
        value = validation_metrics["log_loss"]
        improved = value < best - 1e-8
        if improved:
            best = value
            bad_epochs = 0
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
        else:
            bad_epochs += 1
        record = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "validation_loss": value,
            "validation_accuracy": validation_metrics["accuracy"],
            "validation_macro_f1": validation_metrics["macro_f1"],
            "elapsed_seconds": time.perf_counter() - epoch_start,
        }
        history.append(record)
        artifact = {
            "format_version": 1,
            "architecture": ARCHITECTURE,
            "classes": list(CLASSES),
            "kind": m["provenance"]["kind"],
            "state_dict": model.state_dict(),
            "training_completed": True,
            "epoch": epoch,
            "bundle_id": m["bundle_id"],
            "training_config": asdict(c),
            "preprocessing": m["preprocessing"],
            "initialization": c.initialization,
            "validation_metrics": validation_metrics,
            "limitations": LIMITATION,
            "validation_status": "limited_pilot",
            "training_counts": dict(Counter(r["label"] for r in training.rows)),
            "provenance": m["provenance"],
        }
        if improved:
            save_checkpoint(out / "checkpoints/best.pt", artifact)
        last_state = {
            **artifact,
            "optimizer_state": optimizer.state_dict(),
            "rng_state": torch.get_rng_state(),
            "best_state_dict": best_state,
            "history": history,
            "bad_epochs": bad_epochs,
            "best_loss": best,
        }
        if epoch % c.checkpoint_every == 0:
            save_checkpoint(out / "checkpoints/last.pt", last_state)
        with (out / "history.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
        write_json(out / "history.json", history)
        print(json.dumps(record), flush=True)
        if bad_epochs >= c.patience or c.expired(started):
            break
    save_checkpoint(out / "checkpoints/last.pt", last_state)
    if not (out / "checkpoints/best.pt").exists():
        # A resumed run may never improve; preserve the previous selection exactly.
        model.load_state_dict(best_state)
        best_metrics, _ = score(train_forward, validation)
        best_artifact = {
            **artifact,
            "state_dict": best_state,
            "validation_metrics": best_metrics,
            "epoch": min(history, key=lambda x: x["validation_loss"])["epoch"],
        }
        save_checkpoint(out / "checkpoints/best.pt", best_artifact)
    selected, artifact = load_checkpoint(
        out / "checkpoints/best.pt", allow_fixture=software_test
    )
    actual, _ = score(
        selected,
        DataLoader(validation_images, batch_size=c.batch_size, num_workers=c.workers),
    )
    write_json(out / "validation_metrics.json", actual)
    summary = {
        "status": "trained_limited_pilot",
        "architecture": ARCHITECTURE,
        "kind": m["provenance"]["kind"],
        "best_epoch": artifact["epoch"],
        "epochs_completed": history[-1]["epoch"],
        "validation_metrics": actual,
        "test_used_for_selection": False,
        "elapsed_seconds": time.monotonic() - started,
        "training_stop": (
            "time_budget"
            if c.expired(started)
            else "early_stopping" if bad_epochs >= c.patience else "epochs"
        ),
        "process_peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / 1024,
        "checkpoint": str((out / "checkpoints/best.pt").resolve()),
        "limitations": LIMITATION,
    }
    # The legacy video registry discovers summary.json recursively. Keep this
    # independent image run format out of that registry without changing video code.
    write_json(out / "image_summary.json", summary)
    return summary


def evaluate(
    manifest_path,
    checkpoint,
    output,
    split="test",
    software_test=False,
    image_root=None,
):
    if split not in ("validation", "test"):
        raise ImageError("Evaluation split must be validation or test.")
    m = load_manifest(manifest_path, image_root=image_root)
    authorize(m, software_test)
    model, artifact = load_checkpoint(checkpoint, allow_fixture=software_test)
    if (
        m["bundle_id"] != artifact["bundle_id"]
        or m["preprocessing"] != artifact["preprocessing"]
    ):
        raise ImageError(
            "Evaluation requires the frozen training bundle and preprocessing."
        )
    torch.set_num_threads(artifact["training_config"]["threads"])
    out = Path(output)
    if out.exists():
        raise ImageError("Evaluation output exists; choose a fresh directory.")
    started = time.monotonic()
    result, predictions = score(
        model,
        DataLoader(
            ImageDataset(m, split), batch_size=artifact["training_config"]["batch_size"]
        ),
    )
    elapsed = time.monotonic() - started
    out.mkdir(parents=True)
    write_json(
        out / "metrics.json",
        {
            "split": split,
            "metrics": result,
            "limitations": LIMITATION,
            "bundle_id": m["bundle_id"],
            "evaluation_seconds": elapsed,
            "mean_seconds_per_image": elapsed / result["count"],
            "checkpoint_bytes": Path(checkpoint).stat().st_size,
        },
    )
    write_json(out / "predictions.json", predictions)
    return result


def benchmark(
    manifest_path, output, steps=3, config=None, software_test=False, image_root=None
):
    c = TrainConfig.load(config)
    configure(c)
    m = load_manifest(manifest_path, image_root=image_root)
    authorize(m, software_test)
    if not 1 <= steps <= 10:
        raise ImageError("Benchmark steps must be 1–10.")
    if Path(output).exists():
        raise ImageError("Benchmark result path exists.")
    start = time.perf_counter()
    model = build_model(c.initialization, c.freeze_backbone, c.fine_tune_last_block)
    init_seconds = time.perf_counter() - start
    model.train()
    if c.freeze_backbone:
        model.features.eval()
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=c.learning_rate
    )
    times = []
    count = 0
    for images, target, _ in DataLoader(
        ImageDataset(m, "train"), batch_size=c.batch_size
    ):
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(model(images), target)
        loss.backward()
        optimizer.step()
        times.append(time.perf_counter() - start)
        count += len(target)
        if len(times) >= steps:
            break
    result = {
        "steps": len(times),
        "images": count,
        "initialization_seconds": init_seconds,
        "step_seconds": times,
        "images_per_second": count / sum(times),
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "threads": c.threads,
        "batch_size": c.batch_size,
        "note": "Actual optimization steps; benchmark weights discarded, not a detector checkpoint.",
    }
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    write_json(output, result)
    return result
