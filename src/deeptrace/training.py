"""Minimal baseline training, validation selection, safe checkpointing and inference."""

from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
import csv
import json
import logging
import math
import os
import platform
import pickle
import random
import resource
import tempfile
import time

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .common import atomic_json, digest_json, fresh_directory, write_csv
from .data.dataset import VideoDataset
from .data.manifest import load_bundle
from .metrics import binary_metrics, select_binary_threshold
from .models import ARCHITECTURES, build_model
from .models.transfer_video import TransferVideoCNN
from .pipeline import Config, PipelineError, file_hash
from .resources import TrainingBudget

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainConfig(TrainingBudget):
    epochs: int = 3
    batch_size: int = 2
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    patience: int = 3
    seed: int = 42
    threads: int = 2
    class_weight: bool = True
    device: str = "cpu"
    threshold: float = 0.5
    architecture: str = "frame_cnn_v1"
    selection: str = "loss"
    augment: bool = False
    cache_budget_mb: int = 0

    @classmethod
    def load(cls, path=None):
        config = cls(**(json.loads(Path(path).read_text()) if path else {}))
        config.validate_budget()
        if (
            config.selection not in ("loss", "balanced")
            or type(config.augment) is not bool
        ):
            raise PipelineError(
                "invalid_config",
                "Choose loss or balanced selection and a boolean augment flag",
            )
        if (
            type(config.cache_budget_mb) is not int
            or not 0 <= config.cache_budget_mb <= 1024
        ):
            raise PipelineError(
                "invalid_config", "cache_budget_mb must be an integer from 0 to 1024"
            )
        for name in ("epochs", "batch_size", "patience", "threads"):
            if type(getattr(config, name)) is not int or getattr(config, name) <= 0:
                raise PipelineError(
                    "invalid_config", f"{name} must be a positive integer"
                )
        if type(config.seed) is not int or type(config.class_weight) is not bool:
            raise PipelineError(
                "invalid_config", "seed must be integer; class_weight must be boolean"
            )
        for name in ("learning_rate", "weight_decay", "threshold"):
            value = getattr(config, name)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise PipelineError("invalid_config", f"{name} must be finite")
        if config.architecture == "transfer_video_cnn_v1" and config.augment:
            raise PipelineError(
                "invalid_config",
                "Disable pixel augmentation when caching fixed transfer features",
            )
        if config.architecture not in ARCHITECTURES:
            raise PipelineError(
                "invalid_config", f"architecture must be one of {sorted(ARCHITECTURES)}"
            )
        if (
            config.learning_rate <= 0
            or config.weight_decay < 0
            or not 0 < config.threshold < 1
            or config.device not in ("cpu", "cuda")
        ):
            raise PipelineError(
                "invalid_config",
                "Invalid learning rate, weight decay, threshold or device",
            )
        return config


def environment():
    return {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_build": torch.version.cuda,
    }


def configure(config):
    if config.device == "cuda" and not torch.cuda.is_available():
        raise PipelineError("cuda_unavailable", "CUDA unavailable; select device=cpu")
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.set_num_threads(config.threads)
    torch.use_deterministic_algorithms(True)


def source_fingerprint():
    root = Path(__file__).parent
    return digest_json(
        {
            str(path.relative_to(root)): file_hash(path)
            for path in sorted(root.rglob("*.py"))
        }
    )


def authorize_kind(kind, software_test):
    if kind == "synthetic_software_test" and not software_test:
        raise PipelineError(
            "research_data_unavailable",
            "Synthetic fixtures cannot produce research training/evaluation/predictions; use software-check for software verification",
        )
    if kind not in ("research", "synthetic_software_test"):
        raise PipelineError("invalid_artifact", "Unknown data/checkpoint kind")


def atomic_checkpoint(path, value):
    path = Path(path)
    handle, temporary = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    os.close(handle)
    try:
        torch.save(value, temporary)
        with open(temporary, "rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def load_checkpoint(path, software_test=False):
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if (
            checkpoint.get("format_version") != 1
            or checkpoint.get("architecture") not in ARCHITECTURES
            or checkpoint.get("training_completed") is not True
        ):
            raise PipelineError(
                "invalid_checkpoint",
                "Expected a completed training checkpoint of a known architecture",
            )
        authorize_kind(checkpoint.get("kind"), software_test)
        if checkpoint["label_mapping"] != (
            {"real": 0, "fake": 1}
            if checkpoint["kind"] == "research"
            else {"fixture_control": 0, "fixture_modified": 1}
        ):
            raise PipelineError(
                "invalid_checkpoint",
                "Checkpoint label mapping does not match provenance",
            )
        Config(**checkpoint["preprocessing"]).validate()
        model = build_model(checkpoint["architecture"])
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        model.eval()
        return model, checkpoint
    except PipelineError:
        raise
    except (
        KeyError,
        ValueError,
        RuntimeError,
        TypeError,
        IndexError,
        AttributeError,
        pickle.UnpicklingError,
        EOFError,
    ) as error:
        raise PipelineError(
            "invalid_checkpoint", f"Cannot load compatible trained checkpoint: {error}"
        )


def score_loader(model, loader, device, criterion, threshold):
    rows = []
    total_loss = 0.0
    for frames, mask, targets, ids in loader:
        with torch.no_grad():
            logits = model(frames.to(device), mask.to(device))
            loss = criterion(logits, targets.to(device).float())
            scores = torch.sigmoid(logits).cpu().tolist()
        total_loss += float(loss) * len(ids)
        for identity, label, score in zip(ids, targets.tolist(), scores):
            rows.append(
                {
                    "video_id": identity,
                    "label": int(label),
                    "score": float(score),
                    "decision": int(score >= threshold),
                }
            )
    metrics = binary_metrics(
        [r["label"] for r in rows], [r["score"] for r in rows], threshold
    )
    metrics["loss"] = total_loss / max(len(rows), 1)
    return rows, metrics


def history_svg(history):
    width, height = 720, 260
    xs = [40 + i * (640 / max(len(history) - 1, 1)) for i in range(len(history))]
    losses = [row["train_loss"] for row in history] + [
        row["validation_loss"] for row in history
    ]
    lowest, highest = min(losses), max(losses)
    span = max(highest - lowest, 1e-6)

    def coords(name):
        return " ".join(
            f"{x:.1f},{220 - ((row[name]-lowest)/span)*180:.1f}"
            for x, row in zip(xs, history)
        )

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">'
        f'<rect width="100%" height="100%" fill="#ffffff"/>'
        f'<polyline fill="none" stroke="#2563eb" stroke-width="2" points="{coords("train_loss")}"/>'
        f'<polyline fill="none" stroke="#dc2626" stroke-width="2" points="{coords("validation_loss")}"/>'
        f'<text x="40" y="245" fill="#2563eb" font-size="12">Train loss</text>'
        f'<text x="140" y="245" fill="#dc2626" font-size="12">Validation loss</text>'
        f"</svg>"
    )


def train_baseline(
    dataset, output, train_config=None, software_test=False, resume=None
):
    start = time.monotonic()
    config = TrainConfig.load(train_config)
    configure(config)
    bundle, splits, data_config = load_bundle(dataset)
    authorize_kind(bundle["kind"], software_test)
    counts = {
        label: sum(row["label"] == str(label) for row in splits["train"])
        for label in (0, 1)
    }
    if not all(counts.values()):
        raise PipelineError(
            "single_class_training", "Training requires both annotated classes"
        )
    config.check_sample_count(len(splits["train"]))
    first_epoch, best, stale, history, checkpoint = 1, float("inf"), 0, [], None
    resume_state = None
    if resume:
        model, resume_state = load_checkpoint(resume, software_test)
        if resume_state["bundle_id"] != bundle["bundle_id"]:
            raise PipelineError(
                "dataset_mismatch", "Resume requires the frozen training bundle"
            )
        previous_config = {
            "selection": "loss",
            "augment": False,
            "cache_budget_mb": 0,
            **resume_state["training_config"],
        }
        if not config.compatible_resume(asdict(config), previous_config):
            raise PipelineError(
                "invalid_config", "Resume requires the original training settings"
            )
        if "optimizer_state" not in resume_state:
            raise PipelineError(
                "invalid_checkpoint", "Resume requires a last.pt checkpoint"
            )
        first_epoch = resume_state["epoch"] + 1
        if first_epoch > config.epochs:
            raise PipelineError(
                "invalid_config", "Resume epochs must exceed the completed epoch"
            )
        history = resume_state["history"]
        best, stale = resume_state["best_loss"], resume_state["stale"]
        checkpoint = resume_state["best_checkpoint"]
    else:
        model = build_model(config.architecture)
        if isinstance(model, TransferVideoCNN):
            model.initialize_pretrained()
    out = fresh_directory(output)
    (out / "checkpoints").mkdir()
    if checkpoint is not None:
        atomic_checkpoint(out / "checkpoints/best.pt", checkpoint)
    datasets = {
        split: VideoDataset(dataset, splits[split], data_config["preprocessing"])
        for split in ("train", "validation")
    }
    if config.selection == "balanced" and {
        row["label"] for row in splits["validation"]
    } != {"0", "1"}:
        raise PipelineError(
            "single_class_validation",
            "Balanced selection requires both validation classes",
        )
    policy = data_config["preprocessing"]
    tensor_bytes = policy["frame_count"] * 3 * policy["image_size"] ** 2 * 4
    if isinstance(model, TransferVideoCNN):
        with torch.no_grad():
            datasets = {
                split: [
                    (
                        model.encode_batch(frames[None], mask[None])[0],
                        mask,
                        label,
                        sample_id,
                    )
                    for frames, mask, label, sample_id in data
                ]
                for split, data in datasets.items()
            }
    elif (
        sum(map(len, datasets.values())) * tensor_bytes
        <= config.cache_budget_mb * 1024**2
    ):
        datasets = {split: list(data) for split, data in datasets.items()}
    generator = torch.Generator()
    loaders = {
        split: DataLoader(
            data,
            batch_size=config.batch_size,
            shuffle=split == "train",
            num_workers=config.workers,
            generator=generator,
        )
        for split, data in datasets.items()
    }
    model.to(config.device)
    weight = counts[0] / counts[1] if config.class_weight else 1.0
    train_loss = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(weight, device=config.device)
    )
    validation_loss = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    if resume_state is not None:
        optimizer.load_state_dict(resume_state["optimizer_state"])
        torch.set_rng_state(resume_state["rng_state"])
        if config.device == "cuda":
            torch.cuda.set_rng_state_all(resume_state["cuda_rng_state"])
    atomic_json(
        out / "config.json",
        {
            "kind": bundle["kind"],
            "bundle_id": bundle["bundle_id"],
            "dataset_config": data_config,
            "training_config": asdict(config),
            "environment": environment(),
            "source_fingerprint": source_fingerprint(),
            "train_class_counts": counts,
            "pos_weight": weight,
            "resumed_from": str(resume) if resume else None,
        },
    )
    last_state = None
    timed_out = False
    for epoch in range(first_epoch, config.epochs + 1):
        generator.manual_seed(config.seed + epoch)
        model.train()
        total_train = 0.0
        seen = 0
        for frames, mask, targets, ids in loaders["train"]:
            if config.expired(start) and (
                last_state is not None or resume_state is not None
            ):
                timed_out = True
                break
            optimizer.zero_grad(set_to_none=True)
            frames = frames.to(config.device)
            if config.augment:
                if torch.rand(()).item() < 0.5:
                    frames = frames.flip(-1)
                scale = torch.empty(
                    (len(frames), 1, 1, 1, 1), device=frames.device
                ).uniform_(0.85, 1.15)
                frames = (frames * scale).clamp_(0, 1)
            loss = train_loss(
                model(frames, mask.to(config.device)), targets.to(config.device).float()
            )
            if not torch.isfinite(loss):
                raise PipelineError("nonfinite_training", "Nonfinite training loss")
            loss.backward()
            optimizer.step()
            total_train += loss.detach().item() * len(ids)
            seen += len(ids)
        if timed_out:
            break
        model.eval()
        records, validation = score_loader(
            model,
            loaders["validation"],
            config.device,
            validation_loss,
            config.threshold,
        )
        decision_metrics = validation
        priority = (-validation["loss"],)
        if config.selection == "balanced":
            decision_metrics = select_binary_threshold(
                [record["label"] for record in records],
                [record["score"] for record in records],
            )
            priority = (
                decision_metrics["balanced_accuracy"],
                decision_metrics["roc_auc"],
                decision_metrics["recall"],
                -validation["loss"],
            )
        previous_priority = (
            tuple(checkpoint.get("selection_priority", [-best]))
            if checkpoint
            else (-float("inf"),)
        )
        row = {
            "epoch": epoch,
            "train_loss": total_train / max(seen, 1),
            "validation_loss": validation["loss"],
            "validation_f1": decision_metrics["f1"],
            "validation_balanced_accuracy": decision_metrics["balanced_accuracy"],
            "validation_fake_recall": decision_metrics["recall"],
            "validation_threshold": decision_metrics["threshold"],
        }
        history.append(row)
        LOG.info(
            "Epoch %s train_loss=%.6f validation_loss=%.6f",
            epoch,
            row["train_loss"],
            row["validation_loss"],
        )
        if priority > previous_priority:
            best = validation["loss"]
            stale = 0
            checkpoint = {
                "format_version": 1,
                "architecture": config.architecture,
                "kind": bundle["kind"],
                "training_completed": True,
                "bundle_id": bundle["bundle_id"],
                "epoch": epoch,
                "threshold": decision_metrics["threshold"],
                "selection_priority": priority,
                "label_mapping": (
                    {"real": 0, "fake": 1}
                    if bundle["kind"] == "research"
                    else {"fixture_control": 0, "fixture_modified": 1}
                ),
                "preprocessing": data_config["preprocessing"],
                "training_config": asdict(config),
                "state_dict": model.state_dict(),
            }
            checkpoint["state_dict"] = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            atomic_checkpoint(out / "checkpoints/best.pt", checkpoint)
        else:
            stale += 1
        write_csv(out / "history.csv", history, list(row))
        last_state = {
            **checkpoint,
            "epoch": epoch,
            "state_dict": {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            },
            "optimizer_state": deepcopy(optimizer.state_dict()),
            "rng_state": torch.get_rng_state(),
            "cuda_rng_state": (
                torch.cuda.get_rng_state_all() if config.device == "cuda" else []
            ),
            "history": list(history),
            "best_loss": best,
            "stale": stale,
            "best_checkpoint": checkpoint,
        }
        if epoch % config.checkpoint_every == 0:
            atomic_checkpoint(out / "checkpoints/last.pt", last_state)
        if stale >= config.patience or config.expired(start):
            break
    atomic_checkpoint(out / "checkpoints/last.pt", last_state or resume_state)
    (out / "training_curves.svg").write_text(history_svg(history))
    selected, artifact = load_checkpoint(out / "checkpoints/best.pt", software_test)
    records, metrics = score_loader(
        selected, loaders["validation"], "cpu", validation_loss, artifact["threshold"]
    )
    write_csv(
        out / "validation_predictions.csv",
        records,
        ["video_id", "label", "score", "decision"],
    )
    atomic_json(out / "validation_metrics.json", metrics)
    summary = {
        "status": "trained",
        "kind": bundle["kind"],
        "architecture": config.architecture,
        "epochs_run": len(history),
        "training_stop": (
            "time_budget"
            if config.expired(start)
            else "early_stopping" if stale >= config.patience else "epochs"
        ),
        "process_peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / 1024,
        "checkpoint": str((out / "checkpoints/best.pt").resolve()),
        "checkpoint_sha256": file_hash(out / "checkpoints/best.pt"),
        "elapsed_s": round(time.monotonic() - start, 3),
        "test_used_for_selection": False,
    }
    atomic_json(out / "summary.json", summary)
    return summary


def evaluate_baseline(
    dataset, checkpoint_path, output, split="validation", software_test=False
):
    if split not in ("validation", "test"):
        raise PipelineError(
            "invalid_split", "Evaluation accepts validation or test only"
        )
    bundle, splits, data_config = load_bundle(dataset)
    model, checkpoint = load_checkpoint(checkpoint_path, software_test)
    if (
        bundle["bundle_id"] != checkpoint["bundle_id"]
        or bundle["kind"] != checkpoint["kind"]
    ):
        raise PipelineError(
            "dataset_mismatch",
            "Evaluation must use the frozen training bundle; external evaluation is later work",
        )
    torch.set_num_threads(checkpoint["training_config"]["threads"])
    data = VideoDataset(dataset, splits[split], data_config["preprocessing"])
    loader = DataLoader(
        data, batch_size=checkpoint["training_config"]["batch_size"], shuffle=False
    )
    evaluation_started = time.monotonic()
    rows, metrics = score_loader(
        model, loader, "cpu", nn.BCEWithLogitsLoss(), checkpoint["threshold"]
    )
    evaluation_seconds = time.monotonic() - evaluation_started
    out = fresh_directory(output)
    write_csv(out / "predictions.csv", rows, ["video_id", "label", "score", "decision"])
    result = {
        "status": "evaluated",
        "kind": checkpoint["kind"],
        "architecture": checkpoint.get("architecture", "frame_cnn_v1"),
        "split": split,
        "bundle_id": bundle["bundle_id"],
        "checkpoint_sha256": file_hash(checkpoint_path),
        "seed": checkpoint["training_config"]["seed"],
        "metrics": metrics,
        "evaluation_seconds": evaluation_seconds,
        "mean_seconds_per_video": evaluation_seconds / len(rows),
        "checkpoint_bytes": Path(checkpoint_path).stat().st_size,
        "false_positives": [
            r["video_id"] for r in rows if r["label"] == 0 and r["decision"] == 1
        ],
        "false_negatives": [
            r["video_id"] for r in rows if r["label"] == 1 and r["decision"] == 0
        ],
        "limitation": (
            "Software-fixture metrics are not deepfake research findings"
            if checkpoint["kind"] != "research"
            else "Subset results do not establish real-world generalization"
        ),
    }
    atomic_json(out / "metrics.json", result)
    (out / "report.md").write_text(
        "# Baseline evaluation\n\n"
        + result["limitation"]
        + "\n\n```json\n"
        + json.dumps(result, indent=2)
        + "\n```\n"
    )
    return result


def predict_video(video, checkpoint_path, output, software_test=False, explain=True):
    """Compatibility entry point for existing integrations."""
    from .inference import predict_video as predict

    return predict(video, checkpoint_path, output, software_test, explain)
