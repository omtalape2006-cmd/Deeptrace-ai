"""EfficientNet-B0 with an explicit initialization policy and three-logit head."""

from pathlib import Path
import pickle
import torch
from torch import nn
from .preprocessing import ImageError

ARCHITECTURE = "image_efficientnet_b0_v1"


def build_model(
    initialization="imagenet", freeze_backbone=True, fine_tune_last_block=False
):
    try:
        from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
    except (ImportError, RuntimeError) as error:
        raise ImageError(
            "Install the CPU torchvision build matching Torch; see requirements-image.txt."
        ) from error
    if initialization not in ("imagenet", "random_explicit"):
        raise ImageError("Initialization must be imagenet or random_explicit.")
    weights = (
        EfficientNet_B0_Weights.IMAGENET1K_V1 if initialization == "imagenet" else None
    )
    try:
        model = efficientnet_b0(weights=weights)
    except Exception as error:
        raise ImageError(
            "ImageNet initialization failed. Restore network/cached weights, or explicitly choose random_explicit in the training config. No pretrained claim or silent fallback is permitted."
        ) from error
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 3)
    if freeze_backbone:
        model.features.requires_grad_(False)
        if fine_tune_last_block:
            model.features[-1].requires_grad_(True)
    return model


def load_checkpoint(path, allow_fixture=False):
    from .preprocessing import CLASSES, Preprocessing

    p = Path(path)
    if not p.is_file():
        raise ImageError(
            "No trained image checkpoint is available. Train using the documented image CLI."
        )
    if p.stat().st_size > 150 * 1024 * 1024:
        raise ImageError("Image checkpoint exceeds the supported size limit.")
    try:
        checkpoint = torch.load(p, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, dict):
            raise ImageError("Expected an image checkpoint dictionary.")
        if (
            checkpoint.get("architecture") != ARCHITECTURE
            or checkpoint.get("format_version") != 1
            or checkpoint.get("classes") != list(CLASSES)
        ):
            raise ImageError(
                "Incompatible image checkpoint architecture or class mapping."
            )
        if (
            checkpoint.get("training_completed") is not True
            or checkpoint.get("epoch", 0) < 1
        ):
            raise ImageError("Checkpoint has not completed a training epoch.")
        if checkpoint.get("kind") not in ("research", "software_fixture"):
            raise ImageError("Unknown checkpoint provenance kind.")
        if checkpoint["kind"] == "software_fixture" and not allow_fixture:
            raise ImageError(
                "Fixture checkpoint is for explicit software verification only, not image detection."
            )
        Preprocessing(**checkpoint["preprocessing"]).validate()
        config = checkpoint["training_config"]
        model = build_model(
            "random_explicit",
            config["freeze_backbone"],
            config.get("fine_tune_last_block", False),
        )
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        model.eval()
        return model, checkpoint
    except (
        OSError,
        RuntimeError,
        KeyError,
        TypeError,
        EOFError,
        pickle.UnpicklingError,
    ) as e:
        raise ImageError(f"Cannot load compatible image checkpoint: {e}") from e
