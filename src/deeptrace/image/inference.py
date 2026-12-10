"""Checkpoint-exact prediction and Grad-CAM over the displayed model crop."""

from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import torch

from .data import sha256, write_json
from .model import load_checkpoint
from .preprocessing import CLASSES, Preprocessing, ImageError, preprocess
from .training import LIMITATION


def grad_cam(model, tensor, target=None):
    model.eval()
    activations = []
    handle = model.features[-1].register_forward_hook(
        lambda module, args, output: activations.append(output)
    )
    try:
        with torch.enable_grad():
            x = tensor.detach().unsqueeze(0).requires_grad_(True)
            logits = model(x)
            index = int(logits.argmax(1).item()) if target is None else target
            if type(index) is not int or not 0 <= index < 3:
                raise ImageError("Grad-CAM class must be 0, 1 or 2.")
            feature = activations[0]
            gradient = torch.autograd.grad(logits[0, index], feature)[0]
            cam = (gradient.mean(dim=(2, 3), keepdim=True) * feature).sum(1).relu()
            cam = torch.nn.functional.interpolate(
                cam.unsqueeze(1),
                size=tensor.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )[0, 0]
            cam = cam.detach().cpu().numpy()
            maximum = float(cam.max())
            if maximum > 0:
                cam = cam / maximum
            return cam, logits.detach()[0].softmax(0).cpu().numpy(), index
    finally:
        handle.remove()


def predict(source, checkpoint, output=None, explain=True, allow_fixture=False):
    model, artifact = load_checkpoint(checkpoint, allow_fixture=allow_fixture)
    torch.set_num_threads(artifact["training_config"]["threads"])
    tensor, original, view = preprocess(
        source, Preprocessing(**artifact["preprocessing"])
    )
    visuals = {"original": original, "model_view": view}
    if explain:
        cam, probabilities, index = grad_cam(model, tensor)
        heatmap = Image.fromarray(
            cv2.cvtColor(
                cv2.applyColorMap(np.uint8(cam * 255), cv2.COLORMAP_JET),
                cv2.COLOR_BGR2RGB,
            )
        )
        visuals.update(heatmap=heatmap, overlay=Image.blend(view, heatmap, 0.4))
    else:
        with torch.no_grad():
            probabilities = model(tensor.unsqueeze(0))[0].softmax(0).numpy()
        index = int(np.argmax(probabilities))
    if not np.isfinite(probabilities).all() or probabilities.shape != (3,):
        raise ImageError("Model returned invalid class probabilities.")
    result = {
        "predicted_class": CLASSES[index],
        "confidence": float(probabilities[index]),
        "probabilities": {
            name: float(probabilities[i]) for i, name in enumerate(CLASSES)
        },
        "checkpoint_sha256": sha256(checkpoint),
        "architecture": artifact["architecture"],
        "trained_epoch": artifact["epoch"],
        "warning": (
            LIMITATION
            if artifact["kind"] == "research"
            else "SOFTWARE FIXTURE ONLY. " + LIMITATION
        ),
        "gradcam": (
            {
                "target": CLASSES[index],
                "note": "Attention for the center-cropped model input; not proof of manipulation location or cause. Black maps can occur when positive gradients provide no signal.",
            }
            if explain
            else None
        ),
    }
    if output:
        out = Path(output)
        if out.exists():
            raise ImageError("Prediction output exists; choose a fresh directory.")
        out.mkdir(parents=True)
        for name, img in visuals.items():
            img.save(out / (name + ".png"))
        write_json(out / "prediction.json", result)
    return result, visuals
