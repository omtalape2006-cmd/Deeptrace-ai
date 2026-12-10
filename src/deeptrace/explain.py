"""Grad-CAM explanations for DeepTrace models (CPU)."""

from pathlib import Path
import cv2
import numpy as np
import torch

from .common import atomic_json


def grad_cam(model, frames, mask):
    """frames [1,T,3,H,W], mask [1,T] bool -> (cams [n,H,W] in [0,1] per valid frame, logit, frame_importance [n]).
    Target: the video-level fake logit; layer: model.cam_layer. Weights are spatially averaged gradients.
    """
    if frames.shape[0] != 1:
        raise ValueError("Explain one video at a time")
    store = {}
    layer = model.cam_layer

    def hook(_, __, output):
        output.retain_grad()
        store["act"] = output

    handle = layer.register_forward_hook(hook)
    model.eval()
    try:
        model.zero_grad(set_to_none=True)
        logit = model(frames.clone(), mask)[0]
        logit.backward()
    finally:
        handle.remove()

    act, grad = store["act"].detach(), store["act"].grad.detach()
    # Average gradients spatially over height and width
    weights = grad.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * act).sum(1, keepdim=True))
    cam = torch.nn.functional.interpolate(
        cam, size=frames.shape[-2:], mode="bilinear", align_corners=False
    )[:, 0]
    peak = cam.flatten(1).max(1).values.clamp_min(1e-12)
    importance = (weights * act).sum((1, 2, 3)).abs()
    importance = (importance / importance.max().clamp_min(1e-12)).cpu().numpy()
    return (
        (cam / peak[:, None, None]).cpu().numpy(),
        float(logit.detach().cpu()),
        importance,
    )


def overlay(frame_chw, cam, alpha=0.45):
    """Alpha-blend raw RGB frame [3, H, W] in [0, 1] with Grad-CAM heatmap."""
    rgb = (np.clip(frame_chw.transpose(1, 2, 0), 0, 1) * 255).astype(np.uint8)
    heat = cv2.cvtColor(
        cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET),
        cv2.COLOR_BGR2RGB,
    )
    return cv2.addWeighted(rgb, 1 - alpha, heat, alpha, 0)


def explain_prepared(model, sequence_npz, out_dir, max_frames=8):
    """Write overlay PNGs + explanation.json for an already preprocessed sequence. Returns the metadata dict."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with np.load(sequence_npz, allow_pickle=False) as saved:
        frames = torch.from_numpy(saved["frames"]).unsqueeze(0)
        mask = torch.from_numpy(saved["mask"]).unsqueeze(0)
        indices = saved["frame_indices"].tolist()

    cams, logit, importance = grad_cam(model, frames, mask)
    valid = frames[0][mask[0]].numpy()
    pick = np.unique(
        np.linspace(0, len(valid) - 1, min(max_frames, len(valid))).round().astype(int)
    )
    records = []
    for i in pick:
        name = f"gradcam_{int(i):02d}.png"
        cv2.imwrite(
            str(out / name), cv2.cvtColor(overlay(valid[i], cams[i]), cv2.COLOR_RGB2BGR)
        )
        records.append(
            {
                "image": name,
                "valid_frame_position": int(i),
                "frame_index": int(indices[i]),
                "importance": float(importance[i]),
            }
        )
    meta = {
        "method": "Grad-CAM",
        "target": "video-level fake logit",
        "layer": type(model.cam_layer).__name__,
        "logit": logit,
        "frames": records,
        "caveat": "Heatmaps show where the model's gradient signal is concentrated; they are not proof of manipulation location.",
    }
    atomic_json(out / "explanation.json", meta)
    return meta
