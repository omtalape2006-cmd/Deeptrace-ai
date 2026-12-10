"""Small CNN baseline, not the paper's Dense-Swish-CNN or temporal model."""

import torch
from torch import nn


class FrameCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 8, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(8, 16, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Linear(32, 1)

    @property
    def cam_layer(self):
        return self.encoder[5]  # last ReLU feature map (Grad-CAM target)

    def frame_logits(self, frames, mask):
        if (
            frames.ndim != 5
            or frames.shape[2] != 3
            or mask.shape != frames.shape[:2]
            or mask.dtype != torch.bool
        ):
            raise ValueError("Expected frames [B,T,3,H,W] and boolean mask [B,T]")
        lengths = mask.sum(1)
        if torch.any(lengths == 0):
            raise ValueError("Each video requires at least one valid frame")
        features = self.encoder(frames[mask]).flatten(1)
        return self.head(features).squeeze(1)

    def aggregate(self, frame_logits, mask):
        lengths = mask.sum(1)
        owners = torch.arange(mask.shape[0], device=mask.device)[:, None].expand_as(
            mask
        )[mask]
        return (
            torch.zeros(
                mask.shape[0], device=mask.device, dtype=frame_logits.dtype
            ).index_add(0, owners, frame_logits)
            / lengths
        )

    def forward(self, frames, mask):
        return self.aggregate(self.frame_logits(frames, mask), mask)
