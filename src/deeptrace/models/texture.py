"""A compact frame detector for local texture and image residuals."""

import torch
from torch import nn
from torch.nn import functional as F

from .baseline import FrameCNN


class TextureCNN(FrameCNN):
    def __init__(self):
        nn.Module.__init__(self)
        stages = []
        for channels_in, channels_out in ((6, 16), (16, 24), (24, 48)):
            stages.extend(
                (
                    nn.Conv2d(
                        channels_in, channels_out, 3, stride=2, padding=1, bias=False
                    ),
                    nn.GroupNorm(4, channels_out),
                    nn.SiLU(),
                )
            )
        self.encoder = nn.Sequential(*stages)
        self.head = nn.Sequential(
            nn.Linear(96, 32), nn.SiLU(), nn.Dropout(0.2), nn.Linear(32, 1)
        )

    @property
    def cam_layer(self):
        return self.encoder[-1]

    def frame_logits(self, frames, mask):
        if (
            frames.ndim != 5
            or frames.shape[2] != 3
            or mask.shape != frames.shape[:2]
            or mask.dtype != torch.bool
        ):
            raise ValueError("Expected frames [B,T,3,H,W] and boolean mask [B,T]")
        if not mask.any(dim=1).all():
            raise ValueError("Each video requires a valid frame")
        x = frames[mask]
        smooth = F.avg_pool2d(x, 5, stride=1, padding=2, count_include_pad=False)
        features = self.encoder(torch.cat((x - 0.5, 4 * (x - smooth)), dim=1))
        h, w = features.shape[-2:]
        # Reduce the contribution of padding and borders without losing CAM coordinates.
        center = features[:, :, h // 8 : h - h // 8, w // 8 : w - w // 8]
        pooled = torch.cat(
            (center.mean((2, 3)), center.std((2, 3), unbiased=False)), dim=1
        )
        return self.head(pooled).squeeze(1)
