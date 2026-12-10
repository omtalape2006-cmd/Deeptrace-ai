"""MesoNet deepfake detection models (Afchar et al., IEEE WIFS 2018).

Provides Meso4 architecture adapted for DeepTrace video processing:
- Evaluates per-frame facial manipulation cues
- Supports variable-length video sequences [B, T, 3, H, W] with boolean masks [B, T]
- Aggregates valid frame logits into a calibrated video-level logit
- Exposes .cam_layer for Grad-CAM explainability
"""

from typing import Optional
import torch
from torch import nn
import torch.nn.functional as F


class Meso4(nn.Module):
    """Meso4 deepfake detector network with 4 convolutional blocks and 2 fully-connected layers."""

    def __init__(self, num_classes: int = 2):
        super().__init__()
        self.num_classes = num_classes

        # Block 1: Conv(3, 8, 3x3) -> ReLU -> BatchNorm(8) -> MaxPool(2x2)
        self.conv1 = nn.Conv2d(3, 8, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(8)
        self.relu = nn.ReLU(inplace=True)
        self.leakyrelu = nn.LeakyReLU(0.1)

        # Block 2: Conv(8, 8, 5x5) -> ReLU -> BatchNorm(8) -> MaxPool(2x2)
        self.conv2 = nn.Conv2d(8, 8, 5, padding=2, bias=False)
        self.bn2 = nn.BatchNorm2d(16)

        # Block 3: Conv(8, 16, 5x5) -> ReLU -> BatchNorm(16) -> MaxPool(2x2)
        self.conv3 = nn.Conv2d(8, 16, 5, padding=2, bias=False)

        # Block 4: Conv(16, 16, 5x5) -> ReLU -> BatchNorm(16) -> MaxPool(4x4)
        self.conv4 = nn.Conv2d(16, 16, 5, padding=2, bias=False)

        self.maxpooling1 = nn.MaxPool2d(kernel_size=(2, 2))
        self.maxpooling2 = nn.MaxPool2d(kernel_size=(4, 4))

        self.dropout = nn.Dropout(0.5)
        # 16 channels * 8 * 8 spatial = 1024 features for 256x256 input
        self.fc1 = nn.Linear(16 * 8 * 8, 16)
        self.fc2 = nn.Linear(16, num_classes)

    @property
    def cam_layer(self) -> nn.Module:
        """Target layer for Grad-CAM activation mapping."""
        return self.conv4

    def forward_frames(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for [N, 3, H, W] face frames in [0, 1] range.

        Returns [N] fake logits where positive indicates fake.
        """
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError(f"Expected frame tensor [N, 3, H, W], got shape {x.shape}")

        # MesoNet was trained on 256x256 normalized with mean=0.5, std=0.5
        if x.shape[-2:] != (256, 256):
            x = F.interpolate(x, size=(256, 256), mode="bilinear", align_corners=False)
        x = (x - 0.5) / 0.5

        # Feature extraction
        x = self.conv1(x)
        x = self.relu(x)
        x = self.bn1(x)
        x = self.maxpooling1(x)

        x = self.conv2(x)
        x = self.relu(x)
        x = self.bn1(x)
        x = self.maxpooling1(x)

        x = self.conv3(x)
        x = self.relu(x)
        x = self.bn2(x)
        x = self.maxpooling1(x)

        x = self.conv4(x)
        x = self.relu(x)
        x = self.bn2(x)
        x = self.maxpooling2(x)

        # Classifier
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.fc1(x)
        x = self.leakyrelu(x)
        x = self.dropout(x)
        logits = self.fc2(x)  # [N, 2]: [logit_real, logit_fake]

        # Binary fake logit: logit_fake - logit_real
        # Note: sigmoid(logit_fake - logit_real) == softmax(logits)[1]
        return logits[:, 1] - logits[:, 0]

    def forward(self, frames: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Forward pass for [B, T, 3, H, W] videos with [B, T] valid frame mask.

        Returns [B] video-level fake logits.
        """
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

        valid_frames = frames[mask]
        frame_logits = self.forward_frames(valid_frames)

        # Average frame logits per video
        owners = torch.arange(frames.shape[0], device=frames.device)[:, None].expand_as(
            mask
        )[mask]
        video_logits = (
            torch.zeros(
                frames.shape[0], device=frames.device, dtype=frame_logits.dtype
            ).index_add(0, owners, frame_logits)
            / lengths
        )

        return video_logits
