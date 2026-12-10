"""Frozen EfficientNet features with a small video-specific classifier."""

import torch
from torch import nn

from .baseline import FrameCNN


class TransferVideoCNN(FrameCNN):
    def __init__(self):
        nn.Module.__init__(self)
        from torchvision.models import efficientnet_b0

        self.encoder = (
            efficientnet_b0(weights=None).features[:8].requires_grad_(False).eval()
        )
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
        )
        self.head = nn.Sequential(nn.LayerNorm(720), nn.Dropout(0.3), nn.Linear(720, 1))

    def initialize_pretrained(self):
        from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

        backbone = efficientnet_b0(
            weights=EfficientNet_B0_Weights.IMAGENET1K_V1
        ).features[:8]
        self.encoder.load_state_dict(backbone.state_dict())

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    @property
    def cam_layer(self):
        return self.encoder[7]

    def encode_valid(self, frames):
        x = (frames - self.mean) / self.std
        if torch.is_grad_enabled():
            x.requires_grad_()
        pooled = []
        for index, layer in enumerate(self.encoder):
            x = layer(x)
            if index in (3, 7):
                pooled.extend((x.mean((2, 3)), x.std((2, 3), unbiased=False)))
        return torch.cat(pooled, dim=1)

    def encode_batch(self, frames, mask):
        valid = self.encode_valid(frames[mask])
        features = valid.new_zeros((*mask.shape, valid.shape[-1]))
        features[mask] = valid
        return features

    def frame_logits(self, frames, mask):
        if not mask.any(dim=1).all():
            raise ValueError("Each video requires a valid frame")
        features = frames[mask] if frames.ndim == 3 else self.encode_valid(frames[mask])
        return self.head(features).squeeze(1)
