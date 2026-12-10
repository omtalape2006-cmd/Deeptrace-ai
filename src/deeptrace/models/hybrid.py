"""Dense-Swish-CNN frame encoder + Bi-LSTM temporal head (Phase 4 adaptation).

Adaptation notes: the source paper's exact encoder is not verified in this repo, so this is a compact,
CPU-trainable DenseNet-style encoder (BN -> Swish/SiLU -> Conv dense layers) trained from scratch,
followed by a bidirectional LSTM over chronologically ordered valid frames. Padding never enters the LSTM.
"""

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class DenseLayer(nn.Module):
    def __init__(self, channels, growth):
        super().__init__()
        self.body = nn.Sequential(
            nn.BatchNorm2d(channels),
            nn.SiLU(),
            nn.Conv2d(channels, growth, 3, padding=1, bias=False),
        )

    def forward(self, x):
        return torch.cat([x, self.body(x)], 1)


class DenseBlock(nn.Sequential):
    def __init__(self, channels, growth, layers):
        super().__init__(
            *[DenseLayer(channels + i * growth, growth) for i in range(layers)]
        )
        self.out_channels = channels + layers * growth


class DenseSwishCNN(nn.Module):
    def __init__(self, growth=8, layers=(3, 3), stem=16):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, stem, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(stem),
            nn.SiLU(),
        )
        blocks, channels = [], stem
        for i, n in enumerate(layers):
            block = DenseBlock(channels, growth, n)
            blocks.append(block)
            channels = block.out_channels
            if i < len(layers) - 1:  # transition: compress + downsample
                half = channels // 2
                blocks.append(
                    nn.Sequential(
                        nn.BatchNorm2d(channels),
                        nn.SiLU(),
                        nn.Conv2d(channels, half, 1, bias=False),
                        nn.AvgPool2d(2),
                    )
                )
                channels = half
        self.blocks = nn.Sequential(*blocks)
        self.norm = nn.BatchNorm2d(channels)
        self.act = nn.SiLU()  # Grad-CAM target: final Swish feature map
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.out_features = channels

    def forward(self, x):
        return self.pool(self.act(self.norm(self.blocks(self.stem(x))))).flatten(1)


class DenseSwishBiLSTM(nn.Module):
    def __init__(self, hidden=32, dropout=0.2):
        super().__init__()
        self.encoder = DenseSwishCNN()
        self.lstm = nn.LSTM(
            self.encoder.out_features, hidden, batch_first=True, bidirectional=True
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(
            4 * hidden, 1
        )  # [masked mean ; masked max] of Bi-LSTM outputs

    @property
    def cam_layer(self):
        return self.encoder.act

    def forward(self, frames, mask):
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
        B, T = mask.shape
        features = self.encoder(frames[mask])  # padding never encoded
        # Left-compact valid frames in chronological order so packing handles arbitrary masks.
        dense = torch.zeros(
            B, T, features.shape[1], dtype=features.dtype, device=features.device
        )
        # rows of `features` follow frames[mask] order (row-major = chronological per video).
        valid_prefix = (
            torch.arange(T, device=features.device)[None, :] < lengths[:, None]
        )
        dense[valid_prefix] = features
        packed = pack_padded_sequence(
            dense, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        out, _ = pad_packed_sequence(
            self.lstm(packed)[0], batch_first=True, total_length=T
        )
        valid = torch.arange(T, device=out.device)[None, :] < lengths[:, None]
        mean = (out * valid[..., None]).sum(1) / lengths[:, None]
        maximum = out.masked_fill(~valid[..., None], float("-inf")).max(1).values
        return self.head(self.dropout(torch.cat([mean, maximum], 1))).squeeze(1)
