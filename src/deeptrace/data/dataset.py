"""Lazy CPU tensor loading with prepared-artifact integrity checks."""

from pathlib import Path
import json
import numpy as np
import torch
from torch.utils.data import Dataset
from ..pipeline import PipelineError, file_hash
from ..common import prepared_manifest_digest


class VideoDataset(Dataset):
    def __init__(self, root, rows, preprocessing):
        self.root, self.rows, self.preprocessing = (
            Path(root).resolve(),
            rows,
            preprocessing,
        )

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        path = (self.root / row["sequence_path"]).resolve()
        if not path.is_relative_to(self.root):
            raise PipelineError(
                "invalid_sequence", "Prepared sequence escaped dataset directory"
            )
        if (
            file_hash(path) != row["sequence_sha256"]
            or prepared_manifest_digest(path.parent / "manifest.json")
            != row["prepared_manifest_sha256"]
        ):
            raise PipelineError(
                "sequence_changed",
                "Prepared artifacts changed; prepare a new dataset bundle",
            )
        metadata = json.loads((path.parent / "manifest.json").read_text())
        if (
            metadata["config"] != self.preprocessing
            or metadata["video"]["sha256"] != row["sha256"]
        ):
            raise PipelineError(
                "invalid_sequence", "Sequence preprocessing or source checksum mismatch"
            )
        with np.load(path, allow_pickle=False) as saved:
            frames, mask = saved["frames"], saved["mask"]
            expected = (
                self.preprocessing["frame_count"],
                3,
                self.preprocessing["image_size"],
                self.preprocessing["image_size"],
            )
            if (
                frames.shape != expected
                or frames.dtype != np.float32
                or mask.dtype != np.bool_
                or mask.shape != (expected[0],)
            ):
                raise PipelineError(
                    "invalid_sequence", "Invalid frame/mask shape or dtype"
                )
            if (
                not mask.any()
                or mask.sum() != saved["length"].item()
                or not np.isfinite(frames).all()
                or (frames < 0).any()
                or (frames > 1).any()
            ):
                raise PipelineError(
                    "invalid_sequence", "Invalid sequence length or normalized values"
                )
            return (
                torch.from_numpy(frames.copy()),
                torch.from_numpy(mask.copy()),
                torch.tensor(float(row["label"])),
                row["video_id"],
            )
