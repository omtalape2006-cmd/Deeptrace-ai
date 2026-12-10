"""Bounded, deterministic image decoding shared by preparation and inference."""

from dataclasses import asdict, dataclass
from io import BytesIO
from pathlib import Path
import warnings

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

CLASSES = ("REAL", "AI_GENERATED", "MANIPULATED")


class ImageError(ValueError):
    """An actionable image pipeline error."""


@dataclass(frozen=True)
class Preprocessing:
    size: int = 224
    resize: int = 256
    mean: tuple = (0.485, 0.456, 0.406)
    std: tuple = (0.229, 0.224, 0.225)
    max_bytes: int = 20 * 1024 * 1024
    max_pixels: int = 25_000_000

    def validate(self):
        if type(self.size) is not int or not 32 <= self.size <= 512:
            raise ImageError("Image size must be an integer between 32 and 512.")
        if type(self.resize) is not int or not self.size <= self.resize <= 1024:
            raise ImageError("Resize must be an integer >= crop size and <= 1024.")
        if (
            len(self.mean) != 3
            or len(self.std) != 3
            or not np.isfinite(self.mean).all()
            or not np.isfinite(self.std).all()
            or min(self.std) <= 0
        ):
            raise ImageError("Invalid RGB normalization.")
        if (
            type(self.max_bytes) is not int
            or type(self.max_pixels) is not int
            or min(self.max_bytes, self.max_pixels) <= 0
        ):
            raise ImageError("Image resource limits must be positive integers.")
        return self

    def to_dict(self):
        return asdict(self)


def image_bytes(source, policy=Preprocessing()):
    policy.validate()
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise ImageError(f"Image file not found: {path}")
        if path.stat().st_size > policy.max_bytes:
            raise ImageError("Image exceeds the upload byte limit.")
        raw = path.read_bytes()
    elif isinstance(source, bytes):
        raw = source
    else:
        raise ImageError("Expected an image path or image bytes.")
    if not raw or len(raw) > policy.max_bytes:
        raise ImageError("Image is empty or exceeds the upload byte limit.")
    return raw


def load_image(source, policy=Preprocessing()):
    raw = image_bytes(source, policy)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(raw)) as candidate:
                if candidate.format not in ("JPEG", "PNG", "WEBP", "BMP", "TIFF"):
                    raise ImageError(
                        "Unsupported image format. Use JPEG, PNG, WebP, BMP or single-frame TIFF."
                    )
                if candidate.width * candidate.height > policy.max_pixels:
                    raise ImageError("Image exceeds the pixel limit.")
                if getattr(candidate, "n_frames", 1) != 1:
                    raise ImageError("Animated or multi-page images are not supported.")
                candidate.verify()
            with Image.open(BytesIO(raw)) as candidate:
                # Decode fully before closing; EXIF orientation precedes all hashing/transforms.
                candidate.load()
                rgb = ImageOps.exif_transpose(candidate).convert("RGBA")
                background = Image.new("RGBA", rgb.size, (255, 255, 255, 255))
                return Image.alpha_composite(background, rgb).convert("RGB")
    except (
        UnidentifiedImageError,
        OSError,
        SyntaxError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
    ) as error:
        raise ImageError(f"Corrupt or unsafe image: {error}") from error


def model_view(image, policy=Preprocessing()):
    policy.validate()
    w, h = image.size
    scale = policy.resize / min(w, h)
    size = (max(policy.size, round(w * scale)), max(policy.size, round(h * scale)))
    if size[0] * size[1] > policy.max_pixels:
        raise ImageError("Extreme aspect ratio exceeds safe resize limits.")
    resized = image.resize(size, Image.Resampling.BICUBIC)
    x, y = (resized.width - policy.size) // 2, (resized.height - policy.size) // 2
    return resized.crop((x, y, x + policy.size, y + policy.size))


def preprocess(source, policy=Preprocessing()):
    import torch

    original = load_image(source, policy)
    view = model_view(original, policy)
    a = np.asarray(view, dtype=np.float32) / 255.0
    a = (a - np.asarray(policy.mean, dtype=np.float32)) / np.asarray(
        policy.std, dtype=np.float32
    )
    return torch.from_numpy(a.transpose(2, 0, 1).copy()), original, view
