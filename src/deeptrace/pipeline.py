"""Bounded video preparation with explicit provenance and exclusions."""

from dataclasses import asdict, dataclass, fields
from pathlib import Path
import hashlib
import json
import math
import platform
import time

import cv2
import numpy as np


class PipelineError(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class Config:
    frame_count: int = 16
    image_size: int = 224
    mode: str = "full-frame"
    min_valid_frames: int = 1
    max_file_mb: float = 100
    max_duration_s: float = 300
    max_decoded_frames: int = 18000
    max_pixels: int = 8294400
    timeout_s: float = 180
    crop_margin: float = 0.15

    def validate(self):
        for key in (
            "frame_count",
            "image_size",
            "min_valid_frames",
            "max_decoded_frames",
            "max_pixels",
        ):
            value = getattr(self, key)
            if type(value) is not int or value <= 0:
                raise PipelineError(
                    "invalid_config", f"{key} must be a positive integer"
                )
        if self.frame_count > 128 or self.image_size > 1024:
            raise PipelineError(
                "invalid_config", "Maximum 128 frames and image size 1024"
            )
        if self.min_valid_frames > self.frame_count:
            raise PipelineError(
                "invalid_config", "min_valid_frames exceeds frame_count"
            )
        for key in ("max_file_mb", "max_duration_s", "timeout_s"):
            value = getattr(self, key)
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or value <= 0
            ):
                raise PipelineError(
                    "invalid_config", f"{key} must be positive and finite"
                )
        if (
            type(self.crop_margin) not in (int, float)
            or not math.isfinite(self.crop_margin)
            or not 0 <= self.crop_margin <= 1
        ):
            raise PipelineError("invalid_config", "crop_margin must be between 0 and 1")
        if self.mode not in ("full-frame", "face"):
            raise PipelineError("invalid_config", "mode must be full-frame or face")
        return self

    @classmethod
    def load(cls, path=None, overrides=None):
        values = json.loads(Path(path).read_text()) if path else {}
        if not isinstance(values, dict):
            raise PipelineError("invalid_config", "Configuration must be a JSON object")
        known = {field.name for field in fields(cls)}
        if set(values) - known:
            raise PipelineError(
                "invalid_config",
                f"Unknown configuration keys: {sorted(set(values)-known)}",
            )
        values.update({k: v for k, v in (overrides or {}).items() if v is not None})
        return cls(**values).validate()


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_video(path, config=Config()):
    config.validate()
    path = Path(path)
    if not path.is_file():
        raise PipelineError(
            "missing_input", "Input video does not exist or is not a file"
        )
    size = path.stat().st_size
    if size == 0:
        raise PipelineError("empty_input", "Input file is empty")
    if size > config.max_file_mb * 1024 * 1024:
        raise PipelineError("file_limit", "Video exceeds configured file-size limit")
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise PipelineError(
                "decode_error", "Cannot open video with the installed decoder"
            )
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(
            cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )
        if (
            not math.isfinite(fps)
            or fps <= 0
            or count <= 0
            or width <= 0
            or height <= 0
        ):
            raise PipelineError(
                "invalid_metadata",
                "Video requires valid frame count, dimensions, and frame rate",
            )
        duration = count / fps
        if duration > config.max_duration_s:
            raise PipelineError(
                "duration_limit", "Video exceeds configured duration limit"
            )
        if count > config.max_decoded_frames:
            raise PipelineError(
                "frame_limit", "Video exceeds configured decode-frame limit"
            )
        if width * height > config.max_pixels:
            raise PipelineError(
                "resolution_limit", "Video exceeds configured pixel limit"
            )
        ok, frame = cap.read()
        if not ok or frame is None:
            raise PipelineError("decode_error", "Cannot decode the first frame")
        return {
            "filename": path.name,
            "size_bytes": size,
            "sha256": file_hash(path),
            "fps": fps,
            "frame_count": count,
            "width": width,
            "height": height,
            "duration_s": duration,
            "timestamp_policy": "frame_index / nominal_fps",
        }
    finally:
        cap.release()


def sample_indices(total, requested):
    """Unique chronological indices; short videos are never duplicated."""
    if total <= 0 or requested <= 0:
        raise PipelineError("invalid_sampling", "Frame counts must be positive")
    return np.linspace(0, total - 1, min(total, requested), dtype=np.int64).tolist()


def load_face_detector():
    candidates = []
    if hasattr(cv2, "data"):
        candidates.append(
            Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        )
    candidates.append(
        Path("/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml")
    )
    for path in candidates:
        if path.is_file():
            detector = cv2.CascadeClassifier(str(path))
            if not detector.empty():
                return detector, {
                    "name": "OpenCV Haar frontal-face cascade",
                    "sha256": file_hash(path),
                    "scale_factor": 1.1,
                    "min_neighbors": 5,
                    "min_size": [30, 30],
                }
    raise PipelineError(
        "detector_unavailable",
        "Haar cascade resource missing; install opencv-python or use full-frame mode",
    )


def intersection_over_union(a, b):
    x = max(a[0], b[0])
    y = max(a[1], b[1])
    right = min(a[0] + a[2], b[0] + b[2])
    bottom = min(a[1] + a[3], b[1] + b[3])
    intersection = max(0, right - x) * max(0, bottom - y)
    return intersection / max(1, a[2] * a[3] + b[2] * b[3] - intersection)


def select_face(boxes, previous):
    boxes = sorted(
        [tuple(map(int, box)) for box in boxes], key=lambda b: (-b[2] * b[3], b)
    )
    if not boxes:
        return None
    if previous is None:
        return boxes[0]
    best = max(boxes, key=lambda box: intersection_over_union(previous, box))
    return best if intersection_over_union(previous, best) >= 0.1 else None


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def preprocess(path, output, config=Config(), *, _decoded_count=None, _start=None):
    config.validate()
    start = time.monotonic() if _start is None else _start
    info = inspect_video(path, config)
    warnings = []
    if _decoded_count is not None:
        advertised_count = info["frame_count"]
        info.update(
            advertised_frame_count=advertised_count,
            frame_count=_decoded_count,
            duration_s=_decoded_count / info["fps"],
        )
        warnings.append(
            f"Video reports {advertised_count} frames but decoding stopped after {_decoded_count}. "
            "Only the readable portion was analyzed; the remaining content was not assessed."
        )
    output = Path(output)
    if output.exists():
        raise PipelineError(
            "output_exists", "Output path already exists; choose a new output directory"
        )
    detector, detector_info = (
        load_face_detector() if config.mode == "face" else (None, None)
    )
    indices = sample_indices(info["frame_count"], config.frame_count)
    cap = cv2.VideoCapture(str(path))
    frames, records, failures = [], [], []
    previous = None
    stopped_at = None
    wanted = set(indices)
    try:
        for index in range(indices[-1] + 1):
            if time.monotonic() - start > config.timeout_s:
                raise PipelineError(
                    "timeout", "Video processing exceeded the configured time budget"
                )
            ok, frame = cap.read()
            if not ok or frame is None:
                if index == 0:
                    raise PipelineError("decode_error", "Cannot decode the first frame")
                if _decoded_count is not None:
                    raise PipelineError(
                        "unstable_decode",
                        "Video decoding changed between attempts; try re-encoding the video",
                    )
                stopped_at = index
                break
            if frame.shape[0] * frame.shape[1] > config.max_pixels:
                raise PipelineError(
                    "resolution_limit", "Decoded frame exceeds configured pixel limit"
                )
            if index not in wanted:
                continue
            h, w = frame.shape[:2]
            box = (0, 0, w, h)
            if detector is not None:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                max_dim = max(h, w)
                if max_dim > 640:
                    scale = 640.0 / max_dim
                    small_gray = cv2.resize(gray, (int(w * scale), int(h * scale)))
                    min_sz = max(24, int(30 * scale))
                    boxes_small = detector.detectMultiScale(
                        small_gray,
                        scaleFactor=1.1,
                        minNeighbors=5,
                        minSize=(min_sz, min_sz),
                    )
                    boxes = [
                        [
                            int(bx / scale),
                            int(by / scale),
                            int(bw / scale),
                            int(bh / scale),
                        ]
                        for (bx, by, bw, bh) in boxes_small
                    ]
                else:
                    boxes = detector.detectMultiScale(
                        gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
                    )
                selected = select_face(boxes, previous)
                if selected is None:
                    failures.append(
                        {
                            "frame_index": index,
                            "reason": "no_face" if len(boxes) == 0 else "track_lost",
                        }
                    )
                    continue
                previous = selected
                x, y, bw, bh = selected
                margin_x, margin_y = int(bw * config.crop_margin), int(
                    bh * config.crop_margin
                )
                left, top = max(0, x - margin_x), max(0, y - margin_y)
                right, bottom = min(w, x + bw + margin_x), min(h, y + bh + margin_y)
                box = (left, top, right - left, bottom - top)
            x, y, bw, bh = box
            crop = frame[y : y + bh, x : x + bw]

            # Preserve aspect ratio, then pad to the square model input.
            target = config.image_size
            crop_h, crop_w = crop.shape[:2]
            scale = min(target / crop_w, target / crop_h)
            resized_w = max(1, min(target, round(crop_w * scale)))
            resized_h = max(1, min(target, round(crop_h * scale)))

            resized = cv2.resize(
                crop, (resized_w, resized_h), interpolation=cv2.INTER_AREA
            )
            image = np.zeros((target, target, 3), dtype=np.uint8)
            left = (target - resized_w) // 2
            top = (target - resized_h) // 2
            image[top : top + resized_h, left : left + resized_w] = resized

            frames.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            records.append(
                {
                    "frame_index": index,
                    "timestamp_s": index / info["fps"],
                    "crop_xywh": list(box),
                    "image": f"frames/frame_{index:06d}.png",
                }
            )
    finally:
        cap.release()
    if stopped_at is not None:
        # Re-sample the readable prefix rather than retaining sparse samples selected
        # using the inaccurate container count. Keep the original time budget.
        return preprocess(path, output, config, _decoded_count=stopped_at, _start=start)
    if len(frames) < config.min_valid_frames:
        raise PipelineError(
            "insufficient_frames",
            f"Only {len(frames)} valid frames; minimum is {config.min_valid_frames}; excluded {len(failures)} sampled frames",
        )
    rgb = np.stack(frames)
    tensor = np.zeros(
        (config.frame_count, 3, config.image_size, config.image_size), dtype=np.float32
    )
    tensor[: len(frames)] = rgb.transpose(0, 3, 1, 2).astype(np.float32) / 255.0
    mask = np.arange(config.frame_count) < len(frames)
    manifest = {
        "status": "prepared",
        "phase": 1,
        "model_status": "not_trained",
        "prediction": None,
        "video": info,
        "config": asdict(config),
        "detector": detector_info,
        "normalization": "RGB float32 / 255, range [0,1]; padding is zero and masked",
        "tensor_shape": list(tensor.shape),
        "valid_frames": len(frames),
        "mask": mask.tolist(),
        "sampling_indices": indices,
        "frames": records,
        "excluded_frames": failures,
        "warnings": warnings,
        "elapsed_s": round(time.monotonic() - start, 4),
        "environment": {
            "python": platform.python_version(),
            "opencv": cv2.__version__,
            "numpy": np.__version__,
        },
    }
    # Output directory is created only after successful validation and decoding.
    output.mkdir(parents=True, exist_ok=False)
    (output / "frames").mkdir()
    for record, image in zip(records, rgb):
        if not cv2.imwrite(
            str(output / record["image"]), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        ):
            raise PipelineError("write_error", "Cannot save extracted frame")
    np.savez_compressed(
        output / "sequence.npz",
        frames=tensor,
        mask=mask,
        length=np.array(len(frames)),
        frame_indices=np.array([r["frame_index"] for r in records]),
        timestamps=np.array([r["timestamp_s"] for r in records]),
    )
    write_json(output / "manifest.json", manifest)
    from .report import render_report

    (output / "report.html").write_text(render_report(manifest), encoding="utf-8")
    return manifest
