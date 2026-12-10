"""Synthetic plumbing fixture, never a real/fake dataset or accuracy evidence."""

from pathlib import Path
import cv2
import numpy as np
from .pipeline import PipelineError


def create_demo(path, frame_count=48):
    path = Path(path)
    if path.exists():
        raise PipelineError(
            "output_exists", "Demo video already exists; choose a new workspace"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 12, (640, 360))
    if not writer.isOpened():
        raise PipelineError(
            "encoder_unavailable", "MJPG encoder unavailable in installed OpenCV"
        )
    try:
        for index in range(frame_count):
            image = np.zeros((360, 640, 3), dtype=np.uint8)
            image[:] = (32, 22, 12)
            cv2.putText(
                image,
                "DeepTrace AI - Phase 1",
                (25, 55),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (220, 240, 245),
                2,
            )
            cv2.putText(
                image,
                "SYNTHETIC PIPELINE DEMO - NOT A DATASET",
                (25, 92),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (100, 220, 160),
                1,
            )
            cv2.circle(image, (100 + index * 9, 200), 42, (110, 220, 160), -1)
            cv2.putText(
                image,
                f"Frame {index:02d} / {frame_count-1} | {index/12:.2f}s",
                (25, 325),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (235, 235, 235),
                2,
            )
            writer.write(image)
    finally:
        writer.release()
    return path
