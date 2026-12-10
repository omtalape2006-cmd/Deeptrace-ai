"""Explicit synthetic software fixture: labels describe construction, not deepfakes."""

from pathlib import Path
import cv2
import numpy as np
from ..common import atomic_json, fresh_directory, write_csv
from ..pipeline import PipelineError


def create_sample(output, groups=9):
    if groups < 3:
        raise PipelineError(
            "invalid_sample", "Sample needs at least three independent groups"
        )
    root = fresh_directory(output)
    (root / "videos").mkdir()
    rows = []
    for group in range(groups):
        for label in (0, 1):
            video_id = f"fixture_{group:02d}_{label}"
            relative = f"videos/{video_id}.avi"
            writer = cv2.VideoWriter(
                str(root / relative), cv2.VideoWriter_fourcc(*"MJPG"), 8, (96, 96)
            )
            if not writer.isOpened():
                raise PipelineError("encoder_unavailable", "MJPG encoder unavailable")
            try:
                for frame in range(8):
                    image = np.full((96, 96, 3), 30 + group * 3, np.uint8)
                    cv2.circle(
                        image, (20 + frame * 6, 48), 12, (70 + group * 2, 160, 90), -1
                    )
                    if label:
                        cv2.rectangle(image, (50, 10), (85, 35), (180, 40, 210), -1)
                    cv2.putText(
                        image,
                        str(group),
                        (3, 90),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.4,
                        (200, 200, 200),
                        1,
                    )
                    writer.write(image)
            finally:
                writer.release()
            rows.append(
                {
                    "video_id": video_id,
                    "relative_path": relative,
                    "dataset": "synthetic_software_fixture",
                    "label": label,
                    "label_source": "sample.py explicit generation control/rectangle flag",
                    "source_group_id": f"source_{group}",
                    "identity_group_id": "",
                }
            )
    write_csv(root / "annotations.csv", rows, list(rows[0]))
    atomic_json(
        root / "provenance.json",
        {
            "kind": "synthetic_software_test",
            "dataset_version": "fixture-v1",
            "annotation_source": "DeepTrace sample.py generation specification; fixture labels only",
            "usage_terms": "Generated geometric animation for software tests; no human likeness or deepfake research claims",
            "labels_verified": False,
            "limitations": "Targets encode a visible geometric edit, not real/fake human videos",
        },
    )
    return {
        "status": "created",
        "kind": "synthetic_software_test",
        "videos": len(rows),
        "workspace": str(root.resolve()),
    }
