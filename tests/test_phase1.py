from dataclasses import replace
from pathlib import Path
import json

import cv2
import numpy as np
import pytest

from deeptrace.cli import main
from deeptrace.demo import create_demo
from deeptrace.pipeline import (
    Config,
    PipelineError,
    inspect_video,
    preprocess,
    sample_indices,
    select_face,
)


@pytest.fixture
def video(tmp_path):
    return create_demo(tmp_path / "source.avi", frame_count=12)


def test_sampling_short_and_regular():
    assert sample_indices(3, 16) == [0, 1, 2]
    indices = sample_indices(48, 16)
    assert indices[0] == 0 and indices[-1] == 47
    assert len(indices) == len(set(indices)) == 16
    assert indices == sorted(indices)


def test_end_to_end_short_video_padding_rgb_and_report(video, tmp_path):
    output = tmp_path / "prepared"
    manifest = preprocess(video, output, Config())
    sequence = np.load(output / "sequence.npz")
    assert sequence["frames"].shape == (16, 3, 224, 224)
    assert sequence["frames"].dtype == np.float32
    assert sequence["length"].item() == 12
    assert sequence["mask"].tolist() == [True] * 12 + [False] * 4
    assert np.count_nonzero(sequence["frames"][12:]) == 0
    assert np.all(np.diff(sequence["timestamps"]) > 0)
    assert sequence["frames"].min() >= 0 and sequence["frames"].max() <= 1
    image = cv2.imread(str(output / manifest["frames"][0]["image"]))
    expected = (
        cv2.cvtColor(image, cv2.COLOR_BGR2RGB).transpose(2, 0, 1).astype(np.float32)
        / 255
    )
    np.testing.assert_array_equal(sequence["frames"][0], expected)
    saved = json.loads((output / "manifest.json").read_text())
    assert saved["prediction"] is None and saved["model_status"] == "not_trained"
    assert len(saved["video"]["sha256"]) == 64
    report = (output / "report.html").read_text()
    assert "no real/fake prediction" in report
    assert report.count("<figure>") == 12
    for record in saved["frames"]:
        assert (output / record["image"]).is_file()


def test_repeated_runs_identical_tensor_and_provenance(video, tmp_path):
    first = preprocess(video, tmp_path / "one")
    second = preprocess(video, tmp_path / "two")
    assert first["video"]["sha256"] == second["video"]["sha256"]
    assert first["frames"] == second["frames"]
    with (
        np.load(tmp_path / "one/sequence.npz") as a,
        np.load(tmp_path / "two/sequence.npz") as b,
    ):
        for key in a.files:
            np.testing.assert_array_equal(a[key], b[key])


def test_existing_output_preserved(video, tmp_path):
    output = tmp_path / "existing"
    output.mkdir()
    (output / "keep.txt").write_text("keep")
    with pytest.raises(PipelineError, match="already exists"):
        preprocess(video, output)
    assert (output / "keep.txt").read_text() == "keep"


def test_missing_empty_corrupt_and_limit_errors(video, tmp_path):
    with pytest.raises(PipelineError) as error:
        inspect_video(tmp_path / "missing.mp4")
    assert error.value.code == "missing_input"
    empty = tmp_path / "empty.mp4"
    empty.touch()
    with pytest.raises(PipelineError) as error:
        inspect_video(empty)
    assert error.value.code == "empty_input"
    corrupt = tmp_path / "corrupt.mp4"
    corrupt.write_bytes(b"not a video")
    with pytest.raises(PipelineError) as error:
        inspect_video(corrupt)
    assert error.value.code == "decode_error"
    for config, code in [
        (replace(Config(), max_file_mb=0.000001), "file_limit"),
        (replace(Config(), max_duration_s=0.1), "duration_limit"),
        (replace(Config(), max_pixels=10), "resolution_limit"),
        (replace(Config(), max_decoded_frames=2), "frame_limit"),
    ]:
        with pytest.raises(PipelineError) as error:
            inspect_video(video, config)
        assert error.value.code == code


@pytest.mark.parametrize(
    "values",
    [
        {"frame_count": 0},
        {"frame_count": True},
        {"image_size": 1025},
        {"min_valid_frames": 17},
        {"timeout_s": float("nan")},
        {"mode": "unknown"},
        {"crop_margin": -1},
    ],
)
def test_invalid_config(values):
    with pytest.raises(PipelineError):
        replace(Config(), **values).validate()


def test_unknown_json_config(tmp_path):
    path = tmp_path / "config.json"
    path.write_text('{"typo": 1}')
    with pytest.raises(PipelineError, match="Unknown"):
        Config.load(path)


def test_face_selection_does_not_switch_to_unrelated_larger_face():
    previous = (10, 10, 40, 40)
    assert select_face([(200, 200, 80, 80), (12, 12, 40, 40)], previous) == (
        12,
        12,
        40,
        40,
    )
    assert select_face([(200, 200, 80, 80)], previous) is None
    assert select_face([], previous) is None
    assert select_face([(10, 10, 20, 20), (20, 20, 50, 50)], None) == (20, 20, 50, 50)


def test_face_mode_crop_and_no_face_handling(video, tmp_path, monkeypatch):
    import deeptrace.pipeline as pipeline

    class Detector:
        def __init__(self, boxes):
            self.boxes = boxes

        def detectMultiScale(self, *args, **kwargs):
            return self.boxes

    monkeypatch.setattr(
        pipeline,
        "load_face_detector",
        lambda: (Detector([(30, 40, 50, 60)]), {"name": "test fixture"}),
    )
    manifest = preprocess(video, tmp_path / "faces", replace(Config(), mode="face"))
    assert manifest["frames"][0]["crop_xywh"] == [23, 31, 64, 78]
    monkeypatch.setattr(
        pipeline, "load_face_detector", lambda: (Detector([]), {"name": "test fixture"})
    )
    with pytest.raises(PipelineError) as error:
        preprocess(video, tmp_path / "no-faces", replace(Config(), mode="face"))
    assert error.value.code == "insufficient_frames"
    assert not (tmp_path / "no-faces").exists()


def test_real_cascade_on_blank_video(tmp_path):
    path = tmp_path / "blank.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 12, (320, 240))
    assert writer.isOpened()
    for _ in range(3):
        writer.write(np.zeros((240, 320, 3), dtype=np.uint8))
    writer.release()
    with pytest.raises(PipelineError) as error:
        preprocess(path, tmp_path / "result", replace(Config(), mode="face"))
    assert error.value.code == "insufficient_frames"


def test_cli_demo_and_errors(tmp_path, capsys):
    workspace = tmp_path / "demo"
    assert main(["demo", "--workspace", str(workspace)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "demo_complete"
    assert Path(result["report"]).exists()
    assert main(["demo", "--workspace", str(workspace)]) == 2
    assert json.loads(capsys.readouterr().err)["code"] == "output_exists"
    assert main(["inspect", str(tmp_path / "missing.mp4")]) == 2
    assert json.loads(capsys.readouterr().err)["code"] == "missing_input"


def test_inaccurate_frame_count_resamples_readable_prefix(video, tmp_path, monkeypatch):
    import deeptrace.pipeline as pipeline

    original = pipeline.inspect_video

    def wrong_count(path, config):
        info = original(path, config)
        info["frame_count"] = 1200
        info["duration_s"] = 1200 / info["fps"]
        return info

    monkeypatch.setattr(pipeline, "inspect_video", wrong_count)
    result = preprocess(
        video, tmp_path / "recovered", Config(frame_count=8, min_valid_frames=4)
    )
    assert result["valid_frames"] == 8
    assert result["sampling_indices"] == sample_indices(12, 8)
    assert result["video"]["frame_count"] == 12
    assert result["video"]["advertised_frame_count"] == 1200
    assert "remaining content was not assessed" in result["warnings"][0]
    with np.load(tmp_path / "recovered/sequence.npz") as saved:
        assert saved["mask"].all()
    reference = preprocess(video, tmp_path / "reference", Config(frame_count=8))
    with (
        np.load(tmp_path / "reference/sequence.npz") as a,
        np.load(tmp_path / "recovered/sequence.npz") as b,
    ):
        np.testing.assert_array_equal(a["frames"], b["frames"])
