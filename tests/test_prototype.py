from dataclasses import replace
from io import BytesIO
from pathlib import Path
import json

import pytest
from streamlit.testing.v1 import AppTest

from deeptrace.demo import create_demo
from deeptrace.pipeline import Config, PipelineError
from deeptrace import prototype as service

PROJECT = Path(__file__).resolve().parents[1]


@pytest.fixture
def video(tmp_path):
    path = create_demo(tmp_path / "sample.avi", frame_count=12)
    return path


def upload(video, tmp_path, session="session1"):
    return service.save_upload(
        BytesIO(video.read_bytes()), video.name, tmp_path / "web", session
    )


def fixture_entry():
    candidates = service.checkpoint_catalog(PROJECT)
    return next(
        entry
        for entry in candidates
        if entry.get("available") and "review-checkpoint-ready/" in entry["name"]
    )


def test_dashboard_module_imports():
    import deeptrace.dashboard

    assert callable(deeptrace.dashboard.main)
    assert len(deeptrace.dashboard.PAGES) == 6


def test_uploaded_video_metadata_and_isolation(video, tmp_path):
    first = upload(video, tmp_path)
    second = upload(video, tmp_path)
    another = upload(video, tmp_path, "session2")
    assert len({entry["workspace"] for entry in (first, second, another)}) == 3
    assert first["metadata"]["frame_count"] == 12
    assert first["metadata"]["width"] == 640
    assert Path(first["video_path"]).is_file()
    assert "session2" in another["video_path"]
    assert service.first_frame(Path(first["video_path"])).shape == (360, 640, 3)


@pytest.mark.parametrize(
    "name,data,code",
    [
        ("video.txt", b"bad", "unsupported_format"),
        ("bad.avi", b"broken", "decode_error"),
        ("empty.mp4", b"", "empty_input"),
    ],
)
def test_invalid_uploads(name, data, code, tmp_path):
    with pytest.raises(PipelineError) as error:
        service.save_upload(BytesIO(data), name, tmp_path, "session1")
    assert error.value.code == code
    assert not list(tmp_path.rglob("source.*"))


def test_oversized_upload(video, tmp_path):
    with pytest.raises(PipelineError) as error:
        service.save_upload(
            BytesIO(video.read_bytes()),
            "large.avi",
            tmp_path,
            "session1",
            replace(Config(), max_file_mb=0.001),
        )
    assert error.value.code == "file_limit"
    assert list(tmp_path.rglob("upload_error.json"))
    assert not list(tmp_path.rglob("source.avi"))


def test_filename_path_is_not_used_as_disk_path(video, tmp_path):
    result = service.save_upload(
        BytesIO(video.read_bytes()), "../../test.avi", tmp_path, "session1"
    )
    assert result["filename"] == "test.avi"
    assert Path(result["video_path"]).name == "source.avi"
    assert Path(result["video_path"]).resolve().is_relative_to(tmp_path.resolve())


def test_analysis_uses_pipeline_and_self_contained_report(video, tmp_path):
    source = upload(video, tmp_path)
    result = service.analyze_upload(
        source, tmp_path / "web", "session1", Config(frame_count=4, image_size=32)
    )
    assert result["status"] == "prepared"
    manifest = result["manifest"]
    assert manifest["tensor_shape"] == [4, 3, 32, 32]
    root = Path(result["workspace"])
    report = json.loads((root / "analysis_report.json").read_text())
    assert report["extracted_frames"] == 4 and report["cnn"]["status"] == "not_executed"
    assert report["video"]["sha256"] == source["metadata"]["sha256"]
    assert report["mode"] == "Prototype demonstration"
    assert service.DEMO_WARNING in report["warnings"]
    document = (root / "analysis_report.html").read_text()
    assert document.count("data:image/png;base64,") == 4
    assert service.DEMO_WARNING in document
    assert (root / "prepared/sequence.npz").exists()
    assert [frame["frame_index"] for frame in manifest["frames"]] == [0, 3, 7, 11]
    second = service.analyze_upload(
        source, tmp_path / "web", "session1", Config(frame_count=4, image_size=32)
    )
    assert second["workspace"] != result["workspace"]


def test_face_failure_creates_report(video, tmp_path):
    source = upload(video, tmp_path)
    result = service.analyze_upload(
        source,
        tmp_path / "web",
        "session1",
        Config(frame_count=2, image_size=32, mode="face"),
    )
    assert result["status"] == "failed"
    report = json.loads(
        (Path(result["workspace"]) / "analysis_report.json").read_text()
    )
    assert report["errors"][0]["code"] == "insufficient_frames"
    assert report["extracted_frames"] == 0 and report["cnn"]["status"] == "not_executed"


def test_html_report_escapes_user_content(video, tmp_path):
    source = upload(video, tmp_path)
    source["filename"] = "<script>alert(1)</script>.avi"
    context = service.analyze_upload(
        source, tmp_path / "web", "session1", Config(frame_count=1, image_size=32)
    )
    document = (Path(context["workspace"]) / "analysis_report.html").read_text()
    assert "<script>" not in document
    assert "&lt;script&gt;" in document


def test_no_research_checkpoint_and_mode_safeguard():
    entry = fixture_entry()
    model, checkpoint = service.approved_checkpoint(entry, "fixture")
    assert checkpoint["kind"] == "synthetic_software_test"
    with pytest.raises(PipelineError) as error:
        service.approved_checkpoint(entry, "research")
    assert error.value.code == "mode_mismatch"


def test_catalog_rejects_corrupt_and_ignores_arbitrary_checkpoint(tmp_path):
    import torch

    rogue = tmp_path / "outputs/arbitrary.pt"
    rogue.parent.mkdir(parents=True)
    torch.save({"bad": True}, rogue)
    assert service.checkpoint_catalog(tmp_path) == []
    run = tmp_path / "runs/broken"
    (run / "checkpoints").mkdir(parents=True)
    (run / "checkpoints/best.pt").write_bytes(b"broken")
    (run / "summary.json").write_text(
        '{"status":"trained","checkpoint_sha256":"wrong"}'
    )
    entries = service.checkpoint_catalog(tmp_path)
    assert len(entries) == 1 and entries[0]["available"] is False


def test_fixture_forward_pass_is_separate_from_upload(video, tmp_path):
    source = upload(video, tmp_path)
    context = service.run_fixture_model(fixture_entry(), tmp_path / "web", "session1")
    result = context["model"]["result"]
    assert result["status"] == "software_fixture_scored"
    assert result["class"] in ("fixture_control", "fixture_modified")
    assert 0 <= result["score"] <= 1
    assert result["source_sha256"] != source["metadata"]["sha256"]
    assert source["video_path"] not in json.dumps(context)
    report = json.loads(
        (Path(context["workspace"]) / "analysis_report.json").read_text()
    )
    assert report["cnn"]["checkpoint_provenance"] == "synthetic_software_test"
    assert service.DEMO_WARNING in report["warnings"]


def test_app_startup_and_all_six_pages(tmp_path, monkeypatch):
    monkeypatch.setenv("DEEPTRACE_LEGACY_UI", "1")
    monkeypatch.setenv("DEEPTRACE_UI_OUTPUT_ROOT", str(tmp_path / "web"))
    app = AppTest.from_file(str(PROJECT / "app.py"), default_timeout=30).run()
    assert not app.exception
    assert "DeepTrace AI" in app.title[0].value
    assert "Prototype demonstration" in app.selectbox(key="operating_mode").options
    for page in (
        "Video Analysis",
        "Extracted Frames",
        "CNN Model",
        "Research Architecture",
        "Implementation Status",
    ):
        app.radio(key="page").set_value(page).run()
        assert not app.exception, page
        assert not app.error, page
    assert len(app.dataframe) == 1
    assert not list(tmp_path.rglob("sequence.npz"))


def test_app_analyze_button_and_rerender_does_not_reprocess(
    video, tmp_path, monkeypatch
):
    monkeypatch.setenv("DEEPTRACE_LEGACY_UI", "1")
    monkeypatch.setenv("DEEPTRACE_UI_OUTPUT_ROOT", str(tmp_path / "web"))
    source = upload(video, tmp_path)
    app = AppTest.from_file(str(PROJECT / "app.py"), default_timeout=30)
    app.session_state["upload"] = source
    app.session_state["page"] = "Video Analysis"
    app.session_state["operating_mode"] = "Prototype demonstration"
    app.run()
    assert not app.exception
    app.button(key="analyze").click().run()
    assert not app.exception
    context = app.session_state["analysis"]
    assert context["manifest"]["valid_frames"] == 12
    path = Path(context["workspace"]) / "prepared/sequence.npz"
    timestamp = path.stat().st_mtime_ns
    app.run()
    app.radio(key="page").set_value("Extracted Frames").run()
    assert not app.exception
    assert path.stat().st_mtime_ns == timestamp
    assert len(list((tmp_path / "web").rglob("sequence.npz"))) == 1


def test_upload_runs_trained_video_detector_and_preserves_result(
    video, tmp_path, monkeypatch
):
    monkeypatch.setenv("DEEPTRACE_LEGACY_UI", "1")
    monkeypatch.setenv("DEEPTRACE_UI_OUTPUT_ROOT", str(tmp_path / "web"))
    app = AppTest.from_file(str(PROJECT / "app.py"), default_timeout=60)
    app.session_state["upload"] = upload(video, tmp_path)
    app.session_state["page"] = "Video Analysis"
    app.run()
    assert app.selectbox(key="operating_mode").value == "Research inference"
    app.button(key="analyze").click().run()
    assert not app.exception
    context = app.session_state["analysis"]
    assert context["model"]["status"] == "executed"
    assert context["model"]["result"]["class"].lower() in {"real", "fake"}
    assert any("REAL" in item.value for item in app.success) or any(
        "FAKE" in item.value for item in app.error
    )
    artifact = Path(context["model"]["artifact_path"]) / "prediction.json"
    timestamp = artifact.stat().st_mtime_ns
    app.run()
    assert not app.exception and artifact.stat().st_mtime_ns == timestamp
    app.radio(key="page").set_value("CNN Model").run()
    assert not app.exception
    assert any(item.value == "Detection Result" for item in app.subheader)
