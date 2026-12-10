"""Local dashboard services. All media preparation uses the established pipeline."""

from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
import base64
import html
import json
import logging
import uuid

import cv2

from .common import atomic_json
from .pipeline import Config, PipelineError, file_hash, inspect_video, preprocess

LOG = logging.getLogger(__name__)
DEMO_WARNING = "SOFTWARE DEMONSTRATION ONLY — NOT A VALID DEEPFAKE DETECTION RESULT."
SUPPORTED = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def new_workspace(output_root: Path, session_id: str, purpose: str) -> Path:
    if not session_id.isalnum() or purpose not in {
        "upload",
        "analysis",
        "inference",
        "fixture",
        "training",
    }:
        raise PipelineError("invalid_workspace", "Invalid session workspace identifier")
    path = Path(output_root) / session_id / f"{purpose}-{uuid.uuid4().hex}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def save_upload(
    stream, filename: str, output_root: Path, session_id: str, config=Config()
) -> dict:
    """Stream to a unique local file; no media bytes are returned to session state."""
    name = Path(filename.replace("\\", "/")).name
    suffix = Path(name).suffix.lower()
    if suffix not in SUPPORTED:
        raise PipelineError(
            "unsupported_format",
            "Choose MP4, AVI, MOV, MKV or WEBM; codec support depends on OpenCV",
        )
    path = new_workspace(output_root, session_id, "upload")
    video = path / f"source{suffix}"
    size = 0
    try:
        stream.seek(0)
        with video.open("xb") as destination:
            while chunk := stream.read(1024 * 1024):
                size += len(chunk)
                if size > config.max_file_mb * 1024 * 1024:
                    raise PipelineError(
                        "file_limit",
                        f"Upload exceeds {config.max_file_mb:g} MiB; use a shorter local clip",
                    )
                destination.write(chunk)
        metadata = inspect_video(video, config)
        return {
            "video_path": str(video),
            "workspace": str(path),
            "filename": name,
            "metadata": metadata,
        }
    except Exception as error:
        video.unlink(missing_ok=True)
        atomic_json(
            path / "upload_error.json",
            {
                "status": "error",
                "code": getattr(error, "code", "upload_error"),
                "message": str(error),
                "filename": name,
            },
        )
        raise
    finally:
        stream.seek(0)


def first_frame(path: Path):
    cap = cv2.VideoCapture(str(path))
    try:
        success, frame = cap.read()
        if not success:
            raise PipelineError("decode_error", "Cannot decode video preview")
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


def analyze_upload(
    upload: dict,
    output_root: Path,
    session_id: str,
    config=Config(),
    mode="Prototype demonstration",
) -> dict:
    workspace = new_workspace(output_root, session_id, "analysis")
    context = {
        "workspace": str(workspace),
        "video_path": upload["video_path"],
        "filename": upload["filename"],
        "mode": mode,
        "model": {
            "status": "not_executed",
            "reason": "Preprocessing does not establish a detection result",
        },
    }
    try:
        context["manifest"] = preprocess(
            upload["video_path"], workspace / "prepared", config
        )
        context["status"] = "prepared"
    except Exception as error:
        context.update(
            status="failed",
            errors=[
                {
                    "code": getattr(error, "code", "preprocessing_error"),
                    "message": str(error),
                }
            ],
            metadata=upload["metadata"],
            preprocessing=asdict(config),
        )
        write_report(context)
        LOG.exception("Video preprocessing failed")
        return context
    write_report(context)
    return context


def contained(path: Path, root: Path) -> bool:
    return path.resolve().is_relative_to(root.resolve())


def research_bundles(project: Path) -> list:
    """Only local frozen bundles in recognized data/output directories."""
    from .data.manifest import load_bundle

    found = []
    for folder in (project / "data", project / "outputs"):
        if not folder.exists():
            continue
        for path in sorted(folder.rglob("bundle.json")):
            if not contained(path, project):
                continue
            try:
                bundle, splits, config = load_bundle(path.parent)
                provenance = json.loads((path.parent / "provenance.json").read_text())
                if (
                    bundle["kind"] == "research"
                    and provenance.get("labels_verified") is True
                ):
                    found.append(
                        {
                            "path": str(path.parent),
                            "bundle_id": bundle["bundle_id"],
                            "config": config,
                            "split_counts": {
                                key: len(rows) for key, rows in splits.items()
                            },
                        }
                    )
            except (OSError, ValueError, KeyError, TypeError):
                continue
    return found


def checkpoint_catalog(project: Path) -> list:
    """List local run artifacts, never deserialize arbitrary uploaded checkpoint files."""
    candidates = []
    bundles = {entry["bundle_id"]: entry for entry in research_bundles(project)}
    for folder in (project / "runs", project / "outputs", project / "checkpoints"):
        if not folder.exists():
            continue
        for summary_path in sorted(folder.rglob("summary.json")):
            path = summary_path.parent / "checkpoints" / "best.pt"
            if not path.is_file() or not contained(path, project):
                continue
            entry = {
                "path": str(path.resolve()),
                "name": str(path.relative_to(project)),
                "available": False,
            }
            try:
                summary = json.loads(summary_path.read_text())
                if (
                    path.stat().st_size > 64 * 1024 * 1024
                    or summary.get("status") != "trained"
                    or summary.get("checkpoint_sha256") != file_hash(path)
                ):
                    raise PipelineError(
                        "invalid_checkpoint",
                        "Run summary/checkpoint checksum mismatch or oversized checkpoint",
                    )
                kind = summary.get("kind")
                if kind not in {"research", "synthetic_software_test"}:
                    raise PipelineError(
                        "invalid_checkpoint", "Checkpoint provenance missing"
                    )
                config = json.loads((summary_path.parent / "config.json").read_text())
                if config.get("kind") != kind:
                    raise PipelineError(
                        "invalid_checkpoint", "Run configuration provenance mismatch"
                    )
                if kind == "research" and config.get("bundle_id") not in bundles:
                    raise PipelineError(
                        "research_data_unavailable",
                        "Matching verified research bundle is missing or invalid",
                    )
                entry.update(
                    available=True,
                    kind=kind,
                    sha256=summary["checkpoint_sha256"],
                    config=config,
                )
                if isinstance(summary.get("evaluation_note"), str):
                    entry["evaluation_note"] = summary["evaluation_note"]
            except (OSError, ValueError, KeyError, TypeError) as error:
                entry["error"] = str(error)
            candidates.append(entry)
    return candidates


def approved_checkpoint(entry: dict, purpose: str):
    from .training import load_checkpoint

    if not entry.get("available") or purpose not in {"research", "fixture"}:
        raise PipelineError(
            "checkpoint_unavailable", "Select an available registered local checkpoint"
        )
    expected = "research" if purpose == "research" else "synthetic_software_test"
    if entry.get("kind") != expected:
        raise PipelineError(
            "mode_mismatch",
            "Checkpoint provenance does not match selected operating mode",
        )
    if file_hash(entry["path"]) != entry["sha256"]:
        raise PipelineError(
            "checkpoint_changed", "Checkpoint changed; refresh the local model registry"
        )
    model, checkpoint = load_checkpoint(
        entry["path"], software_test=purpose == "fixture"
    )
    if (
        checkpoint["kind"] != expected
        or checkpoint["bundle_id"] != entry["config"]["bundle_id"]
    ):
        raise PipelineError(
            "invalid_checkpoint", "Checkpoint disagrees with registered run provenance"
        )
    if not 0 < checkpoint["threshold"] < 1:
        raise PipelineError(
            "invalid_checkpoint",
            "Checkpoint threshold must be strictly between zero and one",
        )
    return model, checkpoint


def add_explanation(
    model_result: dict, checkpoint_path, artifact_dir, software_test=False
) -> dict:
    """Best-effort Grad-CAM on the sequence saved by inference; failure never hides the prediction."""
    from .explain import explain_prepared
    from .training import load_checkpoint

    try:
        model, _ = load_checkpoint(checkpoint_path, software_test)
        model_result["explanation"] = explain_prepared(
            model, Path(artifact_dir) / "sequence.npz", Path(artifact_dir) / "explain"
        )
        model_result["explanation_dir"] = str(Path(artifact_dir) / "explain")
    except Exception as error:  # noqa: BLE001
        LOG.exception("Grad-CAM failed")
        model_result["explanation_error"] = str(error)
    return model_result


def run_research_model(context: dict, entry: dict) -> dict:
    """Existing inference handles checkpoint-exact preprocessing in a fresh child output."""
    from .training import predict_video

    _, checkpoint = approved_checkpoint(entry, "research")
    inference = Path(context["workspace"]) / f"research-inference-{uuid.uuid4().hex}"
    result = predict_video(context["video_path"], entry["path"], inference)
    context = dict(context)
    context["mode"] = "Research inference"
    context["model"] = {
        "status": "executed",
        "result": result,
        "checkpoint": entry["name"],
        "checkpoint_provenance": "research",
        "artifact_path": str(inference),
        "preprocessing": checkpoint["preprocessing"],
    }
    add_explanation(context["model"], entry["path"], inference)
    write_report(context)
    return context


def run_fixture_model(entry: dict, output_root: Path, session_id: str) -> dict:
    """Always uses separate generated geometry, never the user's uploaded research video."""
    from .data.sample import create_sample
    from .training import predict_video

    approved_checkpoint(entry, "fixture")
    workspace = new_workspace(output_root, session_id, "fixture")
    create_sample(workspace / "sample", groups=3)
    video = workspace / "sample/videos/fixture_00_1.avi"
    result = predict_video(
        video, entry["path"], workspace / "scored", software_test=True
    )
    context = {
        "status": "prepared",
        "mode": "Prototype demonstration",
        "workspace": str(workspace),
        "filename": video.name,
        "manifest": json.loads((workspace / "scored/manifest.json").read_text()),
        "frame_root": str(workspace / "scored"),
        "model": {
            "status": "executed",
            "result": result,
            "checkpoint": entry["name"],
            "checkpoint_provenance": "synthetic_software_test",
            "artifact_path": str(workspace / "scored"),
        },
    }
    add_explanation(
        context["model"], entry["path"], workspace / "scored", software_test=True
    )
    write_report(context)
    return context


def report_data(context: dict) -> dict:
    manifest = context.get("manifest", {})
    warnings = [
        "Preprocessing success is not evidence that a video is real or fake.",
        "Timestamps are nominal frame-index/FPS values; exact variable-frame-rate timing is unsupported.",
        "Grad-CAM highlights model sensitivity, not verified manipulation regions.",
    ]
    warnings.extend(manifest.get("warnings", []))
    if context["mode"] == "Prototype demonstration":
        warnings.insert(0, DEMO_WARNING)
    if manifest.get("config", {}).get("mode") == "face":
        warnings.append(
            "Starter Haar/box association is not identity recognition; crop quality is unverified on research data."
        )
    if manifest.get("excluded_frames"):
        warnings.append(
            f"{len(manifest['excluded_frames'])} sampled frames were excluded due to face detection/association failures."
        )
    if context["model"].get("checkpoint_provenance") == "research":
        warnings.append(
            "The fake model score is uncalibrated; a research prediction is not automatically reliable or generalizable."
        )
    return {
        "status": context["status"],
        "mode": context["mode"],
        "uploaded_filename": context["filename"],
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "video": manifest.get("video", context.get("metadata", {})),
        "preprocessing": manifest.get("config", context.get("preprocessing", {})),
        "extracted_frames": manifest.get("valid_frames", 0),
        "tensor_shape": manifest.get("tensor_shape"),
        "normalization": manifest.get("normalization"),
        "face_exclusions": manifest.get("excluded_frames", []),
        "cnn": context["model"],
        "errors": context.get("errors", []),
        "warnings": warnings,
        "artifacts": {
            "workspace": context["workspace"],
            "prepared": context.get(
                "frame_root", str(Path(context["workspace"]) / "prepared")
            ),
        },
    }


def write_report(context: dict) -> None:
    root = Path(context["workspace"])
    data = report_data(context)
    atomic_json(root / "analysis_report.json", data)
    (root / "analysis_report.md").write_text(
        "# DeepTrace AI — Video Analysis Report\n\n"
        + "\n\n".join(data["warnings"])
        + "\n\n```json\n"
        + json.dumps(data, indent=2)
        + "\n```\n"
    )
    images = []
    image_root = Path(data["artifacts"]["prepared"])
    for record in context.get("manifest", {}).get("frames", []):
        path = image_root / record["image"]
        if path.is_file() and contained(path, root):
            payload = base64.b64encode(path.read_bytes()).decode()
            images.append(
                f'<figure><img src="data:image/png;base64,{payload}" alt="Extracted frame"><figcaption>Frame {record["frame_index"]} · {record["timestamp_s"]:.3f}s</figcaption></figure>'
            )
    document = (
        '<!doctype html><html lang="en"><head><meta charset="utf-8"><title>DeepTrace AI analysis</title><style>'
        "body{font:15px system-ui;background:#f4f7fb;color:#17253b;max-width:1100px;margin:auto;padding:30px}"
        ".gallery{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px}figure{margin:0}img{width:100%}"
        "pre{white-space:pre-wrap;overflow-wrap:anywhere;background:white;padding:20px;border-radius:10px}.warning{padding:12px;border-left:4px solid #b87915;background:#fff4dd}"
        "</style></head><body><h1>DeepTrace AI — Video Analysis Report</h1>"
        + f'<h2>{html.escape(context["filename"])}</h2>'
        + "".join(
            '<p class="warning">' + html.escape(warning) + "</p>"
            for warning in data["warnings"]
        )
        + "<h2>Actual pipeline output</h2><pre>"
        + html.escape(json.dumps(data, indent=2))
        + "</pre>"
        + '<h2>Chronological frames</h2><div class="gallery">'
        + "".join(images)
        + "</div></body></html>"
    )
    (root / "analysis_report.html").write_text(document)
