"""Adapt existing DeepTrace checkpoint and inference APIs for the Studio."""

import base64
from collections import Counter
from datetime import datetime, timezone
from html import escape
from io import BytesIO
import json
from math import isfinite
from pathlib import Path
import uuid

from . import prototype
from .pipeline import file_hash


MODELS = {
    "image_efficientnet_b0_v1": (
        "EfficientNet-B0",
        "A torchvision feature extractor with a three-class head for still images.",
    ),
    "frame_cnn_v1": (
        "Frame CNN",
        "Three convolution stages score sampled frames. The model averages the valid frame logits.",
    ),
    "dense_swish_bilstm_v1": (
        "Dense-Swish CNN + Bi-LSTM",
        "A compact dense encoder and bidirectional LSTM combine appearance and frame order.",
    ),
    "transfer_video_cnn_v1": (
        "EfficientNet Video",
        "A frame classifier trained on frozen ImageNet texture and appearance features.",
    ),
    "texture_cnn_v1": (
        "Texture CNN",
        "Scores local detail and high-pass residuals across sampled frames.",
    ),
    "meso4": (
        "Meso4",
        "A four-block convolutional adaptation that averages scores from detected face crops.",
    ),
}

SCORE_NOTICE = "Experimental model scores are uncalibrated. Predictions and heatmaps are not proof of authenticity or manipulation."


def checkpoint_info(model, checkpoint, path, project, media, digest, entry=None):
    architecture = checkpoint["architecture"]
    name, description = MODELS[architecture]
    relative = (
        path.relative_to(project).as_posix()
        if path.is_relative_to(project)
        else path.name
    )
    variant = (
        path.parent.parent.name if path.parent.name == "checkpoints" else path.stem
    )
    if path.name == "last.pt":
        variant += " (resume)"
    return {
        "id": str(path),
        "name": name,
        "description": description,
        "variant": variant,
        "checkpoint": relative,
        "digest": digest,
        "media": media,
        "architecture": architecture,
        "kind": checkpoint["kind"],
        "epoch": checkpoint["epoch"],
        "bundle": checkpoint["bundle_id"],
        "parameters": sum(p.numel() for p in model.parameters()),
        "preprocessing": checkpoint["preprocessing"],
        "threshold": checkpoint.get("threshold"),
        "classes": checkpoint.get("classes", checkpoint.get("label_mapping")),
        "entry": entry,
        **(
            {"evaluation_note": entry["evaluation_note"]}
            if entry and "evaluation_note" in entry
            else {}
        ),
    }


def catalog(project, image_override=None):
    """Only expose inference-compatible models after strict loading."""
    models, unavailable = [], []
    for entry in prototype.checkpoint_catalog(project):
        try:
            purpose = "research" if entry.get("kind") == "research" else "fixture"
            model, checkpoint = prototype.approved_checkpoint(entry, purpose)
            models.append(
                checkpoint_info(
                    model,
                    checkpoint,
                    Path(entry["path"]),
                    project,
                    "Video",
                    entry["sha256"],
                    entry,
                )
            )
        except Exception as error:
            unavailable.append((entry["name"], entry.get("error", str(error))))
    # Preserve the preferred video option from the existing dashboard.
    models.sort(
        key=lambda m: (
            "sdfvd2-hybrid-letterbox-run/" not in m["checkpoint"],
            m["preprocessing"]["mode"] != "full-frame",
            m["checkpoint"],
        )
    )
    paths = (
        [Path(image_override).expanduser().resolve()]
        if image_override
        else sorted(
            p
            for p in (project / "outputs/image").glob("**/checkpoints/*.pt")
            if p.name in ("best.pt", "last.pt")
        )
    )
    for path in paths:
        try:
            from .image.model import load_checkpoint

            digest = file_hash(path)
            model, checkpoint = load_checkpoint(path, allow_fixture=True)
            models.append(
                checkpoint_info(model, checkpoint, path, project, "Image", digest)
            )
        except Exception as error:
            unavailable.append((path.name, str(error)))
    defaults_file = project / "configs" / "inference-defaults.json"
    if defaults_file.is_file():
        try:
            defaults = json.loads(defaults_file.read_text())
            for model in models:
                preference = defaults.get(model["media"], {})
                model["preferred"] = (
                    preference.get("checkpoint") == model["checkpoint"]
                    and preference.get("sha256") == model["digest"]
                )
                if model["preferred"] and isinstance(
                    preference.get("evaluation_note"), str
                ):
                    model["evaluation_note"] = preference["evaluation_note"]
            models.sort(key=lambda model: not model.get("preferred", False))
        except (OSError, ValueError, AttributeError):
            pass  # Optional preferences must not hide the available models.
    return models, unavailable


def run_model(model, source, workspace=None):
    """Keep checkpoint settings in the existing pipeline and normalize presentation fields."""
    if model["kind"] != "research":
        raise ValueError("This checkpoint is restricted to software fixtures.")
    path = Path(model["id"])
    if file_hash(path) != model["digest"]:
        raise ValueError("Checkpoint changed. Refresh the model catalog and try again.")
    if model["media"] == "Image":
        from .image.inference import predict

        prediction, visuals = predict(source, path)
        if prediction["checkpoint_sha256"] != model["digest"]:
            raise ValueError("Checkpoint changed during inference.")
        return {
            "prediction": prediction["predicted_class"],
            "score": prediction["confidence"],
            "score_label": "Top class score",
            "scores": prediction["probabilities"],
            "input_view": visuals["model_view"],
            "overlays": [
                ("Grad-CAM overlay", visuals["overlay"]),
                ("Heatmap", visuals["heatmap"]),
            ],
            "explanation": prediction["gradcam"]["note"],
        }
    from .inference import predict_video

    target = workspace
    prediction = predict_video(source, path, target)
    if prediction["checkpoint_sha256"] != model["digest"]:
        raise ValueError("Checkpoint changed during inference.")
    score = prediction["score"]
    if not isfinite(score) or not 0 <= score <= 1:
        raise ValueError("Model returned an invalid score.")
    manifest = json.loads((target / "manifest.json").read_text())
    explanation = prediction.get("explanation") or {}
    frames = [
        {**frame, "path": target / frame["image"]} for frame in manifest["frames"]
    ]
    return {
        "prediction": prediction["class"].upper(),
        "score": score,
        "score_label": "Fake model score",
        "scores": {"REAL": 1 - score, "FAKE": score},
        "frames": frames,
        "frame_scores": prediction.get("frame_scores", []),
        "overlays": [
            (f"Frame {frame['frame_index']}", target / "explain" / frame["image"])
            for frame in explanation.get("frames", [])
        ],
        "explanation": explanation.get("caveat"),
        "warnings": prediction.get("warnings", []),
    }


def summarize(results):
    counts = Counter(r["prediction"] for r in results if "prediction" in r)
    completed = sum(counts.values())
    failures = len(results) - completed
    if not counts:
        summary = "No model completed this analysis."
    elif completed == 1:
        summary = f"One model returned {next(iter(counts))}."
    elif len(counts) == 1:
        summary = (
            f"All {completed} completed checkpoints returned {next(iter(counts))}."
        )
    else:
        summary = (
            "Predictions differ. "
            + ", ".join(f"{name}: {count}" for name, count in counts.items())
            + "."
        )
    if failures:
        summary += (
            f" {failures} of {len(results)} selected checkpoints could not complete."
        )
    return summary


def report_record(analysis):
    rows = []
    for result in analysis["results"]:
        model = result["model"]
        row = {
            key: model[key]
            for key in (
                "name",
                "architecture",
                "checkpoint",
                "digest",
                "kind",
                "epoch",
                "bundle",
                "preprocessing",
                "threshold",
            )
        }
        for key in (
            "prediction",
            "score",
            "score_label",
            "scores",
            "error",
            "warnings",
            "frame_scores",
        ):
            if key in result:
                row[key] = result[key]
        if "evaluation_note" in model:
            row["evaluation_note"] = model["evaluation_note"]
        row["grad_cam"] = [label for label, _ in result.get("overlays", [])]
        row["frames"] = [
            {key: frame[key] for key in ("frame_index", "timestamp_s", "crop_xywh")}
            for frame in result.get("frames", [])
        ]
        rows.append(row)
    return {
        "created_utc": analysis["created"],
        "media": analysis["media"],
        "filename": analysis["filename"],
        "media_details": analysis["details"],
        "summary": summarize(analysis["results"]),
        "score_notice": SCORE_NOTICE,
        "models": rows,
    }


def html_report(analysis, record):
    from PIL import Image

    def chart_images(result):
        images = []
        for label, visual in result.get("overlays", []):
            if isinstance(visual, Path):
                if not visual.is_file():
                    continue
                with Image.open(visual) as source:
                    image = source.convert("RGB")
            else:
                image = visual.convert("RGB")
            buffer = BytesIO()
            image.thumbnail((360, 360))
            image.save(buffer, format="JPEG", quality=84)
            data = base64.b64encode(buffer.getvalue()).decode("ascii")
            images.append(
                f'<figure><img src="data:image/jpeg;base64,{data}" alt="{escape(label)}"><figcaption>{escape(label)}</figcaption></figure>'
            )
        return "".join(images)

    sections = []
    for result, row in zip(analysis["results"], record["models"]):
        verdict = row.get("prediction", "Unavailable")
        outcome = (
            "real"
            if verdict == "REAL"
            else "fake" if verdict in ("FAKE", "MANIPULATED") else ""
        )
        if "score" in row:
            score = f'<p>{escape(row["score_label"])} <strong>{row["score"]:.1%}</strong></p>'
        else:
            score = f'<p>{escape(row["error"])}</p>'
        payload = escape(json.dumps(row, ensure_ascii=False, indent=2))
        sections.append(
            f'<article><h2>{escape(row["name"])}</h2><p>{escape(row["checkpoint"])}</p>'
            f'<h3 class="{outcome}">{escape(verdict)}</h3>{score}<div class="figures">{chart_images(result)}</div>'
            f"<details><summary>Prediction and technical details</summary><pre>{payload}</pre></details></article>"
        )
    details = escape(json.dumps(record["media_details"], ensure_ascii=False, indent=2))
    return f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>DeepTrace AI · Analysis Report</title>
<style>
body{{font:16px/1.55 system-ui,sans-serif;background:#f7f8f6;color:#171917;margin:0}}
main{{max-width:960px;margin:auto;padding:3rem 1.25rem}}
article{{background:white;border:1px solid #e5e8e3;border-radius:16px;padding:1.5rem;margin:1rem 0}}
h1,h2,h3{{line-height:1.2}}h3.real{{color:#315c46}}h3.fake{{color:#a83b3b}}
pre{{white-space:pre-wrap;overflow-wrap:anywhere;font-size:.8rem}}
.figures{{display:flex;flex-wrap:wrap;gap:1rem}}figure{{width:160px;margin:0 0 1rem}}img{{width:100%;border-radius:8px}}
</style><main><p>DEEPTRACE AI / ANALYSIS REPORT</p>
<h1>{escape(record["filename"])}</h1><p>{escape(record["created_utc"])} · {escape(record["media"])}</p>
<h2>{escape(record["summary"])}</h2><p>{escape(SCORE_NOTICE)}</p>
<details><summary>Media information</summary><pre>{details}</pre></details>{''.join(sections)}</main></html>"""


def new_analysis(media, filename, details, results):
    return {
        "id": uuid.uuid4().hex,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "media": media,
        "filename": filename,
        "details": details,
        "results": results,
    }
