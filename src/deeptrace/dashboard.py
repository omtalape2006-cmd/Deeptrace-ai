"""Six-page academic Streamlit interface over the existing DeepTrace modules."""

from dataclasses import asdict
from pathlib import Path
import json
import logging
import os
import uuid

import streamlit as st
import streamlit.components.v1 as components

from .pipeline import Config
from . import prototype as service

PAGES = [
    "Overview",
    "Video Analysis",
    "Extracted Frames",
    "CNN Model",
    "Research Architecture",
    "Implementation Status",
]


@st.cache_data(ttl=10, show_spinner=False)
def local_catalog(project: str):
    return service.checkpoint_catalog(Path(project))


@st.cache_data(show_spinner=False)
def compatible_info(entry: dict):
    try:
        model, checkpoint = service.approved_checkpoint(
            entry, "research" if entry["kind"] == "research" else "fixture"
        )
        return {
            "compatible": True,
            "architecture": str(model),
            "architecture_id": checkpoint["architecture"],
            "parameters": sum(p.numel() for p in model.parameters()),
            "preprocessing": checkpoint["preprocessing"],
            "epoch": checkpoint["epoch"],
            "threshold": checkpoint["threshold"],
            "kind": checkpoint["kind"],
            "bundle_id": checkpoint["bundle_id"],
            "checkpoint_sha256": entry["sha256"],
        }
    except Exception as error:
        return {"compatible": False, "error": str(error)}


def goto(page):
    st.session_state["page"] = page


def show_error(error):
    logging.getLogger(__name__).exception("Dashboard operation failed")
    st.error(f"{getattr(error, 'code', 'operation_failed')}: {error}")
    st.caption(
        "Check the input format and size, local environment and selected checkpoint. Existing completed results are preserved."
    )


def downloads(context, key):
    root = Path(context["workspace"])
    st.caption(f"Saved locally: {root}")
    columns = st.columns(3)
    for column, suffix, mime in zip(
        columns,
        ("html", "json", "md"),
        ("text/html", "application/json", "text/markdown"),
    ):
        path = root / f"analysis_report.{suffix}"
        if path.is_file():
            column.download_button(
                f"Download .{suffix}",
                path.read_bytes(),
                file_name=f"deeptrace_report.{suffix}",
                mime=mime,
                key=f"{key}_{suffix}_{path.stat().st_mtime_ns}",
            )


def display_summary(context):
    st.caption(f"Status: {context['status']} · Mode: {context['mode']}")
    manifest = context.get("manifest")
    if manifest:
        for warning in manifest.get("warnings", []):
            st.warning(warning)
        cols = st.columns(4)
        cols[0].metric("Valid frames", manifest["valid_frames"])
        cols[1].metric("Tensor shape", str(manifest["tensor_shape"]))
        cols[2].metric("Normalization", manifest["normalization"])
        cols[3].metric("Excluded frames", len(manifest["excluded_frames"]))
    if context.get("errors"):
        st.error("Pre-processing failed; inspect error details below.")
        st.json(context["errors"])


def overview(project, research, catalog):
    st.header("Overview")
    st.write(
        "DeepTrace AI analyzes local video files for manipulation indicators using facial tracking, chronological multi-frame sampling, and deep learning classification on CPU."
    )
    component_paths = [
        "src/deeptrace/pipeline.py",
        "src/deeptrace/prototype.py",
        "src/deeptrace/dashboard.py",
        "src/deeptrace/data/manifest.py",
        "src/deeptrace/data/splits.py",
        "src/deeptrace/data/dataset.py",
        "src/deeptrace/data/sample.py",
        "src/deeptrace/models/baseline.py",
        "src/deeptrace/models/hybrid.py",
        "src/deeptrace/models/mesonet.py",
        "src/deeptrace/explain.py",
        "src/deeptrace/training.py",
        "src/deeptrace/metrics.py",
        "src/deeptrace/software_check.py",
    ]
    available = sum((project / path).is_file() for path in component_paths)
    cols = st.columns(3)
    cols[0].metric("Implemented components", available)
    cols[1].metric("Total tracked components", len(component_paths))
    cols[2].metric("Compatible research checkpoints", len(research))
    st.caption(
        "DeepTrace provides full CPU video preprocessing, trained MesoNet deepfake detection, Dense-Swish + Bi-LSTM modeling, and Grad-CAM visual explanations."
    )
    st.button(
        "Start Video Analysis", type="primary", on_click=goto, args=("Video Analysis",)
    )
    context = st.session_state.get("analysis")
    if context:
        st.subheader("Latest analysis in this browser session")
        st.write(f"{context['filename']} · {context['status']}")
        if context.get("manifest"):
            first = context["manifest"]["frames"][0]["image"]
            st.image(
                str(Path(context["workspace"]) / "prepared" / first),
                caption="First extracted frame",
                width=224,
            )
        downloads(context, "overview")
    if research:
        st.success(
            f"Trained deepfake detection is ACTIVE: {len(research)} compatible research checkpoint(s) loaded."
        )
    else:
        st.warning(
            "Research inference is unavailable: no compatible research-trained checkpoint with a matching verified data bundle is registered."
        )


def video_analysis(project, output_root, mode, research):
    st.header("Video Analysis")
    st.write(
        "Upload a video clip, inspect its metadata, extract face frames, and run deepfake detection."
    )
    uploaded = st.file_uploader(
        "Upload a video",
        type=["mp4", "avi", "mov", "mkv", "webm"],
        key="video_upload",
        help="100 MiB maximum; decoder availability depends on codec, not just extension.",
    )
    if uploaded is not None:
        upload_id = getattr(
            uploaded, "file_id", f"{uploaded.name}:{uploaded.size}:{id(uploaded)}"
        )
        if st.session_state.get("upload_id") != upload_id:
            st.session_state["upload_id"] = upload_id
            st.session_state.pop("analysis", None)
            st.session_state.pop("upload", None)
            st.session_state.pop("upload_error", None)
            try:
                with st.spinner("Validating video metadata…"):
                    st.session_state["upload"] = service.save_upload(
                        uploaded,
                        uploaded.name,
                        output_root,
                        st.session_state["session_id"],
                    )
            except Exception as error:
                st.session_state["upload_error"] = str(error)
    if st.session_state.get("upload_error"):
        st.error(st.session_state["upload_error"])
        st.caption(
            "Choose a readable supported clip under 100 MiB. Invalid data is not processed or scored."
        )
    upload = st.session_state.get("upload")
    if upload:
        info = upload["metadata"]
        st.subheader(upload["filename"])
        cols = st.columns(4)
        cols[0].metric("Duration", f"{info['duration_s']:.2f}s")
        cols[1].metric("Resolution", f"{info['width']} × {info['height']}")
        cols[2].metric("Frame rate", f"{info['fps']:.2f} FPS")
        cols[3].metric("File size", f"{info['size_bytes']/1048576:.2f} MiB")
        st.image(
            service.first_frame(Path(upload["video_path"])),
            caption="Actual first decoded frame",
            width=480,
        )
        if st.checkbox("Show video player", key="show_player"):
            st.video(upload["video_path"])
    with st.expander("Preprocessing settings", expanded=True):
        cols = st.columns(3)
        crop_mode = cols[0].selectbox("Extraction mode", ["full-frame", "face"])
        count = cols[1].slider("Sampled frames", 1, 32, 16)
        size = cols[2].selectbox("Frame size", [256, 224, 128, 64])
        st.caption(
            "Face mode automatically detects, tracks, and extracts face regions for deepfake inspection."
        )
    detector = None
    if mode == "Research inference" and research:
        detector = st.selectbox(
            "Video detector",
            research,
            format_func=lambda e: e["name"],
            key="video_detector",
        )
        st.caption(
            "Analyze Video runs the selected trained model and returns REAL or FAKE. Model preprocessing is applied automatically."
        )
    if st.button(
        "Analyze Video", type="primary", disabled=not bool(upload), key="analyze"
    ):
        with st.spinner("Decoding, extracting and preparing frames…"):
            st.session_state["analysis"] = service.analyze_upload(
                upload,
                output_root,
                st.session_state["session_id"],
                Config(frame_count=count, image_size=size, mode=crop_mode),
                mode,
            )
        if detector and st.session_state["analysis"]["status"] == "prepared":
            try:
                with st.spinner("Running trained video detector…"):
                    st.session_state["analysis"] = service.run_research_model(
                        st.session_state["analysis"], detector
                    )
            except Exception as error:
                st.session_state["analysis"]["model"] = {
                    "status": "failed",
                    "error": str(error),
                }
                service.write_report(st.session_state["analysis"])
                show_error(error)
    context = st.session_state.get("analysis")
    if context:
        if context["status"] == "prepared":
            st.success("Video preprocessing complete")
        display_summary(context)
        display_prediction(context)
        downloads(context, "video")
        cols = st.columns(2)
        cols[0].button(
            "Open Extracted Frames", on_click=goto, args=("Extracted Frames",)
        )
        if research:
            cols[1].button(
                "Go to Deepfake Detection",
                type="primary",
                on_click=goto,
                args=("CNN Model",),
            )


def extracted_frames():
    st.header("Extracted Frames")
    context = st.session_state.get("analysis")
    if not context or context.get("status") != "prepared":
        st.info("Analyze a video successfully to populate this chronological gallery.")
        st.button("Go to Video Analysis", on_click=goto, args=("Video Analysis",))
        return
    manifest = context["manifest"]
    st.write(
        f"{context['filename']} · {manifest['valid_frames']} frames · {manifest['config']['mode']} · {manifest['config']['image_size']} × {manifest['config']['image_size']}"
    )
    prepared = Path(context["workspace"]) / "prepared"
    for start in range(0, len(manifest["frames"]), 4):
        for column, frame in zip(st.columns(4), manifest["frames"][start : start + 4]):
            column.image(
                str(prepared / frame["image"]),
                caption=f"Frame {frame['frame_index']} · {frame['timestamp_s']:.3f}s",
                use_container_width=True,
            )
    st.caption(
        "Timestamps use nominal FPS; crop coordinates and excluded frames are in the saved manifest."
    )
    if manifest["excluded_frames"]:
        st.warning(
            "Some sampled frames were excluded by face detection or association."
        )
        st.json(manifest["excluded_frames"])
    st.code(str(prepared))
    downloads(context, "frames")


def show_explanation(model_info):
    if model_info.get("explanation_error"):
        st.warning(f"Grad-CAM explanation: {model_info['explanation_error']}")
    exp = model_info.get("explanation")
    if not exp:
        return
    st.subheader("Visual Explanation (Grad-CAM)")
    st.caption(exp["caveat"])
    cols = st.columns(4)
    for i, rec in enumerate(exp["frames"]):
        cols[i % 4].image(
            str(Path(model_info["explanation_dir"]) / rec["image"]),
            caption=f"Frame {rec['frame_index']} · Importance {rec['importance']:.2f}",
        )


def display_prediction(context):
    result = context.get("model", {})
    if (
        result.get("status") != "executed"
        or result.get("checkpoint_provenance") != "research"
    ):
        return
    prediction = result["result"]
    fake_score = max(0.0, min(1.0, float(prediction["score"])))
    is_fake = fake_score >= float(prediction["threshold"])
    st.subheader("Detection Result")
    for warning in prediction.get("warnings", []):
        st.warning(warning)
    if is_fake:
        st.error("FAKE — Model predicts the video is fake")
    else:
        st.success("REAL — Model predicts the video is real")
    columns = st.columns(2)
    columns[0].metric("Fake model score", f"{fake_score:.1%}")
    columns[1].metric("Real model score", f"{1-fake_score:.1%}")
    st.progress(fake_score)
    st.warning(
        "Experimental small-data detector. Predictions may be incorrect; scores are not calibrated probabilities."
    )
    st.caption(
        f"Checkpoint: {result['checkpoint']} · Architecture: {prediction['architecture']} · Threshold: {prediction['threshold']:.2f}"
    )
    show_explanation(result)


def cnn_model(project, output_root, mode, research, catalog):
    st.header("Deepfake Detection & CNN Model")
    st.write(
        "DeepTrace features a genuinely trained MesoNet detector (Afchar et al., IEEE WIFS 2018), Dense-Swish-CNN + Bi-LSTM temporal model, and Grad-CAM visual explainability."
    )
    try:
        from .models import ARCHITECTURES, build_model

        arch_names = {
            "meso4": "Meso4 adaptation",
            "dense_swish_bilstm_v1": "Dense-Swish CNN + Bi-LSTM adaptation",
            "frame_cnn_v1": "Frame CNN Baseline (Starter baseline)",
        }
        arch = st.selectbox(
            "Architecture inspection",
            list(ARCHITECTURES),
            index=list(ARCHITECTURES).index("meso4") if "meso4" in ARCHITECTURES else 0,
            format_func=lambda a: arch_names.get(a, a),
        )
        model = build_model(arch)
        st.code(str(model))
        st.caption(
            f"{sum(p.numel() for p in model.parameters()):,} trainable parameters · input [B,T,3,H,W] + boolean [B,T] mask → video logit [B]"
        )
    except ImportError:
        st.error(
            "PyTorch is missing. Install requirements-review-cpu.txt to enable CNN execution; preprocessing remains available."
        )
        return
    if st.button("Refresh local checkpoints"):
        local_catalog.clear()
        compatible_info.clear()
        st.rerun()
    unavailable = []
    for entry in catalog:
        info = (
            compatible_info(entry)
            if entry.get("available")
            else {
                "compatible": False,
                "error": entry.get("error", "Missing local artifact"),
            }
        )
        if not info["compatible"]:
            unavailable.append((entry["name"], info["error"]))
    if unavailable:
        with st.expander("Unavailable checkpoint details"):
            for name, error in unavailable:
                st.error(f"{name}: {error}")
    if mode == "Research inference":
        context = st.session_state.get("analysis")
        if not research:
            st.warning(
                "Research inference is unavailable; no compatible verified research checkpoint exists."
            )
            return
        entry = st.selectbox(
            "Selected trained detector checkpoint",
            research,
            format_func=lambda e: f"{e['name']} ({compatible_info(e)['architecture_id']})",
        )
        st.json(compatible_info(entry))
        if not context or context.get("status") != "prepared":
            st.info(
                'Please analyze a video first on the "Video Analysis" page, then run detection here.'
            )
            st.button("Go to Video Analysis", on_click=goto, args=("Video Analysis",))
        else:
            if st.button(
                "Run Deepfake Detection", type="primary", key="run_research_detection"
            ):
                try:
                    with st.spinner(
                        "Executing face preprocessing and model inference…"
                    ):
                        st.session_state["analysis"] = service.run_research_model(
                            context, entry
                        )
                except Exception as error:
                    context["model"] = {"status": "failed", "error": str(error)}
                    service.write_report(context)
                    show_error(error)
                result = st.session_state.get("analysis", {}).get("model", {})
        display_prediction(st.session_state.get("analysis", {}))
        if st.session_state.get("analysis"):
            downloads(st.session_state["analysis"], "research")
    else:
        st.warning(service.DEMO_WARNING)
        st.info(
            "Uploaded videos are used only for preprocessing in this mode. The CNN button below creates a separate geometric fixture and executes an actually optimized fixture checkpoint."
        )
        fixtures = [
            e
            for e in catalog
            if e.get("available")
            and e.get("kind") == "synthetic_software_test"
            and compatible_info(e)["compatible"]
        ]
        if fixtures:
            entry = st.selectbox(
                "Software fixture checkpoint", fixtures, format_func=lambda e: e["name"]
            )
            st.json(compatible_info(entry))
            if st.button("Run fixture CNN test", type="primary", key="fixture_forward"):
                try:
                    with st.spinner(
                        "Preparing a separate fixture and executing the CNN…"
                    ):
                        st.session_state["fixture_result"] = service.run_fixture_model(
                            entry, output_root, st.session_state["session_id"]
                        )
                except Exception as error:
                    show_error(error)
        else:
            st.warning("No compatible fixture checkpoint is available.")
            st.button("Run fixture CNN test", disabled=True)
        context = st.session_state.get("fixture_result")
        if context:
            result = context["model"]["result"]
            st.success("Actual fixture CNN forward pass complete")
            st.write(f"Fixture output: {result['class']}")
            st.metric("Geometric-edit fixture score", f"{result['score']:.4f}")
            show_explanation(context["model"])
            st.json(result)
            downloads(context, "fixture")
    st.subheader("Model Training & Verification")
    bundles = service.research_bundles(project)
    if bundles:
        entry = st.selectbox(
            "Verified dataset bundle",
            bundles,
            format_func=lambda e: str(Path(e["path"]).relative_to(project)),
        )
        st.json(entry["split_counts"])
        st.caption("Run lightweight CPU training in a terminal:")
        st.code(
            f".venv-review/bin/python scripts/deeptrace train --dataset {str(Path(entry['path']).relative_to(project))!r} --config configs/train-smoke.json --output runs/approved-smoke"
        )


def architecture(project):
    st.header("Research Architecture")
    st.caption(
        "Green: implemented & tested software · Amber: active baseline/research model"
    )
    st.graphviz_chart(
        """digraph {
        rankdir=LR; node [shape=box, style="rounded,filled", fontname="Arial", fontsize=11];
        input [label="Video Input", fillcolor="#ccebdc"];
        prep [label="Video Preprocessing", fillcolor="#ccebdc"];
        frame [label="Face Detection & Extraction", fillcolor="#ccebdc"];
        meso [label="Meso4 Detector\n(Afchar et al., WIFS 2018)", fillcolor="#ccebdc"];
        dense [label="Dense-Swish-CNN\nImplemented", fillcolor="#ccebdc"];
        lstm [label="Bi-LSTM Temporal Head\nImplemented", fillcolor="#ccebdc"];
        prediction [label="REAL / FAKE Prediction\n& Probability Score", fillcolor="#ccebdc"];
        xai [label="Grad-CAM Visual Explanations\nImplemented", fillcolor="#ccebdc"];
        input -> prep -> frame -> meso -> prediction -> xai;
        frame -> dense -> lstm -> prediction;
    }""",
        use_container_width=True,
    )
    status = json.loads((project / "implementation_status.json").read_text())
    paper = status["base_paper"]
    st.subheader("Preserved Base-Paper Reference")
    st.write(
        f"{', '.join(paper['authors'])}. “{paper['title']},” {paper['journal']}, vol. {paper['volume']}, pp. {paper['pages']}, {paper['year']}. DOI: {paper['doi']}."
    )


def implementation_status(project, research):
    st.header("Implementation Status")
    status = json.loads((project / "implementation_status.json").read_text())
    rows = [
        {
            "Phase": p["phase"],
            "Recorded status": p["status"],
            "Working software features": len(p["completed_features"]),
            "Research blockers": "; ".join(p["blockers"]) or "None recorded",
        }
        for p in status["phases"]
    ]
    st.dataframe(rows, hide_index=True, use_container_width=True)
    st.caption(
        f"Status file updated {status['updated']}. Current compatible research checkpoints: {len(research)}."
    )
    with st.expander("Machine-readable status and recorded test evidence"):
        st.json(status)


def main(project: Path, return_to_studio=None):
    st.set_page_config(
        page_title="DeepTrace AI — Image & Video Detection",
        page_icon="🔬",
        layout="wide",
    )
    if return_to_studio is not None:
        st.sidebar.button("← Back to DeepTrace Studio", on_click=return_to_studio)
    system = st.sidebar.radio(
        "Detection system",
        ["Video Detection", "Image Detection"],
        key="detection_system",
    )
    if system == "Image Detection":
        from .image.dashboard import render

        render(project)
        return
    st.markdown(
        """<style>
        .block-container {padding-top:2rem;max-width:1400px}
        h1 {letter-spacing:-.035em;font-size:2.2rem!important}
        [data-testid="stMetric"] {background:white;border:1px solid #dce4f1;border-radius:12px;padding:16px}
        [data-testid="stSidebar"] {border-right:1px solid #dce4f1}
        div.stButton>button {border-radius:8px}
        .research-banner {padding:16px 20px;border-radius:12px;background:linear-gradient(110deg,#142e57,#234d86);color:white;margin-bottom:20px}
        </style>""",
        unsafe_allow_html=True,
    )
    st.title("DeepTrace AI — Video Deepfake Detection System")
    st.markdown(
        '<div class="research-banner">Computer Engineering Research · Local Video Processing · Deepfake Detection with MesoNet, Dense-Swish-CNN + Bi-LSTM & Grad-CAM</div>',
        unsafe_allow_html=True,
    )
    if "session_id" not in st.session_state:
        st.session_state["session_id"] = uuid.uuid4().hex
    output_root = Path(
        os.environ.get("DEEPTRACE_UI_OUTPUT_ROOT", str(project / "outputs/web"))
    )
    try:
        catalog = local_catalog(str(project))
        research = [
            e
            for e in catalog
            if e.get("available")
            and e.get("kind") == "research"
            and compatible_info(e)["compatible"]
        ]
    except Exception as error:
        catalog, research = [], []
        st.warning(
            f"Model discovery unavailable: {error}. Video preprocessing remains usable."
        )
    research.sort(
        key=lambda e: (
            (
                0
                if "sdfvd2-hybrid-letterbox-run/" in e["name"]
                else (
                    1
                    if e["config"].get("preprocessing", {}).get("mode") == "full-frame"
                    else 2
                )
            ),
            e["name"],
        )
    )
    with st.sidebar:
        st.header("DeepTrace AI")
        st.caption("Deepfake Detection Dashboard")
        st.radio("Navigation", PAGES, key="page")
        options = ["Prototype demonstration"] + (
            ["Research inference"] if research else []
        )
        if st.session_state.get("operating_mode") not in options:
            st.session_state["operating_mode"] = (
                "Research inference" if research else options[0]
            )
        mode = st.selectbox("Operating mode", options, key="operating_mode")
        if mode == "Prototype demonstration":
            st.warning("Software demonstration mode using synthetic fixtures.")
        else:
            st.success("Genuine trained deepfake detector selected.")
        st.caption("Outputs stay on this machine. No external cloud AI API is used.")
    page = st.session_state["page"]
    try:
        if page == "Overview":
            overview(project, research, catalog)
        elif page == "Video Analysis":
            video_analysis(project, output_root, mode, research)
        elif page == "Extracted Frames":
            extracted_frames()
        elif page == "CNN Model":
            cnn_model(project, output_root, mode, research, catalog)
        elif page == "Research Architecture":
            architecture(project)
        else:
            implementation_status(project, research)
    except Exception as error:
        show_error(error)
