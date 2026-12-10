"""Streamlit interface for local media analysis and checkpoint comparison."""

from base64 import b64encode
from html import escape
import json
import logging
import os
from pathlib import Path
import uuid

import streamlit as st

from . import prototype, studio_analysis as analysis


LOG = logging.getLogger(__name__)
PAGES = (
    "Overview",
    "Video Forensics",
    "Image Detection",
    "Multi-Model Detection Lab",
    "Research & Models",
    "Analysis Reports",
)
EXTENSIONS = {
    "Image": ["jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff"],
    "Video": ["mp4", "avi", "mov", "mkv", "webm"],
}


@st.cache_data(ttl=120, show_spinner="Reading local checkpoints…")
def discover(project, image_override):
    return analysis.catalog(Path(project), image_override)


def navigate(page):
    st.session_state.studio_page = page


def switch_workspace(legacy):
    st.session_state.studio_legacy = legacy


def markup(html):
    st.markdown(html, unsafe_allow_html=True)


def heading(section, title, description):
    markup(
        f'<header class="dt-heading"><p class="dt-kicker">{escape(section)}</p>'
        f'<h1>{escape(title)}</h1><p class="dt-lede">{escape(description)}</p></header>'
    )


def sidebar(models):
    with st.sidebar:
        markup(
            '<div class="dt-brand"><span class="dt-mark" aria-hidden="true"></span>'
            "<strong>DeepTrace <span>AI</span></strong></div>"
            '<p class="dt-brand-sub">MEDIA ANALYSIS WORKSPACE</p>'
        )
        st.radio(
            "Workspace navigation",
            PAGES,
            key="studio_page",
            label_visibility="collapsed",
        )
        st.divider()
        count = sum(model["kind"] == "research" for model in models)
        state = "Local engine ready" if count else "No research checkpoints available"
        markup(
            f'<div class="dt-system"><span class="dt-dot {"dt-offline" if not count else ""}"></span>{state}</div>'
        )
        st.caption("Media is processed on this machine.")
        st.button(
            "Original research tools ↗",
            on_click=switch_workspace,
            args=(True,),
            use_container_width=True,
        )


def research(models, media=None):
    return [
        model
        for model in models
        if model["kind"] == "research" and (media is None or model["media"] == media)
    ]


def overview_example(project):
    """Show a captured model explanation when its local artifacts are available."""
    sample = project / "outputs" / "review-demo" / "verified-fake_vs36"
    images = (
        ("Sampled frame", sample / "frames" / "frame_000000.png"),
        ("Grad-CAM overlay", sample / "explain" / "gradcam_00.png"),
    )
    tiles = []
    try:
        for label, path in images:
            encoded = b64encode(path.read_bytes()).decode("ascii")
            tiles.append(
                f'<div><img src="data:image/png;base64,{encoded}" alt="{label}">'
                f'<span>{label}</span></div>'
            )
    except OSError:
        return ""

    return (
        '<figure class="dt-case"><figcaption>SDFVD2 analysis example</figcaption>'
        f'<div class="dt-case-images">{"".join(tiles)}</div></figure>'
    )


def overview(project, models, recent):
    with st.container(key="dt_hero"):
        example = overview_example(project)
        markup(
            f"""
<header class="dt-hero">
  <div class="dt-hero-copy">
    <p class="dt-kicker">LOCAL IMAGE &amp; VIDEO ANALYSIS</p>
    <h1>DeepTrace <span>AI</span></h1>
    <p>Analyze images and videos locally. Compare model scores and see which regions influenced each prediction.</p>
  </div>
  {example}
</header>"""
        )
        st.button(
            "Compare models",
            type="primary",
            on_click=navigate,
            args=("Multi-Model Detection Lab",),
        )

    st.subheader("Start an analysis")
    for column, kind, title, description in zip(
        st.columns(2),
        ("Video", "Image"),
        ("Video Forensics", "Image Detection"),
        (
            "Inspect video-level predictions, frame scores, and a sampled timeline.",
            "Compare real, AI-generated, and manipulated image scores.",
        ),
    ):
        with column, st.container(border=True, key=f"dt_feature_{kind.lower()}"):
            st.markdown(f"### {title}")
            st.caption(description)
            st.button(
                f"Open {title}", key=f"open_{kind}", on_click=navigate, args=(title,)
            )

    left, right = st.columns([1.2, 1])
    with left, st.container(border=True, key="dt_recent"):
        st.subheader("Recent analysis")
        if not recent:
            st.caption("Analyses from this session will appear here.")
        for record in recent[:3]:
            markup(
                f'<div class="dt-list"><strong>{escape(record["filename"])}</strong>'
                f'<span>{record["media"]} · {len(record["results"])} selected</span></div>'
            )
        if recent:
            st.button(
                "Open analysis reports →", on_click=navigate, args=("Analysis Reports",)
            )
    with right, st.container(border=True, key="dt_inventory"):
        st.subheader("Available models")
        eligible = research(models)
        for kind in EXTENSIONS:
            group = [m for m in eligible if m["media"] == kind]
            names = " · ".join(dict.fromkeys(m["name"] for m in group)) or "Unavailable"
            markup(
                f'<div class="dt-list"><strong>{kind} · {len(group)} checkpoints</strong><span>{escape(names)}</span></div>'
            )
        st.button(
            "Explore research models →", on_click=navigate, args=("Research & Models",)
        )


def label(model):
    return f"{model['name']} · {model['variant']}"


def choose_models(models, key, compare):
    by_id = {m["id"]: m for m in models}
    options = list(by_id)
    if not options:
        st.warning(
            "No compatible research checkpoints are available for this media type."
        )
        return []
    if not compare:
        selected = [
            st.selectbox(
                "Checkpoint",
                options,
                format_func=lambda model_id: label(by_id[model_id]),
                key=f"{key}_single",
            )
        ]
    elif st.checkbox("Select all compatible checkpoints", key=f"{key}_all"):
        selected = options
        for model in models:
            st.caption(label(model))
    else:
        selected = st.multiselect(
            "Checkpoints",
            options,
            default=options[:1],
            format_func=lambda model_id: label(by_id[model_id]),
            key=f"{key}_multi",
        )
    if len(selected) > 1 and models[0]["media"] == "Image":
        st.caption(
            "Image training and resume checkpoints can share weights. Agreement between them is not independent evidence."
        )
    return [by_id[model_id] for model_id in selected]


def upload_preview(upload, media, key, output_root, session_id):
    file_id = upload.file_id
    cached = st.session_state.get(f"{key}_upload")
    if cached and cached["file_id"] == file_id:
        return cached
    if media == "Image":
        from .image.preprocessing import load_image

        raw = upload.getvalue()
        preview = load_image(raw)
        width, height = preview.size
        preview.thumbnail((1200, 1000))
        asset = {
            "file_id": file_id,
            "filename": upload.name,
            "preview": preview,
            "details": {"width": width, "height": height, "size_bytes": len(raw)},
        }
    else:
        video = prototype.save_upload(upload, upload.name, output_root, session_id)
        asset = {
            **video,
            "file_id": file_id,
            "details": video["metadata"],
            "preview": prototype.first_frame(Path(video["video_path"])),
        }
    st.session_state[f"{key}_upload"] = asset
    return asset


def reset_media(key):
    st.session_state[f"{key}_version"] = st.session_state.get(f"{key}_version", 0) + 1
    st.session_state.pop(f"{key}_upload", None)
    st.session_state.pop(f"{key}_latest", None)


def run_analysis(asset, media, source, models, output_root, session_id):
    results = []
    workspace = (
        prototype.new_workspace(output_root, session_id, "inference")
        if media == "Video"
        else None
    )
    with st.status("Analyzing media", expanded=True) as status:
        scanner = st.empty()
        with scanner:
            markup('<div class="dt-scanner" aria-hidden="true"><span></span></div>')
        progress = st.progress(0)
        for index, model in enumerate(models):
            status.update(
                label=f"Running {index + 1} of {len(models)} · {model['name']}"
            )
            try:
                target = workspace / f"model-{index + 1}" if workspace else None
                result = analysis.run_model(model, source, target)
                st.write(f"Completed · {label(model)}")
            except Exception as error:
                LOG.exception("Studio inference failed for %s", model["checkpoint"])
                result = {"error": str(error)}
                st.write(f"Could not complete · {label(model)}")
            results.append({"model": model, **result})
            progress.progress((index + 1) / len(models))
        scanner.empty()
        completed = sum("prediction" in result for result in results)
        status.update(
            label=f"{completed} of {len(models)} checkpoints completed",
            state="complete" if completed else "error",
            expanded=False,
        )
    return analysis.new_analysis(media, asset["filename"], asset["details"], results)


def verdict_class(value):
    if value == "REAL":
        return "dt-real"
    if value in ("FAKE", "MANIPULATED"):
        return "dt-fake"
    return "dt-neutral"


def score_bars(scores):
    for name, value in scores.items():
        percentage = value * 100
        markup(
            f'<div class="dt-score {verdict_class(name)}"><div><span>{escape(name.replace("_", " "))}</span>'
            f"<strong>{percentage:.1f}%</strong></div>"
            f'<div class="dt-track" aria-hidden="true"><span style="width:{percentage:.4f}%"></span></div></div>'
        )


def image_grid(pictures, width=3):
    for start in range(0, len(pictures), width):
        group = pictures[start : start + width]
        for col, (caption, visual) in zip(st.columns(len(group)), group):
            if not isinstance(visual, Path) or visual.is_file():
                col.image(
                    str(visual) if isinstance(visual, Path) else visual,
                    caption=caption,
                    use_container_width=True,
                )


def model_details(model):
    st.json(
        {
            "architecture": model["architecture"],
            "checkpoint_sha256": model["digest"],
            "kind": model["kind"],
            "parameters": model["parameters"],
            "epoch": model["epoch"],
            "class_mapping": model["classes"],
            "decision_threshold": model["threshold"],
            "preprocessing": model["preprocessing"],
            "dataset_bundle": model["bundle"],
        },
        expanded=False,
    )


def result_card(result, key):
    model = result["model"]
    with st.container(border=True, key=f"dt_result_{key}"):
        markup(
            f'<h3 class="dt-card-title">{escape(model["name"])}</h3>'
            f'<p class="dt-checkpoint">{escape(model["checkpoint"])}</p>'
        )
        if "error" in result:
            st.error(result["error"])
        else:
            verdict = result["prediction"]
            markup(
                f'<div class="dt-verdict {verdict_class(verdict)}"><span>{escape(verdict.replace("_", " "))}</span>'
                f'<strong>{result["score"]:.1%}</strong><small>{escape(result["score_label"])}</small></div>'
            )
            score_bars(result["scores"])
            for warning in result.get("warnings", []):
                st.caption(warning)
            explanation = result.get("overlays", [])
            if explanation:
                caption, visual = explanation[0]
                if not isinstance(visual, Path) or visual.is_file():
                    st.image(
                        str(visual) if isinstance(visual, Path) else visual,
                        caption=caption,
                        width=256,
                    )
            with st.expander(
                "Grad-CAM available" if explanation else "Grad-CAM unavailable"
            ):
                if explanation:
                    st.caption(result["explanation"])
                    pictures = list(explanation[1:])
                    if "input_view" in result:
                        pictures.insert(0, ("Model input crop", result["input_view"]))
                    image_grid(pictures)
                else:
                    st.caption("No visual explanation was produced for this run.")
        with st.expander("Technical details"):
            model_details(model)


def show_results(record, key):
    st.subheader("Analysis results")
    st.write(analysis.summarize(record["results"]))
    st.caption(analysis.SCORE_NOTICE)
    for start in range(0, len(record["results"]), 2):
        group = record["results"][start : start + 2]
        for index, (col, result) in enumerate(
            zip(st.columns(len(group)), group), start=start
        ):
            with col:
                result_card(result, f"{key}_{index}")
    frame_results = {
        str(index): result
        for index, result in enumerate(record["results"])
        if result.get("frames")
    }
    if frame_results:
        st.subheader("Sampled frame timeline")
        selected = st.selectbox(
            "Show frames for",
            list(frame_results),
            format_func=lambda item: label(frame_results[item]["model"]),
            key=f"{key}_timeline_model",
        )
        frames = frame_results[selected]["frames"]
        frame_scores = frame_results[selected].get("frame_scores", [])
        if frame_scores:
            st.dataframe(frame_scores, hide_index=True)
        st.caption("Times are estimated from frame index and the container frame rate.")
        if len(frames) > 1:
            frame_index = st.select_slider(
                "Sample time",
                list(range(len(frames))),
                format_func=lambda i: f"{frames[i]['timestamp_s']:.2f} s",
                key=f"{key}_timeline_{selected}",
            )
            frame = frames[frame_index]
            if frame["path"].is_file():
                st.image(
                    str(frame["path"]),
                    caption=f"Frame {frame['frame_index']} · {frame['timestamp_s']:.2f} s",
                    width=310,
                )
        image_grid(
            [(f"{frame['timestamp_s']:.2f} s", frame["path"]) for frame in frames],
            width=4,
        )


def detect(page, models, output_root, session_id):
    lab = page == "Multi-Model Detection Lab"
    heading(
        "DETECTION LAB" if lab else "MEDIA ANALYSIS",
        page,
        (
            "Run the same media through compatible checkpoints and compare their outputs."
            if lab
            else "Select a checkpoint, inspect its prediction, and see which areas influenced the result."
        ),
    )
    if lab:
        media = st.radio(
            "Media type", list(EXTENSIONS), horizontal=True, key="studio_lab_media"
        )
    else:
        media = "Image" if page == "Image Detection" else "Video"
    key = f"studio_{'lab' if lab else 'detect'}_{media.lower()}"
    version = st.session_state.get(f"{key}_version", 0)
    preview_column, controls = st.columns([1.28, 1])
    asset = None
    with preview_column, st.container(border=True, key="dt_media"):
        st.subheader(f"{media} preview")
        upload = st.file_uploader(
            f"Upload {'an image' if media == 'Image' else 'a video'}",
            type=EXTENSIONS[media],
            key=f"{key}_file_{version}",
            help="Up to 20 MiB for an image or 100 MiB for a video.",
        )
        if upload:
            try:
                asset = upload_preview(upload, media, key, output_root, session_id)
            except Exception as error:
                st.error(str(error))
        if asset:
            st.image(asset["preview"], use_container_width=True)
            details = asset["details"]
            dimensions = f"{details['width']} × {details['height']}"
            if media == "Video":
                dimensions += (
                    f" · {details['duration_s']:.2f} s · {details['fps']:.2f} fps"
                )
            markup(
                f'<p class="dt-checkpoint">{escape(asset["filename"])} · {dimensions}</p>'
            )
            if media == "Video" and st.checkbox(
                "Show video player", key=f"{key}_player"
            ):
                st.video(asset["video_path"])
        elif not upload:
            markup(
                '<div class="dt-empty-preview"><span aria-hidden="true"></span>Media preview appears here</div>'
            )
    with controls, st.container(border=True, key="dt_configuration"):
        st.subheader("Model selection")
        compare = (
            lab
            or st.radio(
                "Analysis mode",
                ["Single model", "Compare models"],
                horizontal=True,
                key=f"{key}_mode",
            )
            == "Compare models"
        )
        selected = choose_models(research(models, media), key, compare)
        st.caption(
            "Each model uses its own saved input policy. Face-based models require a detected face."
        )
        for model in selected:
            if "evaluation_note" in model:
                st.warning(model["evaluation_note"])
        clicked = st.button(
            "Run comparison" if compare else f"Analyze {media.lower()}",
            type="primary",
            disabled=not (asset and selected),
            use_container_width=True,
            key=f"{key}_run",
        )
        if asset:
            st.button(
                "Analyze another file",
                on_click=reset_media,
                args=(key,),
                key=f"{key}_reset",
            )
        quick_result = st.empty()
    if clicked:
        try:
            source = upload.getvalue() if media == "Image" else asset["video_path"]
            record = run_analysis(
                asset, media, source, selected, output_root, session_id
            )
        except OSError as error:
            st.error(f"Could not open the local analysis workspace: {error}")
        else:
            st.session_state[f"{key}_latest"] = (asset["file_id"], record)
            remember_analysis(record)
    saved = st.session_state.get(f"{key}_latest")
    if asset and saved and saved[0] == asset["file_id"]:
        record = saved[1]
        with quick_result.container():
            st.markdown("**Latest result for this file**")
            for result in record["results"]:
                if "prediction" in result:
                    verdict = result["prediction"]
                    markup(
                        f'<div class="dt-quick {verdict_class(verdict)}">'
                        f'<span>{escape(label(result["model"]))}</span>'
                        f'<strong>{escape(verdict.replace("_", " "))}</strong></div>'
                    )
        show_results(record, f"{key}_{record['id']}")
        st.button(
            "View analysis report →",
            on_click=navigate,
            args=("Analysis Reports",),
            key=f"{key}_report",
        )


def remember_analysis(record):
    recent = st.session_state.setdefault("studio_recent", [])
    recent.insert(0, record)
    del recent[8:]


def model_library(models, unavailable):
    heading(
        "CHECKPOINT CATALOG",
        "Research & Models",
        "Explore the architectures, compatible media, training provenance, and input policies.",
    )
    if st.button("Refresh local checkpoints"):
        discover.clear()
        st.rerun()
    st.caption(analysis.SCORE_NOTICE)
    for tab, media in zip(
        st.tabs(["Image models", "Video models", "Software fixtures"]),
        ("Image", "Video", None),
    ):
        with tab:
            pool = (
                research(models, media)
                if media
                else [m for m in models if m["kind"] != "research"]
            )
            if not media:
                st.info(
                    "Software fixtures score synthetic examples in the original research tools."
                )
            if not pool:
                st.caption("No compatible checkpoints in this category.")
            for start in range(0, len(pool), 2):
                group = pool[start : start + 2]
                for column, model in zip(st.columns(len(group)), group):
                    with column, st.container(border=True):
                        st.subheader(model["name"])
                        st.caption(model["checkpoint"])
                        st.write(model["description"])
                        if model["architecture"] == "meso4":
                            st.caption(
                                "The checkpoint is compatible. Its historical training data could not be reproduced from local files."
                            )
                        with st.expander("Checkpoint and input policy"):
                            model_details(model)
            if media and pool:
                st.button(
                    f"Compare {media.lower()} models →",
                    key=f"library_{media}",
                    on_click=open_lab,
                    args=(media,),
                )
    if unavailable:
        with st.expander("Unavailable checkpoint details"):
            for name, reason in unavailable:
                st.write(f"{name} · {reason}")


def open_lab(media):
    st.session_state.studio_lab_media = media
    navigate("Multi-Model Detection Lab")


def reports(recent):
    heading(
        "SESSION HISTORY",
        "Analysis Reports",
        "Review completed runs and export the selected models, scores, and visual explanations.",
    )
    if not recent:
        st.info("Run an analysis to create a report in this session.")
        st.button(
            "Open Detection Lab →",
            on_click=navigate,
            args=("Multi-Model Detection Lab",),
        )
        return
    index = st.selectbox(
        "Analysis",
        list(range(len(recent))),
        format_func=lambda i: f"{recent[i]['filename']} · {recent[i]['created']} · #{i + 1}",
    )
    record = recent[index]
    export = analysis.report_record(record)
    with st.container(border=True):
        st.subheader(record["filename"])
        st.caption(f"{record['media']} · {record['created']}")
        cols = st.columns(2)
        cols[0].download_button(
            "Download HTML report",
            analysis.html_report(record, export),
            file_name="deeptrace-analysis.html",
            mime="text/html",
            use_container_width=True,
        )
        cols[1].download_button(
            "Download JSON report",
            json.dumps(export, ensure_ascii=False, indent=2),
            file_name="deeptrace-analysis.json",
            mime="application/json",
            use_container_width=True,
        )
        with st.expander("Media information"):
            st.json(record["details"])
    show_results(record, f"report_{record['id']}")


def main(project):
    if st.session_state.get("studio_legacy"):
        from .dashboard import main as legacy_main

        legacy_main(project, return_to_studio=lambda: switch_workspace(False))
        return
    st.set_page_config(
        page_title="DeepTrace AI | Media Analysis",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    markup("<style>" + Path(__file__).with_suffix(".css").read_text() + "</style>")
    models, unavailable = discover(
        str(project), os.environ.get("DEEPTRACE_IMAGE_CHECKPOINT")
    )
    sidebar(models)
    page = st.session_state.studio_page
    recent = st.session_state.get("studio_recent", [])
    if page == "Overview":
        overview(project, models, recent)
    elif page == "Research & Models":
        model_library(models, unavailable)
    elif page == "Analysis Reports":
        reports(recent)
    else:
        session_id = st.session_state.setdefault("studio_session_id", uuid.uuid4().hex)
        output_root = Path(
            os.environ.get("DEEPTRACE_UI_OUTPUT_ROOT", project / "outputs/web")
        )
        detect(page, models, output_root, session_id)
