"""Independent image page, with no random-model or hardcoded prediction fallback."""

import hashlib
import os
from pathlib import Path
import streamlit as st

from .preprocessing import ImageError, load_image


def render(project):
    st.title("DeepTrace AI — Image Detection")
    st.write(
        "Classify a photograph as REAL, AI_GENERATED or MANIPULATED using the local image model."
    )
    st.warning(
        "Experimental college-project prototype. Small-data training is not sufficient for reliable detection. Scores are uncalibrated and are not forensic evidence."
    )
    override = os.environ.get("DEEPTRACE_IMAGE_CHECKPOINT")
    paths = (
        [Path(override)]
        if override
        else sorted((Path(project) / "outputs/image").glob("**/checkpoints/best.pt"))
    )
    paths = [p for p in paths if p.is_file()]
    checkpoint = (
        st.selectbox(
            "Image checkpoint",
            paths,
            format_func=lambda p: (
                str(p.relative_to(project)) if p.is_relative_to(project) else p.name
            ),
            key="image_checkpoint",
        )
        if paths
        else None
    )
    if checkpoint is None:
        st.error(
            "No trained image checkpoint is available. Prepare labelled image data and train with python -m deeptrace.image train; see docs/IMAGE_DETECTION_GUIDE.md."
        )
    upload = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff"],
        key="image_upload",
    )
    if upload is None:
        st.info(
            "Upload a single still image to begin. Video detection remains available from the sidebar."
        )
        st.button("Analyze Image", disabled=True, key="image_analyze")
        return
    raw = upload.getvalue()
    try:
        original = load_image(raw)
    except (ImageError, OSError, ValueError) as error:
        st.error(str(error))
        return
    st.image(original, caption="Original image (orientation corrected)", width=360)
    # Results are scoped to the exact image and exact checkpoint bytes.
    from .data import sha256

    signature = (
        hashlib.sha256(raw).hexdigest(),
        sha256(checkpoint) if checkpoint else None,
    )
    stored = st.session_state.get("image_result")
    if stored and stored["signature"] != signature:
        del st.session_state["image_result"]
        stored = None
    if st.button("Analyze Image", disabled=checkpoint is None, key="image_analyze"):
        try:
            from .inference import predict

            with st.spinner("Analyzing image and computing Grad-CAM…"):
                result, visuals = predict(raw, checkpoint)
            stored = {"signature": signature, "result": result, "visuals": visuals}
            st.session_state["image_result"] = stored
        except (ImageError, OSError, ValueError, RuntimeError, ImportError) as error:
            st.error(str(error))
            return
    if stored:
        result = stored["result"]
        visuals = stored["visuals"]
        st.subheader("Detection Result")
        if result["predicted_class"] == "REAL":
            st.success("REAL — Model predicts the image is real")
        else:
            st.error("FAKE — Model predicts the image is AI-generated or manipulated")
        st.write(f"Predicted image type: {result['predicted_class']}")
        st.metric("Top class probability", f"{result['confidence']:.1%}")
        st.dataframe(
            [
                {"Class": name, "Probability": p}
                for name, p in result["probabilities"].items()
            ],
            hide_index=True,
            use_container_width=True,
        )
        st.warning(result["warning"])
        columns = st.columns(3)
        for column, name, title in zip(
            columns,
            ("model_view", "heatmap", "overlay"),
            ("Model input crop", "Grad-CAM heatmap", "Grad-CAM overlay"),
        ):
            column.image(visuals[name], caption=title, use_container_width=True)
        st.caption(result["gradcam"]["note"])
