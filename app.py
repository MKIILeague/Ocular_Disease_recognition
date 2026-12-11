"""In-memory Streamlit interface for the paired-eye ODIR research prototype."""

from hashlib import sha256
import json
import os
from pickle import UnpicklingError
from typing import Any

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from scripts.build_patient_manifest import LABELS, ROOT
from scripts.odir_display import DISPLAY_BY_CODE, NO_FINDINGS, cutoff_bar_position, describe_signal_relative_to_cutoff
from src.calibration import BAND_MARGIN, BORDERLINE, FLAGGED, INCONCLUSIVE, NOT_FLAGGED, RESEARCH_RESULT
from src.inference import PhotoPair, VisionEngine, VisionResult, load_vision_engine, model_file_signatures
from src.llm_analyzer import MODEL_V1, SECTIONS, build_vision_payload, generate_clinical_analysis, load_clinical_kb
from src.preprocessing import apply_clahe
from src.quality_gate import LOW_QUALITY, UNSUPPORTED, QualityResult, assess_jpeg
from src.review_export import build_review_exports, clinical_sections

DEMO_IDS = {"Demo pair": 7, "Diffuse haze example": 3, "Low-detail example": 2243}
EYE_LABELS = ("Left eye", "Right eye")
BAND_COLORS = {FLAGGED: "red", BORDERLINE: "orange", NOT_FLAGGED: "gray"}
BAND_PRIORITY = {band: index for index, band in enumerate(BAND_COLORS)}
SIGNAL_COLORS = {FLAGGED: "#B84343", BORDERLINE: "#A75A24"}
STATE_LABELS = {
    UNSUPPORTED: "Unsupported image", LOW_QUALITY: "Image quality too low",
    INCONCLUSIVE: "Inconclusive", RESEARCH_RESULT: "Research result",
}
INCONCLUSIVE_TEXT = {
    "normal_pathology_conflict": "The normal-pattern score and a disease-category score both crossed their flag bands.",
    "borderline_flags_with_degraded_quality": "Only borderline patterns reached a cutoff, and image haze limits interpretation.",
    "paired_and_left_only_disagreement": "The paired and left-only v1 models disagree beyond the demo margin.",
}


@st.cache_resource(max_entries=1, show_spinner=False)
def models(signature: tuple[tuple[int, int] | None, ...]) -> VisionEngine:
    return load_vision_engine()


def demo_pair(selection: str) -> tuple[bytes, bytes]:
    manifest = pd.read_csv(ROOT / "patient_manifest.csv", index_col="ID")
    row = manifest.loc[DEMO_IDS[selection]]
    return (ROOT / row["left_path"]).read_bytes(), (ROOT / row["right_path"]).read_bytes()


def upload_pair() -> tuple[bytes, bytes] | None:
    st.caption("Choose two color fundus JPEGs from the same person, one per eye, up to 16 MB each.")
    left_col, right_col = st.columns(2)
    left = left_col.file_uploader(EYE_LABELS[0], type=["jpg", "jpeg"], key="upload_left")
    right = right_col.file_uploader(EYE_LABELS[1], type=["jpg", "jpeg"], key="upload_right")
    confirmed = st.checkbox("Both photos are from the same person, and the eye sides are correct.")
    if left is None or right is None or not confirmed:
        st.info("Add both photos and confirm the pairing.")
        return None
    return left.getvalue(), right.getvalue()


def show_urgent_banner() -> None:
    kb = load_clinical_kb()
    st.html("""
        <style>
        div[data-testid="stLayoutWrapper"]:has(> .st-key-urgent_banner),
        .st-key-urgent_banner {
            position: sticky;
            top: 3.5rem;
            z-index: 20;
        }
        </style>
    """)
    with st.container(key="urgent_banner"):
        st.warning(f"**Urgent retinal symptoms**  \n{kb['urgent_red_flags']}")


def _zoomed(photo: Image.Image, zoom: float) -> Image.Image:
    return photo.crop((
        round(photo.width * (1 - 1 / zoom) / 2), round(photo.height * (1 - 1 / zoom) / 2),
        round(photo.width * (1 + 1 / zoom) / 2), round(photo.height * (1 + 1 / zoom) / 2),
    ))


def show_photos(photos: PhotoPair, zoom: float) -> None:
    with st.container(key="photo_pair"):
        st.html("""
            <style>
            @media (max-width: 640px) {
                .st-key-photo_pair [data-testid="stHorizontalBlock"] {
                    flex-direction: column;
                }
                .st-key-photo_pair [data-testid="stColumn"] {
                    width: 100%;
                    flex: 1 1 auto;
                }
            }
            </style>
        """)
        for column, photo, side in zip(st.columns(2), photos, EYE_LABELS, strict=True):
            preview = _zoomed(photo, zoom)
            preview.thumbnail((1100, 1100))
            column.image(preview, caption=side, width="stretch")


def _vessel_preview(photo: Image.Image) -> Image.Image:
    preview = photo.copy()
    preview.thumbnail((1100, 1100))
    return apply_clahe(preview)


def show_brightness(photos: PhotoPair) -> None:
    rows = []
    edges = np.linspace(0, 256, 33)
    for side, photo in zip(EYE_LABELS, photos, strict=True):
        sample = ImageOps.grayscale(photo)
        sample.thumbnail((512, 512))
        counts = np.histogram(np.asarray(sample), bins=edges)[0]
        rows.append(pd.DataFrame({
            "Eye": side, "Brightness": edges[:-1] + 4, "Pixel share": counts / counts.sum(),
        }))
    histogram = alt.Chart(pd.concat(rows)).mark_line().encode(
        x=alt.X("Brightness:Q", scale=alt.Scale(domain=[0, 255])),
        y=alt.Y("Pixel share:Q", axis=alt.Axis(format="%")),
        color=alt.Color("Eye:N", scale=alt.Scale(range=["#146C66", "#A75A24"])),
        tooltip=["Eye:N", "Brightness:Q", alt.Tooltip("Pixel share:Q", format=".1%")],
    ).properties(height=180)
    st.altair_chart(histogram, width="stretch")


def show_scores(result: VisionResult, engine: VisionEngine, names: dict[str, str]) -> None:
    rows = [
        {"Code": code, "ODIR category": names[code], "Display label": DISPLAY_BY_CODE[code].display_name,
         "Raw score": score, "Validation cutoff": cutoff, "Diff from cutoff": score - cutoff, "Band": band}
        for code, score, cutoff, band in zip(LABELS, result.scores, engine.thresholds, result.bands, strict=True)
    ]
    baseline = next(row for row in rows if DISPLAY_BY_CODE[row["Code"]].role == "baseline")
    findings = sorted(
        (row for row in rows if DISPLAY_BY_CODE[row["Code"]].role == "finding"),
        key=lambda row: (BAND_PRIORITY[row["Band"]], -row["Diff from cutoff"]),
    )
    flagged = [row["Display label"] for row in findings if row["Band"] == FLAGGED]
    borderline = [row["Display label"] for row in findings if row["Band"] == BORDERLINE]
    summary = NO_FINDINGS
    if flagged:
        noun = "pattern" if len(flagged) == 1 else "patterns"
        summary = f"{len(flagged)} retinal {noun} flagged for follow-up review ({', '.join(flagged)})."
    if borderline:
        summary += f" **Borderline:** {', '.join(borderline)}."
    st.info(summary)
    st.caption(
        "These uncalibrated v1 research scores compare retinal patterns with each category's validation cutoff. "
        "They do not give a medical diagnosis or percentage risk."
        if engine.model_version == MODEL_V1 else
        "These calibrated patient-level model scores are compared with each category's validation cutoff for research use."
    )
    if not flagged:
        st.caption("An eye-care professional can review the photos alongside an eye examination.")

    if flagged or borderline:
        st.caption("The center marker on each bar shows that category’s research cutoff.")
    for row in findings:
        band = row["Band"]
        if band == NOT_FLAGGED:
            continue
        category = DISPLAY_BY_CODE[row["Code"]]
        score, cutoff = row["Raw score"], row["Validation cutoff"]
        position = cutoff_bar_position(score, cutoff)
        with st.container(border=True):
            st.markdown(f"**{category.display_name}**")
            st.badge(band, color=BAND_COLORS[band])
            st.write(category.plain_description)
            st.caption(describe_signal_relative_to_cutoff(score, cutoff, band))
            st.html(f"""
                <div aria-hidden="true" style="position:relative;height:0.5rem;border-radius:1rem;background:#dce6e4;margin:0.5rem 0">
                    <div style="width:{position:.2%};height:100%;border-radius:inherit;background:{SIGNAL_COLORS[band]}"></div>
                    <div style="position:absolute;left:50%;top:-0.2rem;bottom:-0.2rem;width:2px;
                                transform:translateX(-50%);background:#17312f;box-shadow:0 0 0 1px white"></div>
                </div>
            """)
            st.caption(category.eyecare_note)

    not_flagged = [row["Display label"] for row in findings if row["Band"] == NOT_FLAGGED]
    if not_flagged:
        with st.expander(f"Not flagged categories ({len(not_flagged)})"):
            st.markdown("\n".join(f"- {label}" for label in not_flagged))

    with st.expander(baseline["Display label"]):
        reference = DISPLAY_BY_CODE[baseline["Code"]]
        st.write(reference.plain_description)
        st.badge("Research reference", color="gray")
        st.caption(describe_signal_relative_to_cutoff(
            baseline["Raw score"], baseline["Validation cutoff"], baseline["Band"],
        ))

    with st.expander("Technical research scores & validation cutoffs"):
        if engine.model_version == MODEL_V1:
            st.caption("Uncalibrated v1 research scores. The displayed bands use the original v1 validation cutoffs.")
        st.caption(f"The borderline band extends {BAND_MARGIN:.2f} on each side of the cutoff. The upper boundary is flagged.")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def show_review_downloads(quality: tuple[QualityResult, QualityResult], state: str, **details: Any) -> None:
    json_export, markdown = build_review_exports(quality=quality, result_state=state, **details)
    with st.expander("Step 9 clinician review export"):
        st.caption("Review sheet with model and quality results available for this case.")
        left, right = st.columns(2)
        left.download_button("Download JSON", json_export, "odir_clinician_review.json",
                             mime="application/json", on_click="ignore")
        right.download_button("Download Markdown", markdown, "odir_clinician_review.md",
                              mime="text/markdown", on_click="ignore")


def show_clinical_analysis(payload: dict[str, Any], *, public_demo: bool = False) -> dict[str, Any]:
    st.subheader("Grounded clinical analysis")
    backend = "fallback" if public_demo else os.environ.get("ODIR_LLM_BACKEND", "auto")
    api_requested = False
    if backend == "api":
        api_requested = st.button(
            "Send de-identified model results to the configured API",
            help="The request contains model and quality summaries. Photos, identifiers, age, and sex stay local.",
        )
    elif backend not in ("auto", "ollama", "fallback"):
        backend = "auto"
    digest = sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    remembered = st.session_state.get("clinical_report")
    if api_requested or remembered is None or remembered[:2] != (digest, backend):
        requested = "fallback" if backend == "api" and not api_requested else backend
        report = generate_clinical_analysis(payload, backend=requested)
        st.session_state["clinical_report"] = (digest, backend, report)
    else:
        report = remembered[2]
    for section, text in clinical_sections(report).items():
        with st.expander(SECTIONS[section], expanded=section == "bilateral_summary"):
            st.markdown(text)
    return report


def main() -> None:
    st.set_page_config(page_title="ODIR paired-eye research demo", layout="wide")
    public_demo = os.environ.get("ODIR_PUBLIC_DEMO") == "1"
    show_urgent_banner()
    kb = load_clinical_kb()
    names = {entry["code"]: entry["name"] for entry in kb["categories"]}
    st.title("Retinal photo review")
    st.caption(kb["research_disclaimer"])
    st.sidebar.header("Eye care")
    st.sidebar.markdown("An ophthalmologist can review the original photos alongside an eye examination.")
    st.sidebar.markdown(f"[Retinal detachment guidance]({kb['urgent_red_flags_source']})")

    if public_demo:
        st.info("Photos are processed on the demo server. Use only de-identified test photos you are permitted to share.")
        source = "Upload photos"
    else:
        source = st.radio("Photo source", ["Demo photos", "Upload photos"], horizontal=True)
    if source == "Upload photos":
        st.info("In the MSHF benchmark, the experimental gate accepted 128 of 156 images graded unusable.")
        inputs = upload_pair()
        if inputs is None:
            st.session_state.pop("clinical_report", None)
            return
    else:
        choice = st.selectbox("Example", list(DEMO_IDS))
        try:
            inputs = demo_pair(choice)
        except (OSError, KeyError, ValueError):
            st.session_state.pop("clinical_report", None)
            st.error("This demo pair is unavailable. Choose another example or switch to Upload photos.")
            return

    (left_quality, left_photo), (right_quality, right_photo) = map(assess_jpeg, inputs)
    quality = (left_quality, right_quality)
    if left_photo is None or right_photo is None:
        st.session_state.pop("clinical_report", None)
        state = UNSUPPORTED if any(result.status == UNSUPPORTED for result in quality) else LOW_QUALITY
        st.subheader(STATE_LABELS[state])
        for eye, result in zip(EYE_LABELS, quality, strict=True):
            if not result.accepted:
                st.error(f"{eye} · {result.reason}")
        show_review_downloads(quality, state, decision_reason=state)
        return
    photos = (left_photo, right_photo)
    for eye, result in zip(EYE_LABELS, quality, strict=True):
        if result.media_opacity_warning:
            st.warning(f"{eye} · {result.reason}")

    engine: VisionEngine | None = None
    try:
        engine = models(model_file_signatures())
        st.caption("Paired-eye ResNet-18 v1" if engine.model_version == MODEL_V1 else "Paired-eye ConvNeXt-Tiny v2")
        if engine.fallback_note:
            st.info(engine.fallback_note)
        age = sex = None
        if not public_demo:
            with st.expander("Patient context", expanded=engine.age_scaling is not None):
                age_column, sex_column = st.columns(2)
                age = age_column.number_input("Age in years", min_value=0, max_value=120, value=None, step=1)
                sex = sex_column.selectbox("Recorded sex", ["Female", "Male"], index=None, placeholder="Optional")
        if engine.age_scaling is not None and (age is None or sex is None):
            st.session_state.pop("clinical_report", None)
            st.subheader(STATE_LABELS[INCONCLUSIVE])
            st.info("This demo requires a model that scores photos alone." if public_demo else
                    "This model checkpoint requires age and recorded sex before it can score the pair.")
            show_review_downloads(quality, INCONCLUSIVE, model_version=engine.model_version,
                                  decision_reason="demographics_required")
            return
        pair = engine.prepare(photos, age, sex)
        prediction = engine.predict(pair, quality)
    except (OSError, RuntimeError, ValueError, KeyError, UnpicklingError):
        st.session_state.pop("clinical_report", None)
        st.subheader(STATE_LABELS[INCONCLUSIVE])
        st.error("The local model or its thresholds are unavailable.")
        show_review_downloads(quality, INCONCLUSIVE, decision_reason="model_unavailable",
                              model_version=engine.model_version if engine else None)
        return
    if prediction.state != RESEARCH_RESULT:
        st.session_state.pop("clinical_report", None)
        st.subheader(STATE_LABELS[prediction.state])
        st.warning(INCONCLUSIVE_TEXT.get(prediction.reason, "The model deferred this pair."))
        show_review_downloads(quality, prediction.state, model_version=engine.model_version,
                              decision_reason=prediction.reason)
        return

    st.subheader(STATE_LABELS[RESEARCH_RESULT])
    show_scores(prediction, engine, names)
    st.subheader("Retinal photos")
    view = st.radio("Photo view", ["Original", "CLAHE Vessel View", "Grad-CAM Overlay"], horizontal=True)
    zoom = st.slider("Photo zoom", 1.0, 3.0, 1.0, 0.25, format="%.2fx",
                     help="Zoom crops both photos around their centers. Set it to 1× to see the full photos.")
    selected = (
        st.selectbox("Overlay category", LABELS, format_func=lambda code: f"{DISPLAY_BY_CODE[code].display_name} ({code})")
        if view == "Grad-CAM Overlay" else None
    )
    previews = photos
    if view == "CLAHE Vessel View":
        previews = (_vessel_preview(photos[0]), _vessel_preview(photos[1]))
        st.caption("Green-channel contrast enhancement for visual review.")
    if selected is not None:
        st.caption("Regions that influenced this model score. Attribution uses image-relative quadrants.")
    regions = {}
    for code, band in zip(LABELS, prediction.bands, strict=True):
        if band not in (FLAGGED, BORDERLINE) and code != selected:
            continue
        try:
            attribution = engine.explain(pair, photos, code, render=code == selected)
        except (RuntimeError, ValueError):
            if code == selected:
                st.warning("The overlay is unavailable for this result. Original photos are shown.")
        else:
            regions[code] = attribution.regions
            if attribution.overlays is not None:
                previews = attribution.overlays
    show_photos(previews, zoom)
    with st.expander("Compare photo brightness"):
        st.caption("The histogram includes the camera background.")
        show_brightness(photos)

    payload = build_vision_payload(
        model_version=engine.model_version, scores=prediction.scores, thresholds=engine.thresholds,
        bands=prediction.bands, eye_scores=prediction.eye_scores, quality=quality, age=age, sex=sex,
        gradcam_regions=regions,
    )
    report = show_clinical_analysis(payload, public_demo=public_demo)
    show_review_downloads(quality, RESEARCH_RESULT, payload=payload, clinical_report=report)


if __name__ == "__main__":
    main()
