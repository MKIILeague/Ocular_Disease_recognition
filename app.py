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
from scripts.inspection_ui import BAND_COLORS, EYE_LABELS, PATTERN_KEY, apply_styles, inspection_workspace, select_pattern
from scripts.odir_display import DISPLAY_BY_CODE, NO_FINDINGS, describe_signal_relative_to_cutoff
from src.calibration import BAND_MARGIN, BORDERLINE, FLAGGED, INCONCLUSIVE, NOT_FLAGGED, RESEARCH_RESULT
from src.inference import PairAttribution, PhotoPair, VisionEngine, VisionResult, load_vision_engine, model_file_signatures
from src.llm_analyzer import MODEL_V1, SECTIONS, build_vision_payload, generate_clinical_analysis, load_clinical_kb
from src.quality_gate import LOW_QUALITY, UNSUPPORTED, QualityResult, assess_jpeg
from src.review_export import build_review_exports, clinical_sections

DEMO_IDS = {"Demo pair": 7, "Diffuse haze example": 3, "Low-detail example": 2243}
BAND_PRIORITY = {band: index for index, band in enumerate(BAND_COLORS)}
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


def score_rows(result: VisionResult, engine: VisionEngine, categories: dict[str, dict]) -> tuple[list[dict], list[dict]]:
    rows = [
        {"Code": code, "ODIR category": categories[code]["name"], "Display label": DISPLAY_BY_CODE[code].display_name,
         "Raw score": score, "Validation cutoff": cutoff, "Diff from cutoff": score - cutoff, "Band": band}
        for code, score, cutoff, band in zip(LABELS, result.scores, engine.thresholds, result.bands, strict=True)
    ]
    findings = sorted(
        (row for row in rows if DISPLAY_BY_CODE[row["Code"]].role == "finding"),
        key=lambda row: (BAND_PRIORITY[row["Band"]], -row["Diff from cutoff"]),
    )
    return rows, findings


def show_findings_summary(findings: list[dict], model_version: str) -> None:
    flagged = [row["Display label"] for row in findings if row["Band"] == FLAGGED]
    borderline = [row["Display label"] for row in findings if row["Band"] == BORDERLINE]
    summary = "No finding reached the flagged band." if borderline else NO_FINDINGS
    if flagged:
        noun = "pattern" if len(flagged) == 1 else "patterns"
        summary = f"{len(flagged)} retinal {noun} flagged for follow-up review ({', '.join(flagged)})."
    if borderline:
        summary += f" **Borderline:** {', '.join(borderline)}."
    st.info(summary)
    st.caption(
        "These uncalibrated v1 research scores compare retinal patterns with each category's validation cutoff. "
        "They do not give a medical diagnosis or percentage risk."
        if model_version == MODEL_V1 else
        "These calibrated patient-level model scores are compared with each category's validation cutoff for research use."
    )
    if not flagged:
        st.caption("An eye-care professional can review the photos alongside an eye examination.")


def show_score_details(
    rows: list[dict], findings: list[dict], model_version: str, selected: str | None, coordinates: dict[str, str],
) -> None:
    st.subheader("All finding categories")
    st.caption("Choose a finding to update the [retinal inspection viewer](#retinal-inspection) above.")
    for row in findings:
        code, band = row["Code"], row["Band"]
        with st.container(border=True):
            name, action = st.columns((4, 1))
            name.markdown(f"**{row['Display label']}**")
            name.badge(band, color=BAND_COLORS[band])
            action.button("Selected" if selected == code else "Inspect", key=f"inspect_{code}",
                          disabled=selected == code, on_click=select_pattern, args=(code,),
                          help=f"Inspect {row['Display label']} in the viewer above", width="stretch")

    baseline = next(row for row in rows if row["Code"] == "N")
    with st.expander(baseline["Display label"]):
        reference = DISPLAY_BY_CODE[baseline["Code"]]
        st.write(reference.plain_description)
        st.badge("Research reference", color="gray")
        st.caption(describe_signal_relative_to_cutoff(
            baseline["Raw score"], baseline["Validation cutoff"], baseline["Band"],
        ))

    with st.expander("Technical research scores & validation cutoffs"):
        if model_version == MODEL_V1:
            st.caption("Uncalibrated v1 research scores. The displayed bands use the original v1 validation cutoffs.")
        st.caption(f"The borderline band extends {BAND_MARGIN:.2f} on each side of the cutoff. The upper boundary is flagged.")
        st.caption("Focus coordinates (x, y) are normalized to the full photo and shown for the inspected category only.")
        table = pd.DataFrame(rows)
        for side in EYE_LABELS:
            table[f"{side} focus (x, y)"] = [coordinates.get(side) if code == selected else None for code in table["Code"]]
        st.dataframe(table, hide_index=True, width="stretch")


def clear_case() -> None:
    for key in ("clinical_report", "inspection_case", "inspection_attribution", PATTERN_KEY):
        st.session_state.pop(key, None)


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
    apply_styles()
    show_urgent_banner()
    kb = load_clinical_kb()
    categories = {entry["code"]: entry for entry in kb["categories"]}
    with st.container(key="retinal_header"):
        st.caption("ODIR-5K · PAIRED-EYE RESEARCH DEMO")
        st.title("Retinal photo review")
        st.caption(kb["research_disclaimer"])
        status = st.container()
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
            clear_case()
            return
    else:
        choice = st.selectbox("Example", list(DEMO_IDS))
        try:
            inputs = demo_pair(choice)
        except (OSError, KeyError, ValueError):
            clear_case()
            st.error("This demo pair is unavailable. Choose another example or switch to Upload photos.")
            return

    (left_quality, left_photo), (right_quality, right_photo) = map(assess_jpeg, inputs)
    quality = (left_quality, right_quality)
    if left_photo is None or right_photo is None:
        clear_case()
        state = UNSUPPORTED if any(result.status == UNSUPPORTED for result in quality) else LOW_QUALITY
        status.badge(STATE_LABELS[state], color="red")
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
        with status:
            model_status, quality_status = st.columns(2)
            model_status.badge("ResNet-18 v1" if engine.model_version == MODEL_V1 else "ConvNeXt-Tiny v2", color="blue")
            has_haze = any(result.media_opacity_warning for result in quality)
            quality_status.badge("Quality check passed with haze warning" if has_haze else "Quality check passed",
                                 color="orange" if has_haze else "green")
        if engine.fallback_note:
            st.info(engine.fallback_note)
        age = sex = None
        if not public_demo:
            with st.expander("Patient context", expanded=engine.age_scaling is not None):
                age_column, sex_column = st.columns(2)
                age = age_column.number_input("Age in years", min_value=0, max_value=120, value=None, step=1)
                sex = sex_column.selectbox("Recorded sex", ["Female", "Male"], index=None, placeholder="Optional")
        if engine.age_scaling is not None and (age is None or sex is None):
            clear_case()
            st.subheader(STATE_LABELS[INCONCLUSIVE])
            st.info("This demo requires a model that scores photos alone." if public_demo else
                    "This model checkpoint requires age and recorded sex before it can score the pair.")
            show_review_downloads(quality, INCONCLUSIVE, model_version=engine.model_version,
                                  decision_reason="demographics_required")
            return
        pair = engine.prepare(photos, age, sex)
        prediction = engine.predict(pair, quality)
    except (OSError, RuntimeError, ValueError, KeyError, UnpicklingError):
        clear_case()
        st.subheader(STATE_LABELS[INCONCLUSIVE])
        st.error("The local model or its thresholds are unavailable.")
        show_review_downloads(quality, INCONCLUSIVE, decision_reason="model_unavailable",
                              model_version=engine.model_version if engine else None)
        return
    if prediction.state != RESEARCH_RESULT:
        clear_case()
        st.subheader(STATE_LABELS[prediction.state])
        st.warning(INCONCLUSIVE_TEXT.get(prediction.reason, "The model deferred this pair."))
        show_review_downloads(quality, prediction.state, model_version=engine.model_version,
                              decision_reason=prediction.reason)
        return

    st.subheader(STATE_LABELS[RESEARCH_RESULT])
    rows, findings = score_rows(prediction, engine, categories)
    show_findings_summary(findings, engine.model_version)
    case = (id(engine), tuple(sha256(data).digest() for data in inputs), age, sex, tuple(prediction.bands))
    if st.session_state.get("inspection_case") != case:
        clear_case()
        st.session_state["inspection_case"] = case
        st.session_state[PATTERN_KEY] = next((row["Code"] for row in findings if row["Band"] != NOT_FLAGGED), None)
        st.session_state["inspection_attribution"] = {}
    cached: dict[str, PairAttribution] = st.session_state["inspection_attribution"]

    def attribution_for(code: str) -> PairAttribution | None:
        if code not in cached:
            try:
                cached[code] = engine.explain(pair, photos, code, render=False, include_maps=True)
            except (RuntimeError, ValueError):
                return None
        return cached[code]

    selected, coordinates = inspection_workspace(
        photos, pair.source_boxes, rows, findings, categories, attribution_for,
    )
    show_score_details(rows, findings, engine.model_version, selected, coordinates)

    regions = {}
    for code, band in zip(LABELS, prediction.bands, strict=True):
        if band in (FLAGGED, BORDERLINE):
            attribution = attribution_for(code)
            if attribution is not None:
                regions[code] = attribution.regions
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
