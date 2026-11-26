"""Local research demo for the ODIR paired-eye model."""

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import ImageOps

from scripts.demo_inference import gradcam_overlays, load_demo_models, predict_pair
from scripts.input_quality import INCONCLUSIVE, RESEARCH_RESULT, inspect_jpeg
from scripts.build_patient_manifest import LABELS, ROOT


LABEL_NAMES = dict(zip(LABELS, (
    "Normal pattern (ODIR N)", "Diabetes", "Glaucoma", "Cataract", "Age-related macular degeneration",
    "Hypertension", "Pathological myopia", "Other findings",
)))
DEMO_IDS = {"Demo pair 1": 4251, "Demo pair 2": 3186, "Low-detail example": 2243}


@st.cache_resource
def models():
    return load_demo_models()


def demo_pair(selection):
    manifest = pd.read_csv(ROOT / "patient_manifest.csv", index_col="ID")
    row = manifest.loc[DEMO_IDS[selection]]
    return [(ROOT / row[f"{side}_path"]).read_bytes() for side in ("left", "right")]


def upload_pair():
    st.subheader("Upload your retinal photos")
    st.caption("Add two color fundus JPEGs from the same person, one per eye. "
               "The limit is 16 MB per photo. Analysis starts when you confirm the pairing.")
    columns = st.columns(2)
    files = [column.file_uploader(f"{side} eye", type=["jpg", "jpeg"], key=side)
             for side, column in zip(("Left", "Right"), columns)]
    confirmed = st.checkbox("Both photos are from the same person, and the eye sides are correct.")
    if any(photo is None for photo in files) or not confirmed:
        st.info("Add both eye photos and confirm the pairing.")
        return None
    return [photo.getvalue() for photo in files]


def show_photos(photos, title):
    st.markdown(f"**{title}**")
    columns = st.columns(2)
    for column, photo, side in zip(columns, photos, ("Left eye", "Right eye")):
        column.image(photo, caption=side, width="stretch")


def zoomed(photos, zoom):
    return [photo.crop((
        round(photo.width * (1 - 1 / zoom) / 2),
        round(photo.height * (1 - 1 / zoom) / 2),
        round(photo.width * (1 + 1 / zoom) / 2),
        round(photo.height * (1 + 1 / zoom) / 2),
    )) for photo in photos]


def show_brightness(photos):
    rows = []
    edges = np.linspace(0, 256, 33)
    for side, photo in zip(("Left eye", "Right eye"), photos):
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


def show_score_chart(results):
    chart_data = results.copy()
    chart_data["Review"] = np.where(chart_data["Flagged"], "Flagged", "Below threshold")
    order = results["Category"].tolist()
    chart = alt.Chart(chart_data).encode(
        y=alt.Y("Category:N", sort=order, title=None),
        tooltip=[
            "Category:N", alt.Tooltip("Score:Q", format=".3f"),
            alt.Tooltip("Threshold:Q", format=".3f"), "Review:N",
        ],
    )
    horizontal = alt.X("Score:Q", scale=alt.Scale(domain=[0, 1]), title="Model score (0 to 1)")
    scores = chart.mark_bar(size=10, cornerRadiusEnd=3).encode(
        x=horizontal,
        color=alt.Color("Review:N", scale=alt.Scale(
            domain=["Flagged", "Below threshold"], range=["#146C66", "#A1B4BC"]
        ), legend=alt.Legend(title=None)),
    )
    thresholds = chart.mark_tick(color="#402658", thickness=3, size=16).encode(
        x=alt.X("Threshold:Q", scale=alt.Scale(domain=[0, 1]))
    )
    st.altair_chart((scores + thresholds).properties(height=255), width="stretch")


def main():
    st.set_page_config(page_title="ODIR paired-eye research demo", layout="wide")
    st.title("AI retinal photo review")
    st.caption("ODIR-5K · Paired-eye ResNet-18 · Research prototype")
    st.markdown(
        "This model reads paired **color fundus JPEGs**, one from each eye. "
        "X-rays, OCT scans, and phone photos of the outside of the eye require a different model."
    )
    with st.sidebar:
        st.header("Eye care")
        st.markdown("An ophthalmologist can review your original images alongside an eye examination. "
                    "Bring the original photos and any available imaging report.")
        st.warning("New flashes, a sudden increase in floaters, or a dark curtain in your vision "
                   "need urgent eye care. Contact an eye doctor or go to an emergency department right away.")
        st.markdown("[Retinal detachment guidance from the National Eye Institute]"
                    "(https://www.nei.nih.gov/eye-health-information/eye-conditions-and-diseases/"
                    "retinal-detachment)")
        st.caption("This local prototype is for research demonstrations. Its scores do not establish a diagnosis.")

    source = st.radio("Photo source", ["Reviewed demo", "Upload photos"], horizontal=True)
    if source == "Upload photos":
        st.info("Local research mode. The experimental quality check can miss blur, glare, and haze.")
        inputs = upload_pair()
        if inputs is None:
            return
    else:
        choice = st.selectbox("Example", list(DEMO_IDS))
        inputs = demo_pair(choice)

    photos = []
    for side, contents in zip(("Left eye", "Right eye"), inputs):
        state, reason, photo = inspect_jpeg(contents)
        if state != RESEARCH_RESULT:
            st.error(f"{state} · {side}. {reason}")
            st.info("Try a clearer fundus photo of that eye. If you have symptoms, contact an eye-care provider.")
            return
        photos.append(photo)

    zoom = st.slider("Photo zoom", 1.0, 3.0, 1.0, 0.25)
    view = st.radio("Photo view", ["Original color", "Grayscale contrast"], horizontal=True)
    previews = photos
    if view == "Grayscale contrast":
        previews = [ImageOps.autocontrast(ImageOps.grayscale(photo)) for photo in photos]
        st.caption("Display enhancement for exploring image detail. The model uses the original color files.")
    show_photos(zoomed(previews, zoom), "Retinal photos")
    with st.expander("Compare photo brightness"):
        st.caption("The histogram includes the dark background. Use it to compare exposure and framing.")
        show_brightness(photos)
    try:
        loaded = models()
        scores, flags, conflicts = predict_pair(loaded, photos)
    except (OSError, RuntimeError, ValueError, KeyError):
        st.error("Model unavailable. Run the CUDA check in Step 6 and verify the checkpoints and thresholds.")
        return
    if conflicts.any():
        st.warning(f"{INCONCLUSIVE} · The paired and left-eye models disagree on a label "
                   "by at least the demo margin on both sides of their thresholds.")
        st.info("Bring the original photos and any imaging report to an eye-care provider for review.")
        return

    st.subheader("Research result")
    st.caption("Both photos passed the demo's experimental input checks. "
               "The model evaluated the pair together. Scores describe ODIR label patterns.")
    categories = [LABEL_NAMES[label] for label in LABELS]
    results = pd.DataFrame({
        "Category": categories, "Score": scores,
        "Threshold": loaded[3]["both_eyes"].to_numpy(), "Flagged": flags,
    })
    if not flags.any():
        st.info("No ODIR category flagged.")
    elif flags[1:].any():
        flagged_categories = ", ".join(category for category, flag in zip(categories[1:], flags[1:]) if flag)
        st.markdown(f"**Patterns flagged for review**  \n{flagged_categories}")
    else:
        st.info("Only the ODIR normal-pattern score met its cutoff. An eye examination can assess your eye health.")
    st.caption("A flag means the score met a cutoff selected on validation data. "
               "An eye-care professional can confirm findings using the original images and an exam.")
    st.caption("Bars are model scores. Purple marks show the cutoff for each category.")
    show_score_chart(results)
    st.dataframe(results, hide_index=True, column_config={
        field: st.column_config.NumberColumn(format="%.3f") for field in ("Score", "Threshold")
    })
    if st.toggle("Show model overlay"):
        st.caption("The overlay shows which regions influenced the selected score. "
                   "A clinician can assess whether the highlighted regions have clinical significance.")
        label = st.selectbox("Overlay category", LABELS, format_func=LABEL_NAMES.__getitem__)
        try:
            overlays = gradcam_overlays(loaded, photos, label)
        except (ValueError, RuntimeError):
            st.warning("The overlay is unavailable for this result.")
        else:
            show_photos(zoomed(overlays, zoom), "Regions that influenced this model score")

    with st.expander("What can I do with this result?"):
        st.markdown(
            "Save the original photos and any imaging report for your next eye appointment. "
            "If a pattern was flagged, note its name and ask what an eye examination can confirm. "
            "If the app shows no flag and you have symptoms, contact an eye-care provider for an assessment."
        )


if __name__ == "__main__":
    main()
