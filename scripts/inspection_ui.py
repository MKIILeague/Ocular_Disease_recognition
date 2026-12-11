"""Streamlit controls and presentation for the retinal inspection workspace."""

from collections.abc import Callable

import streamlit as st

from scripts.odir_display import DISPLAY_BY_CODE, cutoff_bar_position, describe_signal_relative_to_cutoff
from scripts.visual_annotator import (
    FOCUS_LABEL, HEATMAP, HEAT_POINTER, ORIGINAL, POINTER, prepare_attribution, render_attribution, zoom_box,
)
from src.calibration import BORDERLINE, FLAGGED, NOT_FLAGGED
from src.inference import PairAttribution, PhotoPair
from src.preprocessing import Box, apply_clahe

BAND_COLORS = {FLAGGED: "red", BORDERLINE: "orange", NOT_FLAGGED: "gray"}
EYE_LABELS = ("Left eye", "Right eye")
PATTERN_KEY = "inspection_pattern"
CLAHE = "CLAHE Vessel View"
ACCENTS = {FLAGGED: "#FDA4AF", BORDERLINE: "#FCD34D", NOT_FLAGGED: "#5EEAD4"}
ARROW_COLORS = {"High-contrast cyan": "#22D3EE", "Amber": "#FCD34D", "White": "#FFFFFF"}
EYE_VIEWS = {"Both eyes": (0, 1), "Left eye only": (0,), "Right eye only": (1,)}


def apply_styles() -> None:
    st.html("""
        <style>
        .st-key-retinal_header {
            padding: 0.9rem 1rem;
            border: 1px solid #CCDDD9;
            border-radius: 0.85rem;
            background: linear-gradient(115deg, #DDF4EF, #F8FAFC 70%);
        }
        .st-key-retinal_header h1 {padding-top: 0; color: #123B39;}
        #retinal-inspection {scroll-margin-top: 10rem;}
        .st-key-imaging_stage {
            background: #0B1220;
            border: 1px solid #233146;
            border-radius: 0.85rem;
            padding: clamp(0.65rem, 2vw, 1rem);
        }
        .st-key-imaging_stage p {color: #E2E8F0;}
        .st-key-imaging_stage [data-testid="stCaptionContainer"] p {color: #CBD5E1;}
        .st-key-imaging_stage img {
            border-radius: 0.6rem;
            background: #020617;
        }
        .st-key-inspection_detail {
            border-radius: 0.85rem;
            background: #FFFFFF;
            box-shadow: 0 4px 14px #0F172A0A;
        }
        @media (max-width: 900px) {
            .st-key-inspection_workspace [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] .st-key-imaging_stage) {
                flex-direction: column;
            }
            .st-key-inspection_workspace [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] .st-key-imaging_stage) > [data-testid="stColumn"] {
                width: 100%;
                flex: 1 1 auto;
            }
        }
        @media (max-width: 560px) {
            #retinal-inspection {scroll-margin-top: 15rem;}
            .st-key-imaging_stage [data-testid="stHorizontalBlock"] {flex-direction: column;}
            .st-key-imaging_stage [data-testid="stColumn"] {width: 100%; flex: 1 1 auto;}
        }
        </style>
    """)


def _show_cutoff(row: dict) -> None:
    score, cutoff, band = row["Raw score"], row["Validation cutoff"], row["Band"]
    position = cutoff_bar_position(score, cutoff)
    fill = {FLAGGED: "#B91C1C", BORDERLINE: "#A16207", NOT_FLAGGED: "#475569"}[band]
    st.caption(describe_signal_relative_to_cutoff(score, cutoff, band))
    st.html(f"""
        <div aria-hidden="true" style="position:relative;height:0.55rem;border-radius:1rem;background:#E2E8F0">
            <div style="width:{position:.2%};height:100%;border-radius:inherit;background:{fill}"></div>
            <div style="position:absolute;left:50%;top:-0.15rem;bottom:-0.15rem;width:2px;
                        background:#0F172A;box-shadow:0 0 0 1px white"></div>
        </div>
    """)
    st.caption("The center tick marks this category’s research cutoff.")


def select_pattern(code: str) -> None:
    st.session_state[PATTERN_KEY] = code


def inspection_workspace(
    photos: PhotoPair, source_boxes: tuple[Box, Box], rows: list[dict], findings: list[dict],
    categories: dict[str, dict], get_attribution: Callable[[str], PairAttribution | None],
) -> tuple[str | None, dict[str, str]]:
    by_code = {row["Code"]: row for row in rows}
    options = [row["Code"] for row in findings] + ["N"]
    with st.container(key="inspection_workspace"):
        st.subheader("Retinal inspection", anchor="retinal-inspection")
        pattern_control, eye_control, mode_control = st.columns((1.5, 1, 1))
        code = pattern_control.selectbox(
            "Inspect pattern", options, index=None, key=PATTERN_KEY, placeholder="Choose an ODIR category",
            format_func=lambda value: (
                f'{"Baseline" if value == "N" else by_code[value]["Band"]} · '
                f'{by_code[value]["Display label"]} ({value})'
            ),
        )
        visible_eyes = EYE_VIEWS[eye_control.selectbox("Eye view", list(EYE_VIEWS))]
        mode = mode_control.selectbox("Photo display", [POINTER, HEAT_POINTER, HEATMAP, ORIGINAL, CLAHE])
        zoom = st.slider("Photo zoom", 1.0, 3.0, 1.0, 0.25, format="%.2fx",
                         help="Use 1× to see the full oriented photo.")
        with st.expander("Overlay settings"):
            arrow_col, ring_col, color_col = st.columns(3)
            arrow = arrow_col.checkbox("Show arrow", value=True)
            ring = ring_col.checkbox("Show focus ring", value=True)
            color_name = color_col.selectbox("Marker color", ["Auto by status", *ARROW_COLORS])
            opacity = st.slider("Heatmap opacity", 0.0, 0.75, 0.40, 0.05)
            threshold = st.slider("Focus outline threshold", 0.50, 0.90, 0.70, 0.05,
                                  help="Higher values trace a tighter outline around the same selected region.")

        attribution = get_attribution(code) if code is not None else None
        views = None
        if attribution is not None and attribution.maps is not None:
            try:
                views = tuple(
                    prepare_attribution(photo, heat, box, threshold)
                    for photo, heat, box in zip(photos, attribution.maps, source_boxes, strict=True)
                )
            except ValueError:
                pass
        heat_scale = max(float(view.heat.max()) for view in views) if views else None
        color = ARROW_COLORS.get(color_name, ACCENTS[by_code[code]["Band"]] if code is not None else "#22D3EE")
        coordinates = {}
        stage, detail = st.columns((1.55, 1), gap="medium")
        with stage, st.container(key="imaging_stage"):
            columns = st.columns(2) if len(visible_eyes) == 2 else (st.container(),)
            for column, index in zip(columns, visible_eyes, strict=True):
                with column:
                    st.markdown(f"**{EYE_LABELS[index]}**")
                    if views is not None and mode not in (ORIGINAL, CLAHE):
                        image, on_screen = render_attribution(
                            views[index], mode, zoom=zoom, opacity=opacity, heat_scale=heat_scale,
                            color=color, arrow=arrow, ring=ring,
                        )
                        if views[index].focus.normalized_xy is not None and not on_screen:
                            st.caption("Focus region is outside this view. Reduce zoom to see it.")
                    else:
                        image = photos[index].copy()
                        image.thumbnail((800, 800))
                        if mode == CLAHE:
                            image = apply_clahe(image)
                        image = image.crop(zoom_box(image.size, zoom))
                    st.image(image, width="stretch")
            if mode == CLAHE:
                st.caption("Green-channel contrast enhancement for visual review.")
            elif views is not None and mode != ORIGINAL:
                st.caption(FOCUS_LABEL)
            elif code is not None and mode != ORIGINAL:
                st.caption("Model focus overlay is unavailable. Showing original photos.")

        with detail, st.container(border=True, key="inspection_detail"):
            if code is None:
                st.markdown("#### Pattern details")
                st.caption("Choose an ODIR category to inspect its score and image attribution.")
            else:
                row, category = by_code[code], DISPLAY_BY_CODE[code]
                st.markdown(f"#### {category.display_name}")
                st.badge("Research reference" if code == "N" else row["Band"], color=BAND_COLORS[row["Band"]])
                _show_cutoff(row)
                st.markdown(f"##### {FOCUS_LABEL}")
                if views is None:
                    st.caption("An aligned attribution map is unavailable for this category.")
                else:
                    for index, view in enumerate(views):
                        focus = view.focus
                        side = EYE_LABELS[index]
                        if focus.normalized_xy is not None:
                            nx, ny = focus.normalized_xy
                            coordinates[side] = f"{nx:.3f}, {ny:.3f}"
                        if index not in visible_eyes:
                            continue
                        if focus.zone:
                            st.write(f"{side} · {focus.zone}")
                        elif focus.field_found:
                            st.caption(f"{side} · No distinct focus region in the retinal field.")
                        else:
                            st.caption(f"{side} · The retinal field could not be mapped for a marker.")
                        if focus.border_warning:
                            st.warning(f"{side} · Model attribution is concentrated near the image edge.")
                st.markdown("##### Category education")
                st.write(category.plain_description)
                detail_entry = categories[code]
                with st.expander("What eye-care professionals typically assess"):
                    st.caption("General education. These features have not been confirmed in the photo.")
                    st.write("Typical features: " + "; ".join(detail_entry["retinal_biomarkers"]) + ".")
                    st.write("Example assessments: " + "; ".join(detail_entry["confirmatory_diagnostics"]) + ".")
                    if detail_entry["sources"]:
                        st.markdown(f"[Education reference]({detail_entry['sources'][0]})")
    return code, coordinates
