"""Render the clinician review worksheet entirely in memory."""

from dataclasses import asdict
import json
from typing import Any

from src.calibration import RESEARCH_RESULT
from src.llm_analyzer import SECTIONS, SIDES, load_clinical_kb, validate_llm_output
from src.quality_gate import QualityResult


def clinical_sections(report: dict[str, Any]) -> dict[str, str]:
    names = {entry["code"]: entry["name"] for entry in load_clinical_kb()["categories"]}
    bilateral = report["bilateral_summary"]
    summary = [bilateral["overview"], *bilateral["cooccurrence_notes"], *bilateral["opacity_caveats"]]
    for item in bilateral["eye_cues"]:
        locations = [
            f"{side} image {region.replace('_', ' ')}"
            for side, region in item["gradcam_region"].items() if region is not None
        ]
        location_text = f" Model influence was strongest in the {' and '.join(locations)}." if locations else ""
        summary.append(f"- **{names[item['code']]}**. {item['cue']}{location_text}")

    biomarkers = [
        f"- **{names[item['code']]}** ({item['anatomical_zone']}). " + ", ".join(item["biomarkers"]) + "."
        for item in report["anatomical_biomarker_checklist"]
    ]
    diagnostics = [
        f"- **{names[item['code']]}**. " + ", ".join(item["tests"]) + "."
        for item in report["recommended_confirmatory_tests"]
    ]
    care = report["clinical_care_pathways_and_triage"]
    pathways = [f"- **{names[item['code']]}**. {item['education']} {item['triage']}" for item in care["pathways"]]
    empty = "No category reached a review band."
    return dict(zip(SECTIONS, (
        "\n\n".join(summary), "\n".join(biomarkers) or empty,
        "\n".join(diagnostics) or empty, ("\n".join(pathways) or empty) + "\n\n" + care["research_disclaimer"],
    ), strict=True))


def build_review_exports(
    *,
    quality: tuple[QualityResult, QualityResult],
    result_state: str,
    decision_reason: str = "",
    payload: dict[str, Any] | None = None,
    clinical_report: dict[str, Any] | None = None,
    model_version: str | None = None,
) -> tuple[str, str]:
    """Return JSON and Markdown strings containing only the reviewed model output."""
    if result_state == RESEARCH_RESULT:
        if payload is None or clinical_report is None or not validate_llm_output(clinical_report, payload):
            raise ValueError("A research review sheet requires validated predictions and analysis.")
        model_version = payload["model_version"]
    elif payload is not None or clinical_report is not None:
        raise ValueError("Deferred reviews cannot include model scores or analysis.")

    kb = load_clinical_kb()
    quality_data = {
        side: {**asdict(result), "media_opacity_warning": result.media_opacity_warning}
        for side, result in zip(SIDES, quality, strict=True)
    }
    checklist = {
        "left_gradability": None,
        "right_gradability": None,
        "input_gate_and_reason_reviewed": None,
        "model_flags_and_deferral_reviewed": None,
        "overlay_artifacts_reviewed": None,
        "care_guidance_and_urgent_banner_reviewed": None,
    }
    reviewer = {
        "review_date": None, "reviewer_role": None, "requested_changes": None,
        "disposition": None, "checklist": checklist,
    }
    data = {
        "schema_version": 1,
        "model_version": model_version,
        "result_state": result_state,
        "decision_reason": decision_reason,
        "score_type": payload["score_type"] if payload else None,
        "image_quality": quality_data,
        "scores": payload["predictions"] if payload else [],
        "clinical_analysis": clinical_report,
        "urgent_retinal_symptoms": kb["urgent_red_flags"],
        "research_disclaimer": kb["research_disclaimer"],
        "reviewer": reviewer,
    }
    markdown = [
        "# Step 9 clinician review", f"**Result state** {result_state.replace('_', ' ')}",
        f"**Model** {model_version or 'Unavailable'}", kb["research_disclaimer"],
        f"**Urgent retinal symptoms** {kb['urgent_red_flags']}", "## Image quality",
    ]
    if decision_reason:
        markdown.insert(3, f"**Reason** {decision_reason.replace('_', ' ')}")
    for side, result in quality_data.items():
        markdown.append(f"### {side.title()} eye")
        markdown.append(f"- {result['status'].replace('_', ' ')}. {result['reason']}".strip())
        if result["gradability_score"] is not None:
            markdown.append(f"- Gradability score {result['gradability_score']:.4f}")
        for name, value in (result["metrics"] or {}).items():
            markdown.append(f"- {name.replace('_', ' ')} {value:.4f}")
    if payload is not None:
        table = ["| ODIR | Score | Threshold | Band | Left auxiliary | Right auxiliary |",
                 "| --- | ---: | ---: | --- | ---: | ---: |"]
        for item in payload["predictions"]:
            value = item["calibrated_score"] if data["score_type"] == "calibrated" else item["raw_score"]
            left = "—" if item["left_aux_score"] is None else f"{item['left_aux_score']:.4f}"
            right = "—" if item["right_aux_score"] is None else f"{item['right_aux_score']:.4f}"
            table.append(f"| {item['code']} | {value:.4f} | {item['threshold']:.4f} | {item['band']} | {left} | {right} |")
        markdown.extend(["## Model scores", f"Score type is {data['score_type']}.", "\n".join(table)])
    if clinical_report:
        for section, body in clinical_sections(clinical_report).items():
            markdown.extend([f"## {SECTIONS[section]}", body])
    markdown.extend(["## Clinician review", "- Review date", "- Reviewer role", "- Requested changes", "- Disposition"])
    markdown.extend(f"- [ ] {key.replace('_', ' ').capitalize()}" for key in checklist)
    return json.dumps(data, indent=2, allow_nan=False) + "\n", "\n\n".join(markdown) + "\n"
