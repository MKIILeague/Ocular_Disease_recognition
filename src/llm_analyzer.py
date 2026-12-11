"""Build a de-identified vision payload and render KB-grounded clinical education."""

from collections.abc import Mapping, Sequence
from copy import deepcopy
from functools import lru_cache
from http.client import HTTPException
import json
import math
import os
import re
from typing import Any
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

import numpy as np

from scripts.build_patient_manifest import LABELS, ROOT
from src.calibration import BORDERLINE, FLAGGED, RESEARCH_RESULT, abstention_reason, score_bands
from src.quality_gate import PASS, PASS_WITH_OPACITY_WARNING, QualityResult

MODEL_V1 = "odir_v1_resnet18_paired"
MODEL_V2 = "odir_v2_convnext_tiny_paired"
MODEL_V2_DEMOGRAPHICS = "odir_v2_convnext_tiny_paired_demographics"
REGIONS = ("upper_left", "upper_right", "lower_left", "lower_right")
SIDES = ("left", "right")
OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
OLLAMA_TAGS = "http://127.0.0.1:11434/api/tags"
MAX_RESPONSE_BYTES = 256 * 1024
SECTIONS = {
    "bilateral_summary": "Bilateral summary",
    "anatomical_biomarker_checklist": "Anatomical biomarker checklist",
    "recommended_confirmatory_tests": "Confirmatory tests",
    "clinical_care_pathways_and_triage": "Clinical care pathways and triage",
}


@lru_cache(maxsize=1)
def _read_clinical_kb() -> dict[str, Any]:
    text = (ROOT / "knowledge" / "odir_clinical_kb.json").read_text(encoding="utf-8")
    kb = json.loads(text)
    if [entry["code"] for entry in kb["categories"]] != LABELS:
        raise ValueError("Unexpected clinical knowledge-base label order.")
    return kb


def load_clinical_kb() -> dict[str, Any]:
    return deepcopy(_read_clinical_kb())


def _is_probability(value: Any) -> bool:
    return type(value) in (float, int) and math.isfinite(value) and 0 <= value <= 1


def _age_band(age: int | None) -> str | None:
    if age is None:
        return None
    if type(age) is not int or not 0 <= age <= 120:
        raise ValueError("Expected an integer age between zero and 120.")
    if age >= 90:
        return "90+"
    decade = age // 10 * 10
    return f"{decade}-{decade + 9}"


def build_vision_payload(
    *,
    model_version: str,
    scores: Sequence[float] | np.ndarray,
    thresholds: Sequence[float] | np.ndarray,
    quality: tuple[QualityResult, QualityResult],
    eye_scores: np.ndarray | None = None,
    bands: Sequence[str] | np.ndarray | None = None,
    age: int | None = None,
    sex: str | None = None,
    gradcam_regions: Mapping[str, tuple[str | None, str | None]] | None = None,
) -> dict[str, Any]:
    """Build a research-result payload from allowlisted fields and coarse demographics."""
    computed_bands = score_bands(np.asarray(scores), np.asarray(thresholds))
    if computed_bands.shape != (len(LABELS),) or (bands is not None and not np.array_equal(bands, computed_bands)):
        raise ValueError("Expected one patient and bands consistent with the scores and cutoffs.")
    if eye_scores is not None and np.asarray(eye_scores).shape != (2, len(LABELS)):
        raise ValueError("Expected a two-eye auxiliary score matrix in ODIR label order.")
    if gradcam_regions is not None and not gradcam_regions.keys() <= set(LABELS):
        raise ValueError("Unexpected label in the attribution summary.")
    calibrated = model_version != MODEL_V1
    entries = load_clinical_kb()["categories"]
    predictions = []
    for i, (code, name) in enumerate((entry["code"], entry["name"]) for entry in entries):
        regions = (gradcam_regions or {}).get(code, (None, None))
        predictions.append({
            "code": code, "label": name,
            "calibrated_score": float(scores[i]) if calibrated else None,
            "raw_score": None if calibrated else float(scores[i]),
            "threshold": float(thresholds[i]), "band": str(computed_bands[i]),
            "left_aux_score": float(eye_scores[0][i]) if eye_scores is not None else None,
            "right_aux_score": float(eye_scores[1][i]) if eye_scores is not None else None,
            "gradcam_region": dict(zip(SIDES, regions, strict=True)),
        })
    payload = {
        "model_version": model_version, "result_state": RESEARCH_RESULT,
        "score_type": "calibrated" if calibrated else "uncalibrated",
        "patient_metadata": {"age_band": _age_band(age), "sex": sex, "eyes_provided": "both"},
        "image_quality": {
            side: {
                "status": result.status,
                "gradability_score": result.gradability_score,
                "media_opacity_warning": result.media_opacity_warning,
            }
            for side, result in zip(SIDES, quality, strict=True)
        },
        "predictions": predictions,
    }
    _check_payload(payload)
    return payload


def _check_payload(payload: dict[str, Any]) -> None:
    def keys(value: Any, expected: set[str]) -> bool:
        return isinstance(value, dict) and value.keys() == expected

    if not keys(payload, {"model_version", "result_state", "score_type", "patient_metadata", "image_quality",
                          "predictions"}):
        raise ValueError("Unexpected vision payload fields.")
    model = payload["model_version"]
    calibrated = model in (MODEL_V2, MODEL_V2_DEMOGRAPHICS)
    if (model not in (MODEL_V1, MODEL_V2, MODEL_V2_DEMOGRAPHICS)
            or payload["result_state"] != RESEARCH_RESULT
            or payload["score_type"] != ("calibrated" if calibrated else "uncalibrated")):
        raise ValueError("Only supported paired-eye research results can reach the analyzer.")
    metadata = payload["patient_metadata"]
    age_bands = {None, "90+", *(f"{i}-{i + 9}" for i in range(0, 90, 10))}
    if (
        not keys(metadata, {"age_band", "sex", "eyes_provided"})
        or metadata["age_band"] not in tuple(age_bands)
        or metadata["sex"] not in (None, "Female", "Male")
        or metadata["eyes_provided"] != "both"
    ):
        raise ValueError("Unexpected patient metadata.")
    quality = payload["image_quality"]
    if not keys(quality, set(SIDES)):
        raise ValueError("Expected quality metadata for both eyes.")
    for result in quality.values():
        if (
            not keys(result, {"status", "gradability_score", "media_opacity_warning"})
            or result["status"] not in (PASS, PASS_WITH_OPACITY_WARNING)
            or result["media_opacity_warning"] is not (result["status"] == PASS_WITH_OPACITY_WARNING)
            or (result["gradability_score"] is not None and not _is_probability(result["gradability_score"]))
        ):
            raise ValueError("Only accepted eye quality results can reach the analyzer.")
    entries = load_clinical_kb()["categories"]
    predictions = payload["predictions"]
    if not isinstance(predictions, list) or len(predictions) != len(entries):
        raise ValueError("Expected one prediction per ODIR category.")
    active_field = "calibrated_score" if calibrated else "raw_score"
    inactive_field = "raw_score" if calibrated else "calibrated_score"
    for item, entry in zip(predictions, entries, strict=True):
        if (
            not keys(item, {"code", "label", "calibrated_score", "raw_score", "threshold", "band",
                            "left_aux_score", "right_aux_score", "gradcam_region"})
            or item["code"] != entry["code"] or item["label"] != entry["name"]
            or not _is_probability(item[active_field]) or item[inactive_field] is not None
            or not _is_probability(item["threshold"])
            or not keys(item["gradcam_region"], set(SIDES))
            or any(region not in (*REGIONS, None) for region in item["gradcam_region"].values())
        ):
            raise ValueError("Unexpected category, score, threshold, or attribution.")
        eyes = (item["left_aux_score"], item["right_aux_score"])
        if eyes != (None, None) and (not calibrated or not all(map(_is_probability, eyes))):
            raise ValueError("Unexpected auxiliary eye scores.")
    scores = np.asarray([item[active_field] for item in predictions])
    thresholds = np.asarray([item["threshold"] for item in predictions])
    expected = score_bands(scores, thresholds)
    if not np.array_equal(expected, [item["band"] for item in predictions]):
        raise ValueError("The vision payload bands do not match its scores.")
    if abstention_reason(scores, thresholds, degraded=any(
        item["media_opacity_warning"] for item in quality.values()
    )):
        raise ValueError("Deferred results cannot reach the analyzer.")


def _grounded_report(payload: dict[str, Any]) -> dict[str, Any]:
    kb = load_clinical_kb()
    categories = {entry["code"]: entry for entry in kb["categories"]}
    active = {item["code"]: item for item in payload["predictions"] if item["band"] in (FLAGGED, BORDERLINE)}
    ranked = sorted(active.values(), key=lambda item: item["band"] != FLAGGED)
    overview = (
        "Paired-eye model patterns for review: " + ", ".join(
            f"{item['label']} ({item['band']})" for item in ranked
        ) + "." if ranked else kb["no_category_flagged"]
    )
    eye_cues = []
    for item in ranked:
        left, right = item["left_aux_score"], item["right_aux_score"]
        if left is None or right is None:
            cue = "Auxiliary eye scores are unavailable for this model."
        elif abs(left - right) < 0.10:
            cue = "The auxiliary model scores are similar across the two eyes."
        else:
            side = "left" if left > right else "right"
            cue = f"The {side} eye has the higher auxiliary model score."
        eye_cues.append({"code": item["code"], "cue": cue, "gradcam_region": dict(item["gradcam_region"])})
    opacity = [
        f"Diffuse haze in the {side} image may obscure underlying retinal detail."
        for side, quality in payload["image_quality"].items() if quality["media_opacity_warning"]
    ]
    if "C" in active:
        opacity.append(categories["C"]["comorbidity_notes"][0])
    cooccurrence = []
    if {"D", "H"} <= active.keys():
        cooccurrence.append(
            "The D and H patterns both reached a review band. " + categories["D"]["comorbidity_notes"][0]
        )
    return {
        "bilateral_summary": {
            "overview": overview, "eye_cues": eye_cues,
            "cooccurrence_notes": cooccurrence, "opacity_caveats": opacity,
        },
        "anatomical_biomarker_checklist": [
            {"code": code, "anatomical_zone": categories[code]["anatomical_zone"],
             "biomarkers": categories[code]["retinal_biomarkers"]}
            for code in (item["code"] for item in ranked)
        ],
        "recommended_confirmatory_tests": [
            {"code": item["code"], "tests": categories[item["code"]]["confirmatory_diagnostics"]}
            for item in ranked
        ],
        "clinical_care_pathways_and_triage": {
            "pathways": [
                {"code": item["code"], "education": categories[item["code"]]["standard_treatment_overview"],
                 "triage": categories[item["code"]]["triage_guidance"]}
                for item in ranked
            ],
            "research_disclaimer": kb["research_disclaimer"],
        },
    }


def _response_schema(approved: Any) -> dict[str, Any]:
    if isinstance(approved, dict):
        return {
            "type": "object", "additionalProperties": False, "required": list(approved),
            "properties": {key: _response_schema(value) for key, value in approved.items()},
        }
    if isinstance(approved, list):
        schema = {"type": "array", "minItems": len(approved), "maxItems": len(approved), "uniqueItems": True}
        if approved:
            schema["items"] = {"enum": approved}
        return schema
    return {"const": approved}


def _matches_approved(candidate: Any, approved: Any) -> bool:
    if type(candidate) is not type(approved):
        return False
    if isinstance(approved, dict):
        return candidate.keys() == approved.keys() and all(
            _matches_approved(candidate[key], value) for key, value in approved.items()
        )
    if isinstance(approved, list):
        return sorted(map(_canonical, candidate)) == sorted(map(_canonical, approved))
    return candidate == approved


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def validate_llm_output(candidate: Any, payload: dict[str, Any]) -> bool:
    """Require the full report schema and exactly the approved clinical statements."""
    try:
        _check_payload(payload)
        if re.search(r"\b(?:healthy|all[\s_-]*clear)\b", _canonical(candidate), re.IGNORECASE):
            return False
        return _matches_approved(candidate, _grounded_report(payload))
    except (ValueError, TypeError, OverflowError, RecursionError):
        return False


def _strict_json(text: str) -> Any:
    def unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("Duplicate fields in analyzer response.")
        return result

    def invalid_number(value: str) -> Any:
        raise ValueError(f"Invalid JSON number: {value}.")

    return json.loads(text, object_pairs_hook=unique_fields, parse_constant=invalid_number)


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _read_json(request: Request, timeout: float) -> dict[str, Any]:
    with build_opener(ProxyHandler({}), _NoRedirect()).open(request, timeout=timeout) as response:
        content = response.read(MAX_RESPONSE_BYTES + 1)
    if len(content) > MAX_RESPONSE_BYTES:
        raise ValueError("Analyzer response exceeds the size limit.")
    result = _strict_json(content.decode("utf-8"))
    if not isinstance(result, dict):
        raise ValueError("The analyzer API must return an object.")
    return result


def _post_json(url: str, body: dict[str, Any], timeout: float, key: str | None = None) -> dict[str, Any]:
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    request = Request(url, data=_canonical(body).encode("utf-8"), headers=headers, method="POST")
    return _read_json(request, timeout)


def _has_local_ollama_model(model: str) -> bool:
    if re.search(r"(?:^|[:_-])cloud(?:$|[:_-])", model, re.IGNORECASE):
        return False
    names = (model, model + ":latest") if ":" not in model else (model,)
    models = _read_json(Request(OLLAMA_TAGS), timeout=2).get("models")
    if not isinstance(models, list):
        return False
    return any(
        entry.get("name") in names and type(entry.get("size")) is int and entry["size"] > 0
        and not entry.get("remote_host") and not entry.get("remote_model")
        for entry in models if isinstance(entry, dict)
    )


def generate_clinical_analysis(payload: dict[str, Any], backend: str = "auto") -> dict[str, Any]:
    """Try local Ollama by default. A remote API requires an explicit backend choice."""
    _check_payload(payload)
    approved = _grounded_report(payload)
    if backend == "fallback":
        return approved
    if backend not in ("auto", "ollama", "api"):
        raise ValueError("Choose auto, ollama, api, or fallback.")
    schema = _response_schema(approved)
    # The backend never needs age or sex for evidence ordering.
    vision = {key: value for key, value in payload.items() if key != "patient_metadata"}
    prompt = _canonical({
        "instructions": (
            "Return the approved report as JSON. Preserve all fields and exact clinical statements. "
            "You may reorder section entries to prioritize stronger model cues. Include every entry once."
        ),
        "vision": vision, "approved_report": approved,
    })
    try:
        if backend == "api":
            url = os.environ.get("ODIR_LLM_API_URL", "")
            parsed = urlsplit(url)
            key, model = os.environ.get("ODIR_LLM_API_KEY"), os.environ.get("ODIR_LLM_API_MODEL")
            if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password or not key or not model:
                return approved
            data = _post_json(url, {
                "model": model, "messages": [{"role": "user", "content": prompt}],
                "response_format": {"type": "json_object"},
            }, timeout=25, key=key)
            content = data["choices"][0]["message"]["content"]
        else:
            model = os.environ.get("ODIR_OLLAMA_MODEL", "qwen2.5:7b")
            if not _has_local_ollama_model(model):
                return approved
            data = _post_json(OLLAMA_URL, {
                "model": model, "prompt": prompt, "stream": False, "format": schema, "keep_alive": 0,
                "options": {"temperature": 0},
            }, timeout=45)
            content = data["response"]
        if not isinstance(content, str):
            return approved
        candidate = _strict_json(content)
        return candidate if validate_llm_output(candidate, payload) else approved
    except (HTTPException, URLError, OSError, ValueError, KeyError, IndexError, TypeError, RecursionError):
        return approved
