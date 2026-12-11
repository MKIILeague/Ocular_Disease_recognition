"""Grounding, privacy, backend validation, and export checks."""

from copy import deepcopy
from http.client import IncompleteRead
import json
import unittest
from unittest.mock import patch
from urllib.error import URLError

import numpy as np

from scripts.build_patient_manifest import LABELS
from src.calibration import RESEARCH_RESULT
from src.llm_analyzer import (
    MODEL_V1, MODEL_V2, OLLAMA_URL, SECTIONS, build_vision_payload,
    generate_clinical_analysis, load_clinical_kb, validate_llm_output,
)
from src.quality_gate import LOW_QUALITY, PASS, PASS_WITH_OPACITY_WARNING, QualityResult
from src.review_export import build_review_exports

OK = QualityResult(PASS, "")
HAZE = QualityResult(PASS_WITH_OPACITY_WARNING, "Diffuse haze may obscure detail.")


def payload_with_codes(codes: tuple[str, ...] = ("D", "H"), *, haze: bool = False) -> dict:
    scores = np.full(8, 0.10)
    for code in codes:
        scores[LABELS.index(code)] = 0.81
    aux = np.stack((np.full(8, 0.84), np.full(8, 0.48)))
    return build_vision_payload(
        model_version=MODEL_V2, scores=scores, thresholds=np.full(8, 0.5), eye_scores=aux,
        quality=(HAZE if haze else OK, OK), age=62, sex="Female",
        gradcam_regions={"D": ("upper_left", None)},
    )


class LLMAnalyzerTests(unittest.TestCase):
    def test_payload_contains_only_allowlisted_and_coarsened_metadata(self) -> None:
        payload = payload_with_codes(haze=True)
        self.assertEqual(payload["patient_metadata"]["age_band"], "60-69")
        self.assertNotIn("age", payload["patient_metadata"])
        self.assertEqual([row["code"] for row in payload["predictions"]], LABELS)
        self.assertTrue(payload["image_quality"]["left"]["media_opacity_warning"])
        self.assertEqual(payload["predictions"][1]["gradcam_region"], {"left": "upper_left", "right": None})
        invalid = deepcopy(payload)
        invalid["patient_metadata"]["name"] = "private-identifier"
        with patch("src.llm_analyzer._post_json") as post, self.assertRaises(ValueError):
            generate_clinical_analysis(invalid, backend="api")
        post.assert_not_called()

    def test_builder_blocks_rejected_inputs_and_inconsistent_bands(self) -> None:
        options = {"model_version": MODEL_V2, "scores": np.zeros(8), "thresholds": np.full(8, 0.5)}
        with self.assertRaises(ValueError):
            build_vision_payload(**options, quality=(QualityResult(LOW_QUALITY, ""), OK))
        with self.assertRaises(ValueError):
            build_vision_payload(**options, quality=(OK, OK), bands=["Flagged"] * 8)
        options["scores"][:2] = 0.9
        with self.assertRaises(ValueError):
            build_vision_payload(**options, quality=(OK, OK))

    def test_twenty_grounding_cases(self) -> None:
        cases = [(), ("D", "H"), ("D", "C", "A"), ("G", "M"), *[(c,) for c in LABELS]]
        cases += [(code, "O") for code in LABELS if code != "O"]
        cases += [("H", "M")]
        kb = {entry["code"]: entry for entry in load_clinical_kb()["categories"]}
        self.assertEqual(len(cases), 20)
        for index, codes in enumerate(cases):
            with self.subTest(codes=codes):
                payload = payload_with_codes(codes, haze=bool(index % 2))
                report = generate_clinical_analysis(payload, backend="fallback")
                self.assertEqual(report.keys(), SECTIONS.keys())
                self.assertTrue(validate_llm_output(report, payload))
                for item in report["clinical_care_pathways_and_triage"]["pathways"]:
                    self.assertIn(item["code"], codes)
                    self.assertEqual(item["education"], kb[item["code"]]["standard_treatment_overview"])
        report = generate_clinical_analysis(payload_with_codes((), haze=False), "fallback")
        self.assertEqual(report["bilateral_summary"]["overview"], "No ODIR category flagged.")

    def test_bilateral_report_and_response_rejects_novel_text(self) -> None:
        payload = payload_with_codes(("D", "H", "C"), haze=True)
        report = generate_clinical_analysis(payload, "fallback")
        summary = report["bilateral_summary"]
        self.assertTrue(summary["cooccurrence_notes"])
        self.assertEqual(len(summary["opacity_caveats"]), 2)
        self.assertIn("left eye", summary["eye_cues"][0]["cue"])
        report["recommended_confirmatory_tests"].reverse()
        self.assertTrue(validate_llm_output(report, payload))
        for unsafe in ("Your eyes are healthy.", "All-clear", "The diagnosis is diabetes."):
            candidate = deepcopy(report)
            candidate["bilateral_summary"]["overview"] = unsafe
            self.assertFalse(validate_llm_output(candidate, payload))
        report["clinical_care_pathways_and_triage"]["pathways"][0]["education"] = "Use invented treatment."
        self.assertFalse(validate_llm_output(report, payload))

    def test_local_auto_schema_and_malformed_fallback(self) -> None:
        payload = payload_with_codes()
        grounded = generate_clinical_analysis(payload, "fallback")
        accepted = deepcopy(grounded)
        accepted["recommended_confirmatory_tests"].reverse()
        with patch("src.llm_analyzer._has_local_ollama_model", return_value=True), patch(
            "src.llm_analyzer._post_json", return_value={"response": json.dumps(accepted)},
        ) as post:
            self.assertEqual(generate_clinical_analysis(payload), accepted)
            self.assertEqual(post.call_args.args[0], OLLAMA_URL)
            self.assertFalse(post.call_args.args[1]["format"]["additionalProperties"])
            self.assertNotIn("patient_metadata", json.loads(post.call_args.args[1]["prompt"])["vision"])
            post.return_value = {"response": '{"duplicate": 0, "duplicate": 1}'}
            self.assertEqual(generate_clinical_analysis(payload), grounded)
        with patch("src.llm_analyzer._has_local_ollama_model", side_effect=URLError("offline")):
            self.assertEqual(generate_clinical_analysis(payload), grounded)

    def test_truncated_backend_response_uses_grounded_report(self) -> None:
        payload = payload_with_codes()
        grounded = generate_clinical_analysis(payload, "fallback")
        with patch("src.llm_analyzer._has_local_ollama_model", return_value=True), patch(
            "src.llm_analyzer._post_json", side_effect=IncompleteRead(b"partial response"),
        ):
            self.assertEqual(generate_clinical_analysis(payload), grounded)

    def test_remote_api_uses_explicit_opt_in_and_strips_demographics(self) -> None:
        payload = payload_with_codes()
        grounded = generate_clinical_analysis(payload, "fallback")
        config = {"ODIR_LLM_API_URL": "https://example.invalid/v1/chat/completions",
                  "ODIR_LLM_API_KEY": "test-key", "ODIR_LLM_API_MODEL": "test-model"}
        with patch.dict("os.environ", config), patch("src.llm_analyzer._has_local_ollama_model", return_value=False), patch(
            "src.llm_analyzer._post_json",
            return_value={"choices": [{"message": {"content": json.dumps(grounded)}}]},
        ) as post:
            self.assertEqual(generate_clinical_analysis(payload), grounded)
            post.assert_not_called()
            self.assertEqual(generate_clinical_analysis(payload, "api"), grounded)
            url, request = post.call_args.args
            self.assertTrue(url.startswith("https://"))
            self.assertEqual(post.call_args.kwargs["key"], "test-key")
            outbound = request["messages"][0]["content"]
            self.assertNotIn("age_band", outbound)
            self.assertNotIn("Female", outbound)

    def test_cloud_ollama_model_is_rejected_without_network(self) -> None:
        payload = payload_with_codes()
        with patch.dict("os.environ", {"ODIR_OLLAMA_MODEL": "example:8b-cloud"}), patch(
            "src.llm_analyzer._read_json",
        ) as transport:
            self.assertTrue(validate_llm_output(generate_clinical_analysis(payload), payload))
        transport.assert_not_called()

    def test_deidentified_review_sheet_and_raw_v1_scores(self) -> None:
        payload = build_vision_payload(
            model_version=MODEL_V1, scores=np.zeros(8), thresholds=np.full(8, 0.5),
            quality=(OK, OK), age=69, sex="Male",
        )
        report = generate_clinical_analysis(payload, "fallback")
        output, markdown = build_review_exports(
            quality=(OK, OK), result_state=RESEARCH_RESULT, payload=payload, clinical_report=report,
        )
        review = json.loads(output)
        self.assertEqual(review["score_type"], "uncalibrated")
        self.assertIsNone(review["scores"][0]["calibrated_score"])
        self.assertIn("reviewer", review)
        self.assertNotIn("age_band", output + markdown)
        self.assertNotIn("Male", output + markdown)
        self.assertIn("| ODIR | Score", markdown)
        self.assertIn("\n| N |", markdown)
        deferred, _ = build_review_exports(quality=(OK, OK), result_state="inconclusive")
        self.assertEqual(json.loads(deferred)["scores"], [])
        self.assertIsNone(json.loads(deferred)["clinical_analysis"])


if __name__ == "__main__":
    unittest.main()
