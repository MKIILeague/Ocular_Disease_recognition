"""Phase 5 quality, Streamlit state, and in-memory display tests."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image
from streamlit.testing.v1 import AppTest

from scripts.build_patient_manifest import DATASET, LABELS, ROOT
from scripts.inspection_ui import CLAHE
from scripts.odir_display import NO_FINDINGS
from scripts.visual_annotator import FOCUS_LABEL, HEAT_POINTER
from src.calibration import BORDERLINE, FLAGGED, INCONCLUSIVE, NOT_FLAGGED, RESEARCH_RESULT, PlattScaling, score_bands
from src.inference import PairAttribution, VisionEngine, VisionResult, _dominant_region, _overlay
from src.llm_analyzer import MODEL_V1, MODEL_V2
from src.model_v2 import PairedEyeODIRModel
from src.quality_gate import LOW_QUALITY, MAX_BYTES, PASS, UNSUPPORTED, QualityResult, assess_jpeg


class ImagePrivacyTests(unittest.TestCase):
    def test_gate_decodes_in_memory_and_rejects_bad_or_oversized_jpegs(self) -> None:
        contents = (ROOT / DATASET / "Training Images" / "7_left.jpg").read_bytes()
        with patch.object(Image.Image, "save", side_effect=AssertionError("Unexpected image write")):
            result, photo = assess_jpeg(contents)
            self.assertTrue(result.accepted)
            self.assertIsInstance(photo, Image.Image)
            self.assertEqual(assess_jpeg(b"x" * (MAX_BYTES + 1))[0].status, UNSUPPORTED)
            self.assertEqual(assess_jpeg(b"JPEG-looking text")[0].status, UNSUPPORTED)

    def test_attribution_stays_in_field_and_reports_image_orientation(self) -> None:
        photo = Image.new("RGB", (300, 200), (80, 30, 15))
        heat = np.zeros((30, 20))
        heat[:10, 12:] = 1
        self.assertEqual(_dominant_region(heat), "upper_right")
        self.assertIsNone(_dominant_region(np.ones_like(heat)))
        result = _overlay(photo, heat, (40, 30, 260, 170), 1.0)
        self.assertEqual(result.size, photo.size)
        self.assertEqual(photo.getpixel((5, 5)), result.getpixel((5, 5)))
        self.assertNotEqual(photo.getpixel((225, 48)), result.getpixel((225, 48)))

    def test_v2_fixture_scores_with_calibration_and_captum(self) -> None:
        old_threads = torch.get_num_threads()
        torch.set_num_threads(min(old_threads, 2))
        try:
            model = PairedEyeODIRModel(weights=None).eval()
            calibrator = PlattScaling((0.5,) * 8, (-2.0,) * 8)
            engine = VisionEngine(model, torch.device("cpu"), np.full(8, 0.5), MODEL_V2,
                                  resolution=320, calibrator=calibrator)
            photos = (Image.new("RGB", (470, 400), "#5E301E"), Image.new("RGB", (510, 320), "#734223"))
            prepared = engine.prepare(photos)
            with torch.inference_mode():
                logits = model.patient_logits(prepared.images[:, 0], prepared.images[:, 1])[0].numpy()
            result = engine.predict(prepared, (QualityResult(PASS, ""),) * 2)
            np.testing.assert_allclose(result.scores, calibrator.transform(logits))
            self.assertEqual(result.eye_scores.shape, (2, 8))
            attribution = engine.explain(prepared, photos, "D", render=True, include_maps=True)
            self.assertEqual([eye.size for eye in attribution.overlays], [eye.size for eye in photos])
            self.assertEqual([heat.shape for heat in attribution.maps],
                             [(y1 - y0, x1 - x0) for x0, y0, x1, y1 in prepared.content_boxes])
        finally:
            torch.set_num_threads(old_threads)


class AppStateTests(unittest.TestCase):
    def setUp(self) -> None:
        st.cache_resource.clear()
        self.app_path = ROOT / "app.py"

    def tearDown(self) -> None:
        st.cache_resource.clear()

    def _assert_banner(self, app: AppTest) -> None:
        self.assertTrue(app.warning)
        self.assertIn("Urgent retinal symptoms", app.warning[0].value)
        self.assertFalse(app.exception)

    def test_unavailable_demo_keeps_photo_source_available(self) -> None:
        with patch("pandas.read_csv", side_effect=FileNotFoundError("missing manifest")), patch(
            "src.inference.load_vision_engine",
        ) as load:
            app = AppTest.from_file(self.app_path).run(timeout=25)
        self._assert_banner(app)
        self.assertIn("switch to Upload photos", app.error[0].value)
        self.assertIn("Upload photos", app.radio[0].options)
        load.assert_not_called()

    def test_low_quality_and_unsupported_states_block_inference_and_analysis(self) -> None:
        cases = ((LOW_QUALITY, "Image quality too low"), (UNSUPPORTED, "Unsupported image"))
        for state, title in cases:
            with self.subTest(state=state), patch(
                "src.quality_gate.assess_jpeg", return_value=(QualityResult(state, "Rejected test input."), None),
            ), patch("src.inference.load_vision_engine") as load, patch(
                "src.llm_analyzer.generate_clinical_analysis",
            ) as analyzer:
                app = AppTest.from_file(self.app_path).run(timeout=25)
                self._assert_banner(app)
                self.assertEqual([heading.value for heading in app.subheader], [title])
                self.assertEqual(len(app.radio), 1)
                self.assertTrue(any(item.label == "Step 9 clinician review export" for item in app.expander))
                load.assert_not_called()
                analyzer.assert_not_called()

    def test_research_result_views_and_inconclusive_reset(self) -> None:
        engine = Mock(
            model_version=MODEL_V1, fallback_note="This result uses the v1 fallback.",
            age_scaling=None, thresholds=np.full(8, 0.5),
        )
        scores = np.full(8, 0.1)
        bands = score_bands(scores, engine.thresholds)
        engine.predict.return_value = VisionResult(scores, None, bands, RESEARCH_RESULT, "")
        engine.prepare.side_effect = lambda photos, *_: SimpleNamespace(
            source_boxes=tuple((0, 0, *photo.size) for photo in photos),
        )
        heat = np.zeros((80, 80), dtype=np.float32)
        heat[36:46, 30:40] = 1
        engine.explain.return_value = PairAttribution(("upper_left", None), maps=(heat, heat))
        with patch("src.inference.load_vision_engine", return_value=engine), patch.dict(
            "os.environ", {"ODIR_LLM_BACKEND": "fallback"},
        ):
            app = AppTest.from_file(self.app_path).run(timeout=30)
            self._assert_banner(app)
            self.assertIn("Research result", [heading.value for heading in app.subheader])
            self.assertIn(NO_FINDINGS, [item.value for item in app.info])
            self.assertIn("Grounded clinical analysis", [heading.value for heading in app.subheader])
            self.assertIsNone(app.selectbox(key="inspection_pattern").value)
            display = next(item for item in app.selectbox if item.label == "Photo display")
            display.set_value(CLAHE).run(timeout=30)
            self.assertIn("Green-channel contrast enhancement for visual review.", [item.value for item in app.caption])
            display.set_value(HEAT_POINTER).run(timeout=30)
            self.assertNotIn(FOCUS_LABEL, [item.value for item in app.caption])
            app.selectbox(key="inspection_pattern").set_value("D").run(timeout=30)
            self._assert_banner(app)
            self.assertEqual(engine.explain.call_args.args[2], "D")
            self.assertTrue(engine.explain.call_args.kwargs["include_maps"])
            self.assertIn(FOCUS_LABEL, [item.value for item in app.caption])
            self.assertIn("#### Diabetic retinal signs", [item.value for item in app.markdown])
            app.button(key="inspect_G").click().run(timeout=30)
            self.assertEqual(app.selectbox(key="inspection_pattern").value, "G")
            self.assertEqual(engine.explain.call_args.args[2], "G")
            self.assertIn("#### Optic nerve signs (glaucoma pattern)", [item.value for item in app.markdown])
            eye = next(item for item in app.selectbox if item.label == "Eye view")
            eye.set_value("Right eye only").run(timeout=30)
            self.assertNotIn("**Left eye**", [item.value for item in app.markdown])
            self.assertIn("**Right eye**", [item.value for item in app.markdown])
            self.assertEqual(engine.explain.call_count, 2)
            engine.predict.return_value = VisionResult(scores, None, bands, INCONCLUSIVE, "normal_pathology_conflict")
            app.run(timeout=30)
            self._assert_banner(app)
            self.assertEqual([heading.value for heading in app.subheader], ["Inconclusive"])
            self.assertEqual(len(app.radio), 1)
            self.assertNotIn("clinical_report", app.session_state)

    def test_research_result_prioritizes_findings_and_preserves_csv_cutoffs(self) -> None:
        cutoffs = pd.read_csv(ROOT / "evaluation" / "thresholds.csv", index_col="Label").loc[LABELS, "both_eyes"]
        scores = np.array([0.361, 0.437, 0.220, 0.002, 0.0, 0.0, 0.0, 0.208])
        bands = score_bands(scores, cutoffs.to_numpy())
        engine = Mock(model_version=MODEL_V1, fallback_note=None, age_scaling=None, thresholds=cutoffs.to_numpy())
        engine.predict.return_value = VisionResult(scores, None, bands, RESEARCH_RESULT, "")
        engine.explain.return_value = PairAttribution((None, None), None)
        with patch("src.inference.load_vision_engine", return_value=engine), patch.dict(
            "os.environ", {"ODIR_LLM_BACKEND": "fallback"},
        ):
            app = AppTest.from_file(self.app_path).run(timeout=30)
        self._assert_banner(app)
        summary = app.info[0].value
        self.assertIn("2 retinal patterns flagged for follow-up review (Diabetic retinal signs, Other retinal abnormalities).", summary)
        self.assertIn("Borderline:** Optic nerve signs (glaucoma pattern).", summary)
        self.assertNotIn("Typical retinal appearance", summary)
        self.assertEqual(app.selectbox(key="inspection_pattern").value, "D")
        cards = [item.value for item in app.markdown if item.value.startswith("**")
                 and item.value not in ("**Left eye**", "**Right eye**")]
        self.assertEqual(cards[:3], ["**Diabetic retinal signs**", "**Other retinal abnormalities**",
                                     "**Optic nerve signs (glaucoma pattern)**"])
        audit = next(item for item in app.expander if item.label == "Technical research scores & validation cutoffs")
        table = audit.dataframe[0].value
        self.assertEqual(table["Code"].tolist(), LABELS)
        np.testing.assert_array_equal(table["Raw score"], scores)
        np.testing.assert_array_equal(table["Validation cutoff"], cutoffs)
        np.testing.assert_array_equal(table["Diff from cutoff"], scores - cutoffs)
        self.assertEqual(table["Band"].tolist(),
                         [BORDERLINE, FLAGGED, BORDERLINE, NOT_FLAGGED, NOT_FLAGGED, NOT_FLAGGED, NOT_FLAGGED, FLAGGED])
        for item in (*app.info, *app.markdown, *app.caption):
            self.assertNotRegex(item.value.lower(), r"\b(?:probabilit(?:y|ies)|likelihood|confidence|healthy|normal eye|all[ -]clear)\b|% chance")


if __name__ == "__main__":
    unittest.main()
