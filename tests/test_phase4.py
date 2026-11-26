"""Check Phase 4 gradability, calibration, and report generation."""

import argparse
import csv
import json
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from scipy.special import expit

from scripts import evaluate_v2
from scripts.build_patient_manifest import DATASET, LABELS, ROOT
from scripts.evaluate_mshf_quality import compare_gates
from src.calibration import (
    BORDERLINE, FLAGGED, INCONCLUSIVE, NOT_FLAGGED, RESEARCH_RESULT, calibration_errors,
    fit_platt_scaling, patient_disposition, score_bands, select_thresholds,
)
from src.quality_gate import (
    LOW_QUALITY, PASS, PASS_WITH_OPACITY_WARNING, UNSUPPORTED, QualityResult,
    assess_fundus, assess_jpeg, fit_gradability_classifier,
)


def jpeg(photo: Image.Image) -> bytes:
    stream = BytesIO()
    photo.save(stream, "JPEG", quality=95)
    return stream.getvalue()


class QualityGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with Image.open(ROOT / DATASET / "Training Images" / "3_left.jpg") as original:
            cls.sharp = original.convert("RGB")
        cls.sharp.thumbnail((512, 512))

    def test_in_memory_file_and_spatial_checks(self) -> None:
        result, decoded = assess_jpeg(jpeg(self.sharp))
        self.assertEqual(result.status, PASS)
        self.assertIsNotNone(decoded)
        self.assertGreater(result.metrics.fov_occupancy, 0.35)
        self.assertTrue(np.isfinite(result.metrics.tenengrad))
        for contents in (b"", b"not a jpeg", jpeg(self.sharp.convert("L"))):
            self.assertEqual(assess_jpeg(contents), (
                QualityResult(UNSUPPORTED, assess_jpeg(contents)[0].reason), None,
            ))
        self.assertEqual(assess_jpeg(jpeg(self.sharp.resize((180, 180))))[0].status, LOW_QUALITY)
        self.assertEqual(assess_jpeg(jpeg(self.sharp.convert("L").convert("RGB")))[0].status, UNSUPPORTED)
        screenshot = Image.new("RGB", (900, 600), "white")
        screenshot.paste(self.sharp, (150, 30))
        self.assertFalse(assess_jpeg(jpeg(screenshot))[0].accepted)
        cropped = self.sharp.crop((self.sharp.width // 3, 0, self.sharp.width, self.sharp.height))
        self.assertFalse(assess_jpeg(jpeg(cropped))[0].accepted)

    def test_blur_glare_underexposure_and_opacity_routing(self) -> None:
        rgb = np.array(self.sharp)
        dark = Image.fromarray((0.16 * rgb).astype(np.uint8))
        glare = rgb.copy()
        cv2.circle(glare, (rgb.shape[1] // 2, rgb.shape[0] // 2), 80, (255, 255, 255), -1)
        kernel = np.zeros((71, 71), dtype=np.float32)
        kernel[35, :] = 1 / 71
        smeared = cv2.filter2D(rgb, -1, kernel)
        smeared[rgb.max(axis=2) < 20] = 0
        for image in (dark, Image.fromarray(glare), Image.fromarray(smeared)):
            with self.subTest(image=image):
                self.assertEqual(assess_fundus(image).status, LOW_QUALITY)
        opacity, _ = assess_jpeg((ROOT / DATASET / "Training Images" / "0_left.jpg").read_bytes())
        self.assertEqual(opacity.status, PASS_WITH_OPACITY_WARNING)
        self.assertTrue(opacity.accepted)

    def test_optional_nested_gradability_calibration(self) -> None:
        example = assess_fundus(self.sharp).metrics
        labels = np.tile([0, 0, 1, 1], 15)
        groups = np.repeat(np.arange(30), 2)
        features = [
            replace(example, vessel_contrast=float(2 + 8 * label + index % 3))
            for index, label in enumerate(labels)
        ]
        classifier, oof = fit_gradability_classifier(features, labels, groups, folds=3)
        self.assertTrue(((oof > 0) & (oof < 1)).all())
        self.assertGreater(oof[labels == 1].mean(), oof[labels == 0].mean())
        self.assertGreater(classifier.score(features[2]), classifier.score(features[0]))

    def test_mshf_confusion_uses_the_same_inputs_for_both_gates(self) -> None:
        data = pd.DataFrame({
            "encoded_format": ["JPEG", "JPEG", "PNG"], "reference_usable": [1, 0, 1],
            "gate_accepts": [1, 1, 0], "v2_gate_accepts": [1, 0, 0],
            "jpeg_gate_accepts": [1, 1, 1], "v2_jpeg_gate_accepts": [1, 0, 0],
        })
        comparison = compare_gates(data).set_index(["cohort", "gate"])
        self.assertEqual(comparison.loc[("native_jpeg", "v1"), "unusable_accepted"], 1)
        self.assertEqual(comparison.loc[("native_jpeg", "v2"), "unusable_rejected"], 1)
        self.assertEqual(comparison.loc[("all_as_jpeg", "v2"), "usable_rejected"], 1)


class CalibrationTests(unittest.TestCase):
    def test_platt_fits_prevalence_and_preserves_input_ranking(self) -> None:
        rng = np.random.default_rng(8)
        raw = rng.normal(size=(525, 8))
        actual = rng.binomial(1, expit(1.4 * raw - 1.5))
        calibrator = fit_platt_scaling(raw, actual)
        calibrated = calibrator.transform(raw)
        np.testing.assert_allclose(calibrated.mean(axis=0), actual.mean(axis=0), atol=2e-5)
        np.testing.assert_array_equal(raw.argsort(axis=0), calibrated.argsort(axis=0))
        ece_before, brier_before = calibration_errors(expit(raw), actual)
        ece_after, brier_after = calibration_errors(calibrated, actual)
        self.assertLess(ece_after.mean(), ece_before.mean())
        self.assertLess(brier_after.mean(), brier_before.mean())

    def test_threshold_recall_floor_bands_and_abstention(self) -> None:
        p = np.tile(np.array([[0.9], [0.8], [0.7], [0.6], [0.1]]), (1, 8))
        y = np.tile(np.array([[1], [0], [0], [0], [1]]), (1, 8))
        selected = select_thresholds(p, y, rare_recall_floor=1)
        self.assertEqual(selected[LABELS.index("H")].validation_recall, 1)
        thresholds = np.full(8, 0.5)
        example = np.array([0.55, 0.55, 0.45, 0.449, 0.51, 0, 0, 0])
        self.assertEqual(score_bands(example, thresholds)[:4].tolist(), [FLAGGED, FLAGGED, BORDERLINE, NOT_FLAGGED])
        ok = QualityResult(PASS, "")
        haze = QualityResult(PASS_WITH_OPACITY_WARNING, "")
        self.assertEqual(patient_disposition(example, thresholds, (ok, ok)),
                         (INCONCLUSIVE, "normal_pathology_conflict"))
        self.assertEqual(patient_disposition(example, thresholds, (ok, QualityResult(LOW_QUALITY, "")))[0],
                         LOW_QUALITY)
        example[:2] = 0.25
        self.assertEqual(patient_disposition(example, thresholds, (ok, haze)),
                         (INCONCLUSIVE, "borderline_flags_with_degraded_quality"))
        self.assertEqual(patient_disposition(example, thresholds, (ok, ok))[0], RESEARCH_RESULT)

    def test_identical_predictions_have_a_zero_paired_bootstrap_interval(self) -> None:
        rng = np.random.default_rng(3)
        y, scores = rng.integers(0, 2, (70, 8)), rng.uniform(size=(70, 8))
        result = evaluate_v2.paired_bootstrap(y, scores, scores, samples=15)
        self.assertEqual((result["difference"], result["ci_low"], result["ci_high"]), (0, 0, 0))
        self.assertEqual(result["valid_replicates"], 15)


class EvaluationTests(unittest.TestCase):
    def test_reports_use_frozen_baseline_and_validation_only_fitting(self) -> None:
        """Exercise the reporting path with mock model scores in a temporary directory."""
        rng = np.random.default_rng(2)
        val_logits, test_logits = rng.normal(size=(2, 525, 8))
        frozen_hashes = {
            name: evaluate_v2._sha256(ROOT / name) for name in ("patient_manifest.csv", "patient_splits.csv")
        }
        checkpoint_meta = {"preprocessing": {"resolution": 320, "clahe": None}, "frozen_input_sha256": frozen_hashes}
        with TemporaryDirectory() as temp:
            root = Path(temp)
            checkpoint = root / "synthetic_fixture.pt"
            checkpoint.write_bytes(b"fixture")
            args = argparse.Namespace(
                checkpoint=checkpoint, output_dir=root, device="cpu", workers=0, batch_size=2,
                rare_recall_floor=0.0, bootstrap_samples=12, seed=42,
            )
            with (
                patch.object(evaluate_v2, "load_v2_model", return_value=(
                    SimpleNamespace(use_demographics=False), checkpoint_meta,
                )),
                patch.object(evaluate_v2, "score_dataset", side_effect=[val_logits, test_logits]) as score,
                patch.object(evaluate_v2, "fit_platt_scaling", wraps=fit_platt_scaling) as fit,
                patch.object(evaluate_v2, "assess_jpeg", return_value=(QualityResult(PASS, ""), None)),
                patch.object(Path, "read_bytes", return_value=b""),
                redirect_stdout(StringIO()),
            ):
                evaluate_v2.run(args)
            self.assertEqual([call.args[1].split for call in score.call_args_list], ["validation", "holdout"])
            self.assertIs(fit.call_args.args[0], val_logits)
            with (root / "thresholds_v2.csv").open(newline="") as stream:
                self.assertEqual([row["label"] for row in csv.DictReader(stream)], LABELS)
            scores = pd.read_csv(root / "holdout_scores_v2.csv")
            self.assertEqual(set(scores["ID"]), set(score.call_args.args[1].patient_ids))
            self.assertEqual(len(scores), 525)
            report = json.loads((root / "holdout_summary_v2.json").read_text(encoding="utf-8"))
            self.assertAlmostEqual(report["paired_macro_ap_bootstrap"]["v1_macro_ap"], 0.4807455851)


if __name__ == "__main__":
    unittest.main()
