"""Checks for the label mapping and cutoff-relative display helpers."""

import unittest

import numpy as np

from scripts.build_patient_manifest import LABELS
from scripts.odir_display import CATEGORIES, cutoff_bar_position, describe_signal_relative_to_cutoff
from src.calibration import BAND_MARGIN, BORDERLINE, FLAGGED, NOT_FLAGGED, score_bands


class DisplayTests(unittest.TestCase):
    def test_canonical_mapping_and_roles(self) -> None:
        self.assertEqual([category.code for category in CATEGORIES], LABELS)
        self.assertEqual([category.role for category in CATEGORIES], ["baseline", *(["finding"] * 7)])
        for category in CATEGORIES:
            for copy in (category.display_name, category.plain_description, category.eyecare_note):
                self.assertNotRegex(copy.lower(), r"\b(?:probabilit(?:y|ies)|likelihood|confidence|healthy|normal eye|all[ -]clear)\b|% chance")

    def test_cutoff_bar_anchors_and_midpoints(self) -> None:
        for cutoff in (0.19, 0.376, 0.875):
            self.assertEqual(cutoff_bar_position(0.0, cutoff), 0.0)
            self.assertAlmostEqual(cutoff_bar_position(cutoff / 2, cutoff), 0.25)
            self.assertEqual(cutoff_bar_position(cutoff, cutoff), 0.50)
            self.assertAlmostEqual(cutoff_bar_position((cutoff + 1) / 2, cutoff), 0.75)
            self.assertEqual(cutoff_bar_position(1.0, cutoff), 1.0)
        self.assertEqual(cutoff_bar_position(0.0, 0.0), 0.50)
        self.assertEqual(cutoff_bar_position(1.0, 1.0), 0.50)

    def test_relative_copy_preserves_existing_band_boundaries(self) -> None:
        cutoff = 0.5
        lower, upper = cutoff - BAND_MARGIN, cutoff + BAND_MARGIN
        cases = (
            (0.1, NOT_FLAGGED, "Well below research cutoff"),
            (np.nextafter(lower, 0), NOT_FLAGGED, "Below research cutoff"),
            (lower, BORDERLINE, "Near cutoff (just below)"),
            (cutoff, BORDERLINE, "Near cutoff (slightly above)"),
            (np.nextafter(upper, 0), BORDERLINE, "Near cutoff (slightly above)"),
            (upper, FLAGGED, "Above research cutoff"),
            (0.8, FLAGGED, "Clearly above research cutoff"),
        )
        for score, expected_band, expected_copy in cases:
            with self.subTest(score=score):
                band = score_bands(np.full(8, score), np.full(8, cutoff))[0]
                self.assertEqual(band, expected_band)
                self.assertEqual(describe_signal_relative_to_cutoff(score, cutoff, band), expected_copy)
