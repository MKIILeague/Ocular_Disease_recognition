"""Verify the clinical knowledge base, shared transforms, and training-only targets."""

import csv
import json
import unittest
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps
from torchvision.models import ResNet18_Weights
from torchvision.transforms import functional as TF

from scripts import build_eye_aux_targets as aux
from src.preprocessing import apply_clahe, crop_fundus_fov, prepare_fundus, preprocess_fundus


class ClinicalKnowledgeBaseTests(unittest.TestCase):
    def test_category_order_and_schema(self) -> None:
        path = aux.ROOT / "knowledge" / "odir_clinical_kb.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual([entry["code"] for entry in data["categories"]], aux.LABELS)
        for entry in data["categories"]:
            with self.subTest(code=entry["code"]):
                for key in ("name", "anatomical_zone", "standard_treatment_overview", "triage_guidance"):
                    self.assertTrue(isinstance(entry[key], str) and entry[key].strip())
                for key in ("retinal_biomarkers", "confirmatory_diagnostics", "comorbidity_notes", "sources"):
                    self.assertIsInstance(entry[key], list)
                    self.assertTrue(entry[key])
                    self.assertTrue(all(isinstance(item, str) and item.strip() for item in entry[key]))
        for term in ("floaters", "flashes", "dark curtain", "immediately"):
            self.assertIn(term, data["urgent_red_flags"].lower())
        self.assertIn("research", data["research_disclaimer"].lower())
        self.assertEqual(data["no_category_flagged"], "No ODIR category flagged.")


class PreprocessingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.image = Image.new("RGB", (400, 280))
        draw = ImageDraw.Draw(self.image)
        draw.ellipse((80, 30, 300, 250), fill=(160, 75, 35))
        draw.line((120, 120, 260, 135), fill=(126, 49, 30), width=4)
        draw.rectangle((0, 0, 14, 10), fill=(250, 250, 250))

    def test_crop_preserves_retina_and_ignores_corner_artifact(self) -> None:
        cropped, (x0, y0, x1, y1) = crop_fundus_fov(self.image)
        self.assertTrue(60 <= x0 <= 80 and 10 <= y0 <= 30)
        self.assertTrue(301 <= x1 <= 320 and 251 <= y1 <= 270)
        self.assertEqual(cropped.getpixel((190 - x0, 150 - y0)), self.image.getpixel((190, 150)))
        dark = Image.new("RGB", (400, 280))
        self.assertEqual(crop_fundus_fov(dark)[1], (0, 0, 400, 280))

    def test_clahe_modes_are_deterministic(self) -> None:
        original = np.asarray(self.image)
        for mode in ("green", "lab"):
            with self.subTest(mode=mode):
                output = np.asarray(apply_clahe(self.image, mode))
                np.testing.assert_array_equal(output, np.asarray(apply_clahe(self.image, mode)))
                self.assertFalse(np.array_equal(output, original))
                np.testing.assert_array_equal(output[original.max(axis=2) == 0], 0)
                if mode == "green":
                    np.testing.assert_array_equal(output[:, :, [0, 2]], original[:, :, [0, 2]])

    def test_size_toggle_and_geometry(self) -> None:
        full = Image.new("RGB", (400, 200), (160, 75, 35))
        tensor, crop, content = preprocess_fundus(full)
        enhanced, enhanced_crop, enhanced_content = preprocess_fundus(full, clahe="green")
        self.assertEqual(tensor.shape, (3, 320, 320))
        self.assertEqual(crop, (0, 0, 400, 200))
        self.assertEqual(content, (0, 80, 320, 240))
        self.assertEqual((enhanced_crop, enhanced_content), (crop, content))
        self.assertFalse(torch.equal(tensor, enhanced))
        self.assertTrue(torch.isfinite(tensor).all())
        self.assertEqual(preprocess_fundus(full, 384)[0].shape, (3, 384, 384))
        with self.assertRaises(ValueError):
            preprocess_fundus(full, 0)

    def test_v1_matches_original_transform_on_real_eye_pair(self) -> None:
        for side in ("left", "right"):
            with self.subTest(side=side):
                with Image.open(aux.ROOT / aux.DATASET / "Training Images" / f"0_{side}.jpg") as photo:
                    tensor, box = prepare_fundus(photo)
                    v2_tensor, source_box, _ = preprocess_fundus(photo, clahe="lab")
                    expected = ImageOps.contain(
                        ImageOps.exif_transpose(photo).convert("RGB"), (224, 224), Image.Resampling.BILINEAR,
                    )
                x, y = round((224 - expected.width) / 2), round((224 - expected.height) / 2)
                padded = Image.new("RGB", (224, 224))
                padded.paste(expected, (x, y))
                normalization = ResNet18_Weights.IMAGENET1K_V1.transforms()
                reference = TF.normalize(TF.to_tensor(padded), normalization.mean, normalization.std)
                self.assertTrue(torch.equal(reference, tensor))
                self.assertEqual(box, (x, y, x + expected.width, y + expected.height))
                self.assertEqual(v2_tensor.shape, (3, 320, 320))
                self.assertTrue(torch.isfinite(v2_tensor).all())
                self.assertGreater(source_box[2], source_box[0])


class EyeAuxTargetTests(unittest.TestCase):
    def test_unambiguous_and_uncertain_annotations(self) -> None:
        self.assertEqual(aux.parse_eye_keywords(" lens dust，NORMAL FUNDUS ").labels[0], 1)
        self.assertEqual(
            aux.parse_eye_keywords("Moderate non proliferative retinopathy；hypertensive retinopathy"),
            aux.EyeTarget((0, 1, 0, 0, 0, 1, 0, 0), 1),
        )
        for value in (None, "lens dust", "suspected glaucoma", "drusen", "refractive media opacity",
                      "normal fundus, cataract", "glaucoma, low image quality"):
            with self.subTest(annotation=value):
                self.assertEqual(aux.parse_eye_keywords(value), aux.EyeTarget((0,) * 8, 0))

    def test_workbook_access_and_export_use_only_frozen_training_ids(self) -> None:
        with (aux.ROOT / "patient_splits.csv").open(newline="", encoding="utf-8-sig") as stream:
            expected = {int(row["ID"]) for row in csv.DictReader(stream) if row["split"] == "train"}
        with patch.object(aux, "parse_eye_keywords", wraps=aux.parse_eye_keywords) as parse:
            targets = aux.build_eye_aux_targets()
        self.assertEqual(targets.keys(), expected)
        self.assertEqual(len(expected), 2450)
        self.assertEqual(parse.call_count, 2 * len(expected))
        self.assertEqual(targets[0], (
            aux.EyeTarget((0, 0, 0, 1, 0, 0, 0, 0), 1),
            aux.EyeTarget((1, 0, 0, 0, 0, 0, 0, 0), 1),
        ))
        with aux.OUTPUT.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            self.assertEqual(reader.fieldnames, aux.FIELDS)
            rows = list(reader)
        self.assertEqual([int(row["ID"]) for row in rows], sorted(expected))
        for row in rows:
            left, right = targets[int(row["ID"])]
            self.assertEqual([int(row[field]) for field in aux.FIELDS[1:-2]],
                             [*left.labels, left.mask, *right.labels, right.mask])
            self.assertEqual((row["left_o_cluster"], row["right_o_cluster"]),
                             (left.other_cluster, right.other_cluster))


if __name__ == "__main__":
    unittest.main()
