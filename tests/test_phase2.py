"""Check Phase 2 augmentation constraints and frozen-split data flow."""

import unittest
from unittest.mock import patch

import albumentations as A
import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader

from scripts.build_eye_aux_targets import parse_eye_keywords
from scripts.build_patient_manifest import LABELS
from src.augmentation import DiseaseAwareFundusAugmentor, GreenCLAHE
from src.dataset import PairedODIRDataset, build_rare_class_sampler
from src.preprocessing import normalize_fundus, preprocess_fundus


def labels(*codes: str) -> list[int]:
    return [int(code in codes) for code in LABELS]


class AugmentationTests(unittest.TestCase):
    def test_comorbid_eye_uses_all_safety_constraints(self) -> None:
        augmentor = DiseaseAwareFundusAugmentor()
        codes = frozenset({"D", "G", "A", "H", "M", "O"})
        pixels = np.indices((320, 320, 3)).sum(axis=0).astype(np.uint8)
        augmented = augmentor(Image.fromarray(pixels), labels(*codes))
        geometry, photometry = augmentor._pipelines[codes]
        scale = geometry.transforms[0].scale
        self.assertTrue(all(0.90 <= low <= high <= 1.0 for low, high in scale.values()))
        self.assertEqual(len(geometry.transforms), 1)
        self.assertFalse(any(
            isinstance(transform, (A.GaussianBlur, A.MotionBlur, A.GaussNoise, A.CoarseDropout, A.ColorJitter))
            for transform in photometry.transforms
        ))
        sharpen = next(t for t in photometry.transforms if isinstance(t, A.Sharpen))
        clahe = next(t for t in photometry.transforms if isinstance(t, GreenCLAHE))
        self.assertEqual((sharpen.p, clahe.p, clahe.clip_limit), (1.0, 1.0, 1.25))
        self.assertEqual(augmented.size, (320, 320))
        with self.assertRaises(ValueError):
            augmentor(Image.new("RGB", (319, 320)), labels("H"))

    def test_class_specific_transforms_and_seed(self) -> None:
        pixels = np.indices((320, 320, 3)).sum(axis=0).astype(np.uint8)
        photo = Image.fromarray(pixels)
        first, second = DiseaseAwareFundusAugmentor(seed=8), DiseaseAwareFundusAugmentor(seed=8)
        for code in LABELS:
            before, after = first(photo, labels(code)), second(photo, labels(code))
            np.testing.assert_array_equal(before, after)
        diabetic = first._pipelines[frozenset({"D"})][1].transforms
        self.assertEqual(next(t.p for t in diabetic if isinstance(t, GreenCLAHE)), 0.7)
        cataract = first._pipelines[frozenset({"C"})][1].transforms
        self.assertTrue(any(isinstance(t, A.GaussNoise) for t in cataract))


class PairedDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.train = PairedODIRDataset("train", seed=9)

    def test_validation_and_holdout_skip_auxiliary_file(self) -> None:
        import pandas as pd

        with patch("src.dataset.pd.read_csv", wraps=pd.read_csv) as read_csv:
            for split in ("validation", "holdout"):
                dataset = PairedODIRDataset(split, clahe="green")
                self.assertEqual(len(dataset), 525)
                self.assertEqual(dataset.age_mean, self.train.age_mean)
                self.assertEqual(dataset.age_std, self.train.age_std)
                sample = dataset[0]
                self.assertFalse(sample.eye_masks.any())
                self.assertFalse(sample.eye_targets.any())
                with Image.open(dataset.image_paths[0][0]) as photo:
                    expected = preprocess_fundus(photo, clahe="green")[0]
                torch.testing.assert_close(sample.left, expected, rtol=0, atol=0)
                torch.testing.assert_close(dataset[0].left, sample.left, rtol=0, atol=0)
        self.assertEqual([call.args[0].name for call in read_csv.call_args_list],
                         ["patient_manifest.csv", "patient_splits.csv"] * 2)

    def test_train_collation_and_slot_swap(self) -> None:
        batch = next(iter(DataLoader(self.train, batch_size=2, num_workers=2)))
        self.assertEqual(batch.left.shape, (2, 3, 320, 320))
        self.assertEqual(batch.right.shape, batch.left.shape)
        self.assertEqual(batch.demographics.shape, (2, 2))
        self.assertEqual(batch.patient_target.shape, (2, 8))
        self.assertEqual(batch.eye_targets.shape, (2, 2, 8))
        self.assertEqual(batch.eye_masks.shape, (2, 2))
        self.assertTrue(torch.isfinite(batch.left).all())
        flipped = PairedODIRDataset(
            "train", augmentor=DiseaseAwareFundusAugmentor(seed=5, flip_probability=1),
            other_mixup_probability=0,
        )
        plain = PairedODIRDataset(
            "train", augmentor=DiseaseAwareFundusAugmentor(seed=5, flip_probability=0),
            other_mixup_probability=0,
        )
        n, o = LABELS.index("N"), LABELS.index("O")
        pairs = flipped.eye_targets
        selection = (
            flipped.eye_masks.all(dim=1) & (pairs[:, 0, n] == 1) & (pairs[:, 1, o] == 1)
            & (pairs.sum(dim=(1, 2)) == 2)
        )
        idx = int(selection.nonzero()[0].item())
        sample = flipped[idx]
        (left, right), swapped = plain.training_views(idx)
        self.assertFalse(swapped)
        torch.testing.assert_close(sample.left, normalize_fundus(ImageOps.mirror(right)), rtol=0, atol=0)
        torch.testing.assert_close(sample.right, normalize_fundus(ImageOps.mirror(left)), rtol=0, atol=0)
        torch.testing.assert_close(sample.eye_targets, flipped.eye_targets[idx].flip(0))
        torch.testing.assert_close(sample.eye_masks, flipped.eye_masks[idx].flip(0))
        torch.testing.assert_close(sample.patient_target, plain.patient_targets[idx])

    def test_other_mixup_matches_subtype_side_and_patient_target(self) -> None:
        self.assertEqual(parse_eye_keywords("epiretinal membrane").other_cluster, "erm")
        self.assertEqual(parse_eye_keywords("branch retinal vein occlusion").other_cluster, "brvo")
        self.assertEqual(parse_eye_keywords("epiretinal membrane, branch retinal vein occlusion").other_cluster, "")
        dataset = PairedODIRDataset("train", other_mixup_probability=1)
        key = next(key for key, group in dataset._mix_groups.items() if len(group) >= 2)
        side, _, targets = key
        index = dataset._mix_groups[key][0]
        base = Image.new("RGB", (320, 320), (120, 95, 55))
        donor_image = Image.new("RGB", base.size, (80, 55, 25))
        with patch.object(dataset, "_training_view", return_value=donor_image) as donor_call:
            mixed = dataset._mix_other_eye(base, index, side)
        donor, donor_side = donor_call.call_args.args
        self.assertNotEqual(donor, index)
        self.assertEqual(donor_side, side)
        self.assertEqual(dataset._mix_keys[donor, side], key)
        self.assertEqual(tuple(dataset.patient_targets[donor].tolist()), targets)
        self.assertNotEqual(base.getpixel((160, 160)), mixed.getpixel((160, 160)))

    def test_sampler_is_seeded_and_oversamples_all_rare_classes(self) -> None:
        sampled = list(build_rare_class_sampler(self.train))
        self.assertEqual(sampled, list(build_rare_class_sampler(self.train)))
        self.assertEqual(len(sampled), len(self.train))
        for code in ("G", "C", "A", "H", "M"):
            idx = LABELS.index(code)
            self.assertGreater(self.train.patient_targets[sampled, idx].sum(),
                               self.train.patient_targets[:, idx].sum())
        with self.assertRaises(ValueError):
            build_rare_class_sampler(PairedODIRDataset("validation"))


if __name__ == "__main__":
    unittest.main()
