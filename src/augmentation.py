"""Training-only, label-conditional augmentation for paired fundus views."""

from collections.abc import Sequence
from random import Random
from typing import TypeAlias

import albumentations as A
import cv2
import numpy as np
from PIL import Image
from torch.utils.data import get_worker_info

from scripts.build_patient_manifest import LABELS
from src.preprocessing import apply_clahe

EyeLabels: TypeAlias = Sequence[int] | None
EyePair: TypeAlias = tuple[Image.Image, Image.Image]
MIN_RESOLUTION = 320


class GreenCLAHE(A.ImageOnlyTransform):
    def __init__(self, clip_limit: float, p: float) -> None:
        super().__init__(p=p)
        self.clip_limit = clip_limit

    def apply(self, img: np.ndarray, **params: object) -> np.ndarray:
        return np.asarray(apply_clahe(Image.fromarray(img), clip_limit=self.clip_limit))


def _positive_labels(eye_labels: EyeLabels) -> frozenset[str]:
    if eye_labels is None:
        return frozenset()
    if len(eye_labels) != len(LABELS) or any(value not in (0, 1) for value in eye_labels):
        raise ValueError("Expected eight binary eye labels in ODIR order.")
    return frozenset(code for code, value in zip(LABELS, eye_labels) if value)


class DiseaseAwareFundusAugmentor:
    """Augment oriented RGB model views and reflect eyes only as a pair."""

    def __init__(self, seed: int = 42, flip_probability: float = 0.5) -> None:
        if not 0 <= flip_probability <= 1:
            raise ValueError("Flip probability must be between zero and one.")
        self.flip_probability = flip_probability
        self._rng = Random(seed)
        self._seed = seed
        self._worker_seed: int | None = None
        self._pipelines: dict[frozenset[str], tuple[A.Compose, A.Compose]] = {}
        self._mirror = A.HorizontalFlip(p=1.0)

    def _sync_worker(self) -> None:
        worker = get_worker_info()
        if worker is not None and worker.seed != self._worker_seed:
            self._worker_seed = worker.seed
            self._rng.seed(self._seed + worker.seed)
            self._pipelines.clear()

    def _build(self, codes: frozenset[str]) -> tuple[A.Compose, A.Compose]:
        # Disc and vascular constraints take precedence over zoom in comorbid eyes.
        if "G" in codes:
            scale, translation, degrees = (0.94, 0.99), 0.01, 8 if "H" in codes else 15
        elif "H" in codes:
            scale, translation, degrees = (0.98, 1.0), 0.01, 8
        elif "M" in codes:
            scale, translation, degrees = (0.96, 1.02), 0.0, 12
        elif codes & {"A", "D"}:
            scale, translation, degrees = (1.0, 1.05), 0.0, 15
        else:
            scale, translation, degrees = (1.0, 1.0), 0.0, 15
        geometry = A.Affine(
            scale=scale, keep_ratio=True, translate_percent=(-translation, translation),
            rotate=(-degrees, degrees), interpolation=cv2.INTER_LINEAR,
            border_mode=cv2.BORDER_CONSTANT, fill=0, p=0.85,
        )
        # Mild exposure jitter is safe across labels. Cataract gets additional
        # sensor-like noise, while AMD gets saturation jitter without hue shifts.
        strength = 0.10 if codes & {"A", "C"} and "M" not in codes else 0.05
        photo_transforms: list[A.BasicTransform] = [
            A.RandomBrightnessContrast(
                brightness_limit=strength, contrast_limit=strength,
                brightness_by_max=False, ensure_safe_range=True, p=0.55,
            ),
        ]
        if "A" in codes and "M" not in codes:
            photo_transforms.append(
                A.ColorJitter(brightness=0, contrast=0, saturation=0.15, hue=0, p=0.45)
            )
        if "C" in codes:
            photo_transforms.append(A.GaussNoise(std_range=(0.006, 0.018), p=0.35))
        if "H" in codes:
            photo_transforms.append(A.Sharpen(alpha=(0.05, 0.12), lightness=(0.85, 1.0), p=1.0))
        if codes & {"D", "G", "H", "O"}:
            probability = 1.0 if "H" in codes else 0.7 if "D" in codes else 0.35
            clip_limit = 1.25 if codes & {"M", "O"} else 2.0
            photo_transforms.append(GreenCLAHE(clip_limit, probability))
        return (
            A.Compose([geometry], seed=self._rng.getrandbits(32), strict=True),
            A.Compose(photo_transforms, seed=self._rng.getrandbits(32), strict=True),
        )

    def __call__(self, image: Image.Image, eye_labels: EyeLabels) -> Image.Image:
        codes = _positive_labels(eye_labels)
        if "H" in codes and min(image.size) < MIN_RESOLUTION:
            raise ValueError("Hypertension training views require at least 320 by 320 pixels.")
        self._sync_worker()
        if codes not in self._pipelines:
            self._pipelines[codes] = self._build(codes)
        geometry, photometry = self._pipelines[codes]
        view = geometry(image=np.asarray(image.convert("RGB")))["image"]
        enhanced = photometry(image=view)["image"].copy()
        if "M" in codes:
            # Bound the adjustment and preserve headroom at both ends of the range.
            reference = view.astype(np.int16)
            low = np.maximum(reference - 16, np.minimum(reference, 1))
            high = np.minimum(reference + 16, np.maximum(reference, 254))
            enhanced = np.clip(enhanced, low, high).astype(np.uint8)
        enhanced[view.max(axis=2) == 0] = 0
        return Image.fromarray(enhanced)

    def augment_pair(
        self, images: EyePair, labels: tuple[EyeLabels, EyeLabels],
    ) -> tuple[EyePair, bool]:
        left, right = (self(image, target) for image, target in zip(images, labels))
        # Only reflect pairs with known, flip-eligible annotations on both sides.
        can_flip = all(_positive_labels(target) in ({"N"}, {"O"}) for target in labels)
        if can_flip and self._rng.random() < self.flip_probability:
            return (
                Image.fromarray(self._mirror(image=np.asarray(right))["image"]),
                Image.fromarray(self._mirror(image=np.asarray(left))["image"]),
            ), True
        return (left, right), False
