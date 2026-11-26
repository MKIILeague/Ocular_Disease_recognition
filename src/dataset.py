"""Frozen patient splits, paired fundus samples, and training-only sampling."""

from collections import defaultdict
from pathlib import Path
from random import Random
from typing import Literal, NamedTuple

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import Tensor
from torch.utils.data import Dataset, WeightedRandomSampler, get_worker_info

from scripts.build_patient_manifest import LABELS, ROOT
from src.augmentation import MIN_RESOLUTION, DiseaseAwareFundusAugmentor, EyePair
from src.preprocessing import (
    DEFAULT_RESOLUTION, ClaheMode, crop_fundus_fov, letterbox_fundus, normalize_fundus,
    preprocess_fundus,
)

Split = Literal["train", "validation", "holdout"]
SPLIT_COUNTS = {"train": 2450, "validation": 525, "holdout": 525}
SIDES = ("left", "right")
O_INDEX = LABELS.index("O")


class PairedODIRSample(NamedTuple):
    left: Tensor
    right: Tensor
    demographics: Tensor
    patient_target: Tensor
    eye_targets: Tensor
    eye_masks: Tensor


class PairedODIRDataset(Dataset[PairedODIRSample]):
    """Return a patient sample. Eye targets and masks follow the image slot order."""

    def __init__(
        self,
        split: Split,
        *,
        root: Path = ROOT,
        resolution: int = DEFAULT_RESOLUTION,
        clahe: ClaheMode | None = None,
        seed: int = 42,
        augmentor: DiseaseAwareFundusAugmentor | None = None,
        other_mixup_probability: float = 0.25,
    ) -> None:
        if split not in SPLIT_COUNTS:
            raise ValueError(f"Invalid frozen split: {split!r}.")
        if not isinstance(resolution, int) or resolution < MIN_RESOLUTION:
            raise ValueError("The paired pipeline requires a resolution of at least 320 pixels.")
        if clahe not in (None, "green", "lab") or not 0 <= other_mixup_probability <= 1:
            raise ValueError("Invalid CLAHE mode or MixUp probability.")
        self.split = split
        self.resolution = resolution
        self.clahe = clahe
        self.other_mixup_probability = other_mixup_probability
        self._seed = seed
        self._mix_rng = Random(seed)
        self._worker_seed: int | None = None

        manifest = pd.read_csv(root / "patient_manifest.csv", index_col="ID")
        assigned = pd.read_csv(root / "patient_splits.csv", index_col="ID")["split"]
        if (
            not manifest.index.is_unique or not assigned.index.is_unique
            or manifest.index.hasnans or assigned.index.hasnans
            or set(assigned.index) != set(manifest.index) or assigned.value_counts().to_dict() != SPLIT_COUNTS
        ):
            raise ValueError("Expected the complete frozen patient manifest and split assignments.")
        manifest = manifest.join(assigned)
        rows = manifest.loc[manifest["split"] == split]
        self.patient_ids = tuple(int(value) for value in rows.index)
        self.image_paths = tuple(
            (root / left, root / right)
            for left, right in rows[["left_path", "right_path"]].itertuples(index=False, name=None)
        )
        self.patient_targets = self._binary_tensor(rows[LABELS])

        training_ages = manifest.loc[manifest["split"] == "train", "Patient Age"].to_numpy(dtype=float)
        ages = rows["Patient Age"].to_numpy(dtype=float)
        sex = rows["Patient Sex"].map({"Female": 0.0, "Male": 1.0}).to_numpy(dtype=float)
        self.age_mean = float(training_ages.mean())
        self.age_std = float(training_ages.std())
        if (
            not np.isfinite(training_ages).all() or not np.isfinite(ages).all()
            or not np.isfinite(sex).all() or self.age_std <= 0
        ):
            raise ValueError("Expected finite ages and the recorded ODIR sex categories.")
        self.demographics = torch.tensor(
            np.column_stack(((ages - self.age_mean) / self.age_std, sex)), dtype=torch.float32,
        )

        self.augmentor = None
        self.eye_targets = torch.zeros((len(rows), 2, len(LABELS)), dtype=torch.float32)
        self.eye_masks = torch.zeros((len(rows), 2), dtype=torch.bool)
        self._mix_groups: dict[tuple[int, str, tuple[float, ...]], list[int]] = defaultdict(list)
        self._mix_keys: dict[tuple[int, int], tuple[int, str, tuple[float, ...]]] = {}
        if split == "train":
            self.augmentor = augmentor if augmentor is not None else DiseaseAwareFundusAugmentor(seed)
            aux = pd.read_csv(
                root / "evaluation" / "eye_aux_targets.csv", index_col="ID", keep_default_na=False,
            )
            if not aux.index.is_unique or set(aux.index) != set(rows.index):
                raise ValueError("Auxiliary targets must cover exactly the frozen training IDs.")
            aux = aux.loc[rows.index]
            for side, name in enumerate(SIDES):
                self.eye_targets[:, side] = self._binary_tensor(aux[[f"{name}_{code}" for code in LABELS]])
                self.eye_masks[:, side] = self._binary_tensor(aux[f"{name}_mask"]).bool()
                # Phase 1 CSVs remain usable. Rebuilding adds the optional subtype labels.
                for index, cluster in enumerate(aux.get(f"{name}_o_cluster", [""] * len(rows))):
                    eye = self.eye_targets[index, side]
                    if cluster and self.eye_masks[index, side] and eye[O_INDEX] == 1 and eye.sum() == 1:
                        key = (side, str(cluster), tuple(self.patient_targets[index].tolist()))
                        self._mix_keys[index, side] = key
                        self._mix_groups[key].append(index)
            if self.eye_targets[~self.eye_masks].any():
                raise ValueError("Masked auxiliary vectors must contain only zeros.")

    @staticmethod
    def _binary_tensor(values: pd.DataFrame | pd.Series) -> Tensor:
        array = values.to_numpy()
        if not np.isin(array, (0, 1)).all():
            raise ValueError("Expected binary ODIR targets and masks.")
        return torch.tensor(array, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.patient_ids)

    def _training_view(self, index: int, side: int) -> Image.Image:
        with Image.open(self.image_paths[index][side]) as photo:
            field, _ = crop_fundus_fov(photo)
        return letterbox_fundus(field, self.resolution)[0]

    def _mix_other_eye(self, image: Image.Image, index: int, side: int) -> Image.Image:
        key = self._mix_keys.get((index, side))
        if key is None or self.other_mixup_probability == 0:
            return image
        candidates = self._mix_groups[key]
        if len(candidates) < 2 or self._mix_rng.random() >= self.other_mixup_probability:
            return image
        donor = self._mix_rng.choice([candidate for candidate in candidates if candidate != index])
        donor_view = self._training_view(donor, side)
        base, extra = np.array(image), np.asarray(donor_view)
        overlap = (base.max(axis=2) > 15) & (extra.max(axis=2) > 15)
        strength = self._mix_rng.uniform(0.12, 0.22)
        edge_distance = cv2.distanceTransform(overlap.astype(np.uint8), cv2.DIST_L2, 3)
        alpha = (strength * np.clip(edge_distance / (0.04 * self.resolution), 0, 1))[:, :, None]
        return Image.fromarray(np.rint((1 - alpha) * base + alpha * extra).astype(np.uint8))

    def training_views(self, index: int) -> tuple[EyePair, bool]:
        """Return the exact augmented views used by training and whether slots swapped."""
        if self.augmentor is None:
            raise ValueError("Augmented views are available only on the training split.")
        worker = get_worker_info()
        if worker is not None and worker.seed != self._worker_seed:
            self._worker_seed = worker.seed
            self._mix_rng.seed(self._seed + worker.seed)
        left = self._mix_other_eye(self._training_view(index, 0), index, 0)
        right = self._mix_other_eye(self._training_view(index, 1), index, 1)
        left_labels = self.eye_targets[index, 0].int().tolist() if self.eye_masks[index, 0] else None
        right_labels = self.eye_targets[index, 1].int().tolist() if self.eye_masks[index, 1] else None
        return self.augmentor.augment_pair((left, right), (left_labels, right_labels))

    def __getitem__(self, index: int) -> PairedODIRSample:
        eye_targets = self.eye_targets[index]
        eye_masks = self.eye_masks[index]
        if self.augmentor is not None:
            (left_view, right_view), swapped = self.training_views(index)
            left, right = normalize_fundus(left_view), normalize_fundus(right_view)
            if swapped:
                eye_targets = eye_targets.flip(0)
                eye_masks = eye_masks.flip(0)
        else:
            with Image.open(self.image_paths[index][0]) as photo:
                left = preprocess_fundus(photo, self.resolution, self.clahe)[0]
            with Image.open(self.image_paths[index][1]) as photo:
                right = preprocess_fundus(photo, self.resolution, self.clahe)[0]
        return PairedODIRSample(
            left, right, self.demographics[index], self.patient_targets[index], eye_targets, eye_masks,
        )


def build_rare_class_sampler(dataset: PairedODIRDataset, *, seed: int = 42) -> WeightedRandomSampler:
    """Weight each training patient by their rarest positive label, without summing labels."""
    if dataset.split != "train":
        raise ValueError("Rare-class oversampling is only available for the training split.")
    labels = dataset.patient_targets.to(dtype=torch.float64)
    counts = labels.sum(dim=0)
    if (counts == 0).any() or (labels.sum(dim=1) == 0).any():
        raise ValueError("Sampling requires each class and each patient to have a positive example.")
    weights = (labels * counts.rsqrt()).amax(dim=1)
    return WeightedRandomSampler(
        weights, num_samples=len(dataset), replacement=True, generator=torch.Generator().manual_seed(seed),
    )
