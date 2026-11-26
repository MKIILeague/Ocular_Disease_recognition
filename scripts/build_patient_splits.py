"""Assign patients and their exact duplicate images to fixed evaluation splits."""

from collections import defaultdict
from hashlib import file_digest
from pathlib import Path
from random import Random
from tempfile import NamedTemporaryFile

import pandas as pd

if __package__:
    from .build_patient_manifest import LABELS, ROOT
else:
    from build_patient_manifest import LABELS, ROOT


SEED = 42
SPLITS = ("train", "validation", "holdout")


def image_groups(manifest):
    parents = {patient: patient for patient in manifest.index}

    def root(patient):
        while parents[patient] != patient:
            parents[patient] = parents[parents[patient]]
            patient = parents[patient]
        return patient

    image_owners = defaultdict(set)
    for patient, left, right in manifest[["left_path", "right_path"]].itertuples():
        for path in (left, right):
            with (ROOT / path).open("rb") as image:
                digest = file_digest(image, "sha256").digest()
            owners = image_owners[digest]
            if owners:
                parents[root(patient)] = root(next(iter(owners)))
            owners.add(patient)

    groups = defaultdict(list)
    for patient in manifest.index:
        groups[root(patient)].append(patient)
    return sorted(groups.values()), image_owners


def build_splits(manifest):
    if manifest.empty or manifest.index.hasnans or not manifest.index.is_unique:
        raise ValueError("The manifest must contain one row per patient with a unique ID.")
    if not manifest[LABELS].isin([0, 1]).all().all():
        raise ValueError("Expected eight binary labels for each patient.")

    groups, image_owners = image_groups(manifest.sort_index())
    Random(SEED).shuffle(groups)
    train_end = round(0.70 * len(manifest))
    validation_end = round(0.85 * len(manifest))
    assignments = {}
    offset = 0
    for group in groups:
        midpoint = offset + len(group) / 2
        split = "train"
        if midpoint >= validation_end:
            split = "holdout"
        elif midpoint >= train_end:
            split = "validation"
        assignments.update(dict.fromkeys(group, split))
        offset += len(group)

    if any(
        len({assignments[patient] for patient in owners}) > 1
        for owners in image_owners.values()
    ):
        raise ValueError("An identical image is present in more than one split.")

    splits = pd.Series(assignments, name="split").rename_axis("ID").sort_index()
    summary = manifest[LABELS].groupby(splits).sum().reindex(SPLITS, fill_value=0)
    summary.insert(0, "Patients", splits.value_counts().reindex(SPLITS, fill_value=0))
    if summary.eq(0).any().any():
        raise ValueError(f"Each split needs positive patients for every label.\n{summary}")
    duplicate_images = sum(len(owners) > 1 for owners in image_owners.values())
    return splits, summary, duplicate_images


def main():
    manifest = pd.read_csv(ROOT / "patient_manifest.csv").set_index("ID")
    splits, summary, duplicate_images = build_splits(manifest)
    output = ROOT / "patient_splits.csv"
    with NamedTemporaryFile(dir=ROOT, suffix=".tmp", delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        splits.to_csv(temp_path, encoding="utf-8")
        temp_path.replace(output)
    finally:
        temp_path.unlink(missing_ok=True)
    print(summary.to_string())
    print(f"Exact image hashes shared by multiple patients: {duplicate_images}")
    print(f"Wrote {len(splits):,} assignments to {output.name}")


if __name__ == "__main__":
    main()
