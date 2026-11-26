"""Audit image intake and CUDA disagreement coverage on the ODIR test images."""

import pandas as pd

from .build_patient_manifest import DATASET, ROOT
from .build_patient_splits import image_groups
from .demo_inference import load_demo_models, predict_pair
from .input_quality import INCONCLUSIVE, RESEARCH_RESULT, inspect_jpeg


def test_pairs(manifest):
    test_dir = DATASET / "Testing Images"
    photos = sorted((ROOT / test_dir).glob("*.jpg"))
    rows = []
    for photo in photos:
        patient, side = photo.stem.rsplit("_", 1)
        if side not in {"left", "right"}:
            raise ValueError(f"Unexpected testing filename {photo.name}")
        rows.append((int(patient), side, (test_dir / photo.name).as_posix()))
    pairs = pd.DataFrame(rows, columns=["ID", "Eye", "Path"]).pivot(index="ID", columns="Eye", values="Path")
    pairs = pairs.rename(columns={"left": "left_path", "right": "right_path"})
    path_columns = ["left_path", "right_path"]
    if pairs.empty or pairs[path_columns].isna().any().any():
        raise ValueError("Expected complete left and right test pairs.")
    if not pairs.index.intersection(manifest.index).empty:
        raise ValueError("Test and workbook patient IDs overlap.")

    _, owners = image_groups(pd.concat([manifest[path_columns], pairs[path_columns]]))
    overlapping_ids = set()
    test_ids = set(pairs.index)
    for patients in owners.values():
        matches = patients & test_ids
        if matches and patients - test_ids:
            overlapping_ids.update(matches)
    return pairs.drop(index=list(overlapping_ids)), sorted(overlapping_ids)


def audit_test_pairs(pairs):
    models = None
    eyes = []
    states = {}
    for patient, left_path, right_path in pairs[["left_path", "right_path"]].itertuples():
        inspected = [inspect_jpeg((ROOT / path).read_bytes()) for path in (left_path, right_path)]
        for side, (state, reason, _) in zip(("left", "right"), inspected):
            eyes.append((patient, side, state, reason))
        if any(state != RESEARCH_RESULT for state, _, _ in inspected):
            states[patient] = "Input gate stopped pair"
            continue
        if models is None:
            models = load_demo_models()
        _, _, conflicts = predict_pair(models, [photo for _, _, photo in inspected])
        states[patient] = INCONCLUSIVE if conflicts.any() else RESEARCH_RESULT
    return (
        pd.DataFrame(eyes, columns=["ID", "side", "Gate state", "Gate reason"]),
        pd.Series(states, name="Pair state").rename_axis("ID"),
    )
