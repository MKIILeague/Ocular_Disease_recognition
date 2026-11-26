"""Build the patient-level ODIR manifest from the original annotations."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATASET = Path("ODIR-5K/ODIR-5K")
TRAINING_IMAGES = DATASET / "Training Images"
LABELS = ["N", "D", "G", "C", "A", "H", "M", "O"]


def main():
    patients = pd.read_excel(ROOT / DATASET / "data.xlsx")
    if patients.empty or patients["ID"].isna().any() or not patients["ID"].is_unique:
        raise ValueError("Expected one workbook row per patient with a unique, nonempty ID.")

    valid_labels = patients[LABELS].isin([0, 1])
    if not valid_labels.all().all():
        invalid_ids = patients.loc[~valid_labels.all(axis=1), "ID"]
        raise ValueError(f"Missing or nonbinary label for patient IDs {invalid_ids.tolist()}")

    manifest = patients[["ID", "Patient Age", "Patient Sex"]].copy()
    for side in ("left", "right"):
        paths = []
        filenames = patients[f"{side.title()}-Fundus"]
        for patient_id, filename in zip(patients["ID"], filenames):
            expected = f"{patient_id}_{side}.jpg"
            if pd.isna(filename) or filename != expected:
                raise ValueError(f"Expected {expected} in workbook, found {filename!r}")
            path = TRAINING_IMAGES / filename
            if not (ROOT / path).is_file():
                raise FileNotFoundError(f"Missing training image: {path}")
            paths.append(path.as_posix())
        manifest[f"{side}_path"] = paths
    manifest[LABELS] = patients[LABELS].astype(int)

    output = ROOT / "patient_manifest.csv"
    with NamedTemporaryFile(dir=ROOT, suffix=".tmp", delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        manifest.to_csv(temp_path, index=False, encoding="utf-8")
        temp_path.replace(output)
    finally:
        temp_path.unlink(missing_ok=True)
    print(f"Wrote {len(manifest):,} validated patient rows to {output.name}")


if __name__ == "__main__":
    main()
