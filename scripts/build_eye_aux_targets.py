"""Build masked auxiliary eye labels from the frozen ODIR training split."""

import csv
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

from openpyxl import load_workbook

from .build_patient_manifest import DATASET, LABELS, ROOT

SIDES = ("left", "right")
SPLIT_COUNTS = {"train": 2450, "validation": 525, "holdout": 525}
OUTPUT = ROOT / "evaluation" / "eye_aux_targets.csv"
FIELDS = ["ID", *(field for side in SIDES for field in (
    *(f"{side}_{code}" for code in LABELS), f"{side}_mask",
)), "left_o_cluster", "right_o_cluster"]
OTHER_SUBTYPES = {
    "macular epiretinal membrane": "erm",
    "epiretinal membrane": "erm",
    "epiretinal membrane over the macula": "erm",
    "branch retinal vein occlusion": "brvo",
    "old branch retinal vein occlusion": "brvo",
    "central retinal vein occlusion": "crvo",
    "central retinal artery occlusion": "crao",
    "myelinated nerve fibers": "myelinated_fibers",
    "vitreous degeneration": "vitreous_degeneration",
    "retinitis pigmentosa": "retinitis_pigmentosa",
    "retinochoroidal coloboma": "coloboma",
    "idiopathic choroidal neovascularization": "idiopathic_cnv",
    "retinal laser scar": "laser_scar",
    "retinal laser scars": "laser_scar",
}
ANNOTATIONS = {
    "N": {"normal fundus"},
    "D": {
        "diabetic retinopathy", "proliferative diabetic retinopathy",
        "severe proliferative diabetic retinopathy", "nonproliferative diabetic retinopathy",
        "mild nonproliferative retinopathy", "moderate nonproliferative retinopathy",
        "severe nonproliferative retinopathy", "mild nonproliferative diabetic retinopathy",
        "moderate nonproliferative diabetic retinopathy", "severe nonproliferative diabetic retinopathy",
    },
    "G": {"glaucoma"},
    "C": {"cataract"},
    "A": {"age related macular degeneration", "dry age related macular degeneration",
          "wet age related macular degeneration"},
    "H": {"hypertensive retinopathy"},
    "M": {"pathological myopia", "pathologic myopia", "myopic retinopathy", "myopia retinopathy"},
    "O": set(OTHER_SUBTYPES),
}
CODE_BY_PHRASE = {phrase: code for code, phrases in ANNOTATIONS.items() for phrase in phrases}


@dataclass(frozen=True)
class EyeTarget:
    labels: tuple[int, ...]
    mask: int
    other_cluster: str = ""


def parse_eye_keywords(value: object) -> EyeTarget:
    """Use only curated terms. Mask the entire eye when any finding is uncertain."""
    unknown = EyeTarget((0,) * len(LABELS), 0)
    if not isinstance(value, str):
        return unknown
    text = unicodedata.normalize("NFKC", value).casefold()
    phrases = set()
    for raw in re.split(r"[,;、\n]+", text):
        phrase = " ".join(re.sub(r"[-‐‑–]", " ", raw).split())
        phrase = re.sub(r"\bnon proliferative\b", "nonproliferative", phrase)
        if phrase and phrase != "lens dust":
            phrases.add(phrase)
    if not phrases or not phrases <= CODE_BY_PHRASE.keys():
        return unknown
    codes = {CODE_BY_PHRASE[phrase] for phrase in phrases}
    if "N" in codes and len(codes) > 1:
        return unknown
    other_cluster = ""
    if codes == {"O"}:
        subtypes = {OTHER_SUBTYPES[phrase] for phrase in phrases}
        if len(subtypes) == 1:
            other_cluster = subtypes.pop()
    return EyeTarget(tuple(int(code in codes) for code in LABELS), 1, other_cluster)


def _read_csv_by_id(path: Path) -> dict[int, dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows: dict[int, dict[str, str]] = {}
        for row in csv.DictReader(stream):
            patient_id = int(row["ID"])
            if patient_id in rows:
                raise ValueError(f"Duplicate patient ID in {path.name}: {patient_id}")
            rows[patient_id] = row
    return rows


def _read_training_eyes(
    workbook_path: Path, training_paths: dict[int, tuple[str, str]],
) -> dict[int, tuple[EyeTarget, EyeTarget]]:
    targets: dict[int, tuple[EyeTarget, EyeTarget]] = {}
    book = load_workbook(workbook_path, read_only=True, data_only=True)
    try:
        rows = book.active.iter_rows()
        columns = {cell.value: i for i, cell in enumerate(next(rows))}
        for row in rows:
            patient_id = int(row[columns["ID"]].value)
            if patient_id not in training_paths:
                continue
            if patient_id in targets:
                raise ValueError(f"Duplicate training patient in workbook: {patient_id}")
            left = row[columns["Left-Fundus"]].value
            right = row[columns["Right-Fundus"]].value
            if (left, right) != training_paths[patient_id]:
                raise ValueError(f"Workbook and manifest eye filenames differ for ID {patient_id}.")
            targets[patient_id] = (
                parse_eye_keywords(row[columns["Left-Diagnostic Keywords"]].value),
                parse_eye_keywords(row[columns["Right-Diagnostic Keywords"]].value),
            )
    finally:
        book.close()
    if targets.keys() != training_paths.keys():
        raise ValueError("The workbook is missing one or more frozen training patients.")
    return targets


def build_eye_aux_targets(root: Path = ROOT) -> dict[int, tuple[EyeTarget, EyeTarget]]:
    manifest = _read_csv_by_id(root / "patient_manifest.csv")
    splits = _read_csv_by_id(root / "patient_splits.csv")
    if manifest.keys() != splits.keys() or Counter(
        row["split"] for row in splits.values()
    ) != SPLIT_COUNTS:
        raise ValueError("Expected the complete frozen manifest and split assignments.")
    training_paths = {
        patient_id: (Path(row["left_path"]).name, Path(row["right_path"]).name)
        for patient_id, row in manifest.items() if splits[patient_id]["split"] == "train"
    }
    return _read_training_eyes(root / DATASET / "data.xlsx", training_paths)


def write_targets(path: Path, targets: dict[int, tuple[EyeTarget, EyeTarget]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
        staging = Path(stream.name)
    try:
        with staging.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(FIELDS)
            for patient_id, (left, right) in sorted(targets.items()):
                writer.writerow([
                    patient_id, *left.labels, left.mask, *right.labels, right.mask,
                    left.other_cluster, right.other_cluster,
                ])
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)


def print_audit(targets: dict[int, tuple[EyeTarget, EyeTarget]]) -> None:
    known_pairs = [(left, right) for left, right in targets.values() if left.mask and right.mask]
    print(f"Wrote {len(targets):,} training patients to {OUTPUT.relative_to(ROOT).as_posix()}.")
    print(f"Known eyes: left {sum(left.mask for left, _ in targets.values()):,}/{len(targets):,}, "
          f"right {sum(right.mask for _, right in targets.values()):,}/{len(targets):,}.")
    print(f"Pairs with both eyes known: {len(known_pairs):,}.")
    print("Unilateral labels among those pairs (the fellow eye may have another label):")
    print(f"{'Code':<6}{'Left only':>11}{'Right only':>12}{'Total':>9}")
    for index, code in enumerate(LABELS):
        left_only = sum(left.labels[index] > right.labels[index] for left, right in known_pairs)
        right_only = sum(right.labels[index] > left.labels[index] for left, right in known_pairs)
        print(f"{code:<6}{left_only:>11,}{right_only:>12,}{left_only + right_only:>9,}")
    normal_index = LABELS.index("N")
    print("Pairs with one N eye and a mapped finding in the fellow eye: "
          f"{sum(left.labels[normal_index] != right.labels[normal_index] for left, right in known_pairs):,}.")


def main() -> None:
    targets = build_eye_aux_targets()
    write_targets(OUTPUT, targets)
    print_audit(targets)


if __name__ == "__main__":
    main()
