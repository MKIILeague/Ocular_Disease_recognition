"""Compare the v1 and v2 gates against frozen MSHF v1 conventional fundus grades."""

import argparse
from dataclasses import asdict
from hashlib import file_digest, sha256
from io import BytesIO
from pathlib import PurePosixPath
from zipfile import ZipFile

import pandas as pd
from PIL import Image, ImageOps

from src.quality_gate import assess_jpeg

from .build_patient_manifest import DATASET, ROOT
from .input_quality import RESEARCH_RESULT, inspect_jpeg


SOURCE_URL = "https://ndownloader.figshare.com/files/38115186"
SUBSETS = ("DR-XJU", "DR-ZJU", "Glaucoma", "Healthy")


def evaluate_archive(archive: ZipFile) -> pd.DataFrame:
    score_book, = (name for name in archive.namelist()
                   if PurePosixPath(name).name == "MSHF_quality_scores.xlsx")
    sheets = pd.read_excel(BytesIO(archive.read(score_book)), sheet_name=list(SUBSETS))
    references = {
        (subset, row["image name"]): row
        for subset, table in sheets.items()
        for row in table.to_dict("records")
    }
    if sum(map(len, sheets.values())) != 500 or len(references) != 500:
        raise ValueError("Expected 500 unique conventional fundus references in MSHF v1.")

    files = {}
    for item in archive.infolist():
        path = PurePosixPath(item.filename)
        if path.parts[:3] != ("MSHF dataset", "Original", "CFP") or len(path.parts) != 5:
            continue
        key = (path.parent.name, path.name)
        if key not in references:
            key = (path.parent.name, path.stem)
        if key in references:
            if key in files:
                raise ValueError(f"Duplicate original image in MSHF archive: {key}")
            files[key] = item
    unmatched = len(references.keys() - files.keys())
    if unmatched != 1:
        raise ValueError(f"Expected one unmatched reference in MSHF v1, found {unmatched}.")
    print("Excluded one DR-ZJU reference whose filename does not match the archive.", flush=True)

    odir_hashes = set()
    for folder in ("Training Images", "Testing Images"):
        for path in (ROOT / DATASET / folder).glob("*.jpg"):
            with path.open("rb") as image:
                odir_hashes.add(file_digest(image, "sha256").digest())

    results = []
    for (subset, name), item in sorted(files.items(), key=lambda pair: pair[1].header_offset):
        content = archive.read(item)
        reference = references[subset, name]
        state, reason, _ = inspect_jpeg(content)
        v2, _ = assess_jpeg(content)
        with Image.open(BytesIO(content)) as original:
            encoding = original.format
            jpeg_state, jpeg_reason = state, reason
            v2_jpeg = v2
            if encoding != "JPEG":
                converted = BytesIO()
                ImageOps.exif_transpose(original).convert("RGB").save(converted, "JPEG", quality=95)
                jpeg_state, jpeg_reason, _ = inspect_jpeg(converted.getvalue())
                v2_jpeg, _ = assess_jpeg(converted.getvalue())
        results.append({
            "subset": subset,
            "image": PurePosixPath(item.filename).name,
            "file_extension": PurePosixPath(item.filename).suffix.lower(),
            "encoded_format": encoding,
            "reference_usable": int(reference["Overall"]),
            "reference_illumination": int(reference["illumination"]),
            "reference_clarity": int(reference["clarity"]),
            "reference_contrast": int(reference["contrast"]),
            "gate_accepts": int(state == RESEARCH_RESULT),
            "gate_state": state,
            "gate_reason": reason,
            "jpeg_gate_accepts": int(jpeg_state == RESEARCH_RESULT),
            "jpeg_gate_state": jpeg_state,
            "jpeg_gate_reason": jpeg_reason,
            "v2_gate_accepts": int(v2.accepted),
            "v2_gate_state": v2.status,
            "v2_gate_reason": v2.reason,
            "v2_jpeg_gate_accepts": int(v2_jpeg.accepted),
            "v2_jpeg_gate_state": v2_jpeg.status,
            "v2_jpeg_gate_reason": v2_jpeg.reason,
            **(asdict(v2_jpeg.metrics) if v2_jpeg.metrics is not None else {}),
            "exact_odir_match": int(sha256(content).digest() in odir_hashes),
        })
        if len(results) % 100 == 0:
            print(f"Evaluated {len(results)}/{len(files)} original files.", flush=True)
    return pd.DataFrame(results).sort_values(["subset", "image"])


def compare_gates(results: pd.DataFrame) -> pd.DataFrame:
    """Report both gates on identical inputs, including the native-JPEG primary cohort."""
    native = results.loc[results["encoded_format"] == "JPEG"]
    rows = []
    for cohort, images, prefix in (
        ("native_jpeg", native, ""),
        ("all_as_jpeg", results, "jpeg_"),
    ):
        reference = images["reference_usable"] == 1
        for gate, key in (("v1", f"{prefix}gate_accepts"), ("v2", f"v2_{prefix}gate_accepts")):
            accepted = images[key] == 1
            usable_accepted = int((reference & accepted).sum())
            unusable_rejected = int((~reference & ~accepted).sum())
            usable_rejected = int((reference & ~accepted).sum())
            unusable_accepted = int((~reference & accepted).sum())
            rows.append({
                "cohort": cohort,
                "gate": gate,
                "usable_accepted": usable_accepted,
                "usable_rejected": usable_rejected,
                "unusable_accepted": unusable_accepted,
                "unusable_rejected": unusable_rejected,
                "usable_acceptance": float(accepted[reference].mean()),
                "unusable_rejection": float((~accepted[~reference]).mean()),
            })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", help="Local copy of the official MSHF v1 ZIP archive.")
    args = parser.parse_args()
    if args.archive:
        with ZipFile(args.archive) as archive:
            results = evaluate_archive(archive)
    else:
        import fsspec

        with fsspec.open(SOURCE_URL, "rb", block_size=8 * 1024**2) as stream, ZipFile(stream) as archive:
            results = evaluate_archive(archive)

    output = ROOT / "evaluation" / "mshf_v2_gate_results.csv"
    results.to_csv(output, index=False)
    print(f"Saved {len(results)} rows to {output}.")
    confusion = compare_gates(results)
    confusion.to_csv(output.with_name("mshf_v2_confusion.csv"), index=False)
    print(confusion.to_string(index=False, float_format=lambda rate: f"{rate:.1%}"))


if __name__ == "__main__":
    main()
