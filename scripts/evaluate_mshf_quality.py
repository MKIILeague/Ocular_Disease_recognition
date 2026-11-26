"""Evaluate the frozen demo gate against MSHF v1 conventional fundus quality grades."""

import argparse
from hashlib import file_digest, sha256
from io import BytesIO
from pathlib import PurePosixPath
from zipfile import ZipFile

import pandas as pd
from PIL import Image, ImageOps

from .build_patient_manifest import DATASET, ROOT
from .input_quality import RESEARCH_RESULT, inspect_jpeg


SOURCE_URL = "https://ndownloader.figshare.com/files/38115186"
SUBSETS = ("DR-XJU", "DR-ZJU", "Glaucoma", "Healthy")


def evaluate_archive(archive):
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
        with Image.open(BytesIO(content)) as original:
            encoding = original.format
            jpeg_state, jpeg_reason = state, reason
            if encoding != "JPEG":
                converted = BytesIO()
                ImageOps.exif_transpose(original).convert("RGB").save(converted, "JPEG", quality=95)
                jpeg_state, jpeg_reason, _ = inspect_jpeg(converted.getvalue())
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
            "exact_odir_match": int(sha256(content).digest() in odir_hashes),
        })
        if len(results) % 100 == 0:
            print(f"Evaluated {len(results)}/{len(files)} original files.", flush=True)
    return pd.DataFrame(results).sort_values(["subset", "image"])


def main():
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

    output = ROOT / "evaluation" / "mshf_v1_gate_results.csv"
    results.to_csv(output, index=False)
    print(f"Saved {len(results)} rows to {output}.")


if __name__ == "__main__":
    main()
