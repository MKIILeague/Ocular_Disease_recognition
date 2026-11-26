"""Reproduce the small, nonclinical Step 8 input challenge set."""

from io import BytesIO

import matplotlib
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter, ImageOps

from .build_patient_manifest import ROOT
from .input_quality import MAX_BYTES, RESEARCH_RESULT, inspect_jpeg


def jpeg_bytes(photo):
    result = BytesIO()
    photo.convert("RGB").save(result, format="JPEG", quality=92)
    return result.getvalue()


def darken_half(photo):
    altered = photo.copy()
    box = (0, 0, photo.width // 2, photo.height)
    altered.paste(photo.crop(box).point(lambda value: int(value * 0.15)), box)
    return altered


def challenge_results(manifest):
    rows = []

    def check(case, category, expected, contents):
        status, reason, _ = inspect_jpeg(contents)
        rows.append({
            "Case": case, "Category": category, "Reference accepts": expected,
            "Gate accepts": status == RESEARCH_RESULT, "State": status, "Reason": reason,
        })

    def original(patient, side):
        return (ROOT / manifest.at[patient, f"{side}_path"]).read_bytes()

    for patient in (738, 2041, 4409, 2344, 992, 4412, 1605):
        for side in ("left", "right"):
            check(f"{patient} {side}", "Visually usable ODIR", True, original(patient, side))
    for side in ("left", "right"):
        check(f"2243 {side}", "Dark low-detail ODIR", False, original(2243, side))

    for patient in (738, 4409, 2344):
        with Image.open(BytesIO(original(patient, "left"))) as full:
            photo = ImageOps.contain(full, (768, 768)).convert("RGB")
        width, height = photo.size
        check(str(patient), "Synthetic blur", False, jpeg_bytes(photo.filter(ImageFilter.GaussianBlur(10))))
        check(str(patient), "Synthetic uneven exposure", False, jpeg_bytes(darken_half(photo)))
        center = photo.crop((width // 4, height // 4, width * 3 // 4, height * 3 // 4))
        check(str(patient), "Synthetic cropped field", False, jpeg_bytes(center))

    for name in ("grace_hopper.jpg", "logo2.png"):
        with Image.open(matplotlib.get_data_path() + f"/sample_data/{name}") as sample:
            check(name, "Non-fundus JPEG", False, jpeg_bytes(sample))
    # A warm, textured circle tests how the visual heuristic handles an artificial impostor.
    impostor = Image.new("RGB", (512, 512))
    draw = ImageDraw.Draw(impostor)
    draw.ellipse((42, 42, 469, 469), fill=(155, 84, 40))
    for x in range(110, 412, 24):
        draw.rectangle((x, 170, x + 8, 342), fill=(245, 142, 46))
    check("Artificial orange disc", "Non-fundus JPEG", False, jpeg_bytes(impostor))
    check("Missing bytes", "Invalid file", False, b"")
    check("Invalid JPEG signature", "Invalid file", False, b"broken-jpeg")
    check("Truncated JPEG", "Invalid file", False, original(738, "left")[:300])
    check("Over byte limit", "Invalid file", False, bytes(MAX_BYTES + 1))
    check("Over pixel limit", "Invalid file", False, jpeg_bytes(Image.new("RGB", (5000, 5000))))
    return pd.DataFrame(rows)
