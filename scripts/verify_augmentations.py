"""Create a reproducible visual audit and simulate one training sampler epoch."""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

from scripts.build_patient_manifest import LABELS, ROOT
from src.dataset import SIDES, PairedODIRDataset, build_rare_class_sampler

OUTPUT = ROOT / "evaluation" / "augmentation_audit.png"
LABEL_NAMES = (
    "Normal pattern", "Diabetes", "Glaucoma", "Cataract", "AMD",
    "Hypertension", "Pathological myopia", "Other findings",
)
PANEL = 240
ROW_HEIGHT = 270
LABEL_WIDTH = 242
HEADER = 57


def build_contact_sheet(dataset: PairedODIRDataset, output: Path) -> None:
    height = HEADER + ROW_HEIGHT * len(LABELS) + 8
    width = LABEL_WIDTH + 4 * (PANEL + 12) + 8
    sheet = Image.new("RGB", (width, height), "#f4f6f8")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=19)
    small = ImageFont.load_default(size=15)
    for column, label in enumerate(("Raw JPEG", "Augmented 1", "Augmented 2", "Augmented 3")):
        draw.text((LABEL_WIDTH + column * (PANEL + 12), 20), label, font=font, fill="#182433")

    single = dataset.eye_targets.sum(dim=2) == 1
    flip_eligible = (dataset.eye_targets[:, :, [LABELS.index("N"), LABELS.index("O")]].sum(dim=2) == 1)
    can_flip = (single & dataset.eye_masks & flip_eligible).all(dim=1)
    for label_index, (code, name) in enumerate(zip(LABELS, LABEL_NAMES)):
        known = dataset.eye_masks & (dataset.eye_targets[:, :, label_index] == 1)
        single_label = known & single
        if code == "N" and (single_label & can_flip[:, None]).any():
            single_label = single_label & can_flip[:, None]
        candidates = single_label.nonzero() if single_label.any() else known.nonzero()
        if not len(candidates):
            raise ValueError(f"Missing an eligible training eye for {code}.")
        patient, side = candidates[0].tolist()
        with Image.open(dataset.image_paths[patient][side]) as photo:
            original = ImageOps.exif_transpose(photo).convert("RGB")
        top = HEADER + label_index * ROW_HEIGHT
        draw.text((15, top + 8), f"{code}  {name}", font=font, fill="#182433")
        draw.text((15, top + 37), f"Original {SIDES[side]} eye", font=small, fill="#3c5266")
        panels = [(original, "Original framing")]
        for _ in range(3):
            eyes, swapped = dataset.training_views(patient)
            slot = 1 - side if swapped else side
            caption = f"Mirrored into {SIDES[slot]} slot" if swapped else f"{SIDES[slot].title()} slot"
            panels.append((eyes[slot], caption))
        for column, (photo, caption) in enumerate(panels):
            x = LABEL_WIDTH + column * (PANEL + 12)
            fitted = ImageOps.contain(photo, (PANEL, PANEL), Image.Resampling.LANCZOS)
            draw.rectangle((x, top, x + PANEL - 1, top + PANEL - 1), fill="black")
            sheet.paste(fitted, (x + (PANEL - fitted.width) // 2, top + (PANEL - fitted.height) // 2))
            draw.text((x, top + PANEL + 4), caption, font=small, fill="#3c5266")
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output)


def print_sampling_counts(dataset: PairedODIRDataset, seed: int) -> None:
    sampler = build_rare_class_sampler(dataset, seed=seed)
    sampled = list(sampler)
    before = dataset.patient_targets.sum(dim=0).int().tolist()
    after = dataset.patient_targets[sampled].sum(dim=0).int().tolist()
    print(f"One simulated epoch: {len(sampled):,} draws, {len(set(sampled)):,} unique patients, seed {seed}.")
    print(f"{'Code':<6}{'Frozen train':>14}{'Sampled':>10}{'Ratio':>9}")
    for code, train, count in zip(LABELS, before, after):
        print(f"{code:<6}{train:>14,}{count:>10,}{count / train:>8.2f}x")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    dataset = PairedODIRDataset("train", seed=args.seed)
    build_contact_sheet(dataset, OUTPUT)
    print(f"Wrote {OUTPUT.relative_to(ROOT).as_posix()}.")
    print_sampling_counts(dataset, args.seed)


if __name__ == "__main__":
    main()
