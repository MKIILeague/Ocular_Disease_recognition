"""Deterministic fundus transforms shared by training and inference."""

from typing import Literal

import cv2
import numpy as np
from PIL import Image, ImageOps
from torch import Tensor
from torchvision.transforms import functional as TF

Box = tuple[int, int, int, int]
ClaheMode = Literal["green", "lab"]
DEFAULT_RESOLUTION = 320
IMAGE_SIZE = 224
PREPROCESSING = "exif_rgb_bilinear_letterbox_imagenet"
PREPROCESSING_V2 = "exif_rgb_largest_fov_bilinear_letterbox_imagenet"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def crop_fundus_fov(photo: Image.Image) -> tuple[Image.Image, Box]:
    """Crop around the largest foreground field, with geometry in the oriented photo.

    Full-frame or indeterminate images are left intact. This transform does not
    determine whether a photo is gradable.
    """
    image = ImageOps.exif_transpose(photo).convert("RGB")
    width, height = image.size
    full_box = (0, 0, width, height)
    sample = image.copy()
    sample.thumbnail((512, 512), Image.Resampling.BILINEAR)
    foreground = (np.asarray(sample).max(axis=2) > 15).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    foreground = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, kernel)
    count, _, stats, _ = cv2.connectedComponentsWithStats(foreground)
    if count <= 1:
        return image, full_box
    x, y, w, h, area = (int(value) for value in stats[1 + stats[1:, cv2.CC_STAT_AREA].argmax()])
    if area < 0.08 * foreground.size:
        return image, full_box

    # Include a small margin for segmentation and thumbnail rounding.
    margin = max(2, round(0.02 * min(w, h)))
    sw, sh = sample.size
    box = (
        max(0, (x - margin) * width // sw),
        max(0, (y - margin) * height // sh),
        min(width, ((x + w + margin) * width + sw - 1) // sw),
        min(height, ((y + h + margin) * height + sh - 1) // sh),
    )
    return image.crop(box), box


def apply_clahe(
    photo: Image.Image, mode: ClaheMode = "green", *, clip_limit: float = 2.0,
) -> Image.Image:
    """Enhance the green channel or LAB lightness using an 8 by 8 tile grid."""
    if mode not in ("green", "lab"):
        raise ValueError("CLAHE mode must be 'green' or 'lab'.")
    rgb = np.array(photo.convert("RGB"))
    if not 0 < clip_limit <= 2.0:
        raise ValueError("CLAHE clip limit must be greater than zero and at most 2.0.")
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    if mode == "green":
        enhanced = rgb.copy()
        enhanced[:, :, 1] = clahe.apply(rgb[:, :, 1])
    else:
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    enhanced[rgb.max(axis=2) == 0] = 0
    return Image.fromarray(enhanced)


def letterbox_fundus(image: Image.Image, resolution: int) -> tuple[Image.Image, Box]:
    """Fit an oriented RGB photo to a square canvas without stretching."""
    if not isinstance(resolution, int) or isinstance(resolution, bool) or resolution < 1:
        raise ValueError("Resolution must be a positive integer.")
    if round(min(image.size) * resolution / max(image.size)) == 0:
        size = (resolution, 1) if image.width >= image.height else (1, resolution)
        resized = image.resize(size, Image.Resampling.BILINEAR)
    else:
        resized = ImageOps.contain(image, (resolution, resolution), Image.Resampling.BILINEAR)
    x = round((resolution - resized.width) / 2)
    y = round((resolution - resized.height) / 2)
    padded = Image.new("RGB", (resolution, resolution))
    padded.paste(resized, (x, y))
    return padded, (x, y, x + resized.width, y + resized.height)


def normalize_fundus(image: Image.Image) -> Tensor:
    """Convert an RGB model view into a normalized CHW tensor."""
    return TF.normalize(TF.to_tensor(image), IMAGENET_MEAN, IMAGENET_STD)


def prepare_fundus(photo: Image.Image) -> tuple[Tensor, Box]:
    """Replay the v1 checkpoint transform exactly."""
    padded, box = letterbox_fundus(ImageOps.exif_transpose(photo).convert("RGB"), IMAGE_SIZE)
    return normalize_fundus(padded), box


def preprocess_fundus(
    photo: Image.Image,
    resolution: int = DEFAULT_RESOLUTION,
    clahe: ClaheMode | None = None,
) -> tuple[Tensor, Box, Box]:
    """Return the v2 tensor, source FOV box, and model content box."""
    cropped, source_box = crop_fundus_fov(photo)
    if clahe is not None:
        cropped = apply_clahe(cropped, clahe)
    padded, content_box = letterbox_fundus(cropped, resolution)
    return normalize_fundus(padded), source_box, content_box
