"""File limits, experimental image checks, and the ODIR conflict rule."""

from io import BytesIO

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError


MAX_BYTES = 16 * 1024 * 1024
MAX_PIXELS = 24_000_000
CONFLICT_MARGIN = 0.10
UNSUPPORTED = "Unsupported image"
LOW_QUALITY = "Image quality too low"
INCONCLUSIVE = "Inconclusive"
RESEARCH_RESULT = "Research result"


def inspect_jpeg(contents):
    """Return a state, a short reason, and a decoded RGB image when available."""
    if not contents or len(contents) > MAX_BYTES:
        return UNSUPPORTED, "Choose a JPEG file up to 16 MB.", None
    try:
        with Image.open(BytesIO(contents)) as source:
            if source.format != "JPEG" or source.width * source.height > MAX_PIXELS:
                return UNSUPPORTED, "Use a JPEG of at most 24 megapixels.", None
            if source.mode != "RGB":
                return UNSUPPORTED, "Use a color fundus JPEG.", None
            if min(source.size) < 224:
                return LOW_QUALITY, "The image is too small for this demo.", None
            photo = ImageOps.exif_transpose(source).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        return UNSUPPORTED, "The JPEG could not be decoded.", None
    state, reason = inspect_field(photo)
    return state, reason, photo


def inspect_field(photo):
    """Apply fixed heuristics to a reduced image before model inference."""
    rgb = np.asarray(photo.resize((256, 256), Image.Resampling.BILINEAR), dtype=np.float32)
    gray = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    center = gray[64:192, 64:192]
    corners = gray[np.ix_(np.r_[0:40, 216:256], np.r_[0:40, 216:256])]
    visible = center > 15
    if np.median(center) < 22:
        return LOW_QUALITY, "The center of the image is too dark."

    red, green, blue = rgb[64:192, 64:192][visible].T
    warm = np.mean((red > blue + 8) & (red > green + 3))
    if warm < 0.45:
        return UNSUPPORTED, "The image does not match this demo's color fundus input."
    if np.mean(corners < 20) < 0.45:
        return LOW_QUALITY, "The retinal field may be cropped or poorly framed."

    quadrants = center.reshape(2, 64, 2, 64).transpose(0, 2, 1, 3).reshape(4, -1)
    if np.min(np.median(quadrants, axis=1)) < 0.40 * np.median(center):
        return LOW_QUALITY, "The center has a strongly uneven exposure."

    laplacian = (
        center[:-2, 1:-1] + center[2:, 1:-1]
        + center[1:-1, :-2] + center[1:-1, 2:] - 4 * center[1:-1, 1:-1]
    )
    if np.mean(laplacian**2) < 3:
        return LOW_QUALITY, "The photo may be out of focus."
    return RESEARCH_RESULT, ""


def conflicting_labels(pair, left, pair_thresholds, left_thresholds):
    """Find opposite threshold decisions with both scores at least 0.10 away."""
    pair_margin = np.asarray(pair) - np.asarray(pair_thresholds)
    left_margin = np.asarray(left) - np.asarray(left_thresholds)
    return ((pair_margin >= CONFLICT_MARGIN) & (left_margin <= -CONFLICT_MARGIN)) | (
        (pair_margin <= -CONFLICT_MARGIN) & (left_margin >= CONFLICT_MARGIN)
    )
