"""In-memory JPEG and retinal field gradability checks for the ODIR v2 demo."""

from dataclasses import astuple, dataclass
from io import BytesIO
from typing import Literal, Protocol

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

MAX_BYTES = 16 * 1024 * 1024
MAX_PIXELS = 24_000_000
MIN_FIELD_PIXELS = 224
PASS = "pass"
PASS_WITH_OPACITY_WARNING = "pass_with_opacity_warning"
UNSUPPORTED = "unsupported_image"
LOW_QUALITY = "image_quality_too_low"
GateStatus = Literal["pass", "pass_with_opacity_warning", "unsupported_image", "image_quality_too_low"]


@dataclass(frozen=True)
class QualityMetrics:
    fov_occupancy: float
    fov_axis_ratio: float
    ellipse_overlap: float
    max_border_contact: float
    outside_foreground: float
    warm_fraction: float
    laplacian_variance: float
    tenengrad: float
    vessel_contrast: float
    dark_clipping: float
    bright_clipping: float
    glare_fraction: float
    median_luminance: float
    lower_luminance: float
    luminance_spread: float
    illumination_ratio: float
    gradient_coherence: float


class GradabilityPredictor(Protocol):
    def predict_proba(self, features: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True)
class GradabilityClassifier:
    predictor: GradabilityPredictor
    cutoff: float = 0.5

    def score(self, metrics: QualityMetrics) -> float:
        return float(self.predictor.predict_proba(np.asarray([astuple(metrics)], dtype=float))[0, 1])


@dataclass(frozen=True)
class QualityResult:
    status: GateStatus
    reason: str
    metrics: QualityMetrics | None = None
    gradability_score: float | None = None

    @property
    def accepted(self) -> bool:
        return self.status in (PASS, PASS_WITH_OPACITY_WARNING)

    @property
    def media_opacity_warning(self) -> bool:
        return self.status == PASS_WITH_OPACITY_WARNING


def assess_jpeg(
    contents: bytes, classifier: GradabilityClassifier | None = None,
) -> tuple[QualityResult, Image.Image | None]:
    """Check limits before decoding. A rejected JPEG never returns a photo."""
    if not contents or len(contents) > MAX_BYTES:
        return QualityResult(UNSUPPORTED, "Choose a JPEG file up to 16 MB."), None
    try:
        with Image.open(BytesIO(contents)) as source:
            if source.format != "JPEG" or source.width * source.height > MAX_PIXELS:
                return QualityResult(UNSUPPORTED, "Use a JPEG of at most 24 megapixels."), None
            if source.mode != "RGB":
                return QualityResult(UNSUPPORTED, "Use a color fundus JPEG."), None
            if min(source.size) < MIN_FIELD_PIXELS:
                return QualityResult(LOW_QUALITY, "The image is too small."), None
            photo = ImageOps.exif_transpose(source).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        return QualityResult(UNSUPPORTED, "The JPEG could not be decoded."), None
    result = assess_fundus(photo, classifier)
    return result, photo if result.accepted else None


def _measure_field(rgb: np.ndarray, gray: np.ndarray) -> tuple[QualityMetrics | None, int]:
    # Fit the largest field. The filled mask retains shadows inside its outline.
    pixel_max = rgb.max(axis=2)
    background_level = float(np.clip(np.percentile(gray, 95) * 0.10, 8, 20))
    foreground = (pixel_max > background_level).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    closed = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, 0
    contour = max(contours, key=cv2.contourArea)
    if len(contour) < 5:
        return None, 0
    field = np.zeros_like(foreground)
    cv2.drawContours(field, [contour], 0, 1, thickness=cv2.FILLED)
    ellipse_parameters = cv2.fitEllipse(contour)
    center, axes, _ = ellipse_parameters
    if not np.isfinite((*center, *axes)).all() or min(axes) <= 0:
        return None, 0
    ellipse = np.zeros_like(field)
    cv2.ellipse(ellipse, ellipse_parameters, 1, thickness=cv2.FILLED)
    intersection = field & ellipse
    inner = cv2.erode(intersection, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    if int(inner.sum()) < 100:
        return None, 0
    xs, ys, width, height = cv2.boundingRect(contour)
    roi = np.s_[ys:ys + height, xs:xs + width]
    factor = 384 / max(width, height)
    size = (max(1, round(width * factor)), max(1, round(height * factor)))
    sampled = cv2.resize(rgb[roi], size, interpolation=cv2.INTER_AREA if factor < 1 else cv2.INTER_LINEAR)
    mask = cv2.resize(inner[roi], size, interpolation=cv2.INTER_NEAREST).astype(bool)
    if not mask.any():
        return None, 0
    luminance = cv2.cvtColor(sampled, cv2.COLOR_RGB2GRAY)
    values = luminance[mask]
    q10, median, q90 = np.percentile(values, (10, 50, 90))
    red, green, blue = sampled[mask].astype(np.float32).T
    warm = ((red >= 0.9 * green) & (red > blue + 10) & (green > blue + 3)).mean()
    glare = ((values >= 224) & (np.maximum.reduce([red, green, blue])
                                - np.minimum.reduce([red, green, blue]) <= 40)).mean()
    green_plane = sampled[:, :, 1]
    smooth = cv2.GaussianBlur(green_plane.astype(np.float32), (3, 3), 0.6)
    laplacian = cv2.Laplacian(smooth, cv2.CV_32F)[mask]
    dx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3, scale=0.125)[mask]
    dy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3, scale=0.125)[mask]
    xx, yy, xy = np.mean(dx**2), np.mean(dy**2), np.mean(dx * dy)
    blackhat = cv2.morphologyEx(green_plane, cv2.MORPH_BLACKHAT, kernel)
    ry, rx = np.indices(mask.shape)
    west, north = rx < (center[0] - xs) * factor, ry < (center[1] - ys) * factor
    sector_medians = [
        np.median(luminance[sector]) for sector in
        (mask & west & north, mask & ~west & north, mask & west & ~north, mask & ~west & ~north)
        if sector.sum() >= 0.07 * len(values)
    ]
    return QualityMetrics(
        fov_occupancy=float(field.mean()),
        fov_axis_ratio=float(min(axes) / max(axes)),
        ellipse_overlap=float(intersection.sum() / (ellipse | field).sum()),
        max_border_contact=max(float(edge.mean()) for edge in (field[0], field[-1], field[:, 0], field[:, -1])),
        outside_foreground=float((foreground & (1 - cv2.dilate(field, kernel))).sum()
                                 / max(1, (1 - field).sum())),
        warm_fraction=float(warm),
        laplacian_variance=float(laplacian.var()),
        tenengrad=float(xx + yy),
        vessel_contrast=float(np.percentile(blackhat[mask], 95)),
        dark_clipping=float((values <= 10).mean()),
        bright_clipping=float((values >= 245).mean()),
        glare_fraction=float(glare),
        median_luminance=float(median),
        lower_luminance=float(q10),
        luminance_spread=float(q90 - q10),
        illumination_ratio=float(min(sector_medians, default=0.0) / max(1.0, median)),
        gradient_coherence=float(np.hypot(xx - yy, 2 * xy) / max(1e-6, xx + yy)),
    ), min(width, height)


def assess_fundus(
    photo: Image.Image, classifier: GradabilityClassifier | None = None,
) -> QualityResult:
    """Apply structural and photometric checks to an EXIF-oriented color view."""
    sample = ImageOps.exif_transpose(photo).convert("RGB")
    native_width = sample.width
    sample.thumbnail((512, 512), Image.Resampling.BILINEAR)
    rgb = np.asarray(sample)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    bright = gray > 24
    if bright.any() and np.mean(np.ptp(rgb[bright], axis=1) <= 9) >= 0.92:
        return QualityResult(UNSUPPORTED, "The image is essentially grayscale.")
    metrics, field_size = _measure_field(rgb, gray)
    if metrics is None:
        return QualityResult(LOW_QUALITY, "A usable retinal field could not be found.")
    if metrics.median_luminance < 34 or metrics.dark_clipping > 0.12:
        return QualityResult(LOW_QUALITY, "The retinal field is underexposed.", metrics)
    if metrics.warm_fraction < 0.48 or metrics.outside_foreground > 0.16:
        return QualityResult(UNSUPPORTED, "The image does not match an isolated color fundus field.", metrics)
    if (
        metrics.fov_occupancy < 0.35 or metrics.fov_axis_ratio < 0.68 or metrics.ellipse_overlap < 0.82
        or metrics.max_border_contact > 0.68 or field_size * native_width / sample.width < MIN_FIELD_PIXELS
    ):
        return QualityResult(LOW_QUALITY, "The retinal field appears too small, clipped, or poorly framed.", metrics)
    if metrics.bright_clipping > 0.04 or metrics.glare_fraction > 0.025 or metrics.median_luminance > 205:
        return QualityResult(LOW_QUALITY, "Glare or overexposure obscures the retinal field.", metrics)
    if metrics.illumination_ratio < 0.57:
        return QualityResult(LOW_QUALITY, "Uneven illumination obscures part of the retinal field.", metrics)

    low_detail = metrics.laplacian_variance < 6.0 or metrics.tenengrad < 9.0 or metrics.vessel_contrast < 5.0
    directional_smear = metrics.gradient_coherence > 0.55 and (
        metrics.laplacian_variance < 18.0 or metrics.tenengrad < 18.0
    )
    diffuse_haze = (
        metrics.ellipse_overlap >= 0.90 and metrics.max_border_contact <= 0.50
        and metrics.illumination_ratio >= 0.72 and metrics.gradient_coherence < 0.40 and metrics.vessel_contrast >= 2.0
    )
    haze_compatible = diffuse_haze and (
        (metrics.lower_luminance >= 39 and metrics.luminance_spread <= 68
         and metrics.laplacian_variance >= 1.3 and metrics.tenengrad >= 2.0)
        or (metrics.lower_luminance >= 75 and metrics.luminance_spread <= 40 and metrics.illumination_ratio >= 0.86
            and metrics.laplacian_variance >= 0.7 and metrics.tenengrad >= 0.30)
    )
    if directional_smear or (low_detail and not haze_compatible):
        return QualityResult(LOW_QUALITY, "Blur or insufficient vessel detail limits grading.", metrics)

    score = classifier.score(metrics) if classifier is not None else None
    if classifier is not None and score < classifier.cutoff:
        return QualityResult(LOW_QUALITY, "The gradability classifier rejected the photo.", metrics, score)
    if low_detail:
        return QualityResult(
            PASS_WITH_OPACITY_WARNING,
            "The photo has diffuse haze. Media opacity may obscure underlying retinal findings.", metrics, score,
        )
    return QualityResult(PASS, "", metrics, score)


def fit_gradability_classifier(
    metrics: list[QualityMetrics],
    usable: np.ndarray,
    patient_groups: np.ndarray,
    *,
    folds: int = 5,
    seed: int = 42,
    cutoff: float = 0.5,
) -> tuple[GradabilityClassifier, np.ndarray]:
    """Fit on a development cohort and return nested grouped out-of-fold scores.

    Supply patient groups for all images, including repeated captures. Keep a
    separate test cohort untouched and fix the cutoff before evaluating it.
    """
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    x = np.asarray([astuple(item) for item in metrics], dtype=float)
    y = np.asarray(usable)
    groups = np.asarray(patient_groups)
    if (
        x.ndim != 2 or not np.isfinite(x).all() or y.shape != (len(x),) or groups.shape != y.shape
        or set(np.unique(y)) != {0, 1} or folds < 3 or not 0 < cutoff < 1
    ):
        raise ValueError("Expected finite feature rows, binary usability, patient groups, and at least 3 folds.")

    def fit_calibrated(features: np.ndarray, labels: np.ndarray, ids: np.ndarray, count: int):
        split = list(StratifiedGroupKFold(count, shuffle=True, random_state=seed).split(features, labels, ids))
        if any(len(np.unique(labels[train])) != 2 for train, _ in split):
            raise ValueError("Gradability calibration needs both usability classes in every training fold.")
        estimator = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        return CalibratedClassifierCV(estimator, method="sigmoid", cv=split, ensemble=False).fit(features, labels)

    oof = np.empty(len(x))
    outer = StratifiedGroupKFold(folds, shuffle=True, random_state=seed)
    for train, test in outer.split(x, y, groups):
        predictor = fit_calibrated(x[train], y[train], groups[train], folds - 1)
        oof[test] = predictor.predict_proba(x[test])[:, 1]
    return GradabilityClassifier(fit_calibrated(x, y, groups, folds), cutoff), oof
