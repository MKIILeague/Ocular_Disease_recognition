"""Load the paired-eye research models and align their explanations in memory."""

from dataclasses import dataclass, field
from hashlib import file_digest
from pathlib import Path
from pickle import UnpicklingError
from threading import RLock

import numpy as np
import pandas as pd
import torch
from captum.attr import LayerGradCam
from matplotlib import colormaps
from PIL import Image, ImageOps
from torch import Tensor
from torch.nn import functional as F

from scripts.build_patient_manifest import LABELS, ROOT
from scripts.demo_inference import load_demo_models
from scripts.input_quality import conflicting_labels
from scripts.train_image_models import EyeClassifier
from src.calibration import BAND_MARGIN, INCONCLUSIVE, PlattScaling, patient_disposition, score_bands
from src.llm_analyzer import MODEL_V1, MODEL_V2, MODEL_V2_DEMOGRAPHICS, REGIONS
from src.model_v2 import PairedEyeODIRModel, load_v2_model
from src.preprocessing import IMAGE_SIZE, Box, ClaheMode, prepare_fundus, preprocess_fundus
from src.quality_gate import QualityResult

V2_CHECKPOINT = ROOT / "checkpoints" / "both_eyes_v2.pt"
V2_THRESHOLDS = ROOT / "evaluation" / "thresholds_v2.csv"
MODEL_FILES = (
    V2_CHECKPOINT, V2_THRESHOLDS, ROOT / "checkpoints" / "both_eyes.pt",
    ROOT / "checkpoints" / "left_eye.pt", ROOT / "evaluation" / "thresholds.csv",
)
PhotoPair = tuple[Image.Image, Image.Image]


@dataclass(frozen=True)
class PreparedPair:
    images: Tensor
    source_boxes: tuple[Box, Box]
    content_boxes: tuple[Box, Box]
    demographics: Tensor | None


@dataclass(frozen=True)
class VisionResult:
    scores: np.ndarray
    eye_scores: np.ndarray | None
    bands: np.ndarray
    state: str
    reason: str


@dataclass(frozen=True)
class PairAttribution:
    regions: tuple[str | None, str | None]
    overlays: PhotoPair | None = None
    maps: tuple[np.ndarray, np.ndarray] | None = None


@dataclass
class VisionEngine:
    paired: PairedEyeODIRModel | EyeClassifier
    device: torch.device
    thresholds: np.ndarray
    model_version: str
    resolution: int = IMAGE_SIZE
    clahe: ClaheMode | None = None
    calibrator: PlattScaling | None = None
    age_scaling: tuple[float, float] | None = None
    left_model: EyeClassifier | None = None
    left_thresholds: np.ndarray | None = None
    fallback_note: str = ""
    _lock: RLock = field(default_factory=RLock, repr=False)

    def prepare(self, photos: PhotoPair, age: int | None = None, sex: str | None = None) -> PreparedPair:
        if isinstance(self.paired, PairedEyeODIRModel):
            views = [preprocess_fundus(photo, self.resolution, self.clahe) for photo in photos]
        else:
            views = []
            for photo in photos:
                oriented = ImageOps.exif_transpose(photo)
                tensor, box = prepare_fundus(oriented)
                views.append((tensor, (0, 0, oriented.width, oriented.height), box))
        demographics = None
        if self.age_scaling is not None:
            if type(age) is not int or not 0 <= age <= 120 or sex not in ("Female", "Male"):
                raise ValueError("Age and recorded sex are required by this checkpoint.")
            mean, std = self.age_scaling
            demographics = torch.tensor([[(age - mean) / std, float(sex == "Male")]], device=self.device)
        (left, left_source, left_content), (right, right_source, right_content) = views
        tensor = torch.stack((left, right)).unsqueeze(0).to(self.device)
        return PreparedPair(tensor, (left_source, right_source), (left_content, right_content), demographics)

    def predict(self, pair: PreparedPair, quality: tuple[QualityResult, QualityResult]) -> VisionResult:
        if not all(result.accepted for result in quality):
            raise ValueError("Only accepted eyes can be scored.")
        eye_scores, legacy_conflict = None, False
        with self._lock, torch.inference_mode(), torch.amp.autocast(
            self.device.type, dtype=torch.float16, enabled=self.device.type == "cuda",
        ):
            if isinstance(self.paired, PairedEyeODIRModel):
                if self.calibrator is None:
                    raise ValueError("V2 scoring requires matching validation calibration.")
                logits, auxiliary = self.paired(pair.images[:, 0], pair.images[:, 1], pair.demographics)
                scores = self.calibrator.transform(logits.float().cpu().numpy()[0])
                eye_scores = auxiliary.float().sigmoid().cpu().numpy()[0]
            else:
                if self.left_model is None or self.left_thresholds is None:
                    raise ValueError("V1 scoring requires the left-only disagreement model.")
                scores = self.paired(pair.images).float().sigmoid().cpu().numpy()[0]
                left = self.left_model(pair.images[:, :1]).float().sigmoid().cpu().numpy()[0]
                legacy_conflict = bool(conflicting_labels(scores, left, self.thresholds, self.left_thresholds).any())
        state, reason = patient_disposition(scores, self.thresholds, quality)
        if legacy_conflict:
            state, reason = INCONCLUSIVE, "paired_and_left_only_disagreement"
        return VisionResult(scores, eye_scores, score_bands(scores, self.thresholds), state, reason)

    def explain(
        self, pair: PreparedPair, photos: PhotoPair, code: str, *, render: bool, include_maps: bool = False,
    ) -> PairAttribution:
        index = LABELS.index(code)
        with self._lock, torch.enable_grad():
            if isinstance(self.paired, PairedEyeODIRModel):
                cam = LayerGradCam(self.paired.patient_logits, self.paired.target_layer)
                attribution = cam.attribute(
                    (pair.images[:, 0], pair.images[:, 1]), target=index,
                    additional_forward_args=(pair.demographics,), relu_attributions=True,
                )
            else:
                cam = LayerGradCam(self.paired, self.paired.encoder.layer4)
                attribution = cam.attribute(pair.images, target=index, relu_attributions=True)
        if attribution.ndim != 4 or attribution.shape[:2] != (2, 1) or not torch.isfinite(attribution).all():
            raise RuntimeError("Expected a finite Grad-CAM map for each eye.")
        padded = F.interpolate(
            attribution, size=(self.resolution, self.resolution), mode="bilinear", align_corners=False,
        ).detach().cpu().numpy()
        left, right = (plane[0, y0:y1, x0:x1]
                       for plane, (x0, y0, x1, y1) in zip(padded, pair.content_boxes, strict=True))
        overlays = None
        if render:
            peak = max(float(left.max()), float(right.max()))
            overlays = (
                _overlay(photos[0], left, pair.source_boxes[0], peak),
                _overlay(photos[1], right, pair.source_boxes[1], peak),
            )
        return PairAttribution(
            (_dominant_region(left), _dominant_region(right)), overlays, (left, right) if include_maps else None,
        )


def _dominant_region(heat: np.ndarray) -> str | None:
    h, w = heat.shape
    if min(h, w) < 2 or float(heat.max()) <= 0:
        return None
    top, left = h // 2, w // 2
    means = np.asarray([part.mean() for part in (
        heat[:top, :left], heat[:top, left:], heat[top:, :left], heat[top:, left:],
    )])
    runner_up, highest = sorted(means)[-2:]
    return REGIONS[int(means.argmax())] if highest > 1.08 * runner_up else None


def _overlay(photo: Image.Image, heat: np.ndarray, box: Box, peak: float) -> Image.Image:
    view = ImageOps.exif_transpose(photo).convert("RGB")
    width, height = view.size
    view.thumbnail((1100, 1100))
    if peak <= 0:
        return view
    x0, y0, x1, y1 = box
    left, top = x0 * view.width // width, y0 * view.height // height
    right = min(view.width, max(left + 1, round(x1 * view.width / width)))
    bottom = min(view.height, max(top + 1, round(y1 * view.height / height)))
    size = (right - left, bottom - top)
    values = np.clip(heat / peak, 0, 1)
    alpha = Image.fromarray(np.uint8(values * 145)).resize(size, Image.Resampling.BILINEAR)
    color = Image.fromarray(np.uint8(colormaps["inferno"](values)[..., :3] * 255))
    view.paste(color.resize(size, Image.Resampling.BILINEAR), (left, top), alpha)
    return view


def model_file_signatures() -> tuple[tuple[int, int] | None, ...]:
    def signature(path: Path) -> tuple[int, int] | None:
        try:
            stat = path.stat()
        except OSError:
            return None
        return stat.st_mtime_ns, stat.st_size

    return tuple(signature(path) for path in MODEL_FILES)


def _calibration_artifact(path: Path, checkpoint: Path) -> tuple[np.ndarray, PlattScaling]:
    frame = pd.read_csv(path, float_precision="round_trip")
    if frame["label"].tolist() != LABELS or not np.all(frame["band_margin"] == BAND_MARGIN):
        raise ValueError("The v2 artifact label order or confidence margin differs from the v2 protocol.")
    with checkpoint.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    if not frame["checkpoint_sha256"].eq(digest).all():
        raise ValueError("The calibration artifact belongs to a different checkpoint.")
    thresholds = frame["threshold"].to_numpy(dtype=float)
    score_bands(np.zeros(len(LABELS)), thresholds)
    return thresholds, PlattScaling(tuple(frame["platt_slope"]), tuple(frame["platt_intercept"]))


def load_vision_engine() -> VisionEngine:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if V2_CHECKPOINT.is_file() and V2_THRESHOLDS.is_file():
        try:
            thresholds, calibrator = _calibration_artifact(V2_THRESHOLDS, V2_CHECKPOINT)
            paired, metadata = load_v2_model(V2_CHECKPOINT, device)
            prep = metadata["preprocessing"]
            scaler = None
            if paired.use_demographics:
                mean, std = (float(metadata["demographics"][key]) for key in ("age_mean", "age_std"))
                if not np.isfinite((mean, std)).all() or std <= 0:
                    raise ValueError("Invalid demographics normalization.")
                scaler = (mean, std)
            return VisionEngine(
                paired, device, thresholds, MODEL_V2_DEMOGRAPHICS if scaler else MODEL_V2,
                prep["resolution"], prep["clahe"], calibrator, scaler,
            )
        except (KeyError, OSError, RuntimeError, TypeError, UnpicklingError, ValueError):
            note = "V2 weights or calibration could not be verified. This result uses the v1 fallback."
    else:
        note = "V2 weights or validation calibration are unavailable. This result uses the v1 fallback."
    paired, left, device, thresholds = load_demo_models(device=device)
    cutoffs = thresholds["both_eyes"].to_numpy(dtype=float)
    score_bands(np.zeros(len(LABELS)), cutoffs)
    return VisionEngine(
        paired, device, cutoffs, MODEL_V1,
        left_model=left, left_thresholds=thresholds["left_eye"].to_numpy(dtype=float), fallback_note=note,
    )
