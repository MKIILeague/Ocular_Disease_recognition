"""Run the saved Step 6 models and align Grad-CAM with the input photos."""

import numpy as np
import pandas as pd
import torch
from captum.attr import LayerGradCam
from matplotlib import colormaps
from PIL import Image
from torch.nn import functional as F

from src.preprocessing import IMAGE_SIZE, prepare_fundus

from .input_quality import conflicting_labels
from .train_image_models import LABELS, ROOT, load_image_model


def load_demo_models(*, device=None):
    paired, device, _ = load_image_model("both_eyes", device=device)
    left, _, _ = load_image_model("left_eye", device=device)
    thresholds = pd.read_csv(ROOT / "evaluation" / "thresholds.csv", index_col="Label")
    return paired, left, device, thresholds.loc[LABELS]


def predict_pair(models, photos):
    paired, left, device, thresholds = models
    inputs = torch.stack([prepare_fundus(photo)[0] for photo in photos]).unsqueeze(0).to(device)
    with torch.inference_mode(), torch.autocast(
        device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda",
    ):
        paired_logits = paired(inputs)
        left_logits = left(inputs[:, :1])
    scores = paired_logits.float().sigmoid()[0].cpu().numpy()
    left_scores = left_logits.float().sigmoid()[0].cpu().numpy()
    pair_thresholds = thresholds["both_eyes"].to_numpy()
    conflicts = conflicting_labels(scores, left_scores, pair_thresholds, thresholds["left_eye"])
    return scores, scores >= pair_thresholds, conflicts


def gradcam_overlays(models, photos, label):
    paired, _, device, _ = models
    prepared = [prepare_fundus(photo) for photo in photos]
    inputs = torch.stack([tensor for tensor, _ in prepared]).unsqueeze(0).to(device)
    attribution = LayerGradCam(paired, paired.encoder.layer4).attribute(
        inputs, target=LABELS.index(label), relu_attributions=True
    )
    if attribution.shape[0] != len(photos) or not torch.isfinite(attribution).all():
        raise RuntimeError("Expected a finite Grad-CAM map for each eye.")
    padded = F.interpolate(attribution, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear",
                           align_corners=False).detach().cpu().numpy()
    maps = [plane[0, y0:y1, x0:x1] for plane, (_, (x0, y0, x1, y1)) in zip(padded, prepared)]
    peak = max(float(heat.max()) for heat in maps)
    overlays = []
    for photo, heat in zip(photos, maps):
        photo = photo.copy()
        photo.thumbnail((1100, 1100))
        values = heat / peak if peak > 0 else heat
        alpha = Image.fromarray(np.uint8(values * 140)).resize(photo.size, Image.Resampling.BILINEAR)
        color = Image.fromarray(np.uint8(colormaps["inferno"](values)[..., :3] * 255))
        overlays.append(Image.composite(color.resize(photo.size, Image.Resampling.BILINEAR), photo, alpha))
    return overlays
