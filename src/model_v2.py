"""Shared ConvNeXt-Tiny encoder and patient-level bilateral fusion."""

from pathlib import Path
from typing import Any, NamedTuple

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint_sequential
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

from scripts.build_patient_manifest import LABELS
from src.preprocessing import IMAGENET_MEAN, IMAGENET_STD, PREPROCESSING_V2

BACKBONE_NAME = "convnext_tiny"
DEFAULT_WEIGHTS = ConvNeXt_Tiny_Weights.DEFAULT


class ODIRLogits(NamedTuple):
    patient: Tensor
    eyes: Tensor


class PairedEyeODIRModel(nn.Module):
    """Produce eight patient logits and eight auxiliary logits for each eye."""

    def __init__(
        self,
        use_demographics: bool = False,
        *,
        weights: ConvNeXt_Tiny_Weights | None = DEFAULT_WEIGHTS,
        gradient_checkpointing: bool = True,
    ) -> None:
        super().__init__()
        self.use_demographics = use_demographics
        self.gradient_checkpointing = gradient_checkpointing
        self.backbone = convnext_tiny(weights=weights)
        embedding_size = self.backbone.classifier[-1].in_features
        self.backbone.classifier[-1] = nn.Identity()
        self.head_eye = nn.Linear(embedding_size, len(LABELS))
        self.demographics = (
            nn.Sequential(nn.Linear(2, 32), nn.GELU(), nn.Linear(32, 32), nn.GELU())
            if use_demographics else None
        )
        self.head_patient = nn.Linear(4 * embedding_size + (32 if use_demographics else 0), len(LABELS))

    @property
    def target_layer(self) -> nn.Module:
        """Last spatial encoder stage. Its batch axis is patient-major, left then right."""
        return self.backbone.features[-1]

    def forward(self, left: Tensor, right: Tensor, demographics: Tensor | None = None) -> ODIRLogits:
        images = torch.stack((left, right), dim=1).flatten(0, 1)
        images = images.contiguous(memory_format=torch.channels_last)
        features = self.backbone.features
        if self.training and self.gradient_checkpointing and torch.is_grad_enabled():
            encoded = checkpoint_sequential(features, len(features), images, use_reentrant=False)
        else:
            encoded = features(images)
        embedding = self.backbone.classifier(self.backbone.avgpool(encoded)).reshape(left.shape[0], 2, -1)
        f_left, f_right = embedding.unbind(dim=1)
        bilateral = torch.cat((f_left, f_right, (f_left - f_right).abs(), f_left * f_right), dim=-1)
        if self.demographics is not None:
            if demographics is None or demographics.shape != (left.shape[0], 2):
                raise ValueError("The demographics model requires a batch of [standardized age, recorded sex].")
            bilateral = torch.cat((bilateral, self.demographics(demographics)), dim=-1)
        return ODIRLogits(self.head_patient(bilateral), self.head_eye(embedding))

    def patient_logits(self, left: Tensor, right: Tensor, demographics: Tensor | None = None) -> Tensor:
        """Tensor-only forward callable for Captum LayerGradCam in evaluation mode."""
        return self(left, right, demographics).patient


def load_v2_model(path: Path, device: torch.device) -> tuple[PairedEyeODIRModel, dict[str, Any]]:
    """Load a Phase 3 checkpoint and verify its label and preprocessing metadata."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError("Expected a Phase 3 ODIR checkpoint.")
    preprocessing = checkpoint.get("preprocessing", {})
    config = checkpoint.get("config", {})
    if not isinstance(preprocessing, dict) or not isinstance(config, dict):
        raise ValueError("Expected checkpoint configuration and preprocessing mappings.")
    if (
        checkpoint.get("format_version") != 1 or checkpoint.get("mode") != "both_eyes_v2"
        or checkpoint.get("backbone") != BACKBONE_NAME or checkpoint.get("label_order") != LABELS
        or preprocessing.get("name") != PREPROCESSING_V2
        or preprocessing.get("mean") != list(IMAGENET_MEAN) or preprocessing.get("std") != list(IMAGENET_STD)
        or not isinstance(preprocessing.get("resolution"), int) or preprocessing["resolution"] < 320
        or preprocessing.get("clahe") not in (None, "green", "lab")
        or not isinstance(config.get("use_demographics"), bool) or "model_state" not in checkpoint
    ):
        raise ValueError("Checkpoint labels, architecture, or preprocessing do not match ODIR v2.")
    model = PairedEyeODIRModel(config["use_demographics"], weights=None, gradient_checkpointing=False)
    model.load_state_dict(checkpoint.pop("model_state"))
    return model.to(device, memory_format=torch.channels_last).eval(), checkpoint
