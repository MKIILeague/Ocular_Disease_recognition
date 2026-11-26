"""FP32 multi-label losses and masked bilateral auxiliary supervision."""

import math
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F

LossChoice = Literal["asl", "wbce"]
LossCounts = tuple[int, int, int]


class AsymmetricLossOptimized(nn.Module):
    """Multi-label ASL with negative clipping and detached focal weights."""

    def __init__(
        self,
        gamma_neg: float = 4.0,
        gamma_pos: float = 1.0,
        clip: float = 0.05,
        reduction: Literal["none", "mean", "sum"] = "mean",
    ) -> None:
        super().__init__()
        if not (math.isfinite(gamma_neg) and math.isfinite(gamma_pos)
                and min(gamma_neg, gamma_pos) >= 0 and 0 <= clip < 1):
            raise ValueError("ASL requires finite nonnegative gammas and 0 <= clip < 1.")
        if reduction not in ("none", "mean", "sum"):
            raise ValueError(f"Unsupported reduction: {reduction!r}.")
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.reduction = reduction

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        scores, targets = logits.float(), targets.float()
        log_positive = F.logsigmoid(scores)
        log_negative = F.logsigmoid(-scores)
        if self.clip:
            log_negative = torch.logaddexp(log_negative, scores.new_tensor(math.log(self.clip))).clamp_max(0)
        log_likelihood = targets * log_positive + (1 - targets) * log_negative
        with torch.no_grad():
            probability = targets * log_positive.exp() + (1 - targets) * log_negative.exp()
            gamma = targets * self.gamma_pos + (1 - targets) * self.gamma_neg
            focal_weight = (1 - probability).clamp_min(0).pow(gamma)
        loss = -log_likelihood * focal_weight
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


def clamped_pos_weight(targets: Tensor, max_pos_weight: float = 8.0) -> Tensor:
    """Compute negative-to-positive ratios, with neutral weights for constant classes."""
    if not math.isfinite(max_pos_weight) or max_pos_weight < 1 or targets.ndim != 2:
        raise ValueError("Expected 2D targets and a finite max_pos_weight of at least one.")
    positives = targets.float().sum(dim=0)
    negatives = targets.shape[0] - positives
    ratios = (negatives / positives.clamp_min(1)).clamp_max(max_pos_weight)
    return torch.where((positives > 0) & (negatives > 0), ratios, torch.ones_like(ratios))


class MultiTaskLoss(nn.Module):
    """Average each eye over valid mappings, giving an empty side zero loss."""

    def __init__(self, patient_loss: nn.Module, eye_loss: nn.Module, lambda_aux: float = 0.3) -> None:
        super().__init__()
        if not math.isfinite(lambda_aux) or lambda_aux < 0:
            raise ValueError("The auxiliary loss coefficient must be finite and nonnegative.")
        self.patient_loss = patient_loss
        self.eye_loss = eye_loss
        self.lambda_aux = lambda_aux

    def forward(
        self,
        patient_logits: Tensor,
        eye_logits: Tensor,
        patient_targets: Tensor,
        eye_targets: Tensor,
        eye_masks: Tensor,
        *,
        counts: LossCounts | None = None,
    ) -> Tensor:
        if counts is None:
            left_count, right_count = eye_masks.sum(dim=0).tolist()
            counts = (len(patient_targets), left_count, right_count)
        patient_count, *eye_counts = counts
        patient = self.patient_loss(patient_logits.float(), patient_targets.float()).mean(dim=-1)
        total = patient.sum() / patient_count
        if self.lambda_aux == 0:
            return total
        for side, valid_count in enumerate(eye_counts):
            if valid_count:
                mask = eye_masks[:, side].bool()
                logits = eye_logits[:, side][mask].float()
                targets = eye_targets[:, side][mask].float()
                eye = self.eye_loss(logits, targets).mean(dim=-1)
                total = total + (0.5 * self.lambda_aux / valid_count) * eye.sum()
        return total


def build_multitask_loss(
    choice: LossChoice,
    patient_targets: Tensor,
    eye_targets: Tensor,
    eye_masks: Tensor,
    lambda_aux: float = 0.3,
    max_pos_weight: float = 8.0,
) -> MultiTaskLoss:
    """Fit optional BCE weights using only the supplied training targets."""
    if choice == "asl":
        return MultiTaskLoss(
            AsymmetricLossOptimized(reduction="none"),
            AsymmetricLossOptimized(reduction="none"),
            lambda_aux,
        )
    if choice == "wbce":
        patient_weights = clamped_pos_weight(patient_targets, max_pos_weight)
        eye_weights = clamped_pos_weight(eye_targets[eye_masks.bool()], max_pos_weight)
        return MultiTaskLoss(
            nn.BCEWithLogitsLoss(pos_weight=patient_weights, reduction="none"),
            nn.BCEWithLogitsLoss(pos_weight=eye_weights, reduction="none"),
            lambda_aux,
        )
    raise ValueError(f"Unknown loss: {choice!r}.")
