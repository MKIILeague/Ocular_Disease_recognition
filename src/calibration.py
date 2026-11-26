"""Validation-fitted Platt scaling, decision bands, and calibration metrics."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import precision_recall_curve

from scripts.build_patient_manifest import LABELS
from src.quality_gate import LOW_QUALITY, UNSUPPORTED, QualityResult

BAND_MARGIN = 0.05
ECE_BINS = 10
FLAGGED = "Flagged"
BORDERLINE = "Borderline"
NOT_FLAGGED = "Not Flagged"
RESEARCH_RESULT = "research_result"
INCONCLUSIVE = "inconclusive"
RARE_LABELS = frozenset({"G", "C", "A", "H", "M"})
PATHOLOGY_INDICES = [LABELS.index(code) for code in ("D", "G", "C", "A", "H", "M")]


def _check_scores(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim not in (1, 2) or array.shape[-1] != len(LABELS) or not np.isfinite(array).all():
        raise ValueError("Expected finite scores with eight columns in ODIR order.")
    return array


def _validate_cohort(
    values: np.ndarray, targets: np.ndarray, *, probabilities: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    scores = _check_scores(values)
    labels = np.asarray(targets)
    if scores.ndim != 2 or labels.shape != scores.shape or not len(scores) or not np.isin(labels, (0, 1)).all():
        raise ValueError("Expected equally sized, nonempty score and binary target matrices.")
    if probabilities and np.any((scores < 0) | (scores > 1)):
        raise ValueError("Expected probabilities in [0, 1].")
    return scores, labels


@dataclass(frozen=True)
class PlattScaling:
    slopes: tuple[float, ...]
    intercepts: tuple[float, ...]

    def __post_init__(self) -> None:
        if (_check_scores(self.slopes) <= 0).any():
            raise ValueError("Platt slopes must be strictly positive.")
        _check_scores(self.intercepts)

    def transform(self, logits: np.ndarray) -> np.ndarray:
        return expit(_check_scores(logits) * self.slopes + self.intercepts)


def fit_platt_scaling(validation_logits: np.ndarray, validation_targets: np.ndarray) -> PlattScaling:
    """Fit one regularized, monotone logistic calibrator per label on validation."""
    logits, targets = _validate_cohort(validation_logits, validation_targets)
    slopes, intercepts = [], []
    penalty = 1e-3
    for code, x, y in zip(LABELS, logits.T, targets.T):
        prevalence = y.mean()
        if not 0 < prevalence < 1:
            raise ValueError(f"Validation requires both outcomes for {code}.")
        # Center the raw logits for conditioning. Constrain the slope to preserve rankings.
        center = float(x.mean())
        centered = x - center

        def objective(parameters: np.ndarray) -> tuple[float, np.ndarray]:
            slope, intercept = parameters
            linear = slope * centered + intercept
            residual = expit(linear) - y
            penalty_offset = slope - 1.0
            loss = (np.logaddexp(0, linear) - y * linear).mean() + 0.5 * penalty * penalty_offset**2
            derivative = np.array([(residual * centered).mean() + penalty * penalty_offset, residual.mean()])
            return float(loss), derivative

        result = minimize(
            objective, [1.0, logit(prevalence)], jac=True, method="L-BFGS-B",
            bounds=[(1e-3, None), (None, None)],
        )
        if not result.success or not np.isfinite(result.x).all():
            raise RuntimeError(f"Platt calibration did not converge for {code}: {result.message}")
        slope, intercept = map(float, result.x)
        slopes.append(slope)
        intercepts.append(intercept - slope * center)
    return PlattScaling(tuple(slopes), tuple(intercepts))


@dataclass(frozen=True)
class SelectedThreshold:
    label: str
    threshold: float
    validation_precision: float
    validation_recall: float
    validation_f1: float
    validation_positives: int
    recall_floor: float


def select_thresholds(
    validation_scores: np.ndarray, validation_targets: np.ndarray, *, rare_recall_floor: float = 0.0,
) -> tuple[SelectedThreshold, ...]:
    """Maximize validation F1. Break ties by recall and then the higher threshold."""
    scores, targets = _validate_cohort(validation_scores, validation_targets, probabilities=True)
    if not 0 <= rare_recall_floor <= 1:
        raise ValueError("Rare-class recall floor must be in [0, 1].")
    selected = []
    for code, p, y in zip(LABELS, scores.T, targets.T):
        positive_count = int(y.sum())
        if not 0 < positive_count < len(y):
            raise ValueError(f"Validation requires both outcomes for {code}.")
        floor = rare_recall_floor if code in RARE_LABELS else 0.0
        precision, recall, candidates = precision_recall_curve(y, p)
        precision, recall = precision[:-1], recall[:-1]
        denominator = precision + recall
        f1 = np.divide(2 * precision * recall, denominator, out=np.zeros_like(precision), where=denominator > 0)
        allowed = np.flatnonzero(recall >= floor)
        best = max(allowed, key=lambda i: (f1[i], recall[i], candidates[i]))
        selected.append(SelectedThreshold(
            code, float(candidates[best]), float(precision[best]), float(recall[best]),
            float(f1[best]), positive_count, floor,
        ))
    return tuple(selected)


def score_bands(scores: np.ndarray, thresholds: np.ndarray, *, margin: float = BAND_MARGIN) -> np.ndarray:
    probabilities, cutoffs = _check_scores(scores), _check_scores(thresholds)
    if (cutoffs.ndim != 1 or not 0 <= margin <= 1
            or np.any((probabilities < 0) | (probabilities > 1)) or np.any((cutoffs < 0) | (cutoffs > 1))):
        raise ValueError("Expected probabilities, a threshold vector in [0, 1], and a valid margin.")
    return np.where(
        probabilities >= cutoffs + margin, FLAGGED,
        np.where(probabilities >= cutoffs - margin, BORDERLINE, NOT_FLAGGED),
    )


def abstention_reason(scores: np.ndarray, thresholds: np.ndarray, *, degraded: bool = False) -> str | None:
    """Defer conflicting confident flags, or borderline-only flags with degraded input."""
    bands = score_bands(scores, thresholds)
    if bands.ndim != 1:
        raise ValueError("Abstention expects one patient's scores.")
    flagged = bands == FLAGGED
    if flagged[LABELS.index("N")] and flagged[PATHOLOGY_INDICES].any():
        return "normal_pathology_conflict"
    if degraded and (np.asarray(scores) >= thresholds).any() and not flagged.any():
        return "borderline_flags_with_degraded_quality"
    return None


def patient_disposition(
    scores: np.ndarray, thresholds: np.ndarray, quality: tuple[QualityResult, QualityResult],
) -> tuple[str, str]:
    """Prioritize blocked input states, then apply confidence-based abstention."""
    for status in (UNSUPPORTED, LOW_QUALITY):
        if any(result.status == status for result in quality):
            return status, status
    reason = abstention_reason(scores, thresholds, degraded=any(result.media_opacity_warning for result in quality))
    return (INCONCLUSIVE, reason) if reason else (RESEARCH_RESULT, "")


def calibration_errors(
    scores: np.ndarray, targets: np.ndarray, *, bins: int = ECE_BINS,
) -> tuple[np.ndarray, np.ndarray]:
    """Return per-label equal-width ECE and mean squared probability error."""
    probabilities, labels = _validate_cohort(scores, targets, probabilities=True)
    if bins < 1:
        raise ValueError("Expected a positive bin count.")
    ece = []
    for p, y in zip(probabilities.T, labels.T):
        indices = np.minimum((p * bins).astype(int), bins - 1)
        signed_bin_errors = np.bincount(indices, weights=p - y, minlength=bins)
        ece.append(float(np.abs(signed_bin_errors).sum() / len(p)))
    return np.asarray(ece), np.square(probabilities - labels).mean(axis=0)
