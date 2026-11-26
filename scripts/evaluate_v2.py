"""Calibrate on frozen validation patients and evaluate the saved v2 model on holdout."""

import argparse
import json
from dataclasses import asdict
from hashlib import file_digest
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from sklearn.metrics import average_precision_score, precision_recall_fscore_support
from torch.utils.data import DataLoader

from scripts.build_patient_manifest import LABELS, ROOT
from src.calibration import (
    BAND_MARGIN, ECE_BINS, INCONCLUSIVE, RARE_LABELS, RESEARCH_RESULT, calibration_errors,
    fit_platt_scaling, patient_disposition, score_bands, select_thresholds,
)
from src.dataset import PairedODIRDataset
from src.model_v2 import PairedEyeODIRModel, load_v2_model
from src.quality_gate import LOW_QUALITY, UNSUPPORTED, assess_jpeg

CHECKPOINT = ROOT / "checkpoints" / "both_eyes_v2.pt"
BASELINE_AP = 0.481
ACTUAL_COLUMNS = [f"actual_{label}" for label in LABELS]
V1_COLUMNS = [f"both_eyes_{label}" for label in LABELS]


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


@torch.inference_mode()
def score_dataset(
    model: PairedEyeODIRModel, dataset: PairedODIRDataset, device: torch.device,
    batch_size: int, workers: int,
) -> np.ndarray:
    if dataset.split not in ("validation", "holdout"):
        raise ValueError("The v2 evaluator scores validation and holdout only.")
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=device.type == "cuda",
    )
    logits = []
    for batch in loader:
        left, right = (eye.to(device, non_blocking=True) for eye in (batch.left, batch.right))
        demographics = batch.demographics.to(device, non_blocking=True) if model.use_demographics else None
        with torch.amp.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            output = model.patient_logits(left, right, demographics)
        logits.append(output.float().cpu().numpy())
    return np.concatenate(logits)


def load_v1_baseline(
    path: Path, patient_ids: tuple[int, ...], targets: np.ndarray,
) -> np.ndarray:
    frame = pd.read_csv(path, index_col="ID")
    if not frame.index.is_unique or set(frame.index) != set(patient_ids):
        raise ValueError("The v1 baseline must contain each frozen holdout patient once.")
    frame = frame.loc[list(patient_ids)]
    if not np.array_equal(frame[ACTUAL_COLUMNS].to_numpy(), targets):
        raise ValueError("The v1 baseline reference labels do not match the frozen manifest.")
    baseline = frame[V1_COLUMNS].to_numpy(dtype=float)
    if not np.isfinite(baseline).all() or np.any((baseline < 0) | (baseline > 1)):
        raise ValueError("The frozen v1 baseline must have eight finite sigmoid scores per patient.")
    if round(float(average_precision_score(targets, baseline, average="macro")), 3) != BASELINE_AP:
        raise ValueError("The paired v1 baseline does not reproduce the recorded 0.481 Macro AP.")
    return baseline


def paired_bootstrap(
    targets: np.ndarray, v1: np.ndarray, v2: np.ndarray, *, samples: int = 2000, seed: int = 42,
) -> dict[str, int | float]:
    """Use the same resampled patients for both models in every bootstrap replicate."""
    if samples < 1 or targets.ndim != 2 or targets.shape != v1.shape or targets.shape != v2.shape:
        raise ValueError("Bootstrap needs aligned patient matrices and at least one draw.")
    if not len(targets) or not np.isin(targets, (0, 1)).all() or not targets.sum(axis=0).all():
        raise ValueError("Bootstrap needs a nonempty binary cohort with positives for each label.")
    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(samples):
        index = rng.integers(len(targets), size=len(targets))
        actual = targets[index]
        if not actual.sum(axis=0).all():
            continue
        baseline_ap = average_precision_score(actual, v1[index], average="macro")
        model_ap = average_precision_score(actual, v2[index], average="macro")
        differences.append(model_ap - baseline_ap)
    if not differences:
        raise ValueError("No bootstrap replicate contained a positive patient for every label.")
    baseline_ap = average_precision_score(targets, v1, average="macro")
    model_ap = average_precision_score(targets, v2, average="macro")
    low, high = np.percentile(differences, [2.5, 97.5])
    return {
        "v1_macro_ap": float(baseline_ap), "v2_macro_ap": float(model_ap),
        "difference": float(model_ap - baseline_ap), "ci_low": float(low), "ci_high": float(high),
        "valid_replicates": len(differences), "requested_replicates": samples, "seed": seed,
    }


def evaluate_metrics(
    targets: np.ndarray, raw_logits: np.ndarray, calibrated: np.ndarray, thresholds: np.ndarray,
    v1_scores: np.ndarray, v1_thresholds: np.ndarray,
) -> pd.DataFrame:
    """Score the whole holdout before applying quality or confidence deferrals."""
    predicted = calibrated >= thresholds
    precision, recall, f1, positives = precision_recall_fscore_support(
        targets, predicted, average=None, zero_division=0,
    )
    _, _, v1_f1, _ = precision_recall_fscore_support(
        targets, v1_scores >= v1_thresholds, average=None, zero_division=0,
    )
    raw_ece, raw_brier = calibration_errors(expit(raw_logits), targets)
    cal_ece, cal_brier = calibration_errors(calibrated, targets)
    rows = pd.DataFrame({
        "label": LABELS, "ap": average_precision_score(targets, raw_logits, average=None),
        "precision": precision, "recall": recall, "f1": f1, "positive_count": positives,
        "ece_before": raw_ece, "ece_after": cal_ece, "brier_before": raw_brier, "brier_after": cal_brier,
        "v1_ap": average_precision_score(targets, v1_scores, average=None), "v1_f1": v1_f1,
    })
    macro = rows.drop(columns=["label", "positive_count"]).mean().to_dict()
    return pd.concat([rows, pd.DataFrame([{"label": "macro", **macro}])], ignore_index=True)


def abstention_metrics(
    targets: np.ndarray, decisions: np.ndarray, states: np.ndarray,
) -> dict[str, object]:
    matches = decisions == targets
    retained = states == RESEARCH_RESULT

    def group(mask: np.ndarray) -> dict[str, int | float | None]:
        count = int(mask.sum())
        return {
            "patients": count,
            "exact_match_accuracy": float(matches[mask].all(axis=1).mean()) if count else None,
            "labelwise_accuracy": float(matches[mask].mean()) if count else None,
        }

    return {
        "abstention_rate": float((~retained).mean()),
        "model_inconclusive_rate": float((states == INCONCLUSIVE).mean()),
        "quality_deferral_rate": float(np.isin(states, (UNSUPPORTED, LOW_QUALITY)).mean()),
        "retained": group(retained),
        "deferred": group(~retained),
        "state_counts": {str(state): int((states == state).sum()) for state in np.unique(states)},
    }


def _write_atomic(path: Path, content: str) -> None:
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        staging = Path(stream.name)
    try:
        staging.write_text(content, encoding="utf-8", newline="")
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)


def run(args: argparse.Namespace) -> None:
    device_name = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    device = torch.device("cpu" if device_name == "auto" else device_name)
    checkpoint_hash = _sha256(args.checkpoint)
    model, metadata = load_v2_model(args.checkpoint, device)
    frozen_hashes = {name: _sha256(ROOT / name) for name in ("patient_manifest.csv", "patient_splits.csv")}
    if metadata.get("frozen_input_sha256") != frozen_hashes:
        raise ValueError("The checkpoint's frozen manifest and split hashes do not match the local data.")
    recipe = metadata["preprocessing"]
    dataset_kwargs = {"resolution": recipe["resolution"], "clahe": recipe.get("clahe")}
    validation = PairedODIRDataset("validation", **dataset_kwargs)
    if model.use_demographics and (
        metadata["demographics"]["age_mean"] != validation.age_mean
        or metadata["demographics"]["age_std"] != validation.age_std
    ):
        raise ValueError("The checkpoint's demographic normalization does not match the frozen training cohort.")

    print(f"Scoring {len(validation)} frozen validation patients on {device}.", flush=True)
    validation_logits = score_dataset(model, validation, device, args.batch_size, args.workers)
    validation_targets = validation.patient_targets.numpy()
    calibrator = fit_platt_scaling(validation_logits, validation_targets)
    selections = select_thresholds(
        calibrator.transform(validation_logits), validation_targets, rare_recall_floor=args.rare_recall_floor,
    )
    thresholds = np.asarray([item.threshold for item in selections])

    holdout = PairedODIRDataset("holdout", **dataset_kwargs)
    actual = holdout.patient_targets.numpy()
    baseline = load_v1_baseline(ROOT / "evaluation" / "holdout_scores.csv", holdout.patient_ids, actual)
    baseline_thresholds = pd.read_csv(ROOT / "evaluation" / "thresholds.csv", index_col="Label")
    v1_thresholds = baseline_thresholds.loc[LABELS, "both_eyes"].to_numpy(dtype=float)
    print(f"Scoring {len(holdout)} frozen holdout patients and auditing input quality.", flush=True)
    logits = score_dataset(model, holdout, device, args.batch_size, args.workers)
    calibrated = calibrator.transform(logits)
    bands = score_bands(calibrated, thresholds)
    decisions = calibrated >= thresholds
    routes: list[dict[str, str]] = []
    for scores, (left_path, right_path) in zip(calibrated, holdout.image_paths, strict=True):
        left, _ = assess_jpeg(left_path.read_bytes())
        right, _ = assess_jpeg(right_path.read_bytes())
        state, reason = patient_disposition(scores, thresholds, (left, right))
        routes.append({
            "left_quality_state": left.status, "left_quality_reason": left.reason,
            "right_quality_state": right.status, "right_quality_reason": right.reason,
            "result_state": state, "decision_reason": reason,
        })
        if len(routes) % 100 == 0:
            print(f"Checked quality for {len(routes)}/{len(holdout)} holdout pairs.", flush=True)
    routing = pd.DataFrame(routes)
    metrics = evaluate_metrics(actual, logits, calibrated, thresholds, baseline, v1_thresholds)
    bootstrap = paired_bootstrap(actual, baseline, logits, samples=args.bootstrap_samples, seed=args.seed)
    rare = metrics.loc[metrics["label"].isin(RARE_LABELS)]
    summary = {
        "checkpoint": args.checkpoint.name, "checkpoint_sha256": checkpoint_hash,
        "frozen_input_sha256": frozen_hashes, "validation_patients": len(validation),
        "holdout_patients": len(holdout), "label_order": LABELS,
        "ece_bins": ECE_BINS, "band_margin": BAND_MARGIN,
        "paired_macro_ap_bootstrap": bootstrap,
        "rare_mean_ap_difference": float((rare["ap"] - rare["v1_ap"]).mean()),
        "macro_f1_difference": float(metrics.iloc[-1]["f1"] - metrics.iloc[-1]["v1_f1"]),
        "abstention": abstention_metrics(actual, decisions, routing["result_state"].to_numpy()),
    }
    threshold_rows = pd.DataFrame([
        {**asdict(item), "platt_slope": slope, "platt_intercept": intercept,
         "band_margin": BAND_MARGIN, "checkpoint_sha256": checkpoint_hash}
        for item, slope, intercept in zip(selections, calibrator.slopes, calibrator.intercepts, strict=True)
    ])
    scores = pd.DataFrame({"ID": holdout.patient_ids})
    for i, code in enumerate(LABELS):
        scores[f"actual_{code}"] = actual[:, i].astype(int)
        scores[f"logit_{code}"] = logits[:, i]
        scores[f"raw_{code}"] = expit(logits[:, i])
        scores[f"calibrated_{code}"] = calibrated[:, i]
        scores[f"decision_{code}"] = decisions[:, i].astype(int)
        scores[f"band_{code}"] = bands[:, i]
    scores = pd.concat([scores, routing], axis=1)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for filename, table in (
        ("thresholds_v2.csv", threshold_rows), ("holdout_scores_v2.csv", scores),
        ("holdout_metrics_v2.csv", metrics),
    ):
        _write_atomic(args.output_dir / filename, table.to_csv(index=False))
    report = json.dumps(summary, indent=2, allow_nan=False)
    _write_atomic(args.output_dir / "holdout_summary_v2.json", report + "\n")
    print(metrics.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "evaluation")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rare-recall-floor", type=float, default=0.0)
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 0 or args.bootstrap_samples < 1 or args.seed < 0:
        parser.error("Use a positive batch size and bootstrap count, and nonnegative workers and seed.")
    if not 0 <= args.rare_recall_floor <= 1:
        parser.error("--rare-recall-floor must be between zero and one.")
    if not args.checkpoint.is_file():
        parser.error(f"Trained v2 checkpoint is missing: {args.checkpoint}")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu to evaluate on CPU.")
    run(args)


if __name__ == "__main__":
    main()
