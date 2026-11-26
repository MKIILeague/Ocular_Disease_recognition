"""Train the paired ConvNeXt-Tiny model on the frozen ODIR splits."""

import argparse
import hashlib
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR
from torch.utils.data import DataLoader

from scripts.build_patient_manifest import LABELS, ROOT
from src.augmentation import MIN_RESOLUTION
from src.dataset import PairedODIRDataset, PairedODIRSample, build_rare_class_sampler
from src.losses import LossChoice, MultiTaskLoss, build_multitask_loss
from src.model_v2 import BACKBONE_NAME, DEFAULT_WEIGHTS, PairedEyeODIRModel
from src.preprocessing import DEFAULT_RESOLUTION, IMAGENET_MEAN, IMAGENET_STD, PREPROCESSING_V2

BACKBONE_LR = 1e-4
HEAD_LR = 5e-4
WEIGHT_DECAY = 1e-2
MAX_POS_WEIGHT = 8.0
MAX_GRAD_NORM = 1.0
WARMUP_EPOCHS = 2
PATIENCE = 5
SMOKE_MICROBATCHES = 10
VRAM_LIMIT_BYTES = 3_400_000_000
# Save room for the CUDA context, libraries, and allocations outside PyTorch.
ALLOCATOR_LIMIT_BYTES = 3_000_000_000


@dataclass(frozen=True)
class TrainConfig:
    resolution: int = DEFAULT_RESOLUTION
    epochs: int = 20
    batch_size: int = 2
    grad_accum: int = 8
    use_demographics: bool = False
    lambda_aux: float = 0.3
    loss: LossChoice = "asl"
    seed: int = 42
    workers: int = 2
    smoke_test: bool = False


@dataclass(frozen=True)
class TrainingStats:
    loss: float
    microbatches: int
    updates: int
    skipped_updates: int


def parse_args(argv: Sequence[str] | None = None) -> TrainConfig:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolution", type=int, default=DEFAULT_RESOLUTION)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=2, help="Patients per CUDA microbatch.")
    parser.add_argument("--grad-accum", type=int, default=8, help="Microbatches per optimizer update.")
    parser.add_argument("--use-demographics", action="store_true")
    parser.add_argument("--lambda-aux", type=float, default=0.3)
    parser.add_argument("--loss", choices=("asl", "wbce"), default="asl")
    parser.add_argument("--seed", type=int, default=42, help="Model and sampler seed. Splits remain frozen.")
    parser.add_argument("--workers", type=int, default=2, help="CPU data-loading workers per loader.")
    parser.add_argument("--smoke-test", action="store_true", help="Run 10 CUDA microbatches without saving.")
    args = parser.parse_args(argv)
    if args.resolution < MIN_RESOLUTION or min(args.epochs, args.batch_size, args.grad_accum) < 1:
        parser.error("Use resolution >= 320 and positive epochs, batch size, and accumulation.")
    if not math.isfinite(args.lambda_aux) or args.lambda_aux < 0 or args.workers < 0:
        parser.error("Use a finite nonnegative auxiliary weight and a nonnegative worker count.")
    if not 0 <= args.seed < 2**63:
        parser.error("Use a seed in the range [0, 2**63).")
    return TrainConfig(**vars(args))


def configure_cuda() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for v2 training.")
    device = torch.device("cuda:0")
    total = torch.cuda.get_device_properties(device).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, ALLOCATOR_LIMIT_BYTES / total), device)
    torch.backends.cudnn.benchmark = False
    torch.cuda.reset_peak_memory_stats(device)
    return device


def build_optimizer(model: PairedEyeODIRModel) -> AdamW:
    head_parameters = list(model.head_patient.parameters()) + list(model.head_eye.parameters())
    if model.demographics is not None:
        head_parameters.extend(model.demographics.parameters())
    return AdamW(
        [
            {"params": model.backbone.parameters(), "lr": BACKBONE_LR},
            {"params": head_parameters, "lr": HEAD_LR},
        ],
        weight_decay=WEIGHT_DECAY,
        foreach=False,
    )


def train_epoch(
    model: PairedEyeODIRModel,
    batches: DataLoader[PairedODIRSample],
    criterion: MultiTaskLoss,
    optimizer: AdamW,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    grad_accum: int,
    *,
    microbatch_limit: int | None = None,
) -> TrainingStats:
    model.train()
    stream = islice(iter(batches), microbatch_limit)
    microbatches = updates = skipped = patients = 0
    loss_sum = 0.0
    while window := list(islice(stream, grad_accum)):
        patient_count = sum(len(batch.patient_target) for batch in window)
        left_count, right_count = torch.cat([batch.eye_masks for batch in window]).sum(dim=0).tolist()
        counts = (patient_count, left_count, right_count)
        optimizer.zero_grad(set_to_none=True)
        window_loss = torch.zeros((), device=device)
        for batch in window:
            left, right, demographics, patient_targets, eye_targets, eye_masks = (
                value.to(device, non_blocking=True) for value in batch
            )
            with torch.amp.autocast("cuda", dtype=torch.float16):
                output = model(left, right, demographics if model.use_demographics else None)
                loss = criterion(output.patient, output.eyes, patient_targets, eye_targets, eye_masks, counts=counts)
            scaler.scale(loss).backward()
            window_loss += loss.detach()
        mean_loss = window_loss.item()
        if not math.isfinite(mean_loss):
            raise RuntimeError("Nonfinite training loss.")
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM, foreach=False)
        previous_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() < previous_scale:
            skipped += 1
        else:
            updates += 1
        loss_sum += mean_loss * patient_count
        patients += patient_count
        microbatches += len(window)
        if microbatch_limit is not None:
            print(f"Smoke {microbatches}/{microbatch_limit} microbatches | loss {mean_loss:.5f}", flush=True)
        elif microbatches % (20 * grad_accum) == 0:
            print(f"Training {microbatches}/{len(batches)} microbatches | loss {loss_sum / patients:.5f}",
                  flush=True)
    optimizer.zero_grad(set_to_none=True)
    if not updates:
        raise RuntimeError("No optimizer updates completed. Check batches and AMP overflow.")
    return TrainingStats(loss_sum / patients, microbatches, updates, skipped)


@torch.inference_mode()
def validation_metrics(
    model: PairedEyeODIRModel,
    batches: DataLoader[PairedODIRSample],
    validation: PairedODIRDataset,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    scores: list[np.ndarray] = []
    for batch in batches:
        left, right = (view.to(device, non_blocking=True) for view in (batch.left, batch.right))
        demographics = batch.demographics.to(device, non_blocking=True) if model.use_demographics else None
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = model.patient_logits(left, right, demographics)
        scores.append(logits.float().sigmoid().cpu().numpy())
    per_label = average_precision_score(validation.patient_targets.numpy(), np.concatenate(scores), average=None)
    return {"macro_ap": float(np.mean(per_label)), **dict(zip(LABELS, map(float, per_label)))}


def report_peak_memory(device: torch.device) -> tuple[int, int]:
    allocated = torch.cuda.max_memory_allocated(device)
    reserved = torch.cuda.max_memory_reserved(device)
    print(f"Peak CUDA allocated {allocated / 1e9:.3f} GB | reserved {reserved / 1e9:.3f} GB", flush=True)
    if reserved >= VRAM_LIMIT_BYTES:
        raise RuntimeError("Peak reserved CUDA memory reached the 3.4 GB limit.")
    return allocated, reserved


def save_checkpoint(
    path: Path,
    model: PairedEyeODIRModel,
    config: TrainConfig,
    train: PairedODIRDataset,
    epoch: int,
    metrics: dict[str, float],
    peaks: tuple[int, int],
    frozen_hashes: dict[str, str],
) -> None:
    checkpoint = {
        "format_version": 1,
        "mode": "both_eyes_v2",
        "backbone": BACKBONE_NAME,
        "pretrained_weights": DEFAULT_WEIGHTS.name,
        "label_order": list(LABELS),
        "config": asdict(config),
        "training_recipe": {
            "backbone_lr": BACKBONE_LR,
            "head_lr": HEAD_LR,
            "weight_decay": WEIGHT_DECAY,
            "warmup_epochs": WARMUP_EPOCHS,
            "patience": PATIENCE,
            "max_grad_norm": MAX_GRAD_NORM,
            "max_pos_weight": MAX_POS_WEIGHT,
            "gradient_checkpointing": model.gradient_checkpointing,
            "precision": "cuda_fp16_amp",
        },
        "preprocessing": {
            "name": PREPROCESSING_V2,
            "resolution": config.resolution,
            "clahe": train.clahe,
            "mean": list(IMAGENET_MEAN),
            "std": list(IMAGENET_STD),
        },
        "demographics": {
            "enabled": config.use_demographics,
            "age_mean": train.age_mean,
            "age_std": train.age_std,
            "sex_encoding": {"Female": 0.0, "Male": 1.0},
        },
        "best_epoch": epoch,
        "best_validation_macro_ap": metrics["macro_ap"],
        "validation_metrics": metrics,
        "frozen_input_sha256": frozen_hashes,
        "peak_cuda_allocated_bytes": peaks[0],
        "peak_cuda_reserved_bytes": peaks[1],
        "torch_version": str(torch.__version__),
        "model_state": {name: value.detach().cpu() for name, value in model.state_dict().items()},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
        staging = Path(stream.name)
    try:
        torch.save(checkpoint, staging)
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)


def run(config: TrainConfig) -> None:
    device = configure_cuda()
    torch.manual_seed(config.seed)
    torch.hub.set_dir(str(ROOT / "checkpoints" / ".torch-hub"))
    train = PairedODIRDataset("train", resolution=config.resolution, seed=config.seed)
    loader_kwargs = dict(
        batch_size=config.batch_size, num_workers=config.workers,
        persistent_workers=config.workers > 0, pin_memory=True,
    )
    train_batches = DataLoader(
        train, sampler=build_rare_class_sampler(train, seed=config.seed),
        generator=torch.Generator().manual_seed(config.seed), **loader_kwargs,
    )
    model = PairedEyeODIRModel(config.use_demographics).to(device, memory_format=torch.channels_last)
    optimizer = build_optimizer(model)
    cosine = CosineAnnealingLR(optimizer, T_max=max(1, config.epochs - WARMUP_EPOCHS))
    warmup = LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=WARMUP_EPOCHS)
    scaler = torch.amp.GradScaler("cuda", init_scale=4096.0)
    criterion = build_multitask_loss(
        config.loss, train.patient_targets, train.eye_targets, train.eye_masks,
        config.lambda_aux, MAX_POS_WEIGHT,
    ).to(device)
    effective = config.batch_size * config.grad_accum
    print(f"{torch.cuda.get_device_name(device)} | {config.resolution}px | microbatch {config.batch_size} "
          f"| accumulation {config.grad_accum} | effective batch {effective} "
          f"| loss {config.loss} | demographics {config.use_demographics}", flush=True)
    if config.smoke_test:
        weights = {
            "backbone": model.backbone.features[0][0].weight,
            "patient head": model.head_patient.weight,
        }
        if config.lambda_aux > 0:
            weights["auxiliary head"] = model.head_eye.weight
        if model.demographics is not None:
            weights["demographics branch"] = model.demographics[0].weight
        before = {name: weight.detach().clone() for name, weight in weights.items()}
        stats = train_epoch(
            model, train_batches, criterion, optimizer, scaler, device, config.grad_accum,
            microbatch_limit=SMOKE_MICROBATCHES,
        )
        report_peak_memory(device)
        unchanged = [name for name, weight in weights.items() if torch.equal(before[name], weight)]
        if stats.microbatches != SMOKE_MICROBATCHES or unchanged:
            raise RuntimeError(f"CUDA smoke test incomplete. Microbatches: {stats.microbatches}. "
                               f"Unchanged weights: {unchanged}.")
        print(f"Smoke passed | {stats.updates} optimizer updates | {stats.skipped_updates} AMP skips "
              f"| weights changed in {', '.join(weights)}.", flush=True)
        return

    validation = PairedODIRDataset("validation", resolution=config.resolution, seed=config.seed)
    validation_batches = DataLoader(
        validation, shuffle=False, generator=torch.Generator().manual_seed(config.seed), **loader_kwargs,
    )
    frozen_hashes = {
        name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        for name in ("patient_manifest.csv", "patient_splits.csv")
    }
    filename = "both_eyes_v2_demographics.pt" if config.use_demographics else "both_eyes_v2.pt"
    path = ROOT / "checkpoints" / filename
    best_ap, stale_epochs = -math.inf, 0
    for epoch in range(1, config.epochs + 1):
        torch.cuda.reset_peak_memory_stats(device)
        stats = train_epoch(model, train_batches, criterion, optimizer, scaler, device, config.grad_accum)
        metrics = validation_metrics(model, validation_batches, validation, device)
        rates = ", ".join(f"{group['lr']:.2g}" for group in optimizer.param_groups)
        print(f"Epoch {epoch}/{config.epochs} | loss {stats.loss:.5f} | validation macro AP "
              f"{metrics['macro_ap']:.5f} | LR {rates} | updates {stats.updates} "
              f"| AMP skips {stats.skipped_updates}", flush=True)
        peaks = report_peak_memory(device)
        if metrics["macro_ap"] > best_ap:
            best_ap, stale_epochs = metrics["macro_ap"], 0
            save_checkpoint(path, model, config, train, epoch, metrics, peaks, frozen_hashes)
            print(f"Saved best checkpoint to {path.relative_to(ROOT)}", flush=True)
        else:
            stale_epochs += 1
            if stale_epochs >= PATIENCE:
                print(f"Early stopping after {PATIENCE} epochs without validation macro AP improvement.", flush=True)
                break
        (warmup if epoch <= WARMUP_EPOCHS else cosine).step()


def main() -> None:
    config = parse_args()
    try:
        run(config)
    except torch.cuda.OutOfMemoryError as error:
        raise SystemExit(
            f"CUDA ran out of memory under the 3.4 GB budget. For the default recipe, retry "
            f"with --batch-size 1 --grad-accum 16. {error}"
        ) from error


if __name__ == "__main__":
    main()
