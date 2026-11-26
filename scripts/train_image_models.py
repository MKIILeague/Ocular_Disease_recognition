"""Train the ODIR single-eye and paired-eye ResNet-18 models on CUDA."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from sklearn.metrics import average_precision_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.transforms import functional as TF

from .build_patient_manifest import LABELS, ROOT
from .build_patient_splits import SEED


EYES = {"left_eye": ("left_path",), "both_eyes": ("left_path", "right_path")}
IMAGE_SIZE = 224
PRETRAINED = ResNet18_Weights.IMAGENET1K_V1
PREPROCESSING = "exif_rgb_bilinear_letterbox_imagenet"


def cuda_device():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for image model runs. Run scripts/check_training_gpu.py.")
    return torch.device("cuda:0")


def prepare_fundus(photo):
    """Return the normalized image and its content box in model coordinates."""
    image = ImageOps.exif_transpose(photo).convert("RGB")
    resized = ImageOps.contain(image, (IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    x = round((IMAGE_SIZE - resized.width) / 2)
    y = round((IMAGE_SIZE - resized.height) / 2)
    padded = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE))
    padded.paste(resized, (x, y))
    normalization = PRETRAINED.transforms()
    tensor = TF.normalize(TF.to_tensor(padded), normalization.mean, normalization.std)
    return tensor, (x, y, x + resized.width, y + resized.height)


class FundusDataset(Dataset):
    def __init__(self, patients, eye_columns):
        self.paths = patients[list(eye_columns)].to_numpy()
        self.targets = patients[LABELS].to_numpy(dtype=np.float32, copy=True)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        images = []
        for path in self.paths[index]:
            with Image.open(ROOT / path) as photo:
                tensor, _ = prepare_fundus(photo)
            images.append(tensor)
        return torch.stack(images), torch.from_numpy(self.targets[index])


class EyeClassifier(nn.Module):
    def __init__(self, eyes, weights):
        super().__init__()
        self.encoder = resnet18(weights=weights)
        self.classifier = nn.Linear(eyes * self.encoder.fc.in_features, len(LABELS))
        self.encoder.fc = nn.Identity()

    def forward(self, images):
        features = self.encoder(images.flatten(0, 1))
        return self.classifier(features.reshape(images.shape[0], -1))


def validation_scores(model, batches, device):
    model.eval()
    scores = []
    with torch.inference_mode():
        for images, _ in batches:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(images.to(device, non_blocking=True))
            scores.append(logits.float().sigmoid().cpu().numpy())
    return np.concatenate(scores)


def load_image_model(mode):
    """Load and check a local trained model on CUDA."""
    device = cuda_device()
    checkpoint = torch.load(ROOT / "checkpoints" / f"{mode}.pt", map_location="cpu", weights_only=True)
    if (
        checkpoint["mode"] != mode
        or checkpoint["label_order"] != LABELS
        or checkpoint["image_size"] != IMAGE_SIZE
        or checkpoint["preprocessing"] != PREPROCESSING
    ):
        raise ValueError(f"Incompatible checkpoint metadata for {mode}.")
    model = EyeClassifier(len(EYES[mode]), weights=None).to(device).eval()
    model.load_state_dict(checkpoint["model_state"])
    return model, device, checkpoint["batch_size"]


def score_checkpoint(patients, mode):
    """Return saved-model scores indexed by patient ID."""
    model, device, batch_size = load_image_model(mode)
    dataset = FundusDataset(patients, EYES[mode])
    batches = DataLoader(dataset, batch_size=batch_size, pin_memory=True)
    print(f"Scoring {len(patients):,} patients with {mode} on {torch.cuda.get_device_name(device)}.",
          flush=True)
    return pd.DataFrame(validation_scores(model, batches, device), index=patients.index, columns=LABELS)


def save_verified_checkpoint(path, model, mode, sample, device, details):
    model.eval()
    with torch.inference_mode():
        reference = model(sample).sigmoid()

    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as temp:
        staging = Path(temp.name)

    try:
        torch.save({
            "model_state": model.state_dict(),
            "mode": mode,
            "label_order": list(LABELS),
            "pretrained_weights": PRETRAINED.name,
            "image_size": IMAGE_SIZE,
            "preprocessing": PREPROCESSING,
            "verification_scores": reference.cpu().tolist()[0],
            **details,
        }, staging)
        checkpoint = torch.load(staging, map_location="cpu", weights_only=True)
        restored = EyeClassifier(len(EYES[checkpoint["mode"]]), weights=None).to(device).eval()
        restored.load_state_dict(checkpoint["model_state"])
        with torch.inference_mode():
            torch.testing.assert_close(restored(sample).sigmoid(), reference)
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)


def train_image_model(training, validation, mode, epochs=3, batch_size=2):
    """Return patient-aligned validation scores and epoch metrics after CUDA training."""
    device = cuda_device()
    if epochs < 1 or batch_size < 1 or training.empty or validation.empty:
        raise ValueError("Use positive epochs and batch size with nonempty patient splits.")
    if not training.index.intersection(validation.index).empty:
        raise ValueError("Training and validation share patient IDs.")
    print(f"Training {mode} on {torch.cuda.get_device_name(device)} ({device})", flush=True)
    torch.cuda.reset_peak_memory_stats(device)
    eyes = EYES[mode]
    torch.manual_seed(SEED)
    rng = torch.Generator().manual_seed(SEED)
    train_data = FundusDataset(training, eyes)
    val_data = FundusDataset(validation, eyes)
    train_batches = DataLoader(
        train_data, batch_size=batch_size, shuffle=True, generator=rng, pin_memory=True
    )
    val_batches = DataLoader(val_data, batch_size=batch_size, pin_memory=True)

    model = EyeClassifier(len(eyes), PRETRAINED).to(device)
    initial_classifier = model.classifier.weight.detach().clone()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda")
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = torch.zeros((), device=device)
        for images, targets in train_batches:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                loss = criterion(model(images), targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.detach() * len(images)
        mean_loss = (loss_sum / len(train_data)).item()
        if not np.isfinite(mean_loss):
            raise RuntimeError(f"Non-finite loss in epoch {epoch} for {mode}.")
        scores = validation_scores(model, val_batches, device)
        macro_ap = float(average_precision_score(val_data.targets, scores, average="macro"))
        history.append({"epoch": epoch, "training_loss": mean_loss, "validation_macro_ap": macro_ap})
        print(f"{mode} epoch {epoch}/{epochs} | loss {mean_loss:.4f} | validation macro AP {macro_ap:.4f}",
              flush=True)

    if torch.equal(initial_classifier, model.classifier.weight):
        raise RuntimeError(f"Training did not update classifier weights for {mode}.")
    sample, _ = val_data[0]
    checkpoint = ROOT / "checkpoints" / f"{mode}.pt"
    save_verified_checkpoint(checkpoint, model, mode, sample.unsqueeze(0).to(device), device, {
        "seed": SEED,
        "batch_size": batch_size,
        "history": history,
        "verification_patient": int(validation.index[0]),
        "device": torch.cuda.get_device_name(device),
        "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
    })
    print(f"Verified checkpoint replay on CUDA: {checkpoint.name}", flush=True)
    print(f"Peak CUDA memory allocated: {torch.cuda.max_memory_allocated(device) / 2**20:.0f} MiB",
          flush=True)
    return pd.DataFrame(scores, index=validation.index, columns=LABELS), pd.DataFrame(history)
