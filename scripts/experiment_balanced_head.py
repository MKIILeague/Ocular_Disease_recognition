"""Compare a class-balanced paired-eye head with the saved baseline on validation."""

import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.utils.data import DataLoader

from .build_patient_manifest import LABELS, ROOT
from .build_patient_splits import SEED
from .train_image_models import EYES, FundusDataset, load_image_model, save_verified_checkpoint


def embeddings(model, patients, device):
    data = FundusDataset(patients, EYES["both_eyes"])
    batches = DataLoader(data, batch_size=8, pin_memory=True)
    features = []
    with torch.no_grad():
        for images, _ in batches:
            images = images.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                values = model.encoder(images.flatten(0, 1))
            features.append(values.reshape(len(images), -1).float())
    return torch.cat(features), torch.from_numpy(data.targets).to(device)


def main():
    manifest = pd.read_csv(ROOT / "patient_manifest.csv", index_col="ID")
    splits = pd.read_csv(ROOT / "patient_splits.csv", index_col="ID")["split"]
    train = manifest.loc[splits.eq("train")]
    val = manifest.loc[splits.eq("validation")]
    model, device, _ = load_image_model("both_eyes")
    print(f"Extracting frozen training features on {torch.cuda.get_device_name(device)}.", flush=True)
    x, y = embeddings(model, train, device)
    print("Extracting validation features.", flush=True)
    xv, yv = embeddings(model, val, device)
    truth = yv.cpu().numpy()

    def scores():
        with torch.no_grad():
            return model.classifier(xv).sigmoid().cpu().numpy()

    baseline = scores()
    training_positives = y.sum(dim=0)
    weights = ((len(y) - training_positives) / training_positives).sqrt().clamp(1, 4)
    criterion = nn.BCEWithLogitsLoss(pos_weight=weights)
    optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=3e-4)
    generator = torch.Generator(device=device).manual_seed(SEED)
    history = []
    for epoch in range(1, 6):
        for batch in torch.randperm(len(x), generator=generator, device=device).split(128):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model.classifier(x[batch]), y[batch])
            loss.backward()
            optimizer.step()
        candidate = scores()
        macro_ap = float(average_precision_score(truth, candidate, average="macro"))
        history.append({"epoch": epoch, "validation_macro_ap": macro_ap})
        print(f"Balanced head, epoch {epoch}/5: validation macro AP {macro_ap:.4f}", flush=True)

    baseline_ap = float(average_precision_score(truth, baseline, average="macro"))
    print(f"Original head: {baseline_ap:.4f}; balanced head: {macro_ap:.4f}", flush=True)
    evaluation = ROOT / "evaluation"
    pd.concat([
        pd.DataFrame(baseline, index=val.index, columns=LABELS).add_prefix("original_"),
        pd.DataFrame(candidate, index=val.index, columns=LABELS).add_prefix("balanced_"),
    ], axis=1).to_csv(evaluation / "balanced_head_validation_scores.csv")
    pd.DataFrame([{"epoch": 0, "validation_macro_ap": baseline_ap}, *history]).to_csv(
        evaluation / "balanced_head_history.csv", index=False
    )
    if macro_ap > baseline_ap:
        check_image, _ = FundusDataset(val, EYES["both_eyes"])[0]
        save_verified_checkpoint(
            ROOT / "checkpoints" / "both_eyes_balanced_head.pt", model, "both_eyes",
            check_image.unsqueeze(0).to(device), device,
            {"batch_size": 2, "history": history, "experiment": "frozen_encoder_balanced_head"},
        )


if __name__ == "__main__":
    main()
