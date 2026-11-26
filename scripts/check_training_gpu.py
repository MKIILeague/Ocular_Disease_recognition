"""Verify a ResNet-18 training update on the project's NVIDIA GPU."""

import torch
from torch.nn import functional as F
from torchvision.models import resnet18


def main():
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable. Check the GPU setup in ODIR_PROJECT_GUIDE.md.")

    device = torch.device("cuda:0")
    model = resnet18(weights=None, num_classes=8).to(device).train()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    images = torch.randn(2, 3, 224, 224, device=device)
    targets = torch.randint(0, 2, (2, 8), device=device).float()
    previous = model.fc.weight.detach().clone()
    loss = F.binary_cross_entropy_with_logits(model(images), targets)
    loss.backward()
    optimizer.step()
    if not torch.isfinite(loss).item() or torch.equal(previous, model.fc.weight):
        raise RuntimeError("Expected a finite loss and a change in classifier weights.")
    print(f"Training update passed on {torch.cuda.get_device_name(device)} ({device}).")
    print(f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}, batch size {len(images)}")


if __name__ == "__main__":
    main()
