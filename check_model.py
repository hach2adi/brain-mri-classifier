import torch
import torch.nn as nn

from src.data import get_loaders
from src.models import build_resnet50


def main():
    print("CUDA (GPU) available:", torch.cuda.is_available())
    loaders, classes = get_loaders("data")
    model = build_resnet50(len(classes))

    total = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {total / 1e6:.1f} M")

    x, y = next(iter(loaders["train"]))
    model.eval()
    with torch.no_grad():
        out = model(x)
    print("Output shape:", out.shape)

    loss = nn.CrossEntropyLoss()(out, y)
    print(f"Initial loss: {loss.item():.3f}  (random guessing on 4 classes = 1.386)")


if __name__ == "__main__":
    main()

    