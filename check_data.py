import matplotlib.pyplot as plt
import torch

from src.data import get_loaders, MEAN, STD


def main():
    loaders, classes = get_loaders("data")
    print("Classes:", classes)
    for name, loader in loaders.items():
        print(f"{name:5s}: {len(loader.dataset)} images, {len(loader)} batches")

    x, y = next(iter(loaders["train"]))
    print("Batch images shape:", x.shape)
    print("Batch labels:", y[:8].tolist())

    mean = torch.tensor(MEAN).view(3, 1, 1)
    std = torch.tensor(STD).view(3, 1, 1)
    fig, axes = plt.subplots(2, 4, figsize=(10, 5))
    for ax, img, label in zip(axes.flat, x[:8], y[:8]):
        ax.imshow((img * std + mean).clamp(0, 1).permute(1, 2, 0))
        ax.set_title(classes[label])
        ax.axis("off")
    plt.tight_layout()
    plt.savefig("outputs/augmented_batch.png", dpi=150)
    print("Saved outputs/augmented_batch.png")


if __name__ == "__main__":
    main()