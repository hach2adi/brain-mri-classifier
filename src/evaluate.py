"""Phase 5: evaluate the trained model on the untouched TEST set.

Run from the project root:  python -m src.evaluate
Needs: outputs/resnet50.pt (downloaded from Colab) and data/Testing/
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from src.data import get_loaders
from src.models import build_resnet50


@torch.no_grad()
def predict_all(model, loader, device):
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        ps.append(model(x.to(device)).argmax(1).cpu())
        ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path("outputs")

    ckpt = torch.load(out_dir / "resnet50.pt", map_location=device)
    classes = ckpt["classes"]
    model = build_resnet50(len(classes), pretrained=False).to(device)
    model.load_state_dict(ckpt["state_dict"])

    loaders, _ = get_loaders("data")
    print(f"Evaluating on {len(loaders['test'].dataset)} test images (device: {device})...")
    y_true, y_pred = predict_all(model, loaders["test"], device)

    acc = float((y_true == y_pred).mean())
    f1 = float(f1_score(y_true, y_pred, average="macro"))
    print(f"\nTest accuracy: {acc:.4f}")
    print(f"Macro F1:      {f1:.4f}\n")
    print(classification_report(y_true, y_pred, target_names=classes, digits=4))

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5.5, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("ResNet50 - confusion matrix (test set)")
    plt.tight_layout()
    plt.savefig(out_dir / "confusion_matrix.png", dpi=150)

    (out_dir / "test_results.json").write_text(json.dumps(
        {"test_accuracy": acc, "macro_f1": f1, "errors": int((y_true != y_pred).sum()),
         "total": int(len(y_true))}, indent=2))
    print("Saved: outputs/confusion_matrix.png and outputs/test_results.json")


if __name__ == "__main__":
    main()

    