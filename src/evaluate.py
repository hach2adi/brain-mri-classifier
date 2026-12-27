"""Evaluate a trained model on the untouched TEST set.

Run from the project root:  python -m src.evaluate --model resnet50
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from src.data import get_loaders
from src.models import BUILDERS, build_model


@torch.no_grad()
def predict_all(model, loader, device):
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        ps.append(model(x.to(device)).argmax(1).cpu())
        ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="resnet50", choices=list(BUILDERS))
    name = ap.parse_args().model

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path("outputs")

    ckpt = torch.load(out_dir / f"{name}.pt", map_location=device)
    classes = ckpt["classes"]
    model = build_model(name, len(classes), pretrained=False).to(device)
    model.load_state_dict(ckpt["state_dict"])

    loaders, _ = get_loaders("data")
    print(f"Evaluating {name} on {len(loaders['test'].dataset)} test images (device: {device})...")
    y_true, y_pred = predict_all(model, loaders["test"], device)

    acc = float((y_true == y_pred).mean())
    f1 = float(f1_score(y_true, y_pred, average="macro"))
    glioma = classes.index("glioma")
    glioma_recall = float((y_pred[y_true == glioma] == glioma).mean())
    params = sum(p.numel() for p in model.parameters()) / 1e6

    print(f"\nTest accuracy: {acc:.4f}")
    print(f"Macro F1:      {f1:.4f}\n")
    print(classification_report(y_true, y_pred, target_names=classes, digits=4))

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5.5, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(f"{name} - confusion matrix (test set)")
    plt.tight_layout()
    plt.savefig(out_dir / f"confusion_matrix_{name}.png", dpi=150)

    (out_dir / f"test_results_{name}.json").write_text(json.dumps(
        {"test_accuracy": acc, "macro_f1": f1, "errors": int((y_true != y_pred).sum()),
         "total": int(len(y_true)), "glioma_recall": glioma_recall, "params_m": params}, indent=2))
    print(f"Saved results for {name} in outputs/")


if __name__ == "__main__":
    main()