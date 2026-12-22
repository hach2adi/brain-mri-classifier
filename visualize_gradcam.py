"""Phase 6: Grad-CAM - see WHERE the model looks.
Run from the project root:  python visualize_gradcam.py
Makes outputs/gradcam_examples.png with 3 rows:
  glioma correctly found / glioma MISSED by the model / meningioma correctly found
"""
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torchvision import datasets

from src.data import get_transforms
from src.gradcam import GradCAM, overlay
from src.models import build_resnet50

N = 4  # examples per row


def main():
    ckpt = torch.load("outputs/resnet50.pt", map_location="cpu")
    classes = ckpt["classes"]
    model = build_resnet50(len(classes), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    cam = GradCAM(model, model.layer4[-1])  # last convolutional block of ResNet50

    _, eval_tf = get_transforms()
    ds = datasets.ImageFolder("data/Testing", transform=eval_tf)

    def indices(cls):
        idx = [i for i, (_, t) in enumerate(ds.samples) if t == ds.class_to_idx[cls]]
        random.Random(0).shuffle(idx)  # random but reproducible examples
        return idx

    def explain(i):
        x, true = ds[i]
        heat, pred, probs = cam(x.unsqueeze(0))
        raw = ds.loader(ds.samples[i][0])  # original image as PIL
        return overlay(raw, heat), true, pred, float(probs[pred])

    rows = {"glioma - CORRECT": [], "glioma - MISSED": [], "meningioma - CORRECT": []}
    for i in indices("glioma"):
        if all(len(rows[k]) >= N for k in ["glioma - CORRECT", "glioma - MISSED"]):
            break
        res = explain(i)
        key = "glioma - CORRECT" if res[1] == res[2] else "glioma - MISSED"
        if len(rows[key]) < N:
            rows[key].append(res)
    for i in indices("meningioma"):
        if len(rows["meningioma - CORRECT"]) >= N:
            break
        res = explain(i)
        if res[1] == res[2]:
            rows["meningioma - CORRECT"].append(res)

    fig, axes = plt.subplots(len(rows), N, figsize=(3 * N, 3.3 * len(rows)))
    for r, (name, items) in enumerate(rows.items()):
        for c in range(N):
            ax = axes[r][c]
            ax.axis("off")
            if c < len(items):
                img, true, pred, conf = items[c]
                ax.imshow(img)
                ax.set_title(f"[{name}]\ntrue: {classes[true]} | pred: {classes[pred]} ({conf * 100:.0f}%)",
                             fontsize=8)
    plt.tight_layout()
    plt.savefig("outputs/gradcam_examples.png", dpi=150)
    print("Saved outputs/gradcam_examples.png")


if __name__ == "__main__":
    main()
