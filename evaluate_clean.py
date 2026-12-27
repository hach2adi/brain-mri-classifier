"""Compare test scores with and without near-duplicates of training images."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import f1_score, recall_score

from check_duplicates import load
from src.data import get_loaders
from src.evaluate import predict_all
from src.models import BUILDERS, build_model
import torch

train_paths, train = load("data/Training")
test_paths, test = load("data/Testing")
sim = test @ train.T
clean = sim.max(axis=1) < 0.99

# save 5 suspicious pairs to check them by eye
dup = np.where(~clean)[0]
pick = np.random.default_rng(0).choice(dup, 5, replace=False)
fig, ax = plt.subplots(2, 5, figsize=(12, 5))
for c, i in enumerate(pick):
    for r, p in enumerate([test_paths[i], train_paths[sim[i].argmax()]]):
        ax[r, c].imshow(Image.open(p).convert("L"), cmap="gray")
        ax[r, c].set_title(("test: " if r == 0 else "train: ") + p.parent.name, fontsize=8)
        ax[r, c].axis("off")
plt.tight_layout()
plt.savefig("outputs/duplicate_pairs.png", dpi=150)

loaders, classes = get_loaders("data")
# make sure both file lists are in the same order
assert [p.name for p in test_paths] == [__import__("pathlib").Path(s).name
                                        for s, _ in loaders["test"].dataset.samples]
glioma = classes.index("glioma")
print(f"Clean test images: {clean.sum()}, per class:",
      {c: int(sum(clean[i] and p.parent.name == c for i, p in enumerate(test_paths))) for c in classes})

for name in BUILDERS:
    ckpt = torch.load(f"outputs/{name}.pt", map_location="cpu")
    model = build_model(name, len(classes), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    y, p = predict_all(model, loaders["test"], "cpu")
    for label, m in (("all  ", np.ones_like(clean)), ("clean", clean)):
        print(f"{name:16} {label} acc {np.mean(y[m] == p[m]):.4f} "
              f"| F1 {f1_score(y[m], p[m], average='macro'):.4f} "
              f"| glioma recall {recall_score(y[m], p[m], labels=[glioma], average='macro'):.4f}")