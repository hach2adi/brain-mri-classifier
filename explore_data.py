import random
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image

DATA = Path("data")
OUT = Path("outputs")
OUT.mkdir(exist_ok=True)
EXTS = {".jpg", ".jpeg", ".png"}
random.seed(42)


def list_images(folder):
    return [p for p in folder.rglob("*") if p.suffix.lower() in EXTS]


# 1) How many images per class and per split?
counts = {}
for split in ["Training", "Testing"]:
    print(f"\n== {split} ==")
    for cls_dir in sorted((DATA / split).iterdir()):
        if cls_dir.is_dir():
            n = len(list_images(cls_dir))
            counts[(split, cls_dir.name)] = n
            print(f"{cls_dir.name:12s} {n:5d}")

classes = sorted({c for _, c in counts})

# 2) Are all images the same size / color mode?
all_imgs = list_images(DATA / "Training")
sample = random.sample(all_imgs, min(300, len(all_imgs)))
sizes = Counter(Image.open(p).size for p in sample)
modes = Counter(Image.open(p).mode for p in sample)
print("\nMost common image sizes (w, h):", sizes.most_common(5))
print("Color modes:", dict(modes))

# 3) Class distribution chart
fig, ax = plt.subplots(figsize=(6, 3.5))
width = 0.4
for i, split in enumerate(["Training", "Testing"]):
    ax.bar([x + i * width for x in range(len(classes))],
           [counts.get((split, c), 0) for c in classes], width, label=split)
ax.set_xticks([x + width / 2 for x in range(len(classes))])
ax.set_xticklabels(classes)
ax.set_ylabel("Images")
ax.legend()
plt.tight_layout()
plt.savefig(OUT / "class_distribution.png", dpi=150)
plt.close()

# 4) Grid of sample images: one row per class
n_cols = 4
fig, axes = plt.subplots(len(classes), n_cols, figsize=(2.5 * n_cols, 2.5 * len(classes)))
for r, cls in enumerate(classes):
    imgs = random.sample(list_images(DATA / "Training" / cls), n_cols)
    for c, p in enumerate(imgs):
        axes[r][c].imshow(Image.open(p).convert("L"), cmap="gray")
        axes[r][c].axis("off")
        if c == 0:
            axes[r][c].set_title(cls, loc="left", fontsize=11)
plt.tight_layout()
plt.savefig(OUT / "samples.png", dpi=150)
plt.close()

print("\nSaved: outputs/class_distribution.png and outputs/samples.png")