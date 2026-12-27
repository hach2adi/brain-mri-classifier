"""Look for test images that are (nearly) identical to a training image."""
from pathlib import Path

import numpy as np
from PIL import Image


def load(folder):
    paths, vectors = [], []
    for p in sorted(Path(folder).glob("*/*")):
        v = np.asarray(Image.open(p).convert("L").resize((32, 32)), dtype=np.float32).ravel()
        v -= v.mean()
        paths.append(p)
        vectors.append(v / (np.linalg.norm(v) + 1e-8))
    return paths, np.stack(vectors)


train_paths, train = load("data/Training")
test_paths, test = load("data/Testing")
best = (test @ train.T).max(axis=1)   # closest training image for each test image

for limit in (0.9999, 0.999, 0.99):
    n = int((best >= limit).sum())
    print(f"similarity >= {limit}: {n} of {len(test_paths)} test images ({n / len(test_paths):.1%})")