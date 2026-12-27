"""Can we miss fewer gliomas? Choose the method on validation, then test only that one."""
import torch
import torch.nn as nn
from torchvision import transforms as T

from check_duplicates import load
from src.data import MEAN, STD, get_loaders
from src.evaluate import predict_all
from src.models import build_model
from src.train import run_epoch

strong = T.Compose([
    T.Resize((224, 224)), T.RandomHorizontalFlip(),
    T.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.85, 1.15)),
    T.ColorJitter(brightness=0.4, contrast=0.4), T.GaussianBlur(3),
    T.ToTensor(), T.Normalize(MEAN, STD)])

device = "cuda" if torch.cuda.is_available() else "cpu"
results = {}
for variant in ("baseline", "weighted", "strong_aug"):
    torch.manual_seed(42)
    loaders, classes = get_loaders("data", num_workers=2)
    g = classes.index("glioma")
    if variant == "strong_aug":
        loaders["train"].dataset.dataset.transform = strong
    weight = torch.ones(len(classes))
    if variant == "weighted":
        weight[g] = 2.0
    model = build_model("efficientnet_b0", len(classes)).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=weight.to(device))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=12)
    best = 0.0
    for epoch in range(12):
        run_epoch(model, loaders["train"], loss_fn, device, opt)
        _, acc = run_epoch(model, loaders["val"], loss_fn, device)
        sched.step()
        if acc > best:
            best = acc
            torch.save(model.state_dict(), f"outputs/glioma_{variant}.pt")
    model.load_state_dict(torch.load(f"outputs/glioma_{variant}.pt"))
    y, p = predict_all(model, loaders["val"], device)
    results[variant] = ((p[y == g] == g).mean(), (p == y).mean(), model, loaders)
    print(f"VALIDATION {variant:10} glioma recall {results[variant][0]:.4f} | acc {results[variant][1]:.4f}")

chosen = max(results, key=lambda v: results[v][:2])
train_paths, train = load("data/Training")
test_paths, test = load("data/Testing")
clean = (test @ train.T).max(axis=1) < 0.99
for variant in dict.fromkeys(["baseline", chosen]):
    _, _, model, loaders = results[variant]
    y, p = predict_all(model, loaders["test"], device)
    g_mask = y == loaders["test"].dataset.class_to_idx["glioma"]
    g = loaders["test"].dataset.class_to_idx["glioma"]
    print(f"TEST {variant:10} glioma recall {(p[g_mask] == g).mean():.4f} "
          f"| acc {(p == y).mean():.4f} | clean acc {(p[clean] == y[clean]).mean():.4f}")
print("Chosen on validation:", chosen)