"""Training loop.

Quick test on CPU:    python -m src.train --model simple_cnn --epochs 1 --max_batches 3
Real training (GPU):  python -m src.train --model resnet50 --epochs 12 --num_workers 2
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from src.data import get_loaders
from src.models import BUILDERS, build_model


def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def run_epoch(model, loader, criterion, device, optimizer=None, max_batches=None):
    """One pass over a loader. Trains if an optimizer is given, otherwise only evaluates."""
    training = optimizer is not None
    model.train(training)
    total_loss, correct, seen = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for i, (x, y) in enumerate(loader):
            if max_batches and i >= max_batches:
                break
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            seen += x.size(0)
    return total_loss / seen, correct / seen


def save_curves(history, path):
    epochs = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(epochs, [h["train_loss"] for h in history], label="train")
    ax[0].plot(epochs, [h["val_loss"] for h in history], label="val")
    ax[0].set_title("Loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(epochs, [h["train_acc"] for h in history], label="train")
    ax[1].plot(epochs, [h["val_acc"] for h in history], label="val")
    ax[1].set_title("Accuracy"); ax[1].set_xlabel("epoch"); ax[1].legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="resnet50", choices=list(BUILDERS))
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--max_batches", type=int, default=None)
    args = ap.parse_args()
    if args.lr is None:
        args.lr = 1e-3 if args.model == "simple_cnn" else 1e-4

    torch.manual_seed(42)
    device = get_device()
    print("Device:", device, "| Model:", args.model)
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)

    loaders, classes = get_loaders(args.data_dir, args.batch_size, num_workers=args.num_workers)
    model = build_model(args.model, len(classes)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    history, best_val, bad_epochs = [], 0.0, 0
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc = run_epoch(model, loaders["train"], criterion, device, optimizer, args.max_batches)
        va_loss, va_acc = run_epoch(model, loaders["val"], criterion, device, None, args.max_batches)
        scheduler.step()
        history.append(dict(epoch=epoch, train_loss=tr_loss, train_acc=tr_acc,
                            val_loss=va_loss, val_acc=va_acc))
        print(f"Epoch {epoch:02d}/{args.epochs} | train loss {tr_loss:.4f} acc {tr_acc:.4f} "
              f"| val loss {va_loss:.4f} acc {va_acc:.4f} | {time.time() - t0:.0f}s")

        if va_acc > best_val:
            best_val, bad_epochs = va_acc, 0
            if not args.max_batches:  # don't save a model during quick tests
                torch.save({"model": args.model, "classes": classes, "state_dict": model.state_dict()},
                           out_dir / f"{args.model}.pt")
                print("  -> best so far, checkpoint saved")
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print("Early stopping: validation accuracy stopped improving.")
                break

    minutes = (time.time() - start) / 60
    if not args.max_batches:
        (out_dir / f"train_time_{args.model}.json").write_text(json.dumps({"minutes": minutes}))
        (out_dir / f"history_{args.model}.json").write_text(json.dumps(history, indent=2))
        save_curves(history, out_dir / f"training_curves_{args.model}.png")
    print(f"Done in {minutes:.1f} min. Best val accuracy: {best_val:.4f}")


if __name__ == "__main__":
    main()