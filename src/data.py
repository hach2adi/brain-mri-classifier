from pathlib import Path


import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

IMG_SIZE = 224
MEAN = [0.485, 0.456, 0.406]   # ImageNet statistics, because we'll use
STD = [0.229, 0.224, 0.225]    # a network pretrained on ImageNet

def get_transforms():
    train_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    return train_tf, eval_tf

def get_loaders(data_dir="data", batch_size=32, val_split=0.15, num_workers=0, seed=42):
    data_dir = Path(data_dir)
    train_tf, eval_tf = get_transforms()

    full_train = datasets.ImageFolder(data_dir / "Training", transform=train_tf)
    full_val = datasets.ImageFolder(data_dir / "Training", transform=eval_tf)
    test_ds = datasets.ImageFolder(data_dir / "Testing", transform=eval_tf)

    n = len(full_train)
    n_val = int(n * val_split)
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(n, generator=g).tolist()
    train_ds = Subset(full_train, idx[n_val:])
    val_ds = Subset(full_val, idx[:n_val])

    loaders = {
        "train": DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers),
        "val": DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers),
        "test": DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers),
    }
    return loaders, full_train.classes

