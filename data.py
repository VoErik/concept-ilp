from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import CIFAR100

DEFAULT_ROOTS = {
    "cub200": "/home/voigt/data/CUB_200_2011",
    "cifar100": "/home/voigt/data/cifar100",
}


class CUB200(Dataset):
    """Caltech-UCSD Birds-200-2011 with the official train/test split and 0-indexed labels."""

    def __init__(self, root, train=True, transform=None):
        self.root = root = Path(root)
        read = lambda f, cols: pd.read_csv(root / f, sep=r"\s+", names=cols)
        df = (
            read("images.txt", ["id", "path"])
            .merge(read("image_class_labels.txt", ["id", "label"]), on="id")
            .merge(read("train_test_split.txt", ["id", "is_train"]), on="id")
        )
        df = df[df["is_train"] == int(train)]
        self.ids = df["id"].tolist()  # 1-based CUB image ids, e.g. for load_cub_attributes
        self.paths = [root / "images" / p for p in df["path"]]
        self.targets = (df["label"] - 1).tolist()
        self.classes = [
            name.split(".", 1)[-1].replace("_", " ")
            for name in read("classes.txt", ["label", "name"]).sort_values("label")["name"]
        ]
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as img:
            img = img.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, self.targets[i]


def load_cub_attributes(root):
    """CUB's 312 per-image attribute annotations (crowd-sourced, noisy).

    Returns (names, labels) where labels[id - 1] is the 0/1 attribute vector of image `id`.
    """
    root = Path(root)
    # attributes.txt ships next to the CUB_200_2011 folder in the official archive
    candidates = [root / "attributes.txt", root / "attributes" / "attributes.txt", root.parent / "attributes.txt"]
    names_file = next((p for p in candidates if p.exists()), None)
    if names_file is None:
        raise FileNotFoundError(f"attributes.txt not found in any of {candidates}")
    names = [line.split(maxsplit=1)[1] for line in names_file.read_text().splitlines() if line.strip()]

    # Parsed by hand: a few lines in this file have extra columns, which pandas rejects.
    with open(root / "attributes" / "image_attribute_labels.txt") as f:
        rows = np.array([line.split()[:3] for line in f if line.strip()], dtype=np.int64)
    labels = torch.zeros(rows[:, 0].max(), len(names))
    labels[rows[:, 0] - 1, rows[:, 1] - 1] = torch.from_numpy(rows[:, 2]).float()
    return names, labels


def build_dataset(name, train, transform, root=None):
    root = root or DEFAULT_ROOTS[name]
    if name == "cub200":
        return CUB200(root, train=train, transform=transform)
    if name == "cifar100":
        return CIFAR100(root, train=train, transform=transform, download=True)
    raise ValueError(f"Unknown dataset {name!r}, expected one of {list(DEFAULT_ROOTS)}")


def make_loaders(name, train_transform, eval_transform, batch_size=64, num_workers=4, root=None):
    """Return (train_loader, test_loader). Images are transformed by the model's timm transforms."""
    train_ds = build_dataset(name, True, train_transform, root)
    test_ds = build_dataset(name, False, eval_transform, root)
    kwargs = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=True)
    return (
        DataLoader(train_ds, shuffle=True, drop_last=True, **kwargs),
        DataLoader(test_ds, shuffle=False, **kwargs),
    )
