from pathlib import Path

import pandas as pd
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
        root = Path(root)
        read = lambda f, cols: pd.read_csv(root / f, sep=r"\s+", names=cols)
        df = (
            read("images.txt", ["id", "path"])
            .merge(read("image_class_labels.txt", ["id", "label"]), on="id")
            .merge(read("train_test_split.txt", ["id", "is_train"]), on="id")
        )
        df = df[df["is_train"] == int(train)]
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
