"""Dataset registry, generic datasets and loaders.

Datasets are registered by name with `register_dataset`: a builder, a default folder and, if the
default timm transforms do not fit, a transform builder. This module registers the generic ones:

* ``folder``: any dataset stored as ``<root>/<train|test>/<class>/<image>``.
* ``cifar100``.

Dataset-specific code lives in its own module, which registers its datasets when imported:
`cub` (``cub200``) and `clevr` (``clevr_hans``).
"""

from pathlib import Path
from typing import Callable, NamedTuple

from PIL import Image
from timm.data import create_transform
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import CIFAR100


class DatasetSpec(NamedTuple):
    """How to build a registered dataset (see `register_dataset`)."""
    build: Callable
    root: str | None = None
    transforms: Callable | None = None


DATASETS = {}  # name -> DatasetSpec


def register_dataset(name, build, root=None, transforms=None):
    """Register a dataset under ``name``.

    Args:
        name (str): Dataset name, as used on the command line.
        build (callable): ``build(root, train, transform, classes)`` returns the split as a
            dataset with ``.classes`` (names) and ``.transform``; ``classes`` (a list of names or
            None) keeps only those classes, relabeled in the given order.
        root (str, optional): Default data folder.
        transforms (callable, optional): ``transforms(cfg)`` returns ``(train_transform,
            eval_transform)`` from a timm data config; defaults to timm's transforms.
    """
    DATASETS[name] = DatasetSpec(build, root, transforms)


class ImageList(Dataset):
    """Images given as a list of files with labels.

    Attributes:
        paths (list[Path]): Image files.
        targets (list[int]): 0-based labels.
        classes (list[str]): Class names.
        transform (callable | None): Applied to each PIL image.
    """

    def __init__(self, paths, targets, classes, transform=None):
        """Store the file list.

        Args:
            paths (list[Path]): Image files.
            targets (list[int]): 0-based labels, one per file.
            classes (list[str]): Class names.
            transform (callable, optional): Image transform.
        """
        self.paths, self.targets, self.classes, self.transform = list(paths), list(targets), list(classes), transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        """Return ``(image, label)`` for item ``i``; the image is transformed if a transform is set."""
        with Image.open(self.paths[i]) as img:
            img = img.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, self.targets[i]


def keep_classes(paths, targets, names, classes):
    """Restrict ``(paths, targets)`` to ``classes`` (names), relabeled in the given order.

    Returns:
        tuple[list, list[int], list[str]]: Kept paths, their new labels and the class names
        (unchanged if ``classes`` is None).
    """
    if classes is None:
        return paths, targets, names
    label = {names.index(c): i for i, c in enumerate(classes)}
    kept = [(p, label[t]) for p, t in zip(paths, targets) if t in label]
    return [p for p, _ in kept], [t for _, t in kept], list(classes)


def folder_dataset(root, train, transform=None, classes=None):
    """A dataset stored as ``<root>/<train|test>/<class>/<image>`` (``val`` if there is no ``test``).

    Args:
        root (str | Path): Dataset folder.
        train (bool): Training split if True, test split otherwise.
        transform (callable, optional): Image transform.
        classes (list[str], optional): Keep only these classes (folder names), in this order.

    Returns:
        ImageList: The split.
    """
    if root is None:
        raise ValueError("the folder dataset needs --data-root")
    root = Path(root)
    split = root / ("train" if train else ("test" if (root / "test").exists() else "val"))
    names = sorted(d.name for d in split.iterdir() if d.is_dir())
    suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    files = [(f, k) for k, name in enumerate(names) for f in sorted((split / name).rglob("*"))
             if f.suffix.lower() in suffixes]
    paths, targets, names = keep_classes([f for f, _ in files], [k for _, k in files], names, classes)
    return ImageList(paths, targets, names, transform)


def cifar100_dataset(root, train, transform=None, classes=None):
    """CIFAR-100 (downloaded to ``root`` if missing); class subsets are not supported."""
    if classes is not None:
        raise ValueError("class subsets are not supported for cifar100")
    return CIFAR100(root, train=train, transform=transform, download=True)


register_dataset("folder", folder_dataset)
register_dataset("cifar100", cifar100_dataset, "/home/voigt/data/cifar100")


def build_dataset(name, train, transform, root=None, classes=None):
    """Build a registered dataset by name.

    Args:
        name (str): Registered name, see `DATASETS`.
        train (bool): Training split if True, test split otherwise.
        transform (callable): Image transform.
        root (str | Path, optional): Data folder; defaults to the registered one.
        classes (list[str], optional): Keep only these classes.

    Returns:
        torch.utils.data.Dataset: The split; it exposes ``.classes`` and ``.transform``.
    """
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset {name!r}, expected one of {list(DATASETS)}")
    spec = DATASETS[name]
    return spec.build(root or spec.root, train, transform, classes)


def make_transforms(name, cfg):
    """``(train_transform, eval_transform)`` for a dataset, from a timm data config.

    timm's defaults (augmentation for training, resize and center crop for evaluation) unless the
    dataset registered its own.
    """
    spec = DATASETS[name]
    if spec.transforms is not None:
        return spec.transforms(cfg)
    return create_transform(**cfg, is_training=True), create_transform(**cfg)


def make_loaders(name, train_transform, eval_transform, batch_size=64, num_workers=4, root=None, classes=None):
    """Build the training and test loaders.

    Args:
        name (str): Dataset name, see `build_dataset`.
        train_transform (callable): Transform for training images (with augmentation).
        eval_transform (callable): Transform for test images.
        batch_size (int): Batch size of both loaders.
        num_workers (int): Loader worker processes.
        root (str | Path, optional): Data folder.
        classes (list[str], optional): Keep only these classes.

    Returns:
        tuple[DataLoader, DataLoader]: ``(train_loader, test_loader)``; the training loader
        shuffles and drops the last incomplete batch, the test loader keeps dataset order.
    """
    train_ds = build_dataset(name, True, train_transform, root, classes)
    test_ds = build_dataset(name, False, eval_transform, root, classes)
    kwargs = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=True)
    return (
        DataLoader(train_ds, shuffle=True, drop_last=True, **kwargs),
        DataLoader(test_ds, shuffle=False, **kwargs),
    )
