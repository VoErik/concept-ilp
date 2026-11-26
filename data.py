"""Datasets, loaders and CUB annotation helpers.

Supported datasets:

* ``cub200``: CUB-200-2011, with its attribute, part and bounding-box annotations (used for
  evaluation only); class subsets via `subset_classes`.
* ``clevr_hans``: CLEVR-Hans3 / CLEVR-Hans7 (Stammer et al., 2021), CLEVR scenes whose classes are
  defined by logical rules over objects, with confounders in the training split.
* ``folder``: any dataset stored as ``<root>/<train|test>/<class>/<image>``.
* ``cifar100``.

Images are transformed with the model's timm transforms, which are passed in by the caller.
"""

import difflib
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from torchvision.datasets import CIFAR100

DEFAULT_ROOTS = {
    "cub200": "/home/voigt/data/CUB_200_2011",
    "clevr_hans": "/home/voigt/data/CLEVR-Hans3",
    "folder": None,
    "cifar100": "/home/voigt/data/cifar100",
}

# CUB species that look very different from each other, for showing the method on an easy subset
DISTINCT_CUB = ["Black footed Albatross", "Red winged Blackbird", "Indigo Bunting", "Painted Bunting", "Cardinal",
                "American Goldfinch", "Western Grebe", "Ruby throated Hummingbird", "Blue Jay", "Brown Pelican",
                "Horned Puffin", "Scarlet Tanager", "Pileated Woodpecker"]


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
        """Return ``(image, label)`` for item ``i``."""
        with Image.open(self.paths[i]) as img:
            img = img.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, self.targets[i]


def _keep_classes(paths, targets, names, classes):
    """Restrict ``(paths, targets)`` to ``classes`` (names), relabeled in the given order."""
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
    root = Path(root)
    split = root / ("train" if train else ("test" if (root / "test").exists() else "val"))
    names = sorted(d.name for d in split.iterdir() if d.is_dir())
    suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    files = [(f, k) for k, name in enumerate(names) for f in sorted((split / name).rglob("*"))
             if f.suffix.lower() in suffixes]
    paths, targets, names = _keep_classes([f for f, _ in files], [k for _, k in files], names, classes)
    return ImageList(paths, targets, names, transform)


def clevr_hans_dataset(root, train, transform=None, classes=None):
    """CLEVR-Hans3 / CLEVR-Hans7 as unpacked from the official archives.

    Images are ``<root>/<train|test>/images/CLEVR_Hans_classid_<k>_<index>.png``; the label is the
    ``classid`` in the file name. The training split is confounded, the test split is not (see the
    CLEVR-Hans README); the validation split (confounded like training) is not used.

    Args:
        root (str | Path): The ``CLEVR-Hans3`` or ``CLEVR-Hans7`` folder.
        train (bool): Training split if True, test split otherwise.
        transform (callable, optional): Image transform.
        classes (list[str], optional): Keep only these classes (``"class 0"``, ...), in this order.

    Returns:
        ImageList: The split, with classes named ``"class 0"``, ``"class 1"``, ...
    """
    split = Path(root) / ("train" if train else "test")
    files = sorted((split / "images").glob("*.png")) or sorted(split.rglob("*.png"))
    labels = [int(re.search(r"classid_(\d+)", f.name).group(1)) for f in files]
    names = [f"class {k}" for k in range(max(labels) + 1)]
    paths, targets, names = _keep_classes(files, labels, names, classes)
    return ImageList(paths, targets, names, transform)


class CUB200(Dataset):
    """Caltech-UCSD Birds-200-2011 with the official train/test split.

    Attributes:
        root (Path): Dataset folder (the one containing ``images.txt``).
        ids (list[int]): 1-based CUB image ids, in dataset order. Used to look up annotations.
        paths (list[Path]): Image files, in dataset order.
        targets (list[int]): 0-based class labels, in dataset order.
        classes (list[str]): Readable class names, e.g. ``"Black footed Albatross"``.
        transform (callable | None): Applied to each PIL image.
    """

    def __init__(self, root, train=True, transform=None, classes=None):
        """Read the split and label files.

        Args:
            root (str | Path): Path to the ``CUB_200_2011`` folder.
            train (bool): Load the training split if True, otherwise the test split.
            transform (callable, optional): Image transform, e.g. a timm eval transform.
            classes (list[str], optional): Keep only these classes (readable names, see
                `cub_class_names`), relabeled 0.. in the given order.
        """
        self.root = root = Path(root)
        read = lambda f, cols: pd.read_csv(root / f, sep=r"\s+", names=cols)
        df = (
            read("images.txt", ["id", "path"])
            .merge(read("image_class_labels.txt", ["id", "label"]), on="id")
            .merge(read("train_test_split.txt", ["id", "is_train"]), on="id")
        )
        df = df[df["is_train"] == int(train)]
        names = cub_class_names(root)
        if classes is not None:
            label = {names.index(c) + 1: i for i, c in enumerate(classes)}
            df = df[df["label"].isin(label)].assign(label=lambda d: d["label"].map(label) + 1)
            names = list(classes)
        self.ids = df["id"].tolist()
        self.paths = [root / "images" / p for p in df["path"]]
        self.targets = (df["label"] - 1).tolist()
        self.classes = names
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        """Return ``(image, label)`` for item ``i``; the image is transformed if a transform is set."""
        with Image.open(self.paths[i]) as img:
            img = img.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, self.targets[i]

    def image_sizes(self):
        """Original ``(width, height)`` of every image, in dataset order (reads file headers only)."""
        sizes = []
        for path in self.paths:
            with Image.open(path) as img:
                sizes.append(img.size)
        return sizes


def cub_class_names(root):
    """CUB's 200 readable class names (e.g. ``"Black footed Albatross"``), in label order."""
    df = pd.read_csv(Path(root) / "classes.txt", sep=r"\s+", names=["label", "name"]).sort_values("label")
    return [name.split(".", 1)[-1].replace("_", " ") for name in df["name"]]


def subset_classes(root, names):
    """Resolve a CUB class subset.

    Args:
        root (str | Path): Path to the ``CUB_200_2011`` folder.
        names (list[str]): Group words (last word of the class names, e.g. ``"Gull"``), full class
            names (e.g. ``"Blue Jay"``), or ``"distinct"`` for `DISTINCT_CUB`.

    Returns:
        list[str]: The selected classes, in label order.

    Raises:
        ValueError: If an entry matches no class (with suggestions).
    """
    all_names = cub_class_names(root)
    wanted = [n for name in names for n in (DISTINCT_CUB if name.lower() == "distinct" else [name])]
    selected, lower = set(), {c.lower(): c for c in all_names}
    for name in wanted:
        hits = [c for c in all_names if c.split()[-1].lower() == name.lower()] or [lower.get(name.lower())]
        if hits == [None]:
            close = difflib.get_close_matches(name, all_names, n=3)
            raise ValueError(f"no CUB class or group {name!r}; did you mean {close}?")
        selected.update(hits)
    return [c for c in all_names if c in selected]


def load_cub_attributes(root):
    """Load CUB's 312 per-image attribute annotations (crowd-sourced and noisy).

    Args:
        root (str | Path): Path to the ``CUB_200_2011`` folder.

    Returns:
        tuple[list[str], torch.Tensor]: Attribute names such as ``"has_bill_shape::dagger"``, and a
        ``[n_images, 312]`` 0/1 tensor where row ``id - 1`` belongs to CUB image ``id``.

    Raises:
        FileNotFoundError: If ``attributes.txt`` is in none of the usual places.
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


def load_cub_parts(root):
    """Load CUB's 15 part keypoints per image (beak, crown, left wing, ...).

    Args:
        root (str | Path): Path to the ``CUB_200_2011`` folder.

    Returns:
        tuple[list[str], torch.Tensor]: Part names such as ``"left wing"``, and a
        ``[n_images, 15, 3]`` tensor of ``(x, y, visible)`` in original pixel coordinates, where
        row ``id - 1`` belongs to CUB image ``id``.
    """
    root = Path(root)
    names = [line.split(maxsplit=1)[1] for line in (root / "parts" / "parts.txt").read_text().splitlines()
             if line.strip()]
    rows = np.loadtxt(root / "parts" / "part_locs.txt", ndmin=2)
    locs = torch.zeros(int(rows[:, 0].max()), len(names), 3)
    locs[rows[:, 0].astype(int) - 1, rows[:, 1].astype(int) - 1] = torch.from_numpy(rows[:, 2:5]).float()
    return names, locs


def load_cub_boxes(root):
    """Load CUB's bird bounding boxes.

    Args:
        root (str | Path): Path to the ``CUB_200_2011`` folder.

    Returns:
        torch.Tensor: ``[n_images, 4]`` boxes as ``(x, y, width, height)`` in original pixel
        coordinates, where row ``id - 1`` belongs to CUB image ``id``.
    """
    rows = np.loadtxt(Path(root) / "bounding_boxes.txt", ndmin=2)
    boxes = torch.zeros(int(rows[:, 0].max()), 4)
    boxes[rows[:, 0].astype(int) - 1] = torch.from_numpy(rows[:, 1:5]).float()
    return boxes


def to_crop_coords(points, image_sizes, transform):
    """Map pixel coordinates in the original images to coordinates in the transformed crop.

    Supports the eval transforms timm builds: ``Resize(shorter side)`` followed by ``CenterCrop``.

    Args:
        points (torch.Tensor): ``[N, ..., 2]`` ``(x, y)`` coordinates, one leading row per image.
        image_sizes (list[tuple[int, int]]): Original ``(width, height)`` of each image.
        transform (torchvision.transforms.Compose): The eval transform applied to the images.

    Returns:
        tuple[torch.Tensor, tuple[int, int]]: Coordinates in the crop (same shape as ``points``;
        points outside the crop fall outside ``[0, width) x [0, height)``) and the crop's
        ``(height, width)``.

    Raises:
        ValueError: If the transform has no CenterCrop or a Resize that is not a single int.
    """
    steps = transform.transforms if hasattr(transform, "transforms") else [transform]
    resize = next((t for t in steps if isinstance(t, T.Resize)), None)
    crop = next((t for t in steps if isinstance(t, T.CenterCrop)), None)
    if crop is None or (resize is not None and not isinstance(resize.size, int)
                        and not (isinstance(resize.size, (list, tuple)) and len(resize.size) == 1)):
        raise ValueError(f"Unsupported transform for coordinate mapping: {transform}")
    crop_h, crop_w = crop.size if isinstance(crop.size, (list, tuple)) else (crop.size, crop.size)
    sizes = torch.tensor(image_sizes, dtype=torch.float)  # [N, 2] (w, h)
    if resize is None:
        scale = torch.ones(len(sizes))
    else:
        short = resize.size if isinstance(resize.size, int) else resize.size[0]
        scale = short / sizes.min(1).values
    # torchvision: the longer side becomes int(short * long / short_original)
    new = torch.where(sizes == sizes.min(1, keepdim=True).values, scale[:, None] * sizes,
                      torch.floor(scale[:, None] * sizes))
    offset = torch.round((new - torch.tensor([crop_w, crop_h])) / 2)  # CenterCrop's left/top
    shape = (len(sizes),) + (1,) * (points.dim() - 2) + (2,)
    return points * (new / sizes).view(shape) - offset.view(shape), (crop_h, crop_w)


def build_dataset(name, train, transform, root=None, classes=None):
    """Build a dataset by name.

    Args:
        name (str): ``"cub200"``, ``"clevr_hans"``, ``"folder"`` or ``"cifar100"``.
        train (bool): Training split if True, test split otherwise.
        transform (callable): Image transform.
        root (str | Path, optional): Data folder; defaults to ``DEFAULT_ROOTS[name]``.
        classes (list[str], optional): Keep only these classes (not for CIFAR-100).

    Returns:
        torch.utils.data.Dataset: The dataset. Both expose ``.classes`` and ``.transform``.

    Raises:
        ValueError: For an unknown dataset name, a class subset of CIFAR-100, or ``folder``
            without a root.
    """
    root = root or DEFAULT_ROOTS[name]
    if name == "cub200":
        return CUB200(root, train=train, transform=transform, classes=classes)
    if name == "clevr_hans":
        return clevr_hans_dataset(root, train, transform, classes)
    if name == "folder":
        if root is None:
            raise ValueError("the folder dataset needs --data-root")
        return folder_dataset(root, train, transform, classes)
    if classes is not None:
        raise ValueError("class subsets are not supported for cifar100")
    if name == "cifar100":
        return CIFAR100(root, train=train, transform=transform, download=True)
    raise ValueError(f"Unknown dataset {name!r}, expected one of {list(DEFAULT_ROOTS)}")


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
