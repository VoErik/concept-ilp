"""Datasets: a registry of image datasets, their splits, and loaders built with the toolbox.

A dataset is registered by name (`register_dataset`) with a builder that returns an `ImageSplit`
(a `toolbox.data.FileListSource`: image files, labels, class names), a default folder and, if the
model's timm transforms do not fit, its own transforms. This module registers ``folder`` (any
``<root>/<train|test>/<class>/<image>`` layout); `cub` and `clevr` register theirs when imported.

`load_data` bundles a dataset's splits with the classifier's transforms (`Data`), which builds
toolbox loaders (batches are dicts with ``image``, ``label`` and ``path``) and eval views
(``view[i] -> (image, label)``) for plots and single images.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, NamedTuple

import torch
from toolbox.data import FileListSource, ImageFolderSource, map_field
from toolbox.registry import Registry
from toolbox.torch.data import make_loader


class ImageSplit(FileListSource):
    """One split of an image dataset: files, labels and class names.

    Records are ``{"image": PIL image, "label": int, "path": str}``.

    Attributes:
        paths (list[Path]): Image files.
        labels (list[int]): 0-based labels.
        classes (list[str]): Class names.
        root (Path | None): The dataset folder (for annotations).
        ids (list | None): Dataset-specific ids of the images (e.g. CUB image ids), in order.
    """

    def __init__(self, paths, labels, classes, root=None, ids=None):
        super().__init__(paths, labels)
        self.classes = list(classes)
        self.root = Path(root) if root is not None else None
        self.ids = list(ids) if ids is not None else None

    def select(self, classes):
        """The images of ``classes`` (names) only, relabeled 0.. in the given order."""
        label = {self.classes.index(c): i for i, c in enumerate(classes)}
        keep = [j for j, y in enumerate(self.labels) if y in label]
        return ImageSplit([self.paths[j] for j in keep], [label[self.labels[j]] for j in keep], classes,
                          self.root, [self.ids[j] for j in keep] if self.ids is not None else None)


class DatasetSpec(NamedTuple):
    """How to build a registered dataset (see `register_dataset`)."""
    build: Callable
    root: str | None = None
    transforms: Callable | None = None


DATASETS = Registry("datasets")  # name -> DatasetSpec


def register_dataset(name, build, root=None, transforms=None):
    """Register a dataset under ``name``.

    Args:
        name (str): Dataset name, as used in the configs.
        build (callable): ``build(root, train)`` returns the split as an `ImageSplit`.
        root (str, optional): Default data folder.
        transforms (callable, optional): ``transforms(cfg)`` returns ``(train_transform,
            eval_transform)`` from a timm data config; defaults to the model's timm transforms.
    """
    DATASETS.add(name, DatasetSpec(build, root, transforms))


def folder_dataset(root, train):
    """A dataset stored as ``<root>/<train|test>/<class>/<image>`` (``val`` if there is no ``test``)."""
    if root is None:
        raise ValueError("the folder dataset needs data_root")
    root = Path(root)
    source = ImageFolderSource(root / ("train" if train else ("test" if (root / "test").exists() else "val")))
    return ImageSplit(source.paths, source.labels, source.classes, root)


register_dataset("folder", folder_dataset)


class EvalView:
    """A split with the eval transform, indexed like a torch dataset: ``view[i] -> (image, label)``.

    Attributes:
        split (ImageSplit): The split.
        transform (callable): The eval transform.
        classes (list[str]): Class names.
        targets (list[int]): Labels, in dataset order.
    """

    def __init__(self, split, transform):
        self.split, self.transform = split, transform
        self.classes, self.targets = split.classes, split.labels

    def __len__(self):
        return len(self.split)

    def __getitem__(self, i):
        record = self.split[i]
        return self.transform(record["image"]), record["label"]


@dataclass
class Data:
    """A dataset's splits with the classifier's transforms.

    Attributes:
        name (str): Registered dataset name.
        train (ImageSplit): Training split.
        test (ImageSplit): Test split.
        train_transform (callable): Transform with augmentation (the eval transform if the dataset
            has none, e.g. CLEVR-Hans).
        eval_transform (callable): Transform for evaluation.
        mean (tuple[float, ...]): Normalization mean (for plots).
        std (tuple[float, ...]): Normalization std.
        batch_size (int): Images per batch.
        num_workers (int): Loader worker processes.
    """

    name: str
    train: ImageSplit
    test: ImageSplit
    train_transform: Callable
    eval_transform: Callable
    mean: tuple
    std: tuple
    batch_size: int = 64
    num_workers: int = 4

    @property
    def classes(self):
        """Class names."""
        return self.test.classes

    @property
    def augmented(self):
        """Whether training images are augmented (otherwise augmented views would repeat them)."""
        return self.train_transform is not self.eval_transform

    def loader(self, split="test", augment=False, shuffle=False, drop_last=False, seed=0):
        """A toolbox loader over a split; batches are dicts with ``image``, ``label`` and ``path``.

        Args:
            split (str): ``"train"`` or ``"test"``.
            augment (bool): Use the training transform (augmentation); else the eval transform.
            shuffle (bool): Shuffle (seeded by ``seed``); unshuffled loaders keep dataset order.
            drop_last (bool): Drop the last incomplete batch.
            seed (int): Seed of the order and of the workers' augmentation.
        """
        tf = self.train_transform if augment else self.eval_transform
        return make_loader(getattr(self, split), self.batch_size, shuffle=shuffle, drop_last=drop_last, seed=seed,
                           num_workers=self.num_workers, transform=map_field("image", tf))

    def view(self, split="test"):
        """The split with the eval transform, ``view[i] -> (image, label)`` (see `EvalView`)."""
        return EvalView(getattr(self, split), self.eval_transform)

    def images(self, split, indices):
        """``[n, 3, H, W]`` eval-transformed images of a split."""
        view = self.view(split)
        return torch.stack([view[int(i)][0] for i in indices])


def build_split(name, train, root=None, classes=None):
    """Build a split of a registered dataset, optionally restricted to ``classes`` (names, in this order)."""
    spec = DATASETS.get(name)
    split = spec.build(root or spec.root, train)
    return split.select(classes) if classes else split


def load_data(name, model, root=None, classes=None, batch_size=64, num_workers=4):
    """A registered dataset with a model's transforms.

    Args:
        name (str): Registered dataset name.
        model (toolbox.torch.models.VisionModel): The classifier; its timm data config gives the
            transforms (unless the dataset registered its own) and the normalization.
        root (str, optional): Data folder; defaults to the registered one.
        classes (list[str], optional): Keep only these classes.
        batch_size (int): Images per batch.
        num_workers (int): Loader worker processes.

    Returns:
        Data: Both splits with their transforms.
    """
    cfg = model.data_config()
    spec = DATASETS.get(name)
    if spec.transforms is not None:
        train_tf, eval_tf = spec.transforms(cfg)
    else:
        train_tf, eval_tf = model.get_transform(is_training=True), model.get_transform()
    return Data(name, build_split(name, True, root, classes), build_split(name, False, root, classes), train_tf,
                eval_tf, tuple(cfg["mean"]), tuple(cfg["std"]), batch_size, num_workers)
