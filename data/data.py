from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple, Type, Union

import torch
from torch.utils.data import DataLoader, Dataset, Subset

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class UnknownDatasetException(Exception):
    pass


@dataclass(frozen=True)
class DatasetSpec:
    dataset_cls: Type[Dataset]
    default_root: Path
    has_val: bool = True
    default_train_transform: Optional[Callable[..., Callable]] = None
    default_eval_transform: Optional[Callable[..., Callable]] = None


DATASET_REGISTRY: Dict[str, DatasetSpec] = {}


def register_dataset(name: str, spec: DatasetSpec) -> None:
    DATASET_REGISTRY[name.lower()] = spec


def resolve_dataset_spec(name_or_path: Union[str, Path]) -> Tuple[DatasetSpec, Path]:
    key = str(name_or_path).lower()
    if key in DATASET_REGISTRY:
        spec = DATASET_REGISTRY[key]
        return spec, spec.default_root

    raise UnknownDatasetException(f"Unknown dataset name or path: {name_or_path!r}")


def build_dataset(
    name_or_path: Union[str, Path],
    root: Optional[Union[str, Path]] = None,
    **dataset_kwargs: Any,
) -> Dataset:
    spec, default_root = resolve_dataset_spec(name_or_path)
    resolved_root = Path(root) if root is not None else default_root
    return spec.dataset_cls(root=resolved_root, **dataset_kwargs)


def get_class_names(dataset: Dataset) -> Optional[list[str]]:
    """Return the class names of a dataset, looking through any `Subset` wrappers."""
    while isinstance(dataset, Subset):
        dataset = dataset.dataset
    classes = getattr(dataset, "classes", None)
    return list(classes) if classes is not None else None


def _make_loader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )


def _split_train_val_indices(
    n_samples: int,
    val_fraction: float,
    seed: int,
) -> Tuple[list[int], list[int]]:
    n_val = int(round(n_samples * val_fraction))
    if not (0 < n_val < n_samples):
        raise ValueError(f"Invalid val_fraction={val_fraction} for {n_samples} samples.")
    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n_samples, generator=generator).tolist()
    return perm[n_val:], perm[:n_val]


def make_loaders(
    name_or_path: Union[str, Path],
    batch_size: int = 32,
    num_workers: int = 4,
    root: Optional[Union[str, Path]] = None,
    train_transform: Optional[Callable] = None,
    eval_transform: Optional[Callable] = None,
    val_fraction: float = 0.1,
    seed: int = 42,
    pin_memory: bool = True,
    **dataset_kwargs: Any,
) -> Union[Tuple[DataLoader, DataLoader, DataLoader], Tuple[DataLoader, DataLoader]]:
    spec, default_root = resolve_dataset_spec(name_or_path)
    resolved_root = Path(root) if root is not None else default_root

    effective_train_tf = (
        train_transform
        if train_transform is not None
        else (spec.default_train_transform() if spec.default_train_transform else None)
    )
    effective_eval_tf = (
        eval_transform
        if eval_transform is not None
        else (spec.default_eval_transform() if spec.default_eval_transform else None)
    )

    test_ds = spec.dataset_cls(
        root=resolved_root,
        split="test",
        transform=effective_eval_tf,
        **dataset_kwargs,
    )
    test_loader = _make_loader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    if not spec.has_val:
        train_ds = spec.dataset_cls(
            root=resolved_root,
            split="train",
            transform=effective_train_tf,
            **dataset_kwargs,
        )
        train_loader = _make_loader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
        return train_loader, test_loader

    train_ds = spec.dataset_cls(
        root=resolved_root,
        split="train",
        transform=effective_train_tf,
        **dataset_kwargs,
    )
    try:
        val_ds: Dataset = spec.dataset_cls(
            root=resolved_root,
            split="val",
            transform=effective_eval_tf,
            **dataset_kwargs,
        )
    except ValueError:
        train_eval_ds = spec.dataset_cls(
            root=resolved_root,
            split="train",
            transform=effective_eval_tf,
            **dataset_kwargs,
        )
        train_idx, val_idx = _split_train_val_indices(
            len(train_ds),
            val_fraction=val_fraction,
            seed=seed,
        )
        train_ds = Subset(train_ds, train_idx)
        val_ds = Subset(train_eval_ds, val_idx)

    train_loader = _make_loader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = _make_loader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, test_loader


# Register built-in datasets after core registry functions are defined
from . import cub200 as _cub200  # noqa: E402, F401
from . import cifar100 as _cifar100