from pathlib import Path
from typing import Any, Callable, Optional, Tuple, Union

from torch.utils.data import Dataset
from torchvision import datasets, transforms

from .data import DatasetSpec, register_dataset

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def make_cifar100_train_transform(
    image_size: int = 224,
    mean: Tuple[float, float, float] = IMAGENET_MEAN,
    std: Tuple[float, float, float] = IMAGENET_STD,
) -> Callable:
    return transforms.Compose([
        transforms.Resize(image_size),
        transforms.RandomCrop(image_size, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])


def make_cifar100_eval_transform(
    image_size: int = 224,
    mean: Tuple[float, float, float] = IMAGENET_MEAN,
    std: Tuple[float, float, float] = IMAGENET_STD,
) -> Callable:
    return transforms.Compose([
        transforms.Resize(image_size),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])


class CIFAR100Dataset(Dataset):
    """Wrapper around torchvision.datasets.CIFAR100 matching the split/transform contract."""

    def __init__(
        self,
        root: Union[str, Path],
        split: str = "train",
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        download: bool = False,
    ) -> None:
        if split not in {"train", "test"}:
            raise ValueError(f"CIFAR100Dataset only supports 'train' or 'test', got {split!r}")

        self.root = Path(root)
        self.split = split
        self._ds = datasets.CIFAR100(
            root=self.root,
            train=(split == "train"),
            transform=transform,
            target_transform=target_transform,
            download=download,
        )
        self.targets = self._ds.targets

    def __len__(self) -> int:
        return len(self._ds)

    def __getitem__(self, index: int) -> Tuple[Any, int]:
        return self._ds[index]


register_dataset(
    "cifar100",
    DatasetSpec(
        dataset_cls=CIFAR100Dataset,
        default_root=Path("/home/voigt/data/cifar100"),
        has_val=False,
        default_train_transform=make_cifar100_train_transform,
        default_eval_transform=make_cifar100_eval_transform,
    ),
)