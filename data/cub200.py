from pathlib import Path
from typing import Any, Callable, Optional, Tuple, Union

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from .data import DatasetSpec, register_dataset

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def make_cub_train_transform(
    image_size: int = 224,
    resize_size: int = 256,
    mean: Tuple[float, float, float] = IMAGENET_MEAN,
    std: Tuple[float, float, float] = IMAGENET_STD,
) -> Callable:
    return transforms.Compose([
        transforms.Resize(resize_size),
        transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])


def make_cub_eval_transform(
    image_size: int = 224,
    resize_size: int = 256,
    mean: Tuple[float, float, float] = IMAGENET_MEAN,
    std: Tuple[float, float, float] = IMAGENET_STD,
) -> Callable:
    return transforms.Compose([
        transforms.Resize(resize_size),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])


class CUB200Dataset(Dataset):
    """PyTorch Dataset for Caltech-UCSD Birds-200-2011 (CUB_200_2011)."""

    def __init__(
        self,
        root: Union[str, Path],
        split: str = "train",
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        zero_indexed_labels: bool = True,
        crop_bbox: bool = False,
    ) -> None:
        if split not in {"train", "test"}:
            raise ValueError(f"CUB200Dataset only supports 'train' or 'test', got {split!r}")

        self.root = Path(root)
        self.split = split
        self.transform = transform
        self.target_transform = target_transform
        self.zero_indexed_labels = zero_indexed_labels
        self.crop_bbox = crop_bbox

        images_df = pd.read_csv(
            self.root / "images.txt",
            sep=r"\s+",
            names=["img_id", "rel_path"],
        )
        labels_df = pd.read_csv(
            self.root / "image_class_labels.txt",
            sep=r"\s+",
            names=["img_id", "class_id"],
        )
        split_df = pd.read_csv(
            self.root / "train_test_split.txt",
            sep=r"\s+",
            names=["img_id", "is_train"],
        )

        df = images_df.merge(labels_df, on="img_id").merge(split_df, on="img_id")

        if self.crop_bbox:
            bbox_df = pd.read_csv(
                self.root / "bounding_boxes.txt",
                sep=r"\s+",
                names=["img_id", "x", "y", "w", "h"],
            )
            df = df.merge(bbox_df, on="img_id")

        target_split = 1 if self.split == "train" else 0
        df = df[df["is_train"] == target_split].reset_index(drop=True)

        self.img_paths = [self.root / "images" / p for p in df["rel_path"]]
        labels = df["class_id"].astype(int).tolist()
        self.targets = [c - 1 if self.zero_indexed_labels else c for c in labels]
        self.bboxes = (
            df[["x", "y", "w", "h"]].astype(float).values.tolist()
            if self.crop_bbox
            else None
        )
        classes_path = self.root / "classes.txt"
        if classes_path.exists():
            classes_df = pd.read_csv(
                classes_path,
                sep=r"\s+",
                names=["class_id", "raw_name"],
            ).sort_values("class_id")
            self.classes = [
                name.split(".", 1)[-1].replace("_", " ")
                for name in classes_df["raw_name"]
            ]
        else:
            self.classes = None

    def __len__(self) -> int:
        return len(self.img_paths)

    def __getitem__(self, index: int) -> Tuple[Any, int]:
        img_path = self.img_paths[index]
        target = self.targets[index]

        with Image.open(img_path) as img:
            image = img.convert("RGB")

        if self.crop_bbox and self.bboxes is not None:
            x, y, w, h = self.bboxes[index]
            image = image.crop((x, y, x + w, y + h))

        if self.transform is not None:
            image = self.transform(image)

        if self.target_transform is not None:
            target = self.target_transform(target)

        return image, target


register_dataset(
    "cub200",
    DatasetSpec(
        dataset_cls=CUB200Dataset,
        default_root=Path("/home/voigt/data/CUB_200_2011"),
        has_val=False,
        default_train_transform=make_cub_train_transform,
        default_eval_transform=make_cub_eval_transform,
    ),
)