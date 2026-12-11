import re
from pathlib import Path

from timm.data import create_transform

from data import ImageSplit, register_dataset


def clevr_hans_dataset(root, split):
    """CLEVR-Hans3 / CLEVR-Hans7 as unpacked from the official archives.

    Images are ``<root>/<train|val|test>/images/CLEVR_Hans_classid_<k>_<index>.png``; the label is
    the ``classid`` in the file name. The validation split is confounded like the training split.

    Args:
        root (str | Path): The ``CLEVR-Hans3`` or ``CLEVR-Hans7`` folder.
        split (str): ``"train"``, ``"val"`` or ``"test"``.

    Returns:
        ImageSplit | None: The split, with classes named ``"class 0"``, ``"class 1"``, ...; None for
        a missing ``val`` folder.
    """
    folder = Path(root) / split
    files = sorted((folder / "images").glob("*.png")) or sorted(folder.rglob("*.png"))
    if not files:
        if split == "val":
            return None
        raise FileNotFoundError(f"no CLEVR-Hans images in {folder}")
    labels = [int(re.search(r"classid_(\d+)", f.name).group(1)) for f in files]
    return ImageSplit(files, labels, [f"class {k}" for k in range(max(labels) + 1)], root)


def clevr_transforms(cfg):
    """Scale whole scenes to a square, for training and evaluation alike.

    Cropping could cut off objects that define the class, and flipping would break left/right
    rules (CLEVR-Hans7), so there is no augmentation either.
    """
    tf = create_transform(**(cfg | {"crop_pct": 1.0, "crop_mode": "squash"}))
    return tf, tf


register_dataset("clevr_hans", clevr_hans_dataset, "/home/voigt/data/CLEVR-Hans3", clevr_transforms)
