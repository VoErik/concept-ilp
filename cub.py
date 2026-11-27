"""CUB-200-2011: the dataset, class subsets, annotations, and the CUB-specific evaluation.

CUB ships per-image annotations that are used for evaluation only: 15 part keypoints (where do
concepts fire on the bird?), a bounding box (do they fire on the bird at all?) and 312 crowd-sourced
attributes (a human-concept baseline for the rule learner).

Importing this module registers the ``cub200`` dataset (see `data.register_dataset`).
"""

import difflib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

from data import register_dataset
from evaluate import describe_concepts

# CUB species that look very different from each other, for showing the method on an easy subset
DISTINCT = ["Black footed Albatross", "Red winged Blackbird", "Indigo Bunting", "Painted Bunting", "Cardinal",
            "American Goldfinch", "Western Grebe", "Ruby throated Hummingbird", "Blue Jay", "Brown Pelican",
            "Horned Puffin", "Scarlet Tanager", "Pileated Woodpecker"]


# --------------------------------------------------------------------------------------------
# Dataset and class subsets
# --------------------------------------------------------------------------------------------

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
                `class_names`), relabeled 0.. in the given order.
        """
        self.root = root = Path(root)
        read = lambda f, cols: pd.read_csv(root / f, sep=r"\s+", names=cols)
        df = (
            read("images.txt", ["id", "path"])
            .merge(read("image_class_labels.txt", ["id", "label"]), on="id")
            .merge(read("train_test_split.txt", ["id", "is_train"]), on="id")
        )
        df = df[df["is_train"] == int(train)]
        names = class_names(root)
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


register_dataset("cub200", CUB200, "/home/voigt/data/CUB_200_2011")


def class_names(root):
    """CUB's 200 readable class names (e.g. ``"Black footed Albatross"``), in label order."""
    df = pd.read_csv(Path(root) / "classes.txt", sep=r"\s+", names=["label", "name"]).sort_values("label")
    return [name.split(".", 1)[-1].replace("_", " ") for name in df["name"]]


def subset_classes(root, names):
    """Resolve a CUB class subset.

    Args:
        root (str | Path): Path to the ``CUB_200_2011`` folder.
        names (list[str]): Group words (last word of the class names, e.g. ``"Gull"``), full class
            names (e.g. ``"Blue Jay"``), or ``"distinct"`` for `DISTINCT`.

    Returns:
        list[str]: The selected classes, in label order.

    Raises:
        ValueError: If an entry matches no class (with suggestions).
    """
    all_names = class_names(root)
    wanted = [n for name in names for n in (DISTINCT if name.lower() == "distinct" else [name])]
    selected, lower = set(), {c.lower(): c for c in all_names}
    for name in wanted:
        hits = [c for c in all_names if c.split()[-1].lower() == name.lower()] or [lower.get(name.lower())]
        if hits == [None]:
            close = difflib.get_close_matches(name, all_names, n=3)
            raise ValueError(f"no CUB class or group {name!r}; did you mean {close}?")
        selected.update(hits)
    return [c for c in all_names if c in selected]


# --------------------------------------------------------------------------------------------
# Annotations
# --------------------------------------------------------------------------------------------

def has_parts(dataset):
    """Whether the part annotations of a CUB split are on disk."""
    return isinstance(dataset, CUB200) and (dataset.root / "parts" / "part_locs.txt").exists()


def has_attributes(dataset):
    """Whether the attribute annotations of a CUB split are on disk."""
    return isinstance(dataset, CUB200) and (dataset.root / "attributes" / "image_attribute_labels.txt").exists()


def load_attributes(root):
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


def load_parts(root):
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


def load_boxes(root):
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


# --------------------------------------------------------------------------------------------
# Evaluation: where do concepts fire, and a human-attribute baseline
# --------------------------------------------------------------------------------------------

def part_regions(dataset, grid, radius=1):
    """Locate CUB's parts and bird boxes on the region grid of the transformed images.

    Args:
        dataset (CUB200): Dataset with the eval transform.
        grid (tuple[int, int]): Region grid ``(rows, cols)``.
        radius (int): A region is "at" a part if within ``radius`` cells of the keypoint's cell.

    Returns:
        dict: ``part_names``; ``part_xy`` ``[N, P, 2]`` keypoints in crop pixels; ``visible``
        ``[N, P]``; ``near`` ``[N, P, R]`` (region is at the part); ``in_box`` ``[N, R]``
        (region center inside the bird box).
    """
    names, locs = load_parts(dataset.root)
    ids = torch.tensor(dataset.ids) - 1
    locs = locs[ids]
    sizes = dataset.image_sizes()
    xy, (h, w) = to_crop_coords(locs[..., :2], sizes, dataset.transform)
    rows, cols = grid
    visible = (locs[..., 2] > 0) & (xy[..., 0] >= 0) & (xy[..., 0] < w) & (xy[..., 1] >= 0) & (xy[..., 1] < h)
    part_row = (xy[..., 1] / h * rows).floor()
    part_col = (xy[..., 0] / w * cols).floor()
    region_row, region_col = torch.arange(rows * cols) // cols, torch.arange(rows * cols) % cols
    near = (visible[..., None] & ((part_row[..., None] - region_row).abs() <= radius)
            & ((part_col[..., None] - region_col).abs() <= radius))
    boxes = load_boxes(dataset.root)[ids]
    corners, _ = to_crop_coords(torch.stack([boxes[:, :2], boxes[:, :2] + boxes[:, 2:]], 1), sizes, dataset.transform)
    cx, cy = (region_col + 0.5) * w / cols, (region_row + 0.5) * h / rows
    in_box = ((cx >= corners[:, 0, 0:1]) & (cx <= corners[:, 1, 0:1])
              & (cy >= corners[:, 0, 1:2]) & (cy <= corners[:, 1, 1:2]))
    return dict(part_names=names, part_xy=xy, visible=visible, near=near, in_box=in_box)


def part_eval(out, regions, used, min_images=10, seed=0, chunk=64):
    """Where do patch concepts fire: on the bird, and at which part?

    For concept c and part p, the hit rate is the share of images (c on somewhere, p visible)
    where c is on at p. The chance level is the same with the part locations of randomly paired
    other images. A concept is localized if its best part's hit rate is ``>= 0.5`` and at least
    twice the chance level.

    Args:
        out (dict): Patch-site `evaluate.encode_dataset` output on the dataset of ``regions``.
        regions (dict): Output of `part_regions`.
        used (torch.Tensor): ``[n_concepts]`` bool, the concepts the explanation uses.
        min_images (int): Minimum support for a part to be considered.
        seed (int): Seed of the random pairing.
        chunk (int): Images processed at once.

    Returns:
        tuple[dict[str, float], dict]: Metrics ``concepts_on_bird`` / ``rule_concepts_on_bird``
        (mean share of activations inside the box; all alive / used concepts),
        ``on_bird_chance`` (share of regions inside boxes), ``concepts_localized`` /
        ``rule_concepts_localized``; and per-concept details ``part``, ``hit``, ``chance``,
        ``on_bird``, ``localized``.
    """
    idx, val = out["patch_idx"].long(), out["patch_val"].float()
    n_images, n_regions, _ = idx.shape
    m = out["concepts"].shape[1]
    near, visible, in_box = regions["near"], regions["visible"].float(), regions["in_box"].float()
    perm = torch.randperm(n_images, generator=torch.Generator().manual_seed(seed))
    hits = torch.zeros(2, near.shape[1], m)
    on_box, on_all = torch.zeros(m), torch.zeros(m)
    for start in range(0, n_images, chunk):
        sl = slice(start, start + chunk)
        active = torch.zeros(len(idx[sl]), n_regions, m)
        active.scatter_add_(-1, idx[sl], (val[sl] > 0).float()).clamp_(max=1)
        for i, rows in enumerate([torch.arange(n_images)[sl], perm[sl]]):
            hits[i] += (torch.bmm(near[rows].float(), active) > 0).float().sum(0)
        on_box += torch.einsum("nr,nrm->m", in_box[sl], active)
        on_all += active.sum((0, 1))
    concepts = out["concepts"].float()
    hit = hits[0] / (visible.T @ concepts).clamp(min=1)
    chance = hits[1] / (visible[perm].T @ concepts).clamp(min=1)
    gain = (hit - chance).masked_fill((visible.T @ concepts) < min_images, float("-inf"))
    best_gain, best_part = gain.max(0)
    part_hit, part_chance = hit.gather(0, best_part[None])[0], chance.gather(0, best_part[None])[0]
    valid = best_gain > float("-inf")
    localized = valid & (part_hit >= 0.5) & (part_hit >= 2 * part_chance)
    on_bird = on_box / on_all.clamp(min=1)
    alive = concepts.sum(0) > 0
    used = used & alive
    mean = lambda x, sel: x[sel].float().mean().nan_to_num().item()
    metrics = dict(concepts_on_bird=mean(on_bird, alive), rule_concepts_on_bird=mean(on_bird, used),
                   on_bird_chance=regions["in_box"].float().mean().item(),
                   concepts_localized=mean(localized, alive), rule_concepts_localized=mean(localized, used))
    names = regions["part_names"]
    details = dict(part=[names[p] if v else None for p, v in zip(best_part.tolist(), valid.tolist())],
                   hit=part_hit, chance=part_chance, on_bird=on_bird, localized=localized)
    return metrics, details


def describe_parts(out, class_names, parts):
    """Concept descriptions with where they fire, e.g. ``"at crown (0.71 vs 0.20), 95% on bird;
    Blue Jay 80%, ..."`` (see `evaluate.describe_concepts` for the class part).

    Args:
        out (dict): `evaluate.encode_dataset` output on the test images.
        class_names (list[str]): Class names.
        parts (dict): Per-concept details from `part_eval`.
    """
    descriptions = describe_concepts(out, class_names)
    for c, text in enumerate(descriptions):
        if text != "never on":
            where = (f"at {parts['part'][c]} ({parts['hit'][c]:.2f} vs {parts['chance'][c]:.2f})"
                     if parts["localized"][c] else "not localized")
            descriptions[c] = f"{where}, {parts['on_bird'][c]:.0%} on bird; {text}"
    return descriptions


def evaluate_explanations(test_ds, out_test, class_concepts):
    """Part-based concept descriptions and metrics, if the part annotations are there.

    The same interface as `clevr.evaluate_explanations`.

    Args:
        test_ds (CUB200): Test split with the eval transform.
        out_test (dict): `evaluate.encode_dataset` output on it.
        class_concepts (dict[int, list[int]]): Per class the concepts its explanation uses.

    Returns:
        tuple[list[str] | None, dict[str, float]]: Concept descriptions and the `part_eval`
        metrics; ``(None, {})`` without part annotations or for a non-patch output.
    """
    if not has_parts(test_ds) or "patch_idx" not in out_test:
        return None, {}
    used = torch.zeros(out_test["concepts"].shape[1], dtype=torch.bool)
    used[[c for cs in class_concepts.values() for c in cs]] = True
    metrics, parts = part_eval(out_test, part_regions(test_ds, out_test["grid"]), used)
    return describe_parts(out_test, test_ds.classes, parts), metrics


def attribute_features(train_ds, test_ds, min_classes=10):
    """Per-image CUB attributes, filtered as in Koh et al. (2020), for the human-attribute baseline.

    An attribute is kept if most training images of at least ``min_classes`` classes have it
    (93 attributes with our filtering; the paper reports 112).

    Returns:
        tuple[torch.Tensor, torch.Tensor, list[str]] | None: ``[N_train, A]`` and ``[N_test, A]``
        0/1 attributes and the attribute names; None without attribute annotations.
    """
    if not has_attributes(test_ds):
        return None
    names, image_attrs = load_attributes(test_ds.root)
    train = image_attrs[torch.tensor(train_ds.ids) - 1]
    y = torch.tensor(train_ds.targets)
    class_attrs = torch.stack([train[y == k].mean(0) for k in range(len(test_ds.classes))]) >= 0.5
    keep = class_attrs.sum(0) >= min_classes
    return train[:, keep], image_attrs[torch.tensor(test_ds.ids) - 1][:, keep], [n for n, k in zip(names, keep) if k]
