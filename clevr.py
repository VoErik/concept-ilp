"""CLEVR-Hans (Stammer et al., 2021): the dataset, and what concepts fire on in its scenes.

CLEVR-Hans3 and CLEVR-Hans7 are CLEVR scenes whose classes are defined by rules over objects
(e.g. "a large cube and a large cylinder"); in the training split, a class's objects also share a
confounding attribute (e.g. the cubes of class 0 are gray), which the test split does not have.

Each split has a scene file (``<split>/CLEVR_HANS_scenes_<split>.json``) that lists
every object of every image with its bounding box, depth and attributes (size, color, material,
shape). Mapping the objects onto the patch grid tells, for each concept, which objects it fires
on (`concept_objects`). On the test split, where the confounders are absent, a concept for
"large gray cube" can be told apart from one for "large cube".

Importing this module registers the ``clevr_hans`` dataset (see `data.register_dataset`).
"""

import json
import re
from pathlib import Path

import numpy as np
import torch
from timm.data import create_transform

from data import ImageSplit, register_dataset

ATTRIBUTES = ("size", "color", "material", "shape")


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

def load_scene_objects(dataset):
    """Objects of every image of a CLEVR-Hans split, from its scene file.

    Args:
        dataset (data.ImageSplit): A CLEVR-Hans split (see `clevr_hans_dataset`).

    Returns:
        list[list[dict]] | None: Per image (in dataset order) its objects, each with ``bbox``
        ``[x, y, w, h]``, ``pixel_coords`` (``[x, y, depth]``) and the `ATTRIBUTES`; None if the split
        has no scene file.
    """
    split_dir = Path(dataset.paths[0]).parents[1]
    files = sorted(split_dir.glob("CLEVR_HANS_scenes_*.json"))
    if not files:
        return None
    scenes = {s["image_filename"]: s["objects"] for s in json.loads(files[0].read_text())["scenes"]}
    return [scenes.get(Path(p).name, []) for p in dataset.paths]


def patch_objects(objects, grid, image_size=(480, 320)):
    """Which object each patch shows: ``[N, R]`` object index, or -1 for background.

    A patch shows an object if its center lies in the object's bounding box; where boxes overlap,
    the object closer to the camera wins. Images are squashed to a square without cropping, so
    patch centers map linearly to the original image.

    Args:
        objects (list[list[dict]]): From `load_scene_objects`.
        grid (tuple[int, int]): Patch grid ``(rows, cols)``.
        image_size (tuple[int, int]): Original ``(width, height)`` (CLEVR-Hans: 480 x 320).

    Returns:
        torch.Tensor: ``[N, R]`` long.
    """
    rows, cols = grid
    width, height = image_size
    cx = (torch.arange(rows * cols) % cols + 0.5) * width / cols
    cy = (torch.arange(rows * cols) // cols + 0.5) * height / rows
    result = torch.full((len(objects), rows * cols), -1, dtype=torch.long)
    for i, objs in enumerate(objects):
        for j in sorted(range(len(objs)), key=lambda j: -objs[j]["pixel_coords"][2]):  # far to near
            x, y, w, h = objs[j]["bbox"]
            result[i, (cx >= x) & (cx <= x + w) & (cy >= y) & (cy <= y + h)] = j
    return result


def concept_objects(out, objects, grid):
    """For every concept, the attributes of the objects it fires on.

    Args:
        out (dict): `concepts.encode_dataset` output on the split of ``objects``.
        objects (list[list[dict]]): From `load_scene_objects`.
        grid (tuple[int, int]): Patch grid.

    Returns:
        dict: ``on_object`` ``[n_concepts]`` (share of a concept's activations on an object, not
        background), ``values`` (per attribute the list of values) and ``shares`` (per attribute a
        ``[n_concepts, n_values]`` tensor: share of the concept's object activations per value).
    """
    patch_obj = patch_objects(objects, grid)
    n, r, k = out["patch_idx"].shape
    m = out["concepts"].shape[1]
    values = {a: sorted({o[a] for objs in objects for o in objs}) for a in ATTRIBUTES}
    max_objs = max((len(objs) for objs in objects), default=0) or 1
    codes = np.full((n, max_objs, len(ATTRIBUTES)), -1) #attribute value codes per (image, object)
    for i, objs in enumerate(objects):
        for j, o in enumerate(objs):
            codes[i, j] = [values[a].index(o[a]) for a in ATTRIBUTES]
    on = (out["patch_val"] > 0).numpy()
    image = np.broadcast_to(np.arange(n)[:, None, None], (n, r, k))[on]
    obj = np.broadcast_to(patch_obj.numpy()[:, :, None], (n, r, k))[on]
    concept = out["patch_idx"].numpy()[on]
    total = np.bincount(concept, minlength=m)
    hit = obj >= 0
    shares = {}
    for a_i, a in enumerate(ATTRIBUTES):
        counts = np.zeros((m, len(values[a])))
        np.add.at(counts, (concept[hit], codes[image[hit], obj[hit], a_i]), 1)
        shares[a] = torch.from_numpy(counts / np.maximum(counts.sum(1, keepdims=True), 1)).float()
    on_object = torch.from_numpy(np.bincount(concept[hit], minlength=m) / np.maximum(total, 1)).float()
    return dict(on_object=on_object, values=values, shares=shares)


def describe_concepts(stats, min_on_object=0.5):
    """One description per concept: its most common value per attribute with its share, e.g.
    ``"large 0.95, gray 0.81, metal 0.55, cube 0.97; 92% on objects"``.

    The shares come only from a concept's activations on objects, so for a concept mostly off
    objects (less than ``min_on_object`` of its activations) they say little; such concepts are
    described as ``"mostly off objects (12% on objects)"``.
    """
    descriptions = []
    for c in range(len(stats["on_object"])):
        if stats["on_object"][c] < min_on_object:
            descriptions.append(f"mostly off objects ({stats['on_object'][c]:.0%} on objects)")
            continue
        parts = []
        for a in ATTRIBUTES:
            share, v = stats["shares"][a][c].max(0)
            parts.append(f"{stats['values'][a][int(v)]} {share:.2f}")
        descriptions.append(f"{', '.join(parts)}; {stats['on_object'][c]:.0%} on objects")
    return descriptions
