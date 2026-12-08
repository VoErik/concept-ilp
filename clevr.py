"""CLEVR-Hans (Stammer et al., 2021): the dataset, and the evaluation of explanations against the
true class rules and the training confounders.

CLEVR-Hans3 and CLEVR-Hans7 are CLEVR scenes whose classes are defined by rules over objects
(e.g. "a large cube and a large cylinder"); in the training split, a class's objects also share a
confounding attribute (e.g. the cubes of class 0 are gray), which the test split does not have.

Each split has a scene file (``<split>/CLEVR_HANS_scenes_<split>.json``) that lists
every object of every image with its bounding box, depth and attributes (size, color, material,
shape). Mapping the objects onto the region grid tells, for each concept, which objects it fires
on. This is evaluated on the test split, where the confounders are absent, so a concept for
"large gray cube" can be told apart from one for "large cube".

The scene files also give the oracle entities for the ``ilp`` stage (`scene_entities`), and
`entity_agreement` measures how close any grouping comes to the objects.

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

# The objects of each class rule, by their attributes (from the generator's
# Clevr_Hans_GTClasses_<3|7>.json; repeated objects, positions and relations left out), per version
# (number of classes)
_LARGE_CUBE, _LARGE_CYLINDER = dict(size="large", shape="cube"), dict(size="large", shape="cylinder")
_SMALL_METAL_CUBE, _SMALL_SPHERE = dict(size="small", material="metal", shape="cube"), dict(size="small", shape="sphere")
_BLUE_YELLOW = [dict(size="large", color="blue", shape="sphere"), dict(size="small", color="yellow", shape="sphere")]
RULES = {
    3: {0: [_LARGE_CUBE, _LARGE_CYLINDER], 1: [_SMALL_METAL_CUBE, _SMALL_SPHERE], 2: _BLUE_YELLOW},
    7: {0: [_LARGE_CUBE, _LARGE_CYLINDER],
        1: [_SMALL_METAL_CUBE, _SMALL_SPHERE],
        2: [dict(color="cyan"), dict(color="red")],  # a cyan object in front of two red objects
        3: [dict(size="small", color=c) for c in ("brown", "green", "purple")],  # >= 5 small objects
        4: [dict(shape="sphere")],  # three spheres in the left half (90% of images: nothing else)
        5: [dict(material="metal", shape="cylinder")],  # three metal cylinders in the right half
        6: _BLUE_YELLOW},
}
# The training confounders (Clevr_Hans_ConfClasses_<3|7>.json): class, object, attribute, value.
# In the test split, the confounded object has any value of the attribute.
_HANS3_CONFOUNDERS = [(0, _LARGE_CUBE, "color", "gray"), (1, _SMALL_SPHERE, "material", "metal")]
CONFOUNDERS = {
    3: _HANS3_CONFOUNDERS,
    7: _HANS3_CONFOUNDERS + [(2, dict(color="cyan"), "shape", "cube"), (2, dict(color="cyan"), "size", "small")],
}


# --------------------------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------------------------

def clevr_hans_dataset(root, train):
    """CLEVR-Hans3 / CLEVR-Hans7 as unpacked from the official archives.

    Images are ``<root>/<train|test>/images/CLEVR_Hans_classid_<k>_<index>.png``; the label is the
    ``classid`` in the file name. The validation split (confounded like training) is not used.

    Args:
        root (str | Path): The ``CLEVR-Hans3`` or ``CLEVR-Hans7`` folder.
        train (bool): Training split if True, test split otherwise.

    Returns:
        ImageSplit: The split, with classes named ``"class 0"``, ``"class 1"``, ...
    """
    split = Path(root) / ("train" if train else "test")
    files = sorted((split / "images").glob("*.png")) or sorted(split.rglob("*.png"))
    if not files:
        raise FileNotFoundError(f"no CLEVR-Hans images in {split}")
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


# --------------------------------------------------------------------------------------------
# Scenes: which object each region shows, and what each concept fires on
# --------------------------------------------------------------------------------------------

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


def region_objects(objects, grid, image_size=(480, 320)):
    """Which object each region shows: ``[N, R]`` object index, or -1 for background.

    A region shows an object if its center lies in the object's bounding box; where boxes overlap,
    the object closer to the camera wins. Images are squashed to a square without cropping, so
    region centers map linearly to the original image.

    Args:
        objects (list[list[dict]]): From `load_scene_objects`.
        grid (tuple[int, int]): Region grid ``(rows, cols)``.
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


def scene_entities(split, grid):
    """The objects of a split's scene file as entities (an oracle grouping, see `entities`).

    Each object is the set of cells that show it (`region_objects`); objects hidden behind
    others hold no cell and are left out.

    Args:
        split (data.ImageSplit): A CLEVR-Hans split.
        grid (tuple[int, int]): The concept site's grid.

    Returns:
        list[list[tuple[int, ...]]] | None: Per image its objects' cells; None without a scene file.
    """
    objects = load_scene_objects(split)
    if objects is None:
        return None
    shown = region_objects(objects, grid)
    return [[tuple(cells) for j in range(len(objs)) if (cells := (row == j).nonzero().flatten().tolist())]
            for row, objs in zip(shown, objects)]


def entity_agreement(objects, entities, grid):
    """How well entities match the scene's objects (to judge a grouping against the oracle).

    Args:
        objects (list[list[dict]]): From `load_scene_objects`.
        entities (Sequence[Sequence[tuple[int, ...]]]): Per image its entities.
        grid (tuple[int, int]): The concept site's grid.

    Returns:
        dict: ``object_iou``: per visible object the best IoU of its cells with an entity, mean
        over objects; ``entity_purity``: per entity the share of its cells on its most common object
        (background counts as one object), mean over entities; ``entities_per_image``.
    """
    shown = region_objects(objects, grid).numpy()
    ious, purity, count = [], [], 0
    for row, ents in zip(shown, entities):
        sets = [set(cells) for cells in ents]
        count += len(sets)
        for j in set(row.tolist()) - {-1}:
            obj = set(np.nonzero(row == j)[0].tolist())
            ious.append(max((len(obj & s) / len(obj | s) for s in sets), default=0.0))
        for s in sets:
            purity.append(np.bincount(row[list(s)] + 1).max() / len(s))
    return dict(object_iou=float(np.mean(ious)) if ious else float("nan"),
                entity_purity=float(np.mean(purity)) if purity else float("nan"),
                entities_per_image=count / max(len(entities), 1))


def concept_objects(out, objects, grid):
    """For every concept, the attributes of the objects it fires on.

    Args:
        out (dict): `evaluate.encode_dataset` output on the split of ``objects``.
        objects (list[list[dict]]): From `load_scene_objects`.
        grid (tuple[int, int]): Region grid.

    Returns:
        dict: ``on_object`` ``[n_concepts]`` (share of a concept's activations on an object, not
        background), ``values`` (per attribute the list of values) and ``shares`` (per attribute a
        ``[n_concepts, n_values]`` tensor: share of the concept's object activations per value).
    """
    region_obj = region_objects(objects, grid)
    n, r, k = out["patch_idx"].shape
    m = out["concepts"].shape[1]
    values = {a: sorted({o[a] for objs in objects for o in objs}) for a in ATTRIBUTES}
    max_objs = max((len(objs) for objs in objects), default=0) or 1
    codes = np.full((n, max_objs, len(ATTRIBUTES)), -1)  # attribute value codes per (image, object)
    for i, objs in enumerate(objects):
        for j, o in enumerate(objs):
            codes[i, j] = [values[a].index(o[a]) for a in ATTRIBUTES]
    on = (out["patch_val"] > 0).numpy()
    image = np.broadcast_to(np.arange(n)[:, None, None], (n, r, k))[on]
    obj = np.broadcast_to(region_obj.numpy()[:, :, None], (n, r, k))[on]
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


def describe_concepts(stats):
    """One description per concept: its most common value per attribute with its share, e.g.
    ``"large 0.95, gray 0.81, metal 0.55, cube 0.97; 92% on objects"``."""
    descriptions = []
    for c in range(len(stats["on_object"])):
        parts = []
        for a in ATTRIBUTES:
            share, v = stats["shares"][a][c].max(0)
            parts.append(f"{stats['values'][a][int(v)]} {share:.2f}")
        descriptions.append(f"{', '.join(parts)}; {stats['on_object'][c]:.0%} on objects")
    return descriptions


# --------------------------------------------------------------------------------------------
# Comparison with the true class rules
# --------------------------------------------------------------------------------------------

def _matches(stats, c, spec, threshold):
    """Whether concept c fires mostly on objects with the attribute values in ``spec``."""
    if stats["on_object"][c] < 0.5:
        return False
    return all(v in stats["values"][a] and stats["shares"][a][c, stats["values"][a].index(v)] >= threshold
               for a, v in spec.items())


def compare_with_rules(class_concepts, stats, objects, rules, confounders, threshold=0.5):
    """Compare each class's explanation with the true class rules and the training confounders.

    Args:
        class_concepts (dict[int, list[int]]): Per class the concepts its explanation uses.
        stats (dict): From `concept_objects` (on the test split).
        objects (list[list[dict]]): The test split's objects (`load_scene_objects`).
        rules (dict[int, list[dict]]): Per class the objects of its rule, e.g. ``RULES[3]``.
        confounders (list[tuple]): ``(class, object, attribute, value)``, e.g. ``CONFOUNDERS[3]``.
        threshold (float): Share of a concept's object activations an attribute value needs to count.

    Returns:
        dict[str, float]: ``rule_objects_found``: share of the true rules' objects (over all
        classes) for which the class's explanation has a matching concept, i.e. one firing mostly
        on objects with that object's attributes; per confounder (class k, value v)
        ``confounder_share_class_k_v``: for the explanation's concepts that fire mostly on the
        confounded object type (e.g. large cubes), the mean share of the confounder value among
        their activations (e.g. gray), against ``confounder_chance_class_k_v``, the share of that
        value among all such objects in the test split (where the confounder is absent, so a
        concept that ignores the attribute gets about this share).
    """
    found = total = 0
    result = {}
    for k, specs in rules.items():
        concepts = class_concepts.get(k, [])
        for spec in specs:
            total += 1
            found += any(_matches(stats, c, spec, threshold) for c in concepts)
    result["rule_objects_found"] = found / max(total, 1)
    for k, spec, attribute, value in confounders:
        on_type = [c for c in class_concepts.get(k, []) if _matches(stats, c, spec, threshold)]
        if value not in stats["values"][attribute]:
            continue
        v = stats["values"][attribute].index(value)
        share = stats["shares"][attribute][:, v]
        typed = [o for objs in objects for o in objs if all(o[a] == x for a, x in spec.items())]
        result[f"confounder_share_class_{k}_{value}"] = float(share[on_type].mean()) if on_type else float("nan")
        result[f"confounder_chance_class_{k}_{value}"] = (sum(o[attribute] == value for o in typed) / len(typed)
                                                          if typed else float("nan"))
    return result


def confounder_concepts(class_concepts, stats, objects, confounders, min_on_object=0.5):
    """Simulated user feedback: the explanation's concepts that encode a training confounder.

    A user who knows the true class rules looks at a confounded class's explanation and flags the
    concepts that stand for the confounder value: concept c of class k's explanation is flagged
    if it fires mostly on objects (at least ``min_on_object`` of its activations) and the
    confounder value's share among its object activations is closer to 1 than to chance (the
    value's share among the confounded object type: at least ``(1 + chance) / 2``). Run it on the
    training split, so no test image influences the correction.

    Args:
        class_concepts (dict[int, list[int]]): Per class the concepts its explanation uses.
        stats (dict): From `concept_objects`, on the same split as ``objects``.
        objects (list[list[dict]]): The split's objects (`load_scene_objects`).
        confounders (list[tuple]): ``(class, object, attribute, value)``, e.g. ``CONFOUNDERS[3]``.
        min_on_object (float): Minimum share of a concept's activations on objects.

    Returns:
        dict[int, str]: Flagged concepts, each with the reason, e.g. ``"class 0: gray 0.93
        (chance 0.41)"``.
    """
    flagged = {}
    for k, spec, attribute, value in confounders:
        if value not in stats["values"][attribute]:
            continue
        typed = [o for objs in objects for o in objs if all(o[a] == x for a, x in spec.items())]
        chance = sum(o[attribute] == value for o in typed) / max(len(typed), 1)
        v = stats["values"][attribute].index(value)
        for c in class_concepts.get(k, []):
            share = float(stats["shares"][attribute][c, v])
            if stats["on_object"][c] >= min_on_object and share >= (1 + chance) / 2:
                flagged[c] = f"class {k}: {value} {share:.2f} (chance {chance:.2f})"
    return flagged


def evaluate_explanations(data, out_test, class_concepts):
    """Concept descriptions and the comparison with the class rules, if the scene file is there.

    Args:
        data (data.Data): CLEVR-Hans with the classifier's transforms.
        out_test (dict): `evaluate.encode_dataset` output on the test split.
        class_concepts (dict[int, list[int]]): Per class the concepts its explanation uses.

    Returns:
        tuple[list[str] | None, dict[str, float]]: Concept descriptions and metrics (prefixed
        ``clevr_``); ``(None, {})`` without a scene file.
    """
    objects = load_scene_objects(data.test)
    if objects is None:
        return None, {}
    stats = concept_objects(out_test, objects, out_test["grid"])
    n = len(data.classes)  # 3 or 7: CLEVR-Hans3 or CLEVR-Hans7 (no comparison for class subsets)
    metrics = compare_with_rules(class_concepts, stats, objects, RULES[n], CONFOUNDERS[n]) if n in RULES else {}
    return describe_concepts(stats), {f"clevr_{k}": v for k, v in metrics.items()}

