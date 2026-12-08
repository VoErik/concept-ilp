"""Entities: what the rules quantify over.

The rules talk about *entities* of an image, each a set of cells of the concept site's grid
(row-major cell indices). How cells are grouped into entities defines the domain of discourse;
the predicates on the entities (concepts, relations) still come from the classifier and its SAE.
Groupings, from least to most outside knowledge:

* ``grid`` (`grid_entities`): fixed blocks of ``pool x pool`` cells, the same for every image
  (predicate ``region``). No notion of objects.
* ``tokens`` (`segment_tokens`): segments of the classifier's own concept-site tokens: neighboring
  cells whose activations are similar are merged (Felzenszwalb & Huttenlocher's graph
  segmentation, on cosine distances between tokens). Model-intrinsic: no labels, no external
  model, nothing about the task (predicate ``object``).
* ``scene`` (`clevr.scene_entities`): the objects of the dataset's scene files. An oracle, as an
  upper bound for the groupings above (predicate ``object``).

`build_scenes` turns entities into `Scene` objects: per image its *attended* entities (those the
classifier reads most) with the concepts on there. Relations are defined on cell sets and reduce to
the cell relations for single cells: ``adjacent`` (some cells are 8-neighbors), ``above`` /
``left`` (by the entities' centroids) and the image halves (by the centroid's column).
"""

from dataclasses import dataclass, field

import numpy as np
import torch

ATTENDED_MASS = 0.5  # attended entities: the fewest entities holding this share of the classifier's attention
BINARY = ("adjacent", "above", "left")  # relations between two entities
UNARY = ("left_half", "right_half")  # where an entity lies in the image
GROUPINGS = {"grid": "region", "tokens": "object", "scene": "object"}  # grouping -> predicate name


@dataclass
class Scene:
    """One image as the rules see it: entities (cell sets) and the concepts on each.

    Attributes:
        cells (dict[int, tuple[int, ...]]): Cells of each entity (row-major indices of ``grid``).
        concepts (dict[int, set[int]]): Concepts on in each entity.
        grid (tuple[int, int]): The concept site's grid ``(rows, cols)``.
    """

    cells: dict
    concepts: dict
    grid: tuple
    _centroid: dict = field(default_factory=dict, repr=False)
    _rc: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        cols = self.grid[1]
        for e, cells in self.cells.items():
            rc = np.array([divmod(c, cols) for c in cells]).reshape(-1, 2)
            self._rc[e] = rc
            self._centroid[e] = rc.mean(0)

    def items(self):
        """``(entity, concepts)`` pairs."""
        return self.concepts.items()

    def relation(self, name, a, b):
        """Whether entity ``a`` stands in relation ``name`` to entity ``b``.

        ``adjacent``: some cell of ``a`` and some cell of ``b`` are 8-neighbors (or shared);
        ``above`` / ``left``: ``a``'s centroid lies in a higher row / further left. In CLEVR
        scenes, "above" also means "behind" (further from the camera). ``neq``: different entities.
        """
        if a == b:
            return False
        if name == "neq":
            return True
        if name == "adjacent":
            d = np.abs(self._rc[a][:, None] - self._rc[b][None]).max(-1)
            return bool((d <= 1).any())
        axis = 0 if name == "above" else 1  # above / left
        return bool(self._centroid[a][axis] < self._centroid[b][axis])

    def position(self, name, e):
        """Whether entity ``e``'s centroid lies in the image half ``name`` (``left_half`` / ``right_half``).

        An entity centered on the middle line is in neither half.
        """
        center, half = self._centroid[e][1] + 0.5, self.grid[1] / 2
        return bool(center < half if name == "left_half" else center > half)


# --------------------------------------------------------------------------------------------
# Groupings
# --------------------------------------------------------------------------------------------

def grid_entities(grid, pool=1):
    """Blocks of ``pool x pool`` cells (row-major blocks; edge blocks may be smaller)."""
    rows, cols = grid
    return [tuple(r * cols + c for r in range(r0, min(r0 + pool, rows)) for c in range(c0, min(c0 + pool, cols)))
            for r0 in range(0, rows, pool) for c0 in range(0, cols, pool)]


def _neighbor_edges(rows, cols):
    """Index pairs of 8-neighboring cells, each pair once."""
    idx = np.arange(rows * cols).reshape(rows, cols)
    pairs = [(idx[:, :-1], idx[:, 1:]), (idx[:-1, :], idx[1:, :]), (idx[:-1, :-1], idx[1:, 1:]),
             (idx[:-1, 1:], idx[1:, :-1])]
    return np.concatenate([a.ravel() for a, _ in pairs]), np.concatenate([b.ravel() for _, b in pairs])


def felzenszwalb(features, grid, scale=1.0, min_size=2):
    """Graph-based segmentation (Felzenszwalb & Huttenlocher, 2004) of a grid of feature vectors.

    The graph joins 8-neighboring cells, weighted by the cosine distance of their features. Edges
    are visited from the most similar pair on; two segments merge if the edge between them is no
    larger than either segment's internal difference (its largest merged edge) plus
    ``scale / size``. So ``scale`` sets the granularity: larger values give larger segments.
    Segments smaller than ``min_size`` cells are then merged into their most similar neighbor.

    Args:
        features (torch.Tensor | np.ndarray): ``[R, d]`` features of the grid's cells (row-major).
        grid (tuple[int, int]): ``(rows, cols)``.
        scale (float): Granularity (cosine distances lie in ``[0, 2]``).
        min_size (int): Minimum segment size in cells.

    Returns:
        list[tuple[int, ...]]: The segments, a partition of the cells.
    """
    f = np.asarray(features, dtype=np.float64)
    f = f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-12)
    a, b = _neighbor_edges(*grid)
    weight = 1.0 - (f[a] * f[b]).sum(1)
    order = np.argsort(weight, kind="stable")
    parent = list(range(len(f)))
    size = [1] * len(f)
    internal = [0.0] * len(f)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x, y, w):
        if size[x] < size[y]:
            x, y = y, x
        parent[y] = x
        size[x] += size[y]
        internal[x] = max(internal[x], internal[y], w)

    for e in order:
        x, y, w = find(a[e]), find(b[e]), weight[e]
        if x != y and w <= min(internal[x] + scale / size[x], internal[y] + scale / size[y]):
            union(x, y, w)
    for e in order:  # most similar neighbors first
        x, y = find(a[e]), find(b[e])
        if x != y and (size[x] < min_size or size[y] < min_size):
            union(x, y, weight[e])
    segments = {}
    for c in range(len(f)):
        segments.setdefault(find(c), []).append(c)
    return [tuple(cells) for cells in segments.values()]


@torch.no_grad()
def segment_tokens(classifier, loader, device, scale=1.0, min_size=2):
    """Segment every image of a loader by its concept-site tokens (`felzenszwalb`).

    The tokens are the activations the SAE decomposes (`model.Classifier.split`), so the segments
    are the classifier's own grouping of the image, made without labels or other models.

    Args:
        classifier (Classifier): The model being explained (eval mode).
        loader (DataLoader): Unshuffled loader (`data.Data.loader`); results follow its order.
        device (torch.device): Device to run on.
        scale (float): Granularity, see `felzenszwalb`.
        min_size (int): Minimum segment size in cells.

    Returns:
        list[list[tuple[int, ...]]]: Per image its segments.
    """
    classifier.eval()
    result = []
    for batch in loader:
        acts, ctx = classifier.split(batch["image"].to(device))
        for tokens in acts.float().cpu().numpy():
            result.append(felzenszwalb(tokens, ctx[1], scale, min_size))
    return result


# --------------------------------------------------------------------------------------------
# Scenes
# --------------------------------------------------------------------------------------------

def attended_entities(weights, entities, mass=ATTENDED_MASS):
    """The entities the classifier reads most: the fewest holding ``mass`` of their attention.

    An entity's attention is the summed weight of its cells (`model.Classifier.region_weights`).
    Entities are ranked by attention per cell, so a large background segment with a little
    attention in each cell does not crowd out small objects that the classifier reads closely;
    for equal-sized entities (the grid) this is the ranking by attention. Entities tied with the
    last one selected are included.

    Args:
        weights (np.ndarray): ``[R]`` attention of the cells.
        entities (Sequence[tuple[int, ...]]): Cell sets.
        mass (float): Share of the entities' total attention the selection must hold.

    Returns:
        list[int]: Indices into ``entities``.
    """
    total = np.array([weights[list(cells)].sum() for cells in entities])
    density = total / np.array([len(cells) for cells in entities])
    order = np.argsort(-density, kind="stable")
    before = np.cumsum(total[order]) - total[order]
    n = max(int((before < mass * total.sum()).sum()), 1)
    return [int(e) for e in np.nonzero(density >= density[order[n - 1]])[0]]


def build_scenes(out, entities, concepts=None, indices=None, cover=0.0, mass=ATTENDED_MASS):
    """Per image a `Scene`: its attended entities that hold a selected concept.

    Args:
        out (dict): `evaluate.encode_dataset` output (``patch_idx``, ``patch_val``, ``attention``,
            ``grid``).
        entities (Sequence[Sequence[tuple[int, ...]]]): Per image (all of ``out``) its entities.
        concepts (Iterable[int], optional): Selected concepts (default: all).
        indices (Iterable[int], optional): Images to describe (default: all).
        cover (float): A concept is on in an entity if it is on in more than this share of the
            entity's cells (0: in any cell).
        mass (float): See `attended_entities`.

    Returns:
        dict[int, Scene]: Per image index its scene.
    """
    keep = None if concepts is None else set(int(c) for c in concepts)
    indices = range(len(out["patch_idx"])) if indices is None else indices
    idx_all, val_all, att_all = out["patch_idx"].numpy(), out["patch_val"].float().numpy(), out["attention"].float().numpy()
    result = {}
    for i in indices:
        ents = entities[i]
        cells, on_sets = {}, {}
        for e in (attended_entities(att_all[i], ents, mass) if len(ents) else []):
            members = list(ents[e])
            on = idx_all[i, members][val_all[i, members] > 0]
            ids, counts = np.unique(on, return_counts=True)  # cells per concept (a cell holds a concept once)
            cs = {int(c) for c, n in zip(ids, counts) if n > cover * len(members) and (keep is None or c in keep)}
            if cs:
                cells[e], on_sets[e] = tuple(members), cs
        result[i] = Scene(cells, on_sets, tuple(out["grid"]))
    return result


def scene_features(scenes, concepts, n=None):
    """``[N, len(concepts)]`` binary: concept on in some entity of the scene (for the baseline)."""
    n = max(scenes) + 1 if n is None else n
    col = {c: j for j, c in enumerate(concepts)}
    features = torch.zeros(n, len(concepts))
    for i, scene in scenes.items():
        for cs in scene.concepts.values():
            for c in cs:
                if c in col:
                    features[i, col[c]] = 1
    return features
