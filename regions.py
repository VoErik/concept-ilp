import torch
import torch.nn.functional as F


def _codes(out, indices=None):
    idx = out["patch_idx"] if indices is None else out["patch_idx"][indices]
    val = out["patch_val"] if indices is None else out["patch_val"][indices]
    return idx.long(), val.float().clamp(min=0)


def concept_frequency(out, n_concepts):
    """Share of a split's patches in which each concept is active, ``[n_concepts]`` (from
    `concepts.encode_dataset` output)."""
    idx, val = _codes(out)
    on = val > 0
    counts = torch.zeros(n_concepts).index_add_(0, idx[on], torch.ones(int(on.sum())))
    return counts / (idx.shape[0] * idx.shape[1])


def commonness(out, n_concepts, scope="image", batch_size=256):
    """How common each patch's code is, ``[N, R]`` in ``[0, 1]``: the activation-weighted mean, over
    the patch's active concepts, of the share of patches in which the concept is active.

    Background covers most of an image, so the concepts that describe it are active in many patches
    and background patches score high; patches of objects score low.

    Args:
        out (dict): `concepts.encode_dataset` output.
        n_concepts (int): The SAE's number of concepts.
        scope (str): ``"image"`` counts the share within the patch's own image, ``"dataset"`` over all
            patches of the split.
        batch_size (int): Images per step.

    Returns:
        torch.Tensor: ``[N, R]``.
    """
    if scope not in ("image", "dataset"):
        raise ValueError(f"scope must be 'image' or 'dataset', not {scope!r}")
    if scope == "dataset":
        frequency = concept_frequency(out, n_concepts)
    n, r, _ = out["patch_idx"].shape
    result = []
    for start in range(0, n, batch_size):
        idx, val = _codes(out, slice(start, start + batch_size))
        if scope == "dataset":
            share = frequency[idx]
        else:
            on = (val > 0).float()
            counts = torch.zeros(len(idx), n_concepts).scatter_add_(1, idx.flatten(1), on.flatten(1)) / r
            share = counts.gather(1, idx.flatten(1)).view(idx.shape)
        result.append((share * val).sum(-1) / val.sum(-1).clamp(min=1e-8))
    return torch.cat(result)


def neighbour_similarity(out, grid, indices=None):
    """Cosine similarity of each patch's code with its right and its lower neighbour.

    Args:
        out (dict): `concepts.encode_dataset` output.
        grid (tuple[int, int]): Patch grid ``(rows, cols)``.
        indices (slice | Sequence[int], optional): The images; None for all.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: ``[n, rows, cols - 1]`` (right) and ``[n, rows - 1, cols]``
        (down).
    """
    rows, cols = grid
    idx, val = _codes(out, indices)
    idx = idx.view(len(idx), rows, cols, -1)
    val = val.view(len(val), rows, cols, -1)
    norm = val.norm(dim=-1).clamp(min=1e-8)

    def cosine(a, b):
        same = (idx[a][..., :, None] == idx[b][..., None, :]).float()
        dot = (val[a][..., :, None] * val[b][..., None, :] * same).sum((-1, -2))
        return dot / (norm[a] * norm[b])

    full = slice(None)
    right = cosine((full, full, slice(None, -1)), (full, full, slice(1, None)))
    down = cosine((full, slice(None, -1)), (full, slice(1, None)))
    return right, down


def find_regions(out, grid, foreground, similarity=0.0, min_patches=2, batch_size=256):
    """Regions of every image: connected foreground patches whose neighbouring codes are similar.

    Two neighbouring foreground patches (4-neighbourhood) are linked if the cosine similarity of
    their codes is at least ``similarity``; a region is a connected set of linked patches. Regions
    with fewer than ``min_patches`` patches are dropped. Nothing but the SAE codes is used.

    Args:
        out (dict): `concepts.encode_dataset` output.
        grid (tuple[int, int]): Patch grid ``(rows, cols)``.
        foreground (torch.Tensor): ``[N, R]`` bool, e.g. ``commonness(...) < threshold``.
        similarity (float): Minimum cosine similarity of linked neighbours; 0 links all neighbouring
            foreground patches.
        min_patches (int): Minimum region size.
        batch_size (int): Images per step.

    Returns:
        torch.Tensor: ``[N, R]`` long, the patch's region in its image (0 the largest, then by size),
        -1 for none.
    """
    rows, cols = grid
    n, r = foreground.shape
    big = r
    result = torch.full((n, r), -1, dtype=torch.long)
    for start in range(0, n, batch_size):
        chunk = slice(start, min(start + batch_size, n))
        fg = foreground[chunk].view(-1, rows, cols)
        right, down = neighbour_similarity(out, grid, chunk)
        link_right = (right >= similarity) & fg[:, :, :-1] & fg[:, :, 1:]
        link_down = (down >= similarity) & fg[:, :-1] & fg[:, 1:]
        label = torch.where(fg, torch.arange(r).view(1, rows, cols), big)
        for _ in range(r):
            new = label.clone()
            new[:, :, :-1] = torch.minimum(new[:, :, :-1], torch.where(link_right, label[:, :, 1:], big))
            new[:, :, 1:] = torch.minimum(new[:, :, 1:], torch.where(link_right, label[:, :, :-1], big))
            new[:, :-1] = torch.minimum(new[:, :-1], torch.where(link_down, label[:, 1:], big))
            new[:, 1:] = torch.minimum(new[:, 1:], torch.where(link_down, label[:, :-1], big))
            if torch.equal(new, label):
                break
            label = new
        for j, image in enumerate(label.flatten(1)):
            ids, inverse, counts = torch.unique(image, return_inverse=True, return_counts=True)
            keep = (ids < big) & (counts >= min_patches)
            order = sorted(keep.nonzero().flatten().tolist(), key=lambda m: -counts[m].item())
            number = torch.full((len(ids),), -1, dtype=torch.long)
            number[order] = torch.arange(len(order))
            result[start + j] = number[inverse]
    return result


def widen(masks, grid, rings=1):
    """Masks over the patch grid widened by ``rings`` rings of patches, ``[..., R]`` bool."""
    if rings == 0:
        return masks
    shape = masks.shape
    flat = masks.reshape(-1, 1, *grid).float()
    return F.max_pool2d(flat, 2 * rings + 1, stride=1, padding=rings).reshape(shape).bool()


def region_masks(regions, grid=None, rings=0):
    """One image's regions as masks, ``[n_regions, R]`` bool, widened by ``rings`` (needs ``grid``)."""
    n = int(regions.max()) + 1
    masks = torch.stack([regions == m for m in range(n)]) if n else torch.zeros(0, len(regions), dtype=torch.bool)
    return widen(masks, grid, rings) if rings else masks


def box_check(regions, owner, n_objects, grid, overlap=0.2):
    """Compare regions with annotated objects (e.g. the CLEVR boxes of `clevr.patch_objects`), as a
    check only.

    An object is found if a region covers at least half of its patches and lies at least half in
    the object's box widened by one ring of patches (where the classifier's evidence for an object
    still reaches).

    Args:
        regions (torch.Tensor): ``[N, R]`` from `find_regions`.
        owner (torch.Tensor): ``[N, R]`` the object each patch shows, -1 for background.
        n_objects (Sequence[int]): Objects per image (also those hidden behind others).
        grid (tuple[int, int]): Patch grid.
        overlap (float): Share of an object's patches a region must cover to count as touching it.

    Returns:
        dict: Per object (lists over all objects in image order) ``image``, ``object``, ``size``
        (patches), ``found`` (bool), ``iou`` (best IoU of a region with the widened box),
        ``touching`` (regions covering at least ``overlap`` of it); per region ``region_image``,
        ``region_size``, ``objects`` (objects it covers at least ``overlap`` of) and ``inside``
        (largest share of its patches in one object's widened box).
    """
    keys = ("image", "object", "size", "found", "iou", "touching", "region_image", "region_size", "objects",
            "inside")
    record = {key: [] for key in keys}
    for i in range(len(regions)):
        masks = region_masks(regions[i])
        objs = torch.zeros(n_objects[i], regions.shape[1], dtype=torch.bool)
        for j in range(n_objects[i]):
            objs[j] = owner[i] == j
        wide = widen(objs, grid, 1)
        cover = (masks[:, None] & objs[None]).sum(-1).float() / objs.sum(-1).clamp(min=1).float()
        near = (masks[:, None] & wide[None]).sum(-1).float()
        within = near / masks.sum(-1, keepdim=True).clamp(min=1).float()
        iou = near / (masks[:, None] | wide[None]).sum(-1).clamp(min=1).float()
        for j in range(len(objs)):
            record["image"].append(i)
            record["object"].append(j)
            record["size"].append(int(objs[j].sum()))
            record["found"].append(bool(((cover[:, j] >= 0.5) & (within[:, j] >= 0.5)).any()))
            record["iou"].append(float(iou[:, j].max()) if len(masks) else 0.0)
            record["touching"].append(int((cover[:, j] >= overlap).sum()))
        for m in range(len(masks)):
            record["region_image"].append(i)
            record["region_size"].append(int(masks[m].sum()))
            record["objects"].append(int((cover[m] >= overlap).sum()))
            record["inside"].append(float(within[m].max()) if len(objs) else 0.0)
    return record
