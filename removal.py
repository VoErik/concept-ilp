import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F
from scipy import sparse
from scipy.sparse.linalg import spsolve

from concepts import encode, patch_concepts

NEIGHBOURS = [((-1, -1), 1 / 12), ((-1, 0), 1 / 6), ((-1, 1), 1 / 12), ((0, -1), 1 / 6),
              ((0, 1), 1 / 6), ((1, -1), 1 / 12), ((1, 0), 1 / 6), ((1, 1), 1 / 12)]


def impute(image, mask, noise=0.01, generator=None):
    """ROAD's noisy linear imputation (Rong et al., 2022, "A Consistent and Efficient Evaluation Strategy for
    Attribution Methods"): every masked pixel is the weighted mean of its 8 neighbours (1/6 for direct, 1/12 for
    diagonal ones), solved jointly as one sparse linear system, plus Gaussian noise.

    Args:
        image (torch.Tensor): ``[C, H, W]`` normalized image.
        mask (torch.Tensor): ``[H, W]`` bool, the pixels to replace.
        noise (float): Standard deviation of the noise added to the replaced pixels.
        generator (torch.Generator, optional): Generator of the noise.

    Returns:
        torch.Tensor: The image with the masked pixels replaced.

    Raises:
        ValueError: If every pixel is masked.
    """
    c, h, w = image.shape
    unknown = mask.flatten().nonzero().flatten().numpy()
    if len(unknown) == 0:
        return image.clone()
    if len(unknown) == h * w:
        raise ValueError("the whole image is masked: nothing to impute from")
    index = np.full(h * w, -1)
    index[unknown] = np.arange(len(unknown))
    ys, xs = np.divmod(unknown, w)
    flat = image.reshape(c, -1).double().numpy()
    diagonal, rhs = np.zeros(len(unknown)), np.zeros((len(unknown), c))
    rows, cols, values = [], [], []
    for (dy, dx), weight in NEIGHBOURS:
        ny, nx = ys + dy, xs + dx
        inside = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
        row, neighbour = np.nonzero(inside)[0], ny[inside] * w + nx[inside]
        diagonal[row] += weight
        known = index[neighbour] < 0
        rhs[row[known]] += weight * flat[:, neighbour[known]].T
        rows.append(row[~known])
        cols.append(index[neighbour[~known]])
        values.append(np.full((~known).sum(), -weight))
    system = sparse.csc_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
                               shape=(len(unknown), len(unknown))) + sparse.diags(diagonal)
    solution = spsolve(system.tocsc(), rhs).reshape(len(unknown), c)
    out = image.reshape(c, -1).clone()
    out[:, torch.from_numpy(unknown)] = (torch.from_numpy(solution.T).to(image.dtype)
                                         + noise * torch.randn(c, len(unknown), generator=generator))
    return out.view(c, h, w)


def concept_mask(z, concept, grid, size, rings=1, shift=None):
    """The pixels of the patches where a concept is on, widened by ``rings`` rings of patches, ``[H, W]`` bool.

    Args:
        z (torch.Tensor): ``[R, n_concepts]`` one image's patch concepts (`concepts.patch_concepts`).
        concept (int): The concept.
        grid (tuple[int, int]): Patch grid.
        size (tuple[int, int]): Image ``(H, W)``.
        rings (int): Rings of patches added around the concept's patches.
        shift (tuple[int, int], optional): Move the mask by this many patches (rows, cols), wrapping around.
    """
    patches = (z[:, concept] > 0).float().view(1, 1, *grid)
    if rings:
        patches = F.max_pool2d(patches, 2 * rings + 1, stride=1, padding=rings)
    if shift is not None:
        patches = patches.roll(shift, dims=(2, 3))
    return F.interpolate(patches, size=size, mode="nearest")[0, 0].bool()


def removal_examples(model, saes, data, indices, concepts, present, split="train", rings=1, noise=0.01,
                     shifted=False, batch_size=32, seed=0):
    """New examples for the rule learner: for each image and each of ``concepts`` present in it, the image with
    the patches where the concept is on (`concept_mask`) inpainted (`impute`), read by the classifier and the SAEs.
    Concepts on everywhere in an image leave nothing to impute from and give no example.

    Args:
        model (toolbox.torch.VisionModel): The classifier.
        saes (dict[str, toolbox.torch.SparseAutoencoder]): SAE per layer.
        data (data.Data): The dataset.
        indices (Sequence[int]): Images of ``split``.
        concepts (Sequence[tuple[str, int]]): ``(layer, concept)`` pairs, the columns of ``present``.
        present (torch.Tensor): ``[N, len(concepts)]`` bool on ``split`` (`rules.presence`).
        split (str): The split.
        rings (int): Rings of patches added around a concept's patches.
        noise (float): Noise of the imputation.
        shifted (bool): Move each mask to a random place instead (a control: holes of the same shape that do not
            follow the concept).
        batch_size (int): Edited images per forward pass.
        seed (int): Seed of the noise and the shifts.

    Returns:
        tuple: ``(out, image, column, area)``: `concepts.encode` output on the edited images, and per edited image
        its source image, the column of the removed concept and the share of the image inpainted.
    """
    generator = torch.Generator().manual_seed(seed)
    image, column, area = [], [], []
    device = next(model.parameters()).device
    pool = ThreadPoolExecutor(os.cpu_count())

    def fill(job):
        x, mask, job_seed = job
        return impute(x, mask, noise, torch.Generator().manual_seed(job_seed))

    def batches():
        edited, labels = [], []
        for i in indices:
            x = data.images(split, [i])
            label = getattr(data, split).labels[int(i)]
            codes = {layer: patch_concepts(model, saes[layer], x, layer) for layer in {layer for layer, _ in concepts}}
            jobs = []
            for j, (layer, c) in enumerate(concepts):
                if not present[i, j]:
                    continue
                z, grid = codes[layer]
                shift = tuple(torch.randint(0, n, (1,), generator=generator).item() for n in grid) if shifted else None
                mask = concept_mask(z[0], c, grid, x.shape[-2:], rings, shift)
                if mask.all():
                    continue
                jobs.append((x[0], mask, int(torch.randint(0, 2**31, (1,), generator=generator))))
                area.append(mask.float().mean().item())
                image.append(int(i))
                column.append(j)
                labels.append(label)
            edited += pool.map(fill, jobs)
            while len(edited) >= batch_size:
                yield {"image": torch.stack(edited[:batch_size]), "label": torch.tensor(labels[:batch_size])}
                edited, labels = edited[batch_size:], labels[batch_size:]
        if edited:
            yield {"image": torch.stack(edited), "label": torch.tensor(labels)}

    with pool:
        out = encode(model, saes, batches(), device)
    return out, torch.tensor(image), torch.tensor(column), torch.tensor(area)


def group_removal_examples(model, saes, data, indices, relevant, predicted, concepts, present, split="train",
                           batch_size=32):
    """New examples for the rule learner from removing groups of concepts at their layers (their decoder
    contribution subtracted where they are on, the rest of the activation kept): a single concept is rebuilt by
    the later layers or replaced by the others, a group is not. For an image predicted as class ``k``:

    - all of ``k``'s relevant concepts removed;
    - all of them but one, for each of them present in the image;
    - another class's relevant concepts that are not ``k``'s, for each other class.

    Args:
        model (toolbox.torch.VisionModel): The classifier.
        saes (dict[str, toolbox.torch.SparseAutoencoder]): SAE per layer.
        data (data.Data): The dataset.
        indices (Sequence[int]): Images of ``split``.
        relevant (dict[int, list[tuple[str, int]]]): Per class its relevant ``(layer, concept)`` pairs.
        predicted (torch.Tensor): ``[N]`` the classifier's predictions on ``split``.
        concepts (Sequence[tuple[str, int]]): ``(layer, concept)`` pairs, the columns of ``present``.
        present (torch.Tensor): ``[N, len(concepts)]`` bool on ``split`` (`rules.presence`).
        split (str): The split.
        batch_size (int): Images per forward pass.

    Returns:
        tuple: ``(out, image, kind)``: `concepts.encode` output on the edited images, and per edited image its
        source image and what was removed: ``("all", k)``, ``("all but", (layer, concept))`` or ``("other", m)``.
    """
    edits = []
    for i in map(int, indices):
        k = int(predicted[i])
        own = relevant.get(k, [])
        if own:
            edits.append((i, own, ("all", k)))
        for kept in own:
            if present[i, concepts.index(kept)]:
                edits.append((i, [lc for lc in own if lc != kept], ("all but", kept)))
        for m, theirs in relevant.items():
            other = [lc for lc in theirs if lc not in own]
            if m != k and other:
                edits.append((i, other, ("other", m)))
    labels = getattr(data, split).labels

    def batches():
        for start in range(0, len(edits), batch_size):
            chunk = edits[start:start + batch_size]
            remove = {layer: torch.zeros(len(chunk), sae.cfg.n_latents, dtype=torch.bool) for layer, sae in saes.items()}
            for row, (_, group, _) in enumerate(chunk):
                for layer, c in group:
                    remove[layer][row, c] = True
            yield {"image": data.images(split, [i for i, _, _ in chunk]),
                   "label": torch.tensor([labels[i] for i, _, _ in chunk]), "remove": remove}

    out = encode(model, saes, batches(), next(model.parameters()).device)
    return out, torch.tensor([i for i, _, _ in edits]), [kind for _, _, kind in edits]
