import math

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

from concepts import _replace_tokens
from diagnose import linear_probe, tree_probe


def _feature_slic(normed, grid, n_seeds=36, spatial_weight=1.0, n_iters=10):
    """Batched GPU Feature-SLIC: partition ``[B, R, D]`` unit patch features into compact superpixels.

    Minimizes ``(1 - cos(f_p, mu_k)) + spatial_weight * ||coord_p - mu_coord_k||^2`` from a regular
    grid of seeds, so superpixels align with semantic boundaries while staying spatially compact
    (preventing distant identical objects from merging).
    """
    b, r, _ = normed.shape
    rows, cols = grid
    gy = min(max(2, round(math.sqrt(n_seeds * rows / max(cols, 1)))), max(2, rows // 2))
    gx = min(max(2, round(n_seeds / gy)), max(2, cols // 2))
    k = gy * gx

    ys = torch.linspace(0.0, 1.0, rows, device=normed.device, dtype=normed.dtype)
    xs = torch.linspace(0.0, 1.0, cols, device=normed.device, dtype=normed.dtype)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    coords = torch.stack([yy.reshape(-1), xx.reshape(-1)], dim=-1)  # [R, 2]

    sy = torch.linspace(0, rows - 1, gy + 2, device=normed.device)[1:-1].round().long()
    sx = torch.linspace(0, cols - 1, gx + 2, device=normed.device)[1:-1].round().long()
    syy, sxx = torch.meshgrid(sy, sx, indexing="ij")
    seed_idx = (syy.reshape(-1) * cols + sxx.reshape(-1)).clamp(0, r - 1)  # [K]

    mu_f = normed[:, seed_idx]  # [B, K, D]
    mu_c = coords[seed_idx][None].expand(b, -1, -1)  # [B, K, 2]
    coords_b = coords[None].expand(b, -1, -1)

    assign = torch.zeros(b, r, dtype=torch.long, device=normed.device)
    for _ in range(n_iters):
        feat_dist = 1.0 - torch.bmm(normed, mu_f.transpose(1, 2))
        coord_dist = ((coords[None, :, None, :] - mu_c[:, None, :, :]) ** 2).sum(-1)
        assign = (feat_dist + spatial_weight * coord_dist).argmin(dim=-1)

        oh = F.one_hot(assign, k).to(normed.dtype)  # [B, R, K]
        counts = oh.sum(dim=1)  # [B, K]
        non_empty = counts > 0
        new_f = F.normalize(torch.bmm(oh.transpose(1, 2), normed), dim=-1)
        new_c = torch.bmm(oh.transpose(1, 2), coords_b) / counts.clamp(min=1).unsqueeze(-1)
        mu_f = torch.where(non_empty.unsqueeze(-1), new_f, mu_f)
        mu_c = torch.where(non_empty.unsqueeze(-1), new_c, mu_c)

    return assign.cpu().numpy()


def _split_connected(assign_1d, rows, cols):
    """Ensure every superpixel label is a single 4-connected component, returning ``[rows, cols]`` ints."""
    grid = assign_1d.reshape(rows, cols)
    out = np.full((rows, cols), -1, dtype=np.int64)
    next_id = 0
    for lbl in np.unique(grid):
        labeled, n_comp = ndimage.label(grid == lbl)
        for cid in range(1, n_comp + 1):
            out[labeled == cid] = next_id
            next_id += 1
    return out, next_id


def _rag_merge(labels_2d, n_init, normed_np, min_patches=2, merge_sim=0.55):
    """Merge tiny fragments and semantically similar adjacent superpixels on the 4-neighbour RAG.

    Works on the entire image with no foreground/background or border heuristics: uniform background
    patches (sky, skin, floor) naturally merge into one region while distinct touching objects or
    border confounders stay separate.
    """
    rows, cols = labels_2d.shape
    flat_lbl = labels_2d.ravel()
    d = normed_np.shape[1]

    feat_sum = np.zeros((n_init, d), dtype=np.float64)
    np.add.at(feat_sum, flat_lbl, normed_np)
    sizes = np.bincount(flat_lbl, minlength=n_init).astype(np.int64)
    alive = sizes > 0

    def unit(vec):
        nrm = float(np.linalg.norm(vec))
        return vec / nrm if nrm > 1e-8 else vec

    means = np.zeros_like(feat_sum)
    for u in range(n_init):
        if alive[u]:
            means[u] = unit(feat_sum[u])

    # Build 4-neighbour Region Adjacency Graph
    adj = [set() for _ in range(n_init)]
    for a, b in ((labels_2d[:, :-1], labels_2d[:, 1:]), (labels_2d[:-1, :], labels_2d[1:, :])):
        diff = a != b
        for u, v in zip(a[diff].tolist(), b[diff].tolist()):
            adj[u].add(v)
            adj[v].add(u)

    parent = list(range(n_init))

    def find(u):
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    def merge(u, v):
        """Merge ``v`` into ``u``."""
        parent[v] = u
        alive[v] = False
        feat_sum[u] += feat_sum[v]
        sizes[u] += sizes[v]
        means[u] = unit(feat_sum[u])
        adj[u].discard(v)
        for nbr in list(adj[v]):
            if nbr == u:
                continue
            adj[nbr].discard(v)
            adj[nbr].add(u)
            adj[u].add(nbr)
        adj[v].clear()

    # Pass 1: absorb tiny (< min_patches) fragments into their most semantically similar neighbour
    tiny_order = sorted((u for u in range(n_init) if alive[u] and sizes[u] < min_patches), key=lambda u: sizes[u])
    for u in tiny_order:
        u = find(u)
        if not alive[u] or sizes[u] >= min_patches or not adj[u]:
            continue
        best_v = max(adj[u], key=lambda v: float(np.dot(means[u], means[v])))
        merge(best_v, u)

    # Pass 2: greedily merge the most similar adjacent pair while cosine similarity >= merge_sim
    while True:
        best_sim = merge_sim
        best_pair = None
        for u in range(n_init):
            if not alive[u]:
                continue
            for v in adj[u]:
                if v > u and alive[v]:
                    sim = float(np.dot(means[u], means[v]))
                    if sim >= best_sim:
                        best_sim = sim
                        best_pair = (u, v)
        if best_pair is None:
            break
        merge(best_pair[0], best_pair[1])

    # Remap to contiguous region IDs 0..K-1
    roots = [u for u in range(n_init) if alive[u]]
    remap = {u: idx for idx, u in enumerate(roots)}
    out = np.empty(rows * cols, dtype=np.int64)
    for i, lbl in enumerate(flat_lbl):
        out[i] = remap[find(int(lbl))]
    return out, len(roots)


def partition_regions(tokens, grid, patch_attr=None, n_seeds=36, spatial_weight=1.0, n_iters=10,
                      merge_sim=0.55, min_patches=None, max_regions=10, min_density=0.5, min_share=0.25):
    """Domain-agnostic whole-image region discovery via Feature-SLIC + semantic RAG merge + attribution.

    Makes **no** border-is-background or isolated-object assumptions (so it handles CLEVR, ImageNet,
    dermoscopic lesions, edge rulers, and background confounders alike):

    1. **Feature-SLIC**: partitions per-image centered, normalized patch tokens into compact superpixels.
    2. **Semantic RAG merge**: merges adjacent superpixels whose mean cosine similarity is at least
       ``merge_sim`` (uniform backgrounds merge into one region while distinct touching objects and
       border confounders stay separate).
    3. **Attribution filter** (when ``patch_attr`` is given): keeps every region whose per-patch
       attribution density is at least ``min_density`` times the image average **or** whose total
       attribution share is at least ``min_share`` (so large background confounders that the model
       genuinely relies on are kept, while unattributed background is dropped), ranked by descending
       attribution.

    Args:
        tokens (torch.Tensor): ``[B, R, D]`` spatial patch tokens.
        grid (tuple[int, int]): Patch grid ``(rows, cols)``.
        patch_attr (torch.Tensor, optional): ``[B, R]`` non-negative per-patch classifier attribution.
        n_seeds (int): Initial SLIC grid seeds per image.
        spatial_weight (float): Spatial compactness weight in Feature-SLIC.
        n_iters (int): Feature-SLIC iterations.
        merge_sim (float): Cosine similarity threshold for merging adjacent superpixels.
        min_patches (int | None): Minimum patch count before absorbing tiny fragments (defaults to
            ``max(2, round(0.003 * R))``).
        max_regions (int): Maximum regions kept per image.
        min_density (float): Minimum attribution density relative to image mean to keep a region.
        min_share (float): Minimum total attribution share to keep a region regardless of area.

    Returns:
        tuple[torch.Tensor, list[list[float]]]: ``(regions [B, R] long, attr_shares)`` where region
        ``-1`` is unattributed background and ``0..K-1`` are ordered by descending attribution (or
        size when ``patch_attr`` is None).
    """
    rows, cols = grid
    r = rows * cols
    if min_patches is None:
        min_patches = max(2, round(0.003 * r))

    centered = tokens.float() - tokens.float().mean(dim=1, keepdim=True)
    normed = F.normalize(centered, dim=-1)
    assign_batch = _feature_slic(normed, grid, n_seeds=n_seeds, spatial_weight=spatial_weight, n_iters=n_iters)
    normed_cpu = normed.detach().cpu().numpy()
    attr_cpu = patch_attr.detach().float().cpu().numpy() if patch_attr is not None else None

    out_regions = []
    out_shares = []
    for b in range(len(tokens)):
        labels_2d, n_init = _split_connected(assign_batch[b], rows, cols)
        merged, n_reg = _rag_merge(labels_2d, n_init, normed_cpu[b], min_patches=min_patches, merge_sim=merge_sim)
        sizes = np.bincount(merged, minlength=n_reg).astype(np.float64)

        if attr_cpu is not None:
            pa = np.maximum(attr_cpu[b], 0.0)
            reg_attr = np.bincount(merged, weights=pa, minlength=n_reg).astype(np.float64)
            total_attr = float(reg_attr.sum())
            if total_attr > 1e-12:
                shares = reg_attr / total_attr
                rel_density = shares / np.maximum(sizes / float(r), 1e-12)
                kept = [u for u in range(n_reg) if (rel_density[u] >= min_density) or (shares[u] >= min_share)]
                if not kept:
                    kept = [int(np.argmax(reg_attr))]
                kept.sort(key=lambda u: reg_attr[u], reverse=True)
                kept = kept[:max_regions]
                region_shares = [float(shares[u]) for u in kept]
            else:
                kept = sorted(range(n_reg), key=lambda u: sizes[u], reverse=True)[:max_regions]
                region_shares = [0.0 for _ in kept]
        else:
            kept = sorted(range(n_reg), key=lambda u: sizes[u], reverse=True)[:max_regions]
            region_shares = [float(sizes[u] / r) for u in kept]

        final = torch.full((r,), -1, dtype=torch.long)
        for new_id, old_id in enumerate(kept):
            final[torch.from_numpy(merged == old_id)] = new_id
        out_regions.append(final)
        out_shares.append(region_shares)

    return torch.stack(out_regions), out_shares


def _pool_region(z_region, mode="top2"):
    """Pool ``[P, C]`` patch SAE codes of one region into a single ``[C]`` concept strength vector."""
    if mode == "max" or len(z_region) == 1:
        return z_region.amax(0)
    if mode == "mean":
        return z_region.mean(0)
    if mode == "top2":
        k = min(2, len(z_region))
        return z_region.topk(k, dim=0).values.mean(0)
    raise ValueError(f"unknown pool mode {mode!r}; expected 'top2', 'max', or 'mean'")


def extract_regions(model, loader, layer, device, sae=None, region_layer=None, filter_attr=True,
                    pool="top2", n_seeds=36, spatial_weight=1.0, n_iters=10, merge_sim=0.55,
                    min_patches=None, max_regions=10, min_density=0.5, min_share=0.25):
    """Discover domain-agnostic regions over a split and (optionally) pool SAE concepts per region.

    Uses Feature-SLIC + semantic RAG merging across the entire image, then (when ``filter_attr=True``)
    keeps the regions that carry the classifier's own patch attribution (straight-through SAE
    ``|z * grad|`` when ``sae`` is given, else ``|tokens * grad|``).

    Args:
        model (toolbox.torch.VisionModel): The classifier.
        loader (DataLoader): Unshuffled loader (outputs follow its order).
        layer (str): Layer where the SAE encodes patch concepts (and default layer for region discovery).
        device (torch.device): Device to run on.
        sae (toolbox.torch.SparseAutoencoder, optional): If given, pools SAE concept strengths per region
            and uses straight-through SAE attribution for region filtering.
        region_layer (str, optional): Separate layer whose tokens drive Feature-SLIC + RAG merging.
        filter_attr (bool): Filter whole-image regions by classifier attribution (default True).
        pool (str): Per-region concept pooling: ``"top2"`` (mean of top-2 patches, default), ``"max"``,
            or ``"mean"``.
        n_seeds, spatial_weight, n_iters, merge_sim, min_patches, max_regions, min_density, min_share:
            Passed to `partition_regions`.

    Returns:
        dict: ``regions`` ``[N, R]`` long (``-1`` dropped unattributed background, ``0..K-1`` ranked
        by descending attribution), ``grid`` ``(rows, cols)``, ``n_regions`` ``[N]`` long, ``logits``
        ``[N, classes]``, ``labels`` ``[N]``, plus flat region-table tensors of length
        ``M = sum(n_regions)``: ``image_idx``, ``region_id``, ``area``, ``attr_share``, ``cy``,
        ``cx``, ``y_bottom``, and (when ``sae`` is given) ``strength`` ``[M, C]``.
    """
    model.eval()
    if sae is not None:
        sae.eval()
    reg_layer = region_layer or layer

    all_regions, all_logits, all_labels = [], [], []
    image_idx, region_id, area_list, share_list = [], [], [], []
    cy_list, cx_list, ybot_list, strength_list = [], [], [], []
    grid = None
    offset = 0

    for batch in loader:
        x = batch["image"].to(device)
        captured = {}

        if filter_attr:
            def sae_hook(activation):
                tokens, g = model.spatial_tokens(activation)
                captured["grid"] = g
                captured["layer_tokens"] = tokens.detach()
                if sae is not None:
                    with torch.no_grad():
                        z = sae.encode(tokens.float().reshape(-1, tokens.shape[-1])).view(len(x), tokens.shape[1], -1)
                    z = z.requires_grad_()
                    captured["z"] = z
                    part = z @ sae.W_dec
                    return _replace_tokens(model, activation, tokens + (part - part.detach()).to(tokens.dtype))
                t = tokens.detach().requires_grad_()
                captured["t"] = t
                return _replace_tokens(model, activation, t)

            interventions = {layer: sae_hook}
            if reg_layer != layer:
                def reg_hook(activation):
                    rt, rg = model.spatial_tokens(activation)
                    captured["reg_tokens"] = rt.detach()
                    captured["reg_grid"] = rg
                    return activation
                interventions[reg_layer] = reg_hook

            with torch.enable_grad(), model.intervene(interventions):
                logits = model(x)
                target = logits.argmax(-1)
                score = (logits[torch.arange(len(target), device=logits.device), target] - logits.mean(-1)).sum()
                leaf = captured["z"] if sae is not None else captured["t"]
                grad = torch.autograd.grad(score, leaf)[0]
            patch_attr = (leaf.detach().float() * grad.detach().float()).abs().sum(-1)  # [B, R]
            z = captured["z"].detach() if sae is not None else None
            grid = captured["grid"]
            cut_tokens = captured.get("reg_tokens", captured["layer_tokens"])
            if "reg_grid" in captured and captured["reg_grid"] != grid:
                raise ValueError(f"region_layer grid {captured['reg_grid']} does not match layer grid {grid}")
        else:
            with torch.no_grad():
                out = model.run_with_features(x, layers=sorted({layer, reg_layer}))
                logits = out.logits
                tokens, grid = model.spatial_tokens(out.features[layer])
                cut_tokens, reg_grid = model.spatial_tokens(out.features[reg_layer])
                if reg_grid != grid:
                    raise ValueError(f"region_layer grid {reg_grid} does not match layer grid {grid}")
                z = (sae.encode(tokens.float().reshape(-1, tokens.shape[-1])).view(len(x), tokens.shape[1], -1)
                     if sae is not None else None)
            patch_attr = None

        rows, cols = grid
        r = rows * cols
        batch_regions, batch_shares = partition_regions(
            cut_tokens, grid, patch_attr=patch_attr, n_seeds=n_seeds, spatial_weight=spatial_weight,
            n_iters=n_iters, merge_sim=merge_sim, min_patches=min_patches, max_regions=max_regions,
            min_density=min_density, min_share=min_share,
        )

        ys = torch.arange(rows, dtype=torch.float32) / max(rows - 1, 1)
        xs = torch.arange(cols, dtype=torch.float32) / max(cols - 1, 1)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        yy_flat, xx_flat = yy.reshape(-1), xx.reshape(-1)

        for b in range(len(x)):
            reg = batch_regions[b]
            shares = batch_shares[b]
            for rid, sh in enumerate(shares):
                mask = reg == rid
                if not mask.any():
                    continue
                image_idx.append(offset + b)
                region_id.append(rid)
                area_list.append(float(mask.sum().item()) / r)
                share_list.append(sh)
                cy_list.append(float(yy_flat[mask].mean().item()))
                cx_list.append(float(xx_flat[mask].mean().item()))
                ybot_list.append(float(yy_flat[mask].max().item()))
                if z is not None:
                    strength_list.append(_pool_region(z[b, mask.to(z.device)], mode=pool).cpu())

        all_regions.append(batch_regions)
        all_logits.append(logits.detach().cpu())
        all_labels.append(torch.as_tensor(batch["label"]))
        offset += len(x)

    regions = torch.cat(all_regions)
    n_regions = (regions.amax(dim=1) + 1).clamp(min=0)
    result = {
        "regions": regions,
        "grid": grid,
        "n_regions": n_regions,
        "logits": torch.cat(all_logits),
        "labels": torch.cat(all_labels),
        "image_idx": torch.tensor(image_idx, dtype=torch.long),
        "region_id": torch.tensor(region_id, dtype=torch.long),
        "area": torch.tensor(area_list, dtype=torch.float32),
        "attr_share": torch.tensor(share_list, dtype=torch.float32),
        "cy": torch.tensor(cy_list, dtype=torch.float32),
        "cx": torch.tensor(cx_list, dtype=torch.float32),
        "y_bottom": torch.tensor(ybot_list, dtype=torch.float32),
    }
    if sae is not None:
        c = sae.cfg.n_latents
        result["strength"] = torch.stack(strength_list) if strength_list else torch.zeros(0, c)
    return result


@torch.no_grad()
def region_faithfulness(model, loader, layer, regions, device):
    """Verify whether the classifier's decision lives inside the discovered regions.

    Mean-ablates dropped patches (``regions == -1``) to measure ``regions_only`` fidelity & accuracy,
    and mean-ablates kept region patches (``regions >= 0``) to measure ``background_only``.
    """
    model.eval()
    base_preds, labels = [], []
    patch_sum, count = None, 0
    for batch in loader:
        x = batch["image"].to(device)
        out = model.run_with_features(x, layers=[layer])
        base_preds.append(out.logits.argmax(-1).cpu())
        labels.append(torch.as_tensor(batch["label"]))
        tokens, _ = model.spatial_tokens(out.features[layer])
        s = tokens.double().sum(0).cpu()
        patch_sum = s if patch_sum is None else patch_sum + s
        count += len(x)
    base_preds = torch.cat(base_preds)
    labels = torch.cat(labels)
    patch_mean = (patch_sum / max(count, 1)).unsqueeze(0).to(device)

    def eval_mode(keep_regions):
        preds, offset = [], 0
        for batch in loader:
            x = batch["image"].to(device)
            reg_b = regions[offset:offset + len(x)].to(device)
            offset += len(x)
            keep = (reg_b >= 0) if keep_regions else (reg_b < 0)

            def fn(activation):
                tokens, _ = model.spatial_tokens(activation)
                mean = patch_mean.to(tokens.dtype).expand_as(tokens)
                edited = torch.where(keep[:, :, None], tokens, mean)
                return _replace_tokens(model, activation, edited)

            with model.intervene({layer: fn}):
                preds.append(model(x).argmax(-1).cpu())
        preds = torch.cat(preds)
        return {
            "fidelity": (preds == base_preds).float().mean().item(),
            "accuracy": (preds == labels).float().mean().item(),
        }

    n_reg = (regions.amax(dim=1) + 1).clamp(min=0).float()
    fg_share = (regions >= 0).float().mean(dim=1)
    return {
        "base_acc": (base_preds == labels).float().mean().item(),
        "mean_regions": n_reg.mean().item(),
        "min_regions": int(n_reg.min().item()),
        "max_regions": int(n_reg.max().item()),
        "mean_fg_area": fg_share.mean().item(),
        "regions_only": eval_mode(keep_regions=True),
        "background_only": eval_mode(keep_regions=False),
    }


def _region_bag_and_pairs(reg_out, concept_ids, thresholds):
    """Build image-level ``[N, C]`` concept bag (any region has c) and ``[N, C*(C-1)/2]`` same-region
    pair features (some region has BOTH c1 and c2) from `extract_regions` output."""
    n_img = len(reg_out["logits"])
    m = len(concept_ids)
    c_idx = torch.tensor(concept_ids, dtype=torch.long)
    thresh = torch.as_tensor(thresholds, dtype=torch.float32)

    if len(reg_out["strength"]) == 0:
        return torch.zeros(n_img, m), torch.zeros(n_img, m * (m - 1) // 2)

    r_on = reg_out["strength"][:, c_idx].float() > thresh[None, :]  # [M, m] bool
    img_idx = reg_out["image_idx"]

    bag = torch.zeros(n_img, m, dtype=torch.float32)
    bag.index_add_(0, img_idx, r_on.float())
    bag = (bag > 0).float()

    pairs = []
    for i in range(m):
        for j in range(i + 1, m):
            both = (r_on[:, i] & r_on[:, j]).float()
            p_img = torch.zeros(n_img, dtype=torch.float32)
            p_img.index_add_(0, img_idx, both)
            pairs.append((p_img > 0).float())
    pair_mat = torch.stack(pairs, dim=1) if pairs else torch.zeros(n_img, 0)
    return bag, pair_mat


def binding_ceiling(reg_train, reg_test, concept_ids, threshold=0.0, tree_depth=4):
    """Measure how much test fidelity & accuracy is recovered by binding concepts to the same region.

    Compares linear and depth-``tree_depth`` CART probes predicting the classifier's output from:
    1. **Continuous region max** (``max_r strength(r, c)`` — sanity check against binary threshold);
    2. **Image bag** (``exists r: c(r)`` — no object binding, analogous to global ``amax``);
    3. **Region-bound pairs** (``exists r: c(r)`` plus ``exists r: c1(r) & c2(r)``).

    Args:
        reg_train (dict): `extract_regions` output on ``train`` (with ``sae``).
        reg_test (dict): `extract_regions` output on ``test`` (with ``sae``).
        concept_ids (Sequence[int]): Concept indices in the layer's SAE.
        threshold (float | torch.Tensor): Scalar threshold (e.g. ``0.0`` for BatchTopK ``z > 0``, or
            per-concept thresholds ``[len(concept_ids)]``).
        tree_depth (int): Max depth of the CART probe.

    Returns:
        dict: Linear and tree train/test fidelity and test accuracy for each feature set.
    """
    concept_ids = list(concept_ids)
    pred_tr = reg_train["logits"].argmax(-1)
    pred_te = reg_test["logits"].argmax(-1)
    labels_te = reg_test["labels"]

    if isinstance(threshold, (int, float)):
        thresholds = torch.full((len(concept_ids),), float(threshold))
    else:
        thresholds = torch.as_tensor(threshold, dtype=torch.float32)

    bag_tr, pair_tr = _region_bag_and_pairs(reg_train, concept_ids, thresholds)
    bag_te, pair_te = _region_bag_and_pairs(reg_test, concept_ids, thresholds)

    def reg_cont_max(reg_out):
        n_img = len(reg_out["logits"])
        out = np.zeros((n_img, len(concept_ids)), dtype=np.float32)
        if len(reg_out["strength"]) > 0:
            vals = reg_out["strength"][:, concept_ids].float().cpu().numpy()
            np.maximum.at(out, reg_out["image_idx"].cpu().numpy(), vals)
        return torch.from_numpy(out)

    cont_tr, cont_te = reg_cont_max(reg_train), reg_cont_max(reg_test)

    rows = [
        (f"Region max continuous (D={len(concept_ids)})", cont_tr, cont_te),
        (f"Region bag binary, no binding (D={bag_tr.shape[1]})", bag_tr, bag_te),
        (f"Region bag + same-region pairs (D={bag_tr.shape[1] + pair_tr.shape[1]})",
         torch.cat([bag_tr, pair_tr], dim=1), torch.cat([bag_te, pair_te], dim=1)),
    ]

    print(f"Region binding ceiling (tree depth={tree_depth})")
    print(f"  {'Features':<50} {'Lin tr/te fid (acc)':<24} {'Tree tr/te fid (acc)'}")
    results = {}
    for label, xtr, xte in rows:
        l_tr, l_te = linear_probe(xtr, pred_tr, xte)
        t_tr, t_te = tree_probe(xtr, pred_tr, xte, max_depth=tree_depth)
        res = {
            "linear": {
                "train_fidelity": (l_tr == pred_tr).float().mean().item(),
                "test_fidelity": (l_te == pred_te).float().mean().item(),
                "test_accuracy": (l_te == labels_te).float().mean().item(),
            },
            "tree": {
                "train_fidelity": (t_tr == pred_tr).float().mean().item(),
                "test_fidelity": (t_te == pred_te).float().mean().item(),
                "test_accuracy": (t_te == labels_te).float().mean().item(),
            },
        }
        results[label] = res
        lin, tr = res["linear"], res["tree"]
        print(f"  {label:<50} "
              f"{lin['train_fidelity']:5.1%}/{lin['test_fidelity']:5.1%} ({lin['test_accuracy']:5.1%})    "
              f"{tr['train_fidelity']:5.1%}/{tr['test_fidelity']:5.1%} ({tr['test_accuracy']:5.1%})")
    return results
