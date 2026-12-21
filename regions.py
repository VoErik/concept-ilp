import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

from concepts import _replace_tokens
from diagnose import linear_probe, tree_probe


def _fiedler(w, seed=0):
    """Second-largest eigenpair of the normalized affinity ``S = D^{-1/2} W D^{-1/2}`` and the
    corresponding normalized-cut vector ``y = D^{-1/2} v_1``.

    Uses exact `torch.linalg.eigh` for small graphs (``m <= 384``) and GPU-friendly shifted block
    subspace iteration (width 4 + Rayleigh-Ritz) for larger patch grids (e.g. 37x37 = 1369).
    """
    m = w.shape[0]
    d = w.sum(dim=1).clamp(min=1e-8)
    inv_sqrt_d = d.rsqrt()
    s = w * inv_sqrt_d[:, None] * inv_sqrt_d[None, :]
    s = 0.5 * (s + s.T)

    if m <= 384:
        evals, evecs = torch.linalg.eigh(s)
        lam = float(evals[-2].item())
        v1 = evecs[:, -2]
        return lam, inv_sqrt_d * v1

    v0 = d.sqrt()
    v0 = v0 / v0.norm().clamp(min=1e-8)
    q_dim = min(4, m - 1)
    gen = torch.Generator(device=w.device).manual_seed(seed)
    q = torch.randn(m, q_dim, device=w.device, dtype=w.dtype, generator=gen)
    q = q - v0[:, None] * (v0 @ q)[None, :]
    q, _ = torch.linalg.qr(q)

    # Shift M = 0.5 * (I + S) so eigenvalues lie in [0, 1] with identical eigenvectors.
    for _ in range(35):
        q = 0.5 * (q + s @ q)
        q = q - v0[:, None] * (v0 @ q)[None, :]
        q, _ = torch.linalg.qr(q)

    h = q.T @ (s @ q)
    h = 0.5 * (h + h.T)
    evals, evecs = torch.linalg.eigh(h)
    lam = float(evals[-1].item())
    v1 = q @ evecs[:, -1]
    return lam, inv_sqrt_d * v1


def _connected_components(indices_1d, rows, cols):
    """Split a 1D array of flat patch indices into 4-connected components (list of 1D numpy arrays)."""
    if len(indices_1d) == 0:
        return []
    mask_2d = np.zeros((rows, cols), dtype=bool)
    mask_2d[indices_1d // cols, indices_1d % cols] = True
    labeled, n_comp = ndimage.label(mask_2d)
    flat_labels = labeled.ravel()
    return [np.flatnonzero(flat_labels == cid) for cid in range(1, n_comp + 1)]


def maskcut_image(tokens, grid, tau_fg=0.20, tau_split=0.45, max_regions=10, min_patches=None,
                  max_area=0.45, max_border=0.45, max_ncut_fg=0.40, split_ncut=0.25,
                  foreground=None, eps=1e-5):
    """Discover individual object regions in one image via centered two-stage MaskCut.

    1. **Center patch tokens** across the image (removing ViT cone anisotropy so object vs.
       background and distinct touching objects separate cleanly).
    2. **Outer foreground loop**: iteratively cuts foreground from background using ``tau_fg``,
       always picking the non-background side (smaller border overlap) and extracting *all* of its
       connected components (so isolated objects are never dropped).
    3. **Recursive object split**: recursively applies Normalized Cut with a tighter threshold
       ``tau_split`` inside each foreground blob (largest first) whenever ``1 - lambda_1 <= split_ncut``,
       splitting touching/merged objects into individual instances while keeping cohesive objects intact.

    Args:
        tokens (torch.Tensor): ``[R, D]`` spatial patch tokens for one image.
        grid (tuple[int, int]): Patch grid ``(rows, cols)`` with ``rows * cols == R``.
        tau_fg (float): Centered cosine similarity threshold for foreground vs. background graph.
        tau_split (float): Centered cosine similarity threshold for splitting touching objects.
        max_regions (int): Maximum regions to extract.
        min_patches (int | None): Minimum patch count per region (defaults to ``max(2, round(0.003 * R))``).
        max_area (float): Reject foreground blobs covering more than this share of patches.
        max_border (float): Reject foreground blobs covering more than this share of border patches.
        max_ncut_fg (float): Stop outer foreground extraction when ``1 - lambda_1 > max_ncut_fg``.
        split_ncut (float): Recursively split a foreground blob when its internal ``1 - lambda_1 <= split_ncut``.
        foreground (torch.Tensor, optional): ``[R]`` bool pre-computed foreground mask (skips outer loop).
        eps (float): Floor edge weight for disconnected patch pairs.

    Returns:
        torch.Tensor: ``[R]`` long on CPU, region index ``0..K-1`` (largest first) or ``-1`` for background.
    """
    rows, cols = grid
    r = rows * cols
    if min_patches is None:
        min_patches = max(2, round(0.003 * r))

    centered = tokens.float() - tokens.float().mean(dim=0, keepdim=True)
    normed = F.normalize(centered, dim=-1)
    sim = normed @ normed.T

    border = np.zeros(r, dtype=bool)
    b2d = border.reshape(rows, cols)
    b2d[0, :] = b2d[-1, :] = b2d[:, 0] = b2d[:, -1] = True
    border_total = float(border.sum())

    # Stage 1: foreground connected blobs
    fg_blobs = []
    if foreground is not None:
        fg_idx = np.flatnonzero(foreground.detach().cpu().numpy().astype(bool))
        for comp in _connected_components(fg_idx, rows, cols):
            if len(comp) >= min_patches:
                fg_blobs.append(comp)
    else:
        w_fg = torch.where(sim >= tau_fg, torch.ones_like(sim), torch.full_like(sim, eps))
        w_fg.fill_diagonal_(1.0)
        active = torch.ones(r, dtype=torch.bool, device=tokens.device)
        for it in range(6):
            idx = active.nonzero().flatten()
            if len(idx) < max(min_patches, 2):
                break
            lam, y = _fiedler(w_fg[idx][:, idx], seed=it)
            if 1.0 - lam > max_ncut_fg:
                break

            pos_idx = idx[y >= 0].cpu().numpy()
            neg_idx = idx[y < 0].cpu().numpy()
            if len(pos_idx) == 0 or len(neg_idx) == 0:
                break
            pos_border = float(border[pos_idx].sum()) / border_total
            neg_border = float(border[neg_idx].sum()) / border_total
            if abs(pos_border - neg_border) > 0.02:
                chosen = pos_idx if pos_border < neg_border else neg_idx
            else:
                chosen = pos_idx if len(pos_idx) <= len(neg_idx) else neg_idx

            active[torch.from_numpy(chosen).to(tokens.device)] = False
            for comp in _connected_components(chosen, rows, cols):
                n_comp = len(comp)
                if n_comp < min_patches:
                    continue
                if n_comp / float(r) > max_area or float(border[comp].sum()) / border_total > max_border:
                    continue
                fg_blobs.append(comp)

    # Stage 2: recursively split multi-object foreground blobs (largest first)
    w_split = torch.where(sim >= tau_split, torch.ones_like(sim), torch.full_like(sim, eps))
    w_split.fill_diagonal_(1.0)

    queue = list(fg_blobs)
    final = []
    split_seed = 0
    while queue:
        queue.sort(key=len)
        comp = queue.pop()
        if len(comp) < 2 * min_patches or len(final) + len(queue) + 1 >= max_regions:
            final.append(comp)
            continue

        comp_t = torch.from_numpy(comp).to(tokens.device)
        lam, y = _fiedler(w_split[comp_t][:, comp_t], seed=split_seed)
        split_seed += 1
        if 1.0 - lam > split_ncut:
            final.append(comp)
            continue

        y_np = y.cpu().numpy()
        parts = []
        for side_mask in (y_np >= 0, y_np < 0):
            for sub in _connected_components(comp[side_mask], rows, cols):
                if len(sub) >= min_patches:
                    parts.append(sub)
        if len(parts) <= 1:
            final.append(comp)
        else:
            queue.extend(parts)

    final.sort(key=len, reverse=True)
    final = final[:max_regions]
    out = torch.full((r,), -1, dtype=torch.long)
    for rid, patches in enumerate(final):
        out[torch.from_numpy(patches)] = rid
    return out


def sae_foreground(z, max_commonness=0.5, min_active=1):
    """Optional unsupervised foreground mask ``[B, R]`` bool from patch SAE activations ``[B, R, C]``.

    Marks a patch as foreground when at least ``min_active`` latents fire AND its activation-weighted
    mean within-image concept frequency (commonness) is at most ``max_commonness`` (background
    concepts cover most patches and score high).
    """
    on = (z > 0).float()
    active_count = on.sum(-1)
    freq = on.mean(dim=1, keepdim=True)  # [B, 1, C]
    common = (z.clamp(min=0) * freq).sum(-1) / z.clamp(min=0).sum(-1).clamp(min=1e-8)
    return (active_count >= min_active) & (common <= max_commonness)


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


@torch.no_grad()
def extract_regions(model, loader, layer, device, sae=None, region_layer=None, use_sae_recon=False,
                    use_sae_fg=False, pool="top2", tau_fg=0.20, tau_split=0.45, max_regions=10,
                    min_patches=None, max_area=0.45, max_border=0.45, max_ncut_fg=0.40, split_ncut=0.25):
    """Discover unsupervised MaskCut regions over a split and (optionally) pool SAE concepts per region.

    Args:
        model (toolbox.torch.VisionModel): The classifier.
        loader (DataLoader): Unshuffled loader (outputs follow its order).
        layer (str): Layer where the SAE encodes patch concepts (and default layer for region discovery).
        device (torch.device): Device to run on.
        sae (toolbox.torch.SparseAutoencoder, optional): If given, pools SAE concept strengths per region.
        region_layer (str, optional): Separate layer whose tokens drive MaskCut (e.g. an earlier block
            like ``blocks.6`` with sharper local object boundaries while pooling ``blocks.8`` SAE concepts).
        use_sae_recon (bool): Run MaskCut on ``sae(tokens)[0]`` instead of raw ``tokens``.
        use_sae_fg (bool): Pre-filter patches using `sae_foreground` before MaskCut.
        pool (str): Per-region concept pooling: ``"top2"`` (mean of top-2 patches, default), ``"max"``,
            or ``"mean"``.
        tau_fg, tau_split, max_regions, min_patches, max_area, max_border, max_ncut_fg, split_ncut:
            Passed to `maskcut_image`.

    Returns:
        dict: ``regions`` ``[N, R]`` long (``-1`` background, ``0..K-1`` per image), ``grid``
        ``(rows, cols)``, ``n_regions`` ``[N]`` long, ``logits`` ``[N, classes]``, ``labels`` ``[N]``,
        plus flat region-table tensors of length ``M = sum(n_regions)``: ``image_idx``, ``region_id``,
        ``area``, ``cy``, ``cx``, ``y_bottom``, and (when ``sae`` is given) ``strength`` ``[M, C]``.
    """
    model.eval()
    if sae is not None:
        sae.eval()
    reg_layer = region_layer or layer
    read_layers = sorted({layer, reg_layer})

    all_regions, all_logits, all_labels = [], [], []
    image_idx, region_id, area_list, cy_list, cx_list, ybot_list, strength_list = [], [], [], [], [], [], []
    grid = None
    offset = 0

    for batch in loader:
        x = batch["image"].to(device)
        out = model.run_with_features(x, layers=read_layers)
        tokens, grid = model.spatial_tokens(out.features[layer])
        cut_tokens, reg_grid = model.spatial_tokens(out.features[reg_layer])
        if reg_grid != grid:
            raise ValueError(f"region_layer grid {reg_grid} does not match layer grid {grid}")
        rows, cols = grid
        r = rows * cols

        z = None
        if sae is not None:
            flat = tokens.float().reshape(-1, tokens.shape[-1])
            if use_sae_recon:
                recon_flat, z_flat = sae(flat)
                if reg_layer == layer:
                    cut_tokens = recon_flat.view_as(tokens)
            else:
                z_flat = sae.encode(flat)
            z = z_flat.view(len(x), r, -1)

        fg_batch = sae_foreground(z) if (use_sae_fg and z is not None) else None

        ys = torch.arange(rows, dtype=torch.float32) / max(rows - 1, 1)
        xs = torch.arange(cols, dtype=torch.float32) / max(cols - 1, 1)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        yy_flat, xx_flat = yy.reshape(-1), xx.reshape(-1)

        batch_regions = []
        for b in range(len(x)):
            fg = fg_batch[b] if fg_batch is not None else None
            reg = maskcut_image(
                cut_tokens[b], grid, tau_fg=tau_fg, tau_split=tau_split, max_regions=max_regions,
                min_patches=min_patches, max_area=max_area, max_border=max_border,
                max_ncut_fg=max_ncut_fg, split_ncut=split_ncut, foreground=fg,
            )
            batch_regions.append(reg)
            n_reg = int(reg.max().item()) + 1
            for rid in range(n_reg):
                mask = reg == rid
                image_idx.append(offset + b)
                region_id.append(rid)
                area_list.append(float(mask.sum().item()) / r)
                cy_list.append(float(yy_flat[mask].mean().item()))
                cx_list.append(float(xx_flat[mask].mean().item()))
                ybot_list.append(float(yy_flat[mask].max().item()))
                if z is not None:
                    strength_list.append(_pool_region(z[b, mask.to(z.device)], mode=pool).cpu())

        all_regions.append(torch.stack(batch_regions))
        all_logits.append(out.logits.detach().cpu())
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
    """Verify whether the classifier's decision lives inside the discovered unsupervised regions.

    Mean-ablates background patches (``regions == -1``) to measure ``regions_only`` fidelity &
    accuracy, and mean-ablates region patches (``regions >= 0``) to measure ``background_only``.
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
    bag.index_reduce_(0, img_idx, r_on.float(), reduce="amax", include_self=True)

    pairs = []
    for i in range(m):
        for j in range(i + 1, m):
            both = (r_on[:, i] & r_on[:, j]).float()
            p_img = torch.zeros(n_img, dtype=torch.float32)
            p_img.index_reduce_(0, img_idx, both, reduce="amax", include_self=True)
            pairs.append(p_img)
    pair_mat = torch.stack(pairs, dim=1) if pairs else torch.zeros(n_img, 0)
    return bag, pair_mat


def binding_ceiling(reg_train, reg_test, concept_ids, threshold=0.0, tree_depth=4):
    """Measure how much test fidelity & accuracy is recovered by binding concepts to the same region.

    Compares linear and depth-``tree_depth`` CART probes predicting the classifier's output from:
    1. **Image bag** (``exists r: c(r)`` — no object binding, analogous to global ``amax``);
    2. **Region-bound pairs** (``exists r: c(r)`` plus ``exists r: c1(r) & c2(r)``);
    3. **Continuous region max** (``max_r strength(r, c)`` — sanity check against binary threshold).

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

    # Also continuous max over regions for reference
    def reg_cont_max(reg_out):
        n_img = len(reg_out["logits"])
        out = torch.zeros(n_img, len(concept_ids), dtype=torch.float32)
        if len(reg_out["strength"]) > 0:
            vals = reg_out["strength"][:, concept_ids].float()
            out.index_reduce_(0, reg_out["image_idx"], vals, reduce="amax", include_self=True)
        return out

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
