import copy
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from tqdm import tqdm
from toolbox import OptimizerConfig, ScheduleConfig, save_yaml
from toolbox.torch import Stepper, autocast, create_optimizer, create_scheduler, grad_scaler, save_weights

from concepts import _replace_tokens, find_concept_cluster


@dataclass
class ReplaceEdit:
    """Rule correction: broaden/replace a confounded concept with one or more broader/sibling concepts
    for ``class_id``.

    Example: ``ReplaceEdit(class_id=0, old_concept=23, new_concept=c_cube, keep_concepts=(36,))``
    turns ``class0 :- large_cylinder, gray_cube`` into ``class0 :- large_cylinder, large_cube``.
    ``new_concept`` may be a single ``int`` or a tuple/list of sibling concept IDs (e.g. if an SAE
    split non-gray large cubes across several latents).

    Attributes:
        class_id: Target class whose rule is being corrected.
        old_concept: Confounded/narrow SAE concept index to replace (e.g. *gray cube*).
        new_concept: Broader or sibling SAE concept index(es) to generalize to.
        keep_concepts: Required concepts kept in the rule (ablated in negative counterfactuals to
            prevent shortcut whack-a-mole, and protected from being overwritten during transplant).
    """

    class_id: int
    old_concept: int
    new_concept: int | tuple[int, ...]
    keep_concepts: tuple[int, ...] = ()

    @property
    def new_concepts(self):
        return (self.new_concept,) if isinstance(self.new_concept, int) else tuple(self.new_concept)


@dataclass
class DeleteEdit:
    """Rule correction: remove a spurious concept (and all its correlated twins) from ``class_id``.

    Attributes:
        class_id: Target class whose rule is being corrected.
        bad_concept: Spurious SAE concept index to become invariant to (expanded to its correlated
            cluster automatically).
        keep_concepts: Required concepts kept in the rule (ablated in negative counterfactuals).
        erase_mode: ``"both"`` (LEACE subspace erasure + spatial region clearing, default),
            ``"leace"`` (subspace erasure only), or ``"region"`` (spatial region clearing only).
    """

    class_id: int
    bad_concept: int
    keep_concepts: tuple[int, ...] = ()
    erase_mode: str = "both"


def _replace_with_prefix(model, activation, tokens, prefix=None):
    """Replace spatial ``tokens`` (and optionally ViT prefix tokens) in ``activation``."""
    if activation.dim() == 3:
        n_prefix = activation.shape[1] - tokens.shape[1]
        if prefix is not None and n_prefix > 0:
            pre = prefix.to(device=activation.device, dtype=activation.dtype).expand(len(activation), -1, -1)
        else:
            pre = activation[:, :n_prefix]
        return torch.cat([pre, tokens], dim=1)
    return _replace_tokens(model, activation, tokens)


def freeze_upstream(model, layer, sample_image):
    """Freeze all parameters up to and including ``layer``; keep only strictly downstream parameters
    trainable. Keeps the SAE at ``layer`` 100% drift-free during Phase 3 alignment.

    Works on any ViT or CNN architecture without hardcoding module names by tracing one dummy
    backward pass from a detached leaf inserted at ``layer``.

    Returns:
        tuple[int, int]: ``(n_trainable, n_total)`` parameter counts.
    """
    model.eval()
    for p in model.model.parameters():
        p.requires_grad_(True)
        p.grad = None

    def detach_hook(activation):
        return activation.detach().requires_grad_()

    with torch.enable_grad(), model.intervene({layer: detach_hook}):
        logits = model(sample_image[:1])
        logits.sum().backward()

    trainable, total = 0, 0
    for p in model.model.parameters():
        n = p.numel()
        total += n
        is_downstream = p.grad is not None
        p.requires_grad_(is_downstream)
        p.grad = None
        if is_downstream:
            trainable += n
    return trainable, total


def _dilate_mask(mask_flat, grid, rings=1):
    """Dilate ``[B, R]`` bool patch masks by ``rings`` rings of patches on ``grid``."""
    if not rings:
        return mask_flat
    rows, cols = grid
    m = mask_flat.float().view(-1, 1, rows, cols)
    m = F.max_pool2d(m, 2 * rings + 1, stride=1, padding=rings)
    return m.view(-1, rows * cols).bool()


def _largest_component(mask_2d):
    """Return the largest 4-connected component of a 2D bool mask (or None if empty)."""
    labeled, n_comp = ndimage.label(mask_2d)
    if n_comp == 0:
        return None
    sizes = np.bincount(labeled.ravel())[1:]
    best_id = int(np.argmax(sizes)) + 1
    return labeled == best_id


def _fit_leace_from_moments(sum_x, sum_xx, sum_z, sum_xz, n, reg=1e-4):
    """Closed-form rank-M LEACE linear erasure parameters ``(mu_x, W, U)`` from patch moments.

    Applying ``x - ((x - mu_x) @ W) @ U.T`` makes the erased representations strictly uncorrelated
    with every linear predictor of ``Z`` (wiping out the flagged concept, all its correlated twins,
    and residual SAE reconstruction error leakage simultaneously).
    """
    n = max(float(n), 1.0)
    mu_x = (sum_x / n).double()           # [D]
    mu_z = (sum_z / n).double()           # [M]
    cov_xx = (sum_xx / n).double() - torch.outer(mu_x, mu_x)
    cov_xx = cov_xx + reg * torch.eye(len(mu_x), dtype=torch.float64)
    cov_xz = (sum_xz / n).double() - torch.outer(mu_x, mu_z)  # [D, M]

    # W = cov_xx^{-1} cov_xz  [D, M];  U = cov_xz (cov_xz^T W)^{-1}  [D, M]
    w = torch.linalg.solve(cov_xx, cov_xz)
    gram = cov_xz.T @ w
    gram = gram + 1e-6 * torch.eye(gram.shape[0], dtype=torch.float64)
    u = torch.linalg.solve(gram.T, cov_xz.T).T
    return mu_x.float(), w.float(), u.float()


@torch.no_grad()
def _build_cache(model, sae, loader, layer, edit, device, train_enc=None, rings=1,
                 donor_thresh_ratio=0.35, old_thresh_ratio=0.30, max_donors=256):
    """Single no-grad pass over ``loader`` to collect dataset means, thresholds, donor bank
    (for `ReplaceEdit`), and LEACE erasure moments (for `DeleteEdit`)."""
    model.eval()
    sae.eval()
    n_latents = sae.cfg.n_latents

    # Compute per-concept 99th percentile reference on train (reuse train_enc if provided)
    if train_enc is not None and layer in train_enc.get("strength", {}):
        s_mat = train_enc["strength"][layer].float()
        ref = s_mat.where(s_mat > 0, torch.nan).nanquantile(0.99, dim=0).nan_to_num(torch.inf)
    else:
        max_chunks = []
        for batch in loader:
            feats = model.run_with_features(batch["image"].to(device), layers=[layer]).features[layer]
            tokens, _ = model.spatial_tokens(feats)
            z = sae.encode(tokens.float().reshape(-1, tokens.shape[-1])).view(len(tokens), tokens.shape[1], -1)
            max_chunks.append(z.amax(1).cpu())
        s_mat = torch.cat(max_chunks)
        ref = s_mat.where(s_mat > 0, torch.nan).nanquantile(0.99, dim=0).nan_to_num(torch.inf)

    bad_cluster = []
    if isinstance(edit, DeleteEdit):
        if train_enc is not None and layer in train_enc.get("strength", {}):
            bad_cluster = [c for c, _ in find_concept_cluster(train_enc, layer, edit.bad_concept, min_corr=0.6, top=8)]
        else:
            bad_cluster = [edit.bad_concept]

    patch_sum = prefix_sum = None
    count = 0
    grid = None
    donors = []

    # LEACE moment accumulators (only for DeleteEdit)
    sum_x = sum_xx = sum_z = sum_xz = None
    n_patches = 0

    old_thresh = float(old_thresh_ratio * ref[edit.old_concept]) if isinstance(edit, ReplaceEdit) else 0.0
    new_cids = edit.new_concepts if isinstance(edit, ReplaceEdit) else ()
    per_cap = max(8, (max_donors + max(len(new_cids), 1) - 1) // max(len(new_cids), 1))
    donors_by_c = {c: [] for c in new_cids}
    fallback_by_c = {c: [] for c in new_cids}
    donor_thresh = {c: float(donor_thresh_ratio * ref[c]) for c in new_cids}
    donor_fallback_thresh = {c: float(0.15 * ref[c]) for c in new_cids}
    bad_thresh = (0.30 * ref[bad_cluster]).to(device) if bad_cluster else None

    for batch in loader:
        x = batch["image"].to(device)
        act = model.run_with_features(x, layers=[layer]).features[layer]
        tokens, grid = model.spatial_tokens(act)
        rows, cols = grid
        n_prefix = act.shape[1] - tokens.shape[1] if act.dim() == 3 else 0

        ps = tokens.double().sum(0).cpu()
        patch_sum = ps if patch_sum is None else patch_sum + ps
        if n_prefix > 0:
            prs = act[:, :n_prefix].double().sum(0).cpu()
            prefix_sum = prs if prefix_sum is None else prefix_sum + prs
        count += len(x)

        z = sae.encode(tokens.float().reshape(-1, tokens.shape[-1])).view(len(x), tokens.shape[1], n_latents)

        if isinstance(edit, ReplaceEdit) and any(len(v) < per_cap for v in donors_by_c.values()):
            img_old = z[:, :, edit.old_concept].amax(dim=1)
            for b in range(len(x)):
                if img_old[b].item() >= old_thresh:
                    continue
                for nc in new_cids:
                    if len(donors_by_c[nc]) >= per_cap:
                        continue
                    peak = z[b, :, nc].amax().item()
                    is_strong = peak >= donor_thresh[nc]
                    is_fallback = (not is_strong) and (peak >= donor_fallback_thresh[nc])
                    if not is_strong and not is_fallback:
                        continue
                    thr = donor_thresh[nc] if is_strong else donor_fallback_thresh[nc]
                    raw_mask = (z[b, :, nc] >= thr).view(rows, cols).cpu().numpy()
                    comp = _largest_component(raw_mask)
                    if comp is None:
                        continue
                    if rings:
                        comp = ndimage.binary_dilation(comp, structure=np.ones((2 * rings + 1, 2 * rings + 1)))
                    ys, xs = np.nonzero(comp)
                    cy, cx = int(round(ys.mean())), int(round(xs.mean()))
                    flat_idx = torch.from_numpy(ys * cols + xs).to(tokens.device)
                    entry = (
                        torch.from_numpy(ys - cy).long(),
                        torch.from_numpy(xs - cx).long(),
                        tokens[b, flat_idx].detach().half().cpu(),
                    )
                    if is_strong:
                        donors_by_c[nc].append(entry)
                    elif len(fallback_by_c[nc]) < per_cap:
                        fallback_by_c[nc].append(entry)

        if isinstance(edit, DeleteEdit) and edit.erase_mode in ("leace", "both"):
            x_flat = tokens.float().reshape(-1, tokens.shape[-1]).double()
            z_bad = (z[:, :, bad_cluster].reshape(-1, len(bad_cluster)) >= bad_thresh[None, :]).double()
            sx = x_flat.sum(0).cpu()
            sxx = (x_flat.T @ x_flat).cpu()
            sz = z_bad.sum(0).cpu()
            sxz = (x_flat.T @ z_bad).cpu()
            sum_x = sx if sum_x is None else sum_x + sx
            sum_xx = sxx if sum_xx is None else sum_xx + sxx
            sum_z = sz if sum_z is None else sum_z + sz
            sum_xz = sxz if sum_xz is None else sum_xz + sxz
            n_patches += len(x_flat)

    if isinstance(edit, ReplaceEdit):
        for nc in new_cids:
            pool = donors_by_c[nc]
            if len(pool) < min(16, per_cap) and fallback_by_c[nc]:
                pool = (pool + fallback_by_c[nc])[:per_cap]
            donors.extend(pool)
        donors = donors[:max_donors]
        if not donors:
            raise ValueError(f"no donor images found with concepts {edit.new_concepts} on and {edit.old_concept} off")

    leace = None
    if isinstance(edit, DeleteEdit) and edit.erase_mode in ("leace", "both") and n_patches > 0:
        leace = _fit_leace_from_moments(sum_x, sum_xx, sum_z, sum_xz, n_patches)

    return {
        "grid": grid,
        "ref": ref,
        "patch_mean": (patch_sum / max(count, 1)).unsqueeze(0).float(),
        "prefix_mean": (prefix_sum / max(count, 1)).unsqueeze(0).float() if prefix_sum is not None else None,
        "donors": donors,
        "bad_cluster": bad_cluster,
        "leace": leace,
    }


def _bg_token_per_image(tokens, excluded_mask, patch_mean):
    """Per-image background/unmasked mean token ``[B, 1, D]`` (falls back to dataset ``patch_mean``)."""
    keep = (~excluded_mask).float()  # [B, R]
    counts = keep.sum(dim=1, keepdim=True)  # [B, 1]
    mean_unmasked = (tokens * keep[:, :, None]).sum(dim=1, keepdim=True) / counts.clamp(min=1.0).unsqueeze(-1)
    fallback = patch_mean.to(device=tokens.device, dtype=tokens.dtype).mean(dim=1, keepdim=True).expand_as(mean_unmasked)
    return torch.where(counts.unsqueeze(-1) > 0, mean_unmasked, fallback)


def align_classifier(model, sae, data, layer, edit, device=None, train_enc=None, epochs=6, batch_size=32,
                     lr=3e-4, weight_decay=1e-2, anchor_coef=1.0, pos_coef=1.0, neg_coef=0.5,
                     kl_other_coef=0.5, prefix_drop_anchor=0.25, rings=1, mask_ratio=0.30,
                     precision="bf16", seed=0, out_dir=None, classifier_cfg=None):
    """Phase 3: align a frozen-upstream black-box classifier to a human rule edit (`ReplaceEdit` or
    `DeleteEdit`), defeating duplicate concepts and Hydra self-repair.

    - Freezes all layers up to and including ``layer`` so the SAE at ``layer`` stays 100% drift-free.
    - Applies the edit via **on-manifold donor-region patch transplant** (`ReplaceEdit`) or
      **LEACE subspace erasure + correlated-cluster clearing** (`DeleteEdit`).
    - Applies **prefix-token mean-ablation** across counterfactuals and a fraction of clean anchor
      images so downstream attention cannot cheat through stale CLS/register tokens.
    - Applies **negative counterfactuals** ablating kept required concepts (pushing ``P(class_k)`` down)
      to prevent shortcut whack-a-mole, plus clean cross-entropy and KL anchoring on untouched classes.

    Args:
        model (toolbox.torch.VisionModel): Original trained classifier (not mutated; returns a copy).
        sae (toolbox.torch.SparseAutoencoder): Trained SAE at ``layer``.
        data (data.Data): Dataset splits and loaders.
        layer (str): Layer where the SAE sits and counterfactuals are injected.
        edit (ReplaceEdit | DeleteEdit): Human rule correction specification.
        device (torch.device, optional): Device to train on.
        train_enc (dict, optional): Precomputed `concepts.encode` on ``train`` (speeds up cache setup).
        epochs (int): Alignment epochs over the training split.
        batch_size (int): Images per step.
        lr (float): AdamW learning rate for downstream layers.
        weight_decay (float): AdamW weight decay.
        anchor_coef, pos_coef, neg_coef, kl_other_coef: Loss term weights.
        prefix_drop_anchor (float): Probability of mean-ablating prefix tokens on clean anchor batches.
        rings (int): Patch dilation rings around concept masks when clearing/transplanting.
        mask_ratio (float): Share of 99th-percentile reference strength defining a concept's patch mask.
        precision (str): Autocast precision (``"bf16"``, ``"fp16"``, or ``"fp32"``).
        seed (int): Random seed.
        out_dir (str | Path, optional): If given, saves ``classifier.safetensors`` (and ``config.yaml``
            if ``classifier_cfg`` is passed).
        classifier_cfg (config.ClassifierConfig, optional): Saved alongside weights when ``out_dir`` is set.

    Returns:
        tuple: ``(aligned_model, history)`` where ``aligned_model`` is in eval mode with frozen params.
    """
    device = torch.device(next(model.parameters()).device if device is None else device)
    orig = model.to(device).eval().requires_grad_(False)
    aligned = copy.deepcopy(orig).to(device)
    sae = sae.to(device).eval().requires_grad_(False)

    eval_loader = data.loader("train")
    sample_x = next(iter(eval_loader))["image"].to(device)
    n_train_p, n_total_p = freeze_upstream(aligned, layer, sample_x)
    print(f"Aligning downstream of {layer}: {n_train_p:,} / {n_total_p:,} parameters trainable")

    cache = _build_cache(orig, sae, eval_loader, layer, edit, device, train_enc=train_enc, rings=rings,
                         old_thresh_ratio=mask_ratio)
    grid = cache["grid"]
    rows, cols = grid
    ref = cache["ref"].to(device)
    patch_mean = cache["patch_mean"].to(device)
    prefix_mean = cache["prefix_mean"].to(device) if cache["prefix_mean"] is not None else None
    donors = cache["donors"]
    bad_cluster = cache["bad_cluster"]
    leace = tuple(t.to(device) for t in cache["leace"]) if cache["leace"] is not None else None
    if isinstance(edit, ReplaceEdit):
        targets = ", ".join(f"c{c}" for c in edit.new_concepts)
        print(f"ReplaceEdit class {edit.class_id}: c{edit.old_concept} -> [{targets}] "
              f"(keep={list(edit.keep_concepts)}, {len(donors)} donors)")
    else:
        print(f"DeleteEdit class {edit.class_id}: c{edit.bad_concept} "
              f"(cluster={bad_cluster}, keep={list(edit.keep_concepts)}, mode={edit.erase_mode})")

    drop_last = len(data.train) >= batch_size
    train_loader = replace(data, batch_size=batch_size).loader(
        "train", augment=False, shuffle=True, drop_last=drop_last, seed=seed
    )
    total_steps = max(1, epochs * len(train_loader))
    opt_cfg = OptimizerConfig(
        name="adamw",
        lr=lr,
        weight_decay=weight_decay,
        grad_clip_norm=1.0,
        schedule=ScheduleConfig(name="cosine", warmup_steps=min(50, total_steps // 10), min_ratio=0.05),
    )
    optimizer = create_optimizer(aligned.model, opt_cfg)
    scheduler = create_scheduler(optimizer, opt_cfg, total_steps=total_steps)
    stepper = Stepper.from_config(optimizer, opt_cfg, scheduler=scheduler, scaler=grad_scaler(device, precision))

    rng = np.random.default_rng(seed)
    k = edit.class_id
    keep_list = list(edit.keep_concepts)
    neg_pool = keep_list + ([edit.old_concept] if isinstance(edit, ReplaceEdit) else [])

    def concept_masks(z, cids):
        if not cids:
            return torch.zeros(len(z), z.shape[1], dtype=torch.bool, device=z.device)
        m = torch.zeros(len(z), z.shape[1], dtype=torch.bool, device=z.device)
        for cid in cids:
            m |= z[:, :, cid] >= mask_ratio * ref[cid]
        return _dilate_mask(m, grid, rings=rings)

    history = []
    bar = tqdm(total=len(train_loader))
    for epoch in range(epochs):
        aligned.eval()  # keep BatchNorm/Dropout frozen; downstream params still have requires_grad=True
        bar.reset()
        bar.set_description(f"align {epoch + 1}/{epochs}")
        tot_a = tot_p = tot_n = 0.0
        pos_hits = pos_seen = neg_supp = neg_seen = 0

        for batch in train_loader:
            images = batch["image"].to(device)
            labels = batch["label"].to(device)
            is_k = labels == k
            other_mask = ~is_k

            with torch.no_grad(), autocast(device, precision):
                orig_logits = orig(images)

            # 1. Clean anchor pass (randomly drop prefix on a fraction across ALL classes)
            def anchor_hook(activation):
                if prefix_mean is None or prefix_drop_anchor <= 0 or activation.dim() != 3:
                    return activation
                tokens, _ = aligned.spatial_tokens(activation)
                n_prefix = activation.shape[1] - tokens.shape[1]
                if n_prefix == 0:
                    return activation
                drop = torch.rand(len(activation), device=activation.device) < prefix_drop_anchor
                if not drop.any():
                    return activation
                pre = activation[:, :n_prefix].clone()
                pre[drop] = prefix_mean.to(pre.dtype).expand(int(drop.sum()), -1, -1)
                return torch.cat([pre, tokens], dim=1)

            with autocast(device, precision):
                with aligned.intervene({layer: anchor_hook}):
                    anchor_logits = aligned(images)
                loss_anchor = F.cross_entropy(anchor_logits, labels)
                if kl_other_coef > 0 and other_mask.any():
                    loss_kl_other = F.kl_div(
                        F.log_softmax(anchor_logits[other_mask].float(), dim=-1),
                        F.softmax(orig_logits[other_mask].float(), dim=-1),
                        reduction="batchmean",
                    )
                else:
                    loss_kl_other = anchor_logits.new_zeros((), dtype=torch.float32)

                # 2. Positive & negative counterfactuals on class-k images in this batch
                loss_pos = anchor_logits.new_zeros((), dtype=torch.float32)
                loss_neg = anchor_logits.new_zeros((), dtype=torch.float32)

                if is_k.any():
                    x_k = images[is_k]
                    bk = len(x_k)

                    # Positive counterfactual hook
                    def pos_hook(activation):
                        tokens, _ = aligned.spatial_tokens(activation)
                        with torch.no_grad(), torch.amp.autocast(device_type=device.type, enabled=False):
                            z = sae.encode(tokens.float().reshape(-1, tokens.shape[-1])).view(bk, tokens.shape[1], -1)
                        edited = tokens.clone()
                        keep_m = concept_masks(z, keep_list)

                        if isinstance(edit, ReplaceEdit):
                            old_m = concept_masks(z, [edit.old_concept]) & ~keep_m
                            bg = _bg_token_per_image(tokens, old_m | keep_m, patch_mean)
                            edited = torch.where(old_m[:, :, None], bg, edited)
                            for b in range(bk):
                                if not old_m[b].any():
                                    continue
                                ys_old, xs_old = old_m[b].view(rows, cols).nonzero(as_tuple=True)
                                cy = int(round(ys_old.float().mean().item()))
                                cx = int(round(xs_old.float().mean().item()))
                                rel_y, rel_x, d_tok = donors[int(rng.integers(len(donors)))]
                                ty = (cy + rel_y).clamp(0, rows - 1)
                                tx = (cx + rel_x).clamp(0, cols - 1)
                                target_idx = (ty * cols + tx).to(edited.device)
                                safe = ~keep_m[b, target_idx]
                                if safe.any():
                                    edited[b, target_idx[safe]] = d_tok[safe.cpu()].to(edited.device, edited.dtype)
                        else:
                            if leace is not None:
                                mu_x, w_l, u_l = leace
                                xf = edited.float()
                                xf = xf - (((xf - mu_x) @ w_l) @ u_l.T)
                                edited = xf.to(edited.dtype)
                            if edit.erase_mode in ("region", "both"):
                                bad_m = concept_masks(z, bad_cluster) & ~keep_m
                                bg = _bg_token_per_image(edited, bad_m | keep_m, patch_mean)
                                edited = torch.where(bad_m[:, :, None], bg, edited)

                        return _replace_with_prefix(aligned, activation, edited, prefix=prefix_mean)

                    with aligned.intervene({layer: pos_hook}):
                        pos_logits = aligned(x_k)
                    loss_pos = F.cross_entropy(pos_logits, torch.full((bk,), k, dtype=torch.long, device=device))
                    pos_hits += (pos_logits.argmax(-1) == k).sum().item()
                    pos_seen += bk

                    # Negative counterfactual hook (ablate one required concept -> suppress class k)
                    if neg_coef > 0 and neg_pool:
                        chosen_neg = [neg_pool[int(rng.integers(len(neg_pool)))] for _ in range(bk)]

                        def neg_hook(activation):
                            tokens, _ = aligned.spatial_tokens(activation)
                            with torch.no_grad(), torch.amp.autocast(device_type=device.type, enabled=False):
                                z = sae.encode(tokens.float().reshape(-1, tokens.shape[-1])).view(bk, tokens.shape[1], -1)
                            ablate_m = torch.zeros(bk, tokens.shape[1], dtype=torch.bool, device=tokens.device)
                            for b, cid in enumerate(chosen_neg):
                                ablate_m[b] = z[b, :, cid] >= mask_ratio * ref[cid]
                            ablate_m = _dilate_mask(ablate_m, grid, rings=rings)
                            bg = _bg_token_per_image(tokens, ablate_m, patch_mean)
                            edited = torch.where(ablate_m[:, :, None], bg, tokens)
                            return _replace_with_prefix(aligned, activation, edited, prefix=prefix_mean)

                        with aligned.intervene({layer: neg_hook}):
                            neg_logits = aligned(x_k).float()
                        other_l = torch.cat([neg_logits[:, :k], neg_logits[:, k + 1:]], dim=-1)
                        loss_neg = F.softplus(neg_logits[:, k] - torch.logsumexp(other_l, dim=-1)).mean()
                        neg_supp += (neg_logits.argmax(-1) != k).sum().item()
                        neg_seen += bk

                loss = (anchor_coef * loss_anchor + kl_other_coef * loss_kl_other
                        + pos_coef * loss_pos + neg_coef * loss_neg)

            stepper.backward(loss)
            tot_a += loss_anchor.item()
            tot_p += loss_pos.item()
            tot_n += loss_neg.item()
            bar.update()
            bar.set_postfix(
                anc=f"{tot_a / bar.n:.3f}",
                pos=f"{pos_hits / max(pos_seen, 1):.2f}",
                neg=f"{neg_supp / max(neg_seen, 1):.2f}",
            )

        n = len(train_loader)
        stats = {
            "epoch": epoch + 1,
            "anchor_loss": tot_a / n,
            "pos_loss": tot_p / n,
            "neg_loss": tot_n / n,
            "pos_acc": pos_hits / max(pos_seen, 1),
            "neg_suppressed": neg_supp / max(neg_seen, 1),
        }
        history.append(stats)
        bar.write(f"align {epoch + 1}/{epochs}  anchor {stats['anchor_loss']:.4f}  "
                  f"pos_cf {stats['pos_acc']:.1%}  neg_suppressed {stats['neg_suppressed']:.1%}")
    bar.close()

    aligned.eval().requires_grad_(False)
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        save_weights(aligned.model, out_dir / "classifier.safetensors")
        if classifier_cfg is not None:
            save_yaml(classifier_cfg, out_dir / "config.yaml")
    return aligned, history
