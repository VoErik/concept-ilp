import copy
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from tqdm.auto import tqdm

from toolbox.config import save_yaml
from toolbox.torch import (
    OptimizerConfig,
    ScheduleConfig,
    Stepper,
    autocast,
    create_optimizer,
    create_scheduler,
    grad_scaler,
    save_weights,
)

from concepts import find_concept_cluster
from regions import partition_regions
from removal import impute
from rules import predicate
from viz import denormalize


@dataclass
class RuleEdit:
    """Edited DNF logic rule for ``class_id`` over SAE concepts at ``layer``.

    Each element of ``clauses`` is a conjunction (AND) of concept groups, where an ``int`` is a
    single concept and a ``tuple[int, ...]`` is a disjunction (OR) of sibling concepts; multiple
    clauses are combined with disjunction (OR):

    - Broaden ``c23`` (*gray cube*) to ``c23 | c80 | c120`` (*any large cube*) while keeping ``c36``::

        RuleEdit(class_id=0, clauses=[((23, 80, 120), 36)], remove=(23,))

    - Pure deletion of a spurious concept ``c_bad`` while keeping ``c_keep``::

        RuleEdit(class_id=0, clauses=[(c_keep,)], remove=(c_bad,))

    Attributes:
        class_id: Target class whose rule is being corrected.
        clauses: DNF rule body; each clause is a tuple of ``int`` or ``tuple[int, ...]``.
        remove: Confounded/spurious concept ID(s) whose full object regions (plus correlated twins)
            are erased/swapped in pixel-space counterfactuals.
        threshold: Normalized concept strength (``s / ref``) where soft truth equals ``0.5``.
        temp: Sigmoid steepness for soft concept truth.
    """

    class_id: int
    clauses: list[tuple[int | tuple[int, ...], ...]]
    remove: tuple[int, ...] = ()
    threshold: float = 0.35
    temp: float = 10.0

    def normalized_clauses(self):
        return [
            [(item,) if isinstance(item, int) else tuple(item) for item in clause]
            for clause in self.clauses
        ]

    def all_concepts(self):
        cids = set(self.remove)
        for clause in self.normalized_clauses():
            for group in clause:
                cids.update(group)
        return sorted(cids)

    def resolve_roles(self, train_strength, ref, labels):
        """Infer ``(remove_cids, donor_cids, keep_cids)`` from the edited rule and training stats.

        Concepts sharing a disjunction group with a ``remove`` concept, or active on fewer than
        70% of class-``class_id`` training images, become ``donor_cids`` (transplanted from other
        images); consistently active non-removed concepts become ``keep_cids``.
        """
        remove_set = set(self.remove)
        clauses = self.normalized_clauses()
        in_remove_group = set()
        rule_cids = set()
        for clause in clauses:
            for group in clause:
                gset = set(group)
                rule_cids.update(gset)
                if gset & remove_set:
                    in_remove_group.update(gset - remove_set)

        s_k = train_strength[labels == self.class_id].float()
        donor_set = set(in_remove_group)
        keep_set = set()
        for cid in rule_cids - remove_set - in_remove_group:
            rate = float((s_k[:, cid] >= self.threshold * ref[cid]).float().mean().item()) if len(s_k) else 0.0
            if rate < 0.70:
                donor_set.add(cid)
            else:
                keep_set.add(cid)
        return tuple(sorted(remove_set)), tuple(sorted(donor_set)), tuple(sorted(keep_set))

    def evaluate(self, strength, ref):
        """Soft truth value ``r_k(x) in (0, 1)`` for each image from ``strength [B, C]`` and ``ref [C]``."""
        clauses = self.normalized_clauses()
        if not clauses:
            return torch.zeros(len(strength), device=strength.device, dtype=torch.float32)
        clause_ps = []
        for clause in clauses:
            group_ps = []
            for group in clause:
                idx = list(group)
                u = strength[:, idx].float() / ref[idx].float().clamp(min=1e-6)
                group_ps.append(torch.sigmoid(self.temp * (u - self.threshold)).amax(dim=-1))
            clause_ps.append(torch.stack(group_ps, dim=-1).amin(dim=-1))
        return torch.stack(clause_ps, dim=-1).amax(dim=-1)

    def remove_prob(self, strength, ref):
        """Soft probability that any concept in ``self.remove`` is active, ``[B]``."""
        if not self.remove:
            return torch.zeros(len(strength), device=strength.device, dtype=torch.float32)
        idx = list(self.remove)
        u = strength[:, idx].float() / ref[idx].float().clamp(min=1e-6)
        return torch.sigmoid(self.temp * (u - self.threshold)).amax(dim=-1)

    def format(self, layer):
        """Human-readable logic string for logging."""
        parts = []
        for clause in self.normalized_clauses():
            lits = []
            for group in clause:
                if len(group) == 1:
                    lits.append(predicate(layer, group[0]))
                else:
                    lits.append("(" + " | ".join(predicate(layer, c) for c in group) + ")")
            parts.append(" & ".join(lits))
        return f"class{self.class_id} :- " + " ; ".join(parts)


def semantic_rule_loss(logits, class_id, rule_prob, valid_mask=None):
    """Confidence-weighted semantic rule loss between classifier log-odds for ``class_id`` and soft rule truth.

    Uses exact class-``class_id`` log-odds ``l_k - logsumexp(l_{-k})`` against ``rule_prob`` weighted
    by ``|2 * r - 1|``: strongly supervises confident rule evaluations (``r -> 0`` or ``r -> 1``)
    without vanishing gradients on confidently wrong predictions, and gives zero gradient when
    ambiguous (``r = 0.5``).
    """
    other = torch.cat([logits[:, :class_id], logits[:, class_id + 1:]], dim=-1)
    log_odds = logits[:, class_id] - torch.logsumexp(other, dim=-1)
    r = rule_prob.detach().float().clamp(1e-4, 1.0 - 1e-4)
    weight = (2.0 * r - 1.0).abs()
    if valid_mask is not None:
        weight = weight * valid_mask.float()
    denom = weight.sum()
    if denom < 1e-6:
        return logits.new_zeros((), dtype=torch.float32)
    bce = F.binary_cross_entropy_with_logits(log_odds.float(), r, reduction="none")
    return (weight * bce).sum() / denom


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
    if trainable == 0:
        raise RuntimeError(f"no parameters downstream of {layer}; cannot align")
    return trainable, total


def _select_object_patches(region_map_2d, normed_2d, z_img, cids, ref, thresh_ratio=0.35,
                           exclude_2d=None, max_area_frac=0.30, neighbor_sim=0.42, single_object=False):
    """Expand concept activations ``cids`` to their whole unsupervised object region on ``[rows, cols]``.

    Captures the entire object even when a concept only fires on one side/face by grabbing the peak
    semantic region from `regions.partition_regions` plus any strongly overlapping or semantically
    similar adjacent sub-region (e.g. a shaded face of the same object). When ``single_object=True``
    (used for pixel cutouts), only regions 4-adjacent to the peak region are added so cutouts never
    span two distant objects.
    """
    if not cids:
        return None
    rows, cols = region_map_2d.shape
    total = rows * cols
    idx = list(cids)
    denom = np.maximum(ref[idx], 1e-6)
    score_2d = (z_img[:, idx] / denom[None, :]).max(axis=1).reshape(rows, cols)
    if exclude_2d is not None:
        score_2d = np.where(exclude_2d, 0.0, score_2d)

    active = score_2d >= thresh_ratio
    if not active.any():
        return None

    py, px = np.unravel_index(int(np.argmax(score_2d)), (rows, cols))
    peak_rid = int(region_map_2d[py, px])
    peak_area = float((region_map_2d == peak_rid).sum()) / total if peak_rid >= 0 else 1.0

    if peak_rid >= 0 and peak_area <= max_area_frac:
        selected = {peak_rid}
        peak_mask = region_map_2d == peak_rid
        adj_rids = set(np.unique(region_map_2d[ndimage.binary_dilation(peak_mask)]).tolist()) - {-1}

        for rid in np.unique(region_map_2d[active]).tolist():
            if rid < 0 or rid in selected:
                continue
            if single_object and rid not in adj_rids:
                continue
            rmask = region_map_2d == rid
            area = float(rmask.sum()) / total
            if area > max_area_frac:
                continue
            if exclude_2d is not None and float((exclude_2d & rmask).sum()) / max(int(rmask.sum()), 1) > 0.30:
                continue
            hits = int((active & rmask).sum())
            if hits >= max(2, int(0.15 * int(rmask.sum()))):
                selected.add(rid)

        # Merge directly adjacent small sub-regions with high semantic similarity (e.g. shaded faces)
        mu_peak = normed_2d[peak_mask].mean(axis=0)
        nrm = float(np.linalg.norm(mu_peak))
        if nrm > 1e-8:
            mu_peak = mu_peak / nrm
            for nbr in adj_rids - selected:
                nmask = region_map_2d == nbr
                if float(nmask.sum()) / total > 0.15:
                    continue
                if exclude_2d is not None and float((exclude_2d & nmask).sum()) / max(int(nmask.sum()), 1) > 0.10:
                    continue
                mu_nbr = normed_2d[nmask].mean(axis=0)
                nnrm = float(np.linalg.norm(mu_nbr))
                if nnrm > 1e-8 and float(np.dot(mu_peak, mu_nbr / nnrm)) >= neighbor_sim:
                    selected.add(nbr)

        mask = np.isin(region_map_2d, list(selected))
    else:
        if single_object:
            labeled, n_comp = ndimage.label(active)
            if n_comp == 0:
                return None
            best = labeled[py, px]
            mask = labeled == best if best > 0 else active
        else:
            mask = ndimage.binary_dilation(active, structure=np.ones((3, 3)))

    if exclude_2d is not None:
        mask = mask & ~exclude_2d
    return mask if mask.any() else None


def _largest_center_px(mask_hw):
    """Centroid ``(cy, cx)`` of the largest connected component of a ``[H, W]`` bool mask."""
    labeled, n_comp = ndimage.label(mask_hw.numpy())
    if n_comp == 0:
        return None
    sizes = np.bincount(labeled.ravel())
    sizes[0] = 0
    best = int(np.argmax(sizes))
    ys, xs = np.nonzero(labeled == best)
    return (int(round(float(ys.mean()))), int(round(float(xs.mean()))))


def _patches_to_pixels(mask_2d, size, rings=0):
    """Upsample a ``[rows, cols]`` bool patch mask (optionally dilated by ``rings``) to ``[H, W]`` bool."""
    m = mask_2d
    if rings > 0:
        m = ndimage.binary_dilation(m, structure=np.ones((2 * rings + 1, 2 * rings + 1)))
    t = torch.from_numpy(m.astype(np.float32))[None, None]
    return F.interpolate(t, size=size, mode="nearest")[0, 0].bool()


def _make_cutout(img_chw, mask_hw, feather_px=3):
    """Extract a feathered pixel cutout ``(crop_fp16 [C, h, w], alpha_fp16 [h, w])`` from ``img_chw``."""
    mask_np = mask_hw.numpy()
    ys, xs = np.nonzero(mask_np)
    if len(ys) == 0:
        return None
    _, h, w = img_chw.shape
    pad = max(feather_px, 2)
    y0, y1 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + 1 + pad)
    x0, x1 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + 1 + pad)
    crop_mask = mask_np[y0:y1, x0:x1].astype(np.float32)
    alpha = ndimage.gaussian_filter(crop_mask, sigma=max(feather_px / 2.0, 0.75))
    alpha = np.clip(alpha, 0.0, 1.0)
    alpha[alpha < 0.02] = 0.0
    if alpha.max() < 0.2:
        return None
    return (
        img_chw[:, y0:y1, x0:x1].detach().half().cpu(),
        torch.from_numpy(alpha).half().cpu(),
    )


def _paste_cutout(base_chw, cutout, center_yx, keep_mask_hw=None, jitter_px=12, rng=None):
    """Alpha-blend a donor cutout onto ``base_chw`` near ``center_yx`` without overwriting ``keep_mask_hw``."""
    out = base_chw.float().clone()
    crop, alpha = cutout[0].float(), cutout[1].float()
    _, h, w = out.shape
    _, ch, cw = crop.shape
    if ch > h or cw > w:
        ch, cw = min(ch, h), min(cw, w)
        crop, alpha = crop[:, :ch, :cw], alpha[:ch, :cw]
    cy, cx = center_yx
    dy = int(rng.integers(-jitter_px, jitter_px + 1)) if (rng is not None and jitter_px > 0) else 0
    dx = int(rng.integers(-jitter_px, jitter_px + 1)) if (rng is not None and jitter_px > 0) else 0
    y0 = int(np.clip(cy - ch // 2 + dy, 0, h - ch))
    x0 = int(np.clip(cx - cw // 2 + dx, 0, w - cw))
    eff_alpha = alpha
    if keep_mask_hw is not None:
        eff_alpha = eff_alpha * (~keep_mask_hw[y0:y0 + ch, x0:x0 + cw]).float()
    a = eff_alpha[None]
    out[:, y0:y0 + ch, x0:x0 + cw] = a * crop + (1.0 - a) * out[:, y0:y0 + ch, x0:x0 + cw]
    return out


@dataclass
class CounterfactualBank:
    """Cached pixel-space erased recipients and feathered object cutouts for fast GPU compositing."""

    ref: torch.Tensor
    remove_cids: tuple[int, ...]
    remove_cluster: list[int]
    donor_cids: tuple[int, ...]
    keep_cids: tuple[int, ...]
    recipients: list[dict]
    donors: list[tuple[torch.Tensor, torch.Tensor]]
    remove_cutouts: list[tuple[torch.Tensor, torch.Tensor]]
    other_imgs: list[torch.Tensor]
    image_size: tuple[int, int]

    def sample_pos(self, n, rng, jitter_px=12):
        """Build ``n`` positive counterfactual images ``[n, C, H, W]`` (CPU float32)."""
        imgs = []
        for _ in range(n):
            rec = self.recipients[int(rng.integers(len(self.recipients)))]
            base = rec["no_remove"]
            if self.donors:
                cutout = self.donors[int(rng.integers(len(self.donors)))]
                img = _paste_cutout(base, cutout, rec["rem_center"], keep_mask_hw=rec["keep_mask"],
                                    jitter_px=jitter_px, rng=rng)
            else:
                img = base.float().clone()
            imgs.append(img)
        return torch.stack(imgs)

    def sample_neg(self, n, rng, jitter_px=12):
        """Build ``n`` negative counterfactual images ``[n, C, H, W]`` (CPU float32).

        Mixes erased required concepts (``no_keep``), unreplaced erasures (``no_remove`` when
        donors exist), and anti-seam-shortcut pasted negatives (donor pasted onto ``no_keep`` or
        non-target-class images, or spurious cutout pasted onto non-target-class images).
        """
        imgs = []
        h, w = self.image_size
        for i in range(n):
            rec = self.recipients[int(rng.integers(len(self.recipients)))]
            mode = i % 3
            if self.donors:
                if mode == 0 and rec["no_keep"] is not None:
                    # Required keep concept gone, WITH donor paste -> kills pasting-seam shortcut
                    cutout = self.donors[int(rng.integers(len(self.donors)))]
                    center = rec["keep_center"] if rec["keep_center"] is not None else rec["rem_center"]
                    img = _paste_cutout(rec["no_keep"], cutout, center, jitter_px=jitter_px, rng=rng)
                elif mode == 1 and self.other_imgs:
                    # Non-target-class image WITH donor paste -> kills "donor alone => class k"
                    other = self.other_imgs[int(rng.integers(len(self.other_imgs)))]
                    cutout = self.donors[int(rng.integers(len(self.donors)))]
                    cy = int(rng.integers(h // 5, 4 * h // 5))
                    cx = int(rng.integers(w // 5, 4 * w // 5))
                    img = _paste_cutout(other, cutout, (cy, cx), jitter_px=jitter_px, rng=rng)
                else:
                    # Erase old concept with NO replacement (or erase keep concept)
                    if rec["no_keep"] is not None and int(rng.integers(2)) == 0:
                        img = rec["no_keep"].float().clone()
                    else:
                        img = rec["no_remove"].float().clone()
            else:
                # Pure deletion mode: erase keep concept, or paste spurious cutout onto other class
                if mode == 0 and self.remove_cutouts and self.other_imgs:
                    other = self.other_imgs[int(rng.integers(len(self.other_imgs)))]
                    cutout = self.remove_cutouts[int(rng.integers(len(self.remove_cutouts)))]
                    cy = int(rng.integers(h // 5, 4 * h // 5))
                    cx = int(rng.integers(w // 5, 4 * w // 5))
                    img = _paste_cutout(other, cutout, (cy, cx), jitter_px=jitter_px, rng=rng)
                elif rec["no_keep"] is not None:
                    img = rec["no_keep"].float().clone()
                else:
                    img = rec["no_remove"].float().clone()
            imgs.append(img)
        return torch.stack(imgs)


@torch.no_grad()
def build_counterfactual_bank(model, sae, data, layer, edit, device=None, train_enc=None,
                              n_cf=512, max_donors=128, n_other=256, batch_size=32,
                              erase_rings=1, impute_max_size=128, seed=0):
    """Precompute pixel-space erased recipients and feathered donor cutouts for ``edit``.

    Uses `regions.partition_regions` (domain-agnostic Feature-SLIC + semantic RAG merge) to expand
    partial or single-side SAE concepts into full object masks, and `removal.impute` (downsampled
    harmonic ROAD inpainting) in parallel threads to erase target regions cleanly.
    """
    t0 = time.perf_counter()
    device = torch.device(next(model.parameters()).device if device is None else device)
    model.eval()
    sae.to(device).eval()

    if train_enc is None or layer not in train_enc.get("strength", {}):
        from concepts import encode
        train_enc = encode(model, {layer: sae}, data.loader("train"), device, attribution=False)

    s_mat = train_enc["strength"][layer].float()
    labels_all = train_enc["labels"]
    ref = s_mat.where(s_mat > 0, torch.nan).nanquantile(0.99, dim=0).nan_to_num(torch.inf)
    ref_np = ref.cpu().numpy()

    remove_cids, donor_cids, keep_cids = edit.resolve_roles(s_mat, ref, labels_all)
    remove_cluster = sorted({
        c for rcid in remove_cids
        for c, _ in find_concept_cluster(train_enc, layer, rcid, min_corr=0.6, top=8)
    }) or list(remove_cids)

    print(f"Rule: {edit.format(layer)}")
    print(f"  roles: remove={list(remove_cids)} (cluster={remove_cluster}), "
          f"donors={list(donor_cids)}, keep={list(keep_cids)}")

    rng = np.random.default_rng(seed)
    k = edit.class_id

    # 1. Sample class-k recipient indices (where remove concepts are active if any)
    k_idx = (labels_all == k).nonzero().flatten().numpy()
    if remove_cids:
        rem_on = (s_mat[:, list(remove_cids)] >= edit.threshold * ref[list(remove_cids)]).any(dim=1).numpy()
        cand_k = k_idx[rem_on[k_idx]]
        if len(cand_k) >= 32:
            k_idx = cand_k
    rng.shuffle(k_idx)
    rec_pool_idx = k_idx[:min(len(k_idx), int(n_cf * 1.4))].tolist()

    # 2. Sample donor candidate indices (images with remove OFF and each donor concept ON)
    per_cap = max(8, (max_donors + max(len(donor_cids), 1) - 1) // max(len(donor_cids), 1))
    donor_scan_by_c = {}
    if remove_cids:
        rem_off = (s_mat[:, list(remove_cids)] < 0.25 * ref[list(remove_cids)]).all(dim=1).numpy()
    else:
        rem_off = np.ones(len(s_mat), dtype=bool)
    for dc in donor_cids:
        strong = (s_mat[:, dc] >= 0.45 * ref[dc]).numpy() & rem_off
        cands = np.nonzero(strong)[0]
        if len(cands) < per_cap:
            cands = np.nonzero((s_mat[:, dc] >= 0.25 * ref[dc]).numpy() & rem_off)[0]
        rng.shuffle(cands)
        donor_scan_by_c[dc] = cands[:min(len(cands), per_cap * 3)].tolist()

    # 3. Extract balanced donor cutouts
    donors_by_c = {dc: [] for dc in donor_cids}
    n_latents = sae.cfg.n_latents
    image_size = None

    for dc in donor_cids:
        scan = donor_scan_by_c[dc]
        for start in range(0, len(scan), batch_size):
            if len(donors_by_c[dc]) >= per_cap:
                break
            idx_chunk = scan[start:start + batch_size]
            x_cpu = data.images("train", idx_chunk)
            image_size = (x_cpu.shape[2], x_cpu.shape[3])
            x = x_cpu.to(device)
            act = model.run_with_features(x, layers=[layer]).features[layer]
            tokens, grid = model.spatial_tokens(act)
            rows, cols = grid
            reg_batch, _ = partition_regions(tokens, grid, patch_attr=None, max_regions=32)
            centered = tokens.float() - tokens.float().mean(dim=1, keepdim=True)
            normed = F.normalize(centered, dim=-1).view(len(x), rows, cols, -1).cpu().numpy()
            z = sae.encode(tokens.float().reshape(-1, tokens.shape[-1])).view(len(x), tokens.shape[1], n_latents).cpu().numpy()

            for b in range(len(x)):
                if len(donors_by_c[dc]) >= per_cap:
                    break
                rmap = reg_batch[b].view(rows, cols).numpy()
                pmask = _select_object_patches(
                    rmap, normed[b], z[b], donor_cids, ref_np,
                    thresh_ratio=0.35, max_area_frac=0.25, single_object=True,
                )
                if pmask is None:
                    continue
                area_frac = float(pmask.sum()) / (rows * cols)
                if area_frac < 0.008 or area_frac > 0.28:
                    continue
                mask_hw = _patches_to_pixels(pmask, image_size, rings=0)
                cutout = _make_cutout(x_cpu[b], mask_hw, feather_px=3)
                if cutout is not None:
                    donors_by_c[dc].append(cutout)

    donors = [c for dc in donor_cids for c in donors_by_c[dc]][:max_donors]
    if donor_cids and not donors:
        raise ValueError(f"no clean pixel donor cutouts found for concepts {donor_cids}")

    # 4. Extract recipient masks (+ remove cutouts if pure deletion) and run harmonic inpainting in parallel
    pending = []
    remove_cutouts = []
    for start in range(0, len(rec_pool_idx), batch_size):
        if len(pending) >= n_cf:
            break
        idx_chunk = rec_pool_idx[start:start + batch_size]
        x_cpu = data.images("train", idx_chunk)
        image_size = (x_cpu.shape[2], x_cpu.shape[3])
        x = x_cpu.to(device)
        act = model.run_with_features(x, layers=[layer]).features[layer]
        tokens, grid = model.spatial_tokens(act)
        rows, cols = grid
        reg_batch, _ = partition_regions(tokens, grid, patch_attr=None, max_regions=32)
        centered = tokens.float() - tokens.float().mean(dim=1, keepdim=True)
        normed = F.normalize(centered, dim=-1).view(len(x), rows, cols, -1).cpu().numpy()
        z = sae.encode(tokens.float().reshape(-1, tokens.shape[-1])).view(len(x), tokens.shape[1], n_latents).cpu().numpy()

        for b in range(len(x)):
            if len(pending) >= n_cf:
                break
            rmap = reg_batch[b].view(rows, cols).numpy()
            keep_p = _select_object_patches(
                rmap, normed[b], z[b], keep_cids, ref_np,
                thresh_ratio=0.35, max_area_frac=0.35,
            ) if keep_cids else None
            rem_p = _select_object_patches(
                rmap, normed[b], z[b], remove_cluster, ref_np,
                thresh_ratio=0.35, exclude_2d=keep_p, max_area_frac=0.35,
            ) if remove_cluster else None
            if rem_p is None:
                continue

            rem_mask_px = _patches_to_pixels(rem_p, image_size, rings=erase_rings)
            keep_mask_px = _patches_to_pixels(keep_p, image_size, rings=0) if keep_p is not None else None
            if keep_mask_px is not None:
                rem_mask_px = rem_mask_px & ~keep_mask_px
            if not rem_mask_px.any() or rem_mask_px.all():
                continue

            keep_erase_px = _patches_to_pixels(keep_p, image_size, rings=erase_rings) if keep_p is not None else None
            if keep_erase_px is not None and (not keep_erase_px.any() or keep_erase_px.all()):
                keep_erase_px = None

            if not donor_cids and len(remove_cutouts) < max_donors:
                rem_single = _select_object_patches(
                    rmap, normed[b], z[b], remove_cluster, ref_np,
                    thresh_ratio=0.35, exclude_2d=keep_p, max_area_frac=0.30, single_object=True,
                )
                if rem_single is not None:
                    cut = _make_cutout(x_cpu[b], _patches_to_pixels(rem_single, image_size, rings=0), feather_px=3)
                    if cut is not None:
                        remove_cutouts.append(cut)

            rem_center = _largest_center_px(rem_mask_px)
            if rem_center is None:
                continue
            keep_center = _largest_center_px(keep_mask_px) if (keep_mask_px is not None and keep_mask_px.any()) else None

            pending.append((len(pending), x_cpu[b], rem_mask_px, keep_mask_px, keep_erase_px, rem_center, keep_center))

    if not pending:
        raise ValueError(f"no class-{k} recipient images found with removable concepts {remove_cluster}")

    def _inpaint_one(item):
        item_i, img_chw, rem_mask_px, keep_mask_px, keep_erase_px, rem_center, keep_center = item
        gen = torch.Generator().manual_seed(seed + item_i)
        no_rem = impute(img_chw, rem_mask_px, noise=0.01, generator=gen, max_size=impute_max_size).half()
        no_keep = (
            impute(img_chw, keep_erase_px, noise=0.01, generator=gen, max_size=impute_max_size).half()
            if keep_erase_px is not None else None
        )
        return {
            "orig": img_chw.half(),
            "no_remove": no_rem,
            "no_keep": no_keep,
            "keep_mask": keep_mask_px,
            "rem_center": rem_center,
            "keep_center": keep_center,
        }

    workers = min(8, os.cpu_count() or 1)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        recipients = list(pool.map(_inpaint_one, pending))

    # 5. Cache non-target-class images for anti-shortcut pasting negatives
    other_idx = (labels_all != k).nonzero().flatten().numpy()
    rng.shuffle(other_idx)
    other_pick = other_idx[:min(len(other_idx), n_other)].tolist()
    other_imgs = [img.half() for img in data.images("train", other_pick)] if other_pick else []

    elapsed = time.perf_counter() - t0
    donor_counts = ", ".join(f"c{dc}:{len(donors_by_c[dc])}" for dc in donor_cids) or f"remove_cutouts:{len(remove_cutouts)}"
    print(f"CounterfactualBank ready in {elapsed:.1f}s: {len(recipients)} recipients, "
          f"cutouts=[{donor_counts}], {len(other_imgs)} other-class anchors")

    return CounterfactualBank(
        ref=ref.cpu(),
        remove_cids=remove_cids,
        remove_cluster=remove_cluster,
        donor_cids=donor_cids,
        keep_cids=keep_cids,
        recipients=recipients,
        donors=donors,
        remove_cutouts=remove_cutouts,
        other_imgs=other_imgs,
        image_size=image_size,
    )


@torch.no_grad()
def preview_counterfactuals(bank, model, sae, data, layer, edit, n=4, seed=0):
    """Plot ``n`` examples of ``[Original | Pos CF | Neg (erased) | Neg (paste)]`` with live rule scores."""
    device = next(model.parameters()).device
    model.eval()
    sae.to(device).eval()
    rng = np.random.default_rng(seed)
    ref = bank.ref.to(device)
    n = min(n, len(bank.recipients))

    rows_imgs = []
    for i in range(n):
        rec = bank.recipients[i]
        orig_img = rec["orig"].float()
        if bank.donors:
            cut = bank.donors[int(rng.integers(len(bank.donors)))]
            pos_img = _paste_cutout(rec["no_remove"], cut, rec["rem_center"], keep_mask_hw=rec["keep_mask"],
                                    jitter_px=8, rng=rng)
            neg_e = rec["no_remove"].float()
            if rec["no_keep"] is not None:
                cut2 = bank.donors[int(rng.integers(len(bank.donors)))]
                ctr = rec["keep_center"] if rec["keep_center"] is not None else rec["rem_center"]
                neg_p = _paste_cutout(rec["no_keep"], cut2, ctr, jitter_px=8, rng=rng)
            else:
                neg_p = neg_e
        else:
            pos_img = rec["no_remove"].float()
            neg_e = rec["no_keep"].float() if rec["no_keep"] is not None else orig_img
            if bank.remove_cutouts and bank.other_imgs:
                h, w = bank.image_size
                other = bank.other_imgs[i % len(bank.other_imgs)]
                cut = bank.remove_cutouts[i % len(bank.remove_cutouts)]
                neg_p = _paste_cutout(other, cut, (h // 2, w // 2), jitter_px=24, rng=rng)
            else:
                neg_p = neg_e
        rows_imgs.extend([orig_img, pos_img, neg_e, neg_p])

    batch = torch.stack(rows_imgs).to(device)
    out = model.run_with_features(batch, layers=[layer])
    logits = out.logits
    probs = F.softmax(logits.float(), dim=-1)[:, edit.class_id].cpu()
    tokens, _ = model.spatial_tokens(out.features[layer])
    z = sae.encode(tokens.float().reshape(-1, tokens.shape[-1])).view(len(batch), tokens.shape[1], -1)
    s = z.amax(dim=1)
    r_vals = edit.evaluate(s, ref).cpu()
    rem_vals = edit.remove_prob(s, ref).cpu()

    vis = denormalize(batch, data.mean, data.std).permute(0, 2, 3, 1).numpy()
    cols = ["Original", "Pos CF", "Neg (erased)", "Neg (paste)"]
    fig, axes = plt.subplots(n, 4, figsize=(13, 3.2 * n), squeeze=False)
    for idx in range(len(batch)):
        r_i, c_i = divmod(idx, 4)
        ax = axes[r_i, c_i]
        ax.imshow(vis[idx])
        ax.set_title(
            f"{cols[c_i]}\nr={r_vals[idx]:.2f}  rem={rem_vals[idx]:.2f}  P{edit.class_id}={probs[idx]:.2f}",
            fontsize=9,
        )
        ax.axis("off")
    fig.tight_layout()
    return fig


def align_classifier(model, sae, data, layer, edit, bank=None, device=None, train_enc=None,
                     epochs=6, batch_size=32, cf_batch=8, lr=3e-4, weight_decay=1e-4,
                     anchor_coef=1.0, pos_coef=2.0, neg_coef=1.5, kl_other_coef=0.5,
                     jitter_px=12, precision="bf16", seed=0, out_dir=None, classifier_cfg=None):
    """Align only the layers downstream of ``layer`` to ``edit`` via semantic rule loss on pixel-space counterfactuals.

    Because counterfactuals are composited in **pixel space** using unsupervised object regions and
    passed through the full model from block 0 (with ``blocks.0..layer`` frozen), upstream attention
    cannot leak removed confounders or trigger correlated-twin Hydra shortcuts, and the SAE at
    ``layer`` remains 100% drift-free for closed-loop Phase 1 re-verification.

    Args:
        model (toolbox.torch.VisionModel): Original trained classifier (kept unchanged).
        sae (toolbox.torch.SparseAutoencoder): Frozen SAE at ``layer``.
        data (data.Data): Dataset wrapper.
        layer (str): Layer whose SAE concepts define ``edit``; everything up to ``layer`` is frozen.
        edit (RuleEdit): Edited logic rule specifying the desired class-``class_id`` decision.
        bank (CounterfactualBank, optional): Precomputed bank from `build_counterfactual_bank`.
        device (torch.device | str, optional): Training device.
        train_enc (dict, optional): Precomputed `concepts.encode` output on ``train``.
        epochs (int): Alignment epochs over the training split.
        batch_size (int): Clean anchor mini-batch size.
        cf_batch (int): Counterfactual batch size per polarity (``cf_batch`` positive + ``cf_batch`` negative).
        lr (float): AdamW learning rate for downstream parameters.
        weight_decay (float): AdamW weight decay.
        anchor_coef (float): Weight on clean training cross-entropy.
        pos_coef (float): Weight on semantic rule loss for verified positive counterfactuals.
        neg_coef (float): Weight on semantic rule loss for verified negative counterfactuals.
        kl_other_coef (float): Weight on KL distillation to ``orig`` on non-target classes.
        jitter_px (int): Random pixel shift jitter when pasting cutouts.
        precision (str): Autocast precision (``"bf16"``, ``"fp16"``, ``"fp32"``).
        seed (int): RNG seed.
        out_dir (str | Path, optional): Directory to save ``classifier.safetensors`` (+ ``config.yaml``).
        classifier_cfg (ClassifierConfig, optional): Saved alongside checkpoint when ``out_dir`` is set.

    Returns:
        tuple: ``(aligned_model, history)`` where ``aligned_model`` is in eval mode with frozen params.
    """
    device = torch.device(next(model.parameters()).device if device is None else device)
    orig = model.to(device).eval().requires_grad_(False)
    aligned = copy.deepcopy(orig).to(device)
    sae = sae.to(device).eval().requires_grad_(False)

    if bank is None:
        bank = build_counterfactual_bank(orig, sae, data, layer, edit, device=device,
                                         train_enc=train_enc, seed=seed)

    sample_x = bank.recipients[0]["orig"].float().unsqueeze(0).to(device)
    n_train_p, n_total_p = freeze_upstream(aligned, layer, sample_x)
    print(f"Aligning downstream of {layer}: {n_train_p:,} / {n_total_p:,} parameters trainable")

    ref = bank.ref.to(device)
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
    history = []
    bar = tqdm(total=len(train_loader))

    for epoch in range(epochs):
        aligned.eval()  # keep norm/dropout eval; downstream weights stay trainable
        bar.reset()
        bar.set_description(f"align {epoch + 1}/{epochs}")
        tot_a = tot_p = tot_n = 0.0
        pos_valid_cnt = pos_hits = pos_total = 0
        neg_valid_cnt = neg_supp = neg_total = 0

        for batch in train_loader:
            images = batch["image"].to(device)
            labels = batch["label"].to(device)
            other_mask = labels != k

            with torch.no_grad(), autocast(device, precision):
                orig_logits = orig(images)

            x_pos = bank.sample_pos(cf_batch, rng, jitter_px=jitter_px)
            x_neg = bank.sample_neg(cf_batch, rng, jitter_px=jitter_px)
            x_cf = torch.cat([x_pos, x_neg], dim=0).to(device)

            captured = {}

            def capture_hook(activation):
                captured["act"] = activation.detach()
                return activation

            with autocast(device, precision):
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

                with aligned.intervene({layer: capture_hook}):
                    cf_logits = aligned(x_cf)

                with torch.no_grad(), torch.amp.autocast(device_type=device.type, enabled=False):
                    tokens, _ = aligned.spatial_tokens(captured["act"])
                    z = sae.encode(tokens.float().reshape(-1, tokens.shape[-1])).view(len(x_cf), tokens.shape[1], -1)
                    s_cf = z.amax(dim=1)
                    r_cf = edit.evaluate(s_cf, ref)
                    rem_cf = edit.remove_prob(s_cf, ref)

                m = cf_batch
                r_pos, rem_pos = r_cf[:m], rem_cf[:m]
                r_neg = r_cf[m:]
                pos_valid = (r_pos > 0.5) & (rem_pos < 0.5)
                neg_valid = r_neg < 0.5

                loss_pos = semantic_rule_loss(cf_logits[:m], k, r_pos, valid_mask=pos_valid)
                loss_neg = semantic_rule_loss(cf_logits[m:], k, r_neg, valid_mask=neg_valid)

                loss = (anchor_coef * loss_anchor + kl_other_coef * loss_kl_other
                        + pos_coef * loss_pos + neg_coef * loss_neg)

            stepper.backward(loss)

            with torch.no_grad():
                pv = int(pos_valid.sum().item())
                nv = int(neg_valid.sum().item())
                pos_valid_cnt += pv
                pos_total += m
                if pv > 0:
                    pos_hits += int((cf_logits[:m].argmax(-1)[pos_valid] == k).sum().item())
                neg_valid_cnt += nv
                neg_total += m
                if nv > 0:
                    neg_supp += int((cf_logits[m:].argmax(-1)[neg_valid] != k).sum().item())

            tot_a += loss_anchor.item()
            tot_p += loss_pos.item()
            tot_n += loss_neg.item()
            bar.update()
            bar.set_postfix(
                anc=f"{loss_anchor.item():.3f}",
                pv=f"{pos_valid_cnt / max(pos_total, 1):.0%}",
                pos=f"{pos_hits / max(pos_valid_cnt, 1):.0%}",
                neg=f"{neg_supp / max(neg_valid_cnt, 1):.0%}",
            )

        steps = len(train_loader)
        stats = {
            "epoch": epoch + 1,
            "anchor_loss": tot_a / steps,
            "pos_loss": tot_p / steps,
            "neg_loss": tot_n / steps,
            "pos_valid": pos_valid_cnt / max(pos_total, 1),
            "pos_acc": pos_hits / max(pos_valid_cnt, 1),
            "neg_valid": neg_valid_cnt / max(neg_total, 1),
            "neg_supp": neg_supp / max(neg_valid_cnt, 1),
        }
        history.append(stats)
        print(
            f"align {epoch + 1}/{epochs}  anchor {stats['anchor_loss']:.4f}  "
            f"pos_cf {stats['pos_acc']:.1%} (valid {stats['pos_valid']:.0%})  "
            f"neg_supp {stats['neg_supp']:.1%} (valid {stats['neg_valid']:.0%})"
        )
    bar.close()

    aligned.eval().requires_grad_(False)
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        save_weights(aligned.model, out_dir / "classifier.safetensors")
        if classifier_cfg is not None:
            save_yaml(classifier_cfg, out_dir / "config.yaml")
    return aligned, history
