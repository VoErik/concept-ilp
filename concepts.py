from dataclasses import replace

import torch
import torch.nn.functional as F
from tqdm import tqdm
from toolbox import OptimizerConfig, ScheduleConfig
from toolbox.torch import Stepper, autocast, create_optimizer, create_scheduler, grad_scaler


@torch.no_grad()
def cache_activations(model, loader, layers, device):
    """Each layer's patch vectors over a loader's images, ``{layer: [images * R, D]}`` float16 on the CPU."""
    model.eval()
    chunks = {layer: [] for layer in layers}
    for batch in loader:
        features = model.run_with_features(batch["image"].to(device), layers=list(layers)).features
        for layer in layers:
            tokens, _ = model.spatial_tokens(features[layer])
            chunks[layer].append(tokens.flatten(0, 1).half().cpu())
    return {layer: torch.cat(chunk) for layer, chunk in chunks.items()}


def _replace_tokens(model, activation, tokens):
    """Put ``[B, R, D]`` patch tokens back into an activation shaped like ``activation`` (prefix tokens kept)."""
    if activation.dim() == 3:
        return torch.cat([activation[:, :activation.shape[1] - tokens.shape[1]], tokens], 1)
    if getattr(model.model, "output_fmt", "NCHW") == "NHWC":
        return tokens.reshape(activation.shape)
    b, d, h, w = activation.shape
    return tokens.reshape(b, h, w, d).permute(0, 3, 1, 2)


def train_sae_e2e(model, sae, data, layers, cfg, device):
    """End-to-end fine-tuning of ``sae`` through the frozen classifier (no ground-truth labels).

    Hard-replaces spatial patch tokens at ``layers`` with ``sae(tokens)`` and minimizes normalized
    reconstruction loss (FVU, plus Matryoshka prefix FVU if configured), temperature-scaled KL
    divergence, and centered-logit MSE against the unmodified classifier's own outputs.

    Args:
        model (toolbox.torch.VisionModel): Frozen classifier.
        sae (toolbox.torch.SparseAutoencoder): SAE to fine-tune in-place.
        data (data.Data): Dataset (uses the training split without augmentation).
        layers (Sequence[str]): Layer(s) where ``sae`` replaces spatial tokens.
        cfg (config.ConceptConfig): Stage settings (uses ``e2e_*``, ``*_coef``, ``kl_temp``,
            ``precision``, ``seed``).
        device (torch.device): Device to train on.
    """
    device = torch.device(device)
    model.eval().requires_grad_(False)
    sae.to(device).train().requires_grad_(True)
    layers = list(layers)
    drop_last = len(data.train) >= cfg.e2e_batch_size
    loader = replace(data, batch_size=cfg.e2e_batch_size).loader(
        "train", augment=False, shuffle=True, drop_last=drop_last, seed=cfg.seed
    )
    total_steps = max(1, cfg.e2e_epochs * len(loader))
    e2e_optim = OptimizerConfig(
        name="adam",
        lr=cfg.e2e_lr,
        weight_decay=0.0,
        grad_clip_norm=1.0,
        schedule=ScheduleConfig(name="cosine", warmup_steps=min(100, total_steps // 10), min_ratio=0.05),
    )
    optimizer = create_optimizer(sae, e2e_optim)
    scheduler = create_scheduler(optimizer, e2e_optim, total_steps=total_steps)
    stepper = Stepper.from_config(optimizer, e2e_optim, scheduler=scheduler, scaler=grad_scaler(device, cfg.precision))

    prefixes = [m for m in (getattr(sae.cfg, "matryoshka", None) or ()) if m < sae.cfg.n_latents]
    l1_coef = float(getattr(sae.cfg, "l1_coef", 0.0) or 0.0)
    normalize_decoder = bool(getattr(sae.cfg, "normalize_decoder", False))
    temp = float(cfg.kl_temp)

    bar = tqdm(total=len(loader))
    for epoch in range(cfg.e2e_epochs):
        sae.train()
        bar.reset()
        bar.set_description(f"e2e {epoch + 1}/{cfg.e2e_epochs}")
        tot_loss = tot_fvu = tot_kl = tot_logit = 0.0
        hits = seen = 0
        for batch in loader:
            images = batch["image"].to(device)
            with torch.no_grad(), autocast(device, cfg.precision):
                base_logits = model(images)

            captured = {}

            def make_hook(layer):
                def fn(activation):
                    tokens, _ = model.spatial_tokens(activation)
                    flat = tokens.float().reshape(-1, tokens.shape[-1])
                    with torch.amp.autocast(device_type=device.type, enabled=False):
                        recon_flat, z_flat = sae(flat)
                    captured[layer] = (flat.detach(), recon_flat, z_flat)
                    recon = recon_flat.view_as(tokens)
                    return _replace_tokens(model, activation, recon.to(tokens.dtype))
                return fn

            with autocast(device, cfg.precision):
                with model.intervene({layer: make_hook(layer) for layer in layers}):
                    sae_logits = model(images)

            sae_logits_f = sae_logits.float()
            base_logits_f = base_logits.float()

            recon_losses, fvu_vals, l1_losses = [], [], []
            for flat, recon_flat, z_flat in captured.values():
                denom = (flat - flat.mean(0, keepdim=True)).pow(2).mean().clamp(min=1e-6)
                fvu = (recon_flat - flat).pow(2).mean() / denom
                fvu_vals.append(fvu.detach())
                layer_losses = [fvu]
                if prefixes and hasattr(sae, "W_dec"):
                    for m in prefixes:
                        prefix_recon = recon_flat - (z_flat[:, m:] @ sae.W_dec[m:])
                        layer_losses.append((prefix_recon - flat).pow(2).mean() / denom)
                recon_losses.append(sum(layer_losses) / len(layer_losses))
                if l1_coef > 0:
                    l1_losses.append(l1_coef * z_flat.abs().sum(-1).mean())

            recon_loss = sum(recon_losses) / len(recon_losses)
            fvu_mean = sum(fvu_vals) / len(fvu_vals)
            l1_loss = sum(l1_losses) / len(l1_losses) if l1_losses else recon_loss.new_zeros(())

            kl_loss = (temp * temp) * F.kl_div(
                F.log_softmax(sae_logits_f / temp, dim=-1),
                F.softmax(base_logits_f / temp, dim=-1),
                reduction="batchmean",
            )
            sae_centered = sae_logits_f - sae_logits_f.mean(-1, keepdim=True)
            base_centered = base_logits_f - base_logits_f.mean(-1, keepdim=True)
            logit_loss = F.mse_loss(sae_centered, base_centered)

            loss = cfg.recon_coef * recon_loss + cfg.kl_coef * kl_loss + cfg.logit_coef * logit_loss + l1_loss
            stepper.backward(loss)
            if normalize_decoder and hasattr(sae, "W_dec"):
                with torch.no_grad():
                    sae.W_dec.data = F.normalize(sae.W_dec.data, dim=-1)

            tot_loss += loss.item()
            tot_fvu += fvu_mean.item()
            tot_kl += kl_loss.item()
            tot_logit += logit_loss.item()
            hits += (sae_logits_f.argmax(-1) == base_logits_f.argmax(-1)).sum().item()
            seen += len(images)
            bar.update()
            bar.set_postfix(
                fvu=f"{tot_fvu / bar.n:.3f}",
                kl=f"{tot_kl / bar.n:.3f}",
                fid=f"{hits / seen:.3f}",
            )
        n = len(loader)
        bar.write(f"e2e {epoch + 1}/{cfg.e2e_epochs}  loss {tot_loss / n:.4f}  fvu {tot_fvu / n:.3f}  "
                  f"kl {tot_kl / n:.4f}  logit_mse {tot_logit / n:.4f}  train fid {hits / seen:.4f}")
    bar.close()
    sae.eval()


def encode(model, saes, loader, device, attribution=True):
    """Run the classifier over a loader and read its concepts at each layer of ``saes``.

    The activations stay as they are; when ``attribution=True``, each layer's concepts enter the
    forward pass through their decoder contribution with zero value, so the gradient of the
    predicted class's centered logit reaches them (and, through the unchanged activations, the
    earlier layers). When ``attribution=False``, runs under ``torch.no_grad()`` (much faster and
    lower memory, e.g. for test splits and removal examples).

    Args:
        model (toolbox.torch.VisionModel): The classifier.
        saes (dict[str, toolbox.torch.SparseAutoencoder]): SAE per layer.
        loader (DataLoader): Unshuffled loader; outputs follow its order. A batch may carry ``remove``,
            ``{layer: [B, n_concepts] bool}``: these concepts are removed at that layer first (their
            decoder contribution subtracted, the rest of the activation kept), then everything is read.
        device (torch.device): Device to run on.
        attribution (bool): Compute gradient x activation attributions (default True).

    Returns:
        dict: ``logits`` ``[N, classes]``, ``labels`` ``[N]``, per layer ``strength`` (each
        concept's largest activation over the patches), and (when ``attribution=True``)
        ``attribution`` (gradient x activation for the predicted class's logit minus the mean logit,
        summed over the patches), ``{layer: [N, n_concepts]}``.
    """
    model.eval()
    out = {"logits": [], "labels": [], "strength": {layer: [] for layer in saes}}
    if attribution:
        out["attribution"] = {layer: [] for layer in saes}
    for batch in loader:
        latents, remove = {}, batch.get("remove", {})

        def edit(sae, layer):
            def fn(activation):
                tokens, _ = model.spatial_tokens(activation)
                with torch.no_grad():
                    if layer in remove:
                        mask = remove[layer].to(tokens.device, tokens.dtype)[:, None]
                        tokens = tokens - ((sae.encode(tokens) * mask) @ sae.W_dec).to(tokens.dtype)
                    z = sae.encode(tokens)
                if not attribution:
                    latents[layer] = z
                    if layer in remove:
                        return _replace_tokens(model, activation, tokens)
                    return activation
                latents[layer] = z.requires_grad_()
                part = z @ sae.W_dec
                return _replace_tokens(model, activation, tokens + (part - part.detach()).to(tokens.dtype))
            return fn

        ctx = torch.enable_grad() if attribution else torch.no_grad()
        with ctx, model.intervene({layer: edit(sae, layer) for layer, sae in saes.items()}):
            logits = model(batch["image"].to(device))
            if attribution:
                target = logits.argmax(-1)
                score = (logits[torch.arange(len(target)), target] - logits.mean(-1)).sum()
                grads = torch.autograd.grad(score, [latents[layer] for layer in saes])
        out["logits"].append(logits.detach().cpu())
        out["labels"].append(torch.as_tensor(batch["label"]))
        if attribution:
            for layer, g in zip(saes, grads):
                z = latents[layer].detach()
                out["strength"][layer].append(z.amax(1).cpu())
                out["attribution"][layer].append((z * g).sum(1).cpu())
        else:
            for layer in saes:
                out["strength"][layer].append(latents[layer].amax(1).cpu())
    result = {
        "logits": torch.cat(out["logits"]),
        "labels": torch.cat(out["labels"]),
        "strength": {layer: torch.cat(v) for layer, v in out["strength"].items()},
    }
    if attribution:
        result["attribution"] = {layer: torch.cat(v) for layer, v in out["attribution"].items()}
    return result


def relevance(out, layer, n_classes):
    """Per class, each concept's mean attribution over the images predicted as the class,
    ``[classes, n_concepts]`` (NaN for classes never predicted)."""
    predicted = out["logits"].argmax(-1)
    return torch.stack([out["attribution"][layer][predicted == k].mean(0) for k in range(n_classes)])


def select_concepts(out, n_classes, top=8, max_corr=0.75, pool=64):
    """Pick up to ``top`` relevant concepts per class while deduplicating highly correlated twins.

    Ranks all ``(layer, concept)`` pairs by mean attribution to each predicted class, then greedily
    selects concepts whose training-set ``strength`` Pearson correlation with already-selected
    concepts for that class is at most ``max_corr`` (skipping redundant cross-layer or feature-split
    duplicates).

    Args:
        out (dict): `encode` output on the training split (must include ``attribution``).
        n_classes (int): Number of classes.
        top (int): Maximum concepts selected per class.
        max_corr (float | None): Maximum allowed pairwise correlation within a class (None disables
            deduplication).
        pool (int): Number of top-attributed candidates inspected per class when deduplicating.

    Returns:
        tuple: ``(relevant, rel)`` where ``relevant`` is ``{k: [(layer, concept), ...]}`` and
        ``rel`` is ``{layer: [classes, n_concepts]}`` from `relevance`.
    """
    layers = list(out["attribution"])
    rel = {layer: relevance(out, layer, n_classes) for layer in layers}
    index = [(layer, c) for layer in layers for c in range(rel[layer].shape[1])]
    relevant = {}
    for k in range(n_classes):
        scores = torch.cat([rel[layer][k] for layer in layers]).nan_to_num(float("-inf"))
        order = scores.topk(min(max(pool, top), len(scores)))
        candidates = [index[i] for i, s in zip(order.indices.tolist(), order.values.tolist()) if s > 0]
        if max_corr is None or len(candidates) <= 1:
            relevant[k] = candidates[:top]
            continue
        mat = torch.stack([out["strength"][layer][:, c].float() for layer, c in candidates], dim=1)
        centered = mat - mat.mean(0, keepdim=True)
        norms = centered.norm(dim=0, keepdim=True).clamp(min=1e-8)
        unit = centered / norms
        picked_idx = []
        for idx in range(len(candidates)):
            if picked_idx:
                corrs = (unit[:, picked_idx].T @ unit[:, idx]).abs()
                if corrs.max().item() > max_corr:
                    continue
            picked_idx.append(idx)
            if len(picked_idx) >= top:
                break
        relevant[k] = [candidates[i] for i in picked_idx]
    return relevant, rel


def find_broader_concepts(out, layer, concept, sae=None, top=8, q=0.99, threshold=0.3, max_freq=0.75):
    """Find broader (parent/superclass) concepts for a narrow or confounded ``concept`` at ``layer``.

    Surfaces candidates that fire whenever ``concept`` fires (high ``P(c | concept)``), also fire on
    scenes where ``concept`` is absent (strictly broader, ``1 - P(concept | c)`` high, excluding
    ubiquitous background concepts with ``freq > max_freq``), and—when ``sae`` is passed—align with
    ``concept``'s decoder direction (separating e.g. *large cube* from co-occurring *large cylinder*).

    Args:
        out (dict): `encode` output on the training split.
        layer (str): Layer name.
        concept (int): Narrow/confounded concept index (e.g. *gray cube*).
        sae (toolbox.torch.SparseAutoencoder, optional): Layer's SAE (for decoder cosine similarity).
        top (int): Number of candidates to return.
        q (float): Reference quantile for binarization.
        threshold (float): Share of reference strength to count a concept as on.
        max_freq (float): Exclude ubiquitous concepts active in more than this share of images.

    Returns:
        list[dict]: Ranked candidate dicts with ``concept``, ``score``, ``recall_old``, ``freq``,
        ``extra_frac``, and ``dec_cos``.
    """
    strength = out["strength"][layer].float()
    on_vals = strength.where(strength > 0, torch.nan)
    ref = on_vals.nanquantile(q, dim=0).nan_to_num(torch.inf)
    on = strength >= threshold * ref[None, :]  # [N, C]
    old = on[:, concept]
    old_sum = old.float().sum().clamp(min=1.0)
    c_sum = on.float().sum(0)
    both = (on & old[:, None]).float().sum(0)

    freq = c_sum / float(len(on))
    recall_old = both / old_sum                    # P(c | old)
    extra_frac = 1.0 - (both / c_sum.clamp(min=1)) # 1 - P(old | c): share of c's fires outside old

    if sae is not None and hasattr(sae, "W_dec"):
        w = F.normalize(sae.W_dec.detach().float().cpu(), dim=-1)
        dec_cos = w @ w[concept]
        score = recall_old * extra_frac * dec_cos.clamp(min=0.05)
    else:
        dec_cos = torch.zeros_like(freq)
        score = recall_old * extra_frac

    valid = (c_sum > 0) & (freq <= max_freq) & (recall_old >= 0.4) & (extra_frac >= 0.15)
    valid[concept] = False
    if valid.sum().item() < top:
        valid = (c_sum > 0) & (freq <= max_freq) & (extra_frac > 0.05)
        valid[concept] = False

    ranked_score = score.where(valid, torch.full_like(score, float("-inf")))
    k = min(top, int(valid.sum().item()))
    top_idx = ranked_score.topk(k).indices.tolist() if k > 0 else []
    return [
        {
            "concept": int(c),
            "score": float(score[c].item()),
            "recall_old": float(recall_old[c].item()),
            "freq": float(freq[c].item()),
            "extra_frac": float(extra_frac[c].item()),
            "dec_cos": float(dec_cos[c].item()),
        }
        for c in top_idx
    ]


def find_concept_cluster(out, layer, concept, min_corr=0.6, top=16):
    """Find ``concept`` and all its correlated SAE twins (Pearson ``r >= min_corr`` on ``strength``).

    Returns:
        list[tuple[int, float]]: ``(concept_id, corr)`` sorted descending, starting with ``concept``.
    """
    mat = out["strength"][layer].float()
    centered = mat - mat.mean(0, keepdim=True)
    norms = centered.norm(dim=0).clamp(min=1e-8)
    unit = centered / norms[None, :]
    corrs = unit.T @ unit[:, concept]
    corrs[concept] = 1.0
    order = corrs.argsort(descending=True).tolist()
    cluster = [(int(c), float(corrs[c].item())) for c in order if c == concept or corrs[c].item() >= min_corr]
    return cluster[:top]


def find_similar_concepts(sae, concept, out=None, layer=None, top=10, max_freq=0.75):
    """Find nearest sibling concepts in decoder space (``cos(W_dec[c], W_dec[concept])``).

    Unlike `find_broader_concepts`, this does **not** require ``P(c | concept)`` to be high—so it
    catches feature-absorbed siblings (e.g. non-gray *large cube* latents that fire on class 1/2
    distractors while ``c23`` absorbs gray cubes in class 0).
    """
    w = F.normalize(sae.W_dec.detach().float().cpu(), dim=-1)
    cos = w @ w[concept]
    cos[concept] = float("-inf")

    freq = None
    if out is not None and layer is not None:
        s = out["strength"][layer].float()
        freq = (s > 0).float().mean(0)
        cos = cos.where(freq <= max_freq, torch.full_like(cos, float("-inf")))

    idx = cos.topk(min(top, len(cos) - 1)).indices.tolist()
    return [
        {
            "concept": int(c),
            "dec_cos": float(cos[c].item()),
            "freq": float(freq[c].item()) if freq is not None else float("nan"),
        }
        for c in idx
        if cos[c].item() > float("-inf")
    ]


@torch.no_grad()
def find_patch_overlapping_concepts(model, sae, data, out, layer, concept, split="train",
                                    n_images=128, top=10, max_freq=0.75, batch_size=32):
    """Find concepts that fire on the **exact same patches** as ``concept`` (same-object attributes).

    Separates co-located attributes of the same object (e.g. pure *gray*, *large*, *cube* on a gray
    cube) from concepts on *other* co-occurring objects (like *large cylinder*, which has ~0 patch
    overlap even though image-level ``P(cyl | gray_cube) = 1``).
    """
    model.eval()
    sae.eval()
    dev = next(model.parameters()).device
    s = out["strength"][layer].float()
    ref = s.where(s > 0, torch.nan).nanquantile(0.99, dim=0).nan_to_num(torch.inf)
    active_imgs = (s[:, concept] >= 0.3 * ref[concept]).nonzero().flatten()
    if len(active_imgs) == 0:
        active_imgs = s[:, concept].topk(min(n_images, len(s))).indices
    else:
        perm = torch.randperm(len(active_imgs), generator=torch.Generator().manual_seed(0))[:n_images]
        active_imgs = active_imgs[perm]

    n_latents = sae.cfg.n_latents
    overlap_sum = torch.zeros(n_latents, dtype=torch.float64)
    total_patches = 0
    for start in range(0, len(active_imgs), batch_size):
        idx = active_imgs[start:start + batch_size].tolist()
        x = data.images(split, idx).to(dev)
        feats = model.run_with_features(x, layers=[layer]).features[layer]
        tokens, _ = model.spatial_tokens(feats)
        z = sae.encode(tokens.float().reshape(-1, tokens.shape[-1])).view(len(idx), tokens.shape[1], n_latents)
        mask = z[:, :, concept] >= 0.3 * float(ref[concept])
        if mask.any():
            on_patches = (z[mask] > 0).double().sum(0).cpu()
            overlap_sum += on_patches
            total_patches += int(mask.sum().item())

    overlap_rate = (overlap_sum / max(total_patches, 1)).float()
    freq = (s > 0).float().mean(0)
    valid = (freq <= max_freq) & (overlap_rate > 0)
    valid[concept] = False
    ranked = overlap_rate.where(valid, torch.full_like(overlap_rate, float("-inf")))
    k = min(top, int(valid.sum().item()))
    top_idx = ranked.topk(k).indices.tolist() if k > 0 else []
    return [
        {
            "concept": int(c),
            "patch_overlap": float(overlap_rate[c].item()),
            "freq": float(freq[c].item()),
        }
        for c in top_idx
    ]


@torch.no_grad()
def patch_concepts(model, sae, x, layer):
    """Each patch's concepts at a layer for a batch of images: ``([B, R, n_concepts], (rows, cols))``."""
    model.eval()
    features = model.run_with_features(x.to(next(model.parameters()).device), layers=layer).features
    tokens, grid = model.spatial_tokens(features)
    return sae.encode(tokens).cpu(), grid
