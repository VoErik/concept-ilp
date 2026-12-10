"""Concepts: the classifier's activations at one layer, decomposed by a sparse autoencoder.

The classifier is a toolbox `VisionModel`; the *concept site* is the output of one of its layers
(``ConceptConfig.layer``), arranged as one vector per image patch (`VisionModel.spatial_tokens`:
ViT tokens without the class and register tokens, or CNN feature-map cells). Each SAE latent is
a concept; concepts never see labels.

* `site_tokens`: logits and concept-site tokens of a batch.
* `cache_activations`: all concept-site vectors of a dataset (the SAE's training data).
* `encode_dataset`: run classifier + SAE over a dataset and keep compact per-image outputs.
* `patch_map`, `active_concepts`: where a concept is on in each image; which concepts are on in one image.
* `class_accuracy`, `describe_concepts`: the classifier per class; concepts by the classes they fire on.
"""

import contextlib
import itertools
import re

import torch
import torch.nn.functional as F


def site_tokens(model, x, layer):
    """The logits and the concept-site tokens of a batch.

    Args:
        model (toolbox.torch.VisionModel): The classifier.
        x (torch.Tensor): ``[B, 3, H, W]`` normalized images.
        layer (str): Layer whose output is the concept site.

    Returns:
        tuple: ``(logits [B, classes], tokens [B, R, D], grid (rows, cols))``.
    """
    out = model.run_with_features(x, layers=layer)
    tokens, grid = model.spatial_tokens(out.features)
    return out.logits, tokens, grid


@torch.no_grad()
def cache_activations(model, loader, layer, device):
    """All concept-site vectors of a loader's images, ``[images * R, D]`` float16 on the CPU."""
    model.eval()
    chunks = []
    for batch in loader:
        _, tokens, _ = site_tokens(model, batch["image"].to(device), layer)
        chunks.append(tokens.flatten(0, 1).half().cpu())
    return torch.cat(chunks)


@torch.no_grad()
def encode_dataset(model, sae, loader, layer, device):
    """Run the classifier and the SAE over a dataset and keep compact per-image outputs.

    Patch-level latents would not fit in memory for a whole dataset (images x patches x
    concepts), so only each patch's k strongest concepts are kept.

    Args:
        model (toolbox.torch.VisionModel): The classifier.
        sae (toolbox.torch.SparseAutoencoder): Trained SAE (eval mode).
        loader (DataLoader): Unshuffled loader (`data.Data.loader`); outputs follow its order.
        layer (str): The concept site.
        device (torch.device): Device to run on.

    Returns:
        dict: ``logits`` ``[N, classes]``; ``labels`` ``[N]``; ``concepts`` ``[N, n_concepts]``
        binary (on in some patch); ``strength`` ``[N, n_concepts]`` (strongest patch);
        ``patch_idx`` / ``patch_val`` ``[N, R, k]`` (each patch's k strongest concepts and their
        activations, k from the SAE's config); ``grid`` ``(rows, cols)``; ``sae_fvu`` (share of
        the activations' variance the SAE fails to reconstruct).
    """
    model.eval()
    keys = ["logits", "labels", "concepts", "strength", "patch_idx", "patch_val"]
    out = {key: [] for key in keys}
    sse = total_sq = count = 0.0
    total = 0
    for batch in loader:
        logits, acts, grid = site_tokens(model, batch["image"].to(device), layer)
        recon, z = sae(acts)
        val, idx = z.topk(sae.cfg.k, dim=-1)
        out["logits"].append(logits.cpu())
        out["labels"].append(torch.as_tensor(batch["label"]))
        out["concepts"].append((z > 0).any(1).float().cpu())
        out["strength"].append(z.max(1).values.cpu())
        out["patch_idx"].append(idx.int().cpu())
        out["patch_val"].append(val.half().cpu())
        a = acts.reshape(-1, acts.shape[-1]).double()
        sse += (recon.reshape(a.shape).double() - a).pow(2).sum().item()
        total_sq += a.pow(2).sum().item()
        total = total + a.sum(0)
        count += len(a)
    result = {key: torch.cat(value) for key, value in out.items()}
    result["grid"] = grid
    result["sae_fvu"] = sse / (total_sq - (total.pow(2).sum() / count).item())
    return result


def reading_block(model, layer):
    """The attention module of the ViT block that reads the concept site ``blocks.<i>``, or None
    (also without a class token)."""
    match = re.fullmatch(r"blocks\.(\d+)", layer)
    blocks = getattr(model.model, "blocks", None)
    if getattr(model.model, "cls_token", None) is None:
        return None
    if match is None or blocks is None or int(match.group(1)) + 1 >= len(blocks):
        return None
    return f"blocks.{int(match.group(1)) + 1}.attn"


@torch.no_grad()
def site_statistics(model, loader, layer, device, sae=None):
    """Per patch of every image: its token's norm at the concept site, and how much the class token
    attends to it in the block that reads the site; the same for the prefix (class and register)
    tokens, which the SAE was not trained on.

    Args:
        model (toolbox.torch.VisionModel): The classifier.
        loader (DataLoader): Unshuffled loader, in the order of `encode_dataset`'s output.
        layer (str): The concept site.
        device (torch.device): Device to run on.
        sae (toolbox.torch.SparseAutoencoder, optional): If given, the prefix tokens are encoded too.

    Returns:
        dict: ``norm`` ``[N, R]``; ``attention`` ``[N, R]`` (the class token's attention to each
        patch, averaged over the heads) and ``prefix_attention`` ``[N, P]`` (to each prefix token,
        the class token itself first), both None unless the site is a ViT block with a class token
        followed by another block; ``prefix_names`` (P names), ``prefix_norm`` ``[N, P]``; with
        ``sae``: ``prefix_idx`` / ``prefix_val`` ``[N, P, k]`` (each prefix token's k strongest
        concepts) and ``prefix_fvu`` ``[P]`` (share of each prefix token's variance over the images
        the SAE fails to reconstruct; NaN for a token that is the same in every image); ``block``
        (the attention module used, or None).
    """
    model.eval()
    block = reading_block(model, layer)
    keys = ("norm", "attention", "prefix_attention", "prefix_norm", "prefix_idx", "prefix_val")
    result = {key: [] for key in keys}
    sse = total = total_sq = 0
    count = 0
    for batch in loader:
        x = batch["image"].to(device)
        with contextlib.ExitStack() as stack:
            acts = stack.enter_context(model.capture(block, mode="input", detach=True)) if block else {}
            full = model.run_with_features(x, layers=layer).features
        tokens, _ = model.spatial_tokens(full)
        n_prefix = full.shape[1] - tokens.shape[1] if full.dim() == 3 else 0
        prefix = full[:, :n_prefix].float()
        result["norm"].append(tokens.norm(dim=-1).float().cpu())
        result["prefix_norm"].append(prefix.norm(dim=-1).cpu())
        if block is not None:
            attn = model.model.get_submodule(block)
            h = acts[block]
            b, n, _ = h.shape
            qkv = attn.qkv(h).reshape(b, n, 3, attn.num_heads, attn.head_dim).permute(2, 0, 3, 1, 4)
            q, k = attn.q_norm(qkv[0][:, :, :1]), attn.k_norm(qkv[1])
            weights = ((q * attn.scale) @ k.transpose(-2, -1)).softmax(-1)[:, :, 0].mean(1).float()
            result["attention"].append(weights[:, n_prefix:].cpu())
            result["prefix_attention"].append(weights[:, :n_prefix].cpu())
        if sae is not None and n_prefix:
            z = sae.encode(prefix)
            val, idx = z.topk(sae.cfg.k, dim=-1)
            result["prefix_idx"].append(idx.int().cpu())
            result["prefix_val"].append(val.half().cpu())
            sse = sse + (sae.decode(z) - prefix).double().pow(2).sum((0, 2))
            total = total + prefix.double().sum(0)
            total_sq = total_sq + prefix.double().pow(2).sum((0, 2))
            count += len(prefix)
    out = {key: torch.cat(value) if value else None for key, value in result.items()}
    out["prefix_fvu"] = None
    if count:
        variance = total_sq - total.pow(2).sum(-1) / count
        out["prefix_fvu"] = torch.where(variance > 1e-6 * total_sq, sse / variance, float("nan")).float().cpu()
    out["prefix_names"] = prefix_names(model, out["prefix_norm"].shape[1])
    out["block"] = block
    return out


def prefix_names(model, n_prefix):
    """Names of a ViT's prefix tokens: ``"class"`` and ``"register <i>"`` (``"prefix <i>"`` if unknown)."""
    backbone = model.model
    names = ["class"] if getattr(backbone, "cls_token", None) is not None else []
    names += [f"register {i}" for i in range(getattr(backbone, "num_reg_tokens", 0) or 0)]
    return names if len(names) == n_prefix else [f"prefix {i}" for i in range(n_prefix)]


def concept_site_statistics(out, site):
    """Per concept: how many patches it fires on, how large their tokens are, and how much the class
    token attends to them.

    Norms and attention are relative to the same image's mean over its patches, so 1 is an average
    patch. Storage tokens (patches holding global information) are few per image, large and
    attended to; a class decision spread over the image fires on many patches.

    Args:
        out (dict): `encode_dataset` output.
        site (dict): `site_statistics` output on the same images.

    Returns:
        dict: ``spread`` (mean number of patches the concept is on in, over the images where it is
        on), ``norm`` and ``attention`` (mean relative norm of, and attention to, its patches; None
        without attention), each ``[n_concepts]`` with NaN for concepts never on.
    """
    n_concepts = out["concepts"].shape[1]
    on = out["patch_val"] > 0
    concept = out["patch_idx"][on].long()
    count = torch.bincount(concept, minlength=n_concepts).float()
    images = out["concepts"].sum(0)
    result = {"spread": count / images.clamp(min=1)}

    def mean_over_patches(values):
        relative = values / values.mean(1, keepdim=True)
        per_entry = relative[:, :, None].expand_as(on)[on]
        return torch.zeros(n_concepts).index_add_(0, concept, per_entry) / count

    result["norm"] = mean_over_patches(site["norm"])
    result["attention"] = mean_over_patches(site["attention"]) if site["attention"] is not None else None
    for key in result:
        if result[key] is not None:
            result[key][images == 0] = float("nan")
    return result


def patch_map(out, concept):
    """Activation of one concept in every patch of every image, ``[N, R]`` (0 where off)."""
    return ((out["patch_idx"] == concept) * out["patch_val"].float()).sum(-1)


def active_concepts(out, i):
    """The concepts on in image ``i``, strongest first: ``[(concept, activation in its strongest patch)]``."""
    on = out["concepts"][i].nonzero().flatten()
    strength = out["strength"][i, on].float()
    order = strength.argsort(descending=True)
    return list(zip(on[order].tolist(), strength[order].tolist()))


def concept_gradients(model, sae, x, layer, target=None):
    """Concepts and the gradient of a class's log probability with respect to them, for a batch.

    The SAE decodes linearly, so the gradient with respect to concept ``c`` in patch ``p`` is
    ``W_dec[c] · g[p]``, with ``g`` the gradient with respect to the concept-site tokens (from
    `toolbox.torch.VisionModel.layer_gradients`). Its product with the concept's activation is the
    concept's first-order contribution to the log probability (gradient x activation, in concept
    space).

    Args:
        model (toolbox.torch.VisionModel): The classifier.
        sae (toolbox.torch.SparseAutoencoder): Trained SAE.
        x (torch.Tensor): ``[B, 3, H, W]`` normalized images.
        layer (str): The concept site.
        target (Sequence[int] | torch.Tensor, optional): Class per image; defaults to the predicted one.

    Returns:
        dict: ``logits`` ``[B, classes]``; ``target`` ``[B]``; ``latents``, ``gradient`` and
        ``attribution`` ``[B, R, n_concepts]`` (activations, gradients and their product per
        patch); ``grid`` ``(rows, cols)``. All on the CPU.
    """
    logits, target, latents, gradient, grid = _gradients(model, sae, x, layer, target)
    return {"logits": logits.cpu(), "target": target.cpu(), "latents": latents.cpu(),
            "gradient": gradient.cpu(), "attribution": (latents * gradient).cpu(), "grid": grid}


def _gradients(model, sae, x, layer, target):
    """`concept_gradients` on the model's device: ``(logits, target, latents, gradient, grid)``."""
    model.eval()
    sae.eval()
    x = x.to(next(model.parameters()).device)
    if target is None:
        with torch.no_grad():
            target = model(x).argmax(-1)
    target = torch.as_tensor(target, device=x.device)
    rows = torch.arange(len(x), device=x.device)
    cap = model.layer_gradients(x, layer, lambda logits: logits.log_softmax(-1)[rows, target].sum())
    tokens, grid = model.spatial_tokens(cap.activations[layer].detach())
    grads, _ = model.spatial_tokens(cap.gradients[layer])
    with torch.no_grad():
        latents = sae.encode(tokens)
        gradient = grads @ sae.W_dec.T
    return cap.output.detach(), target, latents, gradient, grid


def concept_use(model, sae, loader, layer, device):
    """How much each concept contributes to the predicted class of every image of a loader.

    Args:
        model (toolbox.torch.VisionModel): The classifier.
        sae (toolbox.torch.SparseAutoencoder): Trained SAE.
        loader (DataLoader): Unshuffled loader; outputs follow its order.
        layer (str): The concept site.
        device (torch.device): Device to run on.

    Returns:
        dict: ``attribution`` ``[N, n_concepts]`` (gradient x activation for the log probability of
        the predicted class, summed over the patches, see `concept_gradients`) and ``target`` ``[N]``
        (the predicted classes).
    """
    attribution, targets = [], []
    for batch in loader:
        _, target, latents, gradient, _ = _gradients(model, sae, batch["image"].to(device), layer, None)
        attribution.append((latents * gradient).sum(1).cpu())
        targets.append(target.cpu())
    return {"attribution": torch.cat(attribution), "target": torch.cat(targets)}


def class_use(use, n_classes):
    """Per class, each concept's mean contribution over the images predicted as it, ``[classes, n_concepts]``
    (`concept_use` output; NaN for classes never predicted)."""
    per_class = torch.full((n_classes, use["attribution"].shape[1]), float("nan"))
    for k in range(n_classes):
        if (use["target"] == k).any():
            per_class[k] = use["attribution"][use["target"] == k].mean(0)
    return per_class


def gradient_concepts(grads, i=0, top=20):
    """One image's active concepts, the concepts the gradient points to, and their intersection.

    Args:
        grads (dict): `concept_gradients` output.
        i (int): The image in its batch.
        top (int): Number of concepts the gradient points to.

    Returns:
        dict: ``active`` (the concepts on in the image, strongest first, by activation in their
        strongest patch), ``gradient`` (the ``top`` concepts with the largest gradient summed over
        the patches, on or not), ``both`` (the concepts in ``gradient`` that are on, by attribution)
        and per concept ``strength``, ``total_gradient`` and ``attribution`` (summed over the
        patches) ``[n_concepts]``.
    """
    strength = grads["latents"][i].max(0).values
    total_gradient = grads["gradient"][i].sum(0)
    attribution = grads["attribution"][i].sum(0)
    on = strength > 0
    active = [c for c in strength.argsort(descending=True).tolist() if on[c]]
    pointed = [c for c in total_gradient.argsort(descending=True)[:top].tolist() if total_gradient[c] > 0]
    both = sorted((c for c in pointed if on[c]), key=lambda c: -attribution[c].item())
    return {"active": active, "gradient": pointed, "both": both, "strength": strength,
            "total_gradient": total_gradient, "attribution": attribution}


def colocated_groups(out, concepts, threshold=0.5):
    """Group concepts that fire on the same patches: versions of one concept, or parts of one object.

    Two concepts are linked if, in the images where both are on, their patches overlap by at least
    ``threshold`` on average (overlap coefficient: shared patches over the smaller concept's
    patches); groups are the connected components. Concepts on different objects end up in
    different groups, so a group can be removed as a whole (see `group_ablation`).

    Args:
        out (dict): `encode_dataset` output.
        concepts (Sequence[int]): Concepts to group.
        threshold (float): Overlap at which two concepts are linked.

    Returns:
        tuple: ``(groups, overlap)``: the groups (lists of concepts, ordered by their first concept
        in ``concepts``) and the ``[m, m]`` mean overlap of the concepts.
    """
    concepts = list(concepts)
    on = out["patch_val"] > 0
    masks = [((out["patch_idx"] == c) & on).any(-1) for c in concepts]
    sizes = [mask.sum(1) for mask in masks]
    m = len(concepts)
    overlap = torch.eye(m)
    for a, b in itertools.combinations(range(m), 2):
        smaller = torch.minimum(sizes[a], sizes[b]).float()
        both = smaller > 0
        if both.any():
            shared = (masks[a] & masks[b]).sum(1).float()
            overlap[a, b] = overlap[b, a] = (shared[both] / smaller[both]).mean()
    parent = list(range(m))

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i

    for a, b in itertools.combinations(range(m), 2):
        if overlap[a, b] >= threshold:
            parent[root(b)] = root(a)
    groups = {}
    for i in range(m):
        groups.setdefault(root(i), []).append(concepts[i])
    return list(groups.values()), overlap


def _replace_tokens(model, activation, tokens):
    """Put ``[B, R, D]`` patch tokens back into an activation shaped like ``activation`` (inverse of
    `toolbox.torch.VisionModel.spatial_tokens`; prefix tokens are kept)."""
    if activation.dim() == 3:
        return torch.cat([activation[:, :activation.shape[1] - tokens.shape[1]], tokens], 1)
    if getattr(model.model, "output_fmt", "NCHW") == "NHWC":
        return tokens.reshape(activation.shape)
    b, d, h, w = activation.shape
    return tokens.reshape(b, h, w, d).permute(0, 3, 1, 2)


def mean_activations(out, n_concepts):
    """Every concept's mean activation over all patches of a split, ``[n_concepts]`` (0 where off;
    from `encode_dataset` output, which keeps all of a TopK SAE's active concepts)."""
    on = out["patch_val"] > 0
    total = torch.zeros(n_concepts).index_add_(0, out["patch_idx"][on].long(), out["patch_val"][on].float())
    return total / (out["patch_idx"].shape[0] * out["patch_idx"].shape[1])


def concept_edit(model, sae, concepts, values=None):
    """An edit for `toolbox.torch.VisionModel.intervene` at the concept site that sets ``concepts``
    to fixed activations in every patch.

    Each patch token changes by ``(v[c] - z[c]) * W_dec[c]`` per concept: its part of the SAE
    reconstruction is replaced, while the rest of the token, including what the SAE does not
    reconstruct, stays, and so do the class and register tokens.

    Args:
        model (toolbox.torch.VisionModel): The classifier.
        sae (toolbox.torch.SparseAutoencoder): Trained SAE.
        concepts (Sequence[int]): Concepts to set.
        values (torch.Tensor, optional): ``[n_concepts]`` activation per concept, e.g. its mean
            (`mean_activations`); None sets them to 0 (removes them).

    Returns:
        callable: Maps the site's activation to the edited one.
    """
    index = torch.as_tensor(list(concepts), dtype=torch.long, device=sae.W_dec.device)
    target = None if values is None else torch.as_tensor(values, device=sae.W_dec.device).float()[index]

    @torch.no_grad()
    def edit(activation):
        tokens, _ = model.spatial_tokens(activation)
        z = sae.encode(tokens)[..., index]
        change = (z if target is None else z - target.to(z.dtype)) @ sae.W_dec[index]
        return _replace_tokens(model, activation, tokens - change.to(tokens.dtype))

    return edit


@torch.no_grad()
def ablate_concepts(model, sae, x, layer, concepts, values=None):
    """The class probabilities with ``concepts`` removed (or set to ``values``) in every patch at
    the concept site (see `concept_edit`).

    Args:
        model (toolbox.torch.VisionModel): The classifier.
        sae (toolbox.torch.SparseAutoencoder): Trained SAE.
        x (torch.Tensor): ``[B, 3, H, W]`` normalized images.
        layer (str): The concept site.
        concepts (Sequence[int]): Concepts to remove; none gives the unchanged probabilities.
        values (torch.Tensor, optional): ``[n_concepts]`` activations to set them to instead of 0,
            e.g. their means (mean ablation).

    Returns:
        torch.Tensor: ``[B, classes]`` probabilities.
    """
    model.eval()
    sae.eval()
    x = x.to(next(model.parameters()).device)
    edits = {layer: concept_edit(model, sae, concepts, values)} if len(concepts) else {}
    with model.intervene(edits):
        return model(x).softmax(-1)


def region_edit(model, sae, patches=None, latents=None, keep_error=True, prefix=None):
    """An edit for `toolbox.torch.VisionModel.intervene` at the concept site that removes concepts in
    some patches.

    Args:
        model (toolbox.torch.VisionModel): The classifier.
        sae (toolbox.torch.SparseAutoencoder): Trained SAE.
        patches (torch.Tensor, optional): ``[B, R]`` bool, the patches to edit per image; None for all.
        latents (torch.Tensor, optional): ``[n_concepts]`` or ``[B, n_concepts]`` bool, the concepts to
            remove; None for all.
        keep_error (bool): Keep what the SAE does not reconstruct (the token loses only the
            concepts' part, ``z @ W_dec``); otherwise the patches' tokens are replaced by their
            reconstruction from the concepts that stay (``b_dec`` if all are removed) and lose
            everything else.
        prefix (torch.Tensor, optional): ``[P, D]`` tokens to put in place of the class and register
            tokens (e.g. `prefix_mean`); None keeps them.

    Returns:
        callable: Maps the site's activation to the edited one.
    """

    @torch.no_grad()
    def edit(activation):
        tokens, _ = model.spatial_tokens(activation)
        where = (torch.ones(tokens.shape[:2], dtype=torch.bool, device=tokens.device) if patches is None
                 else patches.to(tokens.device))[..., None]
        z = sae.encode(tokens)
        removed = z
        if latents is not None:
            mask = latents.to(z.device, z.dtype)
            removed = z * (mask if mask.dim() == 1 else mask[:, None, :])
        if keep_error:
            edited = tokens - (removed @ sae.W_dec).to(tokens.dtype)
        else:
            edited = (sae.b_dec + (z - removed) @ sae.W_dec).to(tokens.dtype)
        out = _replace_tokens(model, activation, torch.where(where, edited, tokens))
        if prefix is not None and len(prefix):
            if out.dim() != 3:
                raise ValueError("prefix tokens only exist in token sequences")
            out = torch.cat([prefix.to(out).expand(out.shape[0], -1, -1), out[:, len(prefix):]], 1)
        return out

    return edit


@torch.no_grad()
def ablate_region(model, sae, x, layer, patches=None, latents=None, keep_error=True, prefix=None):
    """The class probabilities with concepts removed in some patches (see `region_edit`), ``[B, classes]``."""
    model.eval()
    sae.eval()
    x = x.to(next(model.parameters()).device)
    with model.intervene({layer: region_edit(model, sae, patches, latents, keep_error, prefix)}):
        return model(x).softmax(-1)


@torch.no_grad()
def prefix_mean(model, images, layer, indices, batch_size=64):
    """The class and register tokens' mean at the concept site, ``[P, D]`` (``P = 0`` for feature maps).

    Args:
        model (toolbox.torch.VisionModel): The classifier.
        images (callable): Maps a list of image indices to ``[n, 3, H, W]`` normalized images.
        layer (str): The concept site.
        indices (Sequence[int]): The images to average over.
        batch_size (int): Images per forward pass.
    """
    model.eval()
    device = next(model.parameters()).device
    indices = list(indices)
    total = []

    def record(activation):
        tokens, _ = model.spatial_tokens(activation)
        if activation.dim() == 3:
            total.append(activation[:, :activation.shape[1] - tokens.shape[1]].float().sum(0))
        else:
            total.append(tokens.new_zeros(0, tokens.shape[-1]).float())
        return activation

    with model.intervene({layer: record}):
        for start in range(0, len(indices), batch_size):
            model(images(indices[start:start + batch_size]).to(device))
    return torch.stack(total).sum(0) / len(indices)


def group_ablation(model, sae, images, layer, groups, target, batch_size=32):
    """Remove groups of concepts alone, in pairs and all together, and measure a class's probability.

    If removing any single group breaks the prediction, the class needs all groups (a conjunction);
    if only removing several together does, they are alternatives. Removing whole groups rather than
    single concepts keeps redundant versions of a concept from standing in for each other.

    Args:
        model (toolbox.torch.VisionModel): The classifier.
        sae (toolbox.torch.SparseAutoencoder): Trained SAE.
        images (torch.Tensor): ``[n, 3, H, W]`` normalized images, e.g. those predicted as ``target``.
        layer (str): The concept site.
        groups (list[list[int]]): Concept groups, e.g. from `colocated_groups`.
        target (int): The class.
        batch_size (int): Images per forward pass.

    Returns:
        list[dict]: Per removal (nothing first, then each group, each pair, and all groups if
        there are more than two): ``groups`` (tuple of group indices), ``probability`` ``[classes]``
        (mean over the images) and ``kept`` (share of the images still predicted as ``target``).
    """
    m = len(groups)
    removals = [()] + [(g,) for g in range(m)] + list(itertools.combinations(range(m), 2))
    removals += [tuple(range(m))] if m > 2 else []
    results = []
    for removal in removals:
        concepts = [c for g in removal for c in groups[g]]
        probs = torch.cat([ablate_concepts(model, sae, images[i:i + batch_size], layer, concepts).cpu()
                           for i in range(0, len(images), batch_size)])
        results.append({"groups": removal, "probability": probs.mean(0),
                        "kept": (probs.argmax(-1) == target).float().mean().item()})
    return results


def class_accuracy(out, class_names):
    """The classifier's accuracy per true class, ``{class name: accuracy}`` (on the output's images)."""
    preds, labels = out["logits"].argmax(-1), out["labels"]
    return {name: (preds[labels == k] == k).float().mean().item()
            for k, name in enumerate(class_names) if (labels == k).any()}


def describe_concepts(out, class_names, top=2):
    """A short, factual description of every concept: the classes it fires on.

    Gives the share of the concept's images per class for its ``top`` classes, e.g.
    ``"class 0 80%, class 2 10%"``. Dataset modules can describe it better, e.g. by the objects it
    fires on (`clevr.concept_objects`).

    Args:
        out (dict): `encode_dataset` output.
        class_names (list[str]): Class names.
        top (int): Number of classes to name.

    Returns:
        list[str]: One description per concept (``"never on"`` for dead concepts).
    """
    concepts = out["concepts"].float()
    per_class = F.one_hot(out["labels"], len(class_names)).float().T @ concepts # [classes, n_concepts]
    share = per_class / concepts.sum(0).clamp(min=1)
    values, classes = share.topk(min(top, len(class_names)), dim=0)
    return [", ".join(f"{class_names[k]} {v:.0%}" for v, k in zip(values[:, c].tolist(), classes[:, c].tolist()))
            if concepts[:, c].any() else "never on" for c in range(concepts.shape[1])]
