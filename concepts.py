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
    """The attention module of the ViT block that reads the concept site ``blocks.<i>``, or None."""
    match = re.fullmatch(r"blocks\.(\d+)", layer)
    blocks = getattr(model.model, "blocks", None)
    if match is None or blocks is None or int(match.group(1)) + 1 >= len(blocks):
        return None
    return f"blocks.{int(match.group(1)) + 1}.attn"


@torch.no_grad()
def site_statistics(model, loader, layer, device):
    """Per patch of every image: its token's norm at the concept site, and how much the class token
    attends to it in the block that reads the site.

    Args:
        model (toolbox.torch.VisionModel): The classifier.
        loader (DataLoader): Unshuffled loader, in the order of `encode_dataset`'s output.
        layer (str): The concept site.
        device (torch.device): Device to run on.

    Returns:
        dict: ``norm`` ``[N, R]``; ``attention`` ``[N, R]`` (the class token's attention to each
        patch, averaged over the heads) and ``prefix_attention`` ``[N]`` (its attention to the class
        and register tokens), both None unless the site is a ViT block followed by another one;
        ``block`` (the attention module used, or None).
    """
    model.eval()
    block = reading_block(model, layer)
    norms, attention, prefix_attention = [], [], []
    for batch in loader:
        x = batch["image"].to(device)
        if block is None:
            _, tokens, _ = site_tokens(model, x, layer)
        else:
            with model.capture(block, mode="input", detach=True) as acts:
                _, tokens, _ = site_tokens(model, x, layer)
            attn = model.model.get_submodule(block)
            h = acts[block]
            b, n, _ = h.shape
            qkv = attn.qkv(h).reshape(b, n, 3, attn.num_heads, attn.head_dim).permute(2, 0, 3, 1, 4)
            q, k = attn.q_norm(qkv[0][:, :, :1]), attn.k_norm(qkv[1])
            weights = ((q * attn.scale) @ k.transpose(-2, -1)).softmax(-1)[:, :, 0].mean(1)
            prefix = n - tokens.shape[1]
            attention.append(weights[:, prefix:].float().cpu())
            prefix_attention.append(weights[:, :prefix].sum(-1).float().cpu())
        norms.append(tokens.norm(dim=-1).float().cpu())
    return {"norm": torch.cat(norms), "attention": torch.cat(attention) if attention else None,
            "prefix_attention": torch.cat(prefix_attention) if prefix_attention else None, "block": block}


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
    return {"logits": cap.output.detach().cpu(), "target": target.cpu(), "latents": latents.cpu(),
            "gradient": gradient.cpu(), "attribution": (latents * gradient).cpu(), "grid": grid}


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
