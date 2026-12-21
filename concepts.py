import torch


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


@torch.no_grad()
def patch_concepts(model, sae, x, layer):
    """Each patch's concepts at a layer for a batch of images: ``([B, R, n_concepts], (rows, cols))``."""
    model.eval()
    features = model.run_with_features(x.to(next(model.parameters()).device), layers=layer).features
    tokens, grid = model.spatial_tokens(features)
    return sae.encode(tokens).cpu(), grid
