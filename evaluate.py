"""Concept outputs, the propositional baseline, and causal tests of explanations.

* `encode_dataset`: run classifier + SAE over a dataset and keep compact per-image outputs.
* `attended_regions`, `attended_concepts`: the regions the classifier reads most, and the
  concepts on there.
* `fit_rules`, `rule_metrics`: the propositional baseline (conjunctions of concepts per class).
* `remove_concepts`, `intervention_test`: does an explanation name what the classifier uses?
* `describe_concepts`, `class_accuracy`: dataset-independent descriptions; the dataset modules
  (`cub`, `clevr`) add their own.
"""

import torch
import torch.nn.functional as F

from model import RuleLayer

ATTENDED_MASS = 0.5  # attended regions: the fewest regions holding this share of the classifier's attention


# --------------------------------------------------------------------------------------------
# Concept outputs
# --------------------------------------------------------------------------------------------

@torch.no_grad()
def encode_dataset(classifier, sae, loader, device):
    """Run the classifier and the SAE over a dataset and keep compact per-image outputs.

    Region-level latents would not fit in memory for a whole dataset (images x regions x
    concepts), so only each region's k active concepts are kept.

    Args:
        classifier (Classifier): The model being explained (eval mode).
        sae (SparseAutoencoder): Trained SAE (eval mode).
        loader (DataLoader): Unshuffled loader (`data.Data.loader`); outputs follow its order.
        device (torch.device): Device to run on.

    Returns:
        dict: ``logits`` ``[N, classes]``; ``labels`` ``[N]``; ``concepts`` ``[N, n_concepts]``
        binary (on in some region); ``strength`` ``[N, n_concepts]`` (strongest region);
        ``patch_idx`` / ``patch_val`` ``[N, R, k]`` (each region's k strongest concepts and their
        activations, k from the SAE's config); ``attention`` ``[N, R]`` (how much the classifier reads each region, see
        `Classifier.region_weights`); ``grid`` ``(rows, cols)``; ``sae_fvu`` (share of the
        activations' variance the SAE fails to reconstruct).
    """
    classifier.eval()
    keys = ["logits", "labels", "concepts", "strength", "patch_idx", "patch_val", "attention"]
    out = {key: [] for key in keys}
    sse = total_sq = count = 0.0
    total = 0
    for batch in loader:
        x, y = batch["image"], batch["label"]
        acts, ctx = classifier.split(x.to(device))
        recon, z = sae(acts)
        val, idx = z.topk(sae.cfg.k, dim=-1)
        out["logits"].append(classifier.finish(acts, ctx).cpu())
        out["labels"].append(torch.as_tensor(y))
        out["concepts"].append((z > 0).any(1).float().cpu())
        out["strength"].append(z.max(1).values.cpu())
        out["patch_idx"].append(idx.int().cpu())
        out["patch_val"].append(val.half().cpu())
        out["attention"].append(classifier.region_weights(acts, ctx).half().cpu())
        a = acts.reshape(-1, acts.shape[-1]).double()
        sse += (recon.reshape(a.shape).double() - a).pow(2).sum().item()
        total_sq += a.pow(2).sum().item()
        total = total + a.sum(0)
        count += len(a)
    result = {key: torch.cat(value) for key, value in out.items()}
    result["grid"] = ctx[1]
    result["sae_fvu"] = sse / (total_sq - (total.pow(2).sum() / count).item())
    return result


def patch_map(out, concept):
    """Activation of one concept in every region of every image, ``[N, R]`` (0 where off)."""
    return ((out["patch_idx"] == concept) * out["patch_val"].float()).sum(-1)


def pool_regions(out, factor):
    """Merge blocks of ``factor x factor`` regions into one region, for a coarser region grid.

    A merged region holds the active concepts of all its cells (``k * factor**2`` slots, empty
    slots have activation 0) and their summed attention. On a 16 x 16 ViT grid, ``factor=2`` gives
    8 x 8 regions: an object spans fewer regions, and relations between regions (whose number grows
    with the square of the regions per image) get far fewer.

    Args:
        out (dict): `encode_dataset` output.
        factor (int): Cells per side of a merged region (1: unchanged).

    Returns:
        dict: ``out`` with ``patch_idx``, ``patch_val``, ``attention`` and ``grid`` replaced.
    """
    if factor == 1:
        return out
    rows, cols = out["grid"]
    new_rows, new_cols = -(-rows // factor), -(-cols // factor)
    cell = torch.arange(rows * cols)
    target = (cell // cols // factor) * new_cols + cell % cols // factor  # merged region of each cell
    slot = (cell // cols % factor) * factor + cell % cols % factor  # its place within the merged region
    n, _, k = out["patch_idx"].shape
    idx = torch.zeros(n, new_rows * new_cols, factor * factor, k, dtype=out["patch_idx"].dtype)
    val = torch.zeros(n, new_rows * new_cols, factor * factor, k, dtype=out["patch_val"].dtype)
    idx[:, target, slot], val[:, target, slot] = out["patch_idx"], out["patch_val"]
    attention = torch.zeros(n, new_rows * new_cols).index_add_(1, target, out["attention"].float())
    return out | dict(patch_idx=idx.flatten(2), patch_val=val.flatten(2), attention=attention.to(out["attention"].dtype),
                      grid=(new_rows, new_cols))


def attended_regions(out, mass=ATTENDED_MASS):
    """The regions the classifier reads most: per image, the fewest regions holding ``mass`` of its attention.

    Regions tied with the last selected one are included, so with uniform weights (CNNs, whose
    head averages all cells) every region counts as attended.

    Args:
        out (dict): `encode_dataset` output.
        mass (float): Share of the image's total region weight the attended regions must hold.

    Returns:
        torch.Tensor: ``[N, R]`` bool.
    """
    weights = out["attention"].float()
    sorted_w = weights.sort(-1, descending=True).values
    before = sorted_w.cumsum(-1) - sorted_w  # weight of the regions ranked above
    last = ((before < mass * weights.sum(-1, keepdim=True)).sum(-1, keepdim=True) - 1).clamp(min=0)
    return weights >= sorted_w.gather(-1, last)


def attended_concepts(out, mass=ATTENDED_MASS):
    """``[N, n_concepts]`` binary: concept on in at least one attended region (see `attended_regions`)."""
    n = len(out["patch_idx"])
    on = (out["patch_val"] > 0) & attended_regions(out, mass)[..., None]
    result = torch.zeros(n, out["concepts"].shape[1])
    result.scatter_add_(1, out["patch_idx"].reshape(n, -1).long(), on.reshape(n, -1).float())
    return (result > 0).float()


# --------------------------------------------------------------------------------------------
# Propositional baseline
# --------------------------------------------------------------------------------------------

def fit_rules(features, targets, n_classes, sparsity, steps=3000, rules_per_class=1, min_support=3,
              min_precision=0.5, seed=0, device=None):
    """Learn rules per class that reproduce ``targets`` from binary features.

    Minimizes the cross-entropy of the soft rules (`RuleLayer`) plus ``sparsity`` times their soft
    length, on minibatches of 64.

    Args:
        features (torch.Tensor): ``[N, F]`` binary features.
        targets (torch.Tensor): ``[N]`` classes to reproduce (the classifier's predictions).
        n_classes (int): Number of classes.
        sparsity (float): Weight of the rule-length penalty.
        steps (int): Training steps.
        rules_per_class (int): Rules (disjuncts) per class.
        min_support (int): With several rules per class, see `RuleLayer.prune`.
        min_precision (float): With several rules per class, see `RuleLayer.prune`.
        seed (int): Random seed.
        device (torch.device, optional): Device to train on (default: the CPU).

    Returns:
        RuleLayer: The trained (and pruned) rules, on the CPU.
    """
    torch.manual_seed(seed)
    device = device or torch.device("cpu")
    rules = RuleLayer(features.shape[1], n_classes, rules_per_class).to(device)
    x, y = features.float().to(device), targets.to(device)
    opt = torch.optim.AdamW(rules.parameters(), lr=1e-2, weight_decay=0.0)
    for _ in range(steps):
        i = torch.randint(len(x), (64,), device=device)
        loss = F.cross_entropy(rules(x[i]), y[i]) + sparsity * rules.complexity()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return rules.prune(x, y, min_support, min_precision).cpu()


def rule_metrics(rules, features, model_preds):
    """How well the extracted rules reproduce the classifier.

    Args:
        rules (RuleLayer): Trained rules.
        features (torch.Tensor): ``[N, F]`` binary features.
        model_preds (torch.Tensor): ``[N]`` classifier predictions.

    Returns:
        dict[str, float]: ``fidelity`` (rules agree with the classifier; where no rule fully
        fires, the closest rule decides), ``fidelity_strict`` (agree and a rule fully fires),
        ``fidelity_fired`` (fidelity where a rule fully fires), ``coverage`` (a rule fully fires),
        ``ambiguity`` (classes whose rule fires, where any does; ideal 1), ``mean_rule_len``.
    """
    scores = rules.class_scores(features).cpu()
    best, preds = scores.max(-1)
    fired = best >= 0
    agree = preds == model_preds
    n_firing = (scores >= 0).sum(-1)
    lengths = rules.rule_masks().sum(-1).cpu()
    return dict(fidelity=agree.float().mean().item(), fidelity_strict=(agree & fired).float().mean().item(),
                fidelity_fired=agree[fired].float().mean().nan_to_num().item(), coverage=fired.float().mean().item(),
                ambiguity=n_firing[n_firing > 0].float().mean().nan_to_num().item(),
                mean_rule_len=lengths[lengths > 0].float().mean().nan_to_num().item())


# --------------------------------------------------------------------------------------------
# Does an explanation name what the classifier uses?
# --------------------------------------------------------------------------------------------

@torch.no_grad()
def remove_concepts(classifier, sae, x, remove):
    """Classifier logits after removing concepts from its activations at the concept site.

    The removed concepts' SAE contributions are subtracted wherever they are on; everything else,
    including the SAE's reconstruction error, stays.

    Args:
        classifier (Classifier): The model being explained.
        sae (SparseAutoencoder): The SAE that defines the concepts.
        x (torch.Tensor): ``[B, 3, H, W]`` normalized images.
        remove (torch.Tensor): ``[B, n_concepts]`` bool, the concepts to remove per image.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Logits ``[B, classes]`` before and after.
    """
    acts, ctx = classifier.split(x)
    edited = sae.ablate(acts, remove.to(acts.device)[:, None])
    return classifier.finish(acts, ctx), classifier.finish(edited, ctx)


@torch.no_grad()
def intervention_test(classifier, sae, loader, out, image_concepts, selected, device, seed=0):
    """Causal test of an explanation: edit concepts inside the classifier and watch its decision.

    For every selected test image (typically: the explanation decides for the classifier's class),
    the activations at the concept site are edited and the rest of the classifier is run:

    * necessity: remove the explanation's concepts (subtract their SAE contributions, everywhere
      they are on). Does the classifier change its decision, and how much probability does its
      class lose?
    * sufficiency: keep only the explanation's concepts (plus the SAE's bias). Does it keep its
      decision?

    Both are compared with as many random concepts that are active in the same image, and
    ``sufficiency_all`` keeps all concepts but drops the SAE's reconstruction error.

    Args:
        classifier (Classifier): The model being explained.
        sae (SparseAutoencoder): The SAE that defines the concepts.
        loader (DataLoader): Unshuffled test loader (the one ``out`` was computed on).
        out (dict): `encode_dataset` output on the test images.
        image_concepts (torch.Tensor): ``[N, n_concepts]`` bool, each image's explanation concepts.
        selected (torch.Tensor): ``[N]`` bool, the images to test.
        device (torch.device): Device to run on.
        seed (int): Seed for the random control concepts.

    Returns:
        dict[str, float]: ``necessity``, ``necessity_random``, ``sufficiency``,
        ``sufficiency_random``, ``sufficiency_all`` (shares of tested images); ``prob_drop`` /
        ``prob_drop_random``: mean drop of the classifier's probability for its class when the
        explanation's / random concepts are removed (graded necessity); and ``tested_images``.
    """
    classifier.eval()
    model_preds = out["logits"].argmax(-1)
    selected = selected.cpu()
    g = torch.Generator().manual_seed(seed)
    keys = ["necessity", "necessity_random", "sufficiency", "sufficiency_random", "sufficiency_all",
            "prob_drop", "prob_drop_random"]
    hits, n, start = dict.fromkeys(keys, 0), 0, 0
    for batch in loader:
        x = batch["image"]
        local = selected[start:start + len(x)].nonzero().flatten()  # selected images in this batch
        ids = start + local
        start += len(x)
        if not len(ids):
            continue
        acts, ctx = classifier.split(x[local].to(device))
        z = sae.encode(acts)
        target = model_preds[ids].to(device)
        rule = image_concepts[ids].to(device)
        active = (z > 0).any(1)
        rand = torch.zeros_like(rule)
        for i in range(len(ids)):  # as many random active concepts as the explanation has
            candidates = (active[i] & ~rule[i]).nonzero().flatten().cpu()
            pick = candidates[torch.randperm(len(candidates), generator=g)[: int(rule[i].sum())]]
            rand[i, pick.to(device)] = True
        part = lambda mask: sae.contribution(z * mask[:, None])
        keeps = lambda a: classifier.finish(a, ctx).argmax(-1) == target
        p_before = out["logits"][ids].to(device).softmax(-1).gather(1, target[:, None])[:, 0]
        for suffix, mask in [("", rule), ("_random", rand)]:
            logits = classifier.finish(acts - part(mask.float()), ctx)
            hits["necessity" + suffix] += (logits.argmax(-1) != target).sum().item()
            hits["prob_drop" + suffix] += (p_before - logits.softmax(-1).gather(1, target[:, None])[:, 0]).sum().item()
        hits["sufficiency"] += keeps(part(rule.float()) + sae.b_dec).sum().item()
        hits["sufficiency_random"] += keeps(part(rand.float()) + sae.b_dec).sum().item()
        hits["sufficiency_all"] += keeps(sae.decode(z)).sum().item()
        n += len(ids)
    return {key: value / max(n, 1) for key, value in hits.items()} | {"tested_images": n}


# --------------------------------------------------------------------------------------------
# Descriptions
# --------------------------------------------------------------------------------------------

def class_accuracy(out, class_names):
    """The classifier's accuracy per true class, ``{class name: accuracy}`` (on the output's images)."""
    preds, labels = out["logits"].argmax(-1), out["labels"]
    return {name: (preds[labels == k] == k).float().mean().item()
            for k, name in enumerate(class_names) if (labels == k).any()}


def describe_concepts(out, class_names, top=2):
    """A short, factual description of every concept: the classes it fires on.

    Gives the share of the concept's test images per class for its ``top`` classes, e.g.
    ``"Blue Jay 80%, Cardinal 10%"``. Dataset modules add where a concept fires (`cub`) or
    describe it by the objects it fires on (`clevr`).

    Args:
        out (dict): `encode_dataset` output on the test images.
        class_names (list[str]): Class names.
        top (int): Number of classes to name.

    Returns:
        list[str]: One description per concept (``"never on"`` for dead concepts).
    """
    concepts = out["concepts"].float()
    per_class = F.one_hot(out["labels"], len(class_names)).float().T @ concepts  # [classes, n_concepts]
    share = per_class / concepts.sum(0).clamp(min=1)
    values, classes = share.topk(min(top, len(class_names)), dim=0)
    return [", ".join(f"{class_names[k]} {v:.0%}" for v, k in zip(values[:, c].tolist(), classes[:, c].tolist()))
            if concepts[:, c].any() else "never on" for c in range(concepts.shape[1])]
