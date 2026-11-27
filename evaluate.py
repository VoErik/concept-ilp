"""Concept outputs, rule learning and evaluation for a fixed classifier.

* `encode_dataset`: run classifier + SAE over a dataset and keep compact per-image outputs.
* `summaries`: turn concepts into per-image binary features for the rules.
* `fit_rules`, `rule_metrics`, `linear_fidelity`, `shared_signatures`: learn rules and measure how
  well they reproduce the classifier.
* `intervention_test`, `remove_concepts`, `contribution_alignment`: do the rules reflect what the
  classifier uses?
* `describe_concepts`, `class_concepts`: dataset-independent helpers for the dataset modules'
  evaluations (`cub`, `clevr`).
"""

import torch
import torch.nn.functional as F

from model import RuleLayer, grid_of

STRONG_SHARES = (0.5, 0.25, 0.1)
EXTENT_REGIONS = (1, 4, 16)
ATTENDED_MASS = 0.5  # attended regions: the fewest regions holding this share of the classifier's attention


# --------------------------------------------------------------------------------------------
# Concept outputs
# --------------------------------------------------------------------------------------------

@torch.no_grad()
def encode_dataset(classifier, sae, site, loader, device):
    """Run the classifier and the SAE over a dataset and keep compact per-image outputs.

    Region-level latents would not fit in memory for a whole dataset (images x regions x
    concepts), so at the patch site only each region's k active concepts are kept.

    Args:
        classifier (Classifier): The model being explained (eval mode).
        sae (TopKSAE): Trained SAE for ``site``.
        site (str): ``"image"`` or ``"patch"``.
        loader (DataLoader): Unshuffled loader; outputs follow its order.
        device (torch.device): Device to run on.

    Returns:
        dict: ``logits`` ``[N, classes]``; ``labels`` ``[N]``; ``concepts`` ``[N, n_concepts]``
        binary (patch site: on in some region); ``strength`` ``[N, n_concepts]`` (patch site:
        strongest region); patch site only: ``patch_idx`` / ``patch_val`` ``[N, R, k]`` (each
        region's active concepts and activations), ``attention`` ``[N, R]`` (how much the
        classifier reads each region, see `Classifier.region_weights`) and ``grid``
        ``(rows, cols)``; ``sae_fvu`` (share of the activations' variance the SAE fails to
        reconstruct).
    """
    classifier.eval()
    keys = ["logits", "labels", "concepts", "strength", "patch_idx", "patch_val", "attention"]
    out = {key: [] for key in keys}
    sse = total_sq = count = 0.0
    total = 0
    for x, y in loader:
        acts, ctx = classifier.split(x.to(device), site)
        recon, z = sae(acts)
        out["logits"].append(classifier.finish(acts, ctx, site).cpu())
        out["labels"].append(torch.as_tensor(y))
        if site == "patch":
            out["concepts"].append((z > 0).any(1).float().cpu())
            out["strength"].append(z.max(1).values.cpu())
            val, idx = z.topk(sae.k, dim=-1)
            out["patch_idx"].append(idx.int().cpu())
            out["patch_val"].append(val.half().cpu())
            out["attention"].append(classifier.region_weights(acts, ctx).half().cpu())
            out["grid"] = grid_of(ctx)
        else:
            out["concepts"].append((z > 0).float().cpu())
            out["strength"].append(z.cpu())
        a = acts.reshape(-1, acts.shape[-1]).double()
        sse += (recon.reshape(a.shape).double() - a).pow(2).sum().item()
        total_sq += a.pow(2).sum().item()
        total = total + a.sum(0)
        count += len(a)
    result = {key: torch.cat(value) for key, value in out.items() if isinstance(value, list) and value}
    if "grid" in out:
        result["grid"] = out["grid"]
    result["sae_fvu"] = sse / (total_sq - (total.pow(2).sum() / count).item())
    return result


def patch_map(out, concept):
    """Activation of one concept in every region of every image, ``[N, R]`` (0 where off)."""
    return ((out["patch_idx"] == concept) * out["patch_val"].float()).sum(-1)


def region_counts(out):
    """In how many regions each concept is on, per image: ``[N, n_concepts]``."""
    n = len(out["patch_idx"])
    counts = torch.zeros(n, out["concepts"].shape[1])
    counts.scatter_add_(1, out["patch_idx"].reshape(n, -1).long(), (out["patch_val"].reshape(n, -1) > 0).float())
    return counts


def attended_regions(out, mass=ATTENDED_MASS):
    """The regions the classifier reads most: per image, the fewest regions holding ``mass`` of its attention.

    Regions tied with the last selected one are included, so with uniform weights (CNNs, whose
    head averages all cells) every region counts as attended.

    Args:
        out (dict): Patch-site `encode_dataset` output.
        mass (float): Share of the image's total region weight the attended regions must hold.

    Returns:
        torch.Tensor: ``[N, R]`` bool.
    """
    weights = out["attention"].float()
    sorted_w = weights.sort(-1, descending=True).values
    before = sorted_w.cumsum(-1) - sorted_w  # weight of the regions ranked above
    last = (before < mass * weights.sum(-1, keepdim=True)).sum(-1, keepdim=True) - 1
    return weights >= sorted_w.gather(-1, last)


def attention_weighted_strength(out):
    """Concept strength summed over regions, weighted by the classifier's attention: ``[N, n_concepts]``."""
    n = len(out["patch_idx"])
    weighted = out["patch_val"].float() * out["attention"].float()[..., None]
    strength = torch.zeros(n, out["concepts"].shape[1])
    strength.scatter_add_(1, out["patch_idx"].reshape(n, -1).long(), weighted.reshape(n, -1))
    return strength


def attended_concepts(out, mass=ATTENDED_MASS):
    """``[N, n_concepts]`` binary: concept on in at least one attended region (see `attended_regions`)."""
    n = len(out["patch_idx"])
    on = (out["patch_val"] > 0) & attended_regions(out, mass)[..., None]
    result = torch.zeros(n, out["concepts"].shape[1])
    result.scatter_add_(1, out["patch_idx"].reshape(n, -1).long(), on.reshape(n, -1).float())
    return (result > 0).float()


def summaries(out_train, out_test, out_extra=None):
    """Per-image binary features built from the concepts, in several variants.

    * ``present``: concept on (patch site: in some region). Atom ``has(_, c12)`` / ``c12``.
    * ``strong_50`` / ``strong_25`` / ``strong_10``: concept stronger than a per-concept threshold
      that at most 50 / 25 / 10 % of training images exceed. Makes generic, almost-always-on
      concepts selective. Atom ``strong(c12)``.
    * ``extent`` (patch site): concept on in at least 1 / 4 / 16 regions. Atom ``regions(c12, 4)``
      ("in at least 4 regions").
    * ``attended`` (patch site): concept on in a region the classifier reads most (see
      `attended_regions`). Atom ``has(R12, c12), attended(R12)``.
    * ``attn_strong_25`` / ``attn_strong_10`` (patch site): attention-weighted strength (see
      `attention_weighted_strength`) above a per-concept threshold that at most 25 / 10 % of
      training images exceed. Atom ``attended_strong(c12)``.

    Thresholds always come from ``out_train``, so all splits are binarized the same way.

    Args:
        out_train (dict): `encode_dataset` output on the training images.
        out_test (dict): `encode_dataset` output on the test images.
        out_extra (dict, optional): Another output to binarize the same way (e.g. augmented
            training views); its features are returned under ``extra``.

    Returns:
        dict[str, dict]: Per variant: ``train`` / ``test`` (/ ``extra``) features ``[N, F]``,
        ``concept`` ``[F]`` (concept index of each feature) and ``atoms`` (Prolog atom of each
        feature).
    """
    m = out_train["concepts"].shape[1]
    concepts = torch.arange(m)
    patch = "patch_idx" in out_train

    def above(values, share):
        """Binarizer: ``values(out) >`` per-concept thresholds exceeded in ``share`` of training images."""
        threshold = torch.quantile(values(out_train).float(), 1 - share, dim=0).clamp(min=1e-6)
        return lambda out: (values(out) > threshold).float()

    variants = {"present": (lambda out: out["concepts"], concepts,
                            [f"has(_, c{c})" if patch else f"c{c}" for c in range(m)])}
    for share in STRONG_SHARES:
        variants[f"strong_{share * 100:.0f}"] = (above(lambda out: out["strength"], share), concepts,
                                                  [f"strong(c{c})" for c in range(m)])
    if patch:
        variants["extent"] = (
            lambda out: torch.cat([(region_counts(out) >= n).float() for n in EXTENT_REGIONS], 1),
            concepts.repeat(len(EXTENT_REGIONS)), [f"regions(c{c}, {n})" for n in EXTENT_REGIONS for c in range(m)])
        variants["attended"] = (attended_concepts, concepts, [f"has(R{c}, c{c}), attended(R{c})" for c in range(m)])
        for share in (0.25, 0.1):
            variants[f"attn_strong_{share * 100:.0f}"] = (above(attention_weighted_strength, share), concepts,
                                                          [f"attended_strong(c{c})" for c in range(m)])
    result = {}
    for name, (features, concept, atoms) in variants.items():
        result[name] = dict(train=features(out_train), test=features(out_test), concept=concept, atoms=atoms)
        if out_extra is not None:
            result[name]["extra"] = features(out_extra)
    return result


# --------------------------------------------------------------------------------------------
# Rules
# --------------------------------------------------------------------------------------------

def _fit(module, x, targets, loss_extra=None, steps=3000, lr=1e-2, batch_size=64, device=None):
    """Train ``module`` with cross-entropy on minibatches of ``(x, targets)`` (plus ``loss_extra()``).

    Data and module are moved to ``device`` (default: the CPU); the module stays there.
    """
    device = device or torch.device("cpu")
    module, x, targets = module.to(device), x.to(device), targets.to(device)
    opt = torch.optim.AdamW(module.parameters(), lr=lr, weight_decay=0.0)
    for _ in range(steps):
        i = torch.randint(len(x), (batch_size,))
        loss = F.cross_entropy(module(x[i]), targets[i])
        if loss_extra is not None:
            loss = loss + loss_extra()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return module


def fit_rules(features, targets, n_classes, sparsity, steps=3000, rules_per_class=1, min_support=3,
              min_precision=0.5, seed=0, device=None):
    """Learn rules per class that reproduce ``targets`` from binary features.

    Args:
        features (torch.Tensor): ``[N, F]`` binary features.
        targets (torch.Tensor): ``[N]`` classes to reproduce (the classifier's predictions).
        n_classes (int): Number of classes.
        sparsity (float): Weight of the rule-length penalty.
        steps (int): Training steps (minibatches of 64).
        rules_per_class (int): Rules (disjuncts) per class.
        min_support (int): With several rules per class, see `RuleLayer.prune`.
        min_precision (float): With several rules per class, see `RuleLayer.prune`.
        seed (int): Random seed.
        device (torch.device, optional): Device to train on (default: the CPU).

    Returns:
        RuleLayer: The trained (and pruned) rules, on the CPU.
    """
    torch.manual_seed(seed)
    rules = RuleLayer(features.shape[1], n_classes, rules_per_class)
    rules = _fit(rules, features.float(), targets, lambda: sparsity * rules.complexity(), steps=steps, device=device)
    return rules.prune(features, targets, min_support, min_precision).cpu()


def class_groups(class_names):
    """Coarse class groups from the last word of each class name (CUB: "Warbler", "Sparrow", ...).

    Returns:
        torch.Tensor: ``[classes]`` group index of each class.
    """
    words = [name.split()[-1].lower() for name in class_names]
    ids = {w: i for i, w in enumerate(dict.fromkeys(words))}
    return torch.tensor([ids[w] for w in words])


def rule_metrics(rules, features, labels, model_preds, groups=None):
    """How well the extracted rules reproduce the classifier.

    Args:
        rules (RuleLayer): Trained rules.
        features (torch.Tensor): ``[N, F]`` binary features.
        labels (torch.Tensor): ``[N]`` true labels.
        model_preds (torch.Tensor): ``[N]`` classifier predictions.
        groups (torch.Tensor, optional): Class groups from `class_groups`.

    Returns:
        dict[str, float]:

        * ``fidelity``: rules agree with the classifier; ``rule_acc``: with the true labels.
        * ``fidelity_fired``: fidelity on images where the winning rule fully fires.
        * ``group_fidelity``: rules and classifier pick classes from the same group.
        * ``coverage``: share of images where the winning rule fully fires (else the closest
          rule decides); ``ambiguity``: classes whose rule fires, where any does (ideal 1).
        * ``n_rules``: non-empty rules; ``mean_rule_len``: features per non-empty rule.
    """
    scores = rules.class_scores(features).cpu()
    best, preds = scores.max(-1)
    fired = best >= 0
    agree = preds == model_preds
    n_firing = (scores >= 0).sum(-1)
    lengths = rules.rule_masks().sum(-1).cpu()
    m = dict(fidelity=agree.float().mean().item(), rule_acc=(preds == labels).float().mean().item(),
             fidelity_fired=agree[fired].float().mean().nan_to_num().item())
    if groups is not None:
        m["group_fidelity"] = (groups[preds] == groups[model_preds]).float().mean().item()
    return m | dict(coverage=fired.float().mean().item(),
                    ambiguity=n_firing[n_firing > 0].float().mean().nan_to_num().item(),
                    n_rules=int((lengths > 0).sum()),
                    mean_rule_len=lengths[lengths > 0].float().mean().nan_to_num().item())


def linear_fidelity(x_train, targets, x_test, test_targets, n_classes, seed=0, device=None):
    """Fidelity of a linear model on the same inputs: an upper bound for what rules can explain.

    Args:
        x_train (torch.Tensor): ``[N, d]`` training inputs (standardized internally).
        targets (torch.Tensor): ``[N]`` classifier predictions on the training images.
        x_test (torch.Tensor): ``[M, d]`` test inputs.
        test_targets (torch.Tensor): ``[M]`` classifier predictions on the test images.
        n_classes (int): Number of classes.
        seed (int): Random seed.
        device (torch.device, optional): Device to train on (default: the CPU).

    Returns:
        float: Share of test images where the linear model agrees with the classifier.
    """
    torch.manual_seed(seed)
    mean, std = x_train.float().mean(0), x_train.float().std(0).clamp(min=1e-6)
    scale = lambda x: (x.float() - mean) / std
    lin = _fit(torch.nn.Linear(x_train.shape[1], n_classes), scale(x_train), targets, device=device).cpu()
    with torch.no_grad():
        return (lin(scale(x_test)).argmax(-1) == test_targets).float().mean().item()


def shared_signatures(features, preds, n_classes, stable=0.8, common=0.5):
    """Share of classes whose stable features are all common in another class too.

    A feature is stable for a class if it is on in ``>= stable`` of the images the classifier
    assigns to the class, common if in ``>= common``. High values mean similar classes share
    their signature, which no conjunction of these features can tell apart.

    Returns:
        float: Share over classes that have at least one stable feature.
    """
    onehot = F.one_hot(preds, n_classes).float()
    freq = (onehot.T @ features.float()) / onehot.sum(0).clamp(min=1)[:, None]
    freq = freq[onehot.sum(0) > 0]
    is_stable, is_common = freq >= stable, freq >= common
    contained = (is_stable.float() @ (~is_common).float().T) == 0
    contained.fill_diagonal_(False)
    return contained.any(1)[is_stable.any(1)].float().mean().nan_to_num().item()


def class_accuracy(out, class_names):
    """The classifier's accuracy per true class, ``{class name: accuracy}`` (on the output's images)."""
    preds, labels = out["logits"].argmax(-1), out["labels"]
    return {name: (preds[labels == k] == k).float().mean().item()
            for k, name in enumerate(class_names) if (labels == k).any()}


def explain_prediction(rules, features):
    """Explain the rules' prediction for one image.

    Args:
        rules (RuleLayer): Trained rules.
        features (torch.Tensor): ``[F]`` binary features of the image.

    Returns:
        dict: ``pred`` (class the rules predict), ``fired`` (the deciding rule fully fires),
        ``rule`` (its index) and ``literals``: its features as ``(feature, satisfied)`` pairs.
    """
    pred, fired, rule = (t.item() for t in rules.predict(features[None]))
    mask = rules.rule_masks()[rule].cpu()
    literals = [(j, bool(features[j] > 0)) for j in mask.nonzero().flatten().tolist()]
    return dict(pred=pred, fired=bool(fired), rule=rule, literals=literals)


# --------------------------------------------------------------------------------------------
# Do the rules reflect what the classifier uses?
# --------------------------------------------------------------------------------------------

def rule_concepts(rules, feature_concept, n_concepts):
    """``[rules, n_concepts]`` bool: the concepts each rule uses (via any of its features).

    Rule r belongs to class ``r // rules.rules_per_class``; use
    ``.view(classes, rules_per_class, -1).any(1)`` for the concepts per class.
    """
    masks = rules.rule_masks().cpu().float()
    return (masks @ F.one_hot(feature_concept, n_concepts).float()) > 0


@torch.no_grad()
def remove_concepts(classifier, sae, site, x, remove):
    """Classifier logits after removing concepts from its activations at the concept site.

    The removed concepts' SAE contributions are subtracted wherever they are on; everything else,
    including the SAE's reconstruction error, stays.

    Args:
        classifier (Classifier): The model being explained.
        sae (TopKSAE): The SAE that defines the concepts.
        site (str): Concept site.
        x (torch.Tensor): ``[B, 3, H, W]`` normalized images.
        remove (torch.Tensor): ``[B, n_concepts]`` bool, the concepts to remove per image.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Logits ``[B, classes]`` before and after.
    """
    acts, ctx = classifier.split(x, site)
    z = sae.encode(acts)
    mask = remove.float().to(z.device)
    delta = (z * (mask[:, None] if z.dim() == 3 else mask)) @ sae.dec.weight.T
    return classifier.finish(acts, ctx, site), classifier.finish(acts - delta, ctx, site)


@torch.no_grad()
def intervention_test(classifier, sae, site, loader, out, image_concepts, selected, device, seed=0):
    """Causal test of an explanation: edit concepts inside the classifier and watch its decision.

    For every selected test image (typically: a rule of the classifier's class fully fires and
    decides), the activations at the concept site are edited and the rest of the classifier is run:

    * necessity: remove the explanation's concepts (subtract their SAE contributions, everywhere
      they are on). Does the classifier change its decision, and how much probability does its
      class lose?
    * sufficiency: keep only the explanation's concepts (plus the SAE's bias). Does it keep its
      decision?

    Both are compared with as many random concepts that are active in the same image, and
    ``sufficiency_all`` keeps all concepts but drops the SAE's reconstruction error.

    Args:
        classifier (Classifier): The model being explained.
        sae (TopKSAE): The SAE that defines the concepts.
        site (str): Concept site.
        loader (DataLoader): Unshuffled test loader (the one ``out`` was computed on).
        out (dict): `encode_dataset` output on the test images.
        image_concepts (torch.Tensor): ``[N, n_concepts]`` bool, each image's explanation concepts
            (e.g. those of the rule that decided it; see `rule_concepts`).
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
    for x, _ in loader:
        local = selected[start:start + len(x)].nonzero().flatten()  # selected images in this batch
        ids = start + local
        start += len(x)
        if not len(ids):
            continue
        acts, ctx = classifier.split(x[local].to(device), site)
        z = sae.encode(acts)
        target = model_preds[ids].to(device)
        rule = image_concepts[ids].to(device)
        active = (z > 0).any(1) if site == "patch" else z > 0
        rand = torch.zeros_like(rule)
        for i in range(len(ids)):  # as many random active concepts as the explanation has
            candidates = (active[i] & ~rule[i]).nonzero().flatten().cpu()
            pick = candidates[torch.randperm(len(candidates), generator=g)[: int(rule[i].sum())]]
            rand[i, pick.to(device)] = True
        part = lambda mask: (z * (mask[:, None] if z.dim() == 3 else mask)) @ sae.dec.weight.T
        keeps = lambda a: classifier.finish(a, ctx, site).argmax(-1) == target
        prob = lambda a: classifier.finish(a, ctx, site).softmax(-1).gather(1, target[:, None])[:, 0]
        p_before = prob(acts)
        for suffix, mask in [("", rule), ("_random", rand)]:
            edited = acts - part(mask.float())
            hits["necessity" + suffix] += (~keeps(edited)).sum().item()
            hits["prob_drop" + suffix] += (p_before - prob(edited)).sum().item()
        hits["sufficiency"] += keeps(part(rule.float()) + sae.dec.bias).sum().item()
        hits["sufficiency_random"] += keeps(part(rand.float()) + sae.dec.bias).sum().item()
        hits["sufficiency_all"] += keeps(sae.dec(z)).sum().item()
        n += len(ids)
    return {key: value / max(n, 1) for key, value in hits.items()} | {"tested_images": n}


def contribution_alignment(classifier, sae, out, concept_mask):
    """Image site only: compare the rules with each concept's exact contribution to the logits.

    The head is linear, so concept c contributes ``strength_c * (W_k . d_c)`` to class k's logit,
    where ``W_k`` is the head's row for k and ``d_c`` the concept's decoder direction.

    Args:
        classifier (Classifier): The model being explained.
        sae (TopKSAE): Image-site SAE.
        out (dict): `encode_dataset` output (for the concepts' typical strength).
        concept_mask (torch.Tensor): ``[classes, n_concepts]`` from `rule_concepts`.

    Returns:
        dict[str, float]: ``rule_concepts_supporting``: share of (rule, concept) pairs where the
        concept raises its rule's class; ``rule_concepts_supporting_chance``: the same for random
        classes; ``rule_concepts_rank``: median percentile of the concept's typical contribution
        among all concepts for that class (1 = largest).
    """
    with torch.no_grad():
        unit = (classifier.net.get_classifier().weight @ sae.dec.weight).cpu()  # [classes, n_concepts]
    on = out["concepts"].sum(0).clamp(min=1)
    typical = unit * ((out["strength"] * out["concepts"]).sum(0) / on)  # contribution when on
    k, c = concept_mask.nonzero(as_tuple=True)
    rank = (typical[k] < typical[k, c][:, None]).float().mean(1)
    return dict(rule_concepts_supporting=(unit[k, c] > 0).float().mean().item(),
                rule_concepts_supporting_chance=(unit[:, c] > 0).float().mean().item(),
                rule_concepts_rank=rank.median().item())


# --------------------------------------------------------------------------------------------
# Describing explanations
# --------------------------------------------------------------------------------------------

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


def class_concepts(mask, n_classes):
    """``{class: [concepts]}`` from a ``[rules, n_concepts]`` mask with rules ordered by class."""
    per_class = mask.view(n_classes, -1, mask.shape[-1]).any(1)
    return {k: per_class[k].nonzero().flatten().tolist() for k in range(n_classes)}
