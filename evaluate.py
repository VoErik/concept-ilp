"""Evaluation of a trained ConceptModel.

* `predict` / `predict_splits`: run the model over a dataset and keep compact per-image outputs.
* `metrics`, `rule_metrics`, `linear_bounds`: how well the rules explain the classifier, and
  upper bounds for what can be explained from the concepts.
* `fit_rules`, `species_consistency`, `merge_by_firing`: tools for refitting and diagnosing rules
  (used by ``sweep_rules.py``).
* `cub_regions`, `cub_part_eval`: where patch-level concepts fire, using CUB's part keypoints
  and bounding boxes.
* `cub_attributes`, `cub_attribute_eval`: comparison with CUB's human attributes.

CUB's annotations (attributes, parts, boxes) are used only here, never for training.
"""

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data import build_dataset, load_cub_attributes, load_cub_boxes, load_cub_parts, to_crop_coords
from model import RuleLayer, format_rules

# Which CUB attributes describe which CUB part (matched against the attribute's name before "::").
PART_ATTRIBUTE_WORDS = {
    "back": ["back", "upperparts"], "beak": ["bill"], "belly": ["belly", "underparts"],
    "breast": ["breast", "underparts"], "crown": ["crown", "head"], "forehead": ["forehead", "head"],
    "left eye": ["eye"], "right eye": ["eye"], "left leg": ["leg"], "right leg": ["leg"],
    "left wing": ["wing", "primary"], "right wing": ["wing", "primary"], "nape": ["nape"],
    "tail": ["tail"], "throat": ["throat"],
}


# --------------------------------------------------------------------------------------------
# Running the model
# --------------------------------------------------------------------------------------------

@torch.no_grad()
def predict(model, loader, device):
    """Run the model over a loader and keep compact per-image outputs (on the CPU).

    Region-level SAE outputs would not fit in memory for a whole dataset (images x regions x
    concepts), so at patch level only each region's k active concepts are kept, and the SAE's
    reconstruction error is accumulated on the fly.

    Args:
        model (ConceptModel): Trained model.
        loader (DataLoader): Unshuffled loader; outputs follow its order.
        device (torch.device): Device to run on.

    Returns:
        dict: Per-image tensors in loader order, plus summary values:

        * ``logits`` ``[N, classes]``: classifier scores.
        * ``labels`` ``[N]``: true labels.
        * ``concepts`` ``[N, n_concepts]``: binary image-level concepts.
        * ``z`` ``[N, n_concepts]``: image-level concept strength (patch level: max over regions).
        * ``patch_idx`` ``[N, R, k]`` int, ``patch_val`` ``[N, R, k]`` float16 (patch level
          only): the k active concepts of each region and their activations.
        * ``grid`` ``(rows, cols)`` (patch level only): the region grid.
        * ``sae_fvu`` (float): fraction of the SAE input's variance it fails to reconstruct.
    """
    model.eval()
    keys = ["logits", "labels", "concepts", "z"] + (["patch_idx", "patch_val"] if model.level == "patch" else [])
    out = {key: [] for key in keys}
    sse = total_sq = 0.0
    total = count = 0
    for x, y in loader:
        o = model(x.to(device, non_blocking=True))
        out["logits"].append(o["logits"].cpu())
        out["labels"].append(torch.as_tensor(y))
        out["concepts"].append(o["concepts"].cpu())
        out["z"].append(o["strength"].cpu())
        if model.level == "patch":
            val, idx = o["z"].topk(model.sae.k, dim=-1)
            out["patch_idx"].append(idx.int().cpu())
            out["patch_val"].append(val.half().cpu())
            out["grid"] = o["grid"]
        f = o["features"].reshape(-1, o["features"].shape[-1]).double()
        sse += (o["recon"].reshape(f.shape).double() - f).pow(2).sum().item()
        total_sq += f.pow(2).sum().item()
        total = total + f.sum(0)
        count += len(f)
    result = {key: torch.cat(out[key]) for key in keys}
    if "grid" in out:
        result["grid"] = out["grid"]
    result["sae_fvu"] = sse / (total_sq - (total.pow(2).sum() / count).item())
    return result


def predict_splits(model, test_loader, args, device):
    """Run the model on the test set and on the training set (with the eval transform).

    Args:
        model (ConceptModel): Trained model.
        test_loader (DataLoader): Test loader (its dataset's transform is reused for training images).
        args (argparse.Namespace): Run settings (``dataset``, ``data_root``, ``batch_size``,
            ``num_workers``).
        device (torch.device): Device to run on.

    Returns:
        tuple[dict, dict, Dataset]: ``(out_train, out_test, train_dataset)``, see `predict`.
    """
    test_ds = test_loader.dataset
    train_ds = build_dataset(args.dataset, True, test_ds.transform, args.data_root)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, num_workers=args.num_workers)
    return predict(model, train_loader, device), predict(model, test_loader, device), train_ds


def patch_map(out, concept):
    """Activation of one concept in every region of every image.

    Args:
        out (dict): Patch-level output of `predict`.
        concept (int): Concept index.

    Returns:
        torch.Tensor: ``[N, R]`` activations (0 where the concept is off); reshape to ``grid``
        for a map.
    """
    return ((out["patch_idx"] == concept) * out["patch_val"].float()).sum(-1)


def region_counts(out):
    """In how many regions each concept is on, per image.

    Args:
        out (dict): Patch-level output of `predict`.

    Returns:
        torch.Tensor: ``[N, n_concepts]`` region counts.
    """
    n = len(out["patch_idx"])
    counts = torch.zeros(n, out["concepts"].shape[1])
    counts.scatter_add_(1, out["patch_idx"].reshape(n, -1).long(), (out["patch_val"].reshape(n, -1) > 0).float())
    return counts


def strong_presence(strength_train, strength, share):
    """Binary concepts that count only strong activations.

    Each concept gets its own threshold: the activation exceeded in ``share`` of the training
    images. A concept that is on almost everywhere (e.g. a generic texture) then only counts where
    it is unusually strong, which makes every concept selective.

    Args:
        strength_train (torch.Tensor): ``[N_train, n_concepts]`` concept strengths (`predict`'s
            ``z``) on the training images, to set the thresholds.
        strength (torch.Tensor): ``[N, n_concepts]`` strengths to binarize.
        share (float): Largest share of training images in which a concept may count as present.

    Returns:
        torch.Tensor: ``[N, n_concepts]`` binary concepts.
    """
    threshold = torch.quantile(strength_train.float(), 1 - share, dim=0).clamp(min=1e-6)
    return (strength.float() > threshold).float()


def extent_concepts(counts, min_regions=(1, 4, 16)):
    """Binary "concept on in at least n regions" features, for several n.

    Args:
        counts (torch.Tensor): ``[N, n_concepts]`` from `region_counts`.
        min_regions (Sequence[int]): The values of n.

    Returns:
        torch.Tensor: ``[N, len(min_regions) * n_concepts]``; block i holds ``counts >= min_regions[i]``.
    """
    return torch.cat([(counts >= n).float() for n in min_regions], 1)


# --------------------------------------------------------------------------------------------
# Rule and concept metrics
# --------------------------------------------------------------------------------------------

def class_groups(class_names):
    """Coarse class groups from the last word of each class name (CUB: "Warbler", "Sparrow", ...).

    Args:
        class_names (list[str]): Class names.

    Returns:
        torch.Tensor: ``[classes]`` group index of each class.
    """
    words = [name.split()[-1].lower() for name in class_names]
    ids = {w: i for i, w in enumerate(dict.fromkeys(words))}
    return torch.tensor([ids[w] for w in words])


def rule_metrics(rules, concepts, labels, classifier_preds, groups=None):
    """Metrics of the extracted (discrete) rules.

    Args:
        rules (RuleLayer): Rule layer whose extracted rules are evaluated.
        concepts (torch.Tensor): ``[N, n_concepts]`` binary concepts.
        labels (torch.Tensor): ``[N]`` true labels.
        classifier_preds (torch.Tensor): ``[N]`` classifier predictions (what the rules explain).
        groups (torch.Tensor, optional): Class groups from `class_groups`; adds ``group_fidelity``.

    Returns:
        dict[str, float]:

        * ``rule_acc``: rules predict the true label.
        * ``fidelity``: rules agree with the classifier.
        * ``fidelity_fired``: fidelity on the images where the winning rule fully fires.
        * ``group_fidelity``: rules and classifier pick classes from the same group.
        * ``coverage``: share of images where the winning rule fully fires (not just closest).
        * ``ambiguity``: classes whose rule fully fires, on images where any does (ideal 1).
        * ``mean_rule_len``: literals per non-empty rule.
    """
    scores = rules.class_scores(concepts.float().to(rules.theta.device)).cpu()
    best, preds = scores.max(-1)
    fired = best >= 0
    agree = preds == classifier_preds
    n_firing = (scores >= 0).sum(-1)
    lengths = rules.rule_masks().sum(-1).cpu()
    m = dict(
        rule_acc=(preds == labels).float().mean().item(),
        fidelity=agree.float().mean().item(),
        fidelity_fired=agree[fired].float().mean().nan_to_num().item(),
    )
    if groups is not None:
        m["group_fidelity"] = (groups[preds] == groups[classifier_preds]).float().mean().item()
    return m | dict(
        coverage=fired.float().mean().item(),
        ambiguity=n_firing[n_firing > 0].float().mean().nan_to_num().item(),
        mean_rule_len=lengths[lengths > 0].float().mean().nan_to_num().item(),
    )


def metrics(out, rules, groups=None):
    """Classifier, rule and SAE metrics on the output of `predict`.

    Args:
        out (dict): Output of `predict`.
        rules (RuleLayer): Rule layer to evaluate.
        groups (torch.Tensor, optional): Class groups, see `rule_metrics`.

    Returns:
        dict[str, float]: ``acc`` (classifier accuracy), the `rule_metrics`, ``sae_fvu`` and
        ``dead_concepts`` (concepts never on in any image).
    """
    preds = out["logits"].argmax(-1)
    return dict(
        acc=(preds == out["labels"]).float().mean().item(),
        **rule_metrics(rules, out["concepts"], out["labels"], preds, groups),
        sae_fvu=out["sae_fvu"],
        dead_concepts=(out["concepts"].sum(0) == 0).sum().item(),
    )


def explain_prediction(rules, concepts):
    """Explain the rules' prediction for one image.

    Args:
        rules (RuleLayer): Rule layer.
        concepts (torch.Tensor): ``[n_concepts]`` binary concepts of the image.

    Returns:
        dict: ``pred`` (class the rules predict), ``fired`` (its rule fully fires) and
        ``literals``: the winning rule as a list of ``(concept, negated, satisfied)``.
    """
    c = concepts.float().to(rules.theta.device)[None]
    pred = rules.class_scores(c)[0].argmax().item()
    rows = torch.arange(pred * rules.rules_per_class, (pred + 1) * rules.rules_per_class)
    masks = rules.rule_masks()[rows]
    lit = rules.literals(c)[0]
    missing = ((1 - lit) * masks).sum(-1)
    length = masks.sum(-1)
    score = (-missing * (lit.numel() + 1) + length).masked_fill(length == 0, float("-inf"))
    best = score.argmax().item()
    m = rules.n_concepts
    literals = [(j % m, j >= m, bool(lit[j] > 0)) for j in masks[best].nonzero().flatten().tolist()]
    return dict(pred=pred, fired=bool(missing[best] == 0 and length[best] > 0), literals=literals)


def _fit(module, x, targets, loss_extra=None, steps=3000, lr=1e-2, batch_size=64):
    """Train ``module`` with cross-entropy on minibatches of ``(x, targets)`` (plus ``loss_extra()``)."""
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


def fit_rules(concepts, targets, n_classes, rules_per_class=1, rule_sparsity=0.0, negation=False, seed=0):
    """Train a rule layer on fixed binary concepts (for sweeps and the human-attribute baseline).

    Args:
        concepts (torch.Tensor): ``[N, n_concepts]`` binary concepts.
        targets (torch.Tensor): ``[N]`` classes to reproduce (usually the classifier's predictions).
        n_classes (int): Number of classes.
        rules_per_class (int): Rules (disjuncts) per class.
        rule_sparsity (float): Weight of the rule-length penalty.
        negation (bool): Allow "not concept" literals.
        seed (int): Random seed (initialization and minibatches).

    Returns:
        RuleLayer: The trained rule layer (on the CPU).
    """
    torch.manual_seed(seed)
    rules = RuleLayer(concepts.shape[1], n_classes, rules_per_class, negation)
    return _fit(rules, concepts.float(), targets, lambda: rule_sparsity * rules.complexity())


def linear_fidelity(x_train, targets, x_test, test_targets, n_classes, seed=0):
    """Fidelity of a linear model from ``x`` to the classifier's predictions.

    Not interpretable, but an upper bound for what rules over ``x`` can explain.

    Args:
        x_train (torch.Tensor): ``[N, d]`` training inputs.
        targets (torch.Tensor): ``[N]`` classifier predictions on the training images.
        x_test (torch.Tensor): ``[M, d]`` test inputs.
        test_targets (torch.Tensor): ``[M]`` classifier predictions on the test images.
        n_classes (int): Number of classes.
        seed (int): Random seed.

    Returns:
        float: Share of test images where the linear model agrees with the classifier.
    """
    torch.manual_seed(seed)
    mean, std = x_train.float().mean(0), x_train.float().std(0).clamp(min=1e-6)  # standardize inputs
    scale = lambda x: (x.float() - mean) / std
    lin = _fit(torch.nn.Linear(x_train.shape[1], n_classes), scale(x_train), targets)
    with torch.no_grad():
        return (lin(scale(x_test)).argmax(-1) == test_targets).float().mean().item()


def linear_bounds(out_train, out_test):
    """Linear fidelity on the concept strengths and on the binary concepts.

    Comparing these with the rules' fidelity shows whether the SAE, the binarization or the
    rule form loses most.

    Args:
        out_train (dict): `predict` output on the training images.
        out_test (dict): `predict` output on the test images.

    Returns:
        dict[str, float]: ``linear_fidelity_z`` and ``linear_fidelity_concepts``.
    """
    targets, test_preds = out_train["logits"].argmax(-1), out_test["logits"].argmax(-1)
    n_classes = out_train["logits"].shape[1]
    return {f"linear_fidelity_{key}": linear_fidelity(out_train[key], targets, out_test[key], test_preds, n_classes)
            for key in ["z", "concepts"]}


def species_profile(concepts, preds, n_classes):
    """How often each concept is on in the images the classifier assigns to each species.

    Args:
        concepts (torch.Tensor): ``[N, n_concepts]`` binary concepts.
        preds (torch.Tensor): ``[N]`` classifier predictions.
        n_classes (int): Number of classes.

    Returns:
        torch.Tensor: ``[classes, n_concepts]`` frequencies (0 for species without images).
    """
    onehot = F.one_hot(preds, n_classes).float()
    return (onehot.T @ concepts.float()) / onehot.sum(0).clamp(min=1)[:, None]


def species_consistency(concepts, preds, n_classes, stable=0.8, common=0.5):
    """Do species show a consistent, distinctive set of concepts?

    Args:
        concepts (torch.Tensor): ``[N, n_concepts]`` binary concepts.
        preds (torch.Tensor): ``[N]`` classifier predictions (define each species' images).
        n_classes (int): Number of classes.
        stable (float): Frequency from which a concept counts as stable for a species.
        common (float): Frequency from which a concept counts as common for a species.

    Returns:
        dict[str, float]:

        * ``top_freq``: median over species of how often its most common concept is on. Low
          means species show different concepts on different images (variants).
        * ``n_stable``: median number of concepts on in ``>= stable`` of a species' images.
        * ``shared``: share of species (with stable concepts) whose stable concepts are all
          common in another species too. High means similar species share their signature.
    """
    freq = species_profile(concepts, preds, n_classes)[torch.bincount(preds, minlength=n_classes) > 0]
    is_stable, is_common = freq >= stable, freq >= common
    contained = (is_stable.float() @ (~is_common).float().T) == 0  # k's stable concepts all common in j
    contained.fill_diagonal_(False)
    has_stable = is_stable.any(1)
    return dict(
        top_freq=freq.max(1).values.median().item(),
        n_stable=is_stable.sum(1).float().median().item(),
        shared=contained.any(1)[has_stable].float().mean().nan_to_num().item(),
    )


def merge_by_firing(concepts, preds, n_classes, threshold, max_overlap=0.1):
    """Group interchangeable concepts: same species, but rarely the same image.

    Two concepts are interchangeable if their per-species firing profiles have cosine similarity
    ``>= threshold`` and their Jaccard overlap across images is ``<= max_overlap`` (like the
    front- and side-view variant of a marking). Every pair in a group must satisfy both, so
    concepts that fire together (e.g. a species' bill and its wing) are never merged, not even
    through a chain of other concepts.

    Args:
        concepts (torch.Tensor): ``[N, n_concepts]`` binary concepts (training images).
        preds (torch.Tensor): ``[N]`` classifier predictions.
        n_classes (int): Number of classes.
        threshold (float): Minimum profile similarity.
        max_overlap (float): Maximum co-firing overlap.

    Returns:
        torch.Tensor: ``[n_concepts]`` group ids ``0..n_groups-1``; use with `apply_merge`.
    """
    c = concepts.float()
    profile = F.normalize(species_profile(c, preds, n_classes), dim=0)
    sim = profile.T @ profile
    inter = c.T @ c
    n = c.sum(0)
    overlap = inter / (n[:, None] + n[None, :] - inter).clamp(min=1)
    ok = (sim >= threshold) & (overlap <= max_overlap)
    i, j = torch.triu(ok, diagonal=1).nonzero(as_tuple=True)
    order = sim[i, j].argsort(descending=True)
    group = list(range(len(n)))
    members = {g: [g] for g in group}
    for a, b in zip(i[order].tolist(), j[order].tolist()):  # most similar pairs first
        ga, gb = group[a], group[b]
        if ga == gb or not ok[members[ga]][:, members[gb]].all():
            continue
        for x in members[gb]:
            group[x] = ga
        members[ga] += members.pop(gb)
    return torch.unique(torch.tensor(group), return_inverse=True)[1]


def apply_merge(concepts, group_ids):
    """OR each group of concepts into one concept (``g :- c15.  g :- c427.``).

    Args:
        concepts (torch.Tensor): ``[N, n_concepts]`` binary concepts.
        group_ids (torch.Tensor): ``[n_concepts]`` group ids from `merge_by_firing`.

    Returns:
        torch.Tensor: ``[N, n_groups]`` binary merged concepts.
    """
    return ((concepts.float() @ F.one_hot(group_ids).float()) > 0).float()


# --------------------------------------------------------------------------------------------
# CUB: where do patch concepts fire? (part keypoints and bounding boxes)
# --------------------------------------------------------------------------------------------

def cub_regions(dataset, grid, radius=1):
    """Locate CUB's parts and bird boxes on the region grid of the transformed images.

    Args:
        dataset (CUB200): Dataset with the eval transform (the one `predict` used).
        grid (tuple[int, int]): Region grid ``(rows, cols)``, from `predict`'s output.
        radius (int): A region is "at" a part if it is within ``radius`` cells (in rows and
            columns) of the cell containing the part's keypoint.

    Returns:
        dict: ``part_names`` (list[str]); ``part_xy`` ``[N, P, 2]`` keypoints in crop pixels;
        ``visible`` ``[N, P]`` (annotated and inside the crop); ``near`` ``[N, P, R]`` (region
        is at the part); ``in_box`` ``[N, R]`` (region center inside the bird box); ``crop``
        ``(height, width)``.
    """
    names, locs = load_cub_parts(dataset.root)
    ids = torch.tensor(dataset.ids) - 1
    locs = locs[ids]
    sizes = dataset.image_sizes()
    xy, (h, w) = to_crop_coords(locs[..., :2], sizes, dataset.transform)
    rows, cols = grid
    inside = (xy[..., 0] >= 0) & (xy[..., 0] < w) & (xy[..., 1] >= 0) & (xy[..., 1] < h)
    visible = (locs[..., 2] > 0) & inside
    part_row = (xy[..., 1] / h * rows).floor().clamp(0, rows - 1)
    part_col = (xy[..., 0] / w * cols).floor().clamp(0, cols - 1)
    region_row = torch.arange(rows * cols) // cols
    region_col = torch.arange(rows * cols) % cols
    near = (visible[..., None]
            & ((part_row[..., None] - region_row).abs() <= radius)
            & ((part_col[..., None] - region_col).abs() <= radius))

    boxes = load_cub_boxes(dataset.root)[ids]
    corners = torch.stack([boxes[:, :2], boxes[:, :2] + boxes[:, 2:]], 1)  # [N, 2, 2]
    corners, _ = to_crop_coords(corners, sizes, dataset.transform)
    center_x = (region_col + 0.5) * w / cols
    center_y = (region_row + 0.5) * h / rows
    in_box = ((center_x >= corners[:, 0, 0:1]) & (center_x <= corners[:, 1, 0:1])
              & (center_y >= corners[:, 0, 1:2]) & (center_y <= corners[:, 1, 1:2]))
    return dict(part_names=names, part_xy=xy, visible=visible, near=near, in_box=in_box, crop=(h, w))


def cub_part_eval(out, regions, rules, min_images=10, seed=0, chunk=64):
    """Where do patch-level concepts fire: on the bird, and at which part?

    For concept c and part p, ``hit[c, p]`` is the share of images (with c on somewhere and p
    visible) in which c is on at p. As chance level, the same is computed with the part
    locations of other, randomly paired images. Each concept's part is the one with the largest
    gain over chance.

    Args:
        out (dict): Patch-level `predict` output on the dataset ``regions`` was built for.
        regions (dict): Output of `cub_regions`.
        rules (RuleLayer): Rules, to report on the concepts they use.
        min_images (int): Minimum number of images (c on, p visible) for a part to be considered.
        seed (int): Seed of the random pairing for the chance level.
        chunk (int): Images processed at once (memory vs speed).

    Returns:
        tuple[dict[str, float], dict]: Summary metrics, and per-concept details:

        * metrics ``concepts_on_bird`` / ``rule_concepts_on_bird``: mean share of a concept's
          activations inside the bird box (all alive / rule concepts); ``on_bird_chance``: share
          of all regions inside boxes.
        * metrics ``concepts_localized`` / ``rule_concepts_localized``: share of concepts whose
          part hit is ``>= 0.5`` and at least twice the chance level.
        * details ``part`` (list[str | None]), ``hit``, ``chance``, ``on_bird`` (``[n_concepts]``
          tensors) and ``localized`` (``[n_concepts]`` bool).
    """
    idx, val = out["patch_idx"].long(), out["patch_val"].float()
    n_images, n_regions, _ = idx.shape
    m = rules.n_concepts
    near, visible, in_box = regions["near"], regions["visible"].float(), regions["in_box"].float()
    perm = torch.randperm(n_images, generator=torch.Generator().manual_seed(seed))
    hits = torch.zeros(2, near.shape[1], m)  # [real / shuffled, parts, concepts]
    on_box, on_all = torch.zeros(m), torch.zeros(m)
    for start in range(0, n_images, chunk):
        sl = slice(start, start + chunk)
        active = torch.zeros(len(idx[sl]), n_regions, m)
        active.scatter_add_(-1, idx[sl], (val[sl] > 0).float()).clamp_(max=1)  # [n, R, m]
        for i, rows in enumerate([torch.arange(n_images)[sl], perm[sl]]):
            hits[i] += (torch.bmm(near[rows].float(), active) > 0).float().sum(0)
        on_box += torch.einsum("nr,nrm->m", in_box[sl], active)
        on_all += active.sum((0, 1))
    concepts = out["concepts"].float()
    support = visible.T @ concepts  # images with part visible and concept on
    support_shuffled = visible[perm].T @ concepts
    hit = hits[0] / support.clamp(min=1)
    chance = hits[1] / support_shuffled.clamp(min=1)
    gain = (hit - chance).masked_fill(support < min_images, float("-inf"))
    best_gain, best_part = gain.max(0)
    part_hit = hit.gather(0, best_part[None])[0]
    part_chance = chance.gather(0, best_part[None])[0]
    valid = best_gain > float("-inf")
    localized = valid & (part_hit >= 0.5) & (part_hit >= 2 * part_chance)
    on_bird = on_box / on_all.clamp(min=1)

    alive = concepts.sum(0) > 0
    masks = rules.rule_masks().cpu()
    used = masks[:, :m].any(0) & alive  # concepts in some rule (as positive literals) that ever fire
    mean = lambda x, sel: x[sel].float().mean().nan_to_num().item()
    summary = dict(
        concepts_on_bird=mean(on_bird, alive), rule_concepts_on_bird=mean(on_bird, used),
        on_bird_chance=regions["in_box"].float().mean().item(),
        concepts_localized=mean(localized, alive), rule_concepts_localized=mean(localized, used),
    )
    names = regions["part_names"]
    details = dict(part=[names[p] if v else None for p, v in zip(best_part.tolist(), valid.tolist())],
                   hit=part_hit, chance=part_chance, on_bird=on_bird, localized=localized)
    return summary, details


# --------------------------------------------------------------------------------------------
# CUB: comparison with human attributes
# --------------------------------------------------------------------------------------------

def balanced_accuracy(pred, target):
    """Balanced accuracy of every binary predictor against every binary target.

    Args:
        pred (torch.Tensor): ``[N, m]`` binary predictions.
        target (torch.Tensor): ``[N, a]`` binary targets.

    Returns:
        torch.Tensor: ``[m, a]`` balanced accuracy, i.e. the AUROC of a binary predictor
        (0.5 = unrelated, 1 = identical).
    """
    pos = target.sum(0).clamp(min=1)
    neg = (1 - target).sum(0).clamp(min=1)
    tpr = (pred.T @ target) / pos
    tnr = ((1 - pred).T @ (1 - target)) / neg
    return (tpr + tnr) / 2


def cub_attributes(train_ds, test_ds, min_classes=10):
    """CUB's human attributes, filtered and denoised to class level.

    Follows Koh et al. (2020): an attribute belongs to a class if most of the class's training
    images have it, and only attributes that belong to ``>= min_classes`` classes are kept (93
    with our filtering; the paper reports 112).

    Args:
        train_ds (CUB200): Training split.
        test_ds (CUB200): Test split.
        min_classes (int): Minimum number of classes an attribute must belong to.

    Returns:
        dict: ``names`` (list[str]); ``class_attrs`` ``[classes, attrs]``; per-image ``train``
        ``[N_train, attrs]`` and ``test`` ``[N_test, attrs]``; ``seen`` ``[classes]`` (class has
        training images).

    Raises:
        ValueError: If no attribute passes the filter.
    """
    names, image_attrs = load_cub_attributes(test_ds.root)
    n_classes = len(test_ds.classes)
    train_attrs = image_attrs[torch.tensor(train_ds.ids) - 1]
    train_y = torch.tensor(train_ds.targets)
    class_attrs = torch.stack([train_attrs[train_y == k].mean(0) for k in range(n_classes)]) >= 0.5
    keep = class_attrs.sum(0) >= min_classes
    if not keep.any():
        raise ValueError(f"No attribute belongs to >= {min_classes} classes")
    return dict(
        names=[n for n, k in zip(names, keep) if k],
        class_attrs=class_attrs[:, keep].float(),
        train=train_attrs[:, keep],
        test=image_attrs[torch.tensor(test_ds.ids) - 1][:, keep],
        seen=torch.bincount(train_y, minlength=n_classes) > 0,
    )


def cub_attribute_eval(model, out_train, out_test, train_ds, test_ds, rule_sparsity=0.0, groups=None,
                       parts=None, threshold=0.75):
    """Compare SAE concepts and rules with CUB's human attributes.

    Args:
        model (ConceptModel): Trained model.
        out_train (dict): `predict` output on the training images.
        out_test (dict): `predict` output on the test images.
        train_ds (CUB200): Training split.
        test_ds (CUB200): Test split.
        rule_sparsity (float): Rule-length penalty for the human-attribute baseline.
        groups (torch.Tensor, optional): Class groups, see `rule_metrics`.
        parts (dict, optional): Details from `cub_part_eval`. If given, concepts localized at a
            part are matched only against that part's attributes, and descriptions name the part.
        threshold (float): Balanced accuracy from which a concept matches an attribute.

    Returns:
        tuple[dict[str, float], list[str], list[str]]: Metrics, a description of every concept
        (for `model.format_rules` or plots), and the rules learned on human attributes (the
        baseline). Metrics:

        * ``concepts_matched`` / ``rule_concepts_matched``: share of concepts (alive / in rules)
          whose best attribute has balanced accuracy ``>= threshold``.
        * ``attributes_covered``: share of attributes matched by some alive concept.
        * ``rule_groundedness`` (and ``_chance``): for well-matched positive rule concepts, share
          whose attribute belongs to the rule's class.
        * ``localized_rule_concepts_matched`` (with ``parts``): share of localized rule concepts
          matching an attribute of their own part.
        * ``attr_*``: `rule_metrics` of the same rule learner on per-image human attributes.
    """
    attrs = cub_attributes(train_ds, test_ds)
    names, class_attrs, seen = attrs["names"], attrs["class_attrs"], attrs["seen"]
    n_classes = len(test_ds.classes)

    # 1. Match every concept to the attribute it predicts best on the test images.
    concepts = out_test["concepts"]
    score = balanced_accuracy(concepts, class_attrs[out_test["labels"]])  # [n_concepts, n_attrs]
    best, match = score.max(1)
    alive = concepts.sum(0) > 0
    rules = model.rules
    masks = rules.rule_masks().cpu()
    positive = masks[:, :rules.n_concepts]
    used = masks.view(len(masks), -1, rules.n_concepts).any(1).any(0)
    m = dict(
        n_attributes=len(names),
        concepts_matched=(best[alive] >= threshold).float().mean().nan_to_num().item(),
        rule_concepts_matched=(best[used] >= threshold).float().mean().nan_to_num().item(),
        attributes_covered=(score[alive].max(0).values >= threshold).float().mean().nan_to_num().item()
        if alive.any() else 0.0,
    )

    # 2. Concept descriptions; localized concepts are matched only against their part's attributes.
    descriptions = [f"{names[a]} ({s:.2f})" for a, s in zip(match.tolist(), best.tolist())]
    if parts is not None:
        part_of = [p if loc else None for p, loc in zip(parts["part"], parts["localized"].tolist())]
        allowed = torch.tensor([[p is not None and any(w in name.split("::")[0] for w in PART_ATTRIBUTE_WORDS.get(p, []))
                                 for name in names] for p in part_of])
        part_best, part_match = score.masked_fill(~allowed, -1).max(1)
        has_part_attr = allowed.any(1)
        for j, p in enumerate(part_of):
            where = (f"at {p} ({parts['hit'][j]:.2f} vs {parts['chance'][j]:.2f} chance)" if p
                     else "not localized")
            what = (f"{names[part_match[j]]} ({part_best[j]:.2f})" if has_part_attr[j] else descriptions[j])
            descriptions[j] = f"{where}, {parts['on_bird'][j]:.0%} on bird; {what}"
        localized_used = used & torch.tensor([p is not None for p in part_of]) & has_part_attr
        m["localized_rule_concepts_matched"] = (part_best[localized_used] >= threshold).float().mean().nan_to_num().item()

    # 3. Groundedness: is the attribute behind each well-matched positive rule concept typical of
    #    the rule's class?
    rule_cls = torch.arange(len(masks)) // rules.rules_per_class
    r, j = (positive & (best >= threshold)).nonzero(as_tuple=True)
    prevalence = class_attrs[seen].mean(0)  # chance level: share of classes that have the attribute
    m["rule_groundedness"] = class_attrs[rule_cls[r], match[j]].mean().nan_to_num().item()
    m["rule_groundedness_chance"] = prevalence[match[j]].mean().nan_to_num().item()

    # 4. Baseline: the same rule learner on per-image human attributes, fit to the same target
    #    (the classifier's predictions on the training images). Class-level attributes would leak
    #    the label, so per-image ones are used here.
    attr_rules = fit_rules(
        attrs["train"], out_train["logits"].argmax(-1),
        n_classes, rules.rules_per_class, rule_sparsity, rules.negation,
    )
    baseline = rule_metrics(attr_rules, attrs["test"], out_test["labels"], out_test["logits"].argmax(-1), groups)
    m.update({f"attr_{k}": v for k, v in baseline.items()})
    return m, descriptions, format_rules(attr_rules, test_ds.classes, names)
