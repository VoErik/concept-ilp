"""Evaluation: classifier / rule metrics, linear upper bounds, and (CUB only) comparison with
human attributes. CUB's attribute annotations are used only here, never for training.
"""

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data import build_dataset, load_cub_attributes
from model import RuleLayer, format_rules


@torch.no_grad()
def predict(model, loader, device):
    """Run the model over a loader; returns per-image tensors (on CPU) in loader order."""
    model.eval()
    keys = ["logits", "z", "concepts", "features", "recon"]
    out = {key: [] for key in keys + ["labels"]}
    for x, y in loader:
        o = model(x.to(device, non_blocking=True))
        for key in keys:
            out[key].append(o[key].cpu())
        out["labels"].append(torch.as_tensor(y))
    return {key: torch.cat(v) for key, v in out.items()}


def predict_splits(model, test_loader, args, device):
    """Run the model on the test set and on the training set (with the eval transform).

    Returns (out_train, out_test, train_dataset).
    """
    test_ds = test_loader.dataset
    train_ds = build_dataset(args.dataset, True, test_ds.transform, args.data_root)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, num_workers=args.num_workers)
    return predict(model, train_loader, device), predict(model, test_loader, device), train_ds


def class_groups(class_names):
    """Coarse class groups from the last word of each class name, e.g. CUB's "Warbler", "Sparrow"
    or "Gull". Returns a tensor mapping class index -> group index."""
    words = [name.split()[-1].lower() for name in class_names]
    ids = {w: i for i, w in enumerate(dict.fromkeys(words))}
    return torch.tensor([ids[w] for w in words])


def rule_metrics(rules, concepts, labels, classifier_preds, groups=None):
    """Metrics of the extracted (discrete) rules on binary `concepts` (computed on the CPU).
    `groups` (from `class_groups`) adds group-level fidelity."""
    scores = rules.class_scores(concepts.float().to(rules.theta.device)).cpu()
    best, preds = scores.max(-1)
    fired = best >= 0  # the winning rule fully fires, not just comes closest
    agree = preds == classifier_preds
    n_firing = (scores >= 0).sum(-1)
    lengths = rules.rule_masks().sum(-1).cpu()
    m = dict(
        rule_acc=(preds == labels).float().mean().item(),
        fidelity=agree.float().mean().item(),  # rules agree with classifier
        fidelity_fired=agree[fired].float().mean().nan_to_num().item(),  # ... where the rule fires
    )
    if groups is not None:  # rules and classifier pick a class from the same group
        m["group_fidelity"] = (groups[preds] == groups[classifier_preds]).float().mean().item()
    return m | dict(
        coverage=fired.float().mean().item(),
        ambiguity=n_firing[n_firing > 0].float().mean().nan_to_num().item(),  # classes firing (ideal 1)
        mean_rule_len=lengths[lengths > 0].float().mean().nan_to_num().item(),
    )


def metrics(out, rules, groups=None):
    preds = out["logits"].argmax(-1)
    f = out["features"]
    return dict(
        acc=(preds == out["labels"]).float().mean().item(),
        **rule_metrics(rules, out["concepts"], out["labels"], preds, groups),
        sae_fvu=((out["recon"] - f).pow(2).sum() / (f - f.mean(0)).pow(2).sum()).item(),
        dead_concepts=(out["concepts"].sum(0) == 0).sum().item(),
    )


def _fit(module, x, targets, loss_extra=None, steps=3000, lr=1e-2, batch_size=64):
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
    """Train a rule layer on fixed binary concepts (for sweeps and the human-attribute baseline)."""
    torch.manual_seed(seed)
    rules = RuleLayer(concepts.shape[1], n_classes, rules_per_class, negation)
    return _fit(rules, concepts.float(), targets, lambda: rule_sparsity * rules.complexity())


def linear_fidelity(x_train, targets, x_test, test_targets, n_classes, seed=0):
    """Fidelity of a linear model from `x` to the classifier's predictions (an upper bound for rules)."""
    torch.manual_seed(seed)
    lin = _fit(torch.nn.Linear(x_train.shape[1], n_classes), x_train.float(), targets)
    with torch.no_grad():
        return (lin(x_test.float()).argmax(-1) == test_targets).float().mean().item()


def linear_bounds(out_train, out_test):
    """Fidelity of a linear model on the SAE activations and on the binary concepts.

    Not interpretable, but an upper bound for what can be predicted from them; compare it with
    the rules' fidelity to see whether the SAE, the binarization or the rule form loses most.
    """
    targets, test_preds = out_train["logits"].argmax(-1), out_test["logits"].argmax(-1)
    n_classes = out_train["logits"].shape[1]
    return {f"linear_fidelity_{key}": linear_fidelity(out_train[key], targets, out_test[key], test_preds, n_classes)
            for key in ["z", "concepts"]}


def merge_concepts(decoder_weight, threshold):
    """Group concepts whose SAE decoder directions have cosine similarity >= `threshold`
    (single linkage: connected groups of similar concepts). Such concepts reconstruct nearly the
    same feature, but TopK lets only some of them fire on a given image.

    `decoder_weight` is the SAE decoder's [features, concepts] weight. Returns a [concepts] tensor
    of group ids 0..n_groups-1.
    """
    w = F.normalize(decoder_weight.detach().float().cpu(), dim=0)
    similar = (w.T @ w) >= threshold  # includes each concept itself
    labels = torch.arange(similar.shape[0])
    while True:  # propagate the smallest label through each connected group
        new = torch.where(similar, labels[None, :], labels.max() + 1).min(1).values
        if torch.equal(new, labels):
            break
        labels = new
    return torch.unique(labels, return_inverse=True)[1]


def apply_merge(concepts, group_ids):
    """Merged concept g is on iff any of its member concepts is on (g :- c15.  g :- c427.)."""
    return ((concepts.float() @ F.one_hot(group_ids).float()) > 0).float()


def balanced_accuracy(pred, target):
    """[N, m] binary predictions vs [N, a] binary targets -> [m, a] balanced accuracy,
    i.e. the AUROC of a binary predictor (0.5 = unrelated, 1 = identical)."""
    pos = target.sum(0).clamp(min=1)
    neg = (1 - target).sum(0).clamp(min=1)
    tpr = (pred.T @ target) / pos
    tnr = ((1 - pred).T @ (1 - target)) / neg
    return (tpr + tnr) / 2


def cub_attributes(train_ds, test_ds, min_classes=10):
    """CUB's human attributes, filtered and denoised to class level following Koh et al. (2020):
    an attribute belongs to a class if most of the class's training images have it, and only
    attributes that belong to >= `min_classes` classes are kept (93 with our filtering; the paper
    reports 112).

    Returns a dict with `names`, `class_attrs` [classes, attrs], the per-image `train`/`test`
    attributes, and `seen` (classes that have training images).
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
                       threshold=0.75):
    """Compare SAE concepts and rules with CUB's human attributes (see `cub_attributes`).

    Returns (metrics, rules annotated with attribute names, rules learned on human attributes).
    """
    attrs = cub_attributes(train_ds, test_ds)
    names, class_attrs, seen = attrs["names"], attrs["class_attrs"], attrs["seen"]
    n_classes = len(test_ds.classes)

    # 1. Match every SAE concept to the attribute it predicts best on the test set.
    concepts = out_test["concepts"]
    score = balanced_accuracy(concepts, class_attrs[out_test["labels"]])  # [n_concepts, n_attrs]
    best, match = score.max(1)
    alive = concepts.sum(0) > 0
    rules = model.rules
    masks = rules.rule_masks().cpu()
    positive = masks[:, :rules.n_concepts]  # rule contains concept j (not negated)
    used = masks.view(len(masks), -1, rules.n_concepts).any(1).any(0)  # concept appears in any rule
    m = dict(
        n_attributes=len(names),
        concepts_matched=(best[alive] >= threshold).float().mean().nan_to_num().item(),
        rule_concepts_matched=(best[used] >= threshold).float().mean().nan_to_num().item(),
        attributes_covered=(score[alive].max(0).values >= threshold).float().mean().nan_to_num().item()
        if alive.any() else 0.0,
    )

    # 2. Rules, with each concept named after its best-matching attribute.
    concept_names = [f"{names[a]} ({s:.2f})" for a, s in zip(match.tolist(), best.tolist())]
    named_rules = format_rules(rules, test_ds.classes, concept_names)

    # 3. Groundedness: is the attribute behind each (well-matched, positive) rule concept
    #    typical of the rule's class?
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
    return m, named_rules, format_rules(attr_rules, test_ds.classes, names)
