"""Explain a trained classifier with concepts and rules, in three stages.

1. ``classifier``: train the model to explain (a timm backbone with a new linear head).
2. ``concepts``: cache the classifier's activations at a concept site, train a TopK SAE on them,
   and store compact concept outputs for the training and test images.
3. ``rules``: learn one rule per class over the concepts that reproduces the classifier's
   predictions (several feature variants and sparsities, chosen on held-out training images),
   then evaluate the chosen rules: fidelity, causal tests and, on CUB, where concepts fire.

Usage::

    uv run main.py classifier --dataset cub200 --out runs/vit
    uv run main.py concepts runs/vit --site patch --k 8 --out runs/vit/patch_k8
    uv run main.py rules runs/vit/patch_k8

Each stage reads the previous stage's folder and writes its own: ``classifier.pt``; ``sae.pt``
and ``outputs.pt``; ``rules.pt``, ``rules.pl`` and ``metrics.json``.
"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from timm.data import create_transform, resolve_data_config
from torch.utils.data import DataLoader

from data import build_dataset, make_loaders
from evaluate import (attention_weighted_strength, class_groups, contribution_alignment, cub_attributes, cub_part_eval, cub_regions,
                      describe_concepts, encode_dataset, fit_rules, intervention_test, linear_fidelity,
                      rule_concepts, rule_metrics, shared_signatures, summaries)
from model import SITES, Classifier, RuleLayer, TopKSAE, format_rules

NUM_CLASSES = {"cub200": 200, "cifar100": 100}
DEFAULT_K = {"image": 32, "patch": 8}
DEFAULT_VIEWS = {"image": 10, "patch": 1}
COLUMNS = ["features", "n", "per_image", "shared", "linear", "sparsity", "train_fid", "val_fid", "fidelity",
           "fidelity_fired", "coverage", "ambiguity", "mean_rule_len"]  # columns of the rule sweep


def print_row(row):
    """Print one row of the rule sweep (a dict with the `COLUMNS` keys), aligned to the header."""
    print("  ".join((f"{row[c]:.3f}" if isinstance(row[c], float) else str(row[c])).rjust(len(c)) for c in COLUMNS))


def device():
    """The GPU if available, else the CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------------

def load_classifier(model_dir, dev=None):
    """Load a trained classifier and its data.

    Args:
        model_dir (str | Path): Folder written by the ``classifier`` stage.
        dev (torch.device, optional): Device; defaults to `device`.

    Returns:
        tuple: ``(args, classifier, data)``. ``data`` holds ``cfg`` (normalization ``mean`` /
        ``std``), ``train_loader`` (augmented, shuffled), ``test_loader`` and ``train_eval``
        (training images with the eval transform, in a fixed order).
    """
    ckpt = torch.load(Path(model_dir) / "classifier.pt", map_location="cpu")
    args = argparse.Namespace(**ckpt["args"])
    classifier = Classifier(args.backbone, NUM_CLASSES[args.dataset], args.img_size, pretrained=False)
    classifier.load_state_dict(ckpt["state"])
    return args, classifier.to(dev or device()).eval(), make_data(args, classifier)


def make_data(args, classifier):
    """Loaders for the classifier's dataset with its own transforms (see `load_classifier`)."""
    cfg = resolve_data_config({"input_size": (3, args.img_size, args.img_size)}, model=classifier.net)
    train_loader, test_loader = make_loaders(args.dataset, create_transform(**cfg, is_training=True),
                                             create_transform(**cfg), args.batch_size, args.num_workers,
                                             args.data_root)
    train_eval = build_dataset(args.dataset, True, create_transform(**cfg), args.data_root)
    return dict(cfg=cfg, train_loader=train_loader, test_loader=test_loader, train_eval=train_eval)


def load_concepts(concept_dir, dev=None):
    """Load a concept run: its classifier, SAE and stored outputs.

    Returns:
        tuple: ``(args, classifier, sae, data, outputs)``; ``args`` are the concept stage's
        settings, ``data`` as in `load_classifier`, ``outputs`` holds ``train`` and ``test``
        (see `evaluate.encode_dataset`).
    """
    concept_dir = Path(concept_dir)
    ckpt = torch.load(concept_dir / "sae.pt", map_location="cpu")
    args = argparse.Namespace(**ckpt["args"])
    _, classifier, data = load_classifier(args.model, dev)
    sae = TopKSAE(classifier.num_features, args.n_concepts, args.k)
    sae.load_state_dict(ckpt["state"])
    outputs = torch.load(concept_dir / "outputs.pt")
    return args, classifier, sae.to(next(classifier.parameters()).device).eval(), data, outputs


def load_rules(concept_dir):
    """Load the rules chosen by the ``rules`` stage: ``(rules, summary_name)``."""
    ckpt = torch.load(Path(concept_dir) / "rules.pt")
    rules = RuleLayer(*reversed(ckpt["state"]["theta"].shape))
    rules.load_state_dict(ckpt["state"])
    return rules, ckpt["summary"]


# --------------------------------------------------------------------------------------------
# Stages
# --------------------------------------------------------------------------------------------

def train_classifier(args):
    """Stage 1: train the classifier's head (and optionally the backbone) and save it."""
    dev = device()
    classifier = Classifier(args.backbone, NUM_CLASSES[args.dataset], args.img_size, not args.no_pretrained).to(dev)
    data = make_data(args, classifier)
    head = list(classifier.net.get_classifier().parameters())
    head_ids = {id(p) for p in head}
    groups = [dict(params=head, lr=args.lr)]
    if args.lr_backbone > 0:
        groups.append(dict(params=[p for p in classifier.parameters() if id(p) not in head_ids], lr=args.lr_backbone))
    opt = torch.optim.AdamW(groups, weight_decay=0.0)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for epoch in range(args.epochs):
        classifier.train()
        if args.lr_backbone == 0:
            classifier.net.eval()  # frozen backbone: keep BatchNorm statistics, no dropout
        total = 0.0
        for x, y in data["train_loader"]:
            loss = F.cross_entropy(classifier(x.to(dev)), y.to(dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item() / len(data["train_loader"])
        print(f"epoch {epoch + 1}/{args.epochs} loss {total:.4f}")
        torch.save({"args": vars(args), "state": classifier.state_dict()}, out_dir / "classifier.pt")
    classifier.eval()
    with torch.no_grad():
        correct = sum((classifier(x.to(dev)).argmax(-1).cpu() == y).sum().item() for x, y in data["test_loader"])
    print(f"test accuracy {correct / len(data['test_loader'].dataset):.4f}")


@torch.no_grad()
def cache_activations(classifier, site, dataset, views, batch_size, num_workers, dev):
    """Activations at the concept site for ``views`` passes over ``dataset``, as ``[vectors, D]`` float16."""
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers)
    chunks = []
    for _ in range(views):
        for x, _ in loader:
            acts, _ = classifier.split(x.to(dev), site)
            chunks.append(acts.reshape(-1, acts.shape[-1]).half().cpu())
    return torch.cat(chunks)


def train_concepts(args):
    """Stage 2: train an SAE on cached activations and store the concept outputs."""
    dev = device()
    margs, classifier, data = load_classifier(args.model, dev)
    k = args.k or DEFAULT_K[args.site]
    views = args.views or DEFAULT_VIEWS[args.site]
    # several views use the training augmentation, a single view the eval transform
    dataset = data["train_loader"].dataset if views > 1 else data["train_eval"]
    acts = cache_activations(classifier, args.site, dataset, views, margs.batch_size, margs.num_workers, dev)
    print(f"cached {len(acts)} activation vectors of dimension {acts.shape[1]}")

    sae = TopKSAE(classifier.num_features, args.n_concepts, k).to(dev)
    opt = torch.optim.Adam(sae.parameters(), lr=args.lr)
    for step in range(1, args.steps + 1):
        x = acts[torch.randint(len(acts), (args.batch_size,))].to(dev).float()
        recon, _ = sae(x)
        loss = (recon - x).pow(2).sum() / (x - x.mean(0)).pow(2).sum()  # fraction of variance unexplained
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 1000 == 0 or step == args.steps:
            print(f"step {step}/{args.steps} sae loss {loss.item():.4f}")

    sae.eval()
    test_loader = data["test_loader"]
    train_loader = DataLoader(data["train_eval"], batch_size=margs.batch_size, num_workers=margs.num_workers)
    outputs = {"train": encode_dataset(classifier, sae, args.site, train_loader, dev),
               "test": encode_dataset(classifier, sae, args.site, test_loader, dev)}
    test = outputs["test"]
    acc = (test["logits"].argmax(-1) == test["labels"]).float().mean().item()
    dead = (outputs["train"]["concepts"].sum(0) == 0).sum().item()
    print(f"classifier accuracy {acc:.4f}, sae fvu {test['sae_fvu']:.4f}, dead concepts {dead}/{args.n_concepts}")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"args": vars(args) | {"k": k, "views": views}, "state": sae.state_dict()}, out_dir / "sae.pt")
    torch.save(outputs, out_dir / "outputs.pt")


def learn_rules(args):
    """Stage 3: learn and choose rules, evaluate them, and write ``rules.pl`` and ``metrics.json``."""
    cargs, classifier, sae, data, outputs = load_concepts(args.concepts)
    out_train, out_test = outputs["train"], outputs["test"]
    targets, test_preds = out_train["logits"].argmax(-1), out_test["logits"].argmax(-1)
    n_classes = out_train["logits"].shape[1]
    test_ds = data["test_loader"].dataset
    classes = getattr(test_ds, "classes", None)
    groups = class_groups(classes) if classes else None
    # hold out 20% of the training images to choose the feature variant and sparsity
    perm = torch.randperm(len(targets), generator=torch.Generator().manual_seed(0))
    fit_idx, val_idx = perm[len(perm) // 5:], perm[:len(perm) // 5]

    # reference: how much a linear model recovers from (non-binary) concept strengths
    ceilings = {"linear_strength": linear_fidelity(out_train["strength"], targets, out_test["strength"], test_preds,
                                                   n_classes)}
    if "attention" in out_train:
        ceilings["linear_attention_weighted"] = linear_fidelity(
            attention_weighted_strength(out_train), targets, attention_weighted_strength(out_test), test_preds, n_classes)
    print("linear ceilings: " + ", ".join(f"{k} {v:.3f}" for k, v in ceilings.items()) + "\n")

    variants = summaries(out_train, out_test)
    names = [n for n in args.summaries if n in variants]
    print_row(dict(zip(COLUMNS, COLUMNS)))
    table, best = [], None
    for name in names:
        s = variants[name]
        linear = linear_fidelity(s["train"], targets, s["test"], test_preds, n_classes)
        shared = shared_signatures(s["train"], targets, n_classes)
        for sparsity in args.sparsities:
            rules = fit_rules(s["train"][fit_idx], targets[fit_idx], n_classes, sparsity, args.steps)
            train_fid = rule_metrics(rules, s["train"][fit_idx], targets[fit_idx], targets[fit_idx])["fidelity"]
            val_fid = rule_metrics(rules, s["train"][val_idx], targets[val_idx], targets[val_idx])["fidelity"]
            m = rule_metrics(rules, s["test"], out_test["labels"], test_preds, groups)
            row = dict(features=name, n=s["train"].shape[1], per_image=s["test"].sum(1).mean().item(),
                       shared=shared, linear=linear, sparsity=sparsity, train_fid=train_fid, val_fid=val_fid) | m
            table.append(row)
            print_row(row)
            if best is None or val_fid > best[0]:
                best = (val_fid, name, sparsity, rules)

    _, name, sparsity, rules = best
    s = variants[name]
    print(f"\nchosen on held-out training images: {name}, sparsity {sparsity}")
    metrics = dict(classifier_accuracy=(test_preds == out_test["labels"]).float().mean().item(),
                   sae_fvu=out_test["sae_fvu"], dead_concepts=(out_train["concepts"].sum(0) == 0).sum().item(),
                   features=name, sparsity=sparsity) | ceilings
    metrics |= rule_metrics(rules, s["test"], out_test["labels"], test_preds, groups)

    # Do the rules reflect what the classifier uses?
    m = out_train["concepts"].shape[1]
    concept_mask = rule_concepts(rules, s["concept"], m)
    rule_preds, fired = rules.predict(s["test"])
    metrics |= intervention_test(classifier, sae, cargs.site, data["test_loader"], out_test, concept_mask,
                                 rule_preds.cpu(), fired.cpu(), next(classifier.parameters()).device)
    if cargs.site == "image":
        metrics |= contribution_alignment(classifier, sae, out_test, concept_mask)

    # CUB: where concepts fire, and the same rule learner on human attributes
    is_cub = hasattr(test_ds, "ids")
    parts = None
    if is_cub and cargs.site == "patch":
        part_metrics, parts = cub_part_eval(out_test, cub_regions(test_ds, out_test["grid"]), concept_mask.any(0))
        metrics |= part_metrics
    descriptions = describe_concepts(out_test, classes, parts) if classes else None
    if is_cub:
        attr_train, attr_test, _ = cub_attributes(data["train_eval"], test_ds)
        attr_rules = fit_rules(attr_train[fit_idx], targets[fit_idx], n_classes, sparsity, args.steps)
        metrics |= {f"attr_{k}": v for k, v in rule_metrics(attr_rules, attr_test, out_test["labels"], test_preds,
                                                             groups).items()}

    for key, value in metrics.items():
        print(f"{key:32} {value:.4f}" if isinstance(value, float) else f"{key:32} {value}")
    out_dir = Path(args.concepts)
    torch.save({"summary": name, "sparsity": sparsity, "state": rules.state_dict()}, out_dir / "rules.pt")
    lines = format_rules(rules, s["atoms"], s["concept"], classes, descriptions)
    (out_dir / "rules.pl").write_text("\n".join(lines) + "\n")
    (out_dir / "metrics.json").write_text(json.dumps({"chosen": metrics, "sweep": table}, indent=2))
    print(f"wrote {len(lines)} rules to {out_dir / 'rules.pl'}")


# --------------------------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------------------------

def parse_args(argv=None):
    """Parse the command line; see the module docstring for the three stages."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="stage", required=True)

    c = sub.add_parser("classifier", help="train the model to explain")
    c.add_argument("--dataset", default="cub200", choices=list(NUM_CLASSES))
    c.add_argument("--data-root", default=None)
    c.add_argument("--backbone", default="vit_small_patch14_dinov2.lvd142m", help="any timm model name")
    c.add_argument("--img-size", type=int, default=224)
    c.add_argument("--no-pretrained", action="store_true")
    c.add_argument("--epochs", type=int, default=30)
    c.add_argument("--lr", type=float, default=1e-3, help="head learning rate")
    c.add_argument("--lr-backbone", type=float, default=0.0, help="0 = frozen backbone")
    c.add_argument("--batch-size", type=int, default=64)
    c.add_argument("--num-workers", type=int, default=4)
    c.add_argument("--out", required=True)

    s = sub.add_parser("concepts", help="train an SAE on the classifier's activations")
    s.add_argument("model", help="folder of a trained classifier")
    s.add_argument("--site", default="patch", choices=SITES)
    s.add_argument("--n-concepts", type=int, default=1024)
    s.add_argument("--k", type=int, default=None, help=f"active concepts per vector (default {DEFAULT_K})")
    s.add_argument("--views", type=int, default=None,
                   help=f"passes over the training images to cache; >1 uses augmentation (default {DEFAULT_VIEWS})")
    s.add_argument("--steps", type=int, default=20000)
    s.add_argument("--batch-size", type=int, default=1024, help="activation vectors per SAE step")
    s.add_argument("--lr", type=float, default=1e-3)
    s.add_argument("--out", required=True)

    r = sub.add_parser("rules", help="learn and evaluate rules over the concepts")
    r.add_argument("concepts", help="folder of a concept run")
    r.add_argument("--summaries", nargs="+",
                   default=["present", "strong_50", "strong_25", "strong_10", "extent", "attended"])
    r.add_argument("--sparsities", nargs="+", type=float, default=[0.03, 0.1, 0.3])
    r.add_argument("--steps", type=int, default=3000, help="rule training steps")
    return p.parse_args(argv)


def main(argv=None):
    """Run the stage given on the command line."""
    args = parse_args(argv)
    {"classifier": train_classifier, "concepts": train_concepts, "rules": learn_rules}[args.stage](args)


if __name__ == "__main__":
    main()
