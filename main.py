"""Train a classifier, an SAE and a rule learner jointly, then evaluate and export the rules.

Usage::

    uv run main.py --dataset cub200 --out runs/vit_patch        # patch-level concepts (default)
    uv run main.py --concepts image --out runs/vit_image       # image-level concepts
    uv run main.py --pool mean --out runs/vit_patch_mean       # classifier on the mean of the patches
    uv run main.py --epochs 0 --ckpt runs/vit_patch/model.pt --out runs/vit_patch   # evaluate only

Each run writes ``model.pt`` (weights and settings, saved every epoch), ``metrics.json``,
``rules.pl`` (rules with concept descriptions) and, on CUB, ``attribute_rules.pl`` (the
human-attribute baseline's rules) to ``--out``.
"""

import argparse
import json
from pathlib import Path

import torch
from timm.data import create_transform, resolve_data_config

from data import make_loaders
from evaluate import (class_groups, cub_attribute_eval, cub_part_eval, cub_regions, linear_bounds, metrics,
                      predict_splits)
from model import CONCEPT_LEVELS, POOLINGS, ConceptModel, format_rules, losses

NUM_CLASSES = {"cub200": 200, "cifar100": 100}
DEFAULT_K = {"image": 32, "patch": 8}  # active SAE latents per image / per region


def parse_args(argv=None):
    """Parse command-line arguments.

    Args:
        argv (list[str], optional): Arguments; defaults to ``sys.argv[1:]``.

    Returns:
        argparse.Namespace: The run settings (also stored in every checkpoint).
    """
    p = argparse.ArgumentParser(description="Train classifier + SAE + rule learner jointly.")
    p.add_argument("--dataset", default="cub200", choices=list(NUM_CLASSES))
    p.add_argument("--data-root", default=None)
    p.add_argument("--backbone", default="vit_small_patch14_dinov2.lvd142m", help="any timm model name")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--pool", default="model", choices=POOLINGS,
                   help="classifier input: the backbone's own pooling (e.g. CLS token) or the mean of the regions")
    p.add_argument("--concepts", default="patch", choices=CONCEPT_LEVELS,
                   help="SAE on region features (patch) or on the pooled image feature (image)")
    p.add_argument("--n-concepts", type=int, default=1024, help="SAE latents")
    p.add_argument("--k", type=int, default=None,
                   help=f"active SAE latents per input vector (default: {DEFAULT_K})")
    p.add_argument("--rules-per-class", type=int, default=1)
    p.add_argument("--rule-sparsity", type=float, default=0.3, help="penalty on rule length")
    p.add_argument("--negation", action="store_true", help='allow "not concept" in rules')
    p.add_argument("--epochs", type=int, default=30, help="0 = only evaluate --ckpt")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3, help="classifier head and SAE")
    p.add_argument("--lr-backbone", type=float, default=0.0, help="0 = frozen backbone")
    p.add_argument("--lr-rules", type=float, default=1e-2)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--ckpt", default=None, help="checkpoint to load")
    p.add_argument("--out", default="runs/default")
    return p.parse_args(argv)


def build(args):
    """Build the model, its data config and the data loaders from run settings.

    Args:
        args (argparse.Namespace): Run settings, see `parse_args`.

    Returns:
        tuple: ``(model, data_config, train_loader, test_loader)``; ``data_config`` holds the
        model's normalization (``mean``, ``std``) and input size.
    """
    k = args.k or DEFAULT_K[args.concepts]
    model = ConceptModel(args.backbone, NUM_CLASSES[args.dataset], args.img_size, args.n_concepts, k,
                         args.rules_per_class, args.negation, pretrained=not args.no_pretrained,
                         level=args.concepts, pool=args.pool)
    cfg = resolve_data_config({"input_size": (3, args.img_size, args.img_size)}, model=model.classifier.net)
    train_loader, test_loader = make_loaders(
        args.dataset, create_transform(**cfg, is_training=True), create_transform(**cfg),
        args.batch_size, args.num_workers, args.data_root,
    )
    return model, cfg, train_loader, test_loader


def load_run(ckpt_path, device):
    """Rebuild a trained model and its data from a checkpoint (settings come from the checkpoint).

    Args:
        ckpt_path (str | Path): Path to a ``model.pt`` written by `main`.
        device (torch.device): Device to move the model to.

    Returns:
        tuple: ``(args, model, data_config, train_loader, test_loader)``, see `build`.
    """
    ckpt = torch.load(ckpt_path, map_location="cpu")
    args = parse_args([])
    args.concepts = "image"  # checkpoints from before patch-level concepts don't store this setting
    vars(args).update(ckpt["args"])
    model, cfg, train_loader, test_loader = build(args)
    model.load_state_dict(ckpt["model"])
    return args, model.to(device), cfg, train_loader, test_loader


def make_optimizer(model, args):
    """AdamW with separate learning rates for head + SAE, rules, and (if fine-tuned) the backbone."""
    head = list(model.classifier.net.get_classifier().parameters())
    head_ids = {id(p) for p in head}
    backbone = [p for p in model.classifier.parameters() if id(p) not in head_ids]
    groups = [
        dict(params=head + list(model.sae.parameters()), lr=args.lr),
        dict(params=list(model.rules.parameters()), lr=args.lr_rules),
    ]
    if args.lr_backbone > 0:
        groups.append(dict(params=backbone, lr=args.lr_backbone))
    return torch.optim.AdamW(groups, weight_decay=0.0)


def train_epoch(model, loader, opt, device, finetune, rule_sparsity):
    """Train all three parts for one epoch.

    Args:
        model (ConceptModel): Model to train.
        loader (DataLoader): Training loader.
        opt (torch.optim.Optimizer): Optimizer from `make_optimizer`.
        device (torch.device): Device to train on.
        finetune (bool): Train the backbone too (otherwise it stays frozen in eval mode).
        rule_sparsity (float): Weight of the rule-length penalty.

    Returns:
        dict[str, float]: Mean of each loss over the epoch.
    """
    model.train()
    if not finetune:
        model.classifier.net.eval()  # keep frozen BatchNorm statistics / dropout off
    totals = {}
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        parts = losses(model, model(x, finetune), y, rule_sparsity)
        # The three parts have disjoint parameters and detached inputs, so summing the
        # losses is the same as optimizing each part on its own objective.
        opt.zero_grad(set_to_none=True)
        sum(parts.values()).backward()
        opt.step()
        for name, v in parts.items():
            totals[name] = totals.get(name, 0.0) + v.item() / len(loader)
    return totals


def evaluate_run(model, args, test_loader, device):
    """Evaluate a trained model and describe its rules.

    Args:
        model (ConceptModel): Trained model.
        args (argparse.Namespace): Run settings.
        test_loader (DataLoader): Test loader.
        device (torch.device): Device to run on.

    Returns:
        tuple[dict[str, float], list[str], list[str] | None]: Metrics (see `evaluate.metrics`,
        `evaluate.linear_bounds` and, on CUB, `evaluate.cub_part_eval` and
        `evaluate.cub_attribute_eval`), the rules with concept descriptions, and on CUB the
        human-attribute baseline's rules.
    """
    out_train, out_test, train_ds = predict_splits(model, test_loader, args, device)
    test_ds = test_loader.dataset
    classes = getattr(test_ds, "classes", None)
    groups = class_groups(classes) if classes else None
    result = metrics(out_test, model.rules, groups) | linear_bounds(out_train, out_test)
    rules = format_rules(model.rules, classes, patch=model.level == "patch")
    attr_rules = None
    if args.dataset == "cub200":
        parts = None
        if model.level == "patch":
            part_metrics, parts = cub_part_eval(out_test, cub_regions(test_ds, out_test["grid"]), model.rules)
            result |= part_metrics
        attr, descriptions, attr_rules = cub_attribute_eval(
            model, out_train, out_test, train_ds, test_ds, args.rule_sparsity, groups, parts)
        result |= attr
        rules = format_rules(model.rules, classes, descriptions, patch=model.level == "patch")
    return result, rules, attr_rules


def main(argv=None):
    """Train (``--epochs`` > 0) and/or evaluate a run, and write its outputs to ``--out``."""
    args = parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _, train_loader, test_loader = build(args)
    if args.ckpt:
        model.load_state_dict(torch.load(args.ckpt, map_location="cpu")["model"])
    model.to(device)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    opt = make_optimizer(model, args)
    finetune = args.lr_backbone > 0
    for epoch in range(args.epochs):
        train_losses = train_epoch(model, train_loader, opt, device, finetune, args.rule_sparsity)
        print(f"epoch {epoch + 1}/{args.epochs} train", {k: round(v, 4) for k, v in train_losses.items()})
        torch.save({"model": model.state_dict(), "args": vars(args)}, out_dir / "model.pt")

    result, rules, attr_rules = evaluate_run(model, args, test_loader, device)
    print("test", {k: round(v, 4) for k, v in result.items()})
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2))
    (out_dir / "rules.pl").write_text("\n".join(rules) + "\n")
    if attr_rules is not None:
        (out_dir / "attribute_rules.pl").write_text("\n".join(attr_rules) + "\n")
    print(f"wrote {len(rules)} rules and metrics to {out_dir}")


if __name__ == "__main__":
    main()
