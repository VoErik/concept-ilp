"""Refit only the rules of a trained run for a grid of settings, without retraining.

Rules depend only on the concepts and the classifier's predictions, so each setting takes
seconds. Works for image- and patch-level runs (patch level: a concept is on if it is on in some
region).

Rows are concept merging x rules per species x rule sparsity. Merging ORs interchangeable
concepts (same species, rarely the same image; see `evaluate.merge_by_firing`) into one. For each
merge setting, ``top_freq``, ``n_stable`` and ``shared`` describe how consistently species show
their concepts (see `evaluate.species_consistency`). On CUB, a second table refits the
human-attribute baseline.

Usage::

    uv run sweep_rules.py runs/vit_patch/model.pt
"""

import sys

import torch

from evaluate import (apply_merge, class_groups, cub_attributes, fit_rules, linear_fidelity,
                      merge_by_firing, predict_splits, rule_metrics, species_consistency)
from main import load_run

MERGE_THRESHOLDS = [None, 0.9, 0.8, 0.7]  # species-profile similarity; None = no merging
RULES_PER_CLASS = [1, 2]
SPARSITIES = [0.03, 0.1, 0.3]
COLUMNS = ["rule_acc", "fidelity", "fidelity_fired", "group_fidelity", "coverage", "ambiguity", "mean_rule_len"]


def print_row(values, header):
    """Print ``values`` right-aligned under the columns of ``header``."""
    print("  ".join(str(v).rjust(len(h)) for v, h in zip(values, header)))


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
args, model, _, _, test_loader = load_run(sys.argv[1], device)
out_train, out_test, train_ds = predict_splits(model, test_loader, args, device)
targets, test_preds = out_train["logits"].argmax(-1), out_test["logits"].argmax(-1)
n_classes = out_train["logits"].shape[1]
classes = getattr(test_loader.dataset, "classes", None)
groups = class_groups(classes) if classes else None
metric_names = [c for c in COLUMNS if groups is not None or c != "group_fidelity"]

header = (["merge", "n_concepts", "largest", "top_freq", "n_stable", "shared", "linear_ceiling",
           "rules/class", "sparsity"] + metric_names)
print_row(header, header)
for threshold in MERGE_THRESHOLDS:
    c_train, c_test = out_train["concepts"], out_test["concepts"]
    largest = 1
    if threshold is not None:
        ids = merge_by_firing(c_train, targets, n_classes, threshold)
        c_train, c_test = apply_merge(c_train, ids), apply_merge(c_test, ids)
        largest = torch.bincount(ids).max().item()
    consistency = species_consistency(c_train, targets, n_classes)
    ceiling = linear_fidelity(c_train, targets, c_test, test_preds, n_classes)
    for rules_per_class in RULES_PER_CLASS:
        for sparsity in SPARSITIES:
            rules = fit_rules(c_train, targets, n_classes, rules_per_class, sparsity)
            m = rule_metrics(rules, c_test, out_test["labels"], test_preds, groups)
            print_row([threshold or "-", c_train.shape[1], largest, f"{consistency['top_freq']:.3f}",
                       consistency["n_stable"], f"{consistency['shared']:.3f}", f"{ceiling:.3f}",
                       rules_per_class, sparsity] + [f"{m[c]:.3f}" for c in metric_names], header)

if args.dataset == "cub200":
    attrs = cub_attributes(train_ds, test_loader.dataset)
    print("\nHuman-attribute baseline (same rule learner on per-image CUB attributes, one rule per species)")
    header = ["sparsity"] + metric_names
    print_row(header, header)
    for sparsity in SPARSITIES:
        rules = fit_rules(attrs["train"], targets, n_classes, rule_sparsity=sparsity)
        m = rule_metrics(rules, attrs["test"], out_test["labels"], test_preds, groups)
        print_row([sparsity] + [f"{m[c]:.3f}" for c in metric_names], header)
