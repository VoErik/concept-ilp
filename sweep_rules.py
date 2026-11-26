"""Refit only the rules of a trained run for a grid of settings. No retraining: rules depend only
on the SAE concepts and the classifier's predictions, so each setting takes seconds.

Rows: concept merging (concepts with similar SAE decoder directions are OR-ed into one concept)
x rule sparsity, with one rule per class. On CUB, a second table refits the human-attribute
baseline at each sparsity.

    uv run sweep_rules.py runs/vit_k32/model.pt
"""

import sys

import torch

from evaluate import (apply_merge, class_groups, cub_attributes, fit_rules, linear_fidelity,
                      merge_concepts, predict_splits, rule_metrics)
from main import load_run

MERGE_THRESHOLDS = [None, 0.8, 0.6, 0.4]  # cosine similarity of decoder directions; None = no merging
SPARSITIES = [0.03, 0.1, 0.2, 0.3]
COLUMNS = ["rule_acc", "fidelity", "fidelity_fired", "group_fidelity", "coverage", "ambiguity", "mean_rule_len"]


def print_row(values, header):
    print("  ".join(str(v).rjust(len(h)) for v, h in zip(values, header)))


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
args, model, _, _, test_loader = load_run(sys.argv[1], device)
out_train, out_test, train_ds = predict_splits(model, test_loader, args, device)
targets, test_preds = out_train["logits"].argmax(-1), out_test["logits"].argmax(-1)
n_classes = out_train["logits"].shape[1]
classes = getattr(test_loader.dataset, "classes", None)
groups = class_groups(classes) if classes else None
metric_names = [c for c in COLUMNS if groups is not None or c != "group_fidelity"]

# How similar is each concept to its nearest other concept? (to judge the merge thresholds)
w = torch.nn.functional.normalize(model.sae.dec.weight.detach().float().cpu(), dim=0)
nearest = (w.T @ w).fill_diagonal_(-1).max(1).values
q = torch.quantile(nearest, torch.tensor([0.5, 0.9, 0.99])).tolist()
print(f"nearest-concept decoder similarity: median {q[0]:.2f}, 90% {q[1]:.2f}, 99% {q[2]:.2f}\n")

header = ["merge", "n_concepts", "largest", "linear_ceiling", "sparsity"] + metric_names
print_row(header, header)
for threshold in MERGE_THRESHOLDS:
    c_train, c_test = out_train["concepts"], out_test["concepts"]
    n_merged, largest = c_train.shape[1], 1
    if threshold is not None:
        ids = merge_concepts(model.sae.dec.weight, threshold)
        c_train, c_test = apply_merge(c_train, ids), apply_merge(c_test, ids)
        n_merged, largest = c_train.shape[1], torch.bincount(ids).max().item()
    ceiling = linear_fidelity(c_train, targets, c_test, test_preds, n_classes)
    for sparsity in SPARSITIES:
        rules = fit_rules(c_train, targets, n_classes, rule_sparsity=sparsity)
        m = rule_metrics(rules, c_test, out_test["labels"], test_preds, groups)
        print_row([threshold or "-", n_merged, largest, f"{ceiling:.3f}", sparsity]
                  + [f"{m[c]:.3f}" for c in metric_names], header)

if args.dataset == "cub200":
    attrs = cub_attributes(train_ds, test_loader.dataset)
    print("\nHuman-attribute baseline (same rule learner on per-image CUB attributes)")
    header = ["sparsity"] + metric_names
    print_row(header, header)
    for sparsity in SPARSITIES:
        rules = fit_rules(attrs["train"], targets, n_classes, rule_sparsity=sparsity)
        m = rule_metrics(rules, attrs["test"], out_test["labels"], test_preds, groups)
        print_row([sparsity] + [f"{m[c]:.3f}" for c in metric_names], header)
