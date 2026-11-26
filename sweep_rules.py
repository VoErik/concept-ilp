"""Refit only the rules of a trained run for a grid of rule settings. No retraining: rules
depend only on the SAE concepts and the classifier's predictions, so each setting takes seconds.
On CUB, the human-attribute baseline is refit with the same settings (columns `attr_*`).

    uv run sweep_rules.py runs/vit_k32/model.pt
"""

import itertools
import sys

import torch

from evaluate import class_groups, cub_attributes, fit_rules, predict_splits, rule_metrics
from main import load_run

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
args, model, _, _, test_loader = load_run(sys.argv[1], device)
out_train, out_test, train_ds = predict_splits(model, test_loader, args, device)
targets, test_preds = out_train["logits"].argmax(-1), out_test["logits"].argmax(-1)
n_classes = out_train["logits"].shape[1]
classes = getattr(test_loader.dataset, "classes", None)
groups = class_groups(classes) if classes else None
attrs = cub_attributes(train_ds, test_loader.dataset) if args.dataset == "cub200" else None

columns = ["rule_acc", "fidelity", "fidelity_fired", "group_fidelity", "coverage", "ambiguity", "mean_rule_len"]
attr_columns = ["fidelity", "fidelity_fired", "coverage", "ambiguity"]
header = ["negation", "rules/class", "sparsity"] + columns
if attrs is not None:
    header += [f"attr_{c}" for c in attr_columns]
print("  ".join(header))
for negation, rules_per_class, sparsity in itertools.product([False, True], [1, 3], [0.1, 0.3, 0.5, 1.0]):
    rules = fit_rules(out_train["concepts"], targets, n_classes, rules_per_class, sparsity, negation)
    m = rule_metrics(rules, out_test["concepts"], out_test["labels"], test_preds, groups)
    row = [str(negation), str(rules_per_class), str(sparsity)] + [f"{m.get(c, float('nan')):.3f}" for c in columns]
    if attrs is not None:
        attr_rules = fit_rules(attrs["train"], targets, n_classes, rules_per_class, sparsity, negation)
        a = rule_metrics(attr_rules, attrs["test"], out_test["labels"], test_preds, groups)
        row += [f"{a[c]:.3f}" for c in attr_columns]
    print("  ".join(value.rjust(len(name)) for value, name in zip(row, header)))
