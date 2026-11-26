"""Refit only the rules of a trained run for several concept summaries, without retraining.

Rules depend only on the per-image binary concepts and the classifier's predictions, so each
setting takes seconds. The sweep varies how concepts become per-image yes/no features:

* ``present``: on anywhere (patch level: in some region). This is what the trained rules use.
* ``strong 50%`` / ``25%`` / ``10%``: on only where the concept's strength exceeds a per-concept
  threshold that at most that share of training images exceed (see `evaluate.strong_presence`).
  Makes generic, almost-always-on concepts selective.
* ``extent`` (patch level): "on in at least 1 / 4 / 16 regions", three features per concept (see
  `evaluate.extent_concepts`).

For each summary: ``n_features``; ``per_image`` (mean number of features on per image);
``shared`` (share of species whose stable features are also common in another species, see
`evaluate.species_consistency`); ``linear_ceiling`` (fidelity of a linear model on the same
features: what rules could explain at best); and for each rule sparsity the training-set fidelity
``train_fid`` (low = underfitting) and the test-set `evaluate.rule_metrics`. One rule per class.

On CUB, a second table fits the same rule learner on the human attributes as a baseline.

Usage::

    uv run sweep_rules.py runs/vit_patch/model.pt
"""

import sys

import torch

from evaluate import (class_groups, cub_attributes, extent_concepts, fit_rules, linear_fidelity, predict_splits,
                      region_counts, rule_metrics, species_consistency, strong_presence)
from main import load_run

SPARSITIES = [0.03, 0.1, 0.3]
STRONG_SHARES = [0.5, 0.25, 0.1]
COLUMNS = ["rule_acc", "fidelity", "fidelity_fired", "group_fidelity", "coverage", "ambiguity", "mean_rule_len"]


def print_row(values, header):
    """Print ``values`` right-aligned under the columns of ``header``."""
    print("  ".join(str(v).rjust(len(h)) for v, h in zip(values, header)))


def summaries(out_train, out_test):
    """Per-image binary concept features to try, as ``{name: (train, test)}``."""
    result = {"present": (out_train["concepts"], out_test["concepts"])}
    for share in STRONG_SHARES:
        result[f"strong {share:.0%}"] = (strong_presence(out_train["z"], out_train["z"], share),
                                         strong_presence(out_train["z"], out_test["z"], share))
    if "patch_idx" in out_train:
        result["extent"] = (extent_concepts(region_counts(out_train)), extent_concepts(region_counts(out_test)))
    return result


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
args, model, _, _, test_loader = load_run(sys.argv[1], device)
out_train, out_test, train_ds = predict_splits(model, test_loader, args, device)
targets, test_preds = out_train["logits"].argmax(-1), out_test["logits"].argmax(-1)
n_classes = out_train["logits"].shape[1]
classes = getattr(test_loader.dataset, "classes", None)
groups = class_groups(classes) if classes else None
metric_names = [c for c in COLUMNS if groups is not None or c != "group_fidelity"]

# Linear ceilings on the non-binary summaries, for reference
acc = (test_preds == out_test["labels"]).float().mean().item()
reference = {"strength": (out_train["z"], out_test["z"])}
if "patch_idx" in out_train:
    reference["log region counts"] = (region_counts(out_train).log1p(), region_counts(out_test).log1p())
print(f"classifier accuracy {acc:.3f}; linear ceilings: "
      + ", ".join(f"{name} {linear_fidelity(tr, targets, te, test_preds, n_classes):.3f}"
                  for name, (tr, te) in reference.items()) + "\n")

header = ["concepts", "n_features", "per_image", "shared", "linear_ceiling", "sparsity", "train_fid"] + metric_names
print_row(header, header)
for name, (c_train, c_test) in summaries(out_train, out_test).items():
    per_image = c_test.sum(1).mean().item()
    shared = species_consistency(c_train, targets, n_classes)["shared"]
    ceiling = linear_fidelity(c_train, targets, c_test, test_preds, n_classes)
    for sparsity in SPARSITIES:
        rules = fit_rules(c_train, targets, n_classes, rule_sparsity=sparsity)
        train_fid = rule_metrics(rules, c_train, targets, targets)["fidelity"]
        m = rule_metrics(rules, c_test, out_test["labels"], test_preds, groups)
        print_row([name, c_train.shape[1], f"{per_image:.1f}", f"{shared:.3f}", f"{ceiling:.3f}", sparsity,
                   f"{train_fid:.3f}"] + [f"{m[c]:.3f}" for c in metric_names], header)

if args.dataset == "cub200":
    attrs = cub_attributes(train_ds, test_loader.dataset)
    print("\nHuman-attribute baseline (same rule learner on per-image CUB attributes, one rule per species)")
    header = ["sparsity", "train_fid"] + metric_names
    print_row(header, header)
    for sparsity in SPARSITIES:
        rules = fit_rules(attrs["train"], targets, n_classes, rule_sparsity=sparsity)
        train_fid = rule_metrics(rules, attrs["train"], targets, targets)["fidelity"]
        m = rule_metrics(rules, attrs["test"], out_test["labels"], test_preds, groups)
        print_row([sparsity, f"{train_fid:.3f}"] + [f"{m[c]:.3f}" for c in metric_names], header)
