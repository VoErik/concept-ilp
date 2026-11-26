"""Refit only the rules of a trained run for a grid of rule settings. No retraining: rules
depend only on the SAE concepts and the classifier's predictions, so each setting takes seconds.

    uv run sweep_rules.py runs/vit_s_224/model.pt
"""

import itertools
import sys

import torch

from evaluate import fit_rules, predict_splits, rule_metrics
from main import load_run

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
args, model, _, _, test_loader = load_run(sys.argv[1], device)
out_train, out_test, _ = predict_splits(model, test_loader, args, device)
targets, test_preds = out_train["logits"].argmax(-1), out_test["logits"].argmax(-1)
n_classes = out_train["logits"].shape[1]

print("negation  rules/class  sparsity  rule_acc  fidelity  coverage  ambiguity  rule_len")
for negation, rules_per_class, sparsity in itertools.product([False, True], [1, 3], [0.1, 0.3, 0.5, 1.0]):
    rules = fit_rules(out_train["concepts"], targets, n_classes, rules_per_class, sparsity, negation)
    m = rule_metrics(rules, out_test["concepts"], out_test["labels"], test_preds)
    print(f"{negation!s:8}  {rules_per_class:11}  {sparsity:8}  {m['rule_acc']:8.3f}  {m['fidelity']:8.3f}"
          f"  {m['coverage']:8.3f}  {m['ambiguity']:9.2f}  {m['mean_rule_len']:8.2f}")
