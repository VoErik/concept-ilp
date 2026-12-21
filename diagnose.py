import numpy as np
import torch
import torch.nn.functional as F

from concepts import _replace_tokens
from rules import fidelity, predicate, presence


def _to_numpy(x, dtype):
    """Convert a tensor or array (including GPU tensors) to a NumPy array of ``dtype``."""
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=dtype)


def _sae_reconstruct(sae, tokens):
    """Encode and reconstruct ``tokens`` with an SAE, returning ``(recon, z)``."""
    z = sae.encode(tokens)
    if hasattr(sae, "decode"):
        return sae.decode(z), z
    recon = z @ sae.W_dec
    if getattr(sae, "b_dec", None) is not None:
        recon = recon + sae.b_dec
    return recon, z


@torch.no_grad()
def sae_replacement(model, saes, loader, device):
    """Rung 0: hard SAE replacement (no residual error kept) and reconstruction FVU per layer.

    Unlike `concepts.encode` (which uses a straight-through trick so the forward pass stays exact),
    this replaces spatial patch tokens with each SAE's reconstruction to measure how much of the
    classifier's decision actually survives the SAE bottleneck.

    Args:
        model (toolbox.torch.VisionModel): The classifier.
        saes (dict[str, toolbox.torch.SparseAutoencoder]): SAE per layer.
        loader (DataLoader): Evaluation loader (e.g. test split).
        device (torch.device): Device to run on.

    Returns:
        dict: ``base_acc`` (unmodified accuracy), ``per_layer`` (``{layer: {fvu, r2, active_frac,
        fidelity, accuracy}}``), and ``all_layers`` (``{fidelity, accuracy}`` when replacing every
        layer simultaneously; None if there is only one layer).
    """
    model.eval()
    base_preds, labels = [], []
    for batch in loader:
        base_preds.append(model(batch["image"].to(device)).argmax(-1).cpu())
        labels.append(torch.as_tensor(batch["label"]))
    base_preds = torch.cat(base_preds)
    labels = torch.cat(labels)

    def run(active_saes, track_fvu=False):
        stats = {
            layer: {
                "sse": 0.0,
                "sum_sq": 0.0,
                "sum": None,
                "n": 0,
                "active": torch.zeros(sae.cfg.n_latents, dtype=torch.bool),
            }
            for layer, sae in active_saes.items()
        }

        def hook(sae, layer):
            def fn(activation):
                tokens, _ = model.spatial_tokens(activation)
                recon, z = _sae_reconstruct(sae, tokens)
                if track_fvu:
                    s = stats[layer]
                    a = tokens.reshape(-1, tokens.shape[-1]).double()
                    r = recon.reshape(a.shape).double()
                    s["sse"] += (r - a).pow(2).sum().item()
                    s["sum_sq"] += a.pow(2).sum().item()
                    col_sum = a.sum(0).cpu()
                    s["sum"] = col_sum if s["sum"] is None else s["sum"] + col_sum
                    s["n"] += len(a)
                    s["active"] |= (z > 0).flatten(0, -2).any(0).cpu()
                return _replace_tokens(model, activation, recon.to(tokens.dtype))
            return fn

        preds = []
        interventions = {layer: hook(sae, layer) for layer, sae in active_saes.items()}
        for batch in loader:
            with model.intervene(interventions):
                preds.append(model(batch["image"].to(device)).argmax(-1).cpu())
        preds = torch.cat(preds)
        out = {
            "fidelity": (preds == base_preds).float().mean().item(),
            "accuracy": (preds == labels).float().mean().item(),
        }
        if track_fvu:
            for layer, s in stats.items():
                var = s["sum_sq"] - s["sum"].pow(2).sum().item() / max(s["n"], 1)
                fvu = s["sse"] / var if var > 0 else float("nan")
                out[layer] = {
                    "fvu": fvu,
                    "r2": 1.0 - fvu if var > 0 else float("nan"),
                    "active_frac": s["active"].float().mean().item(),
                }
        return out

    per_layer = {}
    for layer, sae in saes.items():
        res = run({layer: sae}, track_fvu=True)
        per_layer[layer] = {
            **res[layer],
            "fidelity": res["fidelity"],
            "accuracy": res["accuracy"],
        }

    all_layers = run(saes, track_fvu=False) if len(saes) > 1 else None
    return {
        "base_acc": (base_preds == labels).float().mean().item(),
        "per_layer": per_layer,
        "all_layers": all_layers,
    }


@torch.no_grad()
def site_role(model, loader, layers, device):
    """Check whether the classifier's decision at each layer lives in spatial patches or prefix
    (CLS/register) tokens, by mean-ablating one group while keeping the other.

    Args:
        model (toolbox.torch.VisionModel): The classifier.
        loader (DataLoader): Evaluation loader.
        layers (Sequence[str]): Layers to check.
        device (torch.device): Device to run on.

    Returns:
        dict[str, dict | None]: Per layer, ``{"patches_only": {fidelity, accuracy}, "prefix_only":
        {fidelity, accuracy}, "n_prefix": int}``, or None if the layer has no prefix tokens.
    """
    model.eval()
    base_preds, labels = [], []
    patch_sum, prefix_sum, count = {}, {}, 0
    for batch in loader:
        x = batch["image"].to(device)
        out = model.run_with_features(x, layers=list(layers))
        base_preds.append(out.logits.argmax(-1).cpu())
        labels.append(torch.as_tensor(batch["label"]))
        count += len(x)
        for layer in layers:
            act = out.features[layer]
            tokens, _ = model.spatial_tokens(act)
            n_prefix = act.shape[1] - tokens.shape[1] if act.dim() == 3 else 0
            if n_prefix == 0:
                continue
            p_sum = tokens.double().sum(0).cpu()
            pre_sum = act[:, :n_prefix].double().sum(0).cpu()
            patch_sum[layer] = p_sum if layer not in patch_sum else patch_sum[layer] + p_sum
            prefix_sum[layer] = pre_sum if layer not in prefix_sum else prefix_sum[layer] + pre_sum
    base_preds = torch.cat(base_preds)
    labels = torch.cat(labels)

    results = {}
    for layer in layers:
        if layer not in prefix_sum:
            results[layer] = None
            continue
        p_mean = (patch_sum[layer] / count).unsqueeze(0).to(device)
        pre_mean = (prefix_sum[layer] / count).unsqueeze(0).to(device)
        n_prefix = pre_mean.shape[1]

        def eval_intervention(mode):
            def fn(activation):
                if mode == "patches_only":
                    pre = pre_mean.to(activation.dtype).expand(len(activation), -1, -1)
                    return torch.cat([pre, activation[:, n_prefix:]], dim=1)
                pat = p_mean.to(activation.dtype).expand(len(activation), -1, -1)
                return torch.cat([activation[:, :n_prefix], pat], dim=1)

            preds = []
            for batch in loader:
                with model.intervene({layer: fn}):
                    preds.append(model(batch["image"].to(device)).argmax(-1).cpu())
            preds = torch.cat(preds)
            return {
                "fidelity": (preds == base_preds).float().mean().item(),
                "accuracy": (preds == labels).float().mean().item(),
            }

        results[layer] = {
            "n_prefix": n_prefix,
            "patches_only": eval_intervention("patches_only"),
            "prefix_only": eval_intervention("prefix_only"),
        }
    return results


def linear_probe(x_train, y_train, x_test, l2=1e-3, max_iter=60):
    """L2-regularized multinomial logistic regression (L-BFGS on CPU) for probe ceilings.

    Args:
        x_train (torch.Tensor): ``[N_train, D]`` features.
        y_train (torch.Tensor): ``[N_train]`` integer targets.
        x_test (torch.Tensor): ``[N_test, D]`` features.
        l2 (float): L2 penalty weight on standardized weights (with mean cross-entropy).
        max_iter (int): Maximum L-BFGS iterations.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: ``(train_pred, test_pred)``.
    """
    x_tr = torch.as_tensor(x_train, dtype=torch.float32).detach().cpu()
    x_te = torch.as_tensor(x_test, dtype=torch.float32).detach().cpu()
    y_tr = torch.as_tensor(y_train, dtype=torch.long).detach().cpu()
    n_classes = int(y_tr.max().item()) + 1
    classes_present = torch.unique(y_tr)
    if x_tr.shape[1] == 0 or len(classes_present) <= 1:
        majority = int(torch.bincount(y_tr, minlength=n_classes).argmax().item())
        return torch.full((len(x_tr),), majority, dtype=torch.long), torch.full((len(x_te),), majority, dtype=torch.long)

    mean = x_tr.mean(0, keepdim=True)
    std = x_tr.std(0, keepdim=True)
    std = torch.where(std < 1e-6, torch.ones_like(std), std)
    x_tr = (x_tr - mean) / std
    x_te = (x_te - mean) / std

    with torch.enable_grad():
        w = torch.zeros(x_tr.shape[1], n_classes, requires_grad=True)
        b = torch.zeros(n_classes, requires_grad=True)
        opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=max_iter, history_size=20, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = F.cross_entropy(x_tr @ w + b, y_tr) + 0.5 * l2 * w.pow(2).sum()
            loss.backward()
            return loss

        opt.step(closure)
    with torch.no_grad():
        return (x_tr @ w + b).argmax(-1), (x_te @ w + b).argmax(-1)


def _candidate_thresholds(col, max_bins=32):
    """Sorted candidate thresholds ``t`` for splitting ``col <= t`` vs. ``col > t``."""
    lo, hi = col.min(), col.max()
    if not (lo < hi):
        return np.empty(0, dtype=col.dtype)
    pos = col[col > 0]
    if len(pos) > 0 and (col <= 0).any():
        qs = np.quantile(pos, np.linspace(0.05, 0.95, max(max_bins - 1, 1)))
        ts = np.unique(np.concatenate([[0.0], qs]))
    else:
        ts = np.unique(np.quantile(col, np.linspace(0.02, 0.98, max_bins)))
    return ts[ts < hi]


class DecisionTree:
    """Lightweight CART Gini decision tree in NumPy (for continuous or binary probe ceilings)."""

    def __init__(self, max_depth=4, min_samples_leaf=5, max_bins=32):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_bins = max_bins
        self.root = None
        self.n_classes = 0

    def fit(self, x, y):
        x = _to_numpy(x, np.float32)
        y = _to_numpy(y, np.int64)
        self.n_classes = int(y.max()) + 1 if len(y) else 1
        self.root = self._build(x, y, depth=0)
        return self

    def _build(self, x, y, depth):
        counts = np.bincount(y, minlength=self.n_classes)
        pred = int(counts.argmax())
        n = len(y)
        if depth >= self.max_depth or n < 2 * self.min_samples_leaf or (counts > 0).sum() <= 1 or x.shape[1] == 0:
            return {"leaf": True, "pred": pred}

        parent_score = float(np.dot(counts, counts)) / n
        best_score, best_feat, best_thresh = parent_score + 1e-12, -1, 0.0
        c = self.n_classes

        for j in range(x.shape[1]):
            col = x[:, j]
            ts = _candidate_thresholds(col, self.max_bins)
            if len(ts) == 0:
                continue
            idx = np.searchsorted(ts, col, side="left")
            bins = np.bincount(idx * c + y, minlength=(len(ts) + 1) * c).reshape(len(ts) + 1, c)
            left = bins[:-1].cumsum(axis=0).astype(np.float64)
            right = counts[None, :] - left
            n_left = left.sum(axis=1)
            n_right = n - n_left
            valid = (n_left >= self.min_samples_leaf) & (n_right >= self.min_samples_leaf)
            if not valid.any():
                continue
            scores = np.full(len(ts), -np.inf, dtype=np.float64)
            scores[valid] = ((left[valid] ** 2).sum(axis=1) / n_left[valid]
                             + (right[valid] ** 2).sum(axis=1) / n_right[valid])
            k = int(scores.argmax())
            if scores[k] > best_score:
                best_score, best_feat, best_thresh = float(scores[k]), j, float(ts[k])

        if best_feat < 0:
            return {"leaf": True, "pred": pred}

        go_left = x[:, best_feat] <= best_thresh
        return {
            "leaf": False,
            "feat": best_feat,
            "thresh": best_thresh,
            "left": self._build(x[go_left], y[go_left], depth + 1),
            "right": self._build(x[~go_left], y[~go_left], depth + 1),
        }

    def predict(self, x):
        x = _to_numpy(x, np.float32)
        out = np.empty(len(x), dtype=np.int64)
        self._predict_node(self.root, x, np.arange(len(x)), out)
        return torch.from_numpy(out)

    def _predict_node(self, node, x, indices, out):
        if len(indices) == 0:
            return
        if node["leaf"]:
            out[indices] = node["pred"]
            return
        go_left = x[indices, node["feat"]] <= node["thresh"]
        self._predict_node(node["left"], x, indices[go_left], out)
        self._predict_node(node["right"], x, indices[~go_left], out)


def tree_probe(x_train, y_train, x_test, max_depth=4, min_samples_leaf=5):
    """Fit a `DecisionTree` on ``(x_train, y_train)`` and return ``(train_pred, test_pred)``."""
    tree = DecisionTree(max_depth=max_depth, min_samples_leaf=min_samples_leaf).fit(x_train, y_train)
    return tree.predict(x_train), tree.predict(x_test)


def fit_thresholds(out, concepts, targets, max_bins=64):
    """Per-concept threshold maximizing mutual information ``I(strength > t; targets)`` on training data.

    Args:
        out (dict): `concepts.encode` output (training split).
        concepts (Sequence[tuple[str, int]]): ``(layer, concept)`` pairs.
        targets (torch.Tensor): ``[N]`` integer target predictions (e.g. ``out["logits"].argmax(-1)``).
        max_bins (int): Candidate quantile thresholds per concept.

    Returns:
        torch.Tensor: ``[len(concepts)]`` thresholds (``inf`` for dead concepts).
    """
    y = _to_numpy(targets, np.int64)
    n = len(y)
    c = int(y.max()) + 1
    counts = np.bincount(y, minlength=c).astype(np.float64)
    thresholds = []
    for layer, cid in concepts:
        col = _to_numpy(out["strength"][layer][:, cid], np.float32)
        ts = _candidate_thresholds(col, max_bins)
        if len(ts) == 0:
            thresholds.append(float("inf"))
            continue
        idx = np.searchsorted(ts, col, side="left")
        bins = np.bincount(idx * c + y, minlength=(len(ts) + 1) * c).reshape(len(ts) + 1, c)
        left = bins[:-1].cumsum(axis=0).astype(np.float64)
        right = counts[None, :] - left
        n_left = left.sum(axis=1, keepdims=True)
        n_right = n - n_left

        def term(joint, marg):
            denom = marg * counts[None, :]
            valid = (joint > 0) & (denom > 0)
            res = np.zeros_like(joint)
            res[valid] = (joint[valid] / n) * np.log((joint[valid] * n) / denom[valid])
            return res.sum(axis=1)

        mi = term(left, n_left) + term(right, n_right)
        thresholds.append(float(ts[int(mi.argmax())]))
    return torch.tensor(thresholds, dtype=torch.float32)


def apply_thresholds(out, concepts, thresholds):
    """Binarize ``concepts`` using per-concept ``thresholds`` (``strength > threshold``), ``[N, M]`` bool."""
    return torch.stack([out["strength"][layer][:, c].float() > float(t) for (layer, c), t in zip(concepts, thresholds)],
                       dim=1)


def concept_diagnostics(out, relevant, concepts, present_fixed, present_mi):
    """Inspect selected concepts for within-class redundancy and binarization recall.

    Args:
        out (dict): `concepts.encode` output (training split).
        relevant (dict[int, list[tuple[str, int]]]): Per-class selected ``(layer, concept)`` pairs.
        concepts (Sequence[tuple[str, int]]): Columns of ``present_fixed`` and ``present_mi``.
        present_fixed (torch.Tensor): ``[N, M]`` bool from fixed ``0.5 * q99`` thresholding.
        present_mi (torch.Tensor): ``[N, M]`` bool from per-concept MI thresholding.

    Returns:
        dict[int, dict]: Per class: ``max_corr`` (largest pairwise strength correlation among the
        class's own selected concepts), ``n_high_corr`` (pairs with ``r > 0.8``), and ``concepts``
        (list of ``(name, active_rate, fixed_rate, mi_rate)`` on images predicted as the class).
    """
    pred = out["logits"].argmax(-1)
    col_of = {lc: j for j, lc in enumerate(concepts)}
    report = {}
    for k, lcs in relevant.items():
        mask = pred == k
        if not lcs or not mask.any():
            report[k] = {"max_corr": float("nan"), "n_high_corr": 0, "concepts": []}
            continue
        mat = torch.stack([out["strength"][layer][:, c].float() for layer, c in lcs], dim=1)
        centered = mat - mat.mean(0, keepdim=True)
        norms = centered.norm(dim=0, keepdim=True).clamp(min=1e-8)
        corr = (centered.T @ centered) / (norms.T @ norms)
        pair_corrs = corr[torch.triu(torch.ones_like(corr, dtype=torch.bool), diagonal=1)]
        rows = []
        for lc in lcs:
            layer, c = lc
            j = col_of[lc]
            rows.append({
                "name": predicate(layer, c),
                "active": (out["strength"][layer][mask, c] > 0).float().mean().item(),
                "fixed": present_fixed[mask, j].float().mean().item(),
                "mi": present_mi[mask, j].float().mean().item(),
            })
        report[k] = {
            "max_corr": pair_corrs.max().item() if len(pair_corrs) else 0.0,
            "n_high_corr": int((pair_corrs > 0.8).sum().item()),
            "concepts": rows,
        }
    return report


def evaluate_rules(rules, present_train, pred_train, present_eval, pred_eval, labels_eval, names):
    """Evaluate one-vs-rest `rules.Rules` as both per-class binary rules and a multi-class classifier.

    Reports coverage (unique / abstain / conflict) and multi-class fidelity & accuracy under:
    - **strict**: predicts class ``k`` only when *exactly* class ``k``'s rule fires (abstentions and
      conflicts count as wrong);
    - **resolved**: orders all clauses by descending training precision against ``pred_train``
      (decision list) with the majority uncovered training class as fallback default.
    """
    classes = sorted(rules)
    col = {name: j for j, name in enumerate(names)}

    def fire_matrix(present):
        return torch.stack([rules[k].holds(present, names) for k in classes], dim=1)

    fired_tr = fire_matrix(present_train)
    fired_ev = fire_matrix(present_eval)

    # Strict multi-class prediction (-1 on abstain or conflict)
    def strict_predict(fired):
        n_fired = fired.sum(1)
        idx = fired.float().argmax(1)
        pred = torch.tensor([classes[i] for i in idx.tolist()], dtype=torch.long)
        pred[n_fired != 1] = -1
        return pred

    # Decision-list resolution fit strictly on training predictions
    scored_clauses = []
    for k in classes:
        pos = pred_train == k
        for body in rules[k].clauses:
            hits = present_train[:, [col[p] for p in body]].all(1)
            tp = int((hits & pos).sum().item())
            total = int(hits.sum().item())
            prec = tp / max(total, 1)
            scored_clauses.append((prec, tp, k, body))
    scored_clauses.sort(key=lambda item: (item[0], item[1]), reverse=True)

    uncovered_tr = fired_tr.sum(1) == 0
    pool = pred_train[uncovered_tr] if uncovered_tr.any() else pred_train
    n_cls = max(max(classes), int(pred_train.max().item())) + 1
    default_class = int(torch.bincount(pool, minlength=n_cls).argmax().item())

    def resolved_predict(present):
        pred = torch.full((len(present),), default_class, dtype=torch.long)
        assigned = torch.zeros(len(present), dtype=torch.bool)
        for _, _, k, body in scored_clauses:
            hits = present[:, [col[p] for p in body]].all(1) & ~assigned
            pred[hits] = k
            assigned |= hits
        return pred

    strict_tr = strict_predict(fired_tr)
    strict_ev = strict_predict(fired_ev)
    res_tr = resolved_predict(present_train)
    res_ev = resolved_predict(present_eval)

    n_fired_ev = fired_ev.sum(1)
    per_class = {
        k: {
            "train": fidelity(rules[k], present_train, names, pred_train, k),
            "test": fidelity(rules[k], present_eval, names, pred_eval, k),
        }
        for k in classes
    }

    return {
        "per_class": per_class,
        "coverage": {
            "unique": (n_fired_ev == 1).float().mean().item(),
            "abstain": (n_fired_ev == 0).float().mean().item(),
            "conflict": (n_fired_ev > 1).float().mean().item(),
        },
        "default_class": default_class,
        "strict": {
            "train_fidelity": (strict_tr == pred_train).float().mean().item(),
            "test_fidelity": (strict_ev == pred_eval).float().mean().item(),
            "test_accuracy": (strict_ev == labels_eval).float().mean().item(),
        },
        "resolved": {
            "train_fidelity": (res_tr == pred_train).float().mean().item(),
            "test_fidelity": (res_ev == pred_eval).float().mean().item(),
            "test_accuracy": (res_ev == labels_eval).float().mean().item(),
        },
    }


def _score_probe(tr_pred, te_pred, y_tr, y_te, labels_te):
    return {
        "train_fidelity": (tr_pred == y_tr).float().mean().item(),
        "test_fidelity": (te_pred == y_te).float().mean().item(),
        "test_accuracy": (te_pred == labels_te).float().mean().item(),
    }


def funnel_report(model, saes, data, train, test, relevant, concepts, references, threshold=0.5, rules_sets=None,
                  device=None, tree_depth=4):
    """Run the full Phase 1 diagnostic funnel to pinpoint where classifier accuracy/fidelity is lost.

    Evaluates:
    - **Rung 0**: Hard SAE replacement (FVU, fidelity, accuracy) and patch-vs-prefix token role.
    - **Rung 1**: All SAE concepts (continuous ``strength``) via linear probe & decision tree.
    - **Rung 2**: Selected ``concepts`` (continuous ``strength``) + redundancy/presence diagnostics.
    - **Rung 3a**: Selected ``concepts`` binarized with fixed ``threshold * reference`` (``0.5 * q99``).
    - **Rung 3b**: Selected ``concepts`` binarized with per-concept MI-optimal thresholds.
    - **Rung 4**: Any learned `rules.Rules` sets in ``rules_sets`` (strict vs. decision-list resolved).

    Args:
        model (toolbox.torch.VisionModel): The classifier.
        saes (dict[str, toolbox.torch.SparseAutoencoder]): SAE per layer.
        data (data.Data): Dataset splits and loaders.
        train (dict): `concepts.encode` output on the training split.
        test (dict): `concepts.encode` output on the test split.
        relevant (dict[int, list[tuple[str, int]]]): Per-class selected ``(layer, concept)`` pairs.
        concepts (Sequence[tuple[str, int]]): Union of selected ``(layer, concept)`` pairs.
        references (dict[str, torch.Tensor]): Per-layer `rules.reference` on ``train``.
        threshold (float): Fixed threshold multiplier (default 0.5).
        rules_sets (dict[str, dict[int, rules.Rules]], optional): Named rule sets to evaluate.
        device (torch.device, optional): Device for Rung 0 forward passes.
        tree_depth (int): Max depth of the CART probe ceiling.

    Returns:
        dict: Structured diagnostic results for every rung.
    """
    device = next(model.parameters()).device if device is None else device
    layers = [layer for layer in saes if layer in train["strength"]]
    active_saes = {layer: saes[layer] for layer in layers}
    pred_tr = train["logits"].argmax(-1)
    pred_te = test["logits"].argmax(-1)
    labels_tr = train["labels"]
    labels_te = test["labels"]
    names = [predicate(*lc) for lc in concepts]

    print(f"Classifier: train acc {(pred_tr == labels_tr).float().mean():.1%}, "
          f"test acc {(pred_te == labels_te).float().mean():.1%}\n")

    # Rung 0: hard SAE replacement + patch/prefix role
    test_loader = data.loader("test")
    r0 = sae_replacement(model, active_saes, test_loader, device)
    roles = site_role(model, test_loader, layers, device)
    print("Rung 0 — Hard SAE replacement & token role (test split)")
    for layer in layers:
        s = r0["per_layer"][layer]
        line = (f"  {layer:<12} FVU {s['fvu']:.3f} (R2 {s['r2']:.3f}) | "
                f"active {s['active_frac']:5.1%} | hard-SAE fid {s['fidelity']:5.1%}, acc {s['accuracy']:5.1%}")
        if roles[layer] is not None:
            p = roles[layer]
            line += (f" | patches-only fid {p['patches_only']['fidelity']:5.1%}, "
                     f"prefix-only fid {p['prefix_only']['fidelity']:5.1%}")
        print(line)
    if r0["all_layers"] is not None:
        a = r0["all_layers"]
        print(f"  {'all layers':<12} hard-SAE fid {a['fidelity']:5.1%}, acc {a['accuracy']:5.1%}")

    # Build feature matrices for Rungs 1–3
    x_all_tr = torch.cat([train["strength"][layer].float() for layer in layers], dim=1)
    x_all_te = torch.cat([test["strength"][layer].float() for layer in layers], dim=1)
    x_sel_tr = torch.stack([train["strength"][layer][:, c].float() for layer, c in concepts], dim=1)
    x_sel_te = torch.stack([test["strength"][layer][:, c].float() for layer, c in concepts], dim=1)

    p_fixed_tr = presence(train, concepts, references, threshold)
    p_fixed_te = presence(test, concepts, references, threshold)
    mi_thresholds = fit_thresholds(train, concepts, pred_tr)
    p_mi_tr = apply_thresholds(train, concepts, mi_thresholds)
    p_mi_te = apply_thresholds(test, concepts, mi_thresholds)

    rungs = [
        (f"Rung 1  All SAE concepts (D={x_all_tr.shape[1]}, cont.)", x_all_tr, x_all_te),
        (f"Rung 2  Selected concepts (D={x_sel_tr.shape[1]}, cont.)", x_sel_tr, x_sel_te),
        (f"Rung 3a Selected binary (fixed {threshold}*q99)", p_fixed_tr.float(), p_fixed_te.float()),
        ("Rung 3b Selected binary (per-concept MI)", p_mi_tr.float(), p_mi_te.float()),
    ]

    print(f"\nRungs 1–3 — Probe ceilings predicting classifier output (tree depth={tree_depth})")
    print(f"  {'Stage':<46} {'Lin tr/te fid (acc)':<24} {'Tree tr/te fid (acc)'}")
    probe_results = {}
    for label, xtr, xte in rungs:
        lin = _score_probe(*linear_probe(xtr, pred_tr, xte), pred_tr, pred_te, labels_te)
        tree = _score_probe(*tree_probe(xtr, pred_tr, xte, max_depth=tree_depth), pred_tr, pred_te, labels_te)
        probe_results[label] = {"linear": lin, "tree": tree}
        print(f"  {label:<46} "
              f"{lin['train_fidelity']:5.1%}/{lin['test_fidelity']:5.1%} ({lin['test_accuracy']:5.1%})    "
              f"{tree['train_fidelity']:5.1%}/{tree['test_fidelity']:5.1%} ({tree['test_accuracy']:5.1%})")

    # Concept selection & binarization details
    cdiag = concept_diagnostics(train, relevant, concepts, p_fixed_tr, p_mi_tr)
    print("\nConcept selection & binarization check (train split, on each class's predicted images)")
    for k, info in cdiag.items():
        cname = data.classes[k] if k < len(data.classes) else f"class {k}"
        print(f"  {cname}: max pairwise corr {info['max_corr']:.2f} ({info['n_high_corr']} pairs > 0.80)")
        for row in info["concepts"]:
            print(f"    {row['name']:<16} >0: {row['active']:5.1%} | {threshold}*q99: {row['fixed']:5.1%} | "
                  f"MI-thresh: {row['mi']:5.1%}")

    # Rung 4: Popper rule sets
    rule_results = {}
    if rules_sets:
        print("\nRung 4 — Learned rules (strict one-vs-rest vs. decision-list resolved)")
        for rname, rset in rules_sets.items():
            ev = evaluate_rules(rset, p_fixed_tr, pred_tr, p_fixed_te, pred_te, labels_te, names)
            rule_results[rname] = ev
            cov = ev["coverage"]
            st, rs = ev["strict"], ev["resolved"]
            print(f"  {rname}:")
            print(f"    test coverage: unique {cov['unique']:5.1%}, abstain {cov['abstain']:5.1%}, "
                  f"conflict {cov['conflict']:5.1%} (default: {data.classes[ev['default_class']]})")
            print(f"    strict:   tr/te fid {st['train_fidelity']:5.1%}/{st['test_fidelity']:5.1%}, "
                  f"test acc {st['test_accuracy']:5.1%}")
            print(f"    resolved: tr/te fid {rs['train_fidelity']:5.1%}/{rs['test_fidelity']:5.1%}, "
                  f"test acc {rs['test_accuracy']:5.1%}")
            for k, pc in ev["per_class"].items():
                cname = data.classes[k] if k < len(data.classes) else f"class {k}"
                tr_f, te_f = pc["train"], pc["test"]
                print(f"    {cname:<10} train P/R {tr_f['precision']:.2f}/{tr_f['recall']:.2f} | "
                      f"test P/R {te_f['precision']:.2f}/{te_f['recall']:.2f}")

    return {
        "sae_replacement": r0,
        "site_role": roles,
        "probes": probe_results,
        "mi_thresholds": mi_thresholds,
        "concept_diagnostics": cdiag,
        "rules": rule_results,
    }
