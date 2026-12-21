import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

LITERAL = re.compile(r"(\w+)\(([^()]*)\)")
TIMESTAMP = re.compile(r"^\s*\d+(\.\d+)?s\s+")
SOLUTION = "*" * 10 + " SOLUTION " + "*" * 10
POPPER = ("from popper.util import Settings, print_prog_score\nfrom popper.loop import popper\n"
          "settings = Settings.from_args()\nprog, score = popper(settings)\n"
          "print_prog_score(prog, score, settings, settings.noisy) if prog else print('NO SOLUTION')")


def predicate(layer, concept):
    """Prolog name of a concept at a layer, e.g. ``blocks10_c953``."""
    return f"{re.sub(r'\W', '', layer).lower()}_c{concept}"


def reference(strength, q=0.99):
    """Per concept the ``q`` quantile of its strength over the images where it is on, ``[n_concepts]``
    (inf for concepts never on)."""
    on = strength.float().where(strength > 0, torch.nan)
    return on.nanquantile(q, dim=0).nan_to_num(torch.inf)


def presence(out, concepts, references, threshold=0.5):
    """Which concepts are present in which images, ``[N, len(concepts)]`` bool: strength at least
    ``threshold`` times the concept's reference.

    Args:
        out (dict): `concepts.encode` output.
        concepts (Sequence[tuple[str, int]]): ``(layer, concept)`` pairs, the columns.
        references (dict[str, torch.Tensor]): Per layer `reference` (from the training images).
        threshold (float): Share of the reference.
    """
    return torch.stack([out["strength"][layer][:, c] >= threshold * references[layer][c] for layer, c in concepts], 1)


def _to_numpy(x, dtype):
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=dtype)


def _candidate_thresholds(col, max_bins=64):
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


def fit_thresholds(out, concepts, targets, max_bins=64):
    """Per-concept threshold maximizing mutual information ``I(strength > t; targets)`` on training data.

    Args:
        out (dict): `concepts.encode` output (training split).
        concepts (Sequence[tuple[str, int]]): ``(layer, concept)`` pairs.
        targets (torch.Tensor): ``[N]`` integer targets (e.g. ``out["logits"].argmax(-1)``).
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


def body_mask(present, col, body):
    """Evaluate a conjunction ``body`` of positive (``p``) and negated (``not_p``) predicates, ``[N]`` bool."""
    mask = torch.ones(len(present), dtype=torch.bool)
    for lit in body:
        if lit.startswith("not_") and lit[4:] in col:
            mask &= ~present[:, col[lit[4:]]]
        else:
            mask &= present[:, col[lit]]
    return mask


@dataclass
class Rules:
    """A program for one class: rules over unary concept predicates of the image.

    Attributes:
        head (str): The class's predicate.
        clauses (list[tuple[str, ...]]): Body predicates per rule (may include ``not_<pred>``).
        score (dict): Popper's training score.
        log (str): Popper's output.
        seconds (float): Wall-clock time of the Popper run.
        timed_out (bool): Whether Popper hit its timeout before finishing search.
    """

    head: str
    clauses: list = field(default_factory=list)
    score: dict = field(default_factory=dict)
    log: str = ""
    seconds: float = 0.0
    timed_out: bool = False

    def holds(self, present, names):
        """Where the rules fire, ``[N]`` bool, from a `presence` matrix with columns ``names``."""
        col = {name: j for j, name in enumerate(names)}
        fired = torch.zeros(len(present), dtype=torch.bool)
        for body in self.clauses:
            fired |= body_mask(present, col, body)
        return fired

    def __str__(self):
        rules = [f"{self.head}(A) :- {', '.join(f'{p}(A)' for p in body)}." for body in self.clauses]
        return "\n".join(rules) or f"{self.head}: no solution"


@dataclass
class RuleSet:
    """Multi-class ordered decision list built from per-class `Rules`, with a fallback default class.

    Clauses from all classes are ranked by descending training precision (tie-broken by training true
    positives); images uncovered by every clause fall back to the majority uncovered training class.
    """

    rules: dict
    names: list
    clauses: list = field(default_factory=list)
    default_class: int = 0

    @classmethod
    def fit(cls, rules, present_train, pred_train, names):
        """Order the clauses of ``rules`` and pick the default class using ``pred_train`` only."""
        classes = sorted(rules)
        col = {name: j for j, name in enumerate(names)}
        scored = []
        for k in classes:
            pos = pred_train == k
            for body in rules[k].clauses:
                hits = body_mask(present_train, col, body)
                tp = int((hits & pos).sum().item())
                total = int(hits.sum().item())
                scored.append((tp / max(total, 1), tp, k, body))
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)

        fired_any = torch.zeros(len(present_train), dtype=torch.bool)
        for k in classes:
            fired_any |= rules[k].holds(present_train, names)
        pool = pred_train[~fired_any] if (~fired_any).any() else pred_train
        n_cls = max(max(classes, default=0), int(pred_train.max().item())) + 1
        default_class = int(torch.bincount(pool, minlength=n_cls).argmax().item())
        return cls(rules=rules, names=list(names), clauses=scored, default_class=default_class)

    def predict(self, present):
        """Decision-list multi-class prediction, ``[N]`` long (no abstentions or conflicts)."""
        col = {name: j for j, name in enumerate(self.names)}
        pred = torch.full((len(present),), self.default_class, dtype=torch.long)
        assigned = torch.zeros(len(present), dtype=torch.bool)
        for _, _, k, body in self.clauses:
            hits = body_mask(present, col, body) & ~assigned
            pred[hits] = k
            assigned |= hits
        return pred

    def strict_predict(self, present):
        """Strict one-vs-rest prediction, ``[N]`` long (``-1`` when 0 or >1 classes fire)."""
        classes = sorted(self.rules)
        fired = torch.stack([self.rules[k].holds(present, self.names) for k in classes], dim=1)
        n_fired = fired.sum(1)
        idx = fired.float().argmax(1)
        pred = torch.tensor([classes[i] for i in idx.tolist()], dtype=torch.long)
        pred[n_fired != 1] = -1
        return pred

    def __str__(self):
        lines = [f"  [{prec:.2f}, tp={tp}] class{k}(A) :- {', '.join(f'{p}(A)' for p in body)}."
                 for prec, tp, k, body in self.clauses]
        lines.append(f"  [default] class{self.default_class}(A).")
        return "\n".join(lines)


def write_task(folder, present, names, positive, head, max_body=3, max_clauses=3, pos_names=None, neg_names=()):
    """Write a Popper task (``exs.pl``, ``bk.pl``, ``bias.pl``): every image a constant ``i<index>``,
    every concept in ``pos_names`` a unary predicate true where present, and every concept in
    ``neg_names`` a unary predicate ``not_<name>`` true where absent."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    col = {name: j for j, name in enumerate(names)}
    pos_names = list(names if pos_names is None else pos_names)
    neg_names = list(neg_names)

    (folder / "exs.pl").write_text("".join(f"{'pos' if p else 'neg'}({head}(i{i})).\n"
                                           for i, p in enumerate(positive.tolist())))
    facts = [f":- dynamic {name}/1.\n" for name in pos_names]
    facts += [f":- dynamic not_{name}/1.\n" for name in neg_names]
    for name in pos_names:
        j = col[name]
        facts += [f"{name}(i{i}).\n" for i in present[:, j].nonzero().flatten().tolist()]
    for name in neg_names:
        j = col[name]
        facts += [f"not_{name}(i{i}).\n" for i in (~present[:, j]).nonzero().flatten().tolist()]
    (folder / "bk.pl").write_text("".join(facts))

    bias = ["max_vars(1).", f"max_body({max_body}).", f"max_clauses({max_clauses}).", f"head_pred({head},1).",
            f"type({head},(image,))."]
    bias += [line for name in pos_names for line in (f"body_pred({name},1).", f"type({name},(image,)).")]
    bias += [line for name in neg_names for line in (f"body_pred(not_{name},1).", f"type(not_{name},(image,)).")]
    (folder / "bias.pl").write_text("\n".join(bias) + "\n")


def run_popper(folder, head, noisy=True, timeout=120):
    """Run Popper on a task folder in a subprocess (its output in ``popper.log``) and parse its program."""
    folder = Path(folder).resolve()
    args = [sys.executable, "-c", POPPER, str(folder), "--timeout", str(timeout), *(["--noisy"] if noisy else [])]
    t0 = time.monotonic()
    result = subprocess.run(args, capture_output=True, text=True, timeout=timeout + 300)
    elapsed = time.monotonic() - t0
    log = result.stdout + result.stderr
    (folder / "popper.log").write_text(log)
    if result.returncode != 0:
        raise RuntimeError(f"Popper failed ({result.returncode}), see {folder / 'popper.log'}:\n{log[-2000:]}")
    timed_out = ("TIMEOUT" in log.upper()) or (elapsed >= timeout * 0.98)
    lines = [TIMESTAMP.sub("", line).strip() for line in log.splitlines()]
    if SOLUTION not in lines:
        return Rules(head, log=log, seconds=elapsed, timed_out=timed_out)
    start = lines.index(SOLUTION) + 1
    score = {key.lower(): float(value) for key, value in re.findall(r"(\w+):([\d.]+)", lines[start])}
    clauses = []
    for line in lines[start + 1:]:
        if line.startswith("*"):
            break
        clauses.append(tuple(p for p, _ in LITERAL.findall(line.partition(":-")[2])))
    return Rules(head, clauses, score, log, seconds=elapsed, timed_out=timed_out)


def _sample_subset(idx, cap, generator):
    if cap is None or len(idx) <= cap:
        return idx
    perm = torch.randperm(len(idx), generator=generator)[:cap]
    return idx[perm]


def _prepare_class_examples(present, predictions, k, max_train=600, extra_present=None, extra_predictions=None,
                            extra_source=None, max_extra=400, seed=0):
    """Build a compact, class-balanced training matrix ``(present_k, positive_k)`` for class ``k``.

    Balances positive and negative real images up to ``max_train``, and (when removal examples are
    supplied) appends up to ``max_extra`` informative removal counterfactuals (filtering out no-op
    edits and balancing prediction-preserving deconfounding edits with prediction-flipping necessity
    edits so synthetic edits never drown out real images).
    """
    gen = torch.Generator().manual_seed(seed + 1009 * int(k))
    pos_real = (predictions == k).nonzero().flatten()
    neg_real = (predictions != k).nonzero().flatten()
    if max_train is not None:
        half = max_train // 2
        n_pos = min(len(pos_real), half)
        n_neg = min(len(neg_real), max(half, max_train - n_pos), int(1.5 * max(n_pos, 1)))
        pos_real = _sample_subset(pos_real, n_pos, gen)
        neg_real = _sample_subset(neg_real, n_neg, gen)
    real_idx = torch.cat([pos_real, neg_real])
    p_list = [present[real_idx]]
    y_list = [predictions[real_idx] == k]

    if extra_present is not None and extra_predictions is not None and len(extra_present) > 0:
        if extra_source is not None:
            src_pred = predictions[extra_source]
            vec_changed = (extra_present != present[extra_source]).any(1)
            pred_changed = extra_predictions != src_pred
            useful = vec_changed | pred_changed
        else:
            src_pred = None
            useful = torch.ones(len(extra_present), dtype=torch.bool)

        pos_extra = (useful & (extra_predictions == k)).nonzero().flatten()
        neg_extra = (useful & (extra_predictions != k)).nonzero().flatten()
        if max_extra is not None:
            half_e = max_extra // 2
            pos_extra = _sample_subset(pos_extra, half_e, gen)
            if src_pred is not None:
                # Prioritize edits that flipped OUT of class k (necessity), then fill with other negatives.
                flipped_out = (useful & (src_pred == k) & (extra_predictions != k)).nonzero().flatten()
                other_neg = (useful & (src_pred != k) & (extra_predictions != k)).nonzero().flatten()
                take_flip = _sample_subset(flipped_out, half_e, gen)
                rem = max(0, half_e - len(take_flip))
                take_other = _sample_subset(other_neg, rem, gen)
                neg_extra = torch.cat([take_flip, take_other])
            else:
                neg_extra = _sample_subset(neg_extra, half_e, gen)
        extra_idx = torch.cat([pos_extra, neg_extra])
        if len(extra_idx) > 0:
            p_list.append(extra_present[extra_idx])
            y_list.append(extra_predictions[extra_idx] == k)

    return torch.cat(p_list, dim=0), torch.cat(y_list, dim=0)


def _select_class_predicates(present, positive, names, max_preds=12, max_neg=4, must_keep=()):
    """Select compact positive and negated predicate sets for one class's Popper task.

    Always keeps ``must_keep`` (class ``k``'s own relevant concepts, up to ``max_preds``), fills
    remaining positive slots by binary mutual information with ``positive``, and picks up to
    ``max_neg`` inhibitory predicates (much more common on negatives than positives) as ``not_<p>``.
    """
    if max_preds is None and max_neg == 0:
        return list(names), []

    x = present.float()
    y = positive.float()
    n = float(len(y))
    p_y1 = y.mean().clamp(1e-8, 1.0 - 1e-8)
    p_y0 = 1.0 - p_y1

    # Binary MI between each column and positive
    p_x1_y1 = ((x * y[:, None]).sum(0) / n).clamp(min=0.0)
    p_x1_y0 = ((x * (1.0 - y[:, None])).sum(0) / n).clamp(min=0.0)
    p_x0_y1 = (p_y1 - p_x1_y1).clamp(min=0.0)
    p_x0_y0 = (p_y0 - p_x1_y0).clamp(min=0.0)
    p_x1 = (p_x1_y1 + p_x1_y0).clamp(min=1e-12)
    p_x0 = (p_x0_y1 + p_x0_y0).clamp(min=1e-12)

    def _mi_term(joint, px, py):
        valid = joint > 1e-12
        out = torch.zeros_like(joint)
        out[valid] = joint[valid] * torch.log(joint[valid] / (px[valid] * py))
        return out

    mi = (_mi_term(p_x1_y1, p_x1, p_y1) + _mi_term(p_x1_y0, p_x1, p_y0)
          + _mi_term(p_x0_y1, p_x0, p_y1) + _mi_term(p_x0_y0, p_x0, p_y0))

    rate_pos = x[positive].mean(0) if positive.any() else torch.zeros(len(names))
    rate_neg = x[~positive].mean(0) if (~positive).any() else torch.zeros(len(names))
    margin = rate_neg - rate_pos

    if max_preds is None or len(names) <= max_preds:
        pos_names = list(names)
    else:
        pos_names = [n_ for n_ in must_keep if n_ in names][:max_preds]
        chosen = set(pos_names)
        # Prefer positively correlated concepts first; fall back to any high-MI concept only if needed.
        mi_order = mi.argsort(descending=True).tolist()
        for only_positive in (True, False):
            for j in mi_order:
                if len(pos_names) >= max_preds:
                    break
                if names[j] in chosen:
                    continue
                if only_positive and margin[j].item() > 0:
                    continue
                pos_names.append(names[j])
                chosen.add(names[j])

    neg_names = []
    if max_neg > 0:
        for j in margin.argsort(descending=True).tolist():
            if len(neg_names) >= max_neg or margin[j].item() < 0.1:
                break
            neg_names.append(names[j])

    return pos_names, neg_names


def learn_rules(folder, present, names, predictions, classes, noisy=True, timeout=120, max_train=600,
                extra_present=None, extra_predictions=None, extra_source=None, max_extra=400,
                max_preds=12, max_neg=0, relevant_names=None, seed=0, **task):
    """Learn rules for each class from the classifier's predictions, one Popper run per class
    (concurrent) in ``folder/class<k>``; ``task`` goes to `write_task` (e.g. ``max_body``,
    ``max_clauses``). Classes never predicted get no rules.

    By default, builds a compact class-balanced task (up to ``max_train`` real images plus up to
    ``max_extra`` non-trivial removal counterfactuals) and prunes each class's Popper bias to
    ``max_preds`` positive predicates (plus ``max_neg`` optional inhibitory ``not_<pred>``
    predicates) so Popper searches cleanly without timing out.

    Returns:
        dict[int, Rules]: Rules per class.
    """
    relevant_names = relevant_names or {}

    def learn(k):
        head = f"class{k}"
        if not (predictions == k).any():
            return Rules(head)
        p_k, y_k = _prepare_class_examples(
            present, predictions, k, max_train=max_train, extra_present=extra_present,
            extra_predictions=extra_predictions, extra_source=extra_source, max_extra=max_extra, seed=seed
        )
        pos_names, neg_names = _select_class_predicates(
            p_k, y_k, names, max_preds=max_preds, max_neg=max_neg, must_keep=relevant_names.get(k, ())
        )
        write_task(Path(folder) / head, p_k, names, y_k, head, pos_names=pos_names, neg_names=neg_names, **task)
        return run_popper(Path(folder) / head, head, noisy, timeout)

    classes = list(classes)
    with ThreadPoolExecutor(len(classes)) as pool:
        return dict(zip(classes, pool.map(learn, classes)))


def fidelity(rules, present, names, predictions, k):
    """Precision and recall of a class's rules against the classifier predicting the class."""
    fired, positive = rules.holds(present, names), predictions == k
    tp = (fired & positive).sum().item()
    return {"precision": tp / max(fired.sum().item(), 1), "recall": tp / max(positive.sum().item(), 1)}
