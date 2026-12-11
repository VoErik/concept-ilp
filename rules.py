import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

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


@dataclass
class Rules:
    """A program for one class: rules over unary concept predicates of the image.

    Attributes:
        head (str): The class's predicate.
        clauses (list[tuple[str, ...]]): Body predicates per rule.
        score (dict): Popper's training score.
        log (str): Popper's output.
    """

    head: str
    clauses: list = field(default_factory=list)
    score: dict = field(default_factory=dict)
    log: str = ""

    def holds(self, present, names):
        """Where the rules fire, ``[N]`` bool, from a `presence` matrix with columns ``names``."""
        column = {name: j for j, name in enumerate(names)}
        fired = torch.zeros(len(present), dtype=torch.bool)
        for body in self.clauses:
            fired |= present[:, [column[p] for p in body]].all(1)
        return fired

    def __str__(self):
        rules = [f"{self.head}(A) :- {', '.join(f'{p}(A)' for p in body)}." for body in self.clauses]
        return "\n".join(rules) or f"{self.head}: no solution"


def write_task(folder, present, names, positive, head, max_body=3, max_clauses=4):
    """Write a Popper task (``exs.pl``, ``bk.pl``, ``bias.pl``): every image a constant ``i<index>``,
    every concept a unary predicate true of the images it is present in, ``head`` true of the
    ``positive`` images."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "exs.pl").write_text("".join(f"{'pos' if p else 'neg'}({head}(i{i})).\n"
                                           for i, p in enumerate(positive.tolist())))
    facts = [f":- dynamic {name}/1.\n" for name in names]
    facts += [f"{name}(i{i}).\n" for j, name in enumerate(names) for i in present[:, j].nonzero().flatten().tolist()]
    (folder / "bk.pl").write_text("".join(facts))
    bias = ["max_vars(1).", f"max_body({max_body}).", f"max_clauses({max_clauses}).", f"head_pred({head},1).",
            f"type({head},(image,))."]
    bias += [line for name in names for line in (f"body_pred({name},1).", f"type({name},(image,)).")]
    (folder / "bias.pl").write_text("\n".join(bias) + "\n")


def run_popper(folder, head, noisy=True, timeout=600):
    """Run Popper on a task folder in a subprocess (its output in ``popper.log``) and parse its program."""
    folder = Path(folder).resolve()
    args = [sys.executable, "-c", POPPER, str(folder), "--timeout", str(timeout), *(["--noisy"] if noisy else [])]
    result = subprocess.run(args, capture_output=True, text=True, timeout=timeout + 300)
    log = result.stdout + result.stderr
    (folder / "popper.log").write_text(log)
    if result.returncode != 0:
        raise RuntimeError(f"Popper failed ({result.returncode}), see {folder / 'popper.log'}:\n{log[-2000:]}")
    lines = [TIMESTAMP.sub("", line).strip() for line in log.splitlines()]
    if SOLUTION not in lines:
        return Rules(head, log=log)
    start = lines.index(SOLUTION) + 1
    score = {key.lower(): float(value) for key, value in re.findall(r"(\w+):([\d.]+)", lines[start])}
    clauses = []
    for line in lines[start + 1:]:
        if line.startswith("*"):
            break
        clauses.append(tuple(p for p, _ in LITERAL.findall(line.partition(":-")[2])))
    return Rules(head, clauses, score, log)


def learn_rules(folder, present, names, predictions, classes, noisy=True, timeout=600, **task):
    """Learn rules for each class from the classifier's predictions, one Popper run per class
    (concurrent) in ``folder/class<k>``; ``task`` goes to `write_task`. Classes never predicted get
    no rules.

    Returns:
        dict[int, Rules]: Rules per class.
    """
    def learn(k):
        head = f"class{k}"
        if not (predictions == k).any():
            return Rules(head)
        write_task(Path(folder) / head, present, names, predictions == k, head, **task)
        return run_popper(Path(folder) / head, head, noisy, timeout)

    classes = list(classes)
    with ThreadPoolExecutor(len(classes)) as pool:
        return dict(zip(classes, pool.map(learn, classes)))


def fidelity(rules, present, names, predictions, k):
    """Precision and recall of a class's rules against the classifier predicting the class."""
    fired, positive = rules.holds(present, names), predictions == k
    tp = (fired & positive).sum().item()
    return {"precision": tp / max(fired.sum().item(), 1), "recall": tp / max(positive.sum().item(), 1)}
