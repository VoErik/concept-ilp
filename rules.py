import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import torch

from concepts import ablate_concepts, group_ablation

LITERAL = re.compile(r"(\w+)\(([^()]*)\)")
TIMESTAMP = re.compile(r"^\s*\d+(\.\d+)?s\s+")


def class_families(mean_use, top=8):
    """Per class its ``top`` most used concepts with positive use, ``{class: [concept, ...]}``.

    Args:
        mean_use (torch.Tensor): ``[classes, n_concepts]`` (`concepts.class_use`; NaN for classes
            never predicted, which get no family).
        top (int): Concepts per class.
    """
    return {k: [c for c in row.nan_to_num(float("-inf")).argsort(descending=True).tolist() if row[c] > 0][:top]
            for k, row in enumerate(mean_use) if not row.isnan().all()}


def strength_reference(out, q=0.99):
    """Per concept a reference activation: the ``q`` quantile of its strongest-patch activation over
    the images where it is on (`concepts.encode_dataset` output), ``[n_concepts]`` (0 for dead ones)."""
    strength = out["strength"].float()
    reference = torch.zeros(strength.shape[1])
    for c in range(strength.shape[1]):
        on = strength[:, c][strength[:, c] > 0]
        if len(on):
            reference[c] = on.quantile(q)
    return reference


def presence(out, concepts, reference, threshold=0.5):
    """Which concepts are present in which images: strongest-patch activation at least ``threshold``
    times the concept's reference (`strength_reference`), ``[N, len(concepts)]`` bool."""
    index = torch.as_tensor(list(concepts), dtype=torch.long)
    return out["strength"].float()[:, index] >= threshold * reference[index].clamp(min=1e-12)


def predicate(concept):
    """Prolog name of a concept's predicate."""
    return f"c{concept}"


def concept_of(name):
    """Concept index of a concept predicate name, None for other predicates."""
    match = re.fullmatch(r"c(\d+)", name)
    return int(match.group(1)) if match else None


def head_name(k):
    """Prolog name of class ``k``'s predicate."""
    return f"class{k}"


def write_task(folder, present, concepts, positive, k, max_body=3, max_clauses=4, invention=False,
               max_examples=None, seed=0):
    """Write a Popper task (``exs.pl``, ``bk.pl``, ``bias.pl``) for one class against the rest.

    Every image is a constant ``i<index>``; a concept is a unary predicate (`predicate`) true of the
    images it is present in; the head is `head_name` of the class. Rules have one variable, the image.

    Args:
        folder (str | Path): Task folder (created).
        present (torch.Tensor): ``[N, len(concepts)]`` bool (`presence`).
        concepts (Sequence[int]): The concepts, the columns of ``present``.
        positive (torch.Tensor): ``[N]`` bool, the positive examples (e.g. predicted as the class).
        k (int): The class.
        max_body (int): Body literals per rule.
        max_clauses (int): Rules in a program.
        invention (bool): Allow predicate invention (an invented predicate is a disjunction of
            concepts, i.e. a group).
        max_examples (int, optional): Use a random subset of this many images.
        seed (int): Seed of the subset.

    Returns:
        torch.Tensor: Indices of the images used.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    images = torch.arange(len(positive))
    if max_examples is not None and len(images) > max_examples:
        images = images[torch.randperm(len(images), generator=torch.Generator().manual_seed(seed))[:max_examples]]
        images = images.sort().values
    head = head_name(k)
    (folder / "exs.pl").write_text("".join(f"{'pos' if positive[i] else 'neg'}({head}(i{i})).\n"
                                           for i in images.tolist()))
    names = [predicate(c) for c in concepts]
    facts = [f":- dynamic {name}/1.\n" for name in names]
    for j, name in enumerate(names):
        facts += [f"{name}(i{i}).\n" for i in images[present[images, j]].tolist()]
    (folder / "bk.pl").write_text("".join(facts))
    bias = ["max_vars(1).", f"max_body({max_body}).", f"max_clauses({max_clauses}).",
            *(["enable_pi."] if invention else []), f"head_pred({head},1).", f"type({head},(image,))."]
    bias += [line for name in names for line in (f"body_pred({name},1).", f"type({name},(image,)).")]
    (folder / "bias.pl").write_text("\n".join(bias) + "\n")
    return images


@dataclass
class Rules:
    """A program Popper learned for one class: rules over unary concept predicates and, with
    predicate invention, invented predicates.

    Attributes:
        k (int): The class.
        clauses (list[tuple[str, tuple[str, ...]]]): ``(head, body predicates)`` per rule.
        score (dict): Popper's training score (``tp``, ``fn``, ``tn``, ``fp``, ``size``).
        log (str): Popper's output.
    """

    k: int
    clauses: list = field(default_factory=list)
    score: dict = field(default_factory=dict)
    log: str = ""

    @property
    def head(self):
        return head_name(self.k)

    @property
    def found(self):
        """Whether Popper found a program."""
        return bool(self.clauses)

    def rules(self, name=None):
        """The rules defining ``name`` (default: the class)."""
        name = name or self.head
        return [body for head, body in self.clauses if head == name]

    def concepts(self, name):
        """The concepts a predicate stands for: itself for a concept, the union over an invented
        predicate's rules otherwise (its members, if it is a disjunction of concepts)."""
        concept = concept_of(name)
        if concept is not None:
            return [concept]
        return sorted({c for body in self.rules(name) for p in body for c in self.concepts(p)})

    def alternatives(self, name=None):
        """Families of alternatives among the rules of a predicate (default: the class): literals that
        complete the same other literals, e.g. ``c4, c1`` / ``c4, c2`` / ``c4, c3`` give
        ``((c4,), [c1, c2, c3])``. Like an invented predicate, a family is a disjunction.

        Returns:
            list[tuple[tuple[str, ...], list[str]]]: ``(shared literals, alternatives)``, two or more
            alternatives each.
        """
        families = {}
        for body in self.rules(name):
            for literal in body:
                rest = tuple(sorted(p for p in body if p != literal))
                families.setdefault(rest, set()).add(literal)
        return [(rest, sorted(members)) for rest, members in families.items() if len(members) > 1]

    def holds(self, facts, name=None):
        """Where a predicate (default: the class) holds, ``[N]`` bool.

        Args:
            facts (dict[int, torch.Tensor]): Per concept ``[N]`` bool presence.
            name (str, optional): Predicate.
        """
        name = name or self.head
        concept = concept_of(name)
        if concept is not None:
            return facts[concept]
        n = len(next(iter(facts.values())))
        result = torch.zeros(n, dtype=torch.bool)
        for body in self.rules(name):
            covered = torch.ones(n, dtype=torch.bool)
            for p in body:
                covered &= self.holds(facts, p)
            result |= covered
        return result

    def __str__(self):
        order = [self.head] + sorted({h for h, _ in self.clauses} - {self.head})
        lines = [f"{h}(A) :- {', '.join(f'{p}(A)' for p in body)}." for name in order for h, body in self.clauses
                 if h == name]
        return "\n".join(lines) if lines else f"{self.head}: no solution"


def parse_solution(text, k):
    """`Rules` from Popper's output (the program after ``SOLUTION``; empty if there is none)."""
    lines = [TIMESTAMP.sub("", line).strip() for line in text.splitlines()]
    if "*" * 10 + " SOLUTION " + "*" * 10 not in lines:
        return Rules(k, log=text)
    start = lines.index("*" * 10 + " SOLUTION " + "*" * 10) + 1
    score = {key.lower(): float(value) for key, value in re.findall(r"(\w+):([\d.]+)", lines[start])}
    clauses = []
    for line in lines[start + 1:]:
        if line.startswith("*"):
            break
        head, _, body = line.rstrip(".").partition(":-")
        (name, args), = LITERAL.findall(head)
        literals = LITERAL.findall(body)
        if len({a.strip() for _, a in literals} | {args.strip()}) > 1 or "," in args:
            raise ValueError(f"only rules over one variable are supported: {line}")
        clauses.append((name, tuple(p for p, _ in literals)))
    return Rules(k, clauses, score, text)


POPPER_MAIN = ("from popper.util import Settings, print_prog_score\nfrom popper.loop import popper\n"
               "settings = Settings.from_args()\nprog, score = popper(settings)\n"
               "print_prog_score(prog, score, settings, settings.noisy) if prog else print('NO SOLUTION')")


def popper_command(popper=None):
    """The command that starts Popper (the task folder and options are appended): ``popper`` if
    given, else the ``popper`` package of this Python environment (a dependency of this project)."""
    return list(popper) if popper is not None else [sys.executable, "-c", POPPER_MAIN]


def run_popper(folder, k, popper=None, noisy=True, timeout=600):
    """Run Popper on a task folder in a subprocess and parse its program.

    Args:
        folder (str | Path): Task folder (`write_task`); Popper's output is saved as ``popper.log``.
        k (int): The class.
        popper (Sequence[str], optional): Command that starts Popper (see `popper_command`).
        noisy (bool): Learn from noisy examples (minimum description length).
        timeout (float): Popper's time limit in seconds (it then returns its best program).

    Returns:
        Rules: The program (``found`` is False if Popper found none).
    """
    folder = Path(folder).resolve()
    args = [*popper_command(popper), str(folder), "--timeout", str(timeout), *(["--noisy"] if noisy else [])]
    result = subprocess.run(args, capture_output=True, text=True, timeout=timeout + 300)
    log = result.stdout + result.stderr
    (folder / "popper.log").write_text(log)
    if result.returncode != 0:
        raise RuntimeError(f"Popper failed ({result.returncode}), see {folder / 'popper.log'}:\n{log[-2000:]}")
    return parse_solution(log, k)


def learn_rules(folder, present, concepts, predictions, k, popper=None, noisy=True, timeout=600, **task):
    """Learn rules for class ``k`` from a classifier's predictions: `write_task` and `run_popper`.

    Args:
        folder (str | Path): Task folder.
        present (torch.Tensor): ``[N, len(concepts)]`` bool (`presence`).
        concepts (Sequence[int]): The concepts.
        predictions (torch.Tensor): ``[N]`` predicted classes (the positive examples are those of ``k``).
        k (int): The class.
        popper, noisy, timeout: See `run_popper`.
        **task: More `write_task` options (``max_body``, ``max_clauses``, ``invention``, ``max_examples``).

    Returns:
        Rules: The program.
    """
    write_task(folder, present, concepts, predictions == k, k, **task)
    return run_popper(folder, k, popper, noisy, timeout)


def learn_rule_sets(folder, present, concepts, predictions, classes, popper=None, noisy=True, timeout=600,
                    parallel=True, **task):
    """`learn_rules` for several classes, each in ``folder/class<k>``; with ``parallel`` the Popper
    runs are concurrent.

    Returns:
        dict[int, Rules]: Rules per class.
    """
    def learn(k):
        return learn_rules(Path(folder) / head_name(k), present, concepts, predictions, k, popper, noisy, timeout,
                           **task)

    classes = list(classes)
    if not parallel:
        return {k: learn(k) for k in classes}
    with ThreadPoolExecutor(len(classes)) as pool:
        return dict(zip(classes, pool.map(learn, classes)))


@torch.no_grad()
def interventions(model, sae, images, layer, present, concepts, indices, values=None, batch_size=64):
    """The classifier's predictions with one concept removed: for every image of ``indices`` and every
    concept present in it, the prediction with that concept removed from all patches
    (`concepts.ablate_concepts`).

    Args:
        model (toolbox.torch.VisionModel): The classifier.
        sae (toolbox.torch.SparseAutoencoder): Trained SAE.
        images (callable): Maps a list of image indices to ``[n, 3, H, W]`` normalized images (e.g.
            ``lambda idx: data.images("train", idx)``).
        layer (str): The concept site.
        present (torch.Tensor): ``[N, len(concepts)]`` bool (`presence`) on the split of ``images``.
        concepts (Sequence[int]): The concepts, the columns of ``present``.
        indices (Sequence[int]): Images to intervene on.
        values (torch.Tensor, optional): ``[n_concepts]`` activations to set the concept to instead
            of 0 (e.g. its mean, see `concepts.mean_activations`).
        batch_size (int): Images per forward pass.

    Returns:
        dict: Per intervention ``image`` (index in the split), ``concept`` (column of ``present``)
        and ``prediction`` (class), each ``[M]``.
    """
    indices = torch.as_tensor(list(indices), dtype=torch.long)
    image, column, prediction = [], [], []
    for start in range(0, len(indices), batch_size):
        batch = indices[start:start + batch_size]
        x = images(batch.tolist())
        for j, c in enumerate(concepts):
            on = present[batch, j]
            if not on.any():
                continue
            probs = ablate_concepts(model, sae, x[on], layer, [c], values)
            image.append(batch[on])
            column.append(torch.full((int(on.sum()),), j))
            prediction.append(probs.argmax(-1).cpu())
    empty = torch.zeros(0, dtype=torch.long)
    return {"image": torch.cat(image) if image else empty, "concept": torch.cat(column) if column else empty,
            "prediction": torch.cat(prediction) if prediction else empty}


def with_interventions(present, predictions, indices, inter):
    """Examples for Popper from images and interventions on them: the images of ``indices`` as they
    are, then one example per intervention, with the removed concept absent and the classifier's
    prediction after removing it.

    Args:
        present (torch.Tensor): ``[N, C]`` bool presence on the split.
        predictions (torch.Tensor): ``[N]`` predicted classes.
        indices (Sequence[int]): The images.
        inter (dict): `interventions` output on these images.

    Returns:
        tuple: ``(present [M, C], predictions [M], intervened [M] bool)``.
    """
    indices = torch.as_tensor(list(indices), dtype=torch.long)
    edited = present[inter["image"]].clone()
    edited[torch.arange(len(edited)), inter["concept"]] = False
    return (torch.cat([present[indices], edited]), torch.cat([predictions[indices], inter["prediction"]]),
            torch.cat([torch.zeros(len(indices), dtype=torch.bool), torch.ones(len(edited), dtype=torch.bool)]))


def necessity(inter, predictions, concepts, n_classes):
    """Per concept and class, how often removing the concept changes a prediction of that class:
    ``[len(concepts), classes]`` share (NaN where it was never removed from such an image).

    Args:
        inter (dict): `interventions` output.
        predictions (torch.Tensor): ``[N]`` predicted classes of the unedited images.
        concepts (Sequence[int]): The concepts.
        n_classes (int): Number of classes.
    """
    before = predictions[inter["image"]]
    changed = (inter["prediction"] != before).float()
    result = torch.full((len(concepts), n_classes), float("nan"))
    for j in range(len(concepts)):
        for k in range(n_classes):
            mask = (inter["concept"] == j) & (before == k)
            if mask.any():
                result[j, k] = changed[mask].mean()
    return result


def facts_of(present, concepts):
    """``{concept: [N] bool}`` from a `presence` matrix."""
    return {c: present[:, j] for j, c in enumerate(concepts)}


def fidelity(rules, facts, predictions):
    """How well a class's rules agree with the classifier's predictions.

    Returns:
        dict: ``tp``, ``fp``, ``fn``, ``tn`` (the rules firing versus the class being predicted),
        ``precision``, ``recall`` and ``accuracy``.
    """
    fired, positive = rules.holds(facts), predictions == rules.k
    tp, fp = (fired & positive).sum().item(), (fired & ~positive).sum().item()
    fn, tn = (~fired & positive).sum().item(), (~fired & ~positive).sum().item()
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": tp / max(tp + fp, 1),
            "recall": tp / max(tp + fn, 1), "accuracy": (tp + tn) / max(len(positive), 1)}


def agreement(rule_sets, facts, predictions, labels=None):
    """All classes' rules together versus the classifier: images where exactly one class's rules
    fire and it is the predicted class, where several fire, and where none does.

    Args:
        rule_sets (dict[int, Rules]): Rules per class.
        facts (dict[int, torch.Tensor]): Per concept ``[N]`` bool presence.
        predictions (torch.Tensor): ``[N]`` predicted classes.
        labels (torch.Tensor, optional): ``[N]`` true classes, to compare the rules' accuracy with
            the classifier's.

    Returns:
        dict: ``agree`` (share of images with exactly the predicted class firing), ``several``,
        ``none``, ``fired`` (``[N, classes]`` bool) and, with labels, ``rules_accuracy`` (only
        the true class fires) and ``classifier_accuracy``.
    """
    n_classes = max(max(rule_sets) + 1, int(predictions.max()) + 1 if len(predictions) else 0,
                    int(labels.max()) + 1 if labels is not None and len(labels) else 0)
    fired = torch.zeros(len(predictions), n_classes, dtype=torch.bool)
    for k, rules in rule_sets.items():
        fired[:, k] = rules.holds(facts)
    count = fired.sum(1)
    single = count == 1
    result = {"agree": (single & fired[torch.arange(len(predictions)), predictions]).float().mean().item(),
              "several": (count > 1).float().mean().item(), "none": (count == 0).float().mean().item(),
              "fired": fired}
    if labels is not None:
        result["rules_accuracy"] = (single & fired[torch.arange(len(labels)), labels]).float().mean().item()
        result["classifier_accuracy"] = (predictions == labels).float().mean().item()
    return result


def causal_check(model, sae, images, layer, rules, facts, predictions, n_images=64, batch_size=32):
    """Test each rule of a class on the classifier: on images the rule covers and the classifier
    predicts as the class, remove the concepts of its body literals alone, in pairs and together
    (`concepts.group_ablation`). Each invented predicate is tested the same way, with its member
    concepts as the groups, and so is each family of alternatives (`Rules.alternatives`), on the
    images covered by any of its rules.

    If the rule is a conjunction the model uses, removing any one literal breaks the prediction; if
    an invented predicate is a group of alternatives, removing one member does not, all members do.

    Args:
        model (toolbox.torch.VisionModel): The classifier.
        sae (toolbox.torch.SparseAutoencoder): Trained SAE.
        images (callable): Maps a list of image indices to ``[n, 3, H, W]`` normalized images (e.g.
            ``lambda idx: data.images("test", idx)``).
        layer (str): The concept site.
        rules (Rules): The class's rules.
        facts (dict[int, torch.Tensor]): Per concept ``[N]`` bool presence on those images.
        predictions (torch.Tensor): ``[N]`` predicted classes.
        n_images (int): Images per test.
        batch_size (int): Images per forward pass.

    Returns:
        list[dict]: Per tested rule ``rule`` (text), ``k`` (the class), ``groups`` (names and concepts), ``images``
        (number) and ``results`` (`concepts.group_ablation` output).
    """
    tests = []
    for head, body in rules.clauses:
        covered = torch.ones(len(predictions), dtype=torch.bool)
        for p in body:
            covered &= rules.holds(facts, p)
        if head != rules.head:
            groups = [(predicate(c), [c]) for c in rules.concepts(head)]
            covered = rules.holds(facts, head)
        else:
            groups = [(p, rules.concepts(p)) for p in body]
        idx = (covered & (predictions == rules.k)).nonzero().flatten()[:n_images].tolist()
        text = f"{head}(A) :- {', '.join(f'{p}(A)' for p in body)}." if head == rules.head else \
            f"{head} = " + " | ".join(name for name, _ in groups)
        if head != rules.head and any(t["rule"] == text for t in tests):
            continue
        results = group_ablation(model, sae, images(idx), layer, [g for _, g in groups], rules.k, batch_size) \
            if idx else []
        tests.append({"rule": text, "k": rules.k, "groups": groups, "images": len(idx), "results": results})
    for rest, members in rules.alternatives():
        covered = torch.zeros(len(predictions), dtype=torch.bool)
        for member in members:
            clause = torch.ones(len(predictions), dtype=torch.bool)
            for p in (*rest, member):
                clause &= rules.holds(facts, p)
            covered |= clause
        idx = (covered & (predictions == rules.k)).nonzero().flatten()[:n_images].tolist()
        groups = [(member, rules.concepts(member)) for member in members]
        text = (f"{', '.join(rest)} with one of " if rest else "one of ") + " | ".join(members)
        results = group_ablation(model, sae, images(idx), layer, [g for _, g in groups], rules.k, batch_size) \
            if idx else []
        tests.append({"rule": text, "k": rules.k, "groups": groups, "images": len(idx), "results": results})
    return tests


def show_check(tests, class_names):
    """Print `causal_check` results: per removal the mean probability of the class and the share of
    images still predicted as it."""
    for test in tests:
        print(f"{test['rule']}  ({test['images']} images)")
        if not test["results"]:
            print("    no covered image is predicted as the class")
            continue
        names = [name for name, _ in test["groups"]]
        for r in test["results"]:
            removed = " + ".join(names[g] for g in r["groups"]) or "nothing"
            print(f"    remove {removed:<40} p({class_names[test['k']]}) {r['probability'][test['k']]:.2f}  "
                  f"still predicted {r['kept']:.0%}")
