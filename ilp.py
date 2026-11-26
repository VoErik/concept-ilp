"""Stage 4: learn first-order rules over regions with Popper, for one group of similar classes.

Each image becomes a set of facts over its *attended* regions (the regions the classifier reads
most, see `evaluate.attended_regions`) that hold at least one selected concept::

    region(i12, r12_40).   c507(r12_40).   adjacent(r12_40, r12_41).   above(r12_40, r12_73).

For every class of the group, Popper (Cropper & Morel, 2021) learns a program for ``target(I)``
from the training images the classifier assigns to that class (positives) against the other
images of the group (negatives), e.g.::

    target(I) :- region(I, A), c507(A), region(I, B), c12(B), above(A, B).

The programs are evaluated on test images with a small matcher for this rule language (no
Prolog needed), so the usual metrics and causal tests apply.

Popper is an optional dependency: ``uv sync --extra ilp``; it needs SWI-Prolog >= 9.1.12.
"""

import itertools
import multiprocessing
import warnings
from collections import defaultdict

import torch

from evaluate import attended_concepts, attended_regions

RELATIONS = ("adjacent", "above")


@torch.no_grad()
def causal_concepts(classifier, sae, dataset, indices, preds, classes, candidates, per_class=5, batch_size=64,
                    device=None):
    """Concepts the classifier relies on for each class of a group, measured by removing them.

    For every candidate concept and image, the concept is removed from the image's patch-site
    activations (its SAE contribution subtracted wherever it is on) and the rest of the classifier
    is run. A concept's score for class k is the mean drop of the classifier's probability for k
    over the images it assigns to k (images where the concept is off contribute 0), so it counts
    both how often the concept occurs and how much the classifier depends on it.

    Args:
        classifier (Classifier): The model being explained.
        sae (TopKSAE): Patch-site SAE.
        dataset (Dataset): Training images with the eval transform.
        indices (list[int]): The group's images in ``dataset``.
        preds (torch.Tensor): Classifier predictions for all of ``dataset``.
        classes (list[int]): The group's class indices.
        candidates (list[int]): Concepts to test (e.g. those on in the group's attended regions).
        per_class (int): Concepts selected per class.
        batch_size (int): Images per forward pass.
        device (torch.device, optional): Device; defaults to the classifier's.

    Returns:
        tuple[list[int], dict[int, list[tuple[int, float]]]]: Selected concepts (sorted), and per
        class its selected concepts with their scores.
    """
    device = device or next(classifier.parameters()).device
    drops = torch.zeros(len(indices), len(candidates))
    for start in range(0, len(indices), batch_size):
        ids = indices[start:start + batch_size]
        x = torch.stack([dataset[i][0] for i in ids]).to(device)
        acts, ctx = classifier.split(x, "patch")
        z = sae.encode(acts)
        target = preds[ids].to(device)[:, None]
        p_before = classifier.finish(acts, ctx, "patch").softmax(-1).gather(1, target)[:, 0]
        for j, c in enumerate(candidates):
            edited = acts - z[..., c:c + 1] * sae.dec.weight[:, c]
            p_after = classifier.finish(edited, ctx, "patch").softmax(-1).gather(1, target)[:, 0]
            drops[start:start + len(ids), j] = (p_before - p_after).cpu()
    group_preds = preds[indices]
    selected, scores = set(), {}
    for k in classes:
        own = group_preds == k
        if not own.any():
            continue
        mean = drops[own].mean(0)
        top = mean.topk(min(per_class, len(candidates)))
        scores[k] = [(candidates[j], v) for v, j in zip(top.values.tolist(), top.indices.tolist())]
        selected.update(c for c, _ in scores[k])
    return sorted(selected), scores


def select_concepts(features, preds, classes, per_class=5):
    """Concepts that best tell the classes of a group apart (by frequency, not by the classifier).

    For every class, the concepts whose frequency in the class's images most exceeds their
    frequency in the group's other images.

    Args:
        features (torch.Tensor): ``[N, n_concepts]`` binary concept features of the group's images.
        preds (torch.Tensor): ``[N]`` classifier predictions (all within ``classes``).
        classes (list[int]): The group's class indices.
        per_class (int): Concepts selected per class.

    Returns:
        list[int]: Selected concept indices (union over classes, sorted).
    """
    selected = set()
    for k in classes:
        own, rest = features[preds == k], features[preds != k]
        if len(own) and len(rest):
            gain = own.float().mean(0) - rest.float().mean(0)
            selected.update(gain.topk(per_class).indices.tolist())
    return sorted(selected)


def image_regions(out, concepts, indices=None):
    """Per image, its attended regions holding selected concepts: ``{region: set(concepts)}``.

    Args:
        out (dict): Patch-site `evaluate.encode_dataset` output.
        concepts (list[int]): Selected concept indices.
        indices (Iterable[int], optional): Images to describe (default: all).

    Returns:
        dict[int, dict[int, set[int]]]: Per image index, its regions and their concepts.
    """
    keep = torch.zeros(out["concepts"].shape[1], dtype=torch.bool)
    keep[concepts] = True
    indices = list(range(len(out["patch_idx"]))) if indices is None else list(indices)
    sub = {key: out[key][indices] for key in ("patch_idx", "patch_val", "attention")}
    on = (sub["patch_val"] > 0) & keep[sub["patch_idx"].long()] & attended_regions(sub)[..., None]  # [n, R, k]
    result = {}
    for n, i in enumerate(indices):
        regions = defaultdict(set)
        for r, slot in on[n].nonzero().tolist():
            regions[r].add(int(sub["patch_idx"][n, r, slot]))
        result[i] = dict(regions)
    return result


def relation(name, r1, r2, cols):
    """Whether region ``r1`` stands in relation ``name`` (``"adjacent"`` / ``"above"``) to ``r2``."""
    (y1, x1), (y2, x2) = divmod(r1, cols), divmod(r2, cols)
    if name == "adjacent":
        return max(abs(y1 - y2), abs(x1 - x2)) == 1
    return y1 < y2  # above


def write_task(path, regions, pos, neg, concepts, cols, relations=RELATIONS):
    """Write a Popper task (``bk.pl``, ``exs.pl``, ``bias.pl``) for one class.

    Args:
        path (Path): Task folder.
        regions (dict[str, dict[int, set[int]]]): Per example name (a Prolog atom such as ``i12``
            or ``a345``) its regions and their concepts, see `image_regions`.
        pos (list[str]): Names of the positive examples.
        neg (list[str]): Names of the negative examples.
        concepts (list[int]): Selected concepts; each becomes a unary predicate ``c<index>/1``.
        cols (int): Columns of the region grid.
        relations (Sequence[str]): Region relations to provide.
    """
    path.mkdir(parents=True, exist_ok=True)
    facts = defaultdict(list)
    for i in pos + neg:
        for r, cs in regions[i].items():
            facts["region"].append(f"region({i},{i}_r{r}).")
            for c in cs:
                facts[f"c{c}"].append(f"c{c}({i}_r{r}).")
        for r1, r2 in itertools.permutations(regions[i], 2):
            for name in relations:
                if relation(name, r1, r2, cols):
                    facts[name].append(f"{name}({i}_r{r1},{i}_r{r2}).")
    # only predicates with facts are declared (unused ones could not occur in a rule anyway), so
    # the file is plain facts that both Prolog and clingo (which Popper also uses) can read
    lines = [fact for name in sorted(facts) for fact in facts[name]]
    (path / "bk.pl").write_text("\n".join(lines) + "\n")
    (path / "exs.pl").write_text("\n".join([f"pos(target({i}))." for i in pos] + [f"neg(target({i}))." for i in neg]) + "\n")
    bias = ["head_pred(target,1).", "body_pred(region,2).", "type(target,(image,)).", "type(region,(image,reg)).",
            "direction(target,(in,)).", "direction(region,(in,out))."]
    for c in concepts:
        if facts[f"c{c}"]:
            bias += [f"body_pred(c{c},1).", f"type(c{c},(reg,)).", f"direction(c{c},(in,))."]
    for name in relations:
        if facts[name]:
            bias += [f"body_pred({name},2).", f"type({name},(reg,reg)).", f"direction({name},(in,in))."]
    (path / "bias.pl").write_text("\n".join(bias) + "\n")


def _popper_worker(path, timeout, max_vars, max_body, max_rules):
    """Run Popper in the current process and return its program as plain tuples."""
    warnings.filterwarnings("ignore")  # Popper imports the deprecated pkg_resources
    from popper.loop import learn_solution
    from popper.util import Settings

    settings = Settings(kbpath=path, timeout=timeout, quiet=True, noisy=True, show_stats=False,
                        max_vars=max_vars, max_body=max_body, max_rules=max_rules)
    prog, _, _ = learn_solution(settings)
    return [sorted((lit.predicate, tuple(lit.arguments)) for lit in body) for _, body in (prog or [])]


def run_popper(path, timeout=120, max_vars=5, max_body=6, max_rules=2):
    """Run Popper (noisy mode) on a task folder, in a fresh process.

    Popper keeps Prolog state between calls in one process (the background knowledge of earlier
    tasks stays loaded), so every task runs in its own process.

    Args:
        path (Path): Folder written by `write_task`.
        timeout (int): Seconds Popper may search.
        max_vars (int): Maximum variables per clause (the image plus regions).
        max_body (int): Maximum body literals per clause.
        max_rules (int): Maximum clauses in the program.

    Returns:
        list[list[tuple[str, tuple[int, ...]]]]: The program's clauses, each a list of body
        literals ``(predicate, variables)``; variable 0 is the image. Empty if nothing was found.
    """
    with multiprocessing.get_context("spawn").Pool(1) as pool:
        return pool.apply(_popper_worker, (str(path), timeout, max_vars, max_body, max_rules))


def clause_holds(clause, regions, cols):
    """Whether a clause body holds for an image (backtracking over its regions).

    Args:
        clause (list[tuple[str, tuple[int, ...]]]): Body literals from `run_popper`.
        regions (dict[int, set[int]]): The image's regions and their concepts (`image_regions`).
        cols (int): Columns of the region grid.

    Returns:
        bool: True if some assignment of regions to the clause's variables satisfies the body.
    """
    required, binary, variables = defaultdict(set), [], set()
    for pred, args in clause:
        if pred == "region":
            variables.add(args[1])
        elif len(args) == 1:
            required[args[0]].add(int(pred[1:]))
            variables.add(args[0])
        else:
            binary.append((pred, *args))
            variables.update(args)
    domains = {v: [r for r, cs in regions.items() if required[v] <= cs] for v in variables}
    order = sorted(variables, key=lambda v: len(domains[v]))

    def search(assignment, depth):
        """Assign regions to the variables from ``order[depth]`` on; True if all relations hold."""
        if depth == len(order):
            return True
        v = order[depth]
        for r in domains[v]:
            assignment[v] = r
            if all(relation(p, assignment[a], assignment[b], cols) for p, a, b in binary
                   if a in assignment and b in assignment) and search(assignment, depth + 1):
                return True
            del assignment[v]
        return False

    return search({}, 0)


def program_fires(program, regions, cols):
    """Index of the first clause of ``program`` that holds for an image, or None."""
    return next((j for j, clause in enumerate(program) if clause_holds(clause, regions, cols)), None)


def format_program(program, head):
    """Prolog text of a program with head ``head(I)`` and readable variable names."""
    names = "IABCDEFGH"
    lines = []
    for clause in program:
        body = ", ".join(f"{p}({', '.join(names[a] for a in args)})" for p, args in clause)
        lines.append(f"{head}({names[0]}) :- {body}.")
    return lines


def group_features(out, concepts):
    """``[N, len(concepts)]`` binary: selected concept on in an attended region (for the baseline)."""
    return attended_concepts(out)[:, concepts]
