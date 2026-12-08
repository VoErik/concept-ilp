"""Stage 3: learn first-order rules over regions with Popper, for a group of classes.

Each image becomes a set of facts over its *attended* regions (the regions the classifier reads
most, see `evaluate.attended_regions`) that hold at least one selected concept::

    region(i12, i12_r40).   c507(i12_r40).   adjacent(i12_r40, i12_r41).   above(i12_r40, i12_r73).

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
from pathlib import Path

import torch

from evaluate import attended_concepts, attended_regions

RELATIONS = ("adjacent", "above")  # used by default
BINARY = ("adjacent", "above", "left")  # relations between two regions
UNARY = ("left_half", "right_half")  # where a region lies in the image


@torch.no_grad()
def causal_concepts(classifier, sae, dataset, indices, preds, classes, candidates, per_class=5, batch_size=64,
                    device=None):
    """Concepts the classifier relies on for each class of a group, selected jointly by removing them.

    Removing a concept means subtracting its SAE contribution from the concept-site activations
    wherever it is on, then running the rest of the classifier. Per class k, concepts are chosen
    greedily: each step adds the candidate whose removal, together with the concepts chosen so far,
    lowers the classifier's probability for k the most (mean over the images it assigns to k).
    Choosing jointly finds concepts that only matter together, e.g. when the classifier has
    redundant evidence and removing a single concept is compensated by others.

    Args:
        classifier (Classifier): The model being explained.
        sae (SparseAutoencoder): The SAE that defines the concepts.
        dataset (data.EvalView): Training images with the eval transform.
        indices (list[int]): The group's images in ``dataset``.
        preds (torch.Tensor): Classifier predictions for all of ``dataset``.
        classes (list[int]): The group's class indices.
        candidates (list[int]): Concepts to choose from (e.g. those on in the group's attended regions).
        per_class (int): Concepts selected per class.
        batch_size (int): Images per forward pass.
        device (torch.device, optional): Device; defaults to the classifier's.

    Returns:
        tuple[list[int], dict[int, list[tuple[int, float]]]]: Selected concepts (sorted), and per
        class its concepts in the order chosen, each with the cumulative probability drop after
        removing it together with the ones before.
    """
    device = device or next(classifier.parameters()).device
    cand_idx = torch.tensor(candidates, device=device)
    cand_weights = sae.W_dec[cand_idx].T  # [D, C]: the candidates' decoder directions
    selected, scores = set(), {}
    for k in classes:
        own = [i for i in indices if preds[i] == k]
        if not own:
            continue
        chunks = []
        active_any = torch.zeros(len(candidates), dtype=torch.bool, device=device)
        for start in range(0, len(own), batch_size):
            ids = own[start:start + batch_size]
            acts, ctx = classifier.split(torch.stack([dataset[i][0] for i in ids]).to(device))
            z_cand = sae.encode(acts)[..., cand_idx].half()
            active_any |= (z_cand > 0).any(dim=(0, 1))
            p_before = classifier.finish(acts, ctx).softmax(-1)[:, k]
            chunks.append(dict(acts=acts, ctx=ctx, z=z_cand, p_before=p_before, removed=torch.zeros_like(acts)))
        active_pos = active_any.nonzero().flatten().tolist()
        chosen, chosen_pos = [], set()
        for _ in range(min(per_class, len(active_pos))):
            bases = [ch["acts"] - ch["removed"] for ch in chunks]
            best_pos, best_drop = None, float("-inf")
            for pos in active_pos:
                if pos in chosen_pos:
                    continue
                w = cand_weights[:, pos]
                drops = []
                for ch, base in zip(chunks, bases):
                    edited = base - ch["z"][..., pos:pos + 1].float() * w
                    drops.append(ch["p_before"] - classifier.finish(edited, ch["ctx"]).softmax(-1)[:, k])
                all_drops = torch.cat(drops)
                top_n = max(1, int(0.2 * len(all_drops)))
                drop_val = all_drops.topk(top_n).values.mean().item()
                if drop_val > best_drop:
                    best_pos, best_drop = pos, drop_val
            chosen_pos.add(best_pos)
            chosen.append((candidates[best_pos], best_drop))
            w = cand_weights[:, best_pos]
            for ch in chunks:
                ch["removed"] += ch["z"][..., best_pos:best_pos + 1].float() * w
        scores[k] = chosen
        selected.update(c for c, _ in chosen)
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
        out (dict): `evaluate.encode_dataset` output.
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
    """Whether region ``r1`` stands in relation ``name`` to ``r2``.

    ``adjacent``: neighboring cells (8-neighborhood); ``above``: a higher row; ``left``: a column
    further left. In CLEVR scenes, "above" also means "behind" (further from the camera).
    """
    if name == "neq":
        return r1 != r2
    (y1, x1), (y2, x2) = divmod(r1, cols), divmod(r2, cols)
    if name == "adjacent":
        return max(abs(y1 - y2), abs(x1 - x2)) == 1
    return y1 < y2 if name == "above" else x1 < x2  # above / left


def position(name, r, cols):
    """Whether region ``r`` lies in the image half ``name`` (``left_half`` / ``right_half``).

    The middle column of an odd-width grid is in neither half.
    """
    center = r % cols + 0.5
    return center < cols / 2 if name == "left_half" else center > cols / 2


def write_task(path, regions, pos, neg, concepts, cols, relations=RELATIONS):
    """Write a Popper task (``bk.pl``, ``exs.pl``, ``bias.pl``) for one class."""
    path.mkdir(parents=True, exist_ok=True)
    facts = defaultdict(list)
    for i in pos + neg:
        present = set()
        for r, cs in regions[i].items():
            facts["region"].append(f"region({i},{i}_r{r}).")
            present.update(cs)
            for c in cs:
                facts[f"c{c}"].append(f"c{c}({i}_r{r}).")
            for name in relations:
                if name in UNARY and position(name, r, cols):
                    facts[name].append(f"{name}({i}_r{r}).")
        for c in concepts:
            if c not in present:
                facts[f"absent_c{c}"].append(f"absent_c{c}({i}).")
        for r1, r2 in itertools.permutations(regions[i], 2):
            for name in relations:
                if name in BINARY and relation(name, r1, r2, cols):
                    facts[name].append(f"{name}({i}_r{r1},{i}_r{r2}).")

    lines = ["neq(A, B) :- A \\= B."] + [fact for name in sorted(facts) for fact in facts[name]]
    (path / "bk.pl").write_text("\n".join(lines) + "\n")
    (path / "exs.pl").write_text("\n".join([f"pos(target({i}))." for i in pos] + [f"neg(target({i}))." for i in neg]) + "\n")

    bias = [
        "head_pred(target,1).", "body_pred(region,2).",
        "type(target,(image,)).", "type(region,(image,reg)).",
        "direction(target,(in,)).", "direction(region,(in,out)).",
        "body_pred(neq,2).", "type(neq,(reg,reg)).", "direction(neq,(in,in)).",
        ":- body_literal(R,neq,2,(A,A)).",
        ":- body_literal(R,neq,2,(A,B)), body_literal(R,neq,2,(B,A)).",
    ]

    pos_set = set(pos)
    pos_counts = {c: sum(1 for i in pos_set if any(c in cs for cs in regions[i].values())) for c in concepts}
    min_pos = max(1, int(0.1 * len(pos)))
    for c in concepts:
        if facts[f"c{c}"] and pos_counts[c] >= min_pos:
            bias += [f"body_pred(c{c},1).", f"type(c{c},(reg,)).", f"direction(c{c},(in,))."]
        if facts[f"absent_c{c}"] and (len(pos) - pos_counts[c]) >= min_pos:
            bias += [f"body_pred(absent_c{c},1).", f"type(absent_c{c},(image,)).", f"direction(absent_c{c},(in,))."]

    for name in relations:
        if facts[name] and name in UNARY:
            bias += [f"body_pred({name},1).", f"type({name},(reg,)).", f"direction({name},(in,))."]
        elif facts[name]:
            bias += [f"body_pred({name},2).", f"type({name},(reg,reg)).", f"direction({name},(in,in))."]

    # Prune impossible / symmetric hypotheses in Popper's ASP generator
    for name in ("above", "left"):
        if facts[name]:
            bias += [
                f":- body_literal(R,{name},2,(A,A)).",
                f":- body_literal(R,{name},2,(A,B)), body_literal(R,{name},2,(B,A)).",
            ]
    if facts["adjacent"]:
        bias += [
            ":- body_literal(R,adjacent,2,(A,A)).",
            ":- body_literal(R,adjacent,2,(A,B)), body_literal(R,adjacent,2,(B,A)).",
        ]
    if facts["left_half"] and facts["right_half"]:
        bias.append(":- body_literal(R,left_half,1,(A,)), body_literal(R,right_half,1,(A,)).")

    (path / "bias.pl").write_text("\n".join(bias) + "\n")
    return len(lines)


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
    tasks stays loaded), so every task runs in its own process. Popper 4.x sometimes fails an
    internal assertion in its noisy-mode pruning; then the search is retried with fewer variables
    and literals (which changes its search path), and if that fails too, the class gets an empty
    program (it never fires).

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
    attempts = list(dict.fromkeys([(max_vars, max_body), (max_vars - 1, max_body - 1), (3, 4)]))
    for i, (n_vars, n_body) in enumerate(attempts):
        try:
            with multiprocessing.get_context("spawn").Pool(1) as pool:
                return pool.apply(_popper_worker, (str(path), timeout, n_vars, n_body, max_rules))
        except AssertionError:
            retry = f"retrying with max_vars={attempts[i + 1][0]}, max_body={attempts[i + 1][1]}" \
                if i + 1 < len(attempts) else "giving up (empty program)"
            print(f"  Popper failed an internal assertion on {Path(path).name}; {retry}")
    return []


def variable_regions(clause, regions, cols):
    concepts, positions, variables = defaultdict(set), defaultdict(set), set()
    for pred, args in clause:
        if pred.startswith("absent_c"):
            continue  # image-level predicate, checked in clause_assignment
        if pred == "region":
            variables.add(args[1])
        elif pred in UNARY:
            positions[args[0]].add(pred)
        elif len(args) == 1:
            concepts[args[0]].add(int(pred[1:]))
        variables.update(args if pred != "region" else ())
    return {v: [r for r, cs in regions.items()
                if concepts[v] <= cs and all(position(p, r, cols) for p in positions[v])] for v in variables}


def clause_assignment(clause, regions, cols):
    """An assignment of regions to a clause's variables that satisfies its body (backtracking).

    Args:
        clause (list[tuple[str, tuple[int, ...]]]): Body literals from `run_popper`.
        regions (dict[int, set[int]]): The image's regions and their concepts (`image_regions`).
        cols (int): Columns of the region grid.

    Returns:
        dict[int, int] | None: Region per region variable (variable index as in the clause), or
        None if the body does not hold for the image.
    """
    present = {c for cs in regions.values() for c in cs}
    if any(int(pred[8:]) in present for pred, _ in clause if pred.startswith("absent_c")):
        return None
    domains = variable_regions(clause, regions, cols)
    binary = [(pred, *args) for pred, args in clause if len(args) == 2 and pred != "region"]
    order = sorted(domains, key=lambda v: len(domains[v]))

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

    assignment = {}
    return assignment if search(assignment, 0) else None


def program_fires(program, regions, cols):
    """Index of the first clause of ``program`` that holds for an image, or None."""
    return next((j for j, clause in enumerate(program) if clause_assignment(clause, regions, cols) is not None), None)


def decide(programs, precision, regions, cols, recall=None):
    firing = {k: j for k, program in programs.items() if (j := program_fires(program, regions, cols)) is not None}
    if not firing:
        return None
    score = (lambda k: (precision[k], recall[k])) if recall is not None else precision.get
    k = max(firing, key=score)
    return k, firing[k], len(firing)


def program_concepts(programs):
    """``{class: [concepts]}`` used by ILP programs (concept predicates are named ``c<index>``)."""
    return {k: sorted({int(p[1:]) for clause in program for p, _ in clause if p.startswith("c") and p[1:].isdigit()})
            for k, program in programs.items()}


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
