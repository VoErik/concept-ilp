"""Explain a trained classifier with first-order rules over its own concepts, and correct it.

1. ``classifier``: train the model to explain (a timm backbone with a linear head). Any trained
   timm classifier can take its place; nothing later changes its architecture.
2. ``concepts``: train a TopK SAE on the classifier's region activations (the concept site, see
   `model.Classifier`) and store compact concept outputs for the training and test images.
3. ``ilp``: for a group of classes, select the concepts the classifier relies on, learn a program
   per class with Popper over the regions the classifier attends to, and evaluate it: fidelity to
   the classifier, causal tests, the dataset's annotations (CUB parts, CLEVR-Hans rules), and a
   propositional baseline on the same concepts and examples (see `ilp`).
4. ``correct`` (optional): fine-tune the classifier so that it no longer relies on concepts flagged
   in its explanation (by a user, or on CLEVR-Hans by a simulated user who knows the true rules),
   without changing its architecture or its concepts (see `correct`). Writes a new classifier
   and concept run, which the ``ilp`` stage explains again.

Usage::

    uv run main.py classifier --dataset clevr_hans --data-root /path/to/CLEVR-Hans3 --out runs/hans3
    uv run main.py concepts runs/hans3 --out runs/hans3/k8
    uv run main.py ilp runs/hans3/k8
    uv run main.py correct runs/hans3/k8 --oracle --out runs/hans3_fixed     # or --flag 430 138
    uv run main.py ilp runs/hans3_fixed/k8

Each stage reads the previous stage's folder and writes its own: ``classifier.pt``; ``sae.pt``
and ``outputs.pt``; ``ilp_<group>/``; a corrected ``classifier.pt`` with its concept run.
"""

import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import torch.nn.functional as F
from timm.data import resolve_data_config
from torch.utils.data import DataLoader

import clevr  # registers clevr_hans
import correct
import cub  # registers cub200
import ilp
from data import DATASETS, build_dataset, make_loaders, make_transforms
from evaluate import (attended_concepts, class_accuracy, describe_concepts, encode_dataset, fit_rules,
                      intervention_test, pool_regions, rule_metrics)
from model import Classifier, TopKSAE

# dataset modules with their own evaluation of explanations (``evaluate_explanations``)
DATASET_MODULES = {"cub200": cub, "clevr_hans": clevr}


def device():
    """The GPU if available, else the CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------------

def load_classifier(model_dir, dev=None):
    """Load a trained classifier and its data.

    Args:
        model_dir (str | Path): Folder written by the ``classifier`` stage.
        dev (torch.device, optional): Device; defaults to `device`.

    Returns:
        tuple: ``(args, classifier, data)``. ``data`` holds ``dataset`` (its name), ``cfg``
        (normalization ``mean`` / ``std``), ``train_loader`` (training transform, shuffled),
        ``test_loader`` and ``train_eval`` (training images with the eval transform, in a fixed
        order).
    """
    ckpt = torch.load(Path(model_dir) / "classifier.pt", map_location="cpu")
    args = argparse.Namespace(**ckpt["args"])
    classes = args.classes or build_dataset(args.dataset, True, None, args.data_root).classes
    classifier = Classifier(args.backbone, len(classes), args.img_size, pretrained=False)
    classifier.load_state_dict(ckpt["state"])
    return args, classifier.to(dev or device()).eval(), make_data(args, classifier)


def make_data(args, classifier):
    """Loaders for the classifier's dataset with its own transforms (see `load_classifier`)."""
    cfg = resolve_data_config({"input_size": (3, args.img_size, args.img_size)}, model=classifier.net)
    train_tf, eval_tf = make_transforms(args.dataset, cfg)
    train_loader, test_loader = make_loaders(args.dataset, train_tf, eval_tf, args.batch_size, args.num_workers,
                                             args.data_root, args.classes)
    train_eval = build_dataset(args.dataset, True, eval_tf, args.data_root, args.classes)
    return dict(dataset=args.dataset, cfg=cfg, train_loader=train_loader, test_loader=test_loader,
                train_eval=train_eval)


def load_concepts(concept_dir, dev=None):
    """Load a concept run: its classifier, SAE and stored outputs.

    Returns:
        tuple: ``(args, classifier, sae, data, outputs)``; ``args`` are the concept stage's
        settings, ``data`` as in `load_classifier`, ``outputs`` holds ``train`` and ``test``
        (see `evaluate.encode_dataset`).
    """
    concept_dir = Path(concept_dir)
    ckpt = torch.load(concept_dir / "sae.pt", map_location="cpu")
    args = argparse.Namespace(**ckpt["args"])
    _, classifier, data = load_classifier(args.model, dev)
    sae = TopKSAE(classifier.num_features, args.n_concepts, args.k)
    sae.load_state_dict(ckpt["state"])
    outputs = torch.load(concept_dir / "outputs.pt")
    return args, classifier, sae.to(next(classifier.parameters()).device).eval(), data, outputs


def load_ilp(concept_dir, group="all"):
    """Load the ``ilp`` stage's results for a class group.

    Returns:
        tuple[dict, dict]: The saved programs (``members``, ``concepts``, ``precision`` and
        ``programs`` keyed by class index, each a list of clauses of ``(predicate, args)``
        literals; ``descriptions`` keyed by concept) and the metrics.
    """
    folder = Path(concept_dir) / f"ilp_{group.lower()}"
    saved = json.loads((folder / "programs.json").read_text())
    saved["programs"] = {int(k): [[(p, tuple(a)) for p, a in clause] for clause in program]
                         for k, program in saved["programs"].items()}
    saved["precision"] = {int(k): v for k, v in saved["precision"].items()}
    saved["recall"] = {int(k): v for k, v in saved["recall"].items()}
    saved["descriptions"] = {int(k): v for k, v in saved["descriptions"].items()}
    return saved, json.loads((folder / "metrics.json").read_text())


# --------------------------------------------------------------------------------------------
# Stages
# --------------------------------------------------------------------------------------------

def train_classifier(args):
    """Stage 1: train the classifier's head (and optionally the backbone) and save it."""
    dev = device()
    args.classes = None
    if args.subset:
        if args.dataset != "cub200":
            raise SystemExit("--subset is only supported for cub200")
        args.classes = cub.subset_classes(args.data_root or DATASETS["cub200"].root, args.subset)
        print(f"class subset: {len(args.classes)} classes ({', '.join(args.classes)})")
    n_classes = len(args.classes or build_dataset(args.dataset, True, None, args.data_root).classes)
    classifier = Classifier(args.backbone, n_classes, args.img_size, not args.no_pretrained).to(dev)
    data = make_data(args, classifier)
    head = list(classifier.net.get_classifier().parameters())
    head_ids = {id(p) for p in head}
    groups = [dict(params=head, lr=args.lr)]
    if args.lr_backbone > 0:
        groups.append(dict(params=[p for p in classifier.parameters() if id(p) not in head_ids], lr=args.lr_backbone))
    opt = torch.optim.AdamW(groups, weight_decay=0.0)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for epoch in range(args.epochs):
        classifier.train()
        if args.lr_backbone == 0:
            classifier.net.eval()  # frozen backbone: keep BatchNorm statistics, no dropout
        total = 0.0
        for x, y in data["train_loader"]:
            loss = F.cross_entropy(classifier(x.to(dev)), y.to(dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item() / len(data["train_loader"])
        print(f"epoch {epoch + 1}/{args.epochs} loss {total:.4f}")
        torch.save({"args": vars(args), "state": classifier.state_dict()}, out_dir / "classifier.pt")
    classifier.eval()
    with torch.no_grad():
        correct = sum((classifier(x.to(dev)).argmax(-1).cpu() == y).sum().item() for x, y in data["test_loader"])
    print(f"test accuracy {correct / len(data['test_loader'].dataset):.4f}")


@torch.no_grad()
def cache_activations(classifier, dataset, batch_size, num_workers, dev):
    """Region activations at the concept site for all of ``dataset``, as ``[vectors, D]`` float16."""
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers)
    chunks = []
    for x, _ in loader:
        acts, _ = classifier.split(x.to(dev))
        chunks.append(acts.reshape(-1, acts.shape[-1]).half().cpu())
    return torch.cat(chunks)


def train_concepts(args):
    """Stage 2: train an SAE on the training images' region activations and store the concept outputs."""
    dev = device()
    margs, classifier, data = load_classifier(args.model, dev)
    acts = cache_activations(classifier, data["train_eval"], margs.batch_size, margs.num_workers, dev)
    print(f"cached {len(acts)} activation vectors of dimension {acts.shape[1]}")
    try:
        acts = acts.to(dev)
    except torch.cuda.OutOfMemoryError:
        pass  # fall back to CPU storage
    acts_dev = acts.device

    sae = TopKSAE(classifier.num_features, args.n_concepts, args.k).to(dev)
    opt = torch.optim.Adam(sae.parameters(), lr=args.lr)
    for step in range(1, args.steps + 1):
        x = acts[torch.randint(len(acts), (args.batch_size,), device=acts_dev)].to(dev).float()
        recon, _ = sae(x)
        loss = (recon - x).pow(2).sum() / (x - x.mean(0)).pow(2).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        sae.remove_parallel_grads()
        opt.step()
        sae.normalize_decoder()
        if step % 1000 == 0 or step == args.steps:
            print(f"step {step}/{args.steps} sae loss {loss.item():.4f}")

    sae.eval()
    train_loader = DataLoader(data["train_eval"], batch_size=margs.batch_size, num_workers=margs.num_workers)
    outputs = {"train": encode_dataset(classifier, sae, train_loader, dev),
               "test": encode_dataset(classifier, sae, data["test_loader"], dev)}
    test = outputs["test"]
    acc = (test["logits"].argmax(-1) == test["labels"]).float().mean().item()
    dead = (outputs["train"]["concepts"].sum(0) == 0).sum().item()
    print(f"classifier accuracy {acc:.4f}, sae fvu {test['sae_fvu']:.4f}, dead concepts {dead}/{args.n_concepts}")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"args": vars(args), "state": sae.state_dict()}, out_dir / "sae.pt")
    torch.save(outputs, out_dir / "outputs.pt")


def training_views(concept_dir, views, classifier, sae, data, dev):
    """Concept outputs for ``views`` augmented passes over the training images (cached on disk).

    Row ``v * n_train + i`` belongs to training image ``i`` in view ``v`` (see
    `evaluate.encode_dataset`).

    Returns:
        dict | None: The concatenated outputs; None if ``views`` is 0.
    """
    if not views:
        return None
    path = Path(concept_dir) / f"outputs_views{views}.pt"
    if path.exists():
        return torch.load(path)
    loader = DataLoader(data["train_loader"].dataset, batch_size=data["train_loader"].batch_size,
                        num_workers=data["train_loader"].num_workers)
    outs = [encode_dataset(classifier, sae, loader, dev) for _ in range(views)]
    out = {key: torch.cat([o[key] for o in outs]) for key, value in outs[0].items() if torch.is_tensor(value)}
    out["grid"] = outs[0]["grid"]
    torch.save(out, path)
    return out


def learn_ilp(args):
    """Stage 3: learn first-order rules over regions with Popper for a group of classes.

    Works within the classifier's decisions on the group: training images it assigns to a group
    class are the examples (positives: that class; negatives: the group's other classes; plus
    ``--views`` augmented views of these images, labeled by the classifier's prediction on each
    view), and test images it assigns to a group class are evaluated. Concepts are selected per
    class by their causal effect on the classifier (default) or by frequency. The propositional
    baseline (the rule layer on the same concepts, "on in an attended region", with as many rules
    per class as the programs may have clauses) is fit to the same examples.

    Regions are blocks of ``--pool`` x ``--pool`` cells of the concept site's grid, and each
    class's Popper task gets at most ``--max-examples`` examples (a random sample, at most half of
    them positives): Popper's runtime grows about linearly with the number of facts, and the
    relations between regions grow with the square of the regions per image.
    """
    cargs, classifier, sae, data, outputs = load_concepts(args.concepts)
    dev = next(classifier.parameters()).device
    out_train, out_test = outputs["train"], outputs["test"]
    # regions for the programs (and the baseline): pooled cells; dataset evaluations use the full grid
    ilp_train, ilp_test = pool_regions(out_train, args.pool), pool_regions(out_test, args.pool)
    test_ds = data["test_loader"].dataset
    classes = test_ds.classes
    members = (list(range(len(classes))) if args.group.lower() == "all" else
               [k for k, name in enumerate(classes) if name.split()[-1].lower() == args.group.lower()])
    if len(members) < 2:
        raise SystemExit(f"group {args.group!r} has {len(members)} classes; need at least 2")
    train_preds, test_preds = out_train["logits"].argmax(-1), out_test["logits"].argmax(-1)
    in_group = lambda preds: torch.isin(preds, torch.tensor(members)).nonzero().flatten().tolist()
    tr, te = in_group(train_preds), in_group(test_preds)

    # Concepts: those the classifier relies on per class (causal), or the most class-specific ones
    attended = attended_concepts(ilp_train)[tr]
    if args.selection == "causal":
        candidates = (attended.mean(0) >= args.min_share).nonzero().flatten().tolist()
        concepts, scores = ilp.causal_concepts(classifier, sae, data["train_eval"], tr, train_preds, members,
                                               candidates, args.concepts_per_class, device=dev)
        print("concepts chosen per class (cumulative probability drop when removed together):")
        for k, ranked in scores.items():
            print(f"  {classes[k]}: " + ", ".join(f"c{c} ({v:+.3f})" for c, v in ranked))
    else:
        concepts, scores = ilp.select_concepts(attended, train_preds[tr], members, args.concepts_per_class), {}

    # Examples: the eval view of each group image, plus augmented views assigned to the group
    views = args.views
    if views and data["train_loader"].dataset.transform is data["train_eval"].transform:
        print("the dataset has no training augmentation, so augmented views would repeat the images: --views 0")
        views = 0
    out_aug = training_views(args.concepts, views, classifier, sae, data, dev)
    out_aug = pool_regions(out_aug, args.pool) if out_aug is not None else None
    n_train = len(train_preds)
    aug = []
    if out_aug is not None:
        aug_preds = out_aug["logits"].argmax(-1)
        aug = [v * n_train + i for v in range(views) for i in tr if int(aug_preds[v * n_train + i]) in members]
    names = {f"i{i}": (i, int(train_preds[i])) for i in tr} | {f"a{j}": (j, int(aug_preds[j])) for j in aug}
    regions = {f"i{i}": r for i, r in ilp.image_regions(ilp_train, concepts, tr).items()}
    if aug:
        regions |= {f"a{j}": r for j, r in ilp.image_regions(out_aug, concepts, aug).items()}
    regions_test = ilp.image_regions(ilp_test, concepts, te)
    cols = ilp_train["grid"][1]
    print(f"group {args.group}: {len(members)} classes, {len(tr)} training images (+{len(aug)} augmented views) / "
          f"{len(te)} test images assigned to it, {len(concepts)} concepts ({args.selection})")
    out_dir = Path(args.concepts) / f"ilp_{args.group.lower()}"
    slug = lambda name: "".join(ch if ch.isalnum() else "_" for ch in name.lower())

    tasks, rng = {}, random.Random(0)
    for k in members:
        pos = [n for n, (_, pred) in names.items() if pred == k]
        neg = [n for n, (_, pred) in names.items() if pred != k]
        pos = rng.sample(pos, min(len(pos), args.max_examples // 2))
        neg = rng.sample(neg, min(len(neg), args.max_examples - len(pos)))
        tasks[k] = out_dir / "tasks" / slug(classes[k])
        facts = ilp.write_task(tasks[k], regions, pos, neg, concepts, cols, args.relations)
        print(f"{classes[k]}: Popper task with {len(pos)} positives, {len(neg)} negatives, {facts} facts")
    run = lambda k: ilp.run_popper(tasks[k], args.timeout, args.max_vars, args.max_body, args.max_rules)
    with ThreadPoolExecutor(args.jobs) as pool:  # each task runs in its own process
        programs = dict(zip(members, pool.map(run, members)))
    precision, lines = {}, []
    precision, recall, lines = {}, {}, []
    for k in members:
        fires = [i for i in tr if ilp.program_fires(programs[k], regions[f"i{i}"], cols) is not None]
        precision[k] = sum(int(train_preds[i] == k) for i in fires) / max(len(fires), 1)
        recall[k] = sum(int(train_preds[i] == k) for i in fires) / max(sum(int(train_preds[i] == k) for i in tr), 1)
        lines += ilp.format_program(programs[k], slug(classes[k]))
        print(f"{classes[k]}: {len(programs[k])} clauses, training precision {precision[k]:.2f}, recall {recall[k]:.2f}")

    # Evaluate on the test images the classifier assigns to the group
    m = out_test["concepts"].shape[1]
    image_concepts = torch.zeros(len(test_preds), m, dtype=torch.bool)
    selected = torch.zeros(len(test_preds), dtype=torch.bool)
    covered = agree = n_firing = 0
    for i in te:
        decision = ilp.decide(programs, precision, regions_test[i], cols, recall)
        if decision is None:
            continue
        pred, clause, n_fire = decision
        covered += 1
        n_firing += n_fire
        if pred == test_preds[i]:
            agree += 1
            selected[i] = True
            image_concepts[i, ilp.program_concepts({pred: [programs[pred][clause]]})[pred]] = True
    n = len(te)
    lengths = [len(c) for prog in programs.values() for c in prog]
    labels = out_test["labels"]
    true_group = torch.isin(labels, torch.tensor(members))
    metrics = dict(group=args.group, classes=len(members), concepts=len(concepts), selection=args.selection,
                   training_examples=len(names), test_images=n, grid=list(ilp_test["grid"]),
                   # how well the classifier itself does on the group (context for explaining it)
                   group_classifier_accuracy=(test_preds[true_group] == labels[true_group]).float().mean().item(),
                   group_assigned_correctly=(labels[te] == test_preds[te]).float().mean().item(),
                   ilp_fidelity=agree / max(n, 1), ilp_coverage=covered / max(n, 1),
                   ilp_fidelity_fired=agree / max(covered, 1), ilp_ambiguity=n_firing / max(covered, 1),
                   ilp_clauses=len(lengths), ilp_mean_clause_len=sum(lengths) / max(len(lengths), 1))
    metrics |= {f"ilp_{k}": v for k, v in intervention_test(
        classifier, sae, data["test_loader"], out_test, image_concepts, selected, dev).items()}

    # Baseline: the propositional rule layer on the same concepts and examples
    local = {k: j for j, k in enumerate(members)}
    to_local = lambda preds, idx: torch.tensor([local[int(preds[i])] for i in idx])
    f_train, f_test = ilp.group_features(ilp_train, concepts), ilp.group_features(ilp_test, concepts)
    fit_x, fit_y = f_train[tr], to_local(train_preds, tr)
    if aug:
        fit_x = torch.cat([fit_x, ilp.group_features(out_aug, concepts)[aug]])
        fit_y = torch.cat([fit_y, to_local(aug_preds, aug)])
    rules = fit_rules(fit_x, fit_y, len(members), args.sparsity, args.steps, rules_per_class=args.max_rules, device=dev)
    metrics |= {f"propositional_{k}": v for k, v in rule_metrics(rules, f_test[te], to_local(test_preds, te)).items()}
    rule_preds, fired, winning = rules.predict(f_test[te])
    base_concepts = torch.zeros(len(test_preds), m, dtype=torch.bool)
    rule_masks = rules.rule_masks()
    for row, i in enumerate(te):
        base_concepts[i, torch.tensor(concepts)[rule_masks[winning[row]]]] = True
    base_selected = torch.zeros(len(test_preds), dtype=torch.bool)
    base_selected[te] = fired & (rule_preds == to_local(test_preds, te))
    metrics |= {f"propositional_{k}": v for k, v in intervention_test(
        classifier, sae, data["test_loader"], out_test, base_concepts, base_selected, dev).items()
        if k in ("necessity", "necessity_random", "prob_drop", "prob_drop_random", "tested_images")}

    group_names = {classes[k] for k in members}
    metrics |= {f"class_accuracy_{split}": {name: v for name, v in class_accuracy(out, classes).items() if name in group_names}
                for split, out in [("train", out_train), ("test", out_test)]}

    # Dataset-specific: where concepts fire (CUB parts, CLEVR objects), the true class rules (CLEVR-Hans)
    descriptions = describe_concepts(out_test, classes)
    if (module := DATASET_MODULES.get(data["dataset"])) is not None:
        per_rule = rule_masks.view(len(members), args.max_rules, -1).any(1)
        base_class_concepts = {k: [concepts[f] for f in per_rule[j].nonzero().flatten().tolist()]
                               for j, k in enumerate(members)}
        module_descriptions, ilp_m = module.evaluate_explanations(test_ds, out_test, ilp.program_concepts(programs))
        _, base_m = module.evaluate_explanations(test_ds, out_test, base_class_concepts)
        descriptions = module_descriptions or descriptions
        metrics |= {f"ilp_{k}": v for k, v in ilp_m.items()} | {f"propositional_{k}": v for k, v in base_m.items()}
    used = sorted({c for cs in ilp.program_concepts(programs).values() for c in cs})
    lines += [""] + [f"% c{c}: {descriptions[c]}" for c in used]

    for key, value in metrics.items():
        print(f"{key:36} {value:.4f}" if isinstance(value, float) else f"{key:36} {value}")
    (out_dir / "programs.pl").write_text("\n".join(lines) + "\n")
    (out_dir / "programs.json").write_text(json.dumps(
        {"members": members, "concepts": concepts, "pool": args.pool, "precision": precision, "recall": recall, "programs": programs,
         "descriptions": {c: descriptions[c] for c in used}}))
    selection = {classes[k]: ranked for k, ranked in scores.items()}
    (out_dir / "metrics.json").write_text(json.dumps(metrics | {"concept_ids": concepts, "causal_scores": selection},
                                                     indent=2))
    print(f"wrote {len(lines)} lines to {out_dir / 'programs.pl'}")


def correct_classifier(args):
    """Stage 4: correct the classifier with feedback on its explanation (see `correct`).

    The flagged concepts are given (``--flag``) or, on CLEVR-Hans, chosen by a simulated user
    (``--oracle``, `clevr.confounder_concepts`) from the ``ilp`` stage's programs and the training
    split's scene file. Writes ``<out>/classifier.pt``, ``<out>/<concept run name>/`` (the same SAE,
    concept outputs of the corrected classifier) and ``<out>/correction.json`` (before and after).
    """
    cargs, classifier, sae, data, outputs = load_concepts(args.concepts)
    dev = next(classifier.parameters()).device
    n_concepts = outputs["train"]["concepts"].shape[1]
    classes = data["test_loader"].dataset.classes
    if args.oracle:
        if data["dataset"] != "clevr_hans" or len(classes) not in clevr.CONFOUNDERS:
            raise SystemExit("--oracle needs CLEVR-Hans3 or -Hans7 (all classes)")
        saved, _ = load_ilp(args.concepts, args.group)  # the explanation the simulated user looks at
        objects = clevr.load_scene_objects(data["train_eval"])
        if objects is None:
            raise SystemExit("--oracle needs the training split's scene file")
        stats = clevr.concept_objects(outputs["train"], objects, outputs["train"]["grid"])
        reasons = clevr.confounder_concepts(ilp.program_concepts(saved["programs"]), stats, objects,
                                            clevr.CONFOUNDERS[len(classes)])
    else:
        reasons = {c: "given" for c in args.flag}
    if not reasons:
        raise SystemExit("no concepts flagged: nothing to correct")
    print("flagged concepts:\n" + "\n".join(f"  c{c}: {why}" for c, why in sorted(reasons.items())))
    flagged = torch.zeros(n_concepts, dtype=torch.bool)
    flagged[list(reasons)] = True

    before = correct.reliance(classifier, sae, data["test_loader"], outputs["test"], flagged, classes, dev)
    correct.correct(classifier, sae, data["train_loader"], flagged, args.epochs, args.lr, args.weight, dev)
    train_loader = DataLoader(data["train_eval"], batch_size=data["train_loader"].batch_size,
                              num_workers=data["train_loader"].num_workers)
    new_outputs = {"train": encode_dataset(classifier, sae, train_loader, dev),
                   "test": encode_dataset(classifier, sae, data["test_loader"], dev)}
    after = correct.reliance(classifier, sae, data["test_loader"], new_outputs["test"], flagged, classes, dev)

    out_dir = Path(args.out)
    concept_dir = out_dir / Path(args.concepts).name
    concept_dir.mkdir(parents=True, exist_ok=True)
    margs = torch.load(Path(cargs.model) / "classifier.pt", map_location="cpu")["args"]
    torch.save({"args": margs | {"corrected_from": str(args.concepts), "flagged": sorted(reasons)},
                "state": classifier.state_dict()}, out_dir / "classifier.pt")
    torch.save({"args": vars(cargs) | {"model": str(out_dir)}, "state": sae.state_dict()}, concept_dir / "sae.pt")
    torch.save(new_outputs, concept_dir / "outputs.pt")
    report = dict(flagged={f"c{c}": why for c, why in sorted(reasons.items())}, before=before, after=after,
                  settings=dict(epochs=args.epochs, lr=args.lr, weight=args.weight))
    (out_dir / "correction.json").write_text(json.dumps(report, indent=2))
    for key in before:
        print(f"{key:28} {before[key]} -> {after[key]}" if isinstance(before[key], dict) else
              f"{key:28} {before[key]:.4f} -> {after[key]:.4f}")
    print(f"wrote {out_dir / 'classifier.pt'} and {concept_dir}; explain it with: main.py ilp {concept_dir}")


# --------------------------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------------------------

def parse_args(argv=None):
    """Parse the command line; see the module docstring for the stages."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="stage", required=True)

    c = sub.add_parser("classifier", help="train the model to explain")
    c.add_argument("--dataset", default="cub200", choices=list(DATASETS))
    c.add_argument("--data-root", default=None)
    c.add_argument("--backbone", default="vit_small_patch14_dinov2.lvd142m", help="any timm model name")
    c.add_argument("--img-size", type=int, default=224)
    c.add_argument("--subset", nargs="+", default=None,
                   help="CUB only: keep these groups (last name word, e.g. Gull Tern), classes (e.g. 'Blue Jay'), "
                        "or 'distinct' for a set of very different species")
    c.add_argument("--no-pretrained", action="store_true")
    c.add_argument("--epochs", type=int, default=30)
    c.add_argument("--lr", type=float, default=1e-3, help="head learning rate")
    c.add_argument("--lr-backbone", type=float, default=0.0, help="0 = frozen backbone")
    c.add_argument("--batch-size", type=int, default=64)
    c.add_argument("--num-workers", type=int, default=4)
    c.add_argument("--out", required=True)

    s = sub.add_parser("concepts", help="train an SAE on the classifier's region activations")
    s.add_argument("model", help="folder of a trained classifier")
    s.add_argument("--n-concepts", type=int, default=1024)
    s.add_argument("--k", type=int, default=8, help="active concepts per region")
    s.add_argument("--steps", type=int, default=20000)
    s.add_argument("--batch-size", type=int, default=1024, help="activation vectors per SAE step")
    s.add_argument("--lr", type=float, default=1e-3)
    s.add_argument("--out", required=True)

    i = sub.add_parser("ilp", help="learn first-order rules over regions with Popper for a group of classes")
    i.add_argument("concepts", help="folder of a concept run")
    i.add_argument("--group", default="all", help="'all' classes, or a group (last word of the class names, e.g. Gull)")
    i.add_argument("--concepts-per-class", type=int, default=5, help="concepts selected per class of the group")
    i.add_argument("--selection", default="causal", choices=["causal", "frequency"],
                   help="select concepts jointly by their effect on the classifier, or by how class-specific they are")
    i.add_argument("--min-share", type=float, default=0.05,
                   help="causal selection: test concepts on in attended regions of at least this share of the group's images")
    i.add_argument("--views", type=int, default=4,
                   help="augmented views per training image as extra examples (0 = none; ignored without augmentation)")
    i.add_argument("--relations", nargs="*", default=list(ilp.RELATIONS), choices=ilp.BINARY + ilp.UNARY,
                   help="region relations and positions (none: no relations); CLEVR-Hans7: add left left_half right_half")
    i.add_argument("--pool", type=int, default=2,
                   help="regions are blocks of pool x pool cells of the concept site's grid (1: single cells)")
    i.add_argument("--max-examples", type=int, default=1000,
                   help="examples per class's Popper task (a random sample, at most half positives)")
    i.add_argument("--jobs", type=int, default=4, help="classes searched in parallel (one process each)")
    i.add_argument("--timeout", type=int, default=600, help="Popper search time per class (seconds)")
    i.add_argument("--max-vars", type=int, default=5)
    i.add_argument("--max-body", type=int, default=6)
    i.add_argument("--max-rules", type=int, default=2, help="clauses per program (and rules per class of the baseline)")
    i.add_argument("--sparsity", type=float, default=0.1, help="propositional baseline's rule-length penalty")
    i.add_argument("--steps", type=int, default=6000, help="propositional baseline's training steps")

    r = sub.add_parser("correct", help="fine-tune the classifier so it no longer relies on flagged concepts")
    r.add_argument("concepts", help="folder of a concept run (with an ilp run for --oracle)")
    feedback = r.add_mutually_exclusive_group(required=True)
    feedback.add_argument("--flag", nargs="+", type=int, help="indices of the concepts the classifier should not use")
    feedback.add_argument("--oracle", action="store_true",
                          help="CLEVR-Hans: flag the explanation's concepts that encode a training confounder")
    r.add_argument("--group", default="all", help="--oracle: the ilp run's group")
    r.add_argument("--epochs", type=int, default=5)
    r.add_argument("--lr", type=float, default=1e-4)
    r.add_argument("--weight", type=float, default=1.0, help="weight of the invariance term")
    r.add_argument("--out", required=True)
    return p.parse_args(argv)


def main(argv=None):
    """Run the stage given on the command line."""
    args = parse_args(argv)
    stages = {"classifier": train_classifier, "concepts": train_concepts, "ilp": learn_ilp,
              "correct": correct_classifier}

    stages[args.stage](args)


if __name__ == "__main__":
    main()
