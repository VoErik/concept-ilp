"""Explain a trained classifier with concepts and rules, in stages.

1. ``classifier``: train the model to explain (a timm backbone with a new linear head).
2. ``concepts``: cache the classifier's activations at a concept site, train a TopK SAE on them,
   and store compact concept outputs for the training and test images.
3. ``rules``: learn rules per class over the concepts that reproduce the classifier's
   predictions (several feature variants and sparsities, chosen on held-out training images),
   then evaluate the chosen rules: fidelity, causal tests and, on CUB, where concepts fire.
4. ``ilp`` (optional, patch site): learn first-order rules over regions with Popper for one
   group of similar classes (see `ilp`).

Usage::

    uv run main.py classifier --dataset cub200 --out runs/vit         # --subset Gull Tern / distinct: CUB subsets
    uv run main.py classifier --dataset clevr_hans --data-root /path/to/CLEVR-Hans3 --out runs/hans3
    uv run main.py concepts runs/vit --site patch --k 8 --out runs/vit/patch_k8
    uv run main.py rules runs/vit/patch_k8
    uv run main.py ilp runs/vit/patch_k8 --group Gull

Each stage reads the previous stage's folder and writes its own: ``classifier.pt``; ``sae.pt``
and ``outputs.pt``; ``rules.pt``, ``rules.pl`` and ``metrics.json``; ``ilp_<group>/``.
"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from timm.data import resolve_data_config
from torch.utils.data import DataLoader

import clevr  # registers clevr_hans
import cub  # registers cub200
import ilp
from data import DATASETS, build_dataset, make_loaders, make_transforms
from evaluate import (attended_concepts, attention_weighted_strength, class_accuracy, class_concepts, class_groups,
                      contribution_alignment, describe_concepts, encode_dataset, fit_rules, intervention_test,
                      linear_fidelity, rule_concepts, rule_metrics, shared_signatures, summaries)
from model import SITES, Classifier, RuleLayer, TopKSAE, format_rules

# dataset modules with their own evaluation of explanations (``evaluate_explanations``)
DATASET_MODULES = {"cub200": cub, "clevr_hans": clevr}
DEFAULT_K = {"image": 32, "patch": 8}
DEFAULT_VIEWS = {"image": 10, "patch": 1}
COLUMNS = ["features", "n", "per_image", "shared", "linear", "rules/class", "sparsity", "train_fid", "val_fid",
           "val_cov", "fidelity", "fidelity_fired", "coverage", "ambiguity", "n_rules",
           "mean_rule_len"]  # columns of the rule sweep


def print_row(row):
    """Print one row of the rule sweep (a dict with the `COLUMNS` keys), aligned to the header."""
    print("  ".join((f"{row[c]:.3f}" if isinstance(row[c], float) else str(row[c])).rjust(len(c)) for c in COLUMNS))


def n_classes(args):
    """Number of classes of the classifier's task (a class subset if ``args.classes`` is set)."""
    return len(args.classes or build_dataset(args.dataset, True, None, args.data_root).classes)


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
        tuple: ``(args, classifier, data)``. ``data`` holds ``cfg`` (normalization ``mean`` /
        ``std``), ``train_loader`` (augmented, shuffled), ``test_loader`` and ``train_eval``
        (training images with the eval transform, in a fixed order).
    """
    ckpt = torch.load(Path(model_dir) / "classifier.pt", map_location="cpu")
    args = argparse.Namespace(**ckpt["args"])
    classifier = Classifier(args.backbone, n_classes(args), args.img_size, pretrained=False)
    classifier.load_state_dict(ckpt["state"])
    return args, classifier.to(dev or device()).eval(), make_data(args, classifier)


def make_data(args, classifier):
    """Loaders for the classifier's dataset with its own transforms (see `load_classifier`)."""
    cfg = resolve_data_config({"input_size": (3, args.img_size, args.img_size)}, model=classifier.net)
    classes = args.classes
    train_tf, eval_tf = make_transforms(args.dataset, cfg)
    train_loader, test_loader = make_loaders(args.dataset, train_tf, eval_tf, args.batch_size, args.num_workers,
                                             args.data_root, classes)
    train_eval = build_dataset(args.dataset, True, eval_tf, args.data_root, classes)
    return dict(cfg=cfg, train_loader=train_loader, test_loader=test_loader, train_eval=train_eval)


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


def args_dataset(concept_args):
    """The dataset name of a concept run (read from its classifier's checkpoint)."""
    return torch.load(Path(concept_args.model) / "classifier.pt", map_location="cpu")["args"]["dataset"]


def load_rules(concept_dir):
    """Load the rules chosen by the ``rules`` stage: ``(rules, summary_name)``."""
    ckpt = torch.load(Path(concept_dir) / "rules.pt")
    n_rules, n_features = ckpt["state"]["theta"].shape
    rules = RuleLayer(n_features, n_rules // ckpt["rules_per_class"], ckpt["rules_per_class"])
    rules.load_state_dict(ckpt["state"])
    return rules, ckpt["summary"]


def load_ilp(concept_dir, group):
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
    classifier = Classifier(args.backbone, n_classes(args), args.img_size, not args.no_pretrained).to(dev)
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
def cache_activations(classifier, site, dataset, views, batch_size, num_workers, dev):
    """Activations at the concept site for ``views`` passes over ``dataset``, as ``[vectors, D]`` float16."""
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers)
    chunks = []
    for _ in range(views):
        for x, _ in loader:
            acts, _ = classifier.split(x.to(dev), site)
            chunks.append(acts.reshape(-1, acts.shape[-1]).half().cpu())
    return torch.cat(chunks)


def train_concepts(args):
    """Stage 2: train an SAE on cached activations and store the concept outputs."""
    dev = device()
    margs, classifier, data = load_classifier(args.model, dev)
    k = args.k or DEFAULT_K[args.site]
    views = args.views or DEFAULT_VIEWS[args.site]
    # several views use the training augmentation, a single view the eval transform
    dataset = data["train_loader"].dataset if views > 1 else data["train_eval"]
    acts = cache_activations(classifier, args.site, dataset, views, margs.batch_size, margs.num_workers, dev)
    print(f"cached {len(acts)} activation vectors of dimension {acts.shape[1]}")

    sae = TopKSAE(classifier.num_features, args.n_concepts, k).to(dev)
    opt = torch.optim.Adam(sae.parameters(), lr=args.lr)
    for step in range(1, args.steps + 1):
        x = acts[torch.randint(len(acts), (args.batch_size,))].to(dev).float()
        recon, _ = sae(x)
        loss = (recon - x).pow(2).sum() / (x - x.mean(0)).pow(2).sum()  # fraction of variance unexplained
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 1000 == 0 or step == args.steps:
            print(f"step {step}/{args.steps} sae loss {loss.item():.4f}")

    sae.eval()
    test_loader = data["test_loader"]
    train_loader = DataLoader(data["train_eval"], batch_size=margs.batch_size, num_workers=margs.num_workers)
    outputs = {"train": encode_dataset(classifier, sae, args.site, train_loader, dev),
               "test": encode_dataset(classifier, sae, args.site, test_loader, dev)}
    test = outputs["test"]
    acc = (test["logits"].argmax(-1) == test["labels"]).float().mean().item()
    dead = (outputs["train"]["concepts"].sum(0) == 0).sum().item()
    print(f"classifier accuracy {acc:.4f}, sae fvu {test['sae_fvu']:.4f}, dead concepts {dead}/{args.n_concepts}")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"args": vars(args) | {"k": k, "views": views}, "state": sae.state_dict()}, out_dir / "sae.pt")
    torch.save(outputs, out_dir / "outputs.pt")


@torch.no_grad()
def encode_views(classifier, sae, site, dataset, views, batch_size, num_workers, dev):
    """Concept outputs for ``views`` augmented passes over ``dataset``, concatenated view after view.

    Row ``v * len(dataset) + i`` belongs to image ``i`` in view ``v``; see `evaluate.encode_dataset`.
    """
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers)
    outs = [encode_dataset(classifier, sae, site, loader, dev) for _ in range(views)]
    return {key: torch.cat([o[key] for o in outs]) for key, value in outs[0].items() if torch.is_tensor(value)}


def training_views(concept_dir, views, classifier, sae, site, data, dev):
    """Concept outputs for ``views`` augmented passes over the training images (cached on disk).

    Returns:
        dict | None: See `encode_views`; None if ``views`` is 0.
    """
    if not views:
        return None
    path = Path(concept_dir) / f"outputs_views{views}.pt"
    if path.exists():
        return torch.load(path)
    out = encode_views(classifier, sae, site, data["train_loader"].dataset, views,
                       data["train_loader"].batch_size, data["train_loader"].num_workers, dev)
    torch.save(out, path)
    return out


def learn_rules(args):
    """Stage 3: learn and choose rules, evaluate them, and write ``rules.pl`` and ``metrics.json``.

    Rules are fit on 80% of the training images, each in its eval view plus ``--views`` augmented
    views (targets: the classifier's prediction on each view), and chosen on the other 20%: the
    best held-out fidelity among settings whose rules fully fire on at least ``--min-coverage``
    of the held-out images.
    """
    cargs, classifier, sae, data, outputs = load_concepts(args.concepts)
    dev = next(classifier.parameters()).device
    out_train, out_test = outputs["train"], outputs["test"]
    out_aug = training_views(args.concepts, args.views, classifier, sae, cargs.site, data, dev)
    targets, test_preds = out_train["logits"].argmax(-1), out_test["logits"].argmax(-1)
    n_classes = out_train["logits"].shape[1]
    test_ds = data["test_loader"].dataset
    classes = test_ds.classes
    groups = class_groups(classes)
    # hold out 20% of the training images to choose the feature variant and sparsity
    perm = torch.randperm(len(targets), generator=torch.Generator().manual_seed(0))
    fit_idx, val_idx = perm[len(perm) // 5:], perm[:len(perm) // 5]
    fit_targets = targets[fit_idx]
    if out_aug is not None:  # add the augmented views of the fitting images
        aug_idx = (fit_idx[None] + len(targets) * torch.arange(args.views)[:, None]).flatten()
        fit_targets = torch.cat([fit_targets, out_aug["logits"].argmax(-1)[aug_idx]])

    # reference: how much a linear model recovers from (non-binary) concept strengths
    ceilings = {"linear_strength": linear_fidelity(out_train["strength"], targets, out_test["strength"], test_preds,
                                                   n_classes, device=dev)}
    if "attention" in out_train:
        ceilings["linear_attention_weighted"] = linear_fidelity(
            attention_weighted_strength(out_train), targets, attention_weighted_strength(out_test), test_preds,
            n_classes, device=dev)
    print("linear ceilings: " + ", ".join(f"{k} {v:.3f}" for k, v in ceilings.items()) + "\n")

    variants = summaries(out_train, out_test, out_aug)
    names = [n for n in args.summaries if n in variants]
    print_row(dict(zip(COLUMNS, COLUMNS)))
    table, candidates = [], []
    for name in names:
        s = variants[name]
        fit_features = s["train"][fit_idx] if out_aug is None else torch.cat([s["train"][fit_idx], s["extra"][aug_idx]])
        linear = linear_fidelity(s["train"], targets, s["test"], test_preds, n_classes, device=dev)
        shared = shared_signatures(s["train"], targets, n_classes)
        for per_class in args.rules_per_class:
            for sparsity in args.sparsities:
                rules = fit_rules(fit_features, fit_targets, n_classes, sparsity, args.steps, per_class,
                                  args.min_support, args.min_precision, device=dev)
                train_fid = rule_metrics(rules, fit_features, fit_targets, fit_targets)["fidelity"]
                val = rule_metrics(rules, s["train"][val_idx], targets[val_idx], targets[val_idx])
                m = rule_metrics(rules, s["test"], out_test["labels"], test_preds, groups)
                row = {"features": name, "n": s["train"].shape[1], "per_image": s["test"].sum(1).mean().item(),
                       "shared": shared, "linear": linear, "rules/class": per_class, "sparsity": sparsity,
                       "train_fid": train_fid, "val_fid": val["fidelity"], "val_cov": val["coverage"]} | m
                table.append(row)
                print_row(row)
                candidates.append((val["coverage"] >= args.min_coverage, val["fidelity"], name, sparsity, rules))

    _, _, name, sparsity, rules = max(candidates, key=lambda c: c[:2])  # enough coverage first, then fidelity
    s = variants[name]
    print(f"\nchosen on held-out training images: {name}, {rules.rules_per_class} rules/class, sparsity {sparsity} "
          f"(held-out coverage >= {args.min_coverage} where possible)")
    metrics = dict(classifier_accuracy=(test_preds == out_test["labels"]).float().mean().item(),
                   sae_fvu=out_test["sae_fvu"], dead_concepts=(out_train["concepts"].sum(0) == 0).sum().item(),
                   features=name, rules_per_class=rules.rules_per_class, sparsity=sparsity) | ceilings
    metrics |= rule_metrics(rules, s["test"], out_test["labels"], test_preds, groups)

    # Do the rules reflect what the classifier uses?
    m = out_train["concepts"].shape[1]
    concept_mask = rule_concepts(rules, s["concept"], m)  # [rules, concepts]
    rule_preds, fired, winning = rules.predict(s["test"])
    metrics |= intervention_test(classifier, sae, cargs.site, data["test_loader"], out_test, concept_mask[winning],
                                 fired & (rule_preds == test_preds), dev)
    if cargs.site == "image":
        class_mask = concept_mask.view(n_classes, rules.rules_per_class, -1).any(1)
        metrics |= contribution_alignment(classifier, sae, out_test, class_mask)

    # Dataset-specific: where concepts fire (CUB parts, CLEVR objects), the true class rules (CLEVR-Hans3)
    descriptions = describe_concepts(out_test, classes)
    if (module := DATASET_MODULES.get(args_dataset(cargs))) is not None:
        module_descriptions, module_metrics = module.evaluate_explanations(test_ds, out_test,
                                                                           class_concepts(concept_mask, n_classes))
        descriptions = module_descriptions or descriptions
        metrics |= module_metrics
    if len(classes) <= 20:  # the classifier itself, per class (e.g. shortcut effects)
        metrics |= {"class_accuracy_train": class_accuracy(out_train, classes),
                    "class_accuracy_test": class_accuracy(out_test, classes)}
    if (attributes := cub.attribute_features(data["train_eval"], test_ds)) is not None:  # human-concept baseline
        attr_train, attr_test, _ = attributes
        attr_rules = fit_rules(attr_train[fit_idx], targets[fit_idx], n_classes, sparsity, args.steps, device=dev)
        metrics |= {f"attr_{k}": v for k, v in rule_metrics(attr_rules, attr_test, out_test["labels"], test_preds,
                                                             groups).items()}

    for key, value in metrics.items():
        print(f"{key:32} {value:.4f}" if isinstance(value, float) else f"{key:32} {value}")
    out_dir = Path(args.concepts)
    torch.save({"summary": name, "sparsity": sparsity, "rules_per_class": rules.rules_per_class,
                "state": rules.state_dict()}, out_dir / "rules.pt")
    lines = format_rules(rules, s["atoms"], s["concept"], classes, descriptions)
    (out_dir / "rules.pl").write_text("\n".join(lines) + "\n")
    (out_dir / "metrics.json").write_text(json.dumps({"chosen": metrics, "sweep": table}, indent=2))
    print(f"wrote {len(lines)} rules to {out_dir / 'rules.pl'}")


def learn_ilp(args):
    """Stage 4: learn first-order rules over regions with Popper for one group of classes.

    Works within the classifier's decisions on the group: training images it assigns to a group
    class are the examples (positives: that class; negatives: the group's other classes; plus
    ``--views`` augmented views of these images, labeled by the classifier's prediction on each
    view), and test images it assigns to a group class are evaluated. Concepts are selected per
    class by their causal effect on the classifier (default) or by frequency. A propositional
    baseline (the rule layer on the same concepts, "on in an attended region") is fit to the same
    images.
    """
    cargs, classifier, sae, data, outputs = load_concepts(args.concepts)
    if cargs.site != "patch":
        raise SystemExit("the ilp stage needs a patch-site concept run")
    dev = next(classifier.parameters()).device
    out_train, out_test = outputs["train"], outputs["test"]
    classes = data["test_loader"].dataset.classes
    members = (list(range(len(classes))) if args.group.lower() == "all" else
               [k for k, name in enumerate(classes) if name.split()[-1].lower() == args.group.lower()])
    if len(members) < 2:
        raise SystemExit(f"group {args.group!r} has {len(members)} classes; need at least 2")
    train_preds, test_preds = out_train["logits"].argmax(-1), out_test["logits"].argmax(-1)
    in_group = lambda preds: torch.isin(preds, torch.tensor(members)).nonzero().flatten().tolist()
    tr, te = in_group(train_preds), in_group(test_preds)

    # Concepts: those the classifier relies on per class (causal), or the most class-specific ones
    attended = attended_concepts(out_train)[tr]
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
    out_aug = training_views(args.concepts, args.views, classifier, sae, cargs.site, data, dev)
    n_train = len(train_preds)
    aug = []
    if out_aug is not None:
        aug_preds = out_aug["logits"].argmax(-1)
        aug = [v * n_train + i for v in range(args.views) for i in tr
               if int(aug_preds[v * n_train + i]) in members]
    names = {f"i{i}": (i, int(train_preds[i])) for i in tr} | {f"a{j}": (j, int(aug_preds[j])) for j in aug}
    regions = {f"i{i}": r for i, r in ilp.image_regions(out_train, concepts, tr).items()}
    if aug:
        regions |= {f"a{j}": r for j, r in ilp.image_regions(out_aug, concepts, aug).items()}
    regions_test = ilp.image_regions(out_test, concepts, te)
    cols = out_train["grid"][1]
    print(f"group {args.group}: {len(members)} classes, {len(tr)} training images (+{len(aug)} augmented views) / "
          f"{len(te)} test images assigned to it, {len(concepts)} concepts ({args.selection})")
    out_dir = Path(args.concepts) / f"ilp_{args.group.lower()}"
    slug = lambda name: "".join(ch if ch.isalnum() else "_" for ch in name.lower())

    programs, precision, lines = {}, {}, []
    for k in members:
        pos = [n for n, (_, pred) in names.items() if pred == k]
        neg = [n for n, (_, pred) in names.items() if pred != k]
        task = out_dir / "tasks" / slug(classes[k])
        ilp.write_task(task, regions, pos, neg, concepts, cols, args.relations)
        programs[k] = ilp.run_popper(task, args.timeout, args.max_vars, args.max_body, args.max_rules)
        fires = [i for i in tr if ilp.program_fires(programs[k], regions[f"i{i}"], cols) is not None]
        precision[k] = sum(train_preds[i] == k for i in fires) / max(len(fires), 1)
        recall = sum(train_preds[i] == k for i in fires) / max(sum(train_preds[i] == k for i in tr), 1)
        lines += ilp.format_program(programs[k], slug(classes[k]))
        print(f"{classes[k]}: {len(programs[k])} clauses, training precision {precision[k]:.2f}, recall {recall:.2f}")

    # Evaluate on the test images the classifier assigns to the group
    m = out_test["concepts"].shape[1]
    image_concepts = torch.zeros(len(test_preds), m, dtype=torch.bool)
    selected = torch.zeros(len(test_preds), dtype=torch.bool)
    covered = agree = n_firing = 0
    for i in te:
        firing = {k: c for k in members if (c := ilp.program_fires(programs[k], regions_test[i], cols)) is not None}
        if not firing:
            continue
        covered += 1
        n_firing += len(firing)
        pred = max(firing, key=precision.get)  # several fire: the most precise program decides
        if pred == test_preds[i]:
            agree += 1
            selected[i] = True
            for p, _ in programs[pred][firing[pred]]:
                if p.startswith("c") and p[1:].isdigit():
                    image_concepts[i, int(p[1:])] = True
    n = len(te)
    lengths = [len(c) for prog in programs.values() for c in prog]
    labels = out_test["labels"]
    true_group = torch.isin(labels, torch.tensor(members))
    metrics = dict(group=args.group, classes=len(members), concepts=len(concepts), selection=args.selection,
                   training_examples=len(names), test_images=n,
                   # how well the classifier itself does on the group (context for explaining it)
                   group_classifier_accuracy=(test_preds[true_group] == labels[true_group]).float().mean().item(),
                   group_assigned_correctly=(labels[te] == test_preds[te]).float().mean().item(),
                   ilp_fidelity=agree / max(n, 1), ilp_coverage=covered / max(n, 1),
                   ilp_fidelity_fired=agree / max(covered, 1), ilp_ambiguity=n_firing / max(covered, 1),
                   ilp_clauses=len(lengths), ilp_mean_clause_len=sum(lengths) / max(len(lengths), 1))
    metrics |= {f"ilp_{k}": v for k, v in intervention_test(
        classifier, sae, cargs.site, data["test_loader"], out_test, image_concepts, selected, dev).items()}

    # Baseline: the propositional rule layer on the same concepts and examples
    local = {k: j for j, k in enumerate(members)}
    to_local = lambda preds, idx: torch.tensor([local[int(preds[i])] for i in idx])
    f_train, f_test = ilp.group_features(out_train, concepts), ilp.group_features(out_test, concepts)
    fit_x, fit_y = f_train[tr], to_local(train_preds, tr)
    if aug:
        fit_x = torch.cat([fit_x, ilp.group_features(out_aug, concepts)[aug]])
        fit_y = torch.cat([fit_y, to_local(aug_preds, aug)])
    rules = fit_rules(fit_x, fit_y, len(members), args.sparsity, args.steps, device=dev)
    base = rule_metrics(rules, f_test[te], to_local(test_preds, te), to_local(test_preds, te))
    rule_preds, fired, winning = rules.predict(f_test[te])
    base["fidelity_strict"] = (fired & (rule_preds == to_local(test_preds, te))).float().mean().item()
    metrics |= {f"propositional_{k}": v for k, v in base.items() if k in
                ("fidelity", "fidelity_strict", "fidelity_fired", "coverage", "ambiguity", "mean_rule_len")}
    base_concepts = torch.zeros(len(test_preds), m, dtype=torch.bool)
    rule_masks = rules.rule_masks()
    for row, i in enumerate(te):
        base_concepts[i, torch.tensor(concepts)[rule_masks[winning[row]]]] = True
    base_selected = torch.zeros(len(test_preds), dtype=torch.bool)
    base_selected[te] = fired & (rule_preds == to_local(test_preds, te))
    metrics |= {f"propositional_{k}": v for k, v in intervention_test(
        classifier, sae, cargs.site, data["test_loader"], out_test, base_concepts, base_selected, dev).items()
        if k in ("necessity", "necessity_random", "prob_drop", "prob_drop_random", "tested_images")}

    group_names = {classes[k] for k in members}
    metrics |= {f"class_accuracy_{split}": {name: v for name, v in class_accuracy(out, classes).items() if name in group_names}
                for split, out in [("train", out_train), ("test", out_test)]}
    # Dataset-specific: where concepts fire (CUB parts, CLEVR objects), the true class rules (CLEVR-Hans3)
    test_ds = data["test_loader"].dataset
    descriptions = describe_concepts(out_test, classes)
    if (module := DATASET_MODULES.get(args_dataset(cargs))) is not None:
        base_class_concepts = {members[j]: [concepts[f] for f in rule_masks[j].nonzero().flatten().tolist()]
                               for j in range(len(members))}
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
        {"members": members, "concepts": concepts, "precision": {k: float(v) for k, v in precision.items()},
         "programs": programs, "descriptions": {c: descriptions[c] for c in used}}))
    selection = {classes[k]: ranked for k, ranked in scores.items()}
    (out_dir / "metrics.json").write_text(json.dumps(metrics | {"concept_ids": concepts, "causal_scores": selection},
                                                     indent=2))
    print(f"wrote {len(lines)} clauses to {out_dir / 'programs.pl'}")


# --------------------------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------------------------

def parse_args(argv=None):
    """Parse the command line; see the module docstring for the three stages."""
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

    s = sub.add_parser("concepts", help="train an SAE on the classifier's activations")
    s.add_argument("model", help="folder of a trained classifier")
    s.add_argument("--site", default="patch", choices=SITES)
    s.add_argument("--n-concepts", type=int, default=1024)
    s.add_argument("--k", type=int, default=None, help=f"active concepts per vector (default {DEFAULT_K})")
    s.add_argument("--views", type=int, default=None,
                   help=f"passes over the training images to cache; >1 uses augmentation (default {DEFAULT_VIEWS})")
    s.add_argument("--steps", type=int, default=20000)
    s.add_argument("--batch-size", type=int, default=1024, help="activation vectors per SAE step")
    s.add_argument("--lr", type=float, default=1e-3)
    s.add_argument("--out", required=True)

    r = sub.add_parser("rules", help="learn and evaluate rules over the concepts")
    r.add_argument("concepts", help="folder of a concept run")
    r.add_argument("--summaries", nargs="+", default=["present", "strong_25", "attended", "attn_strong_25",
                                                      "attn_strong_10"],
                   help="feature variants to try (see evaluate.summaries; also strong_50, strong_10, extent)")
    r.add_argument("--sparsities", nargs="+", type=float, default=[0.03, 0.1, 0.3])
    r.add_argument("--steps", type=int, default=6000, help="rule training steps")
    r.add_argument("--views", type=int, default=4, help="augmented views per training image for fitting (0 = none)")
    r.add_argument("--rules-per-class", nargs="+", type=int, default=[1, 2, 3])
    r.add_argument("--min-support", type=int, default=3,
                   help="with several rules per class: drop rules firing on fewer images of their class")
    r.add_argument("--min-precision", type=float, default=0.5,
                   help="with several rules per class: drop rules whose firings are mostly other classes")
    r.add_argument("--min-coverage", type=float, default=0.25,
                   help="choose among settings whose rules fully fire on at least this share of held-out images")

    i = sub.add_parser("ilp", help="learn first-order rules over regions with Popper for one class group")
    i.add_argument("concepts", help="folder of a patch-site concept run")
    i.add_argument("--group", default="Gull", help="class group (last word of the class names), or 'all'")
    i.add_argument("--concepts-per-class", type=int, default=5, help="concepts selected per class of the group")
    i.add_argument("--selection", default="causal", choices=["causal", "frequency"],
                   help="select concepts jointly by their effect on the classifier, or by how class-specific they are")
    i.add_argument("--min-share", type=float, default=0.05,
                   help="causal selection: test concepts on in attended regions of at least this share of the group's images")
    i.add_argument("--views", type=int, default=4, help="augmented views per training image as extra examples (0 = none)")
    i.add_argument("--relations", nargs="*", default=list(ilp.RELATIONS), choices=ilp.BINARY + ilp.UNARY,
                   help="region relations and positions (none: no relations); CLEVR-Hans7: add left left_half right_half")
    i.add_argument("--timeout", type=int, default=120, help="Popper search time per class (seconds)")
    i.add_argument("--max-vars", type=int, default=5)
    i.add_argument("--max-body", type=int, default=6)
    i.add_argument("--max-rules", type=int, default=2, help="clauses per program")
    i.add_argument("--sparsity", type=float, default=0.1, help="propositional baseline's rule-length penalty")
    i.add_argument("--steps", type=int, default=6000, help="propositional baseline's training steps")
    return p.parse_args(argv)


def main(argv=None):
    """Run the stage given on the command line."""
    args = parse_args(argv)
    stages = {"classifier": train_classifier, "concepts": train_concepts, "rules": learn_rules, "ilp": learn_ilp}
    stages[args.stage](args)


if __name__ == "__main__":
    main()
