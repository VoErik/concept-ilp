"""Explain a trained classifier with first-order rules over its own concepts, and correct it.

1. ``classifier``: train the model to explain (a timm backbone with a linear head). Any trained
   timm classifier can take its place; nothing later changes its architecture.
2. ``concepts``: train a sparse autoencoder (``toolbox.torch.sae``) on the classifier's region
   activations (the concept site, see `model.Classifier`) and store compact concept outputs for
   the training and test images.
3. ``ilp``: select the concepts the classifier relies on, learn a program per class with Popper
   over the entities the classifier attends to (grid blocks, its own token segments, or CLEVR
   objects; see `entities`), and evaluate it: fidelity to the classifier, causal
   tests, the dataset's annotations (CLEVR-Hans rules and confounders), and a
   propositional baseline on the same concepts and examples (see `ilp`).
4. ``correct`` (optional): fine-tune the classifier so that it no longer relies on concepts flagged
   in its explanation (by a user, or on CLEVR-Hans by a simulated user who knows the true rules),
   without changing its architecture or its concepts (see `correct`). Writes a new classifier
   and concept run, which the ``ilp`` stage explains again.

Usage (settings as ``key=value``, see `config` or ``main.py <stage> -h``)::

    uv run main.py classifier dataset=clevr_hans data_root=/path/to/CLEVR-Hans3 out=runs/hans3
    uv run main.py concepts runs/hans3 out=runs/hans3/k8
    uv run main.py ilp runs/hans3/k8                                 # or entities=tokens out=ilp_tokens
    uv run main.py correct runs/hans3/k8 oracle=true out=runs/hans3_fixed     # or flag=[430,138]
    uv run main.py ilp runs/hans3_fixed/k8

Each stage reads the previous stage's folder and writes its own, with its settings in
``config.yaml``: ``classifier.safetensors``; ``sae.pt`` and ``outputs.pt``; ``ilp/`` (the ilp stage's ``out``); a
corrected ``classifier.safetensors`` with its concept run.
"""

import argparse
import json
import random
import sys
import textwrap
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from toolbox.config import apply_overrides, load_yaml, save_yaml, to_dict
from toolbox.torch.checkpoint import load_weights, save_weights
from toolbox.torch.internals import freeze, unfreeze
from toolbox.torch.optim import create_optimizer, create_scheduler
from toolbox.torch.sae import SAEConfig, SparseAutoencoder, activation_batches, train_sae
from toolbox.torch.training import Stepper
from toolbox.torch.utils import get_device, seed_everything

import clevr  # registers clevr_hans
import correct
import ilp
from config import ClassifierConfig, ConceptConfig, CorrectConfig, ILPConfig
from data import build_split, load_data
from entities import BINARY, GROUPINGS, UNARY, build_scenes, grid_entities, scene_features, segment_tokens
from evaluate import class_accuracy, describe_concepts, encode_dataset, fit_rules, intervention_test, rule_metrics
from model import Classifier

# dataset modules with their own evaluation of explanations (``evaluate_explanations``)
DATASET_MODULES = {"clevr_hans": clevr}


# --------------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------------

def load_classifier(model_dir, dev=None):
    """Load a trained classifier and its data.

    Args:
        model_dir (str | Path): Folder written by the ``classifier`` stage.
        dev (torch.device, optional): Device; defaults to the best available one.

    Returns:
        tuple: ``(cfg, classifier, data)``: the stage's `config.ClassifierConfig`, the classifier
        in eval mode, and its dataset with its transforms (`data.Data`).
    """
    model_dir = Path(model_dir)
    cfg = load_yaml(ClassifierConfig, model_dir / "config.yaml")
    classifier = Classifier(cfg.backbone, len(cfg.classes), cfg.img_size, pretrained=False)
    load_weights(classifier.model, model_dir / "classifier.safetensors")
    data = load_data(cfg.dataset, classifier, cfg.data_root, cfg.classes, cfg.batch_size, cfg.num_workers)
    return cfg, classifier.to(get_device(dev)).eval(), data


def load_concepts(concept_dir, dev=None):
    """Load a concept run: its classifier, SAE and stored outputs.

    Returns:
        tuple: ``(cfg, classifier, sae, data, outputs)``; ``cfg`` is the concept stage's
        `config.ConceptConfig`, ``data`` as in `load_classifier`, ``outputs`` holds ``train`` and
        ``test`` (see `evaluate.encode_dataset`).
    """
    concept_dir = Path(concept_dir)
    cfg = load_yaml(ConceptConfig, concept_dir / "config.yaml")
    _, classifier, data = load_classifier(cfg.model, dev)
    sae = SparseAutoencoder.load(concept_dir / "sae.pt", map_location=next(classifier.parameters()).device)
    outputs = torch.load(concept_dir / "outputs.pt")
    return cfg, classifier, sae, data, outputs


def load_ilp(concept_dir, name="ilp"):
    """Load the ``ilp`` stage's results.

    Args:
        concept_dir (str): The concept run.
        name (str): The ilp run's subfolder (its ``out`` setting).

    Returns:
        tuple[dict, dict]: The saved programs (``members``, ``concepts``, ``entities`` and
        ``kind``, ``cover`` and ``mass`` (see `entities.build_scenes`), ``precision`` and ``programs`` keyed by class index, each a list of
        clauses of ``(predicate, args)`` literals; ``descriptions`` keyed by concept;
        ``entity_cells``: per split and image its entities) and the metrics.
    """
    folder = Path(concept_dir) / name
    saved = json.loads((folder / "programs.json").read_text())
    saved["programs"] = {int(k): [[(p, tuple(a)) for p, a in clause] for clause in program]
                         for k, program in saved["programs"].items()}
    saved["precision"] = {int(k): v for k, v in saved["precision"].items()}
    saved["recall"] = {int(k): v for k, v in saved["recall"].items()}
    saved["descriptions"] = {int(k): v for k, v in saved["descriptions"].items()}
    saved["entity_cells"] = torch.load(folder / "entities.pt")
    return saved, json.loads((folder / "metrics.json").read_text())


# --------------------------------------------------------------------------------------------
# Stages
# --------------------------------------------------------------------------------------------

@torch.no_grad()
def accuracy(classifier, loader, dev):
    """Share of the loader's images the classifier labels correctly."""
    classifier.eval()
    hits = sum((classifier(b["image"].to(dev)).argmax(-1).cpu() == b["label"]).sum().item() for b in loader)
    return hits / len(loader.dataset)


def train_classifier(cfg):
    """Stage 1: train the classifier's head (and optionally the backbone) and save it."""
    seed_everything(cfg.seed)
    dev = get_device()
    cfg.classes = cfg.classes or build_split(cfg.dataset, True, cfg.data_root).classes
    classifier = Classifier(cfg.backbone, len(cfg.classes), cfg.img_size, cfg.pretrained).to(dev)
    data = load_data(cfg.dataset, classifier, cfg.data_root, cfg.classes, cfg.batch_size, cfg.num_workers)
    head = classifier.head_name()
    if cfg.backbone_lr == 0:
        freeze(classifier.model)
        unfreeze(classifier.model, f"{head}.**")
        optim = cfg.optim
    else:  # two learning rates via the toolbox's layer-wise decay: the head is layer 1 of 1, the rest layer 0
        optim = replace(cfg.optim, layer_decay=cfg.backbone_lr / cfg.optim.lr, num_layers=0)
    optimizer = create_optimizer(classifier.model, optim, layer_id_fn=lambda name, _: int(name.startswith(head + ".")))
    loader = data.loader("train", augment=True, shuffle=True, drop_last=True, seed=cfg.seed)
    scheduler = create_scheduler(optimizer, cfg.optim, total_steps=cfg.epochs * len(loader))
    stepper = Stepper.from_config(optimizer, cfg.optim, scheduler=scheduler)
    out_dir = Path(cfg.out)
    save_yaml(cfg, out_dir / "config.yaml")
    for epoch in range(cfg.epochs):
        classifier.train()
        if cfg.backbone_lr == 0:
            classifier.model.eval()  # frozen backbone: keep BatchNorm statistics, no dropout
        total = 0.0
        for batch in loader:
            loss = F.cross_entropy(classifier(batch["image"].to(dev)), batch["label"].to(dev))
            stepper.backward(loss)
            total += loss.item() / len(loader)
        print(f"epoch {epoch + 1}/{cfg.epochs} loss {total:.4f}")
        save_weights(classifier.model, out_dir / "classifier.safetensors")
    print(f"test accuracy {accuracy(classifier, data.loader('test'), dev):.4f}")


@torch.no_grad()
def cache_activations(classifier, loader, dev):
    """Region activations at the concept site for all of a loader's images, as ``[vectors, D]`` float16."""
    chunks = []
    for batch in loader:
        acts, _ = classifier.split(batch["image"].to(dev))
        chunks.append(acts.reshape(-1, acts.shape[-1]).half().cpu())
    return torch.cat(chunks)


def train_concepts(cfg):
    """Stage 2: train an SAE on the training images' region activations and store the concept outputs."""
    seed_everything(cfg.seed)
    _, classifier, data = load_classifier(cfg.model)
    dev = next(classifier.parameters()).device
    acts = cache_activations(classifier, data.loader("train"), dev)
    print(f"cached {len(acts)} activation vectors of dimension {acts.shape[1]}")
    try:
        acts = acts.to(dev)
    except torch.cuda.OutOfMemoryError:
        pass  # sample batches from CPU memory

    # a concept is dead (for aux_k) if it did not fire during a pass over all training regions
    sae = SparseAutoencoder(SAEConfig(d_in=classifier.num_features, n_latents=cfg.n_concepts, activation=cfg.activation,
                                      k=cfg.k, aux_k=cfg.aux_k, dead_after=min(len(acts), 10_000_000))).to(dev)
    train_sae(sae, activation_batches(acts, cfg.batch_size, seed=cfg.seed, device=dev), cfg.steps, cfg.optim)

    outputs = {"train": encode_dataset(classifier, sae, data.loader("train"), dev),
               "test": encode_dataset(classifier, sae, data.loader("test"), dev)}
    test = outputs["test"]
    acc = (test["logits"].argmax(-1) == test["labels"]).float().mean().item()
    dead = (outputs["train"]["concepts"].sum(0) == 0).sum().item()
    print(f"classifier accuracy {acc:.4f}, sae fvu {test['sae_fvu']:.4f}, dead concepts {dead}/{cfg.n_concepts}")
    out_dir = Path(cfg.out)
    save_yaml(cfg, out_dir / "config.yaml")
    sae.save(out_dir / "sae.pt")
    torch.save(outputs, out_dir / "outputs.pt")


def training_views(concept_dir, views, classifier, sae, data, dev):
    """Concept outputs for ``views`` augmented passes over the training images (cached on disk).

    Row ``v * n_train + i`` belongs to training image ``i`` in view ``v`` (see
    `evaluate.encode_dataset`); view ``v``'s augmentation is seeded with ``v``.

    Returns:
        dict | None: The concatenated outputs; None if ``views`` is 0.
    """
    if not views:
        return None
    path = Path(concept_dir) / f"outputs_views{views}.pt"
    if path.exists():
        return torch.load(path)
    outs = [encode_dataset(classifier, sae, data.loader("train", augment=True, seed=v), dev) for v in range(views)]
    out = {key: torch.cat([o[key] for o in outs]) for key, value in outs[0].items() if torch.is_tensor(value)}
    out["grid"] = outs[0]["grid"]
    torch.save(out, path)
    return out


def make_entities(cfg, split, out, classifier=None, data=None, dev=None):
    """Per image of a split its entities (cell sets of the concept grid), as set by an ``ilp`` config.

    Args:
        cfg (ILPConfig): ``entities``, ``pool``, ``scale`` and ``min_size``.
        split (str): ``"train"`` or ``"test"``.
        out (dict): The split's concept outputs (for the grid and the image count).
        classifier (Classifier, optional): Needed for ``tokens``.
        data (data.Data, optional): Needed for ``tokens`` and ``scene``.
        dev (torch.device, optional): Device for ``tokens``.

    Returns:
        list[list[tuple[int, ...]]]: Per image its entities.
    """
    grid, n = tuple(out["grid"]), len(out["patch_idx"])
    if cfg.entities == "grid":
        return [grid_entities(grid, cfg.pool)] * n
    if cfg.entities == "tokens":
        return segment_tokens(classifier, data.loader(split), dev, cfg.scale, cfg.min_size)
    if cfg.entities == "scene":
        if data.name != "clevr_hans" or (ents := clevr.scene_entities(getattr(data, split), grid)) is None:
            raise SystemExit(f"entities=scene needs CLEVR-Hans with the {split} split's scene file")
        return ents
    raise SystemExit(f"unknown entities {cfg.entities!r}; expected one of {list(GROUPINGS)}")


def learn_ilp(cfg):
    """Stage 3: learn first-order rules over entities with Popper, one program per class.

    Works within the classifier's decisions: the training images are the examples (positives: the
    images it assigns to the class; negatives: the others; plus ``views`` augmented views of
    them, labeled by the classifier's prediction on each view), and the programs are evaluated
    against its decisions on the test images. Concepts are selected per
    class by their causal effect on the classifier (default) or by frequency. The propositional
    baseline (the rule layer on the same concepts, "on in an attended entity", with as many rules
    per class as the programs may have clauses) is fit to the same examples.

    Entities are blocks of ``pool`` x ``pool`` cells of the concept site's grid (``grid``),
    segments of the classifier's tokens (``tokens``) or the scene files' objects (``scene``), see
    `entities`. Each class's Popper task gets at most ``max_examples`` examples (a random sample,
    at most half of them positives): Popper's runtime grows about linearly with the number of
    facts, and the relations between entities grow with the square of the entities per image.
    """
    bad = [r for r in cfg.relations if r not in BINARY + UNARY]
    if bad:
        raise SystemExit(f"unknown relations {bad}; expected some of {BINARY + UNARY}")
    if cfg.entities not in GROUPINGS:
        raise SystemExit(f"unknown entities {cfg.entities!r}; expected one of {list(GROUPINGS)}")
    _, classifier, sae, data, outputs = load_concepts(cfg.concepts)
    dev = next(classifier.parameters()).device
    test_loader = data.loader("test")
    out_train, out_test = outputs["train"], outputs["test"]
    kind = GROUPINGS[cfg.entities]
    ents = {split: make_entities(cfg, split, outputs[split], classifier, data, dev) for split in ("train", "test")}
    classes = data.classes
    members = list(range(len(classes)))
    train_preds, test_preds = out_train["logits"].argmax(-1), out_test["logits"].argmax(-1)
    tr, te = list(range(len(train_preds))), list(range(len(test_preds)))
    mass = cfg.attended if cfg.attended is not None else (0.5 if cfg.entities == "grid" else 1.0)
    scene_args = dict(cover=cfg.cover, mass=mass)

    # Concepts: those the classifier relies on per class (causal), or the most class-specific ones, from
    # the concepts on in attended cells: a property of the classifier, the same for every grouping
    m = out_test["concepts"].shape[1]
    cells = [grid_entities(tuple(out_train["grid"]), 1)] * len(tr)
    attended = scene_features(build_scenes(out_train, cells, None, tr), range(m), len(tr))
    if cfg.selection == "causal":
        candidates = (attended.mean(0) >= cfg.min_share).nonzero().flatten().tolist()
        concepts, scores = ilp.causal_concepts(classifier, sae, data.view("train"), tr, train_preds, members,
                                               candidates, cfg.concepts_per_class, device=dev)
        print("concepts chosen per class (cumulative probability drop when removed together):")
        for k, ranked in scores.items():
            print(f"  {classes[k]}: " + ", ".join(f"c{c} ({v:+.3f})" for c, v in ranked))
    else:
        concepts, scores = ilp.select_concepts(attended, train_preds[tr], members, cfg.concepts_per_class), {}

    # Examples: the eval view of each training image, plus augmented views (grid entities only:
    # other entities would have to be found again on every view)
    views = cfg.views
    if views and not data.augmented:
        print("the dataset has no training augmentation, so augmented views would repeat the images: views=0")
        views = 0
    if views and cfg.entities != "grid":
        print(f"augmented views need grid entities (entities={cfg.entities}): views=0")
        views = 0
    out_aug = training_views(cfg.concepts, views, classifier, sae, data, dev)
    n_train = len(train_preds)
    aug = []
    if out_aug is not None:
        aug_preds = out_aug["logits"].argmax(-1)
        aug = [v * n_train + i for v in range(views) for i in tr]
        aug_scenes = build_scenes(out_aug, make_entities(cfg, "train", out_aug), concepts, aug, **scene_args)
    names = {f"i{i}": (i, int(train_preds[i])) for i in tr} | {f"a{j}": (j, int(aug_preds[j])) for j in aug}
    scenes = {f"i{i}": s for i, s in build_scenes(out_train, ents["train"], concepts, tr, **scene_args).items()}
    if aug:
        scenes |= {f"a{j}": s for j, s in aug_scenes.items()}
    scenes_test = build_scenes(out_test, ents["test"], concepts, te, **scene_args)
    per_image = sum(len(scenes[f"i{i}"].cells) for i in tr) / max(len(tr), 1)
    print(f"{len(members)} classes, {len(tr)} training images (+{len(aug)} augmented views) / {len(te)} test images, "
          f"{len(concepts)} concepts ({cfg.selection}); entities: {cfg.entities}, {per_image:.1f} per training image "
          f"(attended, holding a selected concept)")
    out_dir = Path(cfg.concepts) / cfg.out
    save_yaml(cfg, out_dir / "config.yaml")
    torch.save(ents, out_dir / "entities.pt")
    slug = lambda name: "".join(ch if ch.isalnum() else "_" for ch in name.lower())

    tasks, rng = {}, random.Random(0)
    for k in members:
        pos = [n for n, (_, pred) in names.items() if pred == k]
        neg = [n for n, (_, pred) in names.items() if pred != k]
        pos = rng.sample(pos, min(len(pos), cfg.max_examples // 2))
        neg = rng.sample(neg, min(len(neg), cfg.max_examples - len(pos)))
        tasks[k] = out_dir / "tasks" / slug(classes[k])
        facts = ilp.write_task(tasks[k], scenes, pos, neg, concepts, cfg.relations, kind)
        print(f"{classes[k]}: Popper task with {len(pos)} positives, {len(neg)} negatives, {facts} facts")
    run = lambda k: ilp.run_popper(tasks[k], cfg.timeout, cfg.max_vars, cfg.max_body, cfg.max_rules)
    with ThreadPoolExecutor(cfg.jobs) as pool:  # each task runs in its own process
        programs = dict(zip(members, pool.map(run, members)))
    precision, recall, lines = {}, {}, []
    for k in members:
        fires = [i for i in tr if ilp.program_fires(programs[k], scenes[f"i{i}"]) is not None]
        precision[k] = sum(int(train_preds[i] == k) for i in fires) / max(len(fires), 1)
        recall[k] = sum(int(train_preds[i] == k) for i in fires) / max(sum(int(train_preds[i] == k) for i in tr), 1)
        lines += ilp.format_program(programs[k], slug(classes[k]))
        print(f"{classes[k]}: {len(programs[k])} clauses, training precision {precision[k]:.2f}, recall {recall[k]:.2f}")

    # Evaluate on the test images
    image_concepts = torch.zeros(len(test_preds), m, dtype=torch.bool)
    selected = torch.zeros(len(test_preds), dtype=torch.bool)
    covered = agree = n_firing = 0
    for i in te:
        decision = ilp.decide(programs, precision, scenes_test[i], recall)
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
    metrics = dict(classes=len(members), concepts=len(concepts), selection=cfg.selection, entities=cfg.entities,
                   training_examples=len(names), test_images=n, grid=list(out_test["grid"]),
                   entities_per_image=sum(len(s.cells) for s in scenes_test.values()) / max(n, 1),
                   # how well the classifier itself does (context for explaining it)
                   classifier_accuracy=(test_preds == out_test["labels"]).float().mean().item(),
                   ilp_fidelity=agree / max(n, 1), ilp_coverage=covered / max(n, 1),
                   ilp_fidelity_fired=agree / max(covered, 1), ilp_ambiguity=n_firing / max(covered, 1),
                   ilp_clauses=len(lengths), ilp_mean_clause_len=sum(lengths) / max(len(lengths), 1))
    metrics |= {f"ilp_{k}": v for k, v in intervention_test(
        classifier, sae, test_loader, out_test, image_concepts, selected, dev).items()}

    # Baseline: the propositional rule layer on the same concepts and examples
    local = {k: j for j, k in enumerate(members)}
    to_local = lambda preds, idx: torch.tensor([local[int(preds[i])] for i in idx])
    f_train = scene_features({i: scenes[f"i{i}"] for i in tr}, concepts, len(tr))
    f_test = scene_features(scenes_test, concepts, len(te))
    fit_x, fit_y = f_train[tr], to_local(train_preds, tr)
    if aug:
        fit_x = torch.cat([fit_x, scene_features(aug_scenes, concepts, len(out_aug["logits"]))[aug]])
        fit_y = torch.cat([fit_y, to_local(aug_preds, aug)])
    rules = fit_rules(fit_x, fit_y, len(members), cfg.sparsity, cfg.steps, rules_per_class=cfg.max_rules, device=dev)
    metrics |= {f"propositional_{k}": v for k, v in rule_metrics(rules, f_test[te], to_local(test_preds, te)).items()}
    rule_preds, fired, winning = rules.predict(f_test[te])
    base_concepts = torch.zeros(len(test_preds), m, dtype=torch.bool)
    rule_masks = rules.rule_masks()
    for row, i in enumerate(te):
        base_concepts[i, torch.tensor(concepts)[rule_masks[winning[row]]]] = True
    base_selected = torch.zeros(len(test_preds), dtype=torch.bool)
    base_selected[te] = fired & (rule_preds == to_local(test_preds, te))
    metrics |= {f"propositional_{k}": v for k, v in intervention_test(
        classifier, sae, test_loader, out_test, base_concepts, base_selected, dev).items()
        if k in ("necessity", "necessity_random", "prob_drop", "prob_drop_random", "tested_images")}

    metrics |= {f"class_accuracy_{split}": class_accuracy(out, classes)
                for split, out in [("train", out_train), ("test", out_test)]}

    # Dataset-specific: what concepts fire on (CLEVR objects), the true class rules (CLEVR-Hans),
    # how well the entities match the objects
    descriptions = describe_concepts(out_test, classes)
    if (module := DATASET_MODULES.get(data.name)) is not None:
        per_rule = rule_masks.view(len(members), cfg.max_rules, -1).any(1)
        base_class_concepts = {k: [concepts[f] for f in per_rule[j].nonzero().flatten().tolist()]
                               for j, k in enumerate(members)}
        module_descriptions, ilp_m = module.evaluate_explanations(data, out_test, ilp.program_concepts(programs))
        _, base_m = module.evaluate_explanations(data, out_test, base_class_concepts)
        descriptions = module_descriptions or descriptions
        metrics |= {f"ilp_{k}": v for k, v in ilp_m.items()} | {f"propositional_{k}": v for k, v in base_m.items()}
        if module is clevr and (objects := clevr.load_scene_objects(data.test)) is not None:
            all_entities = clevr.entity_agreement(objects, ents["test"], out_test["grid"])
            used_entities = clevr.entity_agreement(
                objects, [[scenes_test[i].cells[e] for e in scenes_test[i].cells] for i in te], out_test["grid"])
            metrics |= {f"clevr_entities_{k}": v for k, v in all_entities.items()}
            metrics |= {f"clevr_attended_entities_{k}": v for k, v in used_entities.items() if k != "object_iou"}
    used = sorted({c for cs in ilp.program_concepts(programs).values() for c in cs})
    lines += [""] + [f"% c{c}: {descriptions[c]}" for c in used]

    for key, value in metrics.items():
        print(f"{key:36} {value:.4f}" if isinstance(value, float) else f"{key:36} {value}")
    (out_dir / "programs.pl").write_text("\n".join(lines) + "\n")
    (out_dir / "programs.json").write_text(json.dumps(
        {"members": members, "concepts": concepts, "entities": cfg.entities, "kind": kind, "cover": cfg.cover, "mass": mass,
         "precision": precision, "recall": recall, "programs": programs,
         "descriptions": {c: descriptions[c] for c in used}}))
    selection = {classes[k]: ranked for k, ranked in scores.items()}
    (out_dir / "metrics.json").write_text(json.dumps(metrics | {"concept_ids": concepts, "causal_scores": selection},
                                                     indent=2))
    print(f"wrote {len(lines)} lines to {out_dir / 'programs.pl'}")


def correct_classifier(cfg):
    """Stage 4: correct the classifier with feedback on its explanation (see `correct`).

    The flagged concepts are given (``flag``) or, on CLEVR-Hans, chosen by a simulated user
    (``oracle``, `clevr.confounder_concepts`) from the ``ilp`` stage's programs and the training
    split's scene file. Writes ``<out>/classifier.safetensors``, ``<out>/<concept run name>/`` (the
    same SAE, concept outputs of the corrected classifier) and ``<out>/correction.json`` (before
    and after).
    """
    if cfg.oracle == bool(cfg.flag):
        raise SystemExit("give either flag=[...] or oracle=true")
    ccfg, classifier, sae, data, outputs = load_concepts(cfg.concepts)
    dev = next(classifier.parameters()).device
    n_concepts = outputs["train"]["concepts"].shape[1]
    classes = data.classes
    if cfg.oracle:
        if data.name != "clevr_hans" or len(classes) not in clevr.CONFOUNDERS:
            raise SystemExit("oracle needs CLEVR-Hans3 or -Hans7 (all classes)")
        saved, _ = load_ilp(cfg.concepts, cfg.explanation)  # the explanation the simulated user looks at
        objects = clevr.load_scene_objects(data.train)
        if objects is None:
            raise SystemExit("oracle needs the training split's scene file")
        stats = clevr.concept_objects(outputs["train"], objects, outputs["train"]["grid"])
        reasons = clevr.confounder_concepts(ilp.program_concepts(saved["programs"]), stats, objects,
                                            clevr.CONFOUNDERS[len(classes)])
    else:
        reasons = {c: "given" for c in cfg.flag}
    if not reasons:
        raise SystemExit("no concepts flagged: nothing to correct")
    print("flagged concepts:\n" + "\n".join(f"  c{c}: {why}" for c, why in sorted(reasons.items())))
    flagged = torch.zeros(n_concepts, dtype=torch.bool)
    flagged[list(reasons)] = True

    test_loader = data.loader("test")
    before = correct.reliance(classifier, sae, test_loader, outputs["test"], flagged, classes, dev)
    train_loader = data.loader("train", augment=True, shuffle=True, drop_last=True)
    correct.correct(classifier, sae, train_loader, flagged, cfg.epochs, cfg.lr, cfg.weight, dev)
    new_outputs = {"train": encode_dataset(classifier, sae, data.loader("train"), dev),
                   "test": encode_dataset(classifier, sae, test_loader, dev)}
    after = correct.reliance(classifier, sae, test_loader, new_outputs["test"], flagged, classes, dev)

    out_dir = Path(cfg.out)
    concept_dir = out_dir / Path(cfg.concepts).name
    mcfg = load_yaml(ClassifierConfig, Path(ccfg.model) / "config.yaml")
    save_yaml(replace(mcfg, out=str(out_dir)), out_dir / "config.yaml")
    save_weights(classifier.model, out_dir / "classifier.safetensors")
    save_yaml(replace(ccfg, model=str(out_dir), out=str(concept_dir)), concept_dir / "config.yaml")
    sae.save(concept_dir / "sae.pt")
    torch.save(new_outputs, concept_dir / "outputs.pt")
    report = dict(flagged={f"c{c}": why for c, why in sorted(reasons.items())}, before=before, after=after,
                  settings=to_dict(cfg))
    (out_dir / "correction.json").write_text(json.dumps(report, indent=2))
    for key in before:
        print(f"{key:28} {before[key]} -> {after[key]}" if isinstance(before[key], dict) else
              f"{key:28} {before[key]:.4f} -> {after[key]:.4f}")
    print(f"wrote {out_dir / 'classifier.safetensors'} and {concept_dir}; explain it with: main.py ilp {concept_dir}")


# --------------------------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------------------------

# stage -> (settings, the setting given as the positional argument, stage function)
STAGES = {
    "classifier": (ClassifierConfig, None, train_classifier),
    "concepts": (ConceptConfig, "model", train_concepts),
    "ilp": (ILPConfig, "concepts", learn_ilp),
    "correct": (CorrectConfig, "concepts", correct_classifier),
}


def parse_args(argv=None):
    """Parse ``<stage> [folder] [key=value ...] [--config file.yaml]`` into ``(stage, settings)``."""
    argv = sys.argv[1:] if argv is None else list(argv)
    if not argv or argv[0] not in STAGES:
        print(__doc__)
        raise SystemExit(0 if argv and argv[0] in ("-h", "--help") else f"stages: {', '.join(STAGES)}")
    stage, (cls, positional, _) = argv[0], STAGES[argv[0]]
    defaults = textwrap.indent(yaml.safe_dump(to_dict(cls()), sort_keys=False), "  ")
    p = argparse.ArgumentParser(prog=f"main.py {stage}", description=cls.__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog=f"defaults:\n{defaults}")
    if positional:
        p.add_argument(positional, help=f"folder (the {positional!r} setting)")
    p.add_argument("overrides", nargs="*", metavar="key=value",
                   help="settings to change, e.g. pool=1 relations=[adjacent,above,left] optim.lr=3e-4")
    p.add_argument("--config", help="YAML file with settings to start from")
    args = p.parse_args(argv[1:])
    try:
        cfg = apply_overrides(load_yaml(cls, args.config) if args.config else cls(), args.overrides)
    except (KeyError, ValueError) as e:
        p.error(str(e))
    if positional:
        cfg = replace(cfg, **{positional: getattr(args, positional)})
    if "out" in to_dict(cfg) and not cfg.out:
        p.error("out=<folder> is required")
    return stage, cfg


def main(argv=None):
    """Run the stage given on the command line."""
    stage, cfg = parse_args(argv)
    STAGES[stage][2](cfg)


if __name__ == "__main__":
    main()
