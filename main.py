import argparse
from dataclasses import replace
from pathlib import Path
import sys
import textwrap

import torch
import torch.nn.functional as F
import yaml
from tqdm import tqdm
from toolbox import apply_overrides, from_dict, load_yaml, save_yaml, to_dict
from toolbox.torch import (
    Stepper,
    activation_batches,
    autocast,
    create_optimizer,
    create_scheduler,
    create_sae,
    create_vision_model,
    freeze,
    get_device,
    grad_scaler,
    save_weights,
    seed_everything,
    train_sae,
    unfreeze,
)

import clevr  # noqa: F401  (registers clevr_hans)
from concepts import cache_activations, encode_dataset
from config import ClassifierConfig, ConceptConfig, Config
from data import build_split, load_data

def load_classifier(model_dir, dev=None):
    """Load a trained classifier and its data.

    Args:
        model_dir (str | Path): Folder written by the ``classifier`` stage.
        dev (torch.device, optional): Device; defaults to the best available one.

    Returns:
        tuple: ``(cfg, model, data)``: the stage's `config.ClassifierConfig`, the classifier (a
        toolbox `VisionModel`) in eval mode with frozen parameters, and its dataset with its
        transforms (`data.Data`).
    """
    model_dir = Path(model_dir)
    cfg = load_yaml(ClassifierConfig, model_dir / "config.yaml")
    model, _ = create_vision_model(replace(cfg.model, pretrained=False,
                                           checkpoint_path=str(model_dir / "classifier.safetensors")))
    data = load_data(cfg.dataset, model, cfg.data_root, cfg.classes, cfg.batch_size, cfg.num_workers)
    return cfg, model.to(get_device(dev)).eval().requires_grad_(False), data


def load_concepts(concept_dir, dev=None):
    """Load a concept run: its classifier, SAE and stored outputs.

    Returns:
        tuple: ``(cfg, model, sae, data, outputs)``; ``cfg`` is the concept stage's
        `config.ConceptConfig`, ``model`` and ``data`` as in `load_classifier`, ``outputs`` holds
        ``train`` and ``test`` (see `concepts.encode_dataset`).
    """
    concept_dir = Path(concept_dir)
    cfg = load_yaml(ConceptConfig, concept_dir / "config.yaml")
    _, model, data = load_classifier(cfg.model, dev)
    sae = create_sae(replace(cfg.sae, checkpoint_path=str(concept_dir / "sae.pt")),
                     map_location=next(model.parameters()).device)
    outputs = torch.load(concept_dir / "outputs.pt")
    return cfg, model, sae, data, outputs

@torch.no_grad()
def accuracy(model, loader, dev, precision="fp32"):
    """Share of the loader's images the classifier labels correctly (forward pass in ``precision``)."""
    model.eval()
    with autocast(dev, precision):
        hits = sum((model(b["image"].to(dev)).argmax(-1).cpu() == b["label"]).sum().item() for b in loader)
    return hits / len(loader.dataset)


def head_name(model):
    """Name of the classification head module of a timm model (e.g. ``"head"`` or ``"fc"``)."""
    head = model.model.get_classifier()
    return next(name for name, module in model.model.named_modules() if module is head)


def train_classifier(cfg):
    """Stage 1: train the classifier (by default fine-tune it; or only its head) and save it."""
    seed_everything(cfg.seed)
    dev = get_device()
    cfg.classes = cfg.classes or build_split(cfg.dataset, "train", cfg.data_root).classes
    cfg.model = replace(cfg.model, n_classes=len(cfg.classes))
    model, _ = create_vision_model(cfg.model)
    model.to(dev)
    if cfg.grad_checkpointing:
        model.model.set_grad_checkpointing(True)
    data = load_data(cfg.dataset, model, cfg.data_root, cfg.classes, cfg.batch_size, cfg.num_workers)
    head = head_name(model)
    if cfg.backbone_lr == 0:
        freeze(model.model)
        unfreeze(model.model, f"{head}.**")
        optim = cfg.optim
    else:
        optim = replace(cfg.optim, layer_decay=cfg.backbone_lr / cfg.optim.lr, num_layers=0)
    optimizer = create_optimizer(model.model, optim, layer_id_fn=lambda name, _: int(name.startswith(head + ".")))
    loader = data.loader("train", augment=True, shuffle=True, drop_last=True, seed=cfg.seed)
    scheduler = create_scheduler(optimizer, cfg.optim, total_steps=cfg.epochs * len(loader))
    stepper = Stepper.from_config(optimizer, cfg.optim, scheduler=scheduler, scaler=grad_scaler(dev, cfg.precision))
    out_dir = Path(cfg.out)
    save_yaml(cfg, out_dir / "config.yaml")
    val = data.loader("val") if data.val is not None else None
    bar = tqdm(total=len(loader))
    for epoch in range(cfg.epochs):
        model.train()
        if cfg.backbone_lr == 0:
            model.model.eval() #keep BatchNorm statistics, no dropout
        bar.reset()
        bar.set_description(f"epoch {epoch + 1}/{cfg.epochs}")
        total, hits, seen = 0.0, 0, 0
        for batch in loader:
            labels = batch["label"].to(dev)
            with autocast(dev, cfg.precision):
                logits = model(batch["image"].to(dev))
                loss = F.cross_entropy(logits, labels)
            stepper.backward(loss)
            total += loss.item()
            hits += (logits.argmax(-1) == labels).sum().item()
            seen += len(labels)
            bar.update()
            bar.set_postfix(loss=f"{total / bar.n:.4f}", acc=f"{hits / seen:.4f}")
        stats = f"loss {total / len(loader):.4f}  train acc {hits / seen:.4f}"
        if val is not None:
            stats += f"  val acc {accuracy(model, val, dev, cfg.precision):.4f}"
        bar.write(f"epoch {epoch + 1}/{cfg.epochs}  {stats}")
        save_weights(model.model, out_dir / "classifier.safetensors")
    bar.close()
    print(f"test accuracy {accuracy(model, data.loader('test'), dev, cfg.precision):.4f}")


def train_concepts(cfg):
    """Stage 2: train an SAE on the training images' patch activations and store the concept outputs."""
    seed_everything(cfg.seed)
    _, model, data = load_classifier(cfg.model)
    dev = next(model.parameters()).device
    acts = cache_activations(model, data.loader("train"), cfg.layer, dev)
    print(f"cached {len(acts)} activation vectors of dimension {acts.shape[1]} at {cfg.layer}")
    try:
        acts = acts.to(dev)
    except torch.cuda.OutOfMemoryError:
        pass #sample from CPU memory

    cfg.sae = replace(cfg.sae, d_in=acts.shape[1], dead_after=min(cfg.sae.dead_after, len(acts)))
    sae = create_sae(cfg.sae).to(dev)
    train_sae(sae, activation_batches(acts, cfg.batch_size, seed=cfg.seed, device=dev), cfg.steps, cfg.optim)

    outputs = {split: encode_dataset(model, sae, data.loader(split), cfg.layer, dev) for split in ("train", "test")}
    test = outputs["test"]
    acc = (test["logits"].argmax(-1) == test["labels"]).float().mean().item()
    dead = (outputs["train"]["concepts"].sum(0) == 0).sum().item()
    print(f"classifier accuracy {acc:.4f}, sae fvu {test['sae_fvu']:.4f}, dead concepts {dead}/{cfg.sae.n_latents}")
    out_dir = Path(cfg.out)
    save_yaml(cfg, out_dir / "config.yaml")
    sae.save(out_dir / "sae.pt", extra={"layer": cfg.layer})
    torch.save(outputs, out_dir / "outputs.pt")

def run_all(cfg):
    """Run all stages: the classifier to ``out``, the concepts to ``out/concepts``."""
    out = Path(cfg.out)
    train_classifier(replace(cfg.classifier, out=str(out)))
    train_concepts(replace(cfg.concepts, model=str(out), out=str(out / "concepts")))


CONFIG = Path(__file__).with_name("config.yaml")

# stage -> (settings, the setting given as the positional argument, stage function)
STAGES = {
    "classifier": (ClassifierConfig, None, train_classifier),
    "concepts": (ConceptConfig, "model", train_concepts),
    "all": (Config, None, run_all),
}


def load_settings(stage, path=CONFIG):
    """A stage's settings from a YAML file: all stages (like ``config.yaml``) or that stage's alone."""
    cls = STAGES[stage][0]
    raw = yaml.safe_load(Path(path).read_text()) or {}
    if stage != "all" and stage in raw:
        raw = raw[stage]
    return from_dict(cls, raw)


def parse_args(argv=None):
    """Parse ``<stage> [folder] [key=value ...] [--config file.yaml]`` into ``(stage, settings)``."""
    argv = sys.argv[1:] if argv is None else list(argv)
    if not argv or argv[0] not in STAGES:
        print(f"usage: main.py {{{','.join(STAGES)}}} [folder] [key=value ...] [--config file.yaml]")
        raise SystemExit(0 if argv and argv[0] in ("-h", "--help") else f"stages: {', '.join(STAGES)}")

    stage, (cls, positional, _) = argv[0], STAGES[argv[0]]
    defaults = textwrap.indent(yaml.safe_dump(to_dict(load_settings(stage)), sort_keys=False), "  ")

    p = argparse.ArgumentParser(
        prog=f"main.py {stage}", 
        description=cls.__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"defaults:\n{defaults}"
    )
    if positional:
        p.add_argument(
            positional, 
            help=f"folder (the {positional!r} setting)"
        )
    p.add_argument(
        "overrides", 
        nargs="*", 
        metavar="key=value",
        help="settings to change, e.g. model.name=resnet50 sae.k=16 optim.lr=3e-4"
    )
    p.add_argument(
        "--config",
        default=str(CONFIG),
        help="YAML file with settings to start from: all stages or this stage's (default: config.yaml)"
    )
    args = p.parse_args(argv[1:])

    try:
        cfg = apply_overrides(load_settings(stage, args.config), args.overrides)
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
