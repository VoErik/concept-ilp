"""Train a classifier and fit a concept extractor (an SAE) on its activations.

1. ``classifier``: train the model to explain (any timm model, as a toolbox `VisionModel`, with a
   linear head). Any trained timm classifier can take its place.
2. ``concepts``: train a sparse autoencoder (``toolbox.torch.sae``) on the classifier's patch
   activations at one layer (the concept site, see `concepts`) and store compact per-image concept
   outputs for the training and test images: which concepts are on where.

Usage (settings as ``key=value``, see `config` or ``main.py <stage> -h``)::

    uv run main.py classifier dataset=clevr_hans data_root=/path/to/CLEVR-Hans3 out=runs/hans3
    uv run main.py concepts runs/hans3 out=runs/hans3/k8

Each stage reads the previous stage's folder and writes its own, with its settings in
``config.yaml``: ``classifier.safetensors``; ``sae.pt`` and ``outputs.pt``. `load_classifier` and
`load_concepts` restore them; ``explain.ipynb`` shows the concepts in the images.
"""

import argparse
from dataclasses import replace
from pathlib import Path
import sys
import textwrap

import torch
import torch.nn.functional as F
import yaml
from toolbox.config import apply_overrides, load_yaml, save_yaml, to_dict
from toolbox.torch.checkpoint import save_weights
from toolbox.torch.internals import freeze, unfreeze
from toolbox.torch.models import create_vision_model
from toolbox.torch.optim import create_optimizer, create_scheduler
from toolbox.torch.sae import activation_batches, create_sae, train_sae
from toolbox.torch.training import Stepper
from toolbox.torch.utils import get_device, seed_everything

import clevr  # noqa: F401  (registers clevr_hans)
from concepts import cache_activations, encode_dataset
from config import ClassifierConfig, ConceptConfig
from data import build_split, load_data


# --------------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------------

def load_classifier(model_dir, dev=None):
    """Load a trained classifier and its data.

    Args:
        model_dir (str | Path): Folder written by the ``classifier`` stage.
        dev (torch.device, optional): Device; defaults to the best available one.

    Returns:
        tuple: ``(cfg, model, data)``: the stage's `config.ClassifierConfig`, the classifier (a
        toolbox `VisionModel`) in eval mode, and its dataset with its transforms (`data.Data`).
    """
    model_dir = Path(model_dir)
    cfg = load_yaml(ClassifierConfig, model_dir / "config.yaml")
    model, _ = create_vision_model(replace(cfg.model, pretrained=False,
                                           checkpoint_path=str(model_dir / "classifier.safetensors")))
    data = load_data(cfg.dataset, model, cfg.data_root, cfg.classes, cfg.batch_size, cfg.num_workers)
    return cfg, model.to(get_device(dev)).eval(), data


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


# --------------------------------------------------------------------------------------------
# Stages
# --------------------------------------------------------------------------------------------

@torch.no_grad()
def accuracy(model, loader, dev):
    """Share of the loader's images the classifier labels correctly."""
    model.eval()
    hits = sum((model(b["image"].to(dev)).argmax(-1).cpu() == b["label"]).sum().item() for b in loader)
    return hits / len(loader.dataset)


def head_name(model):
    """Name of the classification head module of a timm model (e.g. ``"head"`` or ``"fc"``)."""
    head = model.model.get_classifier()
    return next(name for name, module in model.model.named_modules() if module is head)


def train_classifier(cfg):
    """Stage 1: train the classifier's head (and optionally the backbone) and save it."""
    seed_everything(cfg.seed)
    dev = get_device()
    cfg.classes = cfg.classes or build_split(cfg.dataset, True, cfg.data_root).classes
    cfg.model = replace(cfg.model, n_classes=len(cfg.classes))
    model, _ = create_vision_model(cfg.model)
    model.to(dev)
    data = load_data(cfg.dataset, model, cfg.data_root, cfg.classes, cfg.batch_size, cfg.num_workers)
    head = head_name(model)
    if cfg.backbone_lr == 0:
        freeze(model.model)
        unfreeze(model.model, f"{head}.**")
        optim = cfg.optim
    else:  # two learning rates via the toolbox's layer-wise decay: the head is layer 1 of 1, the rest layer 0
        optim = replace(cfg.optim, layer_decay=cfg.backbone_lr / cfg.optim.lr, num_layers=0)
    optimizer = create_optimizer(model.model, optim, layer_id_fn=lambda name, _: int(name.startswith(head + ".")))
    loader = data.loader("train", augment=True, shuffle=True, drop_last=True, seed=cfg.seed)
    scheduler = create_scheduler(optimizer, cfg.optim, total_steps=cfg.epochs * len(loader))
    stepper = Stepper.from_config(optimizer, cfg.optim, scheduler=scheduler)
    out_dir = Path(cfg.out)
    save_yaml(cfg, out_dir / "config.yaml")
    for epoch in range(cfg.epochs):
        model.train()
        if cfg.backbone_lr == 0:
            model.model.eval()  # frozen backbone: keep BatchNorm statistics, no dropout
        total = 0.0
        for batch in loader:
            loss = F.cross_entropy(model(batch["image"].to(dev)), batch["label"].to(dev))
            stepper.backward(loss)
            total += loss.item() / len(loader)
        print(f"epoch {epoch + 1}/{cfg.epochs} loss {total:.4f}")
        save_weights(model.model, out_dir / "classifier.safetensors")
    print(f"test accuracy {accuracy(model, data.loader('test'), dev):.4f}")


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
        pass  # sample batches from CPU memory

    # a concept is dead (for aux_k) if it did not fire during a pass over all training vectors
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


# --------------------------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------------------------

# stage -> (settings, the setting given as the positional argument, stage function)
STAGES = {
    "classifier": (ClassifierConfig, None, train_classifier),
    "concepts": (ConceptConfig, "model", train_concepts),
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
                   help="settings to change, e.g. model.name=resnet50 sae.k=16 optim.lr=3e-4")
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
