from dataclasses import replace
from pathlib import Path
import torch
import torch.nn.functional as F
from tqdm import tqdm
from toolbox import load_yaml, save_yaml
from toolbox.torch import (
    SparseAutoencoder,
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
from concepts import cache_activations, train_sae_e2e
from config import ClassifierConfig, ConceptConfig
from data import build_split, load_data
from diagnose import sae_replacement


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


def load_saes(concept_dir, dev=None):
    """The SAEs of a concept run, ``{layer: sae}`` in eval mode (with ``shared``, the same SAE for every layer)."""
    concept_dir = Path(concept_dir)
    cfg = load_yaml(ConceptConfig, concept_dir / "config.yaml")
    dev = get_device(dev)
    files = {layer: "sae.pt" if cfg.shared else f"sae_{layer}.pt" for layer in cfg.layers}
    loaded = {name: SparseAutoencoder.load(concept_dir / name, dev) for name in set(files.values())}
    return {layer: loaded[name] for layer, name in files.items()}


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
    """Stage 2: train SAEs on the training images' patch activations, one per layer or one shared,
    optionally followed by end-to-end logit-matching fine-tuning through the frozen classifier."""
    seed_everything(cfg.seed)
    _, model, data = load_classifier(cfg.model)
    dev = next(model.parameters()).device
    out_dir = Path(cfg.out)
    groups = {"sae.pt": cfg.layers} if cfg.shared else {f"sae_{layer}.pt": [layer] for layer in cfg.layers}
    test_loader = data.loader("test")
    for name, layers in groups.items():
        if cfg.steps > 0:
            acts = torch.cat(list(cache_activations(model, data.loader("train"), layers, dev).values()))
            print(f"{name}: {len(acts)} activation vectors of dimension {acts.shape[1]} at {', '.join(layers)}")
            try:
                acts = acts.to(dev)
            except torch.cuda.OutOfMemoryError:
                pass #sample from CPU memory
            sae = create_sae(replace(cfg.sae, d_in=acts.shape[1], dead_after=min(cfg.sae.dead_after, len(acts)))).to(dev)
            train_sae(sae, activation_batches(acts, cfg.batch_size, seed=cfg.seed, device=dev), cfg.steps, cfg.optim)
            del acts
        elif cfg.sae.checkpoint_path:
            ckpt = Path(cfg.sae.checkpoint_path)
            ckpt = ckpt / name if ckpt.is_dir() else ckpt
            print(f"{name}: loading {ckpt} for {', '.join(layers)}")
            sae = SparseAutoencoder.load(ckpt, dev)
        else:
            raise ValueError("steps=0 requires sae.checkpoint_path")

        sae.eval()
        pre = sae_replacement(model, {layer: sae for layer in layers}, test_loader, dev)
        tag = "before e2e" if cfg.e2e_epochs > 0 else "test"
        for layer in layers:
            s = pre["per_layer"][layer]
            print(f"  {layer} ({tag}): FVU {s['fvu']:.3f}, active {s['active_frac']:.1%}, "
                  f"hard-SAE fid {s['fidelity']:.1%}, acc {s['accuracy']:.1%}")

        if cfg.e2e_epochs > 0:
            train_sae_e2e(model, sae, data, layers, cfg, dev)
            post = sae_replacement(model, {layer: sae for layer in layers}, test_loader, dev)
            for layer in layers:
                s = post["per_layer"][layer]
                print(f"  {layer} (after e2e):  FVU {s['fvu']:.3f}, active {s['active_frac']:.1%}, "
                      f"hard-SAE fid {s['fidelity']:.1%}, acc {s['accuracy']:.1%}")

        sae.save(out_dir / name, extra={"layers": layers})
    save_yaml(cfg, out_dir / "config.yaml")

def run_all(cfg):
    """Run all stages: the classifier to ``out``, the concepts to ``out/concepts``."""
    out = Path(cfg.out)
    train_classifier(replace(cfg.classifier, out=str(out)))
    train_concepts(replace(cfg.concepts, model=str(out), out=str(out / "concepts")))