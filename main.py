import argparse
import json
from pathlib import Path

import torch
from timm.data import create_transform, resolve_data_config

from data import make_loaders
from model import ConceptModel, format_rules, losses

NUM_CLASSES = {"cub200": 200, "cifar100": 100}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train classifier + SAE + rule learner jointly.")
    p.add_argument("--dataset", default="cub200", choices=list(NUM_CLASSES))
    p.add_argument("--data-root", default=None)
    p.add_argument("--backbone", default="vit_small_patch14_dinov2.lvd142m", help="any timm model name")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--n-concepts", type=int, default=1024, help="SAE latents")
    p.add_argument("--k", type=int, default=16, help="active SAE latents per image")
    p.add_argument("--rules-per-class", type=int, default=1)
    p.add_argument("--epochs", type=int, default=30, help="0 = only evaluate --ckpt")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3, help="classifier head and SAE")
    p.add_argument("--lr-backbone", type=float, default=0.0, help="0 = frozen backbone")
    p.add_argument("--lr-rules", type=float, default=1e-2)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--ckpt", default=None, help="checkpoint to load")
    p.add_argument("--out", default="runs/default")
    return p.parse_args(argv)


def build(args):
    model = ConceptModel(args.backbone, NUM_CLASSES[args.dataset], args.img_size, args.n_concepts,
                         args.k, args.rules_per_class, pretrained=not args.no_pretrained)
    cfg = resolve_data_config({"input_size": (3, args.img_size, args.img_size)}, model=model.classifier.net)
    train_loader, test_loader = make_loaders(
        args.dataset, create_transform(**cfg, is_training=True), create_transform(**cfg),
        args.batch_size, args.num_workers, args.data_root,
    )
    return model, cfg, train_loader, test_loader


def make_optimizer(model, args):
    head = list(model.classifier.net.get_classifier().parameters())
    head_ids = {id(p) for p in head}
    backbone = [p for p in model.classifier.parameters() if id(p) not in head_ids]
    groups = [
        dict(params=head + list(model.sae.parameters()), lr=args.lr),
        dict(params=list(model.rules.parameters()), lr=args.lr_rules),
    ]
    if args.lr_backbone > 0:
        groups.append(dict(params=backbone, lr=args.lr_backbone))
    return torch.optim.AdamW(groups, weight_decay=0.0)


def train_epoch(model, loader, opt, device, finetune):
    model.train()
    if not finetune:
        model.classifier.net.eval()  # keep frozen BatchNorm statistics / dropout off
    totals = {}
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        parts = losses(model(x, finetune), y)
        # The three parts have disjoint parameters and detached inputs, so summing the
        # losses is the same as optimizing each part on its own objective.
        opt.zero_grad(set_to_none=True)
        sum(parts.values()).backward()
        opt.step()
        for name, v in parts.items():
            totals[name] = totals.get(name, 0.0) + v.item() / len(loader)
    return totals


@torch.no_grad()
def predict(model, loader, device):
    """Run the model over a loader; returns per-image tensors (on CPU) in loader order."""
    model.eval()
    keys = ["logits", "z", "concepts", "features", "recon"]
    out = {key: [] for key in keys + ["labels", "rule_preds"]}
    for x, y in loader:
        o = model(x.to(device, non_blocking=True))
        for key in keys:
            out[key].append(o[key].cpu())
        out["rule_preds"].append(model.rules.predict(o["concepts"]).cpu())
        out["labels"].append(y)
    return {key: torch.cat(v) for key, v in out.items()}


def metrics(out, rules):
    preds = out["logits"].argmax(-1)
    f = out["features"]
    lengths = rules.rule_masks().sum(-1)
    return dict(
        acc=(preds == out["labels"]).float().mean().item(),
        rule_acc=(out["rule_preds"] == out["labels"]).float().mean().item(),
        fidelity=(out["rule_preds"] == preds).float().mean().item(),  # rules agree with classifier
        sae_fvu=((out["recon"] - f).pow(2).sum() / (f - f.mean(0)).pow(2).sum()).item(),
        dead_concepts=(out["concepts"].sum(0) == 0).sum().item(),
        mean_rule_len=lengths[lengths > 0].float().mean().nan_to_num().item(),
    )


def main(argv=None):
    args = parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _, train_loader, test_loader = build(args)
    if args.ckpt:
        model.load_state_dict(torch.load(args.ckpt, map_location="cpu")["model"])
    model.to(device)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    opt = make_optimizer(model, args)
    finetune = args.lr_backbone > 0
    for epoch in range(args.epochs):
        train_losses = train_epoch(model, train_loader, opt, device, finetune)
        print(f"epoch {epoch + 1}/{args.epochs} train", {k: round(v, 4) for k, v in train_losses.items()})
        torch.save({"model": model.state_dict(), "args": vars(args)}, out_dir / "model.pt")

    test = metrics(predict(model, test_loader, device), model.rules)
    print("test", {k: round(v, 4) for k, v in test.items()})
    (out_dir / "metrics.json").write_text(json.dumps(test, indent=2))
    rules = format_rules(model.rules, getattr(test_loader.dataset, "classes", None))
    (out_dir / "rules.pl").write_text("\n".join(rules) + "\n")
    print(f"wrote {len(rules)} rules to {out_dir / 'rules.pl'}")


if __name__ == "__main__":
    main()
