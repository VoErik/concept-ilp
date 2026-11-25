# concept-ilp

Image classifier + sparse autoencoder (SAE) concepts + rule learning, trained in one loop:

```
image --classifier--> features --head--> logits                  loss: labels
                      features.detach() --TopK SAE--> latents      loss: reconstruction
                      latents > 0 (binary concepts) --rules--> rule logits
                                                                   loss: match classifier predictions
```

The SAE never sees labels and the rule learner explains the classifier, not the data.
Rules are a DNF per class (`class :- c12, c507.`), learned with a differentiable layer and
evaluated as discrete rules.

## Files

- `data.py`: CUB-200-2011 and CIFAR-100 loaders
- `model.py`: classifier (any timm model, ViT or CNN), TopK SAE, rule layer
- `main.py`: training, evaluation, rule export
- `viz.py`: image grids for batches, predictions and concepts
- `sandbox.ipynb`: inspect a trained run

## Usage

```bash
uv run main.py --dataset cub200 --data-root /path/to/CUB_200_2011 --out runs/cub
```

This trains for 30 epochs with a frozen DINOv2 ViT-S/14 at 224 px, then writes `model.pt`,
`metrics.json` and `rules.pl` to `--out`. Useful options:

- `--backbone resnet50`: any timm model name
- `--img-size 518`
- `--lr-backbone 1e-5`: fine-tune the backbone (default `0` = frozen)
- `--n-concepts 1024 --k 16`: SAE size and active concepts per image
- `--rules-per-class 1`
- `--epochs 0 --ckpt runs/cub/model.pt`: evaluate only

Metrics: classifier `acc`, discrete-rule `rule_acc`, `fidelity` (rules agree with the
classifier), `sae_fvu` (fraction of variance unexplained), `dead_concepts`, `mean_rule_len`.
