# concept-ilp

Image classifier + sparse autoencoder (SAE) concepts + rule learning, trained in one loop:

```
image --classifier--> features --head--> logits                  loss: labels
                      features.detach() --TopK SAE--> latents      loss: reconstruction
                      latents > 0 (binary concepts) --rules--> rule logits
                                                                   loss: match classifier predictions
```

The SAE never sees labels and the rule learner explains the classifier, not the data.
Rules are a DNF per class (`class :- c12, c507.`, optionally with negation `\+ c40`), learned
with a differentiable layer and evaluated as discrete rules.

## Files

- `data.py`: CUB-200-2011 and CIFAR-100 loaders
- `model.py`: classifier (any timm model, ViT or CNN), TopK SAE, rule layer
- `main.py`: training and rule export
- `evaluate.py`: metrics, and the comparison with CUB's human attributes
- `sweep_rules.py`: refit only the rules of a trained run for a grid of rule settings
- `viz.py`: image grids for batches, predictions and concepts
- `sandbox.ipynb`: inspect a trained run

## Usage

```bash
uv run main.py --dataset cub200 --data-root /path/to/CUB_200_2011 --out runs/cub
```

This trains for 30 epochs with a frozen DINOv2 ViT-S/14 at 224 px, then writes `model.pt`,
`metrics.json` and `rules.pl` (plus `attribute_rules.pl` on CUB) to `--out`. Useful options:

- `--backbone resnet50`: any timm model name
- `--img-size 518`
- `--lr-backbone 1e-5`: fine-tune the backbone (default `0` = frozen)
- `--n-concepts 1024 --k 32`: SAE size and active concepts per image
- `--rules-per-class 1`, `--rule-sparsity 0.3` (penalty on rule length), `--negation`
- `--epochs 0 --ckpt runs/cub/model.pt`: evaluate only

To try rule settings without retraining (rules depend only on the concepts and the classifier's
predictions):

```bash
uv run sweep_rules.py runs/cub/model.pt
```

It refits one rule per class at several sparsities, with and without merging concepts:
concepts whose SAE decoder directions are similar (cosine >= threshold) are OR-ed into one
concept, `g :- c15.  g :- c427.`. Such concepts encode nearly the same feature, but TopK lets
only some of them fire on a given image, so rules that require one of them miss the others.
`linear_ceiling` shows how much information merging removes. On CUB the sweep also refits the
human-attribute baseline at each sparsity.

## Metrics

All rule metrics use the extracted discrete rules.

- `acc`: classifier accuracy
- `rule_acc`: rule accuracy
- `fidelity`: rules agree with the classifier
- `fidelity_fired`: fidelity on the images where the winning rule fully fires
- `group_fidelity`: rules and classifier pick classes from the same group (last word of the class
  name, e.g. "Warbler"); disagreements within a group are between similar species
- `coverage`: the winning rule is fully satisfied, not just the closest
- `ambiguity`: number of classes whose rule fully fires, on images where any does (ideal 1)
- `mean_rule_len`, `sae_fvu` (fraction of variance unexplained), `dead_concepts`
- `linear_fidelity_z`, `linear_fidelity_concepts`: fidelity of a linear model on the SAE
  activations and on the binary concepts. These are upper bounds for the rules; comparing them
  with `fidelity` shows whether the SAE, the binarization or the rule form loses most.

On CUB, the 312 human attribute annotations are used for evaluation only. They are denoised to
class level as in Koh et al. (2020): an attribute belongs to a class if most of its training
images have it, keeping attributes that belong to at least 10 classes (93 here; the paper's
slightly different filtering gives 112).

- `concepts_matched`, `rule_concepts_matched`: share of SAE concepts (all / used in rules) whose
  best-matching attribute has balanced accuracy >= 0.75
- `attributes_covered`: share of attributes matched by some concept
- `rule_groundedness`: share of well-matched rule concepts whose attribute is typical of the
  rule's class (`rule_groundedness_chance` is the level expected by chance)
- `attr_*`: baseline where the same rule learner uses the per-image human attributes instead
  of SAE concepts

`rules.pl` names each concept after its best-matching attribute.

Class-level labels can't tell a concept that sees an attribute from one that detects species
which have it.
